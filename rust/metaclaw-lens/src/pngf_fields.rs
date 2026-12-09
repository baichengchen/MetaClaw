//! Dense-first PNGF `evaluate_fields` with a bounded, owned reuse cache.
//!
//! Port of `evaluate_fields` from python/metaclaw_solvers/lens/pngf.py for the
//! dense dielectric discrete-dipole route only. Every physical lens interacts
//! with both apertures through one volume solve over all Tx and Rx source
//! columns at the same requested points. Sources use the existing
//! `planar_fields` basis and `planar_weights::excitation_weights`, including
//! `shared_aperture` and the conjugated receive combiner. An empty candidate
//! returns the exact source fields only. A dense rejection is returned
//! unchanged; composing the uniform-lattice FFT route is the coordinator's.
//!
//! Reuse is bounded by the original 64 MiB aggregate policy: at most two
//! vacuum banks, eight source bases and two direct factors, evicted oldest
//! first in the order source bases, factors, banks. Keys hold exact values
//! (bitwise points/positions/volumes/frequency/permittivity and the complete
//! aperture object, which carries calibration, polarization, orientation and
//! frequency response); beam weights never enter a key and are applied after
//! the solve. Solved columns and fields are never cached: every call solves
//! all source columns, and `fresh_solution` discards a saved factor and
//! refactors. Banks and factors never carry a candidate identity.
//!
//! This is the experimental dielectric volume model: E fields only, no H,
//! conductor, PEC, substrate, wave port, native Yee preparation or continuum
//! qualification. Its results are not qualified continuum solutions.
use crate::planar_fields::{SourceBasis, source_basis_range_with, source_fields_with};
use crate::planar_weights::{aperture_elements, excitation_weights};
use crate::pngf_dense::{
    ActiveFactor, DielectricBank, FieldColumns, MAX_BANK_BYTES, MAX_CACHE_BYTES, MAX_PROBES,
    METHOD, VolumeRequest, admit_material, solve_volume_with_factor,
};
use crate::pngf_voxel::{VoxelGeometry, dense_preflight, voxelize_candidate};
use metaclaw_contracts::{ApiError, ErrorCode};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

type Result<T> = std::result::Result<T, ApiError>;

const MAX_OPERATORS: usize = 2;
const MAX_BACKGROUNDS: usize = 8;
const MAX_FACTORS: usize = 2;
const MAX_OWNER_CHARS: usize = 200;
const DEFAULT_BANK_BUDGET_MB: i64 = 256;
const RECEIVE_CONVENTION: &str = "Reciprocal test excitation uses conjugated receive combiner";

fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}

/// Bridges the caller's fallible check to the dense `Fn() -> bool` cancel and
/// returns the caller's original error instead of a generic cancellation.
struct Bridge<'c> {
    check: RefCell<&'c mut dyn FnMut() -> Result<()>>,
    stored: RefCell<Option<ApiError>>,
}

impl<'c> Bridge<'c> {
    fn new(check: &'c mut dyn FnMut() -> Result<()>) -> Self {
        Self {
            check: RefCell::new(check),
            stored: RefCell::new(None),
        }
    }
    fn direct(&self) -> Result<()> {
        if let Some(error) = self.stored.borrow().as_ref() {
            return Err(error.clone());
        }
        let result = {
            let mut guard = self.check.borrow_mut();
            (**guard)()
        };
        if let Err(error) = &result {
            *self.stored.borrow_mut() = Some(error.clone());
        }
        result
    }
    fn cancelled(&self) -> bool {
        self.direct().is_err()
    }
    fn restore(&self, error: ApiError) -> ApiError {
        if error.code == ErrorCode::Cancelled
            && let Some(original) = self.stored.borrow().clone()
        {
            return original;
        }
        error
    }
}

/// Observable cumulative build/hit counts of one evaluator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheCounters {
    pub operator_builds: u64,
    pub operator_hits: u64,
    pub background_builds: u64,
    pub background_hits: u64,
    pub factorizations: u64,
    pub factor_hits: u64,
    pub fresh_refactorizations: u64,
    pub observation_builds: u64,
    pub evictions: u64,
}

struct BankEntry {
    bank: Arc<DielectricBank>,
    bytes: u64,
}
struct BackgroundEntry {
    aperture: Value,
    frequency_bits: u64,
    points: Vec<[u64; 3]>,
    basis: Arc<SourceBasis>,
    bytes: u64,
}
struct FactorEntry {
    factor: Arc<ActiveFactor>,
    bytes: u64,
}

/// Fields for both apertures at the same points. `basis_*` are the total
/// fields of every source column, `[points, 3, elements]`.
#[derive(Debug, Clone)]
pub struct DenseFields {
    pub tx: Vec<[Complex64; 3]>,
    pub rx: Vec<[Complex64; 3]>,
    pub bare_tx: Vec<[Complex64; 3]>,
    pub bare_rx: Vec<[Complex64; 3]>,
    pub basis_tx: FieldColumns,
    pub basis_rx: FieldColumns,
    pub evidence: Value,
}

/// Owner of the bounded dense reuse cache. Sequential (`&mut self`); a worker
/// that shares one evaluator must serialize access.
pub struct DenseEvaluator {
    owner_id: String,
    max_cache_bytes: u64,
    next_preparation: u64,
    operators: Vec<BankEntry>,
    backgrounds: Vec<BackgroundEntry>,
    factors: Vec<FactorEntry>,
    counters: CacheCounters,
}

impl Default for DenseEvaluator {
    /// Process-unique owner identity and the original 64 MiB limit.
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let instance = NEXT.fetch_add(1, Ordering::Relaxed);
        Self::unchecked(format!("pngf-dense-evaluator-{instance}"), MAX_CACHE_BYTES)
    }
}

fn point_bits(points: &[[f64; 3]]) -> Vec<[u64; 3]> {
    points.iter().map(|p| p.map(f64::to_bits)).collect()
}
fn same_complex_bits(a: &[Complex64], b: &[Complex64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
}
fn bytes_of(count: usize, each: usize) -> u64 {
    u64::try_from(count.saturating_mul(each)).unwrap_or(u64::MAX)
}
/// Python truthiness of `spec.get("shared_aperture")`.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}
/// `int(spec.get("optimization", {}).get("max_memory_mb", 256) * 1024**2)`.
fn bank_budget(spec: &Value) -> Result<u64> {
    let bytes: i128 = match spec
        .get("optimization")
        .and_then(|o| o.get("max_memory_mb"))
    {
        None => i128::from(DEFAULT_BANK_BUDGET_MB) * 1_048_576,
        Some(v) => match (v.as_i64(), v.as_f64()) {
            (Some(n), _) => i128::from(n) * 1_048_576,
            (None, Some(x)) if x.is_finite() => (x * 1_048_576.0).trunc() as i128,
            _ => {
                return Err(invalid(
                    "optimization.max_memory_mb must be a finite number",
                ));
            }
        },
    };
    Ok(u64::try_from(bytes.max(0)).unwrap_or(u64::MAX))
}
fn reference_frequency(spec: &Value) -> Result<Option<f64>> {
    match spec.get("reference_frequency_Hz") {
        Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| invalid("reference_frequency_Hz must be a number")),
        None => Err(invalid("spec.reference_frequency_Hz is required")),
    }
}
fn basis_columns(basis: SourceBasis) -> Result<FieldColumns> {
    let (points, elements) = (basis.points(), basis.elements());
    FieldColumns::new(points, elements, basis.into_data())
}
fn combine(row: &[Complex64], weights: &[Complex64]) -> Complex64 {
    row.iter()
        .zip(weights)
        .fold(Complex64::new(0.0, 0.0), |sum, (v, w)| sum + v * w)
}

impl DenseEvaluator {
    /// Explicit owner identity (nonempty, at most 200 characters, no control
    /// characters) and a cache limit no larger than the original 64 MiB.
    pub fn new(owner_id: &str, max_cache_bytes: u64) -> Result<Self> {
        if owner_id.is_empty()
            || owner_id.chars().count() > MAX_OWNER_CHARS
            || owner_id.chars().any(char::is_control)
        {
            return Err(invalid(format!(
                "cache owner identity must be nonempty, at most {MAX_OWNER_CHARS} characters, without control characters"
            )));
        }
        if max_cache_bytes > MAX_CACHE_BYTES {
            return Err(invalid(format!(
                "max_cache_bytes {max_cache_bytes} exceeds the original {MAX_CACHE_BYTES}-byte bounded cache"
            )));
        }
        Ok(Self::unchecked(owner_id.to_string(), max_cache_bytes))
    }
    fn unchecked(owner_id: String, max_cache_bytes: u64) -> Self {
        Self {
            owner_id,
            max_cache_bytes,
            next_preparation: 0,
            operators: Vec::new(),
            backgrounds: Vec::new(),
            factors: Vec::new(),
            counters: CacheCounters::default(),
        }
    }
    pub fn owner_id(&self) -> &str {
        &self.owner_id
    }
    pub fn counters(&self) -> CacheCounters {
        self.counters
    }
    pub fn resident_bytes(&self) -> u64 {
        let banks = self.operators.iter().map(|e| e.bytes);
        let bases = self.backgrounds.iter().map(|e| e.bytes);
        let factors = self.factors.iter().map(|e| e.bytes);
        banks
            .chain(bases)
            .chain(factors)
            .fold(0u64, u64::saturating_add)
    }
    /// Evidence view of the owner, limits, entries and cumulative counters.
    pub fn snapshot(&self) -> Value {
        let c = self.counters;
        json!({
            "owner": self.owner_id,
            "scope": "cumulative for this DenseEvaluator owner",
            "operator_builds": c.operator_builds, "operator_hits": c.operator_hits,
            "background_builds": c.background_builds, "background_hits": c.background_hits,
            "factorizations": c.factorizations, "factor_hits": c.factor_hits,
            "fresh_refactorizations": c.fresh_refactorizations,
            "observation_builds": c.observation_builds, "evictions": c.evictions,
            "resident_bytes": self.resident_bytes(), "max_cache_bytes": self.max_cache_bytes,
            "entries": {"operators": self.operators.len(), "backgrounds": self.backgrounds.len(),
                        "factors": self.factors.len()},
            "solved_columns_cached": false, "observation_operators_cached": false,
        })
    }
    /// Drops every entry; counters are retained as history.
    pub fn clear(&mut self) {
        self.operators.clear();
        self.backgrounds.clear();
        self.factors.clear();
    }

    fn enforce_bytes(&mut self) {
        while self.resident_bytes() > self.max_cache_bytes {
            if !self.backgrounds.is_empty() {
                self.backgrounds.remove(0);
            } else if !self.factors.is_empty() {
                self.factors.remove(0);
            } else if !self.operators.is_empty() {
                self.operators.remove(0);
            } else {
                break;
            }
            self.counters.evictions += 1;
        }
    }

    fn bank(
        &mut self,
        geometry: &VoxelGeometry,
        frequency: f64,
        budget: u64,
        bridge: &Bridge,
    ) -> Result<(Arc<DielectricBank>, bool)> {
        let found = self.operators.iter().position(|e| {
            e.bank
                .matches(&geometry.positions_m, &geometry.volumes_m3, frequency)
        });
        if let Some(index) = found {
            // prepare_bank checks the supplied budget before every cache lookup.
            let estimate = self.operators[index].bank.estimate_bytes();
            if estimate > MAX_BANK_BYTES || estimate.saturating_add(MAX_CACHE_BYTES) > budget {
                return Err(invalid(format!(
                    "PNGF preparation requires approximately {estimate} bytes, above the supplied memory budget"
                )));
            }
            let entry = self.operators.remove(index);
            let bank = Arc::clone(&entry.bank);
            self.operators.push(entry);
            self.counters.operator_hits += 1;
            return Ok((bank, true));
        }
        let identity = format!("{}/bank-{}", self.owner_id, self.next_preparation + 1);
        let cancel = || bridge.cancelled();
        let bank = DielectricBank::prepare(
            &identity,
            &geometry.positions_m,
            &geometry.volumes_m3,
            frequency,
            budget,
            &cancel,
        )
        .map_err(|e| bridge.restore(e))?;
        self.next_preparation += 1;
        let cells = bank.count();
        let bytes = bank
            .resident_bytes()
            .saturating_add(bytes_of(cells, 32))
            .saturating_add(8);
        let bank = Arc::new(bank);
        self.counters.operator_builds += 1;
        self.operators.push(BankEntry {
            bank: Arc::clone(&bank),
            bytes,
        });
        while self.operators.len() > MAX_OPERATORS {
            self.operators.remove(0);
            self.counters.evictions += 1;
        }
        self.enforce_bytes();
        Ok((bank, false))
    }

    fn background(
        &mut self,
        aperture: &Value,
        frequency: f64,
        points: &[[f64; 3]],
        bridge: &Bridge,
    ) -> Result<Arc<SourceBasis>> {
        let bits = point_bits(points);
        let found = self.backgrounds.iter().position(|e| {
            e.frequency_bits == frequency.to_bits() && e.points == bits && e.aperture == *aperture
        });
        if let Some(index) = found {
            let entry = self.backgrounds.remove(index);
            let basis = Arc::clone(&entry.basis);
            self.backgrounds.push(entry);
            self.counters.background_hits += 1;
            return Ok(basis);
        }
        let elements = aperture_elements(aperture)?.len();
        let mut step = || bridge.direct();
        let basis = Arc::new(source_basis_range_with(
            aperture,
            points,
            frequency,
            0..elements,
            &mut step,
        )?);
        let bytes = bytes_of(basis.data().len(), 16).saturating_add(bytes_of(points.len(), 24));
        self.counters.background_builds += 1;
        self.backgrounds.push(BackgroundEntry {
            aperture: aperture.clone(),
            frequency_bits: frequency.to_bits(),
            points: bits,
            basis: Arc::clone(&basis),
            bytes,
        });
        while self.backgrounds.len() > MAX_BACKGROUNDS {
            self.backgrounds.remove(0);
            self.counters.evictions += 1;
        }
        self.enforce_bytes();
        Ok(basis)
    }

    /// Factor reuse only for the same bank preparation and bitwise-identical
    /// permittivity; a fresh request removes the saved factor and refactors.
    fn factor(
        &mut self,
        bank: &Arc<DielectricBank>,
        permittivity: &[Complex64],
        fresh: bool,
        bridge: &Bridge,
    ) -> Result<(Arc<ActiveFactor>, bool)> {
        let found = self.factors.iter().position(|e| {
            e.factor.preparation_id() == bank.preparation_id()
                && same_complex_bits(e.factor.permittivity(), permittivity)
        });
        if let Some(index) = found {
            let entry = self.factors.remove(index);
            if !fresh {
                let factor = Arc::clone(&entry.factor);
                self.factors.push(entry);
                self.counters.factor_hits += 1;
                return Ok((factor, true));
            }
        }
        let cancel = || bridge.cancelled();
        let factor =
            ActiveFactor::prepare(bank, permittivity, &cancel).map_err(|e| bridge.restore(e))?;
        let order = factor.direct_factor().order();
        let bytes = bytes_of(order.saturating_mul(order), 16)
            .saturating_add(bytes_of(order, 8))
            .saturating_add(bytes_of(bank.count(), 48));
        let factor = Arc::new(factor);
        self.counters.factorizations += 1;
        if fresh {
            self.counters.fresh_refactorizations += 1;
        }
        self.factors.push(FactorEntry {
            factor: Arc::clone(&factor),
            bytes,
        });
        while self.factors.len() > MAX_FACTORS {
            self.factors.remove(0);
            self.counters.evictions += 1;
        }
        self.enforce_bytes();
        Ok((factor, false))
    }

    /// Original `evaluate_fields` for the dense route. `check` is called at
    /// every cancellation point; its own error is returned unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_fields(
        &mut self,
        spec: &Value,
        candidate: &Value,
        points: &[[f64; 3]],
        frequency: f64,
        beam: &Value,
        fresh_solution: bool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<DenseFields> {
        let bridge = Bridge::new(check);
        bridge.direct()?;
        if !points.iter().flatten().all(|v| v.is_finite()) {
            return Err(invalid("All solver inputs must be finite"));
        }
        let admission = dense_preflight(spec, candidate, Some(points.len()));
        if !admission.admissible {
            return Err(invalid(admission.reason.unwrap_or_default()));
        }
        let geometry = voxelize_candidate(spec, candidate)?;
        let candidate_id = candidate
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("candidate.id must be a string"))?;
        if geometry.positions_m.is_empty() {
            return no_lens(spec, beam, points, frequency, candidate_id, &bridge);
        }
        let budget = bank_budget(spec)?;
        let (bank, operator_reused) = self.bank(&geometry, frequency, budget, &bridge)?;
        let reference = reference_frequency(spec)?;
        let shared = truthy(spec.get("shared_aperture"));
        let mut incident_parts = Vec::with_capacity(2);
        let mut background_parts = Vec::with_capacity(2);
        let mut weights = Vec::with_capacity(2);
        for side in ["tx", "rx"] {
            let key = if side == "rx" && shared { "tx" } else { side };
            let aperture = spec
                .get(key)
                .filter(|a| a.is_object())
                .ok_or_else(|| invalid(format!("spec.{key} must be an aperture object")))?;
            incident_parts.push(self.background(
                aperture,
                frequency,
                &geometry.positions_m,
                &bridge,
            )?);
            background_parts.push(self.background(aperture, frequency, points, &bridge)?);
            let state = beam
                .get(side)
                .ok_or_else(|| invalid(format!("beam.{side} is required")))?;
            let excitation =
                excitation_weights(aperture, state, frequency, reference, side == "rx")?;
            if excitation.len() != incident_parts[incident_parts.len() - 1].elements() {
                return Err(invalid(
                    "excitation weights must match the aperture source columns",
                ));
            }
            weights.push(excitation);
        }
        let counts = [incident_parts[0].elements(), incident_parts[1].elements()];
        let incident = concatenate(&incident_parts[0], &incident_parts[1])?;
        let background = concatenate(&background_parts[0], &background_parts[1])?;
        admit_material(&bank, &geometry.permittivity)?;
        if !(1..=MAX_PROBES).contains(&points.len()) {
            return Err(invalid(format!(
                "PNGF observations require 1–{MAX_PROBES} points"
            )));
        }
        bridge.direct().map_err(|e| bridge.restore(e))?;
        let (factor, factor_reused) =
            self.factor(&bank, &geometry.permittivity, fresh_solution, &bridge)?;
        // The factor above is already fresh when requested; this call solves
        // every source column from it and never returns a saved solution.
        let request = VolumeRequest {
            permittivity: &geometry.permittivity,
            incident: &incident,
            observation_points_m: points,
            background: &background,
            candidate_id,
            fresh_solution_requested: false,
        };
        let cancel = || bridge.cancelled();
        let solution = solve_volume_with_factor(&bank, &factor, &request, &cancel)
            .map_err(|e| bridge.restore(e))?;
        let blocks = solution.evidence["cache"]["observation_builds"]
            .as_u64()
            .unwrap_or(0);
        self.counters.observation_builds += blocks;

        let columns = counts[0] + counts[1];
        let total = solution.total_fields.values();
        let direct = background.values();
        let mut basis_tx = Vec::with_capacity(points.len() * 3 * counts[0]);
        let mut basis_rx = Vec::with_capacity(points.len() * 3 * counts[1]);
        let zero = [Complex64::new(0.0, 0.0); 3];
        let (mut tx, mut rx) = (vec![zero; points.len()], vec![zero; points.len()]);
        let (mut bare_tx, mut bare_rx) = (vec![zero; points.len()], vec![zero; points.len()]);
        for p in 0..points.len() {
            for a in 0..3 {
                let start = (p * 3 + a) * columns;
                let (row, plain) = (
                    &total[start..start + columns],
                    &direct[start..start + columns],
                );
                basis_tx.extend_from_slice(&row[..counts[0]]);
                basis_rx.extend_from_slice(&row[counts[0]..]);
                tx[p][a] = combine(&row[..counts[0]], &weights[0]);
                rx[p][a] = combine(&row[counts[0]..], &weights[1]);
                bare_tx[p][a] = combine(&plain[..counts[0]], &weights[0]);
                bare_rx[p][a] = combine(&plain[counts[0]..], &weights[1]);
            }
        }
        let mut evidence = solution.evidence;
        if let Some(object) = evidence.as_object_mut() {
            object.insert("operator_reused".into(), json!(operator_reused));
            object.insert("preflight".into(), admission.evidence);
            object.insert("voxel_geometry".into(), geometry.evidence.clone());
            object.insert("frequency_Hz".into(), json!(frequency));
            object.insert(
                "all_physical_lenses_interact_with_both_apertures".into(),
                json!(true),
            );
            object.insert("receive_convention".into(), json!(RECEIVE_CONVENTION));
            object.insert(
                "rx_aperture".into(),
                json!(if shared { "tx (shared_aperture)" } else { "rx" }),
            );
            object.insert("fresh_solution_requested".into(), json!(fresh_solution));
            object.insert("source_basis_solution_reused".into(), json!(false));
            object.insert("cache".into(), self.snapshot());
            if let Some(direct_factor) = object
                .get_mut("rust_direct_factor")
                .and_then(Value::as_object_mut)
            {
                direct_factor.insert("factor_reused".into(), json!(factor_reused));
                direct_factor.insert("fresh_refactorization".into(), json!(fresh_solution));
            }
        }
        Ok(DenseFields {
            tx,
            rx,
            bare_tx,
            bare_rx,
            basis_tx: FieldColumns::new(points.len(), counts[0], basis_tx)?,
            basis_rx: FieldColumns::new(points.len(), counts[1], basis_rx)?,
            evidence,
        })
    }
}

fn concatenate(first: &SourceBasis, second: &SourceBasis) -> Result<FieldColumns> {
    let points = first.points();
    let (a, b) = (first.elements(), second.elements());
    let columns = a
        .checked_add(b)
        .ok_or_else(|| invalid("source column count overflows"))?;
    let length = points
        .checked_mul(3)
        .and_then(|n| n.checked_mul(columns))
        .filter(|n| {
            n.checked_mul(16)
                .is_some_and(|bytes| bytes as u64 <= MAX_BANK_BYTES)
        })
        .ok_or_else(|| {
            invalid("Concatenated source columns exceed the dense working-byte bound")
        })?;
    if second.points() != points {
        return Err(invalid(
            "Incident and background fields must contain the same independent complex vector source columns",
        ));
    }
    let mut values = Vec::with_capacity(length);
    for row in 0..points * 3 {
        values.extend_from_slice(&first.data()[row * a..(row + 1) * a]);
        values.extend_from_slice(&second.data()[row * b..(row + 1) * b]);
    }
    FieldColumns::new(points, columns, values)
}

/// Original no-lens branch: exact source fields and bases, no cache use.
fn no_lens(
    spec: &Value,
    beam: &Value,
    points: &[[f64; 3]],
    frequency: f64,
    candidate_id: &str,
    bridge: &Bridge,
) -> Result<DenseFields> {
    let mut step = || bridge.direct();
    let tx = source_fields_with(spec, "tx", beam, points, frequency, &mut step)?;
    let rx = source_fields_with(spec, "rx", beam, points, frequency, &mut step)?;
    let mut basis = |key: &str| -> Result<FieldColumns> {
        let aperture = spec
            .get(key)
            .ok_or_else(|| invalid(format!("spec.{key} must be an aperture object")))?;
        let elements = aperture_elements(aperture)?.len();
        basis_columns(source_basis_range_with(
            aperture,
            points,
            frequency,
            0..elements,
            &mut step,
        )?)
    };
    let basis_tx = basis("tx")?;
    let basis_rx = basis("rx")?;
    Ok(DenseFields {
        bare_tx: tx.clone(),
        bare_rx: rx.clone(),
        tx,
        rx,
        basis_tx,
        basis_rx,
        evidence: json!({"method": METHOD, "candidate_id": candidate_id, "no_lens": true,
                         "physical_geometry_evaluated": true, "native_yee_preparation": false}),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const F: f64 = 63e9;
    const POINTS: [[f64; 3]; 2] = [[0.0, 0.0, 0.012], [0.001, 0.0, 0.02]];

    /// Original `tiny_scene(False, False, "bistatic")` from test_pngf.py.
    fn tiny_scene() -> (Value, Value) {
        let mut spec = crate::planar_contract::presets().unwrap()["default"].clone();
        spec["mode"] = json!("bistatic");
        spec["shared_aperture"] = json!(false);
        spec["frequencies_Hz"] = json!([F]);
        for (side, x) in [("tx", -0.003), ("rx", 0.003)] {
            spec[side]["kind"] = json!("single");
            spec[side]["counts"] = json!([1, 1]);
            spec[side]["transform"]["position_m"][0] = json!(x);
        }
        let lens = &mut spec["lenses"][0];
        lens["size_m"] = json!([0.0006, 0.0006]);
        lens["grid_shape"] = json!([1, 1]);
        lens["transform"]["position_m"] = json!([0.0, 0.0, 0.01]);
        let mut physical = lens.clone();
        physical["thickness_m"] = json!([0.0002]);
        physical["phase_rad"] = json!([0.0]);
        let solver = &mut spec["solver"];
        solver["voxel_size_m"] = json!(1e-4);
        solver["max_voxels"] = json!(384);
        solver["domain_min_m"] = json!([-0.002, -0.002, 0.009]);
        solver["domain_max_m"] = json!([0.002, 0.002, 0.012]);
        let candidate = json!({"id": "physical-a", "lenses": [physical]});
        (spec, candidate)
    }
    fn run(
        evaluator: &mut DenseEvaluator,
        spec: &Value,
        candidate: &Value,
        fresh: bool,
    ) -> Result<DenseFields> {
        let beam = spec["beams"][0].clone();
        evaluator.evaluate_fields(spec, candidate, &POINTS, F, &beam, fresh, &mut || Ok(()))
    }
    fn distance(a: &[[Complex64; 3]], b: &[[Complex64; 3]]) -> f64 {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| (x - y).norm_sqr())
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn reuse_counters_and_fresh_refactorization() {
        let (spec, candidate) = tiny_scene();
        let mut evaluator = DenseEvaluator::new("test-owner", MAX_CACHE_BYTES).unwrap();
        let first = run(&mut evaluator, &spec, &candidate, false).unwrap();
        assert_eq!(first.evidence["voxel_count"], 72);
        assert_eq!(first.evidence["candidate_id"], "physical-a");
        assert!(distance(&first.tx, &first.bare_tx) > 1e-4);
        assert_eq!(first.basis_tx.columns(), 1);
        assert_eq!(first.basis_rx.points(), POINTS.len());
        let c = evaluator.counters();
        assert_eq!(
            (c.operator_builds, c.background_builds, c.factorizations),
            (1, 4, 1)
        );
        let again = run(&mut evaluator, &spec, &candidate, false).unwrap();
        let c = evaluator.counters();
        assert_eq!(
            (
                c.operator_hits,
                c.background_hits,
                c.factor_hits,
                c.factorizations
            ),
            (1, 4, 1, 1)
        );
        assert_eq!(again.evidence["rust_direct_factor"]["factor_reused"], true);
        assert_eq!(again.evidence["source_basis_solution_reused"], false);
        let fresh = run(&mut evaluator, &spec, &candidate, true).unwrap();
        let c = evaluator.counters();
        assert_eq!(
            (
                c.operator_builds,
                c.factorizations,
                c.fresh_refactorizations
            ),
            (1, 2, 1)
        );
        assert_eq!(fresh.evidence["fresh_solution_requested"], true);
        assert_eq!(fresh.evidence["rust_direct_factor"]["factor_reused"], false);
        assert!(
            distance(&fresh.tx, &first.tx)
                <= 1e-13 * distance(&first.tx, &[[Complex64::new(0.0, 0.0); 3]; 2])
        );
        assert!(evaluator.resident_bytes() <= MAX_CACHE_BYTES);
    }

    #[test]
    fn source_change_rebuilds_bases_and_material_change_refactors() {
        let (spec, candidate) = tiny_scene();
        let mut evaluator = DenseEvaluator::default();
        let base = run(&mut evaluator, &spec, &candidate, false).unwrap();
        let mut moved = spec.clone();
        moved["tx"]["transform"]["position_m"][1] = json!(0.0005);
        let shifted = run(&mut evaluator, &moved, &candidate, false).unwrap();
        let c = evaluator.counters();
        assert_eq!(
            (c.operator_builds, c.factorizations, c.factor_hits),
            (1, 1, 1)
        );
        assert_eq!(c.background_builds, 6);
        assert!(distance(&base.tx, &shifted.tx) > 1e-6);
        let mut changed = candidate.clone();
        changed["id"] = json!("physical-b");
        changed["lenses"][0]["material"]["epsilon_r"] = json!(1.5);
        let other = run(&mut evaluator, &spec, &changed, false).unwrap();
        let c = evaluator.counters();
        assert_eq!((c.operator_builds, c.factorizations), (1, 2));
        assert_eq!(other.evidence["candidate_id"], "physical-b");
        assert!(distance(&base.tx, &other.tx) > 1e-6);
    }

    #[test]
    fn rejected_budget_cancellation_and_empty_lens() {
        let (mut spec, candidate) = tiny_scene();
        let mut evaluator = DenseEvaluator::new("owner", 1024).unwrap();
        assert!(DenseEvaluator::new("owner", MAX_CACHE_BYTES + 1).is_err());
        spec["optimization"]["max_memory_mb"] = json!(1);
        let error = run(&mut evaluator, &spec, &candidate, false).unwrap_err();
        assert!(error.message.contains("budget"), "{}", error.message);
        assert_eq!(evaluator.counters(), CacheCounters::default());

        let (spec, candidate) = tiny_scene();
        let beam = spec["beams"][0].clone();
        let calls = Cell::new(0usize);
        let mut stop = || {
            calls.set(calls.get() + 1);
            if calls.get() > 1 {
                Err(ApiError::new(
                    ErrorCode::ResourceUnavailable,
                    "caller deadline",
                ))
            } else {
                Ok(())
            }
        };
        let error = evaluator
            .evaluate_fields(&spec, &candidate, &POINTS, F, &beam, false, &mut stop)
            .unwrap_err();
        assert_eq!(
            error,
            ApiError::new(ErrorCode::ResourceUnavailable, "caller deadline")
        );
        assert_eq!(evaluator.counters().operator_builds, 0);

        let mut empty = candidate.clone();
        empty["lenses"] = json!([]);
        let bare = run(&mut evaluator, &spec, &empty, false).unwrap();
        assert_eq!(bare.evidence["no_lens"], true);
        assert_eq!(bare.tx, bare.bare_tx);
        assert_eq!(bare.basis_rx.columns(), 1);
        assert_eq!(evaluator.counters(), CacheCounters::default());
        assert!(evaluator.resident_bytes() <= 1024);
    }
}
