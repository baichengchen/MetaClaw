//! Uniform-lattice FFT `evaluate_fields` caller and whole-job admission.
//!
//! Port of `preflight_fft`, `_elements`, `_weighted_incident`, `_goal_rows`
//! and `evaluate_fields_fft` from python/metaclaw_solvers/lens/pngf_fft.py,
//! over the accepted `pngf_lattice` representation, the `pngf_fft` core and
//! the existing `planar_weights`/`planar_fields`/`planar_geometry` sources.
//!
//! One call: admission on the summary only (scene `solver.max_voxels`, the
//! bounded domain, observation/goal/source counts and Rust byte terms), then
//! the exact lattice, the six-component spectrum, two weighted Tx/Rx BiCGSTAB
//! solves (receive weights conjugated, `shared_aperture` uses the Tx aperture
//! with the Rx state), streamed exterior fields, and for every goal row (probe
//! exactly equal to a goal point) three adjoint solves that reconstruct the
//! per-element transfer basis `direct - sum_cells y . E_element(cell)`.
//! Source columns are `2 + 3 * goal_rows`. Rows that are not goal rows are
//! not computed; [`GoalBasis`] stores goal rows only and reports the others
//! as not computed (the original NaN rows), so no NaN enters JSON or
//! finite field columns and no `[points, 3, elements]` array is allocated.
//!
//! [`FftEvaluator`] may keep one prepared lattice/spectrum/workspace keyed by
//! exact geometry, tile material, frequency bits and spectrum precision.
//! Solved columns and fields are never reused; `fresh_solution` rebuilds the
//! spectrum. Budgets are this implementation's byte terms, not the Python
//! measured interpreter overhead. Passive dielectric dipoles only: no Yee,
//! HARP, conductor, device or continuum qualification.
use crate::planar_fields::{source_basis_range_with, weighted_source_fields_with};
use crate::planar_geometry::goal_points;
use crate::planar_weights::{aperture_elements, excitation_weights};
use crate::pngf_dense::dense_estimate_bytes;
use crate::pngf_fft::{
    BoundGreen, ENGINE_FFT, FftRequirement, GreenSpectrum, GreenWorkspace, KrylovEvidence,
    MAX_ITERATIONS, METHOD_FFT, ORIGINAL_ENGINE_FFT, RESIDUAL_TOLERANCE, RequirementTerm,
    SpectrumPrecision, adjoint_goal_solve, bicgstab, observation_radius, polarizability,
    streamed_dyadic, uniform_requirement,
};
use crate::pngf_lattice::{
    MAX_PROBES, Permittivity, UniformCandidate, UniformLattice, scene_max_voxels,
    uniform_voxelize_candidate,
};
use metaclaw_contracts::{ApiError, ErrorCode};
use num_complex::Complex64;
use serde::Serialize;
use serde_json::{Value, json};
use std::cell::RefCell;

type Result<T> = std::result::Result<T, ApiError>;

/// Incident-field points per analytical source block (original `SOURCE_CHUNK`).
pub const SOURCE_CHUNK: usize = 2048;
/// `analytical.evaluate` appends 1 goal + 17x17 diagnostic probes per goal point.
pub const DIAGNOSTIC_ROWS_PER_GOAL_POINT: usize = 290;
/// Original FFT-route default `optimization.max_memory_mb`.
pub const DEFAULT_MEMORY_MB: i64 = 512;
const MAX_OWNER_CHARS: usize = 64;
const RECEIVE_CONVENTION: &str = "Reciprocal test excitation uses conjugated receive combiner";
const RESOURCE_ESTIMATE: &str = "Rust allocation classes of this implementation; FFT plan tables estimated; no Python interpreter overhead or measured record bytes";
const LIMITATIONS: [&str; 6] = [
    "Clausius-Mossotti volume discretization requires mesh convergence for each design",
    "No conductor, substrate, wave port, anisotropic or magnetic material support",
    "No native Yee/FDFD or measured lens correlation; E probes only, no H probes",
    "Source model and uncalibrated normalization remain those of the submitted aperture",
    "Iterative solve: equation residual is the declared Krylov tolerance, not a direct factorization",
    "Weighted-column solve: beam weight changes re-solve; per-element bases only at goal rows",
];

fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}
fn zero() -> Complex64 {
    Complex64::new(0.0, 0.0)
}

/// Bridges the caller's fallible check to the core `Fn() -> bool` cancel and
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

/// `int(spec.get("optimization", {}).get("max_memory_mb", 512) * 1024**2)`.
fn memory_budget(spec: &Value) -> Result<u64> {
    let bytes: i128 = match spec
        .get("optimization")
        .and_then(|o| o.get("max_memory_mb"))
    {
        None => i128::from(DEFAULT_MEMORY_MB) * 1_048_576,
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

fn array<'a>(value: &'a Value, key: &str, name: &str) -> Result<&'a Vec<Value>> {
    value
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| invalid(format!("{name} must be a list")))
}

/// Declared observation points: `len(points_m)` when nonempty, else `prod(grid_shape)`.
fn observation_point_count(spec: &Value) -> Result<usize> {
    let observation = spec
        .get("observation")
        .filter(|o| o.is_object())
        .ok_or_else(|| invalid("spec.observation is required"))?;
    if let Some(points) = observation
        .get("points_m")
        .and_then(Value::as_array)
        .filter(|p| !p.is_empty())
    {
        return Ok(points.len());
    }
    let mut total: u64 = 1;
    for n in array(observation, "grid_shape", "observation.grid_shape")? {
        let n = n
            .as_u64()
            .ok_or_else(|| invalid("observation.grid_shape must contain integers"))?;
        total = total
            .checked_mul(n)
            .ok_or_else(|| invalid("observation.grid_shape overflows"))?;
    }
    usize::try_from(total).map_err(|_| invalid("observation.grid_shape overflows"))
}

fn aperture<'a>(spec: &'a Value, key: &str) -> Result<&'a Value> {
    spec.get(key)
        .filter(|a| a.is_object())
        .ok_or_else(|| invalid(format!("spec.{key} must be an aperture object")))
}

/// Exact uniform-route byte terms of one `evaluate_fields` call: the core
/// lattice/spectrum/workspace/Krylov terms plus the evaluator's probe fields,
/// weights, goal-row basis, source-basis blocks and adjoint columns.
pub fn evaluation_requirement(
    cells: usize,
    shape: [usize; 3],
    probes: usize,
    elements: usize,
    goal_rows: usize,
    precision: SpectrumPrecision,
) -> Result<FftRequirement> {
    let base = uniform_requirement(cells, shape, 0, 0, precision)?;
    let (c, p, e, g) = (
        cells as u128,
        probes as u128,
        elements as u128,
        goal_rows as u128,
    );
    let block = c.min(SOURCE_CHUNK as u128);
    let extras: [(&'static str, u128); 8] = [
        ("weighted_column_copy", 3 * c * 16),
        ("probe_fields", 5 * p * 3 * 16),
        ("probe_point_copy", p * 24),
        ("excitation_weights", 2 * e * 16),
        ("goal_basis_rows", 2 * g * 3 * e * 16),
        ("goal_row_index", g * 8),
        ("source_basis_blocks", (block + 1) * 3 * e * 16 + e * 32),
        ("adjoint_goal_columns", 2 * 3 * c * 16),
    ];
    let convert = |v: u128| {
        usize::try_from(v).map_err(|_| {
            ApiError::new(
                ErrorCode::ResourceUnavailable,
                "Uniform-grid byte requirement overflows",
            )
        })
    };
    let mut terms = base.terms.clone();
    let mut extra: u128 = 0;
    for (name, bytes) in extras {
        extra += bytes;
        terms.push(RequirementTerm {
            name,
            bytes: convert(bytes)?,
        });
    }
    let solve = base.solve_phase_bytes as u128 + extra;
    let preparation = base.preparation_phase_bytes as u128;
    Ok(FftRequirement {
        terms,
        preparation_phase_bytes: base.preparation_phase_bytes,
        solve_phase_bytes: convert(solve)?,
        peak_bytes: convert(solve.max(preparation))?,
        padded_points: base.padded_points,
        estimate_kind: RESOURCE_ESTIMATE,
    })
}

/// Original `preflight_fft` result (Python keys; the requirement is Rust's).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FftAdmission {
    pub admissible: bool,
    pub method: &'static str,
    pub voxel_count: usize,
    pub lattice_shape: [usize; 3],
    pub padded_fft_shape: [usize; 3],
    pub selected_pitch_m: [f64; 3],
    pub requested_voxel_size_m: f64,
    pub phase_bound_pitch_m: f64,
    pub pitch_refined_below_request: bool,
    pub observation_count: usize,
    pub source_elements_per_aperture: usize,
    pub solves_per_state: usize,
    pub goal_points: usize,
    pub frequency_count: usize,
    pub beam_count: usize,
    pub scene_max_voxels: usize,
    pub memory_budget_bytes: u64,
    pub requirement: FftRequirement,
    pub whole_job_peak_bytes_estimate: usize,
    pub green_spectrum_dtype: &'static str,
    pub complex_field_bytes_per_state: u64,
    pub factorization_complexity: &'static str,
    pub beam_weight_change_requires_resolve: bool,
    pub range_changes_physical_bank: bool,
    pub native_yee_preparation: bool,
    pub maximum_cell_aspect_ratio: f64,
    pub no_resolution_reduced: bool,
    pub resource_estimate: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Original `preflight_fft`: refuses a non-representable geometry or an
/// over-limit observation request with an error; a representable job over
/// the scene cell cap or byte budget returns `admissible: false` with the
/// exact requirement. Nothing large is allocated; the admitted summary is
/// returned for materialization.
pub fn preflight_fft(
    spec: &Value,
    candidate: &Value,
    observation_count: Option<usize>,
    precision: SpectrumPrecision,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<(FftAdmission, UniformCandidate)> {
    let admitted = uniform_voxelize_candidate(spec, candidate, check)?;
    let memory = memory_budget(spec)?;
    let scene_max = scene_max_voxels(spec)?;
    let beams = array(spec, "beams", "spec.beams")?;
    let mut goal_count = 1usize;
    for (index, beam) in beams.iter().enumerate() {
        let count = goal_points(spec, beam)?.points.len();
        goal_count = if index == 0 {
            count
        } else {
            goal_count.max(count)
        };
    }
    let points = observation_point_count(spec)?;
    if points > MAX_PROBES {
        return Err(invalid(format!(
            "Requested {points} field observations exceed the {MAX_PROBES}-point bounded slice; no points were dropped"
        )));
    }
    let probes = match observation_count {
        Some(count) => count,
        None => goal_count
            .checked_mul(DIAGNOSTIC_ROWS_PER_GOAL_POINT)
            .and_then(|v| v.checked_add(points))
            .unwrap_or(usize::MAX),
    };
    if probes > MAX_PROBES {
        return Err(invalid(format!(
            "Requested {probes} field observations exceed the {MAX_PROBES}-point bounded slice; no points were dropped"
        )));
    }
    let sources = aperture_elements(aperture(spec, "tx")?)?
        .len()
        .max(aperture_elements(aperture(spec, "rx")?)?.len());
    let frequency_count = array(spec, "frequencies_Hz", "frequencies_Hz")?.len();
    let summary = &admitted.summary;
    let requirement = evaluation_requirement(
        summary.count,
        summary.shape,
        probes,
        sources,
        goal_count.min(probes),
        precision,
    )?;
    let mut reasons = Vec::new();
    if summary.count > scene_max {
        reasons.push(format!(
            "{} uniform lattice voxels exceed the scene's declared solver.max_voxels {} (contract range 1-2000)",
            summary.count, scene_max
        ));
    }
    if requirement.peak_bytes as u128 > memory as u128 {
        reasons.push(format!(
            "whole-job requirement {} bytes ({:.1} MiB; Green spectrum {} bytes, solve phase {} bytes, Rust allocation estimate without interpreter overhead) exceeds the scene's optimization.max_memory_mb budget of {} bytes",
            requirement.peak_bytes,
            requirement.peak_bytes as f64 / 1_048_576.0,
            requirement.term("green_spectrum").unwrap_or(0),
            requirement.solve_phase_bytes,
            memory
        ));
    }
    let reason = (!reasons.is_empty()).then(|| {
        format!(
            "Uniform-grid FFT path not admitted: {}. No lens, band, range, resolution or budget was changed.",
            reasons.join("; ")
        )
    });
    let geometry = &admitted.geometry;
    let admission = FftAdmission {
        admissible: reasons.is_empty(),
        method: METHOD_FFT,
        voxel_count: summary.count,
        lattice_shape: summary.shape,
        padded_fft_shape: geometry.padded_fft_shape,
        selected_pitch_m: geometry.selected_pitch_m,
        requested_voxel_size_m: geometry.requested_voxel_size_m,
        phase_bound_pitch_m: geometry.phase_bound_pitch_m,
        pitch_refined_below_request: geometry.pitch_refined_below_request,
        observation_count: probes,
        source_elements_per_aperture: sources,
        solves_per_state: 2 + 3 * goal_count,
        goal_points: goal_count,
        frequency_count,
        beam_count: beams.len(),
        scene_max_voxels: scene_max,
        memory_budget_bytes: memory,
        whole_job_peak_bytes_estimate: requirement.peak_bytes,
        requirement,
        green_spectrum_dtype: precision.dtype(),
        complex_field_bytes_per_state: points as u64 * 3 * 16 * 4,
        factorization_complexity: "matrix-free BiCGSTAB; each matvec 12 FFTs of the padded lattice",
        beam_weight_change_requires_resolve: true,
        range_changes_physical_bank: false,
        native_yee_preparation: false,
        maximum_cell_aspect_ratio: geometry.maximum_cell_aspect_ratio,
        no_resolution_reduced: true,
        resource_estimate: RESOURCE_ESTIMATE,
        reason,
    };
    Ok((admission, admitted))
}

// --------------------------------------------------------------------------- outputs

/// Per-element transfer basis at the exact goal rows only. The logical shape
/// is the original `[points, 3, elements]`; rows that are not goal rows were
/// not computed (NaN in the original) and are reported as `Ok(None)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GoalBasis {
    points: usize,
    elements: usize,
    rows: Vec<usize>,
    values: Vec<Complex64>,
}
impl GoalBasis {
    /// Original logical `[points, 3, elements]`.
    pub fn logical_shape(&self) -> [usize; 3] {
        [self.points, 3, self.elements]
    }
    /// Ascending probe indices with an exact computed basis.
    pub fn computed_rows(&self) -> &[usize] {
        &self.rows
    }
    /// `[computed_rows, 3, elements]` C-order values of the computed rows.
    pub fn values(&self) -> &[Complex64] {
        &self.values
    }
    /// `Err` outside the logical shape, `Ok(None)` for a row not computed.
    pub fn get(&self, point: usize, component: usize, element: usize) -> Result<Option<Complex64>> {
        if point >= self.points || component >= 3 || element >= self.elements {
            return Err(invalid("Goal basis index is outside its logical shape"));
        }
        Ok(self
            .rows
            .binary_search(&point)
            .ok()
            .map(|r| self.values[(r * 3 + component) * self.elements + element]))
    }
    /// One computed row `[3, elements]`, `Ok(None)` when not computed.
    pub fn row(&self, point: usize) -> Result<Option<&[Complex64]>> {
        if point >= self.points {
            return Err(invalid("Goal basis row is outside its logical shape"));
        }
        let width = 3 * self.elements;
        Ok(self
            .rows
            .binary_search(&point)
            .ok()
            .map(|r| &self.values[r * width..(r + 1) * width]))
    }
}

/// Same logical contract as `pngf.evaluate_fields`, from the uniform route.
#[derive(Debug, Clone)]
pub struct FftFields {
    pub tx: Vec<[Complex64; 3]>,
    pub rx: Vec<[Complex64; 3]>,
    pub bare_tx: Vec<[Complex64; 3]>,
    pub bare_rx: Vec<[Complex64; 3]>,
    pub basis_tx: GoalBasis,
    pub basis_rx: GoalBasis,
    pub evidence: Value,
}

/// Observable cumulative counts of one evaluator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct FftCacheCounters {
    pub spectrum_builds: u64,
    pub spectrum_hits: u64,
    pub fresh_rebuilds: u64,
    pub evictions: u64,
    pub krylov_solves: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PreparationKey {
    bits: Vec<u64>,
    integers: Vec<i64>,
    precision: SpectrumPrecision,
}

fn key_of(
    admitted: &UniformCandidate,
    frequency: f64,
    precision: SpectrumPrecision,
) -> PreparationKey {
    let s = &admitted.summary;
    let mut bits = vec![frequency.to_bits()];
    bits.extend(
        s.origin_m
            .iter()
            .chain(&s.pitch_m)
            .chain(s.rotation.iter().flatten())
            .map(|v| v.to_bits()),
    );
    let mut integers: Vec<i64> = s.shape.iter().map(|&v| v as i64).collect();
    integers.extend([s.count as i64, s.tile_count as i64]);
    integers.extend(admitted.low2);
    for tile in &admitted.tiles {
        integers.push(tile.lens_index as i64);
        integers.extend(tile.start2);
        integers.extend(tile.extent);
        bits.extend([
            tile.permittivity.re.to_bits(),
            tile.permittivity.im.to_bits(),
        ]);
    }
    PreparationKey {
        bits,
        integers,
        precision,
    }
}

struct PreparedEntry {
    key: PreparationKey,
    lattice: UniformLattice,
    spectrum: GreenSpectrum,
    workspace: GreenWorkspace,
}
impl PreparedEntry {
    fn bytes(&self) -> usize {
        self.lattice
            .resident_bytes()
            .saturating_add(self.spectrum.nbytes())
            .saturating_add(self.lattice.count().saturating_mul(8))
            .saturating_add(self.workspace.bytes())
    }
}

/// Owner of at most one prepared uniform operator. Sequential (`&mut self`).
pub struct FftEvaluator {
    owner_id: String,
    max_cache_bytes: usize,
    entry: Option<PreparedEntry>,
    counters: FftCacheCounters,
    next_preparation: u64,
}

impl FftEvaluator {
    pub fn new(owner_id: &str, max_cache_bytes: usize) -> Result<Self> {
        if owner_id.is_empty()
            || owner_id.len() > MAX_OWNER_CHARS
            || !owner_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
        {
            return Err(invalid(format!(
                "owner_id must be 1-{MAX_OWNER_CHARS} ASCII identifier characters"
            )));
        }
        Ok(Self {
            owner_id: owner_id.to_string(),
            max_cache_bytes,
            entry: None,
            counters: FftCacheCounters::default(),
            next_preparation: 0,
        })
    }
    pub fn counters(&self) -> FftCacheCounters {
        self.counters
    }
    pub fn resident_bytes(&self) -> usize {
        self.entry.as_ref().map_or(0, PreparedEntry::bytes)
    }
    pub fn clear(&mut self) {
        if self.entry.take().is_some() {
            self.counters.evictions += 1;
        }
    }

    /// Original `evaluate_fields_fft`. `check` is called at every cancellation
    /// point and its own error is returned unchanged. Every call solves both
    /// weighted columns and every adjoint column fresh.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_fields(
        &mut self,
        spec: &Value,
        candidate: &Value,
        points: &[[f64; 3]],
        frequency: f64,
        beam: &Value,
        fresh_solution: bool,
        precision: SpectrumPrecision,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<FftFields> {
        let bridge = Bridge::new(check);
        bridge.direct()?;
        if !points.iter().flatten().all(|v| v.is_finite()) {
            return Err(invalid("All solver inputs must be finite"));
        }
        if !beam.is_object() {
            return Err(invalid("beam must be a lens beam object"));
        }
        let candidate_id = candidate
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("candidate.id must be a string"))?
            .to_string();
        let mut step = || bridge.direct();
        let (admission, admitted) =
            preflight_fft(spec, candidate, Some(points.len()), precision, &mut step)?;
        if !admission.admissible {
            return Err(invalid(admission.reason.clone().unwrap_or_default()));
        }
        let memory = usize::try_from(admission.memory_budget_bytes).unwrap_or(usize::MAX);
        let key = key_of(&admitted, frequency, precision);
        let cancel = || bridge.cancelled();
        let (mut entry, operator_reused) = match self.entry.take() {
            Some(entry) if entry.key == key && !fresh_solution => {
                self.counters.spectrum_hits += 1;
                (entry, true)
            }
            previous => {
                if previous.is_some() {
                    self.counters.evictions += 1;
                }
                drop(previous);
                if fresh_solution {
                    self.counters.fresh_rebuilds += 1;
                }
                self.next_preparation += 1;
                let lattice_id = format!("{}-lattice-{}", self.owner_id, self.next_preparation);
                let preparation_id =
                    format!("{}-spectrum-{}", self.owner_id, self.next_preparation);
                bridge.direct()?;
                let lattice =
                    admitted.materialize(&lattice_id, admission.scene_max_voxels, &mut step)?;
                let spectrum = GreenSpectrum::prepare(
                    &lattice,
                    frequency,
                    precision,
                    &preparation_id,
                    memory,
                    &cancel,
                )
                .map_err(|e| bridge.restore(e))?;
                let workspace = GreenWorkspace::new(&spectrum, memory)?;
                self.counters.spectrum_builds += 1;
                (
                    PreparedEntry {
                        key,
                        lattice,
                        spectrum,
                        workspace,
                    },
                    false,
                )
            }
        };
        let context = Context {
            spec,
            beam,
            points,
            frequency,
            candidate_id: &candidate_id,
            fresh_solution,
            operator_reused,
            precision,
            memory,
            bridge: &bridge,
        };
        let mut solves = 0u64;
        let result = run(
            &context,
            &mut entry,
            &admission,
            &admitted,
            self.counters,
            &mut solves,
        );
        self.counters.krylov_solves += solves;
        let fields = result?;
        if entry.bytes() <= self.max_cache_bytes {
            self.entry = Some(entry);
        }
        Ok(fields)
    }
}

struct Context<'a, 'c> {
    spec: &'a Value,
    beam: &'a Value,
    points: &'a [[f64; 3]],
    frequency: f64,
    candidate_id: &'a str,
    fresh_solution: bool,
    operator_reused: bool,
    precision: SpectrumPrecision,
    memory: usize,
    bridge: &'a Bridge<'c>,
}

struct Side<'a> {
    aperture: &'a Value,
    elements: usize,
    weights: Vec<Complex64>,
    total: Vec<[Complex64; 3]>,
    bare: Vec<[Complex64; 3]>,
    krylov: KrylovEvidence,
}

fn run(
    context: &Context,
    entry: &mut PreparedEntry,
    admission: &FftAdmission,
    admitted: &UniformCandidate,
    counters: FftCacheCounters,
    solves: &mut u64,
) -> Result<FftFields> {
    let Context {
        spec,
        beam,
        points,
        frequency,
        bridge,
        ..
    } = *context;
    let PreparedEntry {
        lattice,
        spectrum,
        workspace,
        ..
    } = entry;
    let lattice: &UniformLattice = lattice;
    let spectrum: &GreenSpectrum = spectrum;
    let cancel = || bridge.cancelled();
    let mut step = || bridge.direct();
    let polar = polarizability(
        lattice,
        &Permittivity::PerCell(lattice.permittivity().to_vec()),
        frequency,
    )?;
    let radius = observation_radius(lattice);
    let reference = reference_frequency(spec)?;
    let shared = truthy(spec.get("shared_aperture"));
    let mut green = BoundGreen::new(spectrum, lattice, workspace)?;
    let mut sides: Vec<Side> = Vec::with_capacity(2);
    for side in ["tx", "rx"] {
        let source = aperture(spec, if side == "rx" && shared { "tx" } else { side })?;
        let state = beam
            .get(side)
            .filter(|s| s.is_object())
            .ok_or_else(|| invalid(format!("beam.{side} must be an excitation object")))?;
        let weights = excitation_weights(source, state, frequency, reference, side == "rx")?;
        let elements = weights.len();
        let bare = weighted_source_fields_with(source, points, frequency, &weights, &mut step)?;
        let incident = weighted_source_fields_with(
            source,
            lattice.positions_m(),
            frequency,
            &weights,
            &mut step,
        )?;
        let column: Vec<Complex64> = incident.iter().flatten().copied().collect();
        drop(incident);
        let (x, krylov) = bicgstab(
            &mut green,
            &polar.alpha,
            &column,
            RESIDUAL_TOLERANCE,
            MAX_ITERATIONS,
            &cancel,
        )
        .map_err(|e| bridge.restore(e))?;
        *solves += 1;
        drop(column);
        let scattered = streamed_dyadic(
            points,
            lattice.positions_m(),
            &x,
            frequency,
            Some(radius),
            &cancel,
            "during exterior observations",
        )
        .map_err(|e| bridge.restore(e))?;
        let total = bare
            .iter()
            .zip(&scattered)
            .map(|(b, s)| [b[0] + s[0], b[1] + s[1], b[2] + s[2]])
            .collect();
        sides.push(Side {
            aperture: source,
            elements,
            weights,
            total,
            bare,
            krylov,
        });
    }
    // Exact per-element transfer bases at the goal rows through adjoint solves.
    let goals = goal_points(spec, beam)?.points;
    let rows: Vec<usize> = points
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            goals
                .iter()
                .any(|g| p[0] == g[0] && p[1] == g[1] && p[2] == g[2])
        })
        .map(|(index, _)| index)
        .collect();
    let elements = sides.iter().map(|s| s.elements).max().unwrap_or(0);
    let requirement = evaluation_requirement(
        lattice.count(),
        lattice.shape(),
        points.len(),
        elements,
        rows.len(),
        context.precision,
    )?;
    requirement.admit(context.memory)?;
    let mut values: Vec<Vec<Complex64>> = sides
        .iter()
        .map(|s| vec![zero(); rows.len() * 3 * s.elements])
        .collect();
    let mut adjoint = Vec::with_capacity(3 * rows.len());
    for (r, &row) in rows.iter().enumerate() {
        for component in 0..3 {
            let (y, info) = adjoint_goal_solve(
                lattice,
                &mut green,
                &polar,
                frequency,
                points[row],
                component,
                &cancel,
            )
            .map_err(|e| bridge.restore(e))?;
            *solves += 1;
            adjoint.push(info);
            for (s, side) in sides.iter().enumerate() {
                let e = side.elements;
                let direct = source_basis_range_with(
                    side.aperture,
                    &points[row..row + 1],
                    frequency,
                    0..e,
                    &mut step,
                )?;
                let mut scattered = vec![zero(); e];
                for (block, cells) in lattice.positions_m().chunks(SOURCE_CHUNK).enumerate() {
                    bridge.direct()?;
                    let chunk =
                        source_basis_range_with(side.aperture, cells, frequency, 0..e, &mut step)?;
                    let data = chunk.data();
                    let mut sum = vec![zero(); e];
                    for c in 0..cells.len() {
                        let cell = block * SOURCE_CHUNK + c;
                        for i in 0..3 {
                            let weight = y[3 * cell + i];
                            let row_values = &data[(c * 3 + i) * e..(c * 3 + i + 1) * e];
                            for (acc, value) in sum.iter_mut().zip(row_values) {
                                *acc += weight * value;
                            }
                        }
                    }
                    for (acc, value) in scattered.iter_mut().zip(&sum) {
                        *acc -= value;
                    }
                }
                let start = (r * 3 + component) * e;
                for t in 0..e {
                    let d = direct
                        .get(0, component, t)
                        .ok_or_else(|| invalid("Source basis shape mismatch"))?;
                    values[s][start + t] = d + scattered[t];
                }
            }
        }
    }
    if !values
        .iter()
        .flatten()
        .all(|z| z.re.is_finite() && z.im.is_finite())
        || !sides.iter().all(|s| {
            s.total
                .iter()
                .flatten()
                .all(|z| z.re.is_finite() && z.im.is_finite())
        })
    {
        return Err(ApiError::new(
            ErrorCode::NativeFailure,
            "Uniform-grid PNGF fields are not finite; no result is returned",
        ));
    }
    let equation_residual = sides
        .iter()
        .map(|s| s.krylov.true_residual)
        .chain(adjoint.iter().map(|k| k.true_residual))
        .fold(f64::NEG_INFINITY, f64::max);
    let mut evidence = json!({
        "method": METHOD_FFT,
        "candidate_id": context.candidate_id,
        "preparation_id": spectrum.preparation_id(),
        "lattice_id": lattice.lattice_id(),
        "phase_convention": "exp(+j omega t)",
        "engine": ENGINE_FFT,
        "original_engine": ORIGINAL_ENGINE_FFT,
        "preparation": "lens-specific vacuum electric dyadic on a uniform lattice, six FFT components; no antenna-bank reuse",
        "boundary": "outgoing vacuum Green function, no truncated exterior mesh",
        "voxel_count": lattice.count(),
        "active_voxel_count": polar.active_count,
        "source_columns": 2 + 3 * rows.len(),
        "weighted_excitation_columns": ["tx", "rx"],
        "adjoint_goal_columns": 3 * rows.len(),
        "frequency_Hz": frequency,
        "equation_residual": equation_residual,
        "equation_scale": polar.equation_scale,
        "krylov": {"tx": sides[0].krylov, "rx": sides[1].krylov, "adjoint": adjoint},
        "green_spectrum_dtype": spectrum.precision().dtype(),
        "green_spectrum_bytes": spectrum.nbytes(),
        "estimated_dense_bytes": dense_estimate_bytes(lattice.count()),
        "whole_job_peak_bytes_estimate": requirement.peak_bytes,
        "working_requirement": requirement,
        "maximum_material_cell_phase": polar.maximum_material_cell_phase,
    });
    let output_evidence = json!({
        "observation_operator_reused": false,
        "observation_operator_streamed": true,
        "native_yee_preparation": false,
        "source_basis_solution_reused": false,
        "operator_reused": context.operator_reused,
        "fresh_solution_requested": context.fresh_solution,
        "beam_weight_change_requires_resolve": true,
        "goal_rows_with_exact_basis": rows,
        "basis_rows_not_computed_are_nan": true,
        "basis_storage": "goal rows only; rows not computed are absent from GoalBasis (original NaN rows)",
        "physical_geometry_evaluated": true,
        "continuum_validated": false,
        "limitations": LIMITATIONS,
        "cache": counters,
        "preflight": admission,
        "voxel_geometry": admitted.geometry,
        "all_physical_lenses_interact_with_both_apertures": true,
        "receive_convention": RECEIVE_CONVENTION,
        "excitation_weight_count": [sides[0].weights.len(), sides[1].weights.len()],
    });
    evidence
        .as_object_mut()
        .unwrap()
        .extend(output_evidence.as_object().unwrap().clone());
    let mut values = values.into_iter();
    let mut basis = |side: &Side| GoalBasis {
        points: points.len(),
        elements: side.elements,
        rows: rows.clone(),
        values: values.next().unwrap_or_default(),
    };
    let basis_tx = basis(&sides[0]);
    let basis_rx = basis(&sides[1]);
    let mut sides = sides.into_iter();
    let (tx, rx) = match (sides.next(), sides.next()) {
        (Some(tx), Some(rx)) => (tx, rx),
        _ => return Err(invalid("Both apertures must be evaluated")),
    };
    Ok(FftFields {
        tx: tx.total,
        rx: rx.total,
        bare_tx: tx.bare,
        bare_rx: rx.bare,
        basis_tx,
        basis_rx,
        evidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn ok() -> Result<()> {
        Ok(())
    }
    fn aperture_json(x: f64) -> Value {
        json!({"kind": "ula", "counts": [2, 1], "pitch_m": [0.0025, 0.0025],
               "transform": {"position_m": [x, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0]},
               "polarization": [1.0, 0.0, 0.0], "element_model": "isotropic_scalar", "response": [1.0, 0.0]})
    }
    fn state(kind: &str) -> Value {
        match kind {
            "focus" => {
                json!({"kind": "focus", "focus_m": [0.0, 0.0, 0.02], "phase_model": "fixed_phase", "taper": "uniform", "phase_bits": 0})
            }
            _ => {
                json!({"kind": "explicit", "weights": [[1.0, 0.0], [0.3, -0.4]], "phase_model": "fixed_phase", "taper": "uniform", "phase_bits": 0})
            }
        }
    }
    /// One two-source scene: a 4x4x2-cell dielectric tile 1 cm above the apertures.
    fn scene() -> (Value, Value, Value) {
        let beam = json!({"tx": state("focus"), "rx": state("explicit"),
                          "goal": {"kind": "finite_focus", "points_m": [[0.0, 0.0, 0.02]], "weights": [1.0]}});
        let spec = json!({
            "frequencies_Hz": [63e9], "reference_frequency_Hz": 63e9, "shared_aperture": false,
            "tx": aperture_json(0.0), "rx": aperture_json(0.001), "beams": [beam.clone()],
            "observation": {"grid_shape": [2, 2]}, "optimization": {"max_memory_mb": 64},
            "solver": {"voxel_size_m": 1e-4, "max_voxels": 2000,
                       "domain_min_m": [-0.004, -0.004, 0.009], "domain_max_m": [0.004, 0.004, 0.012]}
        });
        let candidate = json!({"id": "fft-two-source", "lenses": [{
            "id": "lens-a", "family": "dielectric_thickness", "interaction": "transmissive",
            "material": {"epsilon_r": 2.57, "loss_tangent": 0.015},
            "transform": {"position_m": [0.0, 0.0, 0.01], "rotation_deg": [0.0, 0.0, 0.0]},
            "grid_shape": [1, 1], "size_m": [4e-4, 4e-4], "thickness_m": [2e-4], "thickness_step_m": 1e-4
        }]});
        (spec, candidate, beam)
    }
    const PROBES: [[f64; 3]; 2] = [[0.001, 0.0, 0.02], [0.0, 0.0, 0.02]];

    fn evaluate(
        evaluator: &mut FftEvaluator,
        spec: &Value,
        candidate: &Value,
        beam: &Value,
        fresh: bool,
    ) -> Result<FftFields> {
        evaluator.evaluate_fields(
            spec,
            candidate,
            &PROBES,
            63e9,
            beam,
            fresh,
            SpectrumPrecision::Complex128,
            &mut ok,
        )
    }

    #[test]
    fn two_source_scene_reconstructs_goal_columns_and_reports_residuals() {
        let (spec, candidate, beam) = scene();
        let mut evaluator = FftEvaluator::new("fft-test", 64 << 20).unwrap();
        let fields = evaluate(&mut evaluator, &spec, &candidate, &beam, false).unwrap();
        let evidence = &fields.evidence;
        assert_eq!(evidence["method"], METHOD_FFT);
        assert_eq!(evidence["candidate_id"], "fft-two-source");
        assert_eq!(evidence["voxel_count"], 32);
        assert_eq!(evidence["goal_rows_with_exact_basis"], json!([1]));
        assert_eq!(evidence["source_columns"], 5);
        assert!(evidence["equation_residual"].as_f64().unwrap() <= 1e-10);
        assert_eq!(evidence["krylov"]["adjoint"].as_array().unwrap().len(), 3);
        // Bare fields are the exact streamed weighted sources.
        let tx_weights =
            excitation_weights(&spec["tx"], &beam["tx"], 63e9, Some(63e9), false).unwrap();
        let rx_weights =
            excitation_weights(&spec["rx"], &beam["rx"], 63e9, Some(63e9), true).unwrap();
        let bare =
            weighted_source_fields_with(&spec["tx"], &PROBES, 63e9, &tx_weights, &mut ok).unwrap();
        assert_eq!(fields.bare_tx, bare);
        assert!(
            fields
                .tx
                .iter()
                .zip(&fields.bare_tx)
                .any(|(t, b)| (t[0] - b[0]).norm() > 0.0)
        );
        // Not-computed rows are typed, never NaN; the goal row reconstructs both weighted columns.
        assert_eq!(fields.basis_tx.get(0, 0, 0).unwrap(), None);
        assert!(fields.basis_tx.get(2, 0, 0).is_err());
        assert_eq!(fields.basis_tx.logical_shape(), [2, 3, 2]);
        for (basis, weights, total) in [
            (&fields.basis_tx, &tx_weights, &fields.tx),
            (&fields.basis_rx, &rx_weights, &fields.rx),
        ] {
            let scale = total[1].iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            for component in 0..3 {
                let combined: Complex64 = (0..2)
                    .map(|t| basis.get(1, component, t).unwrap().unwrap() * weights[t])
                    .sum();
                let expected = total[1][component];
                assert!(
                    (combined - expected).norm() <= 1e-8 * scale,
                    "{component}: {combined} {expected}"
                );
            }
        }
        // Receive weights are conjugated explicit weights.
        assert!((rx_weights[1].im - 0.4 / (1.0f64 + 0.25).sqrt()).abs() < 1e-15);
    }

    #[test]
    fn pose_shared_aperture_and_no_goal_rows() {
        let (mut spec, mut candidate, beam) = scene();
        candidate["lenses"][0]["transform"]["rotation_deg"] = json!([0.0, 0.0, 30.0]);
        spec["shared_aperture"] = json!(true);
        let mut evaluator = FftEvaluator::new("fft-pose", 64 << 20).unwrap();
        let fields = evaluate(&mut evaluator, &spec, &candidate, &beam, false).unwrap();
        assert_eq!(
            fields.evidence["voxel_geometry"]["rotation_deg"],
            json!([0.0, 0.0, 30.0])
        );
        let rx_weights =
            excitation_weights(&spec["tx"], &beam["rx"], 63e9, Some(63e9), true).unwrap();
        let bare =
            weighted_source_fields_with(&spec["tx"], &PROBES, 63e9, &rx_weights, &mut ok).unwrap();
        assert_eq!(
            fields.bare_rx, bare,
            "shared aperture uses the Tx elements with the Rx state"
        );
        let off_goal = [[0.001, 0.0, 0.02]];
        let fields = evaluator
            .evaluate_fields(
                &spec,
                &candidate,
                &off_goal,
                63e9,
                &beam,
                false,
                SpectrumPrecision::Complex128,
                &mut ok,
            )
            .unwrap();
        assert!(fields.basis_tx.computed_rows().is_empty() && fields.basis_tx.values().is_empty());
        assert_eq!(fields.evidence["source_columns"], 2);
    }

    #[test]
    fn budget_cell_cap_vacuum_and_observation_refusals() {
        let (mut spec, candidate, beam) = scene();
        spec["optimization"]["max_memory_mb"] = json!(0.01);
        let (admission, _) = preflight_fft(
            &spec,
            &candidate,
            Some(2),
            SpectrumPrecision::Complex128,
            &mut ok,
        )
        .unwrap();
        assert!(!admission.admissible);
        let reason = admission.reason.clone().unwrap();
        assert!(
            reason.contains("whole-job requirement")
                && reason.contains(&admission.requirement.peak_bytes.to_string())
        );
        let mut evaluator = FftEvaluator::new("fft-budget", 64 << 20).unwrap();
        assert!(
            evaluate(&mut evaluator, &spec, &candidate, &beam, false)
                .unwrap_err()
                .message
                .contains("not admitted")
        );
        let (mut spec, candidate, beam) = scene();
        spec["solver"]["max_voxels"] = json!(30);
        let (admission, _) = preflight_fft(
            &spec,
            &candidate,
            None,
            SpectrumPrecision::Complex128,
            &mut ok,
        )
        .unwrap();
        assert!(
            admission.reason.unwrap().contains("solver.max_voxels 30")
                && admission.voxel_count == 32
        );
        assert_eq!(admission.observation_count, 4 + 290);
        let (spec, mut candidate, beam2) = scene();
        candidate["lenses"][0]["material"] = json!({"epsilon_r": 1.0, "loss_tangent": 0.0});
        let error = evaluate(&mut evaluator, &spec, &candidate, &beam2, false).unwrap_err();
        assert_eq!(
            error.code,
            ErrorCode::NativeFailure,
            "all-vacuum cells keep the original breakdown refusal"
        );
        let too_many = vec![[0.0, 0.0, 0.03]; MAX_PROBES + 1];
        let (spec, candidate, _) = scene();
        assert!(
            evaluator
                .evaluate_fields(
                    &spec,
                    &candidate,
                    &too_many,
                    63e9,
                    &beam,
                    false,
                    SpectrumPrecision::Complex128,
                    &mut ok
                )
                .is_err()
        );
        let inside = [[0.0, 0.0, 0.01005]];
        assert!(
            evaluator
                .evaluate_fields(
                    &spec,
                    &candidate,
                    &inside,
                    63e9,
                    &beam,
                    false,
                    SpectrumPrecision::Complex128,
                    &mut ok
                )
                .unwrap_err()
                .message
                .contains("intersect volume cells")
        );
    }

    #[test]
    fn cancellation_returns_owner_error_and_cache_binding_is_exact() {
        let (spec, candidate, beam) = scene();
        let mut evaluator = FftEvaluator::new("fft-cache", 64 << 20).unwrap();
        let calls = Cell::new(0usize);
        let mut later = || {
            calls.set(calls.get() + 1);
            if calls.get() > 60 {
                Err(ApiError::invalid("owner_cancel"))
            } else {
                Ok(())
            }
        };
        let error = evaluator
            .evaluate_fields(
                &spec,
                &candidate,
                &PROBES,
                63e9,
                &beam,
                false,
                SpectrumPrecision::Complex128,
                &mut later,
            )
            .unwrap_err();
        assert_eq!(error.message, "owner_cancel");
        let first = evaluate(&mut evaluator, &spec, &candidate, &beam, false).unwrap();
        let builds = evaluator.counters().spectrum_builds;
        let second = evaluate(&mut evaluator, &spec, &candidate, &beam, false).unwrap();
        assert_eq!(evaluator.counters().spectrum_builds, builds);
        assert_eq!(evaluator.counters().spectrum_hits, 1);
        assert_eq!(second.evidence["operator_reused"], true);
        assert_eq!(
            first.tx, second.tx,
            "fresh solves on the same operator are deterministic"
        );
        evaluate(&mut evaluator, &spec, &candidate, &beam, true).unwrap();
        assert_eq!(evaluator.counters().fresh_rebuilds, 1);
        let mut changed = candidate.clone();
        changed["lenses"][0]["material"]["epsilon_r"] = json!(2.0);
        let other = evaluate(&mut evaluator, &spec, &changed, &beam, false).unwrap();
        assert_eq!(
            other.evidence["operator_reused"], false,
            "material change rebinds the lattice"
        );
        assert_ne!(other.tx, first.tx);
        let before = evaluator.counters().spectrum_builds;
        evaluator
            .evaluate_fields(
                &spec,
                &changed,
                &PROBES,
                62e9,
                &beam,
                false,
                SpectrumPrecision::Complex128,
                &mut ok,
            )
            .unwrap();
        assert_eq!(
            evaluator.counters().spectrum_builds,
            before + 1,
            "frequency is part of the binding"
        );
        assert!(evaluator.counters().krylov_solves >= 4 * 5);
    }
}
