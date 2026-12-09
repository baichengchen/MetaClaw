//! Exact ideal-PEC tile toggles on one prepared harmonic operator (`pec_toggle_bank`).
//!
//! A candidate makes the design edges S PEC; eliminating them is the
//! constrained problem A0 e + U_S lam = b, U_S^T e = 0. With X = A0^-1 U (U = all
//! design edges) prepared once: G_SS lam = z0_S, V = v0 - h_S lam, S11 = 2 V - 1,
//! where G = U^T X, z0 = U^T x0, h = cos(theta/2) g^T X. No penalty or surrogate
//! conductivity is involved. Agreement with a fresh sparse solve checks the
//! algebra only; one bank answers one frequency. The scene side
//! (`with_support_material`, `compile_metamaterial`, `operator_context`,
//! `tile_unknowns`, `fresh_port_voltage`, `check_candidate`) runs on the Rust
//! scene route and its exact lowering ([`crate::scene::CatalogueSupport`]).
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use serde_json::{Value, json};

use super::dense::{DMat, Trans, lu_factor_threads};
use super::factor::{Factor, FactorOptions, SparseLu, StaticPivoting};
use super::operator::{CompiledMesh, DiscreteOperator, OperatorContext};
use super::sparse::{norm2, rc};
use super::{C64, EditError, ToggleRefusal};

pub const SCHEMA: &str = "metaclaw.harp-pec-toggle-bank/1";
pub const MAX_BACKWARD_ERROR: f64 = 1e-10;
pub const MAX_CANCELLATION: f64 = 1e8;

#[derive(Clone, Debug)]
pub struct PecToggleBank {
    pub frequency_hz: f64,
    /// Reduced unknown index of each union position.
    pub union: Vec<usize>,
    /// Tile id -> union positions.
    pub slots: BTreeMap<String, Vec<usize>>,
    pub g: DMat,
    pub z0: Vec<C64>,
    pub h: Vec<C64>,
    pub v0: C64,
    pub meta: Value,
    pub last_diagnostics: Value,
    /// Threads for each candidate's k x k extraction, blocked LU and residual
    /// check (1 after `prepare`/`load`). Every value gives bitwise the same
    /// voltages and diagnostics ([`super::dense`]); only the time changes.
    pub lu_threads: usize,
}

fn vector_norm1(v: &[C64]) -> f64 {
    v.iter().map(|x| x.norm()).sum()
}

impl PecToggleBank {
    pub fn positions(&self, tile_ids: &[&str]) -> Result<Vec<usize>, EditError> {
        let mut all = Vec::new();
        for t in tile_ids {
            let slot = self
                .slots
                .get(*t)
                .ok_or_else(|| EditError::pec_bank(format!("unknown design tile {t:?}")))?;
            all.extend_from_slice(slot);
        }
        all.sort_unstable();
        all.dedup();
        Ok(all)
    }

    /// One candidate through `&self` (no bank mutation): the voltage or its
    /// typed refusal, and the diagnostics `port_voltage` would record (`None`
    /// exactly where `port_voltage` leaves `last_diagnostics` unchanged: an
    /// unknown tile or a singular system).
    pub fn evaluate(
        &self,
        tile_ids: &[&str],
    ) -> (Result<C64, EditError>, Option<ToggleDiagnostics>) {
        let s = match self.positions(tile_ids) {
            Ok(s) => s,
            Err(e) => return (Err(e.with_refusal(ToggleRefusal::UnknownTile)), None),
        };
        if s.is_empty() {
            let d = ToggleDiagnostics {
                constraints: 0,
                backward_error: 0.,
                cancellation: 1.,
            };
            return (Ok(self.v0), Some(d));
        }
        let k = s.len();
        let threads = self.lu_threads.max(1);
        let a: DMat = self.g.principal(&s, threads);
        let rhs: Vec<C64> = s.iter().map(|&i| self.z0[i]).collect();
        let lu = lu_factor_threads(&a, threads);
        if lu.singular {
            let e = EditError::pec_bank("candidate refused: singular constraint system")
                .with_refusal(ToggleRefusal::Singular);
            return (Err(e), None);
        }
        let lam = lu.solve(&rhs, Trans::N);
        drop(lu);
        let correction: C64 = s.iter().zip(&lam).map(|(&i, l)| self.h[i] * l).sum();
        let voltage = self.v0 - correction;
        let scale = a.norm1_threads(threads) * vector_norm1(&lam) + vector_norm1(&rhs);
        let al = a.matvec_threads(&lam, threads);
        let residual: Vec<C64> = al.iter().zip(&rhs).map(|(x, y)| x - y).collect();
        let backward = if scale != 0. {
            vector_norm1(&residual) / scale
        } else {
            0.
        };
        let cancellation =
            self.v0.norm().max(correction.norm()) / voltage.norm().max(f64::MIN_POSITIVE);
        let d = ToggleDiagnostics {
            constraints: k,
            backward_error: backward,
            cancellation,
        };
        let reason = if !(voltage.re.is_finite() && voltage.im.is_finite()) {
            Some(ToggleRefusal::NonFinite)
        } else if backward > MAX_BACKWARD_ERROR {
            Some(ToggleRefusal::BackwardError)
        } else if cancellation > MAX_CANCELLATION {
            Some(ToggleRefusal::Cancellation)
        } else {
            None
        };
        if let Some(reason) = reason {
            let e = EditError::pec_bank(format!("candidate refused: {}", d.to_json()))
                .with_refusal(reason);
            return (Err(e), Some(d));
        }
        (Ok(voltage), Some(d))
    }

    /// Port voltage of the candidate with `tile_ids` made PEC; refused on large backward error or cancellation.
    pub fn port_voltage(&mut self, tile_ids: &[&str]) -> Result<C64, EditError> {
        let (result, diagnostics) = self.evaluate(tile_ids);
        if let Some(d) = diagnostics {
            self.last_diagnostics = d.to_json();
        }
        result
    }

    pub fn s11(&mut self, tile_ids: &[&str]) -> Result<C64, EditError> {
        Ok(rc(2., self.port_voltage(tile_ids)?) - C64::new(1., 0.))
    }

    /// `port_voltage` through `&self`, for concurrent evaluation without a
    /// lock on the bank; bitwise the same voltage and refusal.
    pub fn port_voltage_shared(
        &self,
        tile_ids: &[&str],
    ) -> Result<(C64, ToggleDiagnostics), EditError> {
        let (result, diagnostics) = self.evaluate(tile_ids);
        let v = result?;
        Ok((
            v,
            diagnostics.expect("an accepted candidate has diagnostics"),
        ))
    }

    /// `s11` through `&self`; bitwise equal to [`Self::s11`].
    pub fn s11_shared(&self, tile_ids: &[&str]) -> Result<(C64, ToggleDiagnostics), EditError> {
        let (v, d) = self.port_voltage_shared(tile_ids)?;
        Ok((rc(2., v) - C64::new(1., 0.), d))
    }

    /// Compact identity of this bank for persistence; `scene_identity` is the
    /// canonical request text (compared as text, not hashed). For a scene bank
    /// use [`scene_identity_text`] (scene, all-off candidate and settings), so
    /// settings that change the operator (dt_scale, CPML) are bound too. The
    /// operator clock (`dt_s`, `theta`) and unknown count come from `meta`; a
    /// bank whose meta lacks them has no identity (`InvalidArgument`).
    pub fn identity(&self, scene_identity: &str) -> Result<BankIdentity, EditError> {
        let absent = |key: &str| {
            pec(format!("toggle bank meta has no {key}; it has no identity"))
                .with_refusal(ToggleRefusal::InvalidArgument)
        };
        Ok(BankIdentity {
            schema: IDENTITY_SCHEMA.to_string(),
            operator_revision: OPERATOR_REVISION.to_string(),
            scene_identity: scene_identity.to_string(),
            frequency_hz: self.frequency_hz,
            dt_s: self.meta["dt_s"].as_f64().ok_or_else(|| absent("dt_s"))?,
            theta: self.meta["theta"].as_f64().ok_or_else(|| absent("theta"))?,
            tile_ids: self.slots.keys().cloned().collect(),
            unknowns: self.meta["unknowns"]
                .as_u64()
                .ok_or_else(|| absent("unknowns"))? as usize,
        })
    }
}

/// Diagnostics of one evaluated candidate (`last_diagnostics` as a struct).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToggleDiagnostics {
    pub constraints: usize,
    pub backward_error: f64,
    pub cancellation: f64,
}

impl ToggleDiagnostics {
    /// The exact `last_diagnostics` JSON of `port_voltage`.
    pub fn to_json(&self) -> Value {
        json!({"constraints": self.constraints, "backward_error": self.backward_error,
               "cancellation": self.cancellation})
    }
}

/// Schema of the saved toggle-bank identity record. Version 2 adds the
/// operator revision and the operator clock (`dt_s`, `theta`); a record with
/// another schema is refused as `IdentityMismatch("schema")`.
pub const IDENTITY_SCHEMA: &str = "metaclaw.harp-pec-toggle-bank-identity/2";

/// Revision of the code that turns a request into the bank's operator
/// (scene lowering, harmonic assembly, port lift, response reductions). Bump
/// it whenever that code changes results, so banks persisted by an earlier
/// runtime are refused instead of served.
pub const OPERATOR_REVISION: &str = "metaclaw-harp.copper_edit.toggle-operator/2";

/// Compact identity saved beside a toggle bank (`save_with_identity`) and
/// checked by `load_checked`. No hashes: the scene identity is canonical
/// request text, compared exactly; floats are compared bitwise.
#[derive(Clone, Debug, PartialEq)]
pub struct BankIdentity {
    pub schema: String,
    /// [`OPERATOR_REVISION`] of the runtime that prepared the bank.
    pub operator_revision: String,
    /// Canonical request text ([`scene_identity_text`] for scene banks).
    pub scene_identity: String,
    pub frequency_hz: f64,
    /// Time step and harmonic angle of the discrete operator.
    pub dt_s: f64,
    pub theta: f64,
    /// Sorted design tile ids.
    pub tile_ids: Vec<String>,
    pub unknowns: usize,
}

impl BankIdentity {
    pub fn to_json(&self) -> Value {
        json!({"schema": self.schema, "operator_revision": self.operator_revision,
               "scene_identity": self.scene_identity,
               "frequency_hz": self.frequency_hz, "dt_s": self.dt_s, "theta": self.theta,
               "tile_ids": self.tile_ids, "unknowns": self.unknowns})
    }

    pub fn from_json(value: &Value) -> Option<Self> {
        Some(Self {
            schema: value["schema"].as_str()?.to_string(),
            operator_revision: value["operator_revision"].as_str()?.to_string(),
            scene_identity: value["scene_identity"].as_str()?.to_string(),
            frequency_hz: value["frequency_hz"].as_f64()?,
            dt_s: value["dt_s"].as_f64()?,
            theta: value["theta"].as_f64()?,
            tile_ids: value["tile_ids"]
                .as_array()?
                .iter()
                .map(|t| t.as_str().map(String::from))
                .collect::<Option<_>>()?,
            unknowns: value["unknowns"].as_u64()? as usize,
        })
    }

    /// First differing field against `expected` (floats compared bitwise).
    pub fn mismatch(&self, expected: &BankIdentity) -> Option<&'static str> {
        if self.schema != expected.schema {
            Some("schema")
        } else if self.operator_revision != expected.operator_revision {
            Some("operator_revision")
        } else if self.scene_identity != expected.scene_identity {
            Some("scene_identity")
        } else if self.frequency_hz.to_bits() != expected.frequency_hz.to_bits() {
            Some("frequency_hz")
        } else if self.dt_s.to_bits() != expected.dt_s.to_bits() {
            Some("dt_s")
        } else if self.theta.to_bits() != expected.theta.to_bits() {
            Some("theta")
        } else if self.tile_ids != expected.tile_ids {
            Some("tile_ids")
        } else if self.unknowns != expected.unknowns {
            Some("unknowns")
        } else {
            None
        }
    }

    /// The fields a loaded bank itself determines (frequency, operator clock,
    /// tile ids, unknown count) agree with this record (floats bitwise).
    pub fn describes(&self, bank: &PecToggleBank) -> bool {
        match bank.identity(&self.scene_identity) {
            Ok(actual) => {
                actual.frequency_hz.to_bits() == self.frequency_hz.to_bits()
                    && actual.dt_s.to_bits() == self.dt_s.to_bits()
                    && actual.theta.to_bits() == self.theta.to_bits()
                    && actual.tile_ids == self.tile_ids
                    && actual.unknowns == self.unknowns
            }
            Err(_) => false,
        }
    }
}

// Shared read-only use across worker threads (prepare_parallel, s11_shared).
const _: fn() = || {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<super::factor::SparseLu>();
    send_sync::<DiscreteOperator>();
    send_sync::<PecToggleBank>();
};

/// Solve A0 X = [b | U] with one prepared factor and keep only the union and port rows.
pub fn prepare(
    operator: &DiscreteOperator,
    slots: &BTreeMap<String, Vec<usize>>,
    factor: &dyn Factor,
    batch_columns: usize,
    residual_tolerance: f64,
    mut progress: Option<&mut dyn FnMut(usize, usize)>,
) -> Result<PecToggleBank, EditError> {
    if batch_columns == 0 {
        return Err(
            EditError::pec_bank("batch_columns must be a positive integer")
                .with_refusal(ToggleRefusal::InvalidArgument),
        );
    }
    check_operator_and_slots(operator, slots)?;
    let started = Instant::now();
    let mut union: Vec<usize> = slots.values().flatten().copied().collect();
    union.sort_unstable();
    union.dedup();
    let tile_slots: BTreeMap<String, Vec<usize>> = slots
        .iter()
        .map(|(t, idx)| {
            (
                t.clone(),
                idx.iter()
                    .map(|u| union.binary_search(u).unwrap_or(0))
                    .collect(),
            )
        })
        .collect();
    let n = operator.n();
    let m = union.len();
    let projected = operator.projected_g.as_deref().unwrap_or(&[]);
    let pg: Vec<f64> = projected.iter().map(|g| operator.cosine * g).collect();
    let checked_solve = |rhs: &[C64]| -> Result<Vec<C64>, EditError> {
        let x = factor
            .solve(rhs, Trans::N)
            .map_err(|e| typed(e, ToggleRefusal::Factorization))?;
        let ax = operator.matrix.matvec_c(&x);
        let r: Vec<C64> = ax.iter().zip(rhs).map(|(a, b)| a - b).collect();
        let error = norm2(&r) / norm2(rhs).max(f64::MIN_POSITIVE);
        if !(error <= residual_tolerance) {
            return Err(residual_error(error, residual_tolerance));
        }
        Ok(x)
    };
    let x0 = checked_solve(&operator.rhs)?;
    let mut g = DMat::zeros(m, m);
    let mut h = vec![C64::new(0., 0.); m];
    let mut start = 0;
    let mut column = vec![C64::new(0., 0.); n];
    while start < m {
        let stop = (start + batch_columns).min(m);
        for c in start..stop {
            column[union[c]] = C64::new(1., 0.);
            let x = checked_solve(&column)?;
            column[union[c]] = C64::new(0., 0.);
            for (r, &u) in union.iter().enumerate() {
                *g.at_mut(r, c) = x[u];
            }
            h[c] = pg.iter().zip(&x).map(|(p, v)| rc(*p, *v)).sum();
        }
        if let Some(callback) = progress.as_mut() {
            callback(stop, m);
        }
        start = stop;
    }
    let symmetry = symmetry_relative(&g);
    let v0: C64 = pg.iter().zip(&x0).map(|(p, v)| rc(*p, *v)).sum();
    let meta = json!({"schema": SCHEMA, "frequency_hz": operator.frequency, "dt_s": operator.dt, "theta": operator.theta,
        "unknowns": n, "union_size": m, "tiles": tile_slots.len(), "solve_columns": m + 1,
        "residual_tolerance": residual_tolerance, "symmetry_relative": symmetry,
        "prepare_solves_s": started.elapsed().as_secs_f64()});
    Ok(PecToggleBank {
        frequency_hz: operator.frequency,
        z0: union.iter().map(|&u| x0[u]).collect(),
        union,
        slots: tile_slots,
        g,
        h,
        v0,
        meta,
        last_diagnostics: json!({}),
        lu_threads: 1,
    })
}

fn check_operator_and_slots(
    operator: &DiscreteOperator,
    slots: &BTreeMap<String, Vec<usize>>,
) -> Result<(), EditError> {
    if slots.is_empty() {
        return Err(EditError::pec_bank("at least one design tile is required")
            .with_refusal(ToggleRefusal::InvalidArgument));
    }
    if operator.distributed.is_some() {
        return Err(EditError::pec_bank(
            "the bank stores the legacy midpoint voltage (S11 = 2V - 1); a distributed_edges port is not admitted",
        )
        .with_refusal(ToggleRefusal::Unsupported("port_representation")));
    }
    Ok(())
}

/// ||G - G^T||_F / ||G||_F; 0 for an empty or all-zero G (no 0/0 NaN).
fn symmetry_relative(g: &DMat) -> f64 {
    let norm = g.frobenius();
    if norm == 0. {
        0.
    } else {
        g.sub(&g.transpose()).frobenius() / norm
    }
}

/// `error` with `reason` attached unless it already carries a typed reason.
fn typed(error: EditError, reason: ToggleRefusal) -> EditError {
    if error.refusal.is_some() {
        error
    } else {
        error.with_refusal(reason)
    }
}

/// Sets the flag when dropped during a panic (stops the other workers early).
struct StopOnUnwind<'a>(&'a AtomicBool);

impl Drop for StopOnUnwind<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::SeqCst);
        }
    }
}

fn residual_error(error: f64, residual_tolerance: f64) -> EditError {
    EditError::arithmetic(format!(
        "prepared factor solve residual {error} exceeds the tolerance {residual_tolerance}"
    ))
    .with_refusal(ToggleRefusal::Residual)
}

fn cancelled() -> EditError {
    EditError::pec_bank("toggle bank preparation cancelled").with_refusal(ToggleRefusal::Cancelled)
}

/// One solved response: its union rows and its port functional.
type ColumnResult = (Vec<C64>, C64);

/// The C3 bank retains the same boundary inverse G = U^T A^-1 U as C2.
/// Traverse the retained factor for this many right-hand sides at a time.
const C3_BLOCK_WIDTH: usize = 8;
pub const C3_RESIDUAL_TOLERANCE: f64 = 1e-11;

#[derive(Clone, Copy)]
enum ColumnSolves<'a> {
    Direct(&'a (dyn Factor + Sync)),
    Blocked(&'a SparseLu),
}

/// [`prepare`] with the m+1 response solves spread over `workers` std
/// threads that share the one read-only factor. Each solve is the same
/// computation as in `prepare` (same right-hand side, same residual check,
/// same reductions in the same order) and results are placed by column
/// index, so `union`, `slots`, `G`, `z0`, `h`, `v0` and `meta` (apart from the
/// `prepare_solves_s` wall time) are bitwise those of `prepare` for every
/// worker count. A failure returns the error of the lowest failing solve, as
/// `prepare` does. `progress(done, m + 1)` runs on the calling thread after
/// each finished solve. `cancel` is read before each solve; once a worker has
/// seen it set, the preparation returns the `Cancelled` refusal unless every
/// solve had already finished (decided from what the workers saw, so clearing
/// the flag again during wind-down cannot lose the refusal). A panicking
/// worker stops the others and is returned as kind `Arithmetic` with the
/// `WorkerPanic` refusal; a panicking `progress` callback also stops the
/// workers at their next solve before the panic reaches the caller.
pub fn prepare_parallel(
    operator: &DiscreteOperator,
    slots: &BTreeMap<String, Vec<usize>>,
    factor: &(dyn Factor + Sync),
    workers: usize,
    residual_tolerance: f64,
    progress: Option<&mut dyn FnMut(usize, usize)>,
    cancel: &AtomicBool,
) -> Result<PecToggleBank, EditError> {
    prepare_parallel_measured(
        operator,
        slots,
        ColumnSolves::Direct(factor),
        workers,
        residual_tolerance,
        progress,
        cancel,
        None,
    )
}

/// Build the C3 response bank from an already prepared factor. Each block
/// includes full, double-precision solutions until every column has passed
/// the original-equation residual check. Only union and port rows survive.
pub fn prepare_parallel_c3(
    operator: &DiscreteOperator,
    slots: &BTreeMap<String, Vec<usize>>,
    factor: &SparseLu,
    workers: usize,
    progress: Option<&mut dyn FnMut(usize, usize)>,
    cancel: &AtomicBool,
) -> Result<PecToggleBank, EditError> {
    let max_residual = AtomicU64::new(0);
    let mut bank = prepare_parallel_measured(
        operator,
        slots,
        ColumnSolves::Blocked(factor),
        workers,
        C3_RESIDUAL_TOLERANCE,
        progress,
        cancel,
        Some(&max_residual),
    )?;
    bank.meta["max_column_residual"] = json!(f64::from_bits(max_residual.into_inner()));
    Ok(bank)
}

/// [`prepare_parallel`] that also stores the largest admitted relative
/// residual of its solves (as `f64` bits) in `max_residual`; the bank itself
/// is unchanged.
#[allow(clippy::too_many_arguments)]
fn prepare_parallel_measured(
    operator: &DiscreteOperator,
    slots: &BTreeMap<String, Vec<usize>>,
    method: ColumnSolves,
    workers: usize,
    residual_tolerance: f64,
    mut progress: Option<&mut dyn FnMut(usize, usize)>,
    cancel: &AtomicBool,
    max_residual: Option<&AtomicU64>,
) -> Result<PecToggleBank, EditError> {
    if workers == 0 {
        return Err(EditError::pec_bank("workers must be a positive integer")
            .with_refusal(ToggleRefusal::InvalidArgument));
    }
    check_operator_and_slots(operator, slots)?;
    let started = Instant::now();
    let mut union: Vec<usize> = slots.values().flatten().copied().collect();
    union.sort_unstable();
    union.dedup();
    let tile_slots: BTreeMap<String, Vec<usize>> = slots
        .iter()
        .map(|(t, idx)| {
            (
                t.clone(),
                idx.iter()
                    .map(|u| union.binary_search(u).unwrap_or(0))
                    .collect(),
            )
        })
        .collect();
    let n = operator.n();
    let m = union.len();
    let total = m + 1;
    let projected = operator.projected_g.as_deref().unwrap_or(&[]);
    let pg: Vec<f64> = projected.iter().map(|g| operator.cosine * g).collect();
    let check = |error: f64| -> Result<(), EditError> {
        if !(error <= residual_tolerance) {
            return Err(residual_error(error, residual_tolerance));
        }
        if let Some(max) = max_residual {
            // Nonnegative finite f64 bit patterns order as the values do.
            max.fetch_max(error.to_bits(), Ordering::Relaxed);
        }
        Ok(())
    };
    let block_width = match method {
        ColumnSolves::Direct(_) => 1,
        ColumnSolves::Blocked(_) => C3_BLOCK_WIDTH,
    };
    let solve = |start: usize, rhs: &mut [C64]| -> Result<Vec<ColumnResult>, EditError> {
        // Column 0 is the port drive; the rest are unit loads on union edges.
        let width = block_width.min(total - start);
        let rhs = &mut rhs[..n * width];
        match method {
            ColumnSolves::Direct(factor) => {
                let b = if start == 0 {
                    &operator.rhs[..]
                } else {
                    rhs[union[start - 1]] = C64::new(1., 0.);
                    &rhs[..]
                };
                let x = factor
                    .solve(b, Trans::N)
                    .map_err(|e| typed(e, ToggleRefusal::Factorization))?;
                let ax = operator.matrix.matvec_c(&x);
                let r: Vec<_> = ax.iter().zip(b).map(|(a, b)| a - b).collect();
                check(norm2(&r) / norm2(b).max(f64::MIN_POSITIVE))?;
                let rows = union.iter().map(|&u| x[u]).collect();
                let port = pg.iter().zip(&x).map(|(p, v)| rc(*p, *v)).sum();
                if start != 0 {
                    rhs[union[start - 1]] = C64::new(0., 0.);
                }
                Ok(vec![(rows, port)])
            }
            ColumnSolves::Blocked(factor) => {
                rhs.fill(C64::new(0., 0.));
                for lane in 0..width {
                    let j = start + lane;
                    if j == 0 {
                        for (row, &value) in rhs.chunks_exact_mut(width).zip(&operator.rhs) {
                            row[lane] = value;
                        }
                    } else {
                        rhs[union[j - 1] * width + lane] = C64::new(1., 0.);
                    }
                }
                let x = factor
                    .solve_block_normal(rhs, width)
                    .map_err(|e| typed(e, ToggleRefusal::Factorization))?;
                let ax = operator.matrix.matmat_c(&x, width);
                let mut re_sq = [0.; C3_BLOCK_WIDTH];
                let mut im_sq = [0.; C3_BLOCK_WIDTH];
                for (a, b) in ax.chunks_exact(width).zip(rhs.chunks_exact(width)) {
                    for lane in 0..width {
                        let r = a[lane] - b[lane];
                        re_sq[lane] += r.re * r.re;
                        im_sq[lane] += r.im * r.im;
                    }
                }
                (0..width)
                    .map(|lane| {
                        let rhs_norm = if start + lane == 0 {
                            norm2(&operator.rhs).max(f64::MIN_POSITIVE)
                        } else {
                            1.
                        };
                        check((re_sq[lane] + im_sq[lane]).sqrt() / rhs_norm)?;
                        let rows = union.iter().map(|&u| x[u * width + lane]).collect();
                        let port = pg
                            .iter()
                            .zip(x.chunks_exact(width))
                            .map(|(p, row)| rc(*p, row[lane]))
                            .sum();
                        Ok((rows, port))
                    })
                    .collect()
            }
        }
    };
    let next = AtomicUsize::new(0);
    let first_failure = AtomicUsize::new(usize::MAX);
    // Local stop (a panic anywhere) and the cancellation the workers observed.
    let stop = AtomicBool::new(false);
    let saw_cancel = AtomicBool::new(false);
    let threads = workers.min(total.div_ceil(block_width));
    let mut results: Vec<Option<ColumnResult>> = vec![None; total];
    let mut failures: Vec<(usize, EditError)> = Vec::new();
    let mut panicked = false;
    std::thread::scope(|scope| {
        let (sender, receiver) = mpsc::channel::<()>();
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let sender = sender.clone();
                let (solve, next, first_failure) = (&solve, &next, &first_failure);
                let (stop, saw_cancel) = (&stop, &saw_cancel);
                scope.spawn(move || {
                    let _stop_on_panic = StopOnUnwind(stop);
                    let mut done: Vec<(usize, Result<ColumnResult, EditError>)> = Vec::new();
                    let mut rhs = vec![C64::new(0., 0.); n * block_width.min(total)];
                    loop {
                        if cancel.load(Ordering::SeqCst) {
                            saw_cancel.store(true, Ordering::SeqCst);
                            break;
                        }
                        if stop.load(Ordering::SeqCst) {
                            break;
                        }
                        // Claims are increasing, so every solve below a failure
                        // was claimed and finishes: the lowest failure is exact.
                        let j = next.fetch_add(block_width, Ordering::SeqCst);
                        if j >= total || j > first_failure.load(Ordering::SeqCst) {
                            break;
                        }
                        match solve(j, &mut rhs) {
                            Ok(columns) => {
                                for (lane, column) in columns.into_iter().enumerate() {
                                    done.push((j + lane, Ok(column)));
                                    let _ = sender.send(());
                                }
                            }
                            Err(error) => {
                                first_failure.fetch_min(j, Ordering::SeqCst);
                                done.push((j, Err(error)));
                                let _ = sender.send(());
                                break;
                            }
                        }
                    }
                    done
                })
            })
            .collect();
        drop(sender);
        // A panicking progress callback stops the workers before the scope
        // joins them and resumes the panic.
        let _stop_on_panic = StopOnUnwind(&stop);
        let mut finished = 0;
        for () in receiver {
            finished += 1;
            if let Some(callback) = progress.as_mut() {
                callback(finished, total);
            }
        }
        for handle in handles {
            match handle.join() {
                Ok(done) => {
                    for (j, outcome) in done {
                        match outcome {
                            Ok(r) => results[j] = Some(r),
                            Err(e) => failures.push((j, e)),
                        }
                    }
                }
                Err(_) => panicked = true,
            }
        }
    });
    if panicked {
        return Err(EditError::arithmetic(
            "toggle bank preparation: a response-solve worker panicked",
        )
        .with_refusal(ToggleRefusal::WorkerPanic));
    }
    let complete = failures.is_empty() && results.iter().all(Option::is_some);
    if !complete && (saw_cancel.load(Ordering::SeqCst) || cancel.load(Ordering::SeqCst)) {
        return Err(cancelled());
    }
    if let Some((_, error)) = failures.into_iter().min_by_key(|(j, _)| *j) {
        return Err(error);
    }
    // Incomplete without a failure is only possible through cancellation.
    let Some(results) = results.into_iter().collect::<Option<Vec<ColumnResult>>>() else {
        return Err(cancelled());
    };
    let mut results = results.into_iter();
    let Some((z0, v0)) = results.next() else {
        return Err(cancelled());
    };
    let mut g = DMat::zeros(m, m);
    let mut h = vec![C64::new(0., 0.); m];
    for (c, (rows, functional)) in results.enumerate() {
        for (r, value) in rows.into_iter().enumerate() {
            *g.at_mut(r, c) = value;
        }
        h[c] = functional;
    }
    let symmetry = symmetry_relative(&g);
    let meta = json!({"schema": SCHEMA, "frequency_hz": operator.frequency, "dt_s": operator.dt, "theta": operator.theta,
        "unknowns": n, "union_size": m, "tiles": tile_slots.len(), "solve_columns": m + 1,
        "residual_tolerance": residual_tolerance, "symmetry_relative": symmetry,
        "prepare_solves_s": started.elapsed().as_secs_f64()});
    Ok(PecToggleBank {
        frequency_hz: operator.frequency,
        z0,
        union,
        slots: tile_slots,
        g,
        h,
        v0,
        meta,
        last_diagnostics: json!({}),
        lu_threads: 1,
    })
}

// ---------------------------------------------------------------------------
// Scene side of the toggle bank (pec_toggle_bank scene helpers)
// ---------------------------------------------------------------------------

fn pec(message: impl Into<String>) -> EditError {
    EditError::pec_bank(message)
}

/// The same scene with the hollow support's PLA replaced by another dielectric
/// (`with_support_material`); geometry and copper are unchanged. Loss follows
/// the scene's own loss model: a static conductivity matched to `tan_delta` at
/// its anchor frequency (zero when the scene is lossless). The result is
/// admitted by the Rust scene route before it is returned.
pub fn with_support_material(scene: &Value, support: &Value) -> Result<Value, EditError> {
    let name = support["name"].as_str().unwrap_or_default().to_string();
    let eps = support["epsilon_r"].as_f64().unwrap_or(f64::NAN);
    let tan_delta = support["tan_delta"].as_f64().unwrap_or(f64::NAN);
    if name == "pla" || name == "fr4" || !(eps >= 1. && tan_delta >= 0.) {
        return Err(pec(
            "support material needs a new name, epsilon_r >= 1 and tan_delta >= 0",
        ));
    }
    let mut new = scene.clone();
    let anchor = new["provenance"]["loss_model"]["anchor_hz"].as_f64();
    let sigma = match anchor {
        None => 0.,
        Some(f) => 2. * core::f64::consts::PI * f * crate::physical::EPS0 * eps * tan_delta,
    };
    let declared = new["materials"].as_array().map_or(0, Vec::len);
    let mut materials: Vec<Value> = new["materials"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|m| m["id"] != "pla")
        .collect();
    if materials.len() + 1 != declared {
        return Err(pec("scene has no single PLA support material to replace"));
    }
    materials.push(json!({"id": name, "epsilon_r": eps, "mu_r": 1,
                          "loss": {"kind": "conductivity", "sigma_s_m": sigma}}));
    new["materials"] = Value::Array(materials);
    if let Some(dielectrics) = new["dielectrics"].as_array_mut() {
        for d in dielectrics {
            if d["material_id"] == "pla" {
                d["material_id"] = json!(name);
            }
        }
    }
    if let Some(table) = new["provenance"]["loss_model"]["conductivity_s_per_m"].as_object_mut() {
        table.remove("pla");
        table.insert(name.clone(), json!(sigma));
    }
    new["provenance"]["support_material"] = json!({"name": name, "epsilon_r": eps, "tan_delta": tan_delta,
        "sigma_s_m": sigma, "replaces": "pla", "geometry": "unchanged hollow support (same walls)"});
    crate::scene::ScenePlan::from_request(&new, None, &json!({}))
        .map_err(|e| pec(format!("support-material scene rejected: {e}")))?;
    Ok(new)
}

/// One candidate of the metamaterial preset: scene, request, plan and lowering.
pub struct MetamaterialCase {
    pub scene: Value,
    /// The request (`scene`, `candidate`, `settings`) the scene route plans.
    pub case: Value,
    pub plan: crate::scene::ScenePlan,
    pub lowered: crate::scene::CatalogueSupport,
}

/// Scene, lowering and CPU FP64 Direct request for one candidate of the
/// metamaterial preset (`compile_metamaterial`).
pub fn compile_metamaterial(
    mesh_level: usize,
    loss_model: &Value,
    tile_ids: &[String],
    settings: Option<&Value>,
    support: Option<&Value>,
) -> Result<MetamaterialCase, EditError> {
    let mut scene =
        crate::metamaterial::scene::build_scene(loss_model, &[], mesh_level, 0, 0, None)
            .map_err(pec)?;
    if let Some(support) = support {
        scene = with_support_material(&scene, support)?;
    }
    let candidate = crate::metamaterial::scene::candidate("pec-bank", tile_ids);
    let settings = settings.cloned().unwrap_or_else(|| json!({}));
    let plan = crate::scene::ScenePlan::from_request(&scene, Some(&candidate), &settings)
        .map_err(|e| pec(format!("metamaterial candidate rejected: {e}")))?;
    let lowered = plan.catalogue_support().map_err(pec)?;
    let case = json!({"scene": scene, "candidate": candidate, "settings": settings});
    Ok(MetamaterialCase {
        scene,
        case,
        plan,
        lowered,
    })
}

/// `context_from_case` without its 60 GHz and no-PEC family guards
/// (`operator_context`). Fixed PEC stays in the compiled mesh and is removed by
/// the operator's lift; a distributed_edges request carries its compiled port
/// plan (the same FP64 compile as the Direct executor's).
pub fn operator_context(case: &Value, frequency_hz: f64) -> Result<OperatorContext, EditError> {
    let started = Instant::now();
    if case
        .get("finite_conductor")
        .or_else(|| case["settings"].get("finite_conductor"))
        .is_some_and(|v| !v.is_null())
    {
        return Err(
            pec("finite_conductor surfaces are outside the ideal-PEC toggle bank")
                .with_refusal(ToggleRefusal::Unsupported("finite_conductor")),
        );
    }
    let plan = super::scene_context::plan_case(case, None, false).map_err(|e| {
        pec(format!("scene route rejected the case: {e}"))
            .with_refusal(ToggleRefusal::SceneRejected)
    })?;
    // A frequency-sampled loss model is prepared at the bank frequency itself.
    let index = if plan.is_frequency_specific_loss() {
        plan.frequencies()
            .iter()
            .position(|&f| f == frequency_hz)
            .ok_or_else(|| {
                pec("the bank frequency is not a declared frequency of the sampled loss model")
                    .with_refusal(ToggleRefusal::Unsupported("frequency_not_declared"))
            })?
    } else {
        0
    };
    let prepared = plan.prepare_forward_f64(index).map_err(|e| {
        pec(format!("scene preparation failed: {e}")).with_refusal(ToggleRefusal::SceneRejected)
    })?;
    let rejected = |e: String| pec(e).with_refusal(ToggleRefusal::SceneRejected);
    let dt = super::scene_context::checked_dt(case, &plan).map_err(rejected)?;
    let mode = super::scene_context::port_mode(&case["scene"], &prepared, &[]).map_err(rejected)?;
    let mut timings = serde_json::Map::new();
    timings.insert("context_s".into(), json!(started.elapsed().as_secs_f64()));
    Ok(OperatorContext {
        case: case.clone(),
        mesh: super::scene_context::compiled_mesh(&prepared),
        dt,
        frequency: frequency_hz,
        profiles: prepared.profiles.clone(),
        g: prepared.g.clone(),
        port_mode: mode,
        copper_surface: None,
        distributed_port: super::scene_context::distributed_port(&prepared),
        cpml: plan.cpml_effective().clone(),
        source: "pec_toggle_bank: Rust scene route (ScenePlan::prepare_forward_f64) + compile_mode of the all-design-off case".into(),
        material_law: json!({"loss_model": case["scene"]["provenance"].get("loss_model")}),
        surface: None,
        field_plan: None,
        timings,
    })
}

/// Reduced unknown indices of each design tile's edges, from the lowering's
/// own element table (`tile_unknowns`).
pub fn tile_unknowns(
    lowered: &crate::scene::CatalogueSupport,
    mesh: &CompiledMesh,
    operator: &DiscreteOperator,
    tile_ids: &[String],
) -> Result<BTreeMap<String, Vec<usize>>, EditError> {
    let design: Vec<usize> = lowered
        .design_edges()
        .iter()
        .map(|e| {
            mesh.layout
                .electric_index(e[0], [e[1] as i32, e[2] as i32, e[3] as i32])
                .ok_or_else(|| {
                    pec("a declared design edge lies on the outer truncation and has no native unknown")
                        .with_refusal(ToggleRefusal::SceneRejected)
                })
        })
        .collect::<Result<_, _>>()?;
    let mut result = BTreeMap::new();
    for tile in tile_ids {
        let elements = lowered.elements().get(tile).ok_or_else(|| {
            pec(format!("unknown design tile {tile:?}")).with_refusal(ToggleRefusal::UnknownTile)
        })?;
        let mut sorted = elements.clone();
        sorted.sort_unstable();
        let mut reduced = Vec::with_capacity(sorted.len());
        for index in sorted {
            let r = operator.reduced_index[design[index]];
            if r < 0 {
                return Err(pec(format!(
                    "{tile}: design edge is not a free baseline unknown (fixed PEC or port)"
                ))
                .with_refusal(ToggleRefusal::SceneRejected));
            }
            reduced.push(r as usize);
        }
        reduced.sort_unstable();
        reduced.dedup();
        result.insert(tile.clone(), reduced);
    }
    Ok(result)
}

/// Independent check (`fresh_port_voltage`): assemble the candidate's own
/// operator (its PEC eliminated) and solve it with a new pure-Rust sparse LU
/// (automatic fill-reducing order; Python used oneMKL PARDISO). The solve must meet the
/// 1e-10 relative residual of the Python factor before the voltage is returned.
pub fn fresh_port_voltage(
    mesh_level: usize,
    loss_model: &Value,
    tile_ids: &[String],
    frequency_hz: f64,
    settings: Option<&Value>,
    support: Option<&Value>,
) -> Result<(C64, Value), EditError> {
    let candidate = compile_metamaterial(mesh_level, loss_model, tile_ids, settings, support)?;
    let op = super::operator::assemble_operator(&operator_context(&candidate.case, frequency_hz)?)?;
    let (x, record) = super::operator::direct_sparse_solve(&op, super::factor::DEFAULT_ORDERING)?;
    let residual = op.relative_residual(&x);
    if !(residual <= 1e-10) {
        return Err(EditError::arithmetic(format!(
            "fresh solve residual {residual} exceeds the tolerance 1e-10"
        )));
    }
    Ok((
        op.port_voltage(&x),
        json!({"unknowns": op.n(), "relative_residual": residual,
               "factorization": super::factor::SPARSE_BACKEND, "solve": record}),
    ))
}

/// The lowering's own admission (rejects a galvanic short of the port
/// terminals, absent/fixed tiles and protected apertures) (`check_candidate`).
pub fn check_candidate(
    lowered: &crate::scene::CatalogueSupport,
    tile_ids: &[String],
) -> Result<(), EditError> {
    let mut unique = tile_ids.to_vec();
    unique.sort();
    unique.dedup();
    lowered.candidate_mask(&unique).map(|_| ()).map_err(|e| {
        pec(format!("candidate refused: {e}")).with_refusal(ToggleRefusal::CandidateRejected)
    })
}

/// The all-design-off request of an arbitrary admitted antenna scene, ready
/// for a toggle bank (`compile_scene`).
pub struct SceneCase {
    /// The request (`scene`, explicit empty `candidate`, `settings`).
    pub case: Value,
    pub plan: crate::scene::ScenePlan,
    pub lowered: crate::scene::CatalogueSupport,
    /// The `role: design` conductor ids the lowering admits on their own,
    /// sorted: the bank's tiles.
    pub tiles: Vec<String>,
    /// `role: design` conductors the lowering refuses even alone (they cover
    /// a port source edge or cross the source gap, or short the terminals),
    /// with the refusal message. Every candidate holding one is refused, so
    /// they get no bank slot and no port edge ever becomes a toggle unknown.
    pub refused_tiles: Vec<(String, String)>,
}

/// Explicit all-off candidate id of [`compile_scene`].
pub const ALL_OFF_CANDIDATE: &str = "all-off";

fn unsupported(code: &'static str, what: &str) -> EditError {
    pec(format!("the ideal-PEC toggle bank cannot represent {what}"))
        .with_refusal(ToggleRefusal::Unsupported(code))
}

/// Generic entry for any `metaclaw.antenna-scene/1` request (`compile_scene`).
///
/// The candidate is explicitly empty (an absent candidate would make the scene
/// route substitute `initial_conductor_ids` into the baseline), the tiles are
/// every `role: design` conductor, and the lowering is the plan's
/// `catalogue_support`. Before any planning or factorization it refuses, with
/// a fixed `ToggleRefusal::Unsupported` code, what the bank cannot represent:
/// `thin_conductor_edges`, `finite_conductor`, `power_outputs` (any value
/// other than false), `field_observer`, a port representation other than the
/// legacy `uniform_current_profile_v1` (`port_representation`) and a scene
/// without design conductors (`zero_design_conductors`). After lowering, each
/// design conductor goes through [`check_candidate`] alone; refused ones are
/// listed in `refused_tiles` and left out of `tiles`, and a scene with no
/// admitted design conductor is refused (`zero_free_design_edges`).
pub fn compile_scene(scene: &Value, settings: &Value) -> Result<SceneCase, EditError> {
    let present = |v: Option<&Value>| v.is_some_and(|v| !v.is_null());
    if present(settings.get("thin_conductor_edges")) {
        return Err(unsupported(
            "thin_conductor_edges",
            "thin_conductor_edges (singular edge Hodge correction)",
        ));
    }
    if present(settings.get("finite_conductor")) || present(scene.get("finite_conductor")) {
        return Err(unsupported(
            "finite_conductor",
            "finite_conductor surfaces (it holds ideal PEC tiles only)",
        ));
    }
    if !matches!(
        settings.get("power_outputs"),
        None | Some(Value::Null) | Some(Value::Bool(false))
    ) {
        return Err(unsupported(
            "power_outputs",
            "power_outputs (it stores the port voltage only)",
        ));
    }
    if present(settings.get("field_observer")) {
        return Err(unsupported(
            "field_observer",
            "a field_observer (it stores no fields)",
        ));
    }
    for port in scene["ports"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        let legacy = match port.get("representation") {
            None | Some(Value::Null) => true,
            Some(r) => r == "uniform_current_profile_v1",
        };
        if !legacy {
            return Err(unsupported(
                "port_representation",
                "a port representation other than uniform_current_profile_v1 (S11 = 2V - 1 of the legacy midpoint voltage)",
            ));
        }
    }
    let mut tiles: Vec<String> = scene["conductors"]
        .as_array()
        .map(|cs| {
            cs.iter()
                .filter(|c| c["role"] == "design")
                .filter_map(|c| c["id"].as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    tiles.sort();
    tiles.dedup();
    if tiles.is_empty() {
        return Err(unsupported(
            "zero_design_conductors",
            "a scene without role:design conductors (nothing to toggle)",
        ));
    }
    let candidate = json!({"id": ALL_OFF_CANDIDATE, "conductor_ids": []});
    let plan =
        crate::scene::ScenePlan::from_request(scene, Some(&candidate), settings).map_err(|e| {
            pec(format!("scene route rejected the case: {e}"))
                .with_refusal(ToggleRefusal::SceneRejected)
        })?;
    let lowered = plan
        .catalogue_support()
        .map_err(|e| pec(e).with_refusal(ToggleRefusal::SceneRejected))?;
    let mut admitted = Vec::with_capacity(tiles.len());
    let mut refused_tiles = Vec::new();
    for tile in tiles {
        match check_candidate(&lowered, std::slice::from_ref(&tile)) {
            Ok(()) => admitted.push(tile),
            Err(e) => refused_tiles.push((tile, e.message)),
        }
    }
    if admitted.is_empty() {
        return Err(unsupported(
            "zero_free_design_edges",
            "a scene whose every design conductor is refused alone (port aperture, source gap or terminal short)",
        ));
    }
    let case = json!({"scene": scene, "candidate": candidate, "settings": settings});
    Ok(SceneCase {
        case,
        plan,
        lowered,
        tiles: admitted,
        refused_tiles,
    })
}

/// Canonical identity text of a scene bank request: the sorted-key JSON of
/// the scene, its explicit all-off candidate and its settings (so dt_scale,
/// CPML and every other operator setting are bound). Compared as text; no
/// hash is taken.
pub fn scene_identity_text(compiled: &SceneCase) -> String {
    super::persist::py_dumps(&compiled.case)
}

/// The identity a bank for `compiled` at `frequency_hz` must carry, without
/// preparing it: runs [`operator_context`] and `assemble_operator` (seconds
/// on the Studio scene; no factorization) for the operator clock and unknown
/// count. Use with `PecToggleBank::load_checked` / [`SceneBank::load_checked`].
pub fn scene_bank_identity(
    compiled: &SceneCase,
    frequency_hz: f64,
) -> Result<BankIdentity, EditError> {
    let context = operator_context(&compiled.case, frequency_hz)?;
    let operator = super::operator::assemble_operator(&context)
        .map_err(|e| typed(e, ToggleRefusal::SceneRejected))?;
    Ok(BankIdentity {
        schema: IDENTITY_SCHEMA.to_string(),
        operator_revision: OPERATOR_REVISION.to_string(),
        scene_identity: scene_identity_text(compiled),
        frequency_hz: operator.frequency,
        dt_s: operator.dt,
        theta: operator.theta,
        tile_ids: compiled.tiles.clone(),
        unknowns: operator.n(),
    })
}

/// A toggle bank together with the scene lowering it was prepared from, so
/// every evaluation passes the lowering's own admission first.
pub struct SceneBank {
    pub compiled: SceneCase,
    pub bank: PecToggleBank,
}

impl SceneBank {
    /// Pair a bank with its compiled scene; the bank's tiles must be the
    /// scene's admitted tiles.
    pub fn from_parts(compiled: SceneCase, bank: PecToggleBank) -> Result<Self, EditError> {
        if !bank.slots.keys().eq(compiled.tiles.iter()) {
            return Err(
                pec("the toggle bank's tiles differ from the compiled scene's tiles")
                    .with_refusal(ToggleRefusal::IdentityMismatch("tile_ids")),
            );
        }
        Ok(Self { compiled, bank })
    }

    /// Port voltage through `&self` after [`check_candidate`]: an id that is
    /// not a design conductor is `UnknownTile`; a candidate the lowering
    /// refuses (a tile over the port aperture or source gap, or a set of
    /// tiles that galvanically shorts the terminals) is `CandidateRejected`,
    /// exactly as on the scene route; otherwise bitwise
    /// [`PecToggleBank::port_voltage_shared`].
    pub fn port_voltage(&self, tile_ids: &[&str]) -> Result<(C64, ToggleDiagnostics), EditError> {
        let elements = self.compiled.lowered.elements();
        if let Some(t) = tile_ids.iter().find(|t| !elements.contains_key(**t)) {
            return Err(
                pec(format!("unknown design tile {t:?}")).with_refusal(ToggleRefusal::UnknownTile)
            );
        }
        let owned: Vec<String> = tile_ids.iter().map(|t| t.to_string()).collect();
        check_candidate(&self.compiled.lowered, &owned)?;
        self.bank.port_voltage_shared(tile_ids)
    }

    /// S11 = 2V - 1 of [`Self::port_voltage`].
    pub fn s11(&self, tile_ids: &[&str]) -> Result<(C64, ToggleDiagnostics), EditError> {
        let (v, d) = self.port_voltage(tile_ids)?;
        Ok((rc(2., v) - C64::new(1., 0.), d))
    }

    /// The bank's identity bound to [`scene_identity_text`].
    pub fn identity(&self) -> Result<BankIdentity, EditError> {
        self.bank.identity(&scene_identity_text(&self.compiled))
    }

    /// Save the bank with its identity (atomically: temporary file + rename).
    pub fn save(&self, path: &std::path::Path) -> Result<std::path::PathBuf, EditError> {
        self.bank.save_with_identity(path, &self.identity()?)
    }

    /// Load a saved bank for `compiled` at `frequency_hz`, refusing it unless
    /// its identity equals [`scene_bank_identity`] (kind `BankLoad`; typed
    /// `BankMissing`, `BankUnreadable`, `IdentityMissing` or
    /// `IdentityMismatch`).
    pub fn load_checked(
        path: &std::path::Path,
        compiled: SceneCase,
        frequency_hz: f64,
    ) -> Result<Self, EditError> {
        let expected = scene_bank_identity(&compiled, frequency_hz)?;
        let bank = PecToggleBank::load_checked(path, &expected)?;
        Self::from_parts(compiled, bank)
    }
}

/// Phase notification of [`prepare_scene_bank`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparePhase {
    /// Scene compiled; operator context and assembly running.
    Assembling,
    /// Sparse LU factorization running (no finer progress inside it).
    Factorizing,
    /// Response solves finished out of `total` (= union size + 1).
    Columns { done: usize, total: usize },
}

/// Residual tolerance of [`prepare_scene_bank`]'s response solves.
pub const SCENE_BANK_RESIDUAL_TOLERANCE: f64 = 1e-10;

/// One frequency's toggle bank for an admitted antenna scene
/// (`prepare_scene_bank`): [`compile_scene`] -> [`operator_context`] ->
/// `assemble_operator` -> [`tile_unknowns`] ->
/// `SparseLu::factorize_cancellable` (automatic ordering, `threads`, clamped
/// at 32 by the factor) -> [`prepare_parallel`] (`threads` workers, residual
/// 1e-10). `cancel` is read between phases, before every multifrontal front
/// and between response solves (one front's dense elimination and the
/// ordering are not interrupted). A multifrontal refusal (a front needing a
/// row exchange) takes the pivoted panel LU as on the non-cancellable route;
/// `cancel` is read before it and before every column panel, and
/// `meta.preparation` records `fallback_reason`/`fallback_after_s`. The phase
/// stays `Factorizing` during the fallback (no separate phase). A scene whose
/// admitted tiles have no free edge (all fixed PEC) is refused before
/// factorizing (`zero_free_design_edges`). Every failure carries a typed
/// refusal. `meta.preparation` records the phase wall times. The result keeps
/// the lowering ([`SceneBank`]) so evaluation applies the scene route's
/// candidate admission. CPU sparse algebra; the result is algebraic, not a
/// solver qualification.
pub fn prepare_scene_bank(
    scene: &Value,
    settings: &Value,
    frequency_hz: f64,
    threads: usize,
    progress: Option<&mut dyn FnMut(PreparePhase)>,
    cancel: &AtomicBool,
) -> Result<SceneBank, EditError> {
    prepare_scene_bank_with_options(
        scene,
        settings,
        frequency_hz,
        threads,
        progress,
        cancel,
        &super::factor::FactorOptions::default(),
    )
}

/// [`prepare_scene_bank`] with explicit factor options (HARP-053 C2 static
/// pivoting). Default options are [`prepare_scene_bank`] exactly. With
/// `static_pivoting` set, the factor lifts multifrontal pivots instead of
/// taking the pivoted panel fallback and corrects/refines every solve; each
/// response column still passes the unchanged independent check
/// `||A x - b|| / ||b|| <= SCENE_BANK_RESIDUAL_TOLERANCE`, and
/// `meta.preparation.static_pivoting` records the settings, the number of
/// lifted pivots and the correction set-up time.
pub fn prepare_scene_bank_with_options(
    scene: &Value,
    settings: &Value,
    frequency_hz: f64,
    threads: usize,
    progress: Option<&mut dyn FnMut(PreparePhase)>,
    cancel: &AtomicBool,
    factor_options: &FactorOptions,
) -> Result<SceneBank, EditError> {
    prepare_scene_bank_impl(
        scene,
        settings,
        frequency_hz,
        threads,
        progress,
        cancel,
        factor_options,
        false,
    )
}

/// HARP-053 C3: use the C2 static factor and solve the response columns in
/// bounded blocks. Both pivot refinement and independent admission use 1e-11.
pub fn prepare_scene_bank_c3(
    scene: &Value,
    settings: &Value,
    frequency_hz: f64,
    threads: usize,
    progress: Option<&mut dyn FnMut(PreparePhase)>,
    cancel: &AtomicBool,
) -> Result<SceneBank, EditError> {
    let options = FactorOptions {
        static_pivoting: Some(StaticPivoting {
            target_rtol: C3_RESIDUAL_TOLERANCE,
            accept_rtol: C3_RESIDUAL_TOLERANCE,
            ..StaticPivoting::default()
        }),
    };
    prepare_scene_bank_impl(
        scene,
        settings,
        frequency_hz,
        threads,
        progress,
        cancel,
        &options,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_scene_bank_impl(
    scene: &Value,
    settings: &Value,
    frequency_hz: f64,
    threads: usize,
    mut progress: Option<&mut dyn FnMut(PreparePhase)>,
    cancel: &AtomicBool,
    factor_options: &FactorOptions,
    blocked: bool,
) -> Result<SceneBank, EditError> {
    if threads == 0 {
        return Err(
            pec("threads must be a positive integer").with_refusal(ToggleRefusal::InvalidArgument)
        );
    }
    let check = || {
        if cancel.load(Ordering::SeqCst) {
            Err(cancelled())
        } else {
            Ok(())
        }
    };
    let mut notify = |phase: PreparePhase| {
        if let Some(callback) = progress.as_mut() {
            callback(phase);
        }
    };
    let started = Instant::now();
    let compiled = compile_scene(scene, settings)?;
    check()?;
    notify(PreparePhase::Assembling);
    let assembling = Instant::now();
    let context = operator_context(&compiled.case, frequency_hz)?;
    let operator = super::operator::assemble_operator(&context)
        .map_err(|e| typed(e, ToggleRefusal::SceneRejected))?;
    if operator.distributed.is_some() {
        return Err(unsupported(
            "port_representation",
            "a distributed_edges port (S11 = 2V - 1 of the legacy midpoint voltage)",
        ));
    }
    let slots = tile_unknowns(&compiled.lowered, &context.mesh, &operator, &compiled.tiles)?;
    if slots.values().all(Vec::is_empty) {
        return Err(unsupported(
            "zero_free_design_edges",
            "a scene whose design tiles have no free edge (every edge is already fixed PEC)",
        ));
    }
    let assemble_s = assembling.elapsed().as_secs_f64();
    check()?;
    notify(PreparePhase::Factorizing);
    let factorizing = Instant::now();
    let factor = super::factor::SparseLu::factorize_with_options(
        &operator.matrix,
        super::factor::DEFAULT_ORDERING,
        threads,
        Some(cancel),
        factor_options,
    )
    .map_err(|e| typed(e, ToggleRefusal::Factorization))?;
    let factor_s = factorizing.elapsed().as_secs_f64();
    check()?;
    let columns = Instant::now();
    let max_residual = AtomicU64::new(0);
    let (method, tolerance) = if blocked {
        (ColumnSolves::Blocked(&factor), C3_RESIDUAL_TOLERANCE)
    } else {
        (ColumnSolves::Direct(&factor), SCENE_BANK_RESIDUAL_TOLERANCE)
    };
    let mut bank = {
        let mut on_columns =
            |done: usize, total: usize| notify(PreparePhase::Columns { done, total });
        prepare_parallel_measured(
            &operator,
            &slots,
            method,
            threads,
            tolerance,
            Some(&mut on_columns),
            cancel,
            Some(&max_residual),
        )?
    };
    let columns_s = columns.elapsed().as_secs_f64();
    bank.meta["preparation"] = json!({
        "route": "prepare_scene_bank", "candidate": ALL_OFF_CANDIDATE,
        "assemble_s": assemble_s, "factor_s": factor_s, "columns_s": columns_s,
        "total_s": started.elapsed().as_secs_f64(),
        "factor_threads": factor.threads, "column_workers": threads,
        "ordering": factor.ordering, "ordering_s": factor.ordering_s,
        "symbolic_s": factor.symbolic_s, "numeric_s": factor.numeric_s,
        "factor_nnz": factor.factor_nnz(), "matrix_nnz": operator.matrix.nnz(),
        "peak_bytes_estimated": factor.peak_bytes_estimated,
        "numeric_backend": factor.numeric_backend,
        "fallback_reason": factor.fallback_reason,
        "fallback_after_s": factor.fallback_after_s,
        "max_column_residual": f64::from_bits(max_residual.load(Ordering::Relaxed)),
        "refused_tiles": compiled.refused_tiles.iter().map(|(t, _)| t.clone()).collect::<Vec<_>>(),
        "residual_tolerance": tolerance});
    if blocked {
        bank.meta["preparation"]["column_method"] = json!("c3_blocked_rhs");
        bank.meta["preparation"]["column_block_width"] = json!(C3_BLOCK_WIDTH);
    }
    if let Some(static_pivoting) = &factor.static_pivoting {
        bank.meta["preparation"]["static_pivoting"] = json!({
            "settings": static_pivoting.to_json(),
            "lifted_pivots": factor.static_perturbations,
            "setup_s": factor.static_setup_s});
    }
    SceneBank::from_parts(compiled, bank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::copper_edit::dense::lu_factor_unblocked;

    /// SplitMix64 entries in [-1, 1).
    struct Rng(u64);

    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.
        }
    }

    /// A synthetic complex-symmetric bank: `tiles` tiles of `per` union positions.
    fn bank(tiles: usize, per: usize, seed: u64) -> PecToggleBank {
        let m = tiles * per;
        let mut rng = Rng(seed);
        let mut g = DMat::zeros(m, m);
        for i in 0..m {
            for j in 0..=i {
                let v = C64::new(rng.unit(), rng.unit()) * 0.05;
                *g.at_mut(i, j) = v;
                *g.at_mut(j, i) = v;
            }
            *g.at_mut(i, i) += C64::new(2., 0.5);
        }
        // Position 0 has a zero row and column: a candidate holding tile t000
        // has an exactly singular constraint system.
        for j in 0..m {
            *g.at_mut(0, j) = C64::new(0., 0.);
            *g.at_mut(j, 0) = C64::new(0., 0.);
        }
        let slots = (0..tiles)
            .map(|t| (format!("t{t:03}"), (t * per..(t + 1) * per).collect()))
            .collect();
        PecToggleBank {
            frequency_hz: 1e9,
            union: (0..m).collect(),
            slots,
            g,
            z0: (0..m).map(|_| C64::new(rng.unit(), rng.unit())).collect(),
            h: (0..m)
                .map(|_| C64::new(rng.unit(), rng.unit()) * 1e-3)
                .collect(),
            v0: C64::new(0.4, -0.2),
            meta: json!({}),
            last_diagnostics: json!({}),
            lu_threads: 1,
        }
    }

    /// The single-threaded `port_voltage` before blocking, kept verbatim with
    /// the unblocked LU and the original norm1/matvec loops.
    fn reference(bank: &PecToggleBank, tile_ids: &[&str]) -> (Result<C64, String>, Value) {
        let s = bank.positions(tile_ids).unwrap();
        let k = s.len();
        let mut a = DMat::zeros(k, k);
        for (r, &i) in s.iter().enumerate() {
            for (c, &j) in s.iter().enumerate() {
                *a.at_mut(r, c) = bank.g.at(i, j);
            }
        }
        let rhs: Vec<C64> = s.iter().map(|&i| bank.z0[i]).collect();
        let lu = lu_factor_unblocked(&a);
        if lu.singular {
            let message = "candidate refused: singular constraint system".to_string();
            return (Err(message), Value::Null);
        }
        let lam = lu.solve(&rhs, Trans::N);
        let correction: C64 = s.iter().zip(&lam).map(|(&i, l)| bank.h[i] * l).sum();
        let voltage = bank.v0 - correction;
        let mut norm1: f64 = 0.;
        for j in 0..k {
            let mut sum = 0.;
            for i in 0..k {
                sum += a.at(i, j).norm();
            }
            if sum > norm1 || sum.is_nan() {
                norm1 = sum;
            }
        }
        let scale = norm1 * vector_norm1(&lam) + vector_norm1(&rhs);
        let al: Vec<C64> = (0..k)
            .map(|i| {
                let mut sum = C64::new(0., 0.);
                for (x, y) in a.row(i).iter().zip(&lam) {
                    sum += x * y;
                }
                sum
            })
            .collect();
        let residual: Vec<C64> = al.iter().zip(&rhs).map(|(x, y)| x - y).collect();
        let backward = if scale != 0. {
            vector_norm1(&residual) / scale
        } else {
            0.
        };
        let cancellation =
            bank.v0.norm().max(correction.norm()) / voltage.norm().max(f64::MIN_POSITIVE);
        let diagnostics =
            json!({"constraints": k, "backward_error": backward, "cancellation": cancellation});
        if !(voltage.re.is_finite() && voltage.im.is_finite())
            || backward > MAX_BACKWARD_ERROR
            || cancellation > MAX_CANCELLATION
        {
            return (
                Err(format!("candidate refused: {diagnostics}")),
                diagnostics,
            );
        }
        (Ok(voltage), diagnostics)
    }

    #[test]
    fn port_voltage_is_bitwise_the_unblocked_reference_for_every_thread_count() {
        let mut bank = bank(40, 10, 7);
        let names: Vec<String> = bank.slots.keys().cloned().collect();
        let candidates: Vec<Vec<&str>> = vec![
            names[2..5].iter().map(String::as_str).collect(),
            names[1..31].iter().map(String::as_str).collect(),
            names[3..40].iter().map(String::as_str).collect(),
            names[..30].iter().map(String::as_str).collect(),
        ];
        // With v0 = 0 the voltage is minus the correction; putting v0 within
        // 1e-12 of candidate 2's correction makes that voltage cancel.
        bank.v0 = C64::new(0., 0.);
        let correction = -bank.port_voltage(&candidates[2]).unwrap();
        bank.v0 = correction * (1. + 1e-12);
        let (mut accepted, mut refused) = (0, 0);
        for ids in &candidates {
            let (expected, diagnostics) = reference(&bank, ids);
            for threads in [0, 1, 2, 5, 8] {
                bank.lu_threads = threads;
                match (&expected, bank.port_voltage(ids)) {
                    (Ok(v), Ok(got)) => {
                        assert_eq!(
                            (got.re.to_bits(), got.im.to_bits()),
                            (v.re.to_bits(), v.im.to_bits())
                        );
                        assert_eq!(bank.last_diagnostics, diagnostics, "threads {threads}");
                        accepted += 1;
                    }
                    (Err(message), Err(got)) => {
                        assert_eq!(&got.message, message, "threads {threads}");
                        if !diagnostics.is_null() {
                            assert_eq!(bank.last_diagnostics, diagnostics, "threads {threads}");
                        }
                        refused += 1;
                    }
                    (want, got) => panic!("threads {threads}: {want:?} vs {got:?}"),
                }
            }
        }
        // Two accepted; one refused by cancellation and one as exactly singular.
        assert_eq!((accepted, refused), (10, 10));
    }
}
