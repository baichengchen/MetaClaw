//! Filter Studio search and Hydra matrix seed (`branched_studio.run_search` and its helpers,
//! `hydra_pcb.matrix_seed_rows` / `seed_design` / `circuit_targets`).
//!
//! Model scope is unchanged: every score and candidate is the quasi-static network of the drawn
//! dimensions (`crate::filter`), never a full-wave or Maxwell solve, and the coupling-matrix fit only
//! proposes start points.
//!
//! Relation to the pinned Python stack (NumPy 2.4.6 / SciPy 1.17.1 in
//! `python/simulation/requirements-hfss-runtime.txt`):
//! * random draws are a translation of NumPy's `default_rng(seed)` paths the search uses (PCG64,
//!   ziggurat normal, Lemire bounded integers with the PCG64 32-bit buffer, Cauchy, uniform);
//!   equality with the pinned NumPy is checked against NumPy's documented values and the oracle
//!   stream (`search::rng` tests);
//! * the polish is a translation of SciPy's bounded Trust Region Reflective `least_squares` and the
//!   coupling-matrix fit of MINPACK `lmder`, with this module's own QR/Jacobi SVD where SciPy calls
//!   LAPACK.  Results are not bit-identical; `tests/filter_search.rs` states the bounds it asserts
//!   (population stage relative 1e-9; anything downstream of a least-squares solve absolute 1e-6) and
//!   the ignored differential records the measured differences.  The source itself documents that
//!   its polish is not bit-reproducible between calls;
//! * `np.argsort` defaults are replaced by a stable sort, which can differ from NumPy only in the
//!   order of exactly tied rank keys;
//! * wall-clock decisions use the caller's clock, so identical results require identical clock
//!   readings (tests and fixtures use a frozen clock).
mod engine;
mod hydra_fit;
mod lsq;
pub(crate) mod rng;
pub(crate) mod score;
mod seeds;

use crate::filter::candidate::candidate;
use crate::filter::context::context;
use crate::filter::spec::R;
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub use engine::{normalize_search, run_search, validate_search_inputs, SearchControl};

/// Schema of a [`run_search`] result.
pub const RESULT_SCHEMA: &str = engine::RESULT_SCHEMA;

/// `run_search` with a real monotonic clock started now and an atomic stop flag.
pub fn run_search_until_stopped(spec: &Value, search: &Value, stop: &AtomicBool, progress: &mut dyn FnMut(Value)) -> R<Value> {
    let start = Instant::now();
    let clock = move || start.elapsed().as_secs_f64();
    let stop_fn = || stop.load(Ordering::Relaxed);
    let mut control = SearchControl { clock: &clock, stop: &stop_fn, progress };
    run_search(spec, search, &mut control)
}

/// `evaluate(spec, None)`: the best seed (coupling-matrix prototypes plus, with a
/// `hydra6_three_path` hint, the Hydra matrix rows) as the `seed-0` candidate.
pub fn evaluate_seed(spec: &Value) -> R<Value> {
    let ctx = context(spec)?;
    let (rows, _, _) = seeds::full_seed_design(&ctx)?;
    let x = rows.first().ok_or_else(|| "no seed rows".to_string())?;
    candidate(&ctx, x, "seed-0", "seed", "Seed from coupling-matrix design equations")
}

/// `hydra_pcb.seed_design(spec, scale_index)`: the matrix-derived physical seed as a named design.
pub fn hydra_seed_design(spec: &Value, scale_index: usize) -> R<Value> {
    let ctx = context(spec)?;
    seeds::hydra_seed_design(&ctx, scale_index)
}

/// `hydra_pcb.circuit_targets` + `hydra_pcb_targets` for a spec's `hydra6_three_path` hint on the
/// spec's drawn cross couplings: fitted matrix, dense residual, exactness and per-path targets.
pub fn hydra_circuit_targets(spec: &Value) -> R<Value> {
    let ctx = context(spec)?;
    let hint = ctx.spec.get("seed").filter(|h| h.is_object()).ok_or_else(|| "the spec carries no hydra6_three_path seed hint".to_string())?;
    let g = |k: &str| hint[k].as_f64().unwrap_or(0.0);
    let zeros: Vec<f64> = hint["tx_zeros"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
    let (fit, edges) = hydra_fit::circuit_targets(g("f0_hz"), g("bw_hz"), g("return_loss_db"), &zeros, &ctx.cross)?;
    Ok(hydra_fit::targets_json(&fit, g("f0_hz"), g("bw_hz"), &edges))
}

/// Seed rows, scores and groups for the coordinator's `evaluate(spec, None)` delegation.
pub(crate) fn seed_design(ctx: &crate::filter::context::Ctx) -> R<Vec<Vec<f64>>> {
    Ok(seeds::full_seed_design(ctx)?.0)
}

/// Deterministic run helper for tests and fixtures: a frozen clock (every wall-clock decision is
/// then decided by the generation budget) and no stop request.
pub fn run_search_frozen_clock(spec: &Value, search: &Value, progress: &mut dyn FnMut(Value)) -> R<Value> {
    let clock = || 0.0;
    let stop = || false;
    let mut control = SearchControl { clock: &clock, stop: &stop, progress };
    run_search(spec, search, &mut control)
}
