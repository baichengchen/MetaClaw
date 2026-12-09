//! Congruence-reduced local E replacement in the Tierens hybrid scheme
//! (`reduction_embedding.py`).
//!
//! With `e_I = V q`, `V^T V = I`, Galerkin projection of the modified-storage
//! descriptor replaces `C_I` by `C_I V` and `R_I` by `V^T R_I V`; the retained
//! magnetic state couples both ways in the same step. Construction follows
//! the Python arithmetic: `C_I V` is the `csr_matvecs` product restricted to
//! touched rows (sorted accumulation, exact), `G = (dt C_I V)^T (dt C_I V)` in
//! `csc_matmat` order, `old = I - dt L/2 - G/4`, `A = I + dt L/2 + G/4`. The
//! BLAS products (`V^T R V`, port voltages), LAPACK SVD/Cholesky/QR differ by
//! roundoff; SVD column signs are a library convention and every propagated
//! field is invariant to them. Qualification covers the supplied
//! explicit-region source span, zero initial state, frozen horizons and the
//! tested loads only; it never certifies RF terminals or a changed operator.
//! The unused Python diagnostic `reference_step` is not ported.
use super::csr::Csr;
use super::error::{GenericError, GenericResult};
use super::interface::{HybridOptions, HybridStepper, LocalExecution, LocalSolve};
use super::kernel::Pulse;
use super::mesh::YeeMesh;
use super::native::loss_coefficients;
use super::observations::ObservationState;
use super::state::YeeState;
use crate::local_coupling::dense::{C64, CDense, Dense, Lu, matrix_rank, thin_svd};
use crate::local_coupling::scalar::{Precisioned, Real, cholesky};
use crate::local_coupling::scattering::{extract_scattering, power_waves};
use crate::local_coupling::schur_cache::DenseFactor;
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::time::Instant;

pub const IMPLEMENTATION: &str = "tierens_congruence_reduced_local_e/1";

/// Steppers usable by the calibration trajectories.
pub trait LocalStepping<T: Real> {
    fn local_indices(&self) -> &[usize];
    fn new_state(&self, lanes: usize) -> GenericResult<YeeState<T>>;
    fn step_with(&mut self, state: &mut YeeState<T>, drive: Option<&[T]>) -> GenericResult<()>;
    fn cb(&self) -> &[T];
}
impl<T: Real> LocalStepping<T> for HybridStepper<T> {
    fn local_indices(&self) -> &[usize] {
        &self.indices
    }
    fn new_state(&self, lanes: usize) -> GenericResult<YeeState<T>> {
        self.zero_state(lanes)
    }
    fn step_with(&mut self, state: &mut YeeState<T>, drive: Option<&[T]>) -> GenericResult<()> {
        self.step(state, drive)
    }
    fn cb(&self) -> &[T] {
        &self.execution.cb
    }
}
impl<T: Real> LocalStepping<T> for ReducedHybridStepper<T> {
    fn local_indices(&self) -> &[usize] {
        &self.indices
    }
    fn new_state(&self, lanes: usize) -> GenericResult<YeeState<T>> {
        self.zero_state(lanes)
    }
    fn step_with(&mut self, state: &mut YeeState<T>, drive: Option<&[T]>) -> GenericResult<()> {
        self.step(state, drive)
    }
    fn cb(&self) -> &[T] {
        &self.execution.cb
    }
}

/// `ReducedHybridStepper`.
#[derive(Clone, Debug)]
pub struct ReducedHybridStepper<T> {
    pub mesh: Arc<YeeMesh>,
    pub dt_s: f64,
    pub indices: Vec<usize>,
    /// Row-major `(local, rank)` basis in field precision.
    pub basis: Vec<T>,
    pub rank: usize,
    pub roundoff_tolerance: f64,
    pub admitted_dt_s: f64,
    pub execution: LocalExecution<T>,
    pub factorization_count: usize,
    pub solve_count: usize,
    pub preparation: Map<String, Value>,
    /// Orthonormal qualified source span `(ne, p)` and its horizon.
    pub qualified_source_basis: Option<(Vec<T>, usize)>,
    pub qualified_horizon_steps: Option<usize>,
}

impl<T: Real> ReducedHybridStepper<T> {
    /// `basis` is row-major `(local, rank)`; values are rounded to `T`.
    pub fn new(
        mesh: Arc<YeeMesh>,
        dt_s: f64,
        implicit_e_indices: &[usize],
        basis: &[f64],
        rank: usize,
        qualification: Option<Value>,
    ) -> GenericResult<Self> {
        Self::bounded(
            mesh,
            dt_s,
            implicit_e_indices,
            basis,
            rank,
            qualification,
            2048,
            64 * 1024 * 1024,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bounded(
        mesh: Arc<YeeMesh>,
        dt_s: f64,
        implicit_e_indices: &[usize],
        basis: &[f64],
        rank: usize,
        qualification: Option<Value>,
        max_local_states: usize,
        max_factor_bytes: usize,
    ) -> GenericResult<Self> {
        let started = Instant::now();
        let eps = T::EPSILON.to_f64();
        let roundoff_tolerance = 1e-10f64.max(32. * eps);
        let ne = mesh.ne();
        let n = implicit_e_indices.len();
        let mut unique = implicit_e_indices.to_vec();
        unique.sort_unstable();
        unique.dedup();
        if n == 0 || unique.len() != n || unique.iter().any(|&i| i >= ne) || n >= ne {
            return Err(GenericError::value(
                "a proper bounded local electric region is required",
            ));
        }
        if implicit_e_indices.windows(2).any(|w| w[0] >= w[1]) {
            return Err(GenericError::value(
                "basis ordering requires sorted unique local indices",
            ));
        }
        let v: Vec<T> = basis.iter().map(|&x| T::from_f64(x)).collect();
        let tol = 1e-12f64.max(16. * eps);
        let orthonormal = rank > 0
            && rank <= n
            && v.len() == n * rank
            && v.iter().all(|x| x.is_finite())
            && (0..rank).all(|i| {
                (0..rank).all(|j| {
                    let mut g = T::ZERO;
                    for k in 0..n {
                        g += v[k * rank + i] * v[k * rank + j];
                    }
                    let target = if i == j { 1. } else { 0. };
                    (g.to_f64() - target).abs() <= tol + tol * target
                })
            });
        if !orthonormal {
            return Err(GenericError::value(
                "orthonormal finite local energy-coordinate basis required",
            ));
        }
        let touched_bound = mesh.nh().min(4 * n);
        let dense_bound = (2 * touched_bound * rank + 8 * rank * rank + v.len()) * T::BYTES;
        if n > max_local_states.min(2048) || dense_bound > max_factor_bytes {
            return Err(GenericError::memory(
                "bounded reduced factor exceeds admission",
            ));
        }
        let curl = mesh.curl.cast::<T>();
        let mut removed = vec![false; ne];
        for &i in implicit_e_indices {
            removed[i] = true;
        }
        let explicit = curl.without_columns(&removed);
        let local = curl.select_columns(implicit_e_indices);
        let touched = local.touched_rows();
        // Sparse @ dense restricted to touched rows, csr_matvecs order.
        let mut triplets = Vec::new();
        for &h in &touched {
            let mut row = vec![T::ZERO; rank];
            for k in local.indptr[h]..local.indptr[h + 1] {
                let a = local.data[k];
                let j = local.indices[k];
                for (c, slot) in row.iter_mut().enumerate() {
                    *slot += a * v[j * rank + c];
                }
            }
            for (c, &value) in row.iter().enumerate() {
                if value != T::ZERO {
                    triplets.push((h, c, value));
                }
            }
        }
        let local_curl = Csr::from_triplets(mesh.nh(), rank, &triplets).eliminate_zeros();
        let bound = explicit.norm_bound();
        let admitted_dt_s = if bound != 0. {
            2. / bound
        } else {
            f64::INFINITY
        };
        if !dt_s.is_finite() || dt_s <= 0. || dt_s >= admitted_dt_s {
            return Err(GenericError::value(
                "reduced hybrid timestep violates explicit-region storage bound",
            ));
        }
        let dt = T::from_f64(dt_s);
        let (ca, cb) = loss_coefficients::<T>(&mesh.loss_rate, dt_s);
        let rates: Vec<T> = implicit_e_indices
            .iter()
            .map(|&i| T::from_f64(mesh.loss_rate[i]))
            .collect();
        let mut loss = vec![T::ZERO; rank * rank];
        for i in 0..rank {
            for j in 0..rank {
                let mut s = T::ZERO;
                for k in 0..n {
                    s += v[k * rank + i] * (rates[k] * v[k * rank + j]);
                }
                loss[i * rank + j] = s;
            }
        }
        let gram = local_curl.map(|x| x * dt).gram();
        let two = T::from_f64(2.);
        let four = T::from_f64(4.);
        let mut old_action = vec![T::ZERO; rank * rank];
        let mut matrix = vec![T::ZERO; rank * rank];
        for i in 0..rank {
            for j in 0..rank {
                let eye = if i == j { T::ONE } else { T::ZERO };
                let t = i * rank + j;
                old_action[t] = eye - dt * loss[t] / two - gram[t] / four;
                matrix[t] = eye + dt * loss[t] / two + gram[t] / four;
            }
        }
        let lower = cholesky::<T>(&matrix, rank).ok_or_else(|| {
            GenericError::arithmetic("reduced local matrix is not positive definite")
        })?;
        let factor_nnz = lower.iter().filter(|x| **x != T::ZERO).count();
        let solve = if T::BYTES == 4 {
            LocalSolve::DenseF32(Arc::new(DenseFactor {
                n: rank,
                lower: T::wrap(lower),
            }))
        } else {
            LocalSolve::DenseF64(Arc::new(DenseFactor {
                n: rank,
                lower: T::wrap(lower),
            }))
        };
        let interface = touched.len();
        let preparation = json!({
            "implementation": IMPLEMENTATION, "factorization_count": 1,
            "precision": T::NAME, "factor_precision": T::NAME, "mixed_factor_precision": false,
            "basis_precision": T::NAME, "dense_embedding_rows": interface,
            "dense_embedding_bytes": interface * rank * T::BYTES,
            "dense_preparation_bound_bytes": dense_bound,
            "global_sparse_metadata_bytes": local_curl.scipy_bytes() - T::BYTES * local_curl.nnz(),
            "local_factor_dimension": rank, "unreduced_local_dimension": n,
            "factor_nnz": factor_nnz, "factor_bytes": rank * rank * T::BYTES, "basis_bytes": v.len() * T::BYTES,
            "local_workspace_bytes": 2 * rank * rank * T::BYTES,
            "interface_magnetic_dimension": interface,
            "prepare_seconds": started.elapsed().as_secs_f64(), "admitted_dt_s": admitted_dt_s,
            "actual_region_modes": [
                {"region": "bulk", "representation": "explicit_bulk", "electric_count": ne - n},
                {"region": "local_0", "representation": "reduced_response", "electric_indices": implicit_e_indices,
                 "full_dimension": n, "reduced_dimension": rank}],
            "qualification": qualification.unwrap_or(Value::Null),
            "qualification_required_before_production": true,
            "nonconforming_refinement": false, "factor_ownership": "reduced_local_electric_region_only"
        });
        let execution = LocalExecution::new(
            implicit_e_indices.to_vec(),
            local_curl,
            Some(v.clone()),
            old_action,
            solve,
            explicit,
            ca,
            cb,
        );
        Ok(Self {
            mesh,
            dt_s,
            indices: implicit_e_indices.to_vec(),
            basis: v,
            rank,
            roundoff_tolerance,
            admitted_dt_s,
            execution,
            factorization_count: 1,
            solve_count: 0,
            preparation: preparation.as_object().cloned().unwrap_or_default(),
            qualified_source_basis: None,
            qualified_horizon_steps: None,
        })
    }

    pub fn zero_state(&self, lanes: usize) -> GenericResult<YeeState<T>> {
        YeeState::zeros(&self.mesh, lanes)
    }

    pub fn local_curl(&self) -> &Csr<T> {
        &self.execution.curl
    }
    pub fn old_action(&self) -> &[T] {
        &self.execution.old_action
    }

    /// `||x - Q Q^T x|| <= tol * max(||x||, floor)` for an orthonormal `(rows, k)`.
    fn in_span(&self, q: &[T], k: usize, x: &[T], rows: usize, lanes: usize, floor: f64) -> bool {
        let mut residual = 0f64;
        let mut norm = 0f64;
        for l in 0..lanes {
            let mut c = vec![0f64; k];
            for (j, cj) in c.iter_mut().enumerate() {
                for i in 0..rows {
                    *cj += q[i * k + j].to_f64() * x[i * lanes + l].to_f64();
                }
            }
            for i in 0..rows {
                let xi = x[i * lanes + l].to_f64();
                let projected: f64 = (0..k).map(|j| q[i * k + j].to_f64() * c[j]).sum();
                residual += (xi - projected).powi(2);
                norm += xi * xi;
            }
        }
        residual.sqrt() <= self.roundoff_tolerance * norm.sqrt().max(floor)
    }

    /// `_check_chunk`: reduced subspace, zero-initial, horizon and source span.
    pub fn check_chunk(
        &self,
        state: &YeeState<T>,
        patterns: &[T],
        count: usize,
    ) -> GenericResult<()> {
        state.validate(&self.mesh, true)?;
        if patterns.len() != state.e.len() || patterns.iter().any(|x| !x.is_finite()) {
            return Err(GenericError::value(
                "Finite precision-matched source patterns required",
            ));
        }
        let lanes = state.lanes;
        let local: Vec<T> = self
            .indices
            .iter()
            .flat_map(|&i| state.e[i * lanes..(i + 1) * lanes].iter().copied())
            .collect();
        if !self.in_span(
            &self.basis,
            self.rank,
            &local,
            self.indices.len(),
            lanes,
            1e-12,
        ) {
            return Err(GenericError::value(
                "initial/checkpoint local field lies outside reduced subspace",
            ));
        }
        if let Some((q, p)) = &self.qualified_source_basis {
            if state.step == 0 && !state.is_zero() {
                return Err(GenericError::value(
                    "qualified reduced plan admits zero initial state only",
                ));
            }
            if state.step + count > self.qualified_horizon_steps.unwrap_or(0) {
                return Err(GenericError::value(
                    "reduced plan exceeds qualified observation horizon",
                ));
            }
            if !self.in_span(
                q,
                *p,
                patterns,
                self.mesh.ne(),
                lanes,
                T::MIN_POSITIVE.to_f64(),
            ) {
                return Err(GenericError::value(
                    "source lies outside qualified reduced source span",
                ));
            }
        }
        Ok(())
    }

    pub fn advance_observed(
        &mut self,
        state: &mut YeeState<T>,
        patterns: &[T],
        pulse: Pulse<'_, T>,
        observer: Option<&mut ObservationState<T>>,
        local_pulse: Option<Pulse<'_, T>>,
    ) -> GenericResult<()> {
        self.check_chunk(state, patterns, pulse.steps())?;
        let start = state.step;
        let result = self.execution.advance_observed(
            &self.mesh,
            self.dt_s,
            state,
            patterns,
            pulse,
            observer,
            local_pulse,
        );
        self.solve_count += state.step - start;
        self.preparation.insert(
            "execution_workspace_bytes".into(),
            json!(self.execution.workspace_bytes()),
        );
        result.map(|_| ())
    }

    pub fn step(&mut self, state: &mut YeeState<T>, drive: Option<&[T]>) -> GenericResult<()> {
        let zeros;
        let drive = match drive {
            Some(d) => d,
            None => {
                zeros = vec![T::ZERO; state.e.len()];
                &zeros
            }
        };
        let one = [T::ONE];
        self.advance_observed(
            state,
            drive,
            Pulse {
                values: &one,
                stride: 1,
            },
            None,
            None,
        )
    }

    /// Modified storage in field precision (the Python reduced energy does
    /// not widen to FP64).
    pub fn energy(&self, state: &YeeState<T>) -> Vec<f64> {
        let lanes = state.lanes;
        let ce = self.execution.explicit.matvec_lanes(&state.e, lanes);
        let half = T::from_f64(0.5);
        let half_dt = T::from_f64(0.5 * self.dt_s);
        (0..lanes)
            .map(|l| {
                let mut se = T::ZERO;
                let mut sh = T::ZERO;
                let mut sc = T::ZERO;
                for i in 0..state.e.len() / lanes {
                    se += state.e[i * lanes + l] * state.e[i * lanes + l];
                }
                for i in 0..state.h.len() / lanes {
                    sh += state.h[i * lanes + l] * state.h[i * lanes + l];
                    sc += state.h[i * lanes + l] * ce[i * lanes + l];
                }
                (half * se + half * sh - half_dt * sc).to_f64()
            })
            .collect()
    }

    pub fn electric_time_offsets_s(&self) -> Vec<f64> {
        let mut offsets = vec![0.; self.mesh.ne()];
        for &i in &self.indices {
            offsets[i] = -0.5 * self.dt_s;
        }
        offsets
    }
}

/// `_basis_trajectory`: local snapshots `(n, steps*lanes)` and midpoint
/// generalized voltages `(steps, p, p)` in FP64.
pub fn basis_trajectory<T: Real, S: LocalStepping<T>>(
    stepper: &mut S,
    patterns: &[T],
    p: usize,
    pulse: &[f64],
) -> GenericResult<(Dense, Vec<f64>)> {
    let mut state = stepper.new_state(p)?;
    let indices = stepper.local_indices().to_vec();
    let n = indices.len();
    let ne = patterns.len() / p;
    let mut snapshots = vec![0f64; n * pulse.len() * p];
    let mut voltages = Vec::with_capacity(pulse.len() * p * p);
    for (s, &value) in pulse.iter().enumerate() {
        let previous = state.e.clone();
        let sample = T::from_f64(value);
        let drive: Vec<T> = patterns.iter().map(|&x| x * sample).collect();
        stepper.step_with(&mut state, Some(&drive))?;
        for (k, &i) in indices.iter().enumerate() {
            for l in 0..p {
                snapshots[k * pulse.len() * p + s * p + l] = state.e[i * p + l].to_f64();
            }
        }
        for a in 0..p {
            for b in 0..p {
                let mut v = 0f64;
                for i in 0..ne {
                    let mid = (0.5 * (previous[i * p + b] + state.e[i * p + b]).to_f64()).to_f64();
                    v += patterns[i * p + a].to_f64() * mid;
                }
                voltages.push(v);
            }
        }
    }
    Ok((Dense::new(n, pulse.len() * p, snapshots)?, voltages))
}

/// `_coherent_loaded_comparison`: full versus reduced with an exactly solved
/// passive load loop (no delay).
pub fn coherent_loaded_comparison<T: Real>(
    full: &mut HybridStepper<T>,
    reduced: &mut ReducedHybridStepper<T>,
    patterns: &[T],
    p: usize,
    signals: &[f64],
    load: &Dense,
) -> GenericResult<(f64, f64)> {
    let ne = patterns.len() / p;
    let cb = full.execution.cb.clone();
    let mut feedthrough = Dense::zeros(p, p);
    for a in 0..p {
        for b in 0..p {
            let mut v = T::ZERO;
            for i in 0..ne {
                v += patterns[i * p + a] * (cb[i] * patterns[i * p + b]);
            }
            feedthrough.set(a, b, 0.5 * v.to_f64());
        }
    }
    let loop_matrix = Dense::identity(p).add(&load.matmul(&feedthrough));
    let lu = Lu::factor(&loop_matrix)?;
    let mut states = [full.zero_state(1)?, reduced.zero_state(1)?];
    let (mut od, mut ov, mut sd, mut sv) = (0f64, 0f64, 0f64, 0f64);
    let steps = signals.len() / p;
    let project = |e0: &[T], e1: &[T]| -> Vec<f64> {
        (0..p)
            .map(|a| {
                (0..ne)
                    .map(|i| patterns[i * p + a].to_f64() * (0.5 * (e0[i] + e1[i]).to_f64()))
                    .sum()
            })
            .collect()
    };
    for s in 0..steps {
        let signal = &signals[s * p..(s + 1) * p];
        let mut outputs: Vec<Vec<f64>> = Vec::new();
        for which in 0..2 {
            let state = &mut states[which];
            let mut predicted = state.clone();
            if which == 0 {
                full.step(&mut predicted, None)?;
            } else {
                reduced.step(&mut predicted, None)?;
            }
            let free = project(&state.e, &predicted.e);
            let loaded = load.matvec(&free);
            let rhs: Vec<f64> = signal.iter().zip(&loaded).map(|(a, b)| a - b).collect();
            let current = lu.solve_vector(&rhs);
            let drive: Vec<T> = (0..ne)
                .map(|i| {
                    T::from_f64(
                        (0..p)
                            .map(|a| patterns[i * p + a].to_f64() * current[a])
                            .sum(),
                    )
                })
                .collect();
            let previous = state.e.clone();
            if which == 0 {
                full.step(state, Some(&drive))?;
            } else {
                reduced.step(state, Some(&drive))?;
            }
            outputs.push(project(&previous, &state.e));
        }
        od += outputs[0]
            .iter()
            .zip(&outputs[1])
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>();
        ov += outputs[0].iter().map(|a| a * a).sum::<f64>();
        let (a, b) = (&states[0], &states[1]);
        sd +=
            a.e.iter()
                .zip(&b.e)
                .chain(a.h.iter().zip(&b.h))
                .map(|(x, y)| (x.to_f64() - y.to_f64()).powi(2))
                .sum::<f64>();
        sv +=
            a.e.iter()
                .chain(&a.h)
                .map(|x| x.to_f64().powi(2))
                .sum::<f64>();
    }
    Ok(((od / ov.max(1e-24)).sqrt(), (sd / sv.max(1e-24)).sqrt()))
}

/// Calibration/validation horizons and the rank cap of `prepare_reduced_hybrid`.
#[derive(Clone, Copy, Debug)]
pub struct ReductionOptions {
    pub max_rank: Option<usize>,
    pub calibration_steps: usize,
    pub validation_steps: usize,
}
impl Default for ReductionOptions {
    fn default() -> Self {
        Self {
            max_rank: None,
            calibration_steps: 96,
            validation_steps: 192,
        }
    }
}

/// Orthonormal basis of the column span (`qr(..., mode='economic')[0]`, up to
/// column signs), Householder-equivalent modified Gram-Schmidt in FP64.
fn orthonormal_columns(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut q = a.to_vec();
    for j in 0..cols {
        for _ in 0..2 {
            for k in 0..j {
                let dot: f64 = (0..rows).map(|i| q[i * cols + k] * q[i * cols + j]).sum();
                for i in 0..rows {
                    q[i * cols + j] -= dot * q[i * cols + k];
                }
            }
        }
        let norm = (0..rows)
            .map(|i| q[i * cols + j].powi(2))
            .sum::<f64>()
            .sqrt();
        for i in 0..rows {
            q[i * cols + j] /= norm;
        }
    }
    q
}

/// `prepare_reduced_hybrid`: calibrate once, then qualify the fixed rank on
/// disjoint coherent/load holdouts. Returns the stepper and the proof; a
/// failed proof is the `Err` payload's second element.
pub fn prepare_reduced_hybrid<T: Real>(
    mesh: Arc<YeeMesh>,
    dt_s: f64,
    implicit_e_indices: &[usize],
    source_patterns: Option<(&[T], usize)>,
    options: ReductionOptions,
) -> Result<(ReducedHybridStepper<T>, Value), (GenericError, Option<Value>)> {
    let started = Instant::now();
    let fail = |e: GenericError| (e, None);
    let (patterns, p) = source_patterns.ok_or_else(|| {
        fail(GenericError::value(
            "reduction needs explicit source coverage; uncompressed fallback required",
        ))
    })?;
    let ne = mesh.ne();
    let full_rank = patterns.len() == ne * p
        && p > 0
        && p <= 8
        && patterns.iter().all(|x| x.is_finite())
        && Dense::new(ne, p, patterns.iter().map(|x| x.to_f64()).collect())
            .and_then(|d| matrix_rank(&d))
            .is_ok_and(|r| r == p);
    if !full_rank {
        return Err(fail(GenericError::value(
            "bounded full-column-rank source coverage required",
        )));
    }
    if implicit_e_indices
        .iter()
        .any(|&i| (0..p).any(|l| patterns[i * p + l] != T::ZERO))
    {
        return Err(fail(GenericError::value(
            "embedded reduction qualifier currently admits explicit-region source supports only",
        )));
    }
    let (cal, val) = (options.calibration_steps, options.validation_steps);
    if !(32..=512).contains(&cal) || !(cal < val && val <= 1024) {
        return Err(fail(GenericError::value(
            "bounded calibration and longer independent holdout required",
        )));
    }
    if options.max_rank == Some(0) {
        return Err(fail(GenericError::value(
            "max_rank must be a positive integer fixed before validation",
        )));
    }
    let mut full = HybridStepper::<T>::new(
        Arc::clone(&mesh),
        dt_s,
        implicit_e_indices,
        HybridOptions::default(),
    )
    .map_err(fail)?;
    let n = full.indices.len();
    let calibration_started = Instant::now();
    let training: Vec<f64> = (0..cal)
        .map(|k| {
            let z = (k as f64 - 0.25 * cal as f64) / (0.09 * cal as f64);
            (-(z * z)).exp()
        })
        .collect();
    let (snapshots, _) = basis_trajectory(&mut full, patterns, p, &training).map_err(fail)?;
    let (vectors, singular) = thin_svd(&snapshots).map_err(|e| fail(e.into()))?;
    if singular[0] <= 1e-30 {
        return Err(fail(GenericError::value(
            "local region unexcited by declared calibration source span",
        )));
    }
    let cutoff = 1e-9f64.max(32. * T::EPSILON.to_f64());
    let mut rank = singular
        .iter()
        .filter(|&&s| s > singular[0] * cutoff)
        .count();
    if let Some(m) = options.max_rank {
        rank = rank.min(m);
    }
    if !(0 < rank && rank < n) {
        return Err(fail(GenericError::value(
            "rank_too_large: calibration requires uncompressed local state",
        )));
    }
    let basis: Vec<f64> = (0..n)
        .flat_map(|i| (0..rank).map(move |j| (i, j)))
        .map(|(i, j)| T::from_f64(vectors.get(i, j)).to_f64())
        .collect();
    let calibration_seconds = calibration_started.elapsed().as_secs_f64();
    let mut reduced = ReducedHybridStepper::<T>::new(
        Arc::clone(&mesh),
        dt_s,
        &full.indices.clone(),
        &basis,
        rank,
        None,
    )
    .map_err(fail)?;
    let validation_started = Instant::now();
    let nn: Vec<f64> = (0..val).map(|k| k as f64).collect();
    let envelope: Vec<f64> = nn
        .iter()
        .map(|&k| {
            let z = (k - 0.19 * val as f64) / (0.07 * val as f64);
            (-(z * z)).exp()
        })
        .collect();
    let pulse: Vec<f64> = nn
        .iter()
        .zip(&envelope)
        .map(|(&k, &e)| {
            if k > 0.5 * val as f64 {
                0.
            } else {
                e * (0.23 * k).cos()
            }
        })
        .collect();
    let (_, full_v) = basis_trajectory(&mut full, patterns, p, &pulse).map_err(fail)?;
    let (_, reduced_v) = basis_trajectory(&mut reduced, patterns, p, &pulse).map_err(fail)?;
    let digital = [0.06, 0.11, 0.18, 0.24, 0.31];
    let reference: Vec<f64> = (0..p)
        .map(|l| {
            let mut s = T::ZERO;
            for i in 0..ne {
                s += patterns[i * p + l] * patterns[i * p + l];
            }
            (T::from_f64(dt_s) * s).to_f64()
        })
        .collect();
    let mut s_errors = Vec::new();
    let mut conditions = Vec::new();
    for theta in digital {
        let phase: Vec<C64> = nn
            .iter()
            .map(|&k| C64::from_polar(1., -theta * (k + 0.5)))
            .collect();
        let dot: C64 = phase.iter().zip(&pulse).map(|(a, &b)| a * b).sum();
        let mut current = CDense::zeros(p, p);
        for a in 0..p {
            current.data[a * p + a] = dot;
        }
        let mut sv = Vec::new();
        for voltages in [&full_v, &reduced_v] {
            let mut voltage = CDense::zeros(p, p);
            for (s, ph) in phase.iter().enumerate() {
                for t in 0..p * p {
                    voltage.data[t] += ph * voltages[s * p * p + t];
                }
            }
            let (incident, reflected) =
                power_waves(&voltage, &current, &reference).map_err(|e| fail(e.into()))?;
            let (s, condition) =
                extract_scattering(&incident, &reflected).map_err(|e| fail(e.into()))?;
            sv.push(s);
            conditions.push(condition);
        }
        s_errors.push(
            sv[0]
                .data
                .iter()
                .zip(&sv[1].data)
                .map(|(a, b)| (a - b).norm())
                .fold(0f64, f64::max),
        );
    }
    let mut signals = vec![0f64; val * p];
    for (k, (&kk, &e)) in nn.iter().zip(&envelope).enumerate() {
        if kk > 0.5 * val as f64 {
            continue;
        }
        for i in 0..p {
            signals[k * p + i] = e * ((0.13 + 0.04 * i as f64) * kk + 0.37 * i as f64).sin();
        }
    }
    let mut load = Dense::zeros(p, p);
    for a in 0..p {
        for b in 0..p {
            let eye = if a == b { 1. } else { 0. };
            load.set(
                a,
                b,
                0.05 * (eye + 1. / p as f64) / (reference[a] * reference[b]).sqrt(),
            );
        }
    }
    let open = coherent_loaded_comparison(
        &mut full,
        &mut reduced,
        patterns,
        p,
        &signals,
        &Dense::zeros(p, p),
    )
    .map_err(fail)?;
    let loaded = coherent_loaded_comparison(&mut full, &mut reduced, patterns, p, &signals, &load)
        .map_err(fail)?;
    let heldout = json!([
        {"case_id": "coherent_source_off", "load": "open", "output_relative_error": open.0, "EH_state_relative_error": open.1},
        {"case_id": "coherent_shared_passive_load", "load": (0..p).map(|a| (0..p).map(|b| load.get(a, b)).collect::<Vec<_>>()).collect::<Vec<_>>(),
         "output_relative_error": loaded.0, "EH_state_relative_error": loaded.1}
    ]);
    let field_error = open.1.max(loaded.1);
    let output_error = open.0.max(loaded.0);
    let s_error = s_errors.iter().copied().fold(0f64, f64::max);
    let passed = field_error <= 0.05 && output_error <= 0.005 && s_error <= 0.005;
    let proof = json!({
        "qualified": passed, "mode": "hybrid_response", "full_local_dimension": n,
        "reduced_local_dimension": rank, "basis_bytes": n * rank * 8,
        "calibration_case_ids": ["gaussian_basis_calibration"],
        "heldout_case_ids": ["modulated_multiport", "coherent_source_off", "coherent_shared_passive_load"],
        "heldout": heldout, "calibration_steps": cal, "validation_steps": val,
        "training_relative_singular_cutoff": cutoff, "digital_frequencies_radians": digital,
        "field_precision": T::NAME, "factor_precision": T::NAME,
        "qualification_scope": "Listed calibration/holdout waveforms and digital frequencies only; production requires exact-workload qualification",
        "production_workload_qualified": false,
        "max_complex_S_absolute_error": s_error, "max_EH_state_relative_error": field_error,
        "max_output_relative_error": output_error,
        "max_incident_condition": conditions.iter().copied().fold(0f64, f64::max),
        "thresholds": {"complex_S_absolute": 0.005, "output_relative": 0.005, "EH_relative": 0.05, "absolute_floor": 1e-12},
        "calibration_seconds": calibration_seconds, "validation_seconds": validation_started.elapsed().as_secs_f64(),
        "total_prepare_seconds": started.elapsed().as_secs_f64(),
        "source_basis_count": p, "initial_state_coverage": "zero_only",
        "runtime_source_span_enforced": true, "runtime_horizon_enforced": true,
        "source_span_coverage": "exact supplied explicit-region generalized source columns",
        "normalization": "internal power-conjugate coordinates; dt times source norm squared reference; RMS-compatible ratios",
        "reference_resistance": reference,
        "physical_RF_terminal_qualification": false, "geometry_binding": "current compiled mesh/operator only",
        "not_qualified": ["unseen source subspaces", "nonzero initial state", "changed geometry/material", "RFIC terminals"],
        "rejection_reason": if passed { Value::Null } else { json!("error_not_met") }
    });
    reduced
        .preparation
        .insert("qualification".into(), proof.clone());
    reduced.preparation.insert(
        "prepare_seconds".into(),
        proof["total_prepare_seconds"].clone(),
    );
    if !passed {
        return Err((
            GenericError::value("error_not_met: fixed reduced basis failed held-out qualification"),
            Some(proof),
        ));
    }
    let widened: Vec<f64> = patterns.iter().map(|x| x.to_f64()).collect();
    let q = orthonormal_columns(&widened, ne, p);
    reduced.qualified_source_basis = Some((q.iter().map(|&x| T::from_f64(x)).collect(), p));
    reduced.qualified_horizon_steps = Some(val);
    Ok((reduced, proof))
}

/// Basis precision wrapper used by checkpoints.
pub fn basis_precisioned<T: Real>(stepper: &ReducedHybridStepper<T>) -> Precisioned {
    T::wrap(stepper.basis.clone())
}
