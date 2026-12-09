//! Congruence-reduced local E replacement in the Tierens hybrid scheme
//! (`reduction_embedding.py`) and the long-memory diagnostic core
//! (`long_memory.py`, without its YAML/NPZ campaign files).
//!
//! With `e_I = V q`, `V^T V = I` in metric-normalized E coordinates, Galerkin
//! projection replaces `C_I` by `C_I V` and `R_I` by `V^T R_I V`. The retained
//! magnetic state couples both ways in the same step; no stored external
//! waveform or artificial lag is used. Qualification covers the supplied
//! explicit-region source span, zero initial state, the frozen horizons and the
//! tested loads only; it never certifies RF terminals or a changed operator.
//! Calibration-basis column signs follow the SVD convention; every propagated
//! field is invariant to them.
use super::closed_pec::{
    Csr, HybridOptions, HybridStepper, KernelOperators, LocalSolve, Pulse, YeeOperator, YeeState,
    advance_kernel, electric_coefficients, modified_energy,
};
use super::dense::{C64, CDense, Dense, LocalError, LocalResult, Lu, thin_svd};
use super::scalar::{Real, cholesky};
use super::scattering::{extract_scattering, power_waves};

fn frobenius<T: Real>(values: impl Iterator<Item = T>) -> f64 {
    values.map(|v| v.to_f64() * v.to_f64()).sum::<f64>().sqrt()
}

/// Precision-T `A^T B` for row-major `(rows, a_cols)` and `(rows, b_cols)`.
fn t_matmul<T: Real>(a: &[T], b: &[T], rows: usize, a_cols: usize, b_cols: usize) -> Vec<T> {
    let mut out = vec![T::ZERO; a_cols * b_cols];
    for i in 0..a_cols {
        for j in 0..b_cols {
            let mut v = T::ZERO;
            for k in 0..rows {
                v += a[k * a_cols + i] * b[k * b_cols + j];
            }
            out[i * b_cols + j] = v;
        }
    }
    out
}

pub struct ReducedHybridStepper<T: Real> {
    ne: usize,
    nh: usize,
    dt_s: f64,
    indices: Vec<usize>,
    basis: Vec<T>,
    rank: usize,
    roundoff_tolerance: f64,
    explicit: Csr<T>,
    explicit_t: Csr<T>,
    local: Csr<T>,
    local_t: Csr<T>,
    ca: Vec<T>,
    cb: Vec<T>,
    old_action: Vec<T>,
    factor: Vec<T>,
    admitted_dt_s: f64,
    solve_count: usize,
    dense_embedding_rows: usize,
    qualified_source_basis: Option<(Vec<T>, usize)>,
    qualified_horizon_steps: Option<usize>,
}

impl<T: Real> ReducedHybridStepper<T> {
    /// `basis` is row-major `(local, rank)` in field precision.
    pub fn new(
        mesh: &YeeOperator<'_>,
        dt_s: f64,
        implicit_e_indices: &[usize],
        basis: &[f64],
        rank: usize,
        max_local_states: usize,
        max_factor_bytes: usize,
    ) -> LocalResult<Self> {
        let ne = mesh.ne();
        let nh = mesh.nh();
        let n = implicit_e_indices.len();
        if n == 0 || n >= ne || implicit_e_indices.iter().any(|&i| i >= ne) {
            return Err(LocalError::Value(
                "a proper bounded local electric region is required",
            ));
        }
        if implicit_e_indices.windows(2).any(|w| w[0] >= w[1]) {
            return Err(LocalError::Value(
                "basis ordering requires sorted unique local indices",
            ));
        }
        let v: Vec<T> = basis.iter().map(|&x| T::from_f64(x)).collect();
        let tolerance = 1e-12f64.max(16. * T::EPSILON.to_f64());
        let orthonormal = basis.len() == n * rank
            && rank > 0
            && rank <= n
            && v.iter().all(|x| x.is_finite())
            && {
                let gram = t_matmul(&v, &v, n, rank, rank);
                (0..rank * rank).all(|t| {
                    let expected = if t / rank == t % rank { 1. } else { 0. };
                    (gram[t].to_f64() - expected).abs() <= tolerance + tolerance * expected.abs()
                })
            };
        if !orthonormal {
            return Err(LocalError::Value(
                "orthonormal finite local energy-coordinate basis required",
            ));
        }
        let touched_bound = nh.min(4 * n);
        let dense_bound = (2 * touched_bound * rank + 8 * rank * rank + n * rank) * T::BYTES;
        if n > 2048usize.min(max_local_states) || dense_bound > max_factor_bytes {
            return Err(LocalError::Memory(
                "bounded reduced factor exceeds admission",
            ));
        }
        let mut mask = vec![false; ne];
        for &i in implicit_e_indices {
            mask[i] = true;
        }
        let curl = mesh.curl.cast::<T>();
        let explicit = curl.explicit_complement(&mask);
        let local_full = curl.select_columns(implicit_e_indices);
        // Restrict touched rows before the sparse-dense product, then embed.
        let mut local = Csr {
            rows: nh,
            cols: rank,
            indptr: vec![0],
            indices: Vec::new(),
            data: Vec::new(),
        };
        let mut touched = 0;
        for r in 0..nh {
            let range = local_full.indptr[r]..local_full.indptr[r + 1];
            if !range.is_empty() {
                touched += 1;
                let mut row = vec![T::ZERO; rank];
                for k in range {
                    for (c, value) in row.iter_mut().enumerate() {
                        *value += local_full.data[k] * v[local_full.indices[k] * rank + c];
                    }
                }
                for (c, value) in row.into_iter().enumerate() {
                    if value != T::ZERO {
                        local.indices.push(c);
                        local.data.push(value);
                    }
                }
            }
            local.indptr.push(local.indices.len());
        }
        let bound = explicit.operator_norm_bound();
        let admitted_dt_s = if bound != 0. {
            2. / bound
        } else {
            f64::INFINITY
        };
        if !dt_s.is_finite() || !(0. < dt_s && dt_s < admitted_dt_s) {
            return Err(LocalError::Value(
                "reduced hybrid timestep violates explicit-region storage bound",
            ));
        }
        let (ca, cb) = electric_coefficients::<T>(dt_s, mesh.loss_rate);
        let dt = T::from_f64(dt_s);
        let weighted: Vec<T> = (0..n * rank)
            .map(|t| T::from_f64(mesh.loss_rate[implicit_e_indices[t / rank]]) * v[t])
            .collect();
        let loss = t_matmul(&v, &weighted, n, rank, rank);
        let scaled: Vec<T> = local.data.iter().map(|&x| x * dt).collect();
        let mut gram = vec![T::ZERO; rank * rank];
        for r in 0..nh {
            let range = local.indptr[r]..local.indptr[r + 1];
            for a in range.clone() {
                for b in range.clone() {
                    gram[local.indices[a] * rank + local.indices[b]] += scaled[a] * scaled[b];
                }
            }
        }
        let two = T::ONE + T::ONE;
        let four = two + two;
        let mut old_action = vec![T::ZERO; rank * rank];
        let mut matrix = vec![T::ZERO; rank * rank];
        for t in 0..rank * rank {
            let eye = if t / rank == t % rank {
                T::ONE
            } else {
                T::ZERO
            };
            old_action[t] = eye - dt * loss[t] / two - gram[t] / four;
            matrix[t] = eye + dt * loss[t] / two + gram[t] / four;
        }
        let factor = cholesky(&matrix, rank).ok_or(LocalError::Arithmetic(
            "reduced local matrix is not positive definite",
        ))?;
        Ok(Self {
            ne,
            nh,
            dt_s,
            indices: implicit_e_indices.to_vec(),
            basis: v,
            rank,
            roundoff_tolerance: 1e-10f64.max(32. * T::EPSILON.to_f64()),
            explicit_t: explicit.transpose(),
            local_t: local.transpose(),
            explicit,
            local,
            ca,
            cb,
            old_action,
            factor,
            admitted_dt_s,
            solve_count: 0,
            dense_embedding_rows: touched,
            qualified_source_basis: None,
            qualified_horizon_steps: None,
        })
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn basis(&self) -> &[T] {
        &self.basis
    }
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
    pub fn admitted_dt_s(&self) -> f64 {
        self.admitted_dt_s
    }
    pub fn old_action(&self) -> &[T] {
        &self.old_action
    }
    pub fn factor(&self) -> &[T] {
        &self.factor
    }
    pub fn local_curl(&self) -> &Csr<T> {
        &self.local
    }
    pub fn explicit_curl(&self) -> &Csr<T> {
        &self.explicit
    }
    pub fn dense_embedding_rows(&self) -> usize {
        self.dense_embedding_rows
    }
    pub fn solve_count(&self) -> usize {
        self.solve_count
    }
    pub fn qualified_horizon_steps(&self) -> Option<usize> {
        self.qualified_horizon_steps
    }
    pub fn zero_state(&self, lanes: usize) -> LocalResult<YeeState<T>> {
        YeeState::zero(self.ne, self.nh, lanes)
    }
    fn local_outside_subspace(&self, state: &YeeState<T>) -> bool {
        let lanes = state.lanes;
        let (n, r) = (self.indices.len(), self.rank);
        let local: Vec<T> = (0..n * lanes)
            .map(|t| state.e[self.indices[t / lanes] * lanes + t % lanes])
            .collect();
        let q = t_matmul(&self.basis, &local, n, r, lanes);
        let mut delta = Vec::with_capacity(n * lanes);
        for j in 0..n {
            for l in 0..lanes {
                let mut v = T::ZERO;
                for k in 0..r {
                    v += self.basis[j * r + k] * q[k * lanes + l];
                }
                delta.push(local[j * lanes + l] - v);
            }
        }
        frobenius(delta.into_iter())
            > self.roundoff_tolerance * frobenius(local.into_iter()).max(1e-12)
    }
    fn check_qualified(
        &self,
        state: &YeeState<T>,
        patterns: &[T],
        count: usize,
    ) -> LocalResult<()> {
        let Some((q, p)) = &self.qualified_source_basis else {
            return Ok(());
        };
        if state.step == 0 && state.e.iter().chain(&state.h).any(|x| *x != T::ZERO) {
            return Err(LocalError::Value(
                "qualified reduced plan admits zero initial state only",
            ));
        }
        if state.step + count > self.qualified_horizon_steps.unwrap_or(0) {
            return Err(LocalError::Value(
                "reduced plan exceeds qualified observation horizon",
            ));
        }
        let lanes = state.lanes;
        let coefficients = t_matmul(q, patterns, self.ne, *p, lanes);
        let mut delta = Vec::with_capacity(patterns.len());
        for i in 0..self.ne {
            for l in 0..lanes {
                let mut v = T::ZERO;
                for k in 0..*p {
                    v += q[i * p + k] * coefficients[k * lanes + l];
                }
                delta.push(patterns[i * lanes + l] - v);
            }
        }
        if frobenius(delta.into_iter())
            > self.roundoff_tolerance
                * frobenius(patterns.iter().copied()).max(T::MIN_POSITIVE.to_f64())
        {
            return Err(LocalError::Value(
                "source lies outside qualified reduced source span",
            ));
        }
        Ok(())
    }
    /// Native compiled-scheme chunk (`advance_observed` without observer).
    pub fn advance(
        &mut self,
        state: &mut YeeState<T>,
        patterns: &[T],
        pulse: Pulse<'_, T>,
        local_pulse: Option<Pulse<'_, T>>,
    ) -> LocalResult<()> {
        if state.failed
            || state.e.len() != self.ne * state.lanes
            || state.h.len() != self.nh * state.lanes
            || state.e.iter().chain(&state.h).any(|x| !x.is_finite())
        {
            return Err(LocalError::Value(
                "finite contiguous matching FP32/FP64 electric/magnetic state required",
            ));
        }
        if patterns.len() != state.e.len() || patterns.iter().any(|x| !x.is_finite()) {
            return Err(LocalError::Value(
                "Finite precision-matched source patterns required",
            ));
        }
        if self.local_outside_subspace(state) {
            return Err(LocalError::Value(
                "initial/checkpoint local field lies outside reduced subspace",
            ));
        }
        let count = pulse.values.len() / pulse.stride.max(1);
        self.check_qualified(state, patterns, count)?;
        let ops = KernelOperators {
            explicit: &self.explicit,
            explicit_t: &self.explicit_t,
            local: &self.local,
            local_t: &self.local_t,
            indices: &self.indices,
            basis: Some(&self.basis),
            ca: &self.ca,
            cb: &self.cb,
            dt_s: self.dt_s,
        };
        let start = state.step;
        let result = advance_kernel::<T, T>(
            &ops,
            LocalSolve::Dense {
                action: &self.old_action,
                factor: &self.factor,
            },
            state,
            patterns,
            pulse,
            local_pulse.unwrap_or(pulse),
        );
        self.solve_count += state.step - start;
        result
    }
    pub fn step(&mut self, state: &mut YeeState<T>, drive: Option<&[T]>) -> LocalResult<()> {
        let zeros;
        let patterns = match drive {
            Some(d) => d,
            None => {
                zeros = vec![T::ZERO; state.e.len()];
                &zeros
            }
        };
        let one = [T::ONE];
        self.advance(state, patterns, Pulse::shared(&one), None)
    }
    pub fn energy(&self, state: &YeeState<T>) -> Vec<f64> {
        modified_energy(&self.explicit, self.dt_s, state)
    }
    pub fn electric_time_offsets_s(&self) -> Vec<f64> {
        let mut offsets = vec![0.; self.ne];
        for &i in &self.indices {
            offsets[i] = -0.5 * self.dt_s;
        }
        offsets
    }
}

/// Lane-major trajectory: local E snapshots, midpoint port voltages, state.
#[allow(clippy::type_complexity)]
fn basis_trajectory<T: Real>(
    mut step: impl FnMut(&mut YeeState<T>, &[T]) -> LocalResult<()>,
    zero: YeeState<T>,
    patterns: &[T],
    p: usize,
    indices: &[usize],
    pulse: &[f64],
) -> LocalResult<(Dense, Vec<Dense>, YeeState<T>)> {
    let mut state = zero;
    let ne = patterns.len() / p;
    let n = indices.len();
    let mut snapshots = Dense::zeros(n, pulse.len() * p);
    let mut voltages = Vec::with_capacity(pulse.len());
    for (s, &value) in pulse.iter().enumerate() {
        let previous = state.e.clone();
        let scale = T::from_f64(value);
        let drive: Vec<T> = patterns.iter().map(|&x| x * scale).collect();
        step(&mut state, &drive)?;
        for (j, &i) in indices.iter().enumerate() {
            for l in 0..p {
                snapshots.set(j, s * p + l, state.e[i * p + l].to_f64());
            }
        }
        let mid: Vec<T> = previous
            .iter()
            .zip(&state.e)
            .map(|(&a, &b)| T::HALF * (a + b))
            .collect();
        let v = t_matmul(patterns, &mid, ne, p, p);
        voltages.push(Dense::new(p, p, v.iter().map(|x| x.to_f64()).collect())?);
    }
    Ok((snapshots, voltages, state))
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoherentComparison {
    pub output_relative_error: f64,
    pub eh_state_relative_error: f64,
}

fn coherent_loaded_comparison<T: Real, F: Real>(
    full: &mut HybridStepper<T, F>,
    reduced: &mut ReducedHybridStepper<T>,
    patterns: &[T],
    p: usize,
    signals: &Dense,
    load: &Dense,
) -> LocalResult<CoherentComparison> {
    let ne = patterns.len() / p;
    let half_t: Vec<T> = patterns.iter().map(|&x| T::HALF * x).collect();
    let weighted: Vec<T> = (0..ne * p)
        .map(|t| full.cb()[t / p] * patterns[t])
        .collect();
    let feedthrough = t_matmul(&half_t, &weighted, ne, p, p);
    let feedthrough = Dense::new(p, p, feedthrough.iter().map(|x| x.to_f64()).collect())?;
    let loop_factor = Lu::factor(&Dense::identity(p).add(&load.matmul(&feedthrough)))?;
    let mut states = [full.zero_state(1)?, reduced.zero_state(1)?];
    let (mut od, mut ov, mut sd, mut sv) = (0f64, 0f64, 0f64, 0f64);
    let project = |state: &[T]| -> Vec<f64> {
        (0..p)
            .map(|c| {
                let mut v = T::ZERO;
                for i in 0..ne {
                    v += patterns[i * p + c] * state[i];
                }
                v.to_f64()
            })
            .collect()
    };
    for t in 0..signals.rows() {
        let mut outputs: Vec<Vec<f64>> = Vec::with_capacity(2);
        for which in 0..2 {
            let state = &mut states[which];
            let mut predicted = state.clone();
            if which == 0 {
                full.step(&mut predicted, None)?;
            } else {
                reduced.step(&mut predicted, None)?;
            }
            let mid: Vec<T> = state
                .e
                .iter()
                .zip(&predicted.e)
                .map(|(&a, &b)| T::HALF * (a + b))
                .collect();
            let free = project(&mid);
            let feedback = load.matvec(&free);
            let rhs: Vec<f64> = signals
                .row(t)
                .iter()
                .zip(&feedback)
                .map(|(s, f)| s - f)
                .collect();
            let current = loop_factor.solve_vector(&rhs);
            let drive: Vec<T> = (0..ne)
                .map(|i| {
                    let mut v = 0.;
                    for c in 0..p {
                        v += patterns[i * p + c].to_f64() * current[c];
                    }
                    T::from_f64(v)
                })
                .collect();
            let previous = state.e.clone();
            if which == 0 {
                full.step(state, Some(&drive))?;
            } else {
                reduced.step(state, Some(&drive))?;
            }
            let mid: Vec<T> = previous
                .iter()
                .zip(&state.e)
                .map(|(&a, &b)| T::HALF * (a + b))
                .collect();
            outputs.push(project(&mid));
        }
        od += outputs[0]
            .iter()
            .zip(&outputs[1])
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>();
        ov += outputs[0].iter().map(|a| a * a).sum::<f64>();
        let [a, b] = &states;
        let sq = |x: &[T], y: &[T]| {
            x.iter()
                .zip(y)
                .map(|(&u, &w)| (u.to_f64() - w.to_f64()).powi(2))
                .sum::<f64>()
        };
        sd += sq(&a.e, &b.e) + sq(&a.h, &b.h);
        sv +=
            a.e.iter()
                .chain(&a.h)
                .map(|x| x.to_f64().powi(2))
                .sum::<f64>();
    }
    Ok(CoherentComparison {
        output_relative_error: (od / ov.max(1e-24)).sqrt(),
        eh_state_relative_error: (sd / sv.max(1e-24)).sqrt(),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReducedQualification {
    pub qualified: bool,
    pub full_local_dimension: usize,
    pub reduced_local_dimension: usize,
    pub basis_bytes: usize,
    pub calibration_singular_values: Vec<f64>,
    pub coherent_source_off: CoherentComparison,
    pub coherent_shared_passive_load: CoherentComparison,
    pub shared_load: Dense,
    pub calibration_steps: usize,
    pub validation_steps: usize,
    pub training_relative_singular_cutoff: f64,
    pub digital_frequencies_radians: Vec<f64>,
    pub s_errors: Vec<f64>,
    pub max_complex_s_absolute_error: f64,
    pub max_eh_state_relative_error: f64,
    pub max_output_relative_error: f64,
    pub max_incident_condition: f64,
    pub reference_resistance: Vec<f64>,
    pub rejection_reason: Option<&'static str>,
}

pub const DIGITAL_FREQUENCIES: [f64; 5] = [0.06, 0.11, 0.18, 0.24, 0.31];

/// Calibrate once, then qualify the fixed rank on disjoint coherent/load
/// holdouts (`prepare_reduced_hybrid`). `patterns` is row-major `(ne, p)`.
/// A failed qualification returns the report with `qualified == false` and
/// the stepper withheld, mirroring the Python `error_not_met` refusal.
#[allow(clippy::too_many_arguments)]
pub fn prepare_reduced_hybrid<T: Real>(
    mesh: &YeeOperator<'_>,
    dt_s: f64,
    implicit_e_indices: &[usize],
    source_patterns: Option<&[f64]>,
    p: usize,
    max_rank: Option<usize>,
    calibration_steps: usize,
    validation_steps: usize,
) -> LocalResult<(Option<ReducedHybridStepper<T>>, ReducedQualification)> {
    let Some(source) = source_patterns else {
        return Err(LocalError::Value(
            "reduction needs explicit source coverage; uncompressed fallback required",
        ));
    };
    let ne = mesh.ne();
    let patterns: Vec<T> = source.iter().map(|&x| T::from_f64(x)).collect();
    let pattern_dense = Dense::new(ne, p.max(1), patterns.iter().map(|x| x.to_f64()).collect());
    let full_rank = pattern_dense.as_ref().is_ok_and(|m| {
        let s = super::dense::singular_values(m).unwrap_or_default();
        let tol = s.first().copied().unwrap_or(0.) * ne.max(p) as f64 * T::EPSILON.to_f64();
        s.iter().filter(|&&v| v > tol).count() == p
    });
    if p == 0
        || p > 8
        || source.len() != ne * p
        || patterns.iter().any(|x| !x.is_finite())
        || !full_rank
    {
        return Err(LocalError::Value(
            "bounded full-column-rank source coverage required",
        ));
    }
    if implicit_e_indices
        .iter()
        .any(|&i| i >= ne || (0..p).any(|c| patterns[i * p + c] != T::ZERO))
    {
        return Err(LocalError::Value(
            "embedded reduction qualifier currently admits explicit-region source supports only",
        ));
    }
    if !(32..=512).contains(&calibration_steps)
        || !(calibration_steps < validation_steps && validation_steps <= 1024)
    {
        return Err(LocalError::Value(
            "bounded calibration and longer independent holdout required",
        ));
    }
    if max_rank == Some(0) {
        return Err(LocalError::Value(
            "max_rank must be a positive integer fixed before validation",
        ));
    }
    let mut full =
        HybridStepper::<T, T>::new(mesh, dt_s, implicit_e_indices, HybridOptions::default())?;
    let n_local = implicit_e_indices.len();
    let training: Vec<f64> = (0..calibration_steps)
        .map(|n| {
            let n = n as f64;
            let c = calibration_steps as f64;
            (-((n - 0.25 * c) / (0.09 * c)).powi(2)).exp()
        })
        .collect();
    let sorted: Vec<usize> = full.indices().to_vec();
    let zero = full.zero_state(p)?;
    let (snapshots, _, _) = basis_trajectory(
        |s, d| full.step(s, Some(d)),
        zero,
        &patterns,
        p,
        &sorted,
        &training,
    )?;
    let (vectors, singular) = thin_svd(&snapshots)?;
    if singular[0] <= 1e-30 {
        return Err(LocalError::Value(
            "local region unexcited by declared calibration source span",
        ));
    }
    let cutoff = 1e-9f64.max(32. * T::EPSILON.to_f64());
    let mut rank = singular
        .iter()
        .filter(|&&s| s > singular[0] * cutoff)
        .count();
    if let Some(m) = max_rank {
        rank = rank.min(m);
    }
    if !(0 < rank && rank < n_local) {
        return Err(LocalError::Value(
            "rank_too_large: calibration requires uncompressed local state",
        ));
    }
    let basis = vectors.leading_columns(rank);
    let mut reduced = ReducedHybridStepper::<T>::new(
        mesh,
        dt_s,
        implicit_e_indices,
        basis.data(),
        rank,
        2048,
        64 * 1024 * 1024,
    )?;
    let validation: Vec<f64> = (0..validation_steps).map(|n| n as f64).collect();
    let v = validation_steps as f64;
    let envelope: Vec<f64> = validation
        .iter()
        .map(|n| (-((n - 0.19 * v) / (0.07 * v)).powi(2)).exp())
        .collect();
    let pulse: Vec<f64> = validation
        .iter()
        .zip(&envelope)
        .map(|(n, e)| {
            if *n > 0.5 * v {
                0.
            } else {
                e * (0.23 * n).cos()
            }
        })
        .collect();
    let zero = full.zero_state(p)?;
    let (_, full_v, _) = basis_trajectory(
        |s, d| full.step(s, Some(d)),
        zero,
        &patterns,
        p,
        &sorted,
        &pulse,
    )?;
    let zero = reduced.zero_state(p)?;
    let (_, reduced_v, _) = basis_trajectory(
        |s, d| reduced.step(s, Some(d)),
        zero,
        &patterns,
        p,
        implicit_e_indices,
        &pulse,
    )?;
    let dt_t = T::from_f64(dt_s);
    let reference: Vec<f64> = (0..p)
        .map(|c| {
            let mut sum = T::ZERO;
            for i in 0..ne {
                let x = patterns[i * p + c];
                sum += x * x;
            }
            (dt_t * sum).to_f64()
        })
        .collect();
    let mut s_errors = Vec::new();
    let mut conditions = Vec::new();
    for &theta in &DIGITAL_FREQUENCIES {
        let phase: Vec<C64> = validation
            .iter()
            .map(|n| C64::new(0., -theta * (n + 0.5)).exp())
            .collect();
        let weight: C64 = phase.iter().zip(&pulse).map(|(z, &p)| z * p).sum();
        let mut current = CDense::zeros(p, p);
        for i in 0..p {
            current.data[i * p + i] = weight;
        }
        let mut scattering = Vec::new();
        for voltages in [&full_v, &reduced_v] {
            let mut voltage = CDense::zeros(p, p);
            for (z, sample) in phase.iter().zip(voltages.iter()) {
                for (o, x) in voltage.data.iter_mut().zip(sample.data()) {
                    *o += z * x;
                }
            }
            let (incident, reflected) = power_waves(&voltage, &current, &reference)?;
            let (s, condition) = extract_scattering(&incident, &reflected)?;
            conditions.push(condition);
            scattering.push(s);
        }
        s_errors.push(
            scattering[0]
                .data
                .iter()
                .zip(&scattering[1].data)
                .fold(0f64, |m, (a, b)| m.max((a - b).norm())),
        );
    }
    let mut signals = Dense::zeros(validation_steps, p);
    for (t, n) in validation.iter().enumerate() {
        for i in 0..p {
            let value = if *n > 0.5 * v {
                0.
            } else {
                envelope[t] * ((0.13 + 0.04 * i as f64) * n + 0.37 * i as f64).sin()
            };
            signals.set(t, i, value);
        }
    }
    let mut load = Dense::zeros(p, p);
    for i in 0..p {
        for j in 0..p {
            let base = if i == j { 1. } else { 0. } + 1. / p as f64;
            load.set(i, j, 0.05 * base / (reference[i] * reference[j]).sqrt());
        }
    }
    let open = coherent_loaded_comparison(
        &mut full,
        &mut reduced,
        &patterns,
        p,
        &signals,
        &Dense::zeros(p, p),
    )?;
    let shared =
        coherent_loaded_comparison(&mut full, &mut reduced, &patterns, p, &signals, &load)?;
    let field_error = open
        .eh_state_relative_error
        .max(shared.eh_state_relative_error);
    let output_error = open.output_relative_error.max(shared.output_relative_error);
    let s_error = s_errors.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let passed = field_error <= 0.05 && output_error <= 0.005 && s_error <= 0.005;
    let report = ReducedQualification {
        qualified: passed,
        full_local_dimension: n_local,
        reduced_local_dimension: rank,
        basis_bytes: 8 * n_local * rank,
        calibration_singular_values: singular,
        coherent_source_off: open,
        coherent_shared_passive_load: shared,
        shared_load: load,
        calibration_steps,
        validation_steps,
        training_relative_singular_cutoff: cutoff,
        digital_frequencies_radians: DIGITAL_FREQUENCIES.to_vec(),
        s_errors,
        max_complex_s_absolute_error: s_error,
        max_eh_state_relative_error: field_error,
        max_output_relative_error: output_error,
        max_incident_condition: conditions.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        reference_resistance: reference,
        rejection_reason: (!passed).then_some("error_not_met"),
    };
    if !passed {
        return Ok((None, report));
    }
    // Economic QR source basis (modified Gram-Schmidt), bound in field precision.
    let mut q = pattern_dense.expect("validated patterns").into_data();
    for c in 0..p {
        for prior in 0..c {
            let dot: f64 = (0..ne).map(|i| q[i * p + prior] * q[i * p + c]).sum();
            for i in 0..ne {
                q[i * p + c] -= dot * q[i * p + prior];
            }
        }
        let norm = (0..ne).map(|i| q[i * p + c].powi(2)).sum::<f64>().sqrt();
        for i in 0..ne {
            q[i * p + c] /= norm;
        }
    }
    reduced.qualified_source_basis = Some((q.iter().map(|&x| T::from_f64(x)).collect(), p));
    reduced.qualified_horizon_steps = Some(validation_steps);
    Ok((Some(reduced), report))
}

#[derive(Clone, Debug, PartialEq)]
pub struct LongMemoryDiagnostic {
    pub passed: bool,
    pub reduction: ReducedQualification,
    pub field_relative_error: f64,
    pub max_source_off_energy_growth_relative: f64,
    pub final_to_source_off_energy_fraction: f64,
    pub full_final_e: Vec<f64>,
    pub reduced_final_e: Vec<f64>,
}

/// 1,024-step held-out record with 928 source-off samples (`long_memory.py`
/// numerical core). Periodic recurrence tests long memory; no RFIC terminal
/// model or C4 physical-accuracy certificate is supplied.
pub fn long_memory_diagnostic(
    mesh: &YeeOperator<'_>,
    dt_s: f64,
    implicit_e_indices: &[usize],
    patterns: &[f64],
    p: usize,
) -> LocalResult<LongMemoryDiagnostic> {
    let (reduced, proof) = prepare_reduced_hybrid::<f64>(
        mesh,
        dt_s,
        implicit_e_indices,
        Some(patterns),
        p,
        None,
        96,
        1024,
    )?;
    let mut reduced = reduced.ok_or(LocalError::Value(
        "error_not_met: fixed reduced basis failed held-out qualification",
    ))?;
    let mut full =
        HybridStepper::<f64, f64>::new(mesh, dt_s, implicit_e_indices, HybridOptions::default())?;
    let mut states = [full.zero_state(p)?, reduced.zero_state(p)?];
    let (mut numerator, mut denominator) = (0f64, 0f64);
    let mut growth = 0f64;
    let mut source_off: Option<Vec<f64>> = None;
    let mut previous: Vec<f64> = Vec::new();
    for sample in 0..1024usize {
        let value = if sample < 96 {
            (-((sample as f64 - 28.) / 9.).powi(2)).exp()
        } else {
            0.
        };
        let drive: Vec<f64> = patterns.iter().map(|x| x * value).collect();
        full.step(&mut states[0], Some(&drive))?;
        reduced.step(&mut states[1], Some(&drive))?;
        let [a, b] = &states;
        let sq = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(u, w)| (u - w).powi(2)).sum::<f64>();
        numerator += sq(&a.e, &b.e) + sq(&a.h, &b.h);
        denominator += a.e.iter().chain(&a.h).map(|x| x * x).sum::<f64>();
        let energy = full.energy(&states[0]);
        if sample == 95 {
            source_off = Some(energy.clone());
            previous = energy;
        } else if sample >= 96 {
            let off = source_off.as_ref().expect("source-off energy");
            for ((e, p0), s) in energy.iter().zip(&previous).zip(off) {
                growth = growth.max((e - p0) / s.max(1e-40));
            }
            previous = energy;
        }
    }
    let field = (numerator / denominator.max(1e-24)).sqrt();
    let off = source_off.expect("source-off energy");
    let retained = full.energy(&states[0]).iter().sum::<f64>() / off.iter().sum::<f64>();
    Ok(LongMemoryDiagnostic {
        passed: proof.qualified && field <= 0.05 && growth <= 1e-10,
        reduction: proof,
        field_relative_error: field,
        max_source_off_energy_growth_relative: growth,
        final_to_source_off_energy_fraction: retained,
        full_final_e: states[0].e.clone(),
        reduced_final_e: states[1].e.clone(),
    })
}
