//! Same-clock Tierens-form explicit/implicit coupling on the closed-PEC
//! normalized Yee descriptor (`interface.py`, `hybrid_support.py` and the
//! `harp_advance_*` hybrid kernel of `native/yee_cpu.cpp`).
//!
//! One global staggered state; each selected electric degree is replaced once
//! by a local Schur solve that includes same-step magnetic feedback. There is
//! no delayed interface waveform, artificial impedance or duplicate field.
//! This scope is the owned closed PEC descriptor with positive energy metrics
//! and nonnegative instantaneous loss. It admits no CPML, stretched coordinate,
//! general antenna adapter or asynchronous interface, and qualifies neither
//! temporal accuracy nor throughput.
//!
//! The sparse operators keep SciPy's entry order. `curl @ diags(selector)`
//! leaves each row reversed (`csr_matmat` linked-list output), but every
//! closed-PEC consumer first calls `operator_norm_bound`, whose `abs()` runs
//! `sum_duplicates()` and sorts the operand in place; the stepped operator is
//! therefore canonical ([`Csr::explicit_complement`]). The 1D reference never
//! takes that bound and keeps the raw order ([`Csr::explicit_complement_raw`]).
//! Transposes and column selections are ascending. With identical factors the
//! kernel reproduces the compiled native step bitwise (it was built with
//! `/fp:strict` / `-ffp-contract=off`).
use super::dense::{Dense, LocalError, LocalResult};
use super::descriptor::LocalDescriptor;
use super::scalar::Real;
use super::schur_cache::{BoundedSchurCache, CacheReceipt, DenseFactor, SchurCompatibility};
use super::sparse_factor::{SparseAttachment, SparseLocalFactor};
use std::sync::Arc;

pub const MAX_HYBRID_LOCAL_STATES: usize = 2048;
pub const MAX_FACTOR_BYTES: usize = 64 * 1024 * 1024;
pub const IMPLEMENTATION: &str = "tierens_modified_storage_compiled_local_e_schur/2";
pub const PLAN_SCHEMA: &str = "harp.closed-pec-hybrid-step-plan/1";

/// Compressed sparse rows with SciPy-compatible stored entry order.
#[derive(Clone, Debug, PartialEq)]
pub struct Csr<T = f64> {
    pub rows: usize,
    pub cols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<T>,
}
impl<T: Real> Csr<T> {
    pub fn new(
        rows: usize,
        cols: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data: Vec<T>,
    ) -> LocalResult<Self> {
        if indptr.len() != rows + 1
            || indptr[0] != 0
            || indptr.windows(2).any(|w| w[0] > w[1])
            || indptr[rows] != indices.len()
            || indices.len() != data.len()
            || indices.iter().any(|&j| j >= cols)
        {
            return Err(LocalError::Value("invalid compressed sparse rows"));
        }
        Ok(Self {
            rows,
            cols,
            indptr,
            indices,
            data,
        })
    }
    pub fn nnz(&self) -> usize {
        self.data.len()
    }
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }
    /// NumPy `astype` (explicit zeros are retained, values rounded).
    pub fn cast<U: Real>(&self) -> Csr<U> {
        Csr {
            rows: self.rows,
            cols: self.cols,
            indptr: self.indptr.clone(),
            indices: self.indices.clone(),
            data: self.data.iter().map(|v| U::from_f64(v.to_f64())).collect(),
        }
    }
    /// `matrix[:, columns]`, preserving each row's stored order.
    pub fn select_columns(&self, columns: &[usize]) -> Csr<T> {
        let mut map = vec![usize::MAX; self.cols];
        for (p, &c) in columns.iter().enumerate() {
            map[c] = p;
        }
        let mut out = Csr {
            rows: self.rows,
            cols: columns.len(),
            indptr: vec![0],
            indices: Vec::new(),
            data: Vec::new(),
        };
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                let p = map[self.indices[k]];
                if p != usize::MAX {
                    out.indices.push(p);
                    out.data.push(self.data[k]);
                }
            }
            out.indptr.push(out.indices.len());
        }
        out
    }
    /// Canonical explicit complement: [`Self::explicit_complement_raw`] after
    /// SciPy's in-place `sort_indices` (what every closed-PEC consumer steps).
    pub fn explicit_complement(&self, local: &[bool]) -> Csr<T> {
        let mut out = self.explicit_complement_raw(local);
        for r in 0..out.rows {
            let range = out.indptr[r]..out.indptr[r + 1];
            let mut row: Vec<(usize, T)> = range
                .clone()
                .map(|k| (out.indices[k], out.data[k]))
                .collect();
            row.sort_by_key(|e| e.0);
            for (k, (j, v)) in range.zip(row) {
                out.indices[k] = j;
                out.data[k] = v;
            }
        }
        out
    }
    /// `(matrix @ diags(selector)).tocsr()` with zero local selector entries:
    /// reversed stored order, zero products dropped (`csr_matmat`).
    pub fn explicit_complement_raw(&self, local: &[bool]) -> Csr<T> {
        let mut out = Csr {
            rows: self.rows,
            cols: self.cols,
            indptr: vec![0],
            indices: Vec::new(),
            data: Vec::new(),
        };
        for r in 0..self.rows {
            for k in (self.indptr[r]..self.indptr[r + 1]).rev() {
                let j = self.indices[k];
                let v = self.data[k] * T::ONE;
                if !local[j] && v != T::ZERO {
                    out.indices.push(j);
                    out.data.push(v);
                }
            }
            out.indptr.push(out.indices.len());
        }
        out
    }
    /// CSR of the transpose (`.T.tocsr()`): ascending source-row order.
    pub fn transpose(&self) -> Csr<T> {
        let mut counts = vec![0usize; self.cols + 1];
        for &j in &self.indices {
            counts[j + 1] += 1;
        }
        for j in 0..self.cols {
            counts[j + 1] += counts[j];
        }
        let mut next = counts.clone();
        let mut indices = vec![0; self.nnz()];
        let mut data = vec![T::ZERO; self.nnz()];
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                let j = self.indices[k];
                indices[next[j]] = r;
                data[next[j]] = self.data[k];
                next[j] += 1;
            }
        }
        Csr {
            rows: self.cols,
            cols: self.rows,
            indptr: counts,
            indices,
            data,
        }
    }
    /// `self @ x` in its precision, stored entry order.
    pub fn matvec(&self, x: &[T]) -> Vec<T> {
        (0..self.rows)
            .map(|r| {
                let mut v = T::ZERO;
                for k in self.indptr[r]..self.indptr[r + 1] {
                    v += self.data[k] * x[self.indices[k]];
                }
                v
            })
            .collect()
    }
    /// Certified induced-norm bound `sqrt(max col |.| sum * max row |.| sum)`
    /// in the matrix precision (`mesh.operator_norm_bound`).
    pub fn operator_norm_bound(&self) -> f64 {
        if self.nnz() == 0 {
            return 0.;
        }
        let mut columns = vec![T::ZERO; self.cols];
        let mut row_max = T::ZERO;
        let mut first_row = true;
        for r in 0..self.rows {
            let mut sum = T::ZERO;
            for k in self.indptr[r]..self.indptr[r + 1] {
                let v = self.data[k].abs();
                columns[self.indices[k]] += v;
                sum += v;
            }
            if first_row || sum > row_max {
                row_max = sum;
                first_row = false;
            }
        }
        let column_max = columns
            .iter()
            .copied()
            .fold(T::ZERO, |a, b| if b > a { b } else { a });
        (column_max * row_max).sqrt().to_f64()
    }
    fn touched_rows(&self) -> usize {
        (0..self.rows)
            .filter(|&r| (self.indptr[r]..self.indptr[r + 1]).any(|k| self.data[k] != T::ZERO))
            .count()
    }
}

/// Borrowed fields of a compiled closed Yee descriptor (`YeeMesh`).
#[derive(Clone, Copy, Debug)]
pub struct YeeOperator<'a> {
    /// Metric-normalized curl, `nh x ne`, canonical sorted rows.
    pub curl: &'a Csr<f64>,
    pub loss_rate: &'a [f64],
    pub electric_mass: &'a [f64],
    pub magnetic_mass: &'a [f64],
    /// `"pec"` or another declared boundary (refused by larger-step planning).
    pub boundary: &'a str,
    /// Node coordinates per axis, bound into the Schur cache key.
    pub axes_m: &'a [Vec<f64>],
}
impl YeeOperator<'_> {
    pub fn ne(&self) -> usize {
        self.curl.cols
    }
    pub fn nh(&self) -> usize {
        self.curl.rows
    }
    fn local_mask(&self, indices: &[usize]) -> Vec<bool> {
        let mut mask = vec![false; self.ne()];
        for &i in indices {
            mask[i] = true;
        }
        mask
    }
}

fn unique_indices(indices: &[usize], ne: usize) -> bool {
    let mut sorted = indices.to_vec();
    sorted.sort_unstable();
    !indices.is_empty() && indices.iter().all(|&i| i < ne) && sorted.windows(2).all(|w| w[0] < w[1])
}

#[derive(Clone, Copy, Debug)]
pub struct PlanOptions {
    pub target_cfl_ratio: f64,
    pub storage_safety: f64,
    pub max_local_states: usize,
    pub max_factor_bytes: usize,
}
impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            target_cfl_ratio: 1.5,
            storage_safety: 0.8,
            max_local_states: MAX_HYBRID_LOCAL_STATES,
            max_factor_bytes: MAX_FACTOR_BYTES,
        }
    }
}

/// Storage/stability statement, not a temporal-error or throughput claim.
#[derive(Clone, Debug, PartialEq)]
pub struct StepPlan {
    pub dt_s: f64,
    pub steps: usize,
    pub simulated_duration_s: f64,
    pub full_explicit_dt_bound_s: f64,
    pub explicit_complement_dt_bound_s: f64,
    pub explicit_complement_norm_bound: f64,
    pub dt_to_full_explicit_bound: f64,
    pub storage_bound_fraction: f64,
    pub larger_step_admitted: bool,
    pub local_electric_states: usize,
    pub full_electric_states: usize,
    pub local_dense_preparation_bound_bytes: usize,
    pub refusal_reason: Option<&'static str>,
}

/// Single-rate native hybrid step from its explicit-complement bound
/// (`plan_hybrid_step`). A larger dt can be refused even when a small factor fits.
pub fn plan_hybrid_step<T: Real, F: Real>(
    mesh: &YeeOperator<'_>,
    implicit_e_indices: &[usize],
    horizon_s: f64,
    options: PlanOptions,
) -> LocalResult<StepPlan> {
    if mesh.boundary != "pec" {
        return Err(LocalError::Value(
            "Larger-step planning requires the closed, unstretched PEC descriptor",
        ));
    }
    let PlanOptions {
        target_cfl_ratio,
        storage_safety,
        max_local_states,
        max_factor_bytes,
    } = options;
    if ![horizon_s, target_cfl_ratio, storage_safety]
        .iter()
        .all(|x| x.is_finite())
        || horizon_s <= 0.
        || target_cfl_ratio <= 0.
        || !(0. < storage_safety && storage_safety < 1.)
    {
        return Err(LocalError::Value(
            "Positive finite duration/target and strict storage safety in (0,1) required",
        ));
    }
    let ne = mesh.ne();
    let n = implicit_e_indices.len();
    if !unique_indices(implicit_e_indices, ne) || n >= ne {
        return Err(LocalError::Value(
            "A proper nonempty local electric partition is required",
        ));
    }
    let dense_bytes = n * n * (3 * F::BYTES + T::BYTES);
    if n > MAX_HYBRID_LOCAL_STATES.min(max_local_states)
        || dense_bytes > max_factor_bytes.min(MAX_FACTOR_BYTES)
    {
        return Err(LocalError::Memory(
            "Local Schur factor exceeds the declared region bound",
        ));
    }
    let curl = mesh.curl.cast::<T>();
    if !curl.is_finite()
        || mesh.loss_rate.iter().any(|x| !x.is_finite() || *x < 0.)
        || mesh
            .electric_mass
            .iter()
            .chain(mesh.magnetic_mass)
            .any(|x| !x.is_finite() || *x <= 0.)
    {
        return Err(LocalError::Value(
            "Finite curl, positive energy metrics and nonnegative loss required",
        ));
    }
    let full_bound = curl.operator_norm_bound();
    if !full_bound.is_finite() || full_bound <= 0. {
        return Err(LocalError::Value(
            "Finite nonzero explicit Maxwell operator required",
        ));
    }
    let complement = curl
        .explicit_complement(&mesh.local_mask(implicit_e_indices))
        .operator_norm_bound();
    if !complement.is_finite() {
        return Err(LocalError::Value(
            "Finite explicit-complement bound required",
        ));
    }
    let full_dt = 2. / full_bound;
    let admitted = if complement != 0. {
        2. / complement
    } else {
        f64::INFINITY
    };
    let target = (target_cfl_ratio * full_dt).min(storage_safety * admitted);
    let steps = (horizon_s / target).ceil() as usize;
    let dt = horizon_s / steps as f64;
    Ok(StepPlan {
        dt_s: dt,
        steps,
        simulated_duration_s: steps as f64 * dt,
        full_explicit_dt_bound_s: full_dt,
        explicit_complement_dt_bound_s: admitted,
        explicit_complement_norm_bound: complement,
        dt_to_full_explicit_bound: dt / full_dt,
        storage_bound_fraction: dt / admitted,
        larger_step_admitted: dt > full_dt,
        local_electric_states: n,
        full_electric_states: ne,
        local_dense_preparation_bound_bytes: dense_bytes,
        refusal_reason: (dt <= full_dt).then_some(
            "The explicit complement retains stiffness or the requested duration/target cannot use a larger step",
        ),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct SupportSelection {
    pub allowed_count: usize,
    pub protected_count: usize,
    pub selected_count: usize,
    pub target_dt_s: f64,
    pub storage_safety: f64,
    pub explicit_complement_norm_bound: f64,
    pub storage_bound_fraction: f64,
    pub bound_evaluations: usize,
    pub selected_inside_original_allowed_region: bool,
}

/// Smallest prefix of a deterministic column-stiffness ordering that keeps the
/// requested step under the same certified storage bound (`hybrid_support.py`).
/// Not a globally minimal region or an accuracy proof.
pub fn select_implicit_support(
    mesh: &YeeOperator<'_>,
    allowed_indices: &[usize],
    target_dt_s: f64,
    storage_safety: f64,
    protected_indices: &[usize],
) -> LocalResult<(Vec<usize>, SupportSelection)> {
    let ne = mesh.ne();
    if !unique_indices(allowed_indices, ne) {
        return Err(LocalError::Value(
            "A unique explicit allowed electric-index set is required",
        ));
    }
    if mesh.boundary != "pec"
        || !target_dt_s.is_finite()
        || !storage_safety.is_finite()
        || target_dt_s <= 0.
        || !(0. < storage_safety && storage_safety < 1.)
    {
        return Err(LocalError::Value(
            "Closed PEC descriptor, positive step and strict storage safety required",
        ));
    }
    if protected_indices.iter().any(|&i| i >= ne) {
        return Err(LocalError::Value(
            "Invalid protected terminal/observation indices",
        ));
    }
    let mut protected = protected_indices.to_vec();
    protected.sort_unstable();
    protected.dedup();
    let mut allowed: Vec<usize> = allowed_indices
        .iter()
        .copied()
        .filter(|i| protected.binary_search(i).is_err())
        .collect();
    allowed.sort_unstable();
    if allowed.is_empty() {
        return Err(LocalError::Value(
            "No eligible implicit states remain after protections",
        ));
    }
    let curl = mesh.curl;
    if !curl.is_finite() {
        return Err(LocalError::Value("Nonfinite native curl"));
    }
    let mut column_sums = vec![0f64; ne];
    for r in 0..curl.rows {
        for k in curl.indptr[r]..curl.indptr[r + 1] {
            column_sums[curl.indices[k]] += curl.data[k].abs();
        }
    }
    let mut ordered = allowed.clone();
    ordered.sort_by(|&a, &b| {
        (-column_sums[a])
            .total_cmp(&-column_sums[b])
            .then(a.cmp(&b))
    });
    let threshold = 2. * storage_safety / target_dt_s;
    let bound = |count: usize| {
        let mut mask = vec![false; ne];
        for &i in &ordered[..count] {
            mask[i] = true;
        }
        curl.explicit_complement(&mask).operator_norm_bound()
    };
    if bound(ordered.len()) > threshold {
        return Err(LocalError::Value(
            "Allowed/protected region cannot retain the requested certified step",
        ));
    }
    let (mut lo, mut hi, mut checks) = (0, ordered.len(), 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        checks += 1;
        if bound(mid) <= threshold {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let mut selected = ordered[..lo].to_vec();
    selected.sort_unstable();
    let last = bound(lo);
    if selected.is_empty() {
        return Err(LocalError::Value(
            "Requested step does not need an implicit block",
        ));
    }
    let inside = selected.iter().all(|i| allowed_indices.contains(i));
    Ok((
        selected.clone(),
        SupportSelection {
            allowed_count: allowed_indices.len(),
            protected_count: protected.len(),
            selected_count: selected.len(),
            target_dt_s,
            storage_safety,
            explicit_complement_norm_bound: last,
            storage_bound_fraction: target_dt_s * last / 2.,
            bound_evaluations: checks + 1,
            selected_inside_original_allowed_region: inside,
        },
    ))
}

/// Fresh staggered state; fields are `(index, lane)` row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct YeeState<T> {
    pub e: Vec<T>,
    pub h: Vec<T>,
    pub lanes: usize,
    pub step: usize,
    pub failed: bool,
}
impl<T: Real> YeeState<T> {
    pub fn zero(ne: usize, nh: usize, lanes: usize) -> LocalResult<Self> {
        if lanes == 0 {
            return Err(LocalError::Value("positive integer source_count required"));
        }
        Ok(Self {
            e: vec![T::ZERO; ne * lanes],
            h: vec![T::ZERO; nh * lanes],
            lanes,
            step: 0,
            failed: false,
        })
    }
}

/// Source pulse chunk: `stride` 1 (shared by every lane) or `lanes`.
#[derive(Clone, Copy, Debug)]
pub struct Pulse<'a, T> {
    pub values: &'a [T],
    pub stride: usize,
}
impl<'a, T: Real> Pulse<'a, T> {
    pub fn shared(values: &'a [T]) -> Self {
        Self { values, stride: 1 }
    }
    fn steps(&self, lanes: usize) -> LocalResult<usize> {
        if (self.stride != 1 && self.stride != lanes)
            || !self.values.len().is_multiple_of(self.stride)
            || self.values.iter().any(|x| !x.is_finite())
        {
            return Err(LocalError::Value(
                "Pulse must have shape (steps,) or (steps, source_lanes)",
            ));
        }
        Ok(self.values.len() / self.stride)
    }
    fn sample(&self, n: usize, lane: usize) -> T {
        self.values[n * self.stride + if self.stride == 1 { 0 } else { lane }]
    }
}

/// Local factor consumed by the kernel.
pub enum LocalSolve<'a, 'f, T: Real, F: Real> {
    /// Lower Cholesky, row-major (only the lower triangle is read).
    Dense {
        action: &'a [T],
        factor: &'a [F],
    },
    Sparse(&'a mut SparseAttachment<'f, T, F>),
}

/// Immutable kernel operators (`HarpRun` fields), in field precision T.
pub struct KernelOperators<'a, T: Real> {
    pub explicit: &'a Csr<T>,
    pub explicit_t: &'a Csr<T>,
    pub local: &'a Csr<T>,
    pub local_t: &'a Csr<T>,
    pub indices: &'a [usize],
    pub basis: Option<&'a [T]>,
    pub ca: &'a [T],
    pub cb: &'a [T],
    pub dt_s: f64,
}

/// Exact port of `hybrid<T,F>` in `native/yee_cpu.cpp` (no observer).
/// On failure `state.step` counts completed steps and the state is poisoned.
pub fn advance_kernel<T: Real, F: Real>(
    ops: &KernelOperators<'_, T>,
    mut solve: LocalSolve<'_, '_, T, F>,
    state: &mut YeeState<T>,
    patterns: &[T],
    pulse: Pulse<'_, T>,
    local_pulse: Pulse<'_, T>,
) -> LocalResult<()> {
    let lanes = state.lanes;
    let ne = ops.explicit_t.rows;
    let nh = ops.explicit.rows;
    let nlocal = ops.indices.len();
    let rank = ops.local.cols;
    if state.failed
        || lanes == 0
        || lanes > 32
        || state.e.len() != ne * lanes
        || state.h.len() != nh * lanes
    {
        return Err(LocalError::Value(
            "finite contiguous matching FP32/FP64 electric/magnetic state required",
        ));
    }
    if state.e.iter().chain(&state.h).any(|x| !x.is_finite()) {
        return Err(LocalError::Value(
            "finite contiguous matching FP32/FP64 electric/magnetic state required",
        ));
    }
    if patterns.len() != ne * lanes || patterns.iter().any(|x| !x.is_finite()) {
        return Err(LocalError::Value(
            "Finite electric-state-shaped source patterns required",
        ));
    }
    let steps = pulse.steps(lanes)?;
    if local_pulse.steps(lanes)? != steps {
        return Err(LocalError::Value(
            "Implicit and explicit pulse chunks must have the same length",
        ));
    }
    let dt = T::from_f64(ops.dt_s);
    let half = T::HALF;
    let mut oq = vec![T::ZERO; rank * lanes];
    let mut nq = vec![T::ZERO; rank * lanes];
    let mut dh = vec![T::ZERO; nh * lanes];
    let mut rhs = vec![F::ZERO; rank * lanes];
    let (e, h) = (&mut state.e, &mut state.h);
    let mut completed = 0;
    let mut failure = None;
    'steps: for n in 0..steps {
        for r in 0..rank {
            for l in 0..lanes {
                let mut q = T::ZERO;
                if let Some(basis) = ops.basis {
                    for j in 0..nlocal {
                        q += basis[j * rank + r] * e[ops.indices[j] * lanes + l];
                    }
                } else {
                    q = e[ops.indices[r] * lanes + l];
                }
                oq[r * lanes + l] = q;
            }
        }
        for r in 0..nh {
            for l in 0..lanes {
                let mut value = T::ZERO;
                for k in ops.explicit.indptr[r]..ops.explicit.indptr[r + 1] {
                    value += ops.explicit.data[k] * e[ops.explicit.indices[k] * lanes + l];
                }
                dh[r * lanes + l] = value;
            }
        }
        for r in 0..rank {
            for l in 0..lanes {
                let mut prior = T::ZERO;
                let mut local_h = T::ZERO;
                let mut source = T::ZERO;
                match &solve {
                    LocalSolve::Sparse(attachment) => prior = attachment.prior(r, &oq, l),
                    LocalSolve::Dense { action, .. } => {
                        for j in 0..rank {
                            prior += action[r * rank + j] * oq[j * lanes + l];
                        }
                    }
                }
                for k in ops.local_t.indptr[r]..ops.local_t.indptr[r + 1] {
                    let j = ops.local_t.indices[k] * lanes + l;
                    local_h += ops.local_t.data[k] * (h[j] - half * dt * dh[j]);
                }
                if let Some(basis) = ops.basis {
                    for j in 0..nlocal {
                        source += basis[j * rank + r] * patterns[ops.indices[j] * lanes + l];
                    }
                } else {
                    source = patterns[ops.indices[r] * lanes + l];
                }
                source = source * local_pulse.sample(n, l);
                rhs[r * lanes + l] = F::from_f64((prior + dt * (local_h + source)).to_f64());
            }
        }
        match &mut solve {
            LocalSolve::Sparse(attachment) => {
                if let Err(e) = attachment.solve(&rhs, &mut nq) {
                    failure = Some(e);
                    break 'steps;
                }
            }
            LocalSolve::Dense { factor, .. } => {
                for l in 0..lanes {
                    for r in 0..rank {
                        let mut value = rhs[r * lanes + l];
                        for j in 0..r {
                            value -= factor[r * rank + j] * rhs[j * lanes + l];
                        }
                        rhs[r * lanes + l] = value / factor[r * rank + r];
                    }
                    for r in (0..rank).rev() {
                        let mut value = rhs[r * lanes + l];
                        for j in r + 1..rank {
                            value -= factor[j * rank + r] * rhs[j * lanes + l];
                        }
                        let value = value / factor[r * rank + r];
                        rhs[r * lanes + l] = value;
                        if !value.is_finite() {
                            failure = Some(LocalError::Arithmetic(
                                "Native HARP chunk failed finite checking (code 3)",
                            ));
                            break 'steps;
                        }
                        nq[r * lanes + l] = T::from_f64(value.to_f64());
                    }
                }
            }
        }
        for r in 0..nh {
            for l in 0..lanes {
                let mut value = T::ZERO;
                for k in ops.local.indptr[r]..ops.local.indptr[r + 1] {
                    let j = ops.local.indices[k] * lanes + l;
                    value += ops.local.data[k] * (oq[j] + nq[j]);
                }
                let j = r * lanes + l;
                h[j] -= dt * dh[j] + half * dt * value;
            }
        }
        if h.iter().any(|x| !x.is_finite()) {
            failure = Some(LocalError::Arithmetic(
                "Native HARP chunk failed finite checking (code 1)",
            ));
            break;
        }
        let mut local_index = 0;
        for r in 0..ne {
            if local_index < nlocal && r == ops.indices[local_index] {
                local_index += 1;
                continue;
            }
            for l in 0..lanes {
                let mut value = T::ZERO;
                for k in ops.explicit_t.indptr[r]..ops.explicit_t.indptr[r + 1] {
                    value += ops.explicit_t.data[k] * h[ops.explicit_t.indices[k] * lanes + l];
                }
                let j = r * lanes + l;
                e[j] = ops.ca[r] * e[j] + ops.cb[r] * (value + patterns[j] * pulse.sample(n, l));
            }
        }
        for r in 0..nlocal {
            for l in 0..lanes {
                let mut value = T::ZERO;
                if let Some(basis) = ops.basis {
                    for j in 0..rank {
                        value += basis[r * rank + j] * nq[j * lanes + l];
                    }
                } else {
                    value = nq[r * lanes + l];
                }
                e[ops.indices[r] * lanes + l] = value;
            }
        }
        if e.iter().any(|x| !x.is_finite()) {
            failure = Some(LocalError::Arithmetic(
                "Native HARP chunk failed finite checking (code 1)",
            ));
            break;
        }
        completed = n + 1;
    }
    state.step += completed;
    if let Some(error) = failure {
        state.failed = true;
        return Err(error);
    }
    Ok(())
}

/// Python `(1-dt r/2)/(1+dt r/2)` and `dt/(1+dt r/2)` in field precision.
pub fn electric_coefficients<T: Real>(dt_s: f64, loss_rate: &[f64]) -> (Vec<T>, Vec<T>) {
    let dt = T::from_f64(dt_s);
    let two = T::ONE + T::ONE;
    loss_rate
        .iter()
        .map(|&rate| {
            let rate = T::from_f64(rate);
            let half = dt * rate / two;
            ((T::ONE - half) / (T::ONE + half), dt / (T::ONE + half))
        })
        .unzip()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalAlgebra {
    Auto,
    Dense,
    Sparse,
}

pub struct HybridOptions<'c> {
    pub max_local_states: usize,
    pub max_factor_bytes: usize,
    pub factor_cache: Option<&'c mut BoundedSchurCache>,
    pub region_id: String,
    pub local_algebra: LocalAlgebra,
}
impl Default for HybridOptions<'_> {
    fn default() -> Self {
        Self {
            max_local_states: MAX_HYBRID_LOCAL_STATES,
            max_factor_bytes: MAX_FACTOR_BYTES,
            factor_cache: None,
            region_id: "local_0".into(),
            local_algebra: LocalAlgebra::Auto,
        }
    }
}

/// Preparation receipt (timings and library paths omitted).
#[derive(Clone, Debug, PartialEq)]
pub struct HybridPreparation {
    pub implementation: &'static str,
    pub factorization_count: usize,
    pub local_factor_dimension: usize,
    pub factor_precision: &'static str,
    pub mixed_factor_precision: bool,
    pub factor_nnz: usize,
    pub factor_bytes: usize,
    pub sparse_action_bytes: usize,
    pub local_workspace_bytes: usize,
    pub local_dense_preparation_bound_bytes: usize,
    pub interface_magnetic_dimension: usize,
    pub admitted_dt_s: f64,
    pub sparse: bool,
    pub factor_cache: Option<CacheReceipt>,
    pub time_step_plan: Option<StepPlan>,
    pub implicit_support_selection: Option<SupportSelection>,
    pub diagnostic_cholesky_materializations: usize,
}

/// Production closed-PEC hybrid stepper (`HybridStepper`).
pub struct HybridStepper<T: Real, F: Real> {
    ne: usize,
    nh: usize,
    dt_s: f64,
    indices: Vec<usize>,
    explicit: Csr<T>,
    explicit_t: Csr<T>,
    local: Csr<T>,
    local_t: Csr<T>,
    ca: Vec<T>,
    cb: Vec<T>,
    old_action: Vec<T>,
    factor_matrix: Vec<F>,
    dense_factor: Option<Arc<DenseFactor>>,
    sparse_factor: Option<SparseLocalFactor<T, F>>,
    admitted_dt_s: f64,
    solve_count: usize,
    preparation: HybridPreparation,
}

impl<T: Real, F: Real> HybridStepper<T, F> {
    pub fn new(
        mesh: &YeeOperator<'_>,
        dt_s: f64,
        implicit_e_indices: &[usize],
        options: HybridOptions<'_>,
    ) -> LocalResult<Self> {
        let ne = mesh.ne();
        if !unique_indices(implicit_e_indices, ne) {
            return Err(LocalError::Value(
                "a nonempty unique list of actual local electric indices is required",
            ));
        }
        let mut indices = implicit_e_indices.to_vec();
        indices.sort_unstable();
        let n = indices.len();
        if n >= ne {
            return Err(LocalError::Value(
                "production hybrid preparation cannot factor the complete domain",
            ));
        }
        let dense_bound = n * n * (3 * F::BYTES + T::BYTES);
        if n > MAX_HYBRID_LOCAL_STATES.min(options.max_local_states)
            || dense_bound > options.max_factor_bytes.min(MAX_FACTOR_BYTES)
        {
            return Err(LocalError::Memory(
                "local Schur factor exceeds its declared region bound",
            ));
        }
        let curl = mesh.curl.cast::<T>();
        let local = curl.select_columns(&indices);
        let explicit = curl.explicit_complement(&mesh.local_mask(&indices));
        let bound = explicit.operator_norm_bound();
        let admitted_dt_s = if bound != 0. {
            2. / bound
        } else {
            f64::INFINITY
        };
        if !dt_s.is_finite() || !(0. < dt_s && dt_s < admitted_dt_s) {
            return Err(LocalError::Value(
                "hybrid timestep violates the explicit-region coupled storage bound",
            ));
        }
        let (ca, cb) = electric_coefficients::<T>(dt_s, mesh.loss_rate);
        // Scale before multiplying (no unscaled C'C overflow or dt^2 underflow).
        let factor_dt = F::from_f64(dt_s);
        let scaled: Vec<F> = local
            .data
            .iter()
            .map(|v| F::from_f64(v.to_f64()) * factor_dt)
            .collect();
        let mut matrix = vec![F::ZERO; n * n];
        for r in 0..local.rows {
            let range = local.indptr[r]..local.indptr[r + 1];
            for a in range.clone() {
                for b in range.clone() {
                    let (i, j) = (local.indices[a], local.indices[b]);
                    matrix[i * n + j] += scaled[a] * scaled[b];
                }
            }
        }
        let quarter = F::from_f64(0.25);
        for v in &mut matrix {
            *v = *v * quarter;
        }
        let mut old_action: Vec<T> = matrix.iter().map(|v| -T::from_f64(v.to_f64())).collect();
        let dt = T::from_f64(dt_s);
        let two_t = T::ONE + T::ONE;
        let two_f = F::ONE + F::ONE;
        for (k, &i) in indices.iter().enumerate() {
            let rate = T::from_f64(mesh.loss_rate[i]);
            old_action[k * n + k] += T::ONE - dt * rate / two_t;
            let rate = F::from_f64(mesh.loss_rate[i]);
            matrix[k * n + k] += F::ONE + factor_dt * rate / two_f;
        }
        let use_sparse = options.local_algebra == LocalAlgebra::Sparse
            || (options.local_algebra == LocalAlgebra::Auto
                && n >= 128
                && options.factor_cache.is_none());
        if use_sparse && options.factor_cache.is_some() {
            return Err(LocalError::Value(
                "Sparse local factors do not use the legacy dense-factor cache",
            ));
        }
        let mut receipt = None;
        let (dense_factor, sparse_factor, factorization_count) = if use_sparse {
            let widened: Vec<f64> = matrix.iter().map(|v| v.to_f64()).collect();
            let action: Vec<f64> = old_action.iter().map(|v| v.to_f64()).collect();
            let sparse = SparseLocalFactor::<T, F>::new(&widened, &action, n)?;
            let count = sparse.evidence().factorizations;
            (None, Some(sparse), count)
        } else if let Some(cache) = options.factor_cache {
            let key =
                SchurCompatibility::new(&options.region_id, &indices, mesh.axes_m, dt_s, F::NAME)?;
            let (factor, r) = cache.prepare(&key, &matrix, n)?;
            let count = usize::from(r.action != "reuse");
            receipt = Some(r);
            (Some(factor), None, count)
        } else {
            (Some(Arc::new(DenseFactor::factor(&matrix, n)?)), None, 1)
        };
        let preparation = HybridPreparation {
            implementation: IMPLEMENTATION,
            factorization_count,
            local_factor_dimension: n,
            factor_precision: F::NAME,
            mixed_factor_precision: F::NAME != T::NAME,
            factor_nnz: sparse_factor.as_ref().map_or_else(
                || dense_factor.as_ref().map_or(0, |f| f.nonzeros()),
                |s| s.evidence().factor_nnz,
            ),
            factor_bytes: sparse_factor.as_ref().map_or_else(
                || dense_factor.as_ref().map_or(0, |f| f.nbytes()),
                |s| s.evidence().factor_array_bytes,
            ),
            sparse_action_bytes: sparse_factor
                .as_ref()
                .map_or(0, |s| s.evidence().action_array_bytes),
            local_workspace_bytes: n * n * (T::BYTES + F::BYTES),
            local_dense_preparation_bound_bytes: dense_bound,
            interface_magnetic_dimension: local.touched_rows(),
            admitted_dt_s,
            sparse: use_sparse,
            factor_cache: receipt,
            time_step_plan: None,
            implicit_support_selection: None,
            diagnostic_cholesky_materializations: 0,
        };
        Ok(Self {
            ne,
            nh: mesh.nh(),
            dt_s,
            explicit_t: explicit.transpose(),
            local_t: local.transpose(),
            explicit,
            local,
            indices,
            ca,
            cb,
            old_action,
            factor_matrix: matrix,
            dense_factor,
            sparse_factor,
            admitted_dt_s,
            solve_count: 0,
            preparation,
        })
    }

    /// Prepare with an admitted exact horizon; returns `(stepper, step_count)`.
    /// Pulse and observer clocks remain the caller's responsibility.
    pub fn for_duration(
        mesh: &YeeOperator<'_>,
        horizon_s: f64,
        implicit_e_indices: &[usize],
        plan_options: PlanOptions,
        optimize_support: bool,
        protected_e_indices: &[usize],
        options: HybridOptions<'_>,
    ) -> LocalResult<(Self, usize)> {
        let mut plan = plan_hybrid_step::<T, F>(mesh, implicit_e_indices, horizon_s, plan_options)?;
        let mut indices = implicit_e_indices.to_vec();
        let mut support = None;
        if optimize_support {
            let (selected, selection) = select_implicit_support(
                mesh,
                implicit_e_indices,
                plan.dt_s,
                plan_options.storage_safety,
                protected_e_indices,
            )?;
            indices = selected;
            plan = plan_hybrid_step::<T, F>(mesh, &indices, horizon_s, plan_options)?;
            if (plan.dt_s - selection.target_dt_s).abs() > 1e-14 * selection.target_dt_s.abs() {
                return Err(LocalError::Value(
                    "Support optimization unexpectedly changed the frozen timestep",
                ));
            }
            support = Some(selection);
        }
        let mut stepper = Self::new(mesh, plan.dt_s, &indices, options)?;
        let steps = plan.steps;
        stepper.preparation.time_step_plan = Some(plan);
        stepper.preparation.implicit_support_selection = support;
        Ok((stepper, steps))
    }

    pub fn dt_s(&self) -> f64 {
        self.dt_s
    }
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
    pub fn admitted_dt_s(&self) -> f64 {
        self.admitted_dt_s
    }
    pub fn explicit_curl(&self) -> &Csr<T> {
        &self.explicit
    }
    pub fn local_curl(&self) -> &Csr<T> {
        &self.local
    }
    pub fn old_action(&self) -> &[T] {
        &self.old_action
    }
    pub fn factor_matrix(&self) -> &[F] {
        &self.factor_matrix
    }
    pub fn ca(&self) -> &[T] {
        &self.ca
    }
    pub fn cb(&self) -> &[T] {
        &self.cb
    }
    pub fn sparse_factor(&self) -> Option<&SparseLocalFactor<T, F>> {
        self.sparse_factor.as_ref()
    }
    pub fn solve_count(&self) -> usize {
        self.solve_count
    }
    pub fn factorization_count(&self) -> usize {
        self.preparation.factorization_count
    }
    pub fn preparation(&self) -> &HybridPreparation {
        &self.preparation
    }
    /// Legacy diagnostic Cholesky. Sparse propagation never requests it; the
    /// first access materializes it once and records the extra factorization.
    pub fn factor(&mut self) -> LocalResult<Arc<DenseFactor>> {
        if self.dense_factor.is_none() {
            let n = self.indices.len();
            self.dense_factor = Some(Arc::new(DenseFactor::factor(&self.factor_matrix, n)?));
            self.preparation.factorization_count += 1;
            self.preparation.diagnostic_cholesky_materializations = 1;
        }
        Ok(Arc::clone(
            self.dense_factor.as_ref().expect("materialized"),
        ))
    }
    pub fn zero_state(&self, lanes: usize) -> LocalResult<YeeState<T>> {
        YeeState::zero(self.ne, self.nh, lanes)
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
    pub fn advance(
        &mut self,
        state: &mut YeeState<T>,
        patterns: &[T],
        pulse: Pulse<'_, T>,
        local_pulse: Option<Pulse<'_, T>>,
    ) -> LocalResult<()> {
        let start = state.step;
        let ops = KernelOperators {
            explicit: &self.explicit,
            explicit_t: &self.explicit_t,
            local: &self.local,
            local_t: &self.local_t,
            indices: &self.indices,
            basis: None,
            ca: &self.ca,
            cb: &self.cb,
            dt_s: self.dt_s,
        };
        let result = if let Some(sparse) = &self.sparse_factor {
            let mut attachment = sparse.attach(state.lanes)?;
            advance_kernel::<T, F>(
                &ops,
                LocalSolve::Sparse(&mut attachment),
                state,
                patterns,
                pulse,
                local_pulse.unwrap_or(pulse),
            )
        } else {
            let factor = self.dense_factor.as_ref().expect("dense factor");
            let lower = factor.view::<F>().expect("factor precision");
            advance_kernel::<T, F>(
                &ops,
                LocalSolve::Dense {
                    action: &self.old_action,
                    factor: lower,
                },
                state,
                patterns,
                pulse,
                local_pulse.unwrap_or(pulse),
            )
        };
        self.solve_count += state.step - start;
        result
    }
    /// FP64 diagnostic modified-storage energy per lane.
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
    pub fn source_sample_times_s(&self, completed_step: usize) -> Vec<f64> {
        let mut times = vec![(completed_step as f64 + 0.5) * self.dt_s; self.ne];
        for &i in &self.indices {
            times[i] = completed_step as f64 * self.dt_s;
        }
        times
    }
}

pub(crate) fn modified_energy<T: Real>(
    explicit: &Csr<T>,
    dt_s: f64,
    state: &YeeState<T>,
) -> Vec<f64> {
    let lanes = state.lanes;
    (0..lanes)
        .map(|l| {
            let e: Vec<f64> = (0..state.e.len() / lanes)
                .map(|i| state.e[i * lanes + l].to_f64())
                .collect();
            let mut energy = 0.5 * e.iter().map(|v| v * v).sum::<f64>();
            let mut coupling = 0.;
            let mut magnetic = 0.;
            for r in 0..explicit.rows {
                let h = state.h[r * lanes + l].to_f64();
                magnetic += h * h;
                let mut curl = 0.;
                for k in explicit.indptr[r]..explicit.indptr[r + 1] {
                    curl += explicit.data[k].to_f64() * e[explicit.indices[k]];
                }
                coupling += h * curl;
            }
            energy += 0.5 * magnetic;
            energy - 0.5 * dt_s * coupling
        })
        .collect()
}

/// Actual local curl block as a B-conjugate descriptor (`geometry_local_descriptor`).
/// Not by itself a certificate that an embedded reduced model preserves the interface.
pub fn geometry_local_descriptor(
    curl: &Csr<f64>,
    loss_rate: &[f64],
    implicit_e_indices: &[usize],
    source_patterns: Option<&Dense>,
) -> LocalResult<LocalDescriptor> {
    if !unique_indices(implicit_e_indices, curl.cols) {
        return Err(LocalError::Value(
            "unique nonempty local electric indices required",
        ));
    }
    let local = curl.select_columns(implicit_e_indices);
    let mut h_indices: Vec<usize> = (0..local.rows)
        .filter(|&r| (local.indptr[r]..local.indptr[r + 1]).any(|k| local.data[k] != 0.))
        .collect();
    h_indices.sort_unstable();
    let ni = implicit_e_indices.len();
    let n = ni + h_indices.len();
    if n > 2048 {
        return Err(LocalError::Memory(
            "geometry-derived descriptor exceeds bounded local dimension",
        ));
    }
    let mut j = Dense::zeros(n, n);
    // NumPy `-c` negates the dense block, so its structural zeros are -0.0.
    for row in 0..h_indices.len() {
        for column in 0..ni {
            j.set(ni + row, column, -0.);
        }
    }
    for (row, &h) in h_indices.iter().enumerate() {
        for k in local.indptr[h]..local.indptr[h + 1] {
            let column = local.indices[k];
            let c = local.data[k];
            j.set(column, ni + row, c);
            j.set(ni + row, column, -c);
        }
    }
    let mut diagonal = vec![0.; n];
    for (k, &i) in implicit_e_indices.iter().enumerate() {
        diagonal[k] = loss_rate[i];
    }
    let b = source_patterns.cloned().unwrap_or_else(|| Dense::eye(n, 1));
    let p = b.cols();
    LocalDescriptor::new(
        Dense::identity(n),
        j,
        Dense::diagonal_matrix(&diagonal),
        b,
        Dense::zeros(p, p),
        "yee_geometry_local",
        "harp-yee-local/1",
        super::descriptor::DEFAULT_PROVENANCE,
    )
}

/// Raw-field adjoint `-T^T W_f / W_c` satisfying `uc'Wc yc + uf'Wf yf = 0`.
/// Tests the algebraic contract only; admits no hanging-grid stencil.
pub fn weighted_interface_adjoint(
    transfer: &Dense,
    coarse_metric: &[f64],
    fine_metric: &[f64],
) -> LocalResult<Dense> {
    let (m, k) = transfer.shape();
    if coarse_metric.len() != k
        || fine_metric.len() != m
        || !transfer.is_finite()
        || coarse_metric
            .iter()
            .chain(fine_metric)
            .any(|w| !w.is_finite() || *w <= 0.)
    {
        return Err(LocalError::Value(
            "positive quadrature weights and compatible transfer required",
        ));
    }
    let mut out = Dense::zeros(k, m);
    for i in 0..k {
        for j in 0..m {
            out.set(
                i,
                j,
                -transfer.get(j, i) * fine_metric[j] / coarse_metric[i],
            );
        }
    }
    Ok(out)
}
