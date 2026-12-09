//! Owned CPU direct and Tierens hybrid chunk loops (`native/yee_cpu.cpp`).
//!
//! The arithmetic replays the C++ operation order without contraction
//! (`/fp:strict`): CSR rows sum from zero in stored order, the H update is
//! `h -= dt*curl`, the E update `ca*e + cb*(curl + pattern*pulse)`, the
//! hybrid magnetic update `h -= dt*dh + (half*dt)*value`. Absolute clock and
//! phase arguments are FP64; observation values and spectral accumulators use
//! the field precision. Failure codes are the native ones: 1 nonfinite field,
//! 2 nonfinite observation, 3 nonfinite local solve, 4 invalid sparse
//! descriptor (checked before any field write).
use super::csr::Csr;
use crate::local_coupling::scalar::Real;

pub const DIRECT_IDENTITY: &str = "harp_v1-owned-cpu-fp32-fp64/2";
pub const SPARSE_IDENTITY: &str = "harp-owned-cpu-sparse-local/2";
pub const MAX_LANES: usize = 32;
pub const MAX_LOCAL_RANK: usize = 2048;

/// One pulse chunk: `(steps,)` (stride 1, shared by lanes) or
/// `(steps, lanes)` (stride = lanes, one waveform per lane).
#[derive(Clone, Copy, Debug)]
pub struct Pulse<'a, T> {
    pub values: &'a [T],
    pub stride: usize,
}
impl<T: Copy> Pulse<'_, T> {
    #[inline(always)]
    fn sample(&self, n: usize, l: usize) -> T {
        self.values[n * self.stride + if self.stride == 1 { 0 } else { l }]
    }
    pub fn steps(&self) -> usize {
        self.values.len() / self.stride.max(1)
    }
}

/// Monitor buffers bound for one chunk. `dft` interleaves (re, im) in
/// `(frequency, monitor, lane)` order; `history` is `(capacity, monitor, lane)`.
pub struct Observer<'a, T> {
    pub indices: &'a [usize],
    pub scales: &'a [T],
    pub frequencies_hz: &'a [f64],
    pub offsets_steps: &'a [f64],
    pub dft: &'a mut [T],
    pub history: Option<&'a mut [T]>,
}

/// Explicit bulk operator: `h` rows (nh x ne), `e` rows = its transpose.
#[derive(Clone, Copy)]
pub struct Explicit<'a, T> {
    pub h: &'a Csr<T>,
    pub e: &'a Csr<T>,
    pub ca: &'a [T],
    pub cb: &'a [T],
}

/// Local solve algebra. Dense: field-precision old action (rank x rank,
/// row-major) and the factor-precision lower Cholesky factor (row-major,
/// upper triangle ignored). Sparse: permuted complete LU in CSR rows.
pub enum Algebra<'a, T, F> {
    Dense {
        action: &'a [T],
        lower: &'a [F],
    },
    Sparse {
        action: &'a Csr<T>,
        lower: &'a Csr<F>,
        upper: &'a Csr<F>,
        diagonal: &'a [F],
        row_order: &'a [usize],
        column_order: &'a [usize],
    },
}

/// Local implicit block of one hybrid chunk.
pub struct Local<'a, T, F> {
    pub indices: &'a [usize],
    pub rank: usize,
    /// Local curl (nh x rank) and its transpose (rank x nh).
    pub curl: &'a Csr<T>,
    pub curl_t: &'a Csr<T>,
    /// Congruence basis (nlocal x rank, row-major); `None` = identity.
    pub basis: Option<&'a [T]>,
    pub algebra: Algebra<'a, T, F>,
    pub pulse: Pulse<'a, T>,
}

/// Reusable execution workspace (`work_h`, `work_q_old`, `work_q_new`,
/// `work_solve` and the sparse attachment work).
#[derive(Clone, Debug, Default)]
pub struct Workspace<T, F> {
    pub dh: Vec<T>,
    pub old_q: Vec<T>,
    pub new_q: Vec<T>,
    pub solve: Vec<F>,
    pub sparse: Vec<F>,
}
impl<T: Real, F: Real> Workspace<T, F> {
    pub fn ensure(&mut self, nh: usize, rank: usize, lanes: usize, sparse: bool) {
        if self.dh.len() != nh * lanes || self.old_q.len() != rank * lanes {
            self.dh = vec![T::ZERO; nh * lanes];
            self.old_q = vec![T::ZERO; rank * lanes];
            self.new_q = vec![T::ZERO; rank * lanes];
            self.solve = vec![F::ZERO; rank * lanes];
        }
        if sparse && self.sparse.len() != rank * lanes {
            self.sparse = vec![F::ZERO; rank * lanes];
        }
    }
    pub fn bytes(&self) -> usize {
        T::BYTES * (self.dh.len() + self.old_q.len() + self.new_q.len())
            + F::BYTES * (self.solve.len() + self.sparse.len())
    }
}

/// Native failure: code and the completed step count of this chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failure {
    pub code: i64,
    pub completed: usize,
}

#[inline(always)]
fn all_finite<T: Real>(x: &[T]) -> bool {
    x.iter().all(|v| v.is_finite())
}

#[inline(always)]
fn cast<A: Real, B: Real>(x: A) -> B {
    B::from_f64(x.to_f64())
}

fn observe<T: Real>(
    obs: &mut Observer<'_, T>,
    e: &[T],
    lanes: usize,
    absolute: usize,
    dt_s: f64,
) -> bool {
    let nmon = obs.indices.len();
    let tdt = T::from_f64(dt_s);
    for m in 0..nmon {
        let t = ((absolute + 1) as f64 + obs.offsets_steps[m]) * dt_s;
        let base = obs.indices[m] * lanes;
        for l in 0..lanes {
            let field = e[base + l] * obs.scales[m];
            if !field.is_finite() {
                return false;
            }
            if let Some(history) = obs.history.as_deref_mut() {
                history[(absolute * nmon + m) * lanes + l] = field;
            }
        }
        for (f, &frequency) in obs.frequencies_hz.iter().enumerate() {
            let phase = -core::f64::consts::TAU * frequency * t;
            let re = T::from_f64(phase.cos());
            let im = T::from_f64(phase.sin());
            if !re.is_finite() || !im.is_finite() {
                return false;
            }
            for l in 0..lanes {
                let value = e[base + l] * obs.scales[m] * tdt;
                let j = 2 * ((f * nmon + m) * lanes + l);
                obs.dft[j] += value * re;
                obs.dft[j + 1] += value * im;
                if !obs.dft[j].is_finite() || !obs.dft[j + 1].is_finite() {
                    return false;
                }
            }
        }
    }
    true
}

/// `direct<T>`: whole-domain explicit stepping over one pulse chunk.
#[allow(clippy::too_many_arguments)]
pub fn advance_direct<T: Real>(
    op: Explicit<'_, T>,
    e: &mut [T],
    h: &mut [T],
    lanes: usize,
    start_step: usize,
    dt_s: f64,
    pattern: &[T],
    pulse: Pulse<'_, T>,
    mut observer: Option<&mut Observer<'_, T>>,
) -> Result<usize, Failure> {
    let dt = T::from_f64(dt_s);
    let steps = pulse.steps();
    let mut pulse_step = [T::ZERO; MAX_LANES];
    for n in 0..steps {
        for (l, slot) in pulse_step.iter_mut().enumerate().take(lanes) {
            *slot = pulse.sample(n, l);
        }
        for r in 0..op.h.rows {
            for l in 0..lanes {
                let mut curl = T::ZERO;
                for k in op.h.indptr[r]..op.h.indptr[r + 1] {
                    curl += op.h.data[k] * e[op.h.indices[k] * lanes + l];
                }
                h[r * lanes + l] -= dt * curl;
            }
        }
        if !all_finite(h) {
            return Err(Failure {
                code: 1,
                completed: n,
            });
        }
        for r in 0..op.e.rows {
            for l in 0..lanes {
                let mut curl = T::ZERO;
                for k in op.e.indptr[r]..op.e.indptr[r + 1] {
                    curl += op.e.data[k] * h[op.e.indices[k] * lanes + l];
                }
                let j = r * lanes + l;
                e[j] = op.ca[r] * e[j] + op.cb[r] * (curl + pattern[j] * pulse_step[l]);
            }
        }
        if !all_finite(e) {
            return Err(Failure {
                code: 1,
                completed: n,
            });
        }
        if let Some(obs) = observer.as_deref_mut()
            && !obs.indices.is_empty()
            && !observe(obs, e, lanes, start_step + n, dt_s)
        {
            return Err(Failure {
                code: 2,
                completed: n,
            });
        }
    }
    Ok(steps)
}

/// `hybrid<T,F>`: explicit complement plus the same-step local Schur solve.
#[allow(clippy::too_many_arguments)]
pub fn advance_hybrid<T: Real, F: Real>(
    op: Explicit<'_, T>,
    local: &Local<'_, T, F>,
    work: &mut Workspace<T, F>,
    e: &mut [T],
    h: &mut [T],
    lanes: usize,
    start_step: usize,
    dt_s: f64,
    pattern: &[T],
    pulse: Pulse<'_, T>,
    mut observer: Option<&mut Observer<'_, T>>,
) -> Result<usize, Failure> {
    let dt = T::from_f64(dt_s);
    let half = T::HALF;
    let rank = local.rank;
    let nlocal = local.indices.len();
    let nh = op.h.rows;
    let ne = op.e.rows;
    let steps = pulse.steps();
    let sparse = matches!(local.algebra, Algebra::Sparse { .. });
    work.ensure(nh, rank, lanes, sparse);
    let Workspace {
        dh,
        old_q,
        new_q,
        solve,
        sparse: sparse_work,
    } = work;
    for n in 0..steps {
        for r in 0..rank {
            for l in 0..lanes {
                let mut q = T::ZERO;
                if let Some(basis) = local.basis {
                    for j in 0..nlocal {
                        q += basis[j * rank + r] * e[local.indices[j] * lanes + l];
                    }
                } else {
                    q = e[local.indices[r] * lanes + l];
                }
                old_q[r * lanes + l] = q;
            }
        }
        for r in 0..nh {
            for l in 0..lanes {
                let mut value = T::ZERO;
                for k in op.h.indptr[r]..op.h.indptr[r + 1] {
                    value += op.h.data[k] * e[op.h.indices[k] * lanes + l];
                }
                dh[r * lanes + l] = value;
            }
        }
        for r in 0..rank {
            for l in 0..lanes {
                let mut prior = T::ZERO;
                let mut local_h = T::ZERO;
                let mut source = T::ZERO;
                match &local.algebra {
                    Algebra::Sparse { action, .. } => {
                        for k in action.indptr[r]..action.indptr[r + 1] {
                            prior += action.data[k] * old_q[action.indices[k] * lanes + l];
                        }
                    }
                    Algebra::Dense { action, .. } => {
                        for j in 0..rank {
                            prior += action[r * rank + j] * old_q[j * lanes + l];
                        }
                    }
                }
                for k in local.curl_t.indptr[r]..local.curl_t.indptr[r + 1] {
                    let j = local.curl_t.indices[k] * lanes + l;
                    local_h += local.curl_t.data[k] * (h[j] - half * dt * dh[j]);
                }
                if let Some(basis) = local.basis {
                    for j in 0..nlocal {
                        source += basis[j * rank + r] * pattern[local.indices[j] * lanes + l];
                    }
                } else {
                    source = pattern[local.indices[r] * lanes + l];
                }
                source = source * local.pulse.sample(n, l);
                solve[r * lanes + l] = cast(prior + dt * (local_h + source));
            }
        }
        match &local.algebra {
            Algebra::Sparse {
                lower,
                upper,
                diagonal,
                row_order,
                column_order,
                ..
            } => {
                for r in 0..rank {
                    for l in 0..lanes {
                        let mut value = solve[row_order[r] * lanes + l];
                        for k in lower.indptr[r]..lower.indptr[r + 1] {
                            value -= lower.data[k] * sparse_work[lower.indices[k] * lanes + l];
                        }
                        sparse_work[r * lanes + l] = value;
                    }
                }
                for r in (0..rank).rev() {
                    for l in 0..lanes {
                        let mut value = sparse_work[r * lanes + l];
                        for k in upper.indptr[r]..upper.indptr[r + 1] {
                            value -= upper.data[k] * sparse_work[upper.indices[k] * lanes + l];
                        }
                        let value = value / diagonal[r];
                        sparse_work[r * lanes + l] = value;
                        if !value.is_finite() {
                            return Err(Failure {
                                code: 3,
                                completed: n,
                            });
                        }
                        new_q[column_order[r] * lanes + l] = cast(value);
                    }
                }
            }
            Algebra::Dense { lower, .. } => {
                for l in 0..lanes {
                    for r in 0..rank {
                        let mut value = solve[r * lanes + l];
                        for j in 0..r {
                            value -= lower[r * rank + j] * solve[j * lanes + l];
                        }
                        solve[r * lanes + l] = value / lower[r * rank + r];
                    }
                    for r in (0..rank).rev() {
                        let mut value = solve[r * lanes + l];
                        for j in r + 1..rank {
                            value -= lower[j * rank + r] * solve[j * lanes + l];
                        }
                        let value = value / lower[r * rank + r];
                        solve[r * lanes + l] = value;
                        if !value.is_finite() {
                            return Err(Failure {
                                code: 3,
                                completed: n,
                            });
                        }
                        new_q[r * lanes + l] = cast(value);
                    }
                }
            }
        }
        for r in 0..nh {
            for l in 0..lanes {
                let mut value = T::ZERO;
                for k in local.curl.indptr[r]..local.curl.indptr[r + 1] {
                    let j = local.curl.indices[k] * lanes + l;
                    value += local.curl.data[k] * (old_q[j] + new_q[j]);
                }
                let j = r * lanes + l;
                h[j] -= dt * dh[j] + half * dt * value;
            }
        }
        if !all_finite(h) {
            return Err(Failure {
                code: 1,
                completed: n,
            });
        }
        let mut pulse_step = [T::ZERO; MAX_LANES];
        for (l, slot) in pulse_step.iter_mut().enumerate().take(lanes) {
            *slot = pulse.sample(n, l);
        }
        let mut local_index = 0;
        for r in 0..ne {
            if local_index < nlocal && r == local.indices[local_index] {
                local_index += 1;
                continue;
            }
            for l in 0..lanes {
                let mut value = T::ZERO;
                for k in op.e.indptr[r]..op.e.indptr[r + 1] {
                    value += op.e.data[k] * h[op.e.indices[k] * lanes + l];
                }
                let j = r * lanes + l;
                e[j] = op.ca[r] * e[j] + op.cb[r] * (value + pattern[j] * pulse_step[l]);
            }
        }
        for r in 0..nlocal {
            for l in 0..lanes {
                let mut value = T::ZERO;
                if let Some(basis) = local.basis {
                    for j in 0..rank {
                        value += basis[r * rank + j] * new_q[j * lanes + l];
                    }
                } else {
                    value = new_q[r * lanes + l];
                }
                e[local.indices[r] * lanes + l] = value;
            }
        }
        if !all_finite(e) {
            return Err(Failure {
                code: 1,
                completed: n,
            });
        }
        if let Some(obs) = observer.as_deref_mut()
            && !obs.indices.is_empty()
            && !observe(obs, e, lanes, start_step + n, dt_s)
        {
            return Err(Failure {
                code: 2,
                completed: n,
            });
        }
    }
    Ok(steps)
}

/// `sparse_csr_valid`: canonical bounded CSR, strict triangle when requested,
/// finite normal values.
fn sparse_valid<V: Real>(m: &Csr<V>, n: usize, triangle: i32) -> bool {
    if m.rows != n
        || m.indptr.len() != n + 1
        || m.indptr[0] != 0
        || m.indptr[n] != m.nnz()
        || m.nnz() > n * n
    {
        return false;
    }
    for r in 0..n {
        if m.indptr[r] > m.indptr[r + 1] || m.indptr[r + 1] > m.nnz() {
            return false;
        }
        let mut previous: Option<usize> = None;
        for k in m.indptr[r]..m.indptr[r + 1] {
            let i = m.indices[k];
            if previous.is_some_and(|p| i <= p)
                || i >= n
                || (triangle < 0 && i >= r)
                || (triangle > 0 && i <= r)
            {
                return false;
            }
            if !m.data[k].is_finite() || m.data[k].abs() < V::MIN_POSITIVE {
                return false;
            }
            previous = Some(i);
        }
    }
    true
}

/// `checked_sparse`: validate the sparse local descriptor before any write.
pub fn sparse_admitted<T: Real, F: Real>(
    local: &Local<'_, T, F>,
    ne: usize,
    nh: usize,
    lanes: usize,
) -> bool {
    let Algebra::Sparse {
        action,
        lower,
        upper,
        diagonal,
        row_order,
        column_order,
    } = &local.algebra
    else {
        return false;
    };
    let rank = local.rank;
    if rank != local.indices.len()
        || rank < 1
        || rank > MAX_LOCAL_RANK
        || ne <= rank
        || nh < 1
        || lanes < 1
        || lanes > MAX_LANES
        || local.basis.is_some()
        || diagonal.len() != rank
        || row_order.len() != rank
        || column_order.len() != rank
        || (local.pulse.stride != 1 && local.pulse.stride != lanes)
    {
        return false;
    }
    if !sparse_valid(action, rank, 0)
        || !sparse_valid(lower, rank, -1)
        || !sparse_valid(upper, rank, 1)
    {
        return false;
    }
    let mut rows = vec![false; rank];
    let mut columns = vec![false; rank];
    for r in 0..rank {
        let (row, column) = (row_order[r], column_order[r]);
        if row >= rank
            || column >= rank
            || rows[row]
            || columns[column]
            || row != column
            || local.indices[r] >= ne
            || (r > 0 && local.indices[r] <= local.indices[r - 1])
            || !diagonal[r].is_finite()
            || diagonal[r] < F::MIN_POSITIVE
            || !(F::ONE / diagonal[r]).is_finite()
        {
            return false;
        }
        rows[row] = true;
        columns[column] = true;
    }
    true
}
