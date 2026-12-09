//! Complete sparse factors for the local Schur equation (`sparse_local.py`).
//!
//! No numerical dropping or diagonal approximation is used. Admission checks
//! the supplied equation in its actual arithmetic; it does not certify field
//! accuracy. The symmetric matrix is factored as `P A P^T = L U` with unit
//! lower `L`, upper `U` and a symmetric permutation (`row_order ==
//! column_order`), exactly the structure the Python admission demands of
//! SuperLU (`diag_pivot_thresh=0`, `SymmetricMode`).
//!
//! Differences from SciPy, all inside the stated tolerances:
//! * the fill-reducing order is a deterministic minimum-degree order on the
//!   `A+A^T` graph followed by an elimination-tree postorder, not SuperLU's
//!   `genmmd`; permutations and fill can differ, the solve agrees to roundoff;
//! * the numeric factor is an up-looking LDL^T whose `U` rows are the exact
//!   elimination values (`U = D L^T` before division), not supernodal kernels;
//! * the 1-norm inverse estimate is the deterministic LAPACK `dlacn2`
//!   estimator (exact for `n <= 2`, like `onenormest`), not the randomized
//!   Higham-Tisseur block estimator; the FP32 spectral screen uses a dense
//!   symmetric eigensolve instead of ARPACK (`tol=1e-10`).
use super::dense::{Dense, Lacn2, LocalError, LocalResult, symmetric_eigenvalues};
use super::scalar::Real;
use std::collections::BTreeSet;

pub const SPARSE_ABI: &str = "harp-owned-cpu-sparse-local/2";
pub const FP32_ESTIMATED_SOLVE_ERROR_LIMIT: f64 = 4e-6;

/// Canonical CSR (sorted indices, no explicit zeros).
#[derive(Clone, Debug, PartialEq)]
pub struct CsrArrays<V> {
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<V>,
}
impl<V: Real> CsrArrays<V> {
    pub fn nnz(&self) -> usize {
        self.data.len()
    }
    fn bytes(&self) -> usize {
        8 * (self.indptr.len() + self.indices.len()) + V::BYTES * self.data.len()
    }
    fn from_rows(rows: Vec<Vec<(usize, V)>>, label: &'static str) -> LocalResult<Self> {
        let mut out = Self {
            indptr: vec![0],
            indices: Vec::new(),
            data: Vec::new(),
        };
        for mut row in rows {
            row.sort_by_key(|e| e.0);
            for (j, v) in row {
                if v != V::ZERO {
                    out.indices.push(j);
                    out.data.push(v);
                }
            }
            out.indptr.push(out.indices.len());
        }
        normal_nonzeros(&out.data, label)?;
        Ok(out)
    }
}

fn normal_nonzeros<V: Real>(values: &[V], label: &'static str) -> LocalResult<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(LocalError::Value(match label {
            "local Schur matrix" => "Nonfinite local Schur matrix",
            "local action" => "Nonfinite local action",
            _ => "Nonfinite factor/action entries",
        }));
    }
    if values
        .iter()
        .any(|&v| v != V::ZERO && v.abs() < V::MIN_POSITIVE)
    {
        return Err(LocalError::Value(
            "Subnormal coefficient is outside sparse precision admission",
        ));
    }
    Ok(())
}

/// Canonical cast of a dense FP64 equation; refuses dropped or subnormal
/// nonzeros. Returns the cast dense matrix and the maximum relative cast error.
fn cast_equation<V: Real>(value: &[f64], label: &'static str) -> LocalResult<(Vec<V>, f64)> {
    if value.iter().any(|v| !v.is_finite()) {
        return Err(LocalError::Value(if label == "local action" {
            "Nonfinite local action"
        } else {
            "Nonfinite local Schur matrix"
        }));
    }
    let cast: Vec<V> = value.iter().map(|&v| V::from_f64(v)).collect();
    if value
        .iter()
        .zip(&cast)
        .any(|(&o, &c)| o != 0. && c == V::ZERO)
    {
        return Err(LocalError::Value("cast would drop nonzero coefficients"));
    }
    let nonzero: Vec<V> = cast.iter().copied().filter(|v| *v != V::ZERO).collect();
    normal_nonzeros(&nonzero, label)?;
    let scale = value
        .iter()
        .fold(0f64, |a, v| a.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    let error = value
        .iter()
        .zip(&cast)
        .fold(0f64, |a, (&o, &c)| a.max((c.to_f64() - o).abs()));
    Ok((cast, error / scale))
}

/// Deterministic minimum-degree order of the off-diagonal `A+A^T` graph,
/// ties to the smallest index, then an elimination-tree postorder.
fn ordering(a: &[f64], n: usize) -> Vec<usize> {
    let mut adjacency: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for i in 0..n {
        for j in 0..n {
            if i != j && (a[i * n + j] != 0. || a[j * n + i] != 0.) {
                adjacency[i].insert(j);
            }
        }
    }
    let mut eliminated = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for _ in 0..n {
        let pivot = (0..n)
            .filter(|&i| !eliminated[i])
            .min_by_key(|&i| (adjacency[i].len(), i))
            .expect("remaining node");
        eliminated[pivot] = true;
        order.push(pivot);
        let neighbours: Vec<usize> = adjacency[pivot].iter().copied().collect();
        for &u in &neighbours {
            adjacency[u].remove(&pivot);
            for &v in &neighbours {
                if u != v {
                    adjacency[u].insert(v);
                }
            }
        }
        adjacency[pivot].clear();
    }
    // Elimination tree of the permuted matrix, then a children-ascending postorder.
    let mut position = vec![0; n];
    for (k, &i) in order.iter().enumerate() {
        position[i] = k;
    }
    let mut parent = vec![usize::MAX; n];
    let mut ancestor = vec![usize::MAX; n];
    for k in 0..n {
        let original = order[k];
        for j in 0..n {
            if a[original * n + j] == 0. && a[j * n + original] == 0. {
                continue;
            }
            let mut i = position[j];
            while i < k {
                let next = ancestor[i];
                ancestor[i] = k;
                if next == usize::MAX {
                    parent[i] = k;
                    break;
                }
                i = next;
            }
        }
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roots = Vec::new();
    for (i, &p) in parent.iter().enumerate() {
        if p == usize::MAX {
            roots.push(i);
        } else {
            children[p].push(i);
        }
    }
    let mut post = Vec::with_capacity(n);
    for root in roots {
        let mut stack = vec![(root, 0usize)];
        while let Some((node, child)) = stack.pop() {
            if child < children[node].len() {
                stack.push((node, child + 1));
                stack.push((children[node][child], 0));
            } else {
                post.push(node);
            }
        }
    }
    post.into_iter().map(|k| order[k]).collect()
}

/// Up-looking LDL^T of the permuted symmetric matrix in precision `V`.
/// Returns `(lower rows, upper rows, diagonal)` of `P A P^T = L U`.
#[allow(clippy::type_complexity)]
fn factor_permuted<V: Real>(
    a: &[V],
    n: usize,
    order: &[usize],
) -> LocalResult<(Vec<Vec<(usize, V)>>, Vec<Vec<(usize, V)>>, Vec<V>)> {
    let mut position = vec![0; n];
    for (k, &i) in order.iter().enumerate() {
        position[i] = k;
    }
    // Upper-triangle columns of the permuted matrix: entries (i, value), i <= k.
    let mut columns: Vec<Vec<(usize, V)>> = vec![Vec::new(); n];
    for (k, column) in columns.iter_mut().enumerate() {
        let original = order[k];
        for j in 0..n {
            let v = a[j * n + original];
            if v != V::ZERO && position[j] <= k {
                column.push((position[j], v));
            }
        }
    }
    let mut parent = vec![usize::MAX; n];
    let mut flag = vec![usize::MAX; n];
    for (k, column) in columns.iter().enumerate() {
        flag[k] = k;
        for &(i0, _) in column {
            let mut i = i0;
            if i < k {
                while flag[i] != k {
                    if parent[i] == usize::MAX {
                        parent[i] = k;
                    }
                    flag[i] = k;
                    i = parent[i];
                }
            }
        }
    }
    let mut lower_cols: Vec<Vec<(usize, V)>> = vec![Vec::new(); n];
    let mut lower_rows: Vec<Vec<(usize, V)>> = vec![Vec::new(); n];
    let mut upper_rows: Vec<Vec<(usize, V)>> = vec![Vec::new(); n];
    let mut diagonal = vec![V::ZERO; n];
    let mut y = vec![V::ZERO; n];
    let mut pattern = vec![0usize; n];
    flag.fill(usize::MAX);
    for k in 0..n {
        let mut top = n;
        flag[k] = k;
        for &(i0, v) in &columns[k] {
            y[i0] += v;
            let mut len = 0;
            let mut i = i0;
            while flag[i] != k {
                pattern[len] = i;
                len += 1;
                flag[i] = k;
                i = parent[i];
            }
            while len > 0 {
                top -= 1;
                len -= 1;
                pattern[top] = pattern[len];
            }
        }
        let mut d = y[k];
        y[k] = V::ZERO;
        while top < n {
            let i = pattern[top];
            top += 1;
            let yi = y[i];
            y[i] = V::ZERO;
            for &(row, value) in &lower_cols[i] {
                y[row] -= value * yi;
            }
            let l = yi / diagonal[i];
            d -= l * yi;
            lower_cols[i].push((k, l));
            lower_rows[k].push((i, l));
            upper_rows[i].push((k, yi));
        }
        if !d.is_finite() || d <= V::ZERO {
            return Err(LocalError::Value(
                "Local Schur matrix has a nonpositive pivot",
            ));
        }
        diagonal[k] = d;
    }
    Ok((lower_rows, upper_rows, diagonal))
}

/// Recorded admission evidence (`SparseLocalFactor.evidence`).
#[derive(Clone, Debug, PartialEq)]
pub struct SparseEvidence {
    pub factorizations: usize,
    pub production_factorizations: usize,
    pub conditioning_factorizations: usize,
    pub field_precision: &'static str,
    pub factor_precision: &'static str,
    pub matrix_cast_max_relative_error: f64,
    pub action_cast_max_relative_error: f64,
    pub factor_relative_residual: f64,
    pub condition_one_norm_estimate: f64,
    pub condition_two_norm_estimate: Option<f64>,
    pub estimated_condition_times_factor_epsilon: f64,
    pub estimated_spectral_condition_times_factor_epsilon: Option<f64>,
    pub condition_amplified_factor_defect: f64,
    pub action_nnz: usize,
    pub factor_nnz: usize,
    pub action_array_bytes: usize,
    pub factor_array_bytes: usize,
    pub retained_array_bytes: usize,
}

/// Immutable complete sparse local factor; dynamic work lives in attachments.
#[derive(Clone, Debug)]
pub struct SparseLocalFactor<T: Real, F: Real> {
    rank: usize,
    action: CsrArrays<T>,
    lower: CsrArrays<F>,
    upper: CsrArrays<F>,
    diagonal: Vec<F>,
    row_order: Vec<usize>,
    column_order: Vec<usize>,
    evidence: SparseEvidence,
}

fn solve_with<V: Real>(
    lower: &CsrArrays<V>,
    upper: &CsrArrays<V>,
    diagonal: &[V],
    order: &[usize],
    rhs: &[V],
) -> Vec<V> {
    let n = diagonal.len();
    let mut w = vec![V::ZERO; n];
    for r in 0..n {
        let mut value = rhs[order[r]];
        for k in lower.indptr[r]..lower.indptr[r + 1] {
            value -= lower.data[k] * w[lower.indices[k]];
        }
        w[r] = value;
    }
    for r in (0..n).rev() {
        let mut value = w[r];
        for k in upper.indptr[r]..upper.indptr[r + 1] {
            value -= upper.data[k] * w[upper.indices[k]];
        }
        w[r] = value / diagonal[r];
    }
    let mut out = vec![V::ZERO; n];
    for r in 0..n {
        out[order[r]] = w[r];
    }
    out
}

impl<T: Real, F: Real> SparseLocalFactor<T, F> {
    /// `a` is the local Schur matrix and `old_action` the old-state action,
    /// both dense row-major with any exact FP64 widening of their inputs.
    pub fn new(a: &[f64], old_action: &[f64], n: usize) -> LocalResult<Self> {
        if n == 0 || n > 2048 || a.len() != n * n || old_action.len() != n * n {
            return Err(LocalError::Value("Invalid bounded sparse local matrix"));
        }
        let (cast_a, matrix_cast_error) = cast_equation::<F>(a, "local Schur matrix")?;
        let (cast_old, action_cast_error) = cast_equation::<T>(old_action, "local action")?;
        let eps = F::EPSILON.to_f64();
        let a64: Vec<f64> = cast_a.iter().map(|v| v.to_f64()).collect();
        let matrix_scale = a64
            .iter()
            .fold(0f64, |m, v| m.max(v.abs()))
            .max(f64::MIN_POSITIVE);
        let relative = |values: &mut dyn Iterator<Item = f64>| {
            values
                .map(|v| (v / matrix_scale).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let norm_a = relative(&mut a64.iter().copied()).max(f64::MIN_POSITIVE);
        let asymmetry = relative(&mut (0..n * n).map(|t| a64[t] - a64[(t % n) * n + t / n]));
        if asymmetry > 32. * eps * norm_a {
            return Err(LocalError::Value("Local Schur matrix must be symmetric"));
        }
        let order = ordering(&a64, n);
        let (lower_rows, upper_rows, diagonal) = factor_permuted(&cast_a, n, &order)?;
        let action = CsrArrays::from_rows(
            (0..n)
                .map(|i| (0..n).map(|j| (j, cast_old[i * n + j])).collect())
                .collect(),
            "factor/action entries",
        )?;
        let lower = CsrArrays::from_rows(lower_rows, "factor/action entries")?;
        let upper = CsrArrays::from_rows(upper_rows, "factor/action entries")?;
        if diagonal.iter().any(|d| !d.is_finite() || *d <= F::ZERO) {
            return Err(LocalError::Value(
                "Local Schur matrix has a nonpositive pivot",
            ));
        }
        if diagonal
            .iter()
            .any(|&d| d < F::MIN_POSITIVE || !(F::ONE / d).is_finite())
        {
            return Err(LocalError::Value(
                "Local Schur matrix has unsafe subnormal/reciprocal pivots",
            ));
        }
        // Independent FP64 reconstruction of the exported factors.
        let mut product = vec![0f64; n * n];
        for r in 0..n {
            let mut row = vec![0f64; n];
            row[r] = 1.;
            for k in lower.indptr[r]..lower.indptr[r + 1] {
                row[lower.indices[k]] = lower.data[k].to_f64();
            }
            for (m, &l) in row.iter().enumerate() {
                if l == 0. {
                    continue;
                }
                product[r * n + m] += l * diagonal[m].to_f64();
                for k in upper.indptr[m]..upper.indptr[m + 1] {
                    product[r * n + upper.indices[k]] += l * upper.data[k].to_f64();
                }
            }
        }
        let error =
            relative(&mut (0..n * n).map(|t| product[t] - a64[order[t / n] * n + order[t % n]]))
                / norm_a;
        if !error.is_finite() || error > 256. * eps {
            return Err(LocalError::Value(
                "Sparse local permutation/factor residual failed",
            ));
        }
        // FP64 conditioning on the actual cast matrix; FP32 factors pay a
        // separately charged FP64 factorization, never hidden in solve.
        let is_f32 = F::BYTES == 4;
        let (l64, u64_, d64) = if is_f32 {
            let (lr, ur, d) = factor_permuted(&a64, n, &order)?;
            (
                CsrArrays::from_rows(lr, "factor/action entries")?,
                CsrArrays::from_rows(ur, "factor/action entries")?,
                d,
            )
        } else {
            (
                CsrArrays {
                    indptr: lower.indptr.clone(),
                    indices: lower.indices.clone(),
                    data: lower.data.iter().map(|v| v.to_f64()).collect(),
                },
                CsrArrays {
                    indptr: upper.indptr.clone(),
                    indices: upper.indices.clone(),
                    data: upper.data.iter().map(|v| v.to_f64()).collect(),
                },
                diagonal.iter().map(|v| v.to_f64()).collect(),
            )
        };
        let inverse = |x: &[f64]| solve_with(&l64, &u64_, &d64, &order, x);
        let inverse_norm = if n <= 2 {
            (0..n)
                .map(|j| {
                    let mut e = vec![0.; n];
                    e[j] = 1.;
                    inverse(&e).iter().map(|v| v.abs()).sum::<f64>()
                })
                .fold(0f64, f64::max)
        } else {
            let mut estimator = Lacn2::new(n);
            let mut x = vec![0.; n];
            while estimator.next(&mut x) != 0 {
                // Symmetric: A^-1 and A^-T coincide.
                x = inverse(&x);
            }
            estimator.est
        };
        let a_dense = Dense::new(n, n, a64)?;
        let condition = a_dense.norm1() * inverse_norm;
        let condition_two = if is_f32 {
            let eigen = symmetric_eigenvalues(&a_dense)?;
            Some(eigen[n - 1] / eigen[0])
        } else {
            None
        };
        let estimated_error = condition_two.map(|c| c * eps);
        let amplified_defect = condition * error;
        if !condition.is_finite()
            || (is_f32
                && (estimated_error
                    .is_none_or(|e| !e.is_finite() || e > FP32_ESTIMATED_SOLVE_ERROR_LIMIT)
                    || amplified_defect > FP32_ESTIMATED_SOLVE_ERROR_LIMIT))
        {
            return Err(LocalError::Value(
                "FP32 sparse factor conditioning exceeds declared solve-error screen",
            ));
        }
        let action_bytes = action.bytes();
        let factor_bytes = lower.bytes() + upper.bytes() + F::BYTES * n + 16 * n;
        let evidence = SparseEvidence {
            factorizations: 1 + usize::from(is_f32),
            production_factorizations: 1,
            conditioning_factorizations: usize::from(is_f32),
            field_precision: T::NAME,
            factor_precision: F::NAME,
            matrix_cast_max_relative_error: matrix_cast_error,
            action_cast_max_relative_error: action_cast_error,
            factor_relative_residual: error,
            condition_one_norm_estimate: condition,
            condition_two_norm_estimate: condition_two,
            estimated_condition_times_factor_epsilon: condition * eps,
            estimated_spectral_condition_times_factor_epsilon: estimated_error,
            condition_amplified_factor_defect: amplified_defect,
            action_nnz: action.nnz(),
            factor_nnz: lower.nnz() + upper.nnz() + 2 * n,
            action_array_bytes: action_bytes,
            factor_array_bytes: factor_bytes,
            retained_array_bytes: action_bytes + factor_bytes,
        };
        Ok(Self {
            rank: n,
            action,
            lower,
            upper,
            diagonal,
            row_order: order.clone(),
            column_order: order,
            evidence,
        })
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn action(&self) -> &CsrArrays<T> {
        &self.action
    }
    pub fn lower(&self) -> &CsrArrays<F> {
        &self.lower
    }
    pub fn upper(&self) -> &CsrArrays<F> {
        &self.upper
    }
    pub fn diagonal(&self) -> &[F] {
        &self.diagonal
    }
    pub fn row_order(&self) -> &[usize] {
        &self.row_order
    }
    pub fn column_order(&self) -> &[usize] {
        &self.column_order
    }
    pub fn evidence(&self) -> &SparseEvidence {
        &self.evidence
    }
    /// One execution's mutable work for 1..=32 source lanes.
    pub fn attach(&self, lanes: usize) -> LocalResult<SparseAttachment<'_, T, F>> {
        if lanes == 0 || lanes > 32 {
            return Err(LocalError::Value(
                "Sparse native execution requires one to 32 source lanes",
            ));
        }
        Ok(SparseAttachment {
            factor: self,
            lanes,
            work: vec![F::ZERO; self.rank * lanes],
        })
    }
}

/// Execution-owned lane-major workspace (`rank x lanes`).
pub struct SparseAttachment<'a, T: Real, F: Real> {
    factor: &'a SparseLocalFactor<T, F>,
    lanes: usize,
    work: Vec<F>,
}
impl<T: Real, F: Real> SparseAttachment<'_, T, F> {
    pub fn lanes(&self) -> usize {
        self.lanes
    }
    pub fn work_bytes(&self) -> usize {
        F::BYTES * self.work.len()
    }
    /// `prior = action q_old` in field precision (native accumulation order).
    pub fn prior(&self, r: usize, old: &[T], lane: usize) -> T {
        let a = &self.factor.action;
        let mut prior = T::ZERO;
        for k in a.indptr[r]..a.indptr[r + 1] {
            prior += a.data[k] * old[a.indices[k] * self.lanes + lane];
        }
        prior
    }
    /// Native permuted substitutions; writes `new[column_order[r]]`.
    pub fn solve(&mut self, rhs: &[F], new: &mut [T]) -> LocalResult<()> {
        let f = self.factor;
        let lanes = self.lanes;
        for r in 0..f.rank {
            for l in 0..lanes {
                let mut value = rhs[f.row_order[r] * lanes + l];
                for k in f.lower.indptr[r]..f.lower.indptr[r + 1] {
                    value -= f.lower.data[k] * self.work[f.lower.indices[k] * lanes + l];
                }
                self.work[r * lanes + l] = value;
            }
        }
        for r in (0..f.rank).rev() {
            for l in 0..lanes {
                let mut value = self.work[r * lanes + l];
                for k in f.upper.indptr[r]..f.upper.indptr[r + 1] {
                    value -= f.upper.data[k] * self.work[f.upper.indices[k] * lanes + l];
                }
                let value = value / f.diagonal[r];
                self.work[r * lanes + l] = value;
                if !value.is_finite() {
                    return Err(LocalError::Arithmetic(
                        "Native HARP chunk failed finite checking (code 3)",
                    ));
                }
                new[f.column_order[r] * lanes + l] = T::from_f64(value.to_f64());
            }
        }
        Ok(())
    }
}
