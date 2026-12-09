//! Shared numerics for the filter observers.
//!
//! Reductions and complex divisions reproduce the NumPy 1.26 / CPython 3.11
//! operation order used by the Python reference, so results are bitwise equal
//! wherever the reference does not call BLAS, LAPACK or SuperLU. Dense
//! decompositions use nalgebra and agree to rounding only.
use super::ObserverError;
use nalgebra::{Complex, DMatrix};

/// Complex binary64 scalar used by the observers.
pub type C64 = Complex<f64>;

/// `np.finfo(float).tiny`.
pub const TINY: f64 = f64::MIN_POSITIVE;

/// NumPy 1.26 float64 `np.sum`: pairwise with eight accumulators per leaf.
pub fn pairwise_sum(values: &[f64]) -> f64 {
    pairwise_sum_by(values.len(), |i| values[i])
}

/// [`pairwise_sum`] over `f(0..n)` without materializing the terms.
pub fn pairwise_sum_by(n: usize, f: impl Fn(usize) -> f64 + Copy) -> f64 {
    fn leaf(start: usize, n: usize, f: impl Fn(usize) -> f64 + Copy) -> f64 {
        if n < 8 {
            let mut res = -0.0;
            for i in 0..n {
                res += f(start + i);
            }
            res
        } else if n <= 128 {
            let mut r: [f64; 8] = core::array::from_fn(|j| f(start + j));
            let mut i = 8;
            while i < n - n % 8 {
                for (j, acc) in r.iter_mut().enumerate() {
                    *acc += f(start + i + j);
                }
                i += 8;
            }
            let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n {
                res += f(start + i);
                i += 1;
            }
            res
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            leaf(start, n2, f) + leaf(start + n2, n - n2, f)
        }
    }
    0.0 + leaf(0, n, f)
}

/// NumPy 1.26 complex128 `np.sum` (pairwise over interleaved real pairs).
pub fn pairwise_sum_complex(values: &[C64]) -> C64 {
    pairwise_sum_complex_by(values.len(), |i| values[i])
}

/// [`pairwise_sum_complex`] over `f(0..m)`.
pub fn pairwise_sum_complex_by(m: usize, f: impl Fn(usize) -> C64 + Copy) -> C64 {
    fn leaf(start: usize, m: usize, f: impl Fn(usize) -> C64 + Copy) -> (f64, f64) {
        let n = 2 * m;
        if n < 8 {
            let (mut rr, mut ri) = (-0.0, -0.0);
            for k in 0..m {
                let z = f(start + k);
                rr += z.re;
                ri += z.im;
            }
            (rr, ri)
        } else if n <= 128 {
            let mut r = [0.0; 8];
            for j in 0..4 {
                let z = f(start + j);
                r[2 * j] = z.re;
                r[2 * j + 1] = z.im;
            }
            let mut i = 8;
            while i < n - n % 8 {
                let k = i / 2;
                for j in 0..4 {
                    let z = f(start + k + j);
                    r[2 * j] += z.re;
                    r[2 * j + 1] += z.im;
                }
                i += 8;
            }
            let mut rr = (r[0] + r[2]) + (r[4] + r[6]);
            let mut ri = (r[1] + r[3]) + (r[5] + r[7]);
            while i < n {
                let z = f(start + i / 2);
                rr += z.re;
                ri += z.im;
                i += 2;
            }
            (rr, ri)
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            let k = n2 / 2;
            let a = leaf(start, k, f);
            let b = leaf(start + k, m - k, f);
            (a.0 + b.0, a.1 + b.1)
        }
    }
    let (re, im) = leaf(0, m, f);
    C64::new(0.0 + re, 0.0 + im)
}

/// NumPy complex128 division (Smith's method with a reciprocal scale).
pub fn np_cdiv(a: C64, b: C64) -> C64 {
    let (in2r_abs, in2i_abs) = (b.re.abs(), b.im.abs());
    if in2r_abs >= in2i_abs {
        if in2r_abs == 0.0 && in2i_abs == 0.0 {
            C64::new(a.re / in2r_abs, a.im / in2r_abs)
        } else {
            let rat = b.im / b.re;
            let scl = 1.0 / (b.re + b.im * rat);
            C64::new((a.re + a.im * rat) * scl, (a.im - a.re * rat) * scl)
        }
    } else {
        let rat = b.re / b.im;
        let scl = 1.0 / (b.im + b.re * rat);
        C64::new((a.re * rat + a.im) * scl, (a.im * rat - a.re) * scl)
    }
}

/// CPython 3.11 `complex.__truediv__`; `None` where CPython raises.
pub fn py_cdiv(a: C64, b: C64) -> Option<C64> {
    let (abs_breal, abs_bimag) = (b.re.abs(), b.im.abs());
    if abs_breal >= abs_bimag {
        if abs_breal == 0.0 {
            return None;
        }
        let ratio = b.im / b.re;
        let denom = b.re + b.im * ratio;
        Some(C64::new(
            (a.re + a.im * ratio) / denom,
            (a.im - a.re * ratio) / denom,
        ))
    } else if abs_bimag >= abs_breal {
        let ratio = b.re / b.im;
        let denom = b.re * ratio + b.im;
        Some(C64::new(
            (a.re * ratio + a.im) / denom,
            (a.im * ratio - a.re) / denom,
        ))
    } else {
        Some(C64::new(f64::NAN, f64::NAN))
    }
}

/// NumPy's `npy_clog`, which uses `log1p` when |z| is near one.
pub fn np_log(z: C64) -> C64 {
    let (ax, ay) = (z.re.abs(), z.im.abs());
    let rr = if ax > f64::MAX / 4.0 || ay > f64::MAX / 4.0 {
        (ax / 2.0).hypot(ay / 2.0).ln() + core::f64::consts::LN_2
    } else if ax < f64::MIN_POSITIVE && ay < f64::MIN_POSITIVE {
        if ax > 0.0 || ay > 0.0 {
            let scale = 2f64.powi(53);
            (ax * scale).hypot(ay * scale).ln() - 53.0 * core::f64::consts::LN_2
        } else {
            f64::NEG_INFINITY
        }
    } else {
        let h = ax.hypot(ay);
        if (0.71..=1.73).contains(&h) {
            let (am, an) = if ax > ay { (ax, ay) } else { (ay, ax) };
            ((am - 1.0) * (am + 1.0) + an * an).ln_1p() / 2.0
        } else {
            h.ln()
        }
    };
    C64::new(rr, z.im.atan2(z.re))
}

/// `abs(z)` as NumPy and CPython compute it (`hypot`).
#[inline]
pub fn cabs(z: C64) -> f64 {
    z.re.hypot(z.im)
}

/// NumPy `max` semantics: any NaN propagates. `None` for an empty slice.
pub fn np_max(values: &[f64]) -> Option<f64> {
    let mut iter = values.iter().copied();
    let mut best = iter.next()?;
    for v in iter {
        if v.is_nan() || best.is_nan() {
            best = f64::NAN;
        } else if v > best {
            best = v;
        }
    }
    Some(best)
}

/// NumPy `min` semantics: any NaN propagates. `None` for an empty slice.
pub fn np_min(values: &[f64]) -> Option<f64> {
    let mut iter = values.iter().copied();
    let mut best = iter.next()?;
    for v in iter {
        if v.is_nan() || best.is_nan() {
            best = f64::NAN;
        } else if v < best {
            best = v;
        }
    }
    Some(best)
}

/// Python built-in `max` over a sequence (first item wins unless a later one is greater).
pub fn py_max(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut iter = values.into_iter();
    let mut best = iter.next()?;
    for v in iter {
        if v > best {
            best = v;
        }
    }
    Some(best)
}

/// Python `format(x, f".{precision}g")`.
pub fn format_g(x: f64, precision: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let p = precision.max(1);
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let scientific = format!("{:.*e}", p - 1, x);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("Rust exponential formatting has an exponent");
    let exponent: i32 = exponent.parse().expect("integer exponent");
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exponent < -4 || exponent >= p as i32 {
        format!(
            "{}e{}{:02}",
            strip(mantissa),
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    } else {
        strip(&format!("{:.*}", (p as i32 - 1 - exponent) as usize, x))
    }
}

/// Python `repr` of a printable string.
pub fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `np.diff` of the axis.
pub fn widths(axis: &[f64]) -> Vec<f64> {
    axis.windows(2).map(|w| w[1] - w[0]).collect()
}

/// HARP `_axis_metrics` dual control lengths (half cells at both ends).
pub fn native_duals(axis: &[f64]) -> Vec<f64> {
    let n = axis.len();
    (0..n)
        .map(|i| {
            let low = if i == 0 {
                axis[0]
            } else {
                (axis[i - 1] + axis[i]) / 2.0
            };
            let high = if i == n - 1 {
                axis[n - 1]
            } else {
                (axis[i] + axis[i + 1]) / 2.0
            };
            high - low
        })
        .collect()
}

/// Cell centres `(a[:-1] + a[1:]) / 2`.
pub fn centres(axis: &[f64]) -> Vec<f64> {
    axis.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect()
}

/// `line_reference._lookup`: nearest grid index, ties to the right neighbour.
pub fn lookup(value: f64, grid: &[f64]) -> usize {
    let last = grid.len() - 1;
    let index = grid.partition_point(|&g| g < value).min(last);
    let left = index.saturating_sub(1).min(last);
    if (grid[left] - value).abs() < (grid[index] - value).abs() {
        left
    } else {
        index
    }
}

/// Compressed sparse rows with explicit storage order.
#[derive(Clone, Debug, PartialEq)]
pub struct Csr {
    pub rows: usize,
    pub cols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<f64>,
}

impl Csr {
    /// Validated CSR; storage order is kept as given.
    pub fn new(
        rows: usize,
        cols: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<Self, ObserverError> {
        if indptr.len() != rows + 1
            || indptr[0] != 0
            || indptr.windows(2).any(|w| w[0] > w[1])
            || indptr[rows] != indices.len()
            || indices.len() != data.len()
            || indices.iter().any(|&c| c >= cols)
        {
            return Err(ObserverError::SparseShape);
        }
        Ok(Self {
            rows,
            cols,
            indptr,
            indices,
            data,
        })
    }

    /// Canonical CSR (sorted columns, duplicates summed) from triplets, as
    /// `scipy.sparse.coo_matrix(...).tocsr()` with sorted indices.
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        mut triplets: Vec<(usize, usize, f64)>,
    ) -> Result<Self, ObserverError> {
        if triplets.iter().any(|&(r, c, _)| r >= rows || c >= cols) {
            return Err(ObserverError::SparseShape);
        }
        triplets.sort_by_key(|&(r, c, _)| (r, c));
        let mut indptr = vec![0; rows + 1];
        let mut indices: Vec<usize> = Vec::with_capacity(triplets.len());
        let mut data: Vec<f64> = Vec::with_capacity(triplets.len());
        let mut last: Option<(usize, usize)> = None;
        for (r, c, v) in triplets {
            if last == Some((r, c)) {
                *data.last_mut().expect("previous entry") += v;
            } else {
                indices.push(c);
                data.push(v);
                indptr[r + 1] += 1;
                last = Some((r, c));
            }
        }
        for r in 0..rows {
            indptr[r + 1] += indptr[r];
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

    /// Drop explicitly stored zeros (`eliminate_zeros`).
    pub fn eliminate_zeros(&mut self) {
        let mut indptr = vec![0; self.rows + 1];
        let mut indices = Vec::with_capacity(self.indices.len());
        let mut data = Vec::with_capacity(self.data.len());
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                if self.data[k] != 0.0 {
                    indices.push(self.indices[k]);
                    data.push(self.data[k]);
                }
            }
            indptr[r + 1] = indices.len();
        }
        self.indptr = indptr;
        self.indices = indices;
        self.data = data;
    }

    /// `A @ x` in SciPy's sequential row order.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .map(|r| {
                let mut sum = 0.0;
                for k in self.indptr[r]..self.indptr[r + 1] {
                    sum += self.data[k] * x[self.indices[k]];
                }
                sum
            })
            .collect()
    }

    /// Complex `A @ x` (real data promoted to complex, as SciPy does).
    pub fn matvec_complex(&self, x: &[C64]) -> Vec<C64> {
        (0..self.rows)
            .map(|r| {
                let mut sum = C64::new(0.0, 0.0);
                for k in self.indptr[r]..self.indptr[r + 1] {
                    sum += C64::new(self.data[k], 0.0) * x[self.indices[k]];
                }
                sum
            })
            .collect()
    }

    /// `A.T @ x` in SciPy's CSC accumulation order.
    pub fn transpose_matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.cols];
        for (r, &xr) in x.iter().enumerate().take(self.rows) {
            for k in self.indptr[r]..self.indptr[r + 1] {
                y[self.indices[k]] += self.data[k] * xr;
            }
        }
        y
    }
}

/// Minimum-norm complex least squares `min ||A X - B||` with NumPy's
/// `lstsq(rcond=None)` singular-value cutoff (eps * max(M, N) * s_max).
pub fn lstsq_complex(a: &DMatrix<C64>, b: &DMatrix<C64>) -> Result<DMatrix<C64>, ObserverError> {
    let (m, n) = a.shape();
    let svd = nalgebra::SVD::try_new(a.clone(), true, true, f64::EPSILON, 100_000)
        .ok_or(ObserverError::Decomposition)?;
    let smax = svd.singular_values.iter().copied().fold(0.0, f64::max);
    let cutoff = f64::EPSILON * m.max(n) as f64 * smax;
    svd.solve(b, cutoff)
        .map_err(|_| ObserverError::Decomposition)
}

/// Real singular values (descending) and the NumPy `pinv(rcond=1e-15)`.
pub fn pinv_real(a: &DMatrix<f64>) -> Result<(Vec<f64>, DMatrix<f64>), ObserverError> {
    let svd = nalgebra::SVD::try_new(a.clone(), true, true, f64::EPSILON, 100_000)
        .ok_or(ObserverError::Decomposition)?;
    let singular: Vec<f64> = svd.singular_values.iter().copied().collect();
    let smax = singular.iter().copied().fold(0.0, f64::max);
    let pinv = svd
        .pseudo_inverse(1e-15 * smax)
        .map_err(|_| ObserverError::Decomposition)?;
    Ok((singular, pinv))
}

/// Symmetric positive-definite solve by envelope (skyline) Cholesky.
///
/// `lower[i]` lists `(j, a_ij)` with `j <= i` (duplicates summed). A pivot at
/// or below `1e-13 * a_ii` is refused as singular: SciPy's `spsolve` would
/// instead warn and return non-finite values for a floating component.
pub fn solve_spd_envelope(
    lower: &[Vec<(usize, f64)>],
    rhs: &[f64],
) -> Result<Vec<f64>, ObserverError> {
    let n = lower.len();
    if rhs.len() != n {
        return Err(ObserverError::SparseShape);
    }
    let mut first = vec![0usize; n];
    let mut start = vec![0usize; n + 1];
    for i in 0..n {
        let f = lower[i].iter().map(|&(j, _)| j).min().unwrap_or(i).min(i);
        if lower[i].iter().any(|&(j, _)| j > i) {
            return Err(ObserverError::SparseShape);
        }
        first[i] = f;
        start[i + 1] = start[i] + (i - f + 1);
    }
    let mut l = vec![0.0; start[n]];
    for i in 0..n {
        for &(j, v) in &lower[i] {
            l[start[i] + j - first[i]] += v;
        }
    }
    let at = |start: &[usize], first: &[usize], i: usize, j: usize| start[i] + j - first[i];
    for i in 0..n {
        let fi = first[i];
        let diagonal = l[at(&start, &first, i, i)];
        for j in fi..i {
            let fj = first[j];
            let k0 = fi.max(fj);
            let mut s = l[at(&start, &first, i, j)];
            for k in k0..j {
                s -= l[at(&start, &first, i, k)] * l[at(&start, &first, j, k)];
            }
            l[at(&start, &first, i, j)] = s / l[at(&start, &first, j, j)];
        }
        let mut d = diagonal;
        for k in fi..i {
            let v = l[at(&start, &first, i, k)];
            d -= v * v;
        }
        if !d.is_finite() || d <= 1e-13 * diagonal.abs() {
            return Err(ObserverError::SingularStatic);
        }
        l[at(&start, &first, i, i)] = d.sqrt();
    }
    let mut y = rhs.to_vec();
    for i in 0..n {
        let mut s = y[i];
        for k in first[i]..i {
            s -= l[at(&start, &first, i, k)] * y[k];
        }
        y[i] = s / l[at(&start, &first, i, i)];
    }
    for i in (0..n).rev() {
        y[i] /= l[at(&start, &first, i, i)];
        let yi = y[i];
        for k in first[i]..i {
            y[k] -= l[at(&start, &first, i, k)] * yi;
        }
    }
    Ok(y)
}
