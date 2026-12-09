//! Sparse complex matrices, a reordered banded LU and SciPy's restarted GMRES.
//!
//! The Python diagnostics use SciPy (`csr_matrix`, SuperLU `spsolve`/`splu`,
//! `gmres`). CSR products and sums here use the canonical sorted order and
//! accumulate in ascending column order. The direct solver is a reverse
//! Cuthill-McKee ordered banded LU with partial pivoting: the same equation,
//! with different rounding and a bandwidth-bounded memory admission instead
//! of SuperLU's fill-reducing supernodal factorization.

use super::{
    C64, Result,
    complex::{ONE, ZERO, norm},
    refuse,
};
use crate::Error;

/// Canonical compressed sparse row matrix (sorted, duplicate-free columns).
#[derive(Clone, Debug, PartialEq)]
pub struct Csr {
    pub rows: usize,
    pub cols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<C64>,
}

impl Csr {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            indptr: vec![0; rows + 1],
            indices: Vec::new(),
            data: Vec::new(),
        }
    }

    /// COO triplets; duplicates are summed in input order, as SciPy does.
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: impl IntoIterator<Item = (usize, usize, C64)>,
    ) -> Result<Self> {
        let mut entries: Vec<(usize, usize, C64)> = triplets.into_iter().collect();
        if entries.iter().any(|&(r, c, _)| r >= rows || c >= cols) {
            return Err(refuse(
                Error::InvalidIndex,
                "Sparse entry outside matrix shape",
            ));
        }
        // Stable sort keeps duplicate input order for the summation.
        entries.sort_by_key(|&(r, c, _)| (r, c));
        let mut out = Self::zeros(rows, cols);
        out.indices.reserve(entries.len());
        out.data.reserve(entries.len());
        let mut last: Option<(usize, usize)> = None;
        for (r, c, v) in entries {
            if last == Some((r, c)) {
                *out.data.last_mut().expect("existing entry") += v;
            } else {
                out.indices.push(c);
                out.data.push(v);
                out.indptr[r + 1] += 1;
                last = Some((r, c));
            }
        }
        for i in 0..rows {
            out.indptr[i + 1] += out.indptr[i];
        }
        Ok(out)
    }

    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, C64)> + '_ {
        (self.indptr[i]..self.indptr[i + 1]).map(move |k| (self.indices[k], self.data[k]))
    }

    pub fn matvec(&self, x: &[C64]) -> Vec<C64> {
        assert_eq!(x.len(), self.cols, "matvec shape");
        (0..self.rows)
            .map(|i| {
                let mut sum = ZERO;
                for (j, v) in self.row(i) {
                    sum += v * x[j];
                }
                sum
            })
            .collect()
    }

    /// Real right-hand vector promoted to complex.
    pub fn matvec_real(&self, x: &[f64]) -> Vec<C64> {
        assert_eq!(x.len(), self.cols, "matvec shape");
        (0..self.rows)
            .map(|i| {
                let mut sum = ZERO;
                for (j, v) in self.row(i) {
                    sum += v * C64::real(x[j]);
                }
                sum
            })
            .collect()
    }

    pub fn transpose(&self) -> Self {
        let mut counts = vec![0usize; self.cols + 1];
        for &j in &self.indices {
            counts[j + 1] += 1;
        }
        for j in 0..self.cols {
            counts[j + 1] += counts[j];
        }
        let mut next = counts.clone();
        let mut indices = vec![0; self.nnz()];
        let mut data = vec![ZERO; self.nnz()];
        for i in 0..self.rows {
            for (j, v) in self.row(i) {
                indices[next[j]] = i;
                data[next[j]] = v;
                next[j] += 1;
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            indptr: counts,
            indices,
            data,
        }
    }

    pub fn conj_transpose(&self) -> Self {
        let mut t = self.transpose();
        for v in &mut t.data {
            *v = v.conj();
        }
        t
    }

    /// Sparse product. Each entry sums `a[i,k] b[k,j]` in ascending `k`.
    pub fn matmul(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows, "matmul shape");
        let mut out = Self::zeros(self.rows, other.cols);
        let mut accumulator = vec![ZERO; other.cols];
        let mut seen = vec![usize::MAX; other.cols];
        let mut columns = Vec::new();
        for i in 0..self.rows {
            columns.clear();
            for (k, a) in self.row(i) {
                for (j, b) in other.row(k) {
                    if seen[j] != i {
                        seen[j] = i;
                        accumulator[j] = ZERO;
                        columns.push(j);
                    }
                    accumulator[j] += a * b;
                }
            }
            columns.sort_unstable();
            for &j in &columns {
                out.indices.push(j);
                out.data.push(accumulator[j]);
            }
            out.indptr[i + 1] = out.indices.len();
        }
        out
    }

    /// `alpha * self + beta * other` with union sparsity.
    pub fn add_scaled(&self, alpha: C64, other: &Self, beta: C64) -> Self {
        assert!(
            self.rows == other.rows && self.cols == other.cols,
            "add shape"
        );
        let mut out = Self::zeros(self.rows, self.cols);
        for i in 0..self.rows {
            let (mut p, mut q) = (self.indptr[i], other.indptr[i]);
            let (pe, qe) = (self.indptr[i + 1], other.indptr[i + 1]);
            while p < pe || q < qe {
                let jp = if p < pe { self.indices[p] } else { usize::MAX };
                let jq = if q < qe { other.indices[q] } else { usize::MAX };
                if jp == jq {
                    out.indices.push(jp);
                    out.data.push(alpha * self.data[p] + beta * other.data[q]);
                    p += 1;
                    q += 1;
                } else if jp < jq {
                    out.indices.push(jp);
                    out.data.push(alpha * self.data[p]);
                    p += 1;
                } else {
                    out.indices.push(jq);
                    out.data.push(beta * other.data[q]);
                    q += 1;
                }
            }
            out.indptr[i + 1] = out.indices.len();
        }
        out
    }

    /// Plain sum `self + other` (SciPy `+`).
    pub fn add(&self, other: &Self) -> Self {
        let mut out = Self::zeros(self.rows, self.cols);
        for i in 0..self.rows {
            let (mut p, mut q) = (self.indptr[i], other.indptr[i]);
            let (pe, qe) = (self.indptr[i + 1], other.indptr[i + 1]);
            while p < pe || q < qe {
                let jp = if p < pe { self.indices[p] } else { usize::MAX };
                let jq = if q < qe { other.indices[q] } else { usize::MAX };
                if jp == jq {
                    out.indices.push(jp);
                    out.data.push(self.data[p] + other.data[q]);
                    p += 1;
                    q += 1;
                } else if jp < jq {
                    out.indices.push(jp);
                    out.data.push(self.data[p]);
                    p += 1;
                } else {
                    out.indices.push(jq);
                    out.data.push(other.data[q]);
                    q += 1;
                }
            }
            out.indptr[i + 1] = out.indices.len();
        }
        out
    }

    pub fn map(&self, f: impl Fn(C64) -> C64) -> Self {
        let mut out = self.clone();
        for v in &mut out.data {
            *v = f(*v);
        }
        out
    }

    /// Left diagonal scaling `diag(d) @ self`.
    pub fn scale_rows(&self, d: &[C64]) -> Self {
        let mut out = self.clone();
        for i in 0..self.rows {
            for k in self.indptr[i]..self.indptr[i + 1] {
                out.data[k] = d[i] * out.data[k];
            }
        }
        out
    }

    /// Right diagonal scaling `self @ diag(d)`.
    pub fn scale_cols(&self, d: &[C64]) -> Self {
        let mut out = self.clone();
        for k in 0..self.nnz() {
            out.data[k] = out.data[k] * d[self.indices[k]];
        }
        out
    }

    /// Column selection `self[:, keep]`.
    pub fn select_cols(&self, keep: &[usize]) -> Self {
        let mut map = vec![usize::MAX; self.cols];
        for (new, &old) in keep.iter().enumerate() {
            map[old] = new;
        }
        let mut out = Self::zeros(self.rows, keep.len());
        for i in 0..self.rows {
            for (j, v) in self.row(i) {
                if map[j] != usize::MAX {
                    out.indices.push(map[j]);
                    out.data.push(v);
                }
            }
            out.indptr[i + 1] = out.indices.len();
        }
        out
    }

    /// Column Euclidean norms.
    pub fn column_norms(&self) -> Vec<f64> {
        let mut sums = vec![0.; self.cols];
        for k in 0..self.nnz() {
            sums[self.indices[k]] += self.data[k].norm_sqr();
        }
        sums.into_iter().map(f64::sqrt).collect()
    }

    /// Frobenius norm.
    pub fn frobenius(&self) -> f64 {
        norm(&self.data)
    }

    pub fn diagonal_matrix(d: &[C64]) -> Self {
        Self {
            rows: d.len(),
            cols: d.len(),
            indptr: (0..=d.len()).collect(),
            indices: (0..d.len()).collect(),
            data: d.to_vec(),
        }
    }

    pub fn to_dense(&self) -> Vec<C64> {
        let mut dense = vec![ZERO; self.rows * self.cols];
        for i in 0..self.rows {
            for (j, v) in self.row(i) {
                dense[i * self.cols + j] = v;
            }
        }
        dense
    }
}

/// Upper bound on band storage (complex entries) for the direct solver.
pub const BAND_STORAGE_LIMIT: usize = 64 * 1024 * 1024;

/// Reverse Cuthill-McKee ordered banded LU with partial pivoting.
pub struct BandLu {
    n: usize,
    kl: usize,
    ku: usize,
    width: usize,
    band: Vec<C64>,
    pivots: Vec<usize>,
    /// `order[new] = old` unknown index.
    order: Vec<usize>,
}

fn reverse_cuthill_mckee(a: &Csr) -> Vec<usize> {
    let n = a.rows;
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for (j, _) in a.row(i) {
            if i != j {
                adjacency[i].push(j);
                adjacency[j].push(i);
            }
        }
    }
    for list in &mut adjacency {
        list.sort_unstable();
        list.dedup();
    }
    let degree: Vec<usize> = adjacency.iter().map(Vec::len).collect();
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut by_degree: Vec<usize> = (0..n).collect();
    by_degree.sort_by_key(|&i| (degree[i], i));
    for &start in &by_degree {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let begin = order.len();
        order.push(start);
        let mut head = begin;
        while head < order.len() {
            let node = order[head];
            head += 1;
            let mut next: Vec<usize> = adjacency[node]
                .iter()
                .copied()
                .filter(|&j| !visited[j])
                .collect();
            next.sort_by_key(|&j| (degree[j], j));
            for j in next {
                visited[j] = true;
                order.push(j);
            }
        }
    }
    order.reverse();
    order
}

impl BandLu {
    pub fn factor(a: &Csr) -> Result<Self> {
        if a.rows != a.cols || a.rows == 0 {
            return Err(refuse(
                Error::Shape,
                "Direct solve requires a square nonempty matrix",
            ));
        }
        if a.data.iter().any(|v| !v.is_finite()) {
            return Err(refuse(
                Error::NonFinite,
                "Direct solve matrix has nonfinite entries",
            ));
        }
        let n = a.rows;
        let order = reverse_cuthill_mckee(a);
        let mut position = vec![0; n];
        for (new, &old) in order.iter().enumerate() {
            position[old] = new;
        }
        let (mut kl, mut ku) = (0usize, 0usize);
        for i in 0..n {
            for (j, _) in a.row(i) {
                let (r, c) = (position[i], position[j]);
                if r > c {
                    kl = kl.max(r - c);
                } else {
                    ku = ku.max(c - r);
                }
            }
        }
        let width = 2 * kl + ku + 1;
        if n.checked_mul(width).is_none_or(|s| s > BAND_STORAGE_LIMIT) {
            return Err(refuse(
                Error::Overflow,
                "Direct solve bandwidth exceeds the Rust banded-LU storage admission",
            ));
        }
        let mut band = vec![ZERO; n * width];
        // Row r stores columns r-kl ..= r+ku+kl at offset (c + kl - r).
        for i in 0..n {
            for (j, v) in a.row(i) {
                let (r, c) = (position[i], position[j]);
                band[r * width + (c + kl - r)] += v;
            }
        }
        let mut lu = Self {
            n,
            kl,
            ku,
            width,
            band,
            pivots: vec![0; n],
            order,
        };
        lu.eliminate()?;
        Ok(lu)
    }

    #[inline]
    fn at(&self, r: usize, c: usize) -> usize {
        r * self.width + (c + self.kl - r)
    }

    fn eliminate(&mut self) -> Result<()> {
        let (n, kl, ku) = (self.n, self.kl, self.ku);
        let upper = ku + kl;
        for k in 0..n {
            let last_row = (k + kl).min(n - 1);
            let mut pivot = k;
            let mut best = -1.;
            for r in k..=last_row {
                let v = self.band[self.at(r, k)];
                let magnitude = v.re.abs() + v.im.abs();
                if magnitude > best {
                    best = magnitude;
                    pivot = r;
                }
            }
            self.pivots[k] = pivot;
            if best <= 0. {
                return Err(refuse(
                    Error::InvalidCoefficient,
                    "Direct solve matrix is singular",
                ));
            }
            let last_col = (k + upper).min(n - 1);
            if pivot != k {
                for c in k..=last_col {
                    let (x, y) = (self.at(k, c), self.at(pivot, c));
                    self.band.swap(x, y);
                }
            }
            let diagonal = self.band[self.at(k, k)];
            for r in k + 1..=last_row {
                let index = self.at(r, k);
                let l = self.band[index] / diagonal;
                self.band[index] = l;
                if l.is_zero() {
                    continue;
                }
                for c in k + 1..=last_col {
                    let source = self.band[self.at(k, c)];
                    let target = self.at(r, c);
                    self.band[target] -= l * source;
                }
            }
        }
        Ok(())
    }

    pub fn dimension(&self) -> usize {
        self.n
    }

    pub fn bandwidths(&self) -> (usize, usize) {
        (self.kl, self.ku)
    }

    pub fn storage_entries(&self) -> usize {
        self.band.len()
    }

    pub fn solve(&self, rhs: &[C64]) -> Vec<C64> {
        assert_eq!(rhs.len(), self.n, "solve shape");
        let (n, kl) = (self.n, self.kl);
        let upper = self.ku + kl;
        let mut x: Vec<C64> = self.order.iter().map(|&old| rhs[old]).collect();
        for k in 0..n {
            x.swap(k, self.pivots[k]);
            let value = x[k];
            if value.is_zero() {
                continue;
            }
            for r in k + 1..=(k + kl).min(n - 1) {
                x[r] -= self.band[self.at(r, k)] * value;
            }
        }
        for k in (0..n).rev() {
            let mut sum = x[k];
            for c in k + 1..=(k + upper).min(n - 1) {
                sum -= self.band[self.at(k, c)] * x[c];
            }
            x[k] = sum / self.band[self.at(k, k)];
        }
        let mut out = vec![ZERO; n];
        for (new, &old) in self.order.iter().enumerate() {
            out[old] = x[new];
        }
        out
    }
}

/// LAPACK 3.10+ `zlartg`: `[c s; -conj(s) c] [f; g] = [r; 0]`, `c` real.
pub fn zlartg(f: C64, g: C64) -> (f64, C64, C64) {
    let safmin = f64::MIN_POSITIVE;
    let safmax = 1. / safmin;
    let rtmin = safmin.sqrt();
    if g.is_zero() {
        return (1., ZERO, f);
    }
    let abssq = |z: C64| z.re * z.re + z.im * z.im;
    if f.is_zero() {
        if g.re == 0. {
            let r = g.im.abs();
            return (0., C64::new(g.re / r, -g.im / r), C64::real(r));
        }
        if g.im == 0. {
            let r = g.re.abs();
            return (0., C64::new(g.re / r, -g.im / r), C64::real(r));
        }
        let g1 = g.re.abs().max(g.im.abs());
        let rtmax = (safmax / 2.).sqrt();
        if g1 > rtmin && g1 < rtmax {
            let d = abssq(g).sqrt();
            return (0., C64::new(g.re / d, -g.im / d), C64::real(d));
        }
        let u = safmax.min(safmin.max(g1));
        let gs = C64::new(g.re / u, g.im / u);
        let d = abssq(gs).sqrt();
        return (0., C64::new(gs.re / d, -gs.im / d), C64::real(d * u));
    }
    let f1 = f.re.abs().max(f.im.abs());
    let g1 = g.re.abs().max(g.im.abs());
    let mut rtmax = (safmax / 4.).sqrt();
    if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let f2 = abssq(f);
        let g2 = abssq(g);
        let h2 = f2 + g2;
        if f2 >= h2 * safmin {
            let c = (f2 / h2).sqrt();
            let r = C64::new(f.re / c, f.im / c);
            rtmax *= 2.;
            let s = if f2 > rtmin && h2 < rtmax {
                let d = (f2 * h2).sqrt();
                g.conj() * C64::new(f.re / d, f.im / d)
            } else {
                g.conj() * C64::new(r.re / h2, r.im / h2)
            };
            return (c, s, r);
        }
        let d = (f2 * h2).sqrt();
        let c = f2 / d;
        let r = if c >= safmin {
            C64::new(f.re / c, f.im / c)
        } else {
            C64::new(f.re * (h2 / d), f.im * (h2 / d))
        };
        return (c, g.conj() * C64::new(f.re / d, f.im / d), r);
    }
    // Scaled algorithm.
    let u = safmax.min(safmin.max(f1.max(g1)));
    let gs = C64::new(g.re / u, g.im / u);
    let g2 = abssq(gs);
    let (fs, f2, h2, w);
    if f1 / u < rtmin {
        let v = safmax.min(safmin.max(f1));
        w = v / u;
        fs = C64::new(f.re / v, f.im / v);
        f2 = abssq(fs);
        h2 = f2 * (w * w) + g2;
    } else {
        w = 1.;
        fs = C64::new(f.re / u, f.im / u);
        f2 = abssq(fs);
        h2 = f2 + g2;
    }
    let (c, r, s);
    if f2 >= h2 * safmin {
        let cc = (f2 / h2).sqrt();
        c = cc;
        r = C64::new(fs.re / cc, fs.im / cc);
        rtmax *= 2.;
        s = if f2 > rtmin && h2 < rtmax {
            let d = (f2 * h2).sqrt();
            gs.conj() * C64::new(fs.re / d, fs.im / d)
        } else {
            gs.conj() * C64::new(r.re / h2, r.im / h2)
        };
    } else {
        let d = (f2 * h2).sqrt();
        let cc = f2 / d;
        c = cc;
        r = if cc >= safmin {
            C64::new(fs.re / cc, fs.im / cc)
        } else {
            C64::new(fs.re * (h2 / d), fs.im * (h2 / d))
        };
        s = gs.conj() * C64::new(fs.re / d, fs.im / d);
    }
    (c * w, s, C64::new(r.re * u, r.im * u))
}

/// Restarted GMRES result, with SciPy's `info` convention.
#[derive(Clone, Debug)]
pub struct GmresResult {
    pub solution: Vec<C64>,
    pub info: usize,
    /// `callback_type='pr_norm'` values: preconditioned residual / ||b||.
    pub history: Vec<f64>,
}

/// SciPy 1.17 `gmres` (MGS Arnoldi, Givens, gh-8400 tolerance control), zero
/// initial guess, `atol=0`. `maxiter` counts restart cycles.
pub fn gmres(
    n: usize,
    mut matvec: impl FnMut(&[C64]) -> Vec<C64>,
    mut psolve: impl FnMut(&[C64]) -> Vec<C64>,
    b: &[C64],
    rtol: f64,
    restart: usize,
    maxiter: usize,
) -> GmresResult {
    let mut x = vec![ZERO; n];
    let mut history = Vec::new();
    let bnrm2 = norm(b);
    let atol = 0f64.max(rtol * bnrm2);
    if bnrm2 == 0. {
        return GmresResult {
            solution: b.to_vec(),
            info: 0,
            history,
        };
    }
    let eps = f64::EPSILON;
    let restart = restart.min(n);
    let mb_nrm2 = norm(&psolve(b));
    let mut ptol_max_factor = 1f64;
    let mut ptol = mb_nrm2 * ptol_max_factor.min(atol / bnrm2);
    let mut presid = 0f64;
    let mut v = vec![vec![ZERO; n]; restart + 1];
    let mut h = vec![vec![ZERO; restart + 1]; restart];
    let mut givens = vec![(0f64, ZERO); restart];
    let mut r = b.to_vec();
    let mut rnorm = f64::INFINITY;
    for iteration in 0..maxiter {
        if iteration == 0 && norm(&r) < atol {
            return GmresResult {
                solution: x,
                info: 0,
                history,
            };
        }
        v[0] = psolve(&r);
        let tmp = norm(&v[0]);
        let inverse = 1. / tmp;
        for value in &mut v[0] {
            *value = value.scale(inverse);
        }
        let mut s = vec![ZERO; restart + 1];
        s[0] = C64::real(tmp);
        let mut breakdown = false;
        let mut col = 0;
        for c in 0..restart {
            col = c;
            let av = matvec(&v[c]);
            let mut w = psolve(&av);
            let h0 = norm(&w);
            for k in 0..=c {
                // np.vdot(v[k], w) = sum conj(v) w
                let mut dot = ZERO;
                for (a, bb) in v[k].iter().zip(&w) {
                    dot += a.conj() * *bb;
                }
                h[c][k] = dot;
                for (target, basis) in w.iter_mut().zip(&v[k]) {
                    *target -= dot * *basis;
                }
            }
            let h1 = norm(&w);
            h[c][c + 1] = C64::real(h1);
            v[c + 1].clone_from(&w);
            if h1 <= eps * h0 {
                h[c][c + 1] = ZERO;
                breakdown = true;
            } else {
                let inverse = 1. / h1;
                for value in &mut v[c + 1] {
                    *value = value.scale(inverse);
                }
            }
            for k in 0..c {
                let (cc, sk) = givens[k];
                let (n0, n1) = (h[c][k], h[c][k + 1]);
                let cz = C64::real(cc);
                h[c][k] = cz * n0 + sk * n1;
                h[c][k + 1] = -(sk.conj()) * n0 + cz * n1;
            }
            let (cc, sk, mag) = zlartg(h[c][c], h[c][c + 1]);
            givens[c] = (cc, sk);
            h[c][c] = mag;
            h[c][c + 1] = ZERO;
            let t = -(sk.conj()) * s[c];
            s[c] = C64::real(cc) * s[c];
            s[c + 1] = t;
            presid = t.abs();
            history.push(presid / bnrm2);
            if presid <= ptol || breakdown {
                break;
            }
        }
        if h[col][col].is_zero() {
            s[col] = ZERO;
        }
        let mut y: Vec<C64> = s[..=col].to_vec();
        for k in (1..=col).rev() {
            if !y[k].is_zero() {
                y[k] = y[k] / h[k][k];
                let t = y[k];
                for i in 0..k {
                    y[i] -= t * h[k][i];
                }
            }
        }
        if !y[0].is_zero() {
            y[0] = y[0] / h[0][0];
        }
        for (i, value) in x.iter_mut().enumerate() {
            let mut sum = ZERO;
            for (k, yk) in y.iter().enumerate() {
                sum += *yk * v[k][i];
            }
            *value += sum;
        }
        let ax = matvec(&x);
        r = b.iter().zip(&ax).map(|(bb, a)| *bb - *a).collect();
        rnorm = norm(&r);
        if rnorm <= atol || breakdown {
            break;
        } else if presid <= ptol {
            ptol_max_factor = eps.max(0.25 * ptol_max_factor);
        } else {
            ptol_max_factor = 1f64.min(1.5 * ptol_max_factor);
        }
        ptol = presid * ptol_max_factor.min(atol / rnorm);
    }
    GmresResult {
        solution: x,
        info: if rnorm <= atol { 0 } else { maxiter },
        history,
    }
}

/// Deterministic complex probe used where SciPy draws a seeded normal vector.
pub fn probe(n: usize) -> Vec<C64> {
    (0..n)
        .map(|k| {
            let t = k as f64;
            C64::new((0.61 * t + 0.3).sin() + 0.2, (0.47 * t - 0.8).cos())
        })
        .collect()
}

pub(crate) fn identity(n: usize) -> Csr {
    Csr::diagonal_matrix(&vec![ONE; n])
}
