//! Compressed sparse row matrices with the SciPy semantics the edit family relies on.
//!
//! Construction from triplets sums duplicates and sorts each row; products and
//! sums drop exact zeros as SciPy's `csr_matmat`/`csr_binop_csr` do, so
//! structural counts agree with the Python reference. Row-wise accumulation
//! follows the stored order of the left operand, which is sorted here; SciPy's
//! linked-list product order can differ, so chained products agree to roundoff
//! rather than bitwise where a sum has more than one term.
use super::C64;

/// Scalar field shared by real and complex sparse arrays.
pub trait Scalar:
    Copy
    + PartialEq
    + Default
    + core::fmt::Debug
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Neg<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    fn to_c64(self) -> C64;
    fn is_finite_value(self) -> bool;
    fn modulus(self) -> f64;
    fn conjugate(self) -> Self;
    fn is_zero(self) -> bool {
        self == Self::zero()
    }
}

impl Scalar for f64 {
    fn zero() -> Self {
        0.
    }
    fn one() -> Self {
        1.
    }
    fn to_c64(self) -> C64 {
        C64::new(self, 0.)
    }
    fn is_finite_value(self) -> bool {
        self.is_finite()
    }
    fn modulus(self) -> f64 {
        self.abs()
    }
    fn conjugate(self) -> Self {
        self
    }
}

impl Scalar for C64 {
    fn zero() -> Self {
        C64::new(0., 0.)
    }
    fn one() -> Self {
        C64::new(1., 0.)
    }
    fn to_c64(self) -> C64 {
        self
    }
    fn is_finite_value(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn modulus(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn conjugate(self) -> Self {
        self.conj()
    }
}

/// Real-by-complex product with NumPy's promoted complex arithmetic values.
#[inline(always)]
pub fn rc(a: f64, b: C64) -> C64 {
    C64::new(a * b.re, a * b.im)
}

/// NumPy's complex128 division (Smith's algorithm with a reciprocal scale).
#[inline]
pub fn cdiv(a: C64, b: C64) -> C64 {
    let (ar, ai, br, bi) = (a.re, a.im, b.re, b.im);
    let (bra, bia) = (br.abs(), bi.abs());
    if bra >= bia {
        if bra == 0. && bia == 0. {
            return C64::new(ar / bra, ai / bia);
        }
        let rat = bi / br;
        let scl = 1.0 / (br + bi * rat);
        C64::new((ar + ai * rat) * scl, (ai - ar * rat) * scl)
    } else {
        let rat = br / bi;
        let scl = 1.0 / (bi + br * rat);
        C64::new((ar * rat + ai) * scl, (ai * rat - ar) * scl)
    }
}

/// Euclidean norm of a complex vector (sum of squared parts, then square root).
pub fn norm2(x: &[C64]) -> f64 {
    let mut re = 0.;
    let mut im = 0.;
    for v in x {
        re += v.re * v.re;
        im += v.im * v.im;
    }
    (re + im).sqrt()
}

/// Euclidean norm of a real vector.
pub fn norm2_real(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Conjugated inner product sum conj(a_i) b_i (NumPy `vdot`).
pub fn vdot(a: &[C64], b: &[C64]) -> C64 {
    let mut s = C64::new(0., 0.);
    for (x, y) in a.iter().zip(b) {
        s += x.conj() * y;
    }
    s
}

#[derive(Clone, Debug, PartialEq)]
pub struct Csr<T: Scalar> {
    pub nrows: usize,
    pub ncols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<T>,
}

impl<T: Scalar> Csr<T> {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            indptr: vec![0; nrows + 1],
            indices: Vec::new(),
            data: Vec::new(),
        }
    }

    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Triplets to CSR: duplicates summed in input order, columns sorted. Explicit zeros are kept.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        rows: &[usize],
        cols: &[usize],
        vals: &[T],
    ) -> Self {
        assert!(rows.len() == cols.len() && cols.len() == vals.len());
        let mut count = vec![0usize; nrows + 1];
        for &r in rows {
            assert!(r < nrows, "triplet row out of range");
            count[r + 1] += 1;
        }
        for i in 0..nrows {
            count[i + 1] += count[i];
        }
        let mut next = count.clone();
        let mut entries: Vec<(usize, T)> = vec![(0, T::zero()); rows.len()];
        for k in 0..rows.len() {
            assert!(cols[k] < ncols, "triplet column out of range");
            let p = next[rows[k]];
            entries[p] = (cols[k], vals[k]);
            next[rows[k]] += 1;
        }
        let mut indptr = vec![0usize; nrows + 1];
        let mut indices = Vec::with_capacity(rows.len());
        let mut data = Vec::with_capacity(rows.len());
        for i in 0..nrows {
            let row = &mut entries[count[i]..count[i + 1]];
            // Stable sort keeps duplicate order, so the duplicate sum follows input order.
            row.sort_by_key(|e| e.0);
            let mut p = 0;
            while p < row.len() {
                let c = row[p].0;
                let mut v = row[p].1;
                let mut q = p + 1;
                while q < row.len() && row[q].0 == c {
                    v = v + row[q].1;
                    q += 1;
                }
                indices.push(c);
                data.push(v);
                p = q;
            }
            indptr[i + 1] = indices.len();
        }
        Self {
            nrows,
            ncols,
            indptr,
            indices,
            data,
        }
    }

    pub fn identity(n: usize) -> Self {
        Self {
            nrows: n,
            ncols: n,
            indptr: (0..=n).collect(),
            indices: (0..n).collect(),
            data: vec![T::one(); n],
        }
    }

    pub fn diag(values: &[T]) -> Self {
        let n = values.len();
        Self {
            nrows: n,
            ncols: n,
            indptr: (0..=n).collect(),
            indices: (0..n).collect(),
            data: values.to_vec(),
        }
    }

    pub fn row(&self, i: usize) -> (&[usize], &[T]) {
        let (a, b) = (self.indptr[i], self.indptr[i + 1]);
        (&self.indices[a..b], &self.data[a..b])
    }

    pub fn get(&self, i: usize, j: usize) -> T {
        let (cols, vals) = self.row(i);
        match cols.binary_search(&j) {
            Ok(p) => vals[p],
            Err(_) => T::zero(),
        }
    }

    pub fn map<U: Scalar>(&self, f: impl Fn(T) -> U) -> Csr<U> {
        Csr {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr: self.indptr.clone(),
            indices: self.indices.clone(),
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }

    pub fn to_complex(&self) -> Csr<C64> {
        self.map(|v| v.to_c64())
    }

    pub fn conj(&self) -> Self {
        self.map(|v| v.conjugate())
    }

    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite_value())
    }

    /// Literal transpose with sorted rows.
    pub fn transpose(&self) -> Self {
        let mut count = vec![0usize; self.ncols + 1];
        for &c in &self.indices {
            count[c + 1] += 1;
        }
        for j in 0..self.ncols {
            count[j + 1] += count[j];
        }
        let mut next = count.clone();
        let mut indices = vec![0usize; self.nnz()];
        let mut data = vec![T::zero(); self.nnz()];
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                let c = self.indices[p];
                let q = next[c];
                indices[q] = i;
                data[q] = self.data[p];
                next[c] += 1;
            }
        }
        Self {
            nrows: self.ncols,
            ncols: self.nrows,
            indptr: count,
            indices,
            data,
        }
    }

    /// y = A x with sequential accumulation over the stored row order.
    pub fn matvec_c(&self, x: &[C64]) -> Vec<C64> {
        assert_eq!(x.len(), self.ncols);
        let mut y = vec![C64::new(0., 0.); self.nrows];
        for (i, yi) in y.iter_mut().enumerate() {
            let mut s = C64::new(0., 0.);
            for p in self.indptr[i]..self.indptr[i + 1] {
                s += self.data[p].to_c64() * x[self.indices[p]];
            }
            *yi = s;
        }
        y
    }

    /// y = A^T x (literal transpose), accumulated by scattering rows in order.
    pub fn rmatvec_c(&self, x: &[C64]) -> Vec<C64> {
        assert_eq!(x.len(), self.nrows);
        self.transpose().matvec_c(x)
    }

    /// Dense row-major block product A X (X has `k` columns, row-major n x k).
    pub fn matmat_c(&self, x: &[C64], k: usize) -> Vec<C64> {
        assert_eq!(x.len(), self.ncols * k);
        let mut y = vec![C64::new(0., 0.); self.nrows * k];
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                let a = self.data[p].to_c64();
                let row = &x[self.indices[p] * k..(self.indices[p] + 1) * k];
                let out = &mut y[i * k..(i + 1) * k];
                for c in 0..k {
                    out[c] += a * row[c];
                }
            }
        }
        y
    }

    /// Scale every stored value.
    pub fn scale(&self, s: T) -> Self {
        self.map(|v| v * s)
    }

    /// Rows `rows` in the given order.
    pub fn select_rows(&self, rows: &[usize]) -> Self {
        let mut indptr = Vec::with_capacity(rows.len() + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for &r in rows {
            let (c, v) = self.row(r);
            indices.extend_from_slice(c);
            data.extend_from_slice(v);
            indptr.push(indices.len());
        }
        Self {
            nrows: rows.len(),
            ncols: self.ncols,
            indptr,
            indices,
            data,
        }
    }

    /// Remove stored exact zeros.
    pub fn eliminate_zeros(&self) -> Self {
        let mut indptr = vec![0usize; self.nrows + 1];
        let mut indices = Vec::with_capacity(self.nnz());
        let mut data = Vec::with_capacity(self.nnz());
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                if !self.data[p].is_zero() {
                    indices.push(self.indices[p]);
                    data.push(self.data[p]);
                }
            }
            indptr[i + 1] = indices.len();
        }
        Self {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr,
            indices,
            data,
        }
    }

    /// Sparse product with sorted output; exact zeros are dropped (SciPy `csr_matmat`).
    pub fn matmul(&self, other: &Self) -> Self {
        assert_eq!(self.ncols, other.nrows);
        let mut indptr = vec![0usize; self.nrows + 1];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        let mut acc = vec![T::zero(); other.ncols];
        let mut seen = vec![usize::MAX; other.ncols];
        let mut touched: Vec<usize> = Vec::new();
        for i in 0..self.nrows {
            touched.clear();
            for p in self.indptr[i]..self.indptr[i + 1] {
                let j = self.indices[p];
                let a = self.data[p];
                for q in other.indptr[j]..other.indptr[j + 1] {
                    let k = other.indices[q];
                    if seen[k] != i {
                        seen[k] = i;
                        acc[k] = T::zero();
                        touched.push(k);
                    }
                    acc[k] = acc[k] + a * other.data[q];
                }
            }
            touched.sort_unstable();
            for &k in &touched {
                if !acc[k].is_zero() {
                    indices.push(k);
                    data.push(acc[k]);
                }
            }
            indptr[i + 1] = indices.len();
        }
        Self {
            nrows: self.nrows,
            ncols: other.ncols,
            indptr,
            indices,
            data,
        }
    }

    /// alpha*A + beta*B entrywise with sorted output; exact zeros dropped (SciPy `csr_binop_csr`).
    pub fn add_scaled(&self, alpha: T, other: &Self, beta: T) -> Self {
        assert!(self.nrows == other.nrows && self.ncols == other.ncols);
        let mut indptr = vec![0usize; self.nrows + 1];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..self.nrows {
            let (ac, av) = self.row(i);
            let (bc, bv) = other.row(i);
            let (mut p, mut q) = (0, 0);
            while p < ac.len() || q < bc.len() {
                let (c, v) = if q >= bc.len() || (p < ac.len() && ac[p] < bc[q]) {
                    p += 1;
                    (ac[p - 1], alpha * av[p - 1])
                } else if p >= ac.len() || bc[q] < ac[p] {
                    q += 1;
                    (bc[q - 1], beta * bv[q - 1])
                } else {
                    p += 1;
                    q += 1;
                    (ac[p - 1], alpha * av[p - 1] + beta * bv[q - 1])
                };
                if !v.is_zero() {
                    indices.push(c);
                    data.push(v);
                }
            }
            indptr[i + 1] = indices.len();
        }
        Self {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr,
            indices,
            data,
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        self.add_scaled(T::one(), other, T::one())
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add_scaled(T::one(), other, -T::one())
    }

    /// Diagonal entries (zero where not stored).
    pub fn diagonal(&self) -> Vec<T> {
        (0..self.nrows.min(self.ncols))
            .map(|i| self.get(i, i))
            .collect()
    }

    /// Frobenius norm.
    pub fn frobenius(&self) -> f64 {
        let mut s = 0.;
        for v in &self.data {
            let m = v.modulus();
            s += m * m;
        }
        s.sqrt()
    }

    /// Dense row-major copy.
    pub fn to_dense(&self) -> Vec<T> {
        let mut d = vec![T::zero(); self.nrows * self.ncols];
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                d[i * self.ncols + self.indices[p]] =
                    d[i * self.ncols + self.indices[p]] + self.data[p];
            }
        }
        d
    }

    /// Stored bytes as SciPy reports them (values plus int32 indices and indptr).
    pub fn scipy_bytes(&self) -> usize {
        self.nnz() * (core::mem::size_of::<T>() + 4) + (self.nrows + 1) * 4
    }

    /// Whether any stored entry lies in one of the listed columns.
    pub fn touches_columns(&self, columns: &[usize]) -> bool {
        let mut mark = vec![false; self.ncols];
        for &c in columns {
            if c < self.ncols {
                mark[c] = true;
            }
        }
        self.indices
            .iter()
            .zip(&self.data)
            .any(|(&c, v)| mark[c] && !v.is_zero())
    }
}

impl Csr<f64> {
    /// Entrywise product A .* A (for `lift.multiply(lift)`).
    pub fn squared(&self) -> Self {
        self.map(|v| v * v)
    }
}
