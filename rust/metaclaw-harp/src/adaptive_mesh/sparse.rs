//! Minimal compressed-sparse-row matrices for prolongations, lifts and the
//! harmonic operators the estimator multiplies (no factorization here).
use core::ops::{Add, Mul, Sub};

use super::numeric::C64;
use super::{Result, error};

/// Scalar field of a [`Csr`] matrix.
pub trait Scalar:
    Copy + PartialEq + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + core::fmt::Debug
{
    const ZERO: Self;
    fn from_real(value: f64) -> Self;
    fn is_finite_value(self) -> bool;
}

impl Scalar for f64 {
    const ZERO: Self = 0.;
    fn from_real(value: f64) -> Self {
        value
    }
    fn is_finite_value(self) -> bool {
        self.is_finite()
    }
}

impl Scalar for C64 {
    const ZERO: Self = C64::new(0., 0.);
    fn from_real(value: f64) -> Self {
        C64::new(value, 0.)
    }
    fn is_finite_value(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

/// CSR matrix with sorted, duplicate-free column indices per row.
#[derive(Clone, Debug, PartialEq)]
pub struct Csr<T> {
    pub rows: usize,
    pub cols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<T>,
}

impl<T: Scalar> Csr<T> {
    /// Assemble from `(row, col, value)` triplets: duplicates are summed in
    /// input order and, with `drop_zeros`, exact zeros are removed afterwards
    /// (scipy `coo_matrix(...).tocsr()` followed by `eliminate_zeros()`).
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, T)],
        drop_zeros: bool,
    ) -> Result<Self> {
        let mut counts = vec![0usize; rows + 1];
        for &(r, c, _) in triplets {
            if r >= rows || c >= cols {
                return Err(error("sparse triplet outside the matrix shape"));
            }
            counts[r + 1] += 1;
        }
        for r in 0..rows {
            counts[r + 1] += counts[r];
        }
        let mut next = counts.clone();
        let mut order = vec![0usize; triplets.len()];
        for (t, &(r, _, _)) in triplets.iter().enumerate() {
            order[next[r]] = t;
            next[r] += 1;
        }
        let mut indptr = Vec::with_capacity(rows + 1);
        let mut indices = Vec::with_capacity(triplets.len());
        let mut data = Vec::with_capacity(triplets.len());
        indptr.push(0);
        let mut row: Vec<usize> = Vec::new();
        for r in 0..rows {
            row.clear();
            row.extend_from_slice(&order[counts[r]..counts[r + 1]]);
            // Stable by column: duplicates sum in their input order.
            row.sort_by_key(|&t| triplets[t].1);
            let mut k = 0;
            while k < row.len() {
                let column = triplets[row[k]].1;
                let mut value = triplets[row[k]].2;
                k += 1;
                while k < row.len() && triplets[row[k]].1 == column {
                    value = value + triplets[row[k]].2;
                    k += 1;
                }
                if !(drop_zeros && value == T::ZERO) {
                    indices.push(column);
                    data.push(value);
                }
            }
            indptr.push(indices.len());
        }
        Ok(Self {
            rows,
            cols,
            indptr,
            indices,
            data,
        })
    }

    pub fn identity(n: usize) -> Self {
        Self {
            rows: n,
            cols: n,
            indptr: (0..=n).collect(),
            indices: (0..n).collect(),
            data: vec![T::from_real(1.); n],
        }
    }

    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Row `r` as `(columns, values)`.
    pub fn row(&self, r: usize) -> (&[usize], &[T]) {
        let span = self.indptr[r]..self.indptr[r + 1];
        (&self.indices[span.clone()], &self.data[span])
    }

    /// Validate the structural CSR invariants.
    pub fn validate(&self) -> Result<()> {
        if self.indptr.len() != self.rows + 1
            || self.indptr[0] != 0
            || self.indptr[self.rows] != self.indices.len()
            || self.indices.len() != self.data.len()
            || self.indptr.windows(2).any(|w| w[0] > w[1])
        {
            return Err(error("malformed CSR matrix"));
        }
        for r in 0..self.rows {
            let (cols, _) = self.row(r);
            if cols.iter().any(|&c| c >= self.cols) || cols.windows(2).any(|w| w[0] >= w[1]) {
                return Err(error(
                    "CSR columns must be sorted, unique and inside the shape",
                ));
            }
        }
        Ok(())
    }

    /// All `(row, col, value)` entries in row-major order.
    pub fn triplets(&self) -> Vec<(usize, usize, T)> {
        let mut out = Vec::with_capacity(self.nnz());
        for r in 0..self.rows {
            let (cols, values) = self.row(r);
            out.extend(cols.iter().zip(values).map(|(&c, &v)| (r, c, v)));
        }
        out
    }

    pub fn transpose(&self) -> Self {
        let mut triplets = Vec::with_capacity(self.nnz());
        for (r, c, v) in self.triplets() {
            triplets.push((c, r, v));
        }
        Self::from_triplets(self.cols, self.rows, &triplets, false)
            .expect("transposed entries stay inside the shape")
    }

    /// `self @ x` with `x` in a field that `T` scales.
    pub fn matvec<X>(&self, x: &[X]) -> Result<Vec<X>>
    where
        X: Copy + Add<Output = X>,
        T: Mul<X, Output = X>,
        X: Default,
    {
        if x.len() != self.cols {
            return Err(error("matrix-vector shape mismatch"));
        }
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let (cols, values) = self.row(r);
            let mut sum = X::default();
            for (&c, &v) in cols.iter().zip(values) {
                sum = sum + v * x[c];
            }
            out.push(sum);
        }
        Ok(out)
    }

    /// Sparse product `self @ other`.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if self.cols != other.rows {
            return Err(error("matrix-matrix shape mismatch"));
        }
        let mut sums = vec![T::ZERO; other.cols];
        let mut seen = vec![false; other.cols];
        let mut touched = Vec::new();
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for r in 0..self.rows {
            touched.clear();
            let (cols, values) = self.row(r);
            for (&k, &a) in cols.iter().zip(values) {
                let (inner, b) = other.row(k);
                for (&c, &w) in inner.iter().zip(b) {
                    sums[c] = sums[c] + a * w;
                    if !seen[c] {
                        seen[c] = true;
                        touched.push(c);
                    }
                }
            }
            touched.sort_unstable();
            for &c in &touched {
                if sums[c] != T::ZERO {
                    indices.push(c);
                    data.push(sums[c]);
                }
                sums[c] = T::ZERO;
                seen[c] = false;
            }
            indptr.push(indices.len());
        }
        Ok(Self {
            rows: self.rows,
            cols: other.cols,
            indptr,
            indices,
            data,
        })
    }
}

impl Csr<f64> {
    /// Real matrix times complex vector (scipy upcasts the matrix to complex).
    pub fn matvec_complex(&self, x: &[C64]) -> Result<Vec<C64>> {
        if x.len() != self.cols {
            return Err(error("matrix-vector shape mismatch"));
        }
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let (cols, values) = self.row(r);
            let mut sum = C64::new(0., 0.);
            for (&c, &v) in cols.iter().zip(values) {
                sum += C64::new(v * x[c].re - 0. * x[c].im, v * x[c].im + 0. * x[c].re);
            }
            out.push(sum);
        }
        Ok(out)
    }
}
