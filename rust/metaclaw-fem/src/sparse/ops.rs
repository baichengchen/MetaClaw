//! Canonical CSR operations and deterministic vector arithmetic.

use super::Csr;
use crate::solve::LinearOperator;
use crate::{FemError, Result, Scalar, par};
use std::collections::HashMap;
use std::mem::size_of_val;

/// Fixed chunk length for sparse row operations.
pub const ROW_CHUNK: usize = 1024;
/// Fixed chunk length for vector operations and reductions.
pub const VEC_CHUNK: usize = 4096;

pub(super) fn check_ptr(ptr: &[usize], end: usize) -> Result<()> {
    if ptr.first() != Some(&0)
        || ptr.last() != Some(&end)
        || ptr.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(FemError::Invalid("invalid sparse offsets".into()));
    }
    Ok(())
}

pub(super) fn check_index_capacity(n: usize) -> Result<()> {
    if n.saturating_sub(1) > u32::MAX as usize {
        return Err(FemError::Refused(
            "sparse dimension exceeds u32 index capacity".into(),
        ));
    }
    Ok(())
}

fn check_selection(indices: &[u32], limit: usize) -> Result<()> {
    if indices.last().is_some_and(|&i| i as usize >= limit)
        || indices.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(FemError::Invalid(
            "sparse indices must be ascending, unique and in range".into(),
        ));
    }
    Ok(())
}

impl<T: Scalar> Csr<T> {
    /// Construct a matrix with no stored entries.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            indptr: vec![0; nrows.saturating_add(1)],
            indices: Vec::new(),
            data: Vec::new(),
        }
    }

    /// Construct a square identity matrix with u32-representable indices.
    pub fn identity(n: usize) -> Self {
        if check_index_capacity(n).is_err() {
            return Self::zeros(0, 0);
        }
        Self {
            nrows: n,
            ncols: n,
            indptr: (0..=n).collect(),
            indices: (0..n).map(|i| i as u32).collect(),
            data: vec![T::one(); n],
        }
    }

    /// Construct from triplets, summing duplicates in their original order.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        rows: &[u32],
        cols: &[u32],
        vals: &[T],
    ) -> Result<Self> {
        if rows.len() != cols.len() || rows.len() != vals.len() {
            return Err(FemError::Invalid("triplet lengths differ".into()));
        }
        if rows.iter().any(|&i| i as usize >= nrows) || cols.iter().any(|&j| j as usize >= ncols) {
            return Err(FemError::Invalid("triplet index out of range".into()));
        }
        check_index_capacity(nrows)?;
        check_index_capacity(ncols)?;
        let mut order: Vec<_> = (0..vals.len()).collect();
        order.sort_unstable_by_key(|&p| (rows[p], cols[p], p));
        let mut out = Self::zeros(nrows, ncols);
        for p in order {
            let row_end = &mut out.indptr[rows[p] as usize + 1];
            if *row_end != 0 && out.indices.last() == Some(&cols[p]) {
                if let Some(last) = out.data.last_mut() {
                    *last += vals[p];
                }
            } else {
                *row_end += 1;
                out.indices.push(cols[p]);
                out.data.push(vals[p]);
            }
        }
        for i in 0..nrows {
            out.indptr[i + 1] += out.indptr[i];
        }
        Ok(out)
    }

    /// Number of stored entries, including explicit zeros.
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Check CSR lengths, offsets, column bounds and canonical ordering.
    pub fn validate(&self) -> Result<()> {
        if self.indptr.len().checked_sub(1) != Some(self.nrows)
            || self.indices.len() != self.data.len()
        {
            return Err(FemError::Invalid("inconsistent CSR lengths".into()));
        }
        check_ptr(&self.indptr, self.nnz())?;
        for pair in self.indptr.windows(2) {
            check_selection(&self.indices[pair[0]..pair[1]], self.ncols)?;
        }
        Ok(())
    }

    /// Compute y = A x, summing each row in column order.
    pub fn matvec(&self, x: &[T], y: &mut [T]) -> Result<()> {
        if x.len() != self.ncols || y.len() != self.nrows {
            return Err(FemError::Invalid("CSR matvec dimension mismatch".into()));
        }
        self.validate()?;
        par::for_each_mut(y, ROW_CHUNK, |start, chunk| {
            for (i, dest) in (start..).zip(chunk) {
                let mut sum = T::zero();
                for p in self.indptr[i]..self.indptr[i + 1] {
                    sum += self.data[p] * x[self.indices[p] as usize];
                }
                *dest = sum;
            }
        });
        Ok(())
    }

    /// Compute y = A^H x by scattering rows in order.
    pub fn matvec_conj_transpose(&self, x: &[T], y: &mut [T]) -> Result<()> {
        if x.len() != self.nrows || y.len() != self.ncols {
            return Err(FemError::Invalid(
                "CSR adjoint matvec dimension mismatch".into(),
            ));
        }
        self.validate()?;
        y.fill(T::zero());
        for (i, &source) in x.iter().enumerate() {
            for p in self.indptr[i]..self.indptr[i + 1] {
                y[self.indices[p] as usize] += self.data[p].conj() * source;
            }
        }
        Ok(())
    }

    /// Transpose a canonical CSR matrix.
    pub fn transpose(&self) -> Self {
        self.transpose_with(|value| value)
    }

    /// Conjugate-transpose a canonical CSR matrix.
    pub fn conj_transpose(&self) -> Self {
        self.transpose_with(T::conj)
    }

    fn transpose_with(&self, transform: impl Fn(T) -> T) -> Self {
        if self.validate().is_err() || check_index_capacity(self.nrows).is_err() {
            return Self::zeros(0, 0);
        }
        let mut out = Self::zeros(self.ncols, self.nrows);
        for &j in &self.indices {
            out.indptr[j as usize + 1] += 1;
        }
        for j in 0..self.ncols {
            out.indptr[j + 1] += out.indptr[j];
        }
        out.indices.resize(self.nnz(), 0);
        out.data.resize(self.nnz(), T::zero());
        let mut next = out.indptr[..self.ncols].to_vec();
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                let dest = &mut next[self.indices[p] as usize];
                out.indices[*dest] = i as u32;
                out.data[*dest] = transform(self.data[p]);
                *dest += 1;
            }
        }
        out
    }

    /// Look up an entry by binary search, returning zero for an absent entry.
    pub fn get(&self, i: usize, j: usize) -> T {
        if i >= self.nrows || j >= self.ncols {
            return T::zero();
        }
        let value = || {
            let j = u32::try_from(j).ok()?;
            let start = *self.indptr.get(i)?;
            let end = *self.indptr.get(i + 1)?;
            let offset = self.indices.get(start..end)?.binary_search(&j).ok()?;
            self.data.get(start + offset).copied()
        };
        value().unwrap_or_else(T::zero)
    }

    /// Copy the main diagonal, including zeros for missing entries.
    pub fn diagonal(&self) -> Vec<T> {
        (0..self.nrows.min(self.ncols))
            .map(|i| self.get(i, i))
            .collect()
    }

    /// Extract the specified ascending, unique rows and columns.
    pub fn submatrix(&self, rows: &[u32], cols: &[u32]) -> Result<Self> {
        self.validate()?;
        check_selection(rows, self.nrows)?;
        check_selection(cols, self.ncols)?;
        let mut out = Self::zeros(rows.len(), cols.len());
        for (i, &r) in rows.iter().enumerate() {
            for p in self.indptr[r as usize]..self.indptr[r as usize + 1] {
                if let Ok(j) = cols.binary_search(&self.indices[p]) {
                    out.indices.push(j as u32);
                    out.data.push(self.data[p]);
                }
            }
            out.indptr[i + 1] = out.nnz();
        }
        Ok(out)
    }

    /// Compute alpha * self + beta * other on the union of both patterns.
    pub fn add_scaled(&self, alpha: T, other: &Self, beta: T) -> Result<Self> {
        if (self.nrows, self.ncols) != (other.nrows, other.ncols) {
            return Err(FemError::Invalid("CSR addition dimension mismatch".into()));
        }
        self.validate()?;
        other.validate()?;
        let mut out = Self::zeros(self.nrows, self.ncols);
        for i in 0..self.nrows {
            let mut left = self.indptr[i]..self.indptr[i + 1];
            let mut right = other.indptr[i]..other.indptr[i + 1];
            while !left.is_empty() || !right.is_empty() {
                let lcol = (!left.is_empty()).then(|| self.indices[left.start]);
                let rcol = (!right.is_empty()).then(|| other.indices[right.start]);
                let col = lcol.into_iter().chain(rcol).min().unwrap_or_default();
                let value = match (lcol == Some(col), rcol == Some(col)) {
                    (true, true) => {
                        let value = alpha * self.data[left.start] + beta * other.data[right.start];
                        left.start += 1;
                        right.start += 1;
                        value
                    }
                    (true, false) => {
                        let value = alpha * self.data[left.start];
                        left.start += 1;
                        value
                    }
                    (false, _) => {
                        let value = beta * other.data[right.start];
                        right.start += 1;
                        value
                    }
                };
                out.indices.push(col);
                out.data.push(value);
            }
            out.indptr[i + 1] = out.nnz();
        }
        Ok(out)
    }

    /// Multiply by row-wise Gustavson accumulation in fixed parallel chunks.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if self.ncols != other.nrows {
            return Err(FemError::Invalid("CSR product dimension mismatch".into()));
        }
        self.validate()?;
        other.validate()?;
        let chunks = par::map_chunks(self.nrows, ROW_CHUNK, |rows| {
            let mut accum = HashMap::new();
            let mut local = Self::zeros(rows.len(), other.ncols);
            for (i, row) in rows.enumerate() {
                for p in self.indptr[row]..self.indptr[row + 1] {
                    let k = self.indices[p] as usize;
                    for q in other.indptr[k]..other.indptr[k + 1] {
                        *accum.entry(other.indices[q]).or_insert_with(T::zero) +=
                            self.data[p] * other.data[q];
                    }
                }
                let start = local.indices.len();
                local.indices.extend(accum.keys().copied());
                local.indices[start..].sort_unstable();
                local
                    .data
                    .extend(local.indices[start..].iter().map(|j| accum[j]));
                accum.clear();
                local.indptr[i + 1] = local.nnz();
            }
            local
        });
        let mut out = Self::zeros(self.nrows, other.ncols);
        let mut row = 1;
        for chunk in chunks {
            let offset = out.nnz();
            for end in chunk.indptr.into_iter().skip(1) {
                out.indptr[row] = offset + end;
                row += 1;
            }
            out.indices.extend(chunk.indices);
            out.data.extend(chunk.data);
        }
        Ok(out)
    }

    /// Scale all stored entries, preserving the sparsity pattern.
    pub fn scale(&mut self, s: T) {
        par::for_each_mut(&mut self.data, VEC_CHUNK, |_, chunk| {
            chunk.iter_mut().for_each(|value| *value *= s);
        });
    }

    /// Copy to row-major dense storage, limited to 50 million entries.
    pub fn to_dense(&self) -> Result<Vec<T>> {
        let len = self
            .nrows
            .checked_mul(self.ncols)
            .filter(|&len| len <= 50_000_000)
            .ok_or_else(|| FemError::Refused("dense copy exceeds 50 million entries".into()))?;
        self.validate()?;
        let mut dense = vec![T::zero(); len];
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                dense[i * self.ncols + self.indices[p] as usize] = self.data[p];
            }
        }
        Ok(dense)
    }

    /// Maximum magnitude of stored entries, or zero for empty storage.
    pub fn max_abs(&self) -> f64 {
        self.data
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f64::max)
    }

    /// Check that every stored entry is finite.
    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|value| value.is_finite())
    }

    /// Bytes occupied by the CSR arrays.
    pub fn bytes(&self) -> usize {
        size_of_val(self.indptr.as_slice())
            + size_of_val(self.indices.as_slice())
            + size_of_val(self.data.as_slice())
    }

    /// Compute the Euclidean residual norm.
    pub fn residual_norm(&self, x: &[T], b: &[T]) -> Result<f64> {
        if b.len() != self.nrows {
            return Err(FemError::Invalid("CSR residual dimension mismatch".into()));
        }
        let mut residual = vec![T::zero(); b.len()];
        self.matvec(x, &mut residual)?;
        axpy(-T::one(), b, &mut residual);
        Ok(norm2(&residual))
    }
}

impl<T: Scalar> LinearOperator<T> for Csr<T> {
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn ncols(&self) -> usize {
        self.ncols
    }

    fn apply(&self, x: &[T], y: &mut [T]) -> Result<()> {
        self.matvec(x, y)
    }
}

/// Euclidean norm with fixed chunks and an ordered reduction.
pub fn norm2<T: Scalar>(x: &[T]) -> f64 {
    par::map_chunks(x.len(), VEC_CHUNK, |range| {
        x[range].iter().map(|value| value.abs_sq()).sum::<f64>()
    })
    .into_iter()
    .sum::<f64>()
    .sqrt()
}

/// Hermitian inner product over paired entries, reduced in fixed chunk order.
pub fn dot<T: Scalar>(x: &[T], y: &[T]) -> T {
    par::map_chunks(x.len().min(y.len()), VEC_CHUNK, |range| {
        x[range.clone()]
            .iter()
            .zip(&y[range])
            .fold(T::zero(), |sum, (&a, &b)| sum + a.conj() * b)
    })
    .into_iter()
    .fold(T::zero(), |sum, part| sum + part)
}

/// Add alpha times each paired entry of x to y in parallel.
pub fn axpy<T: Scalar>(alpha: T, x: &[T], y: &mut [T]) {
    let len = x.len().min(y.len());
    par::for_each_mut(&mut y[..len], VEC_CHUNK, |start, chunk| {
        for (dest, &source) in chunk.iter_mut().zip(&x[start..]) {
            *dest += alpha * source;
        }
    });
}
