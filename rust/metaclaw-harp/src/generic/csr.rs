//! Canonical CSR storage with SciPy-equivalent operation order.
//!
//! Every matrix handed to the native kernels in Python is canonical (sorted,
//! duplicate-free): `build_mesh` sorts explicitly and `operator_norm_bound`
//! deduplicates (and therefore sorts) the explicit complement in place before
//! `yee_native._csr` reads it. The helpers here reproduce the sparsetools
//! accumulation orders where Python results are compared bitwise:
//! `csr_matvec(s)` sums a row in stored order from zero, the axis-0 absolute
//! sum traverses rows in order, and `csc_matmat` for `S^T S` accumulates
//! `S[h,i]*S[h,j]` over ascending `h`.
use crate::local_coupling::scalar::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct Csr<V> {
    pub rows: usize,
    pub cols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<V>,
}

impl<V: Copy> Csr<V> {
    /// Canonical CSR from triplets; per-row stable column sort, duplicates
    /// summed in insertion order (the generic constructions never repeat one).
    pub fn from_triplets(rows: usize, cols: usize, triplets: &[(usize, usize, V)]) -> Self
    where
        V: core::ops::Add<Output = V>,
    {
        let mut counts = vec![0usize; rows + 1];
        for &(r, _, _) in triplets {
            counts[r + 1] += 1;
        }
        for r in 0..rows {
            counts[r + 1] += counts[r];
        }
        let mut cursor = counts.clone();
        let mut placed: Vec<Option<(usize, V)>> = vec![None; triplets.len()];
        for &(r, c, v) in triplets {
            placed[cursor[r]] = Some((c, v));
            cursor[r] += 1;
        }
        let mut indptr = Vec::with_capacity(rows + 1);
        let mut indices = Vec::with_capacity(triplets.len());
        let mut data = Vec::with_capacity(triplets.len());
        indptr.push(0);
        for r in 0..rows {
            let mut row: Vec<(usize, V)> = placed[counts[r]..counts[r + 1]]
                .iter()
                .map(|x| x.expect("placed triplet"))
                .collect();
            row.sort_by_key(|x| x.0);
            for (c, v) in row {
                if indices.len() > indptr[r] && *indices.last().expect("entry") == c {
                    let last = data.len() - 1;
                    data[last] = data[last] + v;
                } else {
                    indices.push(c);
                    data.push(v);
                }
            }
            indptr.push(indices.len());
        }
        Self {
            rows,
            cols,
            indptr,
            indices,
            data,
        }
    }

    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    pub fn row(&self, r: usize) -> (&[usize], &[V]) {
        let span = self.indptr[r]..self.indptr[r + 1];
        (&self.indices[span.clone()], &self.data[span])
    }

    pub fn map<W: Copy>(&self, f: impl Fn(V) -> W) -> Csr<W> {
        Csr {
            rows: self.rows,
            cols: self.cols,
            indptr: self.indptr.clone(),
            indices: self.indices.clone(),
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }

    /// Sorted transpose (sparsetools `csr_tocsc`, rows visited in order).
    pub fn transpose(&self) -> Self {
        let mut counts = vec![0usize; self.cols + 1];
        for &c in &self.indices {
            counts[c + 1] += 1;
        }
        for c in 0..self.cols {
            counts[c + 1] += counts[c];
        }
        let mut cursor = counts.clone();
        let mut indices = vec![0usize; self.nnz()];
        let mut data: Vec<Option<V>> = vec![None; self.nnz()];
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                let c = self.indices[k];
                indices[cursor[c]] = r;
                data[cursor[c]] = Some(self.data[k]);
                cursor[c] += 1;
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            indptr: counts,
            indices,
            data: data
                .into_iter()
                .map(|v| v.expect("transposed entry"))
                .collect(),
        }
    }

    /// `A[:, columns]` for sorted unique columns, renumbered `0..len`.
    pub fn select_columns(&self, columns: &[usize]) -> Self {
        let mut position = vec![usize::MAX; self.cols];
        for (k, &c) in columns.iter().enumerate() {
            position[c] = k;
        }
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                let p = position[self.indices[k]];
                if p != usize::MAX {
                    indices.push(p);
                    data.push(self.data[k]);
                }
            }
            indptr.push(indices.len());
        }
        Self {
            rows: self.rows,
            cols: columns.len(),
            indptr,
            indices,
            data,
        }
    }

    /// `A[rows, :]`, stored row order retained.
    pub fn select_rows(&self, rows: &[usize]) -> Self {
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for &r in rows {
            indices.extend_from_slice(&self.indices[self.indptr[r]..self.indptr[r + 1]]);
            data.extend_from_slice(&self.data[self.indptr[r]..self.indptr[r + 1]]);
            indptr.push(indices.len());
        }
        Self {
            rows: rows.len(),
            cols: self.cols,
            indptr,
            indices,
            data,
        }
    }

    /// `(A @ diags(selector)).eliminate_zeros()` with a 0/1 selector: the
    /// retained values are multiplied by exactly one, removed ones vanish.
    pub fn without_columns(&self, removed: &[bool]) -> Self {
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                if !removed[self.indices[k]] {
                    indices.push(self.indices[k]);
                    data.push(self.data[k]);
                }
            }
            indptr.push(indices.len());
        }
        Self {
            rows: self.rows,
            cols: self.cols,
            indptr,
            indices,
            data,
        }
    }

    /// Nonempty row positions (`np.flatnonzero(np.diff(indptr))`).
    pub fn touched_rows(&self) -> Vec<usize> {
        (0..self.rows)
            .filter(|&r| self.indptr[r + 1] > self.indptr[r])
            .collect()
    }
}

impl<V: Real> Csr<V> {
    /// Exact or correctly rounded precision cast (NumPy `astype`).
    pub fn cast<W: Real>(&self) -> Csr<W> {
        self.map(|v| W::from_f64(v.to_f64()))
    }

    /// `.eliminate_zeros()` on exact zero values.
    pub fn eliminate_zeros(&self) -> Self {
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                if self.data[k] != V::ZERO {
                    indices.push(self.indices[k]);
                    data.push(self.data[k]);
                }
            }
            indptr.push(indices.len());
        }
        Self {
            rows: self.rows,
            cols: self.cols,
            indptr,
            indices,
            data,
        }
    }

    /// `y[:, lanes] = A @ x[:, lanes]` (row-major lanes), csr_matvecs order.
    pub fn matvec_lanes(&self, x: &[V], lanes: usize) -> Vec<V> {
        let mut y = vec![V::ZERO; self.rows * lanes];
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                let a = self.data[k];
                let j = self.indices[k];
                for l in 0..lanes {
                    y[r * lanes + l] += a * x[j * lanes + l];
                }
            }
        }
        y
    }

    /// Dense `S^T S` (cols x cols, row-major) with csc_matmat accumulation.
    pub fn gram(&self) -> Vec<V> {
        let n = self.cols;
        let t = self.transpose();
        let mut out = vec![V::ZERO; n * n];
        for i in 0..n {
            for k in t.indptr[i]..t.indptr[i + 1] {
                let h = t.indices[k];
                let v = t.data[k];
                for q in self.indptr[h]..self.indptr[h + 1] {
                    out[i * n + self.indices[q]] += v * self.data[q];
                }
            }
        }
        out
    }

    /// Certified induced-norm bound `sqrt(max col abs sum * max row abs sum)`
    /// (`mesh.operator_norm_bound`). SciPy sums in the matrix precision
    /// (`get_sum_dtype`), so an FP32 operator's bound is an FP32 value; the
    /// axis-0 sum visits rows in order, the axis-1 sum a row in stored order.
    pub fn norm_bound(&self) -> f64 {
        if self.nnz() == 0 {
            return 0.;
        }
        let mut columns = vec![V::ZERO; self.cols];
        let mut row_max = V::ZERO;
        let mut first = true;
        for r in 0..self.rows {
            let mut sum = V::ZERO;
            for k in self.indptr[r]..self.indptr[r + 1] {
                let a = self.data[k].abs();
                columns[self.indices[k]] += a;
                sum += a;
            }
            if first || sum > row_max || !sum.is_finite() {
                row_max = sum;
            }
            first = false;
        }
        let mut column_max = columns[0];
        for &v in &columns {
            if v > column_max || !v.is_finite() {
                column_max = v;
            }
        }
        (column_max * row_max).sqrt().to_f64()
    }

    /// Byte count of SciPy's arrays (int32 indices below 2^31 entries).
    pub fn scipy_bytes(&self) -> usize {
        let wide = self.nnz().max(self.rows).max(self.cols) >= (1usize << 31);
        let index = if wide { 8 } else { 4 };
        V::BYTES * self.nnz() + index * (self.nnz() + self.rows + 1)
    }
}
