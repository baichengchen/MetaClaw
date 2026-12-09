//! Original offline StreamingPOD: protected source directions, reorthogonalized
//! incremental QR/SVD, and full small-matrix updates after reaching capacity.
//! E/H snapshots must be supplied to separate owners at their actual staggered
//! clocks. This object is deliberately absent from online reduced evaluation.
use nalgebra::{DMatrix, linalg::SVD};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PodError {
    Shape,
    NonFinite,
    Budget,
    ProtectedRank,
    Nonconvergence,
    Cancelled,
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub maximum_workspace_bytes: usize,
    pub maximum_block_columns: usize,
    pub decomposition_iterations: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            maximum_workspace_bytes: 2 * 1024 * 1024 * 1024,
            maximum_block_columns: 8,
            decomposition_iterations: 100_000,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    pub snapshots: u64,
    pub rank: usize,
    pub cumulative_input_energy: f64,
    pub cumulative_discarded_energy: f64,
}
pub struct StreamingPod {
    dimension: usize,
    max_rank: usize,
    tolerance: f64,
    limits: Limits,
    locked: DMatrix<f64>,
    q: DMatrix<f64>,
    singular_values: Vec<f64>,
    record: Record,
}
fn finite(a: &DMatrix<f64>) -> Result<(), PodError> {
    if a.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(PodError::NonFinite)
    }
}
fn row_major(a: &DMatrix<f64>) -> Vec<f64> {
    (0..a.nrows())
        .flat_map(|r| (0..a.ncols()).map(move |c| a[(r, c)]))
        .collect()
}
fn qr(a: DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>) {
    if a.ncols() == 0 {
        return (DMatrix::zeros(a.nrows(), 0), DMatrix::zeros(0, 0));
    }
    a.qr().unpack()
}
type SvdFactors = (DMatrix<f64>, Vec<f64>, DMatrix<f64>);
fn svd(a: DMatrix<f64>, limits: Limits) -> Result<SvdFactors, PodError> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Ok((
            DMatrix::zeros(a.nrows(), 0),
            vec![],
            DMatrix::zeros(0, a.ncols()),
        ));
    }
    finite(&a)?;
    let result = SVD::try_new(a, true, true, f64::EPSILON, limits.decomposition_iterations)
        .ok_or(PodError::Nonconvergence)?;
    let u = result.u.ok_or(PodError::Nonconvergence)?;
    let v = result.v_t.ok_or(PodError::Nonconvergence)?;
    finite(&u)?;
    finite(&v)?;
    let values: Vec<_> = result.singular_values.iter().copied().collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err(PodError::NonFinite);
    }
    Ok((u, values, v))
}
fn check(cancel: &mut impl FnMut() -> bool) -> Result<(), PodError> {
    if cancel() {
        Err(PodError::Cancelled)
    } else {
        Ok(())
    }
}
fn budget(
    dimension: usize,
    rank: usize,
    columns: usize,
    seeds: usize,
    limits: Limits,
) -> Result<(), PodError> {
    let width = rank
        .checked_add(columns)
        .and_then(|n| n.checked_add(seeds))
        .ok_or(PodError::Budget)?;
    // Tall QR/SVD input/output, retained and staged bases, work and products.
    // Includes both live old state and transactional new state; input is borrowed.
    let bytes = dimension
        .checked_mul(width)
        .and_then(|n| n.checked_mul(16))
        .and_then(|n| {
            width
                .checked_mul(width)
                .and_then(|m| m.checked_mul(16))
                .and_then(|m| n.checked_add(m))
        })
        .and_then(|n| n.checked_mul(8))
        .ok_or(PodError::Budget)?;
    if bytes > limits.maximum_workspace_bytes {
        return Err(PodError::Budget);
    }
    Ok(())
}
impl StreamingPod {
    /// Row-major protected columns. Zero and dependent columns are removed by
    /// QR plus an SVD of R; diagonal-R filtering is never substituted.
    pub fn prepare(
        dimension: usize,
        max_rank: usize,
        locked: &[f64],
        locked_columns: usize,
        tolerance: f64,
        limits: Limits,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Self, PodError> {
        if dimension == 0
            || max_rank == 0
            || max_rank > dimension
            || max_rank > 4096
            || locked_columns > 4096
            || dimension.checked_mul(locked_columns) != Some(locked.len())
        {
            return Err(PodError::Shape);
        }
        if !tolerance.is_finite()
            || tolerance <= 0.
            || tolerance >= 1.
            || locked.iter().any(|x| !x.is_finite())
        {
            return Err(PodError::NonFinite);
        }
        if limits.maximum_workspace_bytes == 0
            || limits.maximum_block_columns == 0
            || limits.maximum_block_columns > 1024
            || limits.decomposition_iterations == 0
            || limits.decomposition_iterations > 100_000
        {
            return Err(PodError::Budget);
        }
        budget(
            dimension,
            max_rank,
            limits.maximum_block_columns,
            locked_columns,
            limits,
        )?;
        check(&mut cancel)?;
        let mut seeds = DMatrix::from_row_slice(dimension, locked_columns, locked);
        let norms: Vec<_> = (0..locked_columns)
            .map(|c| seeds.column(c).iter().fold(0f64, |a, b| a.hypot(*b)))
            .collect();
        if norms.iter().any(|x| !x.is_finite()) {
            return Err(PodError::NonFinite);
        }
        let nonzero: Vec<_> = (0..locked_columns).filter(|&c| norms[c] > 0.).collect();
        seeds = DMatrix::from_fn(dimension, nonzero.len(), |r, c| {
            seeds[(r, nonzero[c])] / norms[nonzero[c]]
        });
        finite(&seeds)?;
        let scale = seeds.norm().max(f64::MIN_POSITIVE);
        let (q, r) = qr(seeds);
        check(&mut cancel)?;
        let (u, values, _) = svd(r, limits)?;
        check(&mut cancel)?;
        let kept = values.iter().filter(|&&x| x > tolerance * scale).count();
        let locked = q * u.columns(0, kept);
        if kept >= max_rank {
            return Err(PodError::ProtectedRank);
        }
        finite(&locked)?;
        Ok(Self {
            dimension,
            max_rank,
            tolerance,
            limits,
            locked,
            q: DMatrix::zeros(dimension, 0),
            singular_values: vec![],
            record: Record {
                snapshots: 0,
                rank: kept,
                cumulative_input_energy: 0.,
                cumulative_discarded_energy: 0.,
            },
        })
    }
    pub fn record(&self) -> Record {
        self.record
    }
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }
    pub fn protected_rank(&self) -> usize {
        self.locked.ncols()
    }
    pub fn owned_bytes(&self) -> usize {
        (self.locked.len() + self.q.len() + self.singular_values.len()) * 8
    }
    /// A failed/cancelled block does not change committed bases, energies or
    /// counters. All QR/SVD work is bounded; callback may include caller deadline.
    pub fn add(
        &mut self,
        block: &[f64],
        columns: usize,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Record, PodError> {
        if columns == 0 || self.dimension.checked_mul(columns) != Some(block.len()) {
            return Err(PodError::Shape);
        }
        if columns > self.limits.maximum_block_columns {
            return Err(PodError::Budget);
        }
        if block.iter().any(|x| !x.is_finite()) {
            return Err(PodError::NonFinite);
        }
        budget(
            self.dimension,
            self.max_rank,
            columns,
            self.locked.ncols(),
            self.limits,
        )?;
        check(&mut cancel)?;
        let incoming = block.iter().map(|x| x * x).sum::<f64>();
        if !incoming.is_finite() {
            return Err(PodError::NonFinite);
        }
        let mut x = DMatrix::from_row_slice(self.dimension, columns, block);
        x = &x - &self.locked * (self.locked.transpose() * &x);
        let mut p = self.q.transpose() * &x;
        let mut residual = &x - &self.q * &p;
        let correction = self.q.transpose() * &residual;
        residual -= &self.q * &correction;
        p += correction;
        residual = &residual - &self.locked * (self.locked.transpose() * &residual);
        finite(&residual)?;
        check(&mut cancel)?;
        let (u, r) = qr(residual);
        check(&mut cancel)?;
        let (left, values, right) = svd(r, self.limits)?;
        check(&mut cancel)?;
        let threshold = self.tolerance * incoming.sqrt().max(f64::MIN_POSITIVE);
        let retained = values.iter().filter(|&&v| v > threshold).count();
        let u = u * left.columns(0, retained);
        let r = DMatrix::from_fn(retained, columns, |i, j| values[i] * right[(i, j)]);
        let old = self.q.ncols();
        let mut small = DMatrix::zeros(old + retained, old + columns);
        for i in 0..old {
            small[(i, i)] = self.singular_values[i];
            for j in 0..columns {
                small[(i, old + j)] = p[(i, j)];
            }
        }
        for i in 0..retained {
            for j in 0..columns {
                small[(old + i, old + j)] = r[(i, j)];
            }
        }
        let mut staged_q = self.q.clone();
        let mut staged_values = self.singular_values.clone();
        let mut discarded = 0.;
        if small.nrows() != 0 {
            let (left, values, _) = svd(small, self.limits)?;
            check(&mut cancel)?;
            let capacity = self.max_rank - self.locked.ncols();
            let keep = capacity.min(
                values
                    .iter()
                    .filter(|&&v| v > self.tolerance * values[0])
                    .count(),
            );
            discarded = values[keep..].iter().map(|v| v * v).sum();
            let joined = DMatrix::from_fn(self.dimension, old + retained, |i, j| {
                if j < old {
                    self.q[(i, j)]
                } else {
                    u[(i, j - old)]
                }
            });
            staged_q = joined * left.columns(0, keep);
            staged_values = values[..keep].to_vec();
        }
        finite(&staged_q)?;
        check(&mut cancel)?;
        let record = Record {
            snapshots: self
                .record
                .snapshots
                .checked_add(columns as u64)
                .ok_or(PodError::Budget)?,
            rank: self.locked.ncols() + staged_q.ncols(),
            cumulative_input_energy: self.record.cumulative_input_energy + incoming,
            cumulative_discarded_energy: self.record.cumulative_discarded_energy + discarded,
        };
        if !record.cumulative_input_energy.is_finite()
            || !record.cumulative_discarded_energy.is_finite()
        {
            return Err(PodError::NonFinite);
        }
        self.q = staged_q;
        self.singular_values = staged_values;
        self.record = record;
        Ok(record)
    }
    /// Final reduced QR, preserving every locked direction. Returned basis is
    /// row-major and for offline projection/reconstruction only.
    pub fn basis(
        &self,
        requested: Option<usize>,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Vec<f64>, PodError> {
        let count = requested.unwrap_or(self.record.rank).min(self.record.rank);
        if count < self.locked.ncols() {
            return Err(PodError::ProtectedRank);
        }
        check(&mut cancel)?;
        let joined = DMatrix::from_fn(self.dimension, count, |i, j| {
            if j < self.locked.ncols() {
                self.locked[(i, j)]
            } else {
                self.q[(i, j - self.locked.ncols())]
            }
        });
        let (q, _) = qr(joined);
        finite(&q)?;
        check(&mut cancel)?;
        Ok(row_major(&q))
    }
}
