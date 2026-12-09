//! Original geometric band admission and equilibrated exact near-band inverse.
//! The LU implementation uses one compact column-major band buffer and partial
//! pivoting. ILU/SuperLU policies are not aliases for this explicit band policy.
use super::{C, Error, Result, Vec3};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

pub const POLICY: &str = "equilibrated_banded_near_lu_v5";
pub const DIRECT_POLICY: &str = "equilibrated_full_band_from_blocks_v6";

pub struct PlanInput<'a> {
    pub group_sizes: &'a [usize],
    pub bounds: &'a [(Vec3, Vec3)],
    pub n: usize,
    pub budget: usize,
    pub operator_upper: usize,
    pub persistent: usize,
    pub restart: usize,
    pub thickness: f64,
    pub operation_workspace: usize,
    pub direct_blocks: bool,
}

#[derive(Debug, Serialize)]
pub struct Attempt {
    pub radius_factor: f64,
    pub nnz: usize,
    pub lower_bandwidth: usize,
    pub upper_bandwidth: usize,
    pub factor_storage_upper_bytes: usize,
    pub planned_peak_bytes: usize,
}
#[derive(Debug, Serialize)]
pub struct BandPlan {
    pub mask: Vec<bool>,
    pub policy: &'static str,
    pub radius_factor: f64,
    pub nnz: usize,
    pub geometry_seed_nnz: usize,
    pub lower_bandwidth: usize,
    pub upper_bandwidth: usize,
    pub factor_storage_upper_bytes: usize,
    pub preparation_reserve_bytes: usize,
    pub retained_factor_workspace_reserve_bytes: usize,
    pub planned_peak_bytes: usize,
    pub operator_storage_upper_bytes: usize,
    pub minimum_separation_m: f64,
    pub same_basis_coupling_groups_retained: bool,
    pub selection_order: &'static str,
    pub attempts: Vec<Attempt>,
}
fn size(value: u128) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::domain("Band memory dimensions overflow"))
}
fn expected_entries(n: usize, lower: usize, upper: usize) -> Result<usize> {
    let (n, l, u) = (n as u128, lower as u128, upper as u128);
    size(n * (l + u + 1) - l * (l + 1) / 2 - u * (u + 1) / 2)
}
pub fn plan(input: &PlanInput<'_>) -> Result<BandPlan> {
    let count = input.group_sizes.len();
    let total = input
        .group_sizes
        .iter()
        .try_fold(0usize, |a, b| a.checked_add(*b));
    if count == 0
        || count != input.bounds.len()
        || input.n == 0
        || total != Some(input.n)
        || input.group_sizes.contains(&0)
        || input.restart == 0
        || !input.thickness.is_finite()
        || input.thickness < 0.
        || input.bounds.iter().any(|(lo, hi)| {
            (0..3).any(|d| !lo[d].is_finite() || !hi[d].is_finite() || lo[d] > hi[d])
        })
    {
        return Err(Error::domain("Invalid geometric band plan"));
    }
    let mut starts = Vec::with_capacity(count);
    let mut position = 0;
    for length in input.group_sizes {
        starts.push(position);
        position += length;
    }
    let diameter: Vec<f64> = input
        .bounds
        .iter()
        .map(|(lo, hi)| (0..3).map(|d| (hi[d] - lo[d]).powi(2)).sum::<f64>().sqrt())
        .collect();
    if diameter.iter().any(|v| !v.is_finite()) {
        return Err(Error::domain("Nonfinite geometric band diameter"));
    }
    let cells = count
        .checked_mul(count)
        .ok_or_else(|| Error::domain("Band group dimensions overflow"))?;
    if cells > input.budget {
        return Err(Error::domain("Band planning mask exceeds budget"));
    }
    let mut attempts = Vec::new();
    for radius in [1., 0.5, 0.25, 0.] {
        let mut mask = vec![false; cells];
        let (mut nnz, mut lower, mut upper) = (0usize, 0usize, 0usize);
        for i in 0..count {
            for j in 0..count {
                let (lo, hi) = input.bounds[i];
                let (lo2, hi2) = input.bounds[j];
                let distance = (0..3)
                    .map(|d| 0_f64.max((lo[d] - hi2[d]).max(lo2[d] - hi[d])).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let scale = diameter[i].max(diameter[j]);
                if distance <= scale && distance <= (radius * scale).max(input.thickness) {
                    mask[i * count + j] = true;
                    nnz = nnz
                        .checked_add(
                            input.group_sizes[i]
                                .checked_mul(input.group_sizes[j])
                                .ok_or_else(|| Error::domain("Band count overflow"))?,
                        )
                        .ok_or_else(|| Error::domain("Band count overflow"))?;
                    lower =
                        lower.max((starts[i] + input.group_sizes[i] - 1).saturating_sub(starts[j]));
                    upper =
                        upper.max((starts[j] + input.group_sizes[j] - 1).saturating_sub(starts[i]));
                }
            }
        }
        let n = input.n as u128;
        let factor = size(16 * n * (2 * lower as u128 + upper as u128 + 1) + 16 * n)?;
        let preparation = size(
            (if input.direct_blocks {
                0
            } else {
                64 * nnz as u128
            }) + factor as u128
                + 64 * 1024 * 1024
                + 16 * n * (input.restart as u128 + 8)
                + input.persistent as u128,
        )?;
        let retained =
            size(factor as u128 + input.operation_workspace as u128 + input.persistent as u128)?;
        let peak = size(input.operator_upper as u128 + preparation.max(retained) as u128)?;
        attempts.push(Attempt {
            radius_factor: radius,
            nnz,
            lower_bandwidth: lower,
            upper_bandwidth: upper,
            factor_storage_upper_bytes: factor,
            planned_peak_bytes: peak,
        });
        if peak <= input.budget {
            return Ok(BandPlan {
                mask,
                policy: if input.direct_blocks {
                    DIRECT_POLICY
                } else {
                    POLICY
                },
                radius_factor: radius,
                nnz: if input.direct_blocks {
                    expected_entries(input.n, lower, upper)?
                } else {
                    nnz
                },
                geometry_seed_nnz: nnz,
                lower_bandwidth: lower,
                upper_bandwidth: upper,
                factor_storage_upper_bytes: factor,
                preparation_reserve_bytes: preparation,
                retained_factor_workspace_reserve_bytes: retained,
                planned_peak_bytes: peak,
                operator_storage_upper_bytes: input.operator_upper,
                minimum_separation_m: input.thickness,
                same_basis_coupling_groups_retained: true,
                selection_order: "radius_1_0.5_0.25_0_exact_banded_lu",
                attempts,
            });
        }
    }
    Err(Error::domain(
        "No exact near-band LU fits before operator assembly",
    ))
}

#[derive(Clone, Copy)]
pub struct BlockView<'a> {
    pub rows: &'a [usize],
    pub columns: &'a [usize],
    pub left: &'a [C],
    pub right: Option<&'a [C]>,
    pub rank: usize,
}
impl BlockView<'_> {
    fn validate(&self, n: usize) -> Result<()> {
        let k = if self.right.is_some() {
            self.rank
        } else {
            self.columns.len()
        };
        if self.rows.is_empty()
            || self.columns.is_empty()
            || self.rows.iter().chain(self.columns).any(|i| *i >= n)
            || self.rows.len().checked_mul(k) != Some(self.left.len())
            || self
                .right
                .is_some_and(|r| self.rank.checked_mul(self.columns.len()) != Some(r.len()))
            || self.left.iter().any(|v| !v.finite())
            || self.right.is_some_and(|r| r.iter().any(|v| !v.finite()))
        {
            return Err(Error::domain(
                "Invalid block-band dimensions, indices or coefficients",
            ));
        }
        Ok(())
    }
    fn entry(&self, row: usize, column: usize) -> C {
        match self.right {
            None => self.left[row * self.columns.len() + column],
            Some(right) => (0..self.rank).fold(C::ZERO, |v, k| {
                v + self.left[row * self.rank + k] * right[k * self.columns.len() + column]
            }),
        }
    }
}

fn cancelled(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err(Error {
            code: "cancelled",
            message: "Banded preconditioner cancelled".into(),
        })
    } else {
        Ok(())
    }
}
fn permutation(order: &[usize], lower: usize, upper: usize) -> Result<Vec<usize>> {
    let n = order.len();
    if n == 0 || lower >= n || upper >= n {
        return Err(Error::domain("Invalid block-band layout"));
    }
    let mut inverse = vec![usize::MAX; n];
    for (i, v) in order.iter().copied().enumerate() {
        if v >= n || inverse[v] != usize::MAX {
            return Err(Error::domain("Invalid band permutation"));
        }
        inverse[v] = i;
    }
    Ok(inverse)
}

fn partition(blocks: &[BlockView<'_>], n: usize) -> Result<()> {
    let mut rows: HashMap<&[usize], usize> = HashMap::new();
    let mut columns: HashMap<&[usize], usize> = HashMap::new();
    let mut cells = HashSet::new();
    for block in blocks {
        block.validate(n)?;
        let r = rows.len();
        let i = *rows.entry(block.rows).or_insert(r);
        let c = columns.len();
        let j = *columns.entry(block.columns).or_insert(c);
        if !cells.insert((i, j)) {
            return Err(Error::domain("Duplicate block-band partition cell"));
        }
    }
    for groups in [&rows, &columns] {
        let mut seen = vec![false; n];
        for group in groups.keys() {
            for index in *group {
                if seen[*index] {
                    return Err(Error::domain("Block-band groups overlap"));
                }
                seen[*index] = true;
            }
        }
        if seen.contains(&false) {
            return Err(Error::domain(
                "Block-band groups do not partition canonical indices",
            ));
        }
    }
    if rows.len().checked_mul(columns.len()) != Some(cells.len()) {
        return Err(Error::domain("Incomplete block-band partition"));
    }
    Ok(())
}

/// Apply the original band approximation in canonical vector order.
pub fn band_action_from_blocks(
    blocks: &[BlockView<'_>],
    order: &[usize],
    lower: usize,
    upper: usize,
    vector: &[C],
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<C>> {
    let inverse = permutation(order, lower, upper)?;
    if vector.len() != order.len() || vector.iter().any(|v| !v.finite()) {
        return Err(Error::domain("Band action vector shape/values invalid"));
    }
    let mut result = vec![C::ZERO; order.len()];
    for block in blocks {
        cancelled(cancel)?;
        block.validate(order.len())?;
        for (i, row) in block.rows.iter().copied().enumerate() {
            for (j, column) in block.columns.iter().copied().enumerate() {
                if inside(inverse[row], inverse[column], lower, upper) {
                    result[row] = result[row] + block.entry(i, j) * vector[column];
                }
            }
        }
    }
    if result.iter().any(|v| !v.finite()) {
        return Err(Error::numerical("Nonfinite band action"));
    }
    Ok(result)
}
fn inside(row: usize, column: usize, lower: usize, upper: usize) -> bool {
    row.saturating_sub(column) <= lower && column.saturating_sub(row) <= upper
}

#[derive(Debug, Serialize)]
pub struct Diagnostics {
    pub kind: &'static str,
    pub lower_bandwidth: usize,
    pub upper_bandwidth: usize,
    pub band_buffer_bytes: usize,
    pub pivot_bytes: usize,
    pub permutation_bytes: usize,
    pub scaling_bytes: usize,
    pub in_place_factorization: bool,
    pub full_matrix_allocated: bool,
    pub implementation: &'static str,
    pub populated_entries: usize,
}
pub struct BandedNearFactor {
    n: usize,
    lower: usize,
    upper: usize,
    stride: usize,
    band: Vec<C>,
    pivots: Vec<usize>,
    order: Vec<usize>,
    /// R and C in canonical order. `solve` only applies the factored inverse;
    /// `solve_equilibrated` performs C B^-1 R when B=R A C.
    pub row_scale: Vec<f64>,
    pub column_scale: Vec<f64>,
    pub diagnostics: Diagnostics,
}
impl BandedNearFactor {
    pub fn required_bytes(n: usize, lower: usize, upper: usize) -> Result<usize> {
        size(16 * n as u128 * (2 * lower as u128 + upper as u128 + 1) + 80 * n as u128)
    }
    fn empty(order: &[usize], lower: usize, upper: usize, max_bytes: usize) -> Result<Self> {
        let n = order.len();
        if n == 0 || lower >= n || upper >= n || Self::required_bytes(n, lower, upper)? > max_bytes
        {
            return Err(Error::domain(
                "Band allocation exceeds declared budget or dimensions",
            ));
        }
        let stride = 2 * lower + upper + 1;
        let count = stride
            .checked_mul(n)
            .ok_or_else(|| Error::domain("Band dimensions overflow"))?;
        let mut band = Vec::new();
        band.try_reserve_exact(count)
            .map_err(|e| Error::domain(format!("Band allocation: {e}")))?;
        band.resize(count, C::ZERO);
        Ok(Self {
            n,
            lower,
            upper,
            stride,
            band,
            pivots: vec![0; n],
            order: order.to_vec(),
            row_scale: vec![1.; n],
            column_scale: vec![1.; n],
            diagnostics: Diagnostics {
                kind: "exact_geometric_near_banded_lu",
                lower_bandwidth: lower,
                upper_bandwidth: upper,
                band_buffer_bytes: 16 * count,
                pivot_bytes: std::mem::size_of_val(order),
                permutation_bytes: std::mem::size_of_val(order),
                scaling_bytes: 16 * n,
                in_place_factorization: true,
                full_matrix_allocated: false,
                implementation: "rust_compact_band_partial_pivot_lu",
                populated_entries: 0,
            },
        })
    }
    fn index(&self, row: usize, column: usize) -> usize {
        column * self.stride + self.lower + self.upper + row - column
    }
    fn get(&self, row: usize, column: usize) -> C {
        self.band[self.index(row, column)]
    }
    fn set(&mut self, row: usize, column: usize, value: C) {
        let index = self.index(row, column);
        self.band[index] = value;
    }

    /// Sparse canonical entries of an already-equilibrated near approximation.
    /// Entries must be ordered by (column,row), as canonical sorted CSC. This
    /// rejects duplicates without a matrix-sized auxiliary index set.
    pub fn from_entries(
        n: usize,
        entries: &[(usize, usize, C)],
        order: &[usize],
        lower: usize,
        upper: usize,
        max_bytes: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self> {
        cancelled(cancel)?;
        if n != order.len() {
            return Err(Error::domain("Near-band matrix/permutation shape mismatch"));
        }
        let mut result = Self::empty(order, lower, upper, max_bytes)?;
        let inverse = permutation(order, lower, upper)?;
        let mut previous = None;
        for &(row, column, value) in entries {
            cancelled(cancel)?;
            if row >= n
                || column >= n
                || !value.finite()
                || previous.is_some_and(|p| p >= (column, row))
            {
                return Err(Error::domain(
                    "Invalid/duplicate or unsorted near-band coefficient",
                ));
            }
            previous = Some((column, row));
            let (i, j) = (inverse[row], inverse[column]);
            if !inside(i, j, lower, upper) {
                return Err(Error::domain("Near matrix exceeds its preflight band"));
            }
            result.set(i, j, value);
        }
        result.diagnostics.populated_entries = entries.len();
        result.factor(cancel)?;
        Ok(result)
    }
    pub fn from_blocks(
        blocks: &[BlockView<'_>],
        order: &[usize],
        lower: usize,
        upper: usize,
        max_bytes: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self> {
        cancelled(cancel)?;
        // Include conservative HashMap/partition metadata while the band lives.
        let partition_peak = size(
            Self::required_bytes(order.len(), lower, upper)? as u128
                + 128 * (blocks.len() as u128 + order.len() as u128),
        )?;
        if partition_peak > max_bytes {
            return Err(Error::domain(
                "Band partition metadata exceeds declared budget",
            ));
        }
        let mut result = Self::empty(order, lower, upper, max_bytes)?;
        let inverse = permutation(order, lower, upper)?;
        partition(blocks, order.len())?;
        let mut populated = 0;
        for block in blocks {
            cancelled(cancel)?;
            for (i, row) in block.rows.iter().copied().enumerate() {
                cancelled(cancel)?;
                for (j, column) in block.columns.iter().copied().enumerate() {
                    let (r, c) = (inverse[row], inverse[column]);
                    if inside(r, c, lower, upper) {
                        let value = block.entry(i, j);
                        if !value.finite() {
                            return Err(Error::numerical(
                                "Nonfinite reconstructed block-band coefficient",
                            ));
                        }
                        result.set(r, c, value);
                        populated += 1;
                    }
                }
            }
        }
        if populated != expected_entries(order.len(), lower, upper)? {
            return Err(Error::domain("Incomplete block-band coverage"));
        }
        // One-column passes, exactly as the original direct-band builder.
        let mut row_max = vec![0_f64; order.len()];
        for j in 0..result.n {
            cancelled(cancel)?;
            for (i, maximum) in row_max
                .iter_mut()
                .enumerate()
                .take((j + lower + 1).min(result.n))
                .skip(j.saturating_sub(upper))
            {
                *maximum = maximum.max(result.get(i, j).abs());
            }
        }
        if row_max
            .iter()
            .any(|v| *v <= 0. || !v.is_finite() || !(1. / v).is_finite())
        {
            return Err(Error::numerical("Unresolved zero/nonfinite block-band row"));
        }
        for (i, value) in row_max.iter().enumerate() {
            result.row_scale[order[i]] = 1. / value;
        }
        for j in 0..result.n {
            cancelled(cancel)?;
            let start = j.saturating_sub(upper);
            let stop = (j + lower + 1).min(result.n);
            let mut maximum = 0_f64;
            for (i, canonical) in order.iter().copied().enumerate().take(stop).skip(start) {
                let value = result.get(i, j) * result.row_scale[canonical];
                result.set(i, j, value);
                maximum = maximum.max(value.abs());
            }
            if !maximum.is_finite() || maximum <= 0. || !(1. / maximum).is_finite() {
                return Err(Error::numerical(
                    "Unresolved zero/nonfinite block-band column",
                ));
            }
            result.column_scale[order[j]] = 1. / maximum;
            for i in start..stop {
                result.set(i, j, result.get(i, j) / maximum);
            }
        }
        result.diagnostics.kind = "full_band_from_accurate_stored_blocks";
        result.diagnostics.populated_entries = populated;
        result.factor(cancel)?;
        Ok(result)
    }
    fn factor(&mut self, cancel: &dyn Fn() -> bool) -> Result<()> {
        // Unblocked GBTRF: previous L columns are not swapped. Store each pivot
        // and apply it during the forward solve, keeping fill inside kl+ku.
        let mut last_column = 0usize;
        for k in 0..self.n {
            cancelled(cancel)?;
            let stop = (k + self.lower + 1).min(self.n);
            let mut pivot = k;
            let mut maximum = -1_f64;
            for i in k..stop {
                let value = self.get(i, k);
                let magnitude = value.0.abs() + value.1.abs();
                if !value.finite() {
                    return Err(Error::numerical("Nonfinite compact band factor"));
                }
                if magnitude > maximum {
                    maximum = magnitude;
                    pivot = i;
                }
            }
            if maximum <= 0. {
                return Err(Error::numerical(format!(
                    "Singular compact band factor at column {k}"
                )));
            }
            self.pivots[k] = pivot;
            last_column = last_column.max((k + self.upper + pivot - k).min(self.n - 1));
            if pivot != k {
                for j in k..=last_column {
                    let a = self.get(k, j);
                    let b = self.get(pivot, j);
                    self.set(k, j, b);
                    self.set(pivot, j, a);
                }
            }
            let diagonal = self.get(k, k);
            for i in k + 1..stop {
                self.set(i, k, self.get(i, k) / diagonal);
            }
            for j in k + 1..=last_column {
                let value = self.get(k, j);
                for i in k + 1..stop {
                    self.set(i, j, self.get(i, j) - self.get(i, k) * value);
                }
            }
        }
        if self.band.iter().any(|v| !v.finite()) {
            return Err(Error::numerical("Nonfinite compact band LU"));
        }
        cancelled(cancel)
    }
    pub fn solve(&self, vector: &[C], cancel: &dyn Fn() -> bool) -> Result<Vec<C>> {
        cancelled(cancel)?;
        if vector.len() != self.n || vector.iter().any(|v| !v.finite()) {
            return Err(Error::domain("Invalid band preconditioner RHS"));
        }
        let mut rhs: Vec<C> = self.order.iter().map(|i| vector[*i]).collect();
        for k in 0..self.n {
            cancelled(cancel)?;
            rhs.swap(k, self.pivots[k]);
            let value = rhs[k];
            for (i, rhs) in rhs
                .iter_mut()
                .enumerate()
                .take((k + self.lower + 1).min(self.n))
                .skip(k + 1)
            {
                *rhs = *rhs - self.get(i, k) * value;
            }
        }
        for k in (0..self.n).rev() {
            cancelled(cancel)?;
            let mut value = rhs[k];
            for (j, rhs) in rhs
                .iter()
                .copied()
                .enumerate()
                .take((k + self.upper + self.lower + 1).min(self.n))
                .skip(k + 1)
            {
                value = value - self.get(k, j) * rhs;
            }
            rhs[k] = value / self.get(k, k);
        }
        if rhs.iter().any(|v| !v.finite()) {
            return Err(Error::numerical("Nonfinite near-band inverse"));
        }
        let mut result = vec![C::ZERO; self.n];
        for (i, original) in self.order.iter().copied().enumerate() {
            result[original] = rhs[i];
        }
        cancelled(cancel)?;
        Ok(result)
    }
    pub fn solve_equilibrated(&self, vector: &[C], cancel: &dyn Fn() -> bool) -> Result<Vec<C>> {
        if vector.len() != self.n {
            return Err(Error::domain("Invalid equilibrated band RHS"));
        }
        let rhs: Vec<C> = vector
            .iter()
            .zip(&self.row_scale)
            .map(|(v, s)| *v * *s)
            .collect();
        let mut result = self.solve(&rhs, cancel)?;
        for (v, scale) in result.iter_mut().zip(&self.column_scale) {
            *v = *v * *scale;
        }
        if result.iter().any(|v| !v.finite()) {
            return Err(Error::numerical("Nonfinite equilibrated band inverse"));
        }
        Ok(result)
    }
}
