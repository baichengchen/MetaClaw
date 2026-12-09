//! Original geometric sparse ILU policies. The sparse model, equilibration,
//! shifts, admission and probes belong to Rust; the exact pinned SuperLU 6.0.1
//! factorization is a separately licensed static native dependency.
use super::{C, Error, Result, Vec3, preconditioner::BlockView};
use serde::Serialize;

#[cfg(all(feature = "flexible-superlu", not(target_arch = "wasm32")))]
#[path = "ilu/native.rs"]
mod native;

pub const BASE: &str = "geometric_budget_thin_layer_v2";
pub const EQUILIBRATED: &str = "equilibrated_geometric_budget_thin_layer_v3";
pub const SHIFTED: [(&str, f64); 3] = [
    ("equilibrated_geometric_shift_1e_minus4_v4", 1e-4),
    ("equilibrated_geometric_shift_1e_minus3_v4", 1e-3),
    ("equilibrated_geometric_shift_1e_minus2_v4", 1e-2),
];
pub fn available() -> bool {
    cfg!(all(
        feature = "flexible-superlu",
        not(target_arch = "wasm32")
    ))
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Policy {
    pub name: &'static str,
    pub equilibrated: bool,
    pub shift: f64,
    pub pivot_threshold: f64,
}
impl Policy {
    pub fn parse(name: &str) -> Result<Self> {
        if name == BASE {
            return Ok(Self {
                name: BASE,
                equilibrated: false,
                shift: 0.,
                pivot_threshold: 0.1,
            });
        }
        if name == EQUILIBRATED {
            return Ok(Self {
                name: EQUILIBRATED,
                equilibrated: true,
                shift: 0.,
                pivot_threshold: 1.,
            });
        }
        for (key, shift) in SHIFTED {
            if name == key {
                return Ok(Self {
                    name: key,
                    equilibrated: true,
                    shift,
                    pivot_threshold: 1.,
                });
            }
        }
        Err(Error::domain(
            "Unsupported original sparse ILU policy; no band/dense substitution",
        ))
    }
}
fn checked(value: u128) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::domain("Sparse ILU memory dimensions overflow"))
}
fn cancelled(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err(Error {
            code: "cancelled",
            message: "Sparse ILU cancelled".into(),
        })
    } else {
        Ok(())
    }
}
pub fn native_allocation_estimate(
    nnz: usize,
    fill: usize,
    n: usize,
    used_nnz: usize,
) -> Result<usize> {
    if ![1, 2, 4, 8].contains(&fill) {
        return Err(Error::domain(
            "ILU fill must be one of original admitted 8,4,2,1",
        ));
    }
    checked(
        64 * (nnz as u128 * fill as u128).max(used_nnz as u128)
            + 256 * n as u128
            + 64 * 1024 * 1024,
    )
}
pub struct PlanInput<'a> {
    pub group_sizes: &'a [usize],
    pub bounds: &'a [(Vec3, Vec3)],
    pub n: usize,
    pub budget: usize,
    pub operator_upper: usize,
    pub persistent: usize,
    pub restart: usize,
    pub minimum_separation_m: f64,
    pub operation_workspace: usize,
}
#[derive(Debug, Serialize)]
pub struct Attempt {
    pub radius_factor: f64,
    pub fill_factor: usize,
    pub nnz: usize,
    pub planned_peak_bytes: usize,
}
#[derive(Debug, Serialize)]
pub struct Plan {
    pub mask: Vec<bool>,
    pub policy: &'static str,
    pub radius_factor: f64,
    pub fill_factor: usize,
    pub nnz: usize,
    pub preparation_reserve_bytes: usize,
    pub planned_peak_bytes: usize,
    pub operator_storage_upper_bytes: usize,
    pub retained_factor_workspace_reserve_bytes: usize,
    pub minimum_separation_m: f64,
    pub same_basis_coupling_groups_retained: bool,
    pub attempts: Vec<Attempt>,
}
pub fn plan(input: &PlanInput<'_>) -> Result<Plan> {
    let count = input.group_sizes.len();
    if count == 0
        || input.n == 0
        || input.bounds.len() != count
        || input.group_sizes.contains(&0)
        || input
            .group_sizes
            .iter()
            .try_fold(0usize, |a, b| a.checked_add(*b))
            != Some(input.n)
        || input.restart == 0
        || !input.minimum_separation_m.is_finite()
        || input.minimum_separation_m < 0.
        || input
            .bounds
            .iter()
            .any(|(a, b)| (0..3).any(|d| !a[d].is_finite() || !b[d].is_finite() || a[d] > b[d]))
    {
        return Err(Error::domain(
            "Invalid sparse ILU geometric admission input",
        ));
    }
    let count2 = count
        .checked_mul(count)
        .ok_or_else(|| Error::domain("ILU group count overflow"))?;
    if count2 > input.budget {
        return Err(Error::domain("ILU planning mask exceeds budget"));
    }
    let diameter: Vec<f64> = input
        .bounds
        .iter()
        .map(|(a, b)| (0..3).map(|d| (b[d] - a[d]).powi(2)).sum::<f64>().sqrt())
        .collect();
    if diameter.iter().any(|v| !v.is_finite()) {
        return Err(Error::domain("ILU support diameter nonfinite"));
    }
    let mut attempts = vec![];
    for radius in [1., 0.5, 0.25, 0.] {
        let mut mask = vec![false; count2];
        let mut nnz = 0u128;
        for i in 0..count {
            for j in 0..count {
                let (a, b) = input.bounds[i];
                let (c, d) = input.bounds[j];
                let distance = (0..3)
                    .map(|k| 0_f64.max((a[k] - d[k]).max(c[k] - b[k])).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let scale = diameter[i].max(diameter[j]);
                if distance <= scale && distance <= (radius * scale).max(input.minimum_separation_m)
                {
                    mask[i * count + j] = true;
                    nnz += input.group_sizes[i] as u128 * input.group_sizes[j] as u128;
                }
            }
        }
        let nnz = checked(nnz)?;
        for fill in [8, 4, 2, 1] {
            let native = native_allocation_estimate(nnz, fill, input.n, 0)?;
            let reserve = checked(
                64 * nnz as u128
                    + native as u128
                    + 16 * input.n as u128 * (input.restart as u128 + 8)
                    + input.persistent as u128,
            )?;
            let retained = checked(
                native as u128 + input.operation_workspace as u128 + input.persistent as u128,
            )?;
            let peak = checked(input.operator_upper as u128 + reserve.max(retained) as u128)?;
            attempts.push(Attempt {
                radius_factor: radius,
                fill_factor: fill,
                nnz,
                planned_peak_bytes: peak,
            });
            if peak <= input.budget {
                return Ok(Plan {
                    mask,
                    policy: BASE,
                    radius_factor: radius,
                    fill_factor: fill,
                    nnz,
                    preparation_reserve_bytes: reserve,
                    planned_peak_bytes: peak,
                    operator_storage_upper_bytes: input.operator_upper,
                    retained_factor_workspace_reserve_bytes: retained,
                    minimum_separation_m: input.minimum_separation_m,
                    same_basis_coupling_groups_retained: true,
                    attempts,
                });
            }
        }
    }
    Err(Error::domain(
        "No bounded near-interaction ILU fits before assembly",
    ))
}

#[derive(Clone, Debug)]
pub struct CscMatrix {
    pub n: usize,
    pub column_offsets: Vec<usize>,
    pub rows: Vec<usize>,
    pub values: Vec<C>,
}
impl CscMatrix {
    pub fn validate(&self) -> Result<()> {
        if self.n == 0
            || self.n > i32::MAX as usize
            || self.values.len() > i32::MAX as usize
            || self.column_offsets.len() != self.n + 1
            || self.rows.len() != self.values.len()
            || self.column_offsets[0] != 0
            || self.column_offsets[self.n] != self.rows.len()
            || self.values.iter().any(|v| !v.finite())
        {
            return Err(Error::domain("Invalid sparse CSC dimensions or values"));
        }
        for j in 0..self.n {
            let start = self.column_offsets[j];
            let stop = self.column_offsets[j + 1];
            if start > stop || stop > self.rows.len() {
                return Err(Error::domain("Invalid sparse CSC offset ordering"));
            }
            let mut last = None;
            for row in &self.rows[start..stop] {
                if *row >= self.n || last.is_some_and(|p| p >= *row) {
                    return Err(Error::domain(
                        "CSC indices must be unique, sorted and in range",
                    ));
                }
                last = Some(*row);
            }
        }
        Ok(())
    }
    pub fn from_blocks(
        n: usize,
        blocks: &[BlockView<'_>],
        selected: &[bool],
        maximum_bytes: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self> {
        cancelled(cancel)?;
        if n == 0 || n > i32::MAX as usize || blocks.len() != selected.len() {
            return Err(Error::domain("Near CSC block shape mismatch"));
        }
        let mut nnz = 0u128;
        for (b, choose) in blocks.iter().zip(selected) {
            if *choose {
                if b.right.is_some()
                    || b.rows.is_empty()
                    || b.columns.is_empty()
                    || b.rows.len().checked_mul(b.columns.len()) != Some(b.left.len())
                    || b.rows.iter().chain(b.columns).any(|i| *i >= n)
                    || b.left.iter().any(|v| !v.finite())
                {
                    return Err(Error::domain(
                        "Near ILU block must be admitted dense exact coefficients",
                    ));
                }
                nnz += b.left.len() as u128;
            }
        }
        let nnz = checked(nnz)?;
        if nnz > i32::MAX as usize
            || checked(32 * nnz as u128 + 64 * n as u128 + 8)? > maximum_bytes
        {
            return Err(Error::domain("Near CSC assembly exceeds declared budget"));
        }
        let mut offsets = vec![0usize; n + 1];
        for (b, choose) in blocks.iter().zip(selected) {
            if *choose {
                for column in b.columns {
                    offsets[*column + 1] += b.rows.len();
                }
            }
        }
        for j in 0..n {
            offsets[j + 1] += offsets[j];
        }
        let mut next = offsets[..n].to_vec();
        let mut rows = vec![0; nnz];
        let mut values = vec![C::ZERO; nnz];
        for (b, choose) in blocks.iter().zip(selected) {
            if *choose {
                cancelled(cancel)?;
                for (j, column) in b.columns.iter().copied().enumerate() {
                    for (i, row) in b.rows.iter().copied().enumerate() {
                        let at = next[column];
                        rows[at] = row;
                        values[at] = b.left[i * b.columns.len() + j];
                        next[column] += 1;
                    }
                }
            }
        }
        for j in 0..n {
            cancelled(cancel)?;
            let range = offsets[j]..offsets[j + 1];
            let mut entries: Vec<(usize, C)> =
                range.clone().map(|i| (rows[i], values[i])).collect();
            entries.sort_unstable_by_key(|v| v.0);
            for (i, (row, value)) in range.zip(entries) {
                rows[i] = row;
                values[i] = value;
            }
        }
        let result = Self {
            n,
            column_offsets: offsets,
            rows,
            values,
        };
        result.validate()?;
        Ok(result)
    }
    pub fn action(&self, x: &[C], cancel: &dyn Fn() -> bool) -> Result<Vec<C>> {
        self.validate()?;
        if x.len() != self.n || x.iter().any(|v| !v.finite()) {
            return Err(Error::domain("Sparse action vector invalid"));
        }
        let mut out = vec![C::ZERO; self.n];
        for (j, value) in x.iter().enumerate() {
            cancelled(cancel)?;
            for i in self.column_offsets[j]..self.column_offsets[j + 1] {
                out[self.rows[i]] = out[self.rows[i]] + self.values[i] * *value;
            }
        }
        if out.iter().any(|v| !v.finite()) {
            return Err(Error::numerical("Sparse action nonfinite"));
        }
        Ok(out)
    }
    /// In-place R A C, max-norm row then column scaling; no dense magnitude copy.
    pub fn equilibrate(&mut self, cancel: &dyn Fn() -> bool) -> Result<(Vec<f64>, Vec<f64>)> {
        self.validate()?;
        let mut row = vec![0_f64; self.n];
        for start in (0..self.values.len()).step_by(1_048_576) {
            cancelled(cancel)?;
            let stop = (start + 1_048_576).min(self.values.len());
            for i in start..stop {
                row[self.rows[i]] = row[self.rows[i]].max(self.values[i].abs());
            }
        }
        if row
            .iter()
            .any(|v| *v <= 0. || !v.is_finite() || !(1. / v).is_finite())
        {
            return Err(Error::numerical(
                "Unresolved zero/nonfinite preconditioner row",
            ));
        }
        for value in &mut row {
            *value = 1. / *value;
        }
        for start in (0..self.values.len()).step_by(1_048_576) {
            cancelled(cancel)?;
            let stop = (start + 1_048_576).min(self.values.len());
            for i in start..stop {
                self.values[i] = self.values[i] * row[self.rows[i]];
            }
        }
        let mut column = vec![0.; self.n];
        for (j, scale) in column.iter_mut().enumerate() {
            cancelled(cancel)?;
            let slice = &mut self.values[self.column_offsets[j]..self.column_offsets[j + 1]];
            let maximum = slice.iter().fold(0_f64, |a, b| a.max(b.abs()));
            if maximum <= 0. || !maximum.is_finite() || !(1. / maximum).is_finite() {
                return Err(Error::numerical(
                    "Unresolved zero/nonfinite preconditioner column",
                ));
            }
            *scale = 1. / maximum;
            for value in slice {
                *value = *value * *scale;
            }
        }
        Ok((row, column))
    }
    pub fn add_existing_diagonal(&mut self, shift: f64) -> Result<()> {
        if !shift.is_finite() || shift < 0. {
            return Err(Error::domain("Invalid preconditioner-only shift"));
        }
        self.validate()?;
        // Verify all positions before mutation. A missing diagonal must not
        // increase the previously admitted sparse inventory.
        let mut indices = Vec::with_capacity(self.n);
        for j in 0..self.n {
            let start = self.column_offsets[j];
            let i = self.rows[start..self.column_offsets[j + 1]]
                .binary_search(&j)
                .map_err(|_| Error::domain("Shift would change admitted sparse inventory"))?;
            indices.push(start + i);
        }
        for i in indices {
            self.values[i] = self.values[i] + C(shift, 0.);
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct InverseProbe {
    pub name: String,
    pub finite: bool,
    pub inverse_amplification: f64,
    pub near_matrix_inverse_relative_defect: f64,
    pub shifted_preconditioner_inverse_relative_defect: f64,
    pub equilibrated_inverse_relative_defect: f64,
}

#[cfg(all(feature = "flexible-superlu", not(target_arch = "wasm32")))]
pub use native::{AllocationReport, CloseReport};
#[cfg(all(feature = "flexible-superlu", not(target_arch = "wasm32")))]
pub fn live_native_owners() -> u64 {
    native::live_owners()
}

#[cfg(all(feature = "flexible-superlu", not(target_arch = "wasm32")))]
pub struct Factor {
    native: native::Factor,
    pub policy: Policy,
    pub fill: usize,
    pub row_scale: Vec<f64>,
    pub column_scale: Vec<f64>,
    pub inverse_probes: Vec<InverseProbe>,
    pub initial_native_estimate: usize,
    pub retained_native_estimate: usize,
}
#[cfg(all(feature = "flexible-superlu", not(target_arch = "wasm32")))]
impl Factor {
    pub fn build(
        mut matrix: CscMatrix,
        policy: Policy,
        fill: usize,
        maximum_bytes: usize,
        probe_rhs: Option<&[C]>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self> {
        cancelled(cancel)?;
        matrix.validate()?;
        if Policy::parse(policy.name)?.shift != policy.shift
            || Policy::parse(policy.name)?.pivot_threshold != policy.pivot_threshold
            || Policy::parse(policy.name)?.equilibrated != policy.equilibrated
        {
            return Err(Error::domain("Mutated original ILU policy"));
        }
        let estimate = native_allocation_estimate(matrix.values.len(), fill, matrix.n, 0)?;
        let overhead = checked(64 * matrix.values.len() as u128 + 256 * matrix.n as u128)?;
        if estimate
            .checked_add(overhead)
            .is_none_or(|v| v > maximum_bytes)
        {
            return Err(Error::domain(
                "Sparse ILU factor preparation exceeds declared budget",
            ));
        }
        let (row_scale, column_scale) = if policy.equilibrated {
            matrix.equilibrate(cancel)?
        } else {
            (vec![1.; matrix.n], vec![1.; matrix.n])
        };
        if policy.shift != 0. {
            matrix.add_existing_diagonal(policy.shift)?;
        }
        let mut native = native::Factor::build(
            &matrix,
            fill,
            policy.pivot_threshold,
            maximum_bytes - overhead,
            cancel,
        )?;
        let retained = native_allocation_estimate(
            matrix.values.len(),
            fill,
            matrix.n,
            native.report().used_nnz as usize,
        )?;
        if retained
            .checked_add(overhead)
            .is_none_or(|v| v > maximum_bytes)
        {
            let closed = native.close()?;
            return Err(Error::domain(format!(
                "Actual ILU factor capacity exceeds budget; cleanup={}",
                closed.closed
            )));
        }
        let mut result = Self {
            native,
            policy,
            fill,
            row_scale,
            column_scale,
            inverse_probes: vec![],
            initial_native_estimate: estimate,
            retained_native_estimate: retained,
        };
        let probes = result.probes(&matrix, probe_rhs, cancel);
        match probes {
            Ok(probes) => result.inverse_probes = probes,
            Err(error) => {
                let cleanup = result.close();
                return Err(Error {
                    code: error.code,
                    message: format!("{error}; explicit native cleanup: {cleanup:?}"),
                });
            }
        }
        Ok(result)
    }
    pub fn solve(&mut self, vector: &[C], cancel: &dyn Fn() -> bool) -> Result<Vec<C>> {
        cancelled(cancel)?;
        if vector.len() != self.row_scale.len() || vector.iter().any(|v| !v.finite()) {
            return Err(Error::domain("Invalid sparse preconditioner vector"));
        }
        let scaled: Vec<C> = vector
            .iter()
            .zip(&self.row_scale)
            .map(|(v, s)| *v * *s)
            .collect();
        let mut result = self.native.solve(&scaled, cancel)?;
        for (v, s) in result.iter_mut().zip(&self.column_scale) {
            *v = *v * *s;
        }
        if result.iter().any(|v| !v.finite()) {
            return Err(Error::numerical("Nonfinite preconditioner inverse action"));
        }
        cancelled(cancel)?;
        Ok(result)
    }
    fn probes(
        &mut self,
        matrix: &CscMatrix,
        probe_rhs: Option<&[C]>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<InverseProbe>> {
        fn norm(x: &[C]) -> f64 {
            x.iter().fold(0_f64, |s, x| s.hypot(x.abs()))
        }
        fn error(a: &[C], b: &[C]) -> f64 {
            a.iter()
                .zip(b)
                .fold(0_f64, |s, (a, b)| s.hypot((*a - *b).abs()))
        }
        let n = matrix.n;
        let mut sources = vec![
            ("constant", vec![C(1., 0.); n]),
            (
                "phase_ramp",
                (0..n).map(|i| C::cis(i as f64 * 0.371)).collect(),
            ),
            (
                "alternating",
                (0..n)
                    .map(|i| C(if i % 2 == 0 { -1. } else { 1. }, 0.))
                    .collect(),
            ),
        ];
        if let Some(rhs) = probe_rhs {
            sources.insert(0, ("actual_scaled_rhs", rhs.to_vec()));
        }
        let mut rows = vec![];
        for (name, vector) in sources {
            cancelled(cancel)?;
            let denominator = norm(&vector);
            if vector.len() != n
                || vector.iter().any(|v| !v.finite())
                || denominator == 0.
                || !denominator.is_finite()
            {
                return Err(Error::domain(
                    "Invalid fixed preconditioner diagnostic vector",
                ));
            }
            let scaled: Vec<C> = vector
                .iter()
                .zip(&self.row_scale)
                .map(|(v, s)| *v * *s)
                .collect();
            let intermediate = self.native.solve(&scaled, cancel)?;
            let solution: Vec<C> = intermediate
                .iter()
                .zip(&self.column_scale)
                .map(|(v, s)| *v * *s)
                .collect();
            let shifted = matrix.action(&intermediate, cancel)?;
            let reconstructed: Vec<C> = shifted
                .iter()
                .zip(&intermediate)
                .map(|(a, b)| *a - *b * self.policy.shift)
                .collect();
            let original: Vec<C> = reconstructed
                .iter()
                .zip(&self.row_scale)
                .map(|(a, b)| *a / *b)
                .collect();
            let values = [
                norm(&solution) / denominator,
                error(&original, &vector) / denominator,
                error(&shifted, &scaled) / norm(&scaled),
                error(&reconstructed, &scaled) / norm(&scaled),
            ];
            if values.iter().any(|v| !v.is_finite()) {
                return Err(Error::numerical("Nonfinite ILU conditioning diagnostic"));
            }
            rows.push(InverseProbe {
                name: name.into(),
                finite: true,
                inverse_amplification: values[0],
                near_matrix_inverse_relative_defect: values[1],
                shifted_preconditioner_inverse_relative_defect: values[2],
                equilibrated_inverse_relative_defect: values[3],
            });
        }
        Ok(rows)
    }
    pub fn allocation_report(&self) -> AllocationReport {
        self.native.report()
    }
    pub fn permutations(&self) -> Result<(Vec<i32>, Vec<i32>)> {
        self.native.permutations()
    }
    pub fn close(&mut self) -> Result<CloseReport> {
        self.native.close()
    }
}
