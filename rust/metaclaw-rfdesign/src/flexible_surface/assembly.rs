//! Original geometry-owned block assembly with preflight worst-case storage.
//! Rows may be recorded before compression for the independent final residual.
use super::{
    C, Error, Result,
    compile::Discretization,
    compressed::{self, Grouping, StoredBlock},
    ilu,
    preconditioner::{self, BandPlan, PlanInput},
    rows,
    spool::RawRowSpool,
};
use serde_json::{Value, json};
#[derive(serde::Serialize)]
#[serde(untagged)]
pub enum Plan {
    Band(BandPlan),
    Ilu(ilu::Plan),
}
impl Plan {
    pub fn planned_peak_bytes(&self) -> usize {
        match self {
            Self::Band(v) => v.planned_peak_bytes,
            Self::Ilu(v) => v.planned_peak_bytes,
        }
    }
    pub fn mask(&self) -> &[bool] {
        match self {
            Self::Band(v) => &v.mask,
            Self::Ilu(v) => &v.mask,
        }
    }
    pub fn nnz(&self) -> usize {
        match self {
            Self::Band(v) => v.nnz,
            Self::Ilu(v) => v.nnz,
        }
    }
    pub fn preparation_reserve_bytes(&self) -> usize {
        match self {
            Self::Band(v) => v.preparation_reserve_bytes,
            Self::Ilu(v) => v.preparation_reserve_bytes,
        }
    }
}
pub struct Config<'a> {
    pub frequency_hz: f64,
    pub epsilon_r: f64,
    pub quadrature_order: usize,
    pub source_block_size: usize,
    pub block_size: usize,
    pub tolerance: f64,
    pub memory_budget: usize,
    pub restart: usize,
    pub formulation: &'a str,
    pub preconditioner_policy: &'a str,
    pub assembly_workers: usize,
    pub cache_reserved_bytes: usize,
}
pub struct Prepared {
    pub blocks: Vec<StoredBlock>,
    pub grouping: Grouping,
    pub plan: Plan,
    pub stored_bytes: usize,
    pub reserved_workspace_bytes: usize,
    pub runtime_reserve: usize,
    pub diagnostics: Value,
}
fn size(v: u128) -> Result<usize> {
    usize::try_from(v).map_err(|_| Error::domain("Compressed assembly memory dimensions overflow"))
}
fn check(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err(Error {
            code: "cancelled",
            message: "Compressed row assembly cancelled".into(),
        })
    } else {
        Ok(())
    }
}
pub type RowSource<'a> = dyn FnMut(&[usize], &dyn Fn() -> bool) -> Result<Vec<C>> + 'a;
pub fn prepare(
    d: &Discretization,
    c: &Config<'_>,
    evaluator: &mut rows::LocalEvaluator<'_>,
    spool: Option<&mut RawRowSpool>,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(Value) -> Result<()>,
) -> Result<Prepared> {
    prepare_with_rows(d, c, evaluator, spool, None, cancel, progress)
}
/// The solve owner validates a retained physical binding before providing rows.
/// Every recovered row still enters a fresh exact residual spool before SVD.
#[allow(clippy::too_many_arguments)]
pub fn prepare_with_rows(
    d: &Discretization,
    c: &Config<'_>,
    evaluator: &mut rows::LocalEvaluator<'_>,
    mut spool: Option<&mut RawRowSpool>,
    mut recovered: Option<&mut RowSource<'_>>,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(Value) -> Result<()>,
) -> Result<Prepared> {
    check(cancel)?;
    let estimated = estimate(d, c, spool.as_ref().map(|s| s.max_buffer_bytes()))?;
    let Estimate {
        unknowns: n,
        base_bytes: base,
        reserved_workspace_bytes: workspace,
        runtime_reserve_bytes: runtime,
        grouping,
        plan,
        ..
    } = estimated;
    let count = grouping.groups.len();
    let mut blocks = Vec::with_capacity(count * count);
    let mut stored = base;
    let mut ranks = Vec::new();
    let mut errors = Vec::new();
    let mut near_count = 0;
    let mut far_dense = 0;
    for (r, indices) in grouping.groups.iter().enumerate() {
        check(cancel)?;
        let assembled = if let Some(source) = recovered.as_mut() {
            let values = source(indices, cancel)?;
            if values.len() != indices.len() * n || values.iter().any(|v| !v.finite()) {
                return Err(Error::domain(
                    "Recovered exact rows have invalid dimensions or nonfinite entries",
                ));
            }
            values
        } else {
            rows::assemble(
                d,
                indices,
                c.frequency_hz,
                C(c.epsilon_r, 0.),
                c.quadrature_order,
                c.source_block_size,
                c.formulation,
                c.memory_budget,
                evaluator,
                cancel,
            )?
        };
        if let Some(s) = spool.as_mut() {
            s.append(indices, &assembled, cancel)?;
        }
        for (column, columns) in grouping.groups.iter().enumerate() {
            check(cancel)?;
            let dense: Vec<_> = (0..indices.len())
                .flat_map(|i| columns.iter().map(move |&j| (i, j)))
                .map(|(i, j)| assembled[i * n + j])
                .collect();
            let close = compressed::near(grouping.bounds[r], grouping.bounds[column]);
            let remaining = c
                .memory_budget
                .checked_sub(stored + workspace)
                .ok_or_else(|| Error::domain("Compressed storage budget exhausted"))?;
            let b = compressed::store(
                indices.clone(),
                columns.clone(),
                dense,
                close,
                plan.mask()[r * count + column],
                c.tolerance,
                remaining,
                cancel,
            )?;
            stored = stored
                .checked_add(b.bytes())
                .ok_or_else(|| Error::domain("Compressed storage overflow"))?;
            if stored + workspace > c.memory_budget {
                return Err(Error::domain(
                    "Actual compressed storage exceeds declared budget; no tolerance changed",
                ));
            }
            if b.near {
                near_count += 1;
            } else if b.right.is_some() {
                ranks.push(b.rank);
                errors.push(b.discarded_relative_frobenius);
            } else {
                far_dense += 1;
            }
            blocks.push(b);
        }
        progress(
            json!({"completed_row_groups":r+1,"total_row_groups":count,"operator_storage_bytes":stored}),
        )?;
    }
    if let Some(s) = spool.as_mut() {
        s.finish(cancel)?;
    }
    let diagnostics = json!({"operator_storage_bytes":stored,"reserved_workspace_bytes":workspace,"process_runtime_reserve_bytes":runtime,"near_dense_blocks":near_count,"far_dense_blocks":far_dense,"compressed_block_ranks":ranks,"discarded_relative_frobenius":errors,"preconditioner_plan":plan,"assembly_worker_limit":c.assembly_workers,"actual_assembly_workers":1});
    Ok(Prepared {
        blocks,
        grouping,
        plan,
        stored_bytes: stored,
        reserved_workspace_bytes: workspace,
        runtime_reserve: runtime,
        diagnostics,
    })
}

pub struct Estimate {
    pub unknowns: usize,
    pub operator_upper_bytes: usize,
    pub base_bytes: usize,
    pub reserved_workspace_bytes: usize,
    pub runtime_reserve_bytes: usize,
    pub planned_peak_bytes: usize,
    pub grouping: Grouping,
    pub plan: Plan,
}
/// Geometry-only admission; no operator entries or native factor are evaluated.
pub fn estimate(
    d: &Discretization,
    c: &Config<'_>,
    spool_buffer_bytes: Option<usize>,
) -> Result<Estimate> {
    if !c.frequency_hz.is_finite()
        || c.frequency_hz <= 0.
        || !c.epsilon_r.is_finite()
        || c.epsilon_r < 1.
        || !(2..=32).contains(&c.quadrature_order)
        || !(1..=192).contains(&c.source_block_size)
        || !(1..=8).contains(&c.assembly_workers)
        || c.restart == 0
        || (![preconditioner::POLICY, preconditioner::DIRECT_POLICY]
            .contains(&c.preconditioner_policy)
            && ilu::Policy::parse(c.preconditioner_policy).is_err())
    {
        return Err(Error::domain(
            "Compressed physical inputs, execution bounds or implemented band policy invalid",
        ));
    }
    let grouping = compressed::groups(d, c.block_size)?;
    let n = grouping.order.len();
    let nd = d.basis.count();
    let count = grouping.groups.len();
    let base = size(8 * n as u128 + 48 * count as u128 + 512 * (count as u128).pow(2))?;
    let quad = (64 * 1024 * 1024usize).max(size(
        2048 * d.basis.triangles.len().min(c.source_block_size) as u128
            * (c.quadrature_order * c.quadrature_order).max(24) as u128
            + 16 * 1024 * 1024,
    )?);
    let mut workspace = size(
        c.assembly_workers as u128
            * (16 * (6 * c.block_size as u128 * nd as u128 + c.block_size as u128 * n as u128)
                + quad as u128)
            + 16 * (n as u128 * (c.restart + 8) as u128
                + (2 * c.assembly_workers + 1) as u128 * c.block_size as u128 * n as u128)
            + c.cache_reserved_bytes as u128,
    )?;
    if let Some(buffer_bytes) = spool_buffer_bytes {
        workspace = workspace
            .checked_add(buffer_bytes + 32 * n)
            .ok_or_else(|| Error::domain("Spool workspace overflow"))?;
    }
    let runtime = if c.memory_budget >= 1024 * 1024 * 1024 {
        256 * 1024 * 1024
    } else {
        64 * 1024 * 1024
    };
    let upper = size(base as u128 + 16 * (n as u128).pow(2))?;
    if upper
        .checked_add(workspace)
        .and_then(|v| v.checked_add(runtime))
        .is_none_or(|v| v > c.memory_budget)
    {
        return Err(Error::domain(
            "Worst-case accurate block storage and workspace exceed declared budget before assembly",
        ));
    }
    let inverse_reserve = size(
        256 * n as u128
            + if c.preconditioner_policy == ilu::BASE {
                0
            } else {
                32 * 1024 * 1024
            },
    )?;
    let thickness = d
        .mesh
        .layer_offsets_m
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        - d.mesh
            .layer_offsets_m
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
    let sizes: Vec<_> = grouping.groups.iter().map(Vec::len).collect();
    let plan = if [preconditioner::POLICY, preconditioner::DIRECT_POLICY]
        .contains(&c.preconditioner_policy)
    {
        Plan::Band(preconditioner::plan(&PlanInput {
            group_sizes: &sizes,
            bounds: &grouping.bounds,
            n,
            budget: c.memory_budget,
            operator_upper: upper,
            persistent: runtime + inverse_reserve + c.cache_reserved_bytes,
            restart: c.restart,
            thickness: thickness * (1. + 1e-12),
            operation_workspace: workspace - c.cache_reserved_bytes,
            direct_blocks: c.preconditioner_policy == preconditioner::DIRECT_POLICY,
        })?)
    } else {
        Plan::Ilu(ilu::plan(&ilu::PlanInput {
            group_sizes: &sizes,
            bounds: &grouping.bounds,
            n,
            budget: c.memory_budget,
            operator_upper: upper,
            persistent: runtime + inverse_reserve + c.cache_reserved_bytes,
            restart: c.restart,
            minimum_separation_m: thickness * (1. + 1e-12),
            operation_workspace: workspace - c.cache_reserved_bytes,
        })?)
    };
    let peak = (upper as u128 + workspace as u128 + runtime as u128)
        .max(upper as u128 + plan.preparation_reserve_bytes() as u128)
        .max(plan.planned_peak_bytes() as u128);
    let peak = size(peak)?;
    if peak > c.memory_budget {
        return Err(Error::domain(
            "Worst-case factor preparation exceeds declared job budget",
        ));
    }
    Ok(Estimate {
        unknowns: n,
        operator_upper_bytes: upper,
        base_bytes: base,
        reserved_workspace_bytes: workspace,
        runtime_reserve_bytes: runtime,
        planned_peak_bytes: peak,
        grouping,
        plan,
    })
}
