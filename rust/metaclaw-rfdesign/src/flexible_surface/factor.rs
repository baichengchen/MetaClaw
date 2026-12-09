//! One explicit owner for the original five sparse and two band policies.
//! Policy selection never substitutes another inverse. The complete accurate
//! operator residual is still the solve coordinator's responsibility.
use super::{
    C, Error, Result,
    assembly::{Plan, Prepared},
    ilu,
    preconditioner::{self, BandedNearFactor, BlockView},
};
use serde_json::{Value, json};
use std::time::Instant;

enum State {
    Band(BandedNearFactor),
    #[cfg(feature = "flexible-superlu")]
    Ilu(ilu::Factor),
}
pub struct Factor {
    state: Option<State>,
    diagnostics: Value,
    pub retained_bytes: usize,
}
fn check(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err(Error {
            code: "cancelled",
            message: "Surface factor cancelled".into(),
        })
    } else {
        Ok(())
    }
}
fn size(value: u128) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::domain("Surface factor allocation dimensions overflow"))
}
fn norm(v: &[C]) -> f64 {
    v.iter().fold(0_f64, |s, v| s.hypot(v.abs()))
}
fn defect(a: &[C], b: &[C]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0_f64, |s, (a, b)| s.hypot((*a - *b).abs()))
        / norm(b)
}
fn views(p: &Prepared) -> Vec<BlockView<'_>> {
    p.blocks
        .iter()
        .map(|b| BlockView {
            rows: &b.rows,
            columns: &b.columns,
            left: &b.left,
            right: b.right.as_deref(),
            rank: b.rank,
        })
        .collect()
}

/// `budget` covers the complete job, including retained accurate blocks,
/// declared workspace and runtime reserve. This is not a factor-only cap.
pub fn build(
    p: &Prepared,
    policy: &str,
    budget: usize,
    rhs: &[C],
    cancel: &dyn Fn() -> bool,
) -> Result<Factor> {
    check(cancel)?;
    let started = Instant::now();
    let n = p.grouping.order.len();
    if budget > isize::MAX as usize
        || n == 0
        || rhs.len() != n
        || rhs.iter().any(|v| !v.finite())
        || norm(rhs) == 0.
        || !norm(rhs).is_finite()
        || p.blocks.len() != p.plan.mask().len()
        || p.blocks
            .iter()
            .zip(p.plan.mask())
            .any(|(b, m)| b.preconditioner != *m)
    {
        return Err(Error::domain(
            "Factor RHS, block ownership or admitted mask differs from preparation",
        ));
    }
    let planned_peak = size(p.stored_bytes as u128 + p.plan.preparation_reserve_bytes() as u128)?;
    if planned_peak > budget {
        return Err(Error::domain(
            "Near-interaction factor preparation exceeds the declared job budget",
        ));
    }
    let initial_factor = match &p.plan {
        Plan::Band(plan) => plan.factor_storage_upper_bytes,
        Plan::Ilu(plan) => ilu::native_allocation_estimate(plan.nnz, plan.fill_factor, n, 0)?,
    };
    if initial_factor > p.plan.preparation_reserve_bytes() {
        return Err(Error::domain("Factor storage exceeds its preparation plan"));
    }
    let remaining = budget
        .checked_sub(p.stored_bytes)
        .and_then(|v| v.checked_sub(p.reserved_workspace_bytes))
        .and_then(|v| v.checked_sub(p.runtime_reserve))
        .ok_or_else(|| Error::domain("No admitted factor memory remains after job reserves"))?;
    let block_views = views(p);
    let mut factor = match &p.plan {
        Plan::Band(plan) => {
            if plan.policy != policy
                || ![preconditioner::POLICY, preconditioner::DIRECT_POLICY].contains(&policy)
            {
                return Err(Error::domain(
                    "Requested band policy differs from admitted plan",
                ));
            }
            let direct = policy == preconditioner::DIRECT_POLICY;
            let mut sparse = if direct {
                None
            } else {
                let matrix =
                    ilu::CscMatrix::from_blocks(n, &block_views, p.plan.mask(), remaining, cancel)?;
                if matrix.values.len() != plan.nnz {
                    return Err(Error::domain("Sparse band inventory differs from plan"));
                }
                Some(matrix)
            };
            let mut f = if let Some(matrix) = &mut sparse {
                let (row, column) = matrix.equilibrate(cancel)?;
                let scratch = size(64 * matrix.values.len() as u128 + 64 * n as u128)?;
                let cap = remaining.checked_sub(scratch).ok_or_else(|| {
                    Error::domain("Sparse band preparation scratch exceeds budget")
                })?;
                let mut entries = Vec::with_capacity(matrix.values.len());
                for col in 0..n {
                    check(cancel)?;
                    for i in matrix.column_offsets[col]..matrix.column_offsets[col + 1] {
                        entries.push((matrix.rows[i], col, matrix.values[i]));
                    }
                }
                let mut f = BandedNearFactor::from_entries(
                    n,
                    &entries,
                    &p.grouping.order,
                    plan.lower_bandwidth,
                    plan.upper_bandwidth,
                    cap,
                    cancel,
                )?;
                f.row_scale = row;
                f.column_scale = column;
                f
            } else {
                BandedNearFactor::from_blocks(
                    &block_views,
                    &p.grouping.order,
                    plan.lower_bandwidth,
                    plan.upper_bandwidth,
                    remaining,
                    cancel,
                )?
            };
            let probes = band_probes(
                &mut f,
                &block_views,
                &p.grouping.order,
                sparse.as_ref(),
                rhs,
                cancel,
            )?;
            if f.diagnostics.populated_entries != plan.nnz {
                return Err(Error::domain(
                    "Actual band inventory differs from admitted plan",
                ));
            }
            let d = &f.diagnostics;
            let bytes = size(
                d.band_buffer_bytes as u128
                    + d.pivot_bytes as u128
                    + d.permutation_bytes as u128
                    + d.scaling_bytes as u128,
            )?;
            let diagnostics = json!({
                "preconditioner":if direct {"full_band_from_accurate_stored_blocks"} else {"exact_geometric_near_banded_lu"},
                "preconditioner_inverse_probes":probes,"band_factor":f.diagnostics,
                "preconditioner_explicit_equilibration":scale_diagnostics(&f.row_scale,&f.column_scale,"C_Ptranspose_band_solve_P_R_v"),
                "preconditioner_only_normalized_diagonal_shift":0.,
                "operator_storage_measurement_kind":"block_and_band_array_accounting",
                "preconditioner_factor_storage_bytes":bytes
            });
            let post_peak = size(
                p.stored_bytes as u128 + plan.preparation_reserve_bytes as u128
                    - plan.factor_storage_upper_bytes as u128
                    + bytes as u128,
            )?;
            Factor {
                state: Some(State::Band(f)),
                diagnostics,
                retained_bytes: bytes,
            }
            .finish(p, policy, budget, planned_peak, post_peak, started, cancel)?
        }
        Plan::Ilu(plan) => {
            let requested = ilu::Policy::parse(policy)?;
            #[cfg(not(feature = "flexible-superlu"))]
            {
                let _ = (plan, requested);
                return Err(Error::domain(
                    "Requested original ILU requires the statically packaged flexible-superlu capability; no band fallback",
                ));
            }
            #[cfg(feature = "flexible-superlu")]
            {
                let matrix =
                    ilu::CscMatrix::from_blocks(n, &block_views, p.plan.mask(), remaining, cancel)?;
                if matrix.values.len() != plan.nnz {
                    return Err(Error::domain(
                        "Sparse ILU inventory differs from admitted plan",
                    ));
                }
                let f = ilu::Factor::build(
                    matrix,
                    requested,
                    plan.fill_factor,
                    remaining,
                    Some(rhs),
                    cancel,
                )?;
                let initial = f.initial_native_estimate;
                let bytes = f.retained_native_estimate;
                let diagnostics = json!({
                    "preconditioner":"budgeted_geometric_near_interaction_ilu",
                    "preconditioner_inverse_probes":f.inverse_probes,
                    "ilu_drop_tolerance":1e-5,"ilu_fill_factor_limit":f.fill,
                    "ilu_diagonal_pivot_threshold":f.policy.pivot_threshold,
                    "preconditioner_only_normalized_diagonal_shift":f.policy.shift,
                    "ilu_explicit_equilibration":if f.policy.equilibrated {scale_diagnostics(&f.row_scale,&f.column_scale,"C_ilu_solve_R_v")} else {Value::Null},
                    "requested_ilu_fill_factor_limit":8,"memory_reduced_ilu_fill":f.fill<8,
                    "ilu_used_nnz":f.allocation_report().used_nnz,
                    "ilu_native_allocations":f.allocation_report(),
                    "ilu_native_implementation":"statically_linked_scipy_1.17.1_superlu_6.0.1_reference_cblas",
                    "operator_storage_measurement_kind":"block_array_accounting_plus_conservative_native_ilu_estimate",
                    "ilu_storage_measurement_kind":"conservative_native_capacity_estimate_not_CSC_copies",
                    "ilu_storage_bytes":bytes,"preconditioner_factor_storage_bytes":bytes
                });
                let post_peak = size(
                    p.stored_bytes as u128 + plan.preparation_reserve_bytes as u128
                        - initial as u128
                        + bytes as u128,
                )?;
                // Include explicit scale arrays even for base policy: the Rust
                // owner keeps identity scales to provide one inverse contract.
                Factor {
                    state: Some(State::Ilu(f)),
                    diagnostics,
                    retained_bytes: size(bytes as u128 + 16 * n as u128)?,
                }
                .finish(
                    p,
                    policy,
                    budget,
                    planned_peak,
                    post_peak,
                    started,
                    cancel,
                )?
            }
        }
    };
    // A post-construction cancel is explicitly closed before failure returns.
    if let Err(error) = check(cancel) {
        let closed = factor.close();
        return Err(Error {
            code: error.code,
            message: format!("{error}; cleanup={closed:?}"),
        });
    }
    Ok(factor)
}
fn scale_diagnostics(row: &[f64], column: &[f64], action: &str) -> Value {
    json!({"kind":"row_then_column_max_norm","inverse_action":action,
        "row_scale_min":row.iter().copied().fold(f64::INFINITY,f64::min),
        "row_scale_max":row.iter().copied().fold(0_f64,f64::max),
        "column_scale_min":column.iter().copied().fold(f64::INFINITY,f64::min),
        "column_scale_max":column.iter().copied().fold(0_f64,f64::max)})
}
fn band_probes(
    f: &mut BandedNearFactor,
    blocks: &[BlockView<'_>],
    order: &[usize],
    sparse: Option<&ilu::CscMatrix>,
    rhs: &[C],
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<ilu::InverseProbe>> {
    let n = order.len();
    let sources = [
        ("actual_scaled_rhs", rhs.to_vec()),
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
    let mut result = Vec::new();
    for (name, v) in sources {
        check(cancel)?;
        let scaled: Vec<_> = v.iter().zip(&f.row_scale).map(|(v, s)| *v * *s).collect();
        let intermediate = f.solve(&scaled, cancel)?;
        let solution: Vec<_> = intermediate
            .iter()
            .zip(&f.column_scale)
            .map(|(v, s)| *v * *s)
            .collect();
        let (original, reconstructed) = if let Some(a) = sparse {
            let reconstructed = a.action(&intermediate, cancel)?;
            (
                reconstructed
                    .iter()
                    .zip(&f.row_scale)
                    .map(|(v, s)| *v / *s)
                    .collect::<Vec<_>>(),
                reconstructed,
            )
        } else {
            let original = preconditioner::band_action_from_blocks(
                blocks,
                order,
                f.diagnostics.lower_bandwidth,
                f.diagnostics.upper_bandwidth,
                &solution,
                cancel,
            )?;
            let reconstructed = original
                .iter()
                .zip(&f.row_scale)
                .map(|(v, s)| *v * *s)
                .collect();
            (original, reconstructed)
        };
        let values = [
            norm(&solution) / norm(&v),
            defect(&original, &v),
            defect(&reconstructed, &scaled),
        ];
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::numerical("Nonfinite fixed band inverse diagnostic"));
        }
        result.push(ilu::InverseProbe {
            name: name.into(),
            finite: true,
            inverse_amplification: values[0],
            near_matrix_inverse_relative_defect: values[1],
            shifted_preconditioner_inverse_relative_defect: values[2],
            equilibrated_inverse_relative_defect: values[2],
        });
    }
    Ok(result)
}
impl Factor {
    #[allow(clippy::too_many_arguments)]
    fn finish(
        mut self,
        p: &Prepared,
        policy: &str,
        budget: usize,
        planned_peak: usize,
        post_peak: usize,
        started: Instant,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self> {
        let retained = size(p.stored_bytes as u128 + self.retained_bytes as u128)?;
        let solve_peak = size(
            retained as u128 + p.reserved_workspace_bytes as u128 + p.runtime_reserve as u128,
        )?;
        let cancelled = cancel();
        if post_peak > budget || solve_peak > budget || cancelled {
            let cleanup = self.close();
            return Err(Error {
                code: if cancelled {
                    "cancelled"
                } else {
                    "surface_domain"
                },
                message: format!("Factor final job admission failed; cleanup={cleanup:?}"),
            });
        }
        self.diagnostics["operator_storage_bytes"] = json!(retained);
        self.diagnostics["operator_array_storage_bytes"] = json!(p.stored_bytes);
        self.diagnostics["preconditioner_policy"] = json!(policy);
        self.diagnostics["preconditioner_admission"] = json!(p.plan);
        self.diagnostics["preconditioner_preparation_planned_peak_bytes"] = json!(planned_peak);
        self.diagnostics["preconditioner_preparation_postfactor_peak_bytes"] = json!(post_peak);
        self.diagnostics["preconditioner_preparation_s"] = json!(started.elapsed().as_secs_f64());
        self.diagnostics["preconditioner_solve_peak_bound_bytes"] = json!(solve_peak);
        Ok(self)
    }
    pub fn solve(&mut self, vector: &[C], cancel: &dyn Fn() -> bool) -> Result<Vec<C>> {
        match self
            .state
            .as_mut()
            .ok_or_else(|| Error::domain("Surface factor is closed"))?
        {
            State::Band(f) => f.solve_equilibrated(vector, cancel),
            #[cfg(feature = "flexible-superlu")]
            State::Ilu(f) => f.solve(vector, cancel),
        }
    }
    pub fn diagnostics(&self) -> &Value {
        &self.diagnostics
    }
    pub fn close(&mut self) -> Result<Value> {
        let Some(state) = self.state.as_mut() else {
            return Ok(json!({"closed":true,"already_closed":true,"retained_factor_bytes":0}));
        };
        let receipt = match state {
            State::Band(_) => {
                json!({"closed":true,"already_closed":false,"kind":"owned_rust_band_arrays","released_accounted_bytes":self.retained_bytes})
            }
            #[cfg(feature = "flexible-superlu")]
            State::Ilu(f) => {
                json!({"closed":true,"already_closed":false,"kind":"owned_static_superlu","native":f.close()?})
            }
        };
        self.state.take();
        self.retained_bytes = 0;
        Ok(receipt)
    }
}
impl Drop for Factor {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
