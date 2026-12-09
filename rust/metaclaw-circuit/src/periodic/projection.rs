//! The executed initial-map derivative is separate from a physical manifold.
use super::*;

#[derive(Clone, Debug)]
pub(crate) struct Execution {
    pub(super) interval_s: f64,
    pub(super) iterations: usize,
    pub(super) residual_norm: f64,
    original: Vec<f64>,
    projected: Vec<f64>,
    projection_options: TimeOptions,
    owner_method: IntegrationMethod,
    owner_start: f64,
    owner_step: f64,
    owner_steps: usize,
    owner_options: TimeOptions,
    owner_context: Option<crate::PeriodicReferenceContext>,
}
fn bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}
fn encoded<T: Serialize>(a: &T, b: &T) -> Result<bool> {
    let a = serde_json::to_vec(a).map_err(|_| Error::NonFinite)?;
    let b = serde_json::to_vec(b).map_err(|_| Error::NonFinite)?;
    Ok(a == b)
}
impl Execution {
    // Copies only values already computed by the forward projection solve.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture(
        original: &[f64],
        projected: &[f64],
        interval_s: f64,
        start: f64,
        steps: usize,
        options: &TimeOptions,
        context: Option<crate::PeriodicReferenceContext>,
        iterations: usize,
        residual_norm: f64,
    ) -> Self {
        Self {
            interval_s,
            iterations,
            residual_norm,
            original: original.to_vec(),
            projected: projected.to_vec(),
            projection_options: options.clone(),
            owner_method: options.method,
            owner_start: start,
            owner_step: interval_s,
            owner_steps: steps,
            owner_options: options.clone(),
            owner_context: context,
        }
    }
    pub(super) fn rebind_owner(
        &mut self,
        start: f64,
        step: f64,
        steps: usize,
        options: &TimeOptions,
        context: Option<crate::PeriodicReferenceContext>,
    ) {
        self.owner_method = options.method;
        self.owner_start = start;
        self.owner_step = step;
        self.owner_steps = steps;
        self.owner_options = options.clone();
        self.owner_context = context;
    }
    fn validate(
        &self,
        trajectory: &Trajectory,
        initial: &[f64],
        options: &TimeOptions,
    ) -> Result<()> {
        let projection = trajectory
            .initial_projection
            .as_ref()
            .ok_or(Error::Dimension)?;
        let mut actual = options.clone();
        let interval = match trajectory.method {
            IntegrationMethod::ConstrainedTrapezoidal => trajectory.step_s,
            IntegrationMethod::ConstrainedTrBdf2 => {
                actual.method = IntegrationMethod::ConstrainedTrapezoidal;
                actual.newton.relative_tolerance = 0.;
                trbdf2::GAMMA * trajectory.step_s
            }
            _ => {
                return Err(Error::Unsupported(
                    "initial projection method mismatch".into(),
                ));
            }
        };
        if trajectory.method != self.owner_method
            || options.method != self.owner_method
            || trajectory.start_time_s.to_bits() != self.owner_start.to_bits()
            || trajectory.step_s.to_bits() != self.owner_step.to_bits()
            || trajectory.states.len().checked_sub(1) != Some(self.owner_steps)
            || interval.to_bits() != self.interval_s.to_bits()
            || !bits(&self.original, initial)
            || !bits(&projection.supplied_state, initial)
            || trajectory
                .states
                .first()
                .is_none_or(|x| !bits(x, &self.projected))
            || !encoded(&self.owner_options, options)?
            || !encoded(&self.projection_options, &actual)?
            || !encoded(
                &self.owner_context,
                &trajectory
                    .periodic_reference
                    .as_ref()
                    .map(|r| r.context.clone()),
            )?
            || !self.residual_norm.is_finite()
            || self.residual_norm < 0.
            || self.iterations > self.projection_options.newton.max_iterations
        {
            return Err(Error::Unsupported(
                "stale initial projection execution witness".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Receipt {
    pub branch: &'static str,
    pub interval_s: f64,
    pub condition_2: Option<f64>,
    pub relative_backward_residual: Option<f64>,
    pub row_power_two_scales: Vec<f64>,
    pub declared_state_scales: Vec<f64>,
    pub declared_equation_scales: Vec<f64>,
    pub norm_definition: &'static str,
    pub physical_manifold_admission: bool,
}
pub(super) struct Derivative {
    pub matrix: DMatrix<f64>,
    pub receipt: Receipt,
}
pub(super) fn initial_map(
    model: &impl DaeModel,
    trajectory: &Trajectory,
    initial: &[f64],
    options: &TimeOptions,
) -> Result<Derivative> {
    if initial.len() != model.dimension() {
        return Err(Error::Dimension);
    }
    finite(initial)?;
    let projection = trajectory
        .initial_projection
        .as_ref()
        .ok_or(Error::Dimension)?;
    let witness = projection.execution.as_ref().ok_or_else(|| {
        Error::Unsupported("missing fresh initial projection execution witness".into())
    })?;
    witness.validate(trajectory, initial, options)?;
    if witness.iterations == 0 {
        if witness.residual_norm >= witness.projection_options.newton.absolute_tolerance {
            return Err(Error::Unsupported(
                "initial projection convergence boundary has no admitted local derivative".into(),
            ));
        }
        return Ok(Derivative {
            matrix: DMatrix::identity(initial.len(), initial.len()),
            receipt: Receipt {
                branch: "executed_zero_update_strict_interior_identity",
                interval_s: witness.interval_s,
                condition_2: None,
                relative_backward_residual: None,
                row_power_two_scales: Vec::new(),
                declared_state_scales: (0..initial.len()).map(|i| options.state_scale(i)).collect(),
                declared_equation_scales: (0..initial.len())
                    .map(|i| options.equation_scale(i))
                    .collect(),
                norm_definition: "no linear solve on this executed discrete branch",
                physical_manifold_admission: false,
            },
        });
    }
    changed(
        model,
        initial,
        &trajectory.states[0],
        witness.interval_s,
        &witness.projection_options,
    )
}

fn row_scale(value: f64) -> Result<f64> {
    if !value.is_finite() || value <= 0. {
        return Err(Error::Singular);
    }
    let raw = value.to_bits();
    let field = ((raw >> 52) & 0x7ff) as i32;
    let exponent = if field == 0 {
        63 - raw.leading_zeros() as i32 - 1074
    } else {
        field - 1023
    };
    let scale = 2_f64.powi(-exponent);
    if !scale.is_finite() || scale <= 0. {
        return Err(Error::Unsupported(
            "unrepresentable projection row equilibration".into(),
        ));
    }
    Ok(scale)
}
pub(super) fn changed(
    model: &impl DaeModel,
    original: &[f64],
    projected: &[f64],
    h: f64,
    options: &TimeOptions,
) -> Result<Derivative> {
    let n = original.len();
    let bytes = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(32 * 8))
        .ok_or(Error::Budget)?;
    if n == 0
        || projected.len() != n
        || bytes > options.maximum_linear_workspace_bytes
        || !h.is_finite()
        || h <= 0.
    {
        return Err(Error::Budget);
    }
    let split = constrained::ChargeSplit::new(model, original, options)?;
    split.check(model, projected, options)?;
    let rank = options.charge_rank.ok_or(Error::Dimension)?;
    // Complete orthonormal rows of the existing declared charge output space.
    // Forward projectors/equations are untouched by this derivative-only SVD.
    let u = split
        .differential
        .clone()
        .svd(true, false)
        .u
        .ok_or(Error::Singular)?;
    let q0 = constrained::row_scaled(&model_jacobian(model, original, true, options)?, options);
    let q1 = constrained::row_scaled(&model_jacobian(model, projected, true, options)?, options);
    let g1 = constrained::row_scaled(&model_jacobian(model, projected, false, options)?, options);
    let mut left = DMatrix::zeros(n, n);
    let mut right = DMatrix::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            let l = if r < rank {
                (0..n).map(|k| u[(k, r)] * q1[(k, c)]).sum::<f64>() / h
            } else {
                (0..n).map(|k| u[(k, r)] * g1[(k, c)]).sum::<f64>()
            };
            let b = if r < rank {
                (0..n).map(|k| u[(k, r)] * q0[(k, c)]).sum::<f64>() / h
            } else {
                0.
            };
            left[(r, c)] = l * options.state_scale(c);
            right[(r, c)] = b * options.state_scale(c);
        }
    }
    finite(left.as_slice())?;
    finite(right.as_slice())?;
    let mut scales = Vec::with_capacity(n);
    for r in 0..n {
        let scale = row_scale(left.row(r).iter().map(|v| v.abs()).fold(0_f64, f64::max))?;
        left.row_mut(r).scale_mut(scale);
        right.row_mut(r).scale_mut(scale);
        scales.push(scale);
    }
    finite(left.as_slice())?;
    finite(right.as_slice())?;
    let sv = left.clone().svd(false, false).singular_values;
    finite(sv.as_slice())?;
    let hi = sv.iter().copied().fold(0_f64, f64::max);
    let lo = sv.iter().copied().fold(f64::INFINITY, f64::min);
    let condition = hi / lo;
    if lo <= 0. || !condition.is_finite() || condition > 1e12 {
        return Err(Error::Unsupported(
            "initial projection derivative pencil unresolved in normalized independent rows".into(),
        ));
    }
    let normalized = left.clone().lu().solve(&right).ok_or(Error::Singular)?;
    finite(normalized.as_slice())?;
    let residual = &left * &normalized - &right;
    finite(residual.as_slice())?;
    let numerator = norm(residual.as_slice());
    let denominator = norm(right.as_slice());
    let backward = if denominator == 0. {
        if numerator == 0. { 0. } else { f64::INFINITY }
    } else {
        numerator / denominator
    };
    if !backward.is_finite() || backward > 1e-12 {
        return Err(Error::NonConverged {
            stage: "certified normalized initial projection derivative linear residual".into(),
            residual: backward,
        });
    }
    let matrix = DMatrix::from_fn(n, n, |i, j| {
        normalized[(i, j)] * options.state_scale(i) / options.state_scale(j)
    });
    finite(matrix.as_slice())?;
    Ok(Derivative {
        matrix,
        receipt: Receipt {
            branch: "changed_projection_certified_independent_rows",
            interval_s: h,
            condition_2: Some(condition),
            relative_backward_residual: Some(backward),
            row_power_two_scales: scales,
            declared_state_scales: (0..n).map(|i| options.state_scale(i)).collect(),
            declared_equation_scales: (0..n).map(|i| options.equation_scale(i)).collect(),
            norm_definition: "Frobenius(rowScaledNormalizedL*H-rowScaledNormalizedB)/Frobenius(rowScaledNormalizedB); zero denominator requires exact zero residual",
            physical_manifold_admission: false,
        },
    })
}

#[cfg(test)]
#[path = "projection_tests.rs"]
mod tests;
