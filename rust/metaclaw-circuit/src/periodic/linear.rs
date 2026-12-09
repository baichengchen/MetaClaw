//! Discrete variational propagation, Floquet and periodic small signal.
use super::shooting::validate_orbit;
use super::*;
use std::sync::Arc;
type SourceProjection = Arc<(DMatrix<f64>, DMatrix<f64>)>;
type StagedSourceProjection = Arc<(DMatrix<f64>, DMatrix<f64>, DMatrix<f64>)>;
pub(super) struct LinearStage {
    pub left: DMatrix<f64>,
    pub right: DMatrix<f64>,
    pub transition: DMatrix<f64>,
    pub old_force: DMatrix<f64>,
    pub stage_force: DMatrix<f64>,
    pub source_maps: SourceProjection,
}

pub(super) struct LinearStep {
    pub(super) left: DMatrix<f64>,
    pub(super) right: DMatrix<f64>,
    pub(super) transition: DMatrix<f64>,
    pub(super) force: DMatrix<f64>,
    pub(super) source_weights: [f64; 2],
    pub(super) projected_sources: Option<SourceProjection>,
    pub(super) staged_sources: Option<StagedSourceProjection>,
    pub(super) stage: Option<LinearStage>,
    pub(super) period_source: Option<DVector<f64>>,
}
impl LinearStep {
    pub(super) fn forcing(
        &self,
        old: &DVector<Complex64>,
        new: &DVector<Complex64>,
        stage: Option<&DVector<Complex64>>,
    ) -> Result<DVector<Complex64>> {
        if let Some(maps) = &self.staged_sources {
            let stage = stage
                .ok_or_else(|| Error::InvalidInput("actual TR-BDF2 stage source absent".into()))?;
            return Ok(complex_matrix(&maps.0) * old
                + complex_matrix(&maps.1) * stage
                + complex_matrix(&maps.2) * new);
        }
        Ok(match &self.projected_sources {
            Some(matrices) => complex_matrix(&matrices.0) * old + complex_matrix(&matrices.1) * new,
            None => {
                old * Complex64::new(self.source_weights[0], 0.)
                    + new * Complex64::new(self.source_weights[1], 0.)
            }
        })
    }
}
pub(super) fn linear_steps(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    options: &TimeOptions,
) -> Result<Vec<LinearStep>> {
    crate::periodic_reference::admit_trajectory(
        model,
        &orbit.trajectory,
        options,
        crate::PeriodicPurpose::Variational,
    )?;
    validate_orbit(model, orbit, options)?;
    trajectory_steps(model, &orbit.trajectory, options)
}
pub(super) fn trajectory_steps(
    model: &impl DaeModel,
    trajectory: &Trajectory,
    options: &TimeOptions,
) -> Result<Vec<LinearStep>> {
    let bytes = workspace_bytes(
        model.dimension(),
        trajectory
            .states
            .len()
            .checked_sub(1)
            .ok_or(Error::Dimension)?,
        trajectory.method,
    )?;
    if bytes > options.maximum_linear_workspace_bytes {
        return Err(Error::Budget);
    }
    let mut steps = Vec::with_capacity(trajectory.states.len() - 1);
    stream_trajectory_steps(model, trajectory, options, false, |_, step| {
        steps.push(step);
        Ok(())
    })?;
    Ok(steps)
}
pub(super) fn workspace_bytes(n: usize, count: usize, method: IntegrationMethod) -> Result<usize> {
    let per_step = if method.is_tr_bdf2() { 16 } else { 4 };
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(count.checked_mul(per_step)?.checked_add(12)?))
        .and_then(|v| v.checked_mul(std::mem::size_of::<f64>()))
        .ok_or(Error::Budget)
}
pub(super) fn stream_trajectory_steps(
    model: &impl DaeModel,
    trajectory: &Trajectory,
    options: &TimeOptions,
    period_column: bool,
    mut visit: impl FnMut(usize, LinearStep) -> Result<()>,
) -> Result<()> {
    if period_column && trajectory.periodic_reference.is_some() {
        return Err(Error::Unsupported(
            "finite driven periodic context cannot admit autonomous variational column".into(),
        ));
    }
    crate::periodic_reference::admit_trajectory(
        model,
        trajectory,
        options,
        crate::PeriodicPurpose::Variational,
    )?;
    let n = model.dimension();
    options.admit(
        n,
        trajectory
            .states
            .len()
            .checked_sub(1)
            .ok_or(Error::Dimension)?,
    )?;
    let h = trajectory.step_s;
    if workspace_bytes(n, 1, trajectory.method)? > options.maximum_linear_workspace_bytes {
        return Err(Error::Budget);
    }
    let derivative = |x: &[f64], charge: bool| model_jacobian(model, x, charge, options);
    let mut q0 = derivative(&trajectory.states[0], true)?;
    let mut f0 = derivative(&trajectory.states[0], false)?;
    let split = if matches!(
        trajectory.method,
        IntegrationMethod::ConstrainedTrapezoidal | IntegrationMethod::ConstrainedTrBdf2
    ) {
        Some(super::constrained::ChargeSplit::new(
            model,
            &trajectory.states[0],
            options,
        )?)
    } else {
        None
    };
    let source_maps = split.as_ref().map(|s| Arc::new(s.source_maps(options)));
    for (index, x) in trajectory.states.iter().enumerate().skip(1) {
        if trajectory.method.is_tr_bdf2() {
            visit(
                index - 1,
                super::trbdf2::linear_step(
                    model,
                    trajectory,
                    index - 1,
                    options,
                    split.as_ref(),
                    period_column,
                )?,
            )?;
            continue;
        }
        let q1 = derivative(x, true)?;
        let f1 = derivative(x, false)?;
        let (a, b, source_weights) = match trajectory.method {
            IntegrationMethod::Trapezoidal => {
                (&q1 / h + &f1 * 0.5, &q0 / h - &f0 * 0.5, [0.5, 0.5])
            }
            IntegrationMethod::BackwardEuler => (&q1 / h + &f1, &q0 / h, [0., 1.]),
            IntegrationMethod::ConstrainedTrapezoidal => {
                let (a, b) = split.as_ref().ok_or(Error::Dimension)?.matrices(
                    model,
                    &trajectory.states[index - 1],
                    x,
                    h,
                    options,
                )?;
                (a, b, [0.5, 0.5])
            }
            IntegrationMethod::ConstrainedTrBdf2 | IntegrationMethod::TrBdf2 => {
                unreachable!("staged flow handled above")
            }
        };
        let lu = a.clone().lu();
        let transition = lu.solve(&b).ok_or(Error::Singular)?;
        let force = lu.solve(&DMatrix::identity(n, n)).ok_or(Error::Singular)?;
        finite(transition.as_slice())?;
        finite(force.as_slice())?;
        visit(
            index - 1,
            LinearStep {
                left: a,
                right: b,
                transition,
                force,
                source_weights,
                projected_sources: source_maps.clone(),
                staged_sources: None,
                stage: None,
                period_source: None,
            },
        )?;
        q0 = q1;
        f0 = f1;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct FloquetResult {
    pub monodromy: DMatrix<f64>,
    pub multipliers: Vec<Complex64>,
    /// Includes the neutral multiplier for an autonomous orbit.
    pub maximum_multiplier_magnitude: f64,
}
pub fn floquet(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    options: &TimeOptions,
) -> Result<FloquetResult> {
    crate::periodic_spectral::require_verified(model, orbit, options)?;
    crate::periodic_reference::admit_trajectory(
        model,
        &orbit.trajectory,
        options,
        crate::PeriodicPurpose::Floquet,
    )?;
    validate_orbit(model, orbit, options)?;
    let n = model.dimension();
    let mut monodromy = DMatrix::identity(n, n);
    stream_trajectory_steps(model, &orbit.trajectory, options, false, |_, step| {
        monodromy = &step.transition * &monodromy;
        Ok(())
    })?;
    finite(monodromy.as_slice())?;
    let schur =
        Schur::try_new(monodromy.clone(), f64::EPSILON, 100_000).ok_or(Error::NonConverged {
            stage: "Floquet Schur factorization".into(),
            residual: f64::MAX,
        })?;
    let multipliers: Vec<_> = schur.complex_eigenvalues().iter().copied().collect();
    if multipliers
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite() || !z.norm().is_finite())
    {
        return Err(Error::NonFinite);
    }
    let maximum_multiplier_magnitude = multipliers.iter().map(|z| z.norm()).fold(0_f64, f64::max);
    Ok(FloquetResult {
        monodromy,
        multipliers,
        maximum_multiplier_magnitude,
    })
}

#[derive(Clone, Debug)]
pub struct PeriodicResponse {
    pub offset_hz: f64,
    pub sideband_orders: Vec<i32>,
    /// [requested sideband][full model coordinate], exp(+j omega t).
    pub sideband_states: Vec<Vec<Complex64>>,
    pub linearized_states: Vec<Vec<Complex64>>,
    pub linearized_stage_states: Vec<Vec<Complex64>>,
    pub bloch_closure_norm: f64,
    pub maximum_equation_relative_residual: f64,
}
fn complex_matrix(m: &DMatrix<f64>) -> DMatrix<Complex64> {
    m.map(|x| Complex64::new(x, 0.))
}
/// Linearizes about a periodic large-signal orbit. Excitation is the complex
/// peak current/equation-source vector multiplying exp(+j 2pi offset*t).
/// DC perturbation of an autonomous neutral mode is singular and refuses.
pub fn periodic_small_signal(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    excitation: &[Complex64],
    offset_hz: f64,
    sideband_orders: &[i32],
    options: &TimeOptions,
) -> Result<PeriodicResponse> {
    super::prepared::PreparedPeriodicLinearization::new(model, orbit, options)?.response(
        excitation,
        offset_hz,
        sideband_orders,
    )
}

pub(super) fn equation_relative_error(
    step: &LinearStep,
    previous: &DVector<Complex64>,
    next: &DVector<Complex64>,
    forcing: &DVector<Complex64>,
) -> Result<f64> {
    let left = complex_matrix(&step.left) * next;
    let right = complex_matrix(&step.right) * previous;
    let residual = &left - &right - forcing;
    let scale = left.norm() + right.norm() + forcing.norm();
    let error = residual.norm() / scale.max(f64::MIN_POSITIVE);
    if !error.is_finite() {
        return Err(Error::NonFinite);
    }
    if error > 1e-9 {
        return Err(Error::NonConverged {
            stage: "PAC original linearized step equations".into(),
            residual: error,
        });
    }
    Ok(error)
}
