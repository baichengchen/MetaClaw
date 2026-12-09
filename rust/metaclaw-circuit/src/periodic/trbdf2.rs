//! Explicit two-stage L-stable TR-BDF2 with every charge state retained.
use super::*;
pub(super) const GAMMA: f64 = 0.585_786_437_626_904_9;
pub(super) const BETA: f64 = (1. - GAMMA) / (2. - GAMMA);
pub(super) const R: f64 = (1. - GAMMA) * (1. - GAMMA) / (GAMMA * (2. - GAMMA));
#[allow(clippy::too_many_arguments)]
fn full_stage_residual(
    model: &impl DaeModel,
    old: &[f64],
    stage: &[f64],
    old_source: &[f64],
    stage_source: &[f64],
    h: f64,
    options: &TimeOptions,
) -> Result<Vec<f64>> {
    let charge = charge_increment(model, old, stage)?;
    let (_, f0) = values(model, old)?;
    let (_, fg) = values(model, stage)?;
    let residual = (0..old.len())
        .map(|i| {
            (charge[i] / (GAMMA * h) + 0.5 * (f0[i] + fg[i] - old_source[i] - stage_source[i]))
                / options.equation_scale(i)
        })
        .collect::<Vec<_>>();
    finite(&residual)?;
    Ok(residual)
}
fn full_stage_matrices(
    model: &impl DaeModel,
    old: &[f64],
    stage: &[f64],
    h: f64,
    options: &TimeOptions,
) -> Result<(DMatrix<f64>, DMatrix<f64>)> {
    let c0 = model_jacobian(model, old, true, options)?;
    let cg = model_jacobian(model, stage, true, options)?;
    let g0 = model_jacobian(model, old, false, options)?;
    let gg = model_jacobian(model, stage, false, options)?;
    Ok((
        constrained::row_scaled(&(cg / (GAMMA * h) + gg * 0.5), options),
        constrained::row_scaled(&(c0 / (GAMMA * h) - g0 * 0.5), options),
    ))
}
#[allow(clippy::too_many_arguments)]
pub(super) fn endpoint_residual(
    model: &impl DaeModel,
    old: &[f64],
    stage: &[f64],
    new: &[f64],
    source: &[f64],
    h: f64,
    options: &TimeOptions,
) -> Result<Vec<f64>> {
    let first = charge_increment(model, old, stage)?;
    let second = charge_increment(model, stage, new)?;
    let (_, current) = values(model, new)?;
    let residual = (0..new.len())
        .map(|i| {
            ((second[i] - R * first[i]) / (BETA * h) + current[i] - source[i])
                / options.equation_scale(i)
        })
        .collect::<Vec<_>>();
    finite(&residual)?;
    Ok(residual)
}
pub(super) fn endpoint_jacobian(
    model: &impl DaeModel,
    state: &[f64],
    h: f64,
    options: &TimeOptions,
) -> Result<DMatrix<f64>> {
    Ok(constrained::row_scaled(
        &(model_jacobian(model, state, true, options)? / (BETA * h)
            + model_jacobian(model, state, false, options)?),
        options,
    ))
}
#[allow(clippy::too_many_arguments)]
pub(super) fn integrate_diagnostics(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start: f64,
    duration: f64,
    count: usize,
    options: &TimeOptions,
    context: Option<&crate::PeriodicReferenceContext>,
    run: RunDiagnostics<'_>,
) -> Result<Trajectory> {
    let periodic_reference = crate::periodic_reference::admit_grid(
        model,
        context,
        start,
        duration,
        count,
        options.method,
    )?;
    let n = model.dimension();
    options.admit(n, count)?;
    if initial.len() != n {
        return Err(Error::Dimension);
    }
    options.check_state(initial)?;
    if !start.is_finite()
        || !duration.is_finite()
        || duration <= 0.
        || !(start + duration).is_finite()
    {
        return Err(Error::InvalidInput("TR-BDF2 interval".into()));
    }
    if (2 * count + 1).checked_mul(n).ok_or(Error::Budget)? > options.maximum_saved_values {
        return Err(Error::Budget);
    }
    let h = duration / count as f64;
    if h <= 0. || start + GAMMA * h == start {
        return Err(Error::InvalidInput(
            "TR-BDF2 unrepresentable stage time".into(),
        ));
    }
    let mut tr_options = options.clone();
    tr_options.method = IntegrationMethod::ConstrainedTrapezoidal;
    // A Newton tolerance relative to the initial trial residual may exceed
    // the independent final equation gate. Solve each new stage to the
    // requested absolute tolerance; never weaken the fresh equation check.
    let mut step_newton = options.newton.clone();
    step_newton.relative_tolerance = 0.;
    tr_options.newton = step_newton.clone();
    let first = if options.method == IntegrationMethod::ConstrainedTrBdf2 {
        Some(constrained::integrate_diagnostics(
            model,
            source,
            initial,
            start,
            GAMMA * h,
            1,
            &tr_options,
            context.map(crate::periodic_reference::ConstrainedContext::InitialTrBdf2Stage),
            run,
        )?)
    } else {
        None
    };
    let mut states = vec![
        first
            .as_ref()
            .map_or_else(|| initial.to_vec(), |v| v.states[0].clone()),
    ];
    let split = if first.is_some() {
        Some(constrained::ChargeSplit::new(model, &states[0], options)?)
    } else {
        None
    };
    let mut stage_states = Vec::with_capacity(count);
    let mut projection = first.as_ref().and_then(|v| v.initial_projection.clone());
    if let Some(execution) = projection.as_mut().and_then(|p| p.execution.as_mut()) {
        execution.rebind_owner(
            start,
            h,
            count,
            options,
            periodic_reference.as_ref().map(|r| r.context.clone()),
        );
    }
    let mut iterations = first.as_ref().map_or(0, |v| v.nonlinear_iterations);
    let mut maximum = first
        .as_ref()
        .map_or(0., |v| v.maximum_step_equation_residual);
    let physical = |z: &[f64]| {
        z.iter()
            .enumerate()
            .map(|(i, x)| x * options.state_scale(i))
            .collect::<Vec<_>>()
    };
    for index in 0..count {
        let old = states.last().expect("initial");
        let s0 = forcing(source, start + index as f64 * h, n)?;
        let sg = forcing(source, start + (index as f64 + GAMMA) * h, n)?;
        let s1 = forcing(source, start + (index + 1) as f64 * h, n)?;
        let stage = if let Some(first) = first.as_ref().filter(|_| index == 0) {
            first.states[1].clone()
        } else {
            let guess = old
                .iter()
                .enumerate()
                .map(|(i, x)| x / options.state_scale(i))
                .collect::<Vec<_>>();
            let _diagnostic_scope = run.scope(
                DiagnosticPhase::TrStage,
                options.method,
                Some(index),
                Some(start + (index as f64 + GAMMA) * h),
                Some(GAMMA * h),
            );
            let solved = crate::numerics::solve_newton_with_jacobian_diagnostics(
                &guess,
                &step_newton,
                |z| match &split {
                    Some(split) => {
                        split.residual(model, old, &physical(z), &s0, &sg, GAMMA * h, options)
                    }
                    None => full_stage_residual(model, old, &physical(z), &s0, &sg, h, options),
                },
                |z| {
                    let (mut matrix, _) = match &split {
                        Some(split) => {
                            split.matrices(model, old, &physical(z), GAMMA * h, options)?
                        }
                        None => full_stage_matrices(model, old, &physical(z), h, options)?,
                    };
                    for j in 0..n {
                        matrix.column_mut(j).scale_mut(options.state_scale(j));
                    }
                    Ok(matrix)
                },
                run.session,
            )?;
            iterations += solved.iterations;
            physical(&solved.state)
        };
        options.check_state(&stage)?;
        if let Some(split) = &split {
            split.check(model, &stage, options)?;
        }
        let stage_checked = match &split {
            Some(split) => split.residual(model, old, &stage, &s0, &sg, GAMMA * h, options)?,
            None => full_stage_residual(model, old, &stage, &s0, &sg, h, options)?,
        };
        if norm(&stage_checked) > step_newton.absolute_tolerance {
            return Err(Error::NonConverged {
                stage: "fresh TR-BDF2 stage equations".into(),
                residual: norm(&stage_checked),
            });
        }
        maximum = maximum.max(norm(
            &(0..n)
                .map(|i| stage_checked[i] * options.equation_scale(i))
                .collect::<Vec<_>>(),
        ));
        let guess = stage
            .iter()
            .enumerate()
            .map(|(i, x)| x / options.state_scale(i))
            .collect::<Vec<_>>();
        let solved = {
            let _diagnostic_scope = run.scope(
                DiagnosticPhase::Bdf2Endpoint,
                options.method,
                Some(index),
                Some(start + (index + 1) as f64 * h),
                Some(h),
            );
            crate::numerics::solve_newton_with_jacobian_diagnostics(
                &guess,
                &step_newton,
                |z| endpoint_residual(model, old, &stage, &physical(z), &s1, h, options),
                |z| {
                    let x = physical(z);
                    if let Some(split) = &split {
                        split.check(model, &x, options)?;
                    }
                    let mut matrix = endpoint_jacobian(model, &x, h, options)?;
                    for j in 0..n {
                        matrix.column_mut(j).scale_mut(options.state_scale(j));
                    }
                    Ok(matrix)
                },
                run.session,
            )
        }?;
        let state = physical(&solved.state);
        options.check_state(&state)?;
        if let Some(split) = &split {
            split.check(model, &state, options)?;
        }
        let checked = endpoint_residual(model, old, &stage, &state, &s1, h, options)?;
        let (_, f) = values(model, &state)?;
        let reference = norm(
            &(0..n)
                .map(|i| f[i].abs().max(s1[i].abs()) / options.equation_scale(i))
                .collect::<Vec<_>>(),
        );
        if norm(&checked)
            > options
                .newton
                .absolute_tolerance
                .max(options.newton.relative_tolerance * reference)
        {
            return Err(Error::NonConverged {
                stage: "fresh full TR-BDF2 endpoint charge/current equations".into(),
                residual: norm(&checked),
            });
        }
        maximum = maximum.max(norm(
            &(0..n)
                .map(|i| checked[i] * options.equation_scale(i))
                .collect::<Vec<_>>(),
        ));
        iterations += solved.iterations;
        stage_states.push(stage);
        states.push(state);
    }
    Ok(Trajectory {
        periodic_reference,
        method: options.method,
        start_time_s: start,
        step_s: h,
        states,
        maximum_step_equation_residual: maximum,
        nonlinear_iterations: iterations,
        initial_projection: projection,
        roundoff: None,
        stage_states,
    })
}
pub(super) fn linear_step(
    model: &impl DaeModel,
    trajectory: &Trajectory,
    index: usize,
    options: &TimeOptions,
    split: Option<&constrained::ChargeSplit>,
    period_column: bool,
) -> Result<super::linear::LinearStep> {
    use super::linear::{LinearStage, LinearStep};
    use std::sync::Arc;
    let n = model.dimension();
    let h = trajectory.step_s;
    if trajectory.stage_states.len() != trajectory.states.len() - 1 {
        return Err(Error::InvalidInput(
            "TR-BDF2 intermediate states absent".into(),
        ));
    }
    let old = &trajectory.states[index];
    let stage = &trajectory.stage_states[index];
    let new = &trajectory.states[index + 1];
    let (stage_left, stage_right, source_maps) = if let Some(split) = split {
        split.check(model, new, options)?;
        let (a, b) = split.matrices(model, old, stage, GAMMA * h, options)?;
        (a, b, Arc::new(split.source_maps(options)))
    } else {
        let (a, b) = full_stage_matrices(model, old, stage, h, options)?;
        let half = DMatrix::from_diagonal(&DVector::from_iterator(
            n,
            (0..n).map(|i| 0.5 / options.equation_scale(i)),
        ));
        (a, b, Arc::new((half.clone(), half)))
    };
    let stage_lu = stage_left.clone().lu();
    let stage_transition = stage_lu.solve(&stage_right).ok_or(Error::Singular)?;
    let old_force = stage_lu.solve(&source_maps.0).ok_or(Error::Singular)?;
    let stage_force = stage_lu.solve(&source_maps.1).ok_or(Error::Singular)?;
    let q0 = constrained::row_scaled(&model_jacobian(model, old, true, options)?, options);
    let qg = constrained::row_scaled(&model_jacobian(model, stage, true, options)?, options);
    let left = endpoint_jacobian(model, new, h, options)?;
    let coupling = qg * ((1. + R) / (BETA * h));
    let right = &coupling * &stage_transition - q0 * (R / (BETA * h));
    let end_lu = left.clone().lu();
    let transition = end_lu.solve(&right).ok_or(Error::Singular)?;
    let force = end_lu
        .solve(&DMatrix::identity(n, n))
        .ok_or(Error::Singular)?;
    let endpoint_source = DMatrix::from_diagonal(&DVector::from_iterator(
        n,
        (0..n).map(|i| 1. / options.equation_scale(i)),
    ));
    let composed_sources = Arc::new((
        &coupling * &old_force,
        &coupling * &stage_force,
        endpoint_source,
    ));
    let period_source = if period_column {
        let count = (trajectory.states.len() - 1) as f64;
        let first = charge_increment(model, old, stage)?;
        let second = charge_increment(model, stage, new)?;
        let mut stage_rhs = DVector::from_iterator(
            n,
            (0..n).map(|i| first[i] / (GAMMA * h * h * count * options.equation_scale(i))),
        );
        if let Some(split) = split {
            stage_rhs = &split.differential * stage_rhs;
        }
        let stage_period = stage_lu.solve(&stage_rhs).ok_or(Error::Singular)?;
        let rhs = &coupling * stage_period
            + DVector::from_iterator(
                n,
                (0..n).map(|i| {
                    (second[i] - R * first[i]) / (BETA * h * h * count * options.equation_scale(i))
                }),
            );
        Some(end_lu.solve(&rhs).ok_or(Error::Singular)?)
    } else {
        None
    };
    finite(transition.as_slice())?;
    finite(force.as_slice())?;
    Ok(LinearStep {
        left,
        right,
        transition,
        force,
        source_weights: [0., 1.],
        projected_sources: None,
        staged_sources: Some(composed_sources),
        stage: Some(LinearStage {
            left: stage_left,
            right: stage_right,
            transition: stage_transition,
            old_force,
            stage_force,
            source_maps,
        }),
        period_source,
    })
}
pub(super) fn validate_equations(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    options: &TimeOptions,
) -> Result<()> {
    let trajectory = &orbit.trajectory;
    let n = model.dimension();
    let count = trajectory.states.len() - 1;
    let h = trajectory.step_s;
    if trajectory.stage_states.len() != count || orbit.stage_source_samples.len() != count {
        return Err(Error::InvalidInput(
            "TR-BDF2 orbit lacks actual intermediate state/source binding".into(),
        ));
    }
    let split = if trajectory.method == IntegrationMethod::ConstrainedTrBdf2 {
        Some(constrained::ChargeSplit::new(
            model,
            &trajectory.states[0],
            options,
        )?)
    } else {
        None
    };
    if split.is_none() && trajectory.initial_projection.is_some() {
        return Err(Error::InvalidInput(
            "full TR-BDF2 must retain the supplied initial state without projection".into(),
        ));
    }
    // Literal zero-storage rows are checked without a numerical rank guess.
    // A row is retained here only when its actual charge increments also stay
    // exactly zero throughout this orbit. General combinations remain covered
    // by the full original stage/endpoint equations and periodic closure.
    let initial_charge = model_jacobian(model, &trajectory.states[0], true, options)?;
    let mut zero_storage = (0..n)
        .map(|i| split.is_none() && initial_charge.row(i).iter().all(|x| *x == 0.))
        .collect::<Vec<_>>();
    for i in 0..count {
        let old = &trajectory.states[i];
        let stage = &trajectory.stage_states[i];
        let new = &trajectory.states[i + 1];
        if stage.len() != n || orbit.stage_source_samples[i].len() != n {
            return Err(Error::Dimension);
        }
        options.check_state(stage)?;
        finite(&orbit.stage_source_samples[i])?;
        let s0 = &orbit.source_samples[i];
        let sg = &orbit.stage_source_samples[i];
        let s1 = &orbit.source_samples[i + 1];
        for (x, s) in [(old, s0), (stage, sg), (new, s1)] {
            if let Some(split) = &split {
                split.check(model, x, options)?;
                let (_, f) = values(model, x)?;
                let algebraic = &split.algebraic
                    * DVector::from_iterator(
                        n,
                        (0..n).map(|r| (f[r] - s[r]) / options.equation_scale(r)),
                    );
                let reference = norm(
                    &(0..n)
                        .map(|r| s[r] / options.equation_scale(r))
                        .collect::<Vec<_>>(),
                );
                if algebraic.norm()
                    > options
                        .newton
                        .absolute_tolerance
                        .max(options.newton.relative_tolerance * reference)
                {
                    return Err(Error::NonConverged {
                        stage: "fresh TR-BDF2 intermediate/endpoint algebraic constraints".into(),
                        residual: algebraic.norm(),
                    });
                }
            }
        }
        let first = charge_increment(model, old, stage)?;
        for (is_zero, delta) in zero_storage.iter_mut().zip(&first) {
            *is_zero &= *delta == 0.;
        }
        let (_, f0) = values(model, old)?;
        let (_, fg) = values(model, stage)?;
        let stage_residual = (0..n)
            .map(|r| {
                (first[r] / (GAMMA * h) + 0.5 * (f0[r] + fg[r] - s0[r] - sg[r]))
                    / options.equation_scale(r)
            })
            .collect::<Vec<_>>();
        let reference = norm(
            &(0..n)
                .map(|r| {
                    (first[r] / (GAMMA * h))
                        .abs()
                        .max(f0[r].abs())
                        .max(fg[r].abs())
                        .max(s0[r].abs())
                        .max(sg[r].abs())
                        / options.equation_scale(r)
                })
                .collect::<Vec<_>>(),
        );
        if norm(&stage_residual)
            > options
                .newton
                .absolute_tolerance
                .max(options.newton.relative_tolerance * reference)
        {
            return Err(Error::NonConverged {
                stage: "fresh original TR-BDF2 intermediate charge/current/source equations".into(),
                residual: norm(&stage_residual),
            });
        }
        let endpoint = endpoint_residual(model, old, stage, new, s1, h, options)?;
        let second = charge_increment(model, stage, new)?;
        for (is_zero, delta) in zero_storage.iter_mut().zip(&second) {
            *is_zero &= *delta == 0.;
        }
        let (_, f1) = values(model, new)?;
        let reference = norm(
            &(0..n)
                .map(|r| {
                    ((second[r] - R * first[r]) / (BETA * h))
                        .abs()
                        .max(f1[r].abs())
                        .max(s1[r].abs())
                        / options.equation_scale(r)
                })
                .collect::<Vec<_>>(),
        );
        if norm(&endpoint)
            > options
                .newton
                .absolute_tolerance
                .max(options.newton.relative_tolerance * reference)
        {
            return Err(Error::NonConverged {
                stage: "fresh original TR-BDF2 full endpoint charge/current/source equations"
                    .into(),
                residual: norm(&endpoint),
            });
        }
    }
    if split.is_none() {
        let (_, initial_f) = values(model, &trajectory.states[0])?;
        let errors = (0..n)
            .map(|i| {
                if zero_storage[i] {
                    (initial_f[i] - orbit.source_samples[0][i]) / options.equation_scale(i)
                } else {
                    0.
                }
            })
            .collect::<Vec<_>>();
        let reference = norm(
            &(0..n)
                .map(|i| orbit.source_samples[0][i] / options.equation_scale(i))
                .collect::<Vec<_>>(),
        );
        if norm(&errors)
            > options
                .newton
                .absolute_tolerance
                .max(options.newton.relative_tolerance * reference)
        {
            return Err(Error::NonConverged {
                stage: "full TR-BDF2 initial/source zero-storage constraints".into(),
                residual: norm(&errors),
            });
        }
    }
    Ok(())
}
