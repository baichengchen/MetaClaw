//! Full-state driven and unknown-period autonomous shooting.
use super::*;
use std::cell::RefCell;

/// Exact derivative of the implemented implicit trajectory, including a
/// constrained-method initial projection. Autonomous period sensitivity
/// differentiates h=T/N in each discrete charge equation.
pub(super) fn flow_derivatives(
    model: &impl DaeModel,
    trajectory: &Trajectory,
    initial: &[f64],
    options: &TimeOptions,
    period_column: bool,
) -> Result<(DMatrix<f64>, DVector<f64>)> {
    if period_column && trajectory.periodic_reference.is_some() {
        return Err(Error::Unsupported(
            "finite driven periodic context cannot admit autonomous period sensitivity".into(),
        ));
    }
    crate::periodic_reference::admit_trajectory(
        model,
        trajectory,
        options,
        crate::PeriodicPurpose::Variational,
    )?;
    let n = model.dimension();
    let h = trajectory.step_s;
    let mut transition = if trajectory.initial_projection.is_some() {
        let derivative = super::projection::initial_map(model, trajectory, initial, options)?;
        debug_assert!(!derivative.receipt.physical_manifold_admission);
        derivative.matrix
    } else {
        DMatrix::identity(n, n)
    };
    let mut period = DVector::zeros(n);
    let split = if trajectory.method == IntegrationMethod::ConstrainedTrapezoidal {
        Some(super::constrained::ChargeSplit::new(
            model,
            &trajectory.states[0],
            options,
        )?)
    } else {
        None
    };
    super::linear::stream_trajectory_steps(
        model,
        trajectory,
        options,
        period_column,
        |i, step| {
            transition = &step.transition * &transition;
            if period_column {
                if let Some(source) = &step.period_source {
                    period = &step.transition * &period + source;
                    return Ok(());
                }
                let charge =
                    charge_increment(model, &trajectory.states[i], &trajectory.states[i + 1])?;
                let mut rhs = DVector::from_iterator(
                    n,
                    (0..n).map(|j| charge[j] / (h * h * (trajectory.states.len() - 1) as f64)),
                );
                if let Some(split) = &split {
                    for j in 0..n {
                        rhs[j] /= options.equation_scale(j);
                    }
                    rhs = &split.differential * rhs;
                }
                period = &step.transition * &period + &step.force * rhs;
            }
            Ok(())
        },
    )?;
    finite(transition.as_slice())?;
    finite(period.as_slice())?;
    #[cfg(test)]
    if period_column {
        actual_probe::observe(
            model.dimension(),
            trajectory,
            initial,
            options,
            &transition,
            &period,
        );
    }
    Ok((transition, period))
}

#[cfg(test)]
#[path = "shooting_actual_probe.rs"]
mod actual_probe;

#[cfg(test)]
#[path = "shooting_driven_probe.rs"]
mod driven_probe;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShootingOptions {
    pub time: TimeOptions,
    pub newton: NewtonOptions,
    pub state_scales: Vec<f64>,
    pub closure_tolerance: f64,
    pub continuation_tolerance: f64,
    pub minimum_autonomous_excursion: f64,
}
impl ShootingOptions {
    pub fn with_scales(state_scales: Vec<f64>) -> Self {
        Self {
            time: TimeOptions {
                state_scales: state_scales.clone(),
                ..TimeOptions::default()
            },
            newton: NewtonOptions::default(),
            state_scales,
            closure_tolerance: 1e-8,
            continuation_tolerance: 1e-7,
            minimum_autonomous_excursion: 1e-4,
        }
    }
    fn admit(&self, n: usize, steps: usize) -> Result<()> {
        self.time.admit(n, steps)?;
        self.newton.validate()?;
        if self.state_scales.len() != n {
            return Err(Error::Dimension);
        }
        if self.state_scales.iter().any(|v| !v.is_finite() || *v <= 0.)
            || !self.closure_tolerance.is_finite()
            || self.closure_tolerance <= 0.
            || !self.continuation_tolerance.is_finite()
            || self.continuation_tolerance <= 0.
            || !self.minimum_autonomous_excursion.is_finite()
            || self.minimum_autonomous_excursion <= 0.
        {
            return Err(Error::InvalidInput("shooting scales/tolerances".into()));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeriodicOrbit {
    pub period_s: f64,
    pub trajectory: Trajectory,
    pub state_scales: Vec<f64>,
    pub closure_norm: f64,
    pub continuation_norm: f64,
    pub shooting_iterations: usize,
    pub autonomous: bool,
    /// Full equation-source samples at every saved state. Old or manually
    /// constructed records without these cannot pass fresh model readback.
    #[serde(default)]
    pub source_samples: Vec<Vec<f64>>,
    #[serde(default)]
    pub stage_source_samples: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none", skip_deserializing)]
    pub(crate) spectral_verification: Option<Box<crate::periodic_spectral::VerifiedOrbitWitness>>,
}
fn scaled_difference(a: &[f64], b: &[f64], scales: &[f64]) -> Vec<f64> {
    a.iter()
        .zip(b)
        .zip(scales)
        .map(|((&a, &b), &s)| (a - b) / s)
        .collect()
}
#[allow(clippy::too_many_arguments)]
fn driven_trajectory_diagnostics(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start: f64,
    period: f64,
    steps: usize,
    options: &TimeOptions,
    purpose: crate::PeriodicPurpose,
    run: RunDiagnostics<'_>,
) -> Result<Trajectory> {
    let context = crate::PeriodicReferenceContext {
        start_time_s: start,
        period_s: period,
        steps,
        method: options.method,
        purpose,
        physical_spectral: source.physical_periodic_binding().cloned().map(Box::new),
    };
    if run.session.is_some() {
        periodic_reference_trajectory_diagnostics(
            model, source, initial, start, period, steps, options, &context, run,
        )
    } else {
        periodic_reference_trajectory(
            model, source, initial, start, period, steps, options, &context,
        )
    }
}
#[allow(clippy::too_many_arguments)]
fn accepted_orbit(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    period: f64,
    steps: usize,
    options: &ShootingOptions,
    iterations: usize,
    autonomous: bool,
) -> Result<PeriodicOrbit> {
    accepted_orbit_diagnostics(
        model,
        source,
        initial,
        period,
        steps,
        options,
        iterations,
        autonomous,
        RunDiagnostics::default(),
    )
}
#[allow(clippy::too_many_arguments)]
fn accepted_orbit_diagnostics(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    period: f64,
    steps: usize,
    options: &ShootingOptions,
    iterations: usize,
    autonomous: bool,
    run: RunDiagnostics<'_>,
) -> Result<PeriodicOrbit> {
    let trajectory = if autonomous {
        transient(model, source, initial, 0., period, steps, &options.time)?
    } else {
        driven_trajectory_diagnostics(
            model,
            source,
            initial,
            0.,
            period,
            steps,
            &options.time,
            crate::PeriodicPurpose::DrivenShooting,
            run,
        )?
    };
    let final_state = trajectory.states.last().expect("nonempty trajectory");
    let closure = norm(&scaled_difference(
        final_state,
        initial,
        &options.state_scales,
    ));
    if closure > options.closure_tolerance {
        return Err(Error::NonConverged {
            stage: "full-state periodic closure".into(),
            residual: closure,
        });
    }
    // Continue the accepted trajectory without resetting state or source time.
    let next = if autonomous {
        transient(
            model,
            source,
            final_state,
            period,
            period,
            steps,
            &options.time,
        )?
    } else {
        driven_trajectory_diagnostics(
            model,
            source,
            final_state,
            period,
            period,
            steps,
            &options.time,
            crate::PeriodicPurpose::DrivenContinuation,
            run,
        )?
    };
    let drift = trajectory
        .states
        .iter()
        .zip(&next.states)
        .map(|(a, b)| norm(&scaled_difference(a, b, &options.state_scales)))
        .fold(0_f64, f64::max);
    if drift > options.continuation_tolerance {
        return Err(Error::NonConverged {
            stage: "continuous second-period waveform".into(),
            residual: drift,
        });
    }
    if autonomous {
        // Constraint projection is admission work, not motion along the orbit.
        // Measure excursion from its actual saved initial state.
        let excursion = trajectory
            .states
            .iter()
            .map(|x| {
                norm(&scaled_difference(
                    x,
                    &trajectory.states[0],
                    &options.state_scales,
                ))
            })
            .fold(0_f64, f64::max);
        if excursion < options.minimum_autonomous_excursion {
            return Err(Error::Unsupported(
                "stationary state is not an autonomous limit cycle".into(),
            ));
        }
    }
    let source_samples = (0..=steps)
        .map(|i| forcing(source, i as f64 * trajectory.step_s, model.dimension()))
        .collect::<Result<Vec<_>>>()?;
    let stage_source_samples = if trajectory.method.is_tr_bdf2() {
        (0..steps)
            .map(|i| {
                forcing(
                    source,
                    (i as f64 + super::trbdf2::GAMMA) * trajectory.step_s,
                    model.dimension(),
                )
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    Ok(PeriodicOrbit {
        period_s: period,
        spectral_verification: None,
        trajectory,
        state_scales: options.state_scales.clone(),
        closure_norm: closure,
        continuation_norm: drift,
        shooting_iterations: iterations,
        autonomous,
        source_samples,
        stage_source_samples,
    })
}

/// Driven shooting with full-state restart and a continuous second-period test.
pub fn driven_pss(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    period_s: f64,
    steps_per_period: usize,
    options: &ShootingOptions,
) -> Result<PeriodicOrbit> {
    driven_pss_diagnostics(
        model,
        source,
        initial,
        period_s,
        steps_per_period,
        options,
        None,
    )
}
/// Optional bounded observation. Physical admission and ordinary errors are unchanged.
pub fn driven_pss_observed(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    period_s: f64,
    steps_per_period: usize,
    options: &ShootingOptions,
    diagnostics: &DiagnosticSession,
) -> Result<PeriodicOrbit> {
    driven_pss_diagnostics(
        model,
        source,
        initial,
        period_s,
        steps_per_period,
        options,
        Some(diagnostics),
    )
}
pub(crate) fn driven_pss_diagnostics(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    period_s: f64,
    steps_per_period: usize,
    options: &ShootingOptions,
    diagnostics: Option<&DiagnosticSession>,
) -> Result<PeriodicOrbit> {
    let run = RunDiagnostics::grid(diagnostics, period_s, steps_per_period);
    let _diagnostic_scope = run.scope(
        DiagnosticPhase::DrivenShooting,
        options.time.method,
        None,
        Some(0.),
        Some(period_s / steps_per_period.max(1) as f64),
    );
    let admission_context = crate::PeriodicReferenceContext {
        start_time_s: 0.,
        period_s,
        steps: steps_per_period,
        method: options.time.method,
        purpose: crate::PeriodicPurpose::DrivenShooting,
        physical_spectral: source.physical_periodic_binding().cloned().map(Box::new),
    };
    if let Some(binding) = &admission_context.physical_spectral {
        binding.validate_options(&options.time)?;
    }
    let admitted = model.admit_periodic_reference(&admission_context)?;
    if let Some(binding) = &admission_context.physical_spectral
        && admitted
            .as_ref()
            .is_none_or(|a| a.model_contracts != binding.expected_model_contracts)
    {
        return Err(Error::Unsupported(
            "stale bound periodic source/model".into(),
        ));
    }
    let n = model.dimension();
    options.admit(n, steps_per_period)?;
    if initial.len() != n {
        return Err(Error::Dimension);
    }
    if !period_s.is_finite() || period_s <= 0. {
        return Err(Error::InvalidInput("forcing period".into()));
    }
    // The source contract itself must repeat; a transient startup cannot be
    // admitted by coincidental closure of a selected circuit coordinate.
    let mut source_times = (0..=steps_per_period)
        .map(|k| k as f64 * period_s / steps_per_period as f64)
        .collect::<Vec<_>>();
    if options.time.method.is_tr_bdf2() {
        source_times.extend(
            (0..steps_per_period)
                .map(|k| (k as f64 + super::trbdf2::GAMMA) * period_s / steps_per_period as f64),
        );
    }
    for t in source_times {
        let a = forcing(source, t, n)?;
        let b = forcing(source, t + period_s, n)?;
        let delta: Vec<_> = a
            .iter()
            .zip(&b)
            .enumerate()
            .map(|(i, (a, b))| (a - b) / options.time.equation_scale(i))
            .collect();
        let scaled_source: Vec<_> = a
            .iter()
            .enumerate()
            .map(|(i, a)| a / options.time.equation_scale(i))
            .collect();
        if norm(&delta) > options.closure_tolerance * (1. + norm(&scaled_source)) {
            return Err(Error::InvalidInput(
                "source does not repeat at the declared period".into(),
            ));
        }
    }
    let z: Vec<_> = initial
        .iter()
        .zip(&options.state_scales)
        .map(|(x, s)| x / s)
        .collect();
    let cache = RefCell::new(None::<(Vec<f64>, Trajectory)>);
    let physical = |z: &[f64]| {
        z.iter()
            .zip(&options.state_scales)
            .map(|(x, s)| x * s)
            .collect::<Vec<_>>()
    };
    let ensure = |point: &[f64]| -> Result<()> {
        if cache.borrow().as_ref().is_none_or(|(old, _)| old != point) {
            let x = physical(point);
            let flow = driven_trajectory_diagnostics(
                model,
                source,
                &x,
                0.,
                period_s,
                steps_per_period,
                &options.time,
                crate::PeriodicPurpose::DrivenShooting,
                run,
            )?;
            *cache.borrow_mut() = Some((point.to_vec(), flow));
        }
        Ok(())
    };
    let solution = crate::numerics::solve_newton_with_jacobian_diagnostics(
        &z,
        &options.newton,
        |point| {
            ensure(point)?;
            let stored = cache.borrow();
            let (_, flow) = stored.as_ref().ok_or(Error::Dimension)?;
            Ok(scaled_difference(
                flow.states.last().expect("trajectory"),
                &physical(point),
                &options.state_scales,
            ))
        },
        |point| {
            ensure(point)?;
            let stored = cache.borrow();
            let (_, flow) = stored.as_ref().ok_or(Error::Dimension)?;
            let _diagnostic_scope = run.scope(
                DiagnosticPhase::Variational,
                options.time.method,
                None,
                Some(0.),
                Some(period_s / steps_per_period as f64),
            );
            let (mut jac, _) =
                flow_derivatives(model, flow, &physical(point), &options.time, false)?;
            jac -= DMatrix::identity(n, n);
            for i in 0..n {
                for j in 0..n {
                    jac[(i, j)] *= options.state_scales[j] / options.state_scales[i];
                }
            }
            Ok(jac)
        },
        diagnostics,
    )?;
    let x: Vec<_> = solution
        .state
        .iter()
        .zip(&options.state_scales)
        .map(|(x, s)| x * s)
        .collect();
    accepted_orbit_diagnostics(
        model,
        source,
        &x,
        period_s,
        steps_per_period,
        options,
        solution.iterations,
        false,
        run,
    )
}

/// Unknown-period autonomous shooting with an explicit transverse phase plane.
/// Period bounds are strict. The returned period is a closed period, not proof
/// that no smaller fundamental period exists.
#[allow(clippy::too_many_arguments)]
pub fn autonomous_pss(
    model: &impl DaeModel,
    initial: &[f64],
    initial_period_s: f64,
    period_bounds_s: [f64; 2],
    phase_reference: &[f64],
    phase_normal: &[f64],
    steps_per_period: usize,
    options: &ShootingOptions,
) -> Result<PeriodicOrbit> {
    let n = model.dimension();
    options.admit(n, steps_per_period)?;
    if initial.len() != n || phase_reference.len() != n || phase_normal.len() != n {
        return Err(Error::Dimension);
    }
    finite(phase_reference)?;
    finite(phase_normal)?;
    let [lo, hi] = period_bounds_s;
    if !lo.is_finite()
        || !hi.is_finite()
        || lo <= 0.
        || hi <= lo
        || !initial_period_s.is_finite()
        || initial_period_s <= lo
        || initial_period_s >= hi
        || norm(phase_normal) <= f64::MIN_POSITIVE
    {
        return Err(Error::InvalidInput(
            "autonomous period bounds/phase plane".into(),
        ));
    }
    let source = |_: f64, out: &mut [f64]| {
        out.fill(0.);
        Ok(())
    };
    let period = |z: f64| lo + (hi - lo) / (1. + (-z).exp());
    let fraction = (initial_period_s - lo) / (hi - lo);
    let mut guess: Vec<_> = initial
        .iter()
        .zip(&options.state_scales)
        .map(|(x, s)| x / s)
        .collect();
    guess.push((fraction / (1. - fraction)).ln());
    let phase_scale = norm(phase_normal);
    let cache = RefCell::new(None::<(Vec<f64>, Trajectory)>);
    let physical = |point: &[f64]| {
        point[..n]
            .iter()
            .zip(&options.state_scales)
            .map(|(x, s)| x * s)
            .collect::<Vec<_>>()
    };
    let ensure = |point: &[f64]| -> Result<()> {
        if cache.borrow().as_ref().is_none_or(|(old, _)| old != point) {
            let flow = transient(
                model,
                &source,
                &physical(point),
                0.,
                period(point[n]),
                steps_per_period,
                &options.time,
            )?;
            *cache.borrow_mut() = Some((point.to_vec(), flow));
        }
        Ok(())
    };
    let solution = solve_newton_with_jacobian(
        &guess,
        &options.newton,
        |z| {
            ensure(z)?;
            let stored = cache.borrow();
            let (_, trajectory) = stored.as_ref().ok_or(Error::Dimension)?;
            let x = physical(z);
            let mut residual = scaled_difference(
                trajectory.states.last().expect("trajectory"),
                &x,
                &options.state_scales,
            );
            residual.push(
                x.iter()
                    .zip(phase_reference)
                    .zip(phase_normal)
                    .zip(&options.state_scales)
                    .map(|(((&x, &r), &a), &s)| a * (x - r) / s)
                    .sum::<f64>()
                    / phase_scale,
            );
            Ok(residual)
        },
        |z| {
            ensure(z)?;
            let stored = cache.borrow();
            let (_, flow) = stored.as_ref().ok_or(Error::Dimension)?;
            let (transition, period_column) =
                flow_derivatives(model, flow, &physical(z), &options.time, true)?;
            let fraction = (period(z[n]) - lo) / (hi - lo);
            let period_derivative = (hi - lo) * fraction * (1. - fraction);
            let mut jac = DMatrix::zeros(n + 1, n + 1);
            for i in 0..n {
                for j in 0..n {
                    jac[(i, j)] = (transition[(i, j)] - if i == j { 1. } else { 0. })
                        * options.state_scales[j]
                        / options.state_scales[i];
                }
                jac[(i, n)] = period_column[i] * period_derivative / options.state_scales[i];
                jac[(n, i)] = phase_normal[i] / phase_scale;
            }
            Ok(jac)
        },
    )?;
    let x: Vec<_> = solution.state[..n]
        .iter()
        .zip(&options.state_scales)
        .map(|(x, s)| x * s)
        .collect();
    let t = period(solution.state[n]);
    if !(lo < t && t < hi) {
        return Err(Error::InvalidInput("autonomous period at bound".into()));
    }
    let orbit = accepted_orbit(
        model,
        &source,
        &x,
        t,
        steps_per_period,
        options,
        solution.iterations,
        true,
    )?;
    let tangent: Vec<_> = orbit.trajectory.states[1]
        .iter()
        .zip(&orbit.trajectory.states[0])
        .zip(&options.state_scales)
        .map(|((&a, &b), &s)| (a - b) / (s * orbit.trajectory.step_s))
        .collect();
    let transverse = tangent
        .iter()
        .zip(phase_normal)
        .map(|(v, a)| v * a)
        .sum::<f64>()
        .abs()
        / phase_scale;
    if transverse <= 1e-8 * norm(&tangent).max(f64::MIN_POSITIVE) {
        return Err(Error::InvalidInput(
            "phase plane is tangent to the orbit".into(),
        ));
    }
    Ok(orbit)
}

pub(super) fn validate_orbit(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    options: &TimeOptions,
) -> Result<()> {
    crate::periodic_reference::admit_trajectory(
        model,
        &orbit.trajectory,
        options,
        crate::PeriodicPurpose::Variational,
    )?;
    if let Some(reference) = &orbit.trajectory.periodic_reference
        && (orbit.autonomous || orbit.period_s != reference.context.period_s)
    {
        return Err(Error::Unsupported(
            "autonomous or stale finite-periodic-reference orbit".into(),
        ));
    }
    let n = model.dimension();
    let states = &orbit.trajectory.states;
    if states.len() < 3 {
        return Err(Error::Dimension);
    }
    options.admit(n, states.len() - 1)?;
    if orbit.trajectory.method != options.method
        || !orbit.period_s.is_finite()
        || orbit.period_s <= 0.
        || !orbit.trajectory.step_s.is_finite()
        || orbit.trajectory.step_s <= 0.
        || orbit.trajectory.start_time_s != 0.
        || (orbit.trajectory.duration_s() - orbit.period_s).abs() > 1e-12 * orbit.period_s
        || orbit.state_scales.len() != n
        || orbit
            .state_scales
            .iter()
            .any(|s| !s.is_finite() || *s <= 0.)
    {
        return Err(Error::InvalidInput("periodic trajectory contract".into()));
    }
    for x in states {
        if x.len() != n {
            return Err(Error::Dimension);
        }
        options.check_state(x)?;
    }
    if orbit.source_samples.len() != states.len()
        || orbit.source_samples.iter().any(|s| s.len() != n)
    {
        return Err(Error::InvalidInput(
            "periodic orbit lacks full source binding".into(),
        ));
    }
    for source in &orbit.source_samples {
        finite(source)?;
    }
    // A shape, closure label or retained scalar residual is not model binding.
    // Read the actual charge/current equations back on the entire saved orbit.
    let h = orbit.trajectory.step_s;
    if orbit.trajectory.method.is_tr_bdf2() {
        super::trbdf2::validate_equations(model, orbit, options)?;
    } else {
        if !orbit.trajectory.stage_states.is_empty() || !orbit.stage_source_samples.is_empty() {
            return Err(Error::InvalidInput(
                "unexpected intermediate state/source records".into(),
            ));
        }
        let (_, mut f0) = values(model, &states[0])?;
        let split = if orbit.trajectory.method == IntegrationMethod::ConstrainedTrapezoidal {
            Some(super::constrained::ChargeSplit::new(
                model, &states[0], options,
            )?)
        } else {
            None
        };
        for (i, state) in states.iter().enumerate().skip(1) {
            let (_, f1) = values(model, state)?;
            let charge_delta = charge_increment(model, &states[i - 1], state)?;
            if let Some(split) = &split {
                split.check(model, state, options)?;
                let algebraic = &split.algebraic
                    * DVector::from_iterator(
                        n,
                        (0..n).map(|row| {
                            (f1[row] - orbit.source_samples[i][row]) / options.equation_scale(row)
                        }),
                    );
                let source = DVector::from_iterator(
                    n,
                    (0..n).map(|row| orbit.source_samples[i][row] / options.equation_scale(row)),
                );
                if algebraic.norm()
                    > options
                        .newton
                        .absolute_tolerance
                        .max(options.newton.relative_tolerance * source.norm())
                {
                    return Err(Error::NonConverged {
                        stage: "fresh periodic endpoint algebraic constraints".into(),
                        residual: algebraic.norm(),
                    });
                }
            }
            let mut residual = Vec::with_capacity(n);
            let mut reference = Vec::with_capacity(n);
            for row in 0..n {
                let charge = charge_delta[row] / h;
                let current = match orbit.trajectory.method {
                    IntegrationMethod::Trapezoidal | IntegrationMethod::ConstrainedTrapezoidal => {
                        0.5 * (f0[row] + f1[row])
                    }
                    IntegrationMethod::BackwardEuler => f1[row],
                    IntegrationMethod::ConstrainedTrBdf2 | IntegrationMethod::TrBdf2 => {
                        unreachable!("staged equations handled separately")
                    }
                };
                let source = match orbit.trajectory.method {
                    IntegrationMethod::Trapezoidal | IntegrationMethod::ConstrainedTrapezoidal => {
                        0.5 * (orbit.source_samples[i - 1][row] + orbit.source_samples[i][row])
                    }
                    IntegrationMethod::BackwardEuler => orbit.source_samples[i][row],
                    IntegrationMethod::ConstrainedTrBdf2 | IntegrationMethod::TrBdf2 => {
                        unreachable!("staged equations handled separately")
                    }
                };
                residual.push((charge + current - source) / options.equation_scale(row));
                reference.push(
                    charge.abs().max(current.abs()).max(source.abs()) / options.equation_scale(row),
                );
            }
            finite(&residual)?;
            finite(&reference)?;
            let error = norm(&residual);
            let threshold = options
                .newton
                .absolute_tolerance
                .max(options.newton.relative_tolerance * norm(&reference));
            let certified = if error > threshold {
                if let Some(split) = &split {
                    split
                        .quantization_certificate(
                            model,
                            &states[i - 1],
                            state,
                            h,
                            &residual,
                            options,
                        )?
                        .is_some()
                } else {
                    false
                }
            } else {
                false
            };
            if error > threshold && !certified {
                return Err(Error::NonConverged {
                    stage: "fresh full-state periodic model/source equations".into(),
                    residual: error,
                });
            }
            f0 = f1;
        }
    }
    let closure = norm(&scaled_difference(
        states.last().expect("last"),
        &states[0],
        &orbit.state_scales,
    ));
    if closure > 1e-6
        || !orbit.trajectory.maximum_step_equation_residual.is_finite()
        || orbit.trajectory.maximum_step_equation_residual < 0.
        || !orbit.closure_norm.is_finite()
        || orbit.closure_norm < 0.
        || orbit.closure_norm > 1e-6
        || !orbit.continuation_norm.is_finite()
        || orbit.continuation_norm < 0.
        || orbit.continuation_norm > 1e-5
    {
        return Err(Error::NonConverged {
            stage: "periodic orbit admission".into(),
            residual: closure,
        });
    }
    Ok(())
}

#[cfg(test)]
mod derivative_tests {
    use super::*;
    struct Nonlinear;
    impl DaeModel for Nonlinear {
        fn dimension(&self) -> usize {
            2
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            q.copy_from_slice(&[0.1 * x[0] + 0.02 * x[0].powi(3), 0.]);
            Ok(())
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            f[0] = x[0] + x[0].powi(3);
            f[1] = x[1] - x[0] * x[0];
            Ok(())
        }
    }
    #[test]
    fn discrete_flow_and_period_derivatives_match_independent_perturbed_trajectories() {
        check_derivatives(IntegrationMethod::ConstrainedTrapezoidal);
    }
    #[test]
    fn staged_flow_and_period_derivatives_match_independent_perturbed_trajectories() {
        check_derivatives(IntegrationMethod::ConstrainedTrBdf2);
    }
    #[test]
    fn full_dae_flow_and_period_derivatives_match_independent_perturbed_trajectories() {
        check_derivatives(IntegrationMethod::TrBdf2);
    }
    fn check_derivatives(method: IntegrationMethod) {
        let options = TimeOptions {
            method,
            charge_rank: Some(1),
            ..Default::default()
        };
        let source = |_: f64, s: &mut [f64]| {
            s.fill(0.);
            Ok(())
        };
        let initial = [0.8, 3.];
        let duration = 0.2;
        let count = 32;
        let flow = transient(&Nonlinear, &source, &initial, 0., duration, count, &options).unwrap();
        let (jacobian, period) =
            flow_derivatives(&Nonlinear, &flow, &initial, &options, true).unwrap();
        for column in 0..2 {
            let mut plus = initial;
            let mut minus = initial;
            let delta = 1e-5;
            plus[column] += delta;
            minus[column] -= delta;
            let a = transient(&Nonlinear, &source, &plus, 0., duration, count, &options).unwrap();
            let b = transient(&Nonlinear, &source, &minus, 0., duration, count, &options).unwrap();
            let expected = DVector::from_iterator(
                2,
                (0..2).map(|row| {
                    (a.states.last().unwrap()[row] - b.states.last().unwrap()[row]) / (2. * delta)
                }),
            );
            assert!((jacobian.column(column) - &expected).norm() < 1e-6 * expected.norm().max(1.));
        }
        let delta = 1e-5;
        let a = transient(
            &Nonlinear,
            &source,
            &initial,
            0.,
            duration + delta,
            count,
            &options,
        )
        .unwrap();
        let b = transient(
            &Nonlinear,
            &source,
            &initial,
            0.,
            duration - delta,
            count,
            &options,
        )
        .unwrap();
        let expected = DVector::from_iterator(
            2,
            (0..2).map(|row| {
                (a.states.last().unwrap()[row] - b.states.last().unwrap()[row]) / (2. * delta)
            }),
        );
        assert!((period - &expected).norm() / expected.norm() < 1e-6);
    }
}
