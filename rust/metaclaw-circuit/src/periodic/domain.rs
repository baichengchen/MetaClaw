//! Sampled device limits from freshly checked full TR-BDF2 states and stages.
//! Derivatives are discrete second-order estimates, never a continuous bound.
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampledOperatingDomain {
    pub checked_state_samples: usize,
    pub checked_device_samples: usize,
    pub device_extrema: BTreeMap<String, BTreeMap<String, [f64; 2]>>,
    pub derivative_convention: String,
    pub continuous_time_bound: bool,
}

pub fn sampled_operating_domain(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    options: &TimeOptions,
) -> Result<SampledOperatingDomain> {
    validate_periodic_orbit(model, orbit, options)?;
    if !orbit.trajectory.method.is_tr_bdf2()
        || orbit.trajectory.stage_states.len() + 1 != orbit.trajectory.states.len()
    {
        return Err(Error::Unsupported(
            "sampled periodic device limits require actual TR-BDF2 intermediate states".into(),
        ));
    }
    sampled_trajectory_operating_domain(model, &orbit.trajectory, options)
}

/// Sample actual states only. This does not integrate, project, or interpolate an orbit.
pub fn sampled_trajectory_operating_domain(
    model: &impl DaeModel,
    trajectory: &Trajectory,
    options: &TimeOptions,
) -> Result<SampledOperatingDomain> {
    if trajectory.method != options.method {
        return Err(Error::InvalidInput(
            "trajectory sampling method differs from admitted time options".into(),
        ));
    }
    options.admit(model.dimension(), trajectory.states.len().saturating_sub(1))?;
    let mut report = SampledOperatingDomain {
        checked_state_samples: 0,
        checked_device_samples: 0,
        device_extrema: BTreeMap::new(),
        derivative_convention: if trajectory.method.is_tr_bdf2() {
            "TR-BDF2 endpoint / quadratic initial and intermediate full-state derivative estimates"
                .into()
        } else {
            "actual finite-grid endpoint derivatives; no continuous-time bound".into()
        },
        continuous_time_bound: false,
    };
    let mut expected_ids: Option<Vec<String>> = None;
    let mut check = |x: &[f64], dx: &[f64], report: &mut SampledOperatingDomain| -> Result<()> {
        let limits = model.operating_limits(x, dx)?;
        if limits.is_empty() {
            return Err(Error::Unsupported(
                "requested periodic model-domain contract is absent".into(),
            ));
        }
        if limits.len() > 256 {
            return Err(Error::Budget);
        }
        let mut ids = limits
            .iter()
            .map(|l| l.device_id.clone())
            .collect::<Vec<_>>();
        ids.sort();
        if ids.iter().any(String::is_empty) || ids.windows(2).any(|v| v[0] == v[1]) {
            return Err(Error::InvalidInput(
                "unique nonempty periodic device identities".into(),
            ));
        }
        if let Some(expected) = &expected_ids {
            if expected != &ids {
                return Err(Error::Unsupported(
                    "periodic device-domain provider roster changed".into(),
                ));
            }
        } else {
            expected_ids = Some(ids);
        }
        report.checked_state_samples += 1;
        for limit in limits {
            report.checked_device_samples += 1;
            let extrema = report
                .device_extrema
                .entry(limit.device_id.clone())
                .or_default();
            if let Some(observations) = limit.observations.as_object() {
                for (key, value) in observations {
                    if let Some(value) = value.as_f64() {
                        if !value.is_finite() {
                            return Err(Error::NonFinite);
                        }
                        let range = extrema.entry(key.clone()).or_insert([value, value]);
                        range[0] = range[0].min(value);
                        range[1] = range[1].max(value);
                    }
                }
            }
            if !limit.within_model_domain {
                return Err(Error::AnalysisFailure {
                    stage: "sampled periodic device operating-domain refusal".into(),
                    receipt: serde_json::json!({"partial":report,"device":limit.device_id,
                        "observations":limit.observations}),
                });
            }
        }
        Ok(())
    };
    visit_trajectory_samples(trajectory, &mut |x, dx| check(x, dx, &mut report))?;
    Ok(report)
}

/// Explicit finite-grid derivative convention for domain readers. No model calls.
pub fn visit_trajectory_samples(
    trajectory: &Trajectory,
    visit: &mut impl FnMut(&[f64], &[f64]) -> Result<()>,
) -> Result<()> {
    let n = trajectory.states.first().ok_or(Error::Dimension)?.len();
    if n == 0
        || trajectory.states.len() < 2
        || !trajectory.step_s.is_finite()
        || trajectory.step_s <= 0.
        || !trajectory.start_time_s.is_finite()
    {
        return Err(Error::Dimension);
    }
    for state in trajectory.states.iter().chain(&trajectory.stage_states) {
        if state.len() != n {
            return Err(Error::Dimension);
        }
        finite(state)?;
    }
    if !trajectory.method.is_tr_bdf2() {
        if !trajectory.stage_states.is_empty() {
            return Err(Error::InvalidInput(
                "unexpected stages for single-stage method".into(),
            ));
        }
        let last = trajectory.states.len() - 1;
        for i in 0..=last {
            let x = &trajectory.states;
            let derivative = (0..n)
                .map(|j| {
                    if trajectory.method == IntegrationMethod::BackwardEuler || last == 1 {
                        let at = i.max(1);
                        (x[at][j] - x[at - 1][j]) / trajectory.step_s
                    } else if i == 0 {
                        (3. * (x[1][j] - x[0][j]) - (x[2][j] - x[1][j])) / (2. * trajectory.step_s)
                    } else if i == last {
                        (3. * (x[last][j] - x[last - 1][j]) - (x[last - 1][j] - x[last - 2][j]))
                            / (2. * trajectory.step_s)
                    } else {
                        (x[i + 1][j] - x[i - 1][j]) / (2. * trajectory.step_s)
                    }
                })
                .collect::<Vec<_>>();
            finite(&derivative)?;
            visit(&x[i], &derivative)?;
        }
        return Ok(());
    }
    if trajectory.stage_states.len() + 1 != trajectory.states.len() {
        return Err(Error::Unsupported(
            "actual TR-BDF2 stages are required".into(),
        ));
    }
    let gamma = trbdf2::GAMMA;
    let beta = trbdf2::BETA;
    let r = trbdf2::R;
    let h = trajectory.step_s;
    // Stored x0 is a real sampled state, even when closure makes it close to
    // xN. Do not substitute a supplied pre-projection trial state for it.
    let a = &trajectory.states[0];
    let z = &trajectory.stage_states[0];
    let b = &trajectory.states[1];
    let initial_derivative = a
        .iter()
        .zip(z)
        .zip(b)
        .map(|((a, z), b)| ((z - a) / (gamma * (1. - gamma)) - gamma / (1. - gamma) * (b - a)) / h)
        .collect::<Vec<_>>();
    finite(&initial_derivative)?;
    visit(a, &initial_derivative)?;
    for (index, stage) in trajectory.stage_states.iter().enumerate() {
        let a = &trajectory.states[index];
        let b = &trajectory.states[index + 1];
        let at_stage = a
            .iter()
            .zip(stage)
            .zip(b)
            .map(|((a, z), b)| {
                ((2. * gamma - 1.) / (gamma * (gamma - 1.)) * (z - a)
                    + gamma / (1. - gamma) * (b - a))
                    / h
            })
            .collect::<Vec<_>>();
        let at_endpoint = a
            .iter()
            .zip(stage)
            .zip(b)
            .map(|((a, z), b)| ((b - z) - r * (z - a)) / (beta * h))
            .collect::<Vec<_>>();
        finite(&at_stage)?;
        finite(&at_endpoint)?;
        visit(stage, &at_stage)?;
        visit(b, &at_endpoint)?;
    }
    Ok(())
}

/// Derivative of actual nonuniform accepted samples; no uniform-grid assumption.
pub fn visit_nonuniform_samples(
    times: &[f64],
    states: &[Vec<f64>],
    visit: &mut impl FnMut(usize, &[f64], &[f64]) -> Result<()>,
) -> Result<()> {
    let n = states.first().ok_or(Error::Dimension)?.len();
    if n == 0
        || times.len() != states.len()
        || times.len() < 2
        || times.iter().any(|t| !t.is_finite())
        || times.windows(2).any(|t| t[1] <= t[0])
    {
        return Err(Error::Dimension);
    }
    for state in states {
        if state.len() != n {
            return Err(Error::Dimension);
        }
        finite(state)?;
    }
    for (i, state) in states.iter().enumerate() {
        let derivative = if states.len() == 2 {
            state
                .iter()
                .enumerate()
                .map(|(j, _)| (states[1][j] - states[0][j]) / (times[1] - times[0]))
                .collect::<Vec<_>>()
        } else {
            let a = i.saturating_sub(1).min(states.len() - 3);
            let (u, v, w) = (
                times[i] - times[a],
                times[a + 1] - times[a],
                times[a + 2] - times[a],
            );
            let wy = (2. * u - w) / (v * (v - w));
            let wz = (2. * u - v) / (w * (w - v));
            finite(&[wy, wz])?;
            (0..n)
                .map(|j| {
                    wy * (states[a + 1][j] - states[a][j]) + wz * (states[a + 2][j] - states[a][j])
                })
                .collect::<Vec<_>>()
        };
        finite(&derivative)?;
        visit(i, state, &derivative)?;
    }
    Ok(())
}
