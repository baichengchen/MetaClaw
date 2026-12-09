//! Error-controlled transient integration without changing fixed-grid APIs.
//!
//! Each trial compares one implicit step with two half steps of the explicitly
//! selected method. Only an accepted two-half-step state is committed. Full
//! charge states, rejected work, exact breakpoints and the final horizon remain
//! visible. Local error control is not a global or physical accuracy guarantee.
use crate::periodic::{self, IntegrationMethod, TimeOptions};
use crate::{DaeModel, Error, Result, TimeSource, finite};
use serde::{Deserialize, Serialize};
use std::{cell::Cell, time::Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub time: TimeOptions,
    /// Positive absolute tolerance in each physical state coordinate's unit.
    pub absolute_state_tolerances: Vec<f64>,
    pub relative_tolerance: f64,
    pub initial_step_s: f64,
    pub minimum_step_s: f64,
    pub maximum_step_s: f64,
    /// Strictly increasing interior times. No step crosses a breakpoint.
    pub breakpoints_s: Vec<f64>,
    pub maximum_accepted_steps: usize,
    pub maximum_attempts: usize,
}
impl Options {
    pub fn for_dimension(dimension: usize) -> Self {
        Self {
            time: TimeOptions::default(),
            absolute_state_tolerances: vec![1e-7; dimension],
            relative_tolerance: 1e-5,
            initial_step_s: 1e-3,
            minimum_step_s: 1e-12,
            maximum_step_s: 0.1,
            breakpoints_s: Vec::new(),
            maximum_accepted_steps: 16_384,
            maximum_attempts: 32_768,
        }
    }
    fn validate(&self, n: usize, start: f64, end: f64) -> Result<()> {
        self.time.newton.validate()?;
        if n == 0 || n > 128 || self.absolute_state_tolerances.len() != n {
            return Err(Error::Dimension);
        }
        if self
            .absolute_state_tolerances
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || !self.relative_tolerance.is_finite()
            || !(0. ..1.).contains(&self.relative_tolerance)
            || !self.minimum_step_s.is_finite()
            || self.minimum_step_s <= 0.
            || !self.initial_step_s.is_finite()
            || self.initial_step_s < self.minimum_step_s
            || !self.maximum_step_s.is_finite()
            || self.maximum_step_s < self.initial_step_s
            || !start.is_finite()
            || !end.is_finite()
            || end <= start
            || !(end - start).is_finite()
        {
            return Err(Error::InvalidInput(
                "adaptive interval/tolerances/steps".into(),
            ));
        }
        if self.maximum_accepted_steps == 0
            || self.maximum_accepted_steps > 65_536
            || self.maximum_attempts == 0
            || self.maximum_attempts > 131_072
            || self.maximum_attempts < self.maximum_accepted_steps
            || self.breakpoints_s.len() > 16_384
            || self
                .maximum_accepted_steps
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .and_then(|v| v.checked_mul(n))
                .ok_or(Error::Budget)?
                > 4_194_304
        {
            return Err(Error::Budget);
        }
        let mut previous = start;
        for &t in &self.breakpoints_s {
            if !t.is_finite() || t <= previous || t >= end {
                return Err(Error::InvalidInput("adaptive breakpoint ordering".into()));
            }
            previous = t;
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Point {
    pub time_s: f64,
    pub state: Vec<f64>,
    pub accepted_macro_step: usize,
    pub midpoint: bool,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Cost {
    pub implicit_step_attempts: usize,
    pub successful_implicit_steps: usize,
    pub failed_implicit_steps: usize,
    /// The existing implicit-step error API does not expose failed Newton
    /// iteration totals. They are not invented; model calls include all work.
    pub successful_newton_iterations: usize,
    pub charge_evaluations: usize,
    /// Explicit delta callbacks. Their implementation may use no elementary
    /// charge calls or several; those hidden calls are not invented here.
    pub charge_increment_queries: usize,
    pub current_evaluations: usize,
    pub source_evaluations: usize,
    pub derivative_queries: usize,
    pub complete_wall_s: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trial {
    pub start_time_s: f64,
    pub target_time_s: f64,
    pub accepted: bool,
    pub scaled_error_norm: Option<f64>,
    pub failure: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Solution {
    pub completed: bool,
    pub method: IntegrationMethod,
    pub requested_start_time_s: f64,
    pub requested_end_time_s: f64,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub points: Vec<Point>,
    pub trials: Vec<Trial>,
    pub maximum_accepted_error_norm: f64,
    pub cost: Cost,
}
#[derive(Clone, Debug)]
pub struct Failure {
    pub error: Error,
    pub partial: Box<Solution>,
}

struct CountedModel<'a, M> {
    model: &'a M,
    charge: Cell<usize>,
    current: Cell<usize>,
    derivatives: Cell<usize>,
    increments: Cell<usize>,
}
impl<M: DaeModel> DaeModel for CountedModel<'_, M> {
    fn frequency_jacobian_correction(
        &self,
        f: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        self.model.frequency_jacobian_correction(f)
    }
    fn admit_harmonic_balance(&self) -> Result<()> {
        self.model.admit_harmonic_balance()
    }

    fn linear_state_probes(&self) -> Result<Vec<crate::LinearStateProbe>> {
        self.model.linear_state_probes()
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        self.current.set(self.current.get() + 1);
        self.model.current_with_probes(x, probes, out)
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<crate::JacobianEntries>> {
        self.derivatives.set(self.derivatives.get() + 1);
        self.model.analytic_jacobian_with_probes(x, probes)
    }
    fn dimension(&self) -> usize {
        self.model.dimension()
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.charge.set(self.charge.get() + 1);
        self.model.charge(x, out)
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        // A delta is one explicit model operation; do not invent the number of
        // hidden elementary charge calls used by a specialized implementation.
        self.increments.set(self.increments.get() + 1);
        self.model.charge_increment(from, to, out)
    }
    fn charge_increment_with_witness(
        &self,
        from: &[f64],
        to: &[f64],
        out: &mut [f64],
    ) -> Result<Option<crate::ChargeIncrementWitness>> {
        let result = self.model.charge_increment_with_witness(from, to, out);
        if !matches!(result, Ok(None)) {
            self.increments.set(self.increments.get() + 1);
        }
        result
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.current.set(self.current.get() + 1);
        self.model.current(x, out)
    }
    fn admit_time_domain(&self) -> Result<()> {
        self.model.admit_time_domain()
    }
    fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        self.model.admit_periodic_reference(context)
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        self.model.admit_frequencies(f)
    }
    fn admit_envelope(&self) -> Result<()> {
        self.model.admit_envelope()
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        self.derivatives.set(self.derivatives.get() + 1);
        self.model.analytic_jacobian(x)
    }
}
struct CountedSource<'a, S> {
    source: &'a S,
    calls: Cell<usize>,
}
impl<S: TimeSource> TimeSource for CountedSource<'_, S> {
    fn value(&self, time: f64, out: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        self.source.value(time, out)
    }
}
type AcceptedTrial = (Vec<f64>, Vec<f64>, f64, Option<[periodic::Trajectory; 2]>);
struct StepReadback {
    state: Vec<f64>,
    trajectory: Option<periodic::Trajectory>,
}
// Retention controls only ownership of the existing step result.
#[allow(clippy::too_many_arguments)]
fn step(
    model: &impl DaeModel,
    source: &impl TimeSource,
    x: &[f64],
    start: f64,
    end: f64,
    options: &TimeOptions,
    cost: &mut Cost,
    retain: bool,
) -> Result<StepReadback> {
    cost.implicit_step_attempts += 1;
    match periodic::transient(model, source, x, start, end - start, 1, options) {
        Ok(trajectory) => {
            cost.successful_implicit_steps += 1;
            cost.successful_newton_iterations += trajectory.nonlinear_iterations;
            let state = trajectory.states[1].clone();
            Ok(StepReadback {
                state,
                trajectory: if retain { Some(trajectory) } else { None },
            })
        }
        Err(error) => {
            cost.failed_implicit_steps += 1;
            Err(error)
        }
    }
}
fn error_norm(old: &[f64], full: &[f64], half: &[f64], options: &Options) -> Result<f64> {
    let divisor = match options.time.method {
        IntegrationMethod::Trapezoidal
        | IntegrationMethod::ConstrainedTrapezoidal
        | IntegrationMethod::ConstrainedTrBdf2
        | IntegrationMethod::TrBdf2 => 3.,
        IntegrationMethod::BackwardEuler => 1.,
    };
    let mut norm = 0_f64;
    for i in 0..old.len() {
        let scale = options.time.state_scales.get(i).copied().unwrap_or(1.);
        let denominator = options.absolute_state_tolerances[i] / scale
            + options.relative_tolerance * (old[i].abs() / scale).max(half[i].abs() / scale);
        let value = ((half[i] - full[i]) / scale).abs() / (divisor * denominator);
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        norm = norm.max(value);
    }
    Ok(norm)
}
fn reduction(error: &Error) -> bool {
    matches!(error, Error::NonConverged { .. } | Error::Singular)
}

/// Adaptive full-state integration. A cap or irreducible error returns a
/// failure carrying the last accepted trajectory; it never returns truncated
/// output as a completed solve. Source/model callbacks must be immutable.
pub fn integrate(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start_time_s: f64,
    end_time_s: f64,
    options: &Options,
) -> std::result::Result<Solution, Failure> {
    integrate_with_observer(
        model,
        source,
        initial,
        start_time_s,
        end_time_s,
        options,
        None,
    )
}
/// Caller-owned readback of actual accepted halfstep trajectories only.
pub type AcceptedTrajectoryObserver<'a> = dyn FnMut(&periodic::Trajectory) -> Result<()> + 'a;

#[allow(clippy::too_many_arguments)]
pub fn integrate_with_observer(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start_time_s: f64,
    end_time_s: f64,
    options: &Options,
    mut observer: Option<&mut AcceptedTrajectoryObserver<'_>>,
) -> std::result::Result<Solution, Failure> {
    let started = Instant::now();
    let mut solution = Solution {
        completed: false,
        method: options.time.method,
        requested_start_time_s: start_time_s,
        requested_end_time_s: end_time_s,
        accepted_steps: 0,
        rejected_steps: 0,
        points: Vec::new(),
        trials: Vec::new(),
        maximum_accepted_error_norm: 0.,
        cost: Cost::default(),
    };
    let counted = CountedModel {
        model,
        charge: Cell::new(0),
        current: Cell::new(0),
        derivatives: Cell::new(0),
        increments: Cell::new(0),
    };
    let forcing = CountedSource {
        source,
        calls: Cell::new(0),
    };
    let mut execute = |solution: &mut Solution| -> Result<()> {
        options.validate(model.dimension(), start_time_s, end_time_s)?;
        if initial.len() != model.dimension() {
            return Err(Error::Dimension);
        }
        finite(initial)?;
        model.admit_time_domain()?;
        solution.points.push(Point {
            time_s: start_time_s,
            state: initial.into(),
            accepted_macro_step: 0,
            midpoint: false,
        });
        let mut time = start_time_s;
        let mut state = initial.to_vec();
        let mut h = options.initial_step_s;
        let mut breakpoint = 0;
        while time < end_time_s {
            if solution.trials.len() >= options.maximum_attempts
                || solution.accepted_steps >= options.maximum_accepted_steps
            {
                return Err(Error::Budget);
            }
            if solution
                .points
                .len()
                .checked_add(2)
                .and_then(|v| v.checked_mul(model.dimension()))
                .ok_or(Error::Budget)?
                > options.time.maximum_saved_values
            {
                return Err(Error::Budget);
            }
            let boundary = options
                .breakpoints_s
                .get(breakpoint)
                .copied()
                .unwrap_or(end_time_s);
            let target = (time + h).min(boundary).min(end_time_s);
            let delta = target - time;
            let midpoint = time + 0.5 * delta;
            if !delta.is_finite() || target <= time || midpoint <= time || midpoint >= target {
                return Err(Error::InvalidInput("unrepresentable adaptive step".into()));
            }
            let attempted: Result<AcceptedTrial> = (|| {
                let full = step(
                    &counted,
                    &forcing,
                    &state,
                    time,
                    target,
                    &options.time,
                    &mut solution.cost,
                    false,
                )?;
                let middle = step(
                    &counted,
                    &forcing,
                    &state,
                    time,
                    midpoint,
                    &options.time,
                    &mut solution.cost,
                    observer.is_some(),
                )?;
                let fine = step(
                    &counted,
                    &forcing,
                    &middle.state,
                    midpoint,
                    target,
                    &options.time,
                    &mut solution.cost,
                    observer.is_some(),
                )?;
                let error = error_norm(&state, &full.state, &fine.state, options)?;
                let retained = middle.trajectory.zip(fine.trajectory).map(|(a, b)| [a, b]);
                Ok((middle.state, fine.state, error, retained))
            })();
            let (accepted, error, failure) = match &attempted {
                Ok((_, _, e, _)) => (*e <= 1., Some(*e), None),
                Err(e) => (false, None, Some(e.to_string())),
            };
            solution.trials.push(Trial {
                start_time_s: time,
                target_time_s: target,
                accepted,
                scaled_error_norm: error,
                failure,
            });
            let exponent = match options.time.method {
                IntegrationMethod::Trapezoidal
                | IntegrationMethod::ConstrainedTrapezoidal
                | IntegrationMethod::ConstrainedTrBdf2
                | IntegrationMethod::TrBdf2 => 1. / 3.,
                IntegrationMethod::BackwardEuler => 0.5,
            };
            if let Ok((middle, fine, error, retained)) = attempted {
                if accepted {
                    solution.accepted_steps += 1;
                    solution.maximum_accepted_error_norm =
                        solution.maximum_accepted_error_norm.max(error);
                    solution.points.push(Point {
                        time_s: midpoint,
                        state: middle,
                        accepted_macro_step: solution.accepted_steps,
                        midpoint: true,
                    });
                    solution.points.push(Point {
                        time_s: target,
                        state: fine.clone(),
                        accepted_macro_step: solution.accepted_steps,
                        midpoint: false,
                    });
                    if let Some(reader) = observer.as_deref_mut() {
                        let accepted = retained.as_ref().ok_or(Error::Dimension)?;
                        for trajectory in accepted {
                            reader(trajectory)?;
                        }
                    }
                    state = fine;
                    time = target;
                    if time == boundary && breakpoint < options.breakpoints_s.len() {
                        breakpoint += 1;
                    }
                    let factor = if error == 0. {
                        5.
                    } else {
                        (0.9 * error.powf(-exponent)).clamp(0.2, 5.)
                    };
                    h = (delta * factor).clamp(options.minimum_step_s, options.maximum_step_s);
                    continue;
                }
                solution.rejected_steps += 1;
                let factor = (0.8 * error.powf(-exponent)).clamp(0.1, 0.8);
                h = delta * factor;
            } else if let Err(error) = attempted {
                solution.rejected_steps += 1;
                if !reduction(&error) {
                    return Err(error);
                }
                h = delta * 0.5;
            }
            if h < options.minimum_step_s {
                return Err(Error::NonConverged {
                    stage: "adaptive minimum step exhausted".into(),
                    residual: error.unwrap_or(f64::MAX),
                });
            }
        }
        solution.completed = true;
        Ok(())
    };
    let result = execute(&mut solution);
    solution.cost.charge_evaluations = counted.charge.get();
    solution.cost.charge_increment_queries = counted.increments.get();
    solution.cost.current_evaluations = counted.current.get();
    solution.cost.source_evaluations = forcing.calls.get();
    solution.cost.derivative_queries = counted.derivatives.get();
    solution.cost.complete_wall_s = started.elapsed().as_secs_f64();
    match result {
        Ok(()) => Ok(solution),
        Err(error) => Err(Failure {
            error,
            partial: Box::new(solution),
        }),
    }
}
