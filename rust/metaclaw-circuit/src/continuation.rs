//! Bounded parameter continuation with explicit branch and source provenance.
//!
//! A warm state is only a Newton seed. Each accepted point is freshly solved,
//! admitted and checked against its own source-scaled residual. Rejected work
//! does not advance the seed. A branch label records provenance; it is not a
//! uniqueness, bifurcation or stability proof.
use crate::numerics::{NewtonOptions, norm, solve_newton};
use crate::{DaeModel, Error, Result, finite};
use serde::{Deserialize, Serialize};
use std::{cell::Cell, time::Instant};

pub trait Problem {
    fn dimension(&self) -> usize;
    /// Immutable semantic model-family identity, not a numerical result cache.
    fn family_identity(&self) -> &str;
    fn point_identity(&self, parameter: f64) -> Result<String>;
    fn admit(&self, parameter: f64) -> Result<()>;
    fn residual(&self, parameter: f64, state: &[f64]) -> Result<Vec<f64>>;
    fn residual_reference(&self, parameter: f64) -> Result<Vec<f64>>;
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seed {
    pub family_identity: String,
    pub branch_identity: String,
    pub origin: String,
    pub parameter: f64,
    pub state: Vec<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub newton: NewtonOptions,
    pub state_scales: Vec<f64>,
    pub equation_scales: Vec<f64>,
    pub maximum_parameter_step: f64,
    pub minimum_parameter_step: f64,
    pub maximum_scaled_state_change: f64,
    pub maximum_accepted_points: usize,
    pub maximum_attempts: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            newton: NewtonOptions::default(),
            state_scales: Vec::new(),
            equation_scales: Vec::new(),
            maximum_parameter_step: 1.,
            minimum_parameter_step: 1e-9,
            maximum_scaled_state_change: 1e6,
            maximum_accepted_points: 4096,
            maximum_attempts: 8192,
        }
    }
}
impl Options {
    fn validate(&self, n: usize) -> Result<()> {
        self.newton.validate()?;
        if n == 0
            || n > 256
            || self.maximum_accepted_points == 0
            || self.maximum_accepted_points > 16_384
            || self.maximum_attempts == 0
            || self.maximum_attempts > 32_768
            || self.maximum_attempts < self.maximum_accepted_points
            || self
                .maximum_accepted_points
                .checked_mul(n)
                .ok_or(Error::Budget)?
                > 4_194_304
        {
            return Err(Error::Budget);
        }
        if !self.maximum_parameter_step.is_finite()
            || self.maximum_parameter_step <= 0.
            || !self.minimum_parameter_step.is_finite()
            || self.minimum_parameter_step <= 0.
            || self.minimum_parameter_step > self.maximum_parameter_step
            || !self.maximum_scaled_state_change.is_finite()
            || self.maximum_scaled_state_change <= 0.
        {
            return Err(Error::InvalidInput("continuation step bounds".into()));
        }
        for scales in [&self.state_scales, &self.equation_scales] {
            if !scales.is_empty() && scales.len() != n {
                return Err(Error::Dimension);
            }
            if scales.iter().any(|s| !s.is_finite() || *s <= 0.) {
                return Err(Error::InvalidInput("continuation SI scales".into()));
            }
        }
        Ok(())
    }
    fn state_scale(&self, i: usize) -> f64 {
        self.state_scales.get(i).copied().unwrap_or(1.)
    }
    fn equation_scale(&self, i: usize) -> f64 {
        self.equation_scales.get(i).copied().unwrap_or(1.)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Point {
    pub parameter: f64,
    pub input_identity: String,
    pub seed_identity: String,
    pub branch_identity: String,
    pub requested_index: Option<usize>,
    pub state: Vec<f64>,
    pub scaled_residual_norm: f64,
    pub newton_iterations: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Attempt {
    pub parameter: f64,
    pub input_identity: String,
    pub accepted: bool,
    pub failure: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Solution {
    pub completed: bool,
    pub family_identity: String,
    pub branch_identity: String,
    pub seed_origin: String,
    pub requested_parameters: Vec<f64>,
    /// Includes the freshly qualified initial seed and intermediate bridges.
    pub points: Vec<Point>,
    pub attempts: Vec<Attempt>,
    pub residual_evaluations: usize,
    pub successful_newton_iterations: usize,
    pub complete_wall_s: f64,
}
#[derive(Clone, Debug)]
pub struct Failure {
    pub error: Error,
    pub partial: Box<Solution>,
}

fn identity(problem: &impl Problem, family: &str, parameter: f64) -> Result<String> {
    if problem.family_identity() != family {
        return Err(Error::InvalidInput(
            "continuation model family changed".into(),
        ));
    }
    problem.admit(parameter)?;
    let id = problem.point_identity(parameter)?;
    if id.is_empty() || id.len() > 65_536 {
        return Err(Error::InvalidInput("continuation point identity".into()));
    }
    Ok(id)
}
fn solve_point(
    problem: &impl Problem,
    family: &str,
    parameter: f64,
    expected_id: &str,
    previous: &[f64],
    options: &Options,
    calls: &Cell<usize>,
) -> Result<(Vec<f64>, f64, usize)> {
    if identity(problem, family, parameter)? != expected_id {
        return Err(Error::InvalidInput("continuation input changed".into()));
    }
    let n = problem.dimension();
    let scaled_residual = |z: &[f64]| -> Result<Vec<f64>> {
        calls.set(calls.get() + 1);
        problem.admit(parameter)?;
        let x: Vec<_> = z
            .iter()
            .enumerate()
            .map(|(i, x)| x * options.state_scale(i))
            .collect();
        finite(&x)?;
        let mut r = problem.residual(parameter, &x)?;
        if r.len() != n {
            return Err(Error::Dimension);
        }
        finite(&r)?;
        for (i, v) in r.iter_mut().enumerate() {
            *v /= options.equation_scale(i);
        }
        finite(&r)?;
        Ok(r)
    };
    let guess: Vec<_> = previous
        .iter()
        .enumerate()
        .map(|(i, x)| x / options.state_scale(i))
        .collect();
    let solved = solve_newton(&guess, &options.newton, scaled_residual)?;
    let checked = scaled_residual(&solved.state)?;
    let mut reference = problem.residual_reference(parameter)?;
    if reference.len() != n {
        return Err(Error::Dimension);
    }
    finite(&reference)?;
    for (i, v) in reference.iter_mut().enumerate() {
        *v /= options.equation_scale(i);
    }
    finite(&reference)?;
    let residual = norm(&checked);
    if !residual.is_finite()
        || residual
            > options
                .newton
                .absolute_tolerance
                .max(options.newton.relative_tolerance * norm(&reference))
    {
        return Err(Error::NonConverged {
            stage: "fresh continuation source-scaled residual".into(),
            residual,
        });
    }
    if identity(problem, family, parameter)? != expected_id {
        return Err(Error::InvalidInput(
            "continuation input changed during solve".into(),
        ));
    }
    let x: Vec<_> = solved
        .state
        .iter()
        .enumerate()
        .map(|(i, x)| x * options.state_scale(i))
        .collect();
    finite(&x)?;
    Ok((x, residual, solved.iterations))
}

/// Follow the requested parameter path with accepted-state warm starts.
/// Numerical failure halves the parameter increment within explicit bounds.
/// Domain/identity failure is terminal and preserves prior accepted receipts.
pub fn follow(
    problem: &impl Problem,
    seed: &Seed,
    parameters: &[f64],
    options: &Options,
) -> std::result::Result<Solution, Failure> {
    let started = Instant::now();
    let calls = Cell::new(0);
    let mut result = Solution {
        completed: false,
        family_identity: seed.family_identity.clone(),
        branch_identity: seed.branch_identity.clone(),
        seed_origin: seed.origin.clone(),
        requested_parameters: parameters.into(),
        points: Vec::new(),
        attempts: Vec::new(),
        residual_evaluations: 0,
        successful_newton_iterations: 0,
        complete_wall_s: 0.,
    };
    let execute = |result: &mut Solution| -> Result<()> {
        options.validate(problem.dimension())?;
        finite(parameters)?;
        finite(&seed.state)?;
        if seed.state.len() != problem.dimension() {
            return Err(Error::Dimension);
        }
        if !seed.parameter.is_finite()
            || parameters.is_empty()
            || parameters.len() > 4096
            || seed.family_identity.is_empty()
            || seed.family_identity.len() > 4096
            || seed.branch_identity.is_empty()
            || seed.branch_identity.len() > 4096
            || seed.origin.is_empty()
            || seed.origin.len() > 4096
        {
            return Err(Error::InvalidInput(
                "continuation seed/parameter roster".into(),
            ));
        }
        let first_id = identity(problem, &seed.family_identity, seed.parameter)?;
        let first_solve = solve_point(
            problem,
            &seed.family_identity,
            seed.parameter,
            &first_id,
            &seed.state,
            options,
            &calls,
        );
        let (state, residual, iterations) = match first_solve {
            Ok(solved) => solved,
            Err(error) => {
                result.attempts.push(Attempt {
                    parameter: seed.parameter,
                    input_identity: first_id,
                    accepted: false,
                    failure: Some(error.to_string()),
                });
                return Err(error);
            }
        };
        result.successful_newton_iterations += iterations;
        result.points.push(Point {
            parameter: seed.parameter,
            input_identity: first_id.clone(),
            seed_identity: seed.origin.clone(),
            branch_identity: seed.branch_identity.clone(),
            requested_index: None,
            state,
            scaled_residual_norm: residual,
            newton_iterations: iterations,
        });
        result.attempts.push(Attempt {
            parameter: seed.parameter,
            input_identity: first_id,
            accepted: true,
            failure: None,
        });
        for (requested_index, &target) in parameters.iter().enumerate() {
            let target_identity = identity(problem, &seed.family_identity, target)?;
            let mut increment = options.maximum_parameter_step;
            loop {
                if result.attempts.len() >= options.maximum_attempts
                    || result.points.len() >= options.maximum_accepted_points
                {
                    return Err(Error::Budget);
                }
                let previous = result.points.last().expect("qualified seed");
                let difference = target - previous.parameter;
                if !difference.is_finite() {
                    return Err(Error::NonFinite);
                }
                let parameter = if difference.abs() <= increment {
                    target
                } else {
                    previous.parameter + increment.copysign(difference)
                };
                if difference != 0. && parameter == previous.parameter {
                    return Err(Error::InvalidInput(
                        "unrepresentable continuation step".into(),
                    ));
                }
                let input_identity = if parameter == target {
                    target_identity.clone()
                } else {
                    identity(problem, &seed.family_identity, parameter)?
                };
                let solved = solve_point(
                    problem,
                    &seed.family_identity,
                    parameter,
                    &input_identity,
                    &previous.state,
                    options,
                    &calls,
                )
                .and_then(|(state, residual, iterations)| {
                    let change = norm(
                        &state
                            .iter()
                            .zip(&previous.state)
                            .enumerate()
                            .map(|(i, (a, b))| (a - b) / options.state_scale(i))
                            .collect::<Vec<_>>(),
                    );
                    if change > options.maximum_scaled_state_change {
                        return Err(Error::NonConverged {
                            stage: "continuation state-change guard".into(),
                            residual: change,
                        });
                    }
                    Ok((state, residual, iterations))
                });
                match solved {
                    Ok((state, residual, iterations)) => {
                        let seed_identity = previous.input_identity.clone();
                        result.attempts.push(Attempt {
                            parameter,
                            input_identity: input_identity.clone(),
                            accepted: true,
                            failure: None,
                        });
                        result.successful_newton_iterations += iterations;
                        result.points.push(Point {
                            parameter,
                            input_identity,
                            seed_identity,
                            branch_identity: seed.branch_identity.clone(),
                            requested_index: (parameter == target).then_some(requested_index),
                            state,
                            scaled_residual_norm: residual,
                            newton_iterations: iterations,
                        });
                        if parameter == target {
                            break;
                        }
                        increment = (increment * 1.5).min(options.maximum_parameter_step);
                    }
                    Err(error) => {
                        result.attempts.push(Attempt {
                            parameter,
                            input_identity,
                            accepted: false,
                            failure: Some(error.to_string()),
                        });
                        if !matches!(error, Error::NonConverged { .. } | Error::Singular) {
                            return Err(error);
                        }
                        increment = (parameter - previous.parameter).abs() * 0.5;
                        if increment < options.minimum_parameter_step {
                            return Err(Error::NonConverged {
                                stage: "continuation minimum parameter step exhausted".into(),
                                residual: increment,
                            });
                        }
                    }
                }
            }
        }
        result.completed = true;
        Ok(())
    };
    let outcome = execute(&mut result);
    result.residual_evaluations = calls.get();
    result.complete_wall_s = started.elapsed().as_secs_f64();
    match outcome {
        Ok(()) => Ok(result),
        Err(error) => Err(Failure {
            error,
            partial: Box::new(result),
        }),
    }
}

/// DC bias/source continuation over an unchanged full circuit model.
pub struct DcSourceProblem<'a, M> {
    pub model: &'a M,
    pub family_identity: &'a str,
    pub source_offset: &'a [f64],
    pub source_direction: &'a [f64],
}
impl<M: DaeModel> DcSourceProblem<'_, M> {
    fn source(&self, p: f64) -> Result<Vec<f64>> {
        if self.source_offset.len() != self.model.dimension()
            || self.source_direction.len() != self.model.dimension()
        {
            return Err(Error::Dimension);
        }
        let source: Vec<_> = self
            .source_offset
            .iter()
            .zip(self.source_direction)
            .map(|(a, b)| a + p * b)
            .collect();
        finite(&source)?;
        Ok(source)
    }
}
impl<M: DaeModel> Problem for DcSourceProblem<'_, M> {
    fn dimension(&self) -> usize {
        self.model.dimension()
    }
    fn family_identity(&self) -> &str {
        self.family_identity
    }
    fn point_identity(&self, p: f64) -> Result<String> {
        let source = self.source(p)?;
        serde_json::to_string(
            &serde_json::json!({"family":self.family_identity,"parameter":p,"dc_source":source}),
        )
        .map_err(|_| Error::InvalidInput("DC continuation identity".into()))
    }
    fn admit(&self, p: f64) -> Result<()> {
        if !p.is_finite() {
            return Err(Error::NonFinite);
        }
        self.source(p)?;
        self.model.admit_frequencies(&[0.])
    }
    fn residual(&self, p: f64, state: &[f64]) -> Result<Vec<f64>> {
        if state.len() != self.model.dimension() {
            return Err(Error::Dimension);
        }
        let source = self.source(p)?;
        let mut f = vec![f64::NAN; state.len()];
        self.model.current(state, &mut f)?;
        for (a, b) in f.iter_mut().zip(source) {
            *a -= b;
        }
        finite(&f)?;
        Ok(f)
    }
    fn residual_reference(&self, p: f64) -> Result<Vec<f64>> {
        self.source(p)
    }
}

mod harmonic;
pub use harmonic::{
    HarmonicFailure, HarmonicOptions, HarmonicPoint, HarmonicSolution, SourcePolicy,
    harmonic_source, harmonic_sweep,
};
