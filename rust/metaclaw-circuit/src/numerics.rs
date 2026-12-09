//! Dense bounded Newton reference with fresh-residual acceptance and damping.
use crate::{Error, Result, finite};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
pub mod diagnostics;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NewtonOptions {
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub max_iterations: usize,
    pub max_backtracks: usize,
    pub difference_step: f64,
}
impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            absolute_tolerance: 1e-11,
            relative_tolerance: 1e-9,
            max_iterations: 40,
            max_backtracks: 20,
            difference_step: 1e-6,
        }
    }
}
impl NewtonOptions {
    pub fn validate(&self) -> Result<()> {
        if !self.absolute_tolerance.is_finite()
            || self.absolute_tolerance <= 0.
            || !self.relative_tolerance.is_finite()
            || !(0. ..1.).contains(&self.relative_tolerance)
            || !(1..=200).contains(&self.max_iterations)
            || !(1..=40).contains(&self.max_backtracks)
            || !self.difference_step.is_finite()
            || !(1e-10..=1e-2).contains(&self.difference_step)
        {
            return Err(Error::InvalidInput("Newton controls".into()));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonSolution {
    pub state: Vec<f64>,
    pub residual_norm: f64,
    pub iterations: usize,
}

pub fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0., |s, &v| s.hypot(v))
}

pub fn jacobian(
    state: &[f64],
    step: f64,
    function: impl Fn(&[f64]) -> Result<Vec<f64>>,
) -> Result<DMatrix<f64>> {
    finite(state)?;
    if state.is_empty() || state.len() > 1024 || !step.is_finite() || step <= 0. {
        return Err(Error::Budget);
    }
    let base = function(state)?;
    finite(&base)?;
    if base.is_empty() || base.len() > 1024 {
        return Err(Error::Dimension);
    }
    let mut j = DMatrix::zeros(base.len(), state.len());
    let mut plus = state.to_vec();
    let mut minus = state.to_vec();
    for col in 0..state.len() {
        let h = step * state[col].abs().max(1.);
        plus[col] = state[col] + h;
        minus[col] = state[col] - h;
        let a = function(&plus)?;
        let b = function(&minus)?;
        if a.len() != base.len() || b.len() != base.len() {
            return Err(Error::Dimension);
        }
        finite(&a)?;
        finite(&b)?;
        for row in 0..base.len() {
            j[(row, col)] = (a[row] - b[row]) / (plus[col] - minus[col]);
        }
        plus[col] = state[col];
        minus[col] = state[col];
    }
    finite(j.as_slice())?;
    Ok(j)
}

pub fn solve_newton(
    initial: &[f64],
    options: &NewtonOptions,
    residual: impl Fn(&[f64]) -> Result<Vec<f64>>,
) -> Result<NewtonSolution> {
    solve_newton_with_jacobian(initial, options, &residual, |x| {
        jacobian(x, options.difference_step, &residual)
    })
}
/// The supplied Jacobian must differentiate the actual residual, with the same
/// row/state scales. Fresh residual acceptance and damping remain unchanged.
pub fn solve_newton_with_jacobian(
    initial: &[f64],
    options: &NewtonOptions,
    residual: impl Fn(&[f64]) -> Result<Vec<f64>>,
    supplied: impl Fn(&[f64]) -> Result<DMatrix<f64>>,
) -> Result<NewtonSolution> {
    solve_newton_with_jacobian_diagnostics(initial, options, residual, supplied, None)
}
/// Explicit observation of the same Newton work; ordinary APIs select None.
pub fn solve_newton_with_jacobian_observed(
    initial: &[f64],
    options: &NewtonOptions,
    residual: impl Fn(&[f64]) -> Result<Vec<f64>>,
    supplied: impl Fn(&[f64]) -> Result<DMatrix<f64>>,
    session: &diagnostics::DiagnosticSession,
) -> Result<NewtonSolution> {
    solve_newton_with_jacobian_diagnostics(initial, options, residual, supplied, Some(session))
}
pub(crate) fn solve_newton_with_jacobian_diagnostics(
    initial: &[f64],
    options: &NewtonOptions,
    residual: impl Fn(&[f64]) -> Result<Vec<f64>>,
    supplied: impl Fn(&[f64]) -> Result<DMatrix<f64>>,
    session: Option<&diagnostics::DiagnosticSession>,
) -> Result<NewtonSolution> {
    solve_newton_with_step_diagnostics(
        initial,
        options,
        residual,
        |x, rhs| {
            let j = supplied(x)?;
            if j.nrows() != x.len() || j.ncols() != x.len() {
                return Err(Error::Dimension);
            }
            finite(j.as_slice())?;
            let out = j
                .lu()
                .solve(&DVector::from_column_slice(rhs))
                .ok_or(Error::Singular)?;
            Ok(out.as_slice().to_vec())
        },
        session,
    )
}
pub struct SparseNewtonSolution {
    pub solution: NewtonSolution,
    pub symbolic_analyses: usize,
    pub numeric_factorizations: usize,
    pub solver_identity: &'static str,
}
/// Optional true sparse Newton. The graph is analyzed once and every numerical
/// Jacobian is freshly factored. Changed coordinates refuse; no dense fallback.
pub fn solve_newton_sparse(
    initial: &[f64],
    options: &NewtonOptions,
    residual: impl Fn(&[f64]) -> Result<Vec<f64>>,
    supplied: impl Fn(&[f64]) -> Result<Vec<(usize, usize, f64)>>,
) -> Result<SparseNewtonSolution> {
    let symbolic = std::cell::RefCell::new(None::<crate::sparse::SymbolicAnalysis>);
    let solution = solve_newton_with_step(initial, options, residual, |x, rhs| {
        let real = supplied(x)?;
        let entries = real
            .iter()
            .map(|&(r, c, v)| (r, c, num_complex::Complex64::new(v, 0.)))
            .collect::<Vec<_>>();
        let mut owner = symbolic.borrow_mut();
        if owner.is_none() {
            *owner = Some(crate::sparse::SymbolicAnalysis::analyze(
                x.len(),
                &real.iter().map(|&(r, c, _)| (r, c)).collect::<Vec<_>>(),
            )?);
        }
        let factor = owner
            .as_mut()
            .expect("symbolic owner")
            .factorize(&entries)?;
        let solved = factor.solve(
            &rhs.iter()
                .map(|&v| num_complex::Complex64::new(v, 0.))
                .collect::<Vec<_>>(),
        )?;
        if solved.iter().any(|v| v.im != 0.) {
            return Err(Error::NonFinite);
        }
        Ok(solved.iter().map(|v| v.re).collect())
    })?;
    let owner = symbolic.into_inner();
    Ok(SparseNewtonSolution {
        solution,
        symbolic_analyses: owner.as_ref().map_or(0, |s| s.analysis_count),
        numeric_factorizations: owner.as_ref().map_or(0, |s| s.factorization_count),
        solver_identity: crate::sparse::SOLVER_ID,
    })
}
pub(crate) fn solve_newton_with_step(
    initial: &[f64],
    options: &NewtonOptions,
    residual: impl Fn(&[f64]) -> Result<Vec<f64>>,
    linear_step: impl Fn(&[f64], &[f64]) -> Result<Vec<f64>>,
) -> Result<NewtonSolution> {
    solve_newton_with_step_diagnostics(initial, options, residual, linear_step, None)
}
fn solve_newton_with_step_diagnostics(
    initial: &[f64],
    options: &NewtonOptions,
    residual: impl Fn(&[f64]) -> Result<Vec<f64>>,
    linear_step: impl Fn(&[f64], &[f64]) -> Result<Vec<f64>>,
    session: Option<&diagnostics::DiagnosticSession>,
) -> Result<NewtonSolution> {
    let frame = session.map(|s| s.enter(initial));
    let outcome = (|| -> Result<NewtonSolution> {
        if let Some(f) = &frame {
            f.location("controls_or_initial_state");
        }
        options.validate()?;
        finite(initial)?;
        if initial.is_empty() || initial.len() > 1024 {
            return Err(Error::Budget);
        }
        let mut state = initial.to_vec();
        if let Some(f) = &frame {
            f.location("initial_residual");
        }
        let mut r = residual(&state)?;
        if r.len() != state.len() {
            return Err(Error::Dimension);
        }
        finite(&r)?;
        // Relative tolerance is frozen against the first residual, never the
        // changing iterate. Equation/state scaling belongs to the model contract.
        let threshold = options
            .absolute_tolerance
            .max(options.relative_tolerance * norm(&r));
        for iteration in 0..=options.max_iterations {
            let current = norm(&r);
            if let Some(f) = &frame {
                f.current(iteration, &state, &r, current, threshold);
            }
            if current <= threshold {
                if let Some(f) = &frame {
                    f.location("fresh_residual");
                }
                let checked = residual(&state)?;
                finite(&checked)?;
                if checked.len() != state.len() || norm(&checked) > threshold {
                    return Err(Error::NonConverged {
                        stage: "fresh Newton residual".into(),
                        residual: norm(&checked),
                    });
                }
                return Ok(NewtonSolution {
                    state,
                    residual_norm: norm(&checked),
                    iterations: iteration,
                });
            }
            if iteration == options.max_iterations {
                break;
            }
            if let Some(f) = &frame {
                f.location("linearization");
            }
            let direction = linear_step(&state, &r.iter().map(|v| -v).collect::<Vec<_>>())?;
            if let Some(f) = &frame {
                f.direction(&direction);
            }
            if direction.len() != state.len() {
                return Err(Error::Dimension);
            }
            finite(&direction)?;
            let mut accepted = None;
            let mut damping = 1.;
            for _ in 0..options.max_backtracks {
                let candidate: Vec<_> = state
                    .iter()
                    .zip(direction.iter())
                    .map(|(x, d)| x + damping * d)
                    .collect();
                if let Some(f) = &frame {
                    f.location("trial_residual");
                    f.trial_begin();
                }
                match residual(&candidate) {
                    Ok(next) => {
                        if next.len() != state.len() {
                            if let Some(f) = &frame {
                                f.trial(
                                    damping,
                                    None,
                                    diagnostics::TrialKind::WrongDimension,
                                    Some(&Error::Dimension),
                                );
                            }
                            return Err(Error::Dimension);
                        }
                        if next.iter().all(|v| v.is_finite()) {
                            let next_norm = norm(&next);
                            if next_norm <= (1. - 1e-4 * damping) * current {
                                if let Some(f) = &frame {
                                    f.trial(
                                        damping,
                                        Some(next_norm),
                                        diagnostics::TrialKind::Accepted,
                                        None,
                                    );
                                }
                                accepted = Some((candidate, next));
                                break;
                            }
                            if let Some(f) = &frame {
                                f.trial(
                                    damping,
                                    Some(next_norm),
                                    diagnostics::TrialKind::InsufficientDecrease,
                                    None,
                                );
                            }
                        } else if let Some(f) = &frame {
                            f.trial(
                                damping,
                                None,
                                diagnostics::TrialKind::NonfiniteResidual,
                                None,
                            );
                        }
                    }
                    Err(error) => {
                        if let Some(f) = &frame {
                            f.trial(
                                damping,
                                None,
                                diagnostics::TrialKind::ReturnedError,
                                Some(&error),
                            );
                        }
                    }
                }
                damping *= 0.5;
            }
            let Some((next, next_r)) = accepted else {
                if let Some(f) = &frame {
                    f.location("line_search_exhausted");
                }
                return Err(Error::NonConverged {
                    stage: "Newton line search".into(),
                    residual: current,
                });
            };
            state = next;
            r = next_r;
        }
        if let Some(f) = &frame {
            f.location("iteration_limit");
        }
        Err(Error::NonConverged {
            stage: "Newton iteration limit".into(),
            residual: norm(&r),
        })
    })();
    if let Some(f) = &frame {
        f.finish(outcome.as_ref().err());
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn converges_with_true_residual_and_rejects_singular_equation() {
        let s = solve_newton(&[0.1], &NewtonOptions::default(), |x| {
            Ok(vec![x[0] * x[0] - 2.])
        })
        .unwrap();
        assert!((s.state[0] - 2f64.sqrt()).abs() < 1e-9);
        assert!(solve_newton(&[0.], &NewtonOptions::default(), |_| Ok(vec![1.])).is_err());
    }
    #[test]
    fn invalid_or_nonfinite_models_never_return_a_state() {
        assert!(solve_newton(&[f64::NAN], &NewtonOptions::default(), |x| Ok(x.into())).is_err());
        assert!(
            solve_newton(&[1.], &NewtonOptions::default(), |_| Ok(vec![
                f64::INFINITY
            ]))
            .is_err()
        );
    }
}
