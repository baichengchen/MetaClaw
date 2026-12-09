//! Bounded automatic harmonic-order and AFT-density qualification.
//!
//! AFT is refined at a fixed order before comparing that order with a coarser
//! independently AFT-qualified result. Newly added harmonics count in the
//! Parseval indicator and remain free unknowns. This controller uses the
//! existing dense reference HB limits; indicators are not physical error bounds.
use crate::numerics::norm;
use crate::{DaeModel, Error, Result, hb};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub solver: hb::Options,
    pub initial_orders: Vec<usize>,
    pub maximum_orders: Vec<usize>,
    pub initial_oversample: usize,
    pub maximum_oversample: usize,
    pub aft_relative_tolerance: f64,
    pub harmonic_relative_tolerance: f64,
    pub consecutive_confirmations: usize,
    pub maximum_solves: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Resolution {
    pub lattice: hb::Lattice,
    pub spectrum: hb::Spectrum,
    pub fresh_residual_norm: f64,
    pub aft_indicator: Option<f64>,
    pub harmonic_indicator: Option<f64>,
    pub aft_qualified: bool,
    pub newton_iterations: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Solution {
    pub completed: bool,
    pub indicators_converged: bool,
    pub global_or_physical_error_bound_established: bool,
    pub trace: Vec<Resolution>,
    /// Present only after both refinement predicates pass.
    pub accepted_lattice: Option<hb::Lattice>,
    pub accepted_spectrum: Option<hb::Spectrum>,
    pub total_successful_newton_iterations: usize,
    pub complete_wall_s: f64,
}
#[derive(Clone, Debug)]
pub struct Failure {
    pub error: Error,
    pub partial: Box<Solution>,
}
fn validate(options: &Options, source_lattice: &hb::Lattice) -> Result<()> {
    options.solver.newton.validate()?;
    let tones = source_lattice.orders.len();
    if options.initial_orders.len() != tones || options.maximum_orders.len() != tones {
        return Err(Error::Dimension);
    }
    if options
        .initial_orders
        .iter()
        .zip(&source_lattice.orders)
        .any(|(a, b)| a < b)
        || options
            .initial_orders
            .iter()
            .zip(&options.maximum_orders)
            .any(|(a, b)| a > b)
        || options.initial_oversample == 0
        || options.maximum_oversample > 16
        || options.initial_oversample > options.maximum_oversample
        || !(1..=4).contains(&options.consecutive_confirmations)
        || !(1..=128).contains(&options.maximum_solves)
        || !options.aft_relative_tolerance.is_finite()
        || options.aft_relative_tolerance <= 0.
        || !options.harmonic_relative_tolerance.is_finite()
        || options.harmonic_relative_tolerance <= 0.
    {
        return Err(Error::InvalidInput(
            "harmonic/AFT refinement controls".into(),
        ));
    }
    Ok(())
}
/// Exact-mode embedding, with absent new unknowns initialized at zero only.
/// They are subsequently solved with every nonlinear cross-mode coupling.
pub fn embed(
    old_lattice: &hb::Lattice,
    old: &hb::Spectrum,
    new_lattice: &hb::Lattice,
) -> Result<hb::Spectrum> {
    if old_lattice.fundamentals_hz != new_lattice.fundamentals_hz {
        return Err(Error::InvalidInput(
            "refinement changed fundamental frequencies".into(),
        ));
    }
    let zero = vec![0; old_lattice.orders.len()];
    old.get(old_lattice, 0, &zero)?;
    let old_modes = old_lattice.modes()?;
    let new_modes = new_lattice.modes()?;
    let mut next = hb::Spectrum::zeros(old.dimension, new_lattice)?;
    for (k, mode) in new_modes.iter().enumerate() {
        if let Some(previous) = old_modes.iter().position(|a| a == mode) {
            for state in 0..old.dimension {
                next.coefficients[state * new_modes.len() + k] =
                    old.coefficients[state * old_modes.len() + previous];
            }
        }
    }
    next.get(new_lattice, 0, &zero)?;
    Ok(next)
}
/// Run the bounded refinement ladder. Exhausting a cap retains the trace but
/// never exposes `accepted_spectrum` or claims convergence.
pub fn solve(
    model: &impl DaeModel,
    source_lattice: &hb::Lattice,
    source: &hb::Spectrum,
    options: &Options,
) -> std::result::Result<Solution, Failure> {
    let started = Instant::now();
    let mut output = Solution {
        completed: false,
        indicators_converged: false,
        global_or_physical_error_bound_established: false,
        trace: Vec::new(),
        accepted_lattice: None,
        accepted_spectrum: None,
        total_successful_newton_iterations: 0,
        complete_wall_s: 0.,
    };
    let execute = |output: &mut Solution| -> Result<()> {
        validate(options, source_lattice)?;
        let mut orders = options.initial_orders.clone();
        let mut previous_order: Option<(hb::Lattice, hb::Spectrum)> = None;
        let mut warm: Option<(hb::Lattice, hb::Spectrum)> = None;
        let mut order_streak = 0;
        loop {
            let mut oversample = options.initial_oversample;
            let mut previous_aft: Option<(hb::Lattice, hb::Spectrum)> = None;
            let mut aft_streak = 0;
            let (qualified_lattice, qualified_spectrum) = loop {
                if output.trace.len() >= options.maximum_solves {
                    return Err(Error::Budget);
                }
                let lattice = hb::Lattice::new(
                    source_lattice.fundamentals_hz.clone(),
                    orders.clone(),
                    oversample,
                )?;
                let frequencies = lattice.frequencies_hz()?;
                model.admit_harmonic_balance()?;
                model.admit_frequencies(&frequencies)?;
                let drive = embed(source_lattice, source, &lattice)?;
                let initial = warm
                    .as_ref()
                    .map(|(old, state)| embed(old, state, &lattice))
                    .transpose()?;
                let solved = hb::solve(model, &lattice, &drive, &options.solver, initial.as_ref())?;
                let checked = hb::residual(model, &lattice, &drive, &solved.spectrum)?;
                let residual = norm(&checked);
                let source_norm = drive
                    .coefficients
                    .iter()
                    .fold(0_f64, |n, z| n.hypot(z.re).hypot(z.im));
                if !residual.is_finite()
                    || residual
                        > options
                            .solver
                            .newton
                            .absolute_tolerance
                            .max(options.solver.newton.relative_tolerance * source_norm)
                {
                    return Err(Error::NonConverged {
                        stage: "fresh adaptive harmonic residual".into(),
                        residual,
                    });
                }
                let aft_indicator = previous_aft
                    .as_ref()
                    .map(|(old, state)| {
                        hb::refinement_error(old, state, &lattice, &solved.spectrum)
                    })
                    .transpose()?;
                if let Some(error) = aft_indicator {
                    if error <= options.aft_relative_tolerance {
                        aft_streak += 1;
                    } else {
                        aft_streak = 0;
                    }
                }
                let aft_qualified = aft_streak >= options.consecutive_confirmations;
                output.total_successful_newton_iterations += solved.newton_iterations;
                output.trace.push(Resolution {
                    lattice: lattice.clone(),
                    spectrum: solved.spectrum.clone(),
                    fresh_residual_norm: residual,
                    aft_indicator,
                    harmonic_indicator: None,
                    aft_qualified,
                    newton_iterations: solved.newton_iterations,
                });
                warm = Some((lattice.clone(), solved.spectrum.clone()));
                if aft_qualified {
                    break (lattice, solved.spectrum);
                }
                if oversample == options.maximum_oversample {
                    return Err(Error::NonConverged {
                        stage: "AFT density cap before consecutive plateau".into(),
                        residual: aft_indicator.unwrap_or(f64::MAX),
                    });
                }
                previous_aft = Some((lattice, solved.spectrum));
                oversample = oversample.saturating_mul(2).min(options.maximum_oversample);
            };
            let order_indicator = previous_order
                .as_ref()
                .map(|(old, state)| {
                    hb::refinement_error(old, state, &qualified_lattice, &qualified_spectrum)
                })
                .transpose()?;
            if let Some(error) = order_indicator {
                if error <= options.harmonic_relative_tolerance {
                    order_streak += 1;
                } else {
                    order_streak = 0;
                }
            }
            output
                .trace
                .last_mut()
                .expect("qualified solve")
                .harmonic_indicator = order_indicator;
            if order_streak >= options.consecutive_confirmations {
                output.completed = true;
                output.indicators_converged = true;
                output.accepted_lattice = Some(qualified_lattice);
                output.accepted_spectrum = Some(qualified_spectrum);
                return Ok(());
            }
            let next: Vec<_> = orders
                .iter()
                .zip(&options.maximum_orders)
                .map(|(k, maximum)| (2 * k + 1).min(*maximum))
                .collect();
            if next == orders {
                return Err(Error::NonConverged {
                    stage: "harmonic order cap before consecutive plateau".into(),
                    residual: order_indicator.unwrap_or(f64::MAX),
                });
            }
            previous_order = Some((qualified_lattice, qualified_spectrum));
            orders = next;
        }
    };
    let result = execute(&mut output);
    output.complete_wall_s = started.elapsed().as_secs_f64();
    match result {
        Ok(()) => Ok(output),
        Err(error) => Err(Failure {
            error,
            partial: Box::new(output),
        }),
    }
}
