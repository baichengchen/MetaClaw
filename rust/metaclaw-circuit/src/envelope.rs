//! Two-time circuit envelope on fixed carrier Fourier coordinates.
//!
//! For each slow step this solves DFT[(q(Xnew)-q(Xold))/dTau] +
//! j*k.omega*DFT[q(Xnew)] + DFT[f(Xnew)] = Snew. Nonlinear charge
//! and current use HB's actual oversampled torus; this is not an IQ display
//! of a carrier-resolved transient. Slow integration is first-order backward
//! Euler and requires a slow-step refinement check for any accuracy claim.
//!
//! Carriers and retained harmonics remain stationary. Source samples specify
//! values at slow endpoints, using implicit hold per step. A sampled jump is
//! permitted only under the explicit source-change limit; it still needs
//! steps fine enough to resolve the resulting envelope. No modulation-band,
//! RF-standard, model-validity or EVM qualification is inferred from sampling.
use crate::{
    DaeModel, Error, Result,
    hb::{self, EnvelopeStepper, HarmonicSource, Lattice, Spectrum},
    numerics::NewtonOptions,
};
use serde::{Deserialize, Serialize};
mod bandlimited;
pub use bandlimited::{
    BandlimitedDrive, BandlimitedOptions, BandlimitedReport, SlowTerm, solve_bandlimited,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub initial_hb: hb::Options,
    pub newton: NewtonOptions,
    pub maximum_slow_step_s: f64,
    /// Bound on packed-source change divided by the maximum source norm over
    /// the complete declared sequence. Zero-to-nonzero jumps require 1.
    pub maximum_relative_source_step: f64,
    pub maximum_steps: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            initial_hb: hb::Options::default(),
            newton: NewtonOptions::default(),
            maximum_slow_step_s: 1.,
            maximum_relative_source_step: 0.25,
            maximum_steps: 512,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourcePoint {
    /// Strictly increasing slow time since the initial stationary HB state.
    pub time_s: f64,
    pub source: HarmonicSource,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Point {
    pub time_s: f64,
    pub spectrum: Spectrum,
    pub residual_norm: f64,
    pub newton_iterations: usize,
    pub source_change_relative: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Solution {
    pub initial_hb: hb::Solution,
    pub points: Vec<Point>,
    pub stationary_carrier_frequencies_hz: Vec<f64>,
    pub slow_derivative_order: usize,
    pub nonlinear_samples_per_slow_step: usize,
}

/// Start from a freshly converged HB state and integrate the declared source
/// sequence. Invalid future points refuse before any envelope solve begins.
pub fn solve(
    model: &impl DaeModel,
    lattice: &Lattice,
    initial_source: &HarmonicSource,
    sequence: &[SourcePoint],
    options: &Options,
) -> Result<Solution> {
    solve_with_initial(model, lattice, initial_source, sequence, options, None)
}
/// Optional complete harmonic initial guess; the default entry forwards None.
pub fn solve_with_initial(
    model: &impl DaeModel,
    lattice: &Lattice,
    initial_source: &HarmonicSource,
    sequence: &[SourcePoint],
    options: &Options,
    initial: Option<&Spectrum>,
) -> Result<Solution> {
    if sequence
        .len()
        .checked_mul(initial_source.coefficients.len())
        .ok_or(Error::Budget)?
        > 4_194_304
    {
        return Err(Error::Budget);
    }
    model.admit_envelope()?;
    model.admit_frequencies(&lattice.frequencies_hz()?)?;
    options.newton.validate()?;
    options.initial_hb.newton.validate()?;
    if !options.maximum_slow_step_s.is_finite()
        || options.maximum_slow_step_s <= 0.
        || !options.maximum_relative_source_step.is_finite()
        || !(0. ..=1.).contains(&options.maximum_relative_source_step)
        || options.maximum_relative_source_step == 0.
        || options.maximum_steps == 0
        || options.maximum_steps > 4096
        || sequence.is_empty()
        || sequence.len() > options.maximum_steps
    {
        return Err(Error::InvalidInput("envelope step/source limits".into()));
    }
    let stepper = EnvelopeStepper::new(lattice)?;
    let mut scale = stepper.norm(initial_source)?;
    if initial_source.dimension != model.dimension() {
        return Err(Error::Dimension);
    }
    let mut previous_time = 0.;
    for point in sequence {
        if point.source.dimension != model.dimension() {
            return Err(Error::Dimension);
        }
        scale = scale.max(stepper.norm(&point.source)?);
        let dt = point.time_s - previous_time;
        if !point.time_s.is_finite()
            || !dt.is_finite()
            || dt <= 0.
            || dt > options.maximum_slow_step_s
        {
            return Err(Error::InvalidInput(
                "envelope times must increase within the slow-step limit".into(),
            ));
        }
        previous_time = point.time_s;
    }
    let mut changes = Vec::with_capacity(sequence.len());
    let mut previous_source = initial_source;
    for point in sequence {
        let difference = stepper.difference_norm(previous_source, &point.source)?;
        let change = if scale == 0. { 0. } else { difference / scale };
        if change > options.maximum_relative_source_step {
            return Err(Error::InvalidInput(
                "source change exceeds the declared envelope-step limit".into(),
            ));
        }
        changes.push(change);
        previous_source = &point.source;
    }
    let initial_hb = hb::solve(model, lattice, initial_source, &options.initial_hb, initial)?;
    let mut points: Vec<Point> = Vec::with_capacity(sequence.len());
    // Keep the current state separate from stored outputs to avoid references
    // invalidated by Vec growth and to retain a simple immutable result API.
    let mut state = initial_hb.spectrum.clone();
    previous_time = 0.;
    for (point, change) in sequence.iter().zip(changes) {
        let (next, residual_norm, newton_iterations) = stepper.step(
            model,
            &point.source,
            &state,
            point.time_s - previous_time,
            &options.newton,
        )?;
        points.push(Point {
            time_s: point.time_s,
            spectrum: next.clone(),
            residual_norm,
            newton_iterations,
            source_change_relative: change,
        });
        state = next;
        previous_time = point.time_s;
    }
    Ok(Solution {
        initial_hb,
        points,
        stationary_carrier_frequencies_hz: lattice.fundamentals_hz.clone(),
        slow_derivative_order: 1,
        nonlinear_samples_per_slow_step: lattice.nonlinear_sample_count()?,
    })
}

/// Explicit FFT/Newton–Krylov envelope options; the ordinary solve keeps its
/// original dense/direct solver and admission limits.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceleratedOptions {
    pub harmonic_balance: hb::AcceleratedOptions,
    pub maximum_slow_step_s: f64,
    pub maximum_relative_source_step: f64,
    pub maximum_steps: usize,
}
impl Default for AcceleratedOptions {
    fn default() -> Self {
        Self {
            harmonic_balance: hb::AcceleratedOptions::default(),
            maximum_slow_step_s: 1.,
            maximum_relative_source_step: 0.25,
            maximum_steps: 512,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcceleratedReport {
    pub initial_hb: hb::AcceleratedReport,
    /// Accepted points only, including those completed before a later failure.
    pub points: Vec<Point>,
    pub completed: bool,
    pub failure: Option<String>,
    pub failed_time_s: Option<f64>,
    pub stationary_carrier_frequencies_hz: Vec<f64>,
    pub slow_derivative_order: usize,
    pub nonlinear_samples_per_slow_step: usize,
    /// Slow stepping work; initial stationary HB work is reported separately.
    pub statistics: hb::AcceleratedStatistics,
}

/// Genuine implicit slow-envelope integration with the same fixed-carrier
/// assumptions as solve. Invalid future inputs refuse before any model work;
/// a numerical failure preserves completed points without a replacement state.
pub fn solve_accelerated(
    model: &impl DaeModel,
    lattice: &Lattice,
    initial_source: &HarmonicSource,
    sequence: &[SourcePoint],
    options: &AcceleratedOptions,
) -> Result<AcceleratedReport> {
    solve_accelerated_with_initial(model, lattice, initial_source, sequence, options, None)
}
/// Seed the freshly solved initial HB with a full model-coordinate spectrum.
/// The seed never substitutes for nonlinear equation convergence.
pub fn solve_accelerated_with_initial(
    model: &impl DaeModel,
    lattice: &Lattice,
    initial_source: &HarmonicSource,
    sequence: &[SourcePoint],
    options: &AcceleratedOptions,
    initial: Option<&Spectrum>,
) -> Result<AcceleratedReport> {
    if sequence
        .len()
        .checked_mul(initial_source.coefficients.len())
        .ok_or(Error::Budget)?
        > 4_194_304
    {
        return Err(Error::Budget);
    }
    model.admit_envelope()?;
    model.admit_frequencies(&lattice.frequencies_accelerated(&options.harmonic_balance.limits)?)?;
    if !options.maximum_slow_step_s.is_finite()
        || options.maximum_slow_step_s <= 0.
        || !options.maximum_relative_source_step.is_finite()
        || !(0. ..=1.).contains(&options.maximum_relative_source_step)
        || options.maximum_relative_source_step == 0.
        || options.maximum_steps == 0
        || options.maximum_steps > 4096
        || sequence.is_empty()
        || sequence.len() > options.maximum_steps
    {
        return Err(Error::InvalidInput(
            "accelerated envelope step/source limits".into(),
        ));
    }
    let stepper = hb::AcceleratedEnvelopeStepper::new(model, lattice, &options.harmonic_balance)?;
    if initial_source.dimension != model.dimension() {
        return Err(Error::Dimension);
    }
    let mut scale = stepper.norm(initial_source)?;
    let mut previous_time = 0.;
    for point in sequence {
        if point.source.dimension != model.dimension() {
            return Err(Error::Dimension);
        }
        scale = scale.max(stepper.norm(&point.source)?);
        let dt = point.time_s - previous_time;
        if !point.time_s.is_finite()
            || !dt.is_finite()
            || dt <= 0.
            || dt > options.maximum_slow_step_s
        {
            return Err(Error::InvalidInput(
                "envelope times must increase within the slow-step limit".into(),
            ));
        }
        previous_time = point.time_s;
    }
    let mut changes = Vec::with_capacity(sequence.len());
    let mut previous_source = initial_source;
    for point in sequence {
        let difference = stepper.difference_norm(previous_source, &point.source)?;
        let change = if scale == 0. { 0. } else { difference / scale };
        if change > options.maximum_relative_source_step {
            return Err(Error::InvalidInput(
                "source change exceeds the declared envelope-step limit".into(),
            ));
        }
        changes.push(change);
        previous_source = &point.source;
    }
    let initial_hb = hb::solve_accelerated(
        model,
        lattice,
        initial_source,
        &options.harmonic_balance,
        initial,
    )?;
    let initial_spectrum = initial_hb.solution.as_ref().map(|s| s.spectrum.clone());
    let mut report = AcceleratedReport {
        failure: initial_hb.failure.clone(),
        failed_time_s: if initial_spectrum.is_none() {
            Some(0.)
        } else {
            None
        },
        initial_hb,
        points: Vec::with_capacity(sequence.len()),
        completed: false,
        stationary_carrier_frequencies_hz: lattice.fundamentals_hz.clone(),
        slow_derivative_order: 1,
        nonlinear_samples_per_slow_step: stepper.samples(),
        statistics: stepper.statistics(),
    };
    let Some(mut state) = initial_spectrum else {
        return Ok(report);
    };
    previous_time = 0.;
    for (point, change) in sequence.iter().zip(changes) {
        match stepper.step(model, &point.source, &state, point.time_s - previous_time) {
            Ok((next, residual_norm, newton_iterations)) => {
                report.points.push(Point {
                    time_s: point.time_s,
                    spectrum: next.clone(),
                    residual_norm,
                    newton_iterations,
                    source_change_relative: change,
                });
                state = next;
                previous_time = point.time_s;
            }
            Err(error) => {
                report.failure = Some(error.to_string());
                report.failed_time_s = Some(point.time_s);
                report.statistics = stepper.statistics();
                return Ok(report);
            }
        }
    }
    report.completed = true;
    report.statistics = stepper.statistics();
    Ok(report)
}
