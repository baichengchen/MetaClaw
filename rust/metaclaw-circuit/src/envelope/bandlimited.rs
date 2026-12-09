//! Explicit analytic slow Fourier drive and independently refined periodic envelope.
use super::*;
use num_complex::Complex64;
use std::{collections::BTreeSet, time::Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlowTerm {
    pub equation: usize,
    pub carrier_mode: Vec<i32>,
    pub slow_order: i32,
    /// One canonical coefficient of the real combined fast/slow Fourier torus.
    /// Its simultaneous (-carrier_mode,-slow_order) conjugate is implicit.
    pub value: hb::Fourier,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BandlimitedDrive {
    pub dimension: usize,
    pub slow_fundamental_hz: f64,
    pub terms: Vec<SlowTerm>,
}
struct PreparedDrive {
    dimension: usize,
    modes: usize,
    terms: Vec<(usize, usize, usize, i32, Complex64, bool)>,
    slow_hz: f64,
}
impl BandlimitedDrive {
    fn prepare(&self, lattice: &Lattice, limits: &hb::AcceleratedLimits) -> Result<PreparedDrive> {
        Spectrum::zeros_accelerated(self.dimension, lattice, limits)?;
        if !self.slow_fundamental_hz.is_finite()
            || self.slow_fundamental_hz <= 0.
            || !(1. / self.slow_fundamental_hz).is_finite()
            || self.terms.len() > 4096
        {
            return Err(Error::InvalidInput("finite Fourier slow drive".into()));
        }
        let modes = lattice.modes_accelerated(limits)?;
        let mut terms = Vec::new();
        let mut used = BTreeSet::new();
        for term in &self.terms {
            if term.equation >= self.dimension || term.carrier_mode.len() != lattice.orders.len() {
                return Err(Error::Dimension);
            }
            if !term.value.re.is_finite()
                || !term.value.im.is_finite()
                || term.slow_order.unsigned_abs() > 64
            {
                return Err(Error::InvalidInput("slow Fourier coefficient/order".into()));
            }
            let first = term
                .carrier_mode
                .iter()
                .copied()
                .chain(std::iter::once(term.slow_order))
                .find(|k| *k != 0);
            if first.is_some_and(|k| k < 0) {
                return Err(Error::InvalidInput(
                    "canonical combined carrier/slow coefficient required".into(),
                ));
            }
            if !used.insert((term.equation, term.carrier_mode.clone(), term.slow_order)) {
                return Err(Error::InvalidInput(
                    "duplicate slow Fourier coefficient".into(),
                ));
            }
            let bin = modes
                .iter()
                .position(|mode| mode == &term.carrier_mode)
                .ok_or_else(|| {
                    Error::InvalidInput("carrier mode outside retained lattice".into())
                })?;
            let dc = first.is_none();
            if dc && term.value.im != 0. {
                return Err(Error::InvalidInput("real DC forcing coefficient".into()));
            }
            terms.push((
                term.equation,
                bin,
                modes.len() - 1 - bin,
                term.slow_order,
                Complex64::new(term.value.re, term.value.im),
                dc,
            ));
        }
        Ok(PreparedDrive {
            dimension: self.dimension,
            modes: modes.len(),
            terms,
            slow_hz: self.slow_fundamental_hz,
        })
    }
    pub fn spectrum_at(
        &self,
        lattice: &Lattice,
        slow_time_s: f64,
        limits: &hb::AcceleratedLimits,
    ) -> Result<Spectrum> {
        self.prepare(lattice, limits)?.at(slow_time_s)
    }
    /// Actual carrier-resolved forcing at tau=t, for independent transient
    /// correlation. This is the analytic finite sum, never held interpolation.
    pub fn physical_value(&self, lattice: &Lattice, time_s: f64, out: &mut [f64]) -> Result<()> {
        if out.len() != self.dimension || !time_s.is_finite() {
            return Err(Error::Dimension);
        }
        if !self.slow_fundamental_hz.is_finite()
            || self.slow_fundamental_hz <= 0.
            || self.terms.len() > 4096
        {
            return Err(Error::InvalidInput("physical Fourier source".into()));
        }
        out.fill(0.);
        let mut used = BTreeSet::new();
        for term in &self.terms {
            if term.carrier_mode.len() != lattice.fundamentals_hz.len()
                || term.equation >= out.len()
            {
                return Err(Error::Dimension);
            }
            let first = term
                .carrier_mode
                .iter()
                .copied()
                .chain(std::iter::once(term.slow_order))
                .find(|k| *k != 0);
            if first.is_some_and(|k| k < 0)
                || term.slow_order.unsigned_abs() > 64
                || !term.value.re.is_finite()
                || !term.value.im.is_finite()
                || (first.is_none() && term.value.im != 0.)
                || term
                    .carrier_mode
                    .iter()
                    .zip(&lattice.orders)
                    .any(|(k, order)| k.unsigned_abs() as usize > *order)
                || !used.insert((term.equation, term.carrier_mode.clone(), term.slow_order))
            {
                return Err(Error::InvalidInput(
                    "canonical finite physical Fourier source".into(),
                ));
            }
            let frequency = term
                .carrier_mode
                .iter()
                .zip(&lattice.fundamentals_hz)
                .map(|(k, f)| *k as f64 * f)
                .sum::<f64>()
                + term.slow_order as f64 * self.slow_fundamental_hz;
            let coefficient = Complex64::new(term.value.re, term.value.im)
                * Complex64::from_polar(1., std::f64::consts::TAU * frequency * time_s);
            let dc = term.carrier_mode.iter().all(|k| *k == 0) && term.slow_order == 0;
            out[term.equation] += if dc {
                coefficient.re
            } else {
                2. * coefficient.re
            };
        }
        crate::finite(out)
    }
}
impl PreparedDrive {
    fn at(&self, t: f64) -> Result<Spectrum> {
        if !t.is_finite() {
            return Err(Error::NonFinite);
        }
        let mut coefficients = vec![hb::Fourier::default(); self.dimension * self.modes];
        for &(equation, bin, opposite, order, value, dc) in &self.terms {
            let value = value
                * Complex64::from_polar(
                    1.,
                    std::f64::consts::TAU * order as f64 * self.slow_hz * t,
                );
            let index = equation * self.modes + bin;
            coefficients[index].re += value.re;
            coefficients[index].im += value.im;
            if !dc {
                let index = equation * self.modes + opposite;
                coefficients[index].re += value.re;
                coefficients[index].im -= value.im;
            }
        }
        if coefficients
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(Spectrum {
            dimension: self.dimension,
            coefficients,
        })
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BandlimitedOptions {
    pub envelope: AcceleratedOptions,
    pub steps_per_period: usize,
    /// Includes at least two complete periods; none is replaced with a saved
    /// answer. The last two must agree before any waveform is admitted.
    pub periods: usize,
    pub retained_slow_order: usize,
    pub state_scales: Vec<f64>,
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub tail_relative_tolerance: f64,
    pub aft_relative_tolerance: f64,
    pub harmonic_relative_tolerance: f64,
    /// Full exposed-state starting guess in this DaeModel's coordinates. Each
    /// independent run freshly solves the source's actual initial DC bias.
    #[serde(default)]
    pub initial_state: Option<Vec<f64>>,
}
impl BandlimitedOptions {
    pub fn for_dimension(n: usize) -> Self {
        Self {
            envelope: AcceleratedOptions::default(),
            steps_per_period: 64,
            periods: 4,
            retained_slow_order: 3,
            state_scales: vec![1.; n],
            absolute_tolerance: 1e-8,
            relative_tolerance: 1e-3,
            tail_relative_tolerance: 1e-3,
            aft_relative_tolerance: 1e-3,
            harmonic_relative_tolerance: 1e-3,
            initial_state: None,
        }
    }
}
fn dc_seed(
    model: &impl DaeModel,
    lattice: &Lattice,
    source: &Spectrum,
    options: &BandlimitedOptions,
) -> Result<Option<Spectrum>> {
    let Some(initial) = &options.initial_state else {
        return Ok(None);
    };
    let limits = &options.envelope.harmonic_balance.limits;
    let zero = vec![0; lattice.orders.len()];
    let dc = (0..model.dimension())
        .map(|i| {
            source
                .get_accelerated(lattice, limits, i, &zero)
                .map(|z| z.re)
        })
        .collect::<Result<Vec<_>>>()?;
    let point = crate::linear::operating_point(
        model,
        &dc,
        initial,
        &options.envelope.harmonic_balance.newton,
    )?;
    let mut seed = Spectrum::zeros_accelerated(model.dimension(), lattice, limits)?;
    for (i, x) in point.state.into_iter().enumerate() {
        seed.set_accelerated(lattice, limits, i, &zero, hb::Fourier { re: x, im: 0. })?;
    }
    Ok(Some(seed))
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BandlimitedReport {
    pub completed: bool,
    pub failure: Option<String>,
    pub drive: BandlimitedDrive,
    pub lattice: Lattice,
    pub slow_period_s: f64,
    pub retained_offsets_hz: Vec<f64>,
    pub coarse: Option<AcceleratedReport>,
    pub refined: Option<AcceleratedReport>,
    pub aft_refined: Option<AcceleratedReport>,
    pub order_refined: Option<AcceleratedReport>,
    pub accepted_lattice: Option<Lattice>,
    pub coarse_steps_per_period: usize,
    pub coarse_closure_error_norm: Option<f64>,
    pub refined_closure_error_norm: Option<f64>,
    pub coarse_tail_relative_rms: Option<f64>,
    pub refined_tail_relative_rms: Option<f64>,
    pub grid_refinement_error_norm: Option<f64>,
    pub aft_refinement_error_norm: Option<f64>,
    pub harmonic_refinement_error_norm: Option<f64>,
    /// A sampled tail/refinement indicator is not an analytic bound on all
    /// unsampled frequencies or an independent physical-device qualification.
    pub continuous_tail_error_bounded: bool,
    pub physical_qualified: bool,
    pub complete_wall_s: f64,
}
impl BandlimitedReport {
    pub fn accepted_report(&self) -> Option<&AcceleratedReport> {
        if self.completed {
            self.order_refined.as_ref()
        } else {
            None
        }
    }
}
struct AdmittedBand<'a, M>(&'a M);
impl<M: DaeModel> DaeModel for AdmittedBand<'_, M> {
    fn frequency_jacobian_correction(
        &self,
        f: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        self.0.frequency_jacobian_correction(f)
    }
    fn admit_harmonic_balance(&self) -> Result<()> {
        self.0.admit_harmonic_balance()
    }

    fn linear_state_probes(&self) -> Result<Vec<crate::LinearStateProbe>> {
        self.0.linear_state_probes()
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        self.0.current_with_probes(x, probes, out)
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<crate::JacobianEntries>> {
        self.0.analytic_jacobian_with_probes(x, probes)
    }
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.0.charge(x, out)
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        self.0.charge_increment(from, to, out)
    }
    fn charge_increment_with_witness(
        &self,
        from: &[f64],
        to: &[f64],
        out: &mut [f64],
    ) -> Result<Option<crate::ChargeIncrementWitness>> {
        self.0.charge_increment_with_witness(from, to, out)
    }
    fn nonlinear_charge_remainder(
        &self,
        reference: &[f64],
        state: &[f64],
        out: &mut [f64],
    ) -> Result<bool> {
        self.0.nonlinear_charge_remainder(reference, state, out)
    }
    fn operating_limits(
        &self,
        state: &[f64],
        derivative: &[f64],
    ) -> Result<Vec<crate::OperatingLimit>> {
        self.0.operating_limits(state, derivative)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.0.current(x, out)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        self.0.analytic_jacobian(x)
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        self.0.admit_frequencies(f)
    }
    fn admit_time_domain(&self) -> Result<()> {
        self.0.admit_time_domain()
    }
    fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        self.0.admit_periodic_reference(context)
    }
    fn admit_envelope(&self) -> Result<()> {
        Ok(())
    }
    fn admit_envelope_band(&self, c: &[f64], o: &[f64]) -> Result<()> {
        self.0.admit_envelope_band(c, o)
    }
}
fn period_point(
    report: &AcceleratedReport,
    steps: usize,
    periods: usize,
    period: usize,
    phase: usize,
) -> &Spectrum {
    debug_assert!(period < periods && phase <= steps);
    if period == 0 && phase == 0 {
        &report
            .initial_hb
            .solution
            .as_ref()
            .expect("successful initial")
            .spectrum
    } else {
        &report.points[period * steps + phase - 1].spectrum
    }
}
fn indicators(
    report: &AcceleratedReport,
    steps: usize,
    options: &BandlimitedOptions,
) -> (f64, f64) {
    let modes = report.points[0].spectrum.coefficients.len() / options.state_scales.len();
    let dimension = options.state_scales.len();
    let mut closure = 0_f64;
    let mut tail = 0_f64;
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(steps);
    for state in 0..dimension {
        for mode in 0..modes {
            let index = state * modes + mode;
            let mut amplitude = 0_f64;
            let mut difference = 0_f64;
            let mut waveform = Vec::with_capacity(steps);
            for phase in 0..=steps {
                let a = period_point(report, steps, options.periods, options.periods - 2, phase)
                    .coefficients[index];
                let b = period_point(report, steps, options.periods, options.periods - 1, phase)
                    .coefficients[index];
                let a = Complex64::new(a.re, a.im);
                let b = Complex64::new(b.re, b.im);
                amplitude = amplitude.max(a.norm()).max(b.norm());
                difference = difference.max((a - b).norm());
                if phase < steps {
                    waveform.push(b);
                }
            }
            closure = closure.max(
                difference
                    / (options.absolute_tolerance * options.state_scales[state]
                        + options.relative_tolerance * amplitude),
            );
            fft.process(&mut waveform);
            let mut total = 0.;
            let mut omitted = 0.;
            for (k, value) in waveform.iter().enumerate().skip(1) {
                let magnitude = value.norm_sqr() / (steps * steps) as f64;
                total += magnitude;
                if k.min(steps - k) > options.retained_slow_order {
                    omitted += magnitude;
                }
            }
            tail = tail.max(
                omitted.sqrt()
                    / total
                        .sqrt()
                        .max(options.absolute_tolerance * options.state_scales[state]),
            );
        }
    }
    (closure, tail)
}

fn fast_refinement_error(
    coarse: &AcceleratedReport,
    old: &Lattice,
    fine: &AcceleratedReport,
    new: &Lattice,
    steps: usize,
    options: &BandlimitedOptions,
    tolerance: f64,
) -> Result<f64> {
    let modes_old = old.modes_accelerated(&options.envelope.harmonic_balance.limits)?;
    let modes_new = new.modes_accelerated(&options.envelope.harmonic_balance.limits)?;
    let mut maximum = 0_f64;
    for phase in 0..=steps {
        let a = period_point(coarse, steps, options.periods, options.periods - 1, phase);
        let b = period_point(fine, steps, options.periods, options.periods - 1, phase);
        for state in 0..options.state_scales.len() {
            let mut difference = 0_f64;
            let mut ac = 0_f64;
            let mut total = 0_f64;
            for (index, mode) in modes_new.iter().enumerate() {
                let b = b.coefficients[state * modes_new.len() + index];
                let b = Complex64::new(b.re, b.im);
                let a = modes_old
                    .iter()
                    .position(|m| m == mode)
                    .map(|index| a.coefficients[state * modes_old.len() + index])
                    .unwrap_or_default();
                let a = Complex64::new(a.re, a.im);
                difference = difference.hypot((a - b).norm());
                total = total.hypot(b.norm());
                if mode.iter().any(|k| *k != 0) {
                    ac = ac.hypot(b.norm());
                }
            }
            let absolute = options.absolute_tolerance * options.state_scales[state];
            let reference = if ac > absolute { ac } else { total };
            maximum = maximum.max(difference / (absolute + tolerance * reference));
        }
    }
    Ok(maximum)
}
/// Solve the analytic periodic modulation twice, at h and h/2. Admission checks
/// actual carrier±retained response offsets, full-state settling, sampled tail
/// and matched-phase grid refinement. Only the final settled waveform may be
/// used for a finite-band comparison; startup is not claimed physically valid.
pub fn solve_bandlimited(
    model: &impl DaeModel,
    lattice: &Lattice,
    drive: &BandlimitedDrive,
    options: &BandlimitedOptions,
) -> Result<BandlimitedReport> {
    let started = Instant::now();
    let prepared = drive.prepare(lattice, &options.envelope.harmonic_balance.limits)?;
    let n = model.dimension();
    let steps = options.steps_per_period;
    let total = steps.checked_mul(options.periods).ok_or(Error::Budget)?;
    if drive.dimension != n || options.state_scales.len() != n {
        return Err(Error::Dimension);
    }
    if let Some(initial) = &options.initial_state {
        if initial.len() != n {
            return Err(Error::Dimension);
        }
        crate::finite(initial)?;
    }
    if !(8..=1024).contains(&steps)
        || !steps.is_multiple_of(2)
        || options.periods < 2
        || options.periods > 32
        || total.checked_mul(2).ok_or(Error::Budget)? > 4096
        || options.retained_slow_order >= steps / 2
        || options.retained_slow_order > 64
        || options
            .state_scales
            .iter()
            .any(|s| !s.is_finite() || *s <= 0.)
        || [
            options.absolute_tolerance,
            options.relative_tolerance,
            options.tail_relative_tolerance,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        || options.relative_tolerance > 0.1
        || options.tail_relative_tolerance > 0.1
        || [
            options.aft_relative_tolerance,
            options.harmonic_relative_tolerance,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0. || *v > 0.1)
        || drive
            .terms
            .iter()
            .any(|term| term.slow_order.unsigned_abs() as usize > options.retained_slow_order)
    {
        return Err(Error::InvalidInput(
            "bandlimited modulation grids/scales/gates".into(),
        ));
    }
    if total
        .checked_mul(2)
        .and_then(|v| v.checked_mul(n))
        .and_then(|v| v.checked_mul(prepared.modes))
        .ok_or(Error::Budget)?
        > 4_194_304
    {
        return Err(Error::Budget);
    }
    let dense_lattice = Lattice::new_accelerated(
        lattice.fundamentals_hz.clone(),
        lattice.orders.clone(),
        lattice.oversample.checked_mul(2).ok_or(Error::Budget)?,
        &options.envelope.harmonic_balance.limits,
    )?;
    let high_lattice = Lattice::new_accelerated(
        lattice.fundamentals_hz.clone(),
        lattice
            .orders
            .iter()
            .map(|k| {
                k.checked_mul(2)
                    .and_then(|k| k.checked_add(1))
                    .ok_or(Error::Budget)
            })
            .collect::<Result<Vec<_>>>()?,
        dense_lattice.oversample,
        &options.envelope.harmonic_balance.limits,
    )?;
    let dense_drive = drive.prepare(&dense_lattice, &options.envelope.harmonic_balance.limits)?;
    let high_drive = drive.prepare(&high_lattice, &options.envelope.harmonic_balance.limits)?;
    let retained_modes = prepared
        .modes
        .checked_mul(3)
        .and_then(|m| m.checked_add(high_drive.modes))
        .ok_or(Error::Budget)?;
    if total
        .checked_mul(2)
        .and_then(|v| v.checked_mul(n))
        .and_then(|v| v.checked_mul(retained_modes))
        .ok_or(Error::Budget)?
        > 4_194_304
    {
        return Err(Error::Budget);
    }
    let slow_period = 1. / drive.slow_fundamental_hz;
    let offsets = (-(options.retained_slow_order as i32)..=options.retained_slow_order as i32)
        .map(|k| k as f64 * drive.slow_fundamental_hz)
        .collect::<Vec<_>>();
    let carriers = lattice.frequencies_accelerated(&options.envelope.harmonic_balance.limits)?;
    model.admit_envelope_band(&carriers, &offsets)?;
    model.admit_envelope_band(
        &high_lattice.frequencies_accelerated(&options.envelope.harmonic_balance.limits)?,
        &offsets,
    )?;
    let admitted = AdmittedBand(model);
    let initial = prepared.at(0.)?;
    let mut result = BandlimitedReport {
        completed: false,
        failure: None,
        drive: drive.clone(),
        lattice: lattice.clone(),
        slow_period_s: slow_period,
        retained_offsets_hz: offsets,
        coarse: None,
        refined: None,
        aft_refined: None,
        order_refined: None,
        accepted_lattice: None,
        coarse_steps_per_period: steps,
        coarse_closure_error_norm: None,
        refined_closure_error_norm: None,
        coarse_tail_relative_rms: None,
        refined_tail_relative_rms: None,
        grid_refinement_error_norm: None,
        aft_refinement_error_norm: None,
        harmonic_refinement_error_norm: None,
        continuous_tail_error_bounded: false,
        physical_qualified: false,
        complete_wall_s: 0.,
    };
    for refined in [false, true] {
        let count = if refined { 2 * steps } else { steps };
        let sequence = (1..=count * options.periods)
            .map(|i| {
                let t = i as f64 * slow_period / count as f64;
                Ok(SourcePoint {
                    time_s: t,
                    source: prepared.at(t)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let seed = dc_seed(&admitted, lattice, &initial, options)?;
        let report = solve_accelerated_with_initial(
            &admitted,
            lattice,
            &initial,
            &sequence,
            &options.envelope,
            seed.as_ref(),
        )?;
        let complete = report.completed;
        let failure = report.failure.clone();
        if refined {
            result.refined = Some(report);
        } else {
            result.coarse = Some(report);
        }
        if !complete {
            result.failure = failure.or_else(|| Some("modulation solve did not complete".into()));
            result.complete_wall_s = started.elapsed().as_secs_f64();
            return Ok(result);
        }
        let report = if refined {
            result.refined.as_ref().unwrap()
        } else {
            result.coarse.as_ref().unwrap()
        };
        let (closure, tail) = indicators(report, count, options);
        if refined {
            result.refined_closure_error_norm = Some(closure);
            result.refined_tail_relative_rms = Some(tail);
        } else {
            result.coarse_closure_error_norm = Some(closure);
            result.coarse_tail_relative_rms = Some(tail);
        }
        if !closure.is_finite()
            || !tail.is_finite()
            || closure > 1.
            || tail > options.tail_relative_tolerance
        {
            result.failure = Some(format!(
                "modulation settling/tail gate: closure_norm={closure}, tail_relative_rms={tail}"
            ));
            result.complete_wall_s = started.elapsed().as_secs_f64();
            return Ok(result);
        }
    }
    let coarse = result.coarse.as_ref().unwrap();
    let refined = result.refined.as_ref().unwrap();
    let mut error = 0_f64;
    for phase in 0..=steps {
        let a = period_point(coarse, steps, options.periods, options.periods - 1, phase);
        let b = period_point(
            refined,
            steps * 2,
            options.periods,
            options.periods - 1,
            phase * 2,
        );
        for (i, (a, b)) in a.coefficients.iter().zip(&b.coefficients).enumerate() {
            let a = Complex64::new(a.re, a.im);
            let b = Complex64::new(b.re, b.im);
            let scale = options.state_scales[i / prepared.modes];
            error = error.max(
                (a - b).norm()
                    / (options.absolute_tolerance * scale
                        + options.relative_tolerance * a.norm().max(b.norm())),
            );
        }
    }
    result.grid_refinement_error_norm = Some(error);
    if !error.is_finite() || error > 1. {
        result.failure = Some(format!("slow-grid refinement gate failed: {error}"));
        result.complete_wall_s = started.elapsed().as_secs_f64();
        return Ok(result);
    }
    for order in [false, true] {
        let (candidate_lattice, candidate_drive) = if order {
            (&high_lattice, &high_drive)
        } else {
            (&dense_lattice, &dense_drive)
        };
        let count = steps * 2;
        let sequence = (1..=count * options.periods)
            .map(|i| {
                let t = i as f64 * slow_period / count as f64;
                Ok(SourcePoint {
                    time_s: t,
                    source: candidate_drive.at(t)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let initial = candidate_drive.at(0.)?;
        let seed = dc_seed(&admitted, candidate_lattice, &initial, options)?;
        let report = solve_accelerated_with_initial(
            &admitted,
            candidate_lattice,
            &initial,
            &sequence,
            &options.envelope,
            seed.as_ref(),
        )?;
        let complete = report.completed;
        let failure = report.failure.clone();
        if order {
            result.order_refined = Some(report);
        } else {
            result.aft_refined = Some(report);
        }
        if !complete {
            result.failure = failure
                .or_else(|| Some("fast refinement modulation solve did not complete".into()));
            result.complete_wall_s = started.elapsed().as_secs_f64();
            return Ok(result);
        }
        let candidate = if order {
            result.order_refined.as_ref().unwrap()
        } else {
            result.aft_refined.as_ref().unwrap()
        };
        let (closure, tail) = indicators(candidate, count, options);
        let (reference, reference_lattice, tolerance) = if order {
            (
                result.aft_refined.as_ref().unwrap(),
                &dense_lattice,
                options.harmonic_relative_tolerance,
            )
        } else {
            (
                result.refined.as_ref().unwrap(),
                lattice,
                options.aft_relative_tolerance,
            )
        };
        let error = fast_refinement_error(
            reference,
            reference_lattice,
            candidate,
            candidate_lattice,
            count,
            options,
            tolerance,
        )?;
        if order {
            result.harmonic_refinement_error_norm = Some(error);
        } else {
            result.aft_refinement_error_norm = Some(error);
        }
        if !closure.is_finite()
            || !tail.is_finite()
            || !error.is_finite()
            || closure > 1.
            || tail > options.tail_relative_tolerance
            || error > 1.
        {
            result.failure = Some(format!(
                "fast{} refinement/settling/tail gate: error={error} closure={closure} tail={tail}",
                if order { " harmonic" } else { " AFT" }
            ));
            result.complete_wall_s = started.elapsed().as_secs_f64();
            return Ok(result);
        }
    }
    result.accepted_lattice = Some(high_lattice);
    result.completed = true;
    result.complete_wall_s = started.elapsed().as_secs_f64();
    Ok(result)
}
