//! Executed RF characterization: powers, refinement and stability come from solves.
//! No caller-supplied 'settled'/'qualified' flags replace numerical evidence.
pub mod readback;
pub mod refinement;
mod spectral;
use spectral::{
    admit_periodic_power_lattice, periodic_saturation_output, saturation, saturation_refinement,
    spectral_check,
};
#[cfg(test)]
mod finite_tests;
#[cfg(test)]
mod saturation_tests;
pub mod terminations;
use crate::{
    DaeModel, Error, Result, TimeSource, finite, hb, linear, network::ScaledModel, periodic, rf,
};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;
use terminations::TerminatedModel;
pub use terminations::{Branch, Port, Termination};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Supply {
    pub voltage: Port,
    pub branch_current_state: usize,
    /// +1 means the branch coordinate enters the positive supply terminal.
    pub current_into_positive_factor: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurrentSupply {
    pub voltage: Port,
    /// Signed external current injected into the positive circuit terminal
    /// and withdrawn from the negative terminal. Delivered DC power is V*I.
    pub current_into_positive_a: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DcPowerBreakdown {
    /// Signed delivered powers in the original request.supplies order.
    pub voltage_source_powers_w: Vec<f64>,
    /// Signed delivered powers in current_supplies order; absorption is negative.
    pub current_source_powers_w: Vec<f64>,
    pub current_supplies: Vec<CurrentSupply>,
    pub net_delivered_w: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tone {
    pub mode: Vec<i32>,
    pub phase_rad: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminationCase {
    pub id: String,
    pub source: Termination,
    pub load: Termination,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrbitControls {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite_spectral_reference: Option<Box<crate::periodic_spectral::FiniteSpectralControls>>,
    pub period_s: f64,
    pub base_steps: usize,
    pub time: periodic::TimeOptions,
    pub closure_tolerance: f64,
    pub full_state_refinement_tolerance: f64,
    pub output_waveform_tolerance: f64,
    pub stability_margin: f64,
    #[serde(default)]
    pub shooting_newton: Option<crate::numerics::NewtonOptions>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Controls {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refinement_ladder: Option<Box<Vec<Vec<usize>>>>,
    pub harmonic_balance: hb::AcceleratedOptions,
    pub aft_tolerance: f64,
    pub harmonic_tolerance: f64,
    pub orbit: OrbitControls,
    pub maximum_points: usize,
    pub compression_drop_db: f64,
    pub require_compression_crossing: bool,
    pub ip3_low_drive_points: usize,
    pub ip3_slope_tolerance: f64,
    pub require_ip3: bool,
    #[serde(default)]
    pub gain_convention: GainConvention,
    #[serde(default)]
    pub require_model_limits: bool,
    #[serde(default)]
    pub saturation: Option<SaturationControls>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaturationControls {
    pub maximum_absolute_slope_db_per_db: f64,
    pub minimum_consecutive_intervals: usize,
    pub require_plateau: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaturationPlateau {
    pub input_interval_dbm: [f64; 2],
    pub output_range_dbm: [f64; 2],
    pub local_slopes_db_per_db: Vec<f64>,
    pub maximum_sampled_output_dbm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empirical_refinement: Option<SaturationEnvelopeEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empirical_periodic_refinement: Option<SaturationEnvelopeEvidence>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaturationRefinementEvidence {
    /// Actual powers from base/base-AFT/high-order/high-order-AFT solutions.
    pub output_fundamental_powers_w: [f64; 4],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaturationEnvelopeEvidence {
    pub kind: String,
    /// Recorded numerical variation is not a bound on total solution error.
    pub total_accuracy_bound: bool,
    pub point_output_ranges_dbm: Vec<[f64; 2]>,
    pub worst_absolute_slopes_db_per_db: Vec<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeriodicSaturationTone {
    pub mode: Vec<i32>,
    pub frequency_hz: f64,
    pub load_conductance_s: f64,
    /// Physical positive Fourier coefficient; sinusoidal peak is twice its norm.
    pub positive_fourier_voltage: hb::Fourier,
    pub output_w: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeriodicSaturationGrid {
    pub steps: usize,
    pub start_time_s: f64,
    pub step_s: f64,
    pub tones: Vec<PeriodicSaturationTone>,
    pub output_fundamental_w: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeriodicSaturationEvidence {
    pub kind: String,
    pub total_accuracy_bound: bool,
    pub load: Termination,
    pub physical_state_scales: Vec<f64>,
    pub grids: [PeriodicSaturationGrid; 3],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectralRefinementEvidence {
    pub significant_floor_dbc: f64,
    pub maximum_magnitude_change_db: [f64; 3],
    pub maximum_complex_relative_change: [f64; 3],
    pub compared_modes: [usize; 3],
    pub magnitude_tolerance_db: f64,
    pub complex_relative_tolerance: f64,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GainConvention {
    #[default]
    Transducer,
    Operating,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub lattice: hb::Lattice,
    pub dc_source: Vec<f64>,
    pub initial_state: Vec<f64>,
    pub state_scales: Vec<f64>,
    pub equation_scales: Vec<f64>,
    pub termination_current_scale_a: f64,
    pub termination_voltage_scale_v: f64,
    pub supplies: Vec<Supply>,
    pub tones: Vec<Tone>,
    pub input_per_tone_dbm: Vec<f64>,
    pub terminations: Vec<TerminationCase>,
    pub controls: Controls,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HarmonicPower {
    pub mode: Vec<i32>,
    pub frequency_hz: f64,
    pub output_w: f64,
    pub net_input_w: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrbitEvidence {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite_spectral_reference: Option<crate::periodic_spectral::FiniteSpectralEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub periodic_numerical_reference: Option<[crate::PeriodicReferenceAdmission; 3]>,
    pub period_s: f64,
    pub steps: [usize; 3],
    pub closure_norm: f64,
    pub state_refinement: [f64; 2],
    pub output_refinement: [f64; 2],
    pub hb_output_waveform_error: f64,
    pub maximum_floquet_magnitude: f64,
    pub floquet_radius_change: f64,
    pub multipliers: Vec<hb::Fourier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation_output: Option<PeriodicSaturationEvidence>,
    /// Actual endpoint and intermediate-stage checks, aligned with `steps`.
    /// Discrete derivative estimates do not establish a continuous-time bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampled_operating_domain: Option<[periodic::SampledOperatingDomain; 3]>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Point {
    pub input_per_tone_dbm: f64,
    pub available_input_w: f64,
    pub net_input_w: f64,
    pub output_fundamental_w: f64,
    pub dc_supply_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dc_power_breakdown: Option<DcPowerBreakdown>,
    pub gain_db: f64,
    pub efficiency: Option<f64>,
    pub pae: Option<f64>,
    pub harmonic_powers: Vec<HarmonicPower>,
    pub source_impedance_ohms: Vec<hb::Fourier>,
    pub load_impedance_ohms: Vec<hb::Fourier>,
    pub orbit: OrbitEvidence,
    pub refined: refinement::RefinedSolution,
    pub model_domain: DomainEvidence,
    pub output_spectral_refinement: SpectralRefinementEvidence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation_refinement: Option<SaturationRefinementEvidence>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DomainEvidence {
    pub samples: usize,
    pub device_extrema: BTreeMap<String, BTreeMap<String, [f64; 2]>>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CaseResult {
    pub id: String,
    pub source: Termination,
    pub load: Termination,
    pub points: Vec<Point>,
    pub compression: Option<rf::Compression>,
    pub ip3_lower: Option<rf::ThirdOrderIntercept>,
    pub ip3_upper: Option<rf::ThirdOrderIntercept>,
    pub ip3_refusal: Option<String>,
    pub saturation: Option<SaturationPlateau>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub completed: bool,
    pub cases: Vec<CaseResult>,
    pub complete_wall_s: f64,
    pub physical_qualified: bool,
}

fn positive(value: f64, label: &str) -> Result<()> {
    if !value.is_finite() || value <= 0. {
        return Err(Error::InvalidInput(label.into()));
    }
    Ok(())
}
fn frequency(l: &hb::Lattice, mode: &[i32]) -> Result<f64> {
    if mode.len() != l.fundamentals_hz.len() {
        return Err(Error::Dimension);
    }
    let f = mode
        .iter()
        .zip(&l.fundamentals_hz)
        .map(|(k, f)| f64::from(*k) * f)
        .sum::<f64>();
    positive(f, "positive driven mode frequency")?;
    Ok(f)
}
#[allow(clippy::too_many_arguments)]
fn normalized_source(
    n: usize,
    l: &hb::Lattice,
    dc: &[f64],
    tones: &[Tone],
    dbm: f64,
    source: &Termination,
    scales: &[f64],
    limits: &hb::AcceleratedLimits,
) -> Result<hb::Spectrum> {
    let mut result = hb::Spectrum::zeros_accelerated(n, l, limits)?;
    let zero = vec![0; l.orders.len()];
    for (i, value) in dc.iter().enumerate() {
        result.set_accelerated(
            l,
            limits,
            i,
            &zero,
            hb::Fourier {
                re: value / scales[i],
                im: 0.,
            },
        )?;
    }
    let watts = 10f64.powf(dbm / 10.) / 1000.;
    positive(watts, "finite positive available RF power")?;
    for tone in tones {
        let f = frequency(l, &tone.mode)?;
        let g = source.admittance(f)?.re;
        positive(
            g,
            "source must have positive real admittance at every driven tone",
        )?;
        let coefficient = Complex64::from_polar((2. * watts * g).sqrt(), tone.phase_rad);
        for (node, sign) in [
            (Some(source.port.positive), 1.),
            (source.port.negative, -1.),
        ] {
            if let Some(node) = node {
                let c: Complex64 = result.get_accelerated(l, limits, node, &tone.mode)?.into();
                result.set_accelerated(
                    l,
                    limits,
                    node,
                    &tone.mode,
                    (c + coefficient * (sign / scales[node])).into(),
                )?;
            }
        }
    }
    Ok(result)
}
fn physical_coefficients(
    spectrum: &hb::Spectrum,
    lattice: &hb::Lattice,
    mode: &[i32],
    scales: &[f64],
    limits: &hb::AcceleratedLimits,
) -> Result<Vec<Complex64>> {
    if scales.len() != spectrum.dimension {
        return Err(Error::Dimension);
    }
    (0..spectrum.dimension)
        .map(|i| {
            Ok(Complex64::from(spectrum.get_accelerated(lattice, limits, i, mode)?) * scales[i])
        })
        .collect()
}
struct SpectralSource<'a> {
    source: &'a hb::Spectrum,
    lattice: &'a hb::Lattice,
    limits: &'a hb::AcceleratedLimits,
}
enum OrbitSource<'a> {
    Legacy(SpectralSource<'a>),
    Finite(Box<crate::periodic_spectral::BoundPeriodicSource>),
}
impl TimeSource for OrbitSource<'_> {
    fn value(&self, t: f64, out: &mut [f64]) -> Result<()> {
        match self {
            Self::Legacy(s) => s.value(t, out),
            Self::Finite(s) => s.value(t, out),
        }
    }
    fn physical_periodic_binding(
        &self,
    ) -> Option<&crate::periodic_spectral::PhysicalPeriodicBinding> {
        match self {
            Self::Legacy(_) => None,
            Self::Finite(s) => s.physical_periodic_binding(),
        }
    }
}
impl TimeSource for SpectralSource<'_> {
    fn value(&self, t: f64, out: &mut [f64]) -> Result<()> {
        if out.len() != self.source.dimension {
            return Err(Error::Dimension);
        }
        finite(&[t])?;
        out.fill(0.);
        let modes = self.lattice.modes_accelerated(self.limits)?;
        let freqs = self.lattice.frequencies_accelerated(self.limits)?;
        for (i, f) in freqs.iter().enumerate() {
            let phase = Complex64::from_polar(1., std::f64::consts::TAU * f * t);
            for (s, value) in out.iter_mut().enumerate() {
                *value +=
                    (Complex64::from(self.source.coefficients[s * modes.len() + i]) * phase).re;
            }
        }
        finite(out)
    }
}
fn trajectory_errors(
    a: &periodic::PeriodicOrbit,
    b: &periodic::PeriodicOrbit,
    port: &Port,
    state_scales: &[f64],
) -> Result<(f64, f64)> {
    if a.trajectory.states.len() * 2 - 1 != b.trajectory.states.len() {
        return Err(Error::Dimension);
    }
    let mut difference = 0f64;
    let mut reference = 0f64;
    let mut va = Vec::new();
    let mut vb = Vec::new();
    for (x, y) in a
        .trajectory
        .states
        .iter()
        .zip(b.trajectory.states.iter().step_by(2))
    {
        for (x, y) in x.iter().zip(y) {
            difference = difference.hypot(x - y);
            reference = reference.hypot(*y);
        }
        va.push(
            port.voltage(
                &x.iter()
                    .zip(state_scales)
                    .map(|(x, s)| x * s)
                    .collect::<Vec<_>>(),
            )?,
        );
        vb.push(
            port.voltage(
                &y.iter()
                    .zip(state_scales)
                    .map(|(x, s)| x * s)
                    .collect::<Vec<_>>(),
            )?,
        );
    }
    let avg = vb.iter().sum::<f64>() / vb.len() as f64;
    let signal = vb.iter().map(|v| (v - avg).powi(2)).sum::<f64>().sqrt();
    let error = va
        .iter()
        .zip(vb)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
        / signal.max(1e-30);
    Ok((difference / reference.max(1e-30), error))
}
fn domain_check(
    model: &impl DaeModel,
    solved: &refinement::RefinedSolution,
    controls: &Controls,
) -> Result<DomainEvidence> {
    check_operating_domain(
        model,
        solved,
        &controls.harmonic_balance.limits,
        controls.require_model_limits,
    )
}
pub fn check_operating_domain(
    model: &impl DaeModel,
    solved: &refinement::RefinedSolution,
    limits: &hb::AcceleratedLimits,
    require_model_limits: bool,
) -> Result<DomainEvidence> {
    check_operating_domain_with_slow(model, solved, limits, require_model_limits, None)
}
/// Explicit discrete slow derivative for two-time envelope readback only.
pub fn check_operating_domain_with_slow(
    model: &impl DaeModel,
    solved: &refinement::RefinedSolution,
    limits: &hb::AcceleratedLimits,
    require_model_limits: bool,
    slow: Option<&hb::Spectrum>,
) -> Result<DomainEvidence> {
    if let Some(slow) = slow {
        slow.get_accelerated(
            &solved.lattice,
            limits,
            0,
            &vec![0; solved.lattice.orders.len()],
        )?;
        if slow.dimension != model.dimension() {
            return Err(Error::Dimension);
        }
    }
    let l = &solved.lattice;
    let modes = l.modes_accelerated(limits)?;
    let frequencies = l.frequencies_accelerated(limits)?;
    let counts = l
        .orders
        .iter()
        .map(|k| (2 * k + 1) * l.oversample)
        .collect::<Vec<_>>();
    let samples = counts
        .iter()
        .try_fold(1usize, |n, k| n.checked_mul(*k))
        .ok_or(Error::Budget)?;
    if samples > limits.maximum_samples {
        return Err(Error::Budget);
    }
    let mut evidence = DomainEvidence {
        samples,
        device_extrema: BTreeMap::new(),
    };
    let mut expected_names: Option<Vec<String>> = None;
    for sample in 0..samples {
        let mut remainder = sample;
        let mut phases = vec![0.; counts.len()];
        for axis in (0..counts.len()).rev() {
            phases[axis] =
                std::f64::consts::TAU * (remainder % counts[axis]) as f64 / counts[axis] as f64;
            remainder /= counts[axis];
        }
        let mut state = vec![0.; model.dimension()];
        let mut derivative = state.clone();
        for (k, mode) in modes.iter().enumerate() {
            let angle = mode
                .iter()
                .zip(&phases)
                .map(|(k, p)| f64::from(*k) * p)
                .sum::<f64>();
            let phase = Complex64::from_polar(1., angle);
            for s in 0..model.dimension() {
                let c = Complex64::from(solved.spectrum.coefficients[s * modes.len() + k]) * phase;
                state[s] += c.re;
                derivative[s] +=
                    (Complex64::new(0., std::f64::consts::TAU * frequencies[k]) * c).re;
                if let Some(slow) = slow {
                    derivative[s] +=
                        (Complex64::from(slow.coefficients[s * modes.len() + k]) * phase).re;
                }
            }
        }
        let reports = model.operating_limits(&state, &derivative)?;
        if require_model_limits && reports.is_empty() {
            return Err(Error::Unsupported(
                "target device operating-limit contract absent".into(),
            ));
        }
        let names = reports
            .iter()
            .map(|r| r.device_id.clone())
            .collect::<Vec<_>>();
        if expected_names.as_ref().is_some_and(|old| old != &names) {
            return Err(Error::InvalidInput(
                "device operating-limit roster changed".into(),
            ));
        }
        expected_names = Some(names);
        for report in reports {
            if !report.within_model_domain {
                return Err(Error::AnalysisFailure {
                    stage: "solved RF waveform exceeds compact-model operating domain".into(),
                    receipt: serde_json::json!({
                        "aft_sample":sample,
                        "checked_samples":sample+1,
                        "planned_samples":samples,
                        "sample_count_basis":"evaluated_AFT_state_prefix",
                        "operating_limit":report
                    }),
                });
            }
            let ranges = evidence.device_extrema.entry(report.device_id).or_default();
            if let Some(values) = report.observations.as_object() {
                for (name, value) in values {
                    if let Some(value) = value.as_f64() {
                        let range = ranges.entry(name.clone()).or_insert([value, value]);
                        range[0] = range[0].min(value);
                        range[1] = range[1].max(value);
                    }
                }
            }
        }
    }
    Ok(evidence)
}

fn orbit_check(
    model: &impl DaeModel,
    source: &hb::Spectrum,
    refined: &refinement::RefinedSolution,
    load: &Termination,
    tones: &[Tone],
    scales: &[f64],
    controls: &Controls,
) -> Result<(OrbitEvidence, Vec<periodic::PeriodicOrbit>)> {
    orbit_check_diagnostics(model, source, refined, load, tones, scales, controls, None)
}
#[allow(clippy::too_many_arguments)]
fn orbit_check_diagnostics(
    model: &impl DaeModel,
    source: &hb::Spectrum,
    refined: &refinement::RefinedSolution,
    load: &Termination,
    tones: &[Tone],
    scales: &[f64],
    controls: &Controls,
    diagnostics: Option<&crate::numerics::diagnostics::DiagnosticSession>,
) -> Result<(OrbitEvidence, Vec<periodic::PeriodicOrbit>)> {
    let c = &controls.orbit;
    let output = &load.port;
    if controls.require_model_limits && !c.time.method.is_tr_bdf2() {
        return Err(Error::Unsupported(
            "qualified power characterization requires actual TR-BDF2 domain samples".into(),
        ));
    }
    positive(c.period_s, "positive declared common period")?;
    for tolerance in [
        c.closure_tolerance,
        c.full_state_refinement_tolerance,
        c.output_waveform_tolerance,
    ] {
        positive(tolerance, "positive orbit accuracy tolerance")?;
    }
    if c.base_steps < 16
        || c.base_steps > 16_384
        || !c.stability_margin.is_finite()
        || !(0. ..1.).contains(&c.stability_margin)
    {
        return Err(Error::InvalidInput("periodic validation controls".into()));
    }
    let l = &refined.lattice;
    let limits = &controls.harmonic_balance.limits;
    if let Some(reference) = &c.finite_spectral_reference
        && tones
            .iter()
            .any(|tone| !reference.reported_modes.contains(&tone.mode))
    {
        return Err(Error::InvalidInput(
            "every reported power tone must be bound to the finite periodic reference".into(),
        ));
    }
    let maximum_frequency = l
        .frequencies_accelerated(limits)?
        .iter()
        .fold(0f64, |value, f| value.max(f.abs()));
    let resolving_grid = if c.finite_spectral_reference.is_some() {
        c.base_steps.checked_mul(4).ok_or(Error::Budget)?
    } else {
        c.base_steps
    };
    if 2. * maximum_frequency * c.period_s >= resolving_grid as f64 {
        return Err(Error::Unsupported(
            "periodic validation grid does not resolve every retained HB harmonic".into(),
        ));
    }
    for f in &l.fundamentals_hz {
        let cycles = f * c.period_s;
        if !cycles.is_finite() || (cycles - cycles.round()).abs() > 1e-10 * cycles.abs().max(1.) {
            return Err(Error::Unsupported(
                "driven stability requires exact common period".into(),
            ));
        }
    }
    let waveform = SpectralSource {
        source,
        lattice: l,
        limits,
    };
    let waveform = if let Some(controls) = &c.finite_spectral_reference {
        OrbitSource::Finite(Box::new(
            crate::periodic_spectral::BoundPeriodicSource::from_hb(
                model,
                l,
                source,
                c.period_s,
                c.base_steps,
                &c.time,
                controls.as_ref().clone(),
            )?,
        ))
    } else {
        OrbitSource::Legacy(waveform)
    };
    let state = SpectralSource {
        source: &refined.spectrum,
        lattice: l,
        limits,
    };
    let mut initial = vec![0.; model.dimension()];
    state.value(0., &mut initial)?;
    let mut shooting = periodic::ShootingOptions::with_scales(vec![1.; model.dimension()]);
    shooting.time = c.time.clone();
    shooting.newton = c
        .shooting_newton
        .as_ref()
        .unwrap_or(&controls.harmonic_balance.newton)
        .clone();
    shooting.closure_tolerance = c.closure_tolerance;
    shooting.continuation_tolerance = c.closure_tolerance;
    let mut orbits = Vec::new();
    let mut domains = Vec::new();
    for multiplier in [1, 2, 4] {
        let run =
            periodic::RunDiagnostics::grid(diagnostics, c.period_s, c.base_steps * multiplier);
        let _diagnostic_scope = run.scope(
            crate::numerics::diagnostics::DiagnosticPhase::PeriodicGrid,
            c.time.method,
            None,
            Some(0.),
            Some(c.period_s / (c.base_steps * multiplier) as f64),
        );
        let orbit = if let Some(session) = diagnostics {
            periodic::driven_pss_observed(
                model,
                &waveform,
                &initial,
                c.period_s,
                c.base_steps * multiplier,
                &shooting,
                session,
            )
        } else {
            periodic::driven_pss(
                model,
                &waveform,
                &initial,
                c.period_s,
                c.base_steps * multiplier,
                &shooting,
            )
        }?;
        if controls.require_model_limits {
            run.mark(
                crate::numerics::diagnostics::DiagnosticPhase::OperatingDomain,
                c.time.method,
                None,
                None,
                None,
            );
            domains.push(periodic::sampled_operating_domain(model, &orbit, &c.time)?);
        }
        initial = orbit.trajectory.states[0].clone();
        orbits.push(orbit);
    }
    let run = periodic::RunDiagnostics::grid(diagnostics, c.period_s, c.base_steps * 4);
    run.mark(
        crate::numerics::diagnostics::DiagnosticPhase::TimeRefinement,
        c.time.method,
        None,
        None,
        None,
    );
    let e1 = trajectory_errors(&orbits[0], &orbits[1], output, scales)?;
    let e2 = trajectory_errors(&orbits[1], &orbits[2], output, scales)?;
    if [e1.0, e2.0]
        .iter()
        .any(|v| *v > c.full_state_refinement_tolerance)
        || [e1.1, e2.1]
            .iter()
            .any(|v| *v > c.output_waveform_tolerance)
    {
        return Err(Error::NonConverged {
            stage: "two successive PSS time-grid refinements".into(),
            residual: e1.0.max(e2.0).max(e1.1).max(e2.1),
        });
    }
    let mut difference = 0f64;
    run.mark(
        crate::numerics::diagnostics::DiagnosticPhase::HbWaveComparison,
        c.time.method,
        None,
        None,
        None,
    );
    let mut energy = 0f64;
    let orbit = &orbits[2];
    let mut predicted = vec![0.; model.dimension()];
    let values = orbit
        .trajectory
        .states
        .iter()
        .map(|x| output.voltage(&x.iter().zip(scales).map(|(x, s)| x * s).collect::<Vec<_>>()))
        .collect::<Result<Vec<_>>>()?;
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    for (i, v) in values.iter().enumerate() {
        state.value(i as f64 * orbit.trajectory.step_s, &mut predicted)?;
        let y = output.voltage(
            &predicted
                .iter()
                .zip(scales)
                .map(|(x, s)| x * s)
                .collect::<Vec<_>>(),
        )?;
        difference = difference.hypot(y - v);
        energy = energy.hypot(v - mean);
    }
    let error = difference / energy.max(1e-30);
    if error > c.output_waveform_tolerance {
        return Err(Error::NonConverged {
            stage: "HB versus independent full-state periodic transient".into(),
            residual: error,
        });
    }
    let finite_spectral_reference = if c.finite_spectral_reference.is_some() {
        run.mark(
            crate::numerics::diagnostics::DiagnosticPhase::SpectralAudit,
            c.time.method,
            None,
            None,
            None,
        );
        Some(crate::periodic_spectral::verify_orbits(
            model,
            &mut orbits,
            l,
            &refined.spectrum,
            &c.time,
        )?)
    } else {
        None
    };
    let orbit = &orbits[2];
    periodic::RunDiagnostics::grid(diagnostics, c.period_s, c.base_steps * 2).mark(
        crate::numerics::diagnostics::DiagnosticPhase::Floquet,
        c.time.method,
        None,
        None,
        None,
    );
    let fine = periodic::floquet(model, &orbits[1], &c.time)?;
    run.mark(
        crate::numerics::diagnostics::DiagnosticPhase::Floquet,
        c.time.method,
        None,
        None,
        None,
    );
    let finest = periodic::floquet(model, &orbits[2], &c.time)?;
    let change = (fine.maximum_multiplier_magnitude - finest.maximum_multiplier_magnitude).abs();
    if finest.maximum_multiplier_magnitude >= 1. - c.stability_margin
        || change > c.full_state_refinement_tolerance
    {
        return Err(Error::Unsupported(
            "unstable or unrefined periodic operating point".into(),
        ));
    }
    let saturation_output = controls
        .saturation
        .as_ref()
        .map(|_| {
            periodic_saturation_output(
                [
                    &orbits[0].trajectory,
                    &orbits[1].trajectory,
                    &orbits[2].trajectory,
                ],
                l,
                load,
                tones,
                scales,
                controls,
            )
        })
        .transpose()?;
    let finite_references = orbits
        .iter()
        .filter_map(|orbit| orbit.trajectory.periodic_reference.clone())
        .collect::<Vec<_>>();
    let periodic_numerical_reference = if finite_references.is_empty() {
        None
    } else {
        Some(finite_references.try_into().map_err(|_| Error::Dimension)?)
    };
    Ok((
        OrbitEvidence {
            finite_spectral_reference,
            periodic_numerical_reference,
            period_s: c.period_s,
            steps: [c.base_steps, c.base_steps * 2, c.base_steps * 4],
            closure_norm: orbit.closure_norm,
            state_refinement: [e1.0, e2.0],
            output_refinement: [e1.1, e2.1],
            hb_output_waveform_error: error,
            maximum_floquet_magnitude: finest.maximum_multiplier_magnitude,
            floquet_radius_change: change,
            multipliers: finest.multipliers.iter().copied().map(Into::into).collect(),
            saturation_output,
            sampled_operating_domain: if controls.require_model_limits {
                Some(domains.try_into().map_err(|_| Error::Dimension)?)
            } else {
                None
            },
        },
        orbits,
    ))
}

pub fn execute(model: &impl DaeModel, request: &Request) -> Result<Report> {
    execute_with_current_supplies(model, request, &[])
}
/// Current supplies must already be present in request.dc_source. This roster
/// declares their physical conjugate voltage ports; it never injects a second
/// source or guesses electrical quantities from generic DAE equation indices.
pub fn execute_with_current_supplies(
    model: &impl DaeModel,
    request: &Request,
    current_supplies: &[CurrentSupply],
) -> Result<Report> {
    execute_with_current_supplies_and_orbit_observer(
        model,
        request,
        current_supplies,
        &mut |_| Ok(()),
        None,
    )
}
/// Borrowed actual accepted three-grid orbits. Coordinates remain exactly the
/// solver's normalized coordinates; multiplying by physical_state_scales is the
/// explicit physical projection. An observer cannot alter stored solver states.
#[derive(Serialize)]
pub struct DrivenOrbitReadback<'a> {
    pub case_id: &'a str,
    pub input_per_tone_dbm: f64,
    pub physical_state_scales: &'a [f64],
    pub physical_equation_scales: &'a [f64],
    pub scaled_orbits: &'a [periodic::PeriodicOrbit],
}
/// Opt-in readback after unchanged PSS closure, refinement, domain and stability
/// gates. Default execute/current-supply calls retain their original payload.
/// Callback failure refuses the point; it never becomes an accepted solve.
pub fn execute_with_orbit_observer(
    model: &impl DaeModel,
    request: &Request,
    observer: &mut impl FnMut(DrivenOrbitReadback<'_>) -> Result<()>,
) -> Result<Report> {
    execute_with_current_supplies_and_orbit_observer(model, request, &[], observer, None)
}
/// Borrowed accepted states before summary projection; observers never solve.
pub enum AcceptedMember<'a> {
    Dc {
        case_id: &'a str,
        state: &'a [f64],
    },
    Harmonic {
        case_id: &'a str,
        input_per_tone_dbm: f64,
        refined: &'a refinement::RefinedSolution,
    },
    Orbits {
        case_id: &'a str,
        input_per_tone_dbm: f64,
        orbits: &'a [periodic::PeriodicOrbit],
        options: &'a periodic::TimeOptions,
    },
}
pub type AcceptedMemberObserver<'a> =
    dyn for<'member> FnMut(AcceptedMember<'member>) -> Result<()> + 'a;

pub fn execute_with_member_observer(
    model: &impl DaeModel,
    request: &Request,
    current_supplies: &[CurrentSupply],
    observer: &mut AcceptedMemberObserver<'_>,
) -> Result<Report> {
    execute_with_current_supplies_and_orbit_observer(
        model,
        request,
        current_supplies,
        &mut |_| Ok(()),
        Some(observer),
    )
}
fn execute_with_current_supplies_and_orbit_observer(
    model: &impl DaeModel,
    request: &Request,
    current_supplies: &[CurrentSupply],
    observer: &mut impl FnMut(DrivenOrbitReadback<'_>) -> Result<()>,
    mut member_observer: Option<&mut AcceptedMemberObserver<'_>>,
) -> Result<Report> {
    let started = Instant::now();
    let n = model.dimension();
    let mut report = Report {
        completed: false,
        cases: Vec::new(),
        complete_wall_s: 0.,
        physical_qualified: false,
    };
    let mut run = |report: &mut Report| -> Result<()> {
        if request.dc_source.len() != n
            || request.initial_state.len() != n
            || request.state_scales.len() != n
            || request.equation_scales.len() != n
        {
            return Err(Error::Dimension);
        }
        finite(&request.dc_source)?;
        finite(&request.initial_state)?;
        if current_supplies.len() > 1024 {
            return Err(Error::Budget);
        }
        for supply in current_supplies {
            supply.voltage.validate(n)?;
            finite(&[supply.current_into_positive_a])?;
        }
        if request
            .state_scales
            .iter()
            .chain(&request.equation_scales)
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(Error::InvalidInput(
                "physical state and equation scales".into(),
            ));
        }
        if !(1..=2).contains(&request.tones.len())
            || request.input_per_tone_dbm.is_empty()
            || request.terminations.is_empty()
            || request.controls.maximum_points == 0
            || request.controls.maximum_points > 4096
            || request
                .input_per_tone_dbm
                .len()
                .checked_mul(request.terminations.len())
                .ok_or(Error::Budget)?
                > request.controls.maximum_points
        {
            return Err(Error::Budget);
        }
        finite(&request.input_per_tone_dbm)?;
        if request.input_per_tone_dbm.windows(2).any(|v| v[1] <= v[0]) {
            return Err(Error::InvalidInput(
                "strictly increasing power ladder".into(),
            ));
        }
        for (i, tone) in request.tones.iter().enumerate() {
            finite(&[tone.phase_rad])?;
            frequency(&request.lattice, &tone.mode)?;
            if request.tones[..i].iter().any(|t| t.mode == tone.mode) {
                return Err(Error::InvalidInput("duplicate driven tone".into()));
            }
        }
        positive(
            request.controls.compression_drop_db,
            "positive compression drop",
        )?;
        for supply in &request.supplies {
            supply.voltage.validate(n)?;
            if supply.branch_current_state >= n
                || ![-1., 1.].contains(&supply.current_into_positive_factor)
            {
                return Err(Error::InvalidInput(
                    "explicit DC supply current convention".into(),
                ));
            }
        }
        for (case_index, case) in request.terminations.iter().enumerate() {
            if case.id.is_empty()
                || case.id.len() > 256
                || request.terminations[..case_index]
                    .iter()
                    .any(|old| old.id == case.id)
                || case.source.port == case.load.port
            {
                return Err(Error::InvalidInput(
                    "distinct source/load case identities and ports".into(),
                ));
            }
            let terminated = TerminatedModel {
                circuit: model,
                source: &case.source,
                load: &case.load,
            };
            let (state_scales, equation_scales) = terminated.extend_scales(
                &request.state_scales,
                &request.equation_scales,
                request.termination_current_scale_a,
                request.termination_voltage_scale_v,
            )?;
            let m = terminated.dimension();
            let scaled = ScaledModel {
                model: terminated,
                state_scales,
                equation_scales,
            };
            scaled.validate()?;
            let mut initial = request.initial_state.clone();
            initial.resize(m, 0.);
            let initial = initial
                .iter()
                .zip(&scaled.state_scales)
                .map(|(x, s)| x / s)
                .collect::<Vec<_>>();
            let mut dc = request.dc_source.clone();
            dc.resize(m, 0.);
            let point = linear::operating_point(
                &scaled,
                &scaled.scale_source(&dc)?,
                &initial,
                &request.controls.harmonic_balance.newton,
            )?;
            if let Some(observer) = member_observer.as_deref_mut() {
                observer(AcceptedMember::Dc {
                    case_id: &case.id,
                    state: &point.state,
                })?;
            }
            let limits = &request.controls.harmonic_balance.limits;
            let mut warm = hb::Spectrum::zeros_accelerated(m, &request.lattice, limits)?;
            for (i, x) in point.state.iter().enumerate() {
                warm.set_accelerated(
                    &request.lattice,
                    limits,
                    i,
                    &vec![0; request.lattice.orders.len()],
                    hb::Fourier { re: *x, im: 0. },
                )?;
            }
            let mut result = CaseResult {
                id: case.id.clone(),
                source: case.source.clone(),
                load: case.load.clone(),
                points: Vec::new(),
                compression: None,
                ip3_lower: None,
                ip3_upper: None,
                ip3_refusal: None,
                saturation: None,
            };
            let case_outcome = (|| -> Result<()> {
                for &dbm in &request.input_per_tone_dbm {
                    let source = normalized_source(
                        m,
                        &request.lattice,
                        &dc,
                        &request.tones,
                        dbm,
                        &case.source,
                        &scaled.equation_scales,
                        limits,
                    )?;
                    let refined = if let Some(ladder) = &request.controls.refinement_ladder {
                        refinement::refine_ladder(
                            &scaled,
                            &request.lattice,
                            &source,
                            &request.controls.harmonic_balance,
                            Some(&warm),
                            ladder,
                            [
                                request.controls.aft_tolerance,
                                request.controls.harmonic_tolerance,
                            ],
                        )?
                    } else {
                        refinement::refine(
                            &scaled,
                            &request.lattice,
                            &source,
                            &request.controls.harmonic_balance,
                            Some(&warm),
                            request.controls.aft_tolerance,
                            request.controls.harmonic_tolerance,
                        )?
                    };
                    if let Some(observer) = member_observer.as_deref_mut() {
                        observer(AcceptedMember::Harmonic {
                            case_id: &case.id,
                            input_per_tone_dbm: dbm,
                            refined: &refined,
                        })?;
                    }
                    let drive =
                        refinement::embed(&request.lattice, &source, &refined.lattice, limits)?;
                    admit_periodic_power_lattice(
                        &refined.lattice,
                        &request.tones,
                        &request.controls,
                    )?;
                    let model_domain = domain_check(&scaled, &refined, &request.controls)?;
                    let output_spectral_refinement = spectral_check(
                        &refined,
                        &case.load.port,
                        &scaled.state_scales,
                        &request.controls,
                    )?;
                    let (orbit, raw_orbits) = orbit_check(
                        &scaled,
                        &drive,
                        &refined,
                        &case.load,
                        &request.tones,
                        &scaled.state_scales,
                        &request.controls,
                    )?;
                    if let Some(observer) = member_observer.as_deref_mut() {
                        observer(AcceptedMember::Orbits {
                            case_id: &case.id,
                            input_per_tone_dbm: dbm,
                            orbits: &raw_orbits,
                            options: &request.controls.orbit.time,
                        })?;
                    }
                    observer(DrivenOrbitReadback {
                        case_id: &case.id,
                        input_per_tone_dbm: dbm,
                        physical_state_scales: &scaled.state_scales,
                        physical_equation_scales: &scaled.equation_scales,
                        scaled_orbits: &raw_orbits,
                    })?;
                    let modes = refined.lattice.modes_accelerated(limits)?;
                    let frequencies = refined.lattice.frequencies_accelerated(limits)?;
                    let mut powers = Vec::new();
                    let mut output_fund = 0.;
                    let mut input_fund = 0.;
                    for (mode, f) in modes.iter().zip(frequencies) {
                        if f <= 0. {
                            continue;
                        }
                        let state = physical_coefficients(
                            &refined.spectrum,
                            &refined.lattice,
                            mode,
                            &scaled.state_scales,
                            limits,
                        )?;
                        let vin = case.source.port.phasor(&state)?;
                        let vout = case.load.port.phasor(&state)?;
                        let ys = case.source.admittance(f)?;
                        let yl = case.load.admittance(f)?;
                        let current = if let Some(tone) =
                            request.tones.iter().find(|tone| &tone.mode == mode)
                        {
                            Complex64::from_polar(
                                (2. * (10f64.powf(dbm / 10.) / 1000.) * ys.re).sqrt(),
                                tone.phase_rad,
                            )
                        } else {
                            Complex64::default()
                        };
                        let net = 2. * (vin * (current - ys * vin).conj()).re;
                        let output = 2. * vout.norm_sqr() * yl.re;
                        finite(&[net, output])?;
                        if request.tones.iter().any(|tone| &tone.mode == mode) {
                            output_fund += output;
                            input_fund += net;
                        }
                        powers.push(HarmonicPower {
                            mode: mode.clone(),
                            frequency_hz: f,
                            output_w: output,
                            net_input_w: net,
                        });
                    }
                    positive(input_fund, "positive measured net input power")?;
                    positive(output_fund, "resolved positive output fundamental")?;
                    let zero = vec![0; refined.lattice.orders.len()];
                    let dcstate = physical_coefficients(
                        &refined.spectrum,
                        &refined.lattice,
                        &zero,
                        &scaled.state_scales,
                        limits,
                    )?
                    .iter()
                    .map(|z| z.re)
                    .collect::<Vec<_>>();
                    let dc_power_breakdown = if request.supplies.is_empty()
                        && current_supplies.is_empty()
                    {
                        None
                    } else {
                        let voltage_source_powers_w = request
                            .supplies
                            .iter()
                            .map(|s| {
                                Ok(-s.voltage.voltage(&dcstate)?
                                    * dcstate[s.branch_current_state]
                                    * s.current_into_positive_factor)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let current_source_powers_w = current_supplies
                            .iter()
                            .map(|s| Ok(s.voltage.voltage(&dcstate)? * s.current_into_positive_a))
                            .collect::<Result<Vec<_>>>()?;
                        finite(&voltage_source_powers_w)?;
                        finite(&current_source_powers_w)?;
                        // Keep the original voltage-only accumulation unchanged.
                        let value = voltage_source_powers_w.iter().sum::<f64>()
                            + current_source_powers_w.iter().sum::<f64>();
                        positive(value, "positive measured net DC supply power")?;
                        Some(DcPowerBreakdown {
                            voltage_source_powers_w,
                            current_source_powers_w,
                            current_supplies: current_supplies.to_vec(),
                            net_delivered_w: value,
                        })
                    };
                    let supply = dc_power_breakdown
                        .as_ref()
                        .map(|power| power.net_delivered_w);
                    let source_z = request
                        .tones
                        .iter()
                        .map(|t| {
                            Ok((Complex64::new(1., 0.)
                                / case
                                    .source
                                    .admittance(frequency(&refined.lattice, &t.mode)?)?)
                            .into())
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let load_z = request
                        .tones
                        .iter()
                        .map(|t| {
                            let y = case
                                .load
                                .admittance(frequency(&refined.lattice, &t.mode)?)?;
                            if y.norm_sqr() == 0. {
                                return Err(Error::InvalidInput(
                                    "unresolved open load impedance".into(),
                                ));
                            }
                            Ok((Complex64::new(1., 0.) / y).into())
                        })
                        .collect::<Result<Vec<_>>>()?;
                    warm = refinement::embed(
                        &refined.lattice,
                        &refined.spectrum,
                        &request.lattice,
                        limits,
                    )?;
                    let available_input_w =
                        request.tones.len() as f64 * 10f64.powf(dbm / 10.) / 1000.;
                    let gain_input = match request.controls.gain_convention {
                        GainConvention::Transducer => available_input_w,
                        GainConvention::Operating => input_fund,
                    };
                    let saturation_refinement = request
                        .controls
                        .saturation
                        .as_ref()
                        .map(|_| {
                            saturation_refinement(
                                &refined,
                                &case.load,
                                &request.tones,
                                &scaled.state_scales,
                                &request.controls,
                            )
                        })
                        .transpose()?;
                    result.points.push(Point {
                        input_per_tone_dbm: dbm,
                        available_input_w,
                        net_input_w: input_fund,
                        output_fundamental_w: output_fund,
                        dc_supply_w: supply,
                        dc_power_breakdown,
                        gain_db: 10. * (output_fund / gain_input).log10(),
                        efficiency: supply.map(|p| output_fund / p),
                        pae: supply.map(|p| (output_fund - input_fund) / p),
                        harmonic_powers: powers,
                        source_impedance_ohms: source_z,
                        load_impedance_ohms: load_z,
                        orbit,
                        refined,
                        model_domain,
                        output_spectral_refinement,
                        saturation_refinement,
                    });
                }
                if let Some(controls) = &request.controls.saturation {
                    result.saturation = saturation(&result.points, controls)?;
                    if controls.require_plateau && result.saturation.is_none() {
                        return Err(Error::AnalysisFailure{stage:"saturation plateau was not observed within the admitted power ladder".into(),receipt:serde_json::json!(result)});
                    }
                }
                result.compression =
                    compression(&result.points, request.controls.compression_drop_db)?;
                if request.controls.require_compression_crossing && result.compression.is_none() {
                    return Err(Error::AnalysisFailure {
                        stage: "compression was not crossed within admitted power ladder".into(),
                        receipt: serde_json::json!(result),
                    });
                }
                if request.tones.len() == 2 {
                    match intercepts(
                        &result.points,
                        &request.tones,
                        request.controls.ip3_low_drive_points,
                        request.controls.ip3_slope_tolerance,
                    ) {
                        Ok((low, high)) => {
                            result.ip3_lower = Some(low);
                            result.ip3_upper = Some(high);
                        }
                        Err(error) => {
                            result.ip3_refusal = Some(error.to_string());
                            if request.controls.require_ip3 {
                                return Err(Error::AnalysisFailure {
                                    stage: "IP3 gate refused".into(),
                                    receipt: serde_json::json!(result),
                                });
                            }
                        }
                    }
                } else if request.controls.require_ip3 {
                    return Err(Error::InvalidInput("IP3 requires two tones".into()));
                }
                Ok(())
            })();
            report.cases.push(result);
            case_outcome?;
        }
        report.completed = true;
        Ok(())
    };
    let outcome = run(&mut report);
    report.complete_wall_s = started.elapsed().as_secs_f64();
    match outcome {
        Ok(()) => Ok(report),
        Err(error) => Err(Error::AnalysisFailure {
            stage: error.to_string(),
            receipt: serde_json::json!({"accepted":report,"failure":match error{Error::AnalysisFailure{receipt,..}=>receipt,_=>serde_json::Value::Null}}),
        }),
    }
}
fn compression(points: &[Point], drop: f64) -> Result<Option<rf::Compression>> {
    let Some(first) = points.first() else {
        return Ok(None);
    };
    let target = first.gain_db - drop;
    for i in 1..points.len() {
        if points[i - 1].gain_db > target && points[i].gain_db <= target {
            let fraction =
                (points[i - 1].gain_db - target) / (points[i - 1].gain_db - points[i].gain_db);
            return Ok(Some(rf::Compression {
                input_dbm: points[i - 1].input_per_tone_dbm
                    + fraction * (points[i].input_per_tone_dbm - points[i - 1].input_per_tone_dbm),
                output_dbm: 10. * (1000. * points[i - 1].output_fundamental_w).log10()
                    + fraction
                        * 10.
                        * (points[i].output_fundamental_w / points[i - 1].output_fundamental_w)
                            .log10(),
                lower_index: i - 1,
                upper_index: i,
                interpolated: true,
            }));
        }
    }
    Ok(None)
}
fn intercepts(
    points: &[Point],
    tones: &[Tone],
    count: usize,
    tolerance: f64,
) -> Result<(rf::ThirdOrderIntercept, rf::ThirdOrderIntercept)> {
    if count < 3 || count > points.len() {
        return Err(Error::InvalidInput(
            "prospective IP3 low-drive subset".into(),
        ));
    }
    let lower = tones[0]
        .mode
        .iter()
        .zip(&tones[1].mode)
        .map(|(a, b)| 2 * a - b)
        .collect::<Vec<_>>();
    let upper = tones[1]
        .mode
        .iter()
        .zip(&tones[0].mode)
        .map(|(a, b)| 2 * a - b)
        .collect::<Vec<_>>();
    let subset = |fund: &[i32], spur: &[i32]| -> Result<Vec<rf::IntermodPoint>> {
        points[..count]
            .iter()
            .map(|point| {
                let power = |mode: &[i32]| {
                    point
                        .harmonic_powers
                        .iter()
                        .find(|p| {
                            p.mode == mode || p.mode.iter().zip(mode).all(|(a, b)| a == &(-b))
                        })
                        .map(|p| p.output_w)
                        .filter(|p| *p > 0.)
                        .ok_or_else(|| {
                            Error::Unsupported("IP3 mode not retained or below resolution".into())
                        })
                };
                Ok(rf::IntermodPoint {
                    input_per_tone_dbm: point.input_per_tone_dbm,
                    fundamental_dbm: 10. * (1000. * power(fund)?).log10(),
                    im3_dbm: 10. * (1000. * power(spur)?).log10(),
                })
            })
            .collect()
    };
    Ok((
        rf::third_order_intercept(&subset(&tones[0].mode, &lower)?, tolerance)?,
        rf::third_order_intercept(&subset(&tones[1].mode, &upper)?, tolerance)?,
    ))
}
