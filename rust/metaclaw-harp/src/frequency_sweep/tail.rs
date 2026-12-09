//! Scalar port-spectrum extrapolation from the observed record and its free decay.

use super::{
    rational::{C64, FitError, FitResult, PassivityReport, Resonance},
    time_record::{PortTimeRecord, dft},
};
use nalgebra::{DMatrix, DVector, SVD, Schur};
use std::f64::consts::TAU;

const P: usize = 32;
const SV_TOL: f64 = 1e-9;
const M_MAX: usize = 8;
const L_MAX: usize = 16_384;
const RES_MAX: f64 = 1e-6;
const QUIET: f64 = 1e-6;
const DECAYED: f64 = 1e-12;
const R_MAX: f64 = 1.0 - 1e-12;
const IMAG_MAX: f64 = 1e-8;
const PASSIVITY_TOL: f64 = 1e-6;
const EXCITATION_REFUSAL: &str =
    "Incident port spectrum does not excite the full requested fitting band.";
const WINDOW_REFUSAL: &str = "Tail window is not a sum of decaying exponentials.";
const POLE_REFUSAL: &str = "Tail model has a non-decaying pole.";

fn error(message: &str) -> FitError {
    FitError(message.into())
}

fn finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn peak(samples: &[f64]) -> f64 {
    samples.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

fn band_valid([lo, hi]: [f64; 2]) -> bool {
    lo.is_finite() && hi.is_finite() && lo > 0.0 && lo < hi
}

#[derive(Clone, Debug)]
pub struct TailModel {
    pub window_start: usize,
    pub window_len: usize,
    pub poles_z: Vec<C64>,
    pub amplitudes: Vec<C64>,
    /// S1 through S4 relative to S0, or empty for the decayed shortcut.
    pub singular_value_ratios: Vec<f64>,
    pub fit_residual: f64,
}

impl TailModel {
    pub fn maximum_pole_modulus(&self) -> f64 {
        self.poles_z.iter().map(|z| z.norm()).fold(0.0, f64::max)
    }
}

/// `window_start` is the earliest allowed record index after source shutoff.
pub fn fit_tail(
    incident: &[f64],
    reflected: &[f64],
    window_start: usize,
    band_lo_hz: f64,
    dt_s: f64,
) -> FitResult<TailModel> {
    if incident.len() != reflected.len()
        || incident.iter().chain(reflected).any(|x| !x.is_finite())
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !band_lo_hz.is_finite()
        || band_lo_hz <= 0.0
        || band_lo_hz * dt_s >= 0.5
    {
        return Err(error(
            "Tail fitting requires finite, equally sized, uniformly timed port records.",
        ));
    }
    let start = window_start.max(incident.len().saturating_sub(L_MAX));
    let length = incident.len().saturating_sub(start);
    if length < (4 * (P + 1)).max((2.0 / (band_lo_hz * dt_s)).ceil() as usize) {
        return Err(error("Tail window is too short."));
    }
    if peak(&incident[start..]) > QUIET * peak(incident) {
        return Err(error("Source is still active in the tail window."));
    }
    let scale = peak(&reflected[start..]);
    let mut model = TailModel {
        window_start: start,
        window_len: length,
        poles_z: Vec::new(),
        amplitudes: Vec::new(),
        singular_value_ratios: Vec::new(),
        fit_residual: 0.0,
    };
    if scale <= DECAYED * peak(reflected) {
        return Ok(model);
    }
    let y: Vec<_> = reflected[start..].iter().map(|v| v / scale).collect();
    let hankel = DMatrix::from_fn(length - P, P + 1, |i, j| y[i + j]);
    let svd = SVD::try_new(hankel, false, true, f64::EPSILON, 100_000)
        .ok_or_else(|| error(WINDOW_REFUSAL))?;
    let first = svd.singular_values[0];
    let count = svd
        .singular_values
        .iter()
        .filter(|&&s| s > SV_TOL * first)
        .count();
    if count > M_MAX {
        return Err(error("Tail needs more than 8 exponentials."));
    }
    model.singular_value_ratios = svd
        .singular_values
        .iter()
        .skip(1)
        .take(4)
        .map(|&s| s / first)
        .collect();
    let right = svd.v_t.expect("right singular vectors requested");
    let v1 = DMatrix::from_fn(P, count, |i, j| right[(j, i)]);
    let v2 = DMatrix::from_fn(P, count, |i, j| right[(j, i + 1)]);
    let inverse = SVD::try_new(v1, true, true, f64::EPSILON, 100_000)
        .ok_or_else(|| error(WINDOW_REFUSAL))?
        .pseudo_inverse(f64::EPSILON * P as f64)
        .map_err(|_| error(WINDOW_REFUSAL))?;
    let schur =
        Schur::try_new(inverse * v2, f64::EPSILON, 100_000).ok_or_else(|| error(WINDOW_REFUSAL))?;
    model.poles_z = schur.complex_eigenvalues().iter().copied().collect();
    if model
        .poles_z
        .iter()
        .any(|z| !finite(*z) || z.norm() >= R_MAX || z.norm() == 0.0)
    {
        return Err(error(POLE_REFUSAL));
    }
    let logs: Vec<_> = model.poles_z.iter().map(|z| z.ln()).collect();
    let z = DMatrix::from_fn(length, count, |i, j| (logs[j] * i as f64).exp());
    let observed = DVector::from_iterator(length, y.iter().map(|&v| C64::new(v, 0.0)));
    let svd = SVD::try_new(z.clone(), true, true, f64::EPSILON, 100_000)
        .ok_or_else(|| error(WINDOW_REFUSAL))?;
    let amplitudes = svd
        .solve(
            &observed,
            f64::EPSILON * length as f64 * svd.singular_values[0],
        )
        .map_err(|_| error(WINDOW_REFUSAL))?;
    let prediction = z * &amplitudes;
    model.fit_residual = (&prediction - &observed).norm() / observed.norm();
    if !model.fit_residual.is_finite()
        || model.fit_residual > RES_MAX
        || prediction
            .iter()
            .any(|v| !finite(*v) || v.im.abs() > IMAG_MAX)
    {
        return Err(error(WINDOW_REFUSAL));
    }
    model.amplitudes = amplitudes.iter().map(|&c| c * scale).collect();
    if model.amplitudes.iter().any(|&c| !finite(c)) {
        return Err(error(WINDOW_REFUSAL));
    }
    Ok(model)
}

#[derive(Clone, Copy, Debug)]
pub struct TailEstimate<'a> {
    pub dt_s: f64,
    pub band_hz: [f64; 2],
    pub incident: &'a [f64],
    pub reflected: &'a [f64],
    pub tail: &'a TailModel,
}

impl TailEstimate<'_> {
    fn validate(&self) -> FitResult<()> {
        if !band_valid(self.band_hz)
            || !self.dt_s.is_finite()
            || self.dt_s <= 0.0
            || self.band_hz[1] * self.dt_s >= 0.5
            || self.incident.is_empty()
            || self.incident.len() != self.reflected.len()
            || self.tail.window_start.checked_add(self.tail.window_len) != Some(self.incident.len())
            || self.tail.poles_z.len() != self.tail.amplitudes.len()
            || self
                .tail
                .poles_z
                .iter()
                .any(|z| !finite(*z) || z.norm() >= R_MAX || z.norm() == 0.0)
            || self.tail.amplitudes.iter().any(|&c| !finite(c))
        {
            return Err(error("Tail estimate is outside its supported bounds."));
        }
        Ok(())
    }

    fn tail_dft(&self, f: f64) -> C64 {
        let theta = -TAU * f * self.dt_s;
        let step = C64::from_polar(1.0, theta);
        let phase = C64::from_polar(self.dt_s, theta * self.incident.len() as f64);
        self.tail
            .poles_z
            .iter()
            .zip(&self.tail.amplitudes)
            .map(|(&z, &c)| {
                c * (z.ln() * self.tail.window_len as f64).exp() / (C64::new(1.0, 0.0) - z * step)
            })
            .sum::<C64>()
            * phase
    }

    fn spectrum(&self, f: f64) -> (C64, C64) {
        (
            dft(self.incident, self.dt_s, f, 0),
            dft(self.reflected, self.dt_s, f, 0),
        )
    }

    fn divide(numerator: C64, incident: C64) -> FitResult<C64> {
        if !finite(incident) || incident.norm() == 0.0 {
            return Err(error(EXCITATION_REFUSAL));
        }
        let scale = incident.norm();
        let s = if (f64::MIN_POSITIVE.sqrt()..=f64::MAX.sqrt()).contains(&scale) {
            numerator / incident
        } else {
            (numerator / scale) / (incident / scale)
        };
        if !finite(s) {
            return Err(error("Tail estimate is not finite."));
        }
        Ok(s)
    }

    pub fn evaluate(&self, f: f64) -> FitResult<C64> {
        self.validate()?;
        if !(self.band_hz[0]..=self.band_hz[1]).contains(&f) {
            return Err(error("Frequency lies outside the admitted tail band."));
        }
        let (a, b) = self.spectrum(f);
        Self::divide(b + self.tail_dft(f), a)
    }

    pub fn poles_per_s(&self) -> Vec<C64> {
        self.tail
            .poles_z
            .iter()
            .map(|z| z.ln() / self.dt_s)
            .collect()
    }

    pub fn resonances(&self) -> Vec<Resonance> {
        self.poles_per_s()
            .into_iter()
            .filter(|p| p.im > 0.0)
            .map(|p| Resonance {
                frequency_hz: p.im / TAU,
                decay_rate_per_s: -p.re,
                q: p.im / (-2.0 * p.re),
            })
            .collect()
    }

    fn pole_frequencies(&self) -> impl Iterator<Item = f64> + '_ {
        self.resonances()
            .into_iter()
            .flat_map(|r| {
                [
                    -8., -4., -2., -1., -0.5, -0.25, 0., 0.25, 0.5, 1., 2., 4., 8.,
                ]
                .map(|o| r.frequency_hz + o * r.decay_rate_per_s / TAU)
            })
            .filter(|f| (self.band_hz[0]..=self.band_hz[1]).contains(f))
    }

    pub fn passivity_report(&self, points: usize, tol: f64) -> FitResult<PassivityReport> {
        self.validate()?;
        if !(1025..=1_000_001).contains(&points) || !(0.0..=1e-3).contains(&tol) {
            return Err(error(
                "Tail passivity sampling is outside its supported bounds.",
            ));
        }
        let frequencies = grid(self.band_hz, points);
        let mut spectra = vec![[C64::default(); 2]; points];
        add_spectra(
            &frequencies,
            &mut spectra,
            self.dt_s,
            self.incident,
            self.reflected,
            0,
        );
        let mut report = passivity_start(self.band_hz[0]);
        for (&f, [a, b]) in frequencies.iter().zip(spectra) {
            observe_sigma(
                &mut report,
                f,
                Self::divide(b + self.tail_dft(f), a)?.norm(),
            );
        }
        self.check_pole_passivity(&mut report)?;
        report.sampled_passive = report.maximum_singular_value <= 1.0 + tol;
        Ok(report)
    }

    fn check_pole_passivity(&self, report: &mut PassivityReport) -> FitResult<()> {
        for f in self.pole_frequencies() {
            observe_sigma(report, f, self.evaluate(f)?.norm());
        }
        Ok(())
    }
}

fn passivity_start(lo: f64) -> PassivityReport {
    PassivityReport {
        stable: true,
        sampled_passive: false,
        bounded_real_passive: false,
        hamiltonian_axis_separation: None,
        maximum_singular_value: 0.0,
        worst_frequency_hz: lo,
        samples: 0,
    }
}

fn observe_sigma(report: &mut PassivityReport, f: f64, sigma: f64) {
    report.samples += 1;
    if sigma > report.maximum_singular_value {
        report.maximum_singular_value = sigma;
        report.worst_frequency_hz = f;
    }
}

fn grid([lo, hi]: [f64; 2], points: usize) -> Vec<f64> {
    let mut frequencies: Vec<_> = (0..points - 1)
        .map(|i| lo + (hi - lo) * i as f64 / (points - 1) as f64)
        .collect();
    frequencies.push(hi);
    frequencies
}

fn add_spectra(
    frequencies: &[f64],
    sums: &mut [[C64; 2]],
    dt: f64,
    incident: &[f64],
    reflected: &[f64],
    first: usize,
) {
    let chunk = sums.len().div_ceil(8);
    std::thread::scope(|scope| {
        for (fs, sums) in frequencies.chunks(chunk).zip(sums.chunks_mut(chunk)) {
            scope.spawn(move || {
                for (&f, [a, b]) in fs.iter().zip(sums) {
                    *a += dft(incident, dt, f, first);
                    *b += dft(reflected, dt, f, first);
                }
            });
        }
    });
}

#[derive(Clone, Debug)]
pub struct TailStopPolicy {
    pub band_hz: [f64; 2],
    pub pulse_end_samples: usize,
    pub minimum_samples: usize,
    pub checkpoint_every_samples: usize,
    pub checkpoint_growth: f64,
    pub consecutive_agreements: usize,
    pub target_complex_error: f64,
    pub passivity_points: usize,
    pub minimum_incident_spectrum_fraction: f64,
}

impl TailStopPolicy {
    pub fn validate(&self) -> FitResult<()> {
        if !band_valid(self.band_hz)
            || self.minimum_samples < 8 * M_MAX + 4
            || self.checkpoint_every_samples < 100
            || !(1.0..=2.0).contains(&self.checkpoint_growth)
            || !(2..=16).contains(&self.consecutive_agreements)
            || !(1e-8..=0.1).contains(&self.target_complex_error)
            || !(4097..=1_000_001).contains(&self.passivity_points)
            || !(1e-12..=0.1).contains(&self.minimum_incident_spectrum_fraction)
        {
            return Err(error(
                "Tail early-stop policy is outside its supported bounds.",
            ));
        }
        Ok(())
    }

    /// Next checkpoint in native steps. The record's extra zero is excluded.
    pub fn next_checkpoint(&self, previous_steps: usize, dt: f64) -> usize {
        if previous_steps == 0 {
            let periods = (10.0 / (dt * self.band_hz[0])).ceil() as usize;
            self.minimum_samples
                .saturating_sub(1)
                .max(self.pulse_end_samples.saturating_mul(2))
                .max(periods)
        } else {
            previous_steps
                .saturating_add(self.checkpoint_every_samples)
                .max((self.checkpoint_growth * previous_steps as f64).ceil() as usize)
        }
    }
}

#[derive(Clone, Debug)]
pub struct TailCheckpoint {
    pub samples: usize,
    pub tail: Option<TailModel>,
    pub exponentials: usize,
    pub successive_difference: Option<f64>,
    pub estimated_complex_error: Option<f64>,
    pub maximum_singular_value: Option<f64>,
    pub tail_share: Option<f64>,
    pub consecutive_agreements: usize,
    pub stop: bool,
    pub refusal: Option<String>,
    /// Identified tail diagnostics, retained even when the estimate is refused.
    pub singular_value_ratios: Vec<f64>,
    pub fit_residual: Option<f64>,
    pub maximum_pole_modulus: Option<f64>,
}

#[derive(Debug)]
struct Previous {
    samples: usize,
    tail: TailModel,
    scattering: Vec<C64>,
    resonances: Vec<Resonance>,
}

#[derive(Debug)]
pub struct TailStopMonitor {
    policy: TailStopPolicy,
    frequencies: Vec<f64>,
    spectra: Vec<[C64; 2]>,
    previous: Option<Previous>,
    last_samples: usize,
    agreed: usize,
    terminal: bool,
    dt_s: Option<f64>,
}

impl TailStopMonitor {
    pub fn new(policy: TailStopPolicy) -> FitResult<Self> {
        policy.validate()?;
        Ok(Self {
            frequencies: grid(policy.band_hz, policy.passivity_points),
            spectra: vec![[C64::default(); 2]; policy.passivity_points],
            policy,
            previous: None,
            last_samples: 0,
            agreed: 0,
            terminal: false,
            dt_s: None,
        })
    }

    pub fn checkpoint(&mut self, record: &PortTimeRecord) -> FitResult<Option<TailCheckpoint>> {
        if self.terminal {
            return Err(error(
                "A completed rational stop monitor cannot consume more samples.",
            ));
        }
        let n = record.len();
        let dt = record.dt_s();
        if n < self.last_samples {
            return Err(error(
                "Rational stop monitor cannot rewind its port record.",
            ));
        }
        if self.dt_s.is_some_and(|previous| previous != dt) || dt * self.policy.band_hz[1] >= 0.5 {
            return Err(error(
                "Tail stop monitor requires a fixed clock resolving the requested band.",
            ));
        }
        if n.saturating_sub(1)
            < self
                .policy
                .next_checkpoint(self.last_samples.saturating_sub(1), dt)
        {
            return Ok(None);
        }
        let first = self.last_samples;
        add_spectra(
            &self.frequencies,
            &mut self.spectra,
            dt,
            &record.incident()[first..],
            &record.reflected()[first..],
            first,
        );
        self.last_samples = n;
        self.dt_s = Some(dt);
        let mut report = TailCheckpoint {
            samples: n,
            tail: None,
            exponentials: 0,
            successive_difference: None,
            estimated_complex_error: None,
            maximum_singular_value: None,
            tail_share: None,
            consecutive_agreements: 0,
            stop: false,
            refusal: None,
            singular_value_ratios: Vec::new(),
            fit_residual: None,
            maximum_pole_modulus: None,
        };
        match self.evaluate(record, &mut report) {
            Ok(previous) => {
                let agrees = report
                    .estimated_complex_error
                    .is_some_and(|e| e <= self.policy.target_complex_error);
                self.agreed = if agrees { self.agreed + 1 } else { 0 };
                self.previous = Some(previous);
                report.consecutive_agreements = self.agreed;
                report.stop = self.agreed >= self.policy.consecutive_agreements;
                self.terminal = report.stop;
            }
            Err(err) => {
                self.agreed = 0;
                self.previous = None;
                report.refusal = Some(err.to_string());
            }
        }
        Ok(Some(report))
    }

    fn evaluate(
        &self,
        record: &PortTimeRecord,
        report: &mut TailCheckpoint,
    ) -> FitResult<Previous> {
        let tail = fit_tail(
            record.incident(),
            record.reflected(),
            self.policy.pulse_end_samples.saturating_add(1),
            self.policy.band_hz[0],
            record.dt_s(),
        )?;
        report.exponentials = tail.poles_z.len();
        report
            .singular_value_ratios
            .clone_from(&tail.singular_value_ratios);
        report.fit_residual = Some(tail.fit_residual);
        report.maximum_pole_modulus = Some(tail.maximum_pole_modulus());
        let estimate = TailEstimate {
            dt_s: record.dt_s(),
            band_hz: self.policy.band_hz,
            incident: record.incident(),
            reflected: record.reflected(),
            tail: &tail,
        };
        let peak_a = self
            .spectra
            .iter()
            .map(|[a, _]| a.norm())
            .fold(0.0, f64::max);
        let min_a = peak_a * self.policy.minimum_incident_spectrum_fraction;
        if peak_a == 0.0
            || self
                .spectra
                .iter()
                .any(|[a, _]| !finite(*a) || a.norm() < min_a)
        {
            return Err(error(EXCITATION_REFUSAL));
        }
        let mut passivity = passivity_start(self.policy.band_hz[0]);
        let mut share: f64 = 0.0;
        let mut scattering = Vec::with_capacity(self.frequencies.len());
        for (&f, &[a, b]) in self.frequencies.iter().zip(&self.spectra) {
            let omitted = estimate.tail_dft(f);
            let s = TailEstimate::divide(b + omitted, a)?;
            scattering.push(s);
            share = share.max(omitted.norm() / a.norm());
            observe_sigma(&mut passivity, f, s.norm());
        }
        estimate.check_pole_passivity(&mut passivity)?;
        report.maximum_singular_value = Some(passivity.maximum_singular_value);
        report.tail_share = Some(share);
        if passivity.maximum_singular_value > 1.0 + PASSIVITY_TOL {
            return Err(error("Tail estimate is not passive on the requested band."));
        }
        let resonances = estimate.resonances();
        if let Some(previous) = &self.previous {
            let old = TailEstimate {
                incident: &record.incident()[..previous.samples],
                reflected: &record.reflected()[..previous.samples],
                tail: &previous.tail,
                ..estimate
            };
            let mut difference = scattering
                .iter()
                .zip(&previous.scattering)
                .map(|(&a, &b)| (a - b).norm())
                .fold(0.0, f64::max);
            for f in resonances
                .iter()
                .chain(&previous.resonances)
                .map(|r| r.frequency_hz)
            {
                if (self.policy.band_hz[0]..=self.policy.band_hz[1]).contains(&f) {
                    difference = difference.max((estimate.evaluate(f)? - old.evaluate(f)?).norm());
                }
            }
            report.successive_difference = Some(difference);
            report.estimated_complex_error = Some(difference);
        }
        report.tail = Some(tail.clone());
        Ok(Previous {
            samples: record.len(),
            tail,
            scattering,
            resonances,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        frequency_sweep::rational::{FitOptions, fit_time_series},
        prepare::{gaussian_source, ramped_cw_source},
    };

    const DT: f64 = 3.0e-12;
    const F0: f64 = 8.0e9;
    const BAND: [f64; 2] = [0.997 * F0, 1.003 * F0];
    const PULSE_END: usize = 15_916;
    const STEPS: usize = 80_000;
    const BACKGROUND_POLE: f64 = 0.999;
    const BACKGROUND_RESIDUE: f64 = 0.021;
    const DIRECT: f64 = -0.9;

    fn mode(frequency: f64, q: f64, gain: f64) -> (C64, C64) {
        let w = TAU * frequency;
        let p = C64::new(-w / (2.0 * q), w * (1.0 - 1.0 / (4.0 * q * q)).sqrt());
        let a = (p * DT).exp();
        (a, C64::from_polar(gain * (1.0 - a.norm()), w * DT))
    }

    fn gaussian() -> Vec<f64> {
        let mut incident = vec![0.0];
        incident.extend(gaussian_source(STEPS, DT, 1.0, F0, 0.005 * F0, 0.0).unwrap());
        incident
    }

    fn reflected(incident: &[f64], modes: &[(C64, C64)]) -> Vec<f64> {
        let mut background = 0.0;
        let mut state = vec![C64::default(); modes.len()];
        incident
            .iter()
            .map(|&a| {
                let mut b = DIRECT * a + BACKGROUND_RESIDUE * background;
                background = BACKGROUND_POLE * background + a;
                for (x, &(pole, residue)) in state.iter_mut().zip(modes) {
                    b += 2.0 * (residue * *x).re;
                    *x = pole * *x + a;
                }
                b
            })
            .collect()
    }

    fn truth(f: f64, modes: &[(C64, C64)]) -> C64 {
        let z = C64::from_polar(1.0, TAU * f * DT);
        let mut s = C64::new(DIRECT, 0.0) + BACKGROUND_RESIDUE / (z - BACKGROUND_POLE);
        for &(pole, residue) in modes {
            s += residue / (z - pole) + residue.conj() / (z - pole.conj());
        }
        s
    }

    fn synthetic(modes: &[(C64, C64)], exponentials: usize, maximum_error: f64) {
        let a = gaussian();
        let b = reflected(&a, modes);
        let mut record = PortTimeRecord::new(DT, a.len()).unwrap();
        let policy = TailStopPolicy {
            band_hz: BAND,
            pulse_end_samples: PULSE_END,
            minimum_samples: 5001,
            checkpoint_every_samples: 5000,
            checkpoint_growth: 1.1,
            consecutive_agreements: 2,
            target_complex_error: 0.005,
            passivity_points: 4097,
            minimum_incident_spectrum_fraction: 1e-4,
        };
        let mut monitor = TailStopMonitor::new(policy).unwrap();
        for (index, steps) in [31_832, 36_832, 41_832].into_iter().enumerate() {
            let n = steps + 1;
            let first = record.len();
            record
                .append_waves(first, &a[first..n], &b[first..n])
                .unwrap();
            let checkpoint = monitor.checkpoint(&record).unwrap().unwrap();
            assert_eq!(checkpoint.refusal, None);
            assert_eq!(checkpoint.exponentials, exponentials);
            assert_eq!(checkpoint.consecutive_agreements, index);
            assert_eq!(checkpoint.stop, index == 2);
            if exponentials == 2 && index == 1 {
                assert!(
                    checkpoint.estimated_complex_error.unwrap() <= 1e-6,
                    "{checkpoint:?}"
                );
            }
            if checkpoint.stop {
                let tail = checkpoint.tail.unwrap();
                let model = TailEstimate {
                    dt_s: DT,
                    band_hz: BAND,
                    incident: &a[..n],
                    reflected: &b[..n],
                    tail: &tail,
                };
                let mut maximum: f64 = 0.0;
                let mut maximum_truth: f64 = 0.0;
                for f in grid(BAND, 4097) {
                    let exact = truth(f, modes);
                    maximum = maximum.max((model.evaluate(f).unwrap() - exact).norm());
                    maximum_truth = maximum_truth.max(exact.norm());
                }
                eprintln!(
                    "Synthetic {exponentials} exponentials: maximum error {maximum:e}, maximum truth sigma {maximum_truth}"
                );
                assert!(maximum <= maximum_error, "maximum error {maximum:e}");
                if exponentials == 2 {
                    assert!((maximum_truth - 0.97725).abs() <= 1e-5);
                }
                assert!(model.evaluate(BAND[1] + 1.0).is_err());
                assert!(monitor.checkpoint(&record).is_err());
            }
        }
    }

    #[test]
    fn tail_single_mode_with_capacitive_background() {
        synthetic(&[mode(F0, 2000.0, 1.6)], 2, 1e-9);
    }

    #[test]
    fn tail_two_close_modes() {
        synthetic(
            &[mode(F0, 2000.0, 1.6), mode(F0 * 1.0015, 3000.0, 0.5)],
            4,
            1e-7,
        );
    }

    #[test]
    fn old_pair_class_cannot_fit_background() {
        let modes = [mode(F0, 2000.0, 1.6)];
        let a = gaussian();
        let b = reflected(&a, &modes);
        if let Ok(model) = fit_time_series(DT, &a, &b, &FitOptions::for_band(BAND, 2)) {
            let maximum = grid(BAND, 4097)
                .into_iter()
                .map(|f| (model.evaluate(f).unwrap() - truth(f, &modes)).norm())
                .fold(0.0, f64::max);
            assert!(maximum >= 0.1, "unexpected old-class error {maximum:e}");
        }
    }

    #[test]
    fn tail_refuses_active_source_and_growing_mode() {
        let n = 41_833;
        let mut cw = vec![0.0];
        cw.extend(ramped_cw_source(n - 1, DT, 1.0, F0, 4.0).unwrap());
        assert_eq!(
            fit_tail(&cw, &cw, PULSE_END + 1, BAND[0], DT)
                .unwrap_err()
                .0,
            "Source is still active in the tail window."
        );
        let a = gaussian();
        let growing: Vec<_> = (0..n)
            .map(|j| {
                if j <= PULSE_END {
                    0.0
                } else {
                    1.00001_f64.powi(j as i32) * (TAU * F0 * DT * j as f64).cos()
                }
            })
            .collect();
        assert_eq!(
            fit_tail(&a[..n], &growing, PULSE_END + 1, BAND[0], DT)
                .unwrap_err()
                .0,
            POLE_REFUSAL
        );
    }

    #[test]
    fn tail_accepts_zero_decay_and_refuses_noise_rank() {
        let n = 41_833;
        let a = gaussian();
        let mut b = reflected(&a[..n], &[mode(F0, 2000.0, 1.6)]);
        b[PULSE_END + 1..].fill(0.0);
        let tail = fit_tail(&a[..n], &b, PULSE_END + 1, BAND[0], DT).unwrap();
        assert!(tail.poles_z.is_empty());
        let model = TailEstimate {
            dt_s: DT,
            band_hz: BAND,
            incident: &a[..n],
            reflected: &b,
            tail: &tail,
        };
        let (incident, reflected) = model.spectrum(F0);
        assert_eq!(model.evaluate(F0).unwrap(), reflected / incident);
        let mut seed = 0x4f2d_8b1e_316c_8a93_u64;
        for value in &mut b[PULSE_END + 1..] {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *value = (seed >> 11) as f64 * (1.0 / (1_u64 << 52) as f64) - 1.0;
        }
        assert_eq!(
            fit_tail(&a[..n], &b, PULSE_END + 1, BAND[0], DT)
                .unwrap_err()
                .0,
            "Tail needs more than 8 exponentials."
        );
    }
}
