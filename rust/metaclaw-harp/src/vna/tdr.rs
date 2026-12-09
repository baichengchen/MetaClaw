//! Uniform-grid time-domain measurements under the network's +jωt convention.
//! A real DC sample permits a Hermitian low-pass transform and a unit-step
//! response. Otherwise the transform is a complex envelope referred to the
//! first measured frequency. Its cumulative sum is an envelope step response.

use crate::incident_field::C0;
use crate::network::{Complex64, Network, Result};
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

#[path = "display_gate.rs"]
mod display_gate;
pub use display_gate::{DisplayGate, GateKind, apply_display_gate};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Auto,
    Lowpass,
    Bandpass,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Window {
    #[serde(alias = "rect")]
    Rectangular,
    #[default]
    Hann,
    Kaiser,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Gate {
    Time { start_ns: f64, stop_ns: f64 },
    Distance { start_mm: f64, stop_mm: f64 },
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TdrSettings {
    /// One-based scattering matrix indices.
    pub output_port: usize,
    pub input_port: usize,
    pub mode: Mode,
    pub window: Window,
    pub kaiser_beta: f64,
    pub velocity_factor: f64,
    pub gate: Option<Gate>,
}

impl Default for TdrSettings {
    fn default() -> Self {
        Self {
            output_port: 1,
            input_port: 1,
            mode: Mode::Auto,
            window: Window::Hann,
            kaiser_beta: 6.,
            velocity_factor: 1.,
            gate: None,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct TdrWaveform {
    pub output_port: usize,
    pub input_port: usize,
    pub mode: Mode,
    pub window: Window,
    /// Frequency represented by bin zero in the complex-envelope transform.
    pub carrier_hz: f64,
    pub period_ns: f64,
    pub bin_ns: f64,
    pub time_ns: Vec<f64>,
    /// Windowed impulse and its cumulative sum, prior to gating. Values are [re, im].
    pub impulse: Vec<[f64; 2]>,
    pub step: Vec<[f64; 2]>,
    pub step_kind: &'static str,
    /// Strongest windowed lobe, refined on the measured Fourier interpolant.
    pub peak_time_ns: Option<f64>,
    pub gate_ns: Option<[f64; 2]>,
}

fn period_ns(frequencies: &[f64]) -> Result<f64> {
    if frequencies.len() < 2 {
        return Err("TDR requires two or more frequency samples".into());
    }
    let start = frequencies[0];
    let df = (frequencies[frequencies.len() - 1] - start) / (frequencies.len() - 1) as f64;
    let period = 1e9 / df;
    if !period.is_finite() || period <= 0. {
        return Err("TDR sweep has an unrepresentable frequency step or time span".into());
    }
    for (k, &f) in frequencies.iter().enumerate() {
        let expected = df.mul_add(k as f64, start);
        // Admit decimal conversion and FP64 grid construction noise, capped
        // at one millionth of a bin even for large frequency offsets.
        let tolerance = (8. * f64::EPSILON * f).max(df * 1e-10).min(df * 1e-6);
        if (f - expected).abs() > tolerance {
            return Err("TDR requires uniformly spaced frequencies".into());
        }
    }
    Ok(period)
}

// I0(x) = sum ((x/2)^k / k!)^2. All terms are positive and beta <= 32.
fn i0(x: f64) -> f64 {
    let mut term = 1.;
    let mut sum = 1.;
    for k in 1..=96 {
        term *= (x / (2. * k as f64)).powi(2);
        sum += term;
        if term <= f64::EPSILON * sum {
            break;
        }
    }
    sum
}

fn window_value(window: Window, position: f64, beta: f64, i0_beta: f64) -> f64 {
    match window {
        Window::Rectangular => 1.,
        Window::Hann => 0.5 * (1. + (PI * position).cos()),
        Window::Kaiser => i0(beta * (1. - position * position).max(0.).sqrt()) / i0_beta,
    }
}

fn weights(settings: &TdrSettings, n: usize, lowpass: bool) -> Result<Vec<f64>> {
    if !(0.0..=32.0).contains(&settings.kaiser_beta) {
        return Err("TDR Kaiser beta must be between 0 and 32".into());
    }
    let mut weights = Vec::with_capacity(n);
    let normalizer = i0(settings.kaiser_beta);
    for k in 0..n {
        let fraction = k as f64 / (n - 1) as f64;
        let position = if lowpass {
            fraction
        } else {
            2. * fraction - 1.
        };
        weights.push(window_value(
            settings.window,
            position,
            settings.kaiser_beta,
            normalizer,
        ));
    }
    if !lowpass {
        // Calibrate the bandpass impulse height for an on-bin unit delay.
        // Lowpass instead retains unit gain at DC for its step amplitude.
        let gain = weights.iter().sum::<f64>() / n as f64;
        if gain <= 0. {
            return Err("TDR window has zero gain on this sweep".into());
        }
        for weight in &mut weights {
            *weight /= gain;
        }
    }
    Ok(weights)
}

fn spectrum(measured: &[Complex64], lowpass: bool) -> Vec<Complex64> {
    let mut bins = measured.to_vec();
    if lowpass {
        // Odd length gives each measured positive frequency its own conjugate
        // partner, including the generally complex last measured sample.
        bins.extend(measured[1..].iter().rev().map(|value| value.conj()));
    }
    bins
}

fn check_finite(values: &[Complex64]) -> Result<()> {
    if values
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("TDR transform exceeds the FP64 finite range".into());
    }
    Ok(())
}

fn cumulative_step(impulse: &[Complex64]) -> Result<Vec<[f64; 2]>> {
    let mut sum = Complex64::default();
    let mut step = Vec::with_capacity(impulse.len());
    for value in impulse {
        sum += value;
        if !sum.re.is_finite() || !sum.im.is_finite() {
            return Err("TDR step response exceeds the FP64 finite range".into());
        }
        step.push([sum.re, sum.im]);
    }
    Ok(step)
}

fn gate_bounds(settings: &TdrSettings, period: f64) -> Result<Option<[f64; 2]>> {
    if !(settings.velocity_factor > 0. && settings.velocity_factor <= 1.) {
        return Err("TDR velocity_factor must be in (0, 1]".into());
    }
    let Some(gate) = settings.gate else {
        return Ok(None);
    };
    let (start, stop) = match gate {
        Gate::Time { start_ns, stop_ns } => (start_ns, stop_ns),
        Gate::Distance { start_mm, stop_mm } => {
            let trips = if settings.output_port == settings.input_port {
                2.
            } else {
                1.
            };
            let ns_per_mm = trips * 1e6 / (C0 * settings.velocity_factor);
            (start_mm * ns_per_mm, stop_mm * ns_per_mm)
        }
    };
    if !(start >= 0. && start < stop && stop <= period * (1. + 8. * f64::EPSILON))
        || !stop.is_finite()
    {
        return Err(
            "TDR gate must have positive width within the unambiguous time span [0, 1/df]".into(),
        );
    }
    Ok(Some([start, stop.min(period)]))
}

/// Locate the largest discrete lobe, then maximize its finite Fourier series
/// within a single-bin neighborhood. This retains a meaningful delay marker
/// between samples without increasing the exported trace size.
fn peak_bin(impulse: &[Complex64], measured: &[Complex64], lowpass: bool) -> Option<f64> {
    let mut peak = 0;
    for (k, sample) in impulse.iter().enumerate() {
        if sample.norm() > impulse[peak].norm() {
            peak = k;
        }
    }
    let scale = measured
        .iter()
        .fold(0_f64, |a, z| a.max(z.re.abs()).max(z.im.abs()));
    if scale == 0. {
        return None;
    }
    // Scale first so the marker can compare magnitudes without overflow.
    let measured: Vec<_> = measured.iter().map(|z| z / scale).collect();
    let n = impulse.len() as f64;
    let value = |bin: f64| {
        let advance = Complex64::from_polar(1., TAU * bin / n);
        let mut rotation = advance;
        let mut sum = measured[0];
        for &sample in &measured[1..] {
            let product = sample * rotation;
            if lowpass {
                sum.re += 2. * product.re;
            } else {
                sum += product;
            }
            rotation *= advance;
        }
        sum.norm()
    };
    let ratio = (5_f64.sqrt() - 1.) / 2.;
    let (mut a, mut b) = (peak as f64 - 0.5, peak as f64 + 0.5);
    let mut left = b - ratio * (b - a);
    let mut right = a + ratio * (b - a);
    let (mut vl, mut vr) = (value(left), value(right));
    for _ in 0..26 {
        if vl > vr {
            b = right;
            right = left;
            vr = vl;
            left = b - ratio * (b - a);
            vl = value(left);
        } else {
            a = left;
            left = right;
            vl = vr;
            right = a + ratio * (b - a);
            vr = value(right);
        }
    }
    let refined = 0.5 * (a + b);
    // Snap to the sampled maximum at the search precision, including t = 0.
    if (peak as f64 - refined).abs() <= 4e-6 || value(peak as f64) >= value(refined) {
        Some(peak as f64)
    } else {
        Some(refined.rem_euclid(n))
    }
}

/// Returns the selected trace's windowed response. An optional inclusive
/// rectangular time gate acts on the untapered impulse, preserving the original
/// frequency calibration for a full-span gate, including Hann endpoint bins.
/// Other S parameters retain their exact values. Errors leave the input intact.
pub fn apply(network: &mut Network, settings: &TdrSettings) -> Result<TdrWaveform> {
    network.validate()?;
    if !(1..=network.ports).contains(&settings.output_port)
        || !(1..=network.ports).contains(&settings.input_port)
    {
        return Err("TDR requires one-based output_port and input_port in the network".into());
    }
    let index = (settings.output_port - 1, settings.input_port - 1);
    let period = period_ns(&network.frequencies_hz)?;
    let gate_ns = gate_bounds(settings, period)?;
    let carrier_hz = network.frequencies_hz[0];
    let has_real_dc = carrier_hz == 0. && network.s[0][index].im == 0.;
    let lowpass = match settings.mode {
        Mode::Auto => has_real_dc,
        Mode::Bandpass => false,
        Mode::Lowpass if has_real_dc => true,
        Mode::Lowpass => return Err("Lowpass TDR requires a measured real DC sample".into()),
    };
    let window = weights(settings, network.s.len(), lowpass)?;
    let measured: Vec<_> = network.s.iter().map(|s| s[index]).collect();
    let tapered: Vec<_> = measured.iter().zip(window).map(|(z, w)| z * w).collect();
    let mut impulse = spectrum(&tapered, lowpass);
    // network.validate() caps measured samples; at most 2*MAX_SAMPLES-1 bins.
    let n = impulse.len();
    let bin_ns = period / n as f64;
    let time_ns: Vec<_> = (0..n).map(|i| i as f64 * bin_ns).collect();
    let mut planner = FftPlanner::<f64>::new();
    let inverse = planner.plan_fft_inverse(n);
    inverse.process(&mut impulse);
    for value in &mut impulse {
        *value /= n as f64;
    }
    check_finite(&impulse)?;
    let step = cumulative_step(&impulse)?;
    let peak_time_ns = peak_bin(&impulse, &tapered, lowpass).map(|bin| bin * bin_ns);
    if let Some([start, stop]) = gate_ns {
        let epsilon = 8. * f64::EPSILON * period;
        let first = time_ns.partition_point(|&time| time < start - epsilon);
        let end = time_ns.partition_point(|&time| time <= stop + epsilon);
        if first >= end {
            return Err("TDR gate contains no time sample".into());
        }
        if first != 0 || end != n {
            let mut gated = spectrum(&measured, lowpass);
            inverse.process(&mut gated);
            gated[..first].fill(Complex64::default());
            gated[end..].fill(Complex64::default());
            for z in &mut gated[first..end] {
                *z /= n as f64;
                // Only roundoff can introduce an imaginary time sample in a
                // Hermitian transform. Keep its gated DC physical on re-use.
                if lowpass {
                    z.im = 0.;
                }
            }
            planner.plan_fft_forward(n).process(&mut gated);
            if lowpass {
                gated[0].im = 0.;
            }
            check_finite(&gated)?;
            for (matrix, value) in network.s.iter_mut().zip(gated) {
                matrix[index] = value;
            }
        }
    }
    Ok(TdrWaveform {
        output_port: settings.output_port,
        input_port: settings.input_port,
        mode: if lowpass {
            Mode::Lowpass
        } else {
            Mode::Bandpass
        },
        window: settings.window,
        carrier_hz,
        period_ns: period,
        bin_ns,
        time_ns,
        impulse: impulse.iter().map(|z| [z.re, z.im]).collect(),
        step,
        step_kind: if lowpass {
            "lowpass"
        } else {
            "complex_envelope"
        },
        peak_time_ns,
        gate_ns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{Matrix, WaveConvention};

    fn delay(f: f64, ns: f64) -> Complex64 {
        Complex64::from_polar(1., -TAU * f * (ns * 1e-9))
    }

    fn sweep(start: f64, n: usize, response: impl Fn(f64) -> Complex64) -> Network {
        let frequencies_hz: Vec<_> = (0..n).map(|i| start + 1e7 * i as f64).collect();
        Network {
            ports: 2,
            s: frequencies_hz
                .iter()
                .map(|&f| {
                    let mut matrix = Matrix::zeros(2, 2);
                    matrix[(0, 0)] = response(f);
                    matrix[(1, 0)] = response(f);
                    matrix[(0, 1)] = Complex64::new(0.2, 0.);
                    matrix
                })
                .collect(),
            frequencies_hz,
            reference_impedances: vec![Complex64::new(50., 0.); 2],
            convention: WaveConvention::Power,
        }
    }

    #[test]
    fn vna_tdr_taper_values_and_bandpass_impulse_gain() {
        let hann = weights(&TdrSettings::default(), 5, true).unwrap();
        let expected = [
            1.,
            0.5 + 0.5_f64.sqrt() / 2.,
            0.5,
            0.5 - 0.5_f64.sqrt() / 2.,
            0.,
        ];
        for (value, reference) in hann.iter().zip(expected) {
            assert!((value - reference).abs() < 2e-15);
        }
        let settings = TdrSettings {
            window: Window::Kaiser,
            ..Default::default()
        };
        let kaiser = weights(&settings, 5, true).unwrap();
        assert_eq!(kaiser[0], 1.);
        // 60-digit power series for I0(6) independently rounded to FP64.
        assert!((kaiser[4] - 1. / 67.23440697647798).abs() < 2e-16);
        for window in [Window::Hann, Window::Kaiser] {
            let mut network = sweep(1.003e9, 41, |_| Complex64::new(0.1, -0.3));
            let waveform = apply(
                &mut network,
                &TdrSettings {
                    window,
                    ..Default::default()
                },
            )
            .unwrap();
            let [re, im] = waveform.impulse[0];
            assert!((re - 0.1).abs() < 2e-15 && (im + 0.3).abs() < 2e-15);
            assert_eq!(waveform.peak_time_ns, Some(0.));
        }
    }

    #[test]
    fn vna_tdr_sub_bin_delay_lowpass_and_offset_bandpass() {
        let ns = 11.71875;
        for start in [0., 1_003_000_000.] {
            for window in [Window::Rectangular, Window::Hann, Window::Kaiser] {
                let mut network = sweep(start, 64, |f| 0.6 * delay(f, ns));
                let original = network.clone();
                let waveform = apply(
                    &mut network,
                    &TdrSettings {
                        window,
                        ..Default::default()
                    },
                )
                .unwrap();
                let errors_in_bins = (waveform.peak_time_ns.unwrap() - ns).abs() / waveform.bin_ns;
                assert!(
                    errors_in_bins < 1e-4,
                    "{window:?} start={start} error={errors_in_bins}"
                );
                assert_eq!(network, original);
                assert_eq!(waveform.carrier_hz, start);
                assert_eq!(waveform.period_ns, 100.);
                assert_eq!(waveform.time_ns.len(), if start == 0. { 127 } else { 64 });
                if start == 0. {
                    assert_eq!(waveform.mode, Mode::Lowpass);
                    let [re, im] = *waveform.step.last().unwrap();
                    assert!((re - 0.6).abs() < 1e-13 && im.abs() < 1e-13);
                } else {
                    assert_eq!(waveform.mode, Mode::Bandpass);
                    assert_eq!(waveform.step_kind, "complex_envelope");
                }
            }
        }
    }

    #[test]
    fn vna_tdr_time_gate_isolates_one_echo_and_preserves_other_traces() {
        for start in [0., 1_003_000_000.] {
            let n = 41;
            let bins = if start == 0. { 2 * n - 1 } else { n };
            let bin = 100. / bins as f64;
            let retained_ns = 8. * bin;
            let removed_ns = 23. * bin;
            let mut network = sweep(start, n, |f| {
                0.6 * delay(f, retained_ns) + 0.3 * delay(f, removed_ns)
            });
            let original = network.clone();
            let waveform = apply(
                &mut network,
                &TdrSettings {
                    output_port: 2,
                    gate: Some(Gate::Time {
                        start_ns: retained_ns - bin / 4.,
                        stop_ns: retained_ns + bin / 4.,
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(waveform.gate_ns.is_some());
            for (k, &f) in network.frequencies_hz.iter().enumerate() {
                assert!((network.s[k][(1, 0)] - 0.6 * delay(f, retained_ns)).norm() < 2e-13);
                assert_eq!(network.s[k][(0, 0)], original.s[k][(0, 0)]);
                assert_eq!(network.s[k][(0, 1)], original.s[k][(0, 1)]);
            }
        }
    }

    #[test]
    fn vna_tdr_distance_gate_accounts_for_reflection_and_velocity_factor() {
        for output_port in [1, 2] {
            let velocity_factor = 0.7;
            let trips = if output_port == 1 { 2. } else { 1. };
            let mm_per_ns = C0 * velocity_factor / (1e6 * trips);
            let mut network = sweep(1e9, 50, |f| delay(f, 20.) + 0.7 * delay(f, 40.));
            let waveform = apply(
                &mut network,
                &TdrSettings {
                    output_port,
                    velocity_factor,
                    gate: Some(Gate::Distance {
                        start_mm: 19. * mm_per_ns,
                        stop_mm: 21. * mm_per_ns,
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
            let bounds = waveform.gate_ns.unwrap();
            assert!((bounds[0] - 19.).abs() < 1e-13 && (bounds[1] - 21.).abs() < 1e-13);
            for (k, &f) in network.frequencies_hz.iter().enumerate() {
                assert!((network.s[k][(output_port - 1, 0)] - delay(f, 20.)).norm() < 2e-13);
            }
        }
    }

    #[test]
    fn vna_tdr_full_span_gate_preserves_hann_endpoints_and_zero_trace_has_no_peak() {
        let mut network = sweep(1e9, 41, |f| delay(f, 7.325));
        let original = network.clone();
        apply(
            &mut network,
            &TdrSettings {
                gate: Some(Gate::Time {
                    start_ns: 0.,
                    stop_ns: 100.,
                }),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(network, original);
        let zero = apply(
            &mut network,
            &TdrSettings {
                input_port: 2,
                output_port: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(zero.peak_time_ns.is_none());
    }

    #[test]
    fn vna_tdr_lowpass_rectangular_step_reaches_calibrated_load_at_expected_bin() {
        let n = 41;
        let mut network = sweep(0., n, |f| 0.3 * delay(f, 9. * 100. / (2 * n - 1) as f64));
        let waveform = apply(
            &mut network,
            &TdrSettings {
                window: Window::Rectangular,
                ..Default::default()
            },
        )
        .unwrap();
        for k in 0..waveform.impulse.len() {
            assert!((waveform.impulse[k][0] - if k == 9 { 0.3 } else { 0. }).abs() < 1e-13);
            assert!((waveform.step[k][0] - if k >= 9 { 0.3 } else { 0. }).abs() < 1e-13);
        }
    }

    #[test]
    fn vna_tdr_rejects_ambiguous_or_unmeasurable_requests_atomically() {
        let original = sweep(1e9, 41, |f| delay(f, 20.));
        let mut network = original.clone();
        for settings in [
            TdrSettings {
                mode: Mode::Lowpass,
                ..Default::default()
            },
            TdrSettings {
                output_port: 3,
                ..Default::default()
            },
            TdrSettings {
                velocity_factor: 0.,
                ..Default::default()
            },
            TdrSettings {
                kaiser_beta: f64::INFINITY,
                ..Default::default()
            },
            TdrSettings {
                gate: Some(Gate::Time {
                    start_ns: 0.1,
                    stop_ns: 0.2,
                }),
                ..Default::default()
            },
            TdrSettings {
                gate: Some(Gate::Time {
                    start_ns: 0.,
                    stop_ns: 100.1,
                }),
                ..Default::default()
            },
        ] {
            assert!(apply(&mut network, &settings).is_err());
            assert_eq!(network, original);
        }
        network.frequencies_hz[20] += 0.2e7;
        assert!(apply(&mut network, &TdrSettings::default()).is_err());
        let mut singleton = sweep(1e9, 1, |_| Complex64::default());
        assert!(apply(&mut singleton, &TdrSettings::default()).is_err());
        assert!(
            serde_json::from_str::<TdrSettings>(
                r#"{"gate":{"start_ns":1,"stop_ns":2,"start_mm":8}}"#
            )
            .is_err()
        );
    }
}
