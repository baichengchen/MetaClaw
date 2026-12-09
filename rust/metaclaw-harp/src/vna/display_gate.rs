//! Desktop VNA display gate. A tapered time aperture acts on the windowed
//! bandpass impulse. A unit reflection at the gate center calibrates each
//! recovered frequency bin, including the band edges. This differs from the
//! native TDR's rectangular gate on the untapered impulse.
use super::{
    Complex64, FftPlanner, Mode, Network, PI, Result, TAU, TdrWaveform, Window, check_finite,
    cumulative_step, i0, peak_bin, window_value,
};
use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum GateKind {
    Bandpass,
    Notch,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DisplayGate {
    /// Sij selects output i and input j; "all" processes the whole matrix.
    pub parameter: String,
    pub start_s: f64,
    pub stop_s: f64,
    pub kind: GateKind,
    pub window: Window,
}

impl DisplayGate {
    fn indices(&self, ports: usize) -> Result<Vec<(usize, usize)>> {
        if self.parameter == "all" {
            return Ok((0..ports)
                .flat_map(|i| (0..ports).map(move |j| (i, j)))
                .collect());
        }
        if let [b'S', i @ b'1'..=b'4', j @ b'1'..=b'4'] = self.parameter.as_bytes() {
            let ij = ((i - b'1') as usize, (j - b'1') as usize);
            if ij.0 < ports && ij.1 < ports {
                return Ok(vec![ij]);
            }
        }
        Err("Gate parameter must be all or an Sij present in the network".into())
    }
}

/// Interpolate a complex trace between grids with shared endpoints.
fn interpolate(source: &[f64], values: &[Complex64], target: &[f64]) -> Vec<Complex64> {
    let mut j = 0;
    target
        .iter()
        .map(|&x| {
            while j + 1 < source.len() - 1 && source[j + 1] < x {
                j += 1;
            }
            let fraction = (x - source[j]) / (source[j + 1] - source[j]);
            values[j] * (1. - fraction) + values[j + 1] * fraction
        })
        .collect()
}

// The display samples the Hann taper half a sample inside each zero so the
// endpoint bins participate in the reference normalization.
fn display_window(window: Window, n: usize) -> Vec<f64> {
    let width = if window == Window::Hann { n } else { n - 1 } as f64;
    let i0_beta = i0(6.);
    (0..n)
        .map(|k| {
            let x = (2. * k as f64 - (n - 1) as f64) / width;
            window_value(window, x, 6., i0_beta)
        })
        .collect()
}

// Unpadded measurement-bin waveform, consistently displayed about t=0.
fn centered_waveform(
    measured: &[Complex64],
    weights: &[f64],
    carrier_hz: f64,
    period_s: f64,
    gate: &DisplayGate,
    ij: (usize, usize),
    planner: &mut FftPlanner<f64>,
) -> Result<TdrWaveform> {
    let n = measured.len();
    let tapered: Vec<_> = measured.iter().zip(weights).map(|(z, w)| *z * *w).collect();
    let mut impulse = tapered.clone();
    planner.plan_fft_inverse(n).process(&mut impulse);
    let gain: f64 = weights.iter().sum();
    for v in &mut impulse {
        *v /= gain;
    }
    check_finite(&impulse)?;
    let period_ns = period_s * 1e9;
    let bin_ns = period_ns / n as f64;
    let peak_time_ns = peak_bin(&impulse, &tapered, false).map(|bin| {
        (if bin >= n as f64 / 2. {
            bin - n as f64
        } else {
            bin
        }) * bin_ns
    });
    impulse.rotate_left(n.div_ceil(2));
    let step = cumulative_step(&impulse)?;
    Ok(TdrWaveform {
        output_port: ij.0 + 1,
        input_port: ij.1 + 1,
        mode: Mode::Bandpass,
        window: gate.window,
        carrier_hz,
        period_ns,
        bin_ns,
        time_ns: (0..n)
            .map(|k| (k as f64 - (n / 2) as f64) * bin_ns)
            .collect(),
        impulse: impulse.iter().map(|v| [v.re, v.im]).collect(),
        step,
        step_kind: "complex_envelope",
        peak_time_ns,
        gate_ns: Some([gate.start_s * 1e9, gate.stop_s * 1e9]),
    })
}

/// Apply the desktop display gate atomically to the selected S parameter(s).
/// Nonuniform measurements are interpolated onto an equally spaced grid for
/// the FFT and returned on their original frequencies. The pre-gate waveform
/// shows the selected parameter, or S11 when parameter is "all".
pub fn apply_display_gate(network: &mut Network, gate: &DisplayGate) -> Result<TdrWaveform> {
    network.validate()?;
    let n = network.s.len();
    if n < 2 || !(1..=4).contains(&network.ports) {
        return Err(
            "Display gating requires at least two frequencies and one to four ports".into(),
        );
    }
    let indices = gate.indices(network.ports)?;
    let frequencies = &network.frequencies_hz;
    let first = frequencies[0];
    let last = frequencies[n - 1];
    let df = (last - first) / (n - 1) as f64;
    let period = 1. / df;
    let width = gate.stop_s - gate.start_s;
    if !(width > 0.
        && width < period
        && (period * 1e9).is_finite()
        && (gate.start_s * 1e9).is_finite()
        && (gate.stop_s * 1e9).is_finite())
    {
        return Err(
            "Display gate width must be positive and shorter than 1/df, with finite time limits"
                .into(),
        );
    }
    let center = (gate.start_s + width / 2.).rem_euclid(period);
    let uniform: Vec<_> = (0..n)
        .map(|k| {
            if k == n - 1 {
                last
            } else {
                first + k as f64 * df
            }
        })
        .collect();
    if uniform.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err("Display gate frequency spacing is too small to represent".into());
    }
    let resample = frequencies
        .iter()
        .zip(&uniform)
        .any(|(x, y)| (x - y).abs() > 1e-3 * df);
    let size = (4 * n).next_power_of_two().max(256);
    let weights = display_window(gate.window, n);
    let edge = (2. * period / n as f64).min(width);
    let shape: Vec<_> = (0..size)
        .map(|m| {
            let t = (m as f64 / size as f64) * period - center;
            let t = t - (t / period).round() * period;
            let beyond = t.abs() - width / 2.;
            if beyond <= -edge / 2. {
                1.
            } else if beyond >= edge / 2. {
                0.
            } else {
                0.5 * (1. - (PI * beyond / edge).sin())
            }
        })
        .collect();
    let mut planner = FftPlanner::<f64>::new();
    let inverse = planner.plan_fft_inverse(size);
    let forward = planner.plan_fft_forward(size);
    let through = |input: &[Complex64]| -> Result<Vec<Complex64>> {
        let mut bins = vec![Complex64::default(); size];
        for ((v, z), w) in bins.iter_mut().zip(input).zip(&weights) {
            *v = *z * *w;
        }
        inverse.process(&mut bins);
        for (bin, aperture) in bins.iter_mut().zip(&shape) {
            *bin *= aperture / size as f64;
        }
        forward.process(&mut bins);
        bins.truncate(n);
        check_finite(&bins)?;
        Ok(bins)
    };
    // Normalize by the gated version of a unit echo delayed to the center.
    let reference: Vec<_> = (0..n)
        .map(|k| Complex64::from_polar(1., -TAU * (center / period) * k as f64))
        .collect();
    let mut normalization = through(&reference)?;
    for (z, phase) in normalization.iter_mut().zip(&reference) {
        *z *= phase.conj();
    }
    let max_gain = normalization.iter().fold(0_f64, |a, z| a.max(z.norm()));
    if normalization
        .iter()
        .any(|z| z.norm() <= max_gain * (64. * f64::EPSILON))
    {
        return Err("Display gate has singular unit-reflection normalization".into());
    }
    let mut waveform = None;
    let mut results = Vec::with_capacity(indices.len());
    for ij in indices {
        let values: Vec<_> = network.s.iter().map(|s| s[ij]).collect();
        let measured = if resample {
            interpolate(frequencies, &values, &uniform)
        } else {
            values
        };
        if waveform.is_none() {
            waveform = Some(centered_waveform(
                &measured,
                &weights,
                first,
                period,
                gate,
                ij,
                &mut planner,
            )?);
        }
        let mut filtered = through(&measured)?;
        for ((value, reference), original) in filtered.iter_mut().zip(&normalization).zip(&measured)
        {
            let pass = *value / reference;
            *value = match gate.kind {
                GateKind::Bandpass => pass,
                GateKind::Notch => original - pass,
            };
        }
        let filtered = if resample {
            interpolate(&uniform, &filtered, frequencies)
        } else {
            filtered
        };
        check_finite(&filtered)?;
        results.push((ij, filtered));
    }
    let waveform = waveform.ok_or("Display gate has no selected trace")?;
    for (ij, filtered) in results {
        for (s, value) in network.s.iter_mut().zip(filtered) {
            s[ij] = value;
        }
    }
    Ok(waveform)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{Matrix, WaveConvention};

    fn network(n: usize, response: impl Fn(f64, usize, usize, usize) -> Complex64) -> Network {
        let frequencies_hz: Vec<_> = (0..n).map(|k| 1e9 + 1e7 * k as f64).collect();
        let s = frequencies_hz
            .iter()
            .enumerate()
            .map(|(k, &f)| Matrix::from_fn(2, 2, |i, j| response(f, k, i, j)))
            .collect();
        Network {
            ports: 2,
            frequencies_hz,
            s,
            reference_impedances: vec![Complex64::new(50., 0.); 2],
            convention: WaveConvention::Power,
        }
    }

    #[test]
    fn vna_display_gate_negative_delay_all_ports_unit_reference_and_notch() {
        let delay = -12.5e-9;
        let input = network(65, |f, _, i, j| {
            Complex64::from_polar(0.15 * (1 + 2 * i + j) as f64, -TAU * f * delay)
        });
        for kind in [GateKind::Bandpass, GateKind::Notch] {
            for window in [Window::Rectangular, Window::Hann, Window::Kaiser] {
                let mut filtered = input.clone();
                let gate = DisplayGate {
                    parameter: "all".into(),
                    start_s: delay - 6e-9,
                    stop_s: delay + 6e-9,
                    kind,
                    window,
                };
                let waveform = apply_display_gate(&mut filtered, &gate).unwrap();
                assert_eq!((waveform.output_port, waveform.input_port), (1, 1));
                assert_eq!(waveform.time_ns[32], 0.);
                assert!((waveform.peak_time_ns.unwrap() - delay * 1e9).abs() < 1e-4);
                for (before, after) in input.s.iter().zip(&filtered.s) {
                    for (x, y) in before.iter().zip(after.iter()) {
                        let expected = if kind == GateKind::Bandpass {
                            *x
                        } else {
                            Complex64::default()
                        };
                        assert!(
                            (*y - expected).norm() < 2e-12,
                            "{kind:?} {window:?} {y:?} {expected:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn vna_display_gate_desktop_reference_nonuniform_and_band_edge_samples() {
        let mut input = network(9, |_, k, _, _| {
            let x = k as f64;
            Complex64::new(
                (x * 0.37).cos() * (0.35 + x * 0.02),
                (x * 0.41).sin() * 0.29,
            )
        });
        input.frequencies_hz[3] += 2.5e6;
        // applyTimeGate in the desktop VNA on these exact original frequencies.
        let cases = [
            (
                "rect",
                [
                    [0.3549141365249339, 0.010901754588554637],
                    [0.1222615447099383, 0.2841313496879965],
                    [-0.42078331538795705, -0.0222530071089954],
                ],
            ),
            (
                "hann",
                [
                    [0.3532323431238214, 0.01563170567945191],
                    [0.11327943245823206, 0.28132696456313233],
                    [-0.35050625923159706, 0.0052731103127799],
                ],
            ),
            (
                "kaiser",
                [
                    [0.3515912698688922, 0.01596161886429671],
                    [0.1122183036577106, 0.28031167786035704],
                    [-0.3403786782497232, 0.012025540667625657],
                ],
            ),
        ];
        for (window, expected) in cases {
            let body = serde_json::json!({"parameter":"S21","start_s":-16e-9,"stop_s":7e-9,"kind":"bandpass","window":window});
            let mut filtered = input.clone();
            let waveform =
                apply_display_gate(&mut filtered, &serde_json::from_value(body).unwrap()).unwrap();
            assert_eq!((waveform.output_port, waveform.input_port), (2, 1));
            assert_eq!(filtered.frequencies_hz, input.frequencies_hz);
            for (k, [re, im]) in [0, 3, 8].into_iter().zip(expected) {
                assert!((filtered.s[k][(1, 0)] - Complex64::new(re, im)).norm() < 2e-13);
                assert_eq!(filtered.s[k][(0, 1)], input.s[k][(0, 1)]);
            }
        }
    }

    #[test]
    fn vna_display_gate_rejects_invalid_settings_and_late_overflow_atomically() {
        let input = network(40, |_, _, i, j| {
            Complex64::new(if i == 1 && j == 1 { f64::MAX } else { 0.5 }, 0.)
        });
        let mut gate = DisplayGate {
            parameter: "S01".into(),
            start_s: -10e-9,
            stop_s: 10e-9,
            kind: GateKind::Bandpass,
            window: Window::Rectangular,
        };
        let mut filtered = input.clone();
        assert!(apply_display_gate(&mut filtered, &gate).is_err());
        gate.parameter = "all".into();
        assert!(apply_display_gate(&mut filtered, &gate).is_err());
        assert_eq!(filtered, input);
        gate.parameter = "S21".into();
        gate.start_s = -60e-9;
        gate.stop_s = 61e-9;
        assert!(apply_display_gate(&mut filtered, &gate).is_err());
        assert_eq!(filtered, input);
    }
}
