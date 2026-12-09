//! VNA traces at the reported (real) reference impedances. All arrays share
//! the input Hz axis. Reflection traces use the other ports' matched loads.
use std::f64::consts::{PI, TAU};

use crate::network::{Complex64, Network, Result, scattering_metrics};
use serde::Serialize;

#[path = "markers.rs"]
mod markers;
pub use markers::{
    Bandwidth, Comparison, LimitMask, Marker, Markers, MaskMetric, MaskVerdict, RuleVerdict,
};

#[derive(Debug, Serialize)]
pub struct TraceAnalysis {
    pub traces: Vec<Trace>,
    pub diagnostics: Diagnostics,
    pub mask_verdict: MaskVerdict,
}

#[derive(Debug, Serialize)]
pub struct Diagnostics {
    pub max_singular_value: f64,
    pub max_reciprocity_error: f64,
    pub passive: bool,
    pub reciprocal: bool,
    pub reciprocity_tolerance: f64,
    pub sigma_max_by_frequency: Vec<f64>,
    pub reciprocity_error_by_frequency: Vec<f64>,
}

#[derive(Debug, Serialize)]
pub struct Trace {
    pub parameter: String,
    pub output_port: usize,
    pub input_port: usize,
    pub s_ri: Vec<[f64; 2]>,
    pub linear_mag: Vec<f64>,
    /// Null is minus infinity at a zero of S.
    pub log_mag_db: Vec<Option<f64>>,
    pub phase_deg: Vec<Option<f64>>,
    pub unwrapped_phase_deg: Vec<Option<f64>>,
    pub group_delay_ns: Vec<Option<f64>>,
    /// Only reflection traces carry VSWR, impedance and admittance arrays.
    /// Null VSWR denotes a magnitude >= 1 where a passive SWR is undefined.
    pub vswr: Option<Vec<Option<f64>>>,
    /// Matched-load driving-point quantities in rectangular [real, imaginary] form.
    /// An open has no finite Z; a short has no finite Y.
    pub impedance_ohm: Option<Vec<Option<[f64; 2]>>>,
    pub admittance_s: Option<Vec<Option<[f64; 2]>>>,
    pub markers: Markers,
}

fn finite_ri(z: Complex64) -> Option<[f64; 2]> {
    (z.re.is_finite() && z.im.is_finite()).then_some([z.re, z.im])
}

fn unwrap(phases: &[Option<f64>]) -> Vec<Option<f64>> {
    let mut last = None;
    phases
        .iter()
        .map(|&phase| {
            let Some(wrapped) = phase else {
                last = None;
                return None;
            };
            let value = match last {
                None => wrapped,
                Some((previous, unwrapped)) => {
                    let mut delta = wrapped - previous;
                    if delta > PI {
                        delta -= TAU;
                    }
                    if delta < -PI {
                        delta += TAU;
                    }
                    unwrapped + delta
                }
            };
            last = Some((wrapped, value));
            Some(value)
        })
        .collect()
}

/// First derivative of the local quadratic interpolant on an irregular grid.
/// Use a one-sided slope at each end of a contiguous nonzero-phase segment.
fn delay_ns(f: &[f64], phases: &[Option<f64>]) -> Vec<Option<f64>> {
    (0..f.len())
        .map(|i| {
            let y = phases[i]?;
            let left = i
                .checked_sub(1)
                .and_then(|j| Some((f[i] - f[j], y - phases[j]?)));
            let right = phases
                .get(i + 1)
                .copied()
                .flatten()
                .map(|v| (f[i + 1] - f[i], v - y));
            let slope = match (left, right) {
                (Some((a, da)), Some((b, db))) => {
                    (b / (a + b)) * (da / a) + (a / (a + b)) * (db / b)
                }
                (Some((a, da)), None) | (None, Some((a, da))) => da / a,
                (None, None) => return None,
            };
            let ns = (-1e9 / TAU) * slope;
            ns.is_finite().then_some(ns)
        })
        .collect()
}

fn trace(network: &Network, row: usize, col: usize) -> Result<Trace> {
    let reflection = row == col;
    let values = || network.s.iter().map(|s| s[(row, col)]);
    let linear_mag: Vec<_> = values().map(|s| s.norm()).collect();
    if linear_mag.iter().any(|v| !v.is_finite()) {
        return Err("VNA trace magnitude exceeds the FP64 range".into());
    }
    let log_mag_db = linear_mag
        .iter()
        .map(|&v| (v > 0.).then(|| 20. * v.log10()))
        .collect();
    let phases: Vec<_> = values()
        .map(|s| (s.re != 0. || s.im != 0.).then(|| s.arg()))
        .collect();
    let unwrapped = unwrap(&phases);
    let degrees = |ph: &[Option<f64>]| ph.iter().map(|v| v.map(f64::to_degrees)).collect();
    let vswr = reflection.then(|| {
        linear_mag
            .iter()
            .map(|&v| (v < 1.).then(|| (1. + v) / (1. - v)))
            .collect()
    });
    let z0 = network.reference_impedances[row].re;
    let one = Complex64::new(1., 0.);
    let impedance_ohm = reflection.then(|| {
        values()
            .map(|s| finite_ri((one + s).fdiv(one - s) * z0))
            .collect()
    });
    let admittance_s = reflection.then(|| {
        values()
            .map(|s| finite_ri((one - s).fdiv(one + s) / z0))
            .collect()
    });
    let markers = markers::find(&network.frequencies_hz, &linear_mag, reflection);
    Ok(Trace {
        parameter: format!("S{}{}", row + 1, col + 1),
        output_port: row + 1,
        input_port: col + 1,
        s_ri: values().map(|s| [s.re, s.im]).collect(),
        linear_mag,
        log_mag_db,
        phase_deg: degrees(&phases),
        unwrapped_phase_deg: degrees(&unwrapped),
        group_delay_ns: delay_ns(&network.frequencies_hz, &unwrapped),
        vswr,
        impedance_ohm,
        admittance_s,
        markers,
    })
}

fn diagnostics(network: &Network) -> Result<Diagnostics> {
    let mut sigma_max_by_frequency = Vec::with_capacity(network.s.len());
    let mut reciprocity_error_by_frequency = Vec::with_capacity(network.s.len());
    let mut max_singular_value: f64 = 0.;
    let mut max_reciprocity_error: f64 = 0.;
    for s in &network.s {
        let (sigma, residual) = scattering_metrics(s)?;
        sigma_max_by_frequency.push(sigma);
        reciprocity_error_by_frequency.push(residual);
        max_singular_value = max_singular_value.max(sigma);
        max_reciprocity_error = max_reciprocity_error.max(residual);
    }
    let reciprocity_tolerance = 1e-12;
    Ok(Diagnostics {
        max_singular_value,
        max_reciprocity_error,
        passive: max_singular_value <= 1.,
        reciprocal: max_reciprocity_error <= reciprocity_tolerance,
        reciprocity_tolerance,
        sigma_max_by_frequency,
        reciprocity_error_by_frequency,
    })
}

pub fn analyze(network: &Network, masks: &[LimitMask]) -> Result<TraceAnalysis> {
    network.validate()?;
    if network.ports > 4 || network.reference_impedances.iter().any(|z| z.im != 0.) {
        return Err(
            "VNA traces require one to four ports and real reporting reference impedances".into(),
        );
    }
    let mut traces = Vec::with_capacity(network.ports * network.ports);
    for row in 0..network.ports {
        for col in 0..network.ports {
            traces.push(trace(network, row, col)?);
        }
    }
    let mask_verdict = markers::evaluate(&network.frequencies_hz, &traces, masks)?;
    Ok(TraceAnalysis {
        traces,
        diagnostics: diagnostics(network)?,
        mask_verdict,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{Complex64 as C, Matrix, WaveConvention};

    fn one_port(frequencies_hz: Vec<f64>, s: Vec<C>) -> Network {
        Network {
            ports: 1,
            frequencies_hz,
            reference_impedances: vec![C::from(50.)],
            convention: WaveConvention::Power,
            s: s.into_iter()
                .map(|v| Matrix::from_element(1, 1, v))
                .collect(),
        }
    }

    #[test]
    fn reflection_trace_open_short_match_and_active_load() {
        let n = one_port(
            vec![1., 2., 3., 4., 5.],
            vec![
                C::from(0.),
                C::from(1.),
                C::from(-1.),
                C::new(0., 0.5),
                C::from(2.),
            ],
        );
        let result = analyze(&n, &[]).unwrap();
        let t = &result.traces[0];
        assert_eq!(t.s_ri[3], [0., 0.5]);
        assert_eq!(
            t.impedance_ohm.as_ref().unwrap()[..3],
            [Some([50., 0.]), None, Some([0., 0.])]
        );
        assert_eq!(
            t.admittance_s.as_ref().unwrap()[..3],
            [Some([0.02, 0.]), Some([0., 0.]), None]
        );
        let [re, im] = t.impedance_ohm.as_ref().unwrap()[3].unwrap();
        assert!((re - 30.).abs() < 1e-13 && (im - 40.).abs() < 1e-13);
        let [g, b] = t.admittance_s.as_ref().unwrap()[3].unwrap();
        assert!((g - 0.012).abs() < 1e-15 && (b + 0.016).abs() < 1e-15);
        assert_eq!(
            t.vswr.as_ref().unwrap(),
            &[Some(1.), None, None, Some(3.), None]
        );
        assert_eq!(t.log_mag_db[0], None);
        assert!((t.log_mag_db[3].unwrap() + 6.020599913279624).abs() < 1e-13);
        assert_eq!(t.phase_deg[0], None);
        assert_eq!(t.phase_deg[3], Some(90.));
        assert!(!result.diagnostics.passive);
        assert_eq!(result.mask_verdict.passed, None);
    }

    #[test]
    fn unwrapped_delay_irregular_grid_and_phase_zero() {
        let f = vec![0., 0.3e9, 0.55e9, 0.8e9, 1e9, 1.2e9];
        let mut s: Vec<_> = f
            .iter()
            .map(|&f| C::from_polar(0.8, -TAU * f * 1.1e-9))
            .collect();
        s[4] = C::from(0.);
        let trace = analyze(&one_port(f, s), &[]).unwrap().traces.remove(0);
        assert!((trace.unwrapped_phase_deg[3].unwrap() + 316.8).abs() < 1e-10);
        assert!((trace.phase_deg[3].unwrap() - 43.2).abs() < 1e-10);
        assert!(
            trace.group_delay_ns[..4]
                .iter()
                .all(|v| (v.unwrap() - 1.1).abs() < 1e-13)
        );
        assert_eq!(trace.group_delay_ns[4..], [None, None]);
        assert_eq!(trace.phase_deg[5], trace.unwrapped_phase_deg[5]);
    }

    #[test]
    fn peak_dip_widths_q_and_unbracketed_band() {
        let f: Vec<_> = (0..=8).map(|i| (100. + f64::from(i)) * 1e6).collect();
        let at_3 = 10_f64.powf(-3. / 20.);
        let at_10 = 10_f64.powf(-10. / 20.);
        let tx = [0., at_10, 0.6, at_3, 1., at_3, 0.6, at_10, 0.];
        let p = markers::find(&f, &tx, false);
        assert_eq!(p.f0_hz, Some(104e6));
        assert_eq!(p.max.frequency_hz, 104e6);
        assert_eq!(p.min.frequency_hz, 100e6);
        assert_eq!(p.bandwidth_3db.unwrap().width_hz, 2e6);
        assert_eq!(p.bandwidth_10db.unwrap().width_hz, 6e6);
        assert_eq!(p.loaded_q, Some(52.));
        let dip = markers::find(&f, &[1., at_3, 0.5, at_10, 0., at_10, 0.5, at_3, 1.], true);
        assert_eq!(dip.bandwidth_10db.unwrap().width_hz, 2e6);
        assert_eq!(dip.bandwidth_3db.unwrap().width_hz, 6e6);
        assert!(dip.loaded_q.is_none());
        let partial = markers::find(&f[..5], &tx[2..7], false);
        assert!(partial.bandwidth_3db.is_some() && partial.bandwidth_10db.is_none());
        assert!(markers::find(&f, &[1.; 9], false).f0_hz.is_none());
    }

    #[test]
    fn lossless_through_at_the_strict_passivity_boundary() {
        for ports in 1..=4 {
            let mut network = Network {
                ports,
                frequencies_hz: vec![1e9],
                reference_impedances: vec![C::from(75.); ports],
                convention: WaveConvention::Power,
                s: vec![Matrix::from_fn(ports, ports, |r, c| {
                    if (r + 1) % ports == c {
                        C::ONE
                    } else {
                        C::ZERO
                    }
                })],
            };
            let lossless = diagnostics(&network).unwrap();
            assert_eq!(lossless.max_singular_value, 1.);
            assert!(lossless.passive);
            network.s[0][(0, 1 % ports)] = C::from(1_f64.next_up());
            assert!(!diagnostics(&network).unwrap().passive);
        }
    }

    #[test]
    fn singular_value_and_reciprocity_at_selected_reference() {
        let mut n = touchstone::read(
            "# Hz S RI R 75\n1 0 0 0.8 0 0.8 0 0 0\n2 0.7 0 0.7 0 0.6 0 0.6 0",
            Some(2),
        )
        .unwrap();
        let analysis = analyze(&n, &[]).unwrap();
        let d = analysis.diagnostics;
        assert!((d.sigma_max_by_frequency[0] - 0.8).abs() < 2e-15);
        // Rank-one matrix. Its single nonzero singular value equals its Frobenius norm.
        assert!((d.max_singular_value - 1.7_f64.sqrt()).abs() < 2e-15);
        assert!(!d.passive && !d.reciprocal);
        assert!((d.max_reciprocity_error - 0.1).abs() < 2e-15);
        assert!(analysis.traces[1].impedance_ohm.is_none());
        n.s.truncate(1);
        n.frequencies_hz.truncate(1);
        let d = diagnostics(&n).unwrap();
        assert!(d.passive && d.reciprocal);
    }

    #[test]
    fn masks_cover_edges_strictness_zeros_and_bad_inputs() {
        let n = one_port(
            vec![1., 2., 3.],
            vec![C::from(0.), C::from(0.5), C::from(1.)],
        );
        let mut rule = LimitMask {
            parameter: "S11".into(),
            metric: MaskMetric::ReturnLossDb,
            op: Comparison::Gt,
            limit_db: 0.,
            f_min_hz: 1.,
            f_max_hz: 3.,
        };
        let eval = |rule: &LimitMask| {
            analyze(&n, std::slice::from_ref(rule))
                .map(|v| v.mask_verdict.rules.into_iter().next().unwrap())
        };
        let v = eval(&rule).unwrap();
        assert!(!v.passed);
        assert_eq!(
            (v.evaluated_points, v.violations, v.worst_frequency_hz),
            (3, 1, 3.)
        );
        rule.op = Comparison::Ge;
        assert!(eval(&rule).unwrap().passed);
        rule.f_min_hz = 1.5;
        rule.f_max_hz = 2.25;
        let v = eval(&rule).unwrap();
        assert_eq!(v.evaluated_points, 3);
        assert!((v.worst_value_db.unwrap() + 20. * 0.625_f64.log10()).abs() < 1e-13);
        rule.f_min_hz = 1.;
        rule.f_max_hz = 1.;
        let v = eval(&rule).unwrap();
        assert!(v.passed && v.worst_value_db.is_none() && v.evaluated_points == 1);
        rule.op = Comparison::Lt;
        assert!(!eval(&rule).unwrap().passed);
        rule.f_max_hz = 4.;
        assert!(eval(&rule).is_err());
        rule.f_max_hz = 3.;
        rule.metric = MaskMetric::InsertionLossDb;
        assert!(eval(&rule).is_err());
        rule.parameter = "S12".into();
        assert!(eval(&rule).is_err());
    }
}
