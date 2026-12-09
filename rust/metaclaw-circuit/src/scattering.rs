//! Small-signal power-wave ports on an actual DAE linearization, with positive real
//! references. Peak phasors use a=(V+RI)/(2sqrt(2R)), b=(V-RI)/(2sqrt(2R)).
//! Thus P=|a|²-|b|². Reference terminations are an RF measurement fixture and do
//! not silently load the DC operating point. No device equations are replaced.
//! Basis: Marks/Williams, NIST J.Res.97(5), sec.5, equations121–124:
//! https://pmc.ncbi.nlm.nih.gov/articles/PMC4914227/
use crate::{DaeModel, Error, Result, finite, hb::Fourier, linear, numerics::NewtonOptions};
use nalgebra::DMatrix;
use num_complex::Complex64 as Z;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Port {
    pub id: String,
    pub positive: Option<usize>,
    pub negative: Option<usize>,
    pub reference_ohms: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrequencyPoint {
    pub frequency_hz: f64,
    /// Output-port-major S[output][incident], with the explicit port roster.
    pub s: Vec<Vec<Fourier>>,
    pub normalized_mna_residuals: Vec<f64>,
    pub normalized_mna_residual_limits: Vec<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub schema: String,
    pub phasor_convention: String,
    pub wave_normalization: String,
    pub reference_terminations: String,
    pub ports: Vec<Port>,
    pub responses: Vec<FrequencyPoint>,
    pub linearizations: usize,
    pub factorizations: usize,
    pub solved_rhs: usize,
    pub physical_qualified: bool,
}

/// Scales are the actual physical-per-normalized coordinates of the supplied
/// model and point, not independent changes to the device or its port impedance.
#[allow(clippy::too_many_arguments)]
pub fn analyze(
    model: &impl DaeModel,
    point: &linear::OperatingPoint,
    options: &NewtonOptions,
    node_count: usize,
    state_scales: &[f64],
    equation_scales: &[f64],
    ports: &[Port],
    frequencies_hz: &[f64],
) -> Result<Report> {
    let n = model.dimension();
    options.validate()?;
    if n == 0
        || n > 256
        || node_count == 0
        || node_count > n
        || state_scales.len() != n
        || equation_scales.len() != n
        || ports.is_empty()
        || ports.len() > 32
        || frequencies_hz.is_empty()
        || frequencies_hz.len() > 256
        || ports.len() * frequencies_hz.len() > 4096
        || ports.len() * ports.len() * frequencies_hz.len() > 65536
    {
        return Err(Error::Budget);
    }
    finite(state_scales)?;
    finite(equation_scales)?;
    finite(frequencies_hz)?;
    if state_scales.iter().chain(equation_scales).any(|v| *v <= 0.)
        || frequencies_hz
            .iter()
            .enumerate()
            .any(|(i, f)| *f <= 0. || i > 0 && *f <= frequencies_hz[i - 1])
    {
        return Err(Error::InvalidInput(
            "positive scales and increasing scattering frequencies required".into(),
        ));
    }
    let mut ids = std::collections::BTreeSet::new();
    for p in ports {
        if p.id.is_empty()
            || p.id.len() > 64
            || !p
                .id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
            || !ids.insert(&p.id)
            || p.positive == p.negative
            || p.positive
                .into_iter()
                .chain(p.negative)
                .any(|i| i >= node_count)
            || !p.reference_ohms.is_finite()
            || !(1e-9..=1e12).contains(&p.reference_ohms)
        {
            return Err(Error::InvalidInput(
                "scattering port identity, electrical terminals or real positive reference".into(),
            ));
        }
    }
    model.admit_frequencies(frequencies_hz)?;
    let lin = linear::linearize_with_state_limit(model, point, options, 256)?;
    let mut reference = DMatrix::<f64>::zeros(n, n);
    let mut rhs = DMatrix::<Z>::zeros(n, ports.len());
    for (j, p) in ports.iter().enumerate() {
        let ends = [(p.positive, 1.), (p.negative, -1.)];
        for (row, sign) in ends {
            if let Some(row) = row {
                rhs[(row, j)] = Z::new(
                    sign * 2. * (2. / p.reference_ohms).sqrt() / equation_scales[row],
                    0.,
                );
                for (column, other_sign) in ends {
                    if let Some(column) = column {
                        reference[(row, column)] += sign * other_sign / p.reference_ohms
                            * state_scales[column]
                            / equation_scales[row];
                    }
                }
            }
        }
    }
    let mut responses = Vec::with_capacity(frequencies_hz.len());
    for &frequency_hz in frequencies_hz {
        let omega = std::f64::consts::TAU * frequency_hz;
        let mut matrix = DMatrix::from_fn(n, n, |r, c| {
            Z::new(
                lin.conductance[(r, c)] + reference[(r, c)],
                omega * lin.capacitance[(r, c)],
            )
        });
        for (r, c, v) in linear::frequency_correction(model, frequency_hz)? {
            matrix[(r, c)] += v;
        }
        if matrix
            .iter()
            .chain(rhs.iter())
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        let solved = matrix.clone().lu().solve(&rhs).ok_or(Error::Singular)?;
        if solved
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        let residual = &matrix * &solved - &rhs;
        let norms: Vec<f64> = (0..ports.len())
            .map(|j| residual.column(j).norm())
            .collect();
        let limits: Vec<f64> = (0..ports.len())
            .map(|j| {
                options
                    .absolute_tolerance
                    .max(options.relative_tolerance * rhs.column(j).norm())
            })
            .collect();
        if norms
            .iter()
            .zip(&limits)
            .any(|(r, limit)| !r.is_finite() || *r > *limit)
        {
            return Err(Error::AnalysisFailure {
                stage: "small-signal scattering MNA residual".into(),
                receipt: serde_json::json!({"frequency_hz":frequency_hz,"residuals":norms,"limits":limits}),
            });
        }
        let mut s = vec![vec![Fourier::default(); ports.len()]; ports.len()];
        for (i, p) in ports.iter().enumerate() {
            for j in 0..ports.len() {
                let physical = |terminal: Option<usize>| {
                    terminal.map_or(Z::new(0., 0.), |r| solved[(r, j)] * state_scales[r])
                };
                let value = (physical(p.positive) - physical(p.negative))
                    / (2. * p.reference_ohms).sqrt()
                    - if i == j {
                        Z::new(1., 0.)
                    } else {
                        Z::new(0., 0.)
                    };
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(Error::NonFinite);
                }
                s[i][j] = value.into();
            }
        }
        responses.push(FrequencyPoint {
            frequency_hz,
            s,
            normalized_mna_residuals: norms,
            normalized_mna_residual_limits: limits,
        });
    }
    Ok(Report {
        schema: "metaclaw.small-signal-scattering/1".into(),
        phasor_convention: "peak exp(+j omega t)".into(),
        wave_normalization: "a=(V+RI)/(2sqrt(2R)); b=(V-RI)/(2sqrt(2R)); P=abs(a)^2-abs(b)^2"
            .into(),
        reference_terminations: "RF-only Norton references; original DC operating point unchanged"
            .into(),
        ports: ports.to_vec(),
        linearizations: 1,
        factorizations: frequencies_hz.len(),
        solved_rhs: frequencies_hz.len() * ports.len(),
        responses,
        physical_qualified: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{Element, Network};
    fn resistor(p: usize, n: Option<usize>, ohms: f64) -> Element {
        Element::Resistor {
            positive: Some(p),
            negative: n,
            ohms,
        }
    }
    fn port(id: &str, p: usize, r: f64) -> Port {
        Port {
            id: id.into(),
            positive: Some(p),
            negative: None,
            reference_ohms: r,
        }
    }
    fn run(network: &Network, ports: &[Port], f: &[f64]) -> Report {
        let point = linear::OperatingPoint {
            state: vec![0.; network.dimension()],
            source: vec![0.; network.dimension()],
            residual_norm: 0.,
            iterations: 0,
        };
        analyze(
            network,
            &point,
            &NewtonOptions::default(),
            network.node_count,
            &vec![1.; network.dimension()],
            &vec![1.; network.dimension()],
            ports,
            f,
        )
        .unwrap()
    }
    fn z(v: Fourier) -> Z {
        Z::new(v.re, v.im)
    }
    #[test]
    fn exact_one_port_and_frequency_dependent_rc() {
        for r in [10., 50.] {
            let model = Network {
                node_count: 1,
                elements: vec![resistor(0, None, r)],
            };
            assert!(
                (z(run(&model, &[port("P1", 0, 50.)], &[1e6]).responses[0].s[0][0])
                    - Z::new((r - 50.) / (r + 50.), 0.))
                .norm()
                    < 1e-10
            );
        }
        let model = Network {
            node_count: 1,
            elements: vec![
                resistor(0, None, 50.),
                Element::Capacitor {
                    positive: Some(0),
                    negative: None,
                    farads: 1e-12,
                },
            ],
        };
        for response in run(&model, &[port("P1", 0, 50.)], &[1e6, 1e9]).responses {
            let ry = Z::new(
                1.,
                std::f64::consts::TAU * response.frequency_hz * 1e-12 * 50.,
            );
            assert!(
                (z(response.s[0][0]) - (Z::new(1., 0.) - ry) / (Z::new(1., 0.) + ry)).norm()
                    < 1e-10
            );
        }
    }
    #[test]
    fn full_two_port_unequal_references_and_polarity() {
        let model = Network {
            node_count: 2,
            elements: vec![
                resistor(0, Some(1), 100.),
                resistor(0, None, 100.),
                resistor(1, None, 100.),
            ],
        };
        for (refs, expected) in [
            ([50., 50.], [[1. / 15., 4. / 15.], [4. / 15., 1. / 15.]]),
            ([25., 100.], [[7. / 17., 4. / 17.], [4. / 17., -5. / 17.]]),
        ] {
            let ports = [port("P1", 0, refs[0]), port("P2", 1, refs[1])];
            let result = run(&model, &ports, &[1e6]);
            for (i, row) in expected.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    assert!((z(result.responses[0].s[i][j]) - Z::new(*value, 0.)).norm() < 1e-10);
                }
            }
            for j in 0..2 {
                assert!(
                    (0..2)
                        .map(|i| z(result.responses[0].s[i][j]).norm_sqr())
                        .sum::<f64>()
                        <= 1. + 1e-12
                );
            }
            let mut reversed = ports.clone();
            reversed[0].positive = None;
            reversed[0].negative = Some(0);
            let flipped = run(&model, &reversed, &[1e6]);
            assert!(
                (z(flipped.responses[0].s[0][1]) + z(result.responses[0].s[0][1])).norm() < 1e-10
            );
            assert!(
                (z(flipped.responses[0].s[1][0]) + z(result.responses[0].s[1][0])).norm() < 1e-10
            );
            assert!(
                (z(flipped.responses[0].s[0][0]) - z(result.responses[0].s[0][0])).norm() < 1e-10
            );
        }
    }
    #[test]
    fn refuses_invalid_terminals_references_and_frequency_order() {
        let model = Network {
            node_count: 1,
            elements: vec![resistor(0, None, 50.)],
        };
        let point = linear::OperatingPoint {
            state: vec![0.],
            source: vec![0.],
            residual_norm: 0.,
            iterations: 0,
        };
        let test = |ports: &[Port], freq: &[f64]| {
            analyze(
                &model,
                &point,
                &NewtonOptions::default(),
                1,
                &[1.],
                &[1.],
                ports,
                freq,
            )
        };
        for r in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(test(&[port("P1", 0, r)], &[1e6]).is_err());
        }
        assert!(test(&[port("P1", 1, 50.)], &[1e6]).is_err());
        assert!(test(&[port("P1", 0, 50.), port("P1", 0, 50.)], &[1e6]).is_err());
        assert!(test(&[port("P1", 0, 50.)], &[1e6, 1e6]).is_err());
        assert!(test(&[port("P1", 0, 50.)], &[2e6, 1e6]).is_err());
    }
    #[test]
    fn preserves_nonuniform_physical_coordinate_scales_and_differential_ports() {
        struct Scaled {
            raw: Network,
            x: Vec<f64>,
            f: Vec<f64>,
        }
        impl DaeModel for Scaled {
            fn dimension(&self) -> usize {
                self.raw.dimension()
            }
            fn charge(&self, state: &[f64], out: &mut [f64]) -> Result<()> {
                let physical: Vec<_> = state.iter().zip(&self.x).map(|(v, s)| v * s).collect();
                self.raw.charge(&physical, out)?;
                for (v, s) in out.iter_mut().zip(&self.f) {
                    *v /= s;
                }
                Ok(())
            }
            fn current(&self, state: &[f64], out: &mut [f64]) -> Result<()> {
                let physical: Vec<_> = state.iter().zip(&self.x).map(|(v, s)| v * s).collect();
                self.raw.current(&physical, out)?;
                for (v, s) in out.iter_mut().zip(&self.f) {
                    *v /= s;
                }
                Ok(())
            }
        }
        let raw = Network {
            node_count: 2,
            elements: vec![
                resistor(0, Some(1), 100.),
                resistor(0, None, 100.),
                resistor(1, None, 100.),
            ],
        };
        let model = Scaled {
            raw,
            x: vec![0.01, 100.],
            f: vec![1000., 0.001],
        };
        let point = linear::OperatingPoint {
            state: vec![0., 0.],
            source: vec![0., 0.],
            residual_norm: 0.,
            iterations: 0,
        };
        let ports = [
            Port {
                id: "differential".into(),
                positive: Some(0),
                negative: Some(1),
                reference_ohms: 50.,
            },
            port("single", 1, 50.),
        ];
        let result = analyze(
            &model,
            &point,
            &NewtonOptions::default(),
            2,
            &model.x,
            &model.f,
            &ports,
            &[1e6],
        )
        .unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1. / 15. } else { -4. / 15. };
                assert!((z(result.responses[0].s[i][j]) - Z::new(expected, 0.)).norm() < 1e-10);
            }
        }
        assert!(
            analyze(
                &model,
                &point,
                &NewtonOptions::default(),
                2,
                &[0., 1.],
                &model.f,
                &ports,
                &[1e6]
            )
            .is_err()
        );
    }
    #[test]
    fn admits_explicit_large_bounded_network_without_changing_port_physics() {
        let mut elements: Vec<_> = (0..64).map(|i| resistor(i, None, 50.)).collect();
        elements.extend((0..96).map(|i| Element::Inductor {
            positive: Some(i % 64),
            negative: None,
            henries: 1e-9,
            series_ohms: 1.,
        }));
        let model = Network {
            node_count: 64,
            elements,
        };
        assert_eq!(model.dimension(), 160);
        let result = run(&model, &[port("P1", 0, 50.), port("P2", 63, 50.)], &[1e6]);
        let branch = Z::new(1., std::f64::consts::TAU * 1e6 * 1e-9);
        for (i, count) in [2., 1.].into_iter().enumerate() {
            let ry = 50. * (Z::new(0.02, 0.) + Z::new(count, 0.) / branch);
            assert!(
                (z(result.responses[0].s[i][i]) - (Z::new(1., 0.) - ry) / (Z::new(1., 0.) + ry))
                    .norm()
                    < 1e-10
            );
            assert!(z(result.responses[0].s[i][1 - i]).norm() < 1e-10);
        }
        assert_eq!(result.linearizations, 1);
        assert_eq!(result.factorizations, 1);
        assert_eq!(result.solved_rhs, 2);
    }
}
