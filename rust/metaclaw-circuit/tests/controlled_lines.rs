use metaclaw_circuit::{
    DaeModel, Error,
    hb::Fourier,
    linear::{self, LinearBackend},
    network::{Element, Network, ScaledModel},
    numerics::NewtonOptions,
    scattering::{self, Port},
};
use num_complex::Complex64 as Z;

const V_TOL: f64 = 1e-10;
const I_TOL: f64 = 1e-12;
fn near(a: f64, b: f64, tolerance: f64) {
    assert!(
        a.is_finite() && (a - b).abs() <= tolerance,
        "{a} != {b}, tolerance {tolerance}"
    );
}
fn znear(a: Z, b: Z) {
    assert!((a - b).norm() <= V_TOL, "{a} != {b}");
}
fn rz(v: &Fourier) -> Z {
    Z::new(v.re, v.im)
}
fn resistor(p: usize, n: Option<usize>, ohms: f64) -> Element {
    Element::Resistor {
        positive: Some(p),
        negative: n,
        ohms,
    }
}
fn voltage(p: usize, n: Option<usize>) -> Element {
    Element::VoltageSource {
        positive: Some(p),
        negative: n,
    }
}
fn line(a: usize, b: usize, impedance_ohms: f64, delay_s: f64) -> Element {
    Element::TransmissionLine {
        positive_a: Some(a),
        negative_a: None,
        positive_b: Some(b),
        negative_b: None,
        impedance_ohms,
        delay_s,
    }
}
fn controlled(voltage_output: bool, gain: f64, reversed_sense: bool) -> (Network, Vec<f64>) {
    let sense = if reversed_sense {
        voltage(1, Some(0))
    } else {
        voltage(0, Some(1))
    };
    let controlled = if voltage_output {
        Element::Ccvs {
            positive: Some(2),
            negative: None,
            control_element: 1,
            ohms: gain,
        }
    } else {
        Element::Cccs {
            positive: Some(2),
            negative: None,
            control_element: 1,
            gain,
        }
    };
    let network = Network {
        node_count: 3,
        elements: vec![
            voltage(0, None),
            sense,
            resistor(1, None, 1000.),
            controlled,
            resistor(2, None, 1000.),
        ],
    };
    let mut source = vec![0.; network.dimension()];
    source[network.branch_equation(0).unwrap()] = 0.2;
    (network, source)
}
fn dc(network: &Network, source: &[f64]) -> linear::OperatingPoint {
    linear::operating_point(
        network,
        source,
        &vec![0.; network.dimension()],
        &NewtonOptions::default(),
    )
    .unwrap()
}
fn ports(refs: [f64; 2], terminals: [[Option<usize>; 2]; 2]) -> Vec<Port> {
    (0..2)
        .map(|i| Port {
            id: format!("P{}", i + 1),
            positive: terminals[i][0],
            negative: terminals[i][1],
            reference_ohms: refs[i],
        })
        .collect()
}
fn scattering(network: &Network, refs: [f64; 2], frequencies: &[f64]) -> scattering::Report {
    let source = vec![0.; network.dimension()];
    let point = dc(network, &source);
    scattering::analyze(
        network,
        &point,
        &NewtonOptions::default(),
        network.node_count,
        &vec![1.; network.dimension()],
        &vec![1.; network.dimension()],
        &ports(refs, [[Some(0), None], [Some(1), None]]),
        frequencies,
    )
    .unwrap()
}
fn line_abcd(z: f64, delay: f64, f: f64) -> [Z; 4] {
    let t = std::f64::consts::TAU * f * delay;
    [
        Z::new(t.cos(), 0.),
        Z::new(0., z * t.sin()),
        Z::new(0., t.sin() / z),
        Z::new(t.cos(), 0.),
    ]
}
fn multiply(a: [Z; 4], b: [Z; 4]) -> [Z; 4] {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}
fn abcd_s(a: [Z; 4], refs: [f64; 2]) -> [[Z; 2]; 2] {
    let [ra, rb] = refs;
    let den = a[0] * rb + a[1] + a[2] * ra * rb + a[3] * ra;
    let cross = Z::new(2. * (ra * rb).sqrt(), 0.) / den;
    [
        [
            (a[0] * rb + a[1] - a[2] * ra * rb - a[3] * ra) / den,
            cross * (a[0] * a[3] - a[1] * a[2]),
        ],
        [
            cross,
            (-a[0] * rb + a[1] - a[2] * ra * rb + a[3] * ra) / den,
        ],
    ]
}

#[test]
fn cccs_and_ccvs_sign_gain_and_branch_currents() {
    for reversed in [false, true] {
        for voltage_output in [false, true] {
            for gain in [-1., 0., 1.] {
                let multiplier = if voltage_output { 2000. } else { 3. };
                let (network, source) = controlled(voltage_output, gain * multiplier, reversed);
                let point = dc(&network, &source);
                let ic = if reversed { -0.0002 } else { 0.0002 };
                near(point.state[network.branch_equation(1).unwrap()], ic, I_TOL);
                let vo = if voltage_output {
                    multiplier * gain * ic
                } else {
                    -1000. * multiplier * gain * ic
                };
                near(point.state[2], vo, V_TOL);
                if voltage_output {
                    near(
                        point.state[network.branch_equation(3).unwrap()],
                        -vo / 1000.,
                        I_TOL,
                    );
                }
            }
        }
    }
}

#[test]
fn controls_resolve_later_elements_and_reject_ambiguous_references() {
    let (mut n, source) = controlled(false, 3., false);
    n.elements.swap(1, 3);
    if let Element::Cccs {
        control_element, ..
    } = &mut n.elements[1]
    {
        *control_element = 3;
    }
    near(dc(&n, &source).state[2], -0.6, V_TOL);
    for bad in [0usize, 99] {
        let mut n = Network {
            node_count: 2,
            elements: vec![
                Element::Ccvs {
                    positive: Some(0),
                    negative: None,
                    control_element: bad,
                    ohms: 1.,
                },
                line(0, 1, 50., 1e-9),
            ],
        };
        assert!(n.validate().is_err());
        if let Element::Ccvs {
            control_element, ..
        } = &mut n.elements[0]
        {
            *control_element = 1;
        }
        assert!(n.validate().is_err());
    }
    let (mut n, _) = controlled(false, 3., false);
    if let Element::Cccs { gain, .. } = &mut n.elements[3] {
        *gain = f64::NAN;
    }
    assert!(n.validate().is_err());
}

#[test]
fn controlled_ac_and_nonunit_scales_are_exact() {
    for voltage_output in [false, true] {
        let gain = if voltage_output { 2000. } else { 3. };
        let (mut network, source) = controlled(voltage_output, gain, false);
        network.elements.push(Element::Capacitor {
            positive: Some(2),
            negative: None,
            farads: 1e-10,
        });
        let point = dc(&network, &source);
        let n = network.dimension();
        let scales = (0..n)
            .map(|i| if i < 3 { 0.3 } else { 0.002 })
            .collect::<Vec<_>>();
        let equations = (0..n)
            .map(|i| if i < 3 { 0.004 } else { 0.7 })
            .collect::<Vec<_>>();
        let scaled = ScaledModel {
            model: network.clone(),
            state_scales: scales.clone(),
            equation_scales: equations.clone(),
        };
        let sp = linear::OperatingPoint {
            state: point
                .state
                .iter()
                .zip(&scales)
                .map(|(v, s)| v / s)
                .collect(),
            source: source.iter().zip(&equations).map(|(v, s)| v / s).collect(),
            residual_norm: 0.,
            iterations: point.iterations,
        };
        for f in [1e3, 1e6, 1e7] {
            let mut drive = vec![Z::new(0., 0.); n];
            drive[network.branch_equation(0).unwrap()] = Z::from_polar(0.1, 0.3);
            let ic = drive[network.branch_equation(0).unwrap()] / 1000.;
            let y = Z::new(0.001, std::f64::consts::TAU * f * 1e-10);
            let expected = if voltage_output {
                gain * ic
            } else {
                -gain * ic / y
            };
            znear(
                linear::small_signal(&network, &point, f, &drive, &NewtonOptions::default())
                    .unwrap()[2],
                expected,
            );
            let sd = drive
                .iter()
                .zip(&equations)
                .map(|(v, s)| v / s)
                .collect::<Vec<_>>();
            for backend in [LinearBackend::Dense, LinearBackend::Sparse] {
                let mut session = linear::PreparedLinearSession::with_backend(
                    &scaled,
                    &sp,
                    &NewtonOptions::default(),
                    backend,
                )
                .unwrap();
                let result = session.response(f, &sd).unwrap();
                znear(result[2] * scales[2], expected);
            }
        }
    }
}

#[test]
fn ideal_line_matches_phase_and_mismatched_abcd_at_singular_angles() {
    let frequencies = [1e6, 1e9, 1.999999e9, 2e9, 2.000001e9, 4e9];
    for delay in [0., 2.5e-10] {
        for (z, refs) in [(50., [50., 50.]), (75., [50., 50.]), (75., [25., 100.])] {
            let network = Network {
                node_count: 2,
                elements: vec![line(0, 1, z, delay)],
            };
            let report = scattering(&network, refs, &frequencies);
            for (point, f) in report.responses.iter().zip(frequencies) {
                let expected = abcd_s(line_abcd(z, delay, f), refs);
                for (i, row) in expected.iter().enumerate() {
                    for (j, value) in row.iter().enumerate() {
                        znear(rz(&point.s[i][j]), *value);
                    }
                }
                for j in 0..2 {
                    near(
                        point.s[0][j].re.powi(2)
                            + point.s[0][j].im.powi(2)
                            + point.s[1][j].re.powi(2)
                            + point.s[1][j].im.powi(2),
                        1.,
                        V_TOL,
                    );
                }
            }
        }
    }
}

#[test]
fn ideal_line_ac_dense_sparse_and_dc_branch_physics() {
    let network = Network {
        node_count: 2,
        elements: vec![
            voltage(0, None),
            line(0, 1, 50., 2.5e-10),
            resistor(1, None, 50.),
        ],
    };
    let mut source = vec![0.; network.dimension()];
    source[network.branch_equation(0).unwrap()] = 1.;
    let point = dc(&network, &source);
    near(point.state[0], 1., V_TOL);
    near(point.state[1], 1., V_TOL);
    let line_start = network.internal_state_range(1).unwrap().start;
    near(point.state[line_start], 0.02, I_TOL);
    near(point.state[line_start + 1], -0.02, I_TOL);
    for backend in [LinearBackend::Dense, LinearBackend::Sparse] {
        let mut session = linear::PreparedLinearSession::with_backend(
            &network,
            &point,
            &NewtonOptions::default(),
            backend,
        )
        .unwrap();
        for f in [0., 1e9, 2e9, 4e9] {
            let drive = source.iter().map(|v| Z::new(*v, 0.)).collect::<Vec<_>>();
            let result = session.response(f, &drive).unwrap();
            znear(
                result[1],
                Z::from_polar(1., -std::f64::consts::TAU * f * 2.5e-10),
            );
            znear(result[line_start + 1], -result[1] / 50.);
        }
    }
}

#[test]
fn cascade_matches_independent_abcd_product() {
    let network = Network {
        node_count: 4,
        elements: vec![
            line(0, 2, 75., 2.5e-10),
            resistor(2, Some(3), 10.),
            Element::Capacitor {
                positive: Some(3),
                negative: None,
                farads: 1e-12,
            },
            line(3, 1, 40., 1e-10),
        ],
    };
    let frequencies = [1e6, 1e9, 2e9, 4e9];
    let report = scattering(&network, [50., 50.], &frequencies);
    for (point, f) in report.responses.iter().zip(frequencies) {
        let series = [
            Z::new(1., 0.),
            Z::new(10., 0.),
            Z::new(0., 0.),
            Z::new(1., 0.),
        ];
        let shunt = [
            Z::new(1., 0.),
            Z::new(0., 0.),
            Z::new(0., std::f64::consts::TAU * f * 1e-12),
            Z::new(1., 0.),
        ];
        let a = multiply(
            multiply(multiply(line_abcd(75., 2.5e-10, f), series), shunt),
            line_abcd(40., 1e-10, f),
        );
        let expected = abcd_s(a, [50., 50.]);
        for (i, row) in expected.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                znear(rz(&point.s[i][j]), *value);
            }
        }
    }
}

#[test]
fn open_and_short_stubs_have_exact_reflection_without_cotangent() {
    for short in [false, true] {
        let network = Network {
            node_count: if short { 1 } else { 2 },
            elements: vec![Element::TransmissionLine {
                positive_a: Some(0),
                negative_a: None,
                positive_b: if short { None } else { Some(1) },
                negative_b: None,
                impedance_ohms: 50.,
                delay_s: 2.5e-10,
            }],
        };
        let n = network.dimension();
        let point = dc(&network, &vec![0.; n]);
        let frequencies = [1e6, 1e9, 2e9, 4e9];
        let report = scattering::analyze(
            &network,
            &point,
            &NewtonOptions::default(),
            network.node_count,
            &vec![1.; n],
            &vec![1.; n],
            &[Port {
                id: "P1".into(),
                positive: Some(0),
                negative: None,
                reference_ohms: 50.,
            }],
            &frequencies,
        )
        .unwrap();
        for (point, f) in report.responses.iter().zip(frequencies) {
            znear(
                rz(&point.s[0][0]),
                Z::from_polar(
                    if short { -1. } else { 1. },
                    -2. * std::f64::consts::TAU * f * 2.5e-10,
                ),
            );
        }
    }
}

#[test]
fn ideal_line_refuses_nonlocal_time_and_harmonic_shortcuts() {
    let network = Network {
        node_count: 2,
        elements: vec![line(0, 1, 50., 2.5e-10)],
    };
    assert!(matches!(
        network.admit_time_domain(),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        network.admit_envelope(),
        Err(Error::Unsupported(_))
    ));
    assert!(network.admit_envelope_band(&[1e9], &[1e3]).is_err());
    let context = metaclaw_circuit::PeriodicReferenceContext {
        start_time_s: 0.,
        period_s: 1e-9,
        steps: 16,
        method: metaclaw_circuit::periodic::IntegrationMethod::BackwardEuler,
        purpose: metaclaw_circuit::PeriodicPurpose::DrivenShooting,
        physical_spectral: None,
    };
    assert!(network.admit_periodic_reference(&context).is_err());
    let point = dc(&network, &vec![0.; network.dimension()]);
    assert!(
        linear::stationary_noise(
            &network,
            &point,
            1e9,
            &vec![0.; network.dimension()],
            &[],
            &Default::default()
        )
        .is_err()
    );
    let lattice = metaclaw_circuit::hb::Lattice::new(vec![1e9], vec![1], 3).unwrap();
    let source = metaclaw_circuit::hb::Spectrum::zeros(network.dimension(), &lattice).unwrap();
    assert!(matches!(
        metaclaw_circuit::hb::solve(&network, &lattice, &source, &Default::default(), None),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        metaclaw_circuit::hb::solve_accelerated(
            &network,
            &lattice,
            &source,
            &Default::default(),
            None
        ),
        Err(Error::Unsupported(_))
    ));
    assert!(network.admit_frequencies(&[1e30]).is_err());
    let mut bad = network.clone();
    if let Element::TransmissionLine { delay_s, .. } = &mut bad.elements[0] {
        *delay_s = -1.;
    }
    assert!(bad.validate().is_err());
    let mut bad = network;
    if let Element::TransmissionLine { impedance_ohms, .. } = &mut bad.elements[0] {
        *impedance_ohms = 0.;
    }
    assert!(bad.validate().is_err());
}

#[test]
fn analytic_current_jacobian_matches_finite_differences() {
    for (mut network, _) in [controlled(false, 3., false), controlled(true, 2000., false)] {
        network.elements.push(line(0, 2, 50., 2.5e-10));
        let n = network.dimension();
        let state = (0..n).map(|i| (i as f64 + 1.) * 0.013).collect::<Vec<_>>();
        let entries = network.analytic_jacobian(&state).unwrap().unwrap();
        let mut exact = vec![0.; n * n];
        for (r, c, v) in entries.current {
            exact[r * n + c] += v;
        }
        // These new elements are exactly linear. Basis-direction differences
        // at zero avoid subtracting large CCVS offsets without relaxing the gate.
        let mut zero = vec![0.; n];
        network.current(&vec![0.; n], &mut zero).unwrap();
        for c in 0..n {
            let mut basis = vec![0.; n];
            basis[c] = 1.;
            let mut value = vec![0.; n];
            network.current(&basis, &mut value).unwrap();
            for r in 0..n {
                near(
                    value[r] - zero[r],
                    exact[r * n + c],
                    1e-8 * exact[r * n + c].abs().max(1.) + 1e-10,
                );
            }
        }
    }
}

#[test]
fn sense_reference_uses_inductor_and_vcvs_current_polarity() {
    for use_inductor in [true, false] {
        let sense = if use_inductor {
            Element::Inductor {
                positive: Some(0),
                negative: Some(1),
                henries: 1e-9,
                series_ohms: 0.,
            }
        } else {
            Element::Vcvs {
                positive: Some(1),
                negative: None,
                control_positive: Some(0),
                control_negative: None,
                gain: 1.,
            }
        };
        let network = Network {
            node_count: 3,
            elements: vec![
                voltage(0, None),
                sense,
                resistor(1, None, 1000.),
                Element::Cccs {
                    positive: Some(2),
                    negative: None,
                    control_element: 1,
                    gain: 3.,
                },
                resistor(2, None, 1000.),
            ],
        };
        let mut source = vec![0.; network.dimension()];
        source[network.branch_equation(0).unwrap()] = 0.2;
        let point = dc(&network, &source);
        let sign = if use_inductor { 1. } else { -1. };
        near(
            point.state[network.branch_equation(1).unwrap()],
            sign * 0.0002,
            I_TOL,
        );
        near(point.state[2], sign * (-0.6), V_TOL);
    }
}

#[test]
fn differential_line_and_scaled_coordinates_retain_reference_polarity() {
    let network = Network {
        node_count: 4,
        elements: vec![
            voltage(1, None),
            voltage(3, None),
            Element::TransmissionLine {
                positive_a: Some(0),
                negative_a: Some(1),
                positive_b: Some(2),
                negative_b: Some(3),
                impedance_ohms: 75.,
                delay_s: 2.5e-10,
            },
        ],
    };
    let n = network.dimension();
    // Two explicit DC common-mode references, a zero differential line bias.
    let mut state = vec![0.; n];
    state[0] = 0.7;
    state[1] = 0.7;
    state[2] = -0.2;
    state[3] = -0.2;
    let mut source = vec![0.; n];
    source[network.branch_equation(0).unwrap()] = 0.7;
    source[network.branch_equation(1).unwrap()] = -0.2;
    let point = linear::operating_point(&network, &source, &state, &Default::default()).unwrap();
    let scales = (0..n)
        .map(|i| if i < 4 { 0.3 + (i as f64) * 0.2 } else { 0.004 })
        .collect::<Vec<_>>();
    let eq = (0..n)
        .map(|i| if i < 4 { 0.002 } else { 0.7 })
        .collect::<Vec<_>>();
    let scaled = ScaledModel {
        model: network,
        state_scales: scales.clone(),
        equation_scales: eq.clone(),
    };
    let point = linear::OperatingPoint {
        state: point
            .state
            .iter()
            .zip(&scales)
            .map(|(v, s)| v / s)
            .collect(),
        source: source.iter().zip(&eq).map(|(v, s)| v / s).collect(),
        residual_norm: 0.,
        iterations: 0,
    };
    let frequencies = [1e9, 2e9, 4e9];
    let report = scattering::analyze(
        &scaled,
        &point,
        &Default::default(),
        4,
        &scales,
        &eq,
        &ports([25., 100.], [[Some(0), Some(1)], [Some(2), Some(3)]]),
        &frequencies,
    )
    .unwrap();
    for (row, f) in report.responses.iter().zip(frequencies) {
        let expected = abcd_s(line_abcd(75., 2.5e-10, f), [25., 100.]);
        for (i, r) in expected.iter().enumerate() {
            for (j, s) in r.iter().enumerate() {
                znear(rz(&row.s[i][j]), *s);
            }
        }
    }
}

fn sample_load(kind: &str, frequencies: &[f64], gamma: f64) -> serde_json::Value {
    let source = if kind == "em_simulation" {
        serde_json::json!({"kind":kind,"job_id":"analytic_fixture","native_run_id":"not_native","candidate_id":"fixture","scene_id":"fixture","scene_revision":1,"solver":"analytic","geometry_artifact":"fixture","network_artifact":"fixture","limitations":["Analytical test fixture, not a real EM solve"]})
    } else {
        serde_json::json!({"kind":"touchstone_file","source_name":"analytic_fixture.s1p","source_format":"1.0","port_count":1,"frequency_samples":frequencies.len(),"wave_convention_declaration":"user-declared:power-rms:+jwt","limitations":["Analytical test fixture"]})
    };
    serde_json::json!({"id":"load","source":source,"port_names":["load"],"terminals":[{"positive":1,"negative":null}],"reference_ohms":[50.],"wave_convention":"power-rms:+jwt","samples":frequencies.iter().map(|f|serde_json::json!({"frequency_hz":f,"s":[{"re":gamma,"im":0.}]})).collect::<Vec<_>>()})
}
fn job(network: &Network, analysis: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"schema":"metaclaw.circuit-request/1","network":network,"state_scales":vec![1.;network.dimension()],"equation_scales":vec![1.;network.dimension()],"em":null,"analysis":analysis})
}
fn run(value: serde_json::Value) -> metaclaw_circuit::Result<serde_json::Value> {
    metaclaw_circuit::job::execute(serde_json::from_value(value).unwrap())
}

#[test]
fn native_request_routes_and_sampled_loads_use_the_exact_line_operator() {
    let network = Network {
        node_count: 2,
        elements: vec![line(0, 1, 50., 2.5e-10)],
    };
    let f = [1e9, 2e9, 4e9];
    let n = network.dimension();
    let output=run(job(&network,serde_json::json!({"kind":"scattering","ports":ports([50.,50.],[[Some(0),None],[Some(1),None]]),"dc_source":vec![0.;n],"initial":vec![0.;n],"frequencies_hz":f}))).unwrap();
    for (row, f) in output["result"]["scattering"]["responses"]
        .as_array()
        .unwrap()
        .iter()
        .zip(f)
    {
        let s = &row["s"][1][0];
        znear(
            Z::new(s["re"].as_f64().unwrap(), s["im"].as_f64().unwrap()),
            Z::from_polar(1., -std::f64::consts::TAU * f * 2.5e-10),
        );
    }
    for kind in ["em_simulation", "touchstone_file"] {
        let output=run(job(&network,serde_json::json!({"kind":"sampled_scattering","ports":[{"id":"input","positive":0,"negative":null,"reference_ohms":50.}],"frequencies_hz":f,"sampled_networks":[sample_load(kind,&f,-1./3.)],"options":NewtonOptions::default()}))).unwrap();
        for (row, f) in output["result"]["scattering"]["responses"]
            .as_array()
            .unwrap()
            .iter()
            .zip(f)
        {
            let s = &row["s"][0][0];
            znear(
                Z::new(s["re"].as_f64().unwrap(), s["im"].as_f64().unwrap()),
                Z::from_polar(-1. / 3., -2. * std::f64::consts::TAU * f * 2.5e-10),
            );
        }
        assert_eq!(
            output["result"]["sampled_networks"][0]["source"]["kind"],
            kind
        );
    }
    let bare_dc = job(
        &network,
        serde_json::json!({"kind":"dc","source":vec![0.;n],"initial":vec![0.;n]}),
    );
    assert!(
        run(bare_dc)
            .unwrap_err()
            .to_string()
            .contains("not uniquely referenced")
    );
    let hb = job(
        &network,
        serde_json::json!({"kind":"hb","lattice":metaclaw_circuit::hb::Lattice::new(vec![1e9],vec![1],3).unwrap(),"source":[]}),
    );
    assert!(matches!(run(hb), Err(Error::Unsupported(_))));
}

#[test]
fn causal_em_wrapper_keeps_line_frequency_correction_and_hb_refusal() {
    use metaclaw_circuit::coupling::{Binding, CoupledModel, PassiveStateSpace, TerminalPair};
    let network = Network {
        node_count: 2,
        elements: vec![line(0, 1, 50., 2.5e-10)],
    };
    let block = PassiveStateSpace {
        ports: 1,
        states: 0,
        a: vec![],
        b: vec![],
        c: vec![],
        d: vec![0.04],
        e: vec![0.],
        storage: vec![],
        state_units: vec![],
        minimum_hz: 0.,
        maximum_hz: 10e9,
        dc_valid: true,
    };
    let binding = Binding {
        geometry_id: "analytic_fixture".into(),
        extraction_id: "constant_resistance".into(),
        circuit_id: "test".into(),
        port_names: vec!["load".into()],
        reference_planes: vec!["test".into()],
        reference_ohms: vec![50.],
        wave_convention: "power-rms:+jwt".into(),
    };
    let coupled = CoupledModel::new(
        network,
        block,
        vec![TerminalPair {
            positive: 1,
            negative: None,
        }],
        binding,
        &[0., 1e9, 2e9],
    )
    .unwrap();
    assert!(coupled.admit_harmonic_balance().is_err());
    let scales = vec![0.3, 0.8, 0.004, 0.007];
    let eq = vec![0.002, 0.003, 0.8, 0.006];
    let model = ScaledModel {
        model: coupled,
        state_scales: scales.clone(),
        equation_scales: eq.clone(),
    };
    let point = linear::operating_point(&model, &[0.; 4], &[0.; 4], &Default::default()).unwrap();
    let frequencies = [1e9, 2e9];
    let report = scattering::analyze(
        &model,
        &point,
        &Default::default(),
        2,
        &scales,
        &eq,
        &[Port {
            id: "input".into(),
            positive: Some(0),
            negative: None,
            reference_ohms: 50.,
        }],
        &frequencies,
    )
    .unwrap();
    for (row, f) in report.responses.iter().zip(frequencies) {
        znear(
            rz(&row.s[0][0]),
            Z::from_polar(-1. / 3., -2. * std::f64::consts::TAU * f * 2.5e-10),
        );
    }
}

fn microstrip(er: f64, u: f64, length: f64) -> Element {
    Element::MicrostripLine {
        positive_a: Some(0),
        negative_a: None,
        positive_b: Some(1),
        negative_b: None,
        model: "hj_quasistatic_pec_v1".into(),
        width_m: u * 0.0005,
        height_m: 0.0005,
        length_m: length,
        relative_permittivity: er,
    }
}

#[test]
fn microstrip_matches_frozen_independent_parameters_and_scattering() {
    use metaclaw_circuit::transmission_line::{HJ_QUASISTATIC_PEC_MODEL, quasistatic_microstrip};
    // Independent Qucs/HJ evaluation frozen before the native ADS 9-case sweep.
    // H=0.5mm, L=50mm. Rust formula gate 1e-12 relative; complex S gate 1e-10.
    let cases: [(f64, f64, f64, f64, f64); 9] = [
        (
            2.2,
            0.25,
            159.30928343918848,
            1.7033235389337626,
            2.176696482672825e-10,
        ),
        (
            2.2,
            1.0,
            94.9630640612644,
            1.7723467368934263,
            2.2203612860021893e-10,
        ),
        (
            2.2,
            3.0,
            50.91721659605881,
            1.87821571322469,
            2.2857147780290952e-10,
        ),
        (
            4.4,
            0.25,
            120.53250110398456,
            2.975575537297684,
            2.8769664094172375e-10,
        ),
        (
            4.4,
            1.0,
            71.03111370309027,
            3.1678227977495026,
            2.9684500221007235e-10,
        ),
        (
            4.4,
            3.0,
            37.47268473612309,
            3.4677290810721515,
            3.105788529678772e-10,
        ),
        (
            9.8,
            0.25,
            84.2730880457759,
            6.08697474919784,
            4.1148125096691644e-10,
        ),
        (
            9.8,
            1.0,
            49.28879995244088,
            6.579026554066487,
            4.277895003433441e-10,
        ),
        (
            9.8,
            3.0,
            25.73082827338248,
            7.354738679607592,
            4.523065996678885e-10,
        ),
    ];
    let frequencies: Vec<_> = (1..=50).map(|i| i as f64 * 1e6).collect();
    for (er, u, z0, eps, delay) in cases {
        let parameters =
            quasistatic_microstrip(HJ_QUASISTATIC_PEC_MODEL, u * 0.0005, 0.0005, 0.05, er).unwrap();
        near(parameters.impedance_ohms, z0, 1e-12 * z0);
        near(parameters.effective_relative_permittivity, eps, 1e-12 * eps);
        near(parameters.delay_s, delay, 1e-12 * delay);
        let network = Network {
            node_count: 2,
            elements: vec![microstrip(er, u, 0.05)],
        };
        let report = scattering(&network, [50., 50.], &frequencies);
        for (response, f) in report.responses.iter().zip(&frequencies) {
            let expected = abcd_s(line_abcd(z0, delay, *f), [50., 50.]);
            for (i, row) in expected.iter().enumerate() {
                for (j, s) in row.iter().enumerate() {
                    znear(rz(&response.s[i][j]), *s);
                }
            }
        }
    }
}

#[test]
fn microstrip_domain_boundaries_and_refusals_are_explicit() {
    use metaclaw_circuit::transmission_line::{
        HJ_QUASISTATIC_PEC_MODEL as MODEL, phase, quasistatic_microstrip,
    };
    for er in [1., 20.] {
        for u in [0.1, 10.] {
            let network = Network {
                node_count: 2,
                elements: vec![microstrip(er, u, 0.05)],
            };
            network.validate().unwrap();
            let p = quasistatic_microstrip(MODEL, u * 0.0005, 0.0005, 0.05, er).unwrap();
            network
                .admit_frequencies(&[0., p.maximum_frequency_hz, -p.maximum_frequency_hz])
                .unwrap();
            assert!(
                network
                    .admit_frequencies(&[p.maximum_frequency_hz * 1.000001])
                    .is_err()
            );
            assert!(network.admit_time_domain().is_err());
            assert!(network.admit_harmonic_balance().is_err());
            assert!(network.admit_envelope_band(&[1e6], &[1e3]).is_err());
            let point = scattering(&network, [50., 50.], &[p.maximum_frequency_hz]);
            let expected = abcd_s(
                line_abcd(p.impedance_ohms, p.delay_s, p.maximum_frequency_hz),
                [50., 50.],
            );
            for (i, row) in expected.iter().enumerate() {
                for (j, s) in row.iter().enumerate() {
                    znear(rz(&point.responses[0].s[i][j]), *s);
                }
            }
        }
    }
    for (model, w, h, l, er) in [
        ("full_ads_mlin", 0.0005, 0.0005, 0.05, 4.4),
        (MODEL, 0.000049, 0.0005, 0.05, 4.4),
        (MODEL, 0.0051, 0.0005, 0.05, 4.4),
        (MODEL, 0.0005, 0.0005, 0.05001, 4.4),
        (MODEL, 0.0005, 0.0005, -0.01, 4.4),
        (MODEL, 0.0005, 0.0005, 0.05, 20.1),
        (MODEL, 0.0005, 0.0005, 0.05, 0.99),
        (MODEL, f64::NAN, 0.0005, 0.05, 4.4),
        (MODEL, 1e-320, 1e-320, 0., 4.4),
    ] {
        assert!(quasistatic_microstrip(model, w, h, l, er).is_err());
    }
    assert!(phase(1e-300, 1e-300).is_err());
    let zero = Network {
        node_count: 2,
        elements: vec![microstrip(4.4, 1., 0.)],
    };
    let response = scattering(&zero, [50., 50.], &[1e6]);
    znear(rz(&response.responses[0].s[1][0]), Z::new(1., 0.));
    znear(rz(&response.responses[0].s[0][0]), Z::new(0., 0.));
    let missing_model = serde_json::json!({"kind":"microstrip_line","positive_a":0,"negative_a":null,"positive_b":1,"negative_b":null,"width_m":0.0005,"height_m":0.0005,"length_m":0.05,"relative_permittivity":4.4});
    assert!(serde_json::from_value::<Element>(missing_model).is_err());
}

#[test]
fn microstrip_native_job_preserves_model_metadata_and_sampled_load_composition() {
    let network = Network {
        node_count: 2,
        elements: vec![microstrip(4.4, 1., 0.05)],
    };
    let derived = metaclaw_circuit::transmission_line::quasistatic_microstrip(
        "hj_quasistatic_pec_v1",
        0.0005,
        0.0005,
        0.05,
        4.4,
    )
    .unwrap();
    let frequencies = [1e6, 25e6, 50e6];
    let n = network.dimension();
    let out=run(job(&network,serde_json::json!({"kind":"scattering","ports":ports([50.,50.],[[Some(0),None],[Some(1),None]]),"dc_source":vec![0.;n],"initial":vec![0.;n],"frequencies_hz":frequencies}))).unwrap();
    assert_eq!(
        out["result"]["distributed_models"][0]["model"],
        "hj_quasistatic_pec_v1"
    );
    assert_eq!(
        out["result"]["distributed_models"][0]["physical_qualified"],
        false
    );
    near(
        out["result"]["distributed_models"][0]["derived"]["impedance_ohms"]
            .as_f64()
            .unwrap(),
        derived.impedance_ohms,
        1e-12,
    );
    for kind in ["em_simulation", "touchstone_file"] {
        let out=run(job(&network,serde_json::json!({"kind":"sampled_scattering","ports":[{"id":"input","positive":0,"negative":null,"reference_ohms":50.}],"frequencies_hz":frequencies,"sampled_networks":[sample_load(kind,&frequencies,-1./3.)],"options":NewtonOptions::default()}))).unwrap();
        assert_eq!(
            out["result"]["distributed_models"][0]["model"],
            "hj_quasistatic_pec_v1"
        );
        for (response, f) in out["result"]["scattering"]["responses"]
            .as_array()
            .unwrap()
            .iter()
            .zip(frequencies)
        {
            let [a, b, c, d] = line_abcd(derived.impedance_ohms, derived.delay_s, f);
            let zin = (a * 25. + b) / (c * 25. + d);
            let gamma = (zin - 50.) / (zin + 50.);
            let s = &response["s"][0][0];
            znear(
                Z::new(s["re"].as_f64().unwrap(), s["im"].as_f64().unwrap()),
                gamma,
            );
        }
    }
}

#[test]
fn differential_controls_chain_through_a_ccvs_branch() {
    let mut network = Network {
        node_count: 6,
        elements: vec![
            voltage(0, None),
            voltage(0, Some(1)),
            resistor(1, None, 1000.),
            Element::Ccvs {
                positive: Some(2),
                negative: Some(3),
                control_element: 1,
                ohms: 2000.,
            },
            resistor(2, None, 1000.),
            resistor(3, None, 1000.),
            Element::Cccs {
                positive: Some(4),
                negative: Some(5),
                control_element: 3,
                gain: 3.,
            },
            resistor(4, None, 1000.),
            resistor(5, None, 1000.),
        ],
    };
    let mut source = vec![0.; network.dimension()];
    source[network.branch_equation(0).unwrap()] = 0.2;
    let point = dc(&network, &source);
    for (node, expected) in [(2, 0.2), (3, -0.2), (4, 0.6), (5, -0.6)] {
        near(point.state[node], expected, V_TOL);
    }
    near(
        point.state[network.branch_equation(3).unwrap()],
        -0.0002,
        I_TOL,
    );
    if let Element::Ccvs {
        control_element, ..
    } = &mut network.elements[3]
    {
        *control_element = 6;
    }
    assert!(network.validate().is_err());
    let both_short = Network {
        node_count: 2,
        elements: vec![Element::TransmissionLine {
            positive_a: Some(0),
            negative_a: Some(0),
            positive_b: None,
            negative_b: None,
            impedance_ohms: 50.,
            delay_s: 1e-9,
        }],
    };
    assert!(both_short.validate().is_err());
}

#[test]
fn floating_line_with_resistor_cannot_pass_dc_via_scaled_roundoff() {
    let network = Network {
        node_count: 2,
        elements: vec![resistor(0, Some(1), 73.), line(0, 1, 50., 2.5e-10)],
    };
    let mut request = job(
        &network,
        serde_json::json!({"kind":"dc","source":[0.,0.,0.,0.],"initial":[0.,0.,0.,0.]}),
    );
    request["state_scales"] = serde_json::json!([
        1.9478962586876838,
        9.672783066599527,
        17.00175262248485,
        49.290030043524915
    ]);
    request["equation_scales"] = serde_json::json!([
        0.05933364787234651,
        3.9178715185498105,
        0.040140766445299014,
        0.02971855295073173
    ]);
    assert!(
        run(request.clone())
            .unwrap_err()
            .to_string()
            .contains("not uniquely referenced")
    );
    // An explicit physical load restores a unique bias, regardless of UI units.
    let network = Network {
        node_count: 2,
        elements: vec![
            resistor(0, Some(1), 73.),
            line(0, 1, 50., 2.5e-10),
            resistor(1, None, 100.),
        ],
    };
    request["network"] = serde_json::to_value(network).unwrap();
    assert_eq!(
        run(request).unwrap()["result"]["physical_state"],
        serde_json::json!([0., 0., 0., 0.])
    );
}
