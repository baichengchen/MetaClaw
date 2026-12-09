//! CIR-003 closed-form references for the circuit element kinds: independent
//! and controlled sources, ideal and distortionless lossy transmission lines,
//! Touchstone N-port sampled blocks and Hammerstad-Jensen microstrip.
//! Every expected value is an analytic nodal/ABCD/scattering expression
//! written here, independent of the MNA stamps; tolerances were frozen first.
use crate::{
    DaeModel, Error,
    hb::Fourier,
    linear,
    network::{Element, MAXIMUM_LINE_ATTENUATION_NP, Network},
    numerics::NewtonOptions,
    sampled_network::{Sample, SampledNetwork, Source, Terminals},
    scattering::{self, Port},
    transmission_line::{
        HJ_QUASISTATIC_PEC_MODEL, VACUUM_IMPEDANCE_OHMS, VACUUM_LIGHT_SPEED_M_S,
        quasistatic_microstrip,
    },
};
use num_complex::Complex64 as Z;
use std::f64::consts::{PI, TAU};

/// Frozen before the run: absolute agreement for O(1) voltages/S entries.
const TOL: f64 = 1e-10;

fn near(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= TOL * expected.abs().max(1.),
        "{actual} != {expected}"
    );
}
fn znear(actual: Z, expected: Z) {
    assert!(
        actual.re.is_finite()
            && actual.im.is_finite()
            && (actual - expected).norm() <= TOL * expected.norm().max(1.),
        "{actual} != {expected}"
    );
}
fn c(v: &Fourier) -> Z {
    Z::new(v.re, v.im)
}
/// Row-major comparison of a reported S matrix with an expected matrix.
fn matrix_near(actual: &[Vec<Fourier>], expected: &[Z]) {
    let n = actual.len();
    assert_eq!(expected.len(), n * n);
    for (row, wanted) in actual.iter().zip(expected.chunks(n)) {
        assert_eq!(row.len(), n);
        for (a, e) in row.iter().zip(wanted) {
            znear(c(a), *e);
        }
    }
}
fn resistor(p: usize, n: Option<usize>, ohms: f64) -> Element {
    Element::Resistor {
        positive: Some(p),
        negative: n,
        ohms,
    }
}
fn source(p: usize) -> Element {
    Element::VoltageSource {
        positive: Some(p),
        negative: None,
    }
}
fn ideal_line(a: usize, b: Option<usize>, z0: f64, delay_s: f64) -> Element {
    Element::TransmissionLine {
        positive_a: Some(a),
        negative_a: None,
        positive_b: b,
        negative_b: None,
        impedance_ohms: z0,
        delay_s,
    }
}
fn lossy_line(a: usize, b: Option<usize>, z0: f64, delay_s: f64, alpha: f64) -> Element {
    Element::LossyTransmissionLine {
        positive_a: Some(a),
        negative_a: None,
        positive_b: b,
        negative_b: None,
        impedance_ohms: z0,
        delay_s,
        attenuation_np: alpha,
    }
}
fn dc(network: &Network, forcing: &[f64]) -> linear::OperatingPoint {
    linear::operating_point(
        network,
        forcing,
        &vec![0.; network.dimension()],
        &NewtonOptions::default(),
    )
    .unwrap()
}
fn port(id: &str, node: usize, reference_ohms: f64) -> Port {
    Port {
        id: id.into(),
        positive: Some(node),
        negative: None,
        reference_ohms,
    }
}
/// Scattering on nodes 0..ports.len() of a source-free linear network.
fn scattering(network: &Network, ports: &[Port], frequencies: &[f64]) -> scattering::Report {
    let n = network.dimension();
    let point = dc(network, &vec![0.; n]);
    scattering::analyze(
        network,
        &point,
        &NewtonOptions::default(),
        network.node_count,
        &vec![1.; n],
        &vec![1.; n],
        ports,
        frequencies,
    )
    .unwrap()
}
fn reflection(z: Z, reference: f64) -> Z {
    (z - reference) / (z + reference)
}
/// Two-port ABCD of a uniform line with gamma*l = alpha + j*theta.
fn line_abcd(z0: f64, alpha: f64, theta: f64) -> [Z; 4] {
    let g = Z::new(alpha, theta);
    [g.cosh(), g.sinh() * z0, g.sinh() / z0, g.cosh()]
}
/// Standard ABCD-to-S with real, possibly unequal, port references.
fn abcd_s(m: [Z; 4], r1: f64, r2: f64) -> [[Z; 2]; 2] {
    let [a, b, cc, d] = m;
    let den = a * r2 + b + cc * r1 * r2 + d * r1;
    let k = 2. * (r1 * r2).sqrt();
    [
        [
            (a * r2 + b - cc * r1 * r2 - d * r1) / den,
            (a * d - b * cc) * k / den,
        ],
        [
            Z::new(k, 0.) / den,
            (-a * r2 + b - cc * r1 * r2 + d * r1) / den,
        ],
    ]
}

// ----------------------------------------------------------------- sources

#[test]
fn independent_current_source_forces_exact_nodal_voltage() {
    let network = Network {
        node_count: 1,
        elements: vec![
            Element::CurrentSource {
                positive: Some(0),
                negative: None,
            },
            resistor(0, None, 470.),
        ],
    };
    // I flows positive->negative through the source: forcing -I at positive.
    let current = 2.5e-3;
    let mut forcing = vec![0.; network.dimension()];
    forcing[0] = -current;
    near(dc(&network, &forcing).state[0], -current * 470.);
}

#[test]
fn controlled_sources_match_exact_nodal_equations_at_dc() {
    let vin = 0.37;
    let (r0, r1) = (220., 1500.);
    // VCVS: V1 = mu*Vin, its branch current carries the load V1/R1 (p->n).
    let mu = -3.25;
    let vcvs = Network {
        node_count: 2,
        elements: vec![
            source(0),
            Element::Vcvs {
                positive: Some(1),
                negative: None,
                control_positive: Some(0),
                control_negative: None,
                gain: mu,
            },
            resistor(1, None, r1),
        ],
    };
    let mut f = vec![0.; vcvs.dimension()];
    f[vcvs.branch_equation(0).unwrap()] = vin;
    let x = dc(&vcvs, &f).state;
    near(x[1], mu * vin);
    near(x[vcvs.branch_equation(1).unwrap()], -mu * vin / r1);
    near(x[vcvs.branch_equation(0).unwrap()], 0.);

    // VCCS: gm*Vin flows node1->ground, so V1/R1 + gm*Vin = 0.
    let gm = 0.012;
    let vccs = Network {
        node_count: 2,
        elements: vec![
            source(0),
            Element::Vccs {
                positive: Some(1),
                negative: None,
                control_positive: Some(0),
                control_negative: None,
                siemens: gm,
            },
            resistor(1, None, r1),
        ],
    };
    let mut f = vec![0.; vccs.dimension()];
    f[vccs.branch_equation(0).unwrap()] = vin;
    near(dc(&vccs, &f).state[1], -gm * r1 * vin);

    // Sensed current: the source branch carries Isense = -Vin/R0 (p->n).
    let isense = -vin / r0;
    // CCVS: V1 = rm*Isense.
    let rm = 125.;
    let ccvs = Network {
        node_count: 2,
        elements: vec![
            source(0),
            resistor(0, None, r0),
            Element::Ccvs {
                positive: Some(1),
                negative: None,
                control_element: 0,
                ohms: rm,
            },
            resistor(1, None, r1),
        ],
    };
    let mut f = vec![0.; ccvs.dimension()];
    f[ccvs.branch_equation(0).unwrap()] = vin;
    let x = dc(&ccvs, &f).state;
    near(x[ccvs.branch_equation(0).unwrap()], isense);
    near(x[1], rm * isense);
    // CCCS: beta*Isense flows node1->ground, V1 = -beta*R1*Isense.
    let beta = 7.5;
    let cccs = Network {
        node_count: 2,
        elements: vec![
            source(0),
            resistor(0, None, r0),
            Element::Cccs {
                positive: Some(1),
                negative: None,
                control_element: 0,
                gain: beta,
            },
            resistor(1, None, r1),
        ],
    };
    let mut f = vec![0.; cccs.dimension()];
    f[cccs.branch_equation(0).unwrap()] = vin;
    near(dc(&cccs, &f).state[1], -beta * r1 * isense);
}

#[test]
fn vccs_into_parallel_rc_matches_exact_ac_transfer() {
    let (gm, r, cap, f) = (0.02, 330., 4.7e-12, 1.3e8);
    let network = Network {
        node_count: 2,
        elements: vec![
            source(0),
            Element::Vccs {
                positive: Some(1),
                negative: None,
                control_positive: Some(0),
                control_negative: None,
                siemens: gm,
            },
            resistor(1, None, r),
            Element::Capacitor {
                positive: Some(1),
                negative: None,
                farads: cap,
            },
        ],
    };
    let n = network.dimension();
    let point = dc(&network, &vec![0.; n]);
    let mut ac = vec![Z::default(); n];
    ac[network.branch_equation(0).unwrap()] = Z::new(1., 0.);
    let x = linear::small_signal(&network, &point, f, &ac, &NewtonOptions::default()).unwrap();
    znear(x[1], Z::new(-gm, 0.) / Z::new(1. / r, TAU * f * cap));
}

// ------------------------------------------------------ ideal / lossy lines

#[test]
fn matched_ideal_line_is_a_pure_delay() {
    let (z0, td) = (50., 0.37e-9);
    let network = Network {
        node_count: 2,
        elements: vec![ideal_line(0, Some(1), z0, td)],
    };
    let fs = [1e8, 1.1e9, 2.9e9, 7.3e9];
    let ports = [port("P1", 0, z0), port("P2", 1, z0)];
    for point in scattering(&network, &ports, &fs).responses {
        let delay = Z::from_polar(1., -TAU * point.frequency_hz * td);
        znear(c(&point.s[0][0]), Z::default());
        znear(c(&point.s[1][1]), Z::default());
        znear(c(&point.s[1][0]), delay);
        znear(c(&point.s[0][1]), delay);
        near(c(&point.s[1][0]).norm(), 1.);
    }
}

#[test]
fn quarter_wave_transformer_gives_z0_squared_over_load() {
    let td = 0.25e-9;
    let f = 1. / (4. * td);
    for (z0, load) in [(100., 200.), (1250f64.sqrt(), 25.), (70., 30.)] {
        let network = Network {
            node_count: 2,
            elements: vec![ideal_line(0, Some(1), z0, td), resistor(1, None, load)],
        };
        let report = scattering(&network, &[port("P1", 0, 50.)], &[f]);
        let expected = reflection(Z::new(z0 * z0 / load, 0.), 50.);
        znear(c(&report.responses[0].s[0][0]), expected);
    }
    // sqrt(50*200) = 100 ohm into 200 ohm is an exact 50-ohm match.
    let network = Network {
        node_count: 2,
        elements: vec![ideal_line(0, Some(1), 100., td), resistor(1, None, 200.)],
    };
    let report = scattering(&network, &[port("P1", 0, 50.)], &[f]);
    assert!(c(&report.responses[0].s[0][0]).norm() < TOL);
}

#[test]
fn open_and_short_stubs_have_exact_input_reactance() {
    let (z0, td) = (65., 0.21e-9);
    let fs = [2.3e8, 9.7e8, 1.6e9, 3.1e9];
    let open = Network {
        // End B is a floating node: open circuit.
        node_count: 2,
        elements: vec![ideal_line(0, Some(1), z0, td)],
    };
    let short = Network {
        // End B on ground at both terminals: short circuit.
        node_count: 1,
        elements: vec![ideal_line(0, None, z0, td)],
    };
    let p = [port("P1", 0, 50.)];
    let ro = scattering(&open, &p, &fs);
    let rs = scattering(&short, &p, &fs);
    for (k, &f) in fs.iter().enumerate() {
        let theta = TAU * f * td;
        let z_open = Z::new(0., -z0 / theta.tan());
        let z_short = Z::new(0., z0 * theta.tan());
        znear(c(&ro.responses[k].s[0][0]), reflection(z_open, 50.));
        znear(c(&rs.responses[k].s[0][0]), reflection(z_short, 50.));
        near(c(&ro.responses[k].s[0][0]).norm(), 1.);
    }
}

#[test]
fn lossy_line_matches_distortionless_abcd_scattering() {
    let (z0, td, alpha) = (75., 0.43e-9, 0.31);
    let network = Network {
        node_count: 2,
        elements: vec![lossy_line(0, Some(1), z0, td, alpha)],
    };
    let fs = [1e7, 4.4e8, 1.9e9, 5.2e9];
    let (r1, r2) = (50., 33.);
    let report = scattering(&network, &[port("P1", 0, r1), port("P2", 1, r2)], &fs);
    for point in report.responses {
        let s = abcd_s(line_abcd(z0, alpha, TAU * point.frequency_hz * td), r1, r2);
        matrix_near(&point.s, &s.concat());
    }
    // Matched: S11 = 0 and S21 = exp(-alpha - j*2*pi*f*td).
    let report = scattering(&network, &[port("P1", 0, z0), port("P2", 1, z0)], &fs);
    for point in report.responses {
        znear(c(&point.s[0][0]), Z::default());
        znear(
            c(&point.s[1][0]),
            (-Z::new(alpha, TAU * point.frequency_hz * td)).exp(),
        );
        near(c(&point.s[1][0]).norm(), (-alpha).exp());
    }
}

#[test]
fn lossy_stubs_and_quarter_wave_use_hyperbolic_input_impedance() {
    let (z0, td, alpha) = (60., 0.3e-9, 0.12);
    let fs = [3.1e8, 1. / (4. * td), 1.7e9];
    let p = [port("P1", 0, 50.)];
    let open = Network {
        node_count: 2,
        elements: vec![lossy_line(0, Some(1), z0, td, alpha)],
    };
    let short = Network {
        node_count: 1,
        elements: vec![lossy_line(0, None, z0, td, alpha)],
    };
    let load = 140.;
    let loaded = Network {
        node_count: 2,
        elements: vec![
            lossy_line(0, Some(1), z0, td, alpha),
            resistor(1, None, load),
        ],
    };
    let (ro, rs, rl) = (
        scattering(&open, &p, &fs),
        scattering(&short, &p, &fs),
        scattering(&loaded, &p, &fs),
    );
    for (k, &f) in fs.iter().enumerate() {
        let g = Z::new(alpha, TAU * f * td);
        let t = g.tanh();
        znear(c(&ro.responses[k].s[0][0]), reflection(t.inv() * z0, 50.));
        znear(c(&rs.responses[k].s[0][0]), reflection(t * z0, 50.));
        let zin = (t * z0 + load) / (t * load + z0) * z0;
        znear(c(&rl.responses[k].s[0][0]), reflection(zin, 50.));
    }
}

#[test]
fn lossy_line_dc_and_ac_drive_match_exact_two_port() {
    let (z0, td, alpha, load, vin) = (90., 0.8e-9, 0.45, 120., 1.25);
    let network = Network {
        node_count: 2,
        elements: vec![
            source(0),
            lossy_line(0, Some(1), z0, td, alpha),
            resistor(1, None, load),
        ],
    };
    let n = network.dimension();
    let mut forcing = vec![0.; n];
    forcing[network.branch_equation(0).unwrap()] = vin;
    let point = dc(&network, &forcing);
    // DC: Va = cosh(a)*Vb + Z0*sinh(a)*Vb/RL; Ia = sinh(a)/Z0*Vb + cosh(a)*Vb/RL.
    let vb = vin / (alpha.cosh() + z0 * alpha.sinh() / load);
    near(point.state[1], vb);
    let ia = alpha.sinh() / z0 * vb + alpha.cosh() * vb / load;
    near(point.state[network.branch_equation(0).unwrap()], -ia);
    let line = network.internal_state_range(1).unwrap();
    near(point.state[line.start], ia);
    near(point.state[line.start + 1], -vb / load);

    let mut ac = vec![Z::default(); n];
    ac[network.branch_equation(0).unwrap()] = Z::new(1., 0.);
    for f in [0., 2.2e8, 9.1e8] {
        let x = linear::small_signal(&network, &point, f, &ac, &NewtonOptions::default()).unwrap();
        let [a, b, _, _] = line_abcd(z0, alpha, TAU * f * td);
        znear(x[1], (a + b / load).inv());
    }
}

#[test]
fn zero_attenuation_lossy_line_reproduces_the_ideal_line() {
    let fs = [1.5e8, 2.4e9, 6.6e9];
    let ports = [port("P1", 0, 50.), port("P2", 1, 50.)];
    let ideal = Network {
        node_count: 2,
        elements: vec![ideal_line(0, Some(1), 82., 0.29e-9)],
    };
    let lossy = Network {
        node_count: 2,
        elements: vec![lossy_line(0, Some(1), 82., 0.29e-9, 0.)],
    };
    let (a, b) = (
        scattering(&ideal, &ports, &fs),
        scattering(&lossy, &ports, &fs),
    );
    for (pa, pb) in a.responses.iter().zip(&b.responses) {
        for (x, y) in pa.s.iter().flatten().zip(pb.s.iter().flatten()) {
            assert!((c(x) - c(y)).norm() <= 1e-14, "{x:?} != {y:?}");
        }
    }
}

#[test]
fn lossy_line_domain_serde_and_nonlocal_refusals() {
    for alpha in [-1e-3, MAXIMUM_LINE_ATTENUATION_NP * 1.01, f64::NAN] {
        let network = Network {
            node_count: 2,
            elements: vec![lossy_line(0, Some(1), 50., 1e-9, alpha)],
        };
        assert!(matches!(network.validate(), Err(Error::InvalidInput(_))));
    }
    let network = Network {
        node_count: 2,
        elements: vec![
            lossy_line(0, Some(1), 50., 1e-9, 0.2),
            resistor(1, None, 50.),
        ],
    };
    network.validate().unwrap();
    assert!(network.has_transmission_lines());
    assert!(matches!(
        network.admit_harmonic_balance(),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        network.admit_time_domain(),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(
        network.distributed_model_metadata().unwrap()[0]["model"],
        "distortionless_constant_attenuation_v1"
    );
    let parsed: Element =
        serde_json::from_value(serde_json::json!({"kind":"lossy_transmission_line",
        "positive_a":0,"negative_a":null,"positive_b":1,"negative_b":null,
        "impedance_ohms":50.0,"delay_s":1e-9,"attenuation_np":0.2}))
        .unwrap();
    assert!(
        matches!(parsed, Element::LossyTransmissionLine { attenuation_np, .. } if attenuation_np == 0.2)
    );
    assert!(
        serde_json::from_value::<Element>(serde_json::json!({"kind":"lossy_transmission_line",
        "positive_a":0,"negative_a":null,"positive_b":1,"negative_b":null,
        "impedance_ohms":50.0,"delay_s":1e-9}))
        .is_err(),
        "attenuation must be explicit"
    );
    // The legacy lossless kind keeps its exact field set.
    serde_json::from_value::<Element>(serde_json::json!({"kind":"transmission_line",
        "positive_a":0,"negative_a":null,"positive_b":1,"negative_b":null,
        "impedance_ohms":50.0,"delay_s":1e-9}))
    .unwrap();
}

// ------------------------------------------------------- Touchstone N-port

fn touchstone(
    id: &str,
    nodes: &[usize],
    refs: &[f64],
    samples: Vec<(f64, Vec<Z>)>,
) -> SampledNetwork {
    let ports = nodes.len();
    SampledNetwork {
        id: id.into(),
        source: Source::TouchstoneFile {
            source_name: format!("{id}.s{ports}p"),
            source_format: "2.0".into(),
            port_count: ports,
            frequency_samples: samples.len(),
            wave_convention_declaration: "user-declared:power-rms:+jwt".into(),
            limitations: vec!["Analytic CIR-003 fixture; no physical provenance".into()],
        },
        port_names: (1..=ports).map(|i| format!("P{i}")).collect(),
        terminals: nodes
            .iter()
            .map(|&n| Terminals {
                positive: Some(n),
                negative: None,
            })
            .collect(),
        reference_ohms: refs.to_vec(),
        wave_convention: "power-rms:+jwt".into(),
        samples: samples
            .into_iter()
            .map(|(frequency_hz, s)| Sample {
                frequency_hz,
                s: s.into_iter().map(Fourier::from).collect(),
            })
            .collect(),
    }
}
fn sampled(
    core: &Network,
    ports: &[Port],
    frequencies: &[f64],
    blocks: &[SampledNetwork],
) -> crate::Result<scattering::Report> {
    let n = core.dimension();
    crate::sampled_network::analyze(
        core,
        &vec![1.; n],
        &vec![1.; n],
        ports,
        frequencies,
        blocks,
        &NewtonOptions::default(),
    )
}
/// Passive reciprocal 3-port: max row sum of |S| < 1, so ||S||_2 < 1.
fn three_port(f: f64) -> Vec<Z> {
    let w = f / 1e9;
    let s11 = Z::new(0.1, 0.05 * w);
    let s12 = Z::from_polar(0.3, -0.7 * w);
    let s13 = Z::new(0.02, 0.2);
    let s22 = Z::new(-0.15, 0.03 * w);
    let s23 = Z::from_polar(0.25, 0.4 - w);
    let s33 = Z::new(0.05, -0.1);
    vec![s11, s12, s13, s12, s22, s23, s13, s23, s33]
}

#[test]
fn touchstone_two_and_three_port_recover_exact_input_s() {
    let fs = [0.8e9, 1.6e9, 2.4e9];
    let core = |nodes| Network {
        node_count: nodes,
        elements: Vec::new(),
    };
    // 2-port with unequal references; measurement ports share them.
    // Max row sum of |S| is below 0.92, so the sample is strictly passive.
    let two = |f: f64| {
        let w = f / 1e9;
        vec![
            Z::new(0.2, -0.1 * w),
            Z::from_polar(0.6, -1.1 * w),
            Z::from_polar(0.6, -1.1 * w),
            Z::new(-0.05, 0.15),
        ]
    };
    let block = touchstone(
        "dut2",
        &[0, 1],
        &[50., 75.],
        fs.map(|f| (f, two(f))).to_vec(),
    );
    let ports = [port("A", 0, 50.), port("B", 1, 75.)];
    let report = sampled(&core(2), &ports, &fs, &[block]).unwrap();
    for (point, &f) in report.responses.iter().zip(&fs) {
        matrix_near(&point.s, &two(f));
    }
    // 3-port with mixed references 50/25/100 ohm.
    let refs = [50., 25., 100.];
    let block = touchstone(
        "dut3",
        &[0, 1, 2],
        &refs,
        fs.map(|f| (f, three_port(f))).to_vec(),
    );
    let ports = [port("A", 0, 50.), port("B", 1, 25.), port("C", 2, 100.)];
    let report = sampled(&core(3), &ports, &fs, std::slice::from_ref(&block)).unwrap();
    for (point, &f) in report.responses.iter().zip(&fs) {
        matrix_near(&point.s, &three_port(f));
    }
    // Exact lookup only: in-band but unsampled and out-of-band both refuse.
    for f in [1.2e9, 3.0e9, 0.1e9] {
        let error = sampled(&core(3), &ports, &[f], std::slice::from_ref(&block)).unwrap_err();
        assert!(
            matches!(&error, Error::InvalidInput(m) if m.contains("exact source frequency")),
            "{error:?}"
        );
    }
}

#[test]
fn touchstone_block_composes_with_an_rlc_core_exactly() {
    // Series impedance Zs two-port (equal 50-ohm references) with a core
    // shunt resistor at its far node: S11 = (Zs+R-50)/(Zs+R+50).
    let (r0, r) = (50., 82.);
    let fs = [1e9, 2e9];
    let zs = |f: f64| Z::new(20., 30. * f / 1e9);
    let block = touchstone(
        "series",
        &[0, 1],
        &[r0, r0],
        fs.map(|f| {
            let z = zs(f);
            let s11 = z / (z + 2. * r0);
            let s21 = Z::new(2. * r0, 0.) / (z + 2. * r0);
            (f, vec![s11, s21, s21, s11])
        })
        .to_vec(),
    );
    let core = Network {
        node_count: 2,
        elements: vec![resistor(1, None, r)],
    };
    let report = sampled(&core, &[port("A", 0, r0)], &fs, &[block]).unwrap();
    for (point, &f) in report.responses.iter().zip(&fs) {
        znear(c(&point.s[0][0]), reflection(zs(f) + r, r0));
    }
}

#[test]
fn touchstone_refuses_singular_active_and_inconsistent_files() {
    let fs = [1e9];
    let core = Network {
        node_count: 3,
        elements: Vec::new(),
    };
    let ports = [port("A", 0, 50.), port("B", 1, 50.), port("C", 2, 50.)];
    let refs = [50.; 3];
    let diagonal = |d: Z| {
        let mut s = vec![Z::default(); 9];
        for entry in s.iter_mut().step_by(4) {
            *entry = d;
        }
        s
    };
    // S = -I (all ports shorted): I+S is singular, Y does not exist.
    let shorted = touchstone(
        "short",
        &[0, 1, 2],
        &refs,
        vec![(1e9, diagonal(Z::new(-1., 0.)))],
    );
    assert!(matches!(
        sampled(&core, &ports, &fs, &[shorted]),
        Err(Error::InvalidInput(_))
    ));
    // |S11| > 1 is active.
    let active = touchstone(
        "active",
        &[0, 1, 2],
        &refs,
        vec![(1e9, diagonal(Z::new(1.2, 0.)))],
    );
    assert!(matches!(
        sampled(&core, &ports, &fs, &[active]),
        Err(Error::InvalidInput(_))
    ));
    // Declared port count must match the matrix.
    let mut wrong = touchstone("wrong", &[0, 1, 2], &refs, vec![(1e9, three_port(1e9))]);
    if let Source::TouchstoneFile { port_count, .. } = &mut wrong.source {
        *port_count = 2;
    }
    assert!(matches!(
        sampled(&core, &ports, &fs, &[wrong]),
        Err(Error::InvalidInput(_))
    ));
}

// ------------------------------------------------------------- microstrip

/// Hammerstad-Jensen (1980) zero-thickness formulas, written independently.
fn hj(u: f64, er: f64) -> (f64, f64) {
    let a = 1.
        + (1. / 49.) * ((u.powi(4) + (u / 52.) * (u / 52.)) / (u.powi(4) + 0.432)).ln()
        + (1. / 18.7) * (1. + (u / 18.1).powi(3)).ln();
    let b = 0.564 * ((er - 0.9) / (er + 3.)).powf(0.053);
    let eeff = 0.5 * (er + 1.) + 0.5 * (er - 1.) * (1. + 10. / u).powf(-a * b);
    let fu = 6. + (2. * PI - 6.) * (-(30.666 / u).powf(0.7528)).exp();
    let z_air = VACUUM_IMPEDANCE_OHMS / (2. * PI) * (fu / u + (1. + 4. / (u * u)).sqrt()).ln();
    (z_air / eeff.sqrt(), eeff)
}

#[test]
fn microstrip_matches_hammerstad_jensen_closed_form() {
    let h = 0.5e-3;
    for (ratio, er) in [(0.25, 2.2), (0.5, 3.66), (1.9, 4.4), (3.0, 9.8), (8.0, 1.0)] {
        let width = ratio * h;
        let d = quasistatic_microstrip(HJ_QUASISTATIC_PEC_MODEL, width, h, 0.02, er).unwrap();
        let (z0, eeff) = hj(width / h, er);
        near(d.impedance_ohms, z0);
        near(d.effective_relative_permittivity, eeff);
        near(
            d.delay_s * 1e9,
            0.02 * eeff.sqrt() / VACUUM_LIGHT_SPEED_M_S * 1e9,
        );
    }
    // Air line: eps_eff is exactly 1.
    let (_, eeff) = hj(2.0, 1.0);
    near(eeff, 1.);
}

#[test]
fn microstrip_line_transforms_load_with_exact_hj_propagation() {
    let (h, u, er, length, load) = (0.5e-3, 0.8, 4.4, 0.04, 12.);
    let element = Element::MicrostripLine {
        positive_a: Some(0),
        negative_a: None,
        positive_b: Some(1),
        negative_b: None,
        model: HJ_QUASISTATIC_PEC_MODEL.into(),
        width_m: u * h,
        height_m: h,
        length_m: length,
        relative_permittivity: er,
    };
    let network = Network {
        node_count: 2,
        elements: vec![element, resistor(1, None, load)],
    };
    let (z0, eeff) = hj(u * h / h, er);
    let fmax = 1e-4 * VACUUM_LIGHT_SPEED_M_S / h;
    let fs = [0.1 * fmax, 0.5 * fmax, 0.99 * fmax];
    let report = scattering(&network, &[port("P1", 0, 50.)], &fs);
    for (point, &f) in report.responses.iter().zip(&fs) {
        let t = (TAU * f * length * eeff.sqrt() / VACUUM_LIGHT_SPEED_M_S).tan();
        let zin = Z::new(load, z0 * t) / Z::new(z0, load * t) * z0;
        znear(c(&point.s[0][0]), reflection(zin, 50.));
    }
    // The HJ quasistatic domain cannot reach a quarter wave (theta <= ~0.13
    // rad at L/H <= 100): the quarter-wave frequency is refused, not aliased.
    let quarter = VACUUM_LIGHT_SPEED_M_S / (4. * length * eeff.sqrt());
    assert!(matches!(
        network.admit_frequencies(&[quarter]),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn hj_sized_ideal_line_realizes_exact_quarter_wave_match() {
    // Size a microstrip by HJ, then use its Z0/eps_eff in the exact ideal
    // line at a quarter wave: Zin = Z0^2/RL.
    let (h, u, er) = (0.5e-3, 1.9, 4.4);
    let d = quasistatic_microstrip(HJ_QUASISTATIC_PEC_MODEL, u * h, h, 0.02, er).unwrap();
    let z0 = d.impedance_ohms;
    let load = z0 * z0 / 50.;
    let f = 2.4e9;
    let length = VACUUM_LIGHT_SPEED_M_S / (4. * f * d.effective_relative_permittivity.sqrt());
    let td = length * d.effective_relative_permittivity.sqrt() / VACUUM_LIGHT_SPEED_M_S;
    let network = Network {
        node_count: 2,
        elements: vec![ideal_line(0, Some(1), z0, td), resistor(1, None, load)],
    };
    let report = scattering(&network, &[port("P1", 0, 50.)], &[f]);
    assert!(c(&report.responses[0].s[0][0]).norm() < TOL);
}
