//! CIR-003 ideal linear sources: independent current source, VCCS and VCVS.
//! Thresholds (tmp/em-rfic-next/LINEAR_SOURCES_PLAN.md): voltage/complex gain
//! abs 1e-10, current abs 1e-12 A, Jacobian relative 1e-8 plus abs 1e-10.
use metaclaw_circuit::{
    DaeModel,
    linear::{OperatingPoint, operating_point, small_signal},
    network::{Element, Network},
    numerics::NewtonOptions,
};
use num_complex::Complex64 as Z;
use std::f64::consts::{PI, TAU};

const VOLT_TOL: f64 = 1e-10;
const AMP_TOL: f64 = 1e-12;
const JAC_REL: f64 = 1e-8;
const JAC_ABS: f64 = 1e-10;

fn resistor(p: Option<usize>, n: Option<usize>, ohms: f64) -> Element {
    Element::Resistor {
        positive: p,
        negative: n,
        ohms,
    }
}
fn capacitor(p: Option<usize>, n: Option<usize>, farads: f64) -> Element {
    Element::Capacitor {
        positive: p,
        negative: n,
        farads,
    }
}
fn vsource(p: Option<usize>, n: Option<usize>) -> Element {
    Element::VoltageSource {
        positive: p,
        negative: n,
    }
}
fn isource(p: Option<usize>, n: Option<usize>) -> Element {
    Element::CurrentSource {
        positive: p,
        negative: n,
    }
}
fn vccs(
    p: Option<usize>,
    n: Option<usize>,
    cp: Option<usize>,
    cn: Option<usize>,
    siemens: f64,
) -> Element {
    Element::Vccs {
        positive: p,
        negative: n,
        control_positive: cp,
        control_negative: cn,
        siemens,
    }
}
fn vcvs(
    p: Option<usize>,
    n: Option<usize>,
    cp: Option<usize>,
    cn: Option<usize>,
    gain: f64,
) -> Element {
    Element::Vcvs {
        positive: p,
        negative: n,
        control_positive: cp,
        control_negative: cn,
        gain,
    }
}
fn dc(network: &Network, source: &[f64]) -> OperatingPoint {
    network.validate().unwrap();
    operating_point(
        network,
        source,
        &vec![0.; network.dimension()],
        &NewtonOptions::default(),
    )
    .unwrap()
}
fn ac(network: &Network, point: &OperatingPoint, f: f64, source: &[Z]) -> Vec<Z> {
    small_signal(network, point, f, source, &NewtonOptions::default()).unwrap()
}
fn close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: actual {actual:e}, expected {expected:e}"
    );
}
fn close_z(actual: Z, expected: Z, tol: f64, what: &str) {
    assert!(
        (actual - expected).norm() <= tol,
        "{what}: actual {actual}, expected {expected}"
    );
}
fn phasor(magnitude: f64, degrees: f64) -> Z {
    Z::from_polar(magnitude, degrees * PI / 180.)
}

#[test]
fn current_source_dc_polarity_into_resistor() {
    // Forcing -I at positive for 2 mA flowing positive->negative through the source.
    let forward = Network {
        node_count: 1,
        elements: vec![isource(Some(0), None), resistor(Some(0), None, 1e3)],
    };
    assert_eq!(forward.dimension(), 1);
    assert!(forward.has_linear_sources());
    let point = dc(&forward, &[-0.002]);
    close(point.state[0], -2., VOLT_TOL, "forward current source");
    let reverse = Network {
        node_count: 1,
        elements: vec![isource(None, Some(0)), resistor(Some(0), None, 1e3)],
    };
    // Same physical 2 mA source current, reversed terminals: +I at negative node.
    let point = dc(&reverse, &[0.002]);
    close(point.state[0], 2., VOLT_TOL, "reversed current source");
    // Source stamps nothing itself: f(x) is only the resistor current.
    let mut f = [0.];
    forward.current(&[1.7], &mut f).unwrap();
    close(f[0], 1.7e-3, AMP_TOL, "current source owns no f stamp");
}

#[test]
fn current_source_ac_into_parallel_rc() {
    let network = Network {
        node_count: 1,
        elements: vec![
            isource(Some(0), None),
            resistor(Some(0), None, 1e3),
            capacitor(Some(0), None, 100e-12),
        ],
    };
    let point = dc(&network, &[0.]);
    let current = phasor(1e-3, 30.);
    for f in [1e3, 1e6, 10e6] {
        let response = ac(&network, &point, f, &[-current]);
        let expected = -current / Z::new(1e-3, TAU * f * 100e-12);
        close_z(
            response[0],
            expected,
            VOLT_TOL,
            &format!("current source AC at {f}"),
        );
    }
}

#[test]
fn differential_current_sources_preserve_kcl_and_linear_superposition() {
    let network = Network {
        node_count: 2,
        elements: vec![
            resistor(Some(0), None, 1e3),
            resistor(Some(1), None, 2e3),
            capacitor(Some(0), None, 100e-12),
            capacitor(Some(1), None, 50e-12),
            isource(Some(0), Some(1)),
            isource(None, Some(0)),
        ],
    };
    // 2mA from node0 to node1 plus 0.5mA ground to node0.
    let point = dc(&network, &[-0.0015, 0.002]);
    close(point.state[0], -1.5, VOLT_TOL, "differential DC positive");
    close(point.state[1], 4., VOLT_TOL, "differential DC negative");
    let first = phasor(0.001, 30.);
    let second = phasor(0.0004, -70.);
    for f in [1e3, 1e6, 1e7] {
        let a = ac(&network, &point, f, &[-first, first]);
        let b = ac(&network, &point, f, &[second, Z::new(0., 0.)]);
        let both = ac(&network, &point, f, &[-first + second, first]);
        let expected = [
            (-first + second) / Z::new(0.001, TAU * f * 100e-12),
            first / Z::new(0.0005, TAU * f * 50e-12),
        ];
        for node in 0..2 {
            close_z(
                both[node],
                expected[node],
                VOLT_TOL,
                "differential source AC",
            );
            close_z(
                both[node],
                a[node] + b[node],
                VOLT_TOL,
                "source superposition",
            );
        }
    }
}

#[test]
fn vccs_dc_gain_and_polarity() {
    let vin = 0.3;
    for gm in [0.002, 0., -0.002] {
        for (output_reversed, control_reversed) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let (p, n) = if output_reversed {
                (None, Some(1))
            } else {
                (Some(1), None)
            };
            let (cp, cn) = if control_reversed {
                (None, Some(0))
            } else {
                (Some(0), None)
            };
            let network = Network {
                node_count: 2,
                elements: vec![
                    vsource(Some(0), None),
                    vccs(p, n, cp, cn, gm),
                    resistor(Some(1), None, 1e3),
                ],
            };
            assert_eq!(network.dimension(), 3);
            let point = dc(&network, &[0., 0., vin]);
            let sign = if output_reversed ^ control_reversed {
                -1.
            } else {
                1.
            };
            close(point.state[0], vin, VOLT_TOL, "VCCS input");
            close(
                point.state[1],
                -sign * gm * vin * 1e3,
                VOLT_TOL,
                "VCCS output",
            );
            // Ideal VCCS control draws no current from the input source.
            close(point.state[2], 0., AMP_TOL, "VCCS control current");
        }
    }
    // Equal control pair is a valid zero control voltage.
    let network = Network {
        node_count: 2,
        elements: vec![
            vsource(Some(0), None),
            vccs(Some(1), None, Some(0), Some(0), 0.002),
            resistor(Some(1), None, 1e3),
        ],
    };
    let point = dc(&network, &[0., 0., vin]);
    close(point.state[1], 0., VOLT_TOL, "VCCS equal control pair");
}

#[test]
fn vccs_ac_gain_with_rc_load() {
    let vin = phasor(0.3, 30.);
    for gm in [0.002, -0.002] {
        let network = Network {
            node_count: 2,
            elements: vec![
                vsource(Some(0), None),
                vccs(Some(1), None, Some(0), None, gm),
                resistor(Some(1), None, 1e3),
                capacitor(Some(1), None, 100e-12),
            ],
        };
        let point = dc(&network, &[0., 0., 0.]);
        for f in [1e3, 1e6, 10e6] {
            let response = ac(&network, &point, f, &[Z::new(0., 0.), Z::new(0., 0.), vin]);
            let gain = response[1] / response[0];
            let expected = -gm / Z::new(1e-3, TAU * f * 100e-12);
            close_z(response[0], vin, VOLT_TOL, "VCCS AC input");
            close_z(gain, expected, VOLT_TOL, &format!("VCCS AC gain at {f}"));
            close_z(
                response[1],
                expected * vin,
                VOLT_TOL,
                &format!("VCCS AC output at {f}"),
            );
        }
    }
}

#[test]
fn vcvs_differential_output_branch_current_and_control_polarity() {
    // in_p=0, in_n=1, out_p=2, out_n=3; control voltage 0.5-0.2=0.3 V.
    for gain in [-3., 0., 2.5] {
        for control_reversed in [false, true] {
            let (cp, cn) = if control_reversed {
                (Some(1), Some(0))
            } else {
                (Some(0), Some(1))
            };
            let network = Network {
                node_count: 4,
                elements: vec![
                    vsource(Some(0), None),
                    vsource(Some(1), None),
                    vcvs(Some(2), Some(3), cp, cn, gain),
                    resistor(Some(2), Some(3), 1e3),
                    resistor(Some(3), None, 500.),
                ],
            };
            assert_eq!(network.dimension(), 7);
            assert_eq!(network.branch_equation(2).unwrap(), 6);
            let point = dc(&network, &[0., 0., 0., 0., 0.5, 0.2, 0.]);
            let vc = if control_reversed { -0.3 } else { 0.3 };
            let vout = point.state[2] - point.state[3];
            close(vout, gain * vc, VOLT_TOL, "VCVS differential output");
            close(point.state[3], 0., VOLT_TOL, "VCVS output common node");
            close(point.state[6], -vout / 1e3, AMP_TOL, "VCVS branch current");
            // Control inputs draw no current from the driving voltage sources.
            close(point.state[4], 0., AMP_TOL, "VCVS control current p");
            close(point.state[5], 0., AMP_TOL, "VCVS control current n");
        }
    }
}

#[test]
fn vcvs_branch_index_after_inductor_and_voltage_source() {
    // in=0, out=1, n2=2. Branches: inductor=3, voltage source=4, VCVS=5.
    for gain in [-3., 0., 2.5] {
        let network = Network {
            node_count: 3,
            elements: vec![
                Element::Inductor {
                    positive: Some(2),
                    negative: None,
                    henries: 1e-9,
                    series_ohms: 1.,
                },
                resistor(Some(2), None, 1e3),
                vsource(Some(0), None),
                vcvs(Some(1), None, Some(0), None, gain),
                resistor(Some(1), None, 1e3),
                isource(Some(2), None),
            ],
        };
        assert_eq!(network.dimension(), 6);
        assert_eq!(network.branch_equation(0).unwrap(), 3);
        assert_eq!(network.branch_equation(2).unwrap(), 4);
        assert_eq!(network.branch_equation(3).unwrap(), 5);
        assert!(network.branch_equation(5).is_err());
        assert_eq!(network.internal_state_range(3).unwrap(), 5..6);
        assert_eq!(network.internal_state_range(5).unwrap(), 6..6);
        let point = dc(&network, &[0., 0., -1e-3, 0., 0.3, 0.]);
        let vout = gain * 0.3;
        close(point.state[0], 0.3, VOLT_TOL, "input");
        close(point.state[1], vout, VOLT_TOL, "VCVS output");
        close(point.state[5], -vout / 1e3, AMP_TOL, "VCVS branch current");
        close(point.state[4], 0., AMP_TOL, "voltage source current");
        let v2 = -1e-3 / 1.001;
        close(point.state[2], v2, VOLT_TOL, "current-source node");
        close(point.state[3], v2, AMP_TOL, "inductor branch current");
    }
}

#[test]
fn vcvs_complex_gain_and_branch_current_hold_under_rc_loading() {
    let vin = phasor(0.2, 37.);
    for gain in [-3., 0., 2.5] {
        for reversed_control in [false, true] {
            let (cp, cn) = if reversed_control {
                (None, Some(0))
            } else {
                (Some(0), None)
            };
            let network = Network {
                node_count: 2,
                elements: vec![
                    vsource(Some(0), None),
                    vcvs(Some(1), None, cp, cn, gain),
                    resistor(Some(1), None, 1e3),
                    capacitor(Some(1), None, 100e-12),
                ],
            };
            let point = dc(&network, &[0., 0., 0., 0.]);
            let expected_voltage = vin * gain * if reversed_control { -1. } else { 1. };
            for f in [1e3, 1e6, 1e7] {
                let response = ac(
                    &network,
                    &point,
                    f,
                    &[Z::new(0., 0.), Z::new(0., 0.), vin, Z::new(0., 0.)],
                );
                close_z(
                    response[1],
                    expected_voltage,
                    VOLT_TOL,
                    "VCVS complex voltage",
                );
                close_z(
                    response[3],
                    -Z::new(0.001, TAU * f * 100e-12) * expected_voltage,
                    AMP_TOL,
                    "VCVS complex branch current",
                );
                close_z(
                    response[2],
                    Z::new(0., 0.),
                    AMP_TOL,
                    "VCVS control draws no current",
                );
            }
        }
    }
}

fn dense(n: usize, entries: &[(usize, usize, f64)]) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.; n]; n];
    for &(r, c, v) in entries {
        m[r][c] += v;
    }
    m
}

#[test]
fn analytic_jacobian_matches_central_differences_and_q_is_zero() {
    // Nodes 0..4; Inductor and VoltageSource precede the VCVS branch.
    let network = Network {
        node_count: 4,
        elements: vec![
            Element::Inductor {
                positive: Some(3),
                negative: Some(2),
                henries: 2e-9,
                series_ohms: 0.5,
            },
            vsource(Some(0), None),
            resistor(Some(0), Some(1), 750.),
            resistor(Some(1), None, 1.2e3),
            resistor(Some(2), None, 330.),
            resistor(Some(3), None, 2.2e3),
            isource(Some(1), Some(3)),
            vccs(Some(2), Some(1), Some(0), Some(3), -0.0037),
            vccs(None, Some(3), Some(1), None, 0.0021),
            vcvs(Some(3), Some(1), Some(2), Some(0), -1.75),
            vcvs(Some(2), None, None, Some(1), 0.),
            resistor(Some(2), Some(3), 470.),
        ],
    };
    network.validate().unwrap();
    let n = network.dimension();
    // 4 nodes + inductor, voltage source and two VCVS branches.
    assert_eq!(n, 8);
    assert_eq!(network.branch_equation(10).unwrap(), 7);
    let x = [0.37, -0.81, 1.23, -0.44, 2.1e-3, -3.7e-3, 1.9e-3, -0.6e-3];
    let analytic = network.analytic_jacobian(&x).unwrap().unwrap();
    assert_eq!(analytic.dimension, n);
    let g = dense(n, &analytic.current);
    let c = dense(n, &analytic.charge);
    for j in 0..n {
        // Linear stamps: central differences have no truncation error.
        let h = 1e-3 * x[j].abs().max(1e-2);
        let mut plus = x.to_vec();
        let mut minus = x.to_vec();
        plus[j] += h;
        minus[j] -= h;
        let (mut fp, mut fm) = (vec![0.; n], vec![0.; n]);
        network.current(&plus, &mut fp).unwrap();
        network.current(&minus, &mut fm).unwrap();
        let (mut qp, mut qm) = (vec![0.; n], vec![0.; n]);
        network.charge(&plus, &mut qp).unwrap();
        network.charge(&minus, &mut qm).unwrap();
        for i in 0..n {
            let fd = (fp[i] - fm[i]) / (2. * h);
            assert!(
                (g[i][j] - fd).abs() <= JAC_ABS + JAC_REL * fd.abs(),
                "current Jacobian ({i},{j}): analytic {} vs FD {fd}",
                g[i][j]
            );
            let qd = (qp[i] - qm[i]) / (2. * h);
            assert!(
                (c[i][j] - qd).abs() <= JAC_ABS + JAC_REL * qd.abs(),
                "charge Jacobian ({i},{j}): analytic {} vs FD {qd}",
                c[i][j]
            );
        }
    }
    // Spot-check the exact source stamps at their known coordinates.
    // VCVS branch (element 9) is state 6: Vp(3)-Vn(1)-gain*(V2-V0).
    assert_eq!(network.branch_equation(9).unwrap(), 6);
    close(g[6][3], 1., 0., "VCVS dVp");
    close(g[6][1], -1., 0., "VCVS dVn");
    close(g[6][2], 1.75, 0., "VCVS dVcp");
    close(g[6][0], -1.75, 0., "VCVS dVcn");
    close(g[3][6], 1., 0., "VCVS KCL positive");
    close(g[1][6], -1., 0., "VCVS KCL negative");

    // Ideal sources carry no charge and no charge derivative.
    let sources_only = Network {
        node_count: 3,
        elements: vec![
            isource(Some(0), Some(1)),
            vccs(Some(1), None, Some(0), Some(2), 0.004),
            vcvs(Some(2), Some(0), Some(1), None, 3.),
            resistor(Some(0), None, 1e3),
            resistor(Some(1), None, 1e3),
            resistor(Some(2), None, 1e3),
        ],
    };
    let x = [0.4, -0.2, 0.9, 1.3e-3];
    let mut q = vec![1.; 4];
    sources_only.charge(&x, &mut q).unwrap();
    assert!(
        q.iter().all(|v| *v == 0.),
        "ideal source q must be zero: {q:?}"
    );
    let entries = sources_only.analytic_jacobian(&x).unwrap().unwrap();
    assert!(entries.charge.iter().all(|e| e.2 == 0.));
    let mut increment = vec![1.; 4];
    sources_only
        .charge_increment(&x, &[1., 2., 3., 4.], &mut increment)
        .unwrap();
    assert!(increment.iter().all(|v| *v == 0.));
}

#[test]
fn validation_refuses_invalid_terminals_and_nonfinite_gains() {
    let with = |element: Element| Network {
        node_count: 2,
        elements: vec![
            resistor(Some(0), None, 1e3),
            resistor(Some(1), None, 1e3),
            element,
        ],
    };
    // Accepted: signed and zero values, ground/equal control pairs.
    for element in [
        isource(Some(0), Some(1)),
        isource(None, Some(1)),
        vccs(Some(0), None, Some(1), None, 0.),
        vccs(Some(0), Some(1), None, None, -0.002),
        vccs(Some(1), None, Some(0), Some(0), 0.002),
        vcvs(Some(0), None, Some(1), None, 0.),
        vcvs(None, Some(1), None, None, -3.),
        vcvs(Some(0), Some(1), Some(1), Some(1), 2.5),
    ] {
        with(element.clone()).validate().unwrap();
    }
    // Refused: terminal/control out of range, coincident outputs, nonfinite values.
    for element in [
        isource(Some(2), None),
        isource(None, Some(7)),
        isource(Some(1), Some(1)),
        isource(None, None),
        vccs(Some(2), None, Some(0), None, 0.002),
        vccs(Some(0), Some(0), Some(1), None, 0.002),
        vccs(None, None, Some(1), None, 0.002),
        vccs(Some(0), None, Some(2), None, 0.002),
        vccs(Some(0), None, None, Some(9), 0.002),
        vccs(Some(0), None, Some(1), None, f64::NAN),
        vccs(Some(0), None, Some(1), None, f64::INFINITY),
        vccs(Some(0), None, Some(1), None, f64::NEG_INFINITY),
        vcvs(Some(0), None, Some(1), Some(2), 1.),
        vcvs(Some(3), None, Some(1), None, 1.),
        vcvs(Some(1), Some(1), Some(0), None, 1.),
        vcvs(None, None, Some(0), None, 1.),
        vcvs(Some(0), None, Some(1), None, f64::NAN),
        vcvs(Some(0), None, Some(1), None, f64::INFINITY),
        vcvs(Some(0), None, Some(1), None, f64::NEG_INFINITY),
    ] {
        let network = with(element.clone());
        assert!(network.validate().is_err(), "must refuse {element:?}");
        let mut out = vec![0.; network.dimension()];
        assert!(
            network
                .current(&vec![0.; network.dimension()], &mut out)
                .is_err()
        );
    }
    let passive = Network {
        node_count: 1,
        elements: vec![resistor(Some(0), None, 1e3), vsource(Some(0), None)],
    };
    assert!(!passive.has_linear_sources());
    for element in [
        isource(Some(0), None),
        vccs(Some(0), None, Some(1), None, 1e-3),
        vcvs(Some(0), None, Some(1), None, 1.),
    ] {
        assert!(with(element).has_linear_sources());
    }
}

#[test]
fn serde_kinds_round_trip_and_deny_unknown_fields() {
    let elements = [
        (isource(Some(0), None), "current_source"),
        (vccs(Some(1), None, Some(0), None, -0.002), "vccs"),
        (vcvs(Some(1), Some(0), Some(0), None, 2.5), "vcvs"),
    ];
    for (element, kind) in elements {
        let value = serde_json::to_value(&element).unwrap();
        assert_eq!(value["kind"], kind);
        let back: Element = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&back).unwrap(), value);
        let mut extra = value;
        extra["unexpected"] = serde_json::json!(1);
        assert!(serde_json::from_value::<Element>(extra).is_err());
    }
    let parsed: Element = serde_json::from_str(
        r#"{"kind":"vcvs","positive":1,"negative":null,"control_positive":0,"control_negative":null,"gain":-3.0}"#,
    )
    .unwrap();
    assert!(matches!(parsed, Element::Vcvs { gain, .. } if gain == -3.));
}

fn unilateral(vccs_kind: bool) -> (Network, Vec<metaclaw_circuit::scattering::Port>) {
    use metaclaw_circuit::scattering::Port;
    let network = if vccs_kind {
        Network {
            node_count: 2,
            elements: vec![
                resistor(Some(0), None, 50.),
                resistor(Some(1), None, 50.),
                vccs(Some(1), None, Some(0), None, -0.04),
            ],
        }
    } else {
        Network {
            node_count: 3,
            elements: vec![
                resistor(Some(0), None, 50.),
                resistor(Some(1), Some(2), 50.),
                vcvs(Some(1), None, Some(0), None, 2.),
            ],
        }
    };
    let output = if vccs_kind { 1 } else { 2 };
    (
        network,
        vec![
            Port {
                id: "in".into(),
                positive: Some(0),
                negative: None,
                reference_ohms: 50.,
            },
            Port {
                id: "out".into(),
                positive: Some(output),
                negative: None,
                reference_ohms: 50.,
            },
        ],
    )
}

#[test]
fn unilateral_scattering_matches_the_independent_matched_port_equations() {
    for kind in [true, false] {
        let (network, ports) = unilateral(kind);
        let n = network.dimension();
        let point = dc(&network, &vec![0.; n]);
        let report = metaclaw_circuit::scattering::analyze(
            &network,
            &point,
            &NewtonOptions::default(),
            network.node_count,
            &vec![1.; n],
            &vec![1.; n],
            &ports,
            &[1e9, 2e9, 3e9],
        )
        .unwrap();
        for response in report.responses {
            for output in 0..2 {
                for incident in 0..2 {
                    let value = response.s[output][incident];
                    let expected = if output == 1 && incident == 0 { 1. } else { 0. };
                    close_z(
                        Z::new(value.re, value.im),
                        Z::new(expected, 0.),
                        VOLT_TOL,
                        "unilateral S",
                    );
                }
            }
            for (residual, limit) in response
                .normalized_mna_residuals
                .iter()
                .zip(response.normalized_mna_residual_limits)
            {
                assert!(*residual <= limit, "Original MNA residual gate changed");
            }
        }
    }
}

#[test]
fn actual_cli_executes_dc_ac_scattering_and_refuses_an_untested_source_family() {
    use serde_json::{Value, json};
    use std::{fs, process::Command};
    let binary = env!("CARGO_BIN_EXE_metaclaw-circuit");
    let advertised = Command::new(binary).arg("--capabilities").output().unwrap();
    assert!(advertised.status.success());
    let capabilities: Value = serde_json::from_slice(&advertised.stdout).unwrap();
    assert_eq!(capabilities["features"]["linear_sources_v1"], true);
    assert_eq!(
        capabilities["linear_source_scope"]["analysis_kinds"],
        json!(["dc", "ac", "scattering"])
    );
    let parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/em-rfic-next");
    fs::create_dir_all(&parent).unwrap();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = parent.join(format!("rust-cli-{stamp}"));
    fs::create_dir(&root).unwrap();
    let mut ordinal = 0usize;
    let mut run = |network: &Network, analysis: Value, success: bool| -> Value {
        ordinal += 1;
        let case = root.join(format!("case-{ordinal}"));
        fs::create_dir(&case).unwrap();
        let input = case.join("input.json");
        let output = case.join("output");
        let n = network.dimension();
        let request = json!({"schema":"metaclaw.circuit-request/1","network":network,"state_scales":vec![1.;n],"equation_scales":vec![1.;n],"em":null,"analysis":analysis});
        fs::write(&input, serde_json::to_vec(&request).unwrap()).unwrap();
        let process = Command::new(binary)
            .arg(&input)
            .arg(&output)
            .output()
            .unwrap();
        fs::write(case.join("stdout.log"), &process.stdout).unwrap();
        fs::write(case.join("stderr.log"), &process.stderr).unwrap();
        assert_eq!(
            process.status.success(),
            success,
            "{}",
            String::from_utf8_lossy(&process.stderr)
        );
        if success {
            serde_json::from_slice(&fs::read(output.join("result.json")).unwrap()).unwrap()
        } else {
            Value::Null
        }
    };
    let current = Network {
        node_count: 1,
        elements: vec![resistor(Some(0), None, 1000.), isource(Some(0), None)],
    };
    let result = run(
        &current,
        json!({"kind":"dc","source":[-0.002],"initial":[0.]}),
        true,
    );
    close(
        result["result"]["physical_state"][0].as_f64().unwrap(),
        -2.,
        VOLT_TOL,
        "CLI current DC",
    );
    let rc = Network {
        node_count: 1,
        elements: vec![
            resistor(Some(0), None, 1000.),
            capacitor(Some(0), None, 100e-12),
            isource(Some(0), None),
        ],
    };
    let injection = -phasor(0.001, 30.);
    let result = run(
        &rc,
        json!({"kind":"ac","dc_source":[0.],"initial":[0.],"frequencies_hz":[1e3,1e6,1e7],"excitation":[{"re":injection.re,"im":injection.im}]}),
        true,
    );
    for (row, frequency) in result["result"]["responses"]
        .as_array()
        .unwrap()
        .iter()
        .zip([1e3, 1e6, 1e7])
    {
        let value = &row["physical_state"][0];
        close_z(
            Z::new(value["re"].as_f64().unwrap(), value["im"].as_f64().unwrap()),
            injection / Z::new(0.001, TAU * frequency * 100e-12),
            VOLT_TOL,
            "CLI RC current AC",
        );
    }
    for kind in [true, false] {
        let (network, ports) = unilateral(kind);
        let n = network.dimension();
        let result = run(
            &network,
            json!({"kind":"scattering","dc_source":vec![0.;n],"initial":vec![0.;n],"ports":ports,"frequencies_hz":[1e9,2e9,3e9]}),
            true,
        );
        for row in result["result"]["scattering"]["responses"]
            .as_array()
            .unwrap()
        {
            let value = &row["s"][1][0];
            close_z(
                Z::new(value["re"].as_f64().unwrap(), value["im"].as_f64().unwrap()),
                Z::new(1., 0.),
                VOLT_TOL,
                "CLI unilateral S21",
            );
        }
    }
    run(
        &current,
        json!({"kind":"sampled_scattering","ports":[],"frequencies_hz":[],"sampled_networks":[]}),
        false,
    );
    let unconstrained = Network {
        node_count: 1,
        elements: vec![isource(Some(0), None)],
    };
    run(
        &unconstrained,
        json!({"kind":"dc","source":[-0.002],"initial":[0.]}),
        false,
    );
    // Remove only the successful, uniquely owned test tree; failed evidence stays.
    assert!(
        root.canonicalize()
            .unwrap()
            .starts_with(parent.canonicalize().unwrap())
    );
    fs::remove_dir_all(root).unwrap();
}
