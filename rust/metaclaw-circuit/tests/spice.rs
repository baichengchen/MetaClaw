//! Frozen importer gates: elementary series-RLC analytic response 1e-9,
//! source/DC polarity 1e-10, exact source conventions/semantic roundtrip,
//! suffix equivalence and fail-closed unsupported/nonfinite input.
use metaclaw_circuit::{DaeModel, TimeSource, hb, linear, numerics::NewtonOptions, spice::*};
use num_complex::Complex64;

#[test]
fn imported_series_rlc_matches_impedance_and_hb_branch_current() {
    let ir = parse("Series RLC\nV1 in 0 DC 0 AC 1 SIN(0 1 1k)\nR1 in mid 10\nL1 mid out 1m\nC1 out 0 1u\n.end\n").unwrap();
    let circuit = ir.lower().unwrap();
    let n = circuit.network.dimension();
    let options = NewtonOptions::default();
    let point = linear::operating_point(
        &circuit.network,
        &circuit.dc_rhs().unwrap(),
        &vec![0.; n],
        &options,
    )
    .unwrap();
    let f = 1000.;
    let actual = linear::small_signal(
        &circuit.network,
        &point,
        f,
        &circuit.ac_rhs().unwrap(),
        &options,
    )
    .unwrap();
    let omega = std::f64::consts::TAU * f;
    let current = Complex64::new(1., 0.) / Complex64::new(10., omega * 0.001 - 1. / (omega * 1e-6));
    let voltage_branch = circuit.network.branch_equation(0).unwrap();
    assert!((actual[voltage_branch] + current).norm() < 1e-9);
    let lattice = hb::Lattice::new(vec![f], vec![1], 2).unwrap();
    let source = circuit.hb_rhs(&lattice).unwrap();
    let result = hb::solve(
        &circuit.network,
        &lattice,
        &source,
        &hb::Options::default(),
        None,
    )
    .unwrap();
    let value: Complex64 = result
        .spectrum
        .get(&lattice, voltage_branch, &[1])
        .unwrap()
        .into();
    assert!((value - Complex64::new(0., 0.5) * current).norm() < 1e-9);
}
#[test]
fn current_source_polarity_and_voltage_source_branch_order_are_explicit() {
    let c = parse("Current polarity\nI1 0 OUT DC 2m\nR1 out 0 1k\nVref ref 0 DC -3\n.end")
        .unwrap()
        .lower()
        .unwrap();
    let rhs = c.dc_rhs().unwrap();
    assert_eq!(rhs, vec![0.002, 0., -3.]);
    // Mixed ampere/volt MNA rows require convergence controls tighter than the
    // unchanged 1e-10 V readback gate. The first default-control run missed it;
    // retain the gate and refine the solve rather than loosening the assertion.
    let controls = NewtonOptions {
        absolute_tolerance: 1e-14,
        relative_tolerance: 1e-14,
        ..NewtonOptions::default()
    };
    let op = linear::operating_point(
        &c.network,
        &rhs,
        &vec![0.; c.network.dimension()],
        &controls,
    )
    .unwrap();
    assert!((op.state[0] - 2.).abs() < 1e-10);
    assert!((op.state[1] + 3.).abs() < 1e-10);
    let reverse = parse("Reverse\nI1 OUT 0 2m\nR1 out 0 1k\n.end")
        .unwrap()
        .lower()
        .unwrap();
    assert_eq!(reverse.dc_rhs().unwrap(), vec![-0.002]);
}
#[test]
fn ac_is_peak_cosine_phasor_and_sin_hb_is_half_peak() {
    let c = parse("Source normalization\nV1 n 0 DC 2 AC 4 90 SIN(1 6 1k)\nR1 n 0 1k\n.end")
        .unwrap()
        .lower()
        .unwrap();
    assert_eq!(c.dc_rhs().unwrap()[1], 2.);
    let ac = c.ac_rhs().unwrap();
    assert!((ac[1] - Complex64::new(0., 4.)).norm() < 1e-12);
    let mut time = vec![0.; c.network.dimension()];
    c.value(0.00025, &mut time).unwrap();
    assert!((time[1] - 7.).abs() < 1e-12);
    let lattice = hb::Lattice::new(vec![1000.], vec![1], 2).unwrap();
    let hb = c.hb_rhs(&lattice).unwrap();
    let dc: Complex64 = hb.get(&lattice, 1, &[0]).unwrap().into();
    let positive: Complex64 = hb.get(&lattice, 1, &[1]).unwrap().into();
    assert_eq!(dc, Complex64::new(1., 0.));
    assert_eq!(positive, Complex64::new(0., -3.));
    assert!(
        c.hb_rhs(&hb::Lattice::new(vec![1100.], vec![1], 2).unwrap())
            .is_err()
    );
}
#[test]
fn suffixes_use_spice_semantics_and_refuse_underflow() {
    for (value, expected) in [
        ("1m", 1e-3),
        ("1M", 1e-3),
        ("1meg", 1e6),
        ("2.2kOhm", 2200.),
        ("4.7uF", 4.7e-6),
        ("1MHz", 1e-3),
        ("1mil", 25.4e-6),
        ("-3e-2", -0.03),
        ("1V", 1.),
        ("2Ohm", 2.),
        ("3H", 3.),
        ("4Hz", 4.),
    ] {
        assert!((parse_number(value).unwrap() - expected).abs() <= expected.abs() * 1e-15);
    }
    for value in [
        "nan", "inf", "1e999", "1e-999", "1e-320f", "{gain}", "3unknown", "1e+", "--1",
    ] {
        assert!(parse_number(value).is_err(), "{value}");
    }
    assert_eq!(parse_number("0e-999").unwrap(), 0.);
}
#[test]
fn comments_continuations_alias_order_and_roundtrip_preserve_meaning() {
    let source = "Retained ordering\n* entire comment\nRfirst OUT In 1k ; tail\nCsecond out 0\n+ 1n $ continuation comment\nVlast IN 0 DC 1 AC 2\n+ 45 SIN(0 3 10k)\n.end\n";
    let a = parse(source).unwrap();
    assert_eq!(a.nodes()[0].name, "OUT");
    assert_eq!(a.nodes()[0].aliases, vec!["OUT", "out"]);
    assert_eq!(a.nodes()[1].name, "In");
    let serialized = a.serialize();
    let b = parse(&serialized).unwrap();
    let left = a.lower().unwrap();
    let right = b.lower().unwrap();
    assert_eq!(left.network.dimension(), right.network.dimension());
    assert_eq!(left.dc_rhs().unwrap(), right.dc_rhs().unwrap());
    assert_eq!(left.ac_rhs().unwrap(), right.ac_rhs().unwrap());
    let mut l = vec![0.; left.network.dimension()];
    let mut r = l.clone();
    left.value(0.00001, &mut l).unwrap();
    right.value(0.00001, &mut r).unwrap();
    assert_eq!(l, r);
    let explicit = parse_without_title("R1 n 0 1k\nI1 0 n 1m\n.end").unwrap();
    assert_eq!(explicit.devices().len(), 2);
}
#[test]
fn unsupported_models_commands_devices_and_ambiguous_syntax_refuse() {
    for record in [
        "Q1 c b 0 npn13G2",
        "D1 n 0 diode",
        "B1 n 0 V={time}",
        ".model diode D",
        ".include must-not-be-read.lib",
        ".lib secret.lib hbt_typ",
        ".control",
        ".tran 1n 1u",
        "R1 n 0 model=abc",
        "R1 n 0 1k TEMP=27",
        "V1 n 0 PULSE(0 1 0 1n 1n 1u 2u)",
        "V1 n 0 SIN(0 1 1k 1n)",
        "V1 n 0 AC",
        "V1 n 0 DC 1 DC 2",
    ] {
        let input = format!("Explicit subset\n{record}\n.end\n");
        let error = parse(&input).unwrap_err();
        assert_eq!(error.line, 2, "{record}");
        assert!(!error.record.is_empty());
    }
    assert!(parse("Missing end\nR1 n 0 1k").is_err());
    assert!(parse("Dup\nR1 n 0 1k\nr1 n 0 2k\n.end").is_err());
    assert!(parse("After end\nR1 n 0 1k\n.end\nR2 n 0 1k").is_err());
    assert!(parse_without_title("+ 1k\n.end").is_err());
    assert!(parse("Zero impedance\nR1 n 0 0\n.end").is_err());
}
