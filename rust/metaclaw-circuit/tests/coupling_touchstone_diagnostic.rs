use metaclaw_circuit::{
    Error,
    coupling::{Binding, extraction::*},
    hb::Fourier,
};
use num_complex::Complex64 as C;

fn binding() -> Binding {
    Binding {
        geometry_id: "explicit-two-port".into(),
        extraction_id: "retained-file-only".into(),
        circuit_id: "unqualified-diagnostic".into(),
        port_names: vec!["left".into(), "right".into()],
        reference_planes: vec!["left-face".into(), "right-face".into()],
        reference_ohms: vec![50., 50.],
        wave_convention: "power-rms:+jwt".into(),
    }
}
fn provenance() -> Provenance {
    Provenance {
        source_kind: SourceKind::NativeOutput,
        native_run_id: Some("retained-not-rerun".into()),
        geometry_artifact: "retained-project.aedt".into(),
        network_artifact: "retained-network.s2p".into(),
        material_ids: vec!["declared-material".into()],
        limitations: vec!["No scientific/native admission follows from diagnosis".into()],
    }
}
fn text(s: [C; 4]) -> String {
    let mut text = "# Hz S RI R 50\n".to_string();
    for f in [1., 2., 3.] {
        text.push_str(&format!("{f}"));
        // Native Touchstone v1 column order is S11,S21,S12,S22.
        for z in [s[0], s[2], s[1], s[3]] {
            text.push_str(&format!(" {:.17e} {:.17e}", z.re, z.im));
        }
        text.push('\n');
    }
    text
}
fn diagonal(a: f64, d: f64) -> [C; 4] {
    [C::new(a, 0.), C::default(), C::default(), C::new(d, 0.)]
}
fn raw(text: &str) -> RawUnqualifiedTouchstoneDiagnostic {
    diagnose_touchstone_2port(text, binding(), provenance()).unwrap()
}
fn available(sample: &RawTouchstoneSample) -> (&[Fourier; 4], &[Fourier; 4], &[f64; 2]) {
    let RawAdmittanceDiagnostic::AvailableUnqualified {
        admittance_s,
        hermitian_admittance_s,
        hermitian_eigenvalues_s,
        ..
    } = &sample.raw_admittance
    else {
        panic!("expected available raw unqualified arithmetic");
    };
    (
        admittance_s,
        hermitian_admittance_s,
        hermitian_eigenvalues_s,
    )
}

#[test]
fn active_data_remains_rejected_in_production_and_signed_in_raw_diagnosis() {
    for gain in [1. + 1e-8, 1.2] {
        let input = text(diagonal(gain, 0.));
        assert!(matches!(
            parse_touchstone_2port(&input, binding(), provenance()),
            Err(Error::InvalidInput(message)) if message == "active sampled S-parameter block"
        ));
        let report = raw(&input);
        assert_eq!(report.status, RawDiagnosticStatus::RawUnqualified);
        for sample in &report.samples {
            assert_eq!(sample.scattering[0].re, gain);
            assert_eq!(sample.maximum_singular_value, gain);
            assert!((sample.absorptivity_eigenvalues[0] - (1. - gain * gain)).abs() < 1e-15);
            assert!(sample.absorptivity_eigenvalues[0] < 0.);
            let (y, h, eigen) = available(sample);
            let expected = (1. - gain) / (1. + gain) / 50.;
            assert!((y[0].re - expected).abs() < 1e-16);
            assert_eq!(y[0], h[0]);
            assert!(eigen[0] < 0.);
        }
        let json = serde_json::to_value(report).unwrap();
        assert_eq!(json["status"], "raw_unqualified");
        assert!(json.get("accepted").is_none());
        assert!(json.get("model").is_none());
    }
    // Preserve the production's existing1e-9 singular-value tolerance exactly.
    let within_old_tolerance = text(diagonal(1. + 5e-10, 0.));
    let accepted = parse_touchstone_2port(&within_old_tolerance, binding(), provenance()).unwrap();
    let report = raw(&within_old_tolerance);
    assert!(accepted.samples[0].admittance_s[0].re < 0.);
    assert_eq!(
        available(&report.samples[0]).0.as_slice(),
        accepted.samples[0].admittance_s
    );
}

#[test]
fn full_complex_diagnostic_retains_negative_loss_hidden_by_positive_diagonals() {
    // Hermitian S has eigenvalues1.25 and.25. A diagonal-only test misses the
    // active coherent eigenchannel; the imaginary cross term fixes its phase.
    let s = [
        C::new(0.75, 0.),
        C::new(0., 0.5),
        C::new(0., -0.5),
        C::new(0.75, 0.),
    ];
    let input = text(s);
    assert!(parse_touchstone_2port(&input, binding(), provenance()).is_err());
    let report = raw(&input);
    let sample = &report.samples[0];
    assert!((sample.maximum_singular_value - 1.25).abs() < 1e-14);
    for (a, b) in sample
        .absorptivity_eigenvalues
        .iter()
        .zip([-0.5625, 0.9375])
    {
        assert!((a - b).abs() < 1e-14);
    }
    let (y, h, eigen) = available(sample);
    assert!(h[0].re > 0. && h[3].re > 0.);
    assert!(h[1].im < 0. && h[2].im > 0.);
    for (a, b) in y.iter().zip(h) {
        assert!((C::from(*a) - C::from(*b)).norm() < 1e-17);
    }
    for (a, b) in eigen.iter().zip([-0.25 / 2.25 / 50., 0.75 / 1.25 / 50.]) {
        assert!((a - b).abs() < 1e-16);
    }
}

#[test]
fn singular_raw_conversion_is_retained_without_relaxing_production_condition_gate() {
    for s in [
        diagonal(-1., -1.),
        diagonal(-1., 0.),
        diagonal(-1. + 1e-14, 0.),
    ] {
        let input = text(s);
        assert!(matches!(
            parse_touchstone_2port(&input, binding(), provenance()),
            Err(Error::Singular)
        ));
        let report = raw(&input);
        assert_eq!(report.samples[0].scattering, s.map(Fourier::from));
        assert!(matches!(
            report.samples[0].raw_admittance,
            RawAdmittanceDiagnostic::RefusedSingular { .. }
        ));
        serde_json::to_value(report).unwrap(); // Undefined conditions serialize asNone.
    }
    let input = text(diagonal(-1. + 1e-10, 0.));
    let admitted = parse_touchstone_2port(&input, binding(), provenance()).unwrap();
    let report = raw(&input);
    assert_eq!(
        available(&report.samples[0]).0.as_slice(),
        admitted.samples[0].admittance_s
    );
}

#[test]
fn valid_port_order_units_formats_and_production_outputs_stay_identical() {
    let s = [
        C::new(0.1, 0.02),
        C::new(0.2, -0.03),
        C::new(0.3, 0.04),
        C::new(-0.05, 0.01),
    ];
    for (unit, scale) in [("Hz", 1.), ("kHz", 1e3), ("MHz", 1e6), ("GHz", 1e9)] {
        let input = text(s).replacen("# Hz", &format!("# {unit}"), 1);
        let admitted = parse_touchstone_2port(&input, binding(), provenance()).unwrap();
        let report = raw(&input);
        let denominator = (C::new(1., 0.) + s[0]) * (C::new(1., 0.) + s[3]) - s[1] * s[2];
        let expected = [
            ((C::new(1., 0.) - s[0]) * (C::new(1., 0.) + s[3]) + s[1] * s[2]) / denominator / 50.,
            -2. * s[1] / denominator / 50.,
            -2. * s[2] / denominator / 50.,
            ((C::new(1., 0.) - s[3]) * (C::new(1., 0.) + s[0]) + s[1] * s[2]) / denominator / 50.,
        ];
        for (i, sample) in report.samples.iter().enumerate() {
            assert_eq!(sample.frequency_hz, (i + 1) as f64 * scale);
            assert_eq!(sample.scattering, s.map(Fourier::from));
            let y = available(sample).0;
            assert_eq!(y.as_slice(), admitted.samples[i].admittance_s);
            for (a, b) in y.iter().zip(expected) {
                assert!((C::from(*a) - b).norm() < 1e-16);
            }
        }
    }
    for format in ["MA", "DB"] {
        let mut input = format!("# GHz S {format} R 50\n");
        for f in [1, 2, 3] {
            input.push_str(&format!("{f}"));
            for z in [s[0], s[2], s[1], s[3]] {
                let magnitude = if format == "MA" {
                    z.norm()
                } else {
                    20. * z.norm().log10()
                };
                input.push_str(&format!(" {magnitude:.17e} {:.17e}", z.arg().to_degrees()));
            }
            input.push('\n');
        }
        let report = raw(&input);
        let admitted = parse_touchstone_2port(&input, binding(), provenance()).unwrap();
        for (actual, expected) in report.samples[0].scattering.iter().zip(s) {
            assert!((C::from(*actual) - expected).norm() < 1e-15);
        }
        assert_eq!(
            available(&report.samples[0]).0.as_slice(),
            admitted.samples[0].admittance_s
        );
    }
}

#[test]
fn shared_strict_reader_refuses_nonfinite_malformed_units_rosters_and_bindings() {
    let input = text(diagonal(0.1, 0.2));
    let malformed = [
        input.replace("# Hz", "# THz"),
        input.replace(" S RI ", " Y RI "),
        input.replace("R 50", "R 75"),
        input.replace("# Hz S RI R 50", "[Version] 2.0"),
        format!("# Hz S RI R 50\n{input}"),
        input.replace("1.00000000000000006e-1", "NaN"),
        input.replace("1.00000000000000006e-1", "1e999"),
        input.replace("1.00000000000000006e-1", "1e-999"),
        "# Hz S RI R 50\n1 .1 0 0 0 0 0 .2 0\n1 .1 0 0 0 0 0 .2 0\n3 .1 0 0 0 0 0 .2 0\n".into(),
        "# Hz S RI R 50\n2 .1 0 0 0 0 0 .2 0\n1 .1 0 0 0 0 0 .2 0\n3 .1 0 0 0 0 0 .2 0\n".into(),
        "# Hz S RI R 50\n-1 .1 0 0 0 0 0 .2 0\n2 .1 0 0 0 0 0 .2 0\n3 .1 0 0 0 0 0 .2 0\n".into(),
        "# GHz S RI R 50\n1e308 .1 0 0 0 0 0 .2 0\n2e308 .1 0 0 0 0 0 .2 0\n3e308 .1 0 0 0 0 0 .2 0\n".into(),
        "# Hz S RI R 50\n1 .1 0 0 0 0 0 .2 0\n2 .1 0 0 0 0 0 .2 0\n".into(),
        format!("{input}4 0 0"),
        input.replace(" S RI ", " S MA ").replace("1.00000000000000006e-1", "-0.1"),
        input.replace(" S RI ", " S DB ").replace("1.00000000000000006e-1", "-9999"),
    ];
    for input in malformed {
        assert!(
            parse_touchstone_2port(&input, binding(), provenance()).is_err(),
            "production: {input}"
        );
        assert!(
            diagnose_touchstone_2port(&input, binding(), provenance()).is_err(),
            "raw: {input}"
        );
    }
    for mutate in [
        |b: &mut Binding| b.port_names[1] = b.port_names[0].clone(),
        |b: &mut Binding| b.reference_ohms[1] = 75.,
        |b: &mut Binding| b.wave_convention = "guessed-peak".into(),
        |b: &mut Binding| {
            b.port_names.pop();
        },
    ] {
        let mut b = binding();
        mutate(&mut b);
        assert!(parse_touchstone_2port(&input, b.clone(), provenance()).is_err());
        assert!(diagnose_touchstone_2port(&input, b, provenance()).is_err());
    }
    let mut p = provenance();
    p.native_run_id = None;
    assert!(parse_touchstone_2port(&input, binding(), p.clone()).is_err());
    assert!(diagnose_touchstone_2port(&input, binding(), p).is_err());
    // Finite source tokens do not admit overflow in diagnostic S^H*S arithmetic.
    assert!(
        diagnose_touchstone_2port(&text(diagonal(1e308, 0.)), binding(), provenance()).is_err()
    );
}
