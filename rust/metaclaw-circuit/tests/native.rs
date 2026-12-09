use metaclaw_circuit::native::*;

fn spec() -> XyceHbSpec {
    XyceHbSpec {
        tones: vec![Tone {
            frequency_hz: 60e9,
            order: 1,
        }],
        startup_periods: 4,
        reltol: 1e-9,
        abstol: 1e-12,
        rhstol: 1e-10,
        reconstruction_points: None,
        aft_oversample: 1,
    }
}
#[test]
fn exact_single_tone_coefficients_and_corruption_refusal() {
    let input = "Index FREQ Re(V(out)) Im(V(out))\n0 -60000000000 0 -0.5\n1 0 1 0\n2 60000000000 0 0.5\nEnd of Xyce(TM) Simulation\n";
    let result = parse_hb_frequency_table(&spec(), input).unwrap();
    assert_eq!(result.coefficients["v(out)"][2].im, 0.5);
    for bad in [
        input.replace("0.5", "nan"),
        input.replace("0.5", "1e-999"),
        input.replace("2 600", "3 600"),
        input.replace("0 -0.5", "0 -0.4"),
        input.replace("End of Xyce(TM) Simulation", ""),
    ] {
        assert!(parse_hb_frequency_table(&spec(), &bad).is_err());
    }
}
#[test]
fn two_tone_lattice_retains_mixing_and_refuses_alias() {
    let mut s = spec();
    s.tones.push(Tone {
        frequency_hz: 61e9,
        order: 1,
    });
    let grid = s.grid().unwrap();
    assert_eq!(grid.len(), 9);
    assert!(
        grid.iter()
            .any(|b| b.indices == [-1, 1] && b.frequency_hz == 1e9)
    );
    let mut text = String::from("Index FREQ Re(V(out)) Im(V(out))\n");
    for (i, b) in grid.iter().enumerate() {
        text += &format!("{i} {} 1 0\n", b.frequency_hz);
    }
    text += "End of Xyce(TM) Simulation\n";
    assert_eq!(parse_hb_frequency_table(&s, &text).unwrap().bins.len(), 9);
    s.tones[1].frequency_hz = 60e9;
    assert!(s.grid().is_err());
}
#[test]
fn output_density_cannot_impersonate_aft_and_probe_injection_refuses() {
    let mut s = spec();
    s.reconstruction_points = Some(101);
    let text = s.directives(&["V(out)".into()]).unwrap();
    assert!(text.contains("NUMTPTS=101"));
    assert!(text.contains("SELECTHARMS=BOX"));
    s.aft_oversample = 2;
    assert!(s.directives(&["V(out)".into()]).is_err());
    s.aft_oversample = 1;
    assert!(s.directives(&["V(out)\n.END".into()]).is_err());
}
#[test]
fn known_warning_policy_does_not_hide_other_diagnostics() {
    let prefix = "XyceNF Release 7.10.0\n";
    let mut log = prefix.to_string();
    for name in ["VBE_MAX", "VBC_MAX", "VCE_MAX"] {
        log += &format!(
            "Netlist warning in file model.lib at or near line 1\nNo model parameter {name} found for model NPN13G2_NX_VBIC of type NPN,\nparameter ignored.\n"
        );
    }
    log += "End of Xyce(TM) Simulation\n";
    assert!(validate_xyce_log(&log, false).is_err());
    assert!(validate_xyce_log(&log, true).unwrap().soa_monitoring_lost);
    assert!(
        validate_xyce_log(
            &log.replace("file model.lib", "file Another warning model.lib"),
            true
        )
        .is_err()
    );
    log += "Another warning: invalid device\n";
    assert!(validate_xyce_log(&log, true).is_err());
}
#[test]
fn model_bytes_are_bound_without_assuming_device_admission() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/nonlinear-rf-20261104/native/model-binding-test");
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("card.lib");
    std::fs::write(&path, b"original").unwrap();
    let b = ModelBinding {
        device: "example".into(),
        corner: "nominal".into(),
        admission_reference: "source-only test".into(),
        admission_file: BoundModelFile {
            path: path.clone(),
            expected_bytes: b"original".to_vec(),
        },
        files: vec![BoundModelFile {
            path: path.clone(),
            expected_bytes: b"original".to_vec(),
        }],
    };
    b.verify().unwrap();
    std::fs::write(&path, b"modified").unwrap();
    assert!(b.verify().is_err());
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

/// Explicit retained native readback: no engine is launched by this test.
#[test]
#[ignore = "requires explicit METACLAW_NATIVE_HB_EVIDENCE retained native run root"]
fn retained_native_single_and_multitone_match_rc_equations() {
    let root = std::path::PathBuf::from(std::env::var("METACLAW_NATIVE_HB_EVIDENCE").unwrap());
    let mut single = spec();
    single.tones = vec![Tone {
        frequency_hz: 1000.,
        order: 3,
    }];
    let mut multi = single.clone();
    multi.tones = vec![
        Tone {
            frequency_hz: 1000.,
            order: 2,
        },
        Tone {
            frequency_hz: 1300.,
            order: 2,
        },
    ];
    for (name, request) in [
        ("002-format-single", single),
        ("003-format-multitone", multi),
    ] {
        let table = std::fs::read_to_string(root.join(name).join("circuit.cir.HB.FD.prn")).unwrap();
        let spectrum = parse_hb_frequency_table(&request, &table).unwrap();
        let values = &spectrum.coefficients["v(out)"];
        for (bin, value) in spectrum.bins.iter().zip(values) {
            let frequency = bin.frequency_hz;
            let amplitude = if (frequency.abs() - 1000.).abs() < 1e-8 {
                1.
            } else if (frequency.abs() - 1300.).abs() < 1e-8 {
                0.5
            } else {
                0.
            };
            let source = num_complex::Complex64::new(0., -0.5 * amplitude * frequency.signum());
            let expected = source
                / num_complex::Complex64::new(1., std::f64::consts::TAU * frequency * 1000. * 1e-7);
            assert!(
                (value.complex() - expected).norm() < 1e-11,
                "{name} {frequency}"
            );
        }
    }
}

#[test]
#[ignore = "requires explicit METACLAW_NATIVE_HB_EVIDENCE retained target-device run root"]
fn retained_actual_device_harmonics_and_warning_policy_read_back() {
    let root = std::path::PathBuf::from(std::env::var("METACLAW_NATIVE_HB_EVIDENCE").unwrap());
    let target = root.join("035-xyce-hb-a0.0001-k9");
    let mut request = spec();
    request.tones[0].order = 9;
    let table = std::fs::read_to_string(target.join("circuit.cir.HB.FD.prn")).unwrap();
    let spectrum = parse_hb_frequency_table(&request, &table).unwrap();
    assert_eq!(spectrum.bins.len(), 19);
    assert_eq!(spectrum.coefficients.len(), 5);
    let log = std::fs::read_to_string(target.join("native.log")).unwrap();
    assert!(validate_xyce_log(&log, true).unwrap().soa_monitoring_lost);
    assert!(validate_xyce_log(&log, false).is_err());
}
