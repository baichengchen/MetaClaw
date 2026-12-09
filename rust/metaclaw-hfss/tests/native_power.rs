use metaclaw_hfss::native::{power as p, saved_outputs};
use serde_json::{Value, json};
use std::path::Path;

#[test]
fn seven_original_scalar_calculator_paths_match() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/power_original.json")).unwrap();
    assert_eq!(fixture["synthetic"], true);
    for row in fixture["cases"].as_array().unwrap() {
        let request: p::Integral = serde_json::from_value(row["request"].clone()).unwrap();
        let actual = request.record(0.125, Path::new("fixture.fld")).unwrap();
        assert_eq!(serde_json::to_value(actual).unwrap(), row["expected"]);
    }
}
#[test]
fn decimal_scalar_preserves_signed_flux_and_refuses_malformed_numbers() {
    for (token, expected) in [
        ("1", 1_f64),
        ("-1.25e-4", -0.000125),
        ("+.125", 0.125),
        ("2.", 2.),
        ("-0", -0.),
    ] {
        assert_eq!(
            p::parse_scalar(&format!("\u{feff}Native header\n{token}\n\n"))
                .unwrap()
                .to_bits(),
            expected.to_bits()
        );
    }
    for token in [
        "NaN", "inf", "1e309", "1_000", "0x1", "1 2", "1W", ".", "+", "1e", "1e+", "1\0",
    ] {
        assert!(p::parse_scalar(token).is_err(), "{token}");
    }
}
#[test]
fn exact_anchor_roster_never_uses_another_frequency() {
    let roster = [57e9, 58e9, 59e9, 60e9, 61e9, 62e9, 63e9];
    assert_eq!(
        p::selected_frequencies(&roster, Some(&[57e9, 60e9, 63e9])).unwrap(),
        [(0, 57e9), (3, 60e9), (6, 63e9)]
    );
    assert_eq!(p::selected_frequencies(&roster, None).unwrap().len(), 7);
    for bad in [
        vec![],
        vec![60e9, 60e9],
        vec![63e9, 57e9],
        vec![60e9 + 0.01],
        vec![f64::NAN],
    ] {
        assert!(p::selected_frequencies(&roster, Some(&bad)).is_err());
    }
    assert!(p::selected_frequencies(&[60e9, 60e9], None).is_err());
}
#[test]
fn exact_loss_owner_frequency_representation_and_signed_roundoff() {
    let owners = vec!["metal_0".to_owned(), "metal_1".to_owned()];
    let make = |object: &str, value| {
        p::Integral {
            kind: p::Kind::CopperSurface,
            object: object.into(),
            solution: "study_design : DesignSweep".into(),
            frequency_hz: 60e9,
        }
        .record(value, Path::new("raw.fld"))
        .unwrap()
    };
    let good = vec![make("metal_0", 0.1), make("metal_1", 0.2)];
    let sum = |r: &[p::Record]| {
        p::sum_losses(
            p::Kind::CopperSurface,
            &owners,
            60e9,
            "study_design : DesignSweep",
            r,
        )
    };
    assert_eq!(sum(&good).unwrap(), 0.1 + 0.2);
    let mut bad = good.clone();
    bad[1] = bad[0].clone();
    assert!(sum(&bad).is_err());
    let mut bad = good.clone();
    bad[1].frequency_hz = 59e9;
    assert!(sum(&bad).is_err());
    let mut bad = good.clone();
    bad[1].surface = false;
    assert!(sum(&bad).is_err());
    let mut bad = good.clone();
    bad[1].operations[0][1][0] = json!("other");
    assert!(sum(&bad).is_err());
    assert!(sum(&good[..1]).is_err());
    assert!(sum(&[make("metal_0", -0.1), make("metal_1", 0.)]).is_err());
    assert_eq!(
        sum(&[make("metal_0", -1e-13), make("metal_1", 0.)]).unwrap(),
        -1e-13
    );
}
#[test]
fn complex_flux_uses_conjugation_peak_factor_and_outward_sign() {
    let eu = [[1., 2.], [3., 4.]];
    let ev = [[2., -1.], [1., 0.]];
    let hu = [[3., 2.], [-1., 1.]];
    let hv = [[2., 3.], [4., -2.]];
    // Re(Eu*conj(Hv)-Ev*conj(Hu)) = (8-4)+(4-(-1)) = 9.
    assert_eq!(p::signed_flux(1, 2., &eu, &ev, &hu, &hv).unwrap(), 9.);
    assert_eq!(p::signed_flux(0, 2., &eu, &ev, &hu, &hv).unwrap(), -9.);
    assert!(p::signed_flux(2, 2., &eu, &ev, &hu, &hv).is_err());
    assert!(p::signed_flux(1, 2., &eu, &ev, &hu, &hv[..1]).is_err());
    assert!(
        p::signed_flux(
            1,
            2.,
            &[[f64::INFINITY, 0.]],
            &[[0.; 2]],
            &[[0.; 2]],
            &[[1.; 2]]
        )
        .is_err()
    );
}
#[test]
fn closure_reports_disagreement_without_repairing_radiation() {
    let good = p::channels(60e9, 2., [0.3, 0.4], 1.1, 0.1, 0.3).unwrap();
    assert_eq!(good.accepted_power_w, 1.5);
    assert!(good.closure_acceptance);
    let bad = p::channels(60e9, 2., [0.3, 0.4], 0.9, 0.1, 0.3).unwrap();
    assert!(!bad.closure_acceptance);
    assert_eq!(bad.radiated_power_w, 0.9);
    assert!((bad.closure_over_incident - 0.1).abs() < 1e-15);
    assert!(p::channels(60e9, 2., [1.1, 0.], 0., 0., 0.).is_err());
    assert!(p::channels(60e9, 0., [0., 0.], 0., 0., 0.).is_err());
}

/// Explicit opt-in reads retained evidence only; never opens AEDT or modifies
/// retained files. The path is supplied by the experiment coordinator.
#[test]
#[ignore = "requires explicitly supplied retained native extraction"]
fn retained_native_power_replay() {
    let root = std::path::PathBuf::from(std::env::var("METACLAW_POWER_REPLAY_ROOT").unwrap());
    let value = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
    };
    let intent = value("intent.json");
    let request: saved_outputs::Request =
        serde_json::from_value(intent["preparation"]["saved_outputs"].clone()).unwrap();
    request.validate().unwrap();
    let result = value("exports/SAVED_OUTPUTS.json");
    saved_outputs::validate_source(&result["source"]).unwrap();
    let mut losses = [].to_vec();
    for (kind, objects, key) in [
        (
            p::Kind::CopperSurface,
            &request.copper_objects,
            "copper_loss_w",
        ),
        (
            p::Kind::DielectricVolume,
            &request.dielectric_objects,
            "dielectric_loss_w",
        ),
    ] {
        let mut rows = vec![];
        for object in objects {
            let spec = p::Integral {
                kind,
                object: object.clone(),
                solution: request.solution.clone(),
                frequency_hz: request.frequency_hz,
            };
            let path = root.join(format!("exports/{}-{object}.fld", spec.quantity()));
            rows.push(spec.record(p::read_scalar(&path).unwrap(), &path).unwrap());
        }
        let total = p::sum_losses(
            kind,
            objects,
            request.frequency_hz,
            &request.solution,
            &rows,
        )
        .unwrap();
        assert_eq!(total.to_bits(), result[key].as_f64().unwrap().to_bits());
        let batch = p::LossBatch {
            kind,
            owners: objects.clone(),
            filenames: rows
                .iter()
                .map(|r| r.raw_path.file_name().unwrap().to_str().unwrap().to_owned())
                .collect(),
            solution: request.solution.clone(),
            frequency_hz: request.frequency_hz,
            require_each_nonnegative: true,
        };
        assert_eq!(
            batch.total(&root.join("exports"), &rows).unwrap().to_bits(),
            total.to_bits()
        );
        losses.push(total);
    }
    let mut quadratures = vec![];
    let mut scalar_files = 0usize;
    for (q, &n) in request.flux_samples_per_axis.iter().enumerate() {
        let mut total = 0.;
        for axis in 0..3 {
            for side in 0..2 {
                let (points, weight) =
                    saved_outputs::face_points(request.flux_bounds_m, axis, side, n);
                let component = |quantity: &str, a: usize| {
                    let parts: Vec<_> = ["Real", "Imag"]
                        .into_iter()
                        .map(|part| {
                            let path = root.join(format!(
                                "exports/flux-{n}-{axis}-{side}-{quantity}{a}-{part}.fld"
                            ));
                            saved_outputs::parse_scalar(
                                &std::fs::read_to_string(path).unwrap(),
                                &points,
                            )
                            .unwrap()
                        })
                        .collect();
                    parts[0]
                        .iter()
                        .zip(&parts[1])
                        .map(|(r, i)| [*r, *i])
                        .collect::<Vec<_>>()
                };
                let u = (axis + 1) % 3;
                let v = (axis + 2) % 3;
                let flux = p::signed_flux(
                    side,
                    weight,
                    &component("E", u),
                    &component("E", v),
                    &component("H", u),
                    &component("H", v),
                )
                .unwrap();
                assert_eq!(
                    flux.to_bits(),
                    result["quadratures"][q]["faces"][axis * 2 + side]["signed_power_w"]
                        .as_f64()
                        .unwrap()
                        .to_bits()
                );
                total += flux;
                scalar_files += 8;
            }
        }
        assert_eq!(
            total.to_bits(),
            result["quadratures"][q]["outward_power_w"]
                .as_f64()
                .unwrap()
                .to_bits()
        );
        quadratures.push(total);
    }
    let s: [f64; 2] = serde_json::from_value(result["s11"].clone()).unwrap();
    let channels = p::channels(
        request.frequency_hz,
        1.,
        s,
        *quadratures.last().unwrap(),
        losses[0],
        losses[1],
    )
    .unwrap();
    assert_eq!(
        channels.closure_over_incident.to_bits(),
        result["closure_over_incident"].as_f64().unwrap().to_bits()
    );
    println!(
        "POWER_REPLAY={}",
        json!({"passed":true,"source":root,"raw_loss_files":request.copper_objects.len()+request.dielectric_objects.len(),"raw_flux_files":scalar_files,"quadratures":quadratures,"channels":channels,"native_launches":0,"fresh_solve":false,"independent_reference_qualification":false})
    );
}
