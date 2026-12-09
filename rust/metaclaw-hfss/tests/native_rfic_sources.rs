//! Original source-hook differential projections. These are not full SimIR
//! validation, geometry construction, native source observation or solves.
use metaclaw_hfss::native::rfic_sources::Request;
use serde_json::{Value, json};
fn fixtures() -> Value {
    serde_json::from_str(include_str!("fixtures/rfic_sources_original.json")).unwrap()
}
#[test]
fn original_rfic_and_array_hooks_preserve_native_modes_types_and_canonical_order() {
    for row in fixtures()["cases"].as_array().unwrap() {
        let request: Request = serde_json::from_value(row["request"].clone()).unwrap();
        let plan = request.plan().unwrap();
        let registry: Vec<String> = serde_json::from_value(row["registry"].clone()).unwrap();
        assert_eq!(
            plan.bind_registry(&registry).unwrap(),
            row["expected_binding"]
        );
        assert!(
            !plan.native_execution_verified
                && !plan.scientific_qualification
                && !plan.full_geometry_admitted
        );
        let mut changed = registry.clone();
        changed[1] = "wrong_type".into();
        assert!(plan.bind_registry(&changed).is_err());
        let mut changed = registry.clone();
        changed[0] = changed[2].clone();
        assert!(plan.bind_registry(&changed).is_err());
        assert!(plan.bind_registry(&registry[..registry.len() - 1]).is_err());
        if row["label"] == "current_composite" {
            assert_eq!(plan.required_solution_type, "HFSS Modal Composite");
            assert_eq!(plan.native_solved_rhs_count, Some(1));
            assert_eq!(
                plan.normalization["post_solve_source_edits_permitted"],
                false
            );
        } else {
            assert_eq!(plan.required_solution_type, "HFSS Modal Network");
        }
    }
}
#[test]
fn modal_power_wave_conversion_matches_original_and_never_converts_current_to_watts() {
    let data = fixtures();
    let row = &data["cases"][0];
    let request: Request = serde_json::from_value(row["request"].clone()).unwrap();
    let plan = request.plan().unwrap();
    for setting in plan.source_settings.as_array().unwrap() {
        let original = &row["original_modal_settings"]["assignment"]
            [setting["native_source"].as_str().unwrap()];
        let power: f64 = original[0]
            .as_str()
            .unwrap()
            .trim_end_matches('W')
            .parse()
            .unwrap();
        let phase: f64 = original[1]
            .as_str()
            .unwrap()
            .trim_end_matches("deg")
            .parse()
            .unwrap();
        assert!((setting["power_w"].as_f64().unwrap() - power).abs() < 1e-14);
        assert!((setting["phase_deg"].as_f64().unwrap() - phase).abs() < 1e-12);
    }
    let mut zero = request.clone();
    zero.incident_waves = Some(vec![[0., 0.]; 2]);
    let z = zero.plan().unwrap();
    assert_eq!(z.source_settings[0]["phase_deg"], 0.);
    let mut huge = request;
    huge.incident_waves = Some(vec![[1e300, 1e300]; 2]);
    assert!(huge.plan().is_err());
    for row in &data["cases"].as_array().unwrap()[2..] {
        let mut request: Request = serde_json::from_value(row["request"].clone()).unwrap();
        request.incident_waves = Some(vec![[1., 0.]; 2]);
        assert!(request.plan().is_err());
    }
}
#[test]
fn unknown_profiles_changed_composite_calibration_sign_and_native_mapping_refuse() {
    let data = fixtures();
    for (index, pointer, replacement) in [
        (0, "/metadata/rfic60/physics_profile", json!("unknown")),
        (
            0,
            "/metadata/rfic60/port_manifest/0/native_excitation",
            json!("P2"),
        ),
        (
            0,
            "/studies/0/solver_hints/hfss_solution_type",
            json!("terminal"),
        ),
        (3, "/excitations/1/waveform/native_phase_deg", json!(0.)),
        (3, "/excitations/1/waveform/schema", json!("volume_current")),
        (
            4,
            "/metadata/rfic60/modal_calibration/source_columns/0/canonical_incident_rms_sqrtW/0",
            json!(1.),
        ),
        (4, "/excitations/0/waveform/modes", json!(1)),
    ] {
        let mut request: Request =
            serde_json::from_value(data["cases"][index]["request"].clone()).unwrap();
        if let Some(value) = request.simir.pointer_mut(pointer) {
            *value = replacement;
        } else {
            request.simir["metadata"]["rfic60"]["physics_profile"] = replacement;
        }
        assert!(request.plan().is_err(), "{pointer}");
    }
}
