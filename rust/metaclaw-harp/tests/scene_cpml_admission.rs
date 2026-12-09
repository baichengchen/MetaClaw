//! The new scene wall capability must not widen legacy solver consumers.
use metaclaw_harp::cpml_admission::{
    CpmlCase, admit_exterior, admitted_cpml_settings, admitted_scene_cpml_settings,
    effective_cpml_settings, face_cpml_layers,
};
use serde_json::{Value, json};

fn fixtures() -> Value {
    serde_json::from_str(include_str!("fixtures/cpml_admission/cases.json")).unwrap()
}

fn fixture(name: &str) -> Value {
    fixtures()["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"] == name)
        .unwrap()["case"]
        .clone()
}

fn axes(case: &Value) -> [Vec<f64>; 3] {
    ["x", "y", "z"].map(|name| {
        case["scene"]["mesh"]["axes_m"][name]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect()
    })
}

#[test]
fn legacy_entrypoints_keep_the_original_pmc_refusal() {
    let mut value = fixture("f2_faces_pec_pml_harp_cpml");
    value["scene"]["boundary"]["faces"]["x_low"] = json!("pmc");
    let case = CpmlCase::from_case(&value).unwrap();
    let axes = axes(&value);
    let expected = "HARP antenna faces support pml and pec; mur, pmc and periodic need different native Yee boundary states";
    assert_eq!(face_cpml_layers(&case).unwrap_err(), expected);
    assert_eq!(effective_cpml_settings(&case, &axes).unwrap_err(), expected);
    assert_eq!(admitted_cpml_settings(&case, &axes).unwrap_err(), expected);
    let report = admit_exterior(
        case.scene,
        &json!({
            "grading_order":3.,"kappa":1.,"alpha_rate":0.,"reflection":1e-6
        }),
    );
    assert!(!report.admitted);
    assert_eq!(report.reasons, ["unsupported_boundary"]);
}

#[test]
fn legacy_entrypoints_refuse_electric_symmetry_without_a_pmc_face() {
    let mut value = fixture("closed_pec_box_default_profile");
    value["scene"]["symmetry"] = json!({"plane":"x_low","kind":"electric"});
    let case = CpmlCase::from_case(&value).unwrap();
    let axes = axes(&value);
    for message in [
        face_cpml_layers(&case).unwrap_err(),
        effective_cpml_settings(&case, &axes).unwrap_err(),
        admitted_cpml_settings(&case, &axes).unwrap_err(),
    ] {
        assert_eq!(
            message,
            "Symmetry boundaries require the explicit antenna scene execution route."
        );
    }
    assert_eq!(
        admit_exterior(
            case.scene,
            &json!({
                "grading_order":3.,"kappa":1.,"alpha_rate":0.,"reflection":1e-6
            })
        )
        .reasons,
        ["unsupported_symmetry"]
    );
    assert!(
        admitted_scene_cpml_settings(&case, &axes)
            .unwrap()
            .admission
            .admitted
    );
}

#[test]
fn scene_entrypoint_preserves_every_existing_no_symmetry_case() {
    for row in fixtures()["rows"].as_array().unwrap() {
        let value = &row["case"];
        let case = CpmlCase::from_case(value).unwrap();
        let axes = axes(value);
        let legacy = admitted_cpml_settings(&case, &axes).unwrap();
        let scene = admitted_scene_cpml_settings(&case, &axes).unwrap();
        assert_eq!(
            scene.parameters.record, legacy.parameters.record,
            "{}",
            row["name"]
        );
        assert_eq!(scene.effective, legacy.effective, "{}", row["name"]);
        assert_eq!(scene.layers, legacy.layers, "{}", row["name"]);
        assert_eq!(
            scene.admission.as_dict(),
            legacy.admission.as_dict(),
            "{}",
            row["name"]
        );
    }
}

#[test]
fn scene_pmc_capability_survives_both_profile_upgrade_branches() {
    for shared_profile in [false, true] {
        let mut value = fixture("f2_faces_pec_pml_harp_cpml");
        value["scene"]["boundary"]["faces"]["x_low"] = json!("pmc");
        value["scene"]["symmetry"] = json!({"plane":"x_low","kind":"magnetic"});
        value["numerical_boundary"] = json!({
            "cpml_admission":{"mode":"enforce","auto_upgrade_profile":true}
        });
        if shared_profile {
            value.as_object_mut().unwrap().remove("harp_cpml");
            value["numerical_boundary"]["pml_profile"] = json!({
                "grading_order":3.,"kappa_max":2.,"alpha_max":0.,"reflection":1e-6
            });
        } else {
            value["harp_cpml"] = json!({"kappa":2.,"alpha_rate":0.,"reflection":1e-6});
        }
        let case = CpmlCase::from_case(&value).unwrap();
        let prepared = admitted_scene_cpml_settings(&case, &axes(&value)).unwrap();
        prepared.require_admitted().unwrap();
        assert_eq!(prepared.layers, [[0, 10], [10, 10], [10, 0]]);
        assert_eq!(prepared.parameters.settings.kappa, 1.);
        assert_eq!(
            prepared.effective["profile_source"],
            "explicit opt-in CPML admission profile upgrade"
        );
        let face = prepared
            .admission
            .faces
            .iter()
            .find(|face| face["face"] == "x_low")
            .unwrap();
        assert_eq!(face["kind"], "pmc");
        assert_eq!(face["layers"], 0);

        // Upgrade cannot silently repair a geometrically inadmissible CPML.
        value["scene"]["mesh"]["pml_cells"] = json!(2);
        let case = CpmlCase::from_case(&value).unwrap();
        let rejected = admitted_scene_cpml_settings(&case, &axes(&value)).unwrap();
        assert!(!rejected.admission.geometry_admitted);
        assert_eq!(rejected.parameters.settings.kappa, 2.);
        assert!(rejected.require_admitted().is_err());
    }
}
