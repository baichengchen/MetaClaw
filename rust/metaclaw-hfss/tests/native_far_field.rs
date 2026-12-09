use metaclaw_hfss::native::{far_field as f, scene};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

fn request(file: &str) -> f::Request {
    let simir: Value = serde_json::from_slice(
        &fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(file),
        )
        .unwrap(),
    )
    .unwrap();
    let output_index = simir["studies"][0]["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .position(|v| v["kind"] == "far_field")
        .unwrap();
    f::Request {
        scene: scene::Preparation {
            schema: scene::SCHEMA.into(),
            run_root: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp")
                .canonicalize()
                .unwrap()
                .join("far-field-synthetic-no-files"),
            project_name: "OriginalProject".into(),
            design_name: "Design1".into(),
            simir,
        },
        output_index,
        original_solve_id: "original-solve-01".into(),
        output_scope: "far_field_directivity_only".into(),
    }
}
fn small_plan() -> f::Plan {
    let mut r = request("printed_patch_scene.json");
    let s = &mut r.scene.simir["studies"][0]["outputs"][r.output_index]["properties"]["sphere"];
    s["theta"] = json!({"start":{"value":0.,"unit":"deg"},"stop":{"value":20.,"unit":"deg"},"step":{"value":10.,"unit":"deg"}});
    s["phi"] = json!({"start":{"value":-5.,"unit":"deg"},"stop":{"value":5.,"unit":"deg"},"step":{"value":5.,"unit":"deg"}});
    r.plan().unwrap()
}
fn long_csv() -> String {
    let mut text = "Freq [GHz],Theta [deg],Phi [deg],dB(DirectivityTotal) []\n".to_string();
    for p in 0..3 {
        for t in 0..3 {
            text.push_str(&format!("60,{},{},{}\n", 10 * t, 5 * p - 5, 10 * p + t));
        }
    }
    text
}
fn wide_csv() -> String {
    let mut text = "\u{feff}\"Phi [deg]\"".to_string();
    for t in 0..3 {
        text.push_str(&format!(
            ",\"dB(DirectivityTotal) [] - Freq='60GHz' Theta='{}deg'\"",
            t * 10
        ));
    }
    text.push('\n');
    for p in 0..3 {
        text.push_str(&format!(
            "{},{},{},{}\n",
            p * 5 - 5,
            p * 10,
            p * 10 + 1,
            p * 10 + 2
        ));
    }
    text
}
#[test]
fn four_original_families_match_installed_pyaedt_report_arguments_exactly() {
    let original: Value =
        serde_json::from_str(include_str!("fixtures/far_field_original.json")).unwrap();
    assert_eq!(original["native_calls"], 0);
    for row in original["cases"].as_array().unwrap() {
        let r = request(row["fixture"].as_str().unwrap());
        assert_eq!(json!(r.output_index), row["output_index"]);
        let p = r.plan().unwrap();
        assert_eq!(p.arguments(), row["arguments"]);
        assert_eq!(p.theta_deg.len(), 37);
        assert_eq!(p.phi_deg.len(), 73);
        assert_eq!(p.frequency_hz, 60e9);
    }
}
#[test]
fn long_and_wide_preserve_all_raw_native_values_and_exact_sample_order() {
    let p = small_plan();
    let a = f::parse_csv(&long_csv(), &p).unwrap();
    let b = f::parse_csv(&wide_csv(), &p).unwrap();
    assert_eq!(
        a.values_db,
        vec![vec![0., 1., 2.], vec![10., 11., 12.], vec![20., 21., 22.]]
    );
    assert_eq!(a.values_db, b.values_db);
    assert_eq!(a.theta_deg, vec![0., 10., 20.]);
    assert_eq!(a.phi_deg, vec![-5., 0., 5.]);
    assert!(!a.fresh_solve && !a.independent_reference_qualification);
    assert_eq!(
        f::parse_csv(&long_csv().replace(',', ";"), &p)
            .unwrap()
            .values_db,
        a.values_db
    );
}
#[test]
fn long_rows_may_reorder_without_changing_coordinate_binding() {
    let csv = long_csv();
    let mut lines = csv.lines();
    let header = lines.next().unwrap();
    let mut body: Vec<_> = lines.collect();
    body.reverse();
    assert_eq!(
        f::parse_csv(&format!("{header}\n{}", body.join("\n")), &small_plan())
            .unwrap()
            .values_db,
        f::parse_csv(&csv, &small_plan()).unwrap().values_db
    );
}
#[test]
fn missing_duplicate_nonfinite_malformed_or_wrong_frequency_are_refused() {
    let p = small_plan();
    let text = long_csv();
    for bad in [
        text.replacen("60,0,-5,0\n", "", 1),
        format!("{text}60,0,-5,0\n"),
        text.replacen("60,0,-5,0", "60,0,-5,NaN", 1),
        text.replacen("60,0,-5,0", "61,0,-5,0", 1),
        text.replacen("Theta [deg]", "Theta [rad]", 1),
        text.replacen("60,0,-5,0", "60,1,-5,0", 1),
        text.replacen("60,0,-5,0", "60,0,-5,\"1\"junk", 1),
        text.replacen("60,0,-5,0", "60,0,-5,\"1", 1),
        text.replacen("DirectivityTotal", "RealizedGainTotal", 1),
    ] {
        assert!(
            f::parse_csv(&bad, &p).is_err(),
            "unexpected admitted malformed CSV: {bad}"
        );
    }
}
#[test]
fn wide_reordered_columns_rows_and_missing_frequency_are_refused() {
    let p = small_plan();
    let csv = wide_csv();
    for bad in [
        csv.replacen("Theta='0deg'", "Theta='10deg'", 1),
        csv.replacen("60GHz", "61GHz", 1),
        csv.replacen("-5,0,1,2", "0,0,1,2", 1),
        csv.replacen("Freq='60GHz' ", "", 1),
        csv.replacen("5,20,21,22\n", "", 1),
    ] {
        assert!(f::parse_csv(&bad, &p).is_err());
    }
}
#[test]
fn plan_scope_source_context_grid_and_public_parser_identity_are_strict() {
    let mut r = request("printed_patch_scene.json");
    r.output_scope = "all_outputs".into();
    assert!(r.plan().is_err());
    let mut r = request("printed_patch_scene.json");
    r.scene.simir["studies"][0]["outputs"][r.output_index]["properties"]["source_context"] =
        json!("port2:1");
    assert!(r.plan().is_err());
    let mut p = small_plan();
    p.frequency_hz = f64::NAN;
    assert!(f::parse_csv(&long_csv(), &p).is_err());
    let mut p = small_plan();
    p.theta_deg[1] = 11.;
    assert!(f::parse_csv(&long_csv(), &p).is_err());
    let mut r = request("printed_patch_scene.json");
    r.scene.simir["studies"][0]["outputs"][r.output_index]["properties"]["sphere"]["theta"]["step"]
        ["value"] = json!(7.);
    assert!(r.plan().is_err());
}
