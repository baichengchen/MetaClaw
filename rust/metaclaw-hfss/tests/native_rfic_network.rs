//! Original RFIC reader differentials and saved-artifact source admission.
//! Every matrix here is synthetic; no new vendor solve or export is claimed.
use metaclaw_hfss::native::{network_export, retained, rfic_native};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

fn preparation(root: PathBuf) -> rfic_native::Preparation {
    let source: Value =
        serde_json::from_str(include_str!("fixtures/rfic_geometry_original.json")).unwrap();
    rfic_native::Preparation {
        schema: rfic_native::SCHEMA.into(),
        run_root: root,
        project_name: "RetainedCopy".into(),
        design_name: "Design1".into(),
        simir: source["cases"][2]["simir"].clone(),
    }
}
fn source() -> Value {
    json!({"sources":["P1","P2"],"modes":["1","1"],"magnitudes":["1W","1W"],"phases":["0deg","0deg"],"port_post_processing":true})
}
fn request(root: PathBuf) -> network_export::Request {
    preparation(root)
        .saved_network_request("retained_original_rfic", "Physical60", "network.s2p")
        .unwrap()
}
fn inspection(root: PathBuf) -> retained::Inspection {
    retained::Inspection {
        schema: retained::SCHEMA.into(),
        source_project: root.join("original.aedt"),
        design_name: "Design1".into(),
        expected_solution_type: "HFSS Modal Network".into(),
        expected_units: "um".into(),
        detailed_readback: true,
        saved_outputs: None,
        network_outputs: Some(request(root.clone())),
        expected_scene: Some(preparation(root.clone()).simir),
        grid_outputs: None,
        far_field_outputs: None,
        power_outputs: None,
        canonical_outputs: None,
        run_root: root,
    }
}
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "hfss-rfic-network-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("exports")).unwrap();
        let fixture: Value =
            serde_json::from_str(include_str!("fixtures/rfic_network_original.json")).unwrap();
        fs::write(
            root.join("exports/network.s2p"),
            fixture["network_ma"].as_str().unwrap(),
        )
        .unwrap();
        Self(root)
    }
    fn save(&self, name: &str, v: &Value) {
        fs::write(
            self.0.join("exports").join(name),
            serde_json::to_vec(v).unwrap(),
        )
        .unwrap();
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}

#[test]
fn ordinary_rfic_network_preserves_postprocessing_and_original_full_matrix_order() {
    let f = Fixture::new();
    let r = request(f.0.clone());
    let result = r.capture(&f.0, &source(), &source()).unwrap();
    preparation(f.0.clone())
        .verify_network_output(&r, &result)
        .unwrap();
    let original: Value =
        serde_json::from_str(include_str!("fixtures/rfic_network_original.json")).unwrap();
    assert_eq!(r.port_names, vec!["P1:1", "P2:1"]);
    assert_eq!(r.include_port_post_processing, Some(true));
    assert_eq!(json!(r.frequencies_hz), original["frequency_hz"]);
    let actual: Vec<Vec<Vec<[f64; 2]>>> =
        serde_json::from_value(result["network"]["s_pairs"].clone()).unwrap();
    let expected: Vec<Vec<Vec<[f64; 2]>>> =
        serde_json::from_value(original["s_pairs"].clone()).unwrap();
    for (a, b) in actual
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .zip(expected.iter().flatten().flatten().flatten())
    {
        assert!((a - b).abs() < 2e-15);
    }
    assert_eq!(result["fresh_solve"], false);
    assert_eq!(result["complete_physical_outputs"], false);
    assert_eq!(
        r.arguments(&f.0.join("exports/network.s2p")).unwrap().0[5],
        false
    );
    inspection(f.0.clone()).validate().unwrap();
}

#[test]
fn rfics_actual_frequency_admission_is_exact_like_original_reader() {
    let f = Fixture::new();
    let r = request(f.0.clone());
    let result = r.capture(&f.0, &source(), &source()).unwrap();
    let p = preparation(f.0.clone());
    p.verify_network_output(&r, &result).unwrap();
    let mut changed = result.clone();
    changed["network"]["frequencies_ghz"][2] = json!(60.000000001);
    assert!(p.verify_network_output(&r, &changed).is_err());
    changed["network"]["frequencies_ghz"] = json!([60.]);
    assert!(p.verify_network_output(&r, &changed).is_err());
    let text = result["raw_export_text"].as_str().unwrap();
    let changed_text = text.replace("60000000000 ", "60000000001 ");
    assert_ne!(changed_text, text);
    fs::write(f.0.join("exports/network.s2p"), changed_text).unwrap();
    // Historical generic-reader tolerance remains unchanged; RFIC's original
    // exact native-frequency gate separately refuses a one-Hz change.
    let changed = r.capture(&f.0, &source(), &source()).unwrap();
    assert!(p.verify_network_output(&r, &changed).is_err());
}
#[test]
fn changed_canonical_network_request_cannot_silently_change_rfics_scope() {
    let f = Fixture::new();
    let original = serde_json::to_value(inspection(f.0.clone())).unwrap();
    for (pointer, replacement) in [
        (
            "/network_outputs/include_port_post_processing",
            json!(false),
        ),
        ("/network_outputs/setup_name", json!("Other")),
        ("/network_outputs/sweep_name", json!("Other")),
        ("/network_outputs/port_names/0", json!("P1")),
        ("/network_outputs/sources/0/power_w", json!(0.)),
        ("/network_outputs/sources/0/phase_deg", json!(90.)),
        ("/network_outputs/frequencies_hz", json!([60e9])),
        (
            "/network_outputs/nominal_variations",
            json!([{"name":"x","value":"1um"}]),
        ),
        ("/expected_units", json!("mm")),
        ("/detailed_readback", json!(false)),
    ] {
        let mut bad = original.clone();
        *bad.pointer_mut(pointer).unwrap() = replacement;
        assert!(
            serde_json::from_value::<retained::Inspection>(bad)
                .unwrap()
                .validate()
                .is_err(),
            "{pointer}"
        );
    }
}
#[test]
fn old_network_schema_serialization_and_disabled_postprocessing_remain_compatible() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/network_export_original.json")).unwrap();
    for row in fixture["cases"].as_array().unwrap() {
        let r: network_export::Request = serde_json::from_value(row["request"].clone()).unwrap();
        assert_eq!(serde_json::to_value(&r).unwrap(), row["request"]);
        assert_eq!(r.include_port_post_processing, None);
    }
    let f = Fixture::new();
    let mut r = request(f.0.clone());
    let mut disabled = source();
    disabled["port_post_processing"] = json!(false);
    assert!(r.validate_source(&disabled).is_err());
    r.include_port_post_processing = None;
    assert!(r.validate_source(&source()).is_err());
    r.validate_source(&disabled).unwrap();
}
#[test]
fn recovery_preserves_rfics_exact_source_and_saved_network_bytes() {
    let f = Fixture::new();
    let r = request(f.0.clone());
    let result = r.capture(&f.0, &source(), &source()).unwrap();
    f.save("NETWORK_EXPORT.json", &result);
    f.save("SOURCE_BEFORE.json", &source());
    f.save("SOURCE_AFTER.json", &source());
    network_export::verify_saved(&f.0, &r, &result).unwrap();
    let mut disabled = source();
    disabled["port_post_processing"] = json!(false);
    assert!(r.capture(&f.0, &source(), &disabled).is_err());
    let p = f.0.join("exports/network.s2p");
    let mut raw = fs::read_to_string(&p).unwrap();
    raw.push_str("! Same numerical response, changed bytes\n");
    fs::write(p, raw).unwrap();
    assert!(network_export::verify_saved(&f.0, &r, &result).is_err());
}
