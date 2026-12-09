//! Source and saved-byte admission only. Synthetic output is never a native receipt.
use metaclaw_hfss::native::{
    network,
    network_export::{self, Request},
    retained::Inspection,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

fn request() -> Request {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/network_export_original.json")).unwrap();
    serde_json::from_value(fixture["cases"][1]["request"].clone()).unwrap()
}
fn source() -> Value {
    json!({"sources":["port1","port2"],"modes":["1","1"],"magnitudes":["1W","0W"],
        "phases":["0deg","0deg"],"port_post_processing":0.0})
}
const NETWORK: &str = "! Synthetic protocol fixture\n! Port[1] = port1\n! Port[2] = port2\n# GHz S MA R 50\n60 .1 30 .8 90 .7 -45 .2 120\n! Gamma 0 1 0 2\n! Port Impedance 48 1 52 -1\n";
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "hfss-network-export-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("exports")).unwrap();
        fs::write(root.join("exports/network.s2p"), NETWORK).unwrap();
        Self(root)
    }
    fn write(&self, filename: &str, v: &Value) {
        fs::write(
            self.0.join("exports").join(filename),
            serde_json::to_vec(v).unwrap(),
        )
        .unwrap();
    }
    fn inspection(&self) -> Inspection {
        Inspection {
            schema: metaclaw_hfss::native::retained::SCHEMA.into(),
            run_root: self.0.clone(),
            source_project: self.0.join("source.aedt"),
            design_name: "HFSSDesign1".into(),
            expected_solution_type: "Modal".into(),
            expected_units: "mm".into(),
            detailed_readback: false,
            saved_outputs: None,
            network_outputs: Some(request()),
            expected_scene: None,
            grid_outputs: None,
            far_field_outputs: None,
            power_outputs: None,
            canonical_outputs: None,
        }
    }
    fn outputs(&self) -> Value {
        let result = request().capture(&self.0, &source(), &source()).unwrap();
        self.write("NETWORK_EXPORT.json", &result);
        self.write("SOURCE_BEFORE.json", &source());
        self.write("SOURCE_AFTER.json", &source());
        result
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
fn original_pyaedt_network_arguments_are_preserved_without_changing_c03() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/network_export_original.json")).unwrap();
    for row in fixture["cases"].as_array().unwrap() {
        let r: Request = serde_json::from_value(row["request"].clone()).unwrap();
        assert_eq!(
            json!(
                r.arguments(Path::new(row["path"].as_str().unwrap()))
                    .unwrap()
                    .0
            ),
            row["arguments"]
        );
    }
    assert_eq!(
        network::export_arguments(Path::new("s.s1p"), "study_design : DesignSweep", "S")
            .unwrap()
            .0,
        vec![
            json!(""),
            json!(["study_design : DesignSweep"]),
            json!(3),
            json!("s.s1p"),
            json!([60e9]),
            json!(true),
            json!(50.),
            json!("S"),
            json!(-1),
            json!(1),
            json!(17),
            json!(true),
            json!(true),
            json!(false)
        ]
    );
}

#[test]
fn four_port_export_capture_preserves_full_matrix_sources_and_medium_rows() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/touchstone_nport_original.json")).unwrap();
    let row = &fixture["cases"][4]; // four-port MA, two frequencies
    let mut text = String::new();
    let mut numeric_lines = 0;
    for line in row["text"].as_str().unwrap().lines() {
        text.push_str(line);
        text.push('\n');
        if !line.starts_with(['!', '#']) && !line.trim().is_empty() {
            numeric_lines += 1;
            if numeric_lines % 4 == 0 {
                text.push_str("! Gamma 0 1 0 2 0 3 0 4\n! Port Impedance 50 0 50 0 50 0 50 0\n");
            }
        }
    }
    let f = Fixture::new();
    fs::write(f.0.join("exports/network.s4p"), text).unwrap();
    let mut r = request();
    r.output_file = "network.s4p".into();
    r.port_names = (1..=4).map(|i| format!("P{i}")).collect();
    r.sources = r
        .port_names
        .iter()
        .enumerate()
        .map(|(i, p)| network_export::Source {
            name: p.clone(),
            power_w: if i == 0 { 1. } else { 0. },
            phase_deg: 0.,
        })
        .collect();
    r.frequencies_hz = vec![59e9, 60e9];
    r.validate().unwrap();
    let source = json!({"sources":r.port_names,"modes":["1","1","1","1"],"magnitudes":["1W","0W","0W","0W"],"phases":["0deg","0deg","0deg","0deg"],"port_post_processing":false});
    let output = r.capture(&f.0, &source, &source).unwrap();
    assert_eq!(output["network"]["port_count"], 4);
    let actual: Vec<Vec<Vec<[f64; 2]>>> =
        serde_json::from_value(output["network"]["s_pairs"].clone()).unwrap();
    let expected: Vec<Vec<Vec<[f64; 2]>>> = serde_json::from_value(row["s_pairs"].clone()).unwrap();
    for (a, b) in actual
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .zip(expected.iter().flatten().flatten().flatten())
    {
        assert!((a - b).abs() < 2e-14);
    }
    let args = r.arguments(Path::new("network.s4p")).unwrap();
    assert_eq!(args.0[5], false);
    assert_eq!(args.0[8], -1);
    assert_eq!(args.0[9], 0);
    let mut changed = source.clone();
    changed["modes"][3] = json!("2");
    assert!(r.capture(&f.0, &changed, &source).is_err());
    r.port_names[3] = "P4:2".into();
    assert!(r.validate().is_err());
}

#[test]
fn refused_inputs_do_not_silently_change_variations_source_or_frequency_scope() {
    let original = serde_json::to_value(request()).unwrap();
    for (pointer, replacement) in [
        ("/schema", json!("other")),
        ("/output_file", json!("../outside.s2p")),
        ("/output_file", json!("x.y.s2p")),
        ("/setup_name", json!("Setup:Sweep")),
        ("/port_names/1", json!("port1")),
        ("/sources/1/name", json!("port1")),
        ("/port_names/1", json!("port2:2")),
        ("/frequencies_hz", json!([60e9, 59e9])),
        ("/sources/0/power_w", json!(-1.)),
        ("/nominal_variations/0/value", json!("'changed'")),
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(pointer).unwrap() = replacement;
        let r: Request = serde_json::from_value(changed).unwrap();
        assert!(r.validate().is_err(), "{pointer}");
    }
    let mut r = request();
    r.nominal_variations.push(r.nominal_variations[0].clone());
    assert!(r.validate().is_err());
}

#[test]
fn source_before_after_and_raw_network_contract_are_all_required() {
    let f = Fixture::new();
    let r = request();
    let good = r.capture(&f.0, &source(), &source()).unwrap();
    assert_eq!(good["fresh_solve"], false);
    assert_eq!(good["complete_physical_outputs"], false);
    for (pointer, value) in [
        ("/sources/0", json!("port2")),
        ("/modes/0", json!("2")),
        ("/magnitudes/0", json!("2W")),
        ("/phases/0", json!("90deg")),
        ("/port_post_processing", json!(true)),
    ] {
        let mut changed = source();
        *changed.pointer_mut(pointer).unwrap() = value;
        assert!(r.capture(&f.0, &changed, &source()).is_err());
        assert!(r.capture(&f.0, &source(), &changed).is_err());
    }
    for changed in [
        NETWORK.replace("MA", "RI"),
        NETWORK.replace("60 .1", "59 .1"),
        NETWORK.replace("Port[1] = port1", "Port[1] = port2"),
        NETWORK.replace("! Gamma 0 1 0 2\n", ""),
        NETWORK.replace("! Port Impedance 48 1 52 -1\n", ""),
    ] {
        fs::write(f.0.join("exports/network.s2p"), changed).unwrap();
        assert!(r.capture(&f.0, &source(), &source()).is_err());
    }
}

#[test]
fn recovery_verifies_exact_bytes_even_if_parsed_network_is_unchanged() {
    let f = Fixture::new();
    let result = f.outputs();
    let r = request();
    network_export::verify_saved(&f.0, &r, &result).unwrap();
    fs::write(
        f.0.join("exports/network.s2p"),
        NETWORK.replace("60 .1", "60  .1"),
    )
    .unwrap();
    assert!(network_export::verify_saved(&f.0, &r, &result).is_err());
    fs::write(f.0.join("exports/network.s2p"), NETWORK).unwrap();
    f.write("SOURCE_AFTER.json", &json!({}));
    assert!(network_export::verify_saved(&f.0, &r, &result).is_err());
    f.write("SOURCE_AFTER.json", &source());
    let mut modified = result.clone();
    modified["fresh_solve"] = json!(true);
    f.write("NETWORK_EXPORT.json", &modified);
    assert!(network_export::verify_saved(&f.0, &r, &modified).is_err());
}

#[test]
fn retained_owner_and_profile_cannot_be_changed_on_recovery() {
    let f = Fixture::new();
    let result = f.outputs();
    let input = f.inspection();
    let native = json!({"success":true,"analyze_calls":0,"readback":{"source_project":input.source_project,
        "source_byte_identical_after_readback":true,"design":input.design_name,"setups":["study_design"],
        "saved_solution_fields_extracted":false,"saved_outputs":null,"network_outputs":result}});
    network_export::admit(&input, &native).unwrap();
    for (pointer, value) in [
        ("/analyze_calls", json!(1)),
        ("/readback/design", json!("Other")),
        (
            "/readback/source_byte_identical_after_readback",
            json!(false),
        ),
        ("/readback/setups", json!([])),
        ("/readback/saved_solution_fields_extracted", json!(true)),
    ] {
        let mut changed = native.clone();
        *changed.pointer_mut(pointer).unwrap() = value;
        assert!(network_export::admit(&input, &changed).is_err());
    }
    let mut mixed = serde_json::to_value(input).unwrap();
    mixed["saved_outputs"] = json!({"scope":"complete","original_run_id":"fixture","solution":"study_design : DesignSweep",
        "frequency_hz":60e9,"points_m":vec![[0.;3];5038],"flux_bounds_m":[-0.01,0.01,-0.01,0.01,-0.01,0.01],
        "flux_samples_per_axis":[64,128],"copper_objects":["cu"],"dielectric_objects":["pla"]});
    assert!(
        serde_json::from_value::<Inspection>(mixed)
            .unwrap()
            .validate()
            .is_err()
    );
}
