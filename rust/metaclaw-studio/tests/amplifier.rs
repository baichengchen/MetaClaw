use metaclaw_studio::{
    amplifier::{self, RunReference, Session, Work},
    model::same_data,
};
use serde_json::json;
#[test]
fn exact_source_project_contract_refuses_fixed_identity_and_nonfinite_or_out_of_range_edits() {
    let p = Work::default().project;
    amplifier::validate_project(&p).unwrap();
    for path in ["model_revision", "layout_revision", "technology_revision"] {
        let mut bad = p.clone();
        bad[path] = json!("other");
        assert!(amplifier::validate_project(&bad).is_err());
    }
    for (section, key, value) in [
        ("source", "reference_resistance_ohm", json!(75)),
        ("analysis", "temperature_C", json!(30)),
        ("parameters", "collector_supply_V", json!(1.51)),
        ("physical_parameters", "access_widening_um", json!(-0.1)),
        ("source", "enabled", json!(1)),
    ] {
        let mut bad = p.clone();
        bad[section][key] = value;
        assert!(amplifier::validate_project(&bad).is_err());
    }
    let mut bad = p;
    bad["revision"] = json!(2147483648u64);
    assert!(amplifier::validate_project(&bad).is_err());
}
#[test]
fn widening_regenerates_actual_two_rectangles_and_hierarchy_without_changing_markers_or_candidate()
{
    let mut s = Session::default();
    let original = s.layout.clone();
    let candidate = amplifier::candidate().clone();
    s.pending.insert(
        "physical_parameters.access_widening_um".into(),
        "0.5".into(),
    );
    s.pending.insert("source.enabled".into(), "false".into());
    s.pending
        .insert("parameters.base_bias_supply_V".into(), "1.08".into());
    assert!(s.apply().unwrap());
    assert_eq!(s.work.project["revision"], 2);
    assert!(s.pending.is_empty());
    let mut changes = 0;
    for (before, after) in amplifier::rows(&original, "flattened_shapes")
        .iter()
        .zip(amplifier::rows(&s.layout, "flattened_shapes"))
    {
        if !same_data(before, after) {
            changes += 1;
            assert_eq!(before["layer_id"], "gds:134:0");
            assert_eq!(after["mapping"], "missing");
            assert!(after["net_id"].is_null());
            for (a, b) in before["outer_um"]
                .as_array()
                .unwrap()
                .iter()
                .zip(after["outer_um"].as_array().unwrap())
            {
                assert_eq!(a[0], b[0]);
                assert_eq!(
                    (a[1].as_f64().unwrap() - b[1].as_f64().unwrap()).abs(),
                    0.25
                );
            }
        }
    }
    assert_eq!(changes, 2);
    assert_eq!(amplifier::rows(&s.layout, "flattened_shapes").len(), 2881);
    assert_eq!(
        amplifier::rows(amplifier::candidate(), "flattened_shapes").len(),
        3105
    );
    let tap = &amplifier::candidate()["variant"]["substrate_tap"];
    assert_eq!(tap["net_id"], "GND");
    assert_eq!(tap["contact_count"], 4);
    assert!(same_data(&candidate, amplifier::candidate()));
    assert!(same_data(&original["layers"], &s.layout["layers"]));
    assert!(same_data(
        &original["instance_map"],
        &s.layout["instance_map"]
    ));
}
#[test]
fn invalid_whole_draft_preserves_input_and_text_then_commits_one_revision() {
    let mut s = Session::default();
    let before = s.work.export().unwrap();
    s.pending
        .insert("parameters.collector_supply_V".into(), "1.4".into());
    s.pending
        .insert("physical_parameters.access_widening_um".into(), "-".into());
    assert!(s.apply().is_err());
    assert_eq!(s.work.export().unwrap(), before);
    assert_eq!(s.pending.len(), 2);
    let mut restored = Session::restore(&s.persist().unwrap()).unwrap();
    assert_eq!(restored.pending, s.pending);
    restored
        .pending
        .insert("physical_parameters.access_widening_um".into(), "1".into());
    assert!(restored.apply().unwrap());
    assert_eq!(restored.work.project["revision"], 2);
    assert!(!restored.apply().unwrap());
    assert_eq!(restored.work.project["revision"], 2);
}
#[test]
fn source_candidate_views_and_saved_references_remain_separate() {
    let mut s = Session::default();
    s.select("npn13G3").unwrap();
    let selected = s.work.view_state.clone();
    s.pane = "candidate".into();
    s.select("CQ1").unwrap();
    s.toggle_isolation().unwrap();
    assert_eq!(s.work.view_state, selected);
    s.toggle_layer("gds:134:0").unwrap();
    assert_ne!(
        s.work.view_state.hidden_layer_ids,
        s.candidate_view.hidden_layer_ids
    );
    s.work.result_reference = Some(RunReference {
        run_id: "123456abcdef".into(),
        input_id: "recorded-input".into(),
    });
    let old = s.work.export().unwrap();
    assert!(Work::import(&old).unwrap().result_reference.is_some());
    s.pending
        .insert("source.available_power_dBm".into(), "-25".into());
    s.apply().unwrap();
    assert!(s.work.result_reference.is_some());
    s.work.job_reference = Some(RunReference {
        run_id: "abcdef123456".into(),
        input_id: "pending-input".into(),
    });
    s.pending
        .insert("source.available_power_dBm".into(), "-24".into());
    assert!(s.apply().unwrap_err().contains("unresolved"));
    assert!(
        s.open(&Work::default().export().unwrap())
            .unwrap_err()
            .contains("unresolved")
    );
    let restored = Session::restore(&s.persist().unwrap()).unwrap();
    assert_eq!(restored.candidate_view, s.candidate_view);
    assert_eq!(restored.work.view_state, s.work.view_state);
    assert_eq!(
        restored.candidate_isolated_instance,
        s.candidate_isolated_instance
    );
}
#[test]
fn portable_references_and_view_identity_refuse_without_replacing_current_work() {
    let mut s = Session::default();
    let original = s.work.export().unwrap();
    let mut bad = serde_json::from_str::<serde_json::Value>(&original).unwrap();
    bad["view_state"]["selected_shape_id"] = json!("absent");
    assert!(s.open(&bad.to_string()).is_err());
    assert_eq!(s.work.export().unwrap(), original);
    bad["view_state"]["selected_shape_id"] = json!(null);
    bad["result_reference"] = json!({"run_id":"../bad","input_id":"input"});
    assert!(s.open(&bad.to_string()).is_err());
}
#[test]
fn geometry_retains_holes_and_unknown_thickness_and_linked_electrical_nets() {
    let s = Session::default();
    let svg = amplifier::view::geometry(&s, false);
    assert!(svg.contains("fill-rule=\"evenodd\""));
    assert!(svg.contains("data-source-object=\"50_ghz_mpa_core/polygon:1494\""));
    let circuit = amplifier::view::schematic(&s);
    assert_eq!(circuit.matches("data-circuit-instance=").count(), 11);
    assert!(circuit.contains("data-net-id=\"SUBSTRATE\""));
    assert!(circuit.contains("bn: SUBSTRATE"));
}
#[test]
#[ignore = "Read-only original Python resolve_layout fixtures; set METACLAW_AMPLIFIER_ORACLE"]
fn original_python_geometry_equivalence() {
    let root = std::path::PathBuf::from(std::env::var("METACLAW_AMPLIFIER_ORACLE").unwrap());
    for (width, name) in [(0., "0"), (0.5, "0.5"), (1., "1")] {
        let mut p = Work::default().project;
        p["physical_parameters"]["access_widening_um"] = json!(width);
        let expected: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join(format!("layout-{name}.json"))).unwrap(),
        )
        .unwrap();
        let actual = amplifier::resolve_layout(&p).unwrap();
        assert!(
            same_data(&expected, &actual),
            "Complete original layout mismatch at {width}"
        );
    }
}
