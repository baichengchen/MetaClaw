use metaclaw_studio::{
    metasurface::Draft,
    model::same_data,
    rfic::{self, Session, Workspace},
};
use serde_json::json;
fn edit(key: &str, value: &str) -> Draft {
    [(key.into(), value.into())].into()
}
#[test]
fn canonical_seed_regenerates_and_exports_existing_schema() {
    let w = Workspace::default();
    w.validate().unwrap();
    assert!(same_data(
        &w.resolved_design,
        &rfic::resolve(&w.parameters, w.revision).unwrap()
    ));
    let opened = Workspace::import(&w.export().unwrap()).unwrap();
    assert_eq!(opened.resolved_design, w.resolved_design);
    assert_eq!(w.resolved_design["objects"].as_array().unwrap().len(), 15);
    assert_eq!(
        w.resolved_design["coverage"]["source_run_id"],
        serde_json::Value::Null
    );
}
#[test]
fn atomic_parameter_edits_update_all_copper_without_retargeting_terminals() {
    let mut w = Workspace::default();
    let before = w.resolved_design.clone();
    let mut pending = edit("trace_width_mm", "4.25");
    pending.insert("patch_width_mm".into(), "51".into());
    assert!(w.apply(&pending).is_err());
    assert_eq!(w.resolved_design, before);
    assert_eq!(w.revision, 1);
    pending.insert("patch_width_mm".into(), "48".into());
    pending.insert("patch_length_mm".into(), "36.5".into());
    w.apply(&pending).unwrap();
    assert_eq!(w.revision, 2);
    let object = |id: &str| {
        w.resolved_design["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["id"] == id)
            .unwrap()
    };
    assert_eq!(object("tx_to_amp")["polygon"][0], json!([17., 27.875]));
    assert_eq!(object("antenna_feed")["polygon"][2], json!([48., 32.125]));
    assert_eq!(object("ANT1")["polygon"][2], json!([84.5, 54.]));
    assert_eq!(w.resolved_design["ports"], before["ports"]);
    assert_eq!(
        w.resolved_design["electrical_mapping"],
        before["electrical_mapping"]
    );
    assert!(!w.apply(&pending).unwrap());
}
#[test]
fn imports_refuse_tampered_geometry_mapping_units_and_coverage() {
    let original = serde_json::to_value(Workspace::default()).unwrap();
    for (pointer, value) in [
        ("/resolved_design/objects/0/thickness", json!(2.)),
        ("/resolved_design/ports/0/reference_object_id", json!("TX1")),
        ("/resolved_design/units/length", json!("m")),
        ("/resolved_design/coverage/source_run_id", json!("fake")),
        ("/parameters/trace_width_mm", json!(4)),
        ("/revision", json!(0)),
        ("/view_state/selected_id", json!("unknown")),
    ] {
        let mut value_work = original.clone();
        *value_work.pointer_mut(pointer).unwrap() = value;
        assert!(
            Workspace::import(&value_work.to_string()).is_err(),
            "{pointer}"
        );
    }
}
#[test]
fn selection_visibility_and_camera_never_change_physical_revision() {
    let mut s = Session::default();
    let design = s.workspace.resolved_design.clone();
    s.workspace.select("tx_rf_pad").unwrap();
    s.workspace.toggle("top_copper").unwrap();
    let hidden = rfic::view::geometry(&s, true);
    assert!(!hidden.contains("data-object=\"tx_rf_pad\""));
    s.workspace.toggle("tx_rf_pad").unwrap();
    assert!(s.workspace.view_state.hidden_ids.is_empty());
    s.yaw_deg = 90.;
    s.pitch_deg = 52.;
    s.zoom = 1.5;
    assert_eq!(s.workspace.resolved_design, design);
    assert_eq!(s.workspace.revision, 1);
    let html = rfic::view::render(&s, "", "", false, false);
    assert!(html.contains("Copper plane"));
    assert!(html.contains("Linked electrical view"));
    assert!(html.contains("Physical layer stack"));
    assert!(html.contains("visual_only_package_body"));
    assert!(html.contains("net"));
    assert!(html.len() < 400_000);
}
#[test]
fn pending_properties_and_view_survive_reload_separately_from_portable_geometry() {
    let mut s = Session {
        pending: edit("trace_width_mm", "not yet valid"),
        yaw_deg: 65.,
        ..Default::default()
    };
    s.workspace.select("ANT1").unwrap();
    s.workspace.toggle("packages").unwrap();
    let reopened = Session::restore(&s.persist().unwrap()).unwrap();
    assert_eq!(reopened.pending, s.pending);
    assert_eq!(reopened.yaw_deg, 65.);
    assert_eq!(reopened.workspace.view_state.hidden_ids, vec!["packages"]);
    let portable = Workspace::import(&s.workspace.export().unwrap()).unwrap();
    assert_eq!(portable.parameters["trace_width_mm"], 3);
    assert_eq!(portable.view_state.selected_id.as_deref(), Some("ANT1"));
    assert!(
        Session::restore(
            &s.persist()
                .unwrap()
                .replace("not yet valid", "<script>not valid</script>")
        )
        .is_ok()
    );
    let html = rfic::view::render(&s, "</textarea><script>x</script>", "<img>", true, false);
    assert!(!html.contains("<script>"));
    assert!(html.contains("&lt;img&gt;"));
}
#[test]
fn revision_exhaustion_unknown_properties_and_nonfinite_values_refuse() {
    let mut w = Workspace::default();
    w.revision = 1_000_000;
    w.resolved_design = rfic::resolve(&w.parameters, w.revision).unwrap();
    let before = w.export().unwrap();
    for (key, value) in [
        ("trace_width_mm", "4"),
        ("trace_width_mm", "NaN"),
        ("frequency_Hz", "60000000000"),
    ] {
        assert!(w.apply(&edit(key, value)).is_err());
        assert_eq!(w.export().unwrap(), before);
    }
    assert!(w.toggle("foreign_layer").is_err());
    assert!(w.select("foreign_component").is_err());
    assert_eq!(w.export().unwrap(), before);
}
