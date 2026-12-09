use metaclaw_studio::{
    model::Workspace,
    properties::{self, Draft},
};
use serde_json::json;
fn draft(pairs: &[(&str, &str)]) -> Draft {
    pairs
        .iter()
        .map(|(p, v)| (p.to_string(), v.to_string()))
        .collect()
}
fn rejected(w: &mut Workspace, section: &str, id: &str, pairs: &[(&str, &str)]) {
    let before = serde_json::to_value(&*w).unwrap();
    assert!(properties::apply(w, section, id, &draft(pairs)).is_err());
    assert_eq!(serde_json::to_value(&*w).unwrap(), before);
}
#[test]
fn material_loss_replacement_is_atomic_and_removes_old_model() {
    let mut w = Workspace::default();
    rejected(&mut w, "materials", "PLA", &[("/epsilon_r", "NaN")]);
    rejected(&mut w, "materials", "PLA", &[("/epsilon_r", "0.2")]);
    properties::apply(
        &mut w,
        "materials",
        "PLA",
        &draft(&[("/loss/kind", "conductivity"), ("/epsilon_r", "3.1")]),
    )
    .unwrap();
    assert_eq!(
        w.scene["materials"][0]["loss"],
        json!({"kind":"conductivity","sigma_s_m":0.})
    );
    assert_eq!(w.scene["materials"][0]["epsilon_r"], 3.1);
    assert_eq!(w.scene["revision"], 1);
}
#[test]
fn source_edit_enforces_phase_and_switches_units_without_two_amplitudes() {
    let mut w = Workspace::default();
    rejected(&mut w, "excitations", "source", &[("/phase_rad", "4")]);
    assert!(w.scene.get("excitations").is_none());
    properties::apply(
        &mut w,
        "excitations",
        "source",
        &draft(&[
            ("/kind", "lumped_current"),
            ("/amplitude", "0.01"),
            ("/phase_rad", "0.5"),
        ]),
    )
    .unwrap();
    let source = &w.scene["excitations"][0];
    assert_eq!(source["amplitude_a"], 0.01);
    assert!(source.get("amplitude_v").is_none());
    assert_eq!(source["port_id"], "port1");
}
#[test]
fn periodic_faces_require_pairs_and_open_removes_faces() {
    let mut w = Workspace::default();
    rejected(
        &mut w,
        "boundary",
        "exterior",
        &[("/type", "faces"), ("/faces/x_low", "periodic")],
    );
    properties::apply(
        &mut w,
        "boundary",
        "exterior",
        &draft(&[
            ("/type", "faces"),
            ("/faces/x_low", "periodic"),
            ("/faces/x_high", "periodic"),
        ]),
    )
    .unwrap();
    assert_eq!(w.scene["boundary"]["faces"]["y_low"], "pml");
    properties::apply(&mut w, "boundary", "exterior", &draft(&[("/type", "open")])).unwrap();
    assert!(w.scene["boundary"].get("faces").is_none());
}
#[test]
fn mesh_and_port_edits_validate_whole_geometry() {
    let mut w = Workspace::default();
    rejected(&mut w, "mesh", "cartesian", &[("/axes_m/x", "0, 1, 0")]);
    rejected(&mut w, "mesh", "cartesian", &[("/pml_cells", "1.2")]);
    rejected(
        &mut w,
        "ports",
        "port1",
        &[("/positive_conductor_ids", "missing")],
    );
    rejected(
        &mut w,
        "ports",
        "port1",
        &[("/integration_line_m/0/1", "0.0001")],
    );
    let axes = w.scene["mesh"]["axes_m"].clone();
    properties::apply(&mut w, "mesh", "cartesian", &draft(&[("/pml_cells", "1")])).unwrap();
    assert_eq!(w.scene["mesh"]["axes_m"], axes);
}
#[test]
fn readonly_unknown_and_invalid_settings_fail_without_mutation() {
    let mut w = Workspace::default();
    rejected(&mut w, "materials", "PLA", &[("/id", "new")]);
    rejected(&mut w, "materials", "PLA", &[("/unsafe", "3")]);
    rejected(&mut w, "setup", "setup", &[("/host_memory_bytes", "0")]);
    rejected(&mut w, "setup", "setup", &[("/solver", "fake")]);
    w.settings["numerical_profile_id"] = json!("frozen-profile");
    properties::apply(&mut w, "setup", "setup", &draft(&[("/seconds", "120")])).unwrap();
    assert_eq!(w.settings["numerical_profile_id"], "frozen-profile");
    assert_eq!(w.scene["revision"], 0);
    w.unknown_submission = true;
    rejected(&mut w, "setup", "setup", &[("/seconds", "130")]);
}
#[test]
fn selected_category_restores_and_preview_clone_does_not_commit() {
    let w = Workspace::default();
    let mut preview = w.clone();
    properties::apply(
        &mut preview,
        "materials",
        "PLA",
        &draft(&[("/epsilon_r", "4")]),
    )
    .unwrap();
    assert_eq!(w.scene["materials"][0]["epsilon_r"], 2.57);
    preview.selected = Some("PLA".into());
    assert_eq!(properties::selected_section(&preview), "materials");
    preview.selected = Some("cartesian".into());
    assert_eq!(properties::selected_section(&preview), "mesh");
}
