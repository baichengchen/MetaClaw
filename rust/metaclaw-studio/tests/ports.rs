use metaclaw_studio::{
    model::Workspace,
    ports,
    properties::{self, Draft},
};
use serde_json::json;

fn draft(pairs: &[(&str, &str)]) -> Draft {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn replacement(w: &Workspace) -> Draft {
    let id = w.scene["ports"][0]["id"].as_str().unwrap();
    let mut d: Draft = properties::fields(w, "ports", id)
        .unwrap()
        .into_iter()
        .filter(|f| !matches!(f.kind, properties::Kind::ReadOnly))
        .map(|f| (f.path, f.value))
        .collect();
    d.insert("/id".into(), "replacement".into());
    d
}

#[test]
fn replacement_reassigns_source_and_references_in_one_revision() {
    let mut w = Workspace::default();
    properties::apply(
        &mut w,
        "excitations",
        "source",
        &draft(&[
            ("/kind", "lumped_current"),
            ("/amplitude", "0.02"),
            ("/phase_rad", "0.7"),
        ]),
    )
    .unwrap();
    let mut expected_source = w.scene["excitations"][0].clone();
    let mut d = replacement(&w);
    d.insert("__source".into(), "reassign".into());
    d.insert("/integration_line_m/0/1".into(), "0.0001".into());
    d.insert("/integration_line_m/1/1".into(), "0.0001".into());
    ports::replace_draft(&mut w, &d).unwrap();
    expected_source["port_id"] = json!("replacement");
    assert_eq!(w.scene["excitations"][0], expected_source);
    assert_eq!(w.scene["ports"].as_array().unwrap().len(), 1);
    assert_eq!(w.scene["ports"][0]["id"], "replacement");
    assert_eq!(w.scene["ports"][0]["integration_line_m"][0][1], 0.0001);
    assert_eq!(w.scene["revision"], 2);
    assert_eq!(w.selected.as_deref(), Some("replacement"));
    let saved = w.persist().unwrap();
    assert_eq!(
        Workspace::restore(&saved).unwrap().persist().unwrap(),
        saved
    );
}

#[test]
fn replacement_removes_only_explicit_source_and_never_synthesizes_one() {
    let mut w = Workspace::default();
    let d = replacement(&w);
    ports::replace_draft(&mut w, &d).unwrap();
    assert!(w.scene.get("excitations").is_none());
    properties::apply(&mut w, "excitations", "source", &Draft::new()).unwrap();
    let mut d = replacement(&w);
    d.insert("/id".into(), "next_port".into());
    d.insert("__source".into(), "remove".into());
    ports::replace_draft(&mut w, &d).unwrap();
    assert!(w.scene.get("excitations").is_none());
    assert_eq!(w.scene["revision"], 3);
}

#[test]
fn replacement_failure_keeps_complete_workspace_identical() {
    let mut w = Workspace::default();
    properties::apply(&mut w, "excitations", "source", &Draft::new()).unwrap();
    let before = w.persist().unwrap();
    let complete = replacement(&w);
    assert!(
        ports::replace_draft(&mut w, &complete)
            .unwrap_err()
            .contains("reassign or remove")
    );
    let mut complete = complete;
    complete.insert("__source".into(), "reassign".into());
    for (path, value) in [
        ("/id", "port1"),
        ("/id", "PLA"),
        ("/id", "source1"),
        ("/id", "setup"),
        ("/positive_conductor_ids", "missing"),
        ("/negative_conductor_ids", "signal"),
        ("/integration_line_m/0/0", "0.0001"),
        ("/sheet_bounds_m/0", "NaN"),
        ("/reference_ohm", "75"),
        ("/deembed_m", "0"),
        ("/hidden", "1"),
        ("/representation", "unknown"),
        ("__source", "unbound"),
    ] {
        let mut bad = complete.clone();
        bad.insert(path.into(), value.into());
        assert!(
            ports::replace_draft(&mut w, &bad).is_err(),
            "{path}: {value}"
        );
        assert_eq!(w.persist().unwrap(), before);
    }
    for path in complete.keys().filter(|p| p.as_str() != "/representation") {
        let mut missing = complete.clone();
        missing.remove(path);
        assert!(ports::replace_draft(&mut w, &missing).is_err(), "{path}");
        assert_eq!(w.persist().unwrap(), before);
    }
}

#[test]
fn replacing_terminals_frees_old_conductors_and_protects_new_references() {
    use metaclaw_studio::objects;
    let mut w = Workspace::default();
    for (i, id) in ["signal2", "return2"].iter().enumerate() {
        let mut conductor = w.scene["conductors"][i].clone();
        conductor["id"] = json!(id);
        conductor["bounds_m"][2] = json!(0.00075);
        conductor["bounds_m"][3] = json!(0.00125);
        objects::add(&mut w, "conductors", conductor).unwrap();
    }
    let mut d = replacement(&w);
    for (path, value) in [
        ("/positive_conductor_ids", "signal2"),
        ("/negative_conductor_ids", "return2"),
        ("/sheet_bounds_m/2", "0.00075"),
        ("/sheet_bounds_m/3", "0.00125"),
        ("/integration_line_m/0/1", "0.001"),
        ("/integration_line_m/1/1", "0.001"),
    ] {
        d.insert(path.into(), value.into());
    }
    ports::replace_draft(&mut w, &d).unwrap();
    objects::remove(&mut w, "conductors", "signal").unwrap();
    objects::remove(&mut w, "conductors", "return").unwrap();
    let before = w.persist().unwrap();
    assert!(
        objects::remove(&mut w, "conductors", "signal2")
            .unwrap_err()
            .contains("port terminal")
    );
    assert_eq!(w.persist().unwrap(), before);
}

#[test]
fn explicit_source_assignment_and_removal_are_atomic_and_reference_checked() {
    let mut w = Workspace::default();
    let source = json!({"id":"drive", "kind":"lumped_voltage", "port_id":"port1", "amplitude_v":1., "phase_rad":0.});
    ports::assign_source(&mut w, Some(source.clone())).unwrap();
    let before = w.persist().unwrap();
    for (path, value) in [
        ("port_id", json!("missing")),
        ("id", json!("PLA")),
        ("id", json!("port1")),
        ("kind", json!("unknown")),
        ("amplitude_v", json!(-1.)),
        ("phase_rad", json!(4.)),
    ] {
        let mut bad = source.clone();
        bad[path] = value;
        assert!(ports::assign_source(&mut w, Some(bad)).is_err());
        assert_eq!(w.persist().unwrap(), before);
    }
    assert!(
        properties::apply(
            &mut w,
            "excitations",
            "source",
            &draft(&[("/port_id", "missing")])
        )
        .unwrap_err()
        .contains("current port: port1")
    );
    assert_eq!(w.persist().unwrap(), before);
    ports::assign_source(&mut w, None).unwrap();
    assert!(w.scene.get("excitations").is_none());
    assert_eq!(w.scene["revision"], 2);
    let before = w.persist().unwrap();
    assert!(ports::assign_source(&mut w, None).is_err());
    assert_eq!(w.persist().unwrap(), before);
}

#[test]
fn existing_canonical_source_name_can_be_edited_without_renaming_it() {
    let mut w = Workspace::default();
    w.scene["excitations"] = json!([{"id":"source","kind":"lumped_voltage","port_id":"port1","amplitude_v":1.,"phase_rad":0.}]);
    metaclaw_studio::model::validate_scene(&w.scene).unwrap();
    properties::apply(
        &mut w,
        "excitations",
        "source",
        &draft(&[("/amplitude", "2")]),
    )
    .unwrap();
    assert_eq!(w.scene["excitations"][0]["id"], "source");
    assert_eq!(w.scene["excitations"][0]["amplitude_v"], 2.);
}

#[test]
fn replacement_preserves_one_port_and_pending_or_exhausted_revision_refusals() {
    use metaclaw_studio::model::validate_scene;
    let mut w = Workspace::default();
    let mut no_port = w.scene.clone();
    no_port["ports"] = json!([]);
    assert!(validate_scene(&no_port).is_err());
    let mut two_ports = w.scene.clone();
    two_ports["ports"] = json!([w.scene["ports"][0], w.scene["ports"][0]]);
    assert!(validate_scene(&two_ports).is_err());
    let d = replacement(&w);
    w.unknown_submission = true;
    let before = w.persist().unwrap();
    assert!(ports::replace_draft(&mut w, &d).is_err());
    assert!(ports::assign_source(&mut w, None).is_err());
    assert_eq!(w.persist().unwrap(), before);
    w.unknown_submission = false;
    w.scene["revision"] = json!(2_147_483_647u64);
    let before = w.persist().unwrap();
    assert!(ports::replace_draft(&mut w, &d).is_err());
    assert_eq!(w.persist().unwrap(), before);
}

#[test]
fn replacement_form_is_blank_retains_drafts_and_escapes_external_text() {
    let w = Workspace::default();
    for f in ports::replacement_fields(&w).unwrap() {
        if !matches!(
            f.kind,
            properties::Kind::ReadOnly | properties::Kind::Choice(_)
        ) {
            assert!(f.value.is_empty());
        }
    }
    let drafts = [(
        ports::DRAFT_KEY.into(),
        draft(&[
            ("/id", "<img src=x>"),
            ("/positive_conductor_ids", "signal"),
        ]),
    )]
    .into_iter()
    .collect();
    let html = ports::controls(&w, Some(&drafts), true);
    assert!(html.contains("&lt;img src=x&gt;"));
    assert!(!html.contains("<img src=x>"));
    assert!(html.contains("value=\"signal\""));
    assert!(html.contains("<fieldset class=\"property-fields\" disabled>"));
    assert!(html.contains("data-action=\"replace-port\""));
}

#[test]
fn rename_retains_physics_updates_source_and_survives_reopening() {
    let mut w = Workspace::default();
    properties::apply(
        &mut w,
        "excitations",
        "source",
        &draft(&[("/amplitude", "2"), ("/phase_rad", "0.25")]),
    )
    .unwrap();
    let original_port = w.scene["ports"][0].clone();
    let original_source = w.scene["excitations"][0].clone();
    properties::apply(&mut w, "ports", "port1", &draft(&[("/id", "feed60")])).unwrap();
    let mut expected = original_port;
    expected["id"] = json!("feed60");
    assert_eq!(w.scene["ports"][0], expected);
    let mut source = original_source;
    source["port_id"] = json!("feed60");
    assert_eq!(w.scene["excitations"][0], source);
    assert_eq!(w.selected.as_deref(), Some("feed60"));
    let persisted = w.persist().unwrap();
    assert_eq!(
        Workspace::restore(&persisted).unwrap().persist().unwrap(),
        persisted
    );
}

#[test]
fn representation_is_explicit_and_round_trip_does_not_synthesize_a_source() {
    let mut w = Workspace::default();
    let original = w.scene["ports"][0].clone();
    properties::apply(
        &mut w,
        "ports",
        "port1",
        &draft(&[("/representation", "uniform_tangential_electric_mode_v1")]),
    )
    .unwrap();
    assert_eq!(
        w.scene["ports"][0]["representation"],
        "uniform_tangential_electric_mode_v1"
    );
    properties::apply(
        &mut w,
        "ports",
        "port1",
        &draft(&[("/representation", "backend_default")]),
    )
    .unwrap();
    assert_eq!(w.scene["ports"][0], original);
    assert!(w.scene.get("excitations").is_none());
}

#[test]
fn polarity_reversal_preserves_source_and_is_exactly_reversible() {
    let mut w = Workspace::default();
    properties::apply(
        &mut w,
        "excitations",
        "source",
        &draft(&[("/amplitude", "2")]),
    )
    .unwrap();
    let original = w.scene["ports"][0].clone();
    let source = w.scene["excitations"].clone();
    ports::reverse(&mut w, "port1").unwrap();
    assert_eq!(
        w.scene["ports"][0]["positive_conductor_ids"],
        original["negative_conductor_ids"]
    );
    assert_eq!(
        w.scene["ports"][0]["integration_line_m"][0],
        original["integration_line_m"][1]
    );
    assert_eq!(w.scene["excitations"], source);
    ports::reverse(&mut w, "port1").unwrap();
    assert_eq!(w.scene["ports"][0], original);
    assert_eq!(w.scene["revision"], 3);
}

#[test]
fn rejected_port_changes_leave_workspace_identical() {
    let mut w = Workspace::default();
    let before = w.persist().unwrap();
    for change in [
        draft(&[("/id", "PLA")]),
        draft(&[("/id", "source")]),
        draft(&[("/positive_conductor_ids", "missing")]),
        draft(&[("/representation", "unsupported")]),
        draft(&[("/reference_ohm", "75")]),
    ] {
        assert!(properties::apply(&mut w, "ports", "port1", &change).is_err());
        assert_eq!(w.persist().unwrap(), before);
    }
    w.unknown_submission = true;
    let before = w.persist().unwrap();
    assert!(ports::reverse(&mut w, "port1").is_err());
    assert_eq!(w.persist().unwrap(), before);
}

#[test]
fn source_unit_change_requires_explicit_amplitude() {
    let mut w = Workspace::default();
    let before = w.persist().unwrap();
    assert!(
        properties::apply(
            &mut w,
            "excitations",
            "source",
            &draft(&[("/kind", "lumped_current")])
        )
        .unwrap_err()
        .contains("new source units")
    );
    assert_eq!(w.persist().unwrap(), before);
    properties::apply(
        &mut w,
        "excitations",
        "source",
        &draft(&[
            ("/id", "current_drive"),
            ("/kind", "lumped_current"),
            ("/amplitude", "0.02"),
        ]),
    )
    .unwrap();
    assert_eq!(
        w.scene["excitations"][0],
        json!({"id":"current_drive","kind":"lumped_current","amplitude_a":0.02,"port_id":"port1","phase_rad":0.})
    );
}
