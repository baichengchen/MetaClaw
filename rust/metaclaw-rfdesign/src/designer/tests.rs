use super::*;

fn import() -> Value {
    json!({"schema":"metaclaw.designer-import/1","project_id":"real-hfss-fixture","title":"Imported native fixture","binding":{"source_path":"C:/native/source.aedt","project_name":"source","design_name":"HFSSDesign1","native_version":"2024.2","evidence_path":"C:/evidence/import.json","coverage":"native_parameter_material_readback","baseline_facts_path":"C:/evidence/native.json","source_revision":"import-001"},"parameters":[{"id":"length","native_name":"L","value":10.0,"unit":"mm","min":1.0,"max":100.0},{"id":"width","native_name":"W","value":5.0,"unit":"mm","min":1.0,"max":50.0}],"materials":[{"id":"copper","native_name":"copper","editable_scalar":true,"properties":{"relative_permittivity":1.0,"conductivity_s_m":58000000.0,"loss_tangent":0.0}},{"id":"substrate","native_name":"FR4_epoxy","editable_scalar":true,"properties":{"relative_permittivity":4.4,"conductivity_s_m":0.0,"loss_tangent":0.02}},{"id":"pec","native_name":"pec"}],"bodies":[{"id":"patch","native_name":"Patch","material_id":"copper"},{"id":"board","native_name":"Substrate","material_id":"substrate"}]})
}
fn request(p: &Value, id: &str, operations: Value) -> Value {
    json!({"event_id":id,"expected_revision":p["events"].as_array().unwrap().len(),"origin":{"kind":"user","instruction":"Explicit user edit","source_ref":"message-1"},"decision_reads":[],"operations":operations})
}
fn add(p: Value, id: &str, operations: Value) -> Value {
    transact(&p, &request(&p, id, operations)).unwrap()
}
// Historical fixtures must use their pinned arithmetic/effects, not the
// current transaction policy with only the project version relabelled.
fn legacy_add(mut p: Value, id: &str, operations: Value) -> Value {
    let request = request(&p, id, operations);
    let state: Snapshot = decode(&snapshot(&p).unwrap()).unwrap();
    let typed: Transaction = decode(&request).unwrap();
    let (next, effects) = engine::apply_versioned(&state, &typed, 2).unwrap();
    p["events"].as_array_mut().unwrap().push(json!({"kind":"transaction", "revision":next.revision, "request":request, "effects":effects}));
    replay(&p).unwrap()
}
fn undo(p: &Value, target: &str, id: &str) -> Result<Value> {
    let plan = preview_undo(
        p,
        &json!({"expected_revision":p["events"].as_array().unwrap().len(),"target_event_id":target}),
    )?;
    commit_undo(
        p,
        &json!({"event_id":id,"expected_revision":plan["expected_revision"],"target_event_id":target,"origin":{"kind":"user","instruction":"Undo target and dependent work","source_ref":"message-undo"},"preview":plan}),
    )
}
fn task(id: &str, dependencies: Vec<&str>) -> Value {
    json!({"kind":"put_task","task":{"id":id,"title":id,"goal":"Verify geometry","status":"completed","execution_completed":true,"goal_achieved":true,"acceptance":["Native geometry matches the requested source"],"depends_on":dependencies,"next_action":"Retain evidence","evidence":["C:/evidence/check.json"]}})
}

#[test]
fn persistent_memory_replay_and_closed_schema() {
    let p = create(&import()).unwrap();
    let p = add(
        p,
        "brief",
        json!([{"kind":"set_brief","text":"Keep the aperture open; inspect actual native geometry before solve."},{"kind":"set_note","note_id":"intent","text":"User chose a fixed feed."}]),
    );
    let serialized = serde_json::to_string(&p).unwrap();
    let reopened: Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(replay(&reopened).unwrap(), p);
    assert_eq!(
        snapshot(&p).unwrap()["notes"]["intent"],
        "User chose a fixed feed."
    );
    let mut bad = import();
    bad["parameters"][0]["extra"] = json!(true);
    assert_eq!(create(&bad).unwrap_err().code, "INVALID_SCHEMA");
    let mut bad = p.clone();
    bad["executor_version"] = json!(99);
    assert_eq!(replay(&bad).unwrap_err().code, "UNSUPPORTED_EXECUTOR");
}

#[test]
fn unit_conversion_material_properties_and_native_names() {
    let p = create(&import()).unwrap();
    let p = add(
        p,
        "edit",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12000.0,"unit":"um"},{"kind":"set_material_property","material_id":"substrate","property":"relative_permittivity","value":3.5},{"kind":"set_label","body_id":"patch","label":"Radiator"}]),
    );
    let s = snapshot(&p).unwrap();
    assert_eq!(s["parameters"][0]["value"], 12.0);
    assert_eq!(
        s["materials"][1]["properties"]["relative_permittivity"],
        3.5
    );
    assert_eq!(s["materials"][1]["native_name"], "FR4_epoxy");
    assert_eq!(s["bodies"][0]["native_name"], "Patch");
    assert_eq!(s["bodies"][0]["label"], "Radiator");
    let bad = request(
        &p,
        "bad",
        json!([{"kind":"set_parameter","parameter_id":"length","value":2.0,"unit":"1"}]),
    );
    assert_eq!(
        transact(&p, &bad).unwrap_err().code,
        "UNIT_DIMENSION_MISMATCH"
    );
    let bad = request(
        &p,
        "bad",
        json!([{"kind":"set_material_property","material_id":"pec","property":"loss_tangent","value":0.1}]),
    );
    assert_eq!(transact(&p, &bad).unwrap_err().code, "MATERIAL_READ_ONLY");
    let bad = request(
        &p,
        "bad",
        json!([{"kind":"set_material_property","material_id":"substrate","property":"loss_tangent","value":1.1}]),
    );
    assert_eq!(
        transact(&p, &bad).unwrap_err().code,
        "MATERIAL_PROPERTY_BOUNDS"
    );
}

#[test]
fn discrete_unit_ratios_cover_the_complete_admitted_matrix_and_identity_bits() {
    for (requested, current, value, expected) in [
        ("m", "m", 8., 8.),
        ("m", "mm", 8., 8_000.),
        ("m", "um", 8., 8_000_000.),
        ("mm", "m", 8., 0.008),
        ("mm", "mm", 8., 8.),
        ("mm", "um", 8., 8_000.),
        ("um", "m", 8., 0.000008),
        ("um", "mm", 8., 0.008),
        ("um", "um", 8., 8.),
        ("1", "1", 8., 8.),
    ] {
        assert_eq!(
            engine::discrete_unit_conversion(value, requested, current).unwrap(),
            expected
        );
    }
    for unit in ["m", "mm", "um", "1"] {
        for value in [0., -0., 0.1, 5.03, 8_000., f64::MIN_POSITIVE, f64::MAX] {
            assert_eq!(
                engine::discrete_unit_conversion(value, unit, unit)
                    .unwrap()
                    .to_bits(),
                value.to_bits()
            );
        }
    }
    assert_eq!(
        engine::discrete_unit_conversion(8., "mm", "1")
            .unwrap_err()
            .code,
        "UNIT_DIMENSION_MISMATCH"
    );
    assert_eq!(
        engine::discrete_unit_conversion(8., "cm", "mm")
            .unwrap_err()
            .code,
        "UNSUPPORTED_UNIT"
    );
}

#[test]
fn execution4_accepts_exact_converted_bounds_and_rejects_actual_outside_values() {
    let mut source = import();
    source["parameters"][0] = json!({"id":"length","native_name":"L","value":4_000.,"unit":"um","min":-8_000.,"max":8_000.});
    let p = create(&source).unwrap();
    for value in [-8., 8.] {
        let request = request(
            &p,
            "bound",
            json!([{"kind":"set_parameter","parameter_id":"length","value":value,"unit":"mm"}]),
        );
        let edited = transact(&p, &request).unwrap();
        assert_eq!(
            snapshot(&edited).unwrap()["parameters"][0]["value"],
            value * 1_000.
        );
        assert_eq!(edited["events"][0]["execution_version"], 4);
        assert_eq!(replay(&edited).unwrap(), edited);
    }
    // A real one-f64 step beyond either converted bound must still refuse.
    for value in [
        f64::from_bits(8f64.to_bits() + 1),
        f64::from_bits((-8f64).to_bits() + 1),
    ] {
        let request = request(
            &p,
            "outside",
            json!([{"kind":"set_parameter","parameter_id":"length","value":value,"unit":"mm"}]),
        );
        assert_eq!(transact(&p, &request).unwrap_err().code, "PARAMETER_BOUNDS");
    }
    let state: Snapshot = decode(&snapshot(&p).unwrap()).unwrap();
    let mut typed: Transaction = decode(&request(
        &p,
        "finite",
        json!([{"kind":"set_parameter","parameter_id":"length","value":8.,"unit":"mm"}]),
    ))
    .unwrap();
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        if let Operation::SetParameter { value, .. } = &mut typed.operations[0] {
            *value = invalid;
        }
        assert_eq!(
            engine::apply_versioned(&state, &typed, 4).unwrap_err().code,
            "PARAMETER_BOUNDS"
        );
    }
}

#[test]
fn execution4_same_unit_bound_is_a_causally_read_noop_and_undo_replays() {
    let mut source = import();
    source["parameters"][0] =
        json!({"id":"length","native_name":"L","value":8_000.,"unit":"um","min":0.,"max":8_000.});
    let p = create(&source).unwrap();
    let assertion = request(
        &p,
        "same",
        json!([{"kind":"set_parameter","parameter_id":"length","value":8_000.,"unit":"um"}]),
    );
    let preview = preview_transaction(&p, &assertion).unwrap();
    assert_eq!(preview["effects"]["physical"], false);
    assert_eq!(preview["effects"]["writes"], json!([]));
    assert_eq!(
        preview["effects"]["reads"]["parameter:length:value"],
        Value::Null
    );
    let same = transact(&p, &assertion).unwrap();
    assert_eq!(snapshot(&same).unwrap()["parameters"][0]["value"], 8_000.);
    let changed = add(
        same,
        "lower",
        json!([{"kind":"set_parameter","parameter_id":"length","value":7.,"unit":"mm"}]),
    );
    let restored = undo(&changed, "lower", "restore").unwrap();
    assert_eq!(
        snapshot(&restored).unwrap()["parameters"][0]["value"],
        8_000.
    );
    assert_eq!(replay(&restored).unwrap(), restored);
}

#[test]
fn literal_execution2_and3_unit_arithmetic_remains_unchanged_on_replay() {
    let mut source = import();
    source["parameters"][0] =
        json!({"id":"length","native_name":"L","value":1_000.,"unit":"um","min":0.,"max":10_000.});
    let initial = create(&source).unwrap();
    for version in [2, 3] {
        let mut old = initial.clone();
        let mut event = json!({"kind":"transaction","revision":1,
            "request":request(&old,"old",json!([{"kind":"set_parameter","parameter_id":"length","value":8.,"unit":"mm"}])),
            "effects":{"reads":{"parameter:length:binding":null},"writes":["parameter:length:value"],
                "previous_writers":{"parameter:length:value":null},"dependencies":[],"physical":true,"invalidated_tasks":[]}});
        if version == 3 {
            event["execution_version"] = json!(3);
        }
        old["events"] = json!([event]);
        let retained = serde_json::to_vec(&old).unwrap();
        assert_eq!(
            serde_json::to_vec(&replay(&old).unwrap()).unwrap(),
            retained
        );
        assert_eq!(
            snapshot(&old).unwrap()["parameters"][0]["value"],
            8_000.000000000001
        );
        let next = add(
            old.clone(),
            "new",
            json!([{"kind":"set_parameter","parameter_id":"length","value":8.,"unit":"mm"}]),
        );
        assert_eq!(next["events"][0], old["events"][0]);
        assert_eq!(next["events"][1]["execution_version"], 4);
        assert_eq!(snapshot(&next).unwrap()["parameters"][0]["value"], 8_000.);
        assert_eq!(replay(&next).unwrap(), next);
    }
}

#[test]
fn exact_idempotency_cas_atomic_failure() {
    let p = create(&import()).unwrap();
    let r = request(
        &p,
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = transact(&p, &r).unwrap();
    assert_eq!(transact(&p, &r).unwrap(), p);
    let mut changed = r.clone();
    changed["operations"][0]["value"] = json!(12.0);
    assert_eq!(
        transact(&p, &changed).unwrap_err().code,
        "IDEMPOTENCY_CONFLICT"
    );
    let mut stale = r;
    stale["event_id"] = json!("B");
    assert_eq!(transact(&p, &stale).unwrap_err().code, "REVISION_CONFLICT");
    let bad = request(
        &p,
        "bad",
        json!([{"kind":"set_parameter","parameter_id":"width","value":6.0,"unit":"mm"},{"kind":"assign_material","body_id":"board","material_id":"invented"}]),
    );
    assert!(transact(&p, &bad).is_err());
    assert_eq!(snapshot(&p).unwrap()["parameters"][1]["value"], 5.0);
    let mut bool_revision = request(&p, "bool", json!([{"kind":"set_brief","text":"x"}]));
    bool_revision["expected_revision"] = json!(true);
    assert_eq!(
        transact(&p, &bool_revision).unwrap_err().code,
        "INVALID_SCHEMA"
    );
}

#[test]
fn selective_undo_preserves_independent_b_c_and_retains_invalidated_task() {
    let p = add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = add(
        p,
        "B",
        json!([{"kind":"set_label","body_id":"patch","label":"User name"}]),
    );
    let p = add(
        p,
        "C",
        json!([{"kind":"set_note","note_id":"independent","text":"Preserve this note"}]),
    );
    let p = add(
        p,
        "D",
        json!([task("check-length", vec!["parameter:length:value"])]),
    );
    let p = undo(&p, "A", "undo-A").unwrap();
    let s = snapshot(&p).unwrap();
    assert_eq!(s["parameters"][0]["value"], 10.0);
    assert_eq!(s["bodies"][0]["label"], "User name");
    assert_eq!(s["notes"]["independent"], "Preserve this note");
    assert_eq!(s["tasks"][0]["task"]["status"], "needs_review");
    assert_eq!(s["tasks"][0]["task"]["execution_completed"], true);
    assert_eq!(s["tasks"][0]["task"]["goal_achieved"], false);
    assert_eq!(s["resource_versions"]["parameter:length:value"], "undo-A");
    assert_eq!(p["events"].as_array().unwrap().len(), 5);
    assert_eq!(replay(&p).unwrap(), p);
    assert_eq!(undo(&p, "A", "again").unwrap_err().code, "UNDO_UNSUPPORTED");
}

#[test]
fn same_property_later_write_is_a_conflict_and_plan_is_bound() {
    let p = add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = add(
        p,
        "B",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
    );
    assert_eq!(
        undo(&p, "A", "undo-A").unwrap_err().code,
        "UNDO_WRITE_CONFLICT"
    );
    let mut preview =
        preview_undo(&p, &json!({"expected_revision":2,"target_event_id":"B"})).unwrap();
    preview["removed_event_ids"] = json!(["A", "B"]);
    let r = json!({"event_id":"bad","expected_revision":2,"target_event_id":"B","origin":{"kind":"user","instruction":"undo","source_ref":"m"},"preview":preview});
    assert_eq!(
        commit_undo(&p, &r).unwrap_err().code,
        "UNDO_PREVIEW_MISMATCH"
    );
}

#[test]
fn decision_provenance_closure_and_conservative_agent_reads() {
    let p = add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let mut r = request(
        &p,
        "agent-B",
        json!([{"kind":"set_parameter","parameter_id":"width","value":6.0,"unit":"mm"}]),
    );
    r["origin"]["kind"] = json!("agent");
    let p = transact(&p, &r).unwrap();
    assert_eq!(p["events"][1]["effects"]["dependencies"], json!(["A"]));
    let p = undo(&p, "A", "undo").unwrap();
    assert_eq!(snapshot(&p).unwrap()["parameters"][1]["value"], 5.0);
    let mut r = request(
        &p,
        "after",
        json!([{"kind":"set_parameter","parameter_id":"width","value":7.0,"unit":"mm"}]),
    );
    r["origin"]["kind"] = json!("agent");
    let p = transact(&p, &r).unwrap();
    assert!(
        p["events"][3]["effects"]["dependencies"]
            .as_array()
            .unwrap()
            .contains(&json!("undo"))
    );
    let p = undo(&p, "after", "undo-after").unwrap();
    assert_eq!(snapshot(&p).unwrap()["parameters"][1]["value"], 5.0);
}

#[test]
fn task_invalidation_propagates_transitively() {
    let p = add(
        create(&import()).unwrap(),
        "T1",
        json!([task("geometry", vec!["parameter:length:value"])]),
    );
    let p = add(p, "T2", json!([task("delivery", vec!["task:geometry"])]));
    let p = add(
        p,
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let s = snapshot(&p).unwrap();
    for t in s["tasks"].as_array().unwrap() {
        assert_eq!(t["task"]["status"], "needs_review");
        assert_eq!(t["task"]["goal_achieved"], false);
    }
    assert_eq!(s["resource_versions"]["task:delivery"], "A");
    assert_eq!(s["resource_versions"]["task:geometry"], "A");
    assert_eq!(
        p["events"][2]["effects"]["invalidated_tasks"],
        json!(["delivery", "geometry"])
    );
    let p = add(
        p,
        "B",
        json!([{"kind":"set_label","body_id":"patch","label":"Independent"}]),
    );
    assert_eq!(
        snapshot(&p).unwrap()["resource_versions"]["task:geometry"],
        "A"
    );
}

#[test]
fn multiple_independent_undos_replay_without_losing_compensation_lineage() {
    let p = add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = add(
        p,
        "B",
        json!([{"kind":"set_parameter","parameter_id":"width","value":6.0,"unit":"mm"}]),
    );
    let p = undo(&p, "A", "undo-A").unwrap();
    let p = undo(&p, "B", "undo-B").unwrap();
    let s = snapshot(&p).unwrap();
    assert_eq!(s["parameters"][0]["value"], 10.0);
    assert_eq!(s["parameters"][1]["value"], 5.0);
    assert_eq!(s["resource_versions"]["parameter:length:value"], "undo-A");
    assert_eq!(s["resource_versions"]["parameter:width:value"], "undo-B");
    assert_eq!(s["physical_revision"], 4);
}

#[test]
fn tampered_executor_metadata_and_unknown_fields_refuse() {
    let p = add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let mut bad = p.clone();
    bad["events"][0]["effects"]["reads"] = json!({});
    assert_eq!(replay(&bad).unwrap_err().code, "JOURNAL_REPLAY_MISMATCH");
    let mut bad = p;
    bad["events"][0]["request"]["operations"][0]["solver_script"] = json!("unsafe");
    assert_eq!(replay(&bad).unwrap_err().code, "INVALID_SCHEMA");
}

#[test]
fn context_has_mandatory_facts_and_refuses_overflow() {
    let p = create(&import()).unwrap();
    let c = context(
        &p,
        &json!({"max_bytes":65536,"task_ids":[],"resource_ids":[]}),
    )
    .unwrap();
    assert_eq!(c["binding"]["design_name"], "HFSSDesign1");
    assert_eq!(c["parameters"][0]["min"], 1.0);
    assert_eq!(
        context(
            &p,
            &json!({"max_bytes":1024,"task_ids":[],"resource_ids":[]})
        )
        .unwrap_err()
        .code,
        "REQUIRED_CONTEXT_OVERFLOW"
    );
    assert_eq!(
        context(
            &p,
            &json!({"max_bytes":65536,"task_ids":["missing"],"resource_ids":[]})
        )
        .unwrap_err()
        .code,
        "UNKNOWN_TASK"
    );
}

#[test]
fn parameter_bounds_duplicates_and_invalid_material_refuse() {
    let mut invalid_id = import();
    invalid_id["project_id"] = json!("..");
    assert_eq!(create(&invalid_id).unwrap_err().code, "INVALID_IDENTIFIER");
    let mut pec = import();
    pec["materials"][2]["editable_scalar"] = json!(false);
    pec["materials"][2]["properties"] =
        json!({"relative_permittivity":1.0,"conductivity_s_m":1e30,"loss_tangent":0.0});
    assert!(
        create(&pec).is_ok(),
        "Native PEC sentinel is retained as a read-only observation."
    );
    let mut g = import();
    g["parameters"][1]["native_name"] = json!("L");
    assert_eq!(create(&g).unwrap_err().code, "DUPLICATE_IDENTITY");
    let p = create(&import()).unwrap();
    let r = request(
        &p,
        "too-long",
        json!([{"kind":"set_parameter","parameter_id":"length","value":101.0,"unit":"mm"}]),
    );
    assert_eq!(transact(&p, &r).unwrap_err().code, "PARAMETER_BOUNDS");
    let r = request(
        &p,
        "twice",
        json!([{"kind":"set_note","note_id":"x","text":"a"},{"kind":"set_note","note_id":"x","text":"b"}]),
    );
    assert_eq!(transact(&p, &r).unwrap_err().code, "DUPLICATE_WRITE");
}

#[test]
fn physical_noop_keeps_verified_task_and_physical_revision() {
    let p = add(
        create(&import()).unwrap(),
        "task",
        json!([task("geometry", vec!["parameter:length:value"])]),
    );
    let p = add(
        p,
        "same",
        json!([{"kind":"set_parameter","parameter_id":"length","value":10.0,"unit":"mm"}]),
    );
    let s = snapshot(&p).unwrap();
    assert_eq!(s["physical_revision"], 0);
    assert_eq!(s["tasks"][0]["task"]["goal_achieved"], true);
    assert_eq!(
        s["resource_versions"]["parameter:length:value"],
        Value::Null
    );
}

#[test]
fn undo_geometry_keeps_independent_geometry_and_material_edits() {
    let p = add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = add(
        p,
        "B",
        json!([{"kind":"set_parameter","parameter_id":"width","value":6.0,"unit":"mm"}]),
    );
    let p = add(
        p,
        "C",
        json!([{"kind":"set_material_property","material_id":"copper","property":"conductivity_s_m","value":50000000.0}]),
    );
    let p = undo(&p, "A", "undo-A").unwrap();
    let s = snapshot(&p).unwrap();
    assert_eq!(s["parameters"][0]["value"], 10.0);
    assert_eq!(s["parameters"][1]["value"], 6.0);
    assert_eq!(
        s["materials"][0]["properties"]["conductivity_s_m"],
        50000000.0
    );
}

#[test]
fn removed_note_cannot_be_used_as_present_fact_but_agent_tracks_absence() {
    let p = add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_note","note_id":"temporary","text":"No longer authoritative"}]),
    );
    let p = undo(&p, "A", "undo-A").unwrap();
    assert_eq!(snapshot(&p).unwrap()["notes"]["temporary"], Value::Null);
    let r = request(&p, "task", json!([task("bad", vec!["note:temporary"])]));
    assert_eq!(
        transact(&p, &r).unwrap_err().code,
        "INVALID_TASK_DEPENDENCY"
    );
    let mut r = request(
        &p,
        "agent",
        json!([{"kind":"set_parameter","parameter_id":"width","value":6.0,"unit":"mm"}]),
    );
    r["origin"]["kind"] = json!("agent");
    let p = transact(&p, &r).unwrap();
    assert!(
        p["events"][2]["effects"]["dependencies"]
            .as_array()
            .unwrap()
            .contains(&json!("undo-A"))
    );
}

#[test]
fn selected_task_context_includes_completed_dependency_closure() {
    let p = add(
        create(&import()).unwrap(),
        "T1",
        json!([task("geometry", vec!["parameter:length:value"])]),
    );
    let p = add(p, "T2", json!([task("delivery", vec!["task:geometry"])]));
    let c = context(
        &p,
        &json!({"max_bytes":65536,"task_ids":["delivery"],"resource_ids":[]}),
    )
    .unwrap();
    assert_eq!(c["tasks"].as_array().unwrap().len(), 2);
    let c = context(
        &p,
        &json!({"max_bytes":65536,"task_ids":[],"resource_ids":["task:delivery"]}),
    )
    .unwrap();
    assert_eq!(c["tasks"].as_array().unwrap().len(), 2);
}

#[test]
fn agent_compensation_captures_context_and_blocks_unreviewed_rebase() {
    let p = add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = add(
        p,
        "B",
        json!([{"kind":"set_note","note_id":"decision","text":"Keep width and restore length"}]),
    );
    let plan = preview_undo(&p, &json!({"expected_revision":2,"target_event_id":"A"})).unwrap();
    let p = commit_undo(&p,&json!({"event_id":"agent-undo","expected_revision":2,"target_event_id":"A","origin":{"kind":"agent","instruction":"Use observed design intent to undo A","source_ref":"local-model-context-2"},"preview":plan})).unwrap();
    assert_eq!(p["events"][2]["decision_reads"]["note:decision"], "B");
    assert_eq!(p["events"][2]["dependencies"], json!(["A", "B"]));
    assert_eq!(replay(&p).unwrap(), p);
    assert_eq!(
        undo(&p, "B", "undo-B").unwrap_err().code,
        "COMPENSATION_DEPENDENCY"
    );
    let mut tampered = p;
    tampered["events"][2]["decision_reads"] = json!({});
    assert_eq!(
        replay(&tampered).unwrap_err().code,
        "JOURNAL_REPLAY_MISMATCH"
    );
}

#[test]
fn operator_compensation_wire_remains_compatible() {
    let p = add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = undo(&p, "A", "undo-A").unwrap();
    assert!(p["events"][1].get("decision_reads").is_none());
    assert!(p["events"][1].get("dependencies").is_none());
    assert_eq!(replay(&p).unwrap(), p);
}

#[test]
fn undo_preview_covers_transitive_tasks_and_later_undo_preserves_lineage() {
    let p = add(
        create(&import()).unwrap(),
        "T",
        json!([task(
            "T",
            vec!["parameter:length:value", "parameter:width:value"]
        )]),
    );
    let p = add(
        p,
        "W1",
        json!([{"kind":"set_parameter","parameter_id":"width","value":6.0,"unit":"mm"}]),
    );
    let p = add(
        p,
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = add(p, "T2", json!([task("T2", vec!["task:T"])]));
    let p = add(
        p,
        "N",
        json!([{"kind":"set_note","note_id":"unrelated","text":"Separate note"}]),
    );
    let preview = preview_undo(&p, &json!({"expected_revision":5,"target_event_id":"A"})).unwrap();
    assert_eq!(preview["invalidated_task_ids"], json!(["T", "T2"]));
    let p = undo(&p, "A", "undo-A").unwrap();
    let before = snapshot(&p).unwrap();
    let p = undo(&p, "N", "undo-N").unwrap();
    let after = snapshot(&p).unwrap();
    assert_eq!(after["tasks"], before["tasks"]);
    assert_eq!(after["resource_versions"]["task:T2"], "undo-A");
}

#[test]
fn repeated_edit_undo_is_supported_but_crossing_prior_compensation_refuses() {
    let p = add(
        create(&import()).unwrap(),
        "X",
        json!([{"kind":"set_parameter","parameter_id":"length","value":10.5,"unit":"mm"}]),
    );
    let p = add(
        p,
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = undo(&p, "A", "undo-A").unwrap();
    assert_eq!(
        undo(&p, "X", "undo-X").unwrap_err().code,
        "COMPENSATION_OVERLAP"
    );
    let p = add(
        p,
        "B",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
    );
    let p = undo(&p, "B", "undo-B").unwrap();
    let s = snapshot(&p).unwrap();
    assert_eq!(s["parameters"][0]["value"], 10.5);
    assert_eq!(s["resource_versions"]["parameter:length:value"], "undo-B");
    assert_eq!(s["physical_revision"], 5);
}

#[test]
fn task_capture_in_atomic_edit_binds_to_accepted_post_state() {
    let p = add(
        create(&import()).unwrap(),
        "old",
        json!([{"kind":"set_parameter","parameter_id":"length","value":11.0,"unit":"mm"}]),
    );
    let p = add(
        p,
        "new",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"},task("capture",vec!["parameter:length:value"])]),
    );
    let s = snapshot(&p).unwrap();
    assert_eq!(s["tasks"][0]["task"]["goal_achieved"], true);
    assert_eq!(s["tasks"][0]["invalidated_by"], json!([]));
    assert_eq!(
        s["tasks"][0]["dependency_versions"]["parameter:length:value"],
        "new"
    );
    assert_eq!(p["events"][1]["effects"]["dependencies"], json!([]));
    assert_eq!(
        undo(&p, "old", "undo-old").unwrap_err().code,
        "UNDO_WRITE_CONFLICT"
    );
}

#[test]
fn distinct_material_properties_change_atomically_and_duplicate_property_refuses() {
    let p = create(&import()).unwrap();
    let r = request(
        &p,
        "material",
        json!([{"kind":"set_material_property","material_id":"substrate","property":"relative_permittivity","value":3.0},{"kind":"set_material_property","material_id":"substrate","property":"loss_tangent","value":0.01}]),
    );
    let p = transact(&p, &r).unwrap();
    let s = snapshot(&p).unwrap();
    assert_eq!(
        s["materials"][1]["properties"]["relative_permittivity"],
        3.0
    );
    assert_eq!(s["materials"][1]["properties"]["loss_tangent"], 0.01);
    assert_eq!(
        p["events"][0]["effects"]["writes"],
        json!(["body:board:material", "material:substrate:properties"])
    );
    let r = request(
        &p,
        "duplicate",
        json!([{"kind":"set_material_property","material_id":"substrate","property":"loss_tangent","value":0.03},{"kind":"set_material_property","material_id":"substrate","property":"loss_tangent","value":0.02}]),
    );
    assert_eq!(transact(&p, &r).unwrap_err().code, "DUPLICATE_WRITE");
}

#[test]
fn task_cycles_refuse_atomically() {
    let p = add(
        create(&import()).unwrap(),
        "T",
        json!([task("T", vec!["parameter:length:value"])]),
    );
    let p = add(p, "T2", json!([task("T2", vec!["task:T"])]));
    let r = request(&p, "cycle", json!([task("T", vec!["task:T2"])]));
    assert_eq!(transact(&p, &r).unwrap_err().code, "TASK_DEPENDENCY_CYCLE");
}

#[test]
fn redundant_physical_assertions_follow_their_value_producer_on_undo() {
    for (operation, key, pointer, original) in [
        (
            json!({"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}),
            "parameter:length:value",
            "/parameters/0/value",
            json!(10.0),
        ),
        (
            json!({"kind":"assign_material","body_id":"patch","material_id":"pec"}),
            "body:patch:material",
            "/bodies/0/material_id",
            json!("copper"),
        ),
        (
            json!({"kind":"set_material_property","material_id":"substrate","property":"relative_permittivity","value":3.0}),
            "material:substrate:properties",
            "/materials/1/properties/relative_permittivity",
            json!(4.4),
        ),
    ] {
        let p = add(create(&import()).unwrap(), "E1", json!([operation]));
        let p = add(p, "E2", json!([operation]));
        assert_eq!(p["events"][1]["effects"]["reads"][key], "E1");
        assert_eq!(p["events"][1]["effects"]["physical"], false);
        assert_eq!(snapshot(&p).unwrap()["physical_revision"], 1);
        let plan =
            preview_undo(&p, &json!({"expected_revision":2,"target_event_id":"E1"})).unwrap();
        assert_eq!(plan["removed_event_ids"], json!(["E1", "E2"]));
        let p = undo(&p, "E1", "undo-E1").unwrap();
        assert_eq!(snapshot(&p).unwrap().pointer(pointer), Some(&original));
        assert_eq!(replay(&p).unwrap(), p);
    }
}

#[test]
fn executor_one_is_compatible_read_only_and_legacy_noops_refuse() {
    let mut p = legacy_add(
        create(&import()).unwrap(),
        "edit",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
    );
    p["executor_version"] = json!(1);
    assert_eq!(replay(&p).unwrap(), p);
    assert_eq!(snapshot(&p).unwrap()["parameters"][0]["value"], 12.0);
    let r = request(
        &p,
        "next",
        json!([{"kind":"set_note","note_id":"x","text":"legacy"}]),
    );
    assert_eq!(
        transact(&p, &r).unwrap_err().code,
        "LEGACY_EXECUTOR_READ_ONLY"
    );
    assert_eq!(
        preview_transaction(&p, &r).unwrap_err().code,
        "LEGACY_EXECUTOR_READ_ONLY"
    );
    assert_eq!(
        preview_undo(&p, &json!({"expected_revision":1,"target_event_id":"edit"}))
            .unwrap_err()
            .code,
        "LEGACY_EXECUTOR_READ_ONLY"
    );
    let mut legacy = legacy_add(
        create(&import()).unwrap(),
        "redundant",
        json!([{"kind":"set_parameter","parameter_id":"length","value":10.0,"unit":"mm"}]),
    );
    legacy["executor_version"] = json!(1);
    legacy["events"][0]["effects"]["reads"] = json!({});
    assert_eq!(
        replay(&legacy).unwrap_err().code,
        "LEGACY_EXECUTOR_INCOMPATIBLE"
    );
}

#[test]
fn incremental_session_matches_full_replay_and_rejects_forged_append_atomically() {
    let mut session = ReplaySession::from_import(&import()).unwrap();
    let initial = session.project_value().unwrap();
    assert_eq!(initial["executor_version"], 2);
    let r = request(
        &initial,
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
    );
    let event = session.prepare_transaction(&r).unwrap().unwrap();
    assert_eq!(session.revision(), 0);
    let mut forged = event.clone();
    forged["effects"]["physical"] = json!(false);
    assert_eq!(
        session.append_event(&forged).unwrap_err().code,
        "JOURNAL_REPLAY_MISMATCH"
    );
    assert_eq!(session.project_value().unwrap(), initial);
    session.append_event(&event).unwrap();
    assert_eq!(
        session.append_event(&event).unwrap_err().code,
        "DUPLICATE_IDENTITY"
    );
    assert_eq!(session.prepare_transaction(&r).unwrap(), None);
    let mut conflict = r.clone();
    conflict["operations"][0]["value"] = json!(13.0);
    assert_eq!(
        session.prepare_transaction(&conflict).unwrap_err().code,
        "IDEMPOTENCY_CONFLICT"
    );
    conflict["event_id"] = json!("stale");
    assert_eq!(
        session.prepare_transaction(&conflict).unwrap_err().code,
        "REVISION_CONFLICT"
    );
    let p = session.project_value().unwrap();
    let r2 = request(
        &p,
        "B",
        json!([{"kind":"set_note","note_id":"independent","text":"Keep this"}]),
    );
    let e2 = session.prepare_transaction(&r2).unwrap().unwrap();
    session.append_event(&e2).unwrap();
    assert_eq!(session.prepare_transaction(&r).unwrap(), None);
    let plan = session
        .preview_undo(&json!({"expected_revision":2,"target_event_id":"A"}))
        .unwrap();
    let u = json!({"event_id":"undo-A","expected_revision":2,"target_event_id":"A","origin":{"kind":"user","instruction":"Undo A","source_ref":"message-undo"},"preview":plan});
    let eu = session.prepare_undo(&u).unwrap().unwrap();
    session.append_event(&eu).unwrap();
    assert_eq!(session.prepare_undo(&u).unwrap(), None);
    let p = session.project_value().unwrap();
    assert_eq!(session.snapshot_value().unwrap(), snapshot(&p).unwrap());
    let restarted = ReplaySession::from_project(&p).unwrap();
    assert_eq!(
        restarted.snapshot_value().unwrap(),
        session.snapshot_value().unwrap()
    );
    let mut compact = ReplaySession::from_import(&import()).unwrap();
    for event in p["events"].as_array().unwrap() {
        compact.append_event(event).unwrap();
    }
    assert_eq!(compact.project_value().unwrap(), p);
    assert_eq!(
        compact.snapshot_value().unwrap(),
        session.snapshot_value().unwrap()
    );
    let q = json!({"max_bytes":65536,"task_ids":[],"resource_ids":[]});
    assert_eq!(compact.context(&q).unwrap(), context(&p, &q).unwrap());
}

#[test]
fn incremental_session_admits_2048_events_then_refuses_without_mutation() {
    let mut session = ReplaySession::from_import(&import()).unwrap();
    for n in 0..2048 {
        let r = json!({"event_id":format!("event-{n}"),"expected_revision":n,"origin":{"kind":"user","instruction":"Retain task intent","source_ref":"capacity-test"},"decision_reads":[],"operations":[{"kind":"set_note","note_id":"intent","text":format!("revision {n}")} ]});
        let event = session.prepare_transaction(&r).unwrap().unwrap();
        session.append_event(&event).unwrap();
    }
    let retained = session.project_value().unwrap();
    assert_eq!(session.revision(), 2048);
    assert_eq!(
        session.snapshot_value().unwrap(),
        snapshot(&retained).unwrap()
    );
    let r = request(
        &retained,
        "overflow",
        json!([{"kind":"set_note","note_id":"intent","text":"overflow"}]),
    );
    assert_eq!(
        session.prepare_transaction(&r).unwrap_err().code,
        "EVENT_BOUND"
    );
    assert_eq!(session.project_value().unwrap(), retained);
}

#[test]
fn incremental_document_byte_limit_refuses_before_durable_prepare() {
    let mut session = ReplaySession::from_import(&import()).unwrap();
    let payload = "x".repeat(8192);
    let mut refused = false;
    for n in 0..2048 {
        let r = json!({"event_id":format!("event-{n}"),"expected_revision":n,"origin":{"kind":"user","instruction":payload,"source_ref":"byte-bound-test"},"decision_reads":[],"operations":[{"kind":"set_note","note_id":"intent","text":payload}]});
        match session.prepare_transaction(&r) {
            Ok(Some(event)) => session.append_event(&event).unwrap(),
            Err(error) => {
                assert_eq!(error.code, "DOCUMENT_BOUND");
                assert_eq!(session.revision(), n);
                refused = true;
                break;
            }
            Ok(None) => panic!("Every request has a unique ID"),
        }
    }
    assert!(refused);
    let retained = session.project_value().unwrap();
    assert!(serde_json::to_vec(&retained).unwrap().len() <= 16 * 1024 * 1024);
    assert_eq!(
        ReplaySession::from_project(&retained)
            .unwrap()
            .snapshot_value()
            .unwrap(),
        session.snapshot_value().unwrap()
    );
}

#[test]
fn compact_outcome_binds_numeric_values_and_all_mutable_resource_kinds() {
    let mut session = ReplaySession::from_import(&import()).unwrap();
    let p = session.project_value().unwrap();
    let r = request(
        &p,
        "T",
        json!([task("geometry", vec!["parameter:length:value"])]),
    );
    let event = session.prepare_transaction(&r).unwrap().unwrap();
    session.append_event(&event).unwrap();
    let p = session.project_value().unwrap();
    let r = request(
        &p,
        "edit",
        json!([
            {"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"},
            {"kind":"assign_material","body_id":"patch","material_id":"pec"},
            {"kind":"set_material_property","material_id":"substrate","property":"relative_permittivity","value":3.0},
            {"kind":"set_label","body_id":"patch","label":"Radiator"},
            {"kind":"set_note","note_id":"intent","text":"Keep this fact"},
            {"kind":"set_brief","text":"Verified native geometry is required"}
        ]),
    );
    let event = session.prepare_transaction(&r).unwrap().unwrap();
    let outcome = session.prepared_projection(&event).unwrap();
    assert_eq!(session.revision(), 1);
    assert_eq!(outcome["revision"], 2);
    assert_eq!(outcome["physical_revision"], 1);
    assert_eq!(outcome["resources"].as_object().unwrap().len(), 8);
    assert_eq!(
        outcome["resources"]["body:board:material"]["value"],
        "substrate"
    );
    assert_eq!(
        outcome["resources"]["parameter:length:value"]["value"],
        json!({"value":12.0,"unit":"mm"})
    );
    assert_eq!(outcome["resources"]["body:patch:material"]["value"], "pec");
    assert_eq!(
        outcome["resources"]["body:patch:label"]["value"],
        "Radiator"
    );
    assert_eq!(
        outcome["resources"]["material:substrate:properties"]["value"]["relative_permittivity"],
        3.0
    );
    assert_eq!(
        outcome["resources"]["note:intent"]["value"],
        "Keep this fact"
    );
    assert_eq!(
        outcome["resources"]["project:brief"]["value"],
        "Verified native geometry is required"
    );
    assert_eq!(
        outcome["resources"]["task:geometry"]["value"]["task"]["status"],
        "needs_review"
    );
    let mut corrupted = event.clone();
    corrupted["request"]["operations"][0]["value"] = json!(13.0);
    assert_eq!(corrupted["effects"], event["effects"]);
    assert_ne!(session.prepared_projection(&corrupted).unwrap(), outcome);
    let mut forged = event.clone();
    forged["effects"]["writes"] = json!([]);
    assert_eq!(
        session.prepared_projection(&forged).unwrap_err().code,
        "JOURNAL_REPLAY_MISMATCH"
    );
    session.append_event(&event).unwrap();
    let plan = session
        .preview_undo(&json!({"expected_revision":2,"target_event_id":"edit"}))
        .unwrap();
    let r = json!({"event_id":"undo-edit","expected_revision":2,"target_event_id":"edit","origin":{"kind":"user","instruction":"Undo edit","source_ref":"message-undo"},"preview":plan});
    let event = session.prepare_undo(&r).unwrap().unwrap();
    let outcome = session.prepared_projection(&event).unwrap();
    assert_eq!(
        outcome["resources"]["parameter:length:value"]["value"]["value"],
        10.0
    );
    assert_eq!(
        outcome["resources"]["note:intent"],
        json!({"present":false,"producer":"undo-edit","value":null})
    );
    assert_eq!(outcome["resources"]["task:geometry"]["present"], true);
    assert_eq!(
        outcome["resources"]["task:geometry"]["value"]["invalidated_by"],
        json!(["edit", "undo-edit"])
    );
    session.append_event(&event).unwrap();
    assert_eq!(
        session.snapshot_value().unwrap(),
        snapshot(&session.project_value().unwrap()).unwrap()
    );
}

#[test]
fn undo_task_creation_closes_readers_after_invalidation_and_keeps_independent_edit() {
    let p = add(
        create(&import()).unwrap(),
        "E1",
        json!([task("T", vec!["parameter:length:value"])]),
    );
    let p = add(
        p,
        "E2",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
    );
    let p = add(p, "E3", json!([task("T2", vec!["task:T"])]));
    assert_eq!(p["events"][2]["effects"]["reads"]["task:T"], "E2");
    let mut r = request(
        &p,
        "E4",
        json!([{"kind":"set_note","note_id":"derived","text":"Dependent task decision"}]),
    );
    r["decision_reads"] = json!(["task:T2"]);
    let p = transact(&p, &r).unwrap();
    let p = add(
        p,
        "E5",
        json!([{"kind":"set_label","body_id":"patch","label":"Keep independent label"}]),
    );
    let plan = preview_undo(&p, &json!({"expected_revision":5,"target_event_id":"E1"})).unwrap();
    assert_eq!(plan["removed_event_ids"], json!(["E1", "E3", "E4"]));
    assert_eq!(plan["conflicts"], json!([]));
    let p = undo(&p, "E1", "undo-E1").unwrap();
    let s = snapshot(&p).unwrap();
    assert_eq!(s["parameters"][0]["value"], 12.0);
    assert_eq!(s["resource_versions"]["parameter:length:value"], "E2");
    assert_eq!(s["physical_revision"], 1);
    assert_eq!(s["bodies"][0]["label"], "Keep independent label");
    assert_eq!(s["notes"]["derived"], Value::Null);
    assert_eq!(s["tasks"].as_array().unwrap().len(), 2);
    assert!(
        s["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|m| m["task"]["status"] == "needs_review")
    );
    assert_eq!(replay(&p).unwrap(), p);
}

#[test]
fn atomic_task_reader_retains_definition_dependency_even_after_same_event_invalidation() {
    let p = add(
        create(&import()).unwrap(),
        "E1",
        json!([task("T", vec!["parameter:length:value"])]),
    );
    let p = add(
        p,
        "E2",
        json!([
            {"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"},
            task("T2",vec!["task:T"])
        ]),
    );
    assert_eq!(p["events"][1]["effects"]["reads"].get("task:T"), None);
    let plan = preview_undo(&p, &json!({"expected_revision":2,"target_event_id":"E1"})).unwrap();
    assert_eq!(plan["removed_event_ids"], json!(["E1", "E2"]));
    let p = undo(&p, "E1", "undo-E1").unwrap();
    assert_eq!(snapshot(&p).unwrap()["parameters"][0]["value"], 10.0);
    assert_eq!(replay(&p).unwrap(), p);
}

#[test]
fn agent_compensation_reads_task_definition_as_well_as_invalidation_producer() {
    let p = add(
        create(&import()).unwrap(),
        "E1",
        json!([task("T", vec!["parameter:length:value"])]),
    );
    let p = add(
        p,
        "E2",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
    );
    let p = add(
        p,
        "E3",
        json!([{"kind":"set_note","note_id":"temporary","text":"Temporary note"}]),
    );
    let plan = preview_undo(&p, &json!({"expected_revision":3,"target_event_id":"E3"})).unwrap();
    let p = commit_undo(&p,&json!({"event_id":"agent-undo","expected_revision":3,"target_event_id":"E3","origin":{"kind":"agent","instruction":"Discard temporary note using the current context","source_ref":"local-model"},"preview":plan})).unwrap();
    assert_eq!(p["events"][3]["decision_reads"]["task:T"], "E2");
    assert_eq!(
        preview_undo(&p, &json!({"expected_revision":4,"target_event_id":"E1"}))
            .unwrap_err()
            .code,
        "COMPENSATION_DEPENDENCY"
    );
    assert_eq!(replay(&p).unwrap(), p);
}

#[test]
fn legacy_semantic_refusals_use_typed_compatibility_code() {
    let operation =
        json!({"kind":"set_parameter","parameter_id":"length","value":10.0,"unit":"mm"});
    let mut duplicate = legacy_add(create(&import()).unwrap(), "redundant", json!([operation]));
    duplicate["executor_version"] = json!(1);
    duplicate["events"][0]["request"]["operations"] = json!([operation, operation]);
    duplicate["events"][0]["effects"]["reads"] = json!({});
    let error = replay(&duplicate).unwrap_err();
    assert_eq!(error.code, "LEGACY_EXECUTOR_INCOMPATIBLE");
    assert!(error.message.contains("DUPLICATE_WRITE"));
    assert_eq!(error.related_ids, vec!["redundant"]);

    let p = legacy_add(
        create(&import()).unwrap(),
        "T",
        json!([task("T", vec!["parameter:length:value"])]),
    );
    let mut cycle = legacy_add(p, "T2", json!([task("T2", vec!["task:T"])]));
    let r = request(&cycle, "cycle", json!([task("T", vec!["task:T2"])]));
    cycle["executor_version"] = json!(1);
    cycle["events"].as_array_mut().unwrap().push(json!({"kind":"transaction","revision":3,"request":r,"effects":{"reads":{"task:T2":"T2"},"writes":["task:T"],"previous_writers":{"task:T":"T"},"dependencies":["T2"],"physical":false,"invalidated_tasks":["T2"]}}));
    let error = replay(&cycle).unwrap_err();
    assert_eq!(error.code, "LEGACY_EXECUTOR_INCOMPATIBLE");
    assert!(error.message.contains("TASK_DEPENDENCY_CYCLE"));

    let p = legacy_add(
        create(&import()).unwrap(),
        "E1",
        json!([task("T", vec!["parameter:length:value"])]),
    );
    let p = legacy_add(
        p,
        "E2",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
    );
    let p = legacy_add(p, "E3", json!([task("T2", vec!["task:T"])]));
    let mut old_plan = undo(&p, "E1", "undo-E1").unwrap();
    old_plan["executor_version"] = json!(1);
    old_plan["events"][3]["request"]["preview"]["removed_event_ids"] = json!(["E1"]);
    let error = replay(&old_plan).unwrap_err();
    assert_eq!(error.code, "LEGACY_EXECUTOR_INCOMPATIBLE");
    assert!(error.message.contains("UNDO_PREVIEW_MISMATCH"));
}

#[test]
fn legacy_structural_corruption_is_not_classified_as_executor_compatibility() {
    let mut p = legacy_add(
        create(&import()).unwrap(),
        "A",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
    );
    p["executor_version"] = json!(1);
    let mut bad = p.clone();
    bad["events"][0]["unknown"] = json!(true);
    assert_eq!(replay(&bad).unwrap_err().code, "INVALID_SCHEMA");
    let mut bad = p.clone();
    bad["events"][0]["request"]["expected_revision"] = json!(1);
    assert_eq!(replay(&bad).unwrap_err().code, "JOURNAL_REPLAY_MISMATCH");
    let mut bad = p.clone();
    bad["events"][0]["revision"] = json!(2);
    assert_eq!(replay(&bad).unwrap_err().code, "JOURNAL_REPLAY_MISMATCH");
    let mut bad = p.clone();
    bad["events"]
        .as_array_mut()
        .unwrap()
        .push(p["events"][0].clone());
    assert_eq!(replay(&bad).unwrap_err().code, "DUPLICATE_IDENTITY");
    let mut bad = p;
    bad["genesis"]["parameters"][0]["max"] = json!(5.0);
    assert_eq!(replay(&bad).unwrap_err().code, "PARAMETER_BOUNDS");
}

#[test]
fn body_bound_parameter_edit_projects_binding_outcome_and_undo() {
    // RT-007 D1: executors 3+ write body:<id>:binding when a bound parameter
    // changes; the prepared projection must give it a deterministic value.
    let mut session = ReplaySession::from_import(&import()).unwrap();
    let p = session.project_value().unwrap();
    let bind = request(
        &p,
        "bind",
        json!([{"kind":"set_semantics","target":{"kind":"body","id":"patch"},"role":"radiator","aliases":["feed patch"],"parameter_bindings":{"position_x":"length"}}]),
    );
    let event = session.prepare_transaction(&bind).unwrap().unwrap();
    session.prepared_projection(&event).unwrap();
    session.append_event(&event).unwrap();
    let p = session.project_value().unwrap();
    let edit = request(
        &p,
        "move",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
    );
    let event = session.prepare_transaction(&edit).unwrap().unwrap();
    assert!(
        event["effects"]["writes"]
            .as_array()
            .unwrap()
            .contains(&json!("body:patch:binding"))
    );
    let outcome = session.prepared_projection(&event).unwrap();
    let expected = json!({"native_name":"Patch","parameter_bindings":{"position_x":{"parameter_id":"length","resolved":{"value":12.0,"unit":"mm"}}}});
    assert_eq!(
        outcome["resources"]["body:patch:binding"],
        json!({"present":true,"producer":"move","value":expected})
    );
    // Deterministic: the same event projects byte-identically.
    assert_eq!(session.prepared_projection(&event).unwrap(), outcome);
    session.append_event(&event).unwrap();
    // A restart from the retained project yields the same post-state.
    let restarted = ReplaySession::from_project(&session.project_value().unwrap()).unwrap();
    assert_eq!(
        restarted.snapshot_value().unwrap(),
        session.snapshot_value().unwrap()
    );
    let plan = session
        .preview_undo(&json!({"expected_revision":2,"target_event_id":"move"}))
        .unwrap();
    let r = json!({"event_id":"undo-move","expected_revision":2,"target_event_id":"move","origin":{"kind":"user","instruction":"Undo move","source_ref":"message-undo"},"preview":plan});
    let event = session.prepare_undo(&r).unwrap().unwrap();
    let outcome = session.prepared_projection(&event).unwrap();
    assert_eq!(
        outcome["resources"]["body:patch:binding"]["value"]["parameter_bindings"]["position_x"]["resolved"]
            ["value"],
        10.0
    );
    session.append_event(&event).unwrap();
}
