use super::*;

fn project() -> Value {
    create(&json!({"schema":"metaclaw.designer-import/1","project_id":"intent-fixture","title":"Imported fixture",
        "binding":{"source_path":"C:/source.aedt","project_name":"source","design_name":"HFSS","native_version":"2024.2","evidence_path":"C:/import.json","coverage":"native_parameter_material_readback","baseline_facts_path":"C:/native.json","source_revision":"import-1"},
        "parameters":[{"id":"length","native_name":"L","value":10.,"unit":"mm","min":1.,"max":100.},
            {"id":"width","native_name":"W","value":5.,"unit":"mm","min":1.,"max":50.},
            {"id":"x","native_name":"X","value":0.,"unit":"mm","min":-100.,"max":100.},
            {"id":"ratio","native_name":"ratio","value":2.,"unit":"1","min":1.,"max":4.}],
        "materials":[{"id":"copper","native_name":"copper"},
            {"id":"substrate","native_name":"FR4","editable_scalar":true,"properties":{"relative_permittivity":4.4,"conductivity_s_m":0.,"loss_tangent":0.02}}],
        "bodies":[{"id":"patch","native_name":"Patch","material_id":"copper"},{"id":"board","native_name":"Board","material_id":"substrate"}]})).unwrap()
}
fn transaction(p: &Value, id: &str, operations: Value, reads: Value) -> Value {
    json!({"event_id":id,"expected_revision":p["events"].as_array().unwrap().len(),
        "origin":{"kind":"user","instruction":"Explicit user intent","source_ref":"test"},"decision_reads":reads,"operations":operations})
}
fn apply(p: &Value, id: &str, ops: Value) -> Value {
    transact(p, &transaction(p, id, ops, json!([]))).unwrap()
}
fn bind(kind: &str, id: &str, role: &str, maps: Value) -> Value {
    json!({"kind":"set_semantics","target":{"kind":kind,"id":id},"role":role,"aliases":[],"parameter_bindings":maps})
}
fn intent(p: &Value, ops: Value, selected: Value) -> Result<Value> {
    compile_intent(
        &snapshot(p)?,
        &json!({"schema":"metaclaw.designer-intent/1",
        "expected_revision":p["events"].as_array().unwrap().len(),"operations":ops}),
        &selected,
    )
}
fn numeric(target: Value, property: Value, mode: &str, value: f64, unit: &str) -> Value {
    json!({"kind":"set_numeric","target":target,"property":property,"mode":mode,"value":value,"unit":unit})
}
fn exact(kind: &str, id: &str) -> Value {
    json!({"kind":"exact","entity":{"kind":kind,"id":id}})
}
fn commit_compiled(p: &Value, id: &str, result: &Value) -> Value {
    transact(
        p,
        &transaction(
            p,
            id,
            result["operations"].clone(),
            result["decision_reads"].clone(),
        ),
    )
    .unwrap()
}
fn undo(p: &Value, target: &str, id: &str) -> Value {
    let preview=preview_undo(p,&json!({"expected_revision":p["events"].as_array().unwrap().len(),"target_event_id":target})).unwrap();
    commit_undo(p,&json!({"event_id":id,"expected_revision":preview["expected_revision"],"target_event_id":target,
        "origin":{"kind":"user","instruction":"Undo with dependent work","source_ref":"test"},"preview":preview})).unwrap()
}

#[test]
fn semantics_are_typed_canonical_nonphysical_and_durable_outcomes() {
    let p = project();
    assert!(snapshot(&p).unwrap().get("semantic_bindings").is_none());
    let op = json!({"kind":"set_semantics","target":{"kind":"body","id":"board"},"role":" Substrate ","aliases":["PCB","board core"],"parameter_bindings":{"thickness":"width","position_x":"x"}});
    let request = transaction(&p, "semantics", json!([op]), json!([]));
    let mut session = ReplaySession::from_project(&p).unwrap();
    let event = session.prepare_transaction(&request).unwrap().unwrap();
    let outcome = session.prepared_projection(&event).unwrap();
    assert_eq!(outcome["physical_revision"], 0);
    assert_eq!(
        outcome["resources"]["semantics:body:board"]["value"]["role"],
        "substrate"
    );
    session.append_event(&event).unwrap();
    let p = session.project_value().unwrap();
    let s = snapshot(&p).unwrap();
    assert_eq!(
        s["semantic_bindings"][0]["aliases"],
        json!(["board core", "pcb"])
    );
    assert_eq!(s["bodies"][1]["native_name"], "Board");
    assert_eq!(p["events"][0]["effects"]["physical"], false);
    assert_eq!(replay(&p).unwrap(), p);
}

#[test]
fn semantics_require_explicit_operator_and_admitted_length_mapping() {
    let p = project();
    for origin in ["agent", "rule"] {
        let mut request = transaction(
            &p,
            "no",
            json!([bind("body", "board", "substrate", json!({}))]),
            json!([]),
        );
        request["origin"]["kind"] = json!(origin);
        assert_eq!(
            transact(&p, &request).unwrap_err().code,
            "SEMANTICS_AUTHORITY"
        );
    }
    for (op, code) in [
        (
            bind("material", "copper", "metal", json!({"length":"length"})),
            "SEMANTICS_BINDING_KIND",
        ),
        (
            bind("body", "board", "substrate", json!({"radius":"length"})),
            "UNSUPPORTED_BODY_PROPERTY",
        ),
        (
            bind("body", "board", "substrate", json!({"thickness":"ratio"})),
            "UNIT_DIMENSION_MISMATCH",
        ),
        (
            bind("body", "board", "substrate", json!({"width":"missing"})),
            "UNKNOWN_PARAMETER",
        ),
    ] {
        assert_eq!(
            transact(&p, &transaction(&p, "bad", json!([op]), json!([])))
                .unwrap_err()
                .code,
            code
        );
    }
}

#[test]
fn selected_body_resolves_only_explicit_parameter_binding_and_percent_unit() {
    let p = apply(
        &project(),
        "binding",
        json!([bind(
            "body",
            "board",
            "substrate",
            json!({"thickness":"width"})
        )]),
    );
    let target = json!({"kind":"selected","entity_kind":"body"});
    let selection = json!([{"kind":"body","id":"board"}]);
    let resolved = intent(
        &p,
        json!([numeric(
            target.clone(),
            json!("thickness"),
            "percent",
            10.,
            "%"
        )]),
        selection.clone(),
    )
    .unwrap();
    assert_eq!(resolved["status"], "ready");
    assert_eq!(
        resolved["operations"][0],
        json!({"kind":"set_parameter","parameter_id":"width","value":5.5,"unit":"mm"})
    );
    assert_eq!(resolved["resolved"][0]["before"]["value"], 5.);
    assert_eq!(resolved["resolved"][0]["after"]["value"], 5.5);
    assert!(
        resolved["decision_reads"]
            .as_array()
            .unwrap()
            .contains(&json!("semantics:body:board"))
    );
    let next = commit_compiled(&p, "edit", &resolved);
    assert_eq!(
        next["events"][1]["effects"]["dependencies"],
        json!(["binding"])
    );
    assert_eq!(
        intent(
            &p,
            json!([numeric(target, json!("thickness"), "percent", 10., "1")]),
            selection
        )
        .unwrap_err()
        .code,
        "PERCENT_UNIT_REQUIRED"
    );
}

#[test]
fn ambiguity_or_missing_binding_returns_atomic_clarification() {
    let p = apply(
        &project(),
        "names",
        json!([
            bind("body", "board", "substrate", json!({})),
            bind("body", "patch", "substrate", json!({}))
        ]),
    );
    let result = intent(
        &p,
        json!([
            numeric(exact("parameter", "length"), Value::Null, "set", 12., "mm"),
            numeric(
                json!({"kind":"semantic","entity_kind":"body","name":"SUBSTRATE"}),
                json!("thickness"),
                "set",
                1.,
                "mm"
            )
        ]),
        json!([]),
    )
    .unwrap();
    assert_eq!(result["status"], "clarification");
    assert_eq!(result["operations"], json!([]));
    assert_eq!(result["resolved"], json!([]));
    assert_eq!(result["clarifications"][0]["code"], "TARGET_AMBIGUOUS");
    assert_eq!(
        result["clarifications"][0]["candidates"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let missing = intent(
        &p,
        json!([numeric(
            exact("body", "board"),
            json!("thickness"),
            "set",
            1.,
            "mm"
        )]),
        json!([]),
    )
    .unwrap();
    assert_eq!(
        missing["clarifications"][0]["code"],
        "BODY_PARAMETER_BINDING_REQUIRED"
    );
}

#[test]
fn numeric_units_bounds_material_laws_and_assignment_use_existing_operations() {
    let p = project();
    let result=intent(&p,json!([numeric(exact("parameter","length"),Value::Null,"add",1000.,"um"),
        numeric(exact("material","substrate"),json!("relative_permittivity"),"percent",-50.,"%"),
        {"kind":"assign_material","target":exact("body","patch"),"material":exact("material","substrate")}]),json!([])).unwrap();
    let next = commit_compiled(&p, "edit", &result);
    let s = snapshot(&next).unwrap();
    assert_eq!(s["parameters"][0]["value"], 11.);
    assert_eq!(
        s["materials"][1]["properties"]["relative_permittivity"],
        2.2
    );
    assert_eq!(s["bodies"][0]["material_id"], "substrate");
    for (target, property, value, unit, code) in [
        (
            exact("parameter", "length"),
            Value::Null,
            2.,
            "1",
            "UNIT_DIMENSION_MISMATCH",
        ),
        (
            exact("parameter", "length"),
            Value::Null,
            101.,
            "mm",
            "PARAMETER_BOUNDS",
        ),
        (
            exact("material", "substrate"),
            json!("loss_tangent"),
            2.,
            "1",
            "MATERIAL_PROPERTY_BOUNDS",
        ),
        (
            exact("material", "copper"),
            json!("conductivity_s_m"),
            2.,
            "S/m",
            "MATERIAL_READ_ONLY",
        ),
    ] {
        assert_eq!(
            intent(
                &p,
                json!([numeric(target, property, "set", value, unit)]),
                json!([])
            )
            .unwrap_err()
            .code,
            code
        );
    }
}

#[test]
fn selection_revision_and_closed_intent_schema_are_strict() {
    let p = project();
    let s = snapshot(&p).unwrap();
    let request = json!({"schema":"metaclaw.designer-intent/1","expected_revision":1,"operations":[numeric(exact("parameter","length"),Value::Null,"set",12.,"mm")]});
    assert_eq!(
        compile_intent(&s, &request, &json!([])).unwrap_err().code,
        "REVISION_CONFLICT"
    );
    let mut request = request;
    request["expected_revision"] = json!(0);
    request["extra"] = json!(true);
    assert_eq!(
        compile_intent(&s, &request, &json!([])).unwrap_err().code,
        "INVALID_SCHEMA"
    );
    for (selection, code) in [
        (json!([{"kind":"body","id":"length"}]), "UNKNOWN_ENTITY"),
        (
            json!([{"kind":"body","id":"board"},{"kind":"body","id":"board"}]),
            "DUPLICATE_SELECTION",
        ),
    ] {
        let snapshot: Snapshot = decode(&s).unwrap();
        let selected: Vec<EntityRef> = decode(&selection).unwrap();
        assert_eq!(
            intent::validate_selection(&snapshot, &selected)
                .unwrap_err()
                .code,
            code
        );
    }
}

#[test]
fn semantic_undo_closes_dependent_numeric_work_but_preserves_independent_note() {
    let p = apply(
        &project(),
        "binding",
        json!([bind("body", "board", "substrate", json!({"width":"width"}))]),
    );
    let resolved = intent(
        &p,
        json!([numeric(
            exact("body", "board"),
            json!("width"),
            "add",
            1.,
            "mm"
        )]),
        json!([]),
    )
    .unwrap();
    let p = commit_compiled(&p, "numeric", &resolved);
    let p = apply(
        &p,
        "note",
        json!([{"kind":"set_note","note_id":"independent","text":"Keep this note"}]),
    );
    let p = undo(&p, "binding", "undo-binding");
    let s = snapshot(&p).unwrap();
    assert!(s.get("semantic_bindings").is_none());
    assert_eq!(s["parameters"][1]["value"], 5.);
    assert_eq!(s["notes"]["independent"], "Keep this note");
    assert_eq!(replay(&p).unwrap(), p);
}

#[test]
fn independent_semantics_undo_is_nonphysical_and_has_null_removed_outcome() {
    let p = apply(
        &project(),
        "board",
        json!([bind("body", "board", "substrate", json!({}))]),
    );
    let p = apply(
        &p,
        "patch",
        json!([bind("body", "patch", "radiator", json!({}))]),
    );
    let p = undo(&p, "board", "undo-board");
    let s = snapshot(&p).unwrap();
    assert_eq!(s["physical_revision"], 0);
    assert_eq!(s["semantic_bindings"].as_array().unwrap().len(), 1);
    assert_eq!(s["semantic_bindings"][0]["target"]["id"], "patch");
    assert_eq!(replay(&p).unwrap(), p);
}

#[test]
fn cleared_alias_is_a_causal_negative_fact_for_semantic_resolution() {
    let p = apply(
        &project(),
        "length-role",
        json!([bind("parameter", "length", "size", json!({}))]),
    );
    let p = apply(
        &p,
        "width-role",
        json!([bind("parameter", "width", "size", json!({}))]),
    );
    let p = apply(
        &p,
        "clear-width",
        json!([bind("parameter", "width", "", json!({}))]),
    );
    let resolved = intent(
        &p,
        json!([numeric(
            json!({"kind":"semantic","entity_kind":"parameter","name":"size"}),
            Value::Null,
            "add",
            1.,
            "mm"
        )]),
        json!([]),
    )
    .unwrap();
    assert!(
        resolved["decision_reads"]
            .as_array()
            .unwrap()
            .contains(&json!("semantics:parameter:width"))
    );
    let p = commit_compiled(&p, "edit", &resolved);
    let p = undo(&p, "clear-width", "restore-width");
    assert_eq!(snapshot(&p).unwrap()["parameters"][0]["value"], 10.);
    assert_eq!(
        snapshot(&p).unwrap()["semantic_bindings"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(replay(&p).unwrap(), p);
}

#[test]
fn old_v2_event_bytes_replay_without_new_resources_and_v1_remains_readonly() {
    let mut old = project();
    old["events"] = json!([{"kind":"transaction","revision":1,"request":transaction(&old,"old-edit",
        json!([{"kind":"set_parameter","parameter_id":"length","value":12.,"unit":"mm"}]),json!([])),
        "effects":{"reads":{"parameter:length:binding":null},"writes":["parameter:length:value"],
        "previous_writers":{"parameter:length:value":null},"dependencies":[],"physical":true,"invalidated_tasks":[]}}]);
    assert_eq!(replay(&old).unwrap(), old);
    assert!(snapshot(&old).unwrap().get("semantic_bindings").is_none());
    let new = apply(
        &old,
        "metadata",
        json!([bind("body", "board", "substrate", json!({}))]),
    );
    assert_eq!(new["events"][0], old["events"][0]);
    old["executor_version"] = json!(1);
    assert_eq!(replay(&old).unwrap(), old);
    assert_eq!(
        transact(
            &old,
            &transaction(
                &old,
                "no",
                json!([bind("body", "board", "x", json!({}))]),
                json!([])
            )
        )
        .unwrap_err()
        .code,
        "LEGACY_EXECUTOR_READ_ONLY"
    );
}

#[test]
fn compiler1_literal_ready_and_clarification_outputs_remain_frozen() {
    let p = project();
    let s = snapshot(&p).unwrap();
    let request = json!({"schema":"metaclaw.designer-intent/1","expected_revision":0,
        "operations":[numeric(exact("parameter","length"),Value::Null,"set",12.,"mm")]});
    // Literal schema1 output, not derived through the current compiler.
    let old = json!({"schema":"metaclaw.designer-resolved-intent/1","project_id":"intent-fixture",
        "expected_revision":0,"status":"ready",
        "operations":[{"kind":"set_parameter","parameter_id":"length","value":12.,"unit":"mm"}],
        "resolved":[{"target":{"kind":"parameter","id":"length"},"property":"value",
            "before":{"parameter_id":"length","value":10.,"unit":"mm"},
            "after":{"parameter_id":"length","value":12.,"unit":"mm"},
            "description":"parameter length value: 10 mm -> 12 mm (parameter length)",
            "reads":["parameter:length:binding","parameter:length:value"],
            "affected_resources":["parameter:length:value"]}],
        "decision_reads":["parameter:length:binding","parameter:length:value"],
        "affected_resources":["parameter:length:value"],"clarifications":[]});
    assert_eq!(
        compile_intent_versioned(&s, &request, &json!([]), 1).unwrap(),
        old
    );
    let mut compiler2 = old.clone();
    compiler2["compiler_version"] = json!(2);
    compiler2["impact_scope"] = json!("declared_bindings_only");
    assert_eq!(
        serde_json::to_vec(&compile_intent_versioned(&s, &request, &json!([]), 2).unwrap())
            .unwrap(),
        serde_json::to_vec(&compiler2).unwrap()
    );
    let missing = json!({"schema":"metaclaw.designer-intent/1","expected_revision":0,
        "operations":[numeric(json!({"kind":"semantic","entity_kind":"body","name":"missing"}),json!("width"),"set",12.,"mm")]});
    let old_missing = json!({"schema":"metaclaw.designer-resolved-intent/1","project_id":"intent-fixture",
        "expected_revision":0,"status":"clarification","operations":[],"resolved":[],"decision_reads":[],"affected_resources":[],
        "clarifications":[{"operation_index":0,"code":"TARGET_NOT_FOUND",
            "message":"No admitted entity matches this exact target, selection or semantic binding. Select or name one entity explicitly.","candidates":[]}]});
    assert_eq!(
        compile_intent_versioned(&s, &missing, &json!([]), 1).unwrap(),
        old_missing
    );
    let mut compiler2_missing = old_missing;
    compiler2_missing["compiler_version"] = json!(2);
    compiler2_missing["impact_scope"] = json!("declared_bindings_only");
    assert_eq!(
        compile_intent_versioned(&s, &missing, &json!([]), 2).unwrap(),
        compiler2_missing
    );
    assert_eq!(
        compile_intent(&s, &request, &json!([])).unwrap()["compiler_version"],
        3
    );
    assert_eq!(
        compile_intent_versioned(&s, &request, &json!([]), 99)
            .unwrap_err()
            .code,
        "UNSUPPORTED_COMPILER"
    );
}

#[test]
fn compiler3_set_and_relative_add_use_exact_ratios_without_relaxing_bounds() {
    let mut genesis = project()["genesis"].clone();
    genesis["parameters"][0] = json!({"id":"length","native_name":"L","value":1_000.,"unit":"um","min":-8_000.,"max":8_000.});
    let p = create(&genesis).unwrap();
    let s = snapshot(&p).unwrap();
    for (mode, operand, expected) in [
        ("set", 8., 8_000.),
        ("add", 7., 8_000.),
        ("set", -8., -8_000.),
        ("add", -9., -8_000.),
    ] {
        let request = json!({"schema":"metaclaw.designer-intent/1","expected_revision":0,
            "operations":[numeric(exact("parameter","length"),Value::Null,mode,operand,"mm")]});
        let compiled = compile_intent(&s, &request, &json!([])).unwrap();
        assert_eq!(compiled["compiler_version"], 3);
        assert_eq!(compiled["operations"][0]["value"], expected);
        assert_eq!(compiled["resolved"][0]["after"]["value"], expected);
        let committed = commit_compiled(&p, "bound", &compiled);
        assert_eq!(
            snapshot(&committed).unwrap()["parameters"][0]["value"],
            expected
        );
        assert_eq!(replay(&committed).unwrap(), committed);
    }
    let formerly_refused = json!({"schema":"metaclaw.designer-intent/1","expected_revision":0,
        "operations":[numeric(exact("parameter","length"),Value::Null,"set",8.,"mm")]});
    for historical in [1, 2] {
        assert_eq!(
            compile_intent_versioned(&s, &formerly_refused, &json!([]), historical)
                .unwrap_err()
                .code,
            "PARAMETER_BOUNDS"
        );
    }
    for (mode, operand) in [
        ("set", f64::from_bits(8f64.to_bits() + 1)),
        ("add", f64::from_bits(7f64.to_bits() + 1)),
    ] {
        let outside = json!({"schema":"metaclaw.designer-intent/1","expected_revision":0,
            "operations":[numeric(exact("parameter","length"),Value::Null,mode,operand,"mm")]});
        assert_eq!(
            compile_intent(&s, &outside, &json!([])).unwrap_err().code,
            "PARAMETER_BOUNDS"
        );
    }
    let same = json!({"schema":"metaclaw.designer-intent/1","expected_revision":0,
        "operations":[numeric(exact("parameter","length"),Value::Null,"percent",25.,"%")]});
    let mut historical = compile_intent_versioned(&s, &same, &json!([]), 2).unwrap();
    historical["compiler_version"] = json!(3);
    assert_eq!(compile_intent(&s, &same, &json!([])).unwrap(), historical);
    assert_eq!(
        capabilities()["intent"]["supported_compiler_versions"],
        json!([1, 2, 3])
    );
    assert_eq!(capabilities()["intent"]["transaction_execution_version"], 4);
}

#[test]
fn literal_legacy_agent_event_replays_without_adding_initial_facts() {
    let mut old = project();
    old["events"] = json!([{"kind":"transaction","revision":1,
        "request":{"event_id":"legacy-agent","expected_revision":0,
            "origin":{"kind":"agent","instruction":"Set L to12mm","source_ref":"retained-model"},"decision_reads":[],
            "operations":[{"kind":"set_parameter","parameter_id":"length","value":12.,"unit":"mm"}]},
        "effects":{"reads":{"project:binding":null,"project:brief":null,
            "parameter:length:binding":null,"parameter:length:value":null,"parameter:width:binding":null,"parameter:width:value":null,
            "parameter:x:binding":null,"parameter:x:value":null,"parameter:ratio:binding":null,"parameter:ratio:value":null,
            "material:copper:binding":null,"material:copper:properties":null,"material:substrate:binding":null,"material:substrate:properties":null,
            "body:patch:binding":null,"body:patch:label":null,"body:patch:material":null,
            "body:board:binding":null,"body:board:label":null,"body:board:material":null},
            "writes":["parameter:length:value"],"previous_writers":{"parameter:length:value":null},"dependencies":[],"physical":true,"invalidated_tasks":[]}}]);
    assert_eq!(replay(&old).unwrap(), old);
    let next = apply(
        &old,
        "new-metadata",
        json!([bind("body", "board", "board", json!({}))]),
    );
    assert_eq!(next["events"][0], old["events"][0]);
    assert_eq!(next["events"][1]["execution_version"], 4);
    assert_eq!(replay(&next).unwrap(), next);
    let mut unknown = next;
    unknown["events"][1]["execution_version"] = json!(999);
    assert_eq!(replay(&unknown).unwrap_err().code, "UNSUPPORTED_EXECUTOR");
}

#[test]
fn duplicate_semantics_refuses_before_noop_but_legacy_event_order_replays() {
    let p = apply(
        &project(),
        "prior",
        json!([bind("body", "board", "substrate", json!({}))]),
    );
    let ops = json!([
        bind("body", "board", "a", json!({})),
        bind("body", "board", "substrate", json!({}))
    ]);
    let request = transaction(&p, "duplicates", ops, json!([]));
    assert_eq!(transact(&p, &request).unwrap_err().code, "DUPLICATE_WRITE");
    let state: Snapshot = decode(&snapshot(&p).unwrap()).unwrap();
    let typed: Transaction = decode(&request).unwrap();
    assert_eq!(
        engine::apply_versioned(&state, &typed, 3).unwrap_err().code,
        "DUPLICATE_WRITE"
    );
    let (next, effects) = engine::apply_versioned(&state, &typed, 2).unwrap();
    assert_eq!(next.semantic_bindings[0].role, "a");
    let mut legacy = p;
    legacy["events"].as_array_mut().unwrap().push(
        json!({"kind":"transaction","revision":next.revision,"request":request,"effects":effects}),
    );
    assert_eq!(replay(&legacy).unwrap(), legacy);
    let empty = project();
    let request = transaction(
        &empty,
        "set-clear",
        json!([
            bind("body", "board", "a", json!({})),
            bind("body", "board", "", json!({}))
        ]),
        json!([]),
    );
    assert_eq!(
        transact(&empty, &request).unwrap_err().code,
        "DUPLICATE_WRITE"
    );
}

fn shared_project() -> Value {
    let mut genesis = project()["genesis"].clone();
    genesis["bodies"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id":"cover","native_name":"Cover","material_id":"substrate"}));
    genesis["materials"].as_array_mut().unwrap().push(
        json!({"id":"independent","native_name":"Independent","editable_scalar":true,
        "properties":{"relative_permittivity":2.,"conductivity_s_m":0.,"loss_tangent":0.}}),
    );
    create(&genesis).unwrap()
}

fn checked_task(id: &str, key: &str) -> Value {
    json!({"kind":"put_task","task":{"id":id,"title":id,"goal":"Retain a reviewed source dependency","status":"completed",
        "execution_completed":true,"goal_achieved":true,"acceptance":["Explicit fixture assessment"],"depends_on":[key],
        "next_action":"Review if dependent source changes","evidence":["fixture:assessment"]}})
}

#[test]
fn shared_material_impacts_invalidate_users_and_undo_preserves_independent_work() {
    let p = apply(
        &shared_project(),
        "tasks",
        json!([
            checked_task("board-task", "body:board:material"),
            checked_task("cover-task", "body:cover:material"),
            checked_task("patch-task", "body:patch:material")
        ]),
    );
    let result = intent(
        &p,
        json!([numeric(
            exact("material", "substrate"),
            json!("relative_permittivity"),
            "percent",
            -50.,
            "%"
        )]),
        json!([]),
    )
    .unwrap();
    assert_eq!(result["impact_scope"], "declared_bindings_only");
    assert_eq!(
        result["resolved"][0]["impacts"],
        json!([
        {"body":{"kind":"body","id":"board"},"property":"relative_permittivity","basis":"shared_material_assignment","material_id":"substrate"},
        {"body":{"kind":"body","id":"cover"},"property":"relative_permittivity","basis":"shared_material_assignment","material_id":"substrate"}])
    );
    assert!(
        result["affected_resources"]
            .as_array()
            .unwrap()
            .contains(&json!("body:cover:material"))
    );
    let p = commit_compiled(&p, "A-material", &result);
    let s = snapshot(&p).unwrap();
    for task in s["tasks"].as_array().unwrap() {
        assert_eq!(
            task["task"]["status"],
            if task["task"]["id"] == "patch-task" {
                "completed"
            } else {
                "needs_review"
            }
        );
    }
    let p = apply(
        &p,
        "B-independent-note",
        json!([{"kind":"set_note","note_id":"keep","text":"Keep B"}]),
    );
    let p = apply(
        &p,
        "C-independent-material",
        json!([{"kind":"set_material_property","material_id":"independent","property":"relative_permittivity","value":2.5}]),
    );
    let p=transact(&p,&transaction(&p,"D-dependent",json!([{"kind":"set_note","note_id":"dependent","text":"Uses effective body material"}]),json!(["body:cover:material"]))).unwrap();
    let plan = preview_undo(
        &p,
        &json!({"expected_revision":4,"target_event_id":"A-material"}),
    );
    // There are five source events; stale revision must still refuse.
    assert_eq!(plan.unwrap_err().code, "REVISION_CONFLICT");
    let plan = preview_undo(
        &p,
        &json!({"expected_revision":5,"target_event_id":"A-material"}),
    )
    .unwrap();
    assert_eq!(
        plan["removed_event_ids"],
        json!(["A-material", "D-dependent"])
    );
    let restored = undo(&p, "A-material", "undo-A");
    let s = snapshot(&restored).unwrap();
    assert_eq!(s["notes"]["keep"], "Keep B");
    assert!(s["notes"].get("dependent").is_none());
    assert_eq!(
        s["materials"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == "independent")
            .unwrap()["properties"]["relative_permittivity"],
        2.5
    );
    assert_eq!(replay(&restored).unwrap(), restored);
}

#[test]
fn shared_parameter_impacts_use_only_explicit_mappings_and_keep_unrelated_metadata() {
    let p = apply(
        &shared_project(),
        "mappings",
        json!([
            bind("body", "board", "board", json!({"length":"length"})),
            bind("body", "cover", "cover", json!({"width":"length"}))
        ]),
    );
    let p = apply(
        &p,
        "tasks",
        json!([
            checked_task("board-task", "body:board:binding"),
            checked_task("cover-task", "body:cover:binding"),
            checked_task("patch-task", "body:patch:binding")
        ]),
    );
    let result = intent(
        &p,
        json!([numeric(
            exact("parameter", "length"),
            Value::Null,
            "add",
            1.,
            "mm"
        )]),
        json!([]),
    )
    .unwrap();
    assert_eq!(
        result["resolved"][0]["impacts"],
        json!([
        {"body":{"kind":"body","id":"board"},"property":"length","basis":"explicit_parameter_binding","parameter_id":"length"},
        {"body":{"kind":"body","id":"cover"},"property":"width","basis":"explicit_parameter_binding","parameter_id":"length"}])
    );
    let p = commit_compiled(&p, "A-parameter", &result);
    let s = snapshot(&p).unwrap();
    for task in s["tasks"].as_array().unwrap() {
        assert_eq!(
            task["task"]["status"],
            if task["task"]["id"] == "patch-task" {
                "completed"
            } else {
                "needs_review"
            }
        );
    }
    let p = apply(
        &p,
        "B-unrelated-metadata",
        json!([bind("body", "patch", "patch", json!({"position_x":"x"}))]),
    );
    let p = apply(
        &p,
        "C-independent-note",
        json!([{"kind":"set_note","note_id":"keep","text":"Keep C"}]),
    );
    let p=transact(&p,&transaction(&p,"D-dependent",json!([{"kind":"set_note","note_id":"dependent","text":"Uses shared declared geometry"}]),json!(["body:cover:binding"]))).unwrap();
    let plan = preview_undo(
        &p,
        &json!({"expected_revision":6,"target_event_id":"A-parameter"}),
    )
    .unwrap();
    assert_eq!(
        plan["removed_event_ids"],
        json!(["A-parameter", "D-dependent"])
    );
    let restored = undo(&p, "A-parameter", "undo-A");
    let s = snapshot(&restored).unwrap();
    assert_eq!(s["notes"]["keep"], "Keep C");
    assert_eq!(s["semantic_bindings"].as_array().unwrap().len(), 3);
    assert_eq!(replay(&restored).unwrap(), restored);
}

/// RT-007 Fable review closure: the review card shows every declared shared
/// user, each resolved change lists exactly its own writes, compiler 1 output
/// stays frozen without impacts, and unknown compiler versions are refused.
#[test]
fn shared_impact_review_text_and_versioned_replay_are_pinned() {
    let request = |p: &Value, ops: Value| {
        json!({"schema":"metaclaw.designer-intent/1",
            "expected_revision":p["events"].as_array().unwrap().len(),"operations":ops})
    };
    let p = shared_project();
    let ops = json!([numeric(
        exact("material", "substrate"),
        json!("relative_permittivity"),
        "percent",
        -50.,
        "%"
    )]);
    let current = intent(&p, ops.clone(), json!([])).unwrap();
    assert_eq!(
        current["compiler_version"],
        super::intent::CURRENT_COMPILER_VERSION
    );
    let change = &current["resolved"][0];
    assert_eq!(
        change["description"],
        "material substrate relative_permittivity: 4.4 1 -> 2.2 1 \
         Declared body users: board relative_permittivity, cover relative_permittivity."
    );
    assert_eq!(
        change["affected_resources"],
        json!([
            "body:board:material",
            "body:cover:material",
            "material:substrate:properties"
        ])
    );
    // Deterministic: the same snapshot and intent compile to identical bytes.
    assert_eq!(intent(&p, ops.clone(), json!([])).unwrap(), current);
    let s = snapshot(&p).unwrap();
    let frozen = compile_intent_versioned(&s, &request(&p, ops.clone()), &json!([]), 1).unwrap();
    assert!(frozen.get("compiler_version").is_none());
    assert!(frozen.get("impact_scope").is_none());
    assert!(frozen["resolved"][0].get("impacts").is_none());
    assert_eq!(
        frozen["resolved"][0]["description"],
        "material substrate relative_permittivity: 4.4 1 -> 2.2 1"
    );
    for version in [0, super::intent::CURRENT_COMPILER_VERSION + 1, u32::MAX] {
        assert_eq!(
            compile_intent_versioned(&s, &request(&p, ops.clone()), &json!([]), version)
                .unwrap_err()
                .code,
            "UNSUPPORTED_COMPILER"
        );
    }

    let p = apply(
        &p,
        "mappings",
        json!([
            bind("body", "board", "board", json!({"length":"length"})),
            bind("body", "cover", "cover", json!({"width":"length"}))
        ]),
    );
    let ops = json!([numeric(
        exact("parameter", "length"),
        Value::Null,
        "add",
        1.,
        "mm"
    )]);
    let current = intent(&p, ops.clone(), json!([])).unwrap();
    let change = &current["resolved"][0];
    assert_eq!(
        change["description"],
        "parameter length value: 10 mm -> 11 mm (parameter length) \
         Declared body users: board length, cover width."
    );
    assert_eq!(
        change["affected_resources"],
        json!([
            "body:board:binding",
            "body:cover:binding",
            "parameter:length:value"
        ])
    );
    // Compiler 2 keeps its own retained impact policy rather than being upgraded.
    let s = snapshot(&p).unwrap();
    let compiler2 = compile_intent_versioned(&s, &request(&p, ops), &json!([]), 2).unwrap();
    assert_eq!(compiler2["compiler_version"], 2);
    assert_eq!(compiler2["impact_scope"], "declared_bindings_only");
    assert_eq!(compiler2["resolved"][0]["impacts"], change["impacts"]);
}
