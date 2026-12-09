//! Contract fixtures only: these do not represent native execution or scientific evidence.
use metaclaw_studio::{model::*, view};
use serde_json::{Value, json};

fn job(w: &Workspace, status: &str) -> Value {
    let request = w.request().unwrap();
    let candidate = &request["candidate"];
    let result = json!({"scene_ref":{"id":w.scene["id"],"revision":w.scene["revision"]},"candidate":candidate,"solver":w.solver,
        "frequencies_hz":w.scene["frequencies_hz"],"reference_ohm":50,"s11":[[0.,0.]],"impedance_ohm":[[50.,0.]],
        "evidence":{"native_run_id":"unit-test-fixture-only","execution":"completed"},"resources":{}});
    json!({"id":"1234567890abcdef1234567890abcdef","status":status,"algorithm":"evaluate","scene":w.scene,"solver":w.solver,
        "requested_candidate":candidate,"settings":w.settings,"candidates":if status=="succeeded"{json!([{"candidate":candidate,"result":result,"score":{"value":0.}}])}else{json!([])},
        "best_candidate_id":if status=="succeeded"{json!("initial")}else{Value::Null},"error":null,"progress":{},"resources":{}})
}
fn html(w: &Workspace) -> String {
    view::render(view::View {
        workspace: w,
        busy: false,
        message: "Contract test",
        error: false,
        readiness: None,
        catalog: None,
        object_section: "conductors",
        document: "",
        restore_blocked: false,
        field_view: None,
        field_region: "air_near",
        property_drafts: None,
    })
}

#[test]
fn authoring_seed_is_valid_and_never_contains_fake_outputs() {
    let w = Workspace::default();
    validate_scene(&w.scene).unwrap();
    assert!(w.job.is_none());
    assert!(!html(&w).contains("unit-test-fixture-only"));
    assert!(html(&w).contains("Unsolved input geometry"));
}
#[test]
fn yaml_json_readback_preserves_exact_binary64_coordinates() {
    let mut scene = starter_scene();
    scene["conductors"][0]["bounds_m"][1] = json!(0.0020000000000000005);
    let text = serde_json::to_string(&scene).unwrap();
    assert_eq!(decode(&text).unwrap(), scene);
    let yaml = serde_yaml_ng::to_string(&scene).unwrap();
    assert_eq!(decode(&yaml).unwrap(), scene);
}
#[test]
fn malformed_and_ambiguous_documents_refuse() {
    for text in [
        "a: 1\na: 2",
        "a: .nan",
        "a: !tag 4",
        "---\na: 1\n---\nb: 2",
        "[broken",
        "1: value",
    ] {
        assert!(decode(text).is_err(), "{text}");
    }
}
#[test]
fn unknown_schema_and_fields_refuse() {
    let mut s = starter_scene();
    s["hidden_fallback"] = json!(true);
    assert!(validate_scene(&s).is_err());
    s.as_object_mut().unwrap().remove("hidden_fallback");
    s["schema"] = json!("different");
    assert!(validate_scene(&s).is_err());
}
#[test]
fn port_contact_and_gap_are_checked() {
    let mut s = starter_scene();
    s["ports"][0]["integration_line_m"][0][0] = json!(0.0001);
    assert!(validate_scene(&s).is_err());
    let mut s = starter_scene();
    s["conductors"][0]["bounds_m"][0] = json!(-0.0001);
    assert!(validate_scene(&s).is_err());
}
#[test]
fn mesh_geometry_and_monotonicity_are_checked() {
    let mut s = starter_scene();
    s["mesh"]["axes_m"]["x"][1] = s["mesh"]["axes_m"]["x"][0].clone();
    assert!(validate_scene(&s).is_err());
    let mut s = starter_scene();
    s["conductors"][0]["bounds_m"][1] = json!(0.004);
    assert!(validate_scene(&s).is_err());
}
#[test]
fn material_and_candidate_references_refuse() {
    let mut s = starter_scene();
    s["dielectrics"][0]["material_id"] = json!("absent");
    assert!(validate_scene(&s).is_err());
    let s = starter_scene();
    assert!(validate_candidate(&s, &json!({"id":"initial","conductor_ids":["signal"]})).is_err());
}
#[test]
fn mixed_periodic_boundaries_refuse() {
    let mut s = starter_scene();
    s["boundary"] = json!({"type":"faces","padding_m":0.001,"faces":{"x_low":"periodic","x_high":"pml","y_low":"pml","y_high":"pml","z_low":"pml","z_high":"pml"}});
    assert!(validate_scene(&s).is_err());
}
#[test]
fn valid_completed_result_survives_save_restore() {
    let mut w = Workspace::default();
    let req = w.request().unwrap();
    w.accept_job(job(&w, "succeeded"), &req, None).unwrap();
    w.pane = "results".into();
    let restored = Workspace::restore(&w.persist().unwrap()).unwrap();
    assert_eq!(restored.job, w.job);
    assert!(html(&restored).contains("unit-test-fixture-only"));
}

#[test]
fn saved_result_opens_exact_completed_job_without_replacing_draft() {
    let mut w = Workspace::default();
    let request = w.request().unwrap();
    let finished = job(&w, "succeeded");
    let id = finished["id"].as_str().unwrap().to_owned();
    w.open_saved_result(&id, finished.clone(), &request)
        .unwrap();
    assert_eq!(w.request().unwrap(), request);
    assert_eq!(w.job, Some(finished));
    assert_eq!(w.pane, "results");
    assert!(!w.active() && !w.unknown_submission);
    let restored = Workspace::restore(&w.persist().unwrap()).unwrap();
    assert_eq!(restored.request().unwrap(), request);
    assert_eq!(restored.job, w.job);
}

#[test]
fn saved_result_missing_failed_or_wrong_binding_is_transactionally_refused() {
    let w = Workspace::default();
    let request = w.request().unwrap();
    let good = job(&w, "succeeded");
    let id = good["id"].as_str().unwrap();
    let mut cases = vec![("missing", Value::Null), ("empty", json!({}))];
    for (pointer, value) in [
        ("/status", json!("failed")),
        ("/status", json!("cancelled")),
        ("/status", json!("running")),
        ("/id", json!("abcdef0123456789abcdef0123456789")),
        ("/scene/revision", json!(99)),
        ("/settings/time_steps", json!(1)),
        ("/solver", json!("witwin_maxwell")),
        ("/requested_candidate/id", json!("another-candidate")),
    ] {
        let mut bad = good.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        cases.push((pointer, bad));
    }
    let mut missing_input = good.clone();
    missing_input.as_object_mut().unwrap().remove("settings");
    cases.push(("missing settings", missing_input));
    for (label, bad) in cases {
        let mut candidate = w.clone();
        let before = candidate.persist().unwrap();
        assert!(
            candidate.open_saved_result(id, bad, &request).is_err(),
            "{label}"
        );
        assert_eq!(candidate.persist().unwrap(), before, "{label}");
    }
    for invalid in ["", "../result", "ABCDEF0123456789ABCDEF0123456789"] {
        let mut candidate = w.clone();
        assert!(
            candidate
                .open_saved_result(invalid, good.clone(), &request)
                .is_err()
        );
        assert_eq!(candidate.persist().unwrap(), w.persist().unwrap());
    }
}

#[test]
fn saved_result_cannot_clear_active_unknown_or_metamaterial_ownership() {
    let original = Workspace::default();
    let request = original.request().unwrap();
    let finished = job(&original, "succeeded");
    let id = finished["id"].as_str().unwrap();
    for uncertain in [false, true] {
        let mut w = original.clone();
        if uncertain {
            w.unknown_submission = true;
            w.submitted = Some(request.clone());
        } else {
            w.accept_job(job(&w, "running"), &request, None).unwrap();
        }
        let before = w.persist().unwrap();
        assert!(w.open_saved_result(id, finished.clone(), &request).is_err());
        assert_eq!(w.persist().unwrap(), before);
    }
    let mut mm =
        metaclaw_studio::antenna_presets::seed(metaclaw_studio::antenna_presets::METAMATERIAL)
            .unwrap();
    let request = mm.request().unwrap();
    let before = mm.persist().unwrap();
    assert!(
        mm.open_saved_result(id, finished.clone(), &request)
            .is_err()
    );
    assert_eq!(mm.persist().unwrap(), before);
    mm.pane = "results".into();
    assert!(!html(&mm).contains("data-action=\"open-saved-job\""));
    let mut custom = original;
    assert!(!html(&custom).contains("data-action=\"open-saved-job\""));
    custom.pane = "results".into();
    assert!(html(&custom).contains("data-action=\"open-saved-job\""));
    assert!(html(&custom).contains("aria-label=\"Saved job ID\""));
}

/// Retained native evidence is read only; this test launches no solver.
#[test]
#[ignore = "requires the explicitly supplied retained native MRB JOB.json"]
fn saved_result_retained_native_mrb_admits_exact_draft_and_refuses_changes() {
    let path = std::env::var("METACLAW_SAVED_RESULT_MRB_JOB").unwrap();
    let retained: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut w =
        metaclaw_studio::antenna_presets::seed(metaclaw_studio::antenna_presets::METARAYBAN)
            .unwrap();
    w.settings["field_observer"] =
        metaclaw_studio::antenna_fields::demo_observer(&w.scene).unwrap();
    assert!(
        same_data(&w.scene, &retained["scene"]),
        "Current preset geometry differs"
    );
    assert!(
        same_data(&w.settings, &retained["settings"]),
        "Current preset settings differ"
    );
    assert_eq!(w.solver, retained["solver"]);
    let request = w.request().unwrap();
    let id = retained["id"].as_str().unwrap();
    w.open_saved_result(id, retained.clone(), &request).unwrap();
    assert_eq!(w.request().unwrap(), request);
    assert_eq!(w.job, Some(retained.clone()));
    let rendered = html(&w);
    for required in [
        "data-action=\"open-saved-job\"",
        "data-observer-complete-count=\"3\"",
        "data-field-row-count=\"147\"",
        "data-field-status=\"valid\"",
        "data-rf-samples=\"11\"",
    ] {
        assert!(rendered.contains(required), "{required}");
    }
    assert_eq!(rendered.matches("data-evidence-id=").count(), 49);
    let restored = Workspace::restore(&w.persist().unwrap()).unwrap();
    assert_eq!(restored.job, w.job);
    for change in ["scene", "settings", "in-flight"] {
        let mut changed = w.clone();
        if change == "scene" {
            changed.scene["revision"] = json!(99);
        } else {
            let steps = changed.settings["time_steps"].as_u64().unwrap();
            changed.settings["time_steps"] = json!(steps + 1);
        }
        let submitted = if change == "in-flight" {
            request.clone()
        } else {
            changed.request().unwrap()
        };
        let before = changed.persist().unwrap();
        assert!(
            changed
                .open_saved_result(id, retained.clone(), &submitted)
                .is_err(),
            "{change}"
        );
        assert_eq!(changed.persist().unwrap(), before, "{change}");
    }
}
#[test]
fn recorded_candidate_geometry_preserves_all_objects_and_keeps_model_selection_separate() {
    let mut w =
        metaclaw_studio::antenna_presets::seed(metaclaw_studio::antenna_presets::METAMATERIAL)
            .unwrap();
    let original = w.scene.clone();
    let mut value = job(&w, "succeeded");
    let count = w.scene["frequencies_hz"].as_array().unwrap().len();
    value["candidates"][0]["result"]["s11"] = json!(vec![[0.0, 0.0]; count]);
    value["candidates"][0]["result"]["impedance_ohm"] = json!(vec![[50.0, 0.0]; count]);
    let baseline = view::recorded_geometry(&value).unwrap();
    assert_eq!(baseline.matches("data-geometry-object=").count(), 505);
    assert!(baseline.contains("4 fixed conductors + 0 selected design tiles"));
    let selected = json!({"id":"selected-edit","conductor_ids":["front:3:1"]});
    value["requested_candidate"] = selected.clone();
    value["best_candidate_id"] = json!("selected-edit");
    value["candidates"][0]["candidate"] = selected.clone();
    value["candidates"][0]["result"]["candidate"] = selected;
    let drawn = view::recorded_geometry(&value).unwrap();
    assert_eq!(drawn.matches("data-geometry-object=").count(), 505);
    assert!(drawn.contains("data-geometry-object=\"front:3:1\" data-geometry-section=\"conductors\" data-geometry-active=\"true\""));
    assert!(drawn.contains("data-geometry-port=\"P1\""));
    assert!(drawn.contains("data-candidate-owner=\"selected-edit\""));
    assert!(!drawn.contains("data-action="));
    assert_eq!(w.scene, original);
    w.job = Some(value.clone());
    w.pane = "results".into();
    assert!(html(&w).contains("4 fixed conductors + 1 selected design tiles"));
    w.pane = "model".into();
    let model = html(&w);
    assert!(!model.contains("recorded-geometry"));
    assert!(model.contains("data-geometry-object=\"front:3:1\" data-geometry-section=\"conductors\" data-geometry-active=\"false\""));
    value["candidates"][0]["result"]["candidate"]["conductor_ids"] = json!([]);
    assert!(view::recorded_geometry(&value).is_err());
}
#[test]
fn scene_edit_advances_revision_and_hides_old_rf_without_destroying_record() {
    let mut w = Workspace::default();
    let req = w.request().unwrap();
    w.accept_job(job(&w, "succeeded"), &req, None).unwrap();
    let mut object = w.scene["conductors"][0].clone();
    object["bounds_m"][1] = json!(0.0015);
    w.edit_object("conductors", "signal", object).unwrap();
    assert_eq!(w.scene["revision"], 1);
    assert!(w.job.is_some());
    assert!(w.current_job().is_none());
    w.pane = "results".into();
    assert!(!html(&w).contains("unit-test-fixture-only"));
}
#[test]
fn port_and_source_changes_hide_retained_results_and_keep_owner_evidence() {
    for change in ["port", "source", "remove_source"] {
        let mut w = Workspace::default();
        if change == "remove_source" {
            metaclaw_studio::properties::apply(
                &mut w,
                "excitations",
                "source",
                &Default::default(),
            )
            .unwrap();
        }
        let request = w.request().unwrap();
        w.accept_job(job(&w, "succeeded"), &request, None).unwrap();
        let owner = w.job.clone();
        match change {
            "port" => {
                let mut port = w.scene["ports"][0].clone();
                port["id"] = json!("new_feed");
                metaclaw_studio::ports::replace_with_source(
                    &mut w,
                    "port1",
                    port,
                    metaclaw_studio::ports::SourceDisposition::Reassign,
                )
                .unwrap();
            }
            "source" => metaclaw_studio::properties::apply(
                &mut w,
                "excitations",
                "source",
                &Default::default(),
            )
            .unwrap(),
            _ => metaclaw_studio::ports::assign_source(&mut w, None).unwrap(),
        }
        assert_eq!(w.job, owner);
        assert!(w.current_job().is_none());
        w.pane = "results".into();
        assert!(!html(&w).contains("unit-test-fixture-only"));
        let restored = Workspace::restore(&w.persist().unwrap()).unwrap();
        assert!(restored.current_job().is_none());
        assert_eq!(restored.job, owner);
    }
}
#[test]
fn changed_setup_hides_old_result_and_keeps_recorded_owner() {
    let mut w = Workspace::default();
    w.settings["harp_mode"] = json!("direct");
    let request = w.request().unwrap();
    let mut result = job(&w, "succeeded");
    result["settings"]["runtime_extra"] = json!("derived information");
    w.accept_job(result, &request, None).unwrap();
    assert!(w.current_job().is_some());
    let retained = w.job.clone();
    for (key, new_value) in [
        ("duration_ns", json!(999.)),
        ("harp_mode", json!("hybrid")),
        ("time_steps", json!(9)),
    ] {
        let old = w.settings[key].clone();
        w.settings[key] = new_value;
        assert!(w.current_job().is_none());
        assert_eq!(w.job, retained);
        w.settings[key] = old;
        assert!(w.current_job().is_some());
    }
    w.settings.as_object_mut().unwrap().remove("harp_mode");
    assert!(w.current_job().is_none());
    let restored = Workspace::restore(&w.persist().unwrap()).unwrap();
    assert!(restored.current_job().is_none());
    assert_eq!(restored.job, retained);
}
#[test]
fn imported_job_also_requires_its_recorded_setup_to_remain_current() {
    let mut w = Workspace::default();
    w.job = Some(job(&w, "succeeded"));
    assert!(w.current_job().is_some());
    w.settings["duration_ns"] = json!(999.);
    assert!(w.current_job().is_none());
}
#[test]
fn active_and_unknown_submissions_block_edit_and_survive_reload() {
    for unknown in [false, true] {
        let mut w = Workspace::default();
        if unknown {
            w.unknown_submission = true;
        } else {
            let req = w.request().unwrap();
            w.accept_job(job(&w, "running"), &req, None).unwrap();
        }
        assert!(w.replace_scene(starter_scene()).is_err());
        let r = Workspace::restore(&w.persist().unwrap()).unwrap();
        assert!(r.editable().is_err());
    }
}
#[test]
fn stale_async_readback_is_rejected() {
    let mut w = Workspace::default();
    let req = w.request().unwrap();
    let result = job(&w, "succeeded");
    w.scene["revision"] = json!(1);
    assert!(w.accept_job(result, &req, None).is_err());
}
#[test]
fn owner_scene_candidate_and_settings_are_bound() {
    let w = Workspace::default();
    let request = w.request().unwrap();
    let original = job(&w, "succeeded");
    for pointer in [
        "/scene/revision",
        "/requested_candidate/id",
        "/settings/duration_ns",
        "/solver",
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(pointer).unwrap() = json!("tampered");
        assert!(
            validate_job(&changed, Some(&request), None).is_err(),
            "{pointer}"
        );
    }
    assert!(
        validate_job(
            &original,
            Some(&request),
            Some("ffffffffffffffffffffffffffffffff")
        )
        .is_err()
    );
}
#[test]
fn incomplete_or_nonphysical_rf_refuses() {
    let w = Workspace::default();
    for pointer in [
        "/candidates/0/result/s11/0/0",
        "/candidates/0/result/impedance_ohm/0/0",
    ] {
        let mut j = job(&w, "succeeded");
        *j.pointer_mut(pointer).unwrap() = json!(2.);
        assert!(validate_job(&j, Some(&w.request().unwrap()), None).is_err());
    }
    let mut j = job(&w, "succeeded");
    j["candidates"] = json!([]);
    assert!(validate_job(&j, None, None).is_err());
}
#[test]
fn completed_evidence_cannot_be_invented_by_http_success() {
    let w = Workspace::default();
    let mut j = job(&w, "succeeded");
    j["candidates"][0]["result"]["evidence"]["execution"] = json!("queued");
    assert!(validate_job(&j, None, None).is_err());
}
#[test]
fn retained_export_needs_original_owner() {
    let w = Workspace::default();
    let mut j = job(&w, "succeeded");
    j["candidates"][0]["result"]["evidence"]["operation"] = json!("retained_solution_export_only");
    assert!(validate_job(&j, None, None).is_err());
}
#[test]
fn readiness_response_must_match_scene_revision_and_solver() {
    let w = Workspace::default();
    let req = w.request().unwrap();
    let mut r = json!({"solver":"harp_v1","scene_id":w.scene["id"],"scene_revision":0,"ready":false,"requirements":[]});
    assert!(!validate_readiness(&r, &req).unwrap());
    r["ready"] = json!(true);
    assert!(validate_readiness(&r, &req).unwrap());
    r["scene_revision"] = json!(1);
    assert!(validate_readiness(&r, &req).is_err());
}
#[test]
fn user_and_runtime_strings_are_escaped() {
    let mut w = Workspace::default();
    w.scene["name"] = json!("<script>alert('x')</script>");
    let text = html(&w);
    assert!(!text.contains("<script>alert"));
    assert!(text.contains("&lt;script&gt;"));
    assert_eq!(view::escape("\"<&'"), "&quot;&lt;&amp;&#39;");
}
#[test]
fn resource_settings_require_actual_positive_values() {
    let mut w = Workspace::default();
    w.settings["host_memory_bytes"] = json!(0);
    assert!(w.request().is_err());
}
#[test]
fn coverage_states_current_owner_and_qualification_boundaries_without_old_self_link() {
    let w = Workspace {
        pane: "coverage".into(),
        ..Workspace::default()
    };
    let text = html(&w);
    assert!(text.contains("RFIC"));
    assert!(
        text.contains("MetaRayBan offers one HARP evaluation; its discovery adapter is pending")
    );
    assert!(text.contains("does not establish numerical convergence or physical qualification"));
    assert!(!text.contains("Existing Antenna Studio"));
    assert!(!text.contains("private preview"));
}

#[test]
fn full_recorded_rf_and_three_exact_targets_are_present_without_fitting() {
    let w = metaclaw_studio::antenna_presets::seed("metamaterial-antenna").unwrap();
    let mut result = job(&Workspace::default(), "succeeded")["candidates"][0]["result"].clone();
    result["frequencies_hz"] = w.scene["frequencies_hz"].clone();
    result["s11"] = json!(vec![[0.5, 0.0]; 121]);
    let h = view::rf_chart(&result, &w.scene, "fixture-candidate");
    assert_eq!(h.matches("<svg ").count(), 1);
    assert_eq!(h.matches("data-target-frequency-hz").count(), 3);
    assert!(h.contains("data-rf-samples=\"121\""));
    assert_eq!(h.matches("−∞").count(), 0);
    assert_eq!(h.matches("-6.020600 dB").count(), 3);
    result["frequencies_hz"][29] = json!(2.44e9);
    assert!(
        view::rf_chart(&result, &w.scene, "fixture-candidate").contains("No exact recorded sample")
    );
}

#[test]
fn yaml_integral_floats_admit_native_port_reference_values() {
    let mut w = Workspace::default();
    w.scene["ports"][0]["reference_ohm"] = json!(50.0);
    w.scene["ports"][0]["deembed_m"] = json!(0.0);
    validate_scene(&w.scene).unwrap();
    let mut j = job(&w, "succeeded");
    j["candidates"][0]["result"]["reference_ohm"] = json!(50.0);
    validate_job(&j, Some(&w.request().unwrap()), None).unwrap();
}

#[test]
fn exact_number_equality_accepts_spelling_changes_without_rounding_large_integers() {
    assert!(same_data(
        &json!({"a":[1.0,-10.0,60e9]}),
        &json!({"a":[1,-10,60000000000u64]})
    ));
    assert!(!same_data(
        &json!(9007199254740993u64),
        &json!(9007199254740992.0)
    ));
    assert!(!same_data(&json!(0.002), &json!(0.0020000000000000005)));
    assert!(!same_data(&json!([1]), &json!([1, 2])));
    let w = Workspace::default();
    let mut j = job(&w, "succeeded");
    j["scene"]["materials"][0]["mu_r"] = json!(1);
    j["scene"]["frequencies_hz"][0] = json!(60000000000u64);
    j["scene"]["targets"][0]["max_s11_db"] = json!(-10.0);
    validate_job(&j, Some(&w.request().unwrap()), None).unwrap();
}
