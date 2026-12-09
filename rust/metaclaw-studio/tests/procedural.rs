use metaclaw_studio::procedural::{PRESET, Session, Workspace};
use serde_json::json;
#[test]
fn original_compact_preset_roundtrip_and_independent_lens_owners() {
    let mut s = metaclaw_studio::metasurface::Session::default();
    let original = s.procedural.workspace.draft.clone();
    assert_eq!(original["grid_shape"], json!([10000, 10000]));
    assert_eq!(
        original["design"]["coefficients_rad"],
        json!([0., 0., 0., 0.])
    );
    let cap = s.procedural.workspace.export().unwrap();
    assert_eq!(Workspace::import(&cap).unwrap().draft, original);
    s.procedural
        .pending
        .insert("/target_m".into(), "0,0,3200".into());
    s.procedural.apply().unwrap();
    s.procedural.save_preset("Longer target").unwrap();
    let id = s.procedural.workspace.selected_preset_id.clone();
    s.procedural.select_preset(PRESET).unwrap();
    assert_eq!(s.procedural.workspace.draft, original);
    s.procedural.select_preset(&id).unwrap();
    assert_eq!(s.procedural.workspace.draft["target_m"][2], 3200.);
    let expected = s.procedural.workspace.export().unwrap();
    assert_eq!(
        metaclaw_studio::metasurface::Session::restore(&s.persist().unwrap())
            .unwrap()
            .procedural
            .workspace
            .export()
            .unwrap(),
        expected
    );
}
#[test]
fn invalid_edits_are_atomic_and_pending_request_locks_design() {
    let mut s = Session::default();
    let prior = s.workspace.draft.clone();
    s.pending.insert("/grid_shape/0".into(), "10001".into());
    assert!(s.apply().is_err());
    assert_eq!(s.workspace.draft, prior);
    s.pending.clear();
    let key = "ab".repeat(16);
    let request = s.begin("http://127.0.0.1:1234", &key).unwrap();
    assert_eq!(s.pending_request("http://127.0.0.1:1234").unwrap(), request);
    assert!(s.pending_request("http://127.0.0.1:1235").is_err());
    assert!(s.apply().is_err());
    assert!(s.select_preset(PRESET).is_err());
    assert!(s.open_workspace(Default::default()).is_err());
    s.validate().unwrap();
}
#[test]
fn search_action_is_durable_and_old_saved_evaluation_owners_remain_readable() {
    let mut s = Session::default();
    let base = "http://127.0.0.1:1234";
    let request = s.begin_action(base, &"ab".repeat(16), "optimize").unwrap();
    assert_eq!(request["action"], "optimize");
    let saved = serde_json::to_value(&s).unwrap();
    let restored: Session = serde_json::from_value(saved).unwrap();
    assert_eq!(restored.pending_request(base).unwrap(), request);
    let mut old = Session::default();
    old.begin(base, &"cd".repeat(16)).unwrap();
    let mut saved = serde_json::to_value(&old).unwrap();
    saved["owner"].as_object_mut().unwrap().remove("action");
    let restored: Session = serde_json::from_value(saved).unwrap();
    assert_eq!(restored.pending_request(base).unwrap()["action"], "evaluate");
    assert!(Session::default().begin_action(base, &"ef".repeat(16), "ga").is_err());
}
#[test]
fn procedural_search_jobs_do_not_expand_hemisphere_admission() {
    let mut value = json!({"run_id":"ab".repeat(16),"status":"running","action":"optimize","solver":"analytical","search_mode":"ado","scene_revision":1,"created_at":"2026-10-13T00:00:00.000Z","source_binding":{"test":"actual-owner"}});
    assert!(metaclaw_studio::procedural::job(&value,None).is_ok());
    assert!(metaclaw_studio::hemisphere_jobs::job(&value,None).is_err());
    value["action"] = json!("evaluate");
    assert!(metaclaw_studio::hemisphere_jobs::job(&value,None).is_ok());
    value["action"] = json!("ga");
    assert!(metaclaw_studio::procedural::job(&value,None).is_err());
}
#[test]
fn named_import_conflicts_preserve_original_and_rebind_imported_name() {
    let mut s = Session::default();
    s.save_preset("Existing").unwrap();
    let old = s.workspace.presets[0].clone();
    let mut incoming = s.workspace.clone();
    incoming.presets[0].scene["target_m"] = json!([0., 0., 3300.]);
    s.open_workspace(incoming).unwrap();
    assert_eq!(s.workspace.presets.len(), 2);
    assert_eq!(s.workspace.presets[0].scene, old.scene);
    assert_ne!(s.workspace.selected_preset_id, old.id);
    s.validate().unwrap();
}
#[test]
fn bounded_preview_and_property_sections_show_no_fabricated_fields() {
    let s = Session::default();
    let html = metaclaw_studio::procedural::render(&s, "", "test", false, false, false, false);
    assert!(html.contains("10000 × 10000"));
    assert!(html.contains("No field is calculated in the browser"));
    assert!(html.contains("cap-evaluate\" disabled"));
    assert!(html.matches("<circle ").count() <= 1090);
    let fields = metaclaw_studio::procedural::fields(&s.workspace.draft);
    for path in [
        "/source_m",
        "/target_m",
        "/grid_shape/0",
        "/material/loss_tangent",
        "/design/coefficients_rad/3",
        "/observation/offsets_m/6",
        "/optimization/max_memory_mb",
    ] {
        assert!(fields.iter().any(|f| f.path == path), "{path}");
    }
}
#[test]
fn capability_admits_the_v1_cap_as_current_or_legacy_schema_only() {
    use metaclaw_lens::radome_contract as rc;
    use metaclaw_studio::procedural::{capability, search_capability};
    let v1_current = json!({"ready":true,"supports_client_request_id":true,
        "procedural_radome":{"supported":true,"scene_schema":rc::SCHEMA,"result_schema":rc::RESULT_SCHEMA,"full_wave":false}});
    capability(&v1_current).unwrap();
    let v2_with_legacy = json!({"ready":true,"supports_client_request_id":true,
        "procedural_radome":{"supported":true,"scene_schema":rc::SCHEMA_V2,"result_schema":rc::RESULT_SCHEMA_V2,
            "legacy_scene_schemas":[rc::SCHEMA],"legacy_result_schemas":[rc::RESULT_SCHEMA],"full_wave":false}});
    capability(&v2_with_legacy).unwrap();
    assert!(search_capability(&v2_with_legacy).is_err());
    let mut searching = v2_with_legacy.clone();
    searching["procedural_radome"]["ado_search_available"] = json!(true);
    searching["procedural_radome"]["supported_actions"] = json!(["evaluate", "optimize"]);
    searching["search_modes"] = json!({"ado":{"supported":true,"model":"fixture"}});
    search_capability(&searching).unwrap();
    for remove in ["legacy_scene_schemas", "legacy_result_schemas"] {
        let mut v2_only = v2_with_legacy.clone();
        v2_only["procedural_radome"]
            .as_object_mut()
            .unwrap()
            .remove(remove);
        assert!(capability(&v2_only).is_err(), "{remove}");
    }
    let mut wrong_legacy = v2_with_legacy.clone();
    wrong_legacy["procedural_radome"]["legacy_scene_schemas"] = json!(rc::SCHEMA);
    assert!(capability(&wrong_legacy).is_err());
    let mut unsupported = v2_with_legacy.clone();
    unsupported["procedural_radome"]["supported"] = json!(false);
    assert!(capability(&unsupported).is_err());
}
#[test]
fn v2_harp_radome_documents_are_refused_at_every_entry_with_one_message() {
    use metaclaw_lens::radome_contract as rc;
    use metaclaw_studio::procedural::V2_REFUSAL;
    let v2 = rc::current_default_scene();
    assert_eq!(v2["schema"], rc::SCHEMA_V2);
    // Bare v2 scene or result documents.
    assert_eq!(Workspace::import(&v2.to_string()).unwrap_err(), V2_REFUSAL);
    let result = json!({"schema":rc::RESULT_SCHEMA_V2,"run_id":"ab".repeat(16),"scene":v2,"source_scene":v2});
    assert_eq!(
        Workspace::import(&result.to_string()).unwrap_err(),
        V2_REFUSAL
    );
    // A v2 draft, named-preset scene or selected result inside a v1 workspace document.
    let mut draft = Workspace::default();
    draft.draft = v2.clone();
    assert_eq!(draft.validate().unwrap_err(), V2_REFUSAL);
    let mut named = Workspace::default();
    named.presets.push(metaclaw_studio::procedural::Preset {
        id: "radome-user-1-2".into(),
        name: "HARP".into(),
        scene: v2.clone(),
    });
    assert_eq!(named.validate().unwrap_err(), V2_REFUSAL);
    let mut selected = Workspace::default();
    selected.selected_run_id = Some("ab".repeat(16));
    selected.selected_result = Some(result.clone());
    assert_eq!(selected.validate().unwrap_err(), V2_REFUSAL);
    let mut disguised = result.clone();
    disguised["schema"] = json!(rc::RESULT_SCHEMA);
    selected.selected_result = Some(disguised);
    assert_eq!(selected.validate().unwrap_err(), V2_REFUSAL);
    assert_eq!(
        Workspace::import(&serde_json::to_string(&selected).unwrap()).unwrap_err(),
        V2_REFUSAL
    );
    // A v2 job input reopened by run ID.
    let job = json!({"run_id":"ab".repeat(16),"status":"running","action":"evaluate","solver":"analytical","search_mode":"ado","scene_revision":1,"created_at":"2026-10-13T00:00:00.000Z","source_binding":{"test":"actual-owner"}});
    let input = json!({"run_id":"ab".repeat(16),"scene":v2,"action":"evaluate","solver":"analytical","search_mode":"ado","source_binding":{"test":"actual-owner"},"client_request_id":"cd".repeat(16)});
    let mut s = Session::default();
    assert_eq!(
        s.accept("http://127.0.0.1:1234", job, &input).unwrap_err(),
        V2_REFUSAL
    );
    assert!(s.owner.is_none() && s.workspace.job.is_none());
    // The v1 default still validates and its error text for other schemas is unchanged.
    Workspace::default().validate().unwrap();
    assert_eq!(
        Workspace::import("{\"schema\":\"other\"}").unwrap_err(),
        "Open a procedural cap scene, result or workspace"
    );
}
