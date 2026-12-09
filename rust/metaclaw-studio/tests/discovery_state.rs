use metaclaw_studio::{antenna_presets as p, discovery, discovery_state::Saved};
use serde_json::{Value, json};
fn saved() -> Saved {
    let w = p::seed(p::METAMATERIAL).unwrap();
    let mut draft = discovery::defaults();
    draft.insert("ado_model".into(), "software-fixture".into());
    Saved::new(
        "a".repeat(32),
        "http://127.0.0.1:8523".into(),
        0,
        discovery::command(&w, Some(&draft)).unwrap(),
    )
    .unwrap()
}
fn status(s: &Saved) -> Value {
    json!({"schema":"metaclaw.rust-ado-run/1","id":s.id,"status":"completed","phase":"closed","qualification":"not_performed","field_selection":"no_parent_regional_field_evidence","candidates":[{"id":"c000001","conductor_ids":[],"handle":{"job_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},"score":{"objective":2.0},"status":"evaluated"}],"beam":["c000001"],"budget":{"native_forwards":242},"decisions":[{"accepted":true,"prompt":"retained only at runtime"}],"cleanup":{"cleanup_verified":true}})
}
#[test]
fn pin_survives_reordered_incumbent_and_reload_but_not_foreign_or_unmeasured_owner() {
    let mut s = saved();
    let mut v = status(&s);
    let mut second = v["candidates"][0].clone();
    second["id"] = json!("c000002");
    second["handle"]["job_id"] = json!("c".repeat(32));
    v["candidates"].as_array_mut().unwrap().push(second);
    let input = json!({"id":s.id,"command":s.command});
    s.accept(&input, &v).unwrap();
    s.select(Some("c000002")).unwrap();
    let mut reopened: Saved = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
    reopened.validate(0).unwrap();
    v["beam"] = json!([]);
    reopened.accept(&input, &v).unwrap();
    assert_eq!(reopened.selected_native().unwrap().0, "c".repeat(32));
    assert!(reopened.select(None).is_err());
    assert!(reopened.select(Some("foreign")).is_err());
    assert_eq!(reopened.selected_candidate.as_deref(), Some("c000002"));
    let before = serde_json::to_value(&reopened).unwrap();
    v["candidates"][1]["status"] = json!("running");
    assert!(reopened.accept(&input, &v).is_err());
    assert_eq!(serde_json::to_value(&reopened).unwrap(), before);
    v["candidates"][1]["status"] = json!("evaluated");
    v["beam"] = json!(["c000001"]);
    reopened.accept(&input, &v).unwrap();
    reopened.select(None).unwrap();
    assert_eq!(reopened.selected_native().unwrap().0, "b".repeat(32));
    assert!(reopened.selected_candidate.is_none());
}
#[test]
fn unknown_command_and_request_survive_atomic_preset_save_without_clearing_other_slots() {
    let saved = saved();
    let mut s = p::Session::default();
    s.select(p::METAMATERIAL).unwrap();
    s.slots.get_mut(p::METAMATERIAL).unwrap().discovery = Some(saved.clone());
    s.select(p::METARAYBAN).unwrap();
    let text = s.persist().unwrap();
    let reopened = p::Session::restore(&text).unwrap();
    let owned = reopened.slots[p::METAMATERIAL].discovery.as_ref().unwrap();
    assert_eq!(owned.command, saved.command);
    assert_eq!(owned.id, saved.id);
    assert!(owned.active());
    assert!(s.reset(p::METAMATERIAL).is_err());
    assert!(s.slots[p::METARAYBAN].discovery.is_none());
    assert!(owned.validate(1).is_err());
}
#[test]
fn exact_input_and_native_owner_refuse_cross_binding_and_strip_prompt_from_browser_summary() {
    let mut s = saved();
    let v = status(&s);
    let input = json!({"id":s.id,"command":s.command});
    let mut wrong = input.clone();
    wrong["command"]["goal_text"] = json!("other goal");
    assert!(s.accept(&wrong, &v).is_err());
    assert!(s.unknown);
    s.accept(&input, &v).unwrap();
    assert!(!s.active());
    assert!(s.summary.as_ref().unwrap().get("decisions").is_none());
    assert_eq!(s.summary.as_ref().unwrap()["model_selections"], 1);
    let (owner, request) = s.selected_native().unwrap();
    assert_eq!(owner, "b".repeat(32));
    assert_eq!(request["scene"], s.command.input["scene"]);
    assert_eq!(request["settings"], s.command.input["settings"]);
    assert_eq!(request["candidate"]["id"], "c000001");
    let mut wrong = v.clone();
    wrong["id"] = json!("c".repeat(32));
    assert!(s.accept(&input, &wrong).is_err());
    wrong = v.clone();
    wrong["beam"] = json!(["foreign"]);
    assert!(s.accept(&input, &wrong).is_err());
}
#[test]
fn result_attachment_preserves_model_draft_and_refuses_another_candidate_or_changed_settings() {
    let mut s = saved();
    s.accept(&json!({"id":s.id,"command":s.command}), &status(&s))
        .unwrap();
    let (owner, request) = s.selected_native().unwrap();
    let count = request["scene"]["frequencies_hz"].as_array().unwrap().len();
    let result = json!({"scene_ref":{"id":request["scene"]["id"],"revision":request["scene"]["revision"]},"candidate":request["candidate"],"solver":"harp_v1","frequencies_hz":request["scene"]["frequencies_hz"],"s11":vec![[0.5,0.0];count],"impedance_ohm":vec![[150.0,0.0];count],"reference_ohm":50.0,"resources":{"software_fixture":true},"evidence":{"execution":"completed","native_run_id":owner,"software_fixture":true}});
    let job = json!({"id":owner,"status":"succeeded","algorithm":"evaluate","solver":"harp_v1","scene":request["scene"],"requested_candidate":request["candidate"],"settings":request["settings"],"best_candidate_id":"c000001","candidates":[{"candidate":request["candidate"],"result":result,"score":{"value":2.0}}]});
    let mut w = p::seed(p::METAMATERIAL).unwrap();
    let before = w.scene.clone();
    s.attach(&mut w, job.clone()).unwrap();
    assert_eq!(w.scene, before);
    assert!(w.current_job().is_some());
    let reopened = metaclaw_studio::model::Workspace::restore(&w.persist().unwrap()).unwrap();
    assert_eq!(reopened.submitted, Some(request));
    let mut wrong = job.clone();
    wrong["id"] = json!("c".repeat(32));
    assert!(s.attach(&mut w, wrong).is_err());
    w.settings["seconds"] = json!(601);
    assert!(s.attach(&mut w, job).is_err());
    assert!(w.current_job().is_none());
}
