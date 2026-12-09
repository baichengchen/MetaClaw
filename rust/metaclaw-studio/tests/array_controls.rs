use metaclaw_rfdesign::{delivery, project};
use metaclaw_studio::array4x4::{Session, Work, draft};
use serde_json::{Value, json};
const BASE: &str = "http://127.0.0.1:8520";
const NS: &str = "0123456789abcdef0123456789abcdef";
fn bound() -> Work {
    let mut w = Session::default().work().clone();
    w.bind(BASE, NS, &w.source.clone()).unwrap();
    w
}
fn bundle(w: &Work) -> Value {
    let r =
        project::apply_transaction(w.project(), &w.submission.as_ref().unwrap().request).unwrap();
    assert_eq!(r["status"], "applied", "{r}");
    delivery::export_bundle(&r["project"]).unwrap()
}
#[test]
fn ordered_targets_and_band_preserve_source_and_commit_atomically() {
    let mut w = bound();
    let old = w.source.clone();
    w.stage_parameter("system", "system_spec.frequency", "band_low", "62", false)
        .unwrap();
    assert!(w.transaction("x").unwrap_err().contains("strictly ordered"));
    // Invalid joint endpoints may be saved while the user edits the other end.
    w.validate().unwrap();
    w.stage_parameter("system", "system_spec.frequency", "band_low", "58", false)
        .unwrap();
    w.stage_requirement("req_amplifier_gain", "21", "  New provisional target  ")
        .unwrap();
    w.stage_parameter("system", "system_spec.frequency", "band_high", "64", false)
        .unwrap();
    w.stage_parameter("instance", "ant_ch_00", "patch_length", "1.2", false)
        .unwrap();
    let request = w.transaction("controls").unwrap();
    assert_eq!(request["operations"][0]["op"], "set_requirement_target");
    assert_eq!(
        request["operations"][0]["rationale"],
        "New provisional target"
    );
    assert_eq!(request["operations"][1]["op"], "set_parameter");
    assert_eq!(
        request["operations"][2],
        json!({"op":"set_band","interval_hz":[58e9,64e9],"samples_hz":[58e9,59.5e9,61e9,62.5e9,64e9]})
    );
    assert_eq!(w.source, old);
    w.begin(BASE, BASE, "controls").unwrap();
    let b = bundle(&w);
    assert_eq!(b["project"]["revision"]["design_revision_id"], "rev_0002");
    assert_eq!(
        b["project"]["system_spec"]["frequency"]["intervals_hz"],
        json!([[58e9, 64e9]])
    );
    w.reconcile(BASE, BASE, NS, &b.to_string()).unwrap();
    assert!(w.draft.is_none());
}
#[test]
fn user_requirements_bad_rationale_and_changed_context_refuse_without_losing_draft() {
    let mut w = bound();
    assert!(!draft::parameters(&w, "requirement", "req_active_die_count").unwrap()[0].editable);
    assert!(
        w.stage_requirement("req_active_die_count", "2", "User fixed")
            .is_err()
    );
    assert!(
        w.stage_requirement("req_amplifier_gain", "21", "  ")
            .is_err()
    );
    w.stage_requirement("req_amplifier_gain", "21", "Retained rationale")
        .unwrap();
    let old = w.draft.clone();
    assert!(
        w.stage_requirement("req_amplifier_gain", "bad", "Keep text")
            .is_err()
    );
    assert_eq!(w.draft, old);
    w.draft.as_mut().unwrap()["edits"][0]["committed_rationale"] = json!("other");
    assert!(w.validate().is_err());
    w.draft = old;
    w.stage_parameter("system", "system_spec.frequency", "band_low", "58", false)
        .unwrap();
    w.draft.as_mut().unwrap()["band_context"]["samples_hz"][0] = json!(1.);
    assert!(w.validate().is_err());
}
#[test]
fn undo_and_return_to_recorded_values_remove_only_their_context() {
    let mut w = bound();
    w.stage_requirement("req_amplifier_gain", "21", "Test")
        .unwrap();
    w.stage_parameter("system", "system_spec.frequency", "band_low", "58", false)
        .unwrap();
    w.undo();
    assert!(w.draft.as_ref().unwrap().get("band_context").is_none());
    assert_eq!(
        w.draft.as_ref().unwrap()["edits"].as_array().unwrap().len(),
        1
    );
    w.stage_requirement("req_amplifier_gain", "20", "Unchanged target")
        .unwrap();
    assert!(w.draft.is_none());
}
#[test]
fn operating_word_preserves_design_draft_and_key_and_reopens_without_geometry_change() {
    let mut s = Session::default();
    let w = s.work_mut();
    w.bind(BASE, NS, &w.source.clone()).unwrap();
    w.stage_parameter("instance", "ant_ch_00", "patch_length", "1.2", false)
        .unwrap();
    w.request_key = Some("future-design".into());
    w.pending
        .insert("entity:ant_ch_00:invalid".into(), "unfinished text".into());
    w.bits[0] = 1;
    w.bits[15] = 1;
    let draft = w.draft.clone();
    let physical = project::generate_physical(w.project()).unwrap();
    let pending = w.pending.clone();
    w.begin_word(BASE, BASE, "word01").unwrap();
    let saved = Session::restore(&s.persist().unwrap()).unwrap();
    assert_eq!(saved.work().submission, s.work().submission);
    let w = s.work_mut();
    let b = bundle(w);
    let changed: Vec<_> = physical
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, v)| k.as_str() != "provenance" && b["physical_model"][*k] != **v)
        .map(|(k, _)| k)
        .collect();
    assert!(changed.is_empty(), "Changed physical keys: {changed:?}");
    assert_eq!(b["project"]["revision"], w.project()["revision"]);
    assert_eq!(b["project"]["operating_state"]["state_revision"], 1);
    assert_eq!(b["project"]["operating_state"]["register_word"], 32769);
    w.reconcile(BASE, BASE, NS, &b.to_string()).unwrap();
    assert_eq!(w.draft, draft);
    assert_eq!(w.pending, pending);
    assert_eq!(w.request_key.as_deref(), Some("future-design"));
    assert!(w.word_request("word02").is_err());
    assert!(w.submission.is_none());
    w.validate().unwrap();
}
#[test]
fn word_revision_tampering_and_state_conflict_preserve_requested_work() {
    let mut w = bound();
    w.bits[2] = 1;
    w.begin_word(BASE, BASE, "word").unwrap();
    let b = bundle(&w);
    let mut wrong = b.clone();
    wrong["project"]["idempotency"]["word"]["result_state_revision"] = json!(9);
    assert!(w.reconcile(BASE, BASE, NS, &wrong.to_string()).is_err());
    assert!(w.submission.is_some());
    let mut request = w.submission.as_ref().unwrap().request.clone();
    request["idempotency_key"] = json!("different");
    let conflict = project::apply_transaction(&b["project"], &request).unwrap();
    assert_eq!(conflict["status"], "conflict");
    w.refusal(&conflict).unwrap();
    assert_eq!(w.bits[2], 1);
    assert!(w.remote_base.is_none());
}
#[test]
fn later_geometry_revision_does_not_silently_rebase_a_draft_during_word_recovery() {
    let mut w = bound();
    w.stage_requirement("req_amplifier_gain", "21", "Keep me")
        .unwrap();
    w.bits[0] = 1;
    w.begin_word(BASE, BASE, "word").unwrap();
    let b = bundle(&w);
    let r=project::apply_transaction(&b["project"],&json!({"expected_revision_id":w.revision(),"idempotency_key":"other","operations":[{"op":"rename_entity","entity_id":"ant_ch_01","name":"Other writer"}]})).unwrap();
    let later = delivery::export_bundle(&r["project"]).unwrap();
    let draft = w.draft.clone();
    assert!(
        w.reconcile(BASE, BASE, NS, &later.to_string())
            .unwrap_err()
            .contains("another design revision")
    );
    assert_eq!(w.draft, draft);
    assert!(w.submission.is_some());
    assert!(
        w.reconcile_word_discard_draft(BASE, BASE, NS, &w.source.clone())
            .is_err()
    );
    assert_eq!(w.draft, draft);
    w.reconcile_word_discard_draft(BASE, BASE, NS, &later.to_string())
        .unwrap();
    assert!(w.draft.is_none());
    assert!(w.submission.is_none());
    assert_eq!(w.revision(), "rev_0002");
}
