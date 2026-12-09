//! Submission/recovery fixtures; these never execute a numerical worker.
use metaclaw_studio::model::Workspace;
use serde_json::{Value, json};
const ID: &str = "0123456789abcdef0123456789abcdef";
const JOB: &str = "fedcba9876543210fedcba9876543210";
fn ready(w: &Workspace) -> Value {
    json!({"ready":true,"supports_client_request_id":true,"solver":w.solver,
        "scene_id":w.scene["id"],"scene_revision":w.scene["revision"],"requirements":[]})
}
fn begin() -> Workspace {
    let mut w = Workspace::default();
    w.begin_keyed_evaluation(ID.into(), &ready(&w)).unwrap();
    w
}
fn binding(w: &Workspace, unknown: bool) -> Value {
    let request = w.pending_evaluation_input.as_ref().unwrap();
    json!({"schema":"metaclaw.antenna-evaluation-request/1","client_request_id":ID,"found":true,
        "request":request,"job_id":JOB,"completion_unknown":unknown,"job":{
        "id":JOB,"status":if unknown {"interrupted"}else{"running"},"algorithm":"evaluate",
        "scene":request["scene"],"solver":request["solver"],"settings":request["settings"],
        "requested_candidate":request["candidate"],"candidates":[],"best_candidate_id":null}})
}
#[test]
fn pending_id_and_exact_input_survive_reload_before_dispatch() {
    let mut w = Workspace::default();
    let exact = w.request().unwrap();
    let mut body = w.begin_keyed_evaluation(ID.into(), &ready(&w)).unwrap();
    assert_eq!(
        body.as_object_mut()
            .unwrap()
            .remove("client_request_id")
            .unwrap(),
        ID
    );
    assert_eq!(body, exact);
    assert_eq!(w.submitted, Some(exact));
    let restored = Workspace::restore(&w.persist().unwrap()).unwrap();
    assert_eq!(restored.pending_evaluation_request_id.as_deref(), Some(ID));
    assert!(restored.unknown_submission);
    assert!(restored.editable().is_err());
}
#[test]
fn capability_missing_or_refused_does_not_create_pending_work() {
    for defect in ["ready", "supports_client_request_id"] {
        let mut w = Workspace::default();
        let before = w.persist().unwrap();
        let mut r = ready(&w);
        r[defect] = json!(false);
        assert!(w.begin_keyed_evaluation(ID.into(), &r).is_err());
        assert_eq!(w.persist().unwrap(), before);
    }
}
#[test]
fn exact_binding_recovers_once_and_uncertainty_stays_locked() {
    let mut w = begin();
    let mut reply = binding(&w, true);
    reply["job"] = Value::Null;
    w.reconcile_evaluation_request(&reply).unwrap();
    assert!(w.unknown_submission);
    assert!(w.job.is_none());
    w.reconcile_evaluation_request(&binding(&w, true)).unwrap();
    assert!(w.unknown_submission);
    w.reconcile_evaluation_request(&binding(&w, false)).unwrap();
    assert!(!w.unknown_submission);
    assert!(w.active());
    assert_eq!(w.job.as_ref().unwrap()["id"], JOB);
}
#[test]
fn corrupted_or_conflicting_readback_is_atomic() {
    for defect in [
        "client_request_id",
        "input",
        "job_id",
        "missing_job",
        "unknown_type",
    ] {
        let mut w = begin();
        let before = w.persist().unwrap();
        let mut reply = binding(&w, false);
        match defect {
            "client_request_id" => reply["client_request_id"] = json!(JOB),
            "input" => reply["request"]["settings"]["duration_ns"] = json!(1),
            "job_id" => reply["job_id"] = json!(ID),
            "missing_job" => reply["job"] = Value::Null,
            _ => reply["completion_unknown"] = json!("false"),
        }
        assert!(w.reconcile_evaluation_request(&reply).is_err(), "{defect}");
        assert_eq!(w.persist().unwrap(), before, "{defect}");
    }
}
#[test]
fn conclusive_absence_allows_only_a_new_explicit_identity() {
    let mut w = begin();
    w.reconcile_evaluation_request(&json!({"schema":"metaclaw.antenna-evaluation-request/1",
        "client_request_id":ID,"found":false}))
        .unwrap();
    assert!(!w.unknown_submission);
    assert!(w.begin_keyed_evaluation(ID.into(), &ready(&w)).is_err());
    w.begin_keyed_evaluation(JOB.into(), &ready(&w)).unwrap();
    assert!(w.unknown_submission);
    let mut raw: Value = serde_json::from_str(&w.persist().unwrap()).unwrap();
    raw["pending_evaluation_request_id"] = json!("broken");
    assert!(Workspace::restore(&raw.to_string()).is_err());
    let old = Workspace::default().persist().unwrap();
    assert!(!old.contains("pending_evaluation_request_id"));
    assert!(
        Workspace::restore(&old)
            .unwrap()
            .pending_evaluation_request_id
            .is_none()
    );
}

#[test]
fn edited_draft_submission_preserves_previous_record_until_new_job_is_bound() {
    let mut w = begin();
    let mut old_reply = binding(&w, false);
    old_reply["job"]["status"] = json!("failed");
    w.reconcile_evaluation_request(&old_reply).unwrap();
    let old_job = w.job.clone();
    let old_input = w.submitted.clone();
    w.settings["duration_ns"] = json!(22);
    let edited = w.request().unwrap();
    w.begin_keyed_evaluation(JOB.into(), &ready(&w)).unwrap();
    let reopened = Workspace::restore(&w.persist().unwrap()).unwrap();
    assert_eq!(reopened.job, old_job);
    assert_eq!(reopened.submitted, old_input);
    assert_eq!(reopened.pending_evaluation_input, Some(edited));
    assert!(reopened.unknown_submission);
    assert!(reopened.current_job().is_none());
}

#[test]
fn orphan_pending_fields_refuse_without_discarding_the_document() {
    let w = begin();
    for field in ["pending_evaluation_request_id", "pending_evaluation_input"] {
        let mut value = serde_json::to_value(&w).unwrap();
        value.as_object_mut().unwrap().remove(field);
        assert!(Workspace::restore(&value.to_string()).is_err(), "{field}");
    }
}
