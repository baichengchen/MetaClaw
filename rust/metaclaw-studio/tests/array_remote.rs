use metaclaw_rfdesign::{delivery, project};
use metaclaw_studio::array4x4::{Session, Work};
use serde_json::{Value, json};
const NAMESPACE: &str = "0123456789abcdef0123456789abcdef";
const BASE: &str = "http://127.0.0.1:8520";
const ORIGIN: &str = "http://127.0.0.1:8520";
fn pending() -> Work {
    let mut w = Session::default().work().clone();
    let raw = w.source.clone();
    w.bind(BASE, NAMESPACE, &raw).unwrap();
    w.stage_parameter("instance", "ant_ch_00", "patch_length", "1.2", false)
        .unwrap();
    w.begin(BASE, ORIGIN, "owned-edit").unwrap();
    w
}
fn applied(w: &Work) -> Value {
    project::apply_transaction(w.project(), &w.submission.as_ref().unwrap().request).unwrap()
}
#[test]
fn complete_geometry_adoption_requires_exact_durable_owner() {
    let mut w = pending();
    let before = w.clone();
    let reply = applied(&w);
    assert_eq!(reply["status"], "applied");
    let bundle = delivery::export_bundle(&reply["project"]).unwrap();
    let raw = bundle.to_string();
    assert!(
        w.reconcile(BASE, "https://another-origin.example", NAMESPACE, &raw)
            .is_err()
    );
    assert_eq!(w.source, before.source);
    assert!(
        w.stage_parameter("instance", "ant_ch_00", "patch_width", "1.7", false)
            .is_err()
    );
    assert!(w.adopt_current(BASE, NAMESPACE, &raw).is_err());
    w.reconcile(BASE, ORIGIN, NAMESPACE, &raw).unwrap();
    assert_eq!(w.bundle, bundle);
    assert_eq!(w.revision(), "rev_0002");
    assert!(w.submission.is_none());
    assert!(w.draft.is_none());
    assert_ne!(w.physical(), before.physical());
}
#[test]
fn pending_request_restores_and_no_journal_entry_is_not_a_refusal() {
    let mut s = Session::default();
    *s.work_mut() = pending();
    let restored = Session::restore(&s.persist().unwrap()).unwrap();
    assert_eq!(restored.work().submission, s.work().submission);
    let original = s.work().source.clone();
    assert!(
        s.work_mut()
            .reconcile(BASE, ORIGIN, NAMESPACE, &original)
            .unwrap_err()
            .contains("Acceptance remains unknown")
    );
    assert!(s.work().submission.is_some());
    assert!(s.open(&original).is_err());
    let mut corrupt: Value = serde_json::from_str(&s.persist().unwrap()).unwrap();
    let id = s.selected_design.clone();
    corrupt["designs"][&id]["submission"]["request"]["operations"][0]["value"]["value"] =
        json!(0.0013);
    assert!(Session::restore(&corrupt.to_string()).is_err());
}
#[test]
fn same_key_different_operation_or_parent_does_not_adopt_geometry() {
    let w = pending();
    let mut request = w.submission.as_ref().unwrap().request.clone();
    request["operations"][0]["value"]["value"] = json!(0.0013);
    let reply = project::apply_transaction(w.project(), &request).unwrap();
    let raw = delivery::export_bundle(&reply["project"])
        .unwrap()
        .to_string();
    assert!(w.clone().reconcile(BASE, ORIGIN, NAMESPACE, &raw).is_err());
    let mut bundle = delivery::export_bundle(&applied(&w)["project"]).unwrap();
    bundle["project"]["history"][1]["parent_revision_id"] = json!("rev_9999");
    assert!(
        w.clone()
            .reconcile(BASE, ORIGIN, NAMESPACE, &bundle.to_string())
            .is_err()
    );
}
#[test]
fn typed_conflict_retains_draft_and_requires_rebinding() {
    let mut w = pending();
    let original = w.draft.clone();
    let committed = applied(&w);
    let mut request = w.submission.as_ref().unwrap().request.clone();
    request["idempotency_key"] = json!("new-key");
    let reply = project::apply_transaction(&committed["project"], &request).unwrap();
    assert_eq!(reply["status"], "conflict");
    assert!(w.refusal(&reply).unwrap().contains("conflict"));
    assert!(w.submission.is_none());
    assert!(w.remote_base.is_none());
    assert_eq!(w.draft, original);
}

#[test]
fn same_url_different_source_namespace_cannot_reconcile_or_rebind_pending() {
    let mut w = pending();
    let raw = delivery::export_bundle(&applied(&w)["project"])
        .unwrap()
        .to_string();
    let other = "fedcba9876543210fedcba9876543210";
    assert!(w.reconcile(BASE, ORIGIN, other, &raw).is_err());
    assert!(w.bind(BASE, other, &w.source.clone()).is_err());
    assert_eq!(w.submission.as_ref().unwrap().namespace_id, NAMESPACE);
    w.reconcile(BASE, ORIGIN, NAMESPACE, &raw).unwrap();
}
