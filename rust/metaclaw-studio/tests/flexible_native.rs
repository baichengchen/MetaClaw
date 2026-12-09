use metaclaw_studio::flexible::{self as f, Model, native::Owner};
use serde_json::{Value, json};
const ID: &str = "0123456789abcdef0123456789abcdef";
const NEXT: &str = "11111111111111111111111111111111";
const NS: &str = "22222222222222222222222222222222";
fn cap() -> Value {
    json!({"schema":"metaclaw.flexible-antenna/1","namespace_id":NS,"supports_client_request_id":true,"ready":true,"model_availability":{"wire":{"project":f::project(Model::Wire),"ready":true,"operations":["flat","bends"]},"printed":{"project":f::project(Model::Printed),"ready":false}}})
}
fn begin() -> Owner {
    let mut o = Owner::new("http://127.0.0.1:8500", &cap(), Model::Wire).unwrap();
    o.begin(
        "http://127.0.0.1:8500",
        &cap(),
        Model::Wire,
        ID.into(),
        "flat",
        false,
    )
    .unwrap();
    o
}
fn job(id: &str, operation: &str, resume: Option<&str>) -> Value {
    json!({"run_id":"123456abcdef","client_request_id":id,"namespace_id":NS,"project":f::project(Model::Wire),"operation":operation,"status":"cancelled","phase":"cancelled","worker_active":false,"completed_states":[],"qualified":false,"current_state":null,"field_scale_v_per_m":null,"field_scale_a_per_m":null,"solver_progress":null,"resumed_from_run_id":resume})
}
#[test]
fn native_pending_input_and_distinct_models_survive_metadata_reload() {
    let mut s = f::Session::default();
    s.wire.native = Some(begin());
    let raw = s.metadata().unwrap();
    let restored = f::Session::restore(&raw).unwrap();
    assert!(restored.native_busy());
    assert!(restored.printed.native.is_none());
    assert_eq!(
        restored
            .wire
            .native
            .unwrap()
            .pending
            .unwrap()
            .client_request_id,
        ID
    );
    let mut o = Owner::new("http://127.0.0.1:8500", &cap(), Model::Printed).unwrap();
    assert!(
        o.begin(
            "http://127.0.0.1:8500",
            &cap(),
            Model::Printed,
            ID.into(),
            "flat",
            false
        )
        .is_err()
    );
    assert!(!o.unknown && o.pending.is_none());
}
#[test]
fn acknowledgment_and_recovery_require_exact_namespace_input_and_identity() {
    for field in [
        "client_request_id",
        "namespace_id",
        "operation",
        "resumed_from_run_id",
    ] {
        let mut o = begin();
        let before = serde_json::to_value(&o).unwrap();
        let mut bad = job(ID, "flat", None);
        bad[field] = json!(if field == "operation" { "bends" } else { NEXT });
        assert!(o.accept(bad, Model::Wire, None, true).is_err());
        assert_eq!(serde_json::to_value(&o).unwrap(), before);
    }
    let mut o = begin();
    let mut reply = job(ID, "flat", None);
    reply["found"] = json!(true);
    o.recover(reply, Model::Wire).unwrap();
    assert!(!o.busy());
    let (tail, body) = o
        .begin(
            "http://127.0.0.1:8500",
            &cap(),
            Model::Wire,
            NEXT.into(),
            "bends",
            true,
        )
        .unwrap();
    assert_eq!(tail, "jobs/123456abcdef/resume");
    assert_eq!(
        body,
        json!({"client_request_id":NEXT,"project":f::project(Model::Wire),"operation":"bends"})
    );
    assert!(
        o.accept(
            job(ID, "flat", None),
            Model::Wire,
            Some("123456abcdef"),
            false
        )
        .is_err()
    );
    assert!(o.unknown);
    let mut reply = job(NEXT, "bends", Some("123456abcdef"));
    reply["run_id"] = json!("abcdef123456");
    reply["found"] = json!(true);
    o.recover(reply, Model::Wire).unwrap();
    assert!(!o.unknown);
}
#[test]
fn conclusive_absence_requires_new_explicit_id_and_unknown_process_stays_owned() {
    let mut o = begin();
    assert!(
        o.recover(
            json!({"found":false,"client_request_id":ID,"namespace_id":NEXT}),
            Model::Wire
        )
        .is_err()
    );
    assert!(o.unknown);
    o.recover(
        json!({"found":false,"client_request_id":ID,"namespace_id":NS}),
        Model::Wire,
    )
    .unwrap();
    assert!(!o.unknown);
    assert!(
        o.begin(
            "http://127.0.0.1:8500",
            &cap(),
            Model::Wire,
            ID.into(),
            "flat",
            false
        )
        .is_err()
    );
    o.begin(
        "http://127.0.0.1:8500",
        &cap(),
        Model::Wire,
        NEXT.into(),
        "flat",
        false,
    )
    .unwrap();
    let mut reply = job(NEXT, "flat", None);
    reply["found"] = json!(true);
    reply["completion_unknown"] = json!(true);
    o.recover(reply, Model::Wire).unwrap();
    assert!(o.busy());
    let saved = serde_json::to_string(&o).unwrap();
    let reopened: Owner = serde_json::from_str(&saved).unwrap();
    reopened.validate(Model::Wire).unwrap();
    assert!(reopened.busy());
}
