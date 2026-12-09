use metaclaw_runtime::t1_service::ledger;
use metaclaw_runtime::t1_service::store::{Store, artifact_name};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::PathBuf};
fn root() -> PathBuf {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/t1-store-tests");
    fs::create_dir_all(&base).unwrap();
    let p = base.join(format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&p).unwrap();
    p.canonicalize().unwrap()
}
fn clean(p: PathBuf) {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/t1-store-tests")
        .canonicalize()
        .unwrap();
    assert!(p.starts_with(&base) && p != base);
    fs::remove_dir_all(p).unwrap();
}
const AT: &str = "2026-10-13T00:00:00.000Z";
#[test]
fn stale_writer_cannot_modify_any_atomic_record() {
    let p = root();
    let mut a = Store::open(&p, true, false).unwrap();
    let mut b = Store::open(&p, false, false).unwrap();
    let doc = json!({"id":"t1ado_test","input":{"x":1.0e-6,"nested":[[1,2],[3,4]]}});
    let first = a
        .save("test", &doc, None, "created", AT, &BTreeMap::new())
        .unwrap();
    assert!(
        b.save("test", &doc, None, "duplicate", AT, &BTreeMap::new())
            .is_err()
    );
    let mut changed = doc.clone();
    changed["input"]["x"] = json!(2.0e-6);
    a.save("test", &changed, Some(1), "updated", AT, &BTreeMap::new())
        .unwrap();
    assert!(
        b.save("test", &doc, Some(1), "stale", AT, &BTreeMap::new())
            .is_err()
    );
    assert_eq!(b.get("t1ado_test", Some(1)).unwrap(), Some(first));
    assert_eq!(a.replay("t1ado_test").unwrap()["event_count"], 2);
    a.close().unwrap();
    b.close().unwrap();
    clean(p);
}
#[test]
fn failed_artifact_admission_leaves_no_entity_and_readonly_is_inert() {
    let p = root();
    let mut a = Store::open(&p, true, false).unwrap();
    let doc = json!({"id":"t1ado_test"});
    let artifacts = BTreeMap::from([("A.yaml".into(), json!({})), ("a.yaml".into(), json!({}))]);
    assert!(a.save("test", &doc, None, "new", AT, &artifacts).is_err());
    assert_eq!(a.get("t1ado_test", None).unwrap(), None);
    a.save("test", &doc, None, "new", AT, &BTreeMap::new())
        .unwrap();
    a.close().unwrap();
    let before = fs::read(p.join("ado.sqlite3")).unwrap();
    let mut read = Store::open(&p, false, true).unwrap();
    assert!(
        read.save("test", &doc, Some(1), "bad", AT, &BTreeMap::new())
            .is_err()
    );
    read.replay("t1ado_test").unwrap();
    read.close().unwrap();
    assert_eq!(fs::read(p.join("ado.sqlite3")).unwrap(), before);
    clean(p);
}
#[test]
fn corrupt_schema_and_history_refuse() {
    let p = root();
    let mut a = Store::open(&p, true, false).unwrap();
    a.save(
        "test",
        &json!({"id":"t1ado_test"}),
        None,
        "new",
        AT,
        &BTreeMap::new(),
    )
    .unwrap();
    a.close().unwrap();
    let db = rusqlite::Connection::open(p.join("ado.sqlite3")).unwrap();
    db.execute("DELETE FROM events", []).unwrap();
    db.close().unwrap();
    let mut a = Store::open(&p, false, true).unwrap();
    assert!(a.replay("t1ado_test").is_err());
    a.close().unwrap();
    let db = rusqlite::Connection::open(p.join("ado.sqlite3")).unwrap();
    db.execute_batch("CREATE TRIGGER surprise AFTER INSERT ON entities BEGIN SELECT 1; END;")
        .unwrap();
    db.close().unwrap();
    assert!(Store::open(&p, false, false).is_err());
    clean(p);
}
#[test]
fn safe_artifact_names() {
    for n in [
        "../escape",
        "/root",
        "a//b",
        "a/./b",
        "CON.txt",
        "com1",
        "AUX/x",
        "trailing.",
        "a\\b",
    ] {
        assert!(artifact_name(n).is_err(), "{n}");
    }
    artifact_name("source/setup_result.yaml").unwrap();
}
#[test]
fn running_charge_survives_reopen_and_cannot_be_reset_or_retried() {
    let p = root();
    let mut s = Store::open(&p, true, false).unwrap();
    let a = metaclaw_amplifier::t1::protocol::stage_allocation("smoke", "t1smk_test", AT).unwrap();
    ledger::initialize(&mut s, &a).unwrap();
    let resources = json!({"software_fixture":true});
    fn request<'a>(case: &'a str, resources: &'a serde_json::Value) -> ledger::Request<'a> {
        ledger::Request {
            family: "t1_trial",
            case,
            engine: "inert fixture",
            timeout: 120,
            heavy: false,
            resources,
            at: AT,
        }
    }
    let reservation = ledger::reserve(&mut s, request("t1smk_b00_t01_a1", &resources)).unwrap();
    s.close().unwrap();
    let mut s = Store::open(&p, false, false).unwrap();
    let usage = ledger::snapshot(&s).unwrap();
    assert_eq!(usage["charged_seconds"], 120.);
    assert_eq!(usage["counts"]["t1_trial"], 1);
    assert_eq!(
        usage["unresolved_execution_ids"],
        json!([reservation["id"]])
    );
    assert!(ledger::reserve(&mut s, request("t1smk_b00_t01_a2", &resources)).is_err());
    let mut changed = a.clone();
    changed["total_seconds"] = json!(999);
    assert!(ledger::initialize(&mut s, &changed).is_err());
    let finished = ledger::finish(
        &mut s,
        &reservation,
        &json!({"cleanup_verified":true,"exit_code":0}),
        "process_completed",
        0.25,
        "2026-10-13T00:00:00.250Z",
    )
    .unwrap();
    assert!(
        ledger::finish(
            &mut s,
            &reservation,
            &json!({}),
            "process_completed",
            0.25,
            "2026-10-13T00:00:00.250Z"
        )
        .is_err()
    );
    assert!(ledger::reserve(&mut s, request("t1smk_b00_t01_a1", &resources)).is_err());
    assert_eq!(
        ledger::snapshot(&s).unwrap()["executions"],
        json!([finished])
    );
    for n in 2..=3 {
        let id = format!("t1smk_b00_t01_a{n}");
        let r = ledger::reserve(&mut s, request(&id, &resources)).unwrap();
        ledger::finish(
            &mut s,
            &r,
            &json!({"cleanup_verified":true}),
            "failed_or_interrupted",
            0.1,
            "2026-10-13T00:00:00.250Z",
        )
        .unwrap();
    }
    assert!(ledger::reserve(&mut s, request("t1smk_b00_t01_a4", &resources)).is_err());
    assert_eq!(ledger::snapshot(&s).unwrap()["counts"]["t1_trial"], 3);
    s.close().unwrap();
    clean(p);
}
#[test]
fn unknown_cleanup_retains_full_reserved_timeout() {
    let p = root();
    let mut store = Store::open(&p, true, false).unwrap();
    ledger::initialize(
        &mut store,
        &metaclaw_amplifier::t1::protocol::stage_allocation("smoke", "t1smk_unknown", AT).unwrap(),
    )
    .unwrap();
    let reservation = ledger::reserve(
        &mut store,
        ledger::Request {
            family: "t1_trial",
            case: "t1smk_b00_t01_a1",
            engine: "inert fixture",
            timeout: 120,
            heavy: false,
            resources: &json!({}),
            at: AT,
        },
    )
    .unwrap();
    let terminal = ledger::finish(
        &mut store,
        &reservation,
        &json!({"cleanup_verified":false}),
        "completion_unknown",
        0.25,
        AT,
    )
    .unwrap();
    assert!(terminal["elapsed_seconds"].is_null());
    assert_eq!(terminal["observed_elapsed_seconds"], 0.25);
    store.close().unwrap();
    let mut store = Store::open(&p, false, false).unwrap();
    let usage = ledger::snapshot(&store).unwrap();
    assert_eq!(usage["charged_seconds"], 120.);
    assert_eq!(
        usage["unresolved_execution_ids"],
        json!([reservation["id"]])
    );
    store.close().unwrap();
    clean(p);
}
