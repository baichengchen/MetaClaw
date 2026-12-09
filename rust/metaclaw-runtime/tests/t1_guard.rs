use metaclaw_amplifier::t1::{campaign, protocol};
use metaclaw_runtime::t1_service::guard::{self, Guard};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
};
static FIXTURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn fixture() -> (PathBuf, Value) {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/t1-guard-tests");
    fs::create_dir_all(&base).unwrap();
    let path = base.join(format!(
        "{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        FIXTURE.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
    ));
    fs::create_dir(&path).unwrap();
    let root = path.canonicalize().unwrap();
    for p in [
        "live-source/src",
        "live-model/ngspice",
        "snapshot/source/src",
        "snapshot/models/ngspice",
    ] {
        fs::create_dir_all(root.join(p)).unwrap();
    }
    for p in ["live-source/src/t1.rs", "snapshot/source/src/t1.rs"] {
        fs::write(root.join(p), b"explicit source fixture").unwrap();
    }
    for p in [
        "live-model/ngspice/cornerHBT.lib",
        "snapshot/models/ngspice/cornerHBT.lib",
    ] {
        fs::write(root.join(p), b"explicit model fixture").unwrap();
    }
    let c=campaign::create(&json!({"arm":"control","campaign_id":"t1ctl_fixture","pair_id":"pair_fixture","created_at":"2026-10-13T00:00:00.000Z","native_timeout_seconds":120,"model":"","endpoint":"","source_identity":{"contract_revision":protocol::REVISION,"model_revision":protocol::MODEL_REVISION,"ngspice_version":"ngspice-fixture","ngspice_executable":"C:/tools/t1_ngspice_fixture.exe","study60_schema":"metahz.rfic-60ghz-circuit-study/1","proposal_bounds":{"cq_ff":[25.0,60.0],"lq_ph":[50.0,130.0],"vcc_v":[1.2,1.5],"vbias_v":[1.05,1.15]}},"snapshot":{"directory":"snapshot","comparison":"direct_byte_equality","maximum_bytes":67108864,"sources":["src/t1.rs"],"models":["ngspice/cornerHBT.lib"]}})).unwrap();
    fs::write(root.join("campaign.yaml"), serde_json::to_vec(&c).unwrap()).unwrap();
    (root, c)
}
fn open(p: &std::path::Path, c: Value) -> Guard {
    Guard::open(
        p.into(),
        c,
        p.join("live-source"),
        p.join("live-model"),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap()
}
fn clean(p: PathBuf) {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/t1-guard-tests")
        .canonicalize()
        .unwrap();
    assert!(p.starts_with(&base) && p != base);
    fs::remove_dir_all(p).unwrap();
}
#[test]
fn arm_clock_is_immutable_and_deadline_does_not_reset() {
    let (p, c) = fixture();
    let g = open(&p, c.clone());
    let initial = fs::read(p.join("arm-start.yaml")).unwrap();
    assert!(g.remaining().unwrap() > 10000.);
    drop(g);
    let g = open(&p, c.clone());
    assert_eq!(fs::read(p.join("arm-start.yaml")).unwrap(), initial);
    drop(g);
    let mut start: Value = serde_yaml_ng::from_slice(&initial).unwrap();
    start["started_epoch_s"] = json!(1.);
    start["deadline_epoch_s"] = json!(10801.);
    fs::write(
        p.join("arm-start.yaml"),
        serde_json::to_vec(&start).unwrap(),
    )
    .unwrap();
    let g = open(&p, c.clone());
    assert!(g.cancelled().unwrap());
    assert!(g.before_launch().is_err());
    let marker = fs::read(p.join("deadline-reached.yaml")).unwrap();
    drop(g);
    let g = open(&p, c);
    assert!(g.before_model().is_err());
    assert_eq!(fs::read(p.join("deadline-reached.yaml")).unwrap(), marker);
    drop(g);
    clean(p);
}
#[test]
fn reconciliation_does_not_start_an_unused_arm_or_admit_dispatch() {
    let (p, c) = fixture();
    let g = Guard::for_reconciliation(
        p.clone(),
        c.clone(),
        p.join("live-source"),
        p.join("live-model"),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    g.source_identity().unwrap();
    assert!(!p.join("arm-start.yaml").exists());
    assert!(g.before_launch().is_err());
    assert!(g.before_model().is_err());
    drop(g);
    let running = open(&p, c.clone());
    let clock = fs::read(p.join("arm-start.yaml")).unwrap();
    drop(running);
    let g = Guard::for_reconciliation(
        p.clone(),
        c,
        p.join("live-source"),
        p.join("live-model"),
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    assert_eq!(clock, fs::read(p.join("arm-start.yaml")).unwrap());
    drop(g);
    clean(p);
}
#[test]
fn source_drift_is_terminal_and_first_reason_survives() {
    let (p, c) = fixture();
    let g = open(&p, c);
    g.source_identity().unwrap();
    g.before_launch().unwrap();
    fs::write(p.join("live-source/src/t1.rs"), b"changed source").unwrap();
    assert!(g.source_identity().is_err());
    let first = fs::read(p.join("arm-terminal.yaml")).unwrap();
    g.terminal("failed", "later_failure", "preserved separately")
        .unwrap();
    assert_eq!(fs::read(p.join("arm-terminal.yaml")).unwrap(), first);
    assert!(p.join("arm-terminal-2.yaml").is_file());
    fs::write(p.join("live-source/src/t1.rs"), b"explicit source fixture").unwrap();
    assert!(g.source_identity().is_err());
    drop(g);
    clean(p);
}
#[test]
fn cancellation_and_aggregate_headroom_refuse_before_dispatch() {
    let (p, c) = fixture();
    let g = open(&p, c);
    fs::write(p.join("cancel.requested"), b"owned fixture cancellation").unwrap();
    assert!(g.cancelled().unwrap());
    assert!(g.before_model().is_err());
    assert!(g.before_launch().is_err());
    drop(g);
    clean(p);
    let (p, c) = fixture();
    let g = open(&p, c);
    let f = fs::File::create(p.join("large-fixture.bin")).unwrap();
    f.set_len(4096).unwrap();
    drop(f);
    assert!(guard::tree_bytes(&p).unwrap() >= 4096);
    assert!(protocol::launch_storage_admissible(
        guard::ARM_BYTES - guard::HEADROOM - (32 << 20)
    ));
    assert!(!protocol::launch_storage_admissible(
        guard::ARM_BYTES - guard::HEADROOM - (32 << 20) + 1
    ));
    assert!(!protocol::launch_storage_admissible(u64::MAX));
    drop(g);
    clean(p);
}
#[test]
fn retained_clock_cannot_borrow_another_campaign() {
    let (p, c) = fixture();
    let g = open(&p, c.clone());
    drop(g);
    let mut start: Value =
        serde_yaml_ng::from_slice(&fs::read(p.join("arm-start.yaml")).unwrap()).unwrap();
    start["campaign_id"] = json!("t1ctl_foreign");
    fs::write(
        p.join("arm-start.yaml"),
        serde_json::to_vec(&start).unwrap(),
    )
    .unwrap();
    assert!(
        Guard::open(
            p.clone(),
            c,
            p.join("live-source"),
            p.join("live-model"),
            Arc::new(AtomicBool::new(false))
        )
        .is_err()
    );
    clean(p);
}

#[test]
fn explicit_reconciliation_binds_revision_and_never_erases_unknown_charge() {
    use metaclaw_amplifier::t1::search;
    use metaclaw_runtime::t1_service::{
        domain::CONTROLLER_KIND, journal::Journal, ledger, native::Config, recovery,
        runtime_boundary::RuntimeBoundary, store::Store,
    };
    for unknown in [false, true] {
        let (p, c) = fixture();
        let guard = open(&p, c.clone());
        let config = Config {
            worker_executable: PathBuf::from("C:/tools/metaclaw-t1-worker.exe"),
            ngspice_executable: PathBuf::from("C:/tools/t1_ngspice_fixture.exe"),
            expected_version: "ngspice-fixture".into(),
        };
        let mut boundary = RuntimeBoundary::new(guard, config).unwrap();
        let mut store = Store::open(&p, true, false).unwrap();
        ledger::initialize(&mut store, &c["allocation"]).unwrap();
        let candidate = search::fixed("control", "baseline").unwrap();
        let state=store.save(CONTROLLER_KIND,&json!({"id":c["id"],"schema":"ado.domain-feedback/1","campaign":c,"status":"failed","pending":{"kind":"evaluation","candidate_id":candidate["id"],"fresh":false},"candidates":[candidate],"error":"fixture interruption"}),None,"fixture_pending","2026-10-13T00:00:00.000Z",&Default::default()).unwrap();
        let trial = search::reserve(
            &c,
            &candidate,
            &candidate["parameters"]["indices"],
            1,
            1,
            None,
            "2026-10-13T00:00:00.000Z",
        )
        .unwrap();
        let trial = Journal::new(&mut store, "t1ctl_fixture", "control")
            .unwrap()
            .reserve(&trial, "2026-10-13T00:00:00.000Z")
            .unwrap();
        if unknown {
            ledger::reserve(
                &mut store,
                ledger::Request {
                    family: "t1_trial",
                    case: trial["id"].as_str().unwrap(),
                    engine: "inert never dispatched",
                    timeout: 120,
                    heavy: false,
                    resources: &json!({"software_fixture":true}),
                    at: "2026-10-13T00:00:00.000Z",
                },
            )
            .unwrap();
        }
        let before = ledger::snapshot(&store).unwrap();
        assert!(
            recovery::reconcile(
                &p,
                &c,
                &mut store,
                &mut boundary,
                "stale fixture decision",
                Some(99)
            )
            .is_err()
        );
        assert_eq!(store.get("t1ctl_fixture", None).unwrap().unwrap(), state);
        let result = recovery::reconcile(
            &p,
            &c,
            &mut store,
            &mut boundary,
            "Owned fixture stopped; inspect exact receipt",
            Some(1),
        );
        if unknown {
            assert!(result.is_err());
            assert_eq!(store.get("t1ctl_fixture", None).unwrap().unwrap(), state);
            assert!(
                !boundary.close_receipt(&store).unwrap()["cleanup_verified"]
                    .as_bool()
                    .unwrap()
            );
        } else {
            let result = result.unwrap();
            assert_eq!(result["resolved_trials"][0]["status"], "not_launched");
            let updated = store.get("t1ctl_fixture", None).unwrap().unwrap();
            assert!(updated["pending"].is_null());
            assert_eq!(updated["retry_operation"], state["pending"]);
            assert_eq!(updated["revision"], 2);
            assert!(p.join("reconciliation_2.yaml").is_file());
        }
        assert_eq!(ledger::snapshot(&store).unwrap(), before);
        store.close().unwrap();
        drop(boundary);
        clean(p);
    }
}
