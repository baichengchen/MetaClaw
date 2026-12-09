use metaclaw_amplifier::t1::{protocol, search};
use metaclaw_runtime::t1_service::{
    journal::{Journal, Outcome},
    ledger,
    store::Store,
};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
const AT: &str = "2026-10-13T00:00:00.000Z";
fn root() -> PathBuf {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/t1-journal-tests");
    fs::create_dir_all(&base).unwrap();
    let path = base.join(format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&path).unwrap();
    path.canonicalize().unwrap()
}
fn clean(path: PathBuf) {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/t1-journal-tests")
        .canonicalize()
        .unwrap();
    assert!(path.starts_with(&base) && path != base);
    fs::remove_dir_all(path).unwrap();
}
fn reservation(attempt: u64) -> Value {
    let campaign = json!({"id":"t1ctl_fixture","arm":"control"});
    let fixed = search::fixed("control", "baseline").unwrap();
    search::reserve(
        &campaign,
        &fixed,
        &fixed["parameters"]["indices"],
        1,
        attempt,
        None,
        AT,
    )
    .unwrap()
}
#[test]
fn unknown_charge_and_stale_trial_cannot_be_relabelled_or_retried() {
    let p = root();
    let mut s = Store::open(&p, true, false).unwrap();
    ledger::initialize(
        &mut s,
        &protocol::allocation("control", "t1ctl_fixture", AT, 120).unwrap(),
    )
    .unwrap();
    let trial = Journal::new(&mut s, "t1ctl_fixture", "control")
        .unwrap()
        .reserve(&reservation(1), AT)
        .unwrap();
    let receipt = ledger::reserve(
        &mut s,
        ledger::Request {
            family: "t1_trial",
            case: trial["id"].as_str().unwrap(),
            engine: "inert fixture",
            timeout: 120,
            heavy: true,
            resources: &json!({"software_fixture":true}),
            at: AT,
        },
    )
    .unwrap();
    s.close().unwrap();
    let mut s = Store::open(&p, false, false).unwrap();
    {
        let mut j = Journal::new(&mut s, "t1ctl_fixture", "control").unwrap();
        assert_eq!(j.resolution(&trial, "t1_trial").unwrap()["kind"], "blocked");
        assert!(
            j.finish(
                &trial,
                "t1_trial",
                Outcome {
                    status: "not_launched",
                    measurements: None,
                    error: Some(&json!({"type":"Fake","message":""})),
                    recovered: true,
                    at: AT
                }
            )
            .is_err()
        );
        assert!(j.reserve(&reservation(2), AT).is_err());
        assert!(j.resolution(&trial, "model").is_err());
    }
    ledger::finish(
        &mut s,
        &receipt,
        &json!({"cleanup_verified":true}),
        "failed_or_interrupted",
        0.2,
        AT,
    )
    .unwrap();
    {
        let mut j = Journal::new(&mut s, "t1ctl_fixture", "control").unwrap();
        let finished = j
            .finish(
                &trial,
                "t1_trial",
                Outcome {
                    status: "interrupted",
                    measurements: None,
                    error: Some(
                        &json!({"type":"InterruptedError","message":"Fixture cancellation"}),
                    ),
                    recovered: false,
                    at: AT,
                },
            )
            .unwrap();
        assert_eq!(finished["charged"], true);
        assert_eq!(finished["native"]["execution_id"], receipt["id"]);
        assert_eq!(finished["revision"], 2);
        assert!(j.resolution(&trial, "t1_trial").is_err());
        assert!(j.reserve(&reservation(1), AT).is_err());
        let retry = j.reserve(&reservation(2), AT).unwrap();
        assert_eq!(
            j.resolution(&retry, "t1_trial").unwrap()["kind"],
            "not_launched"
        );
        assert_eq!(j.trials().unwrap().len(), 2);
    }
    assert!(Journal::new(&mut s, "t1ado_fixture", "ado").is_err());
    s.close().unwrap();
    clean(p);
}
#[test]
fn not_launched_requires_authoritative_absent_charge_and_foreign_row_refuses() {
    let p = root();
    let mut s = Store::open(&p, true, false).unwrap();
    ledger::initialize(
        &mut s,
        &protocol::allocation("control", "t1ctl_fixture", AT, 120).unwrap(),
    )
    .unwrap();
    {
        let mut j = Journal::new(&mut s, "t1ctl_fixture", "control").unwrap();
        let t = j.reserve(&reservation(1), AT).unwrap();
        let end=j.finish(&t,"t1_trial",Outcome{status:"not_launched",measurements:None,error:Some(&json!({"type":"NotLaunched","message":"No ledger receipt; no native process was started"})),recovered:false,at:AT}).unwrap();
        assert_eq!(end["charged"], false);
        assert!(end["native"].is_null());
    }
    let c = json!({"id":"t1ado_foreign","arm":"ado"});
    let candidate = search::fixed("ado", "baseline").unwrap();
    let foreign = search::reserve(
        &c,
        &candidate,
        &candidate["parameters"]["indices"],
        1,
        1,
        None,
        AT,
    )
    .unwrap();
    s.save(
        "rfic_t1_trial",
        &foreign,
        None,
        "fixture",
        AT,
        &Default::default(),
    )
    .unwrap();
    assert!(
        Journal::new(&mut s, "t1ctl_fixture", "control")
            .unwrap()
            .trials()
            .is_err()
    );
    s.close().unwrap();
    clean(p);
}
