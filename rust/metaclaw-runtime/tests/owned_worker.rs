use metaclaw_contracts::{ExecutionKind, OwnerIdentity};
use metaclaw_runtime::{JsonOutputPolicy, OwnedWorker, WorkerSpec, atomic_json_new};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn fixture(mode: &str) -> WorkerSpec {
    let id = format!(
        "{}-{}-{}",
        std::process::id(),
        mode,
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/rust-worker-tests");
    fs::create_dir_all(&base).unwrap();
    WorkerSpec {
        schema: "metaclaw.worker.request/1".into(),
        owner: OwnerIdentity {
            case_id: "software-process-fixture".into(),
            run_id: id.clone(),
            source_id: "test-worker".into(),
            output_scope_id: "completion-json".into(),
        },
        execution_kind: ExecutionKind::SoftwareDiagnostic,
        executable: std::env::current_exe().unwrap(),
        args: vec![
            "--ignored".into(),
            "--exact".into(),
            "worker_fixture".into(),
            "--nocapture".into(),
        ],
        working_directory: base.clone(),
        run_directory: base.join(id),
        environment: BTreeMap::from([("METACLAW_FIXTURE_MODE".into(), mode.into())]),
        output: JsonOutputPolicy {
            relative_path: "output.json".into(),
            pointer: "/done".into(),
            expected: true.into(),
        },
        leaf_worker: true,
        cooperative_cancellation: true,
    }
}

#[test]
#[ignore = "subprocess fixture selected only by the owned-worker tests"]
fn worker_fixture() {
    let Some(mode) = std::env::var_os("METACLAW_FIXTURE_MODE") else {
        return;
    };
    let root = PathBuf::from(std::env::var_os("METACLAW_WORKER_DIRECTORY").unwrap());
    if mode == "cancel" {
        let cancel = PathBuf::from(std::env::var_os("METACLAW_CANCEL_PATH").unwrap());
        while !cancel.exists() {
            thread::sleep(Duration::from_millis(5));
        }
    }
    if mode == "force" {
        thread::sleep(Duration::from_secs(60));
    }
    if mode == "failure" {
        std::process::exit(17);
    }
    if mode == "wrong" {
        atomic_json_new(
            &root.join("output.json"),
            &serde_json::json!({"done":false}),
        )
        .unwrap();
        return;
    }
    atomic_json_new(&root.join("output.json"), &serde_json::json!({"done":true})).unwrap();
}

#[test]
fn complete_cycles_reap_and_preserve_unrelated_child() {
    let mut foreign = OwnedWorker::spawn(fixture("cancel")).unwrap();
    let foreign_pid = foreign.identity().pid;
    for _ in 0..5 {
        let spec = fixture("ok");
        let root = spec.run_directory.clone();
        let receipt = OwnedWorker::spawn(spec).unwrap().wait().unwrap();
        assert_eq!(receipt.exit_code, Some(0));
        assert!(receipt.output_policy_verified);
        assert!(receipt.cleanup.worker_reaped);
        assert_ne!(receipt.process.pid, foreign_pid);
        assert!(!receipt.numerical_qualification_claimed);
        assert!(root.join("receipt.json").is_file());
        let sum: f64 = receipt.phases.iter().map(|p| p.duration_s()).sum();
        assert!((sum - receipt.observed_request_to_cleanup_s.get()).abs() < 1e-9);
    }
    let receipt = foreign.cancel_and_wait().unwrap();
    assert!(receipt.output_policy_verified);
    assert!(!receipt.cleanup.forced_root_termination);
}
#[test]
fn output_mismatch_is_not_success() {
    let receipt = OwnedWorker::spawn(fixture("wrong"))
        .unwrap()
        .wait()
        .unwrap();
    assert!(!receipt.output_policy_verified);
    assert!(receipt.observed_request_to_verified_output_s.is_none());
    assert!(receipt.error.is_some());
    assert!(receipt.cleanup.worker_reaped);
}
#[test]
fn worker_failure_retains_exit_and_logs() {
    let receipt = OwnedWorker::spawn(fixture("failure"))
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(receipt.exit_code, Some(17));
    assert!(!receipt.output_policy_verified);
}
#[test]
fn cancellation_is_explicit_and_reaped() {
    let receipt = OwnedWorker::spawn(fixture("cancel"))
        .unwrap()
        .cancel_and_wait()
        .unwrap();
    assert!(receipt.cleanup.cancellation_requested);
    assert!(receipt.cleanup.worker_reaped);
}
#[test]
fn leaf_termination_is_owned_only() {
    let receipt = OwnedWorker::spawn(fixture("force"))
        .unwrap()
        .terminate_leaf_and_wait()
        .unwrap();
    assert!(receipt.cleanup.forced_root_termination);
    assert!(receipt.cleanup.worker_reaped);
    assert!(!receipt.output_policy_verified);
}
#[test]
fn existing_directory_and_traversal_rejected() {
    let mut spec = fixture("ok");
    spec.output.relative_path = "../other.json".into();
    assert!(spec.validate().is_err());
    let spec = fixture("ok");
    fs::create_dir(&spec.run_directory).unwrap();
    assert!(OwnedWorker::spawn(spec).is_err());
}
#[test]
fn drop_requests_cancel_and_reaps() {
    let spec = fixture("cancel");
    let root = spec.run_directory.clone();
    drop(OwnedWorker::spawn(spec).unwrap());
    assert!(root.join("output.json").is_file());
    assert!(root.join("cancel.requested.json").is_file());
}
#[test]
fn atomic_artifact_cannot_overwrite_evidence() {
    let spec = fixture("atomic");
    fs::create_dir(&spec.run_directory).unwrap();
    let path = spec.run_directory.join("kept.json");
    atomic_json_new(&path, &1).unwrap();
    assert!(atomic_json_new(&path, &2).is_err());
    assert_eq!(fs::read_to_string(path).unwrap(), "1\n");
}

#[test]
fn invalid_owner_and_unknown_protocol_fields_rejected() {
    let mut spec = fixture("ok");
    spec.owner.run_id = "".into();
    assert!(spec.validate().is_err());
    let mut value = serde_json::to_value(fixture("ok")).unwrap();
    value["hidden_override"] = true.into();
    assert!(serde_json::from_value::<WorkerSpec>(value).is_err());
}

#[test]
fn spawn_failure_retains_launch_error() {
    let mut spec = fixture("bad-image");
    let bad = spec
        .working_directory
        .join(format!("bad-image-{}.exe", spec.owner.run_id));
    fs::write(&bad, b"not an executable").unwrap();
    spec.executable = bad;
    let root = spec.run_directory.clone();
    assert!(OwnedWorker::spawn(spec).is_err());
    assert!(root.join("launch-error.json").is_file());
    assert!(root.join("request.json").is_file());
}

#[test]
fn unsupported_cancellation_returns_without_dropping_owner() {
    let mut spec = fixture("ok");
    spec.cooperative_cancellation = false;
    spec.leaf_worker = false;
    let mut worker = OwnedWorker::spawn(spec).unwrap();
    assert_eq!(
        worker.cancel_and_wait().unwrap_err().code,
        metaclaw_contracts::ErrorCode::Unsupported
    );
    assert_eq!(
        worker.terminate_leaf_and_wait().unwrap_err().code,
        metaclaw_contracts::ErrorCode::Unsupported
    );
    assert!(worker.wait().unwrap().output_policy_verified);
}

#[test]
fn external_cancel_is_forwarded_to_the_exact_owned_worker_and_reaped() {
    let spec = fixture("cancel");
    let root = spec.run_directory.clone();
    let external = root.with_extension("external-cancel.json");
    let worker = OwnedWorker::spawn(spec).unwrap();
    atomic_json_new(&external,&serde_json::json!({"schema":"metaclaw.worker.cancel/1","requested":true,"run_id":"outer-owner"})).unwrap();
    let receipt = worker.wait_with_external_cancel(&external).unwrap();
    assert!(receipt.cleanup.cancellation_requested && receipt.cleanup.worker_reaped);
    assert!(!receipt.cleanup.forced_root_termination);
    fs::remove_file(external).unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn corrupt_external_cancel_still_joins_and_retains_control_error() {
    let spec = fixture("cancel");
    let root = spec.run_directory.clone();
    let external = root.with_extension("external-cancel.json");
    let worker = OwnedWorker::spawn(spec).unwrap();
    fs::write(&external, b"bad-control").unwrap();
    let error = worker.wait_with_external_cancel(&external).unwrap_err();
    assert_eq!(error.code, metaclaw_contracts::ErrorCode::UnknownCompletion);
    let receipt: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("receipt.json")).unwrap()).unwrap();
    assert_eq!(receipt["cleanup"]["worker_reaped"], true);
    assert_eq!(receipt["cleanup"]["cancellation_requested"], true);
    assert!(root.join("external-cancel-error.json").is_file());
    fs::remove_file(external).unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn absent_external_cancel_preserves_normal_completion() {
    let spec = fixture("ok");
    let root = spec.run_directory.clone();
    let external = root.with_extension("absent.json");
    let receipt = OwnedWorker::spawn(spec)
        .unwrap()
        .wait_with_external_cancel(&external)
        .unwrap();
    assert!(receipt.cleanup.worker_reaped && receipt.output_policy_verified);
    assert!(!receipt.cleanup.cancellation_requested);
    fs::remove_dir_all(root).unwrap();
}
