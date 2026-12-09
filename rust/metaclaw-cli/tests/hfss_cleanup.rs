//! Public-client regression: a terminal operation is not native shutdown proof.
//! These cases use ledger records only. No Python worker or AEDT is launched.
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_hfss::{HfssClient, NativeStatus, Operation, Reply, WorkerConfig};
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

fn client(label: &str) -> (HfssClient, PathBuf) {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/rust-tests")
        .join(format!(
            "hfss-cleanup-{label}-{}-{nanos}",
            std::process::id()
        ));
    fs::create_dir_all(root.join("python/metaclaw_solvers/hfss")).unwrap();
    fs::write(
        root.join("python/metaclaw_solvers/hfss/worker.py"),
        "# Never executed\n",
    )
    .unwrap();
    let client = HfssClient::open(WorkerConfig {
        python: std::env::current_exe().unwrap(), // existing file only; never launched
        python_root: root.join("python"),
        session_root: root.join("session"),
    })
    .unwrap();
    (client, root)
}

fn terminal_case(label: &str, completed: bool) {
    let (mut client, root) = client(label);
    let mut command = client.command(Operation::SolveFresh);
    // Synthetic contract values, not a content audit or real model identity.
    command.expected_model_sha256 = Some("a".repeat(64));
    command.expected_source_sha256 = Some("b".repeat(64));
    command.output_scope_sha256 = Some("c".repeat(64));
    command.payload_ref = Some("payload.json".into());
    command.validate().unwrap();
    client
        .ledger()
        .begin(&command, &json!({"run_root":root.join("native-run")}))
        .unwrap();
    let mut reply = Reply::failure(
        &command,
        NativeStatus::Failed,
        ApiError::new(ErrorCode::CleanupFailed, "owned native cleanup failed"),
    );
    if completed {
        reply.native_status = NativeStatus::Completed;
        reply.error = None;
        reply.run_id = Some("native-owned".into());
        reply.solve_id = Some("native-owned".into());
        // Deliberately no cleanup evidence. Completion cannot substitute for it.
    } else {
        reply.payload = Some(json!({"native_cleanup":{"cleaned":false},
            "host_process_release_verified":false}));
    }
    client.ledger().finish(&command, &reply).unwrap();
    let close = client.close().unwrap();
    fs::write(
        root.join("close.json"),
        serde_json::to_vec_pretty(&close).unwrap(),
    )
    .unwrap();
    assert!(close.workers_reaped); // no workers were started by this fixture
    assert!(
        !close.cleanup_verified,
        "terminal ledger status cannot verify native cleanup: {close:?}"
    );
}

#[test]
fn failed_native_cleanup_is_not_verified_by_explicit_close() {
    terminal_case("failed", false);
}

#[test]
fn completed_native_status_with_absent_cleanup_is_not_verified() {
    terminal_case("absent", true);
}
