//! Explicit close judges cleanup only from release facts bound into each
//! terminal reply. Ledger records only; no Python worker or AEDT is launched,
//! and the release facts below are software fixtures, not native evidence.
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_hfss::{
    Command, HfssClient, NativeStatus, Operation, OperationLedger, Reply, WorkerConfig,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

fn scratch(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "metaclaw-hfss-close-{label}-{}-{nanos}",
        std::process::id()
    ))
}

/// An open client whose worker is never launched by these tests.
fn open_client(root: &Path) -> HfssClient {
    fs::create_dir_all(root.join("python/metaclaw_solvers/hfss")).unwrap();
    fs::write(
        root.join("python/metaclaw_solvers/hfss/worker.py"),
        "# Never executed\n",
    )
    .unwrap();
    HfssClient::open(WorkerConfig {
        python: std::env::current_exe().unwrap(), // existing file only; never launched
        python_root: root.join("python"),
        session_root: root.join("session"),
    })
    .unwrap()
}

/// A solve command with synthetic contract-shaped digests, not a real model.
fn solve(client: &HfssClient) -> Command {
    let mut command = client.command(Operation::SolveFresh);
    command.expected_model_sha256 = Some("a".repeat(64));
    command.expected_source_sha256 = Some("b".repeat(64));
    command.output_scope_sha256 = Some("c".repeat(64));
    command.payload_ref = Some("payload.json".into());
    command
}

fn facts(native: Option<bool>, supervisor: Option<bool>, host: Option<bool>) -> Value {
    json!({"cleanup": {"schema": metaclaw_hfss::protocol::CLEANUP_SCHEMA,
        "native_session_release": native, "supervisor_job_release": supervisor,
        "host_job_release": host}})
}

fn completed(command: &Command, payload: Option<Value>) -> Reply {
    let mut reply = Reply::failure(
        command,
        NativeStatus::Failed,
        ApiError::new(ErrorCode::NativeFailure, "replaced below"),
    );
    reply.native_status = NativeStatus::Completed;
    reply.error = None;
    reply.run_id = Some("design-owned".into());
    reply.solve_id = Some("design-owned".into());
    reply.payload = payload;
    reply
}

fn record(client: &HfssClient, command: &Command, reply: &Reply) {
    let scope = json!({"run_root": "C:\\runs\\native"});
    client.ledger().begin(command, &scope).unwrap();
    client.ledger().finish(command, reply).unwrap();
}

#[test]
fn completed_run_with_session_and_job_release_closes_verified() {
    let root = scratch("verified");
    let mut client = open_client(&root);
    let command = solve(&client);
    let reply = completed(&command, Some(facts(Some(true), Some(true), Some(true))));
    record(&client, &command, &reply);
    let close = client.close().unwrap();
    assert!(close.workers_reaped && close.cleanup_verified, "{close:?}");
    let verdict = close.operations[0].assessment.as_ref().unwrap();
    assert_eq!(
        verdict.basis,
        "native_session_and_owned_process_tree_release"
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn completed_status_without_release_facts_is_unverified() {
    let root = scratch("absent");
    let mut client = open_client(&root);
    let command = solve(&client);
    record(&client, &command, &completed(&command, None));
    let close = client.close().unwrap();
    assert!(!close.cleanup_verified, "{close:?}");
    let verdict = close.operations[0].assessment.as_ref().unwrap();
    assert_eq!(verdict.missing, ["cleanup_evidence"]);
    assert!(close.unknown_operations.is_empty());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn completed_run_with_failed_native_release_is_unverified() {
    let root = scratch("failed-release");
    let mut client = open_client(&root);
    let command = solve(&client);
    let reply = completed(&command, Some(facts(Some(false), Some(true), Some(true))));
    record(&client, &command, &reply);
    let close = client.close().unwrap();
    assert!(!close.cleanup_verified, "{close:?}");
    let verdict = close.operations[0].assessment.as_ref().unwrap();
    assert_eq!(verdict.failed, ["native_session_release"]);
    assert_eq!(verdict.missing, ["native_session_release"]);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn failed_execution_relies_on_job_release_without_native_acknowledgement() {
    let root = scratch("job");
    let mut client = open_client(&root);
    let command = solve(&client);
    let mut reply = Reply::failure(
        &command,
        NativeStatus::Failed,
        ApiError::new(ErrorCode::NativeFailure, "native solve failed"),
    );
    reply.payload = Some(facts(Some(false), Some(true), None));
    record(&client, &command, &reply);
    let close = client.close().unwrap();
    assert!(close.cleanup_verified, "{close:?}");
    let verdict = close.operations[0].assessment.as_ref().unwrap();
    assert_eq!(verdict.basis, "owned_process_tree_release");
    assert_eq!(verdict.native_session_release, Some(false));
    assert_eq!(verdict.failed, ["native_session_release"]);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn work_free_commands_own_no_native_resources() {
    let root = scratch("work-free");
    let mut client = open_client(&root);
    let refused = solve(&client);
    let not_run = Reply::failure(&refused, NativeStatus::NotRun, ApiError::invalid("refused"));
    record(&client, &refused, &not_run);
    let mut plan = client.command(Operation::Plan);
    plan.payload_ref = Some("payload.json".into());
    let planned = Reply::failure(&plan, NativeStatus::NotRun, ApiError::invalid("bad plan"));
    record(&client, &plan, &planned);
    let close = client.close().unwrap();
    assert!(close.cleanup_verified, "{close:?}");
    for operation in &close.operations {
        let verdict = operation.assessment.as_ref().unwrap();
        assert_eq!(verdict.basis, "no_native_work");
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn lost_or_unknown_operations_are_never_cleanup_verified() {
    let root = scratch("unknown");
    let mut client = open_client(&root);
    let lost = solve(&client);
    let scope = json!({"run_root": "C:\\runs\\lost"});
    client.ledger().begin(&lost, &scope).unwrap();
    let unknown = solve(&client);
    let reply = Reply::failure(
        &unknown,
        NativeStatus::Unknown,
        ApiError::new(ErrorCode::NativeFailure, "transport lost"),
    );
    record(&client, &unknown, &reply);
    let close = client.close().unwrap();
    assert!(!close.cleanup_verified, "{close:?}");
    assert_eq!(close.unknown_operations.len(), 2);
    for operation in &close.operations {
        assert!(!operation.cleanup_verified(), "{operation:?}");
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn recorded_release_facts_survive_a_restarted_ledger_and_retries() {
    let root = scratch("restart");
    let mut client = open_client(&root);
    let command = solve(&client);
    let reply = completed(&command, Some(facts(None, Some(false), Some(true))));
    record(&client, &command, &reply);
    assert!(!client.close().unwrap().cleanup_verified);
    // A new process reads the same durable ledger and still sees the facts.
    let restarted = OperationLedger::durable(root.join("session/ledger")).unwrap();
    let records = restarted.records().unwrap();
    let verdict = records[0].reply.as_ref().unwrap().cleanup_assessment();
    assert!(!verdict.cleanup_verified);
    assert_eq!(verdict.failed, ["supervisor_job_release"]);
    assert_eq!(verdict.missing, ["native_session_release"]);
    // A retry is answered with the original facts; it adds no evidence of its own.
    let mut retry = command.clone();
    retry.request_id = "retry-request".into();
    let scope = json!({"run_root": "C:\\runs\\native"});
    let answered = restarted.begin(&retry, &scope).unwrap().unwrap();
    assert_eq!(answered.cleanup_assessment().failed, verdict.failed);
    assert_eq!(restarted.records().unwrap().len(), 1);
    fs::remove_dir_all(root).unwrap();
}
