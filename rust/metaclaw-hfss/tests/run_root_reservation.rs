//! One run root has one owner inside a ledger: a new native ownership key never
//! adopts a root another key reserved, in memory, after a durable reopen and
//! through the public client entry. Filesystem-only public-path fixtures: no
//! Python, HFSS, worker or native process runs.
use metaclaw_contracts::{ApiError, ErrorCode, Seconds};
use metaclaw_hfss::{
    Command, HfssClient, LedgerState, NativeRequest, NativeStatus, Operation, OperationLedger,
    PlanIdentity, Reply, WorkerConfig,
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
        "metaclaw-hfss-root-owner-{label}-{}-{nanos}",
        std::process::id()
    ))
}

fn solve(request: &str, key: &str) -> Command {
    let mut command = Command::new(Operation::SolveFresh, request, key, "session-1");
    command.expected_model_sha256 = Some("a".repeat(64));
    command.expected_source_sha256 = Some("b".repeat(64));
    command.output_scope_sha256 = Some("c".repeat(64));
    command.payload_ref = Some("payload.json".to_string());
    command
}

fn scope(root: &str) -> Value {
    json!({"run_root": root, "original_run_root": null, "plan_identity": {"physical": "d".repeat(64)}})
}

/// A completed software-fixture reply; it describes no actual native run.
fn completed(command: &Command) -> Reply {
    let placeholder = ApiError::new(ErrorCode::NativeFailure, "replaced below");
    let mut reply = Reply::failure(command, NativeStatus::Failed, placeholder);
    reply.native_status = NativeStatus::Completed;
    reply.error = None;
    reply.run_id = Some("design-x".to_string());
    reply.solve_id = Some("design-x".to_string());
    reply
}

/// The earlier key is named; nothing is reserved for the refused key.
fn refused(ledger: &OperationLedger, command: &Command, scope: &Value, owner: &str) {
    let error = ledger.begin(command, scope).unwrap_err();
    assert_eq!(error.code, ErrorCode::ProtocolMismatch, "{error:?}");
    assert!(
        error.message.contains(&format!("operation key {owner}")),
        "{error:?}"
    );
    assert_eq!(ledger.state(&command.operation_key).unwrap(), None);
}

#[test]
fn durable_reopening_inspects_every_earlier_reservation() {
    for prior in ["in_flight", "completed", "unknown"] {
        let root = scratch(prior);
        let run = scope("C:\\runs\\one");
        let owner = solve("request-1", "operation-1");
        let earlier = OperationLedger::durable(&root).unwrap();
        earlier.begin(&owner, &run).unwrap();
        match prior {
            "completed" => earlier.finish(&owner, &completed(&owner)).unwrap(),
            "unknown" => {
                let lost = ApiError::new(ErrorCode::NativeFailure, "lost");
                let reply = Reply::failure(&owner, NativeStatus::Unknown, lost);
                earlier.finish(&owner, &reply).unwrap();
            }
            _ => {}
        }
        drop(earlier);
        // The next process never touched operation-1 in memory; the durable record still owns the root.
        let reopened = OperationLedger::durable(&root).unwrap();
        refused(
            &reopened,
            &solve("request-2", "operation-2"),
            &run,
            "operation-1",
        );
        // Windows-equivalent spellings of one directory are the same root.
        refused(
            &reopened,
            &solve("request-3", "operation-3"),
            &scope("c:/runs/ONE/"),
            "operation-1",
        );
        assert_eq!(reopened.records().unwrap().len(), 1);
        assert_eq!(
            reopened.unresolved_keys().unwrap().is_empty(),
            prior == "completed"
        );
        // The owning key keeps its durable semantics: replay, or unknown completion.
        let retry = solve("request-retry", "operation-1");
        if prior == "completed" {
            let answered = reopened.begin(&retry, &run).unwrap().unwrap();
            assert_eq!(answered.solve_id.as_deref(), Some("design-x"));
        } else {
            assert_eq!(
                reopened.begin(&retry, &run).unwrap_err().code,
                ErrorCode::UnknownCompletion
            );
        }
        // Two genuinely different roots are two owners.
        let free = reopened.begin(&solve("request-4", "operation-4"), &scope("C:\\runs\\two"));
        assert!(free.unwrap().is_none());
        assert_eq!(
            reopened.state("operation-4").unwrap(),
            Some(LedgerState::InFlight)
        );
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn lexical_aliases_of_a_reserved_root_are_refused_after_a_durable_reopen() {
    let root = scratch("alias");
    let owner = solve("request-1", "k1");
    OperationLedger::durable(&root)
        .unwrap()
        .begin(&owner, &scope("C:\\runs\\one"))
        .unwrap();
    let aliases = [
        "C:\\runs\\.\\one",
        "C:\\runs\\temp\\..\\one",
        "C:\\runs\\one\\.",
        "c:/RUNS/one",
        "C:\\..\\runs\\one\\",
    ];
    for (index, alias) in aliases.iter().enumerate() {
        // Every reopening process sees the same owner through every spelling.
        let reopened = OperationLedger::durable(&root).unwrap();
        let key = format!("alias-{index}");
        refused(&reopened, &solve("request-2", &key), &scope(alias), "k1");
    }
    let reopened = OperationLedger::durable(&root).unwrap();
    assert!(
        reopened
            .begin(&solve("request-3", "k3"), &scope("C:\\runs\\one\\.."))
            .unwrap()
            .is_none()
    );
    assert_eq!(reopened.records().unwrap().len(), 2);
    fs::remove_dir_all(root).unwrap();
}

fn config(root: &Path) -> WorkerConfig {
    fs::create_dir_all(root.join("python/metaclaw_solvers/hfss")).unwrap();
    fs::write(
        root.join("python/metaclaw_solvers/hfss/worker.py"),
        "# Never executed\n",
    )
    .unwrap();
    WorkerConfig {
        python: std::env::current_exe().unwrap(), // existing file only; never launched
        python_root: root.join("python"),
        session_root: root.join("session"),
    }
}

fn request(root: &Path, key: &str) -> NativeRequest {
    let digest = "a".repeat(64);
    NativeRequest {
        simir: json!({"software_fixture": true}),
        run_root: root.join("native-run"),
        timeout: Seconds::new(60.0).unwrap(),
        identity: PlanIdentity {
            physical: digest.clone(),
            source: digest.clone(),
            output_scope: digest.clone(),
            numerics: digest.clone(),
            request: digest.clone(),
            environment: digest,
        },
        operation_key: Some(key.to_string()),
    }
}

fn launched(config: &WorkerConfig) -> usize {
    ["commands", "runs"]
        .iter()
        .map(|name| {
            fs::read_dir(config.session_root.join(name))
                .unwrap()
                .count()
        })
        .sum()
}

#[test]
fn public_client_refuses_a_second_owner_before_any_worker_and_after_resume() {
    let root = scratch("client");
    let config = config(&root);
    let mut client = HfssClient::open(config.clone()).unwrap();
    // k0 recorded as the client records one completed solve of `native-run`; no worker ran.
    let mut k0 = client.command(Operation::SolveFresh);
    k0.operation_key = "campaign-step-k0".to_string();
    k0.expected_model_sha256 = Some("a".repeat(64));
    k0.expected_source_sha256 = Some("a".repeat(64));
    k0.output_scope_sha256 = Some("a".repeat(64));
    k0.payload_ref = Some("payload.json".to_string());
    k0.validate().unwrap();
    let identity = serde_json::to_value(&request(&root, "campaign-step-k0").identity).unwrap();
    let reserved = json!({"run_root": root.join("native-run").to_str().unwrap(),
        "original_run_root": null, "plan_identity": identity});
    client.ledger().begin(&k0, &reserved).unwrap();
    client.ledger().finish(&k0, &completed(&k0)).unwrap();
    // k1 names the identical root through the public entry: refused before any worker, naming k0.
    let error = client
        .solve_fresh(request(&root, "campaign-step-k1"))
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ProtocolMismatch, "{error:?}");
    assert!(error.message.contains("campaign-step-k0"), "{error:?}");
    let error = client
        .extract(
            request(&root, "campaign-step-k1"),
            &root.join("original-run"),
        )
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ProtocolMismatch, "{error:?}");
    assert_eq!(client.ledger().state("campaign-step-k1").unwrap(), None);
    assert_eq!(launched(&config), 0);
    assert!(client.reconcile("campaign-step-k1").is_err());
    let close = client.close().unwrap();
    let keys: Vec<&str> = close
        .operations
        .iter()
        .map(|row| row.operation_key.as_str())
        .collect();
    assert_eq!(keys, ["campaign-step-k0"]);
    // A resumed owner reads the same durable reservation and refuses the same way.
    let mut resumed = HfssClient::resume(config.clone(), &[]).unwrap();
    let error = resumed
        .solve_fresh(request(&root, "campaign-step-k1"))
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ProtocolMismatch, "{error:?}");
    assert!(error.message.contains("campaign-step-k0"), "{error:?}");
    assert_eq!(launched(&config), 0);
    assert!(resumed.reconcile("campaign-step-k1").is_err());
    let close = resumed.close().unwrap();
    assert_eq!(close.operations.len(), 1);
    assert!(close.unknown_operations.is_empty());
    fs::remove_dir_all(root).unwrap();
}
