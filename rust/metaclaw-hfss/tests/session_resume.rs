//! Public open, resume and recovery boundaries. The configured interpreter is
//! this test binary: a launched command finds no worker protocol and gives no
//! answer, exactly like a lost worker. No Python worker or AEDT runs, and no
//! process is ever killed. Digests below are synthetic contract values.
use metaclaw_contracts::{ErrorCode, Seconds};
use metaclaw_hfss::{
    Command, HfssClient, LedgerState, NativeRequest, NativeStatus, Operation, PlanIdentity,
    WorkerConfig, encode,
};
use serde_json::json;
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
        "metaclaw-hfss-resume-{label}-{}-{nanos}",
        std::process::id()
    ))
}

/// A configuration whose interpreter is this test binary (never a worker).
fn config(root: &Path) -> WorkerConfig {
    let package = root.join("python/metaclaw_solvers/hfss");
    fs::create_dir_all(&package).unwrap();
    fs::write(package.join("worker.py"), "# Software fixture\n").unwrap();
    WorkerConfig {
        python: std::env::current_exe().unwrap(),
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

/// Command records of one operation that this session launched.
fn launched(config: &WorkerConfig, operation: &str) -> usize {
    let pattern = format!("\"operation\":\"{operation}\"");
    fs::read_dir(config.session_root.join("commands"))
        .unwrap()
        .filter_map(|entry| fs::read_to_string(entry.unwrap().path().join("command.json")).ok())
        .filter(|raw| raw.contains(&pattern))
        .count()
}

#[test]
fn interrupted_native_operation_resumes_unknown_and_is_never_relaunched() {
    let root = scratch("interrupted");
    let config = config(&root);
    let mut client = HfssClient::open(config.clone()).unwrap();
    let session = client.session_id().to_string();
    // The worker exits without a reply: native completion is unknown, never failed.
    let work = request(&root, "campaign-step-1");
    let lost = client.solve_fresh(work).unwrap();
    assert_eq!(lost.native_status, NativeStatus::Unknown);
    // The owner ends without close; dropping it shuts nothing down.
    drop(client);
    let mut resumed = HfssClient::resume(config.clone(), &[]).unwrap();
    assert_eq!(resumed.session_id(), session);
    // New identifiers continue after every recorded one.
    let next = resumed.command(Operation::Capabilities);
    assert_eq!(next.request_id, format!("{session}-request-2"));
    let refused = resumed.solve_fresh(request(&root, "campaign-step-1"));
    assert_eq!(refused.unwrap_err().code, ErrorCode::UnknownCompletion);
    // The key stays bound to its reserved run root after resume.
    let mut elsewhere = request(&root, "campaign-step-1");
    elsewhere.run_root = root.join("another-run");
    let refused = resumed.solve_fresh(elsewhere).unwrap_err();
    assert_eq!(refused.code, ErrorCode::ProtocolMismatch);
    // Recovery is read-only; without a worker answer the operation stays unknown.
    assert!(resumed.reconcile("campaign-step-1").is_err());
    let state = resumed.ledger().state("campaign-step-1").unwrap();
    assert_eq!(state, Some(LedgerState::Unknown));
    assert_eq!(launched(&config, "solve_fresh"), 1);
    assert_eq!(launched(&config, "inspect"), 1);
    let close = resumed.close().unwrap();
    assert_eq!(close.unknown_operations, ["campaign-step-1"]);
    assert!(!close.cleanup_verified, "{close:?}");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_session_owned_by_a_live_client_is_not_resumed() {
    let root = scratch("live");
    let config = config(&root);
    let mut owner = HfssClient::open(config.clone()).unwrap();
    let refused = HfssClient::resume(config.clone(), &[]).unwrap_err();
    assert_eq!(refused.code, ErrorCode::ResourceUnavailable);
    // Close ends this client's ownership; the session can be resumed once.
    owner.close().unwrap();
    let resumed = HfssClient::resume(config.clone(), &[]).unwrap();
    assert_eq!(resumed.session_id(), owner.session_id());
    let second = HfssClient::resume(config, &[]).unwrap_err();
    assert_eq!(second.code, ErrorCode::ResourceUnavailable);
    drop(resumed);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn unbound_malformed_foreign_moved_or_rebound_sessions_are_refused() {
    let root = scratch("refused");
    let config = config(&root);
    // A directory without an ownership manifest is retained, never adopted.
    let unbound = WorkerConfig {
        session_root: root.join("unbound"),
        ..config.clone()
    };
    for name in ["commands", "runs", "ledger"] {
        fs::create_dir_all(unbound.session_root.join(name)).unwrap();
    }
    let refused = HfssClient::resume(unbound.clone(), &[]).unwrap_err();
    assert_eq!(refused.code, ErrorCode::OwnershipMismatch);
    assert!(!unbound.session_root.join("session.json").exists());
    let absent = WorkerConfig {
        session_root: root.join("absent"),
        ..config.clone()
    };
    let refused = HfssClient::resume(absent, &[]).unwrap_err();
    assert_eq!(refused.code, ErrorCode::InvalidInput);
    HfssClient::open(config.clone()).unwrap().close().unwrap();
    // Another interpreter is another binding.
    let other = root.join("other-python.exe");
    fs::write(&other, b"software fixture").unwrap();
    let rebound = WorkerConfig {
        python: other,
        ..config.clone()
    };
    let refused = HfssClient::resume(rebound, &[]).unwrap_err();
    assert_eq!(refused.code, ErrorCode::OwnershipMismatch);
    // A changed worker source is refused and named.
    let worker = config.python_root.join("metaclaw_solvers/hfss/worker.py");
    let source = fs::read(&worker).unwrap();
    fs::write(&worker, b"# changed source\n").unwrap();
    let refused = HfssClient::resume(config.clone(), &[]).unwrap_err();
    assert_eq!(refused.code, ErrorCode::OwnershipMismatch);
    assert!(refused.message.contains("worker.py"), "{refused:?}");
    fs::write(&worker, source).unwrap();
    // A command record of another session is foreign.
    let foreign = config.session_root.join("commands/foreign-request");
    fs::create_dir(&foreign).unwrap();
    let command = Command::new(
        Operation::Capabilities,
        "foreign-request",
        "foreign-operation",
        "another-session",
    );
    fs::write(foreign.join("command.json"), encode(&command).unwrap()).unwrap();
    let refused = HfssClient::resume(config.clone(), &[]).unwrap_err();
    assert_eq!(refused.code, ErrorCode::OwnershipMismatch);
    fs::remove_dir_all(&foreign).unwrap();
    // A malformed manifest is refused.
    let manifest = config.session_root.join("session.json");
    let bound = fs::read(&manifest).unwrap();
    fs::write(&manifest, b"{}").unwrap();
    let refused = HfssClient::resume(config.clone(), &[]).unwrap_err();
    assert_eq!(refused.code, ErrorCode::ProtocolMismatch);
    fs::write(&manifest, bound).unwrap();
    // A moved session would be a second owner of one identity.
    let moved = WorkerConfig {
        session_root: root.join("moved"),
        ..config.clone()
    };
    fs::rename(&config.session_root, &moved.session_root).unwrap();
    let refused = HfssClient::resume(moved.clone(), &[]).unwrap_err();
    assert_eq!(refused.code, ErrorCode::OwnershipMismatch);
    fs::rename(&moved.session_root, &config.session_root).unwrap();
    // Restored to its bound state, the same session resumes.
    HfssClient::resume(config, &[]).unwrap();
    fs::remove_dir_all(root).unwrap();
}
