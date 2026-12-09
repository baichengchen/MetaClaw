//! Filesystem-only public-path fixtures. No Python, HFSS or native process runs.
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_hfss::{Command, HfssClient, NativeStatus, Operation, Reply, WorkerConfig, encode};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture {
    root: PathBuf,
    config: WorkerConfig,
    command: Command,
    run: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "metaclaw-terminal-{}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        let package = root.join("python/metaclaw_solvers/hfss");
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join("worker.py"), "# Never executed\n").unwrap();
        let config = WorkerConfig {
            python: std::env::current_exe().unwrap(),
            python_root: root.join("python"),
            session_root: root.join("session"),
        };
        let client = HfssClient::open(config.clone()).unwrap();
        let mut command = client.command(Operation::Capabilities);
        // Excitation and output identity must remain distinct from software identity.
        command.expected_source_sha256 = Some("b".repeat(64));
        command.output_scope_sha256 = Some("c".repeat(64));
        let dir = config
            .session_root
            .join("commands")
            .join(&command.request_id);
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("command.json"), encode(&command).unwrap()).unwrap();
        let run = config.session_root.join("runs").join(&command.request_id);
        fs::create_dir(&run).unwrap();
        drop(client);
        Self {
            root,
            config,
            command,
            run,
        }
    }

    fn proof(&self, failed_output: bool) {
        let owner = json!({"case_id":self.command.session_id,"run_id":self.command.request_id,
            "source_id":self.command.expected_source_sha256,"output_scope_id":self.command.output_scope_sha256});
        let process = json!({"pid":123,"parent_pid":456,"executable":fs::canonicalize(&self.config.python).unwrap(),
            "spawn_unix_ms":789,"os_creation_time_100ns":Some(987_u64)});
        self.write("request.json", json!({"schema":"metaclaw.worker.request/1","owner":owner,
            "execution_kind":self.command.operation.expected_kind(),"executable":self.config.python,
            "args":["-B","-m","metaclaw_solvers.hfss.worker","--command",
                self.config.session_root.join("commands").join(&self.command.request_id).join("command.json")],
            "working_directory":self.config.python_root,"run_directory":self.run,
            "environment":{"PYTHONPATH":"","PYTHONDONTWRITEBYTECODE":"1","PYTHONNOUSERSITE":"1","PYTHONIOENCODING":"utf-8"},
            "output":{"relative_path":"reply.json","pointer":"/schema","expected":metaclaw_hfss::protocol::REPLY_SCHEMA},
            "leaf_worker":false,"cooperative_cancellation":true}));
        self.write("process-started.json", process.clone());
        self.write("receipt.json", json!({"schema":"metaclaw.worker.receipt/1","owner":owner,
            "execution_kind":self.command.operation.expected_kind(),"process":process,
            "exit_code":if failed_output {9} else {0},"output_policy_verified":!failed_output,
            "numerical_qualification_claimed":false,"observed_request_to_verified_output_s":null,
            "observed_request_to_output_check_s":1.0,"observed_request_to_cleanup_s":1.0,
            "worker_cpu_seconds":null,"phases":[],"error":null,"startup_journal_error":null,
            "cleanup":{"worker_reaped":true,"cancellation_requested":false,"forced_root_termination":false,
                "descendant_cleanup_verified":false,"gpu_completion_verified":false,"duration_s":0.0,"limitations":[]}}));
    }

    fn write(&self, name: &str, value: Value) {
        fs::write(self.run.join(name), serde_json::to_vec(&value).unwrap()).unwrap();
    }

    fn mutate(&self, name: &str, pointer: &str, value: Value) {
        let mut record: Value =
            serde_json::from_slice(&fs::read(self.run.join(name)).unwrap()).unwrap();
        *record.pointer_mut(pointer).unwrap() = value;
        self.write(name, record);
    }

    fn assert_unknown(&self) {
        assert_eq!(
            HfssClient::resume(self.config.clone(), &[])
                .unwrap_err()
                .code,
            ErrorCode::ResourceUnavailable
        );
        let mut acknowledged = HfssClient::resume(
            self.config.clone(),
            std::slice::from_ref(&self.command.request_id),
        )
        .unwrap();
        let close = acknowledged.close().unwrap();
        assert!(!close.workers_reaped);
        assert!(!close.cleanup_verified);
        assert_eq!(
            close.unreaped_requests.as_slice(),
            std::slice::from_ref(&self.command.request_id)
        );
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.root).unwrap();
    }
}

#[test]
fn reply_launch_error_and_terminal_ledger_are_not_worker_reaping() {
    for marker in ["reply.json", "launch-error.json", "receipt.json"] {
        for contents in [b"".as_slice(), b"{}".as_slice()] {
            let f = Fixture::new();
            fs::write(f.run.join(marker), contents).unwrap();
            f.assert_unknown();
        }
    }
    let f = Fixture::new();
    // Even a protocol-valid completed reply and a durable terminal ledger do
    // not prove IPC exit. Acknowledgement cannot promote close to verified.
    let mut client = HfssClient::resume(
        f.config.clone(),
        std::slice::from_ref(&f.command.request_id),
    )
    .unwrap();
    let mut reply = Reply::failure(
        &f.command,
        NativeStatus::Failed,
        ApiError::new(ErrorCode::NativeFailure, "fixture"),
    );
    reply.native_status = NativeStatus::NotRun;
    reply.error = None;
    client.ledger().begin(&f.command, &Value::Null).unwrap();
    client.ledger().finish(&f.command, &reply).unwrap();
    f.write("reply.json", serde_json::to_value(&reply).unwrap());
    let closed = client.close().unwrap();
    assert!(!closed.workers_reaped && !closed.cleanup_verified);
    f.assert_unknown();
}

#[test]
fn bound_runtime_reaping_admits_success_and_failed_output() {
    for failed_output in [false, true] {
        let f = Fixture::new();
        f.proof(failed_output);
        let mut resumed = HfssClient::resume(f.config.clone(), &[]).unwrap();
        assert!(resumed.close().unwrap().workers_reaped);
    }
}

#[test]
fn malformed_missing_foreign_and_unreaped_runtime_records_stay_unknown() {
    for file in ["request.json", "process-started.json", "receipt.json"] {
        for contents in [None, Some(b"{".as_slice())] {
            let f = Fixture::new();
            f.proof(false);
            if let Some(bytes) = contents {
                fs::write(f.run.join(file), bytes).unwrap();
            } else {
                fs::remove_file(f.run.join(file)).unwrap();
            }
            f.assert_unknown();
        }
    }
    for (file, pointer, value) in [
        ("receipt.json", "/schema", json!("other")),
        ("receipt.json", "/owner/case_id", json!("foreign")),
        ("receipt.json", "/owner/run_id", json!("wrong-request")),
        ("receipt.json", "/owner/source_id", json!("wrong-source")),
        (
            "request.json",
            "/owner/output_scope_id",
            json!("wrong-output"),
        ),
        ("receipt.json", "/process/pid", json!(999)),
        ("receipt.json", "/process/parent_pid", json!(999)),
        ("receipt.json", "/process/spawn_unix_ms", json!(999)),
        (
            "receipt.json",
            "/process/os_creation_time_100ns",
            json!(999),
        ),
        ("receipt.json", "/cleanup/worker_reaped", json!(false)),
        ("request.json", "/args/2", json!("other.worker")),
        ("request.json", "/args/4", json!("missing-command.json")),
        ("request.json", "/working_directory", json!("missing-root")),
        ("request.json", "/run_directory", json!("missing-run")),
        ("request.json", "/executable", json!("missing-python.exe")),
        ("request.json", "/output/relative_path", json!("other.json")),
        (
            "request.json",
            "/environment/PYTHONPATH",
            json!("other-root"),
        ),
    ] {
        let f = Fixture::new();
        f.proof(false);
        f.mutate(file, pointer, value);
        f.assert_unknown();
    }
}

#[test]
fn reservation_request_id_survives_custom_key_crash_before_command_write() {
    let f = Fixture::new();
    f.proof(false);
    let client = HfssClient::resume(f.config.clone(), &[]).unwrap();
    let mut reserved = client.command(Operation::Capabilities);
    reserved.operation_key = "custom-key-before-command-write".into();
    client.ledger().begin(&reserved, &Value::Null).unwrap();
    drop(client);
    let resumed = HfssClient::resume(f.config.clone(), &[]).unwrap();
    let next = resumed.command(Operation::Capabilities);
    assert_ne!(next.request_id, reserved.request_id);
    assert!(next.request_id.ends_with("-request-3"));
}
