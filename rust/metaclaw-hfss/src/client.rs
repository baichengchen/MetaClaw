//! Owned local HFSS worker execution through `metaclaw-runtime`.
//!
//! Each command runs one `python -B -m metaclaw_solvers.hfss.worker` process as
//! an [`OwnedWorker`]. Command and payload files are written create-only under
//! the session root; the worker writes a create-only `reply.json` into its run
//! directory. The worker may own vendor descendants, so forced root termination
//! is refused; cancellation is the runtime's durable cooperative request, which
//! the worker turns into the managed host's owned-Job cancellation.
//!
//! An [`InFlight`] borrows its client mutably, so one client executes one
//! command at a time (the vendor process is a serialized actor). Explicit
//! [`HfssClient::close`] judges cleanup for every recorded operation from the
//! release facts bound into its terminal reply, never from completion alone.
//!
//! [`HfssClient::open`] binds a new session directory to its identity,
//! location, interpreter and worker source. [`HfssClient::resume`] reopens it
//! in a later client or process with the same session and operation
//! identities. [`HfssClient::reconcile`] resolves an unknown operation only
//! from the worker's canonical read-only recovery of its retained evidence.

use crate::ledger::{LedgerState, OperationLedger, same_root};
use crate::protocol::{
    CleanupAssessment, Command, MAX_MESSAGE_BYTES, NativeStatus, Operation, REPLY_SCHEMA, Reply,
    decode_reply, encode, is_sha256,
};
use crate::session::{self, SessionLock};
use metaclaw_contracts::{ApiError, ErrorCode, OwnerIdentity, Seconds};
use metaclaw_runtime::{JsonOutputPolicy, OwnedWorker, ProcessIdentity, WorkerReceipt, WorkerSpec};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub const WORKER_MODULE: &str = "metaclaw_solvers.hfss.worker";
pub const PAYLOAD_REF: &str = "payload.json";
pub(crate) const REPLY_FILE: &str = "reply.json";
const SESSION_CLOSE_SCHEMA: &str = "metaclaw.hfss.session-close/1";
/// Typed read-only recovery inspection (`metaclaw_solvers.hfss.client.recovery_inspection`).
const RECOVERY_REQUEST_SCHEMA: &str = "metaclaw.hfss.recovery-request/1";
const RECOVERY_SCHEMA: &str = "metaclaw.hfss.recovery/1";

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    /// Absolute registered CPython 3.11.7 interpreter with the pinned PyAEDT profile.
    pub python: PathBuf,
    /// Absolute `python/` source root that contains `metaclaw_solvers/hfss`.
    pub python_root: PathBuf,
    /// Owned session directory for commands, worker runs and the ledger: new
    /// for [`HfssClient::open`], existing for [`HfssClient::resume`].
    pub session_root: PathBuf,
}

impl WorkerConfig {
    fn validate(&self) -> Result<(), ApiError> {
        self.validate_worker()?;
        if self.session_root.exists() {
            return Err(ApiError::invalid("a new absolute session root is required"));
        }
        Ok(())
    }

    /// Interpreter, source root and an absolute session root, for open or resume.
    fn validate_worker(&self) -> Result<(), ApiError> {
        if !self.python.is_absolute() || !self.python.is_file() {
            return Err(ApiError::invalid(
                "worker Python must be an existing absolute interpreter",
            ));
        }
        if !self.python_root.is_absolute()
            || !self
                .python_root
                .join("metaclaw_solvers/hfss/worker.py")
                .is_file()
        {
            return Err(ApiError::invalid(
                "python_root must be absolute and contain metaclaw_solvers/hfss/worker.py",
            ));
        }
        if !self.session_root.is_absolute() {
            return Err(ApiError::invalid("the session root must be absolute"));
        }
        Ok(())
    }
}

/// Section digests from a `plan` reply; commands bind them, never file names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanIdentity {
    pub physical: String,
    pub source: String,
    pub output_scope: String,
    pub numerics: String,
    pub request: String,
    pub environment: String,
}

impl PlanIdentity {
    pub fn from_plan(plan: &Value) -> Result<Self, ApiError> {
        let identity = plan
            .get("identity")
            .cloned()
            .ok_or_else(|| ApiError::invalid("plan has no identity"))?;
        let identity: PlanIdentity = serde_json::from_value(identity)?;
        for digest in [
            &identity.physical,
            &identity.source,
            &identity.output_scope,
            &identity.numerics,
            &identity.request,
            &identity.environment,
        ] {
            if !is_sha256(digest) {
                return Err(ApiError::invalid(
                    "plan identity sections must be SHA-256 digests",
                ));
            }
        }
        Ok(identity)
    }
}

/// One native request. `allow_launch` is always sent explicitly as `true`;
/// the worker still applies every managed-host, license and ownership gate.
#[derive(Debug, Clone)]
pub struct NativeRequest {
    pub simir: Value,
    pub run_root: PathBuf,
    pub timeout: Seconds,
    pub identity: PlanIdentity,
    pub operation_key: Option<String>,
}

/// Cleanup of one recorded operation as judged by explicit close.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationCleanup {
    pub operation_key: String,
    /// Output completion, reported separately from cleanup.
    pub completion: LedgerState,
    /// `None` when no terminal reply was recorded: cleanup is unobserved.
    pub assessment: Option<CleanupAssessment>,
}

impl OperationCleanup {
    pub fn cleanup_verified(&self) -> bool {
        self.assessment
            .as_ref()
            .is_some_and(|assessment| assessment.cleanup_verified)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionClose {
    pub schema: String,
    pub session_id: String,
    /// Every worker was waited for or reaped, including inherited commands.
    pub workers_reaped: bool,
    /// Acknowledged inherited workers without a bound reaping receipt.
    #[serde(default)]
    pub unreaped_requests: Vec<String>,
    /// Keys without a completed terminal record (completion, not cleanup).
    pub unknown_operations: Vec<String>,
    /// Every recorded operation has verified cleanup from its own bound facts.
    pub cleanup_verified: bool,
    pub operations: Vec<OperationCleanup>,
}

/// Worker arguments for one command file; unit tests substitute a scripted
/// fixture for the Python worker module.
type Invocation = fn(String) -> Vec<String>;

#[derive(Debug)]
pub struct HfssClient {
    config: WorkerConfig,
    session_id: String,
    ledger: OperationLedger,
    sequence: AtomicU64,
    closed: bool,
    /// Held while this client owns the session; close or drop releases it.
    lock: Option<SessionLock>,
    unreaped_requests: Vec<String>,
    invocation: Invocation,
}

/// A command either replayed from the ledger or running in an owned worker.
pub enum Started<'a> {
    Replayed(Box<Reply>),
    Running(Box<InFlight<'a>>),
}

impl HfssClient {
    /// Create a new owned session directory bound to this configuration: its
    /// identity, canonical location, interpreter, source root and worker
    /// source (create-only `session.json`). The client owns the session until
    /// it is closed or dropped; dropping it shuts nothing down.
    pub fn open(config: WorkerConfig) -> Result<Self, ApiError> {
        config.validate()?;
        let (session_id, lock) = session::create(&config)?;
        let ledger = OperationLedger::durable(config.session_root.join(session::LEDGER))?;
        Ok(Self {
            config,
            session_id,
            ledger,
            sequence: AtomicU64::new(0),
            closed: false,
            lock: Some(lock),
            unreaped_requests: Vec::new(),
            invocation: python_worker,
        })
    }

    /// Reopen a session directory that [`HfssClient::open`] created, in this
    /// or a later process, with its exact session id and durable ledger.
    ///
    /// The directory must be where its manifest says (not moved or copied) and
    /// bound to the same interpreter, source root and worker source. No live
    /// client may hold it, and every record must belong to the session. A
    /// directory without a manifest is retained and never adopted.
    ///
    /// A launched command may lack a bound runtime reaping receipt. It may still be
    /// running, so resume is refused unless `acknowledged` names exactly those
    /// request ids. Nothing is killed, signalled or relaunched. Interrupted
    /// operations stay unknown until [`HfssClient::reconcile`]. Native recovery
    /// never proves that an inherited IPC worker was reaped. New identifiers
    /// continue after every earlier one, so no request or command directory is
    /// reused.
    pub fn resume(config: WorkerConfig, acknowledged: &[String]) -> Result<Self, ApiError> {
        config.validate_worker()?;
        let reopened = session::reopen(&config, acknowledged)?;
        Ok(Self {
            config,
            session_id: reopened.session_id,
            ledger: reopened.ledger,
            sequence: AtomicU64::new(reopened.sequence),
            closed: false,
            lock: Some(reopened.lock),
            unreaped_requests: reopened.unreaped_requests,
            invocation: python_worker,
        })
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn ledger(&self) -> &OperationLedger {
        &self.ledger
    }

    /// A command with fresh request and operation identities for this session.
    pub fn command(&self, operation: Operation) -> Command {
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed) + 1;
        let request = format!("{}-request-{sequence}", self.session_id);
        let key = format!("{}-operation-{sequence}", self.session_id);
        Command::new(operation, &request, &key, &self.session_id)
    }

    pub fn capabilities(&mut self) -> Result<Reply, ApiError> {
        let command = self.command(Operation::Capabilities);
        self.call(command, None)
    }

    pub fn plan(&mut self, simir: Value, timeout: Seconds) -> Result<Reply, ApiError> {
        let command = self.with_payload(Operation::Plan);
        let payload = object(vec![
            ("simir", simir),
            ("timeout_seconds", Value::from(timeout.get())),
        ]);
        self.call(command, Some(payload))
    }

    pub fn classify_reuse(&mut self, old_plan: Value, new_plan: Value) -> Result<Reply, ApiError> {
        let command = self.with_payload(Operation::ClassifyReuse);
        self.call(
            command,
            Some(object(vec![("old_plan", old_plan), ("new_plan", new_plan)])),
        )
    }

    pub fn inspect(&mut self, run_root: &Path) -> Result<Reply, ApiError> {
        let command = self.with_payload(Operation::Inspect);
        let payload = object(vec![("run_root", path_value(run_root)?)]);
        self.call(command, Some(payload))
    }

    /// Validation and freezing; with `preflight_root`, the no-launch bound preflight.
    pub fn prepare(
        &mut self,
        simir: Value,
        preflight_root: Option<&Path>,
        timeout: Seconds,
    ) -> Result<Reply, ApiError> {
        let command = self.with_payload(Operation::Prepare);
        let root = match preflight_root {
            Some(path) => path_value(path)?,
            None => Value::Null,
        };
        let payload = object(vec![
            ("simir", simir),
            ("timeout_seconds", Value::from(timeout.get())),
            ("run_root", root),
        ]);
        self.call(command, Some(payload))
    }

    /// New native propagation/backsolve: a new run identity, never a cached answer.
    pub fn solve_fresh(&mut self, request: NativeRequest) -> Result<Reply, ApiError> {
        let command = self.native_command(Operation::SolveFresh, &request)?;
        let payload = native_payload(&request, None)?;
        self.call(command, Some(payload))
    }

    /// Extraction-only recovery linked to the solve that owns `original_run_root`.
    pub fn extract(
        &mut self,
        request: NativeRequest,
        original_run_root: &Path,
    ) -> Result<Reply, ApiError> {
        let command = self.native_command(Operation::Extract, &request)?;
        let payload = native_payload(&request, Some(original_run_root))?;
        self.call(command, Some(payload))
    }

    /// Canonical recovery of one unknown native operation, also after resume.
    ///
    /// The original command and scope come from the durable reservation. The
    /// caller supplies no reply, run root or success claim. One read-only
    /// `inspect` worker runs the recovery `HfssSession.reconcile` uses: the
    /// managed-host request binding, `result_transport.recover`, the usual
    /// classification and the observed release facts. It runs against the
    /// reserved run root, original run root and full plan identity.
    ///
    /// Only a recovered terminal reply to the original request resolves the
    /// operation. A refusal or absent evidence returns its error and leaves the
    /// operation unknown. Native work is never relaunched. A solve or
    /// extraction keeps its run, solve and original-solve identities, and later
    /// retries of the key replay it.
    pub fn reconcile(&mut self, operation_key: &str) -> Result<Reply, ApiError> {
        if self.closed {
            return Err(closed());
        }
        let Some(reservation) = self.ledger.reservation(operation_key)? else {
            return Err(protocol("this session never reserved the operation key"));
        };
        if reservation.state != LedgerState::Unknown {
            return Err(protocol(
                "only an operation with unknown completion is reconciled",
            ));
        }
        let Some(original) = reservation.command else {
            return Err(protocol("the reservation does not record its command"));
        };
        if !original.operation.is_native() || original.session_id != self.session_id {
            return Err(ApiError::new(
                ErrorCode::Unsupported,
                "only native operations of this session have native evidence to recover",
            ));
        }
        let scope = reservation.scope;
        let bound = scope.get("plan_identity").is_some_and(Value::is_object);
        let run_root = match scope.get("run_root").and_then(Value::as_str) {
            Some(root) if bound => root.to_string(),
            _ => return Err(protocol("no run root and plan identity were reserved")),
        };
        let command = self.with_payload(Operation::Inspect);
        let recover = json!({
            "schema": RECOVERY_REQUEST_SCHEMA, "command": &original, "binding": scope,
        });
        let payload = object(vec![
            ("run_root", Value::String(run_root.clone())),
            ("recover", recover),
        ]);
        let answer = self.call(command, Some(payload))?;
        admit_recovery(&self.ledger, &original, &run_root, &answer)
    }

    /// Run `command` to its terminal reply.
    pub fn call(&mut self, command: Command, payload: Option<Value>) -> Result<Reply, ApiError> {
        match self.start(command, payload)? {
            Started::Replayed(reply) => Ok(*reply),
            Started::Running(flight) => flight.wait(),
        }
    }

    /// Reserve and launch `command`; a retried key returns its recorded reply.
    pub fn start(
        &mut self,
        command: Command,
        payload: Option<Value>,
    ) -> Result<Started<'_>, ApiError> {
        if self.closed {
            // A closed client never launches, replays or recovers.
            return Err(closed());
        }
        command.validate()?;
        if command.session_id != self.session_id {
            return Err(ApiError::new(
                ErrorCode::OwnershipMismatch,
                "command belongs to another session",
            ));
        }
        if payload.is_some() != command.payload_ref.is_some() {
            return Err(ApiError::invalid(
                "payload and payload_ref are supplied together",
            ));
        }
        if let Some(reply) = self
            .ledger
            .begin(&command, &ledger_scope(payload.as_ref()))?
        {
            // Answered from the ledger under this command's request_id; no worker runs.
            return Ok(Started::Replayed(Box::new(reply)));
        }
        match self.launch(&command, payload.as_ref()) {
            Ok((worker, run_directory)) => Ok(Started::Running(Box::new(InFlight {
                ledger: &self.ledger,
                command,
                run_directory,
                worker: Some(worker),
            }))),
            Err(error) => {
                self.ledger.finish(
                    &command,
                    &Reply::failure(&command, NativeStatus::NotRun, error.clone()),
                )?;
                Err(error)
            }
        }
    }

    /// Explicit close: refuse further commands and judge cleanup for every
    /// recorded operation, including durable ones inherited from an earlier
    /// process, from the release facts bound into its terminal reply. A
    /// terminal status alone never verifies cleanup; commands without native
    /// work own no native resources.
    ///
    /// A closed client never launches, replays or recovers again. Close ends
    /// this client's ownership, not the session: the directory, ledger and
    /// evidence remain, and [`HfssClient::resume`] may reopen them, e.g. to
    /// reconcile operations reported unknown here. No vendor process is
    /// stopped by close or drop; each worker released its own native session.
    pub fn close(&mut self) -> Result<SessionClose, ApiError> {
        self.closed = true;
        let records = self.ledger.records();
        // Ownership ends here; the session directory stays resumable.
        self.lock = None;
        let operations: Vec<OperationCleanup> = records?
            .into_iter()
            .map(|record| OperationCleanup {
                assessment: record.reply.as_ref().map(Reply::cleanup_assessment),
                operation_key: record.operation_key,
                completion: record.state,
            })
            .collect();
        let unknown_operations = operations
            .iter()
            .filter(|operation| operation.completion != LedgerState::Completed)
            .map(|operation| operation.operation_key.clone())
            .collect();
        Ok(SessionClose {
            schema: SESSION_CLOSE_SCHEMA.to_string(),
            session_id: self.session_id.clone(),
            workers_reaped: self.unreaped_requests.is_empty(),
            unreaped_requests: self.unreaped_requests.clone(),
            unknown_operations,
            cleanup_verified: self.unreaped_requests.is_empty()
                && operations.iter().all(OperationCleanup::cleanup_verified),
            operations,
        })
    }

    fn with_payload(&self, operation: Operation) -> Command {
        let mut command = self.command(operation);
        command.payload_ref = Some(PAYLOAD_REF.to_string());
        command
    }

    fn native_command(
        &self,
        operation: Operation,
        request: &NativeRequest,
    ) -> Result<Command, ApiError> {
        let mut command = self.with_payload(operation);
        if let Some(key) = &request.operation_key {
            command.operation_key = key.clone();
        }
        if operation == Operation::SolveFresh {
            command.expected_model_sha256 = Some(request.identity.physical.clone());
        }
        command.expected_source_sha256 = Some(request.identity.source.clone());
        command.output_scope_sha256 = Some(request.identity.output_scope.clone());
        command.validate()?;
        Ok(command)
    }

    fn launch(
        &self,
        command: &Command,
        payload: Option<&Value>,
    ) -> Result<(OwnedWorker, PathBuf), ApiError> {
        let commands = self
            .config
            .session_root
            .join(session::COMMANDS)
            .join(&command.request_id);
        fs::create_dir(&commands)?;
        if let (Some(reference), Some(value)) = (command.payload_ref.as_deref(), payload) {
            let path = commands.join(reference);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            write_new(&path, &serde_json::to_vec(value)?)?;
        }
        let command_path = commands.join("command.json");
        write_new(&command_path, &encode(command)?)?;
        let run_directory = self
            .config
            .session_root
            .join(session::RUNS)
            .join(&command.request_id);
        let mut environment = BTreeMap::new();
        for (name, value) in [
            ("PYTHONPATH", ""),
            ("PYTHONDONTWRITEBYTECODE", "1"),
            ("PYTHONNOUSERSITE", "1"),
            ("PYTHONIOENCODING", "utf-8"),
        ] {
            environment.insert(name.to_string(), value.to_string());
        }
        let unbound = || "unbound".to_string();
        let spec = WorkerSpec {
            schema: "metaclaw.worker.request/1".to_string(),
            owner: OwnerIdentity {
                case_id: command.session_id.clone(),
                run_id: command.request_id.clone(),
                source_id: command
                    .expected_source_sha256
                    .clone()
                    .unwrap_or_else(unbound),
                output_scope_id: command.output_scope_sha256.clone().unwrap_or_else(unbound),
            },
            execution_kind: command.operation.expected_kind(),
            executable: self.config.python.clone(),
            args: (self.invocation)(command_path.to_string_lossy().into_owned()),
            working_directory: self.config.python_root.clone(),
            run_directory: run_directory.clone(),
            environment,
            output: JsonOutputPolicy {
                relative_path: PathBuf::from(REPLY_FILE),
                pointer: "/schema".to_string(),
                expected: Value::String(REPLY_SCHEMA.to_string()),
            },
            // The worker can own HFSS descendants; only cooperative cancellation applies.
            leaf_worker: false,
            // metaclaw_solvers.hfss.worker observes METACLAW_CANCEL_PATH before
            // and during dispatch and turns it into owned-host cancellation.
            cooperative_cancellation: true,
        };
        Ok((OwnedWorker::spawn(spec)?, run_directory))
    }
}

/// One running command. Explicit `wait`/`cancel_and_wait` return actual
/// outcomes; dropping it requests cancellation, reaps the worker and records
/// the operation as unknown completion (never failure, never retried).
pub struct InFlight<'a> {
    ledger: &'a OperationLedger,
    command: Command,
    run_directory: PathBuf,
    worker: Option<OwnedWorker>,
}

enum Outcome {
    Answered(Box<Reply>),
    Rejected(ApiError),
    Lost(ApiError),
}

impl InFlight<'_> {
    pub fn command(&self) -> &Command {
        &self.command
    }

    pub fn process(&self) -> Option<&ProcessIdentity> {
        self.worker.as_ref().map(OwnedWorker::identity)
    }

    /// Durable cooperative request only; this does not claim acknowledgement.
    pub fn request_cancel(&mut self) -> Result<(), ApiError> {
        match self.worker.as_mut() {
            Some(worker) => worker.request_cancel(),
            None => Ok(()),
        }
    }

    pub fn wait(mut self) -> Result<Reply, ApiError> {
        let worker = self.take()?;
        let receipt = worker.wait();
        self.conclude(receipt)
    }

    pub fn cancel_and_wait(mut self) -> Result<Reply, ApiError> {
        let mut worker = self.take()?;
        let receipt = worker.cancel_and_wait();
        self.conclude(receipt)
    }

    fn take(&mut self) -> Result<OwnedWorker, ApiError> {
        self.worker.take().ok_or_else(|| {
            ApiError::new(
                ErrorCode::ProtocolMismatch,
                "worker outcome was already concluded",
            )
        })
    }

    fn conclude(&mut self, receipt: Result<WorkerReceipt, ApiError>) -> Result<Reply, ApiError> {
        let outcome = match receipt {
            Ok(receipt) if receipt.exit_code == Some(2) => Outcome::Rejected(ApiError::new(
                ErrorCode::ProtocolMismatch,
                "worker rejected the command before dispatch",
            )),
            Ok(receipt) => match receipt.error {
                None => match read_reply(&self.run_directory, &self.command) {
                    Ok(reply) => Outcome::Answered(Box::new(reply)),
                    Err(error) => Outcome::Lost(error),
                },
                Some(error) => Outcome::Lost(error),
            },
            Err(error) => Outcome::Lost(error),
        };
        match outcome {
            Outcome::Answered(reply) => {
                self.ledger.finish(&self.command, &reply)?;
                Ok(*reply)
            }
            Outcome::Lost(error) if self.command.operation.is_native() => {
                // The worker may have admitted native work: unknown, not failed.
                let reply = Reply::failure(&self.command, NativeStatus::Unknown, error);
                self.ledger.finish(&self.command, &reply)?;
                Ok(reply)
            }
            Outcome::Rejected(error) | Outcome::Lost(error) => {
                self.ledger.finish(
                    &self.command,
                    &Reply::failure(&self.command, NativeStatus::NotRun, error.clone()),
                )?;
                Err(error)
            }
        }
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            // OwnedWorker's own Drop requests cancellation and reaps the child.
            drop(worker);
            let lost = ApiError::new(
                ErrorCode::UnknownCompletion,
                "in-flight handle dropped before an explicit wait",
            );
            let _ = self.ledger.finish(
                &self.command,
                &Reply::failure(&self.command, NativeStatus::Unknown, lost),
            );
        }
    }
}

/// `python -B -m metaclaw_solvers.hfss.worker --command <command.json>`.
fn python_worker(command_path: String) -> Vec<String> {
    vec![
        "-B".to_string(),
        "-m".to_string(),
        WORKER_MODULE.to_string(),
        "--command".to_string(),
        command_path,
    ]
}

fn closed() -> ApiError {
    ApiError::new(ErrorCode::ResourceUnavailable, "HFSS client is closed")
}

fn protocol(message: &str) -> ApiError {
    ApiError::new(ErrorCode::ProtocolMismatch, message)
}

/// The worker's answer to one recovery inspection.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Recovery {
    schema: String,
    operation_key: String,
    reply: Reply,
    evidence: Value,
}

/// Resolve `original` from one recovery inspection answer. A refusal leaves
/// it unknown. Only a valid terminal reply to the original request reaches the
/// ledger, carrying release facts and evidence from the reserved run root.
fn admit_recovery(
    ledger: &OperationLedger,
    original: &Command,
    run_root: &str,
    answer: &Reply,
) -> Result<Reply, ApiError> {
    if let Some(error) = &answer.error {
        return Err(error.clone());
    }
    let payload = answer
        .payload
        .clone()
        .ok_or_else(|| protocol("recovery inspection carried no recovery"))?;
    let recovery: Recovery = serde_json::from_value(payload)?;
    if recovery.schema != RECOVERY_SCHEMA || recovery.operation_key != original.operation_key {
        return Err(protocol("recovery answer is not for this operation"));
    }
    let reply = recovery.reply;
    reply.validate()?;
    if !reply.answers(original) || reply.native_status == NativeStatus::Unknown {
        return Err(protocol(
            "recovery observed no terminal reply to the original request",
        ));
    }
    if reply.cleanup_record()?.is_none() {
        return Err(protocol(
            "a recovered reply must carry the release facts observed at its run root",
        ));
    }
    let observed = recovery.evidence.get("run_root").and_then(Value::as_str);
    if !observed.is_some_and(|root| same_root(root, run_root)) {
        return Err(ApiError::new(
            ErrorCode::OwnershipMismatch,
            "recovery evidence is not from the reserved run root",
        ));
    }
    let evidence = json!({"run_root": run_root, "recovery_request_id": answer.request_id,
        "worker_evidence": recovery.evidence});
    ledger.reconcile(original, &reply, evidence)?;
    Ok(reply)
}

fn object(entries: Vec<(&str, Value)>) -> Value {
    Value::Object(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect::<Map<String, Value>>(),
    )
}

fn path_value(path: &Path) -> Result<Value, ApiError> {
    if !path.is_absolute() {
        return Err(ApiError::invalid(
            "paths sent to the worker must be absolute",
        ));
    }
    path.to_str()
        .map(|text| Value::String(text.to_string()))
        .ok_or_else(|| ApiError::invalid("paths sent to the worker must be UTF-8"))
}

/// What an idempotency key binds besides its command: the owned run roots and
/// the complete plan identity the worker re-derives from the SimIR it receives.
fn ledger_scope(payload: Option<&Value>) -> Value {
    let field = |name: &str| {
        payload
            .and_then(|value| value.get(name))
            .cloned()
            .unwrap_or(Value::Null)
    };
    object(vec![
        ("run_root", field("run_root")),
        ("original_run_root", field("original_run_root")),
        ("plan_identity", field("plan_identity")),
    ])
}

fn native_payload(request: &NativeRequest, original: Option<&Path>) -> Result<Value, ApiError> {
    let mut entries = vec![
        ("simir", request.simir.clone()),
        ("run_root", path_value(&request.run_root)?),
        ("timeout_seconds", Value::from(request.timeout.get())),
        // Explicit native authorization; the worker refuses native work without it.
        ("allow_launch", Value::Bool(true)),
        // The worker refuses a SimIR whose full plan identity differs.
        ("plan_identity", serde_json::to_value(&request.identity)?),
    ];
    if let Some(original) = original {
        entries.push(("original_run_root", path_value(original)?));
    }
    Ok(object(entries))
}

pub(crate) fn write_new(path: &Path, raw: &[u8]) -> Result<(), ApiError> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(raw)?;
    file.sync_all()?;
    Ok(())
}

fn read_reply(run_directory: &Path, command: &Command) -> Result<Reply, ApiError> {
    let mut raw = Vec::new();
    File::open(run_directory.join(REPLY_FILE))?
        .take(MAX_MESSAGE_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    decode_reply(&raw, Some(command))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{CLEANUP_SCHEMA, decode_command};
    use metaclaw_contracts::ExecutionKind;
    use std::{
        thread,
        time::{Duration, SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn open_requires_an_absolute_interpreter_source_root_and_new_session() {
        let config = WorkerConfig {
            python: PathBuf::from("python.exe"),
            python_root: PathBuf::from("python"),
            session_root: PathBuf::from("session"),
        };
        assert_eq!(
            HfssClient::open(config).unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn plan_identity_requires_all_digest_sections() {
        let digest = "a".repeat(64);
        let plan = serde_json::json!({"identity": {"physical": digest, "source": digest, "output_scope": digest,
            "numerics": digest, "request": digest, "environment": digest}});
        assert_eq!(PlanIdentity::from_plan(&plan).unwrap().physical, digest);
        let partial = serde_json::json!({"identity": {"physical": digest}});
        assert!(PlanIdentity::from_plan(&partial).is_err());
        let malformed = serde_json::json!({"identity": {"physical": "x", "source": digest, "output_scope": digest,
            "numerics": digest, "request": digest, "environment": digest}});
        assert_eq!(
            PlanIdentity::from_plan(&malformed).unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn worker_paths_are_absolute_utf8() {
        assert!(path_value(Path::new("relative/run")).is_err());
        let absolute = std::env::temp_dir().join("run");
        assert_eq!(
            path_value(&absolute).unwrap(),
            Value::String(absolute.to_string_lossy().into_owned())
        );
    }

    /// Exercises the real Python worker without any native launch. Set
    /// METACLAW_HFSS_TEST_PYTHON and METACLAW_HFSS_TEST_PYTHON_ROOT to run it.
    #[test]
    #[ignore = "requires the pinned CPython and the repository python root"]
    fn real_worker_answers_pure_operations_without_native_launch() {
        let (Ok(python), Ok(root)) = (
            std::env::var("METACLAW_HFSS_TEST_PYTHON"),
            std::env::var("METACLAW_HFSS_TEST_PYTHON_ROOT"),
        ) else {
            return;
        };
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let session = std::env::temp_dir().join(format!(
            "metaclaw-hfss-client-{}-{nanos}",
            std::process::id()
        ));
        let config = WorkerConfig {
            python: python.into(),
            python_root: root.into(),
            session_root: session.clone(),
        };
        let mut client = HfssClient::open(config).unwrap();
        let reply = client.capabilities().unwrap();
        assert!(reply.succeeded());
        assert_eq!(
            reply.payload.as_ref().unwrap()["probe_origin"],
            "static_source_declaration"
        );
        let cancel = client
            .call(client.command(Operation::Cancel), None)
            .unwrap();
        assert_eq!(cancel.error.unwrap().code, ErrorCode::Unsupported);
        let closing = client.close().unwrap();
        // Work-free commands own no native resources.
        assert!(closing.workers_reaped && closing.cleanup_verified);
        assert!(client.capabilities().is_err());
        fs::remove_dir_all(session).unwrap();
    }

    /// The libtest name of `worker_fixture` inside this unit-test binary.
    const FIXTURE: &str = "client::tests::worker_fixture";

    /// This unit-test binary runs only `worker_fixture`; the command file
    /// rides along as a filter that matches no test name.
    fn fixture_worker(command_path: String) -> Vec<String> {
        vec![
            "--ignored".to_string(),
            "--exact".to_string(),
            FIXTURE.to_string(),
            command_path,
        ]
    }

    /// Scripted stand-in for `metaclaw_solvers.hfss.worker`, spawned as a
    /// subprocess by the tests below. `fixture.json` in its working directory
    /// (the test's python root) scripts each operation, and every call is
    /// logged create-only under `calls/`. It never starts native work.
    #[test]
    #[ignore = "subprocess worker fixture spawned by the client tests"]
    fn worker_fixture() {
        let Some(path) = std::env::args().find(|arg| arg.ends_with("command.json")) else {
            return;
        };
        let command = decode_command(&fs::read(&path).unwrap()).unwrap();
        fs::create_dir_all("calls").unwrap();
        let operation = command.operation.as_str();
        File::create_new(format!("calls/{}.{operation}", command.request_id)).unwrap();
        let script: Value = serde_json::from_slice(&fs::read("fixture.json").unwrap()).unwrap();
        let step = &script[operation];
        match step.as_str() {
            // Interrupted after possibly admitting native work: it stops only
            // on its cooperative cancellation request, without a reply.
            Some("hold") => {
                let cancel = PathBuf::from(std::env::var_os("METACLAW_CANCEL_PATH").unwrap());
                for _ in 0..12_000 {
                    if cancel.exists() {
                        return;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                return;
            }
            // Lost without any reply.
            Some("lost") => return,
            _ => {}
        }
        if command.operation != Operation::Inspect {
            return;
        }
        let raw = fs::read(Path::new(&path).with_file_name(PAYLOAD_REF)).unwrap();
        let payload: Value = serde_json::from_slice(&raw).unwrap();
        let reply = recovery_answer(&command, &payload, step);
        let directory = PathBuf::from(std::env::var_os("METACLAW_WORKER_DIRECTORY").unwrap());
        write_new(&directory.join(REPLY_FILE), &encode(&reply).unwrap()).unwrap();
    }

    /// The fixture's scripted answer to a recovery inspection: an error, or a
    /// reply to the original command built from `step.recovered`.
    fn recovery_answer(command: &Command, payload: &Value, step: &Value) -> Reply {
        if let Some(error) = step.get("error") {
            let error: ApiError = serde_json::from_value(error.clone()).unwrap();
            return Reply::failure(command, NativeStatus::NotRun, error);
        }
        let original = payload["recover"]["command"].clone();
        let original: Command = serde_json::from_value(original).unwrap();
        let scripted = ApiError::new(ErrorCode::NativeFailure, "scripted native failure");
        let base = Reply::failure(&original, NativeStatus::Failed, scripted);
        let mut recovered = serde_json::to_value(base).unwrap();
        for (key, value) in step["recovered"].as_object().into_iter().flatten() {
            recovered[key] = value.clone();
        }
        let root = step.get("evidence_root").unwrap_or(&payload["run_root"]);
        let unused = ApiError::invalid("replaced below");
        let mut answer = Reply::failure(command, NativeStatus::NotRun, unused);
        answer.error = None;
        answer.payload = Some(json!({"schema": RECOVERY_SCHEMA, "reply": recovered,
            "operation_key": original.operation_key, "evidence": {"run_root": root}}));
        answer
    }

    /// A session whose interpreter is this test binary running `worker_fixture`.
    struct Fixture {
        root: PathBuf,
        config: WorkerConfig,
    }

    impl Fixture {
        fn new(label: &str, script: Value) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "metaclaw-hfss-fixture-{label}-{}-{nanos}",
                std::process::id()
            ));
            let package = root.join("python/metaclaw_solvers/hfss");
            fs::create_dir_all(&package).unwrap();
            fs::write(package.join("worker.py"), "# Scripted by worker_fixture\n").unwrap();
            let fixture = Self {
                config: WorkerConfig {
                    python: std::env::current_exe().unwrap(),
                    python_root: root.join("python"),
                    session_root: root.join("session"),
                },
                root,
            };
            fixture.script(script);
            fixture
        }

        fn script(&self, script: Value) {
            let path = self.config.python_root.join("fixture.json");
            fs::write(path, serde_json::to_vec(&script).unwrap()).unwrap();
        }

        fn open(&self) -> HfssClient {
            let mut client = HfssClient::open(self.config.clone()).unwrap();
            client.invocation = fixture_worker;
            client
        }

        fn resume(&self, acknowledged: &[String]) -> Result<HfssClient, ApiError> {
            let mut client = HfssClient::resume(self.config.clone(), acknowledged)?;
            client.invocation = fixture_worker;
            Ok(client)
        }

        /// Worker processes that ran for `operation`.
        fn calls(&self, operation: &str) -> usize {
            let Ok(entries) = fs::read_dir(self.config.python_root.join("calls")) else {
                return 0;
            };
            let suffix = format!(".{operation}");
            entries
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .filter(|name| name.ends_with(&suffix))
                .count()
        }

        /// A native request with synthetic contract-shaped digests, not a model.
        fn request(&self, key: &str) -> NativeRequest {
            let digest = "a".repeat(64);
            NativeRequest {
                simir: json!({"software_fixture": true}),
                run_root: self.root.join("native-run"),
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
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    /// The `solve_fresh` command and payload `HfssClient::solve_fresh` sends.
    fn solve(client: &HfssClient, request: &NativeRequest) -> (Command, Value) {
        let command = client.native_command(Operation::SolveFresh, request);
        (command.unwrap(), native_payload(request, None).unwrap())
    }

    /// Software-fixture release facts; they describe no actual native run.
    fn facts(native: Option<bool>, supervisor: Option<bool>, host: Option<bool>) -> Value {
        json!({"schema": CLEANUP_SCHEMA, "native_session_release": native,
            "supervisor_job_release": supervisor, "host_job_release": host})
    }

    #[test]
    fn interrupted_solve_resumes_recovers_once_and_replays_without_native_work() {
        let released = facts(Some(true), Some(true), Some(true));
        let recovered = json!({"native_status": "completed", "error": null,
            "run_id": "design-recovered", "solve_id": "design-recovered",
            "payload": {"cleanup": released}});
        let script = json!({"solve_fresh": "hold", "inspect": {"recovered": recovered}});
        let fixture = Fixture::new("recover", script);
        let mut client = fixture.open();
        let session = client.session_id().to_string();
        let request = fixture.request("campaign-step-1");
        let (command, payload) = solve(&client, &request);
        let started = client.start(command.clone(), Some(payload.clone()));
        match started.unwrap() {
            // Interruption: the dropped flight requests cancellation, reaps the
            // worker and records unknown completion.
            Started::Running(flight) => drop(flight),
            Started::Replayed(_) => panic!("a new key is never replayed"),
        }
        let state = client.ledger().state("campaign-step-1").unwrap();
        assert_eq!(state, Some(LedgerState::Unknown));
        // The owner ends without close; dropping the client shuts nothing down.
        drop(client);
        // This scripted Rust test worker has a different invocation from the
        // pinned Python entrypoint. Resume does not adopt it as production
        // reaping proof; explicit acknowledgement preserves that uncertainty.
        let mut resumed = fixture
            .resume(std::slice::from_ref(&command.request_id))
            .unwrap();
        assert_eq!(resumed.session_id(), session);
        // An unknown key is never resubmitted.
        let (retry, _) = solve(&resumed, &request);
        let refused = resumed.call(retry, Some(payload.clone())).unwrap_err();
        assert_eq!(refused.code, ErrorCode::UnknownCompletion);
        let reply = resumed.reconcile("campaign-step-1").unwrap();
        assert!(reply.answers(&command) && reply.native_status == NativeStatus::Completed);
        assert_eq!(reply.solve_id.as_deref(), Some("design-recovered"));
        // A completed key replays as one operation answering this request.
        let (again, _) = solve(&resumed, &request);
        let replayed = resumed.call(again.clone(), Some(payload)).unwrap();
        assert!(replayed.answers(&again) && replayed.solve_id == reply.solve_id);
        let replay = &replayed.payload.as_ref().unwrap()["idempotent_replay"];
        assert_eq!(replay["original_request_id"], command.request_id.as_str());
        assert!(resumed.reconcile("campaign-step-1").is_err());
        // One native worker ever ran; recovery was one read-only inspection.
        assert_eq!(fixture.calls("solve_fresh"), 1);
        assert_eq!(fixture.calls("inspect"), 1);
        let close = resumed.close().unwrap();
        assert!(
            !close.workers_reaped && !close.cleanup_verified,
            "{close:?}"
        );
        assert!(
            close
                .operations
                .iter()
                .all(OperationCleanup::cleanup_verified)
        );
        assert!(close.unknown_operations.is_empty(), "{close:?}");
    }

    #[test]
    fn unconcluded_command_blocks_resume_until_named_and_is_never_killed() {
        let fixture = Fixture::new("orphan", json!({"solve_fresh": "hold"}));
        let mut client = fixture.open();
        let request = fixture.request("campaign-step-2");
        let (command, payload) = solve(&client, &request);
        let started = client.start(command.clone(), Some(payload));
        match started.unwrap() {
            // The owner vanishes without concluding: no wait, cancel or drop runs.
            Started::Running(flight) => std::mem::forget(flight),
            Started::Replayed(_) => panic!("a new key is never replayed"),
        }
        drop(client);
        let refused = fixture.resume(&[]).unwrap_err();
        assert_eq!(refused.code, ErrorCode::ResourceUnavailable);
        assert!(refused.message.contains(&command.request_id));
        let unrelated = ["unrelated-request".to_string()];
        let mismatched = fixture.resume(&unrelated).unwrap_err();
        assert_eq!(mismatched.code, ErrorCode::ResourceUnavailable);
        // Resume never signals the worker. Here the operator stops it through
        // the runtime's own cooperative cancellation file.
        let run = fixture.config.session_root.join("runs");
        let marker = run.join(&command.request_id).join("cancel.requested.json");
        fs::write(marker, b"{}").unwrap();
        let named = [command.request_id.clone()];
        let resumed = fixture.resume(&named).unwrap();
        let state = resumed.ledger().state(&command.operation_key).unwrap();
        // It stays unknown: never relaunched and never assumed failed.
        assert_eq!(state, Some(LedgerState::Unknown));
    }

    #[test]
    fn recovery_refusals_and_absent_evidence_keep_the_operation_unknown() {
        let fixture = Fixture::new("refusals", json!({"solve_fresh": "lost"}));
        let mut client = fixture.open();
        // A worker lost without a reply leaves native work unknown, never failed.
        let request = fixture.request("campaign-step-3");
        let lost = client.solve_fresh(request).unwrap();
        assert_eq!(lost.native_status, NativeStatus::Unknown);
        let completed = json!({"native_status": "completed", "error": null,
            "run_id": "design-recovered", "solve_id": "design-recovered",
            "payload": {"cleanup": facts(Some(true), Some(true), Some(true))}});
        let mut other_request = completed.clone();
        other_request["request_id"] = json!("another-request");
        let mut no_facts = completed.clone();
        no_facts["payload"] = json!({});
        let absent = json!({"code": "unknown_completion", "message": "no released evidence"});
        let foreign = json!({"code": "ownership_mismatch", "message": "another request"});
        let elsewhere = json!({"recovered": completed, "evidence_root": "C:\\elsewhere"});
        let misaddressed = json!({"recovered": other_request});
        let unfinished = json!({"recovered": {"native_status": "unknown",
            "error": {"code": "unknown_completion", "message": "scripted"}}});
        let unobserved = json!({"recovered": no_facts});
        let steps = [
            (json!({"error": absent}), ErrorCode::UnknownCompletion),
            (json!({"error": foreign}), ErrorCode::OwnershipMismatch),
            (elsewhere, ErrorCode::OwnershipMismatch),
            (misaddressed, ErrorCode::ProtocolMismatch),
            (unfinished, ErrorCode::ProtocolMismatch),
            (unobserved, ErrorCode::ProtocolMismatch),
        ];
        for (step, code) in steps {
            fixture.script(json!({"inspect": step}));
            let error = client.reconcile("campaign-step-3").unwrap_err();
            assert_eq!(error.code, code, "{error:?}");
            let state = client.ledger().state("campaign-step-3").unwrap();
            assert_eq!(state, Some(LedgerState::Unknown));
        }
        // A precisely failed outcome resolves completion; nothing is invented.
        let failed = json!({"payload": {"cleanup": facts(None, None, Some(true))}});
        fixture.script(json!({"inspect": {"recovered": failed}}));
        let reply = client.reconcile("campaign-step-3").unwrap();
        assert_eq!(reply.native_status, NativeStatus::Failed);
        assert!(reply.solve_id.is_none() && reply.artifacts.is_empty() && reply.error.is_some());
        assert_eq!(fixture.calls("solve_fresh"), 1);
        assert_eq!(fixture.calls("inspect"), 7);
        let close = client.close().unwrap();
        assert!(close.cleanup_verified && close.unknown_operations.is_empty());
        // Cleanup rests on the observed Job release alone, reported as such.
        let row = &close.operations[0];
        assert_eq!(row.operation_key, "campaign-step-3");
        let verdict = row.assessment.as_ref().unwrap();
        assert_eq!(verdict.basis, "owned_process_tree_release");
    }

    #[test]
    fn recovered_extraction_keeps_its_original_solve_owner() {
        let ownership = json!({"classification": "extraction_only",
            "fresh_auxiliary_analyze_calls": 0});
        let extracted = json!({"native_status": "completed", "error": null,
            "run_id": "design-extract", "original_solve_id": "design-original",
            "payload": {"cleanup": facts(Some(true), Some(true), None),
                "execution_ownership": ownership}});
        let mut solved = extracted.clone();
        solved["solve_id"] = json!("design-extract");
        let script = json!({"extract": "lost", "inspect": {"recovered": solved}});
        let fixture = Fixture::new("extract", script);
        let mut client = fixture.open();
        let request = fixture.request("campaign-step-4");
        let original_root = fixture.root.join("original-run");
        let lost = client.extract(request.clone(), &original_root).unwrap();
        assert_eq!(lost.native_status, NativeStatus::Unknown);
        // An extraction that claims a solve of its own is refused, not recorded.
        let refused = client.reconcile("campaign-step-4").unwrap_err();
        assert_eq!(refused.code, ErrorCode::ProtocolMismatch);
        let script = json!({"extract": "lost", "inspect": {"recovered": extracted}});
        fixture.script(script);
        let reply = client.reconcile("campaign-step-4").unwrap();
        assert_eq!(reply.execution_kind, ExecutionKind::ExtractionOnly);
        assert_eq!(reply.original_solve_id.as_deref(), Some("design-original"));
        assert!(reply.solve_id.is_none());
        let replayed = client.extract(request, &original_root).unwrap();
        assert_eq!(replayed.original_solve_id, reply.original_solve_id);
        assert!(replayed.solve_id.is_none() && replayed.run_id == reply.run_id);
        assert_eq!(fixture.calls("extract"), 1);
    }

    #[test]
    fn closed_client_launches_nothing_and_its_session_stays_resumable() {
        let fixture = Fixture::new("closed", json!({}));
        let mut client = fixture.open();
        let close = client.close().unwrap();
        assert!(close.cleanup_verified && close.operations.is_empty());
        let request = fixture.request("campaign-step-5");
        let refused = [
            client.capabilities().unwrap_err(),
            client.solve_fresh(request).unwrap_err(),
            client.reconcile("campaign-step-5").unwrap_err(),
        ];
        for error in refused {
            assert_eq!(error.code, ErrorCode::ResourceUnavailable);
        }
        assert!(!fixture.config.python_root.join("calls").exists());
        // Close ended this client's ownership, not the session.
        let resumed = fixture.resume(&[]).unwrap();
        assert_eq!(resumed.session_id(), client.session_id());
    }

    #[test]
    fn a_second_native_ownership_key_for_a_reserved_root_never_launches_a_worker() {
        let fixture = Fixture::new("root-owner", json!({"solve_fresh": "lost"}));
        let mut client = fixture.open();
        // k0 completed at the shared `native-run` root, recorded as the client records one; no worker ran.
        let first = fixture.request("campaign-step-k0");
        let (command_k0, payload_k0) = solve(&client, &first);
        let scope_k0 = ledger_scope(Some(&payload_k0));
        client.ledger().begin(&command_k0, &scope_k0).unwrap();
        let placeholder = ApiError::new(ErrorCode::NativeFailure, "replaced below");
        let mut completed = Reply::failure(&command_k0, NativeStatus::Failed, placeholder);
        completed.native_status = NativeStatus::Completed;
        completed.error = None;
        completed.run_id = Some("design-x".to_string());
        completed.solve_id = Some("design-x".to_string());
        completed.payload = Some(json!({"cleanup": facts(Some(true), Some(true), Some(true))}));
        client.ledger().finish(&command_k0, &completed).unwrap();
        // k1 names the identical root: refused at the public entry before any worker, naming k0.
        let (command_k1, payload_k1) = solve(&client, &fixture.request("campaign-step-k1"));
        let refused = match client.start(command_k1, Some(payload_k1)) {
            Err(error) => error,
            Ok(_) => panic!("a second owner was admitted for a reserved root"),
        };
        assert_eq!(refused.code, ErrorCode::ProtocolMismatch, "{refused:?}");
        assert!(refused.message.contains("campaign-step-k0"), "{refused:?}");
        assert_eq!(fixture.calls("solve_fresh"), 0);
        assert_eq!(client.ledger().state("campaign-step-k1").unwrap(), None);
        assert!(client.reconcile("campaign-step-k1").is_err());
        // The same refusal through the typed public call and for an extraction; still no worker.
        let refused = client
            .solve_fresh(fixture.request("campaign-step-k1"))
            .unwrap_err();
        assert_eq!(refused.code, ErrorCode::ProtocolMismatch);
        let original = fixture.root.join("original-run");
        let refused = client
            .extract(fixture.request("campaign-step-k1"), &original)
            .unwrap_err();
        assert_eq!(refused.code, ErrorCode::ProtocolMismatch);
        assert_eq!(fixture.calls("solve_fresh") + fixture.calls("extract"), 0);
        // k0 keeps its own answer without a worker; a different root is free for a new key.
        let replayed = client.solve_fresh(first).unwrap();
        assert_eq!(replayed.solve_id.as_deref(), Some("design-x"));
        assert_eq!(fixture.calls("solve_fresh"), 0);
        let mut elsewhere = fixture.request("campaign-step-k2");
        elsewhere.run_root = fixture.root.join("another-run");
        let lost = client.solve_fresh(elsewhere).unwrap();
        assert_eq!(lost.native_status, NativeStatus::Unknown);
        assert_eq!(fixture.calls("solve_fresh"), 1);
        let close = client.close().unwrap();
        let keys: Vec<&str> = close
            .operations
            .iter()
            .map(|row| row.operation_key.as_str())
            .collect();
        assert_eq!(keys, ["campaign-step-k0", "campaign-step-k2"]);
    }

    /// Drives the real Python recovery route over synthetic missing, unreleased
    /// and foreign evidence; nothing native runs. Set METACLAW_HFSS_TEST_PYTHON
    /// and METACLAW_HFSS_TEST_PYTHON_ROOT to run it.
    #[test]
    #[ignore = "requires the pinned CPython and the repository python root"]
    fn real_worker_recovery_refusals_keep_the_operation_unknown() {
        let (Ok(python), Ok(python_root)) = (
            std::env::var("METACLAW_HFSS_TEST_PYTHON"),
            std::env::var("METACLAW_HFSS_TEST_PYTHON_ROOT"),
        ) else {
            return;
        };
        let fixture = Fixture::new("real-recovery", json!({}));
        let config = WorkerConfig {
            python: python.into(),
            python_root: python_root.into(),
            session_root: fixture.root.join("real-session"),
        };
        let mut client = HfssClient::open(config).unwrap();
        let request = fixture.request("campaign-step-6");
        let (command, payload) = solve(&client, &request);
        // A lost worker, recorded as the client records one.
        let scope = ledger_scope(Some(&payload));
        client.ledger().begin(&command, &scope).unwrap();
        let lost = ApiError::new(ErrorCode::UnknownCompletion, "fixture: worker lost");
        let unknown = Reply::failure(&command, NativeStatus::Unknown, lost);
        client.ledger().finish(&command, &unknown).unwrap();
        let key = command.operation_key.clone();
        // No owned evidence exists at the reserved run root.
        let error = client.reconcile(&key).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidInput, "{error:?}");
        let stage = fixture.root.join("native-run-host");
        fs::create_dir_all(&stage).unwrap();
        fs::create_dir_all(&request.run_root).unwrap();
        let release = json!({"exitCode": null, "timedOut": true, "processReleaseVerified": false,
            "jobTerminationPerformed": true});
        fs::write(stage.join("host-release.yaml"), release.to_string()).unwrap();
        // An unverified managed release leaves completion unknown.
        let error = client.reconcile(&key).unwrap_err();
        assert_eq!(error.code, ErrorCode::UnknownCompletion, "{error:?}");
        let root = path_value(&request.run_root).unwrap();
        let foreign = json!({"schema": "metaclaw.hfss-design-host-request/2", "simir": {},
            "run_root": root});
        fs::write(stage.join("request.yaml"), foreign.to_string()).unwrap();
        let release = json!({"exitCode": 0, "timedOut": false, "processReleaseVerified": true,
            "jobTerminationPerformed": false});
        fs::write(stage.join("host-release.yaml"), release.to_string()).unwrap();
        // A released stage whose request carries another identity is foreign.
        let error = client.reconcile(&key).unwrap_err();
        assert_eq!(error.code, ErrorCode::OwnershipMismatch, "{error:?}");
        let state = client.ledger().state(&key).unwrap();
        assert_eq!(state, Some(LedgerState::Unknown));
        let close = client.close().unwrap();
        assert_eq!(close.unknown_operations, [key]);
    }
}
