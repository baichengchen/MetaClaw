//! Owned local child execution with explicit completion, cancellation, and receipts.
//!
//! The runtime owns its child handle, never attaches by PID, and never kills a
//! process tree. Vendor descendants remain the version-pinned worker's responsibility.
//! `Drop` requests cooperative cancellation and blocks to reap the owned worker.
//! Always call `wait` or `cancel_and_wait` to receive errors and cleanup evidence.

use metaclaw_contracts::{
    ApiError, CleanupReceipt, ErrorCode, ExecutionKind, OwnerIdentity, PhaseInterval, Seconds,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub mod ado_service;
pub mod amplifier_service;
pub mod browser_access;
mod assistant_core;
pub mod board_service;
pub mod circuit_service;
pub mod layout_em_service;
pub mod designer_http;
pub mod engine_health;
pub mod field_view;
pub mod filter_designer_service;
pub mod filter_service;
pub mod flexible_service;
pub mod geometry_service;
pub mod hfss_resource_owner;
pub mod hfss_service;
pub mod installed_identity;
pub mod lens_jobs;
pub mod lens_model;
mod lens_planar;
mod lens_radome;
pub mod materials_http;
#[cfg(windows)]
pub mod lens_process;
pub mod rfic_math;
pub mod rfic_service;
pub mod scene_feature_routes;
pub mod scene_results;
pub mod session;
pub mod studio_history;
pub mod studio_service;
pub mod t1_service;
pub mod unit_cell_harp;
pub mod whole_device_service;
mod worker_stream;

const MAX_JSON_OUTPUT_BYTES: u64 = 16 * 1024 * 1024;

/// Explicit policy for a small, run-owned JSON output. Large arrays stay in files.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonOutputPolicy {
    pub relative_path: PathBuf,
    /// RFC 6901 pointer checked against the exact expected value; empty selects root.
    pub pointer: String,
    pub expected: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerSpec {
    pub schema: String,
    pub owner: OwnerIdentity,
    pub execution_kind: ExecutionKind,
    pub executable: PathBuf,
    pub args: Vec<String>,
    pub working_directory: PathBuf,
    /// Created exclusively before launch; an existing directory is a reuse error.
    pub run_directory: PathBuf,
    #[serde(default)]
    pub environment: BTreeMap<String, String>,
    pub output: JsonOutputPolicy,
    /// Forced cancellation is available only for an explicitly declared leaf worker.
    #[serde(default)]
    pub leaf_worker: bool,
    /// True only when this exact worker entrypoint implements METACLAW_CANCEL_PATH.
    #[serde(default)]
    pub cooperative_cancellation: bool,
}

impl WorkerSpec {
    pub fn validate(&self) -> Result<(), ApiError> {
        if self.schema != "metaclaw.worker.request/1" {
            return Err(ApiError::new(
                ErrorCode::ProtocolMismatch,
                "unsupported worker request schema",
            ));
        }
        self.owner.validate()?;
        if !self.executable.is_absolute() || !self.executable.is_file() {
            return Err(ApiError::invalid(
                "worker executable must name an existing absolute file",
            ));
        }
        if !self.working_directory.is_absolute() || !self.working_directory.is_dir() {
            return Err(ApiError::invalid(
                "worker working directory must be an existing absolute directory",
            ));
        }
        if !self.run_directory.is_absolute() || self.run_directory.exists() {
            return Err(ApiError::invalid(
                "fresh worker requires a new absolute run directory",
            ));
        }
        let p = &self.output.relative_path;
        if p.as_os_str().is_empty() || p.components().any(|c| !matches!(c, Component::Normal(_))) {
            return Err(ApiError::invalid(
                "output must be a relative child path without traversal",
            ));
        }
        if !self.output.pointer.is_empty() && !self.output.pointer.starts_with('/') {
            return Err(ApiError::invalid(
                "output pointer must be empty or start with /",
            ));
        }
        if self
            .environment
            .keys()
            .any(|k| k.starts_with("METACLAW_WORKER_") || k == "METACLAW_CANCEL_PATH")
        {
            return Err(ApiError::invalid(
                "worker ownership environment is reserved",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    pub parent_pid: u32,
    pub executable: PathBuf,
    pub spawn_unix_ms: u128,
    /// Windows process creation time from the owned kernel handle, not a PID query.
    pub os_creation_time_100ns: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkerReceipt {
    pub schema: String,
    pub owner: OwnerIdentity,
    pub execution_kind: ExecutionKind,
    pub process: ProcessIdentity,
    pub exit_code: Option<i32>,
    pub output_policy_verified: bool,
    /// No process/JSON success is promoted into numerical qualification.
    pub numerical_qualification_claimed: bool,
    pub observed_request_to_verified_output_s: Option<Seconds>,
    pub observed_request_to_output_check_s: Seconds,
    pub observed_request_to_cleanup_s: Seconds,
    pub worker_cpu_seconds: Option<Seconds>,
    pub phases: Vec<PhaseInterval>,
    pub cleanup: CleanupReceipt,
    pub error: Option<ApiError>,
    pub startup_journal_error: Option<ApiError>,
}

/// Exclusive process owner. Constructible only by spawning a new child.
pub struct OwnedWorker {
    child: Child,
    spec: WorkerSpec,
    process: ProcessIdentity,
    started: Instant,
    spawn_completed_s: f64,
    reaped: bool,
    cancel_requested: bool,
    forced: bool,
    startup_journal_error: Option<ApiError>,
}

impl OwnedWorker {
    pub fn spawn(spec: WorkerSpec) -> Result<Self, ApiError> {
        let started = Instant::now();
        spec.validate()?;
        let executable = fs::canonicalize(&spec.executable)?;
        let spawn_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| ApiError::new(ErrorCode::Io, e.to_string()))?
            .as_millis();
        // Parent exists by contract; exclusive creation prevents stale answer reuse.
        fs::create_dir(&spec.run_directory)?;
        atomic_json_new(&spec.run_directory.join("request.json"), &spec)?;
        let stdout = File::create(spec.run_directory.join("stdout.log"))?;
        let stderr = File::create(spec.run_directory.join("stderr.log"))?;
        let mut command = Command::new(&spec.executable);
        command
            .args(&spec.args)
            .current_dir(&spec.working_directory)
            .envs(&spec.environment)
            .env("METACLAW_WORKER_RUN_ID", &spec.owner.run_id)
            .env("METACLAW_WORKER_DIRECTORY", &spec.run_directory)
            .env(
                "METACLAW_CANCEL_PATH",
                spec.run_directory.join("cancel.requested.json"),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(stderr));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW, no interactive windows.
        }
        crate::filter_designer_service::process::remove_withheld(&mut command);
        let child = match command.spawn() {
            Ok(child) => child,
            Err(error) => {
                let error = ApiError::from(error);
                atomic_json_new(&spec.run_directory.join("launch-error.json"), &error)?;
                return Err(error);
            }
        };
        let process = ProcessIdentity {
            pid: child.id(),
            parent_pid: std::process::id(),
            executable,
            spawn_unix_ms,
            os_creation_time_100ns: native_times(&child).map(|x| x.0),
        };
        let mut worker = Self {
            child,
            spec,
            process,
            started,
            spawn_completed_s: started.elapsed().as_secs_f64(),
            reaped: false,
            cancel_requested: false,
            forced: false,
            startup_journal_error: None,
        };
        // A journal write can fail after a real child exists. Return its owner
        // with the failure recorded instead of hiding a blocking Drop in Err.
        worker.startup_journal_error = atomic_json_new(
            &worker.spec.run_directory.join("process-started.json"),
            &worker.process,
        )
        .err();
        Ok(worker)
    }

    pub fn identity(&self) -> &ProcessIdentity {
        &self.process
    }

    pub fn startup_journal_error(&self) -> Option<&ApiError> {
        self.startup_journal_error.as_ref()
    }

    /// Observe completion only through this owner's child handle. A returned
    /// receipt has explicitly reaped the child and applied the output policy.
    pub fn try_wait(&mut self) -> Result<Option<WorkerReceipt>, ApiError> {
        if self.reaped {
            return Err(ApiError::new(ErrorCode::ProtocolMismatch, "worker already reaped"));
        }
        let Some(status) = self.child.try_wait()? else { return Ok(None); };
        self.reaped = true;
        self.finish_receipt(status).map(Some)
    }

    /// Durable cooperative request only. This does not claim acknowledgement or stop.
    pub fn request_cancel(&mut self) -> Result<(), ApiError> {
        if !self.spec.cooperative_cancellation {
            return Err(ApiError::new(
                ErrorCode::Unsupported,
                "this worker route does not implement cooperative cancellation",
            ));
        }
        if !self.cancel_requested {
            atomic_json_new(
                &self.spec.run_directory.join("cancel.requested.json"),
                &serde_json::json!({"schema":"metaclaw.worker.cancel/1","run_id":self.spec.owner.run_id,
                    "requested":true,"acknowledged":false}),
            )?;
            self.cancel_requested = true;
        }
        Ok(())
    }

    /// Force only this owned kernel handle, only for a declared worker with no children.
    /// HFSS is not a leaf worker; its shutdown belongs to the pinned vendor bridge.
    pub fn terminate_leaf_and_wait(&mut self) -> Result<WorkerReceipt, ApiError> {
        if !self.spec.leaf_worker {
            return Err(ApiError::new(
                ErrorCode::Unsupported,
                "forced root termination rejected: worker may own vendor descendants",
            ));
        }
        if self.spec.cooperative_cancellation {
            self.request_cancel()?;
        }
        if self.child.try_wait()?.is_none() {
            self.child.kill()?;
            self.forced = true;
        }
        self.wait_inner()
    }

    pub fn cancel_and_wait(&mut self) -> Result<WorkerReceipt, ApiError> {
        self.request_cancel()?;
        self.wait_inner()
    }

    /// Explicitly wait/reap the child, then verify and flush its required output.
    /// No arbitrary timeout is interpreted as solver convergence or failure.
    pub fn wait(mut self) -> Result<WorkerReceipt, ApiError> {
        self.wait_inner()
    }

    /// Join this owner while forwarding an explicitly supplied local cancellation
    /// record. The caller owns the record's parent directory. A malformed or
    /// inaccessible record requests cancellation and still joins the child; it
    /// never turns an I/O error into an unobserved detached process.
    pub fn wait_with_external_cancel(mut self, path: &Path) -> Result<WorkerReceipt, ApiError> {
        fn requested(path: &Path) -> Result<bool, ApiError> {
            if !path.is_absolute() || path.file_name().is_none() {
                return Err(ApiError::invalid(
                    "Absolute owned cancellation file required",
                ));
            }
            for ancestor in path.ancestors().skip(1) {
                let meta = fs::symlink_metadata(ancestor)?;
                #[cfg(windows)]
                let linked = {
                    use std::os::windows::fs::MetadataExt;
                    meta.file_attributes() & 0x400 != 0
                };
                #[cfg(not(windows))]
                let linked = meta.file_type().is_symlink();
                if linked || !meta.is_dir() {
                    return Err(ApiError::invalid(
                        "Cancellation parent must be an unlinked owned directory",
                    ));
                }
            }
            let meta = match fs::symlink_metadata(path) {
                Ok(v) => v,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                Err(e) => return Err(e.into()),
            };
            #[cfg(windows)]
            let linked = {
                use std::os::windows::fs::MetadataExt;
                meta.file_attributes() & 0x400 != 0
            };
            #[cfg(not(windows))]
            let linked = meta.file_type().is_symlink();
            if linked || !meta.is_file() || meta.len() > 4096 {
                return Err(ApiError::invalid(
                    "Cancellation record must be an unlinked file of at most 4 KiB",
                ));
            }
            let mut bytes = Vec::new();
            File::open(path)?.take(4097).read_to_end(&mut bytes)?;
            if bytes.len() > 4096 {
                return Err(ApiError::invalid("Cancellation record grew beyond 4 KiB"));
            }
            let value: serde_json::Value = serde_json::from_slice(&bytes)?;
            if value["schema"] != "metaclaw.worker.cancel/1" || value["requested"] != true {
                return Err(ApiError::invalid(
                    "External cancellation record protocol differs",
                ));
            }
            Ok(true)
        }
        let mut external_error = None;
        loop {
            if !self.cancel_requested && external_error.is_none() {
                let request = requested(path);
                if !matches!(request, Ok(false)) {
                    if let Err(error) = request {
                        external_error = Some(error);
                    }
                    if let Err(error) = self.request_cancel() {
                        external_error.get_or_insert(error);
                    }
                }
            }
            let observed = match self.child.try_wait() {
                Ok(v) => v,
                Err(error) => {
                    external_error.get_or_insert_with(|| error.into());
                    if let Err(error) = self.request_cancel() {
                        external_error.get_or_insert(error);
                    }
                    // Preserve the owner and explicitly attempt a final join even
                    // when the nonblocking status query itself failed.
                    Some(self.child.wait()?)
                }
            };
            if let Some(status) = observed {
                self.reaped = true;
                let receipt = self.finish_receipt(status)?;
                if let Some(error) = external_error {
                    atomic_json_new(
                        &self.spec.run_directory.join("external-cancel-error.json"),
                        &error,
                    )?;
                    return Err(ApiError::new(
                        ErrorCode::UnknownCompletion,
                        format!(
                            "External cancellation control failed after explicit worker reaping; see receipt.json and external-cancel-error.json: {}",
                            error.message
                        ),
                    ));
                }
                return Ok(receipt);
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    fn wait_inner(&mut self) -> Result<WorkerReceipt, ApiError> {
        if self.reaped {
            return Err(ApiError::new(
                ErrorCode::ProtocolMismatch,
                "worker already completed and was reaped",
            ));
        }
        let status = self.child.wait()?;
        self.reaped = true;
        self.finish_receipt(status)
    }

    fn finish_receipt(&self, status: ExitStatus) -> Result<WorkerReceipt, ApiError> {
        let solve_end = self.started.elapsed().as_secs_f64();
        let cpu = native_times(&self.child).and_then(|x| Seconds::new(x.1).ok());
        let outcome = if let Some(error) = self.startup_journal_error.clone() {
            Err(error)
        } else if !status.success() {
            Err(ApiError::new(
                if self.cancel_requested {
                    ErrorCode::Cancelled
                } else {
                    ErrorCode::NativeFailure
                },
                format!("worker exited with {:?}", status.code()),
            ))
        } else {
            self.verify_output()
        };
        let verified_at = self.started.elapsed().as_secs_f64();
        // Child output handles are closed by exit; flush native-written log bytes explicitly.
        for name in ["stdout.log", "stderr.log"] {
            OpenOptions::new()
                .write(true)
                .open(self.spec.run_directory.join(name))?
                .sync_all()?;
        }
        let cleaned_at = self.started.elapsed().as_secs_f64();
        let receipt = WorkerReceipt {
            schema: "metaclaw.worker.receipt/1".into(), owner: self.spec.owner.clone(),
            execution_kind: self.spec.execution_kind, process: self.process.clone(), exit_code: status.code(),
            output_policy_verified: outcome.is_ok(), numerical_qualification_claimed: false,
            observed_request_to_verified_output_s: if outcome.is_ok() {Some(Seconds::new(verified_at)?)} else {None},
            observed_request_to_output_check_s: Seconds::new(verified_at)?,
            observed_request_to_cleanup_s: Seconds::new(cleaned_at)?, worker_cpu_seconds: cpu,
            phases: vec![PhaseInterval::new("host_preparation_and_launch", 0.0, self.spawn_completed_s)?,
                PhaseInterval::new("worker_lifecycle", self.spawn_completed_s, solve_end)?,
                PhaseInterval::new("output_verification_and_durability", solve_end, verified_at)?,
                PhaseInterval::new("host_cleanup", verified_at, cleaned_at)?],
            cleanup: CleanupReceipt { worker_reaped: self.reaped, cancellation_requested: self.cancel_requested,
                forced_root_termination: self.forced, descendant_cleanup_verified: false, gpu_completion_verified: false,
                duration_s: Seconds::new(cleaned_at-verified_at)?,
                limitations: vec!["Worker CPU only; descendant CPU is not included.".into(),
                    "Vendor descendant shutdown and GPU completion require the worker's own native receipt.".into(),
                    "Worker lifecycle includes child exit/reaping and any child-owned cleanup; host_cleanup only flushes host log files.".into(),
                    "Clock begins in OwnedWorker::spawn, before validation/launch; caller executable startup and JSON parsing are outside this boundary.".into(),
                    "Receipt serialization follows the measured verified-output boundary.".into()] },
            error: outcome.err(),
            startup_journal_error: self.startup_journal_error.clone(),
        };
        atomic_json_new(&self.spec.run_directory.join("receipt.json"), &receipt)?;
        Ok(receipt)
    }

    fn verify_output(&self) -> Result<(), ApiError> {
        let root = fs::canonicalize(&self.spec.run_directory)?;
        let path = fs::canonicalize(root.join(&self.spec.output.relative_path))?;
        if !path.starts_with(&root) {
            return Err(ApiError::new(
                ErrorCode::OwnershipMismatch,
                "output escapes run directory",
            ));
        }
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        if file.metadata()?.len() > MAX_JSON_OUTPUT_BYTES {
            return Err(ApiError::invalid(
                "JSON output exceeds 16 MiB; use binary array artifacts",
            ));
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let value: serde_json::Value = serde_json::from_slice(&bytes)?;
        if value.pointer(&self.spec.output.pointer) != Some(&self.spec.output.expected) {
            return Err(ApiError::new(
                ErrorCode::OwnershipMismatch,
                "worker output failed the declared exact policy",
            ));
        }
        file.sync_all()?;
        Ok(())
    }
}

impl Drop for OwnedWorker {
    fn drop(&mut self) {
        if !self.reaped {
            // Preservation-first fallback: do not kill a worker holding unsaved vendor state.
            if self.spec.cooperative_cancellation {
                let _ = self.request_cancel();
            }
            if self.child.wait().is_ok() {
                self.reaped = true;
            }
        }
    }
}

/// Exclusive durable write. Existing evidence is never overwritten.
pub fn atomic_json_new(path: &Path, value: &impl Serialize) -> Result<(), ApiError> {
    let temporary = path.with_extension("json.partial");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    drop(file);
    // hard_link is an atomic no-replace installation; rename can replace on Unix.
    fs::hard_link(&temporary, path)?;
    fs::remove_file(&temporary)?;
    Ok(())
}

#[cfg(windows)]
fn native_times(child: &Child) -> Option<(u64, f64)> {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    impl FileTime {
        fn ticks(&self) -> u64 {
            (u64::from(self.high) << 32) | u64::from(self.low)
        }
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetProcessTimes(
            process: *mut std::ffi::c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    let (mut creation, mut exit, mut kernel, mut user) = (
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
    );
    // SAFETY: Child keeps the owned process handle live. Four distinct initialized
    // FILETIME values have the exact Win32 layout and writable pointers for this call.
    let ok = unsafe {
        GetProcessTimes(
            child.as_raw_handle(),
            &mut creation,
            &mut exit,
            &mut kernel,
            &mut user,
        )
    };
    (ok != 0).then(|| {
        (
            creation.ticks(),
            (kernel.ticks() as f64 + user.ticks() as f64) / 10_000_000.0,
        )
    })
}
#[cfg(not(windows))]
fn native_times(_child: &Child) -> Option<(u64, f64)> {
    None
}

pub(crate) mod source_namespace;
pub mod suite_service;

pub mod worker_registry;
