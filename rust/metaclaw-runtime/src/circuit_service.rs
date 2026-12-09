//! Durable local CPU circuit jobs. The typed numerical worker owns physics.
use crate::{JsonOutputPolicy, OwnedWorker, WorkerReceipt, WorkerSpec};
use metaclaw_contracts::{ErrorCode, ExecutionKind, OwnerIdentity};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    path::PathBuf,
    time::{Duration, Instant},
};
mod artifacts;
mod deembed;
pub(crate) mod devices;
mod protocol;
mod storage;
use artifacts::Artifact;
pub(crate) use artifacts::error as artifact_error;
pub use artifacts::{MAX_ARTIFACT_RESPONSE_BYTES, artifact_route};
use protocol::Protocol;
#[cfg(test)]
#[path = "circuit_service/layout_em_host_tests.rs"]
pub(crate) mod layout_em_host_tests;
#[cfg(test)]
mod tests;
pub type Result<T> = std::result::Result<T, String>;
const INPUT_MAX: u64 = 4 << 20;
/// Optional client-supplied planner estimate echoed in job status.
const ESTIMATE_MAX: usize = 4096;
/// The worker receives at most 4 MiB; HTTP also carries the bounded client id
/// and the optional bounded planner estimate.
pub const MAX_SUBMISSION_BYTES: usize = (4 << 20) + 1024 + ESTIMATE_MAX;
// Board /2 results currently need about 200 KiB. This also admits larger native
// evidence without changing the owned worker's 16 MiB JSON output policy.
const RESULT_MAX: u64 = 16 << 20;
const RECORD_MAX: u64 = 24 << 20;
fn wall() -> u64 {
    300
}
fn artifacts() -> u64 {
    32 << 20
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub worker_executable: PathBuf,
    #[serde(default = "wall")]
    pub max_wall_seconds: u64,
    #[serde(default = "artifacts")]
    pub max_artifact_bytes: u64,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: String,
    namespace: String,
    id: String,
    client_request_id: String,
    created_at: String,
    updated_at: String,
    status: String,
    request: Value,
    process: Option<crate::ProcessIdentity>,
    receipt: Option<WorkerReceipt>,
    result: Option<Value>,
    failure: Option<Value>,
    error: Option<String>,
    cancel_requested: bool,
    cleanup_verified: bool,
    // Layout-only additions. Absent fields keep earlier records byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    artifact_limit_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    artifacts: Option<Vec<Artifact>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    estimate: Option<Value>,
}
struct Active {
    id: String,
    worker: OwnedWorker,
    started: Instant,
    wall_limit: Duration,
    artifact_limit: u64,
}
pub struct Service {
    config: Config,
    protocol: Protocol,
    namespace: String,
    _lease: File,
    jobs: BTreeMap<String, Record>,
    active: Option<Active>,
    capabilities: Option<Value>,
    device_probe: devices::Probe,
    readiness_error: Option<String>,
    blocked: Option<String>,
    closed: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Submission {
    client_request_id: String,
    request: Value,
    #[serde(default)]
    estimate: Option<Value>,
}
fn valid_id(s: &str) -> bool {
    s.len() == 24
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn terminal(s: &str) -> bool {
    [
        "numerical_converged",
        "completed",
        "failed",
        "cancelled",
        "timed_out",
    ]
    .contains(&s)
}
/// Expose only a bounded message from the already verified native failure.
/// Durable records and the process owner's original error stay unchanged.
fn native_diagnostic(row: &Record) -> Option<&str> {
    if row.status != "failed" || !row.cleanup_verified {
        return None;
    }
    // A spawn failure has no native process/failure binding. Host-enforced
    // termination and policy errors must keep their own authoritative reason.
    row.process.as_ref()?;
    let receipt = row.receipt.as_ref()?;
    let native_error = receipt.error.as_ref()?;
    if !receipt.cleanup.worker_reaped
        || receipt.cleanup.forced_root_termination
        || receipt.exit_code.is_none_or(|code| code == 0)
        || native_error.code != ErrorCode::NativeFailure
        || row.error.as_deref() != Some(native_error.to_string().as_str())
    {
        return None;
    }
    let failure = row.failure.as_ref()?;
    if failure["schema"] != Protocol::from_job(&row.schema)?.result()
        || failure["status"] != "failed"
        || failure["physical_qualified"] != false
        || failure["installed_runtime_admitted"] != false
    {
        return None;
    }
    let text = failure["error"].as_str()?;
    if text.is_empty()
        || text.len() > 2048
        || text.trim().is_empty()
        || text
            .chars()
            .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
    {
        return None;
    }
    Some(text)
}
fn public(row: &Record) -> Value {
    let mut value = json!({"id":row.id,"client_request_id":row.client_request_id,"created_at":row.created_at,"updated_at":row.updated_at,"status":row.status,"error":row.error,"cancel_requested":row.cancel_requested,"cleanup_verified":row.cleanup_verified,"physical_qualified":false});
    if let Some(message) = native_diagnostic(row) {
        value["diagnostic"] = json!(message);
    }
    value
}
impl Service {
    pub fn open(config: Config) -> Result<Self> {
        Self::open_protocol(config, Protocol::Circuit)
    }
    pub(crate) fn open_layout_em(config: Config) -> Result<Self> {
        Self::open_protocol(config, Protocol::LayoutEm)
    }
    fn open_protocol(config: Config, protocol: Protocol) -> Result<Self> {
        if !protocol.accepts_wall_policy(config.max_wall_seconds)
            || !protocol.accepts_artifact_policy(config.max_artifact_bytes)
        {
            return Err("Circuit resource policy outside bounds".into());
        }
        storage::directory(&config.root)?;
        storage::safe(&config.worker_executable)?;
        if !config.worker_executable.is_absolute() || !config.worker_executable.is_file() {
            return Err("Explicit circuit worker executable is missing".into());
        }
        let lock_path = config.root.join("owner.lock");
        if lock_path.exists() {
            storage::safe(&lock_path)?;
        }
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)
            .map_err(|e| e.to_string())?;
        lease
            .try_lock()
            .map_err(|_| "Circuit namespace already has a live owner")?;
        let namespace_path = config.root.join("namespace.json");
        let namespace = if namespace_path.exists() {
            let value: Value = storage::json(&namespace_path, 4096)?;
            let id = value["id"]
                .as_str()
                .ok_or("Circuit namespace identity missing")?;
            if value["schema"] != protocol.namespace() || !valid_id(id) {
                return Err("Circuit namespace identity differs".into());
            }
            id.to_string()
        } else {
            let id = storage::id()?;
            storage::save(
                &namespace_path,
                &json!({"schema":protocol.namespace(),"id":id}),
                false,
            )?;
            id
        };
        storage::directory(&config.root.join("jobs"))?;
        let mut service = Self {
            config,
            protocol,
            namespace,
            _lease: lease,
            jobs: BTreeMap::new(),
            active: None,
            capabilities: None,
            device_probe: devices::Probe::new(),
            readiness_error: None,
            blocked: None,
            closed: false,
        };
        for child in fs::read_dir(service.config.root.join("jobs")).map_err(|e| e.to_string())? {
            let path = child.map_err(|e| e.to_string())?.path();
            storage::safe(&path)?;
            let id = path
                .file_name()
                .and_then(|v| v.to_str())
                .ok_or("Circuit job name invalid")?;
            if !valid_id(id) || !path.is_dir() || service.jobs.len() >= 128 {
                return Err("Circuit saved job namespace exceeds policy".into());
            }
            let mut row: Record = storage::json(&path.join("record.json"), RECORD_MAX)?;
            if let Err(error) = service.verify(&row) {
                row.status = "unknown".into();
                row.error = Some(error.clone());
                service.blocked = Some(error);
            }
            if !terminal(&row.status) {
                row.status = "unknown".into();
                row.cleanup_verified = false;
                row.error.get_or_insert(
                    "Saved process completion is unknown; no PID attachment or automatic restart"
                        .into(),
                );
                service.blocked =
                    Some("Unfenced circuit record requires operator reconciliation".into());
            }
            service.jobs.insert(id.to_string(), row);
        }
        if let Err(error) = service.probe() {
            service.readiness_error = Some(error);
        }
        Ok(service)
    }
    fn spec(
        &self,
        id: &str,
        args: Vec<String>,
        run: PathBuf,
        output: PathBuf,
        schema: &str,
    ) -> WorkerSpec {
        WorkerSpec {
            schema: "metaclaw.worker.request/1".into(),
            owner: OwnerIdentity {
                case_id: self.protocol.owner().0.into(),
                run_id: id.into(),
                source_id: self.protocol.owner().1.into(),
                output_scope_id: self.namespace.clone(),
            },
            execution_kind: if args.first().is_some_and(|v| v == "--capabilities") {
                ExecutionKind::SoftwareDiagnostic
            } else {
                ExecutionKind::FreshSolve
            },
            executable: self.config.worker_executable.clone(),
            args,
            working_directory: self.config.root.clone(),
            run_directory: run,
            environment: BTreeMap::new(),
            output: JsonOutputPolicy {
                relative_path: output,
                pointer: "/schema".into(),
                expected: json!(schema),
            },
            leaf_worker: true,
            cooperative_cancellation: false,
        }
    }
    fn probe(&mut self) -> Result<()> {
        let id = storage::id()?;
        let directory = self.config.root.join(format!("probe-{id}"));
        let output = directory.join("capabilities.json");
        let spec = self.spec(
            &id,
            vec![
                "--capabilities".into(),
                output.to_string_lossy().into_owned(),
            ],
            directory,
            PathBuf::from("capabilities.json"),
            self.protocol.capabilities(),
        );
        let mut worker = OwnedWorker::spawn(spec).map_err(|e| e.to_string())?;
        let start = Instant::now();
        let receipt = loop {
            if let Some(receipt) = worker.try_wait().map_err(|e| e.to_string())? {
                break receipt;
            }
            if start.elapsed() > Duration::from_secs(5) {
                let receipt = worker
                    .terminate_leaf_and_wait()
                    .map_err(|e| e.to_string())?;
                return Err(format!(
                    "Circuit capability handshake exceeded wall cap; reaped={}",
                    receipt.cleanup.worker_reaped
                ));
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        if receipt.exit_code != Some(0)
            || !receipt.output_policy_verified
            || !receipt.cleanup.worker_reaped
        {
            return Err(format!(
                "Circuit worker capability handshake failed: {:?}",
                receipt.error
            ));
        }
        let value: Value = storage::json(&output, 65536)?;
        if value["request_schema"] != self.protocol.request()
            || value["protocol_version"] != self.protocol.version()
            || value["physical_qualified"] != false
            || value["leaf_worker"] != true
            || value["external_engines"] != false
            || !self.protocol.accepts_gpu(&value["gpu"])
            || !value["analysis_kinds"].is_array()
        {
            return Err("Circuit worker protocol/version differs".into());
        }
        self.capabilities = Some(value);
        Ok(())
    }
    pub fn busy(&self) -> bool {
        self.active.is_some() || self.blocked.is_some()
    }
    pub fn capabilities(&self) -> Value {
        let input_limits = self.input_limits();
        let maximum_wall = if self.protocol == Protocol::LayoutEm {
            input_limits.values().copied().max().unwrap_or(0)
        } else {
            self.config.max_wall_seconds
        };
        let observed_devices = self.observed_devices();
        let artifact_limits = self.artifact_limits();
        let capture_limits = artifacts::capture_allowances(&artifact_limits);
        let input_limits_detail = input_limits
            .iter()
            .map(|(schema, wall)| {
                let mut row = json!({"maximum_wall_seconds":wall});
                if let Some(bytes) = artifact_limits.get(schema) {
                    row["maximum_artifact_bytes"] = json!(bytes);
                }
                if let Some(bytes) = capture_limits.get(schema) {
                    row["maximum_field_capture_bytes"] = json!(bytes);
                }
                (schema.clone(), row)
            })
            .collect::<BTreeMap<_, _>>();
        let mut value = json!({"available":true,"ready":!self.closed&&self.blocked.is_none()&&self.capabilities.is_some(),"capability":self.protocol.capability(),"worker":self.capabilities,"reason":self.blocked.as_ref().or(self.readiness_error.as_ref()),"maximum_wall_seconds":maximum_wall,"maximum_wall_seconds_by_input_schema":input_limits,"wall_limit_source":"host_configuration","input_limits":input_limits_detail,"maximum_request_bytes":INPUT_MAX,"maximum_submission_bytes":MAX_SUBMISSION_BYTES,"maximum_result_bytes":RESULT_MAX,"maximum_artifact_bytes":self.config.max_artifact_bytes,"gpu":!observed_devices.is_empty(),"observed_devices":observed_devices,"physical_qualified":false,"installed_runtime_admitted":false,"native_dispatches":0,"gpu_dispatches":0});
        if self.protocol == Protocol::LayoutEm {
            let extra = json!({"maximum_artifact_bytes_by_input_schema":artifact_limits,
                "maximum_field_capture_bytes_by_input_schema":capture_limits,
                "artifact_reserve_bytes":artifacts::CAPTURE_RESERVE,
                "result_dataset_schemas":self.protocol.dataset_schemas(),
                "maximum_estimate_bytes":ESTIMATE_MAX,
                "artifact_routes":{"list":"jobs/{id}/artifacts","download":"jobs/{id}/artifacts/{name}",
                    "name_pattern":artifacts::NAME_PATTERN,"range_unit":"bytes",
                    "maximum_response_bytes":MAX_ARTIFACT_RESPONSE_BYTES},
                "progress":{"worker_reports_progress":false,"source":"host_clock",
                    "estimate":"optional client-supplied object echoed in job status"}});
            if let (Some(target), Some(extra)) = (value.as_object_mut(), extra.as_object()) {
                target.extend(extra.clone());
            }
        }
        value
    }
    /// The capability report plus, for a ready GPU layout worker, the live
    /// device inventory a planner needs (`devices`, `device_probe`). Only the
    /// HTTP route asks for it: every other reader keeps the process-free report.
    fn capabilities_with_live_devices(&mut self) -> Value {
        let mut value = self.capabilities();
        if self.protocol == Protocol::LayoutEm
            && value["ready"] == true
            && value["worker"]["gpu"] == true
            && let (Some(target), Value::Object(live)) =
                (value.as_object_mut(), self.device_probe.report())
        {
            target.extend(live);
        }
        value
    }
    fn advertised(&self, schema: &str) -> bool {
        self.capabilities.as_ref().is_some_and(|capabilities| {
            capabilities["input_schemas"]
                .as_array()
                .is_some_and(|schemas| schemas.iter().any(|value| value.as_str() == Some(schema)))
        })
    }
    fn artifact_limits(&self) -> BTreeMap<String, u64> {
        self.protocol
            .schema_artifact_policy()
            .iter()
            .filter(|(schema, _)| self.advertised(schema))
            .map(|(schema, maximum)| {
                (
                    (*schema).into(),
                    (*maximum).min(self.config.max_artifact_bytes),
                )
            })
            .collect()
    }
    fn artifact_limit(&self, request: &Value) -> u64 {
        if self.protocol == Protocol::Circuit {
            return self.config.max_artifact_bytes;
        }
        request["input"]["schema"]
            .as_str()
            .and_then(|schema| self.artifact_limits().get(schema).copied())
            .unwrap_or(self.config.max_artifact_bytes)
    }
    fn input_limits(&self) -> BTreeMap<String, u64> {
        if self.protocol != Protocol::LayoutEm {
            return BTreeMap::new();
        }
        self.protocol
            .schema_wall_policy()
            .iter()
            .filter(|(schema, _)| self.advertised(schema))
            .map(|(schema, maximum)| {
                (
                    (*schema).into(),
                    (*maximum).min(self.config.max_wall_seconds),
                )
            })
            .collect()
    }
    fn request_wall_limit(&self, request: &Value) -> Result<Duration> {
        if self.protocol == Protocol::Circuit {
            return Ok(Duration::from_secs(self.config.max_wall_seconds));
        }
        let schema = request["input"]["schema"]
            .as_str()
            .ok_or("Layout input schema required")?;
        let maximum = self
            .input_limits()
            .get(schema)
            .copied()
            .ok_or("Layout input schema has no admitted host wall limit")?;
        let seconds = request["input"]["settings"]["max_wall_s"]
            .as_f64()
            .filter(|seconds| seconds.is_finite() && *seconds >= 1. && *seconds <= maximum as f64)
            .ok_or("Layout max_wall_s exceeds the admitted input-schema wall limit")?;
        Duration::try_from_secs_f64(seconds).map_err(|_| "Layout wall limit is invalid".into())
    }
    fn observed_devices(&self) -> Vec<Value> {
        if self.protocol != Protocol::LayoutEm || self.closed || self.blocked.is_some() {
            return Vec::new();
        }
        let mut devices = BTreeMap::new();
        for row in self.jobs.values() {
            if row.status != self.protocol.success() || self.verify_saved(row).is_err() {
                continue;
            }
            let resources = &row.result.as_ref().unwrap()["dataset"]["resources"];
            let Some(ordinal) = resources["device_ordinal"].as_u64() else {
                continue;
            };
            let Some(name) = resources["device_name"]
                .as_str()
                .filter(|s| !s.is_empty() && s.len() <= 256 && !s.chars().any(char::is_control))
            else {
                continue;
            };
            let Some(memory) = resources["device_memory_total_bytes"]
                .as_u64()
                .filter(|n| *n > 0)
            else {
                continue;
            };
            if resources["device_runs"].as_array().is_none_or(|runs| {
                runs.is_empty()
                    || runs.iter().any(|run| {
                        run["device_ordinal"].as_u64() != Some(ordinal)
                            || run["device_name"].as_str() != Some(name)
                    })
            }) {
                continue;
            }
            let device = format!("cuda:{ordinal}");
            devices.insert(device.clone(), json!({"device":device,"name":name,"memory_bytes":memory,"source":"completed_job_resources","job_id":row.id}));
        }
        devices.into_values().collect()
    }
    fn directory(&self, id: &str) -> PathBuf {
        self.config.root.join("jobs").join(id)
    }
    fn verify(&self, row: &Record) -> Result<()> {
        if row.schema != self.protocol.job()
            || row.namespace != self.namespace
            || !valid_id(&row.id)
        {
            return Err("Circuit record identity differs".into());
        }
        if ![
            "running",
            "unknown",
            "failed",
            "cancelled",
            "timed_out",
            self.protocol.success(),
        ]
        .contains(&row.status.as_str())
        {
            return Err("Saved worker job status does not belong to its protocol".into());
        }
        let path = self.directory(&row.id);
        if terminal(&row.status) && !row.cleanup_verified {
            return Err("Circuit terminal cleanup is unverified".into());
        }
        if row.process.is_none()
            && (row.status != "failed" && terminal(&row.status)
                || path.join("process/process-started.json").exists())
        {
            return Err("Circuit terminal process identity absent".into());
        }
        let input = storage::bytes(&path.join("input.json"), INPUT_MAX)?;
        if input != serde_json::to_vec(&row.request).map_err(|e| e.to_string())? {
            return Err("Saved circuit input changed".into());
        }
        if terminal(&row.status) && row.process.is_some() {
            let receipt = row
                .receipt
                .as_ref()
                .ok_or("Circuit terminal receipt absent")?;
            let disk: Value = storage::json(&path.join("process/receipt.json"), 65536)?;
            if disk != serde_json::to_value(receipt).map_err(|e| e.to_string())?
                || receipt.owner.run_id != row.id
                || receipt.owner.output_scope_id != self.namespace
                || receipt.owner.source_id != self.protocol.owner().1
                || receipt.owner.case_id != self.protocol.owner().0
                || serde_json::to_value(&receipt.process).map_err(|e| e.to_string())?
                    != serde_json::to_value(&row.process).map_err(|e| e.to_string())?
                || !receipt.cleanup.worker_reaped
            {
                return Err("Saved circuit process receipt changed or unverified".into());
            }
            if row.status == self.protocol.success() {
                let bytes = storage::bytes(&path.join("process/output/input.json"), INPUT_MAX)?;
                if bytes != input {
                    return Err("Worker circuit input binding differs".into());
                }
                let result: Value =
                    storage::json(&path.join("process/output/result.json"), RESULT_MAX)?;
                if Some(&result) != row.result.as_ref()
                    || result["schema"] != self.protocol.result()
                    || result["status"] != self.protocol.success()
                    || result["physical_qualified"] != false
                    || result["installed_runtime_admitted"] != false
                    || receipt.exit_code != Some(0)
                    || !receipt.output_policy_verified
                    || (self.protocol == Protocol::LayoutEm
                        && result["dataset"]["source_input"] != row.request["input"])
                {
                    return Err("Saved circuit result changed or not converged".into());
                }
                if self.protocol == Protocol::LayoutEm {
                    artifacts::verify_saved(&path, row)?;
                }
            }
            if let Some(failure) = &row.failure {
                let disk: Value =
                    storage::json(&path.join("process/output/failure.json"), RESULT_MAX)?;
                if disk != *failure {
                    return Err("Saved circuit failure changed".into());
                }
            }
        }
        Ok(())
    }
    fn persist(&self, row: &Record) -> Result<()> {
        storage::save(&self.directory(&row.id).join("record.json"), row, true)
    }
    fn verify_saved(&self, row: &Record) -> Result<()> {
        self.verify(row)?;
        if terminal(&row.status) {
            let disk: Value =
                storage::json(&self.directory(&row.id).join("record.json"), RECORD_MAX)?;
            if disk != serde_json::to_value(row).map_err(|e| e.to_string())? {
                return Err("Saved circuit record changed".into());
            }
        }
        Ok(())
    }
    fn checked_row(&mut self, id: &str) -> Result<Record> {
        let mut row = self.jobs.get(id).ok_or("Circuit job absent")?.clone();
        if row.status == "unknown" {
            return Err("Circuit saved completion is unknown".into());
        }
        if let Err(error) = self.verify_saved(&row) {
            self.blocked = Some(error.clone());
            row.status = "unknown".into();
            row.error = Some(error.clone());
            self.jobs.insert(id.into(), row);
            return Err(error);
        }
        Ok(row)
    }
    fn submit(&mut self, value: Value) -> Result<Value> {
        if self.closed || self.blocked.is_some() || self.capabilities.is_none() {
            return Err("Circuit worker unavailable, busy or unfenced".into());
        }
        let request: Submission =
            serde_json::from_value(value).map_err(|e| format!("Circuit submission: {e}"))?;
        if request.client_request_id.is_empty()
            || request.client_request_id.len() > 64
            || !request
                .client_request_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err("Bounded circuit client_request_id required".into());
        }
        if let Some(row) = self
            .jobs
            .values()
            .find(|r| r.client_request_id == request.client_request_id)
        {
            if row.request != request.request {
                return Err("Circuit request identity reused for different input".into());
            }
            self.verify_saved(row)?;
            return Ok(public(row));
        }
        if self.active.is_some() {
            return Err("Circuit worker already active".into());
        }
        if self.jobs.len() >= 128 {
            return Err(
                "Circuit namespace job count reached128; archive with operator policy".into(),
            );
        }
        if !request.request.is_object() || request.request["schema"] != self.protocol.request() {
            return Err("Typed circuit request schema required".into());
        }
        if let Some(estimate) = &request.estimate {
            if self.protocol != Protocol::LayoutEm {
                return Err("Circuit submission accepts no estimate".into());
            }
            if !estimate.is_object()
                || serde_json::to_vec(estimate)
                    .map_err(|e| e.to_string())?
                    .len()
                    > ESTIMATE_MAX
            {
                return Err("Layout estimate must be a JSON object of at most 4096 bytes".into());
            }
        }
        let wall_limit = self.request_wall_limit(&request.request)?;
        let artifact_limit = self.artifact_limit(&request.request);
        if self.protocol == Protocol::LayoutEm {
            artifacts::admit_capture(&request.request, artifact_limit)?;
            deembed::admit(&request.request, self.capabilities.as_ref())?;
        }
        let bytes = serde_json::to_vec(&request.request).map_err(|e| e.to_string())?;
        if bytes.len() as u64 > INPUT_MAX {
            return Err("Circuit input exceeds4MiB".into());
        }
        let id = storage::id()?;
        let directory = self.directory(&id);
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        storage::write(&directory.join("input.json"), &bytes, false)?;
        let now = storage::now()?;
        let mut row = Record {
            schema: self.protocol.job().into(),
            namespace: self.namespace.clone(),
            id: id.clone(),
            client_request_id: request.client_request_id,
            created_at: now.clone(),
            updated_at: now,
            status: "running".into(),
            request: request.request,
            process: None,
            receipt: None,
            result: None,
            failure: None,
            error: None,
            cancel_requested: false,
            cleanup_verified: false,
            artifact_limit_bytes: (self.protocol == Protocol::LayoutEm).then_some(artifact_limit),
            artifacts: None,
            estimate: request.estimate,
        };
        storage::save(&directory.join("record.json"), &row, false)?;
        let spec = self.spec(
            &id,
            vec![
                directory.join("input.json").to_string_lossy().into_owned(),
                directory
                    .join("process/output")
                    .to_string_lossy()
                    .into_owned(),
            ],
            directory.join("process"),
            PathBuf::from("output/result.json"),
            self.protocol.result(),
        );
        match OwnedWorker::spawn(spec) {
            Ok(worker) => {
                row.process = Some(worker.identity().clone());
                self.active = Some(Active {
                    id: id.clone(),
                    worker,
                    started: Instant::now(),
                    wall_limit,
                    artifact_limit,
                });
                if let Err(error) = self.persist(&row) {
                    self.blocked = Some(error.clone());
                    row.error = Some(error);
                }
            }
            Err(error) => {
                row.status = "failed".into();
                row.cleanup_verified = true;
                row.error = Some(error.to_string());
                self.persist(&row)?;
            }
        }
        let out = self.status(&row);
        self.jobs.insert(id, row);
        Ok(out)
    }
    /// Public job view. Layout jobs add host-observed elapsed time, the echoed
    /// client estimate, the completed dataset's device facts and artifacts.
    fn status(&self, row: &Record) -> Value {
        let mut value = public(row);
        if self.protocol != Protocol::LayoutEm {
            return value;
        }
        let running = self
            .active
            .as_ref()
            .filter(|active| active.id == row.id && row.status == "running");
        value["artifact_limit_bytes"] = json!(
            row.artifact_limit_bytes
                .unwrap_or_else(|| self.artifact_limit(&row.request))
        );
        value["estimate"] = row.estimate.as_ref().map_or(
            Value::Null,
            |estimate| json!({"source":"client_supplied","value":estimate}),
        );
        value["progress"] = artifacts::progress(row, running.map(|a| a.started.elapsed()));
        value["device"] = artifacts::device_facts(row, self.protocol.success());
        value["artifacts"] = json!(row.artifacts.as_deref().unwrap_or_default());
        value["deembed"] = deembed::status(&row.request, row.result.as_ref());
        value
    }
    fn finish(
        &mut self,
        id: &str,
        receipt: WorkerReceipt,
        reason: Option<&str>,
        artifact_limit: u64,
    ) -> Result<()> {
        let mut row = self
            .jobs
            .get(id)
            .ok_or("Circuit active record missing")?
            .clone();
        row.updated_at = storage::now()?;
        row.cleanup_verified = receipt.cleanup.worker_reaped;
        row.status = match reason {
            Some("cancelled") => "cancelled",
            Some("timed_out") => "timed_out",
            Some(_) => "failed",
            None if receipt.exit_code == Some(0) && receipt.output_policy_verified => {
                self.protocol.success()
            }
            None => "failed",
        }
        .into();
        row.error = reason
            .map(str::to_string)
            .or_else(|| receipt.error.as_ref().map(ToString::to_string));
        row.receipt = Some(receipt);
        let path = self.directory(id);
        let failure = path.join("process/output/failure.json");
        if failure.exists() {
            row.failure = Some(storage::json(&failure, RESULT_MAX)?);
        }
        if row.status == self.protocol.success() {
            row.result = Some(storage::json(
                &path.join("process/output/result.json"),
                RESULT_MAX,
            )?);
        }
        if row.status == self.protocol.success() && self.protocol == Protocol::LayoutEm {
            // Host storage policy only: dataset schema name, artifact names,
            // sizes and the capture reference. The worker owns physics.
            // The requested deembed block must come back; its numbers are the worker's.
            match deembed::readback(&row.request, row.result.as_ref())
                .and_then(|()| artifacts::collect(&path, artifact_limit, row.result.as_ref()))
            {
                Ok(list) => row.artifacts = Some(list),
                Err(error) => {
                    row.status = "failed".into();
                    row.error = Some(error);
                    row.result = None;
                }
            }
        }
        if let Err(error) = self.verify(&row) {
            row.status = "unknown".into();
            row.error = Some(error.clone());
            self.blocked = Some(error);
        }
        self.persist(&row)?;
        self.jobs.insert(id.into(), row);
        Ok(())
    }
    pub fn tick(&mut self) -> Result<()> {
        let Some(mut active) = self.active.take() else {
            return Ok(());
        };
        let bytes = storage::tree_bytes(&self.directory(&active.id));
        let reason = if active.started.elapsed() > active.wall_limit {
            Some("timed_out")
        } else if bytes.is_err() || bytes.is_ok_and(|n| n > active.artifact_limit) {
            Some("artifact budget or path policy exceeded")
        } else {
            None
        };
        let receipt = if reason.is_some() {
            active.worker.terminate_leaf_and_wait().map(Some)
        } else {
            active.worker.try_wait()
        };
        match receipt {
            Ok(Some(receipt)) => {
                if let Err(error) = self.finish(&active.id, receipt, reason, active.artifact_limit)
                {
                    self.blocked = Some(error.clone());
                    return Err(error);
                }
            }
            Ok(None) => self.active = Some(active),
            Err(error) => {
                self.blocked = Some(error.to_string());
                self.active = Some(active);
                return Err(error.to_string());
            }
        }
        Ok(())
    }
    fn cancel(&mut self, id: &str) -> Result<Value> {
        if self.active.as_ref().is_none_or(|a| a.id != id) {
            let row = self.jobs.get(id).ok_or("Circuit job absent")?;
            self.verify_saved(row)?;
            return Ok(self.status(row));
        }
        let row = self.jobs.get_mut(id).ok_or("Circuit job absent")?;
        row.cancel_requested = true;
        row.updated_at = storage::now()?;
        let snapshot = row.clone();
        self.persist(&snapshot)?;
        let mut active = self.active.take().ok_or("Circuit owner absent")?;
        match active.worker.terminate_leaf_and_wait() {
            Ok(receipt) => self.finish(id, receipt, Some("cancelled"), active.artifact_limit)?,
            Err(error) => {
                self.blocked = Some(error.to_string());
                self.active = Some(active);
                return Err(error.to_string());
            }
        }
        Ok(self.status(self.jobs.get(id).ok_or("Circuit job absent")?))
    }
    pub fn request(&mut self, tail: &str, post: bool, body: Option<Value>) -> Result<Value> {
        self.tick()?;
        let parts: Vec<_> = tail.split('/').collect();
        match parts.as_slice() {
            ["capabilities"] if !post => Ok(self.capabilities_with_live_devices()),
            ["jobs"] if post => self.submit(body.ok_or("Circuit submission body required")?),
            ["jobs"] if !post => Ok(
                json!({"jobs":self.jobs.values().map(|row|self.status(row)).collect::<Vec<_>>(),"blocked":self.blocked}),
            ),
            ["jobs", id, "cancel"] if post && valid_id(id) => {
                if body.as_ref().is_some_and(|v| v != &json!({})) {
                    return Err("Circuit cancellation accepts no control fields".into());
                }
                self.cancel(id)
            }
            ["jobs", id] if !post && valid_id(id) => {
                if let Some(row) = self.jobs.get(*id)
                    && row.status == "unknown"
                {
                    return Ok(self.status(row));
                }
                let row = self.checked_row(id)?;
                Ok(self.status(&row))
            }
            ["jobs", id, "artifacts"]
                if !post && valid_id(id) && self.protocol == Protocol::LayoutEm =>
            {
                let row = self.checked_row(id)?;
                if row.status != self.protocol.success() {
                    return Err("Layout artifacts exist only for a completed job".into());
                }
                Ok(
                    json!({"schema":"metaclaw.layout-em-artifacts/1","job_id":row.id,
                    "artifacts":row.artifacts.as_deref().unwrap_or_default(),
                    "artifact_limit_bytes":row.artifact_limit_bytes.unwrap_or_else(||self.artifact_limit(&row.request)),
                    "maximum_response_bytes":MAX_ARTIFACT_RESPONSE_BYTES,"range_unit":"bytes",
                    "physical_qualified":false}),
                )
            }
            ["jobs", id, artifact] if !post && valid_id(id) => {
                let row = self.checked_row(id)?;
                match *artifact {
                    "input" => Ok(row.request.clone()),
                    "result" if row.status == self.protocol.success() => row
                        .result
                        .clone()
                        .ok_or("Circuit result unavailable".into()),
                    "failure" => row
                        .failure
                        .clone()
                        .ok_or("Circuit worker failure unavailable".into()),
                    _ => Err("Circuit artifact route absent".into()),
                }
            }
            _ => Err("Circuit route absent or method unsupported".into()),
        }
    }
    pub fn close(&mut self) -> Result<Value> {
        if let Some(active) = self.active.as_ref() {
            let id = active.id.clone();
            self.cancel(&id)?;
        }
        self.closed = true;
        Ok(
            json!({"worker_reaped":self.active.is_none(),"cleanup_verified":self.active.is_none()&&self.blocked.is_none(),"unfenced":self.blocked,"physical_qualified":false}),
        )
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
