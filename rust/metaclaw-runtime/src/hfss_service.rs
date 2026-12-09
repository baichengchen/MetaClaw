//! Installed Rust HFSS coordination through an explicitly packaged executable.
//! The HFSS crate depends on this runtime, so the service uses its versioned
//! process protocol instead of creating a circular library dependency.
//! No Python fallback or implicit retry of uncertain operations. Fresh Analyze
//! needs both installed-policy and per-request authorization, disabled by default.
use crate::{
    JsonOutputPolicy, OwnedWorker, ProcessIdentity, WorkerReceipt, WorkerSpec, atomic_json_new,
};
use metaclaw_contracts::{ApiError, ExecutionKind, OwnerIdentity};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

mod relocation;

type Result<T> = std::result::Result<T, ApiError>;
const MAX_JSON: u64 = 16 * 1024 * 1024;
const MAX_JOBS: usize = 4096;
const OUTPUT_SCHEMA: &str = "metaclaw.hfss.coordinator-output/1";
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub worker: PathBuf,
    pub root: PathBuf,
    /// Explicit local input/archive authorization; never discovered by scanning drives.
    pub archive_roots: Vec<PathBuf>,
    pub source_binding: Value,
    /// Admits only owned no-Analyze construction/inspection/extraction.
    #[serde(default)]
    pub allow_native_prepare: bool,
    /// Separate explicit installed policy. Preparation permission never grants Analyze.
    #[serde(default)]
    pub allow_native_analyze: bool,
    /// Trusted installation binding. HTTP requests cannot name the host file.
    #[serde(default)]
    pub manual_resource_policy: Option<ManualResourcePolicy>,
    /// Trusted original Floquet source/matrix readback; absence never invents
    /// a default source. This is installation input, not browser authority.
    #[serde(default)]
    pub unit_cell_sources: Option<CanonicalSources>,
    /// Optional installation-selected read-only archive. An HTTP caller cannot
    /// provide an arbitrary path, and absent configuration is not an empty run list.
    #[serde(default)]
    pub unit_cell_retained_root: Option<PathBuf>,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManualResourcePolicy {
    pub journal_root: PathBuf,
    pub user_config: PathBuf,
    /// Original ACF with one unique ConfigName placeholder.
    pub acf_template: String,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalSources {
    pub expected_source: Value,
    pub matrix_port_names: Vec<String>,
}

/// Recovery admits only the exact archived scope; this does not authorize
/// execution or read the host's current resource configuration.
fn fresh_recovery_scope_matches(input: &Value) -> bool {
    match input["output_scope"].as_str() {
        Some("all_declared_procedural_outputs") => input["canonical_resources"].is_null(),
        Some("all_declared_canonical_network_outputs") => input["canonical_resources"].is_object(),
        _ => false,
    }
}

/// HTTP owns every execution path. The caller supplies the original physical
/// scene and requested outputs, never a filesystem run root or executable.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FreshInput {
    simir: Value,
    project_name: String,
    design_name: String,
    solve_id: String,
    output_scope: String,
    grid_budget: Value,
    analysis_timeout_s: u64,
    cancellation_fence_s: u64,
    #[serde(default)]
    canonical_sources: Option<CanonicalSources>,
}
impl FreshInput {
    fn lower(self, root: &Path, policy: Option<&ManualResourcePolicy>) -> Result<Value> {
        if !matches!(
            self.output_scope.as_str(),
            "all_declared_procedural_outputs" | "all_declared_canonical_network_outputs"
        ) || !(1..=14400).contains(&self.analysis_timeout_s)
            || !(1..=120).contains(&self.cancellation_fence_s)
        {
            return Err(invalid(
                "Fresh request needs all declared procedural outputs and bounded analysis/fence deadlines",
            ));
        }
        let mut result = json!({"schema":"metaclaw.hfss.native-procedural-fresh/1",
            "scene":{"schema":"metaclaw.hfss.native-simir-scene/1","run_root":root,"project_name":self.project_name,"design_name":self.design_name,"simir":self.simir},
            "solve_id":self.solve_id,"output_scope":self.output_scope,"grid_budget":self.grid_budget,
            "analysis_timeout_s":self.analysis_timeout_s,"cancellation_fence_s":self.cancellation_fence_s});
        if self.output_scope == "all_declared_canonical_network_outputs" {
            let p = policy.ok_or_else(|| {
                invalid("Installed original manual-resource policy is unavailable")
            })?;
            let sources = self.canonical_sources.ok_or_else(|| {
                invalid("Exact original canonical source readback/matrix order required")
            })?;
            let placeholder = "__METACLAW_CONFIG__";
            if !p.journal_root.is_absolute()
                || !p.user_config.is_absolute()
                || p.acf_template.len() > 1024 * 1024
                || p.acf_template.matches(placeholder).count() != 1
            {
                return Err(invalid("Trusted canonical host policy binding is invalid"));
            }
            let job = root
                .parent()
                .and_then(Path::file_name)
                .and_then(|v| v.to_str())
                .ok_or_else(|| invalid("Owned canonical job identity missing"))?;
            if job.len() != 32 || !job.bytes().all(|v| v.is_ascii_hexdigit()) {
                return Err(invalid("Owned canonical job key must be 32 hex digits"));
            }
            let selected = format!("p0sweep_{job}");
            result["canonical_resources"] = json!({"journal_root":p.journal_root,"user_config":p.user_config,"selected_config":selected,"acf":p.acf_template.replace(placeholder,&selected),"expected_source":sources.expected_source,"matrix_port_names":sources.matrix_port_names});
        } else if self.canonical_sources.is_some() {
            return Err(invalid(
                "Canonical source options cannot apply to procedural family",
            ));
        }
        Ok(result)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    client_request_id: String,
    session_id: String,
    #[serde(default)]
    resume: bool,
    operation: Operation,
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Operation {
    ReadUnitCellRetained {
        operation_key: String,
        #[serde(default)]
        run_id: Option<String>,
        #[serde(default)]
        r2_floor_db: Option<f64>,
    },
    ReadDesignS11 {
        operation_key: String,
    },
    RunUnitCell {
        operation_key: String,
        native_request: Value,
    },
    BuildUnitCell {
        operation_key: String,
        request: Value,
    },
    PlanGenericGeometry {
        operation_key: String,
        request: Value,
    },
    ClassifyReuse {
        operation_key: String,
        request: Value,
    },
    PlanUnitSources {
        operation_key: String,
        request: Value,
    },
    PlanFresh {
        operation_key: String,
        input: FreshInput,
    },
    SolveFresh {
        operation_key: String,
        input: FreshInput,
        authorize_analyze: bool,
    },
    RecoverFresh {
        operation_key: String,
        command_file: PathBuf,
    },
    Capabilities {
        operation_key: String,
    },
    PlanSimir {
        operation_key: String,
        simir: Value,
        project_name: String,
        design_name: String,
    },
    PrepareSimir {
        operation_key: String,
        simir: Value,
        project_name: String,
        design_name: String,
    },
    PlanSimirNetwork {
        operation_key: String,
        simir: Value,
        source_project: PathBuf,
        design_name: String,
        original_solve_id: String,
        output_index: usize,
        output_scope: String,
    },
    ExtractSimirNetwork {
        operation_key: String,
        simir: Value,
        source_project: PathBuf,
        design_name: String,
        original_solve_id: String,
        output_index: usize,
        output_scope: String,
    },
    PlanSimirGrid {
        operation_key: String,
        simir: Value,
        source_project: PathBuf,
        design_name: String,
        original_solve_id: String,
        output_index: usize,
        output_scope: String,
        expression_namespace: String,
        budget: Value,
    },
    ExtractSimirGrid {
        operation_key: String,
        simir: Value,
        source_project: PathBuf,
        design_name: String,
        original_solve_id: String,
        output_index: usize,
        output_scope: String,
        expression_namespace: String,
        budget: Value,
    },
    PlanSimirFarField {
        operation_key: String,
        simir: Value,
        source_project: PathBuf,
        design_name: String,
        original_solve_id: String,
        output_index: usize,
        output_scope: String,
    },
    ExtractSimirFarField {
        operation_key: String,
        simir: Value,
        source_project: PathBuf,
        design_name: String,
        original_solve_id: String,
        output_index: usize,
        output_scope: String,
    },
    Inspect {
        operation_key: String,
        input: Value,
    },
    Extract {
        operation_key: String,
        input: Value,
    },
    RecoverExtract {
        operation_key: String,
        command_file: PathBuf,
    },
    Reconcile {
        operation_key: String,
    },
    Replay {
        operation_key: String,
    },
    ReadNetwork {
        operation_key: String,
        request: Value,
    },
    ReadResourceProfile {
        operation_key: String,
        request: Value,
    },
    ReadIndependentPower {
        operation_key: String,
        extraction_root: PathBuf,
        original_run_id: String,
        output_scope: String,
    },
    SelectProduction {
        operation_key: String,
        run_root: PathBuf,
        run_id: String,
    },
    Close,
}
struct Active {
    id: String,
    identity: ProcessIdentity,
    cancel: PathBuf,
    join: thread::JoinHandle<Result<WorkerReceipt>>,
}
pub struct Service {
    config: Config,
    binding: Value,
    lease: Value,
    active: Option<Active>,
    closed: bool,
    close_receipt: Option<Value>,
}
fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}
fn now() -> Result<u128> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| invalid(e.to_string()))?
        .as_millis())
}
fn valid_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
fn require_id(id: &str) -> Result<()> {
    if valid_id(id) {
        Ok(())
    } else {
        Err(invalid(
            "HFSS job/session IDs must be 32 lower-case hexadecimal characters",
        ))
    }
}
fn unit_cell_simir(request: &Value) -> Result<Value> {
    let simir = &request["overrides"]["simir"];
    if request
        != &json!({"engine":"hfss_simir","skill_key":"direct_request","overrides":{"simir":simir,"allow_launch":true}})
        || simir["metadata"]["canonical_design"]["kind"] != "hollow_cube_unit_cell"
    {
        return Err(invalid(
            "Exact prepared canonical unit-cell native request required",
        ));
    }
    Ok(simir.clone())
}
fn reject_links(path: &Path) -> Result<()> {
    if !path.is_absolute() {
        return Err(invalid("Absolute owned path required"));
    }
    for ancestor in path.ancestors() {
        let meta = match fs::symlink_metadata(ancestor) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        #[cfg(windows)]
        let linked = {
            use std::os::windows::fs::MetadataExt;
            meta.file_attributes() & 0x400 != 0
        };
        #[cfg(not(windows))]
        let linked = meta.file_type().is_symlink();
        if linked {
            return Err(invalid("HFSS service refuses symlink/junction paths"));
        }
    }
    Ok(())
}
fn read(path: &Path) -> Result<Value> {
    reject_links(path)?;
    let mut data = Vec::new();
    fs::File::open(path)?
        .take(MAX_JSON + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > MAX_JSON {
        return Err(invalid("HFSS service JSON exceeds 16 MiB"));
    }
    Ok(serde_json::from_slice(&data)?)
}
fn executable(path: &Path) -> Result<Value> {
    reject_links(path)?;
    let m = fs::metadata(path)?;
    if !m.is_file() || m.len() == 0 {
        return Err(invalid("Standalone HFSS worker executable absent"));
    }
    Ok(
        json!({"path":path.canonicalize()?,"bytes":m.len(),"modified_ns":m.modified()?.duration_since(UNIX_EPOCH).map_err(|e| invalid(e.to_string()))?.as_nanos()}),
    )
}

/// Count only a newly completed and output-admitted solve. A replay retains the
/// original reply, so its nested historical fresh flag alone cannot increment.
fn verified_fresh_count(output: &Value) -> Result<u64> {
    let operation = &output["request"]["operation"];
    let receipt = &output["receipt"];
    let outcome = &receipt["outcome"];
    let reply = &outcome["receipt"]["reply"];
    let managed =
        operation["kind"] == "run_managed" && operation["request"]["stage"] == "solve_fresh";
    let requested = managed
        || (operation["kind"] == "execute" && operation["operation"]["kind"] == "solve_fresh");
    let analyzed = receipt["native_analysis_requested"] == true;
    if analyzed && !requested {
        return Err(invalid(
            "Unexpected Analyze claim for a non-solve HTTP operation",
        ));
    }
    if !requested || outcome["replayed"] == true || outcome["reconciled"] == true {
        if analyzed {
            return Err(invalid("Replay/recovery cannot claim new Analyze work"));
        }
        if managed && receipt["design_result"]["fresh_solve_count"] != 0 {
            return Err(invalid("Managed replay cannot claim a new solve"));
        }
        return Ok(0);
    }
    let input = if managed {
        &operation["request"]
    } else {
        &operation["operation"]
    };
    let solve_id = if managed {
        &input["solve_id"]
    } else {
        &input["request"]["solve_id"]
    };
    let admission = &reply["payload"]["output_admission"];
    if solve_id.as_str().is_none_or(str::is_empty)
        || !analyzed
        || input["authorize_analyze"] != true
        || reply["operation"] != "solve_fresh"
        || reply["native_status"] != "completed"
        || reply["solve_id"] != *solve_id
        || reply["run_id"] != *solve_id
        || reply["production_export_role"] != "production_native_procedural_outputs"
        || reply["payload"]["fresh_solve_performed_in_this_request"] != true
        || admission["schema"] != "metaclaw.hfss.fresh-output-admission/1"
        || admission["solve_id"] != *solve_id
        || admission["all_declared_outputs_verified"] != true
        || admission["output_count"].as_u64().is_none_or(|n| n == 0)
        || admission["scientific_qualification"] != false
    {
        return Err(invalid(
            "Fresh reply lacks matching solve/output admission; no verified solve count",
        ));
    }
    if managed {
        let result = &receipt["design_result"];
        if result["schema"] != "metaclaw.hfss-simir-result/1"
            || result["success"] != true
            || result["execution_id"] != *solve_id
            || result["fresh_solve_count"] != 1
            || result["execution_kind"] != "fresh_solve"
            || result["native_cleanup_verified"] != true
            || result["python_calls"] != 0
            || result["fallback_performed"] != false
        {
            return Err(invalid(
                "Managed projection differs from its fresh native output owner",
            ));
        }
    }
    Ok(1)
}
fn fresh_requested(operation: &Value) -> bool {
    (operation["kind"] == "execute" && operation["operation"]["kind"] == "solve_fresh")
        || (operation["kind"] == "run_managed" && operation["request"]["stage"] == "solve_fresh")
}
impl Service {
    pub fn new(mut config: Config) -> Result<Self> {
        if config.allow_native_analyze && !config.allow_native_prepare {
            return Err(invalid(
                "Analyze policy cannot be enabled without owned native preparation",
            ));
        }
        reject_links(&config.root)?;
        let binding = executable(&config.worker)?;
        if !config.source_binding.is_object()
            || config
                .source_binding
                .as_object()
                .is_none_or(|v| v.is_empty())
            || config.archive_roots.len() > 32
        {
            return Err(invalid(
                "Explicit source binding and bounded archive roster required",
            ));
        }
        for path in &mut config.archive_roots {
            reject_links(path)?;
            *path = path.canonicalize()?;
            if !path.is_dir() {
                return Err(invalid("Archive input root must be a directory"));
            }
        }
        if let Some(path) = &mut config.unit_cell_retained_root {
            reject_links(path)?;
            *path = path.canonicalize()?;
            if !path.is_dir() {
                return Err(invalid(
                    "Unit-cell retained root must be an existing directory",
                ));
            }
        }
        fs::create_dir_all(&config.root)?;
        config.root = config.root.canonicalize()?;
        config.worker = config.worker.canonicalize()?;
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(|e| invalid(e.to_string()))?;
        let nonce = random
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let lease = json!({"schema":"metaclaw.hfss-service-lease/1","nonce":nonce,"pid":std::process::id(),"created_unix_ms":now()?});
        let lease_path = config.root.join("SERVICE_LEASE.json");
        relocation::claim_lease(&config.root, &lease)?;
        let init = (|| -> Result<()> {
            let manifest = json!({"schema":"metaclaw.hfss-service/1","root":config.root,"worker":binding,"source_binding":config.source_binding});
            let path = config.root.join("SERVICE.json");
            if path.exists() {
                let previous = read(&path)?;
                if previous != manifest {
                    relocation::empty_installed_copy(&config.root, &previous, &manifest, &lease)?;
                }
            } else {
                atomic_json_new(&path, &manifest)?;
            }
            fs::create_dir_all(config.root.join("jobs"))?;
            fs::create_dir_all(config.root.join("sessions"))?;
            Ok(())
        })();
        if let Err(error) = init {
            if read(&lease_path)? == lease {
                fs::remove_file(&lease_path)?;
            }
            return Err(error);
        }
        Ok(Self {
            config,
            binding,
            lease,
            active: None,
            closed: false,
            close_receipt: None,
        })
    }
    pub fn unit_cell_capabilities(&self) -> Value {
        let mut reasons = Vec::new();
        if !self.config.allow_native_prepare {
            reasons.push("Native preparation is disabled in this installed profile");
        }
        if !self.config.allow_native_analyze {
            reasons.push("HFSS Analyze is disabled in this installed profile");
        }
        if self.config.manual_resource_policy.is_none() {
            reasons.push("Original manual-resource configuration is not bound");
        }
        if self.config.unit_cell_sources.is_none() {
            reasons.push("Original Floquet source/matrix readback is not bound");
        }
        json!({"schema":"metaclaw.unit-cell-runtime-capabilities/1","builder":true,"native_ready":reasons.is_empty(),"reasons":reasons,"supports_client_request_id":true,"backend":"hfss","retained_archive_configured":self.config.unit_cell_retained_root.is_some(),"scientific_qualification":false,"periodic_native_qualification":false})
    }
    pub fn unit_cell_retained_runs(&mut self) -> Result<Value> {
        self.read_unit_cell_retained(None, None)
    }
    pub fn unit_cell_retained_run(
        &mut self,
        run_id: &str,
        r2_floor_db: Option<f64>,
    ) -> Result<Value> {
        self.read_unit_cell_retained(Some(run_id), r2_floor_db)
    }
    fn read_unit_cell_retained(
        &mut self,
        run_id: Option<&str>,
        r2_floor_db: Option<f64>,
    ) -> Result<Value> {
        // The installer, not the request, selects the archive. Avoid recording
        // a misleading empty successful list when this capability is unavailable.
        if self.config.unit_cell_retained_root.is_none() {
            return Err(invalid(
                "No retained unit-cell archive is configured for this installation",
            ));
        }
        if r2_floor_db.is_some_and(|x| !x.is_finite() || x <= 0.0 || x > 200.0) {
            return Err(invalid(
                "r2_floor_db must be finite and between 0 and 200 dB",
            ));
        }
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).map_err(|e| invalid(e.to_string()))?;
        let id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        self.dispatch(json!({"client_request_id":id,"session_id":id,"operation":{"kind":"read_unit_cell_retained","operation_key":"retained_read","run_id":run_id,"r2_floor_db":r2_floor_db}}))?;
        let started = std::time::Instant::now();
        loop {
            let status = self.status(&id)?;
            if status["status"] != "running" {
                if status["status"] != "completed" {
                    return Err(invalid(format!(
                        "Retained unit-cell read {id} failed; its diagnostic receipt is retained"
                    )));
                }
                let saved = self.result(&id)?;
                let result = &saved["output"]["receipt"]["source_projection"]["receipt"]["result"];
                let schema = if run_id.is_some() {
                    "metamaxwell.unit-cell-retained-run-view/1"
                } else {
                    "metaclaw.unit-cell-retained-runs/1"
                };
                if result["schema"] != schema
                    || saved["output"]["receipt"]["native_analysis_requested"] != false
                    || saved["output"]["receipt"]["source_projection"]["receipt"]["fresh_solve_count"]
                        != 0
                {
                    return Err(invalid(
                        "Retained unit-cell reader returned an unexpected scope",
                    ));
                }
                return Ok(result.clone());
            }
            if started.elapsed() >= std::time::Duration::from_secs(30) {
                let _ = self.cancel(&id);
                return Err(invalid(format!(
                    "Retained unit-cell read {id} exceeded bounded wait; owner retained"
                )));
            }
            thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    /// Original synchronous builder through the packaged shared coordinator.
    /// A bounded wait retains its owner and requests cancellation on timeout.
    pub fn build_unit_cell(&mut self, body: Value) -> Result<Value> {
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).map_err(|e| invalid(e.to_string()))?;
        let id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let created_at = crate::lens_jobs::utc_iso(
            u64::try_from(now()?).map_err(|_| invalid("Clock overflow"))?,
        )?;
        self.dispatch(json!({"client_request_id":id,"session_id":id,"operation":{"kind":"build_unit_cell","operation_key":"build","request":{"request":body,"created_at":created_at}}}))?;
        let begin = std::time::Instant::now();
        loop {
            let status = self.status(&id)?;
            if status["status"] != "running" {
                if status["status"] != "completed" {
                    return Err(invalid(format!(
                        "Unit-cell builder failed: {}",
                        status["status"]
                    )));
                }
                let saved = self.result(&id)?;
                let mut result =
                    saved["output"]["receipt"]["source_projection"]["receipt"]["result"].clone();
                if !result.is_object() || result["success"] != true {
                    return Err(invalid("Unit-cell builder returned no admitted document"));
                }
                result["native_readiness"] = self.unit_cell_capabilities();
                result["build_job_id"] = json!(id);
                return Ok(result);
            }
            if begin.elapsed() >= std::time::Duration::from_secs(30) {
                let cancellation = self.cancel(&id);
                return Err(invalid(format!(
                    "Unit-cell builder {id} exceeded bounded wait; owner retained; cancellation={}",
                    cancellation.is_ok()
                )));
            }
            thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    /// Exact input is durable before policy admission; even refused/cancelled
    /// submissions retain their key. A lost HTTP reply cannot duplicate a solve.
    pub fn run_unit_cell(&mut self, body: Value) -> Result<Value> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Submission {
            client_request_id: String,
            native_request: Value,
        }
        let request: Submission = serde_json::from_value(body)?;
        require_id(&request.client_request_id)?;
        unit_cell_simir(&request.native_request)?;
        let id = request.client_request_id;
        let status=self.dispatch(json!({"client_request_id":id,"session_id":id,"operation":{"kind":"run_unit_cell","operation_key":format!("unit_cell_{id}"),"native_request":request.native_request}}))?;
        Ok(json!({"success":true,"client_request_id":id,"job_id":id,"job":status}))
    }
    pub fn unit_cell_request(&mut self, id: &str) -> Result<Value> {
        require_id(id)?;
        self.usable()?;
        self.poll()?;
        if !self.job(id)?.exists() {
            return Ok(json!({"client_request_id":id,"found":false}));
        }
        let input = self.input(id)?;
        if input["request"]["operation"]["kind"] != "run_unit_cell" {
            return Err(invalid("Request key belongs to another HFSS operation"));
        }
        let native = &input["request"]["operation"]["native_request"];
        unit_cell_simir(native)?;
        Ok(
            json!({"client_request_id":id,"found":true,"native_request":native,"job_id":id,"job":self.status(id)?}),
        )
    }
    pub fn unit_cell_job(&mut self, id: &str) -> Result<Value> {
        let owner = self.unit_cell_request(id)?;
        if owner["found"] != true {
            return Err(invalid("Unknown unit-cell request"));
        }
        let mut status = owner["job"].clone();
        status["native_status"] = status["status"].clone();
        if matches!(status["status"].as_str(), Some("refused" | "launch_failed")) {
            status["status"] = json!("failed");
        }
        Ok(status)
    }
    /// Revalidate raw exports before exposing a saved sampled curve. The new
    /// readback job is not a simulation and cannot increment the solve count.
    pub fn unit_cell_trace(&mut self, id: &str) -> Result<Value> {
        let owner = self.unit_cell_request(id)?;
        if owner["job"]["status"] != "completed" {
            return Err(invalid("No completed native unit-cell result is available"));
        }
        let original = self.input(id)?;
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).map_err(|e| invalid(e.to_string()))?;
        let read_id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        self.dispatch(json!({"client_request_id":read_id,"session_id":original["request"]["session_id"],"resume":true,"operation":{"kind":"read_design_s11","operation_key":original["request"]["operation"]["operation_key"]}}))?;
        let began = std::time::Instant::now();
        loop {
            let status = self.status(&read_id)?;
            if status["status"] != "running" {
                if status["status"] != "completed" {
                    return Err(invalid(
                        "Native sampled-output replay refused; original receipt remains retained",
                    ));
                }
                let saved = self.result(&read_id)?;
                let mut trace = saved["output"]["receipt"]["source_projection"].clone();
                if trace["schema"] != "metaclaw.native-design-s11/1"
                    || trace["fresh_solve_count"] != 0
                {
                    return Err(invalid(
                        "Sampled readback returned an unexpected owner/scope",
                    ));
                }
                trace["job_id"] = json!(id);
                trace["readback_job_id"] = json!(read_id);
                return Ok(trace);
            }
            if began.elapsed() >= std::time::Duration::from_secs(30) {
                let _ = self.cancel(&read_id);
                return Err(invalid(format!(
                    "Bounded trace readback {read_id} still owned; no automatic retry"
                )));
            }
            thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    pub fn capabilities(&self) -> Value {
        json!({"schema":"metaclaw.hfss-service-capabilities/1","backend":"rust_native_session","packaged_worker_present":true,
            "worker":self.binding,"source_binding":self.config.source_binding,"fresh_solve":self.config.allow_native_analyze,"analyze":self.config.allow_native_analyze,
            "fresh_solve_implemented":true,"fresh_native_verified":false,"fresh_per_request_authorization_required":true,"fresh_output_scope":"all_declared_procedural_outputs","fresh_output_scopes":["all_declared_procedural_outputs","all_declared_canonical_network_outputs"],"manual_resource_policy_configured":self.config.manual_resource_policy.is_some(),"canonical_fresh_native_verified":false,"fresh_finite_copper_power_outputs":false,
            "no_launch_operations":["capabilities","build_unit_cell","read_unit_cell_retained","read_design_s11","plan_generic_geometry","classify_reuse","plan_unit_sources","plan_fresh","recover_fresh","plan_simir","plan_simir_network","plan_simir_grid","plan_simir_far_field","recover_extract","read_network","read_resource_profile","read_independent_power","select_production","reconcile","replay","close"],
            "resource_profile_readback":"original manual Tasks:1 Cores:4 GPUs:0; current adaptive and requested discrete rows","host_global_resource_configuration_applied":false,
            "owned_native_operations":["prepare_simir","inspect","extract","extract_simir_network","extract_simir_grid","extract_simir_far_field"],"native_operations_enabled":self.config.allow_native_prepare,
            "separately_authorized_native_operations":["solve_fresh"],
            "extraction_schemas":["metaclaw.hfss.native-extraction/1","metaclaw.hfss.native-extraction/2","metaclaw.hfss.native-extraction/3","metaclaw.hfss.native-extraction/4","metaclaw.hfss.native-extraction/5","metaclaw.hfss.native-extraction/6"],"canonical_network_output_scope":"all_declared_canonical_network_outputs","canonical_network_native_verified":false,"finite_power_output_scope":"network_and_finite_material_power","finite_power_native_verified":false,"simir_network_output_scope":"network_only","simir_grid_output_scope":"complex_eh_grid_only","cartesian_native_verified":false,"simir_far_field_output_scope":"far_field_directivity_only","far_field_native_verified":false,
            "supports_client_request_id":true,"single_active_operation":true,"python_fallback":false,
            "readiness":"packaged executable bound; use a completed capabilities job for actual protocol/native capability evidence",
            "native_prerequisites_checked_at_dispatch":true,"scientific_qualification":false})
    }
    /// A live coordinator or an owned operation without verified process cleanup
    /// excludes other compute jobs. Completion labels alone never release ownership.
    /// Inventory/read errors are conservative: the caller must retain exclusion.
    pub fn busy(&self) -> bool {
        if self.active.is_some() {
            return true;
        }
        let verified = (|| -> Result<bool> {
            for id in self.ids()? {
                let job = self.job(&id)?;
                let input = read(&job.join("INPUT.json"))?;
                let terminal = read(&job.join("TERMINAL.json"))?;
                if input["schema"] != "metaclaw.hfss-service-input/1"
                    || input["job_id"] != id
                    || input["source_binding"] != self.config.source_binding
                    || input["worker"] != self.binding
                    || terminal["schema"] != "metaclaw.hfss-service-terminal/1"
                    || terminal["job_id"] != id
                    || terminal["worker_reaped"] != true
                    || terminal["native_cleanup_verified"] != true
                {
                    return Ok(false);
                }
            }
            Ok(true)
        })();
        !matches!(verified, Ok(true))
    }
    fn usable(&self) -> Result<()> {
        if self.closed {
            return Err(invalid("HFSS service is closed"));
        }
        if read(&self.config.root.join("SERVICE_LEASE.json"))? != self.lease
            || executable(&self.config.worker)? != self.binding
        {
            return Err(invalid(
                "HFSS service ownership or installed worker changed",
            ));
        }
        Ok(())
    }
    fn job(&self, id: &str) -> Result<PathBuf> {
        require_id(id)?;
        let p = self.config.root.join("jobs").join(id);
        reject_links(&p)?;
        Ok(p)
    }
    fn admitted_input(&self, path: &Path) -> Result<PathBuf> {
        reject_links(path)?;
        let path = path.canonicalize()?;
        if path.starts_with(&self.config.root)
            || self
                .config
                .archive_roots
                .iter()
                .any(|r| path.starts_with(r))
        {
            Ok(path)
        } else {
            Err(invalid(
                "HFSS input is outside declared local archive roots",
            ))
        }
    }
    fn source_project(&self, v: &mut Value) -> Result<()> {
        let path = PathBuf::from(
            v["source_project"]
                .as_str()
                .ok_or_else(|| invalid("Explicit saved source_project required"))?,
        );
        v["source_project"] = json!(self.admitted_input(&path)?);
        Ok(())
    }
    fn extraction_schema(input: &Value) -> bool {
        input["inspection"].is_object()
            && (input["schema"] == "metaclaw.hfss.native-extraction/1"
                || (input["schema"] == "metaclaw.hfss.native-extraction/2"
                    && input["inspection"]["network_outputs"].is_object()
                    && input["inspection"]["saved_outputs"].is_null())
                || (input["schema"] == "metaclaw.hfss.native-extraction/3"
                    && input["inspection"]["grid_outputs"].is_object()
                    && input["inspection"]["network_outputs"].is_null()
                    && input["inspection"]["saved_outputs"].is_null())
                || (input["schema"] == "metaclaw.hfss.native-extraction/4"
                    && input["inspection"]["far_field_outputs"].is_object()
                    && input["inspection"]["grid_outputs"].is_null()
                    && input["inspection"]["network_outputs"].is_null()
                    && input["inspection"]["saved_outputs"].is_null())
                || (input["schema"] == "metaclaw.hfss.native-extraction/5"
                    && input["inspection"]["power_outputs"].is_object()
                    && input["inspection"]["saved_outputs"].is_null()
                    && input["inspection"]["network_outputs"].is_null()
                    && input["inspection"]["grid_outputs"].is_null()
                    && input["inspection"]["far_field_outputs"].is_null()
                    && input["inspection"]["expected_scene"].is_null())
                || (input["schema"] == "metaclaw.hfss.native-extraction/6"
                    && input["inspection"]["canonical_outputs"].is_object()
                    && input["inspection"]["saved_outputs"].is_null()
                    && input["inspection"]["network_outputs"].is_null()
                    && input["inspection"]["grid_outputs"].is_null()
                    && input["inspection"]["far_field_outputs"].is_null()
                    && input["inspection"]["power_outputs"].is_null()
                    && input["inspection"]["expected_scene"].is_object()))
    }
    /// Recovery never launches AEDT, but every retained path is still restricted
    /// to declared archives. Do not rewrite bound command or payload bytes.
    fn recovery_command(&self, command_file: &Path) -> Result<PathBuf> {
        let command_file = self.admitted_input(command_file)?;
        let command = read(&command_file)?;
        if command["schema"] != "metaclaw.hfss.command/1"
            || command["operation"] != "extract"
            || command["payload_ref"] != "payload.json"
        {
            return Err(invalid(
                "Explicit canonical Extract recovery command required",
            ));
        }
        let payload_file = self.admitted_input(
            &command_file
                .parent()
                .ok_or_else(|| invalid("Command parent absent"))?
                .join("payload.json"),
        )?;
        let input = read(&payload_file)?;
        if !Self::extraction_schema(&input) {
            return Err(invalid("Recovery extraction scope is unsupported"));
        }
        for key in ["source_project", "run_root"] {
            let path = input["inspection"][key]
                .as_str()
                .ok_or_else(|| invalid(format!("Recovery {key} absent")))?;
            self.admitted_input(Path::new(path))?;
        }
        Ok(command_file)
    }
    fn fresh_recovery_command(&self, command_file: &Path) -> Result<PathBuf> {
        let command_file = self.admitted_input(command_file)?;
        let command = read(&command_file)?;
        if command["schema"] != "metaclaw.hfss.command/1"
            || command["operation"] != "solve_fresh"
            || command["payload_ref"] != "payload.json"
        {
            return Err(invalid(
                "Explicit canonical SolveFresh recovery command required",
            ));
        }
        let payload = self.admitted_input(
            &command_file
                .parent()
                .ok_or_else(|| invalid("Fresh command parent absent"))?
                .join("payload.json"),
        )?;
        let input = read(&payload)?;
        if input["schema"] != "metaclaw.hfss.native-procedural-fresh/1"
            || input["scene"]["schema"] != "metaclaw.hfss.native-simir-scene/1"
            || !fresh_recovery_scope_matches(&input)
        {
            return Err(invalid("Fresh recovery schema/output scope differs"));
        }
        self.admitted_input(Path::new(
            input["scene"]["run_root"]
                .as_str()
                .ok_or_else(|| invalid("Fresh recovery output root absent"))?,
        ))?;
        Ok(command_file)
    }
    fn operation(&self, op: Operation, job: &Path) -> Result<Value> {
        let native = job.join("native");
        let execute = |key: String, operation: Value| json!({"kind":"execute","operation_key":key,"operation":operation});
        Ok(match op {
            Operation::ReadUnitCellRetained {
                operation_key,
                run_id,
                r2_floor_db,
            } => {
                let root = self
                    .config
                    .unit_cell_retained_root
                    .as_ref()
                    .ok_or_else(|| {
                        invalid("No retained unit-cell archive is configured for this installation")
                    })?;
                reject_links(root)?;
                if !root.is_dir() {
                    return Err(invalid(
                        "Configured retained unit-cell archive is unavailable",
                    ));
                }
                json!({"kind":"read_unit_cell_retained","operation_key":operation_key,"root":root,"run_id":run_id,"r2_floor_db":r2_floor_db})
            }
            Operation::ReadDesignS11 { operation_key } => {
                json!({"kind":"read_design_s11","operation_key":operation_key})
            }
            Operation::RunUnitCell {
                operation_key,
                native_request,
            } => {
                let simir = unit_cell_simir(&native_request)?;
                if !self.config.allow_native_prepare || !self.config.allow_native_analyze {
                    return Err(invalid(
                        "Unit-cell native execution is not enabled in this installed profile",
                    ));
                }
                let sources = self.config.unit_cell_sources.clone().ok_or_else(|| {
                    invalid("Unit-cell original Floquet source readback is not configured")
                })?;
                let input = FreshInput {
                    simir,
                    project_name: "UnitCell".into(),
                    design_name: "Design1".into(),
                    solve_id: operation_key.clone(),
                    output_scope: "all_declared_canonical_network_outputs".into(),
                    grid_budget: json!({"max_points":1,"max_working_bytes":1024,"max_file_bytes":1024}),
                    analysis_timeout_s: 3600,
                    cancellation_fence_s: 60,
                    canonical_sources: Some(sources),
                };
                let payload = input.lower(&native, self.config.manual_resource_policy.as_ref())?;
                atomic_json_new(&job.join("fresh-input.json"), &payload)?;
                json!({"kind":"run_managed","operation_key":operation_key,"request":{"stage":"solve_fresh","solve_id":payload["solve_id"],"input_file":job.join("fresh-input.json"),"authorize_analyze":true}})
            }
            Operation::BuildUnitCell {
                operation_key,
                request,
            } => json!({"kind":"build_unit_cell","operation_key":operation_key,"request":request}),
            Operation::PlanGenericGeometry {
                operation_key,
                request,
            } => {
                json!({"kind":"plan_generic_geometry","operation_key":operation_key,"request":request})
            }
            Operation::ClassifyReuse {
                operation_key,
                request,
            } => json!({"kind":"classify_reuse","operation_key":operation_key,"request":request}),
            Operation::PlanUnitSources {
                operation_key,
                request,
            } => {
                json!({"kind":"plan_unit_sources","operation_key":operation_key,"request":request})
            }
            Operation::PlanFresh {
                operation_key,
                input,
            } => {
                let payload = input.lower(&native, self.config.manual_resource_policy.as_ref())?;
                atomic_json_new(&job.join("fresh-input.json"), &payload)?;
                json!({"kind":"run_managed","operation_key":operation_key,"request":{"stage":"plan","solve_id":payload["solve_id"],"input_file":job.join("fresh-input.json"),"authorize_analyze":false}})
            }
            Operation::SolveFresh {
                operation_key,
                input,
                authorize_analyze,
            } => {
                if !self.config.allow_native_prepare
                    || !self.config.allow_native_analyze
                    || !authorize_analyze
                {
                    return Err(invalid(
                        "Fresh Analyze requires enabled installed preparation/analysis policy and explicit per-request authorization",
                    ));
                }
                let payload = input.lower(&native, self.config.manual_resource_policy.as_ref())?;
                atomic_json_new(&job.join("fresh-input.json"), &payload)?;
                json!({"kind":"run_managed","operation_key":operation_key,"request":{"stage":"solve_fresh","solve_id":payload["solve_id"],"input_file":job.join("fresh-input.json"),"authorize_analyze":true}})
            }
            Operation::RecoverFresh {
                operation_key,
                command_file,
            } => {
                let command_file = self.fresh_recovery_command(&command_file)?;
                execute(
                    operation_key,
                    json!({"kind":"recover_fresh","command_file":command_file}),
                )
            }
            Operation::PlanSimirFarField {
                operation_key,
                simir,
                source_project,
                design_name,
                original_solve_id,
                output_index,
                output_scope,
            }
            | Operation::ExtractSimirFarField {
                operation_key,
                simir,
                source_project,
                design_name,
                original_solve_id,
                output_index,
                output_scope,
            } => {
                let kind = read(&job.join("INPUT.json"))?["request"]["operation"]["kind"]
                    .as_str()
                    .ok_or_else(|| invalid("Source operation kind absent"))?
                    .to_owned();
                if kind == "extract_simir_far_field" && !self.config.allow_native_prepare {
                    return Err(invalid("Owned far-field extraction is disabled"));
                }
                if output_scope != "far_field_directivity_only" {
                    return Err(invalid(
                        "Explicit far_field_directivity_only scope required",
                    ));
                }
                let source_project = self.admitted_input(&source_project)?;
                atomic_json_new(&job.join("simir.json"), &simir)?;
                execute(
                    operation_key,
                    json!({"kind":kind,"request":{"simir_file":job.join("simir.json"),"run_root":native,"source_project":source_project,"design_name":design_name,"original_solve_id":original_solve_id,"output_index":output_index,"output_scope":output_scope}}),
                )
            }
            Operation::PlanSimirGrid {
                operation_key,
                simir,
                source_project,
                design_name,
                original_solve_id,
                output_index,
                output_scope,
                expression_namespace,
                budget,
            }
            | Operation::ExtractSimirGrid {
                operation_key,
                simir,
                source_project,
                design_name,
                original_solve_id,
                output_index,
                output_scope,
                expression_namespace,
                budget,
            } => {
                let kind = read(&job.join("INPUT.json"))?["request"]["operation"]["kind"]
                    .as_str()
                    .ok_or_else(|| invalid("Source operation kind absent"))?
                    .to_owned();
                if kind == "extract_simir_grid" && !self.config.allow_native_prepare {
                    return Err(invalid("Owned Cartesian extraction is disabled"));
                }
                if output_scope != "complex_eh_grid_only" {
                    return Err(invalid("Explicit complex_eh_grid_only scope required"));
                }
                let source_project = self.admitted_input(&source_project)?;
                atomic_json_new(&job.join("simir.json"), &simir)?;
                execute(
                    operation_key,
                    json!({"kind":kind,"request":{"simir_file":job.join("simir.json"),"run_root":native,"source_project":source_project,"design_name":design_name,"original_solve_id":original_solve_id,"output_index":output_index,"output_scope":output_scope,"expression_namespace":expression_namespace,"budget":budget}}),
                )
            }
            Operation::Capabilities { operation_key } => {
                execute(operation_key, json!({"kind":"capabilities"}))
            }
            Operation::PlanSimirNetwork {
                operation_key,
                simir,
                source_project,
                design_name,
                original_solve_id,
                output_index,
                output_scope,
            }
            | Operation::ExtractSimirNetwork {
                operation_key,
                simir,
                source_project,
                design_name,
                original_solve_id,
                output_index,
                output_scope,
            } => {
                let kind = read(&job.join("INPUT.json"))?["request"]["operation"]["kind"]
                    .as_str()
                    .ok_or_else(|| invalid("Source operation kind absent"))?
                    .to_string();
                if kind == "extract_simir_network" && !self.config.allow_native_prepare {
                    return Err(invalid("Owned saved-network extraction is disabled"));
                }
                if output_scope != "network_only" {
                    return Err(invalid("Explicit network_only output scope required"));
                }
                let source_project = self.admitted_input(&source_project)?;
                atomic_json_new(&job.join("simir.json"), &simir)?;
                execute(
                    operation_key,
                    json!({"kind":kind,"request":{"simir_file":job.join("simir.json"),"run_root":native,"source_project":source_project,"design_name":design_name,"original_solve_id":original_solve_id,"output_index":output_index,"output_scope":output_scope}}),
                )
            }
            Operation::PlanSimir {
                operation_key,
                simir,
                project_name,
                design_name,
            }
            | Operation::PrepareSimir {
                operation_key,
                simir,
                project_name,
                design_name,
            } => {
                // The caller-specific operation tag is retained before lowering.
                let kind = read(&job.join("INPUT.json"))?["request"]["operation"]["kind"]
                    .as_str()
                    .ok_or_else(|| invalid("Source operation kind absent"))?
                    .to_string();
                if kind == "prepare_simir" && !self.config.allow_native_prepare {
                    return Err(invalid(
                        "Owned no-Analyze construction is disabled in this installed profile",
                    ));
                }
                atomic_json_new(&job.join("simir.json"), &simir)?;
                execute(
                    operation_key,
                    json!({"kind":kind,"simir_file":job.join("simir.json"),"run_root":native,"project_name":project_name,"design_name":design_name}),
                )
            }
            Operation::Inspect {
                operation_key,
                mut input,
            } => {
                if !self.config.allow_native_prepare {
                    return Err(invalid("Owned AEDT inspection is disabled"));
                }
                if input["schema"] != "metaclaw.hfss.rust-retained-inspection/1" {
                    return Err(invalid("Explicit retained inspection schema required"));
                }
                self.source_project(&mut input)?;
                input["run_root"] = json!(native);
                atomic_json_new(&job.join("payload.json"), &input)?;
                execute(
                    operation_key,
                    json!({"kind":"inspect","payload_file":job.join("payload.json")}),
                )
            }
            Operation::Extract {
                operation_key,
                mut input,
            } => {
                if !self.config.allow_native_prepare {
                    return Err(invalid("Owned retained extraction is disabled"));
                }
                if !Self::extraction_schema(&input) {
                    return Err(invalid(
                        "Explicit canonical native extraction input required",
                    ));
                }
                self.source_project(&mut input["inspection"])?;
                input["inspection"]["run_root"] = json!(native);
                if input["schema"] == "metaclaw.hfss.native-extraction/6" {
                    if !input["inspection"]["canonical_outputs"]["scene"].is_object() {
                        return Err(invalid("Exact original canonical scene required"));
                    }
                    input["inspection"]["canonical_outputs"]["scene"]["run_root"] = json!(native);
                }
                if input["schema"] == "metaclaw.hfss.native-extraction/4" {
                    if !input["inspection"]["far_field_outputs"]["scene"].is_object() {
                        return Err(invalid("Exact original directivity scene binding required"));
                    }
                    input["inspection"]["far_field_outputs"]["scene"]["run_root"] = json!(native);
                }
                if input["schema"] == "metaclaw.hfss.native-extraction/3" {
                    if !input["inspection"]["grid_outputs"]["request"]["scene"].is_object() {
                        return Err(invalid("Exact original Cartesian scene binding required"));
                    }
                    input["inspection"]["grid_outputs"]["request"]["scene"]["run_root"] =
                        json!(native);
                }
                atomic_json_new(&job.join("payload.json"), &input)?;
                execute(
                    operation_key,
                    json!({"kind":"extract","payload_file":job.join("payload.json")}),
                )
            }
            Operation::RecoverExtract {
                operation_key,
                command_file,
            } => execute(
                operation_key,
                json!({"kind":"recover_extract","command_file":self.recovery_command(&command_file)?}),
            ),
            Operation::Reconcile { operation_key } => {
                json!({"kind":"reconcile","operation_key":operation_key})
            }
            Operation::Replay { operation_key } => {
                json!({"kind":"replay","operation_key":operation_key})
            }
            Operation::ReadNetwork {
                operation_key,
                mut request,
            } => {
                let path = PathBuf::from(
                    request["exports_root"]
                        .as_str()
                        .ok_or_else(|| invalid("Explicit exports_root required"))?,
                );
                request["exports_root"] = json!(self.admitted_input(&path)?);
                json!({"kind":"read_network","operation_key":operation_key,"request":request})
            }
            Operation::ReadIndependentPower {
                operation_key,
                extraction_root,
                original_run_id,
                output_scope,
            } => {
                if output_scope != "frozen_complete_independent_power_readback" {
                    return Err(invalid(
                        "Explicit frozen complete power-readback scope required",
                    ));
                }
                json!({"kind":"read_independent_power","operation_key":operation_key,
                    "request":{"extraction_root":self.admitted_input(&extraction_root)?,"original_run_id":original_run_id,"output_scope":output_scope}})
            }
            Operation::ReadResourceProfile {
                operation_key,
                mut request,
            } => {
                for key in ["owner_root", "profile_file"] {
                    let path = PathBuf::from(
                        request[key]
                            .as_str()
                            .ok_or_else(|| invalid(format!("Explicit resource {key} required")))?,
                    );
                    request[key] = json!(self.admitted_input(&path)?);
                }
                json!({"kind":"read_resource_profile","operation_key":operation_key,"request":request})
            }
            Operation::SelectProduction {
                operation_key,
                run_root,
                run_id,
            } => json!({"kind":"select_production","operation_key":operation_key,
                "request":{"run_root":self.admitted_input(&run_root)?,"run_id":run_id}}),
            Operation::Close => json!({"kind":"close"}),
        })
    }
    pub fn dispatch(&mut self, value: Value) -> Result<Value> {
        self.usable()?;
        self.poll()?;
        if serde_json::to_vec(&value)?.len() > 1024 * 1024 {
            return Err(invalid("HFSS request exceeds 1 MiB"));
        }
        let request: Request = serde_json::from_value(value.clone())?;
        require_id(&request.client_request_id)?;
        require_id(&request.session_id)?;
        let id = request.client_request_id;
        let job = self.job(&id)?;
        if job.exists() {
            let prior = read(&job.join("INPUT.json"))?;
            if prior["request"] != value
                || prior["source_binding"] != self.config.source_binding
                || prior["worker"] != self.binding
            {
                return Err(invalid(
                    "HFSS request key is already bound to different input",
                ));
            }
            return self.status(&id);
        }
        if self.active.is_some() {
            return Err(invalid("Another owned HFSS operation is active"));
        }
        if matches!(
            &request.operation,
            Operation::PrepareSimir { .. }
                | Operation::RunUnitCell { .. }
                | Operation::SolveFresh { .. }
                | Operation::Inspect { .. }
                | Operation::Extract { .. }
                | Operation::ExtractSimirNetwork { .. }
                | Operation::ExtractSimirGrid { .. }
                | Operation::ExtractSimirFarField { .. }
        ) {
            for prior in self.ids()? {
                let state = self.status(&prior)?;
                if state["worker_reaped"] != true || state["native_cleanup_verified"] != true {
                    return Err(invalid(
                        "Previous HFSS operation has unresolved process cleanup; no new native launch admitted",
                    ));
                }
            }
        }
        if self.ids()?.len() >= MAX_JOBS {
            return Err(invalid("HFSS job inventory limit reached"));
        }
        fs::create_dir(&job)?;
        atomic_json_new(
            &job.join("INPUT.json"),
            &json!({"schema":"metaclaw.hfss-service-input/1","job_id":id,"request":value,
            "source_binding":self.config.source_binding,"worker":self.binding,"accepted_unix_ms":now()?,
            "authorization_policy":{"native_prepare_allowed":self.config.allow_native_prepare,"native_analyze_allowed":self.config.allow_native_analyze}}),
        )?;
        let admission = (|| -> Result<Value> {
            let operation = self.operation(request.operation, &job)?;
            Ok(
                json!({"schema":"metaclaw.hfss.cli-request/3","backend":"rust_native_session","native_worker":self.config.worker,
                "session_root":self.config.root.join("sessions").join(request.session_id),"resume":request.resume,
                "permit_native_prepare":self.config.allow_native_prepare,"operation":operation}),
            )
        })();
        let wire = match admission {
            Ok(v) => v,
            Err(e) => {
                atomic_json_new(
                    &job.join("TERMINAL.json"),
                    &json!({"schema":"metaclaw.hfss-service-terminal/1","job_id":id,"status":"refused","error":e,"worker_reaped":true,"native_cleanup_verified":true,"native_launched":false}),
                )?;
                return self.status(&id);
            }
        };
        atomic_json_new(&job.join("REQUEST.json"), &wire)?;
        let fresh_requested = fresh_requested(&wire["operation"]);
        let run = job.join("worker");
        let worker = match OwnedWorker::spawn(WorkerSpec {
            schema: "metaclaw.worker.request/1".into(),
            owner: OwnerIdentity {
                case_id: "hfss-service".into(),
                run_id: id.clone(),
                source_id: "installed-rust-hfss".into(),
                output_scope_id: if fresh_requested {
                    "all-declared-procedural-outputs"
                } else {
                    "explicit-no-analyze-operation"
                }
                .into(),
            },
            execution_kind: if fresh_requested {
                ExecutionKind::FreshSolve
            } else {
                ExecutionKind::SoftwareDiagnostic
            },
            executable: self.config.worker.clone(),
            args: vec![
                "coordinate".into(),
                job.join("REQUEST.json").to_string_lossy().into_owned(),
                run.join("output.json").to_string_lossy().into_owned(),
            ],
            working_directory: job.clone(),
            run_directory: run.clone(),
            environment: Default::default(),
            output: JsonOutputPolicy {
                relative_path: "output.json".into(),
                pointer: "/schema".into(),
                expected: json!(OUTPUT_SCHEMA),
            },
            leaf_worker: false,
            cooperative_cancellation: true,
        }) {
            Ok(v) => v,
            Err(e) => {
                atomic_json_new(
                    &job.join("TERMINAL.json"),
                    &json!({"schema":"metaclaw.hfss-service-terminal/1","job_id":id,"status":"launch_failed","error":e,"worker_reaped":true,"native_cleanup_verified":true,"native_launched":false}),
                )?;
                return self.status(&id);
            }
        };
        let mut worker = worker;
        if worker.startup_journal_error().is_some() {
            // A child exists even when its process-start journal failed.
            // Keep its explicit owner and request shutdown before joining.
            let _ = worker.request_cancel();
        }
        let identity = worker.identity().clone();
        let external_cancel = job.join("CANCEL.json");
        let thread_cancel = external_cancel.clone();
        let holder = Arc::new(Mutex::new(Some(worker)));
        let thread_holder = holder.clone();
        let join = thread::Builder::new()
            .name("hfss-coordinator-owner".into())
            .spawn(move || {
                let worker = thread_holder
                    .lock()
                    .map_err(|_| invalid("HFSS worker owner lock poisoned"))?
                    .take()
                    .ok_or_else(|| invalid("HFSS worker owner missing"))?;
                worker.wait_with_external_cancel(&thread_cancel)
            });
        let join = match join {
            Ok(v) => v,
            Err(e) => {
                if let Some(mut worker) = holder
                    .lock()
                    .map_err(|_| invalid("HFSS owner lock poisoned"))?
                    .take()
                {
                    let cleanup = worker.cancel_and_wait();
                    atomic_json_new(
                        &job.join("THREAD_START_CLEANUP.json"),
                        &json!({"cleanup":cleanup,"spawn_error":e.to_string()}),
                    )?;
                }
                return Err(e.into());
            }
        };
        self.active = Some(Active {
            id: id.clone(),
            identity,
            cancel: external_cancel,
            join,
        });
        self.status(&id)
    }
    pub fn poll(&mut self) -> Result<()> {
        if !self.active.as_ref().is_some_and(|a| a.join.is_finished()) {
            return Ok(());
        }
        let active = self
            .active
            .take()
            .ok_or_else(|| invalid("HFSS owner disappeared"))?;
        let job = self.job(&active.id)?;
        let worker = active
            .join
            .join()
            .map_err(|_| invalid("HFSS owner thread panicked; cleanup remains unknown"))?;
        let output = read(&job.join("worker/output.json"));
        let bound = output.as_ref().is_ok_and(|v| {
            v["schema"] == OUTPUT_SCHEMA
                && v["request"] == read(&job.join("REQUEST.json")).unwrap_or(Value::Null)
        });
        let reaped = worker.as_ref().is_ok_and(|r| r.cleanup.worker_reaped);
        let cleanup = bound
            && output.as_ref().is_ok_and(|v| {
                v["receipt"]["close"]["workers_reaped"] == true
                    && v["receipt"]["close"]["cleanup_verified"] == true
            });
        let operational_success = bound
            && reaped
            && cleanup
            && worker
                .as_ref()
                .is_ok_and(|r| r.output_policy_verified && r.exit_code == Some(0))
            && output.as_ref().is_ok_and(|v| v["succeeded"] == true);
        let fresh_count = if operational_success {
            verified_fresh_count(
                output
                    .as_ref()
                    .map_err(|_| invalid("Coordinator output absent"))?,
            )
        } else {
            Ok(0)
        };
        let success = operational_success && fresh_count.is_ok();
        let fresh_requested =
            read(&job.join("REQUEST.json")).is_ok_and(|r| fresh_requested(&r["operation"]));
        let analysis_observation = output
            .as_ref()
            .ok()
            .map(|v| v["receipt"]["native_analysis_requested"].clone());
        atomic_json_new(
            &job.join("TERMINAL.json"),
            &json!({"schema":"metaclaw.hfss-service-terminal/1","job_id":active.id,
            "status":if success{"completed"}else{"failed"},"worker":worker,"output_read_error":output.err(),"request_binding_verified":bound,
            "worker_reaped":reaped,"native_cleanup_verified":cleanup,"fresh_solve_requested":fresh_requested,"native_analysis_requested":analysis_observation,
            "fresh_solve_count":fresh_count.as_ref().copied().unwrap_or(0),"fresh_output_admission_error":fresh_count.err(),"finished_unix_ms":now()?}),
        )?;
        Ok(())
    }
    pub fn input(&mut self, id: &str) -> Result<Value> {
        self.poll()?;
        let value = read(&self.job(id)?.join("INPUT.json"))?;
        if value["schema"] != "metaclaw.hfss-service-input/1"
            || value["job_id"] != id
            || value["source_binding"] != self.config.source_binding
            || value["worker"] != self.binding
        {
            return Err(invalid("HFSS saved input binding differs"));
        }
        Ok(value)
    }
    pub fn status(&mut self, id: &str) -> Result<Value> {
        self.poll()?;
        let input = self.input(id)?;
        let job = self.job(id)?;
        if job.join("TERMINAL.json").exists() {
            let v = read(&job.join("TERMINAL.json"))?;
            if v["job_id"] != id || v["schema"] != "metaclaw.hfss-service-terminal/1" {
                return Err(invalid("HFSS terminal owner differs"));
            }
            return Ok(v);
        }
        let active = self.active.as_ref().filter(|a| a.id == id);
        Ok(
            json!({"schema":"metaclaw.hfss-service-status/1","job_id":id,"status":if active.is_some(){"running"}else{"unknown"},
            "process":active.map(|a|&a.identity),"accepted_unix_ms":input["accepted_unix_ms"],"fresh_solve_count":0,
            "automatic_retry":false,"native_cleanup_verified":false}),
        )
    }
    fn ids(&self) -> Result<Vec<String>> {
        let mut ids = Vec::new();
        for (index, row) in fs::read_dir(self.config.root.join("jobs"))?.enumerate() {
            if index >= MAX_JOBS {
                return Err(invalid("HFSS job inventory exceeds declared limit"));
            }
            let row = row?;
            let id = row
                .file_name()
                .to_str()
                .ok_or_else(|| invalid("Non-text HFSS job directory"))?
                .to_string();
            require_id(&id)?;
            reject_links(&row.path())?;
            if !row.file_type()?.is_dir() {
                return Err(invalid("Unexpected HFSS inventory entry"));
            }
            ids.push(id);
        }
        ids.sort();
        Ok(ids)
    }
    pub fn list(&mut self) -> Result<Value> {
        self.poll()?;
        let ids = self.ids()?;
        Ok(json!({"jobs":ids.iter().map(|id|self.status(id)).collect::<Result<Vec<_>>>()?}))
    }
    pub fn result(&mut self, id: &str) -> Result<Value> {
        let status = self.status(id)?;
        if status["status"] != "completed" {
            return Err(invalid("HFSS job has no verified completed result"));
        }
        let job = self.job(id)?;
        let output = read(&job.join("worker/output.json"))?;
        let request = read(&job.join("REQUEST.json"))?;
        if output["schema"] != OUTPUT_SCHEMA
            || output["request"] != request
            || output["succeeded"] != true
            || output["receipt"]["operation"] != request["operation"]
            || output["receipt"]["session_root"] != request["session_root"]
            || output["receipt"]["close"]["cleanup_verified"] != true
        {
            return Err(invalid(
                "Saved HFSS coordinator/result owner or status changed",
            ));
        }
        let original_count = verified_fresh_count(&output)?;
        if status["fresh_solve_count"] != original_count {
            return Err(invalid(
                "Saved HFSS fresh-solve count differs from verified output",
            ));
        }
        Ok(
            json!({"job_id":id,"reopened_saved_result":true,"fresh_solve_count":0,"original_job_fresh_solve_count":original_count,"output":output,
            "reopened_receipt_only":true,"underlying_exports_reverified":false,
            "revalidation":"Use explicit replay for terminal native operations, or same-key read_network/select_production, to recheck current underlying export files without a solve."}),
        )
    }
    pub fn cancel(&mut self, id: &str) -> Result<Value> {
        if self.closed {
            return Err(invalid("HFSS service is closed"));
        }
        self.poll()?;
        require_id(id)?;
        if let Some(active) = self.active.as_ref().filter(|a| a.id == id) {
            if !active.cancel.exists() {
                atomic_json_new(
                    &active.cancel,
                    &json!({"schema":"metaclaw.worker.cancel/1","run_id":id,"requested":true,"acknowledged":false}),
                )?;
            }
            return Ok(
                json!({"job_id":id,"cancel_requested":true,"acknowledged":false,"cleanup_verified":false}),
            );
        }
        self.status(id)
    }
    /// Nonblocking close: a pending receipt means keep this service alive and
    /// poll/close again. It is not permission to drop a still-running owner.
    pub fn close(&mut self) -> Result<Value> {
        if self.closed {
            return self
                .close_receipt
                .clone()
                .ok_or_else(|| invalid("HFSS close receipt absent"));
        }
        if let Some(active) = &self.active
            && !active.cancel.exists()
        {
            // Cleanup still targets the original owned path when a later
            // package/source check fails; it never launches another worker.
            atomic_json_new(
                &active.cancel,
                &json!({"schema":"metaclaw.worker.cancel/1","run_id":active.id,"requested":true,"acknowledged":false}),
            )?;
        }
        self.poll()?;
        if self.active.is_some() {
            return Ok(
                json!({"closed":false,"cleanup_verified":false,"pending_owned_completion":true}),
            );
        }
        let mut unknown = Vec::new();
        for id in self.ids()? {
            let status = self.status(&id)?;
            if status["worker_reaped"] != true || status["native_cleanup_verified"] != true {
                unknown.push(id);
            }
        }
        if read(&self.config.root.join("SERVICE_LEASE.json"))? != self.lease {
            return Err(invalid("HFSS lease changed before close"));
        }
        fs::remove_file(self.config.root.join("SERVICE_LEASE.json"))?;
        self.closed = true;
        let receipt = json!({"closed":true,"cleanup_verified":unknown.is_empty(),"unknown_operations":unknown,"fresh_solve_count":0});
        self.close_receipt = Some(receipt.clone());
        Ok(receipt)
    }
}

#[cfg(test)]
mod fresh_counter_tests {
    #[test]
    fn worker_execution_kind_and_terminal_flags_cover_both_real_fresh_callers() {
        use serde_json::json;
        assert!(super::fresh_requested(
            &json!({"kind":"execute","operation":{"kind":"solve_fresh"}})
        ));
        assert!(super::fresh_requested(
            &json!({"kind":"run_managed","request":{"stage":"solve_fresh"}})
        ));
        for value in [
            json!({"kind":"run_managed","request":{"stage":"plan"}}),
            json!({"kind":"read_design_s11"}),
            json!({"kind":"replay"}),
            json!({"kind":"build_unit_cell"}),
            json!({"kind":"execute","operation":{"kind":"plan"}}),
        ] {
            assert!(!super::fresh_requested(&value));
        }
    }
    #[test]
    fn canonical_recovery_keeps_exact_archived_scope_without_enabling_analyze() {
        for scope in [
            "all_declared_procedural_outputs",
            "all_declared_canonical_network_outputs",
        ] {
            let mut input = serde_json::json!({"output_scope":scope});
            if scope == "all_declared_canonical_network_outputs" {
                assert!(!super::fresh_recovery_scope_matches(&input));
                input["canonical_resources"] = serde_json::json!({"archived":true});
            }
            assert!(super::fresh_recovery_scope_matches(&input));
            input["output_scope"] = serde_json::json!("network_only");
            assert!(!super::fresh_recovery_scope_matches(&input));
        }
        assert!(!super::fresh_recovery_scope_matches(&serde_json::json!({
            "output_scope":"all_declared_procedural_outputs", "canonical_resources":{}
        })));
    }

    use super::*;
    fn synthetic() -> Value {
        json!({"synthetic_protocol_fixture":true,"request":{"operation":{"kind":"execute","operation":{"kind":"solve_fresh","authorize_analyze":true,"request":{"solve_id":"owner1"}}}},
            "receipt":{"native_analysis_requested":true,"outcome":{"replayed":false,"reconciled":false,"receipt":{"reply":{"operation":"solve_fresh","native_status":"completed","run_id":"owner1","solve_id":"owner1","production_export_role":"production_native_procedural_outputs","payload":{"fresh_solve_performed_in_this_request":true,"output_admission":{"schema":"metaclaw.hfss.fresh-output-admission/1","solve_id":"owner1","all_declared_outputs_verified":true,"output_count":3,"scientific_qualification":false}}}}}}})
    }
    #[test]
    fn canonical_http_only_installer_can_bind_host_files_and_unique_configuration() {
        let raw = json!({"simir":{},"project_name":"Fixture","design_name":"Design1","solve_id":"fixture1","output_scope":"all_declared_canonical_network_outputs","grid_budget":{},"analysis_timeout_s":600,"cancellation_fence_s":30,"canonical_sources":{"expected_source":{"synthetic":true},"matrix_port_names":["P1","P2"]}});
        let root = std::env::temp_dir().join("0123456789abcdef0123456789abcdef/native");
        let policy = ManualResourcePolicy {
            journal_root: std::env::temp_dir().join("declared_journal"),
            user_config: std::env::temp_dir().join("declared_config.XML"),
            acf_template: "ConfigName='__METACLAW_CONFIG__'".into(),
        };
        assert!(
            serde_json::from_value::<FreshInput>(raw.clone())
                .unwrap()
                .lower(&root, None)
                .is_err()
        );
        let lowered = serde_json::from_value::<FreshInput>(raw.clone())
            .unwrap()
            .lower(&root, Some(&policy))
            .unwrap();
        assert_eq!(
            lowered["canonical_resources"]["user_config"],
            json!(policy.user_config)
        );
        assert_eq!(
            lowered["canonical_resources"]["selected_config"],
            "p0sweep_0123456789abcdef0123456789abcdef"
        );
        for key in [
            "user_config",
            "journal_root",
            "canonical_resources",
            "selected_config",
        ] {
            let mut bad = raw.clone();
            bad[key] = json!("untrusted");
            assert!(serde_json::from_value::<FreshInput>(bad).is_err());
        }
        let mut wrong = policy;
        wrong.acf_template.push_str("__METACLAW_CONFIG__");
        assert!(
            serde_json::from_value::<FreshInput>(raw)
                .unwrap()
                .lower(&root, Some(&wrong))
                .is_err()
        );
    }
    #[test]
    fn fresh_count_needs_complete_bound_admission_and_never_counts_replay() {
        let original = synthetic();
        assert_eq!(verified_fresh_count(&original).unwrap(), 1);
        for (path, value) in [
            ("/receipt/outcome/receipt/reply/run_id", json!("foreign")),
            ("/receipt/outcome/receipt/reply/solve_id", json!("foreign")),
            (
                "/receipt/outcome/receipt/reply/native_status",
                json!("cancelled"),
            ),
            (
                "/receipt/outcome/receipt/reply/payload/output_admission/all_declared_outputs_verified",
                json!(false),
            ),
            (
                "/receipt/outcome/receipt/reply/payload/output_admission/output_count",
                json!(0),
            ),
            (
                "/receipt/outcome/receipt/reply/payload/output_admission/scientific_qualification",
                json!(true),
            ),
            ("/receipt/native_analysis_requested", json!(false)),
            (
                "/request/operation/operation/authorize_analyze",
                json!(false),
            ),
        ] {
            let mut bad = original.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(verified_fresh_count(&bad).is_err(), "{path}");
        }
        for key in ["replayed", "reconciled"] {
            let mut v = original.clone();
            v["receipt"]["outcome"][key] = json!(true);
            assert!(verified_fresh_count(&v).is_err());
            v["receipt"]["native_analysis_requested"] = json!(false);
            assert_eq!(verified_fresh_count(&v).unwrap(), 0);
        }
        for op in [
            json!({"kind":"replay","operation_key":"old"}),
            json!({"kind":"execute","operation":{"kind":"recover_fresh"}}),
            json!({"kind":"execute","operation":{"kind":"plan"}}),
        ] {
            let mut v = original.clone();
            v["request"]["operation"] = op;
            assert!(verified_fresh_count(&v).is_err());
            v["receipt"]["native_analysis_requested"] = json!(false);
            assert_eq!(verified_fresh_count(&v).unwrap(), 0);
        }
    }
    #[test]
    fn managed_fresh_counter_binds_request_projection_and_replay() {
        let mut original = synthetic();
        original["request"]["operation"] = json!({"kind":"run_managed","request":{"stage":"solve_fresh","solve_id":"owner1","authorize_analyze":true}});
        original["receipt"]["design_result"] = json!({"schema":"metaclaw.hfss-simir-result/1","success":true,"execution_id":"owner1","fresh_solve_count":1,"execution_kind":"fresh_solve","native_cleanup_verified":true,"python_calls":0,"fallback_performed":false});
        assert_eq!(verified_fresh_count(&original).unwrap(), 1);
        for (path, value) in [
            ("/request/operation/request/solve_id", json!("foreign")),
            ("/request/operation/request/authorize_analyze", json!(false)),
            ("/receipt/design_result/execution_id", json!("foreign")),
            ("/receipt/design_result/fresh_solve_count", json!(0)),
            (
                "/receipt/design_result/native_cleanup_verified",
                json!(false),
            ),
            ("/receipt/design_result/python_calls", json!(1)),
            ("/receipt/design_result/fallback_performed", json!(true)),
        ] {
            let mut bad = original.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(verified_fresh_count(&bad).is_err(), "{path}");
        }
        for key in ["replayed", "reconciled"] {
            let mut replay = original.clone();
            replay["receipt"]["outcome"][key] = json!(true);
            assert!(verified_fresh_count(&replay).is_err());
            replay["receipt"]["native_analysis_requested"] = json!(false);
            assert!(verified_fresh_count(&replay).is_err());
            replay["receipt"]["design_result"]["fresh_solve_count"] = json!(0);
            assert_eq!(verified_fresh_count(&replay).unwrap(), 0);
        }
    }
}
