//! Durable native saved-operation sessions for the shared typed HfssClient.
//! Old saved inspection remains compatible. Explicit Extract uses the canonical
//! wire operation and a separately declared native production-output schema.
use super::{
    client::{self, ApiOperation, ApiReceipt, ApiRequest},
    Request,
};
use crate::{Command, Operation};
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_runtime::{atomic_json_new, ProcessIdentity, WorkerReceipt, WorkerSpec};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const SCHEMA: &str = "metaclaw.hfss.native-session/1";
const INTENT: &str = "metaclaw.hfss.native-operation-intent/1";
const LIMIT: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub native_worker: PathBuf,
    pub session_root: PathBuf,
}

/// A deliberately narrow typed operation roster. Reopening a retained result
/// never grants permission to Analyze or to restart an unknown native export.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SavedOperation {
    Capabilities,
    Plan {
        payload_file: PathBuf,
    },
    Prepare {
        payload_file: PathBuf,
    },
    SolveFresh {
        request: super::fresh::Request,
        authorize_analyze: bool,
    },
    RecoverFresh {
        command_file: PathBuf,
    },
    /// Direct canonical source caller. The shared client constructs and retains
    /// the native payload; callers do not author an experiment-specific wrapper.
    PlanSimir {
        simir_file: PathBuf,
        run_root: PathBuf,
        project_name: String,
        design_name: String,
    },
    PrepareSimir {
        simir_file: PathBuf,
        run_root: PathBuf,
        project_name: String,
        design_name: String,
    },
    PlanSimirNetwork {
        request: super::simir_network::Request,
    },
    ExtractSimirNetwork {
        request: super::simir_network::Request,
    },
    PlanSimirGrid {
        request: super::simir_grid::Request,
    },
    ExtractSimirGrid {
        request: super::simir_grid::Request,
    },
    PlanSimirFarField {
        request: super::simir_far_field::Request,
    },
    ExtractSimirFarField {
        request: super::simir_far_field::Request,
    },
    Inspect {
        payload_file: PathBuf,
    },
    Recover {
        command_file: PathBuf,
    },
    ExtractSaved {
        payload_file: PathBuf,
    },
    RecoverSaved {
        command_file: PathBuf,
    },
    Extract {
        payload_file: PathBuf,
    },
    RecoverExtract {
        command_file: PathBuf,
    },
}
/// Preferred name now that owned no-solve construction/readback share the same
/// durable client. The old SavedOperation spelling remains source-compatible.
pub type NativeOperation = SavedOperation;

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct WorkerBinding {
    path: PathBuf,
    bytes: u64,
    modified_ns: u128,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    session_id: String,
    session_root: PathBuf,
    worker: WorkerBinding,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Intent {
    schema: String,
    session_id: String,
    operation_key: String,
    action: String,
    command: Command,
    input: Option<Request>,
}

#[derive(Debug, Serialize)]
pub struct SavedOutcome {
    pub operation_key: String,
    /// True means a recorded result was checked and returned; no worker ran.
    pub replayed: bool,
    /// Read-only recovery of a previously reserved operation; never a re-export.
    pub reconciled: bool,
    pub receipt: ApiReceipt,
}

#[derive(Debug, Serialize)]
pub struct NativeClose {
    pub schema: &'static str,
    pub session_id: String,
    pub workers_reaped: bool,
    pub cleanup_verified: bool,
    pub unknown_operations: Vec<String>,
    pub operation_count: usize,
}

#[derive(Debug)]
pub struct NativeSession {
    config: Config,
    manifest: Manifest,
    lock: Option<crate::session::SessionLock>,
    closed: bool,
}

pub enum SavedStarted<'a> {
    Replayed(Box<SavedOutcome>),
    Running(Box<SavedFlight<'a>>),
}
pub struct SavedFlight<'a> {
    session: &'a mut NativeSession,
    intent: Intent,
    inner: Option<client::InFlight>,
}

fn error(code: ErrorCode, text: &str) -> ApiError {
    ApiError::new(code, text)
}
fn unknown() -> ApiError {
    error(
        ErrorCode::UnknownCompletion,
        "Operation completion is unknown; recover its recorded worker/native evidence, never redispatch",
    )
}
fn stamp() -> Result<u128, ApiError> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| ApiError::invalid(e.to_string()))?
        .as_nanos())
}
fn read<T: DeserializeOwned>(path: &Path) -> Result<T, ApiError> {
    super::reject_links(path).map_err(ApiError::invalid)?;
    let mut b = Vec::new();
    fs::File::open(path)?
        .take((LIMIT + 1) as u64)
        .read_to_end(&mut b)?;
    if b.len() > LIMIT {
        return Err(ApiError::invalid("Native session record exceeds 16 MiB"));
    }
    Ok(serde_json::from_slice(&b)?)
}
fn binding(path: &Path) -> Result<WorkerBinding, ApiError> {
    if !path.is_absolute() || !path.is_file() {
        return Err(ApiError::invalid(
            "Absolute native worker executable required",
        ));
    }
    super::reject_links(path).map_err(ApiError::invalid)?;
    let metadata = fs::metadata(path)?;
    Ok(WorkerBinding {
        path: fs::canonicalize(path)?,
        bytes: metadata.len(),
        modified_ns: metadata
            .modified()?
            .duration_since(UNIX_EPOCH)
            .map_err(|e| ApiError::invalid(e.to_string()))?
            .as_nanos(),
    })
}
fn checked_key(key: &str) -> Result<(), ApiError> {
    if !crate::protocol::is_identifier(key) || key.len() > 64 || key == "." || key == ".." {
        return Err(ApiError::invalid(
            "Operation key must be a bounded identifier",
        ));
    }
    Ok(())
}
fn validate_intent(intent: &Intent) -> Result<(), ApiError> {
    checked_key(&intent.operation_key)?;
    intent.command.validate()?;
    let valid = match intent.action.as_str() {
        "capabilities" => {
            intent.command.operation == Operation::Capabilities && intent.input.is_none()
        }
        "extract_saved" | "recover_saved" => {
            intent.command.operation == Operation::Inspect
                && intent.command.payload_ref.as_deref() == Some("payload.json")
                && intent.input.is_some()
        }
        "extract" | "recover_extract" => {
            intent.command.operation == Operation::Extract
                && intent.command.payload_ref.as_deref() == Some("payload.json")
                && matches!(intent.input, Some(Request::Extract(_)))
        }
        "plan" => intent.command.operation == Operation::Plan && intent.input.is_some(),
        "solve_fresh" | "recover_fresh" => {
            intent.command.operation == Operation::SolveFresh
                && matches!(intent.input, Some(Request::Fresh(_)))
        }
        "prepare" | "recover_prepare" => {
            intent.command.operation == Operation::Prepare
                && matches!(
                    intent.input,
                    Some(
                        Request::Build(_)
                            | Request::Materials(_)
                            | Request::Patch(_)
                            | Request::GenericModel(_)
                            | Request::Scene(_)
                            | Request::Rfic(_)
                    )
                )
        }
        "inspect" | "recover_inspect" => {
            intent.command.operation == Operation::Inspect
                && matches!(intent.input, Some(Request::Inspect(_)))
        }
        _ => false,
    };
    if !valid
        || (!matches!(
            intent.action.as_str(),
            "recover_saved"
                | "recover_extract"
                | "recover_prepare"
                | "recover_inspect"
                | "recover_fresh"
        ) && (intent.command.session_id != intent.session_id
            || intent.command.operation_key != intent.operation_key
            || intent.command.request_id != intent.operation_key))
    {
        return Err(error(
            ErrorCode::OwnershipMismatch,
            "Native reservation action, command and input differ",
        ));
    }
    if let Some(input) = &intent.input {
        input.validate().map_err(ApiError::invalid)?;
        if intent.command.payload_ref.as_deref() != Some("payload.json") {
            return Err(ApiError::invalid("Standard owned payload required"));
        }
        if matches!(
            intent.action.as_str(),
            "extract_saved" | "recover_saved" | "extract" | "recover_extract"
        ) {
            super::extract::require_scope(input, intent.command.operation == Operation::Extract)?;
        }
        if let Request::Extract(p) = input {
            if intent.command.operation == Operation::Extract {
                p.check_command(&intent.command)?;
            }
        }
        if let Request::Fresh(p) = input {
            if intent.command.operation == Operation::SolveFresh {
                p.check_command(&intent.command)?;
            }
        }
    }
    Ok(())
}

impl NativeSession {
    pub fn open(config: Config) -> Result<Self, ApiError> {
        let worker = binding(&config.native_worker)?;
        if !config.session_root.is_absolute() || config.session_root.exists() {
            return Err(ApiError::invalid(
                "New absolute native session root required",
            ));
        }
        super::reject_links(&config.session_root).map_err(ApiError::invalid)?;
        fs::create_dir(&config.session_root)?;
        let lock = crate::session::acquire(&config.session_root.join("session.lock"), true)?;
        fs::create_dir(config.session_root.join("operations"))?;
        let manifest = Manifest {
            schema: SCHEMA.into(),
            session_id: format!("native-session-{}-{}", std::process::id(), stamp()?),
            session_root: fs::canonicalize(&config.session_root)?,
            worker,
        };
        atomic_json_new(&config.session_root.join("session.json"), &manifest)?;
        Ok(Self {
            config,
            manifest,
            lock: Some(lock),
            closed: false,
        })
    }
    pub fn resume(config: Config) -> Result<Self, ApiError> {
        if !config.session_root.is_absolute() {
            return Err(ApiError::invalid("Absolute native session root required"));
        }
        super::reject_links(&config.session_root).map_err(ApiError::invalid)?;
        let lock = crate::session::acquire(&config.session_root.join("session.lock"), false)?;
        let manifest: Manifest = read(&config.session_root.join("session.json"))?;
        if manifest.schema != SCHEMA
            || manifest.session_root != fs::canonicalize(&config.session_root)?
            || manifest.worker != binding(&config.native_worker)?
        {
            return Err(error(
                ErrorCode::OwnershipMismatch,
                "Native session location or worker identity changed",
            ));
        }
        let session = Self {
            config,
            manifest,
            lock: Some(lock),
            closed: false,
        };
        for intent in session.intents()? {
            if !session.all_workers_reaped(&intent)? {
                return Err(error(
                    ErrorCode::ResourceUnavailable,
                    "Inherited worker lacks bound reaping evidence; no attach, termination or recovery performed",
                ));
            }
        }
        Ok(session)
    }
    pub fn session_id(&self) -> &str {
        &self.manifest.session_id
    }
    /// Read a declared retained network without launching a worker or AEDT.
    /// This is a saved-file reader, not a new export or production designation.
    /// Source declarations are checked against observed file data where present;
    /// the declared original solve identity is not independently authenticated.
    pub fn read_network(
        &mut self,
        operation_key: &str,
        request: super::touchstone::ReadRequest,
    ) -> Result<Value, ApiError> {
        self.usable()?;
        checked_key(operation_key)?;
        let (network, bytes) = request.read()?;
        let reads = self.config.session_root.join("network-reads");
        super::reject_links(&reads).map_err(ApiError::invalid)?;
        fs::create_dir_all(&reads)?;
        let dir = reads.join(operation_key);
        let count = fs::read_dir(&reads)?
            .take(1025)
            .collect::<Result<Vec<_>, _>>()?
            .len();
        if count > 1024 || (count == 1024 && !dir.exists()) {
            return Err(ApiError::invalid(
                "Saved network read inventory exceeds 1024 operations",
            ));
        }
        super::reject_links(&dir).map_err(ApiError::invalid)?;
        let input = serde_json::json!({"session_id":self.session_id(),"operation_key":operation_key,"request":request});
        let output = serde_json::json!({"schema":"metaclaw.hfss.saved-network-read/1",
            "session_id":self.session_id(),"operation_key":operation_key,"network":network,
            "declared_original_solve_id":request.declared_original_solve_id,
            "declared_solution":request.declared_solution,"source_owner_independently_verified":false,
            "input_matches_observed_network":true,"execution_kind":"saved_artifact_readback",
            "fresh_solve":false,"new_export":false,"native_calls":0,"python_calls":0,
            "analyze_calls":0,"production_designation":false,"scientific_qualification":false});
        if serde_json::to_vec(&output)?.len() > LIMIT || serde_json::to_vec(&bytes)?.len() > LIMIT {
            return Err(ApiError::invalid(
                "Saved network receipt exceeds 16 MiB session record bound",
            ));
        }
        let replayed = dir.exists();
        if replayed {
            if read::<Value>(&dir.join("INPUT.json"))? != input
                || read::<String>(&dir.join("retained-text.json"))? != bytes
                || read::<Value>(&dir.join("RESULT.json"))? != output
            {
                return Err(error(
                    ErrorCode::OwnershipMismatch,
                    "Saved network read request, bytes or receipt changed; no replacement performed",
                ));
            }
        } else {
            fs::create_dir(&dir)?;
            atomic_json_new(&dir.join("INPUT.json"), &input)?;
            atomic_json_new(&dir.join("retained-text.json"), &bytes)?;
            atomic_json_new(&dir.join("RESULT.json"), &output)?;
        }
        Ok(serde_json::json!({"replayed":replayed,"receipt":output}))
    }
    /// Revalidate exact retained native allocation evidence. The immutable read
    /// key binds the complete original profile buffer, including its metadata.
    /// No worker, registry mutation, export or fresh solve is performed.
    pub fn read_resource_profile(
        &mut self,
        operation_key: &str,
        request: super::resources::ReadRequest,
    ) -> Result<Value, ApiError> {
        self.usable()?;
        checked_key(operation_key)?;
        let (result, text) = super::resources::read_bound(&request).map_err(ApiError::invalid)?;
        let input = serde_json::json!({"session_id":self.session_id(),"operation_key":operation_key,"request":request});
        let receipt = serde_json::json!({"session_id":self.session_id(),"operation_key":operation_key,"result":result});
        if serde_json::to_vec(&receipt)?.len() > LIMIT || serde_json::to_vec(&text)?.len() > LIMIT {
            return Err(ApiError::invalid("Resource read receipt exceeds 16 MiB"));
        }
        let parent = self.config.session_root.join("resource-reads");
        super::reject_links(&parent).map_err(ApiError::invalid)?;
        fs::create_dir_all(&parent)?;
        let dir = parent.join(operation_key);
        super::reject_links(&dir).map_err(ApiError::invalid)?;
        let count = fs::read_dir(&parent)?
            .take(1025)
            .collect::<Result<Vec<_>, _>>()?
            .len();
        if count > 1024 || (count == 1024 && !dir.exists()) {
            return Err(ApiError::invalid(
                "Resource read inventory exceeds 1024 operations",
            ));
        }
        let replayed = dir.exists();
        if replayed {
            if read::<Value>(&dir.join("INPUT.json"))? != input
                || read::<String>(&dir.join("retained-text.json"))? != text
                || read::<Value>(&dir.join("RESULT.json"))? != receipt
            {
                return Err(error(
                    ErrorCode::OwnershipMismatch,
                    "Resource profile request, original bytes or receipt changed; no replacement performed",
                ));
            }
        } else {
            fs::create_dir(&dir)?;
            atomic_json_new(&dir.join("INPUT.json"), &input)?;
            atomic_json_new(&dir.join("retained-text.json"), &text)?;
            atomic_json_new(&dir.join("RESULT.json"), &receipt)?;
        }
        Ok(serde_json::json!({"replayed":replayed,"receipt":receipt}))
    }
    /// Select original production roles from a retained canonical run. This
    /// never grants a new host/process-owner admission or dispatches a worker.
    pub fn select_production(
        &mut self,
        operation_key: &str,
        request: super::selection::RetainedRequest,
    ) -> Result<Value, ApiError> {
        self.usable()?;
        checked_key(operation_key)?;
        let result = request.read()?;
        let input = serde_json::json!({"session_id":self.session_id(),"operation_key":operation_key,"request":request});
        let receipt = serde_json::json!({"session_id":self.session_id(),"operation_key":operation_key,"result":result});
        if serde_json::to_vec(&receipt)?.len() > LIMIT {
            return Err(ApiError::invalid("Selection receipt exceeds 16 MiB"));
        }
        let selections = self.config.session_root.join("production-selections");
        super::reject_links(&selections).map_err(ApiError::invalid)?;
        fs::create_dir_all(&selections)?;
        let dir = selections.join(operation_key);
        super::reject_links(&dir).map_err(ApiError::invalid)?;
        let count = fs::read_dir(&selections)?
            .take(1025)
            .collect::<Result<Vec<_>, _>>()?
            .len();
        if count > 1024 || (count == 1024 && !dir.exists()) {
            return Err(ApiError::invalid(
                "Selection inventory exceeds 1024 operations",
            ));
        }
        let replayed = dir.exists();
        if replayed {
            if read::<Value>(&dir.join("INPUT.json"))? != input
                || read::<Value>(&dir.join("RESULT.json"))? != receipt
            {
                return Err(error(
                    ErrorCode::OwnershipMismatch,
                    "Retained selection source, files or request changed; no replacement performed",
                ));
            }
        } else {
            fs::create_dir(&dir)?;
            atomic_json_new(&dir.join("INPUT.json"), &input)?;
            atomic_json_new(&dir.join("RESULT.json"), &receipt)?;
        }
        Ok(serde_json::json!({"replayed":replayed,"receipt":receipt}))
    }
    /// Reconstruct independent powers from the frozen retained native files.
    /// The durable read key never dispatches AEDT or treats a read as a solve.
    pub fn read_independent_power(
        &mut self,
        operation_key: &str,
        request: super::power_replay::Request,
    ) -> Result<Value, ApiError> {
        self.usable()?;
        checked_key(operation_key)?;
        let parent = self.config.session_root.join("power-reads");
        super::reject_links(&parent).map_err(ApiError::invalid)?;
        fs::create_dir_all(&parent)?;
        let dir = parent.join(operation_key);
        super::reject_links(&dir).map_err(ApiError::invalid)?;
        let count = fs::read_dir(&parent)?
            .take(1025)
            .collect::<Result<Vec<_>, _>>()?
            .len();
        if count > 1024 || (count == 1024 && !dir.exists()) {
            return Err(ApiError::invalid(
                "Power-read inventory exceeds 1024 operations",
            ));
        }
        let input = serde_json::json!({"session_id":self.session_id(),"operation_key":operation_key,"request":request});
        let replayed = dir.exists();
        if replayed && read::<Value>(&dir.join("INPUT.json"))? != input {
            return Err(error(
                ErrorCode::OwnershipMismatch,
                "Power read key belongs to another request",
            ));
        }
        if !replayed {
            fs::create_dir(&dir)?;
            atomic_json_new(&dir.join("INPUT.json"), &input)?;
        }
        let result = request.read()?;
        let receipt = serde_json::json!({"session_id":self.session_id(),"operation_key":operation_key,"result":result});
        if serde_json::to_vec(&receipt)?.len() > LIMIT {
            return Err(ApiError::invalid("Power read receipt exceeds 16 MiB"));
        }
        if replayed {
            if read::<Value>(&dir.join("RESULT.json"))? != receipt {
                return Err(error(
                    ErrorCode::OwnershipMismatch,
                    "Retained power read changed; no replacement performed",
                ));
            }
        } else {
            atomic_json_new(&dir.join("RESULT.json"), &receipt)?;
        }
        Ok(serde_json::json!({"replayed":replayed,"receipt":receipt}))
    }
    /// Durable source-only projection; never invokes a native worker or
    /// admits the SimIR geometry. The whole supplied source stays bound.
    pub fn plan_rfic_sources(
        &mut self,
        operation_key: &str,
        request: super::rfic_sources::Request,
    ) -> Result<Value, ApiError> {
        self.usable()?;
        checked_key(operation_key)?;
        let plan = request.plan().map_err(ApiError::invalid)?;
        let input = serde_json::json!({"session_id":self.session_id(),"operation_key":operation_key,"request":request});
        let output = serde_json::json!({"session_id":self.session_id(),"operation_key":operation_key,"source_plan":plan,"native_calls":0,"fresh_solve":false,"geometry_validation_performed":false});
        if serde_json::to_vec(&input)?.len() > LIMIT || serde_json::to_vec(&output)?.len() > LIMIT {
            return Err(ApiError::invalid("RFIC source-plan receipt exceeds 16 MiB"));
        }
        let parent = self.config.session_root.join("rfic-source-plans");
        super::reject_links(&parent).map_err(ApiError::invalid)?;
        fs::create_dir_all(&parent)?;
        let dir = parent.join(operation_key);
        super::reject_links(&dir).map_err(ApiError::invalid)?;
        let count = fs::read_dir(&parent)?
            .take(1025)
            .collect::<Result<Vec<_>, _>>()?
            .len();
        if count > 1024 || (count == 1024 && !dir.exists()) {
            return Err(ApiError::invalid(
                "RFIC source-plan inventory exceeds 1024 operations",
            ));
        }
        let replayed = dir.exists();
        if replayed {
            if read::<Value>(&dir.join("INPUT.json"))? != input
                || read::<Value>(&dir.join("RESULT.json"))? != output
            {
                return Err(error(
                    ErrorCode::OwnershipMismatch,
                    "RFIC source projection or request changed; no replacement performed",
                ));
            }
        } else {
            fs::create_dir(&dir)?;
            atomic_json_new(&dir.join("INPUT.json"), &input)?;
            atomic_json_new(&dir.join("RESULT.json"), &output)?;
        }
        Ok(serde_json::json!({"replayed":replayed,"receipt":output}))
    }
    /// Original reuse advisory, recorded without launching a native worker.
    pub fn classify_reuse(
        &mut self,
        key: &str,
        request: super::reuse::Request,
    ) -> Result<Value, ApiError> {
        let result = request.classify().map_err(ApiError::invalid)?;
        self.record_projection(
            "reuse-classifications",
            key,
            serde_json::to_value(request)?,
            result,
        )
    }
    /// Complete original one-mode lumped source plan. Does not mutate a design.
    pub fn plan_unit_sources(
        &mut self,
        key: &str,
        request: super::unit_sources::Request,
    ) -> Result<Value, ApiError> {
        let result = request
            .plan()
            .and_then(|p| p.original_projection())
            .map_err(ApiError::invalid)?;
        self.record_projection(
            "unit-source-plans",
            key,
            serde_json::to_value(request)?,
            result,
        )
    }
    /// Original generic primitive/frame planner. This admits no physics setup,
    /// material law, native construction or solve by itself.
    pub fn plan_generic_geometry(
        &mut self,
        key: &str,
        request: super::generic_geometry::Request,
    ) -> Result<Value, ApiError> {
        let result =
            super::generic_geometry::Plan::from_simir(&request.simir).map_err(ApiError::invalid)?;
        self.record_projection("generic-geometry-plans",key,serde_json::to_value(request)?,serde_json::json!({"original_geometry_contract":result.original_projection(),"native_plan":result,"geometry_only":true,"complete_analysis_admitted":false,"native_construction_performed":false}))
    }
    /// Deterministic original unit-cell application input; no vendor dispatch.
    pub fn build_unit_cell(
        &mut self,
        key: &str,
        request: super::design_builder::Request,
    ) -> Result<Value, ApiError> {
        let mut result = super::design_builder::build(&request).map_err(ApiError::invalid)?;
        let plan = super::scene::Preparation {
            schema: super::scene::SCHEMA.into(),
            run_root: self.config.session_root.join("design-plan"),
            project_name: "UnitCell".into(),
            design_name: "Design1".into(),
            simir: result["simir"].clone(),
        }
        .plan();
        result["compatibility"] = match plan {
            Ok(_) => {
                serde_json::json!({"compatible":true,"assessment":"canonical Rust family/source plan; no native solve","scientific_qualification":false})
            }
            Err(e) => {
                serde_json::json!({"compatible":false,"errors":[e],"scientific_qualification":false})
            }
        };
        result["success"] = serde_json::json!(true);
        result["native_request"] = serde_json::json!({"engine":"hfss_simir","skill_key":"direct_request","overrides":{"simir":result["simir"],"allow_launch":true}});
        self.record_projection(
            "unit-cell-designs",
            key,
            serde_json::to_value(request)?,
            result,
        )
    }
    /// Re-read an explicitly selected archive before recording its immutable
    /// projection. Reusing a key never returns a stale cached native answer.
    pub fn read_unit_cell_retained(
        &mut self,
        key: &str,
        root: &Path,
        run_id: Option<&str>,
        r2_floor_db: Option<f64>,
    ) -> Result<Value, ApiError> {
        self.usable()?;
        let result = match run_id {
            Some(id) => super::unit_cell_retained::view(root, id, r2_floor_db),
            None if r2_floor_db.is_none() => super::unit_cell_retained::list(root),
            None => Err("A floor requires an explicit retained run".into()),
        }
        .map_err(ApiError::invalid)?;
        self.record_projection(
            "unit-cell-reads",
            key,
            serde_json::json!({"root":root,"run_id":run_id,"r2_floor_db":r2_floor_db}),
            result,
        )
    }
    fn record_projection(
        &mut self,
        category: &str,
        key: &str,
        request: Value,
        result: Value,
    ) -> Result<Value, ApiError> {
        self.usable()?;
        checked_key(key)?;
        let input = serde_json::json!({"session_id":self.session_id(),"operation_key":key,"request":request});
        let receipt = serde_json::json!({"session_id":self.session_id(),"operation_key":key,"result":result,"native_calls":0,"fresh_solve_count":0});
        if serde_json::to_vec(&input)?.len() > LIMIT || serde_json::to_vec(&receipt)?.len() > LIMIT
        {
            return Err(ApiError::invalid("Source projection exceeds 16MiB"));
        }
        let parent = self.config.session_root.join(category);
        super::reject_links(&parent).map_err(ApiError::invalid)?;
        fs::create_dir_all(&parent)?;
        let dir = parent.join(key);
        super::reject_links(&dir).map_err(ApiError::invalid)?;
        let count = fs::read_dir(&parent)?
            .take(1025)
            .collect::<Result<Vec<_>, _>>()?
            .len();
        if count > 1024 || (count == 1024 && !dir.exists()) {
            return Err(ApiError::invalid(
                "Source projection inventory exceeds 1024",
            ));
        }
        let replayed = dir.exists();
        if replayed {
            if read::<Value>(&dir.join("INPUT.json"))? != input
                || read::<Value>(&dir.join("RESULT.json"))? != receipt
            {
                return Err(error(
                    ErrorCode::OwnershipMismatch,
                    "Source projection key/input/result differs; no replacement",
                ));
            }
        } else {
            fs::create_dir(&dir)?;
            atomic_json_new(&dir.join("INPUT.json"), &input)?;
            atomic_json_new(&dir.join("RESULT.json"), &receipt)?;
        }
        Ok(serde_json::json!({"replayed":replayed,"receipt":receipt}))
    }
    fn usable(&self) -> Result<(), ApiError> {
        if self.closed {
            return Err(error(
                ErrorCode::ResourceUnavailable,
                "Native HFSS session is closed",
            ));
        }
        if binding(&self.config.native_worker)? != self.manifest.worker {
            return Err(error(
                ErrorCode::OwnershipMismatch,
                "Native worker identity changed during session",
            ));
        }
        for intent in self.intents()? {
            if !self.all_workers_reaped(&intent)? {
                return Err(error(
                    ErrorCode::ResourceUnavailable,
                    "A prior native or recovery worker has unobserved reaping",
                ));
            }
        }
        Ok(())
    }
    fn directory(&self, key: &str) -> PathBuf {
        self.config.session_root.join("operations").join(key)
    }
    fn intents(&self) -> Result<Vec<Intent>, ApiError> {
        let mut intents = Vec::new();
        for entry in fs::read_dir(self.config.session_root.join("operations"))? {
            let path = entry?.path();
            super::reject_links(&path).map_err(ApiError::invalid)?;
            let intent: Intent = read(&path.join("INTENT.json"))?;
            checked_key(&intent.operation_key)?;
            if intent.schema != INTENT
                || intent.session_id != self.manifest.session_id
                || path.file_name().and_then(|p| p.to_str()) != Some(&intent.operation_key)
            {
                return Err(error(
                    ErrorCode::OwnershipMismatch,
                    "Native operation reservation belongs to another session",
                ));
            }
            validate_intent(&intent)?;
            intents.push(intent);
            if intents.len() > 10000 {
                return Err(ApiError::invalid(
                    "Native session operation count exceeds 10000",
                ));
            }
        }
        intents.sort_by(|a, b| a.operation_key.cmp(&b.operation_key));
        Ok(intents)
    }
    fn intent(&self, key: &str, operation: SavedOperation) -> Result<Intent, ApiError> {
        checked_key(key)?;
        let canonical_requested = matches!(
            operation,
            SavedOperation::Extract { .. }
                | SavedOperation::RecoverExtract { .. }
                | SavedOperation::ExtractSimirNetwork { .. }
                | SavedOperation::ExtractSimirGrid { .. }
                | SavedOperation::ExtractSimirFarField { .. }
        );
        let ordinary = match &operation {
            SavedOperation::Plan { .. } | SavedOperation::PlanSimir { .. } => {
                Some(("plan", Operation::Plan))
            }
            SavedOperation::Prepare { .. } | SavedOperation::PrepareSimir { .. } => {
                Some(("prepare", Operation::Prepare))
            }
            SavedOperation::Inspect { .. } => Some(("inspect", Operation::Inspect)),
            _ => None,
        };
        let (action, mut command, input) = match operation {
            SavedOperation::SolveFresh {
                request,
                authorize_analyze,
            } => {
                if !authorize_analyze {
                    return Err(ApiError::invalid(
                        "Separate explicit Analyze authorization required",
                    ));
                }
                request.validate().map_err(ApiError::invalid)?;
                let mut command = Command::new(Operation::SolveFresh, key, key, self.session_id());
                request.bind(&mut command)?;
                (
                    "solve_fresh",
                    command,
                    Some(Request::Fresh(Box::new(request))),
                )
            }
            SavedOperation::RecoverFresh { command_file } => {
                if !command_file.is_absolute() {
                    return Err(ApiError::invalid(
                        "Absolute retained fresh command required",
                    ));
                }
                let command: Command = read(&command_file)?;
                command.validate()?;
                let payload = command
                    .payload_ref
                    .as_ref()
                    .ok_or_else(|| ApiError::invalid("Fresh payload absent"))?;
                let input: Request = read(
                    &command_file
                        .parent()
                        .ok_or_else(|| ApiError::invalid("Command parent absent"))?
                        .join(payload),
                )?;
                let Request::Fresh(p) = &input else {
                    return Err(ApiError::invalid("Recovery requires fresh payload"));
                };
                p.check_command(&command)?;
                ("recover_fresh", command, Some(input))
            }
            SavedOperation::PlanSimirFarField { request }
            | SavedOperation::ExtractSimirFarField { request } => {
                let input = request.lower().map_err(ApiError::invalid)?;
                let mut command = Command::new(
                    if canonical_requested {
                        Operation::Extract
                    } else {
                        Operation::Plan
                    },
                    key,
                    key,
                    self.session_id(),
                );
                if canonical_requested {
                    input.bind(&mut command)?;
                }
                (
                    if canonical_requested {
                        "extract"
                    } else {
                        "plan"
                    },
                    command,
                    Some(Request::Extract(Box::new(input))),
                )
            }
            SavedOperation::PlanSimirGrid { request }
            | SavedOperation::ExtractSimirGrid { request } => {
                let input = request.lower().map_err(ApiError::invalid)?;
                let mut command = Command::new(
                    if canonical_requested {
                        Operation::Extract
                    } else {
                        Operation::Plan
                    },
                    key,
                    key,
                    self.session_id(),
                );
                if canonical_requested {
                    input.bind(&mut command)?;
                }
                (
                    if canonical_requested {
                        "extract"
                    } else {
                        "plan"
                    },
                    command,
                    Some(Request::Extract(Box::new(input))),
                )
            }
            SavedOperation::PlanSimirNetwork { request }
            | SavedOperation::ExtractSimirNetwork { request } => {
                let input = request.lower().map_err(ApiError::invalid)?;
                let mut command = Command::new(
                    if canonical_requested {
                        Operation::Extract
                    } else {
                        Operation::Plan
                    },
                    key,
                    key,
                    self.session_id(),
                );
                if canonical_requested {
                    input.bind(&mut command)?;
                }
                (
                    if canonical_requested {
                        "extract"
                    } else {
                        "plan"
                    },
                    command,
                    Some(Request::Extract(Box::new(input))),
                )
            }
            SavedOperation::Capabilities => (
                "capabilities",
                Command::new(Operation::Capabilities, key, key, self.session_id()),
                None,
            ),
            SavedOperation::Plan { payload_file }
            | SavedOperation::Prepare { payload_file }
            | SavedOperation::Inspect { payload_file } => {
                if !payload_file.is_absolute() {
                    return Err(ApiError::invalid("Absolute native payload required"));
                }
                let input: Request = read(&payload_file)?;
                input.validate().map_err(ApiError::invalid)?;
                let (action, op) = ordinary.expect("ordinary operation admitted");
                (
                    action,
                    Command::new(op, key, key, self.session_id()),
                    Some(input),
                )
            }
            SavedOperation::PlanSimir {
                simir_file,
                run_root,
                project_name,
                design_name,
            }
            | SavedOperation::PrepareSimir {
                simir_file,
                run_root,
                project_name,
                design_name,
            } => {
                if !simir_file.is_absolute() {
                    return Err(ApiError::invalid("Absolute canonical SimIR file required"));
                }
                let simir: Value = read(&simir_file)?;
                let input = if matches!(
                    simir["metadata"]["canonical_design"]["kind"].as_str(),
                    Some("rfic60" | "rfic_array")
                ) {
                    if ordinary.map(|(_, op)| op) == Some(Operation::Plan) {
                        Request::RficProjection(Box::new(super::rfic_geometry::Projection {
                            schema: super::rfic_geometry::PAYLOAD_SCHEMA.into(),
                            run_root,
                            project_name,
                            design_name,
                            simir,
                        }))
                    } else {
                        Request::Rfic(Box::new(super::rfic_native::Preparation {
                            schema: super::rfic_native::SCHEMA.into(),
                            run_root,
                            project_name,
                            design_name,
                            simir,
                        }))
                    }
                } else if simir["metadata"]["canonical_design"]["kind"] == "antenna_scene" {
                    // Preserve the original finite-copper source contract. The
                    // procedural constructor deliberately rejects its overrides.
                    // This existing strict patch constructor admits only the
                    // frozen six-design family; there is no generic fallback.
                    Request::Patch(Box::new(super::patch::Preparation {
                        schema: super::patch::SCHEMA.into(),
                        run_root,
                        project_name,
                        design_name,
                        simir,
                    }))
                } else {
                    Request::Scene(Box::new(super::scene::Preparation {
                        schema: super::scene::SCHEMA.into(),
                        run_root,
                        project_name,
                        design_name,
                        simir,
                    }))
                };
                input.validate().map_err(ApiError::invalid)?;
                let (action, op) = ordinary.expect("canonical source operation admitted");
                (
                    action,
                    Command::new(op, key, key, self.session_id()),
                    Some(input),
                )
            }
            SavedOperation::Recover { command_file } => {
                if !command_file.is_absolute() {
                    return Err(ApiError::invalid("Absolute retained command required"));
                }
                let command: Command = read(&command_file)?;
                command.validate()?;
                let action = match command.operation {
                    Operation::Prepare => "recover_prepare",
                    Operation::Inspect => "recover_inspect",
                    _ => {
                        return Err(ApiError::invalid(
                            "Generic recovery accepts no-solve preparation/inspection only; use recover_extract explicitly",
                        ));
                    }
                };
                let path = command_file
                    .parent()
                    .ok_or_else(|| ApiError::invalid("Command parent absent"))?
                    .join(
                        command
                            .payload_ref
                            .as_ref()
                            .ok_or_else(|| ApiError::invalid("Payload absent"))?,
                    );
                let input: Request = read(&path)?;
                (action, command, Some(input))
            }
            SavedOperation::ExtractSaved { payload_file }
            | SavedOperation::Extract { payload_file } => {
                if !payload_file.is_absolute() {
                    return Err(ApiError::invalid("Absolute saved-output payload required"));
                }
                let input: Request = read(&payload_file)?;
                super::extract::require_scope(&input, canonical_requested)?;
                let canonical = matches!(input, Request::Extract(_));
                if canonical != canonical_requested {
                    return Err(ApiError::invalid(
                        "Requested extraction API and typed payload differ",
                    ));
                }
                let mut command = Command::new(
                    if canonical {
                        Operation::Extract
                    } else {
                        Operation::Inspect
                    },
                    key,
                    key,
                    self.session_id(),
                );
                if let Request::Extract(p) = &input {
                    p.bind(&mut command)?;
                }
                (
                    if canonical {
                        "extract"
                    } else {
                        "extract_saved"
                    },
                    command,
                    Some(input),
                )
            }
            SavedOperation::RecoverSaved { command_file }
            | SavedOperation::RecoverExtract { command_file } => {
                if !command_file.is_absolute() {
                    return Err(ApiError::invalid("Absolute retained command required"));
                }
                let command: Command = read(&command_file)?;
                command.validate()?;
                if (command.operation == Operation::Extract) != canonical_requested {
                    return Err(ApiError::invalid(
                        "Requested recovery API differs from retained operation",
                    ));
                }
                if !matches!(command.operation, Operation::Inspect | Operation::Extract) {
                    return Err(ApiError::invalid(
                        "Only complete saved inspection can be recovered",
                    ));
                }
                let payload = command
                    .payload_ref
                    .as_ref()
                    .ok_or_else(|| ApiError::invalid("Retained payload absent"))?;
                let input: Request = read(
                    &command_file
                        .parent()
                        .ok_or_else(|| ApiError::invalid("Command parent absent"))?
                        .join(payload),
                )?;
                super::extract::require_scope(&input, canonical_requested)?;
                (
                    if command.operation == Operation::Extract {
                        "recover_extract"
                    } else {
                        "recover_saved"
                    },
                    command,
                    Some(input),
                )
            }
        };
        if matches!(
            action,
            "extract_saved" | "extract" | "plan" | "prepare" | "inspect" | "solve_fresh"
        ) {
            command.payload_ref = Some("payload.json".into());
        }
        command.validate()?;
        let intent = Intent {
            schema: INTENT.into(),
            session_id: self.session_id().into(),
            operation_key: key.into(),
            action: action.into(),
            command,
            input,
        };
        validate_intent(&intent)?;
        Ok(intent)
    }
    pub fn execute(
        &mut self,
        key: &str,
        operation: SavedOperation,
        permit_native: bool,
    ) -> Result<SavedOutcome, ApiError> {
        match self.start(key, operation, permit_native)? {
            SavedStarted::Replayed(r) => Ok(*r),
            SavedStarted::Running(f) => f.wait(),
        }
    }
    pub fn start(
        &mut self,
        key: &str,
        operation: SavedOperation,
        permit_native: bool,
    ) -> Result<SavedStarted<'_>, ApiError> {
        self.usable()?;
        let intent = self.intent(key, operation)?;
        let directory = self.directory(key);
        if directory.exists() {
            let old: Intent = read(&directory.join("INTENT.json"))?;
            if serde_json::to_value(&old)? != serde_json::to_value(&intent)? {
                return Err(error(
                    ErrorCode::OwnershipMismatch,
                    "Operation key is already bound to a different request",
                ));
            }
            if directory.join("DONE.json").exists() {
                let receipt = self.recorded(&intent)?;
                return Ok(SavedStarted::Replayed(Box::new(SavedOutcome {
                    operation_key: key.into(),
                    replayed: true,
                    reconciled: false,
                    receipt,
                })));
            }
            return Err(unknown());
        }
        if matches!(
            intent.action.as_str(),
            "extract_saved" | "extract" | "prepare" | "inspect" | "solve_fresh"
        ) {
            if !permit_native {
                return Err(ApiError::invalid(
                    "Explicit no-Analyze native extraction permission required",
                ));
            }
            let input = intent.input.as_ref().expect("extract input admitted");
            if input.root().exists() {
                return Err(ApiError::invalid(
                    "Fresh extraction output root already exists; recover instead",
                ));
            }
            for old in self.intents()? {
                if let (Some(Request::Fresh(new)), Some(Request::Fresh(prior))) =
                    (&intent.input, &old.input)
                {
                    if old.command.operation == Operation::SolveFresh
                        && prior.solve_id == new.solve_id
                    {
                        return Err(error(
                            ErrorCode::OwnershipMismatch,
                            "Fresh solve identity already belongs to another operation; use explicit replay/recovery",
                        ));
                    }
                }
                if matches!(
                    old.action.as_str(),
                    "extract_saved" | "extract" | "prepare" | "inspect" | "solve_fresh"
                ) && old.input.as_ref().is_some_and(|v| {
                    crate::ledger::same_root(
                        &v.root().to_string_lossy(),
                        &input.root().to_string_lossy(),
                    )
                }) {
                    return Err(error(
                        ErrorCode::OwnershipMismatch,
                        "Another operation already reserved the extraction root",
                    ));
                }
            }
        }
        fs::create_dir(&directory)?;
        atomic_json_new(&directory.join("INTENT.json"), &intent)?;
        if let Some(input) = &intent.input {
            atomic_json_new(&directory.join("payload.json"), input)?;
        }
        atomic_json_new(&directory.join("original-command.json"), &intent.command)?;
        // Recovery resolves the validated standard payload beside this create-only copy.
        let operation = match intent.action.as_str() {
            "capabilities" => ApiOperation::Capabilities,
            "plan" => ApiOperation::Plan {
                payload_file: directory.join("payload.json"),
            },
            "prepare" => ApiOperation::Prepare {
                payload_file: directory.join("payload.json"),
            },
            "solve_fresh" => ApiOperation::SolveFresh {
                payload_file: directory.join("payload.json"),
                authorize_analyze: true,
            },
            "recover_fresh" => ApiOperation::RecoverFresh {
                command_file: directory.join("original-command.json"),
            },
            "inspect" => ApiOperation::Inspect {
                payload_file: directory.join("payload.json"),
            },
            "recover_prepare" | "recover_inspect" => ApiOperation::Recover {
                command_file: directory.join("original-command.json"),
            },
            "extract_saved" => ApiOperation::ExtractSaved {
                payload_file: directory.join("payload.json"),
            },
            "recover_saved" => ApiOperation::RecoverSaved {
                command_file: directory.join("original-command.json"),
            },
            "extract" => ApiOperation::Extract {
                payload_file: directory.join("payload.json"),
            },
            "recover_extract" => ApiOperation::RecoverExtract {
                command_file: directory.join("original-command.json"),
            },
            _ => unreachable!(),
        };
        let inner = client::start_bound(
            self.request(directory.join("attempt"), operation, permit_native),
            Some(intent.command.clone()),
        )?;
        Ok(SavedStarted::Running(Box::new(SavedFlight {
            session: self,
            intent,
            inner: Some(inner),
        })))
    }
    fn request(
        &self,
        root: PathBuf,
        operation: ApiOperation,
        permit_native_prepare: bool,
    ) -> ApiRequest {
        ApiRequest {
            schema: "metaclaw.hfss.cli-request/2".into(),
            backend: "rust_native".into(),
            native_worker: self.config.native_worker.clone(),
            session_root: root,
            operation,
            permit_native_prepare,
        }
    }
    fn verify_lifecycle(&self, intent: &Intent, receipt: &ApiReceipt) -> Result<(), ApiError> {
        if receipt.schema != "metaclaw.hfss.native-cli-receipt/1"
            || receipt.backend != "rust_native"
            || receipt.python_calls != 0
            || receipt.fallback_performed
            || receipt.native_analysis_requested
                != (intent.command.operation == Operation::SolveFresh
                    && !receipt.api_operation.starts_with("recover"))
            || !receipt.reply.answers(&intent.command)
            || receipt.worker.owner.case_id != intent.command.session_id
            || receipt.worker.owner.run_id != intent.command.request_id
            || !receipt
                .session_root
                .starts_with(self.directory(&intent.operation_key))
            || fs::canonicalize(&receipt.worker.process.executable)? != self.manifest.worker.path
        {
            return Err(error(
                ErrorCode::OwnershipMismatch,
                "Native receipt differs from reserved command/worker/session",
            ));
        }
        super::reject_links(&receipt.session_root).map_err(ApiError::invalid)?;
        if fs::canonicalize(&receipt.session_root)?.parent()
            != Some(fs::canonicalize(self.directory(&intent.operation_key))?.as_path())
        {
            return Err(error(
                ErrorCode::OwnershipMismatch,
                "Native receipt worker directory escaped operation owner",
            ));
        }
        let worker: WorkerReceipt = read(&receipt.session_root.join("worker/receipt.json"))?;
        if serde_json::to_value(&worker)? != serde_json::to_value(&receipt.worker)? {
            return Err(error(
                ErrorCode::OwnershipMismatch,
                "Native API receipt differs from independently retained worker receipt",
            ));
        }
        receipt.reply.validate()?;
        if let Some(input) = &intent.input {
            if receipt.native_cleanup_verified && intent.command.operation != Operation::Plan {
                let native: Value = read(&input.root().join("native-result.json"))?;
                if native["command"] != serde_json::to_value(&intent.command)?
                    || native
                        .pointer("/cleanup/cleanup_verified")
                        .and_then(Value::as_bool)
                        != Some(true)
                    || receipt.native_result.as_ref() != Some(&native)
                {
                    return Err(error(
                        ErrorCode::OwnershipMismatch,
                        "Native cleanup claim lacks matching retained owner evidence",
                    ));
                }
            }
        }
        if receipt.succeeded
            && (!receipt.worker.cleanup.worker_reaped
                || receipt.worker.exit_code != Some(0)
                || !receipt.worker.output_policy_verified
                || !receipt.native_cleanup_verified)
        {
            return Err(ApiError::invalid(
                "Successful native receipt lacks cleanup/output evidence",
            ));
        }
        Ok(())
    }
    fn verify(&self, intent: &Intent, receipt: &ApiReceipt) -> Result<(), ApiError> {
        self.verify_lifecycle(intent, receipt)?;
        if receipt.succeeded {
            if let Some(input) = &intent
                .input
                .as_ref()
                .filter(|_| intent.command.operation != Operation::Plan)
            {
                let native: Value = read(&input.root().join("native-result.json"))?;
                if native["command"] != serde_json::to_value(&intent.command)?
                    || receipt.native_result.as_ref() != Some(&native)
                {
                    return Err(error(
                        ErrorCode::OwnershipMismatch,
                        "Native retained result does not match operation",
                    ));
                }
                if let Some(project) = input.prepared_project() {
                    super::reject_links(&project).map_err(ApiError::invalid)?;
                    let metadata = fs::metadata(&project)?;
                    if native["readback"]["project"] != serde_json::to_value(&project)?
                        || !metadata.is_file()
                        || metadata.len() == 0
                        || native["readback"]["project_bytes"]
                            .as_u64()
                            .is_some_and(|n| n != metadata.len())
                    {
                        return Err(ApiError::invalid(
                            "Prepared project file missing or differs from retained owner record",
                        ));
                    }
                }
                if matches!(
                    intent.action.as_str(),
                    "extract_saved" | "recover_saved" | "extract" | "recover_extract"
                ) && input.saved_inspection().is_some_and(|p| {
                    p.network_outputs.is_none()
                        && p.grid_outputs.is_none()
                        && p.far_field_outputs.is_none()
                        && p.power_outputs.is_none()
                        && p.canonical_outputs.is_none()
                }) {
                    super::saved_caller::admit(
                        input
                            .saved_inspection()
                            .ok_or_else(|| ApiError::invalid("Saved input absent"))?,
                        &native,
                    )?;
                }
                if let Request::Extract(p) = input {
                    let payload = receipt
                        .reply
                        .payload
                        .as_ref()
                        .and_then(|v| v.get("native_worker_result"))
                        .cloned()
                        .ok_or_else(|| ApiError::invalid("Canonical extraction payload absent"))?;
                    if super::extract::reply(p, &intent.command, payload)? != receipt.reply {
                        return Err(ApiError::invalid(
                            "Canonical extraction artifact/ownership reply changed",
                        ));
                    }
                }
                if let Request::Fresh(p) = input {
                    let payload = receipt
                        .reply
                        .payload
                        .as_ref()
                        .and_then(|v| v.get("native_worker_result"))
                        .cloned()
                        .ok_or_else(|| ApiError::invalid("Fresh reply payload absent"))?;
                    if super::fresh::reply(p, &intent.command, payload)? != receipt.reply {
                        return Err(ApiError::invalid("Fresh artifact/ownership reply changed"));
                    }
                }
                if let Some(inspection) = input.saved_inspection() {
                    inspection
                        .verify_saved_scene(&native)
                        .map_err(ApiError::invalid)?;
                    if inspection.network_outputs.is_some() {
                        super::network_export::admit(inspection, &native)
                            .map_err(ApiError::invalid)?;
                    }
                }
            }
        }
        Ok(())
    }
    fn finish(&self, intent: &Intent, receipt: ApiReceipt) -> Result<SavedOutcome, ApiError> {
        self.verify(intent, &receipt)?;
        atomic_json_new(
            &self.directory(&intent.operation_key).join("DONE.json"),
            &receipt,
        )?;
        Ok(SavedOutcome {
            operation_key: intent.operation_key.clone(),
            replayed: false,
            reconciled: false,
            receipt,
        })
    }
    fn recorded(&self, intent: &Intent) -> Result<ApiReceipt, ApiError> {
        let receipt: ApiReceipt = read(&self.directory(&intent.operation_key).join("DONE.json"))?;
        self.verify(intent, &receipt)?;
        Ok(receipt)
    }
    fn reaped(&self, intent: &Intent, attempt: &Path) -> Result<bool, ApiError> {
        let path = attempt.join("worker/receipt.json");
        if !path.exists() {
            return Ok(false);
        }
        let receipt: WorkerReceipt = read(&path)?;
        let request: WorkerSpec = read(&attempt.join("worker/request.json"))?;
        let process: ProcessIdentity = read(&attempt.join("worker/process-started.json"))?;
        let command: Command = read(&attempt.join("command/command.json"))?;
        let request_bound = command == intent.command
            && serde_json::to_value(&process)? == serde_json::to_value(&receipt.process)?
            && serde_json::to_value(&request.owner)? == serde_json::to_value(&receipt.owner)?
            && request.schema == "metaclaw.worker.request/1"
            && request.owner.source_id == "rust-native-hfss"
            && request.owner.output_scope_id == "explicit-native-request"
            && request.execution_kind == intent.command.operation.expected_kind()
            && receipt.execution_kind == request.execution_kind
            && fs::canonicalize(&request.executable)? == self.manifest.worker.path
            && fs::canonicalize(&request.working_directory)? == fs::canonicalize(attempt)?
            && fs::canonicalize(&request.run_directory)?
                == fs::canonicalize(attempt.join("worker"))?
            && request.args.len() >= 3
            && matches!(request.args[0].as_str(), "run" | "recover")
            && fs::canonicalize(&request.args[1])?
                == fs::canonicalize(attempt.join("command/command.json"))?
            && Path::new(&request.args[2]) == attempt.join("worker/reply.json")
            && request.cooperative_cancellation
            && !request.leaf_worker;
        Ok(request_bound
            && receipt.schema == "metaclaw.worker.receipt/1"
            && receipt.cleanup.worker_reaped
            && receipt.owner.case_id == intent.command.session_id
            && receipt.owner.run_id == intent.command.request_id
            && fs::canonicalize(&receipt.process.executable)? == self.manifest.worker.path)
    }
    fn all_workers_reaped(&self, intent: &Intent) -> Result<bool, ApiError> {
        for entry in fs::read_dir(self.directory(&intent.operation_key))? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name == "attempt" || name.starts_with("recovery-") {
                let path = entry.path();
                super::reject_links(&path).map_err(ApiError::invalid)?;
                if path.join("worker/request.json").exists() && !self.reaped(intent, &path)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
    /// Recover only after the owned IPC worker has a bound reaping receipt.
    /// Recheck an already-terminal owned operation using its retained source.
    /// No worker or vendor process starts. Unknown completion is never retried.
    pub fn replay(&mut self, key: &str) -> Result<SavedOutcome, ApiError> {
        self.usable()?;
        checked_key(key)?;
        let intent = self
            .intents()?
            .into_iter()
            .find(|v| v.operation_key == key)
            .ok_or_else(|| ApiError::invalid("Operation was not reserved by this session"))?;
        if !self.directory(key).join("DONE.json").exists() {
            return Err(unknown());
        }
        let receipt = self.recorded(&intent)?;
        Ok(SavedOutcome {
            operation_key: key.into(),
            replayed: true,
            reconciled: false,
            receipt,
        })
    }
    /// Missing evidence never causes an automatic native export retry.
    pub fn reconcile(&mut self, key: &str) -> Result<SavedOutcome, ApiError> {
        self.usable()?;
        checked_key(key)?;
        let intent = self
            .intents()?
            .into_iter()
            .find(|v| v.operation_key == key)
            .ok_or_else(|| ApiError::invalid("Operation was not reserved by this session"))?;
        let directory = self.directory(key);
        if directory.join("DONE.json").exists() {
            return Err(ApiError::invalid(
                "Operation is already terminal; use explicit replay",
            ));
        }
        if !self.reaped(&intent, &directory.join("attempt"))? {
            return Err(error(
                ErrorCode::ResourceUnavailable,
                "Unknown operation worker reaping is unobserved",
            ));
        }
        let retained_api = directory.join("attempt/native-cli-receipt.json");
        let receipt = if retained_api.is_file() {
            read(&retained_api)?
        } else {
            if intent.input.is_none() {
                return Err(unknown());
            }
            let operation = if intent.command.operation == Operation::SolveFresh {
                ApiOperation::RecoverFresh {
                    command_file: directory.join("original-command.json"),
                }
            } else if intent.command.operation == Operation::Extract {
                ApiOperation::RecoverExtract {
                    command_file: directory.join("original-command.json"),
                }
            } else if matches!(intent.action.as_str(), "extract_saved" | "recover_saved") {
                ApiOperation::RecoverSaved {
                    command_file: directory.join("original-command.json"),
                }
            } else {
                ApiOperation::Recover {
                    command_file: directory.join("original-command.json"),
                }
            };
            let recovery = directory.join(format!("recovery-{}", stamp()?));
            client::start_bound(
                self.request(recovery, operation, false),
                Some(intent.command.clone()),
            )?
            .wait()?
        };
        let mut result = self.finish(&intent, receipt)?;
        result.reconciled = true;
        Ok(result)
    }
    /// Ends the client lease and judges explicit per-operation cleanup. It does
    /// not treat Drop or a terminal result alone as native process shutdown.
    pub fn close(&mut self) -> Result<NativeClose, ApiError> {
        let intents = self.intents()?;
        let mut result = NativeClose {
            schema: "metaclaw.hfss.native-session-close/1",
            session_id: self.session_id().into(),
            workers_reaped: true,
            cleanup_verified: true,
            unknown_operations: Vec::new(),
            operation_count: intents.len(),
        };
        for intent in intents {
            result.workers_reaped &= self.all_workers_reaped(&intent)?;
            if self
                .directory(&intent.operation_key)
                .join("DONE.json")
                .exists()
            {
                // Closing attests process ownership and cleanup independently of
                // scientific artifacts. Replay/read-result still revalidates all
                // arrays and scalar outputs; corrupt outputs never become success.
                let r: ApiReceipt = read(&self.directory(&intent.operation_key).join("DONE.json"))?;
                self.verify_lifecycle(&intent, &r)?;
                result.workers_reaped &= r.worker.cleanup.worker_reaped;
                result.cleanup_verified &=
                    r.native_cleanup_verified && r.worker.cleanup.worker_reaped;
            } else {
                result.unknown_operations.push(intent.operation_key.clone());
                result.workers_reaped &= self.reaped(
                    &intent,
                    &self.directory(&intent.operation_key).join("attempt"),
                )?;
                result.cleanup_verified = false;
            }
        }
        result.cleanup_verified &= result.workers_reaped;
        atomic_json_new(
            &self
                .config
                .session_root
                .join(format!("close-{}.json", stamp()?)),
            &result,
        )?;
        self.closed = true;
        self.lock = None;
        Ok(result)
    }
}
impl SavedFlight<'_> {
    pub fn identity(&self) -> Option<&ProcessIdentity> {
        self.inner.as_ref().and_then(client::InFlight::identity)
    }
    pub fn request_cancel(&mut self) -> Result<(), ApiError> {
        self.inner.as_mut().ok_or_else(unknown)?.request_cancel()
    }
    pub fn cancel_and_wait(mut self) -> Result<SavedOutcome, ApiError> {
        self.request_cancel()?;
        self.wait()
    }
    pub fn wait(mut self) -> Result<SavedOutcome, ApiError> {
        let receipt = self.inner.take().ok_or_else(unknown)?.wait()?;
        self.session.finish(&self.intent, receipt)
    }
    pub fn wait_with_external_cancel(mut self, path: &Path) -> Result<SavedOutcome, ApiError> {
        let receipt = self
            .inner
            .take()
            .ok_or_else(unknown)?
            .wait_with_external_cancel(path)?;
        self.session.finish(&self.intent, receipt)
    }
}
