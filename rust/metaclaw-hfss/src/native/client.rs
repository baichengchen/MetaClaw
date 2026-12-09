//! The production CLI's explicit Rust worker route. Legacy Python configuration
//! is a separate schema; native failures are never retried through Python.
use crate::{Command, Operation, REPLY_SCHEMA, Reply};
use metaclaw_contracts::{ApiError, OwnerIdentity};
use metaclaw_runtime::{JsonOutputPolicy, OwnedWorker, WorkerReceipt, WorkerSpec, atomic_json_new};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ApiRequest {
    pub schema: String,
    pub backend: String,
    pub native_worker: PathBuf,
    pub session_root: PathBuf,
    pub operation: ApiOperation,
    #[serde(default)]
    pub permit_native_prepare: bool,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ApiOperation {
    Capabilities,
    Plan {
        payload_file: PathBuf,
    },
    Inspect {
        payload_file: PathBuf,
    },
    ExtractSaved {
        payload_file: PathBuf,
    },
    /// Canonical protocol Extract with the explicitly native output schema.
    Extract {
        payload_file: PathBuf,
    },
    Prepare {
        payload_file: PathBuf,
    },
    SolveFresh {
        payload_file: PathBuf,
        authorize_analyze: bool,
    },
    RecoverFresh {
        command_file: PathBuf,
    },
    Recover {
        command_file: PathBuf,
    },
    RecoverSaved {
        command_file: PathBuf,
    },
    RecoverExtract {
        command_file: PathBuf,
    },
}
impl ApiOperation {
    fn name(&self) -> &'static str {
        match self {
            Self::Capabilities => "capabilities",
            Self::Plan { .. } => "plan",
            Self::Inspect { .. } => "inspect",
            Self::ExtractSaved { .. } => "extract_saved",
            Self::Extract { .. } => "extract",
            Self::Prepare { .. } => "prepare",
            Self::SolveFresh { .. } => "solve_fresh",
            Self::RecoverFresh { .. } => "recover_fresh",
            Self::Recover { .. } => "recover",
            Self::RecoverSaved { .. } => "recover_saved",
            Self::RecoverExtract { .. } => "recover_extract",
        }
    }
}
#[derive(Debug, Serialize, Deserialize)]
pub struct ApiReceipt {
    pub schema: String,
    pub backend: String,
    pub succeeded: bool,
    pub python_calls: u32,
    pub native_analysis_requested: bool,
    pub session_root: PathBuf,
    pub reply: Reply,
    pub worker: WorkerReceipt,
    pub native_cleanup_verified: bool,
    pub native_result: Option<Value>,
    pub fallback_performed: bool,
    pub saved_extraction: Option<Value>,
    pub output_admission_error: Option<ApiError>,
    pub api_operation: String,
}
fn bounded(path: &Path) -> Result<Vec<u8>, ApiError> {
    if !path.is_absolute() {
        return Err(ApiError::invalid("Native API paths must be absolute"));
    }
    super::reject_links(path).map_err(ApiError::invalid)?;
    let mut b = vec![];
    std::fs::File::open(path)?
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut b)?;
    if b.len() > 4 * 1024 * 1024 {
        return Err(ApiError::invalid("Native API input exceeds 4 MiB"));
    }
    Ok(b)
}
impl ApiRequest {
    pub fn validate(&self) -> Result<(), ApiError> {
        if self.schema != "metaclaw.hfss.cli-request/2"
            || self.backend != "rust_native"
            || !self.native_worker.is_absolute()
            || !self.native_worker.is_file()
            || !self.session_root.is_absolute()
            || self.session_root.exists()
        {
            return Err(ApiError::invalid(
                "Explicit Rust backend, installed executable and new absolute session root required",
            ));
        }
        for p in [&self.native_worker, &self.session_root] {
            super::reject_links(p).map_err(ApiError::invalid)?;
        }
        if matches!(
            self.operation,
            ApiOperation::Inspect { .. }
                | ApiOperation::ExtractSaved { .. }
                | ApiOperation::Extract { .. }
                | ApiOperation::Prepare { .. }
                | ApiOperation::SolveFresh { .. }
        ) && !self.permit_native_prepare
        {
            return Err(ApiError::invalid(
                "Owned native project operation requires explicit no-Analyze admission",
            ));
        }
        if matches!(
            self.operation,
            ApiOperation::SolveFresh {
                authorize_analyze: false,
                ..
            }
        ) {
            return Err(ApiError::invalid(
                "SolveFresh requires separate explicit Analyze authorization",
            ));
        }
        Ok(())
    }
}
/// One exclusive native worker. Explicit wait preserves terminal and cleanup
/// evidence; Drop uses the common supervisor's cooperative cancellation fallback.
pub struct InFlight {
    worker: Option<OwnedWorker>,
    command: Command,
    reply_path: PathBuf,
    native_root: Option<PathBuf>,
    recovery: bool,
    session_root: PathBuf,
    extraction: Option<super::retained::Inspection>,
    network_extraction: Option<super::retained::Inspection>,
    grid_extraction: Option<super::retained::Inspection>,
    far_field_extraction: Option<super::retained::Inspection>,
    power_extraction: Option<super::retained::Inspection>,
    canonical_extraction: Option<super::retained::Inspection>,
    fresh: Option<super::fresh::Request>,
    api_operation: &'static str,
}

pub fn execute(request: ApiRequest) -> Result<ApiReceipt, ApiError> {
    start(request)?.wait()
}

pub fn start(request: ApiRequest) -> Result<InFlight, ApiError> {
    start_bound(request, None)
}

/// Bind a shared-client reservation to the actual wire command. Recovery keeps
/// the original command identity; it never substitutes the recovering session.
pub(crate) fn start_bound(
    request: ApiRequest,
    binding: Option<Command>,
) -> Result<InFlight, ApiError> {
    request.validate()?;
    let api_operation = request.operation.name();
    let (mut command, payload, recovery) = match &request.operation {
        ApiOperation::Recover { command_file }
        | ApiOperation::RecoverSaved { command_file }
        | ApiOperation::RecoverExtract { command_file }
        | ApiOperation::RecoverFresh { command_file } => {
            let command = crate::decode_command(&bounded(command_file)?)?;
            let payload = command
                .payload_ref
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Recovery requires retained payload"))?;
            let data: super::Request = serde_json::from_slice(&bounded(
                &command_file
                    .parent()
                    .ok_or_else(|| ApiError::invalid("Missing command directory"))?
                    .join(payload),
            )?)?;
            data.validate().map_err(ApiError::invalid)?;
            if matches!(request.operation, ApiOperation::RecoverFresh { .. })
                != (command.operation == Operation::SolveFresh)
            {
                return Err(ApiError::invalid(
                    "Fresh recovery requires its explicit operation and original command",
                ));
            }
            (command, Some(data), true)
        }
        operation => {
            let (op, path) = match operation {
                ApiOperation::Capabilities => (Operation::Capabilities, None),
                ApiOperation::Plan { payload_file } => (Operation::Plan, Some(payload_file)),
                ApiOperation::Inspect { payload_file } => (Operation::Inspect, Some(payload_file)),
                ApiOperation::ExtractSaved { payload_file } => {
                    (Operation::Inspect, Some(payload_file))
                }
                ApiOperation::Extract { payload_file } => (Operation::Extract, Some(payload_file)),
                ApiOperation::Prepare { payload_file } => (Operation::Prepare, Some(payload_file)),
                ApiOperation::SolveFresh { payload_file, .. } => {
                    (Operation::SolveFresh, Some(payload_file))
                }
                ApiOperation::Recover { .. }
                | ApiOperation::RecoverSaved { .. }
                | ApiOperation::RecoverExtract { .. }
                | ApiOperation::RecoverFresh { .. } => unreachable!(),
            };
            let payload = path
                .map(|p| -> Result<super::Request, ApiError> {
                    let p: super::Request = serde_json::from_slice(&bounded(p)?)?;
                    p.validate().map_err(ApiError::invalid)?;
                    Ok(p)
                })
                .transpose()?;
            if op == Operation::Inspect && !matches!(payload, Some(super::Request::Inspect(_)))
                || op == Operation::Extract && !matches!(payload, Some(super::Request::Extract(_)))
                || op == Operation::SolveFresh && !matches!(payload, Some(super::Request::Fresh(_)))
                || op == Operation::Prepare
                    && !matches!(
                        payload,
                        Some(
                            super::Request::Build(_)
                                | super::Request::Patch(_)
                                | super::Request::Materials(_)
                                | super::Request::Scene(_)
                                | super::Request::GenericModel(_)
                                | super::Request::Rfic(_)
                        )
                    )
            {
                return Err(ApiError::invalid("Native operation and payload differ"));
            }
            let unique_session = format!(
                "rust-native-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_err(|e| ApiError::invalid(e.to_string()))?
                    .as_nanos()
            );
            let mut command = Command::new(
                op,
                "native-operation-1",
                "native-operation-1",
                &unique_session,
            );
            if payload.is_some() {
                command.payload_ref = Some("payload.json".into());
            }
            if let Some(super::Request::Extract(p)) = &payload {
                if op == Operation::Extract {
                    p.bind(&mut command)?;
                }
            }
            if let Some(super::Request::Fresh(p)) = &payload {
                if op == Operation::SolveFresh {
                    p.bind(&mut command)?;
                }
            }
            (command, payload, false)
        }
    };
    if let Some(bound) = binding {
        bound.validate()?;
        if bound.operation != command.operation
            || bound.payload_ref != command.payload_ref
            || (recovery && bound != command)
        {
            return Err(ApiError::invalid(
                "Native reservation and wire command differ",
            ));
        }
        command = bound;
    }
    command.validate()?;
    if let Some(super::Request::Fresh(p)) = &payload {
        if command.operation == Operation::SolveFresh {
            p.check_command(&command)?;
        }
    }
    if let Some(super::Request::Extract(p)) = &payload {
        if command.operation == Operation::Extract {
            p.check_command(&command)?;
        }
    }
    let extraction = if matches!(
        request.operation,
        ApiOperation::ExtractSaved { .. }
            | ApiOperation::RecoverSaved { .. }
            | ApiOperation::Extract { .. }
            | ApiOperation::RecoverExtract { .. }
    ) {
        let canonical = matches!(
            request.operation,
            ApiOperation::Extract { .. } | ApiOperation::RecoverExtract { .. }
        );
        if command.operation
            != if canonical {
                Operation::Extract
            } else {
                Operation::Inspect
            }
        {
            return Err(ApiError::invalid(
                "Saved extraction recovery requires its original inspection command",
            ));
        }
        let Some(input) = payload.as_ref().and_then(super::Request::saved_inspection) else {
            return Err(ApiError::invalid(
                "extract_saved requires retained inspection input",
            ));
        };
        super::extract::require_scope(payload.as_ref().expect("validated"), canonical)?;
        if input.network_outputs.is_some()
            || input.grid_outputs.is_some()
            || input.far_field_outputs.is_some()
            || input.power_outputs.is_some()
            || input.canonical_outputs.is_some()
        {
            None
        } else {
            Some(input.clone())
        }
    } else {
        None
    };
    let network_extraction = payload
        .as_ref()
        .and_then(super::Request::saved_inspection)
        .filter(|p| p.network_outputs.is_some() && command.operation != Operation::Plan)
        .cloned();
    let grid_extraction = payload
        .as_ref()
        .and_then(super::Request::saved_inspection)
        .filter(|p| p.grid_outputs.is_some() && command.operation != Operation::Plan)
        .cloned();
    let far_field_extraction = payload
        .as_ref()
        .and_then(super::Request::saved_inspection)
        .filter(|p| p.far_field_outputs.is_some() && command.operation != Operation::Plan)
        .cloned();
    let power_extraction = payload
        .as_ref()
        .and_then(super::Request::saved_inspection)
        .filter(|p| p.power_outputs.is_some() && command.operation != Operation::Plan)
        .cloned();
    let canonical_extraction = payload
        .as_ref()
        .and_then(super::Request::saved_inspection)
        .filter(|p| p.canonical_outputs.is_some() && command.operation != Operation::Plan)
        .cloned();
    let fresh = match &payload {
        Some(super::Request::Fresh(p)) if command.operation == Operation::SolveFresh => {
            Some((**p).clone())
        }
        _ => None,
    };
    if !recovery
        && !matches!(command.operation, Operation::Capabilities | Operation::Plan)
        && payload.as_ref().is_some_and(|p| p.root().exists())
    {
        return Err(ApiError::invalid(
            "Native output root already exists; use explicit recovery and never rerun it",
        ));
    }
    std::fs::create_dir(&request.session_root)?;
    let commands = request.session_root.join("command");
    std::fs::create_dir(&commands)?;
    let native_root = if matches!(command.operation, Operation::Capabilities | Operation::Plan) {
        None
    } else {
        payload.as_ref().map(|p| p.root().to_path_buf())
    };
    if let Some(p) = payload {
        let dest = commands.join(
            command
                .payload_ref
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Payload reference absent"))?,
        );
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        atomic_json_new(&dest, &p)?;
    }
    let command_path = commands.join("command.json");
    atomic_json_new(&command_path, &command)?;
    let run = request.session_root.join("worker");
    let reply_path = run.join("reply.json");
    let mut args = vec![
        if recovery { "recover" } else { "run" }.into(),
        command_path.to_string_lossy().into_owned(),
        reply_path.to_string_lossy().into_owned(),
    ];
    if request.permit_native_prepare {
        args.push("--permit-native-prepare".into());
    }
    if matches!(
        request.operation,
        ApiOperation::SolveFresh {
            authorize_analyze: true,
            ..
        }
    ) {
        args.push("--permit-native-analyze".into());
    }
    let worker = OwnedWorker::spawn(WorkerSpec {
        schema: "metaclaw.worker.request/1".into(),
        owner: OwnerIdentity {
            case_id: command.session_id.clone(),
            run_id: command.request_id.clone(),
            source_id: "rust-native-hfss".into(),
            output_scope_id: "explicit-native-request".into(),
        },
        execution_kind: command.operation.expected_kind(),
        executable: request.native_worker,
        working_directory: request.session_root.clone(),
        run_directory: run,
        environment: Default::default(),
        args,
        output: JsonOutputPolicy {
            relative_path: "reply.json".into(),
            pointer: "/schema".into(),
            expected: json!(REPLY_SCHEMA),
        },
        leaf_worker: false,
        cooperative_cancellation: true,
    })?;
    Ok(InFlight {
        worker: Some(worker),
        command,
        reply_path,
        native_root,
        recovery,
        session_root: request.session_root,
        extraction,
        network_extraction,
        grid_extraction,
        far_field_extraction,
        power_extraction,
        canonical_extraction,
        fresh,
        api_operation,
    })
}

impl InFlight {
    pub fn identity(&self) -> Option<&metaclaw_runtime::ProcessIdentity> {
        self.worker.as_ref().map(OwnedWorker::identity)
    }
    pub fn request_cancel(&mut self) -> Result<(), ApiError> {
        self.worker
            .as_mut()
            .ok_or_else(|| ApiError::invalid("Native operation already consumed"))?
            .request_cancel()
    }
    pub fn cancel_and_wait(mut self) -> Result<ApiReceipt, ApiError> {
        self.request_cancel()?;
        self.wait()
    }
    pub fn wait(mut self) -> Result<ApiReceipt, ApiError> {
        let worker = self
            .worker
            .take()
            .ok_or_else(|| ApiError::invalid("Native operation already consumed"))?
            .wait()?;
        self.finish(worker)
    }
    pub fn wait_with_external_cancel(mut self, path: &Path) -> Result<ApiReceipt, ApiError> {
        let worker = self
            .worker
            .take()
            .ok_or_else(|| ApiError::invalid("Native operation already consumed"))?
            .wait_with_external_cancel(path)?;
        self.finish(worker)
    }
    fn finish(self, worker: WorkerReceipt) -> Result<ApiReceipt, ApiError> {
        let command = self.command;
        let reply_path = self.reply_path;
        let native_root = self.native_root;
        let recovery = self.recovery;
        let reply = crate::decode_reply(&bounded(&reply_path)?, Some(&command))?;
        if reply.request_id != command.request_id || reply.operation != command.operation {
            return Err(ApiError::invalid(
                "Native worker reply belongs to another request",
            ));
        }
        let body = reply
            .payload
            .as_ref()
            .and_then(|v| v.get("native_worker_result"));
        let retained_result = native_root
            .map(|p| p.join("native-result.json"))
            .filter(|p| p.is_file())
            .map(|p| -> Result<Value, ApiError> {
                let v: Value = serde_json::from_slice(&bounded(&p)?)?;
                if v["command"] != serde_json::to_value(&command)? {
                    return Err(ApiError::invalid(
                        "Native result belongs to another command",
                    ));
                }
                Ok(v)
            })
            .transpose()?;
        let native_cleanup =
            if matches!(command.operation, Operation::Capabilities | Operation::Plan) {
                true
            } else {
                retained_result
                    .as_ref()
                    .and_then(|v| v.pointer("/cleanup/cleanup_verified"))
                    .and_then(Value::as_bool)
                    == Some(true)
                    || body
                        .and_then(|v| {
                            v.pointer(if recovery {
                                "/retained_operation/cleanup/cleanup_verified"
                            } else {
                                "/cleanup/cleanup_verified"
                            })
                        })
                        .and_then(Value::as_bool)
                        == Some(true)
            };
        let (saved_extraction, output_admission_error) = if let Some(input) = &self.extraction {
            match retained_result
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Native saved extraction result absent"))
                .and_then(|native| super::saved_caller::admit(input, native))
            {
                Ok(mut admitted) => {
                    admitted["operation"] = json!(if recovery {
                        "recover_saved"
                    } else {
                        "extract_saved"
                    });
                    admitted["native_extraction_performed_in_this_request"] = json!(!recovery);
                    admitted["reopened_saved_outputs"] = json!(recovery);
                    admitted["wire_operation"] = json!(command.operation);
                    (Some(admitted), None)
                }
                Err(error) => (None, Some(error)),
            }
        } else if let Some(input) = &self.network_extraction {
            match retained_result
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Native network result absent"))
                .and_then(|native| {
                    super::network_export::admit(input, native).map_err(ApiError::invalid)
                }) {
                Ok(mut admitted) => {
                    admitted["native_extraction_performed_in_this_request"] = json!(!recovery);
                    admitted["reopened_saved_outputs"] = json!(recovery);
                    (Some(admitted), None)
                }
                Err(error) => (None, Some(error)),
            }
        } else if let Some(input) = &self.grid_extraction {
            match retained_result
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Native Cartesian result absent"))
                .and_then(|native| {
                    super::grid_fields::admit(input, native).map_err(ApiError::invalid)
                }) {
                Ok(mut admitted) => {
                    admitted["native_extraction_performed_in_this_request"] = json!(!recovery);
                    admitted["reopened_saved_outputs"] = json!(recovery);
                    (Some(admitted), None)
                }
                Err(error) => (None, Some(error)),
            }
        } else if let Some(input) = &self.far_field_extraction {
            match retained_result
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Native directivity result absent"))
                .and_then(|native| {
                    super::far_field::admit(input, native).map_err(ApiError::invalid)
                }) {
                Ok(mut admitted) => {
                    admitted["native_extraction_performed_in_this_request"] = json!(!recovery);
                    admitted["reopened_saved_outputs"] = json!(recovery);
                    (Some(admitted), None)
                }
                Err(error) => (None, Some(error)),
            }
        } else if let Some(input) = &self.canonical_extraction {
            match retained_result
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Native canonical output result absent"))
                .and_then(|native| {
                    super::canonical_outputs::admit(input, native).map_err(ApiError::invalid)
                }) {
                Ok(mut admitted) => {
                    admitted["native_extraction_performed_in_this_request"] = json!(!recovery);
                    admitted["reopened_saved_outputs"] = json!(recovery);
                    (Some(admitted), None)
                }
                Err(error) => (None, Some(error)),
            }
        } else if let Some(input) = &self.power_extraction {
            match retained_result
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Native power result absent"))
                .and_then(|native| {
                    super::power_extract::admit(input, native).map_err(ApiError::invalid)
                }) {
                Ok(mut admitted) => {
                    admitted["native_extraction_performed_in_this_request"] = json!(!recovery);
                    admitted["reopened_saved_outputs"] = json!(recovery);
                    (Some(admitted), None)
                }
                Err(error) => (None, Some(error)),
            }
        } else if let Some(input) = &self.fresh {
            match retained_result
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Fresh native result absent"))
                .and_then(|native| super::fresh::admit(input, &command, native))
            {
                Ok(mut admitted) => {
                    admitted["fresh_solve_performed_in_this_request"] = json!(!recovery);
                    (Some(admitted), None)
                }
                Err(error) => (None, Some(error)),
            }
        } else {
            (None, None)
        };
        let receipt = ApiReceipt {
            schema: "metaclaw.hfss.native-cli-receipt/1".into(),
            backend: "rust_native".into(),
            succeeded: reply.succeeded()
                && worker.output_policy_verified
                && worker.exit_code == Some(0)
                && worker.cleanup.worker_reaped
                && native_cleanup
                && output_admission_error.is_none(),
            python_calls: 0,
            native_analysis_requested: command.operation == Operation::SolveFresh && !recovery,
            session_root: self.session_root,
            reply,
            worker,
            native_cleanup_verified: native_cleanup,
            native_result: retained_result,
            fallback_performed: false,
            saved_extraction,
            output_admission_error,
            api_operation: self.api_operation.into(),
        };
        atomic_json_new(
            &receipt.session_root.join("native-cli-receipt.json"),
            &receipt,
        )?;
        Ok(receipt)
    }
}
