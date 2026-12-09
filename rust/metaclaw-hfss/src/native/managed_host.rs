//! Native replacement for the managed design caller/result projection.
//! Uses the shared durable session exactly once; no Python callback, implicit
//! fallback, extra solve, or success inferred from a report file's presence.
use super::{
    fresh,
    session::{SavedOperation, SavedOutcome, SavedStarted},
};
use crate::{HfssClient, NativeStatus, Operation};
use metaclaw_contracts::ApiError;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Plan,
    SolveFresh,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub stage: Stage,
    /// Bound by the caller as well as the owned input, so counter/readback
    /// checks never guess an owner from the returned answer.
    pub solve_id: String,
    /// Exact owned input already durably written by the production caller.
    pub input_file: PathBuf,
    #[serde(default)]
    pub authorize_analyze: bool,
}
impl Request {
    pub fn input(&self) -> Result<fresh::Request, ApiError> {
        if !self.input_file.is_absolute() {
            return Err(ApiError::invalid(
                "Managed design requires an absolute owned input",
            ));
        }
        super::reject_links(&self.input_file).map_err(ApiError::invalid)?;
        let mut bytes = Vec::new();
        fs::File::open(&self.input_file)?
            .take(1024 * 1024 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > 1024 * 1024 {
            return Err(ApiError::invalid("Managed input exceeds 1 MiB"));
        }
        let input: fresh::Request = serde_json::from_slice(&bytes)?;
        input.validate().map_err(ApiError::invalid)?;
        if self.solve_id != input.solve_id {
            return Err(ApiError::invalid(
                "Managed solve identity differs from owned input",
            ));
        }
        if self.stage == Stage::Plan && self.authorize_analyze {
            return Err(ApiError::invalid(
                "A managed Plan cannot grant Analyze authorization",
            ));
        }
        if self.stage == Stage::SolveFresh && !self.authorize_analyze {
            return Err(ApiError::invalid(
                "Managed fresh solve requires explicit Analyze authorization",
            ));
        }
        Ok(input)
    }
}

/// The coordinator must explicitly close its shared session after this returns,
/// including an error. It persists both this projection and the original reply.
pub fn run_managed(
    client: &mut HfssClient<super::session::NativeSession>,
    operation_key: &str,
    request: &Request,
    permit_native_prepare: bool,
    external_cancel: Option<&Path>,
) -> Result<(SavedOutcome, Value), ApiError> {
    let input = request.input()?;
    let operation = match request.stage {
        Stage::Plan => SavedOperation::Plan {
            payload_file: request.input_file.clone(),
        },
        Stage::SolveFresh => SavedOperation::SolveFresh {
            request: input.clone(),
            authorize_analyze: true,
        },
    };
    let outcome = match client.start(operation_key, operation, permit_native_prepare)? {
        SavedStarted::Replayed(value) => *value,
        SavedStarted::Running(value) => match external_cancel {
            Some(path) => value.wait_with_external_cancel(path)?,
            None => value.wait()?,
        },
    };
    let result = result_from_run(request, &input, &outcome)?;
    Ok((outcome, result))
}

/// Port of design_campaign.result_from_run's evidence distinctions. Every fresh
/// output is independently reopened through the native admission contract;
/// replay retains the original solve owner but never counts another solve.
pub fn result_from_run(
    request: &Request,
    input: &fresh::Request,
    outcome: &SavedOutcome,
) -> Result<Value, ApiError> {
    if request.solve_id != input.solve_id { return Err(ApiError::invalid("Managed projection solve identity differs")); }
    let api = &outcome.receipt;
    let expected = match request.stage {
        Stage::Plan => Operation::Plan,
        Stage::SolveFresh => Operation::SolveFresh,
    };
    if api.reply.operation != expected || api.python_calls != 0 || api.fallback_performed {
        return Err(ApiError::invalid(
            "Managed result does not belong to the selected native operation",
        ));
    }
    // Preserve the original caller's relative-path artifact map. Absolute
    // native API records remain in hfss_api_reply, never silently remapped to
    // another run or selected by basename.
    let mut artifacts = serde_json::Map::new();
    for artifact in &api.reply.artifacts {
        let path = Path::new(&artifact.path)
            .strip_prefix(input.root())
            .map_err(|_| ApiError::invalid("Managed artifact escaped its physical run owner"))?;
        if path
            .components()
            .any(|part| !matches!(part, std::path::Component::Normal(_)))
        {
            return Err(ApiError::invalid(
                "Managed artifact path is not a strict owned relative path",
            ));
        }
        let key = path
            .to_str()
            .ok_or_else(|| ApiError::invalid("Managed artifact path is not UTF-8"))?
            .replace('\\', "/");
        if key.is_empty()
            || artifacts
                .insert(
                    key,
                    json!({"sha256":artifact.sha256,"size_bytes":artifact.size_bytes}),
                )
                .is_some()
        {
            return Err(ApiError::invalid(
                "Managed artifact ownership is empty or duplicated",
            ));
        }
    }
    let mut result = json!({"schema":"metaclaw.hfss-simir-result/1","engine":"hfss_simir","backend":"rust_native_session",
        "success":false,"stage":"native_failed","message":"Native operation did not establish complete output admission",
        "run_dir":input.root(),"execution_id":input.solve_id,"operational_completion_observed":false,
        "artifact_integrity_observed":false,"solver_execution_verified":false,"retained_solution_export_verified":false,
        "convergence_verified":false,"scientific_validation_verified":false,"execution_kind":"not_run",
        "fresh_solve_count":0,"replayed":outcome.replayed,"reconciled":outcome.reconciled,
        "paths":{"simir_input":request.input_file,"native_report":input.root().join("native-result.json")},
        "artifact_evidence":artifacts,"hfss_api_reply":api.reply,"host_execution":api.worker,
        "native_cleanup_verified":api.native_cleanup_verified,"antenna_rf":null,"production_exports":null,
        "python_calls":0,"fallback_performed":false});
    if !api.succeeded || !api.native_cleanup_verified || !api.reply.succeeded() {
        result["message"] = json!(
            api.reply
                .error
                .as_ref()
                .map(|e| e.message.as_str())
                .unwrap_or("Native operation or cleanup not verified")
        );
        result["execution_kind"] = json!(match api.reply.native_status {
            NativeStatus::Unknown => "unknown",
            NativeStatus::Cancelled => "cancelled",
            _ => "failed",
        });
        return Ok(result);
    }
    let payload = api
        .reply
        .payload
        .as_ref()
        .ok_or_else(|| ApiError::invalid("Managed output payload absent"))?;
    let native = &payload["native_worker_result"];
    if request.stage == Stage::Plan {
        if api.reply.native_status != NativeStatus::NotRun
            || native["fresh_plan"] != json!(input.plan().map_err(ApiError::invalid)?)
        {
            return Err(ApiError::invalid(
                "Managed preflight differs from its exact physical/output request",
            ));
        }
        result["success"] = json!(true);
        result["stage"] = json!("bound_preflight_verified");
        result["message"] =
            json!("Complete original output plan validated; no native simulation performed");
        result["plan"] = native["fresh_plan"].clone();
        return Ok(result);
    }
    let command: crate::Command = serde_json::from_value(native["command"].clone())?;
    if !api.reply.answers(&command)
        || api.reply.solve_id.as_deref() != Some(input.solve_id.as_str())
    {
        return Err(ApiError::invalid(
            "Managed scientific outputs belong to a different command or solve",
        ));
    }
    let admission = fresh::admit(input, &command, native)?;
    if api.reply.native_status != NativeStatus::Completed {
        return Err(ApiError::invalid(
            "Managed fresh result is not a completed native operation",
        ));
    }
    let fresh = !outcome.replayed && !outcome.reconciled;
    result["success"] = json!(true);
    result["stage"] = json!("complete_required_outputs");
    result["message"] = json!(
        "Native required outputs and process release verified; convergence and scientific validation remain separate"
    );
    result["operational_completion_observed"] = json!(true);
    result["artifact_integrity_observed"] = json!(true);
    result["solver_execution_verified"] = json!(true);
    result["execution_kind"] = json!(if fresh {
        "fresh_solve"
    } else {
        "saved_result_replay"
    });
    result["fresh_solve_count"] = json!(u32::from(fresh));
    result["native_report"] = native.clone();
    result["output_admission"] = admission;
    result["production_exports"] = json!({"schema":"metaclaw.hfss.native-production-outputs/1",
        "owner_solve_id":input.solve_id,"output_scope":input.output_scope,"all_declared_outputs":true,
        "outputs":native["readback"]["fresh_outputs"]["outputs"],"role":fresh::ROLE});
    Ok(result)
}
