//! Shared packaged coordinator for the existing schema-3 HFSS caller.
//! The CLI and installed service use one typed request, ledger and close path.
//! No implicit Python fallback. Fresh solving requires its own explicit flag;
//! ordinary native preparation permission does not grant Analyze permission.
use crate::HfssClient;
use metaclaw_contracts::ApiError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

pub const REQUEST_SCHEMA: &str = "metaclaw.hfss.cli-request/3";
pub const RECEIPT_SCHEMA: &str = "metaclaw.hfss.native-session-cli-receipt/1";
pub fn parse(raw: &[u8]) -> Result<Request, ApiError> {
    if raw.len() > 1024 * 1024 {
        return Err(ApiError::invalid("HFSS coordinator request exceeds 1 MiB"));
    }
    let request: Request = serde_json::from_slice(raw)?;
    if request.schema != REQUEST_SCHEMA || request.backend != "rust_native_session" {
        return Err(ApiError::invalid(
            "Explicit schema-3 Rust native coordinator required",
        ));
    }
    Ok(request)
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub backend: String,
    pub native_worker: PathBuf,
    pub session_root: PathBuf,
    #[serde(default)]
    pub resume: bool,
    #[serde(default)]
    pub permit_native_prepare: bool,
    pub operation: SessionOperation,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SessionOperation {
    ReadUnitCellRetained {
        operation_key: String,
        root: PathBuf,
        #[serde(default)]
        run_id: Option<String>,
        #[serde(default)]
        r2_floor_db: Option<f64>,
    },
    ReadDesignS11 {
        operation_key: String,
    },
    BuildUnitCell {
        operation_key: String,
        request: super::design_builder::Request,
    },
    PlanGenericGeometry {
        operation_key: String,
        request: super::generic_geometry::Request,
    },
    ClassifyReuse {
        operation_key: String,
        request: super::reuse::Request,
    },
    PlanUnitSources {
        operation_key: String,
        request: super::unit_sources::Request,
    },
    RunManaged {
        operation_key: String,
        request: super::managed_host::Request,
    },
    Execute {
        operation_key: String,
        operation: crate::native::session::SavedOperation,
    },
    Reconcile {
        operation_key: String,
    },
    Replay {
        operation_key: String,
    },
    ReadNetwork {
        operation_key: String,
        request: crate::native::touchstone::ReadRequest,
    },
    ReadIndependentPower {
        operation_key: String,
        request: crate::native::power_replay::Request,
    },
    ReadResourceProfile {
        operation_key: String,
        request: crate::native::resources::ReadRequest,
    },
    SelectProduction {
        operation_key: String,
        request: crate::native::selection::RetainedRequest,
    },
    PlanRficSources {
        operation_key: String,
        request: crate::native::rfic_sources::Request,
    },
    Close,
}

#[derive(Debug, Serialize)]
pub struct Receipt {
    pub schema: &'static str,
    pub backend: &'static str,
    pub succeeded: bool,
    pub operation: Value,
    pub session_root: PathBuf,
    pub outcome: Option<crate::native::session::SavedOutcome>,
    pub saved_network: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub independent_power: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_profile: Option<Value>,
    pub production_selection: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub design_result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rfic_source_plan: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_projection: Option<Value>,
    pub operation_error: Option<ApiError>,
    pub close: Option<crate::native::session::NativeClose>,
    pub close_error: Option<ApiError>,
    pub cli_internal_wall_through_close_s: f64,
    pub python_calls: u32,
    pub native_analysis_requested: bool,
    pub fallback_performed: bool,
}

pub fn execute(request: Request, external_cancel: Option<&Path>) -> Result<Receipt, ApiError> {
    let started = Instant::now();
    if request.schema != "metaclaw.hfss.cli-request/3" || request.backend != "rust_native_session" {
        return Err(ApiError::invalid(
            "Explicit rust_native_session backend required",
        ));
    }
    let operation = serde_json::to_value(&request.operation)?;
    let config = crate::native::session::Config {
        native_worker: request.native_worker,
        session_root: request.session_root.clone(),
    };
    let mut client = if request.resume {
        HfssClient::resume_native(config)?
    } else {
        HfssClient::open_native(config)?
    };
    let mut saved_network = None;
    let mut independent_power = None;
    let mut resource_profile = None;
    let mut production_selection = None;
    let mut rfic_source_plan = None;
    let mut design_result = None;
    let mut source_projection = None;
    let result = match request.operation {
        SessionOperation::ReadUnitCellRetained {
            operation_key,
            root,
            run_id,
            r2_floor_db,
        } => client
            .read_unit_cell_retained(&operation_key, &root, run_id.as_deref(), r2_floor_db)
            .map(|v| {
                source_projection = Some(v);
                None
            }),
        SessionOperation::ReadDesignS11 { operation_key } => {
            client.replay(&operation_key).and_then(|outcome| {
                source_projection = Some(super::design_trace::from_verified(&outcome)?);
                Ok(Some(outcome))
            })
        }
        SessionOperation::BuildUnitCell {
            operation_key,
            request,
        } => client.build_unit_cell(&operation_key, request).map(|v| {
            source_projection = Some(v);
            None
        }),
        SessionOperation::PlanGenericGeometry {
            operation_key,
            request,
        } => client
            .plan_generic_geometry(&operation_key, request)
            .map(|v| {
                source_projection = Some(v);
                None
            }),
        SessionOperation::ClassifyReuse {
            operation_key,
            request,
        } => client.classify_reuse(&operation_key, request).map(|v| {
            source_projection = Some(v);
            None
        }),
        SessionOperation::PlanUnitSources {
            operation_key,
            request,
        } => client.plan_unit_sources(&operation_key, request).map(|v| {
            source_projection = Some(v);
            None
        }),
        SessionOperation::RunManaged {
            operation_key,
            request: managed,
        } => super::managed_host::run_managed(
            &mut client,
            &operation_key,
            &managed,
            request.permit_native_prepare,
            external_cancel,
        )
        .map(|(outcome, result)| {
            design_result = Some(result);
            Some(outcome)
        }),
        SessionOperation::Execute {
            operation_key,
            operation,
        } => match client.start(&operation_key, operation, request.permit_native_prepare) {
            Ok(crate::native::session::SavedStarted::Replayed(v)) => Ok(Some(*v)),
            Ok(crate::native::session::SavedStarted::Running(v)) => match external_cancel {
                Some(path) => v.wait_with_external_cancel(path).map(Some),
                None => v.wait().map(Some),
            },
            Err(error) => Err(error),
        },
        SessionOperation::Reconcile { operation_key } => client.reconcile(&operation_key).map(Some),
        SessionOperation::Replay { operation_key } => client.replay(&operation_key).map(Some),
        SessionOperation::ReadNetwork {
            operation_key,
            request,
        } => client.read_network(&operation_key, request).map(|v| {
            saved_network = Some(v);
            None
        }),
        SessionOperation::ReadIndependentPower {
            operation_key,
            request,
        } => client
            .read_independent_power(&operation_key, request)
            .map(|v| {
                independent_power = Some(v);
                None
            }),
        SessionOperation::SelectProduction {
            operation_key,
            request,
        } => client.select_production(&operation_key, request).map(|v| {
            production_selection = Some(v);
            None
        }),
        SessionOperation::ReadResourceProfile {
            operation_key,
            request,
        } => client
            .read_resource_profile(&operation_key, request)
            .map(|v| {
                resource_profile = Some(v);
                None
            }),
        SessionOperation::PlanRficSources {
            operation_key,
            request,
        } => client.plan_rfic_sources(&operation_key, request).map(|v| {
            rfic_source_plan = Some(v);
            None
        }),
        SessionOperation::Close => Ok(None),
    };
    let close = client.close();
    let (outcome, operation_error) = match result {
        Ok(r) => (r, None),
        Err(e) => (None, Some(e)),
    };
    let (close, close_error) = match close {
        Ok(r) => (Some(r), None),
        Err(e) => (None, Some(e)),
    };
    if let Some(result) = design_result.as_mut() {
        result["session_close"] = serde_json::to_value(&close)?;
        if !close
            .as_ref()
            .is_some_and(|r| r.workers_reaped && r.cleanup_verified)
        {
            result["success"] = Value::Bool(false);
            result["operational_completion_observed"] = Value::Bool(false);
            result["stage"] = Value::String("cleanup_unverified".into());
        }
    }
    let native_analysis_requested = outcome
        .as_ref()
        .is_some_and(|o| !o.replayed && !o.reconciled && o.receipt.native_analysis_requested);
    let receipt = Receipt {
        schema: "metaclaw.hfss.native-session-cli-receipt/1",
        backend: "rust_native_session",
        succeeded: operation_error.is_none()
            && outcome.as_ref().is_none_or(|r| r.receipt.succeeded)
            && close
                .as_ref()
                .is_some_and(|r| r.workers_reaped && r.cleanup_verified),
        operation,
        session_root: request.session_root,
        outcome,
        saved_network,
        independent_power,
        resource_profile,
        production_selection,
        design_result,
        rfic_source_plan,
        source_projection,
        operation_error,
        close,
        close_error,
        cli_internal_wall_through_close_s: started.elapsed().as_secs_f64(),
        python_calls: 0,
        native_analysis_requested,
        fallback_performed: false,
    };
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| ApiError::invalid(e.to_string()))?
        .as_nanos();
    metaclaw_runtime::atomic_json_new(
        &receipt.session_root.join(format!("cli-{stamp}.json")),
        &receipt,
    )?;
    Ok(receipt)
}
