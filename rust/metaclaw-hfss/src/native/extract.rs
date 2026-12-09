//! Canonical ExtractionOnly replies for the explicitly selected native output
//! schema. This never relabels an old Inspect command or a retained solution as
//! a fresh solve, and does not impersonate the legacy antenna YAML schema.
use super::{retained::Inspection, saved_caller};
use crate::{ArtifactRecord, Command, NativeStatus, Operation, Reply};
use metaclaw_contracts::ApiError;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{io::Read, path::Path};

pub const SCHEMA: &str = "metaclaw.hfss.native-extraction/1";
pub const ROLE: &str = "production_native_saved_outputs";
pub const NETWORK_SCHEMA: &str = "metaclaw.hfss.native-extraction/2";
pub const NETWORK_ROLE: &str = "production_native_saved_network";
pub const GRID_SCHEMA: &str = "metaclaw.hfss.native-extraction/3";
pub const GRID_ROLE: &str = "production_native_saved_complex_grid";
pub const FAR_FIELD_SCHEMA: &str = "metaclaw.hfss.native-extraction/4";
pub const POWER_SCHEMA: &str = "metaclaw.hfss.native-extraction/5";
pub const POWER_ROLE: &str = "production_native_saved_finite_power";
pub const CANONICAL_SCHEMA: &str = "metaclaw.hfss.native-extraction/6";
pub const CANONICAL_ROLE: &str = "production_native_saved_canonical_network";
pub const FAR_FIELD_ROLE: &str = "production_native_saved_directivity";

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub inspection: Inspection,
}

impl Request {
    pub fn canonical_network(&self) -> bool {
        self.schema == CANONICAL_SCHEMA
    }
    pub fn power_bundle(&self) -> bool {
        self.schema == POWER_SCHEMA
    }
    pub fn far_field_only(&self) -> bool {
        self.schema == FAR_FIELD_SCHEMA
    }
    pub fn grid_only(&self) -> bool {
        self.schema == GRID_SCHEMA
    }
    pub fn network_only(&self) -> bool {
        self.schema == NETWORK_SCHEMA
    }
    pub fn role(&self) -> &'static str {
        if self.canonical_network() {
            CANONICAL_ROLE
        } else if self.power_bundle() {
            POWER_ROLE
        } else if self.far_field_only() {
            FAR_FIELD_ROLE
        } else if self.grid_only() {
            GRID_ROLE
        } else if self.network_only() {
            NETWORK_ROLE
        } else {
            ROLE
        }
    }
    pub fn original_solve_id(&self) -> Result<&str, String> {
        if self.canonical_network() {
            self.inspection
                .canonical_outputs
                .as_ref()
                .map(|v| v.original_solve_id.as_str())
        } else if self.power_bundle() {
            self.inspection
                .power_outputs
                .as_ref()
                .map(|v| v.network.original_solve_id.as_str())
        } else if self.far_field_only() {
            self.inspection
                .far_field_outputs
                .as_ref()
                .map(|v| v.original_solve_id.as_str())
        } else if self.grid_only() {
            self.inspection
                .grid_outputs
                .as_ref()
                .map(|v| v.request.original_solve_id.as_str())
        } else if self.network_only() {
            self.inspection
                .network_outputs
                .as_ref()
                .map(|v| v.original_solve_id.as_str())
        } else {
            self.inspection
                .saved_outputs
                .as_ref()
                .map(|v| v.original_run_id.as_str())
        }
        .ok_or("Declared extraction output/solve identity absent".into())
    }
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(
            self.schema.as_str(),
            SCHEMA
                | NETWORK_SCHEMA
                | GRID_SCHEMA
                | FAR_FIELD_SCHEMA
                | POWER_SCHEMA
                | CANONICAL_SCHEMA
        ) {
            return Err("Native extraction schema differs".into());
        }
        if self.canonical_network() {
            self.inspection.validate()?;
            if self.inspection.canonical_outputs.is_none() {
                return Err(
                    "Schema-6 requires complete canonical network and named S11 outputs".into(),
                );
            }
        } else if self.power_bundle() {
            self.inspection.validate()?;
            if self.inspection.power_outputs.is_none() {
                return Err("Schema-5 extraction requires explicit network and independent finite-material powers".into());
            }
        } else if self.far_field_only() {
            self.inspection.validate()?;
            if self.inspection.far_field_outputs.is_none() {
                return Err(
                    "Schema-4 extraction requires explicit isolated directivity output".into(),
                );
            }
        } else if self.grid_only() {
            self.inspection.validate()?;
            if self.inspection.grid_outputs.is_none()
                || self.inspection.network_outputs.is_some()
                || self.inspection.saved_outputs.is_some()
            {
                return Err(
                    "Schema-3 extraction requires explicit isolated complex-grid outputs".into(),
                );
            }
        } else if self.network_only() {
            self.inspection.validate()?;
            if self.inspection.network_outputs.is_none() || self.inspection.saved_outputs.is_some()
            {
                return Err("Schema-2 extraction requires explicit network-only outputs".into());
            }
        } else {
            saved_caller::require_complete(&self.inspection).map_err(|e| e.message)?;
        }
        if !crate::protocol::is_identifier(self.original_solve_id()?) {
            return Err("Canonical extraction needs a bounded original solve identifier".into());
        }
        Ok(())
    }

    /// These are the native source/output declarations, not the old Python
    /// SimIR plan's serialization. The backend and binding schema are explicit.
    pub fn bindings(&self) -> Result<(String, String), ApiError> {
        self.validate().map_err(ApiError::invalid)?;
        if self.canonical_network() {
            let source = json!({"schema":"metaclaw.hfss.canonical-design-source/1","source_project":self.inspection.source_project,"design":self.inspection.design_name,"solution_type":self.inspection.expected_solution_type,"units":self.inspection.expected_units,"output":self.inspection.canonical_outputs});
            let scope = json!({"schema":CANONICAL_SCHEMA,"output_scope":"all_declared_canonical_network_outputs","output_request":self.inspection.canonical_outputs,"production_role":CANONICAL_ROLE});
            return Ok((
                crate::session::sha256_hex(&serde_json::to_vec(&source)?),
                crate::session::sha256_hex(&serde_json::to_vec(&scope)?),
            ));
        }
        if self.power_bundle() {
            let source = json!({"schema":"metaclaw.hfss.native-finite-power-source/1","source_project":self.inspection.source_project,"design":self.inspection.design_name,"solution_type":self.inspection.expected_solution_type,"units":self.inspection.expected_units,"output":self.inspection.power_outputs});
            let scope = json!({"schema":POWER_SCHEMA,"output_scope":"network_and_finite_material_power","output_request":self.inspection.power_outputs,"production_role":POWER_ROLE,"complete_physical_outputs":false});
            return Ok((
                crate::session::sha256_hex(&serde_json::to_vec(&source)?),
                crate::session::sha256_hex(&serde_json::to_vec(&scope)?),
            ));
        }
        if self.far_field_only() {
            let source = json!({"schema":"metaclaw.hfss.native-directivity-source/1","source_project":self.inspection.source_project,"design":self.inspection.design_name,"solution_type":self.inspection.expected_solution_type,"units":self.inspection.expected_units,"expected_scene":self.inspection.expected_scene,"output":self.inspection.far_field_outputs});
            let scope = json!({"schema":FAR_FIELD_SCHEMA,"output_scope":"far_field_directivity_only","output_request":self.inspection.far_field_outputs,"production_role":FAR_FIELD_ROLE,"complete_physical_outputs":false});
            return Ok((
                crate::session::sha256_hex(&serde_json::to_vec(&source)?),
                crate::session::sha256_hex(&serde_json::to_vec(&scope)?),
            ));
        }
        if self.grid_only() {
            let source = json!({"schema":"metaclaw.hfss.native-grid-source/1","source_project":self.inspection.source_project,"design":self.inspection.design_name,"solution_type":self.inspection.expected_solution_type,"units":self.inspection.expected_units,"expected_scene":self.inspection.expected_scene,"output":self.inspection.grid_outputs});
            let scope = json!({"schema":GRID_SCHEMA,"output_scope":"complex_eh_grid_only","output_request":self.inspection.grid_outputs,"production_role":GRID_ROLE,"complete_physical_outputs":false});
            return Ok((
                crate::session::sha256_hex(&serde_json::to_vec(&source)?),
                crate::session::sha256_hex(&serde_json::to_vec(&scope)?),
            ));
        }
        if self.network_only() {
            let source = json!({"schema":"metaclaw.hfss.native-network-source/1",
                "source_project":self.inspection.source_project,"design":self.inspection.design_name,
                "solution_type":self.inspection.expected_solution_type,"units":self.inspection.expected_units,
                "expected_scene":self.inspection.expected_scene,"output":self.inspection.network_outputs});
            let scope = json!({"schema":NETWORK_SCHEMA,"output_scope":"network_only",
                "output_request":self.inspection.network_outputs,"production_role":NETWORK_ROLE,
                "complete_physical_outputs":false});
            return Ok((
                crate::session::sha256_hex(&serde_json::to_vec(&source)?),
                crate::session::sha256_hex(&serde_json::to_vec(&scope)?),
            ));
        }
        let o = self.inspection.saved_outputs.as_ref().expect("validated");
        let source = json!({"schema":"metaclaw.hfss.native-extract-source/1",
            "source_project":self.inspection.source_project,
            "design":self.inspection.design_name,"solution":o.solution,
            "original_solve_id":o.original_run_id,"frequency_hz":o.frequency_hz,
            "port":"P1:1","incident_power_w":1.0,"phase_deg":0.0});
        let scope = json!({"schema":"metaclaw.hfss.native-extract-output/1",
            "output_request":o,"production_role":ROLE,
            "primary_schema":"metaclaw.hfss.rust-saved-output/1"});
        Ok((
            crate::session::sha256_hex(&serde_json::to_vec(&source)?),
            crate::session::sha256_hex(&serde_json::to_vec(&scope)?),
        ))
    }

    pub fn bind(&self, command: &mut Command) -> Result<(), ApiError> {
        let (source, scope) = self.bindings()?;
        command.expected_source_sha256 = Some(source);
        command.output_scope_sha256 = Some(scope);
        Ok(())
    }

    pub fn check_command(&self, command: &Command) -> Result<(), ApiError> {
        command.validate()?;
        let (source, scope) = self.bindings()?;
        if command.operation != Operation::Extract
            || command.expected_source_sha256.as_ref() != Some(&source)
            || command.output_scope_sha256.as_ref() != Some(&scope)
            || command.expected_model_sha256.is_some()
            || !crate::protocol::is_identifier(&format!(
                "extract-{}-{}",
                command.session_id, command.operation_key
            ))
        {
            return Err(ApiError::invalid(
                "Native extraction source/output command binding differs",
            ));
        }
        Ok(())
    }
}

/// Shared client admission. Old ExtractSaved stays complete-output only;
/// canonical Extract explicitly selects either schema's required outputs.
pub fn require_scope(input: &super::Request, canonical: bool) -> Result<(), ApiError> {
    match (input, canonical) {
        (super::Request::Extract(r), true) => r.validate().map_err(ApiError::invalid),
        (super::Request::Inspect(r), false) => saved_caller::require_complete(r),
        _ => Err(ApiError::invalid(
            "Requested extraction API and typed payload differ",
        )),
    }
}

fn artifact(role: &str, path: &Path) -> Result<ArtifactRecord, ApiError> {
    super::reject_links(path).map_err(ApiError::invalid)?;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err(ApiError::invalid(
            "Native extraction artifact exceeds 16 MiB",
        ));
    }
    // Required by the existing product protocol, not an additional audit gate.
    Ok(ArtifactRecord {
        role: role.into(),
        path: path.to_string_lossy().into_owned(),
        sha256: crate::session::sha256_hex(&bytes),
        size_bytes: bytes.len() as u64,
    })
}

pub fn reply(request: &Request, command: &Command, payload: Value) -> Result<Reply, ApiError> {
    request.check_command(command)?;
    let recovery = payload.get("retained_operation").is_some();
    let native = payload.get("retained_operation").unwrap_or(&payload);
    if native["command"] != serde_json::to_value(command)?
        || native["python_calls"] != 0
        || native["pyaedt_calls"] != 0
        || native["cleanup"]["cleanup_verified"] != true
        || native["cleanup"]["vendor_quit_acknowledged"] != true
        || native["cleanup"]["owned_process_tree"]["active_job_processes"] != 0
        || native["cleanup"]["owned_process_tree"]["forced_owned_job_termination"] != false
        || (recovery
            && (payload["recovery_native_calls"] != 0
                || payload["recovery_did_not_launch"] != true))
    {
        return Err(ApiError::invalid(
            "Canonical extraction lacks exact native command and closed-owner evidence",
        ));
    }
    let mut admitted = if request.canonical_network() {
        super::canonical_outputs::admit(&request.inspection, native).map_err(ApiError::invalid)?
    } else if request.power_bundle() {
        super::power_extract::admit(&request.inspection, native).map_err(ApiError::invalid)?
    } else if request.far_field_only() {
        super::far_field::admit(&request.inspection, native).map_err(ApiError::invalid)?
    } else if request.grid_only() {
        super::grid_fields::admit(&request.inspection, native).map_err(ApiError::invalid)?
    } else if request.network_only() {
        super::network_export::admit(&request.inspection, native).map_err(ApiError::invalid)?
    } else {
        saved_caller::admit(&request.inspection, native)?
    };
    admitted["wire_operation"] = json!("extract");
    admitted["operation"] = json!(if recovery {
        "recover_extract"
    } else {
        "extract"
    });
    let out = request.inspection.run_root.join("exports");
    let grid_plan = request
        .inspection
        .grid_outputs
        .as_ref()
        .map(|v| v.validate())
        .transpose()
        .map_err(ApiError::invalid)?;
    let grid_names = grid_plan
        .as_ref()
        .map(|p| super::grid_fields::CHANNELS.map(|c| format!("{}_{}.fld", p.output_prefix, c)));
    let grid_roles = super::grid_fields::CHANNELS.map(|c| format!("native_field_{c}"));
    let far_field_name = request
        .inspection
        .far_field_outputs
        .as_ref()
        .map(|v| v.plan().map(|p| format!("{}.csv", p.report_name)))
        .transpose()
        .map_err(ApiError::invalid)?;
    let canonical_files = request
        .inspection
        .canonical_outputs
        .as_ref()
        .map(super::canonical_outputs::files)
        .transpose()
        .map_err(ApiError::invalid)?;
    let files = if request.canonical_network() {
        canonical_files
            .as_ref()
            .expect("validated")
            .iter()
            .map(|(r, f)| (r.as_str(), f.as_str()))
            .collect()
    } else if request.power_bundle() {
        vec![
            (NETWORK_ROLE, "NETWORK_EXPORT.json"),
            (
                "native_s",
                request
                    .inspection
                    .power_outputs
                    .as_ref()
                    .expect("validated")
                    .network
                    .output_file
                    .as_str(),
            ),
            ("source_before", "SOURCE_BEFORE.json"),
            ("source_after", "SOURCE_AFTER.json"),
        ]
    } else if request.far_field_only() {
        vec![
            (FAR_FIELD_ROLE, "FAR_FIELD_EXPORT.json"),
            (
                "native_directivity",
                far_field_name.as_deref().expect("validated"),
            ),
            ("source_before", "SOURCE_BEFORE.json"),
            ("source_after", "SOURCE_AFTER.json"),
        ]
    } else if request.grid_only() {
        let mut files = vec![
            (GRID_ROLE, "GRID_EXPORT.json"),
            ("complex_fields", "field-values.f64le"),
            ("source_before", "SOURCE_BEFORE.json"),
            ("source_after", "SOURCE_AFTER.json"),
        ];
        files.extend(
            grid_roles
                .iter()
                .zip(grid_names.as_ref().expect("validated"))
                .map(|(role, file)| (role.as_str(), file.as_str())),
        );
        files
    } else if request.network_only() {
        vec![
            (NETWORK_ROLE, "NETWORK_EXPORT.json"),
            (
                "native_s",
                request
                    .inspection
                    .network_outputs
                    .as_ref()
                    .expect("validated")
                    .output_file
                    .as_str(),
            ),
            ("source_before", "SOURCE_BEFORE.json"),
            ("source_after", "SOURCE_AFTER.json"),
        ]
    } else {
        vec![
            (ROLE, "SAVED_OUTPUTS.json"),
            ("complex_fields", "field-samples.json"),
            ("native_s", "network.s1p"),
            ("native_z", "native-impedance.tab"),
        ]
    };
    let mut artifacts = files
        .into_iter()
        .map(|(role, file)| artifact(role, &out.join(file)))
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(output) = &request.inspection.power_outputs {
        for (role, file) in super::power_extract::files(output).map_err(ApiError::invalid)? {
            artifacts.push(artifact(
                &role,
                &request.inspection.run_root.join("finite-power").join(file),
            )?);
        }
    }
    let original = request
        .original_solve_id()
        .map_err(ApiError::invalid)?
        .to_owned();
    // Operation/session identity is durable and different from the old solve.
    let run_id = format!("extract-{}-{}", command.session_id, command.operation_key);
    let result = Reply {
        schema: crate::REPLY_SCHEMA.into(),
        request_id: command.request_id.clone(),
        operation: Operation::Extract,
        execution_kind: Operation::Extract.expected_kind(),
        native_status: NativeStatus::Completed,
        run_id: Some(run_id),
        solve_id: None,
        original_solve_id: Some(original),
        design_readback_sha256: None,
        production_export_role: Some(request.role().into()),
        artifacts,
        payload: Some(
            json!({"native_worker_result":payload,"output_admission":admitted,
            "binding_schema":if request.canonical_network() {"metaclaw.hfss.canonical-design-source/1"} else if request.power_bundle() {"metaclaw.hfss.native-finite-power-source/1"} else if request.far_field_only() {"metaclaw.hfss.native-directivity-source/1"} else if request.grid_only() {"metaclaw.hfss.native-grid-source/1"} else if request.network_only() {"metaclaw.hfss.native-network-source/1"} else {"metaclaw.hfss.native-extract-source/1"},
            "fresh_solve":false,"analyze_calls":0,"recovery_did_not_launch":recovery,
            "extraction_performed_in_this_request":!recovery,
            "independent_reference_qualification":false,
            "cleanup":{"schema":"metaclaw.hfss.cleanup/1","native_session_release":true,
                "supervisor_job_release":true,"host_job_release":null}}),
        ),
        error: None,
    };
    result.validate()?;
    Ok(result)
}

/// A failed export must not be reported as NotRun after its owned desktop was
/// launched. Unknown completion remains non-retryable; no output is admitted.
pub fn failure(
    command: &Command,
    native: Option<&Value>,
    owner_was_launched: bool,
    error: ApiError,
) -> Reply {
    let bound = native.filter(|v| v.get("command") == serde_json::to_value(command).ok().as_ref());
    let status = if bound.is_some_and(|v| v["cancellation_observed"] == true) {
        NativeStatus::Cancelled
    } else if bound.is_some() {
        NativeStatus::Failed
    } else if owner_was_launched {
        NativeStatus::Unknown
    } else {
        NativeStatus::NotRun
    };
    let mut reply = Reply::failure(command, status, error);
    if let Some(native) = bound {
        let native_release = native["cleanup"]["vendor_quit_acknowledged"].as_bool();
        let tree = native["cleanup"]["owned_process_tree"]
            .as_object()
            .map(|_| {
                native["cleanup"]["owned_process_tree"]["active_job_processes"] == 0
                    && native["cleanup"]["owned_process_tree"]["child_exited"] == true
            });
        reply.payload = Some(json!({"native_worker_result":native,"fresh_solve":false,
            "cleanup":{"schema":"metaclaw.hfss.cleanup/1","native_session_release":native_release,
                "supervisor_job_release":tree,"host_job_release":null}}));
    }
    reply
}
