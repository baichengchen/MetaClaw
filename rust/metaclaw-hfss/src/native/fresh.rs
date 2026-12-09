//! Explicitly authorized fresh procedural solve transaction. A stopped Analyze
//! is followed by every declared output; output/owner admission is separate
//! from convergence and scientific qualification.
use super::{analysis, far_field, grid_fields, network_export, scene, scripting, wire};
use crate::{ArtifactRecord, Command, NativeStatus, Operation, Reply};
use metaclaw_contracts::ApiError;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

pub const SCHEMA: &str = "metaclaw.hfss.native-procedural-fresh/1";
pub const ROLE: &str = "production_native_procedural_outputs";
const MANIFEST: &str = "FRESH_OUTPUTS.json";
/// Retain actual post-solve saved project bytes for mutation-safe reopening.
pub fn capture_project(request: &Request) -> Result<Value, String> {
    let source = request.scene.project_path();
    let target = request.root().join("SOLVED_PROJECT.aedt");
    super::reject_links(&source)?;
    super::reject_links(&target)?;
    let input = fs::File::open(&source).map_err(|e| e.to_string())?;
    let bytes = input.metadata().map_err(|e| e.to_string())?.len();
    if bytes == 0 || bytes > 32 * 1024 * 1024 {
        return Err("Saved procedural project is empty or exceeds 32MiB".into());
    }
    let mut output = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&target)
        .map_err(|e| e.to_string())?;
    let copied = std::io::copy(&mut input.take(32 * 1024 * 1024 + 1), &mut output)
        .map_err(|e| e.to_string())?;
    output.sync_all().map_err(|e| e.to_string())?;
    if copied != bytes {
        return Err("Saved project changed during capture".into());
    }
    let receipt = json!({"project":source,"retained_project":target,"bytes":bytes});
    verify_project(request, &receipt)?;
    Ok(receipt)
}
fn verify_project(request: &Request, receipt: &Value) -> Result<(), String> {
    let source = request.scene.project_path();
    let target = request.root().join("SOLVED_PROJECT.aedt");
    if receipt["project"] != json!(source) || receipt["retained_project"] != json!(target) {
        return Err("Saved project owner differs".into());
    }
    super::reject_links(&source)?;
    super::reject_links(&target)?;
    let mut a = fs::File::open(source).map_err(|e| e.to_string())?;
    let mut b = fs::File::open(target).map_err(|e| e.to_string())?;
    let n = a.metadata().map_err(|e| e.to_string())?.len();
    if n == 0
        || n > 32 * 1024 * 1024
        || b.metadata().map_err(|e| e.to_string())?.len() != n
        || receipt["bytes"] != n
    {
        return Err("Saved project byte count differs".into());
    }
    let mut x = [0; 8192];
    let mut y = [0; 8192];
    let mut remaining = n;
    while remaining > 0 {
        let count = remaining.min(x.len() as u64) as usize;
        a.read_exact(&mut x[..count]).map_err(|e| e.to_string())?;
        b.read_exact(&mut y[..count]).map_err(|e| e.to_string())?;
        if x[..count] != y[..count] {
            return Err("Saved project bytes changed".into());
        }
        remaining -= count as u64;
    }
    if a.read(&mut x[..1]).map_err(|e| e.to_string())? != 0
        || b.read(&mut y[..1]).map_err(|e| e.to_string())? != 0
    {
        return Err("Saved project grew during verification".into());
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub scene: scene::Preparation,
    pub solve_id: String,
    pub output_scope: String,
    pub grid_budget: grid_fields::Budget,
    pub analysis_timeout_s: u64,
    pub cancellation_fence_s: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_resources: Option<CanonicalResources>,
}

/// Exact original manual resource policy, with an explicit host journal.
/// Retained-source defaults and complete matrix order remain independently bound.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalResources {
    pub journal_root: PathBuf,
    pub user_config: PathBuf,
    pub selected_config: String,
    pub acf: String,
    pub expected_source: Value,
    pub matrix_port_names: Vec<String>,
}
impl CanonicalResources {
    fn validate(&self) -> Result<(), String> {
        if !self.journal_root.is_absolute()
            || !self.user_config.is_absolute()
            || !self.selected_config.starts_with("p0sweep_")
            || self.selected_config.len() > 96
            || !self
                .selected_config
                .bytes()
                .all(|v| v.is_ascii_alphanumeric() || v == b'_')
        {
            return Err("Canonical resources require absolute original host paths and unique reserved selection".into());
        }
        super::reject_links(&self.journal_root)?;
        super::reject_links(&self.user_config)?;
        super::resources::assess_manual_acf(self.acf.as_bytes(), &self.selected_config)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Output {
    Network {
        request: network_export::Request,
    },
    ComplexGrid {
        request: grid_fields::OutputRequest,
    },
    Directivity {
        request: far_field::Request,
    },
    Canonical {
        request: super::canonical_outputs::Request,
    },
}
impl Output {
    fn files(&self) -> Result<Vec<String>, String> {
        let mut files = vec!["SOURCE_BEFORE.json".into(), "SOURCE_AFTER.json".into()];
        match self {
            Self::Canonical { request } => {
                return super::canonical_outputs::files(request)
                    .map(|v| v.into_iter().map(|(_, file)| file).collect());
            }
            Self::Network { request } => {
                files.extend(["NETWORK_EXPORT.json".into(), request.output_file.clone()])
            }
            Self::Directivity { request } => files.extend([
                "FAR_FIELD_EXPORT.json".into(),
                format!("{}.csv", request.plan()?.report_name),
            ]),
            Self::ComplexGrid { request } => {
                files.extend(["GRID_EXPORT.json".into(), "field-values.f64le".into()]);
                let plan = request.validate()?;
                files.extend(
                    grid_fields::CHANNELS.map(|c| format!("{}_{}.fld", plan.output_prefix, c)),
                );
            }
        }
        Ok(files)
    }
    fn verify(&self, root: &Path, value: &Value) -> Result<(), String> {
        match self {
            Self::Canonical { request } => {
                super::canonical_outputs::verify_saved(root, request, value)
            }
            Self::Network { request } => network_export::verify_saved(root, request, value),
            Self::ComplexGrid { request } => grid_fields::verify_saved(root, request, value),
            Self::Directivity { request } => far_field::verify_saved(root, request, value),
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub solve_id: String,
    pub setup: String,
    pub outputs: Vec<Output>,
    pub scientific_qualification: bool,
    pub finite_copper_power_outputs: bool,
}
impl Request {
    pub fn plan(&self) -> Result<Plan, String> {
        if self.schema != SCHEMA
            || !matches!(
                self.output_scope.as_str(),
                "all_declared_procedural_outputs" | "all_declared_canonical_network_outputs"
            )
            || !crate::protocol::is_identifier(&self.solve_id)
            || !(1..=14400).contains(&self.analysis_timeout_s)
            || !(1..=120).contains(&self.cancellation_fence_s)
        {
            return Err("Explicit fresh schema, solve identity, complete declared output scope and bounded deadlines required".into());
        }
        let plan = self.scene.plan()?;
        if plan.canonical.is_some() {
            let resources=self.canonical_resources.as_ref().ok_or("Canonical fresh solve requires its preserved HPC policy and complete network/CSV output admission")?;
            if self.output_scope != "all_declared_canonical_network_outputs" {
                return Err("Canonical fresh output scope differs".into());
            }
            resources.validate()?;
            super::resources::Expected::from_scene(&self.scene)?;
            let request = super::canonical_outputs::Request {
                schema: super::canonical_outputs::SCHEMA.into(),
                scene: self.scene.clone(),
                original_solve_id: self.solve_id.clone(),
                output_scope: self.output_scope.clone(),
                expected_source: resources.expected_source.clone(),
                matrix_port_names: resources.matrix_port_names.clone(),
            };
            request.plan()?;
            return Ok(Plan {
                solve_id: self.solve_id.clone(),
                setup: plan.setup.id,
                outputs: vec![Output::Canonical { request }],
                scientific_qualification: false,
                finite_copper_power_outputs: false,
            });
        }
        if self.canonical_resources.is_some()
            || self.output_scope != "all_declared_procedural_outputs"
        {
            return Err("Canonical resource policy may not substitute for another family".into());
        }
        if plan.unit_cell.is_some() {
            return Err("Fresh Floquet solve requires its separate modal output admission".into());
        }
        let outputs = plan
            .requested_outputs
            .as_array()
            .ok_or("Declared output roster absent")?;
        if outputs.is_empty() || outputs.len() > 16 {
            return Err("Fresh procedural solve requires 1..16 explicitly declared outputs".into());
        }
        let mut admitted = Vec::with_capacity(outputs.len());
        for (i, output) in outputs.iter().enumerate() {
            admitted.push(match output["kind"].as_str() {
                Some("s_parameters") => Output::Network { request: super::simir_network::from_scene(&self.scene,&self.solve_id,i)? },
                Some("near_field") => {
                    let request=grid_fields::OutputRequest { request:grid_fields::Request {scene:self.scene.clone(),output_index:i,original_solve_id:self.solve_id.clone(),output_scope:"complex_eh_grid_only".into(),expression_namespace:format!("FreshField{i}")},budget:self.grid_budget.clone() };
                    request.validate()?;
                    Output::ComplexGrid{request}
                },
                Some("far_field") => {
                    let request=far_field::Request{scene:self.scene.clone(),output_index:i,original_solve_id:self.solve_id.clone(),output_scope:"far_field_directivity_only".into()};
                    request.plan()?;
                    Output::Directivity{request}
                },
                _ => return Err(format!("Declared output {i} is not implemented by fresh procedural admission; no subset substitution")),
            });
        }
        Ok(Plan {
            solve_id: self.solve_id.clone(),
            setup: plan.setup.id,
            outputs: admitted,
            scientific_qualification: false,
            finite_copper_power_outputs: false,
        })
    }
    pub fn validate(&self) -> Result<(), String> {
        self.plan().map(|_| ())
    }
    pub fn root(&self) -> &Path {
        &self.scene.run_root
    }
    pub fn profile_request(&self) -> Result<super::resources::ReadRequest, String> {
        if self.canonical_resources.is_none() {
            return Err("Manual profile only belongs to original canonical resource route".into());
        }
        Ok(super::resources::ReadRequest {
            schema: super::resources::PROFILE_SCHEMA.into(),
            source_run_id: self.solve_id.clone(),
            owner_root: self.root().into(),
            profile_file: self.root().join("native-resource.prof"),
            expected: super::resources::Expected::from_scene(&self.scene)?,
        })
    }
    fn bindings(&self) -> Result<[String; 3], ApiError> {
        self.validate().map_err(ApiError::invalid)?;
        let plan = self.plan().map_err(ApiError::invalid)?;
        let output_policy = match &self.canonical_resources {
            Some(resources) => {
                json!({"plan":plan,"canonical_resources":resources,"analysis_timeout_s":self.analysis_timeout_s,"cancellation_fence_s":self.cancellation_fence_s})
            }
            None => json!(plan),
        };
        // These identities are required by the existing command protocol.
        Ok([
            crate::session::sha256_hex(&serde_json::to_vec(&self.scene)?),
            crate::session::sha256_hex(&serde_json::to_vec(
                &self.scene.plan().map_err(ApiError::invalid)?.ports,
            )?),
            crate::session::sha256_hex(&serde_json::to_vec(&output_policy)?),
        ])
    }
    pub fn bind(&self, command: &mut Command) -> Result<(), ApiError> {
        let [model, source, scope] = self.bindings()?;
        command.expected_model_sha256 = Some(model);
        command.expected_source_sha256 = Some(source);
        command.output_scope_sha256 = Some(scope);
        Ok(())
    }
    pub fn check_command(&self, command: &Command) -> Result<(), ApiError> {
        command.validate()?;
        let [model, source, scope] = self.bindings()?;
        if command.operation != Operation::SolveFresh
            || command.expected_model_sha256.as_ref() != Some(&model)
            || command.expected_source_sha256.as_ref() != Some(&source)
            || command.output_scope_sha256.as_ref() != Some(&scope)
        {
            return Err(ApiError::invalid(
                "Fresh command differs from exact model/source/output contract",
            ));
        }
        Ok(())
    }
}

pub fn qualify_analysis(value: &Value) -> Result<(), String> {
    if value["terminal"] != "stopped_unqualified"
        || value["analyze_calls"] != 1
        || value["stop_calls"] != 0
        || value["no_simulation_running_observed"] != true
        || value["required_output_qualification"] != false
        || value["elapsed_s"]
            .as_f64()
            .is_none_or(|v| !v.is_finite() || v < 0.)
    {
        return Err("Fresh extraction requires one completed unfitted analysis; cancelled, timed-out or ambiguous jobs cannot qualify outputs".into());
    }
    Ok(())
}
fn output_root(root: &Path, index: usize) -> PathBuf {
    root.join(format!("required-output-{index:03}"))
}
fn read(path: &Path) -> Result<Value, String> {
    super::reject_links(path)?;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err("Fresh metadata exceeds bound".into());
    }
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}
pub fn verify_saved(request: &Request, value: &Value) -> Result<(), String> {
    let plan = request.plan()?;
    if read(&request.root().join(MANIFEST))? != *value
        || value["schema"] != "metaclaw.hfss.fresh-outputs/1"
        || value["request"] != json!(request)
        || value["plan"] != json!(plan)
        || value["scientific_qualification"] != false
        || value["all_declared_outputs_verified"] != true
    {
        return Err("Fresh output manifest differs from exact request/plan".into());
    }
    qualify_analysis(&value["analysis"])?;
    let values = value["outputs"]
        .as_array()
        .ok_or("Fresh output receipts absent")?;
    if values.len() != plan.outputs.len() {
        return Err("Fresh output coverage is incomplete".into());
    }
    for (i, (output, v)) in plan.outputs.iter().zip(values).enumerate() {
        if v["output_index"] != i || v["request"] != json!(output) {
            return Err("Fresh output index/request differs".into());
        }
        let root = output_root(request.root(), i);
        super::reject_links(&root)?;
        output.verify(&root, &v["result"])?;
    }
    Ok(())
}
pub async fn execute_outputs(
    c: &mut scripting::Client,
    design: &wire::Service,
    request: &Request,
    outcome: &analysis::Outcome,
) -> Result<Value, String> {
    let analysis = json!(outcome);
    qualify_analysis(&analysis)?;
    let plan = request.plan()?;
    let mut outputs = vec![];
    for (i, output) in plan.outputs.iter().enumerate() {
        if scripting::cancellation_requested()? {
            return Err("Cancelled before all fresh required outputs completed".into());
        }
        let root = output_root(request.root(), i);
        super::reject_links(&root)?;
        fs::create_dir(&root).map_err(|e| e.to_string())?;
        let result = match output {
            Output::Canonical { request } => {
                super::canonical_outputs::extract(c, design, &root, request).await?
            }
            Output::Network { request } => {
                network_export::extract(c, design, &root, request).await?
            }
            Output::ComplexGrid { request } => {
                grid_fields::extract(c, design, &root, request).await?
            }
            Output::Directivity { request } => {
                far_field::extract(c, design, &root, request).await?
            }
        };
        output.verify(&root, &result)?;
        outputs.push(json!({"output_index":i,"request":output,"result":result}));
    }
    let value = json!({"schema":"metaclaw.hfss.fresh-outputs/1","request":request,"plan":plan,"analysis":analysis,"outputs":outputs,"all_declared_outputs_verified":true,"scientific_qualification":false});
    metaclaw_runtime::atomic_json_new(&request.root().join(MANIFEST), &value)
        .map_err(|e| e.to_string())?;
    verify_saved(request, &value)?;
    Ok(value)
}
pub fn admit(request: &Request, command: &Command, native: &Value) -> Result<Value, ApiError> {
    request.check_command(command)?;
    if native["command"] != json!(command)
        || native["success"] != true
        || native["analyze_calls"] != 1
        || native["python_calls"] != 0
        || native["pyaedt_calls"] != 0
        || native["native_analysis_performed"] != true
        || native["cleanup"]["cleanup_verified"] != true
        || native["cleanup"]["vendor_quit_acknowledged"] != true
        || native["cleanup"]["owned_process_tree"]["active_job_processes"] != 0
        || native["cleanup"]["owned_process_tree"]["forced_owned_job_termination"] != false
        || native["readback"]["plan"] != json!(request.scene.plan().map_err(ApiError::invalid)?)
        || native["readback"]["verification"]["native_materials_ports_boundaries_setup_mesh_verified"]
            != true
    {
        return Err(ApiError::invalid(
            "Fresh native result lacks bound construction, single analysis and explicit owned cleanup",
        ));
    }
    if native["readback"]["solved_project_saved"] != true {
        return Err(ApiError::invalid(
            "Fresh result lacks completed native project save",
        ));
    }
    verify_project(request, &native["readback"]["saved_project"]).map_err(ApiError::invalid)?;
    if let Some(resources) = &request.canonical_resources {
        let control = &native["readback"]["manual_resource_control"];
        let outcome: super::resource_control::Outcome = serde_json::from_value(control.clone())
            .map_err(|e| ApiError::invalid(e.to_string()))?;
        if !outcome.accepted()
            || outcome.selected_config != resources.selected_config
            || outcome.body.as_ref() != Some(&native["readback"]["fresh_outputs"]["analysis"])
        {
            return Err(ApiError::invalid(
                "Manual resource selection/restoration or exact analysis binding absent",
            ));
        }
        let profile =
            super::resources::read(&request.profile_request().map_err(ApiError::invalid)?)
                .map_err(ApiError::invalid)?;
        let exported = &native["readback"]["resource_profile"];
        if exported["profile_export_calls"] != 1
            || exported["new_export"] != true
            || exported["request"] != profile["request"]
            || exported["observed"] != profile["observed"]
            || exported["byte_count"] != profile["byte_count"]
        {
            return Err(ApiError::invalid(
                "Fresh native manual resource profile absent or changed",
            ));
        }
        let terminal = &native["host_resources"];
        if terminal["accepted_host_state"] != true || terminal["mutex_released"]["released"] != true
        {
            return Err(ApiError::invalid(
                "Post-worker host resource reconciliation and explicit lock release absent",
            ));
        }
    }
    let value = &native["readback"]["fresh_outputs"];
    verify_saved(request, value).map_err(ApiError::invalid)?;
    Ok(
        json!({"schema":"metaclaw.hfss.fresh-output-admission/1","solve_id":request.solve_id,"all_declared_outputs_verified":true,"output_count":request.plan().map_err(ApiError::invalid)?.outputs.len(),"scientific_qualification":false,"finite_copper_power_outputs":false}),
    )
}
pub fn reply(request: &Request, command: &Command, payload: Value) -> Result<Reply, ApiError> {
    let recovered = payload.get("retained_operation").is_some();
    let native = payload.get("retained_operation").unwrap_or(&payload);
    if recovered
        && (payload["recovery_native_calls"] != 0 || payload["recovery_did_not_launch"] != true)
    {
        return Err(ApiError::invalid(
            "Fresh recovery must not execute native calls",
        ));
    }
    let admission = admit(request, command, native)?;
    let mut files = vec![(ROLE.to_owned(), request.root().join(MANIFEST))];
    if request.canonical_resources.is_some() {
        files.push((
            "native_resource_profile".into(),
            request.root().join("native-resource.prof"),
        ));
    }
    for (i, output) in request
        .plan()
        .map_err(ApiError::invalid)?
        .outputs
        .iter()
        .enumerate()
    {
        for (j, file) in output
            .files()
            .map_err(ApiError::invalid)?
            .iter()
            .enumerate()
        {
            files.push((
                format!("output_{i}_{j}"),
                output_root(request.root(), i).join("exports").join(file),
            ));
        }
    }
    let mut artifacts = vec![];
    for (role, path) in files {
        super::reject_links(&path).map_err(ApiError::invalid)?;
        let mut bytes = vec![];
        fs::File::open(&path)?
            .take(16 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > 16 * 1024 * 1024 {
            return Err(ApiError::invalid(
                "Fresh artifact exceeds canonical 16MiB bound",
            ));
        }
        artifacts.push(ArtifactRecord {
            role,
            path: path.to_string_lossy().into_owned(),
            sha256: crate::session::sha256_hex(&bytes),
            size_bytes: bytes.len() as u64,
        });
    }
    let answer = Reply {
        schema: crate::REPLY_SCHEMA.into(),
        request_id: command.request_id.clone(),
        operation: Operation::SolveFresh,
        execution_kind: Operation::SolveFresh.expected_kind(),
        native_status: NativeStatus::Completed,
        run_id: Some(request.solve_id.clone()),
        solve_id: Some(request.solve_id.clone()),
        original_solve_id: None,
        design_readback_sha256: command.expected_model_sha256.clone(),
        production_export_role: Some(ROLE.into()),
        artifacts,
        payload: Some(
            json!({"native_worker_result":payload,"output_admission":admission,"fresh_solve_performed_in_this_request":!recovered,"recovery_did_not_launch":recovered,"independent_reference_qualification":false,"cleanup":{"schema":"metaclaw.hfss.cleanup/1","native_session_release":true,"supervisor_job_release":true,"host_job_release":null}}),
        ),
        error: None,
    };
    answer.validate()?;
    Ok(answer)
}
