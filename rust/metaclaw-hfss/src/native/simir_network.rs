//! Original procedural SimIR network-output lowering into canonical Extract.
//! Selecting a network never satisfies the source's other declared outputs.
use super::{extract, network_export, retained, scene};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{io::Read, path::PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub simir_file: PathBuf,
    pub run_root: PathBuf,
    pub source_project: PathBuf,
    pub design_name: String,
    pub original_solve_id: String,
    pub output_index: usize,
    /// Required literal acknowledgement: other declared outputs are not run.
    pub output_scope: String,
}
impl Request {
    pub fn lower(&self) -> Result<extract::Request, String> {
        if self.output_scope != "network_only" || !self.simir_file.is_absolute() {
            return Err("Explicit network_only scope and absolute SimIR input required".into());
        }
        super::reject_links(&self.simir_file)?;
        let mut bytes = vec![];
        std::fs::File::open(&self.simir_file)
            .map_err(|e| e.to_string())?
            .take(4 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() > 4 * 1024 * 1024 {
            return Err("Canonical scene exceeds 4 MiB".into());
        }
        let simir: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let prep = scene::Preparation {
            schema: scene::SCHEMA.into(),
            run_root: self.run_root.clone(),
            project_name: "RetainedCopy".into(),
            design_name: self.design_name.clone(),
            simir,
        };
        let network = from_scene(&prep, &self.original_solve_id, self.output_index)?;
        let request = extract::Request {
            schema: extract::NETWORK_SCHEMA.into(),
            inspection: retained::Inspection {
                schema: retained::SCHEMA.into(),
                run_root: self.run_root.clone(),
                source_project: self.source_project.clone(),
                design_name: self.design_name.clone(),
                expected_solution_type: super::V242_MODAL_SOLUTION.into(),
                expected_units: "mm".into(),
                detailed_readback: true,
                saved_outputs: None,
                network_outputs: Some(network),
                expected_scene: Some(prep.simir),
                grid_outputs: None,
                far_field_outputs: None,
                power_outputs: None,
                canonical_outputs: None,
            },
        };
        request.validate()?;
        Ok(request)
    }
}

/// Same setup/target/index filename and explicit sweep as the previous
/// hfss_adapter_v2 export_sparameter_touchstone_outputs caller. Native matrix
/// names are boundary names, while modal source readback separately checks :1.
pub fn from_scene(
    prep: &scene::Preparation,
    original_solve_id: &str,
    output_index: usize,
) -> Result<network_export::Request, String> {
    let plan = prep.plan()?;
    if plan.canonical.is_some() {
        return Err(
            "Canonical default-source network requires its bound observed-source export contract"
                .into(),
        );
    }
    if plan.unit_cell.is_some() {
        return Err("Floquet multimode export requires its distinct matrix contract".into());
    }
    let output = plan
        .requested_outputs
        .as_array()
        .and_then(|v| v.get(output_index))
        .ok_or("Selected original output index absent")?;
    if output["kind"] != "s_parameters" || output["format"] != "touchstone" {
        return Err(
            "Selected original output is not an explicit S-parameter Touchstone request".into(),
        );
    }
    let target = output["target"].as_str().ok_or("Output target absent")?;
    let properties = output["properties"]
        .as_object()
        .ok_or("Output properties absent")?;
    if !super::name(target)
        || properties.len() != 1
        || output.as_object().is_none_or(|v| v.len() != 4)
    {
        return Err("Unadmitted network output fields or unsafe target".into());
    }
    let sweep_name = properties
        .get("sweep")
        .and_then(Value::as_str)
        .ok_or("Explicit sweep required")?;
    let sweep = plan
        .setup
        .sweeps
        .iter()
        .find(|v| v.name == sweep_name)
        .ok_or("Selected sweep absent from original source")?;
    let frequencies_hz = (0..sweep.points)
        .map(|i| {
            sweep.start_hz + (sweep.stop_hz - sweep.start_hz) * i as f64 / (sweep.points - 1) as f64
        })
        .collect();
    let request = network_export::Request {
        schema: network_export::SCHEMA.into(),
        original_solve_id: original_solve_id.into(),
        output_file: format!(
            "{}_{}_{}.s{}p",
            plan.setup.id,
            target,
            output_index,
            plan.ports.len()
        ),
        setup_name: plan.setup.id,
        sweep_name: sweep.name.clone(),
        nominal_variations: vec![],
        port_names: plan.ports.iter().map(|p| p.id.clone()).collect(),
        frequencies_hz,
        sources: plan
            .ports
            .iter()
            .map(|p| network_export::Source {
                name: p.id.clone(),
                power_w: p.power_w,
                phase_deg: p.phase_deg,
            })
            .collect(),
        include_port_post_processing: Some(false),
    };
    request.validate()?;
    Ok(request)
}

/// Recompute exact source ownership on recovery; a manually authored native
/// request cannot override source amplitudes, frequency scope or output name.
pub fn verify_request(
    prep: &scene::Preparation,
    request: &network_export::Request,
) -> Result<(), String> {
    let plan = prep.plan()?;
    let count = plan
        .requested_outputs
        .as_array()
        .ok_or("Output roster absent")?
        .len();
    let matches = (0..count)
        .filter_map(|i| from_scene(prep, &request.original_solve_id, i).ok())
        .filter(|r| r == request)
        .count();
    if matches != 1 {
        return Err("Network request differs from exactly one original canonical output".into());
    }
    Ok(())
}
