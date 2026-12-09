//! Original scene caller into the selected Cartesian E/H extraction scope.
use super::{extract, grid_fields, retained, scene};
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
    pub output_scope: String,
    pub expression_namespace: String,
    pub budget: grid_fields::Budget,
}
impl Request {
    pub fn lower(&self) -> Result<extract::Request, String> {
        if !self.simir_file.is_absolute() {
            return Err("Absolute canonical scene required".into());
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
        let output = grid_fields::OutputRequest {
            request: grid_fields::Request {
                scene: prep.clone(),
                output_index: self.output_index,
                original_solve_id: self.original_solve_id.clone(),
                output_scope: self.output_scope.clone(),
                expression_namespace: self.expression_namespace.clone(),
            },
            budget: self.budget.clone(),
        };
        let result = extract::Request {
            schema: extract::GRID_SCHEMA.into(),
            inspection: retained::Inspection {
                schema: retained::SCHEMA.into(),
                run_root: self.run_root.clone(),
                source_project: self.source_project.clone(),
                design_name: self.design_name.clone(),
                expected_solution_type: super::V242_MODAL_SOLUTION.into(),
                expected_units: "mm".into(),
                detailed_readback: true,
                saved_outputs: None,
                network_outputs: None,
                grid_outputs: Some(output),
                far_field_outputs: None,
                power_outputs: None,
                canonical_outputs: None,
                expected_scene: Some(prep.simir),
            },
        };
        result.validate()?;
        Ok(result)
    }
}
