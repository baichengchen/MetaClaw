//! The existing generic board/package workspace, separate from IHP and array designs.
//! Constant geometry is retained from resolvePhysicalDesign; edits regenerate the
//! three actual parameterized copper polygons and never attach circuit evidence.
pub mod view;
use crate::{
    metasurface::Draft,
    model::{Result, same_data},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub const MAX_BYTES: usize = 512 * 1024;
pub const LAYERS: [&str; 5] = [
    "top_copper",
    "bottom_copper",
    "substrate",
    "packages",
    "ports",
];
pub const PARAMETERS: [(&str, &str, f64, f64); 3] = [
    ("trace_width_mm", "Trace width (mm)", 1., 5.),
    ("patch_length_mm", "Patch length (mm)", 20., 38.),
    ("patch_width_mm", "Patch width (mm)", 24., 50.),
];
fn template() -> Value {
    serde_json::from_str(include_str!("physical-default.json"))
        .expect("retained canonical board seed")
}
pub fn resolve(parameters: &Value, revision: u64) -> Result<Value> {
    if revision == 0 || revision > 1_000_000 {
        return Err("Physical revision must be 1–1,000,000".into());
    }
    if parameters.as_object().is_none_or(|m| m.len() != 3) {
        return Err(
            "Board parameters require exactly trace width, patch length and patch width".into(),
        );
    }
    for (key, label, lo, hi) in PARAMETERS {
        if parameters[key]
            .as_f64()
            .is_none_or(|v| !v.is_finite() || v < lo || v > hi)
        {
            return Err(format!("{label} must be a finite number from {lo} to {hi}"));
        }
    }
    let mut design = template();
    design["parameters"] = parameters.clone();
    design["revision"] = json!(revision);
    let width = parameters["trace_width_mm"].as_f64().unwrap();
    let length = parameters["patch_length_mm"].as_f64().unwrap();
    let patch_width = parameters["patch_width_mm"].as_f64().unwrap();
    for object in design["objects"].as_array_mut().unwrap() {
        let (bounds, label) = match object["id"].as_str().unwrap_or("") {
            "tx_to_amp" => (
                [17., 30. - width / 2., 23., 30. + width / 2.],
                format!("TX to amplifier trace · {width} mm wide"),
            ),
            "antenna_feed" => (
                [33., 30. - width / 2., 48., 30. + width / 2.],
                format!("Antenna feed trace · {width} mm wide"),
            ),
            "ANT1" => (
                [
                    48.,
                    30. - patch_width / 2.,
                    48. + length,
                    30. + patch_width / 2.,
                ],
                format!("Patch candidate · {length} × {patch_width} mm"),
            ),
            _ => continue,
        };
        object["polygon"] = json!([
            [bounds[0], bounds[1]],
            [bounds[2], bounds[1]],
            [bounds[2], bounds[3]],
            [bounds[0], bounds[3]]
        ]);
        object["label"] = json!(label);
    }
    Ok(design)
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewState {
    pub selected_id: Option<String>,
    pub hidden_ids: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workspace {
    pub schema: String,
    pub revision: u64,
    pub parameters: Value,
    pub resolved_design: Value,
    pub view_state: ViewState,
}
impl Default for Workspace {
    fn default() -> Self {
        let d = template();
        Self {
            schema: "metahz.rfic-physical-work/v1".into(),
            revision: 1,
            parameters: d["parameters"].clone(),
            resolved_design: d,
            view_state: ViewState {
                selected_id: Some("antenna_feed".into()),
                hidden_ids: vec![],
            },
        }
    }
}
impl Workspace {
    pub fn validate(&self) -> Result<()> {
        if self.schema != "metahz.rfic-physical-work/v1" {
            return Err("Open a canonical RFIC physical-work/v1 document".into());
        }
        let expected = resolve(&self.parameters, self.revision)?;
        if !same_data(&self.resolved_design, &expected) {
            return Err("Stored geometry, terminals, stack or coverage differs from regenerated board parameters; original work retained".into());
        }
        let objects = expected["objects"].as_array().unwrap();
        if self
            .view_state
            .selected_id
            .as_ref()
            .is_some_and(|id| !objects.iter().any(|o| o["id"] == *id))
        {
            return Err("Selected board object is unknown".into());
        }
        let mut seen = BTreeSet::new();
        for id in &self.view_state.hidden_ids {
            if !seen.insert(id)
                || !(LAYERS.contains(&id.as_str()) || objects.iter().any(|o| o["id"] == *id))
            {
                return Err("Hidden board object/layer IDs are invalid or repeated".into());
            }
        }
        Ok(())
    }
    pub fn import(raw: &str) -> Result<Self> {
        let value = crate::document::decode(raw, MAX_BYTES, 50_000)?;
        let result: Self = serde_json::from_value(value)
            .map_err(|_| "Physical board workspace is incomplete or has unsupported fields")?;
        result.validate()?;
        Ok(result)
    }
    pub fn export(&self) -> Result<String> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|_| "RFIC workspace export failed".into())
    }
    pub fn select(&mut self, id: &str) -> Result<()> {
        if !self.resolved_design["objects"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o["id"] == id)
        {
            return Err("Unknown RFIC physical object".into());
        }
        self.view_state.selected_id = Some(id.into());
        Ok(())
    }
    pub fn toggle(&mut self, id: &str) -> Result<()> {
        let mut next = self.clone();
        let layer = next.resolved_design["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["id"] == id)
            .and_then(|o| o["layer"].as_str());
        if next
            .view_state
            .hidden_ids
            .iter()
            .any(|v| v == id || Some(v.as_str()) == layer)
        {
            next.view_state
                .hidden_ids
                .retain(|v| v != id && Some(v.as_str()) != layer);
        } else {
            next.view_state.hidden_ids.push(id.into());
        }
        next.validate()?;
        *self = next;
        Ok(())
    }
    pub fn apply(&mut self, pending: &Draft) -> Result<bool> {
        let mut parameters = self.parameters.clone();
        for (key, raw) in pending {
            if !PARAMETERS.iter().any(|p| p.0 == key) {
                return Err(format!("Board property {key} is not editable"));
            }
            let value = raw
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("{key}: enter a finite number in millimetres"))?;
            if !value.is_finite() {
                return Err(format!("{key}: enter a finite number"));
            }
            parameters[key] = json!(value);
        }
        if same_data(&parameters, &self.parameters) {
            return Ok(false);
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or("RFIC revision cannot advance")?;
        let design = resolve(&parameters, revision)?;
        self.parameters = parameters;
        self.revision = revision;
        self.resolved_design = design;
        Ok(true)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub workspace: Workspace,
    pub pending: Draft,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub zoom: f64,
}
impl Default for Session {
    fn default() -> Self {
        Self {
            schema: "metaclaw.rust-rfic-physical-session/1".into(),
            workspace: Workspace::default(),
            pending: Draft::new(),
            yaw_deg: 35.,
            pitch_deg: 32.,
            zoom: 1.,
        }
    }
}
impl Session {
    pub fn validate(&self) -> Result<()> {
        self.workspace.validate()?;
        if self.schema != "metaclaw.rust-rfic-physical-session/1"
            || self.pending.len() > 3
            || self
                .pending
                .iter()
                .any(|(k, v)| !PARAMETERS.iter().any(|p| p.0 == k) || v.len() > 8192)
        {
            return Err("Invalid saved RFIC draft".into());
        }
        if !self.yaw_deg.is_finite()
            || !(-180. ..=180.).contains(&self.yaw_deg)
            || !self.pitch_deg.is_finite()
            || !(5. ..=85.).contains(&self.pitch_deg)
            || !self.zoom.is_finite()
            || !(0.5..=2.).contains(&self.zoom)
        {
            return Err("Invalid saved RFIC view".into());
        }
        Ok(())
    }
    pub fn restore(raw: &str) -> Result<Self> {
        let value = crate::document::decode(raw, MAX_BYTES, 50_000)?;
        let session: Self =
            serde_json::from_value(value).map_err(|_| "RFIC session is incomplete")?;
        session.validate()?;
        Ok(session)
    }
    pub fn persist(&self) -> Result<String> {
        self.validate()?;
        let text = serde_json::to_string(self).map_err(|_| "RFIC persistence failed")?;
        if text.len() > MAX_BYTES {
            return Err("RFIC session exceeds 512 KiB".into());
        }
        Ok(text)
    }
}
