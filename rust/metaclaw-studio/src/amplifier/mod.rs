//! Source-backed IHP authoring and exact recorded circuit results. Native circuit
//! admission remains owned by the paired runtime; imported polygons imply no RF.
pub mod remote;
pub mod response;
pub mod view;
use crate::{
    metasurface::Draft,
    model::{Result, same_data},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub const MAX_WORK: usize = 256 * 1024;
pub use metaclaw_amplifier::source::{
    candidate, core, reference, resolve_layout, rows, setting, text, validate_project,
};
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct ViewState {
    pub selected_shape_id: Option<String>,
    pub selected_instance_id: Option<String>,
    pub hidden_layer_ids: Vec<String>,
}
impl ViewState {
    pub fn validate(&self, layout: &Value) -> Result<()> {
        if self.selected_shape_id.as_ref().is_some_and(|id| {
            !rows(layout, "flattened_shapes")
                .iter()
                .any(|x| x["id"] == *id)
        }) || self.selected_instance_id.as_ref().is_some_and(|id| {
            !rows(layout, "instances")
                .iter()
                .chain(rows(reference(), "instances"))
                .any(|x| x["id"] == *id)
        }) {
            return Err(
                "Saved amplifier selection is absent from this source layout/circuit".into(),
            );
        }
        let mut seen = BTreeSet::new();
        for id in &self.hidden_layer_ids {
            if !seen.insert(id) || !rows(layout, "layers").iter().any(|x| x["id"] == *id) {
                return Err("Saved amplifier layer is missing or repeated".into());
            }
        }
        Ok(())
    }
    fn initial(layout: &Value) -> Self {
        Self {
            hidden_layer_ids: rows(layout, "layers")
                .iter()
                .filter(|l| !["conductor", "via"].contains(&text(&l["role"])))
                .map(|l| text(&l["id"]).into())
                .collect(),
            ..Self::default()
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunReference {
    pub run_id: String,
    pub input_id: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Work {
    pub schema: String,
    pub project: Value,
    pub view_state: ViewState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result_reference: Option<RunReference>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_reference: Option<RunReference>,
}
impl Default for Work {
    fn default() -> Self {
        Self {
            schema: "metahz.rfic-amplifier-work/v1".into(),
            project: reference()["project"].clone(),
            view_state: ViewState::initial(core()),
            result_reference: None,
            job_reference: None,
        }
    }
}
impl Work {
    pub fn validate(&self) -> Result<()> {
        if self.schema != "metahz.rfic-amplifier-work/v1" {
            return Err("Open canonical amplifier work/v1".into());
        }
        validate_project(&self.project)?;
        self.view_state.validate(core())?;
        for r in [self.result_reference.as_ref(), self.job_reference.as_ref()]
            .into_iter()
            .flatten()
        {
            if r.run_id.len() != 12
                || !r
                    .run_id
                    .bytes()
                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                || r.input_id.is_empty()
                || r.input_id.len() > 512
            {
                return Err("Invalid retained amplifier run reference".into());
            }
        }
        Ok(())
    }
    pub fn import(raw: &str) -> Result<Self> {
        let value = crate::document::decode(raw, MAX_WORK, 50_000)?;
        let work: Self = serde_json::from_value(value)
            .map_err(|_| "Amplifier work has unsupported or missing fields")?;
        work.validate()?;
        Ok(work)
    }
    pub fn export(&self) -> Result<String> {
        self.validate()?;
        let s = serde_json::to_string_pretty(self).map_err(|_| "Amplifier work export failed")?;
        if s.len() > MAX_WORK {
            return Err("Amplifier work exceeds 256 KiB".into());
        }
        Ok(s)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub work: Work,
    pub pending: Draft,
    pub pane: String,
    pub candidate_view: ViewState,
    pub isolated_instance: Option<String>,
    pub candidate_isolated_instance: Option<String>,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub zoom: f64,
    #[serde(default)]
    pub remote: remote::Remote,
    #[serde(skip)]
    pub layout: Value,
}
impl Default for Session {
    fn default() -> Self {
        Self {
            schema: "metaclaw.rust-amplifier-session/1".into(),
            work: Work::default(),
            pending: Draft::new(),
            pane: "core".into(),
            candidate_view: ViewState::initial(candidate()),
            isolated_instance: None,
            candidate_isolated_instance: None,
            yaw_deg: 30.,
            pitch_deg: 45.,
            zoom: 1.,
            remote: remote::Remote::default(),
            layout: core().clone(),
        }
    }
}
impl Session {
    pub fn layout(&self) -> &Value {
        if self.pane == "candidate" {
            candidate()
        } else if self.remote.displaying_result {
            &self.remote.result_layout
        } else {
            &self.layout
        }
    }
    pub fn view(&self) -> &ViewState {
        if self.pane == "candidate" {
            &self.candidate_view
        } else if self.remote.displaying_result {
            &self.remote.result_view
        } else {
            &self.work.view_state
        }
    }
    pub fn view_mut(&mut self) -> &mut ViewState {
        if self.pane == "candidate" {
            &mut self.candidate_view
        } else if self.remote.displaying_result {
            &mut self.remote.result_view
        } else {
            &mut self.work.view_state
        }
    }
    pub fn isolation(&self) -> Option<&str> {
        if self.pane == "candidate" {
            self.candidate_isolated_instance.as_deref()
        } else {
            self.isolated_instance.as_deref()
        }
    }
    pub fn select(&mut self, id: &str) -> Result<()> {
        if let Some(shape) = rows(self.layout(), "flattened_shapes")
            .iter()
            .find(|s| s["id"] == id)
        {
            let instance = shape["instance_id"].as_str().map(String::from);
            let view = self.view_mut();
            view.selected_shape_id = Some(id.into());
            view.selected_instance_id = instance;
        } else {
            let instance = rows(self.layout(), "instances")
                .iter()
                .find(|s| s["id"] == id || s["circuit_instance_id"] == id)
                .map(|s| text(&s["id"]).to_string());
            if instance.is_none() && !rows(reference(), "instances").iter().any(|s| s["id"] == id) {
                return Err("Unknown amplifier source object".into());
            }
            let view = self.view_mut();
            view.selected_shape_id = None;
            view.selected_instance_id = Some(instance.unwrap_or_else(|| id.into()));
        }
        Ok(())
    }
    pub fn toggle_layer(&mut self, id: &str) -> Result<()> {
        if !rows(self.layout(), "layers").iter().any(|l| l["id"] == id) {
            return Err("Unknown amplifier layer".into());
        }
        let v = self.view_mut();
        if v.hidden_layer_ids.iter().any(|x| x == id) {
            v.hidden_layer_ids.retain(|x| x != id);
        } else {
            v.hidden_layer_ids.push(id.into());
        }
        Ok(())
    }
    pub fn toggle_isolation(&mut self) -> Result<()> {
        let id = self
            .view()
            .selected_instance_id
            .clone()
            .ok_or("Select a layout instance to isolate")?;
        if !rows(self.layout(), "instances")
            .iter()
            .any(|i| i["id"] == id)
        {
            return Err(
                "Selected source circuit element has no corresponding physical instance".into(),
            );
        }
        let slot = if self.pane == "candidate" {
            &mut self.candidate_isolated_instance
        } else {
            &mut self.isolated_instance
        };
        *slot = if slot.is_some() { None } else { Some(id) };
        Ok(())
    }
    pub fn apply(&mut self) -> Result<bool> {
        if self.runtime_locked() {
            return Err("Saved job ownership is unresolved. Runtime reconciliation is required before changing its input".into());
        }
        let mut p = self.work.project.clone();
        for (path, raw) in &self.pending {
            if path == "analysis.kind" {
                p["analysis"]["kind"] = json!(raw);
                continue;
            }
            let bound = reference()["admitted_settings"]
                .get(path)
                .ok_or_else(|| format!("Unsupported amplifier property {path}"))?;
            let (section, key) = path.split_once('.').ok_or("Invalid property path")?;
            p[section][key] = if bound["type"] == "boolean" {
                json!(match raw.as_str() {
                    "true" => true,
                    "false" => false,
                    _ => return Err("RF excitation must be enabled or disabled".into()),
                })
            } else {
                json!(
                    raw.trim()
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| format!(
                            "{}: enter a finite number; draft retained",
                            text(&bound["label"])
                        ))?
                )
            };
        }
        validate_project(&p)?;
        if same_data(&p, &self.work.project) {
            return Ok(false);
        }
        p["revision"] = json!(p["revision"].as_u64().unwrap() + 1);
        let layout = resolve_layout(&p)?;
        self.work.project = p;
        self.layout = layout;
        self.pending.clear();
        Ok(true)
    }
    pub fn validate(&self) -> Result<()> {
        self.work.validate()?;
        self.remote.validate()?;
        if let Some(s) = &self.remote.submission
            && !same_data(&s.project, &self.work.project)
        {
            return Err(
                "Saved pending amplifier input differs from the locked source project".into(),
            );
        }
        if let (Some(j), Some(r)) = (&self.remote.job, &self.work.job_reference)
            && (j["run_id"] != r.run_id || j["input_id"] != r.input_id)
        {
            return Err("Saved amplifier job and portable reference differ".into());
        }
        if let Some(r) = &self.remote.result
            && self.work.result_reference.as_ref().is_none_or(|reference| {
                r["run_id"] != reference.run_id || r["input_id"] != reference.input_id
            })
        {
            return Err("Saved amplifier result and portable reference differ".into());
        }
        self.candidate_view.validate(candidate())?;
        if self.schema != "metaclaw.rust-amplifier-session/1"
            || !["core", "circuit", "candidate", "stack"].contains(&self.pane.as_str())
            || self.pending.len() > 7
            || self.pending.iter().any(|(k, v)| {
                (k != "analysis.kind" && setting(&self.work.project, k).is_none())
                    || (k != "analysis.kind" && reference()["admitted_settings"].get(k).is_none())
                    || v.len() > 8192
            })
        {
            return Err("Invalid amplifier session or pending property".into());
        }
        for (id, layout) in [
            (self.isolated_instance.as_ref(), core()),
            (self.candidate_isolated_instance.as_ref(), candidate()),
        ] {
            if id.is_some_and(|id| !rows(layout, "instances").iter().any(|i| i["id"] == *id)) {
                return Err("Saved isolated instance is absent".into());
            }
        }
        if !self.yaw_deg.is_finite()
            || !(-180. ..=180.).contains(&self.yaw_deg)
            || !self.pitch_deg.is_finite()
            || !(5. ..=85.).contains(&self.pitch_deg)
            || !self.zoom.is_finite()
            || !(0.5..=8.).contains(&self.zoom)
        {
            return Err("Invalid amplifier camera".into());
        }
        Ok(())
    }
    pub fn persist(&self) -> Result<String> {
        self.validate()?;
        let s = serde_json::to_string(self).map_err(|_| "Amplifier session export failed")?;
        if s.len() > 24 * 1024 * 1024 {
            return Err("Amplifier session exceeds 24 MiB".into());
        }
        Ok(s)
    }
    pub fn restore(raw: &str) -> Result<Self> {
        let v = crate::document::decode(raw, 24 * 1024 * 1024, 2_100_000)?;
        let mut s: Self =
            serde_json::from_value(v).map_err(|_| "Saved amplifier session is incomplete")?;
        s.validate()?;
        s.layout = resolve_layout(&s.work.project)?;
        if let Some(r) = &s.remote.result {
            s.remote.result_layout = resolve_layout(&r["project"])?;
        }
        Ok(s)
    }
    pub fn open(&mut self, raw: &str) -> Result<()> {
        let work = Work::import(raw)?;
        let was_locked = self.runtime_locked();
        if self.runtime_locked() && self.work.export()? != work.export()? {
            return Err("Saved job ownership is unresolved; a replacement cannot discard its reference. Export retained work and reconcile it with its runtime owner".into());
        }
        let layout = resolve_layout(&work.project)?;
        self.work = work;
        self.layout = layout;
        self.pending.clear();
        self.isolated_instance = None;
        if !was_locked {
            self.remote = remote::Remote::default();
        }
        Ok(())
    }
}
