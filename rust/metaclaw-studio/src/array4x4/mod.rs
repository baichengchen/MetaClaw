//! Canonical recorded array geometry and uncommitted authoring. The runtime is
//! the only owner allowed to regenerate geometry or assign a new revision.
pub mod admission;
pub mod beam;
pub mod draft;
pub mod remote;
pub mod technology;
pub mod view;
use crate::{metasurface::Draft, model::Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
pub const MAX_BUNDLE: usize = 16 * 1024 * 1024;
pub const MAX_SESSION: usize = 72 * 1024 * 1024;
pub fn rows<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map(Vec::as_slice).unwrap_or(&[])
}
pub fn text(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Work {
    pub source: String,
    #[serde(skip)]
    pub bundle: Value,
    pub draft: Option<Value>,
    #[serde(default)]
    pub request_key: Option<String>,
    #[serde(default)]
    pub remote_base: Option<String>,
    #[serde(default)]
    pub remote_namespace: Option<String>,
    #[serde(default)]
    pub submission: Option<remote::Submission>,
    pub pending: Draft,
    pub selected: String,
    pub hidden_layers: Vec<String>,
    pub bits: Vec<u8>,
    #[serde(default)]
    pub beam: beam::State,
}
impl Work {
    pub fn open(raw: &str) -> Result<Self> {
        let bundle = admission::bundle(raw)?;
        let bits = rows(&bundle["project"]["operating_state"], "phase_bits")
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        Ok(Self {
            source: raw.into(),
            bundle,
            draft: None,
            request_key: None,
            remote_base: None,
            remote_namespace: None,
            submission: None,
            pending: Draft::new(),
            selected: "ant_ch_00".into(),
            hidden_layers: vec![],
            bits,
            beam: beam::State::default(),
        })
    }
    pub fn record_input(&mut self, key: String, value: String) {
        if let Some(key) = key.strip_prefix("beam:") {
            self.beam.draft.insert(key.into(), value);
        } else {
            self.pending.insert(key, value);
        }
    }
    pub fn project(&self) -> &Value {
        &self.bundle["project"]
    }
    pub fn physical(&self) -> &Value {
        &self.bundle["physical_model"]
    }
    pub fn revision(&self) -> &str {
        text(&self.project()["revision"]["design_revision_id"])
    }
    pub fn id(&self) -> &str {
        text(&self.project()["design_id"])
    }
    pub fn entity(&self, id: &str) -> Option<&Value> {
        let p = self.physical();
        [
            rows(p, "components"),
            rows(p, "shapes"),
            rows(p, "terminals"),
            rows(&p["port_map"], "ports"),
            rows(p, "connections"),
        ]
        .into_iter()
        .flatten()
        .find(|r| r["id"] == id)
        .or_else(|| self.project()["design"]["masters"].get(id))
        .or_else(|| {
            rows(&self.project()["technology"], "layers")
                .iter()
                .find(|r| r["layer_id"] == id)
        })
        .or_else(|| self.project()["technology"]["materials"].get(id))
        .or_else(|| {
            rows(&self.project()["system_spec"], "requirements")
                .iter()
                .find(|r| r["id"] == id)
        })
        .or_else(|| {
            (id == "system_spec.frequency").then(|| &self.project()["system_spec"]["frequency"])
        })
    }
    pub fn select(&mut self, id: &str) -> Result<()> {
        if self.entity(id).is_none() {
            return Err("Unknown array entity; selection retained".into());
        }
        self.selected = id.into();
        Ok(())
    }
    pub fn owner(&self) -> &str {
        let Some(e) = self.entity(&self.selected) else {
            return "";
        };
        e["owner_component_id"]
            .as_str()
            .or(e["component_id"].as_str())
            .unwrap_or(&self.selected)
    }
    pub fn toggle_layer(&mut self, id: &str) -> Result<()> {
        if !rows(&self.project()["technology"], "layers")
            .iter()
            .any(|r| r["layer_id"] == id)
        {
            return Err("Unknown array layer".into());
        }
        if self.hidden_layers.iter().any(|s| s == id) {
            self.hidden_layers.retain(|s| s != id)
        } else {
            self.hidden_layers.push(id.into())
        }
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        self.validate_submission()?;
        self.beam.validate(self.id())?;
        if self
            .request_key
            .as_ref()
            .is_some_and(|s| s.is_empty() || s.len() > 200)
        {
            return Err("Invalid retained array transaction identity".into());
        }
        if self.pending.len() > 512
            || self
                .pending
                .iter()
                .any(|(k, v)| k.len() > 256 || v.len() > 8192)
        {
            return Err("Array text drafts exceed bounded limits".into());
        }
        if self.entity(&self.selected).is_none() {
            return Err("Saved array selection has no owner".into());
        }
        let mut layers = std::collections::BTreeSet::new();
        for id in &self.hidden_layers {
            if !layers.insert(id)
                || !rows(&self.project()["technology"], "layers")
                    .iter()
                    .any(|l| l["layer_id"] == *id)
            {
                return Err("Saved hidden layers are unknown or repeated".into());
            }
        }
        if self.bits.len() != 16 || self.bits.iter().any(|v| *v > 1) {
            return Err("Array word requires exactly sixteen bits".into());
        }
        draft::validate(self, self.draft.as_ref())
    }
    pub fn stage_parameter(
        &mut self,
        scope: &str,
        entity: &str,
        name: &str,
        raw: &str,
        clear: bool,
    ) -> Result<()> {
        self.editable()?;
        let next = draft::stage_parameter(self, scope, entity, name, raw, clear)?;
        if self.draft != next {
            self.request_key = None;
        }
        self.draft = next;
        Ok(())
    }
    pub fn stage_technology(&mut self, op: Value) -> Result<()> {
        self.editable()?;
        let next = Some(draft::stage_technology(self, op)?);
        if self.draft != next {
            self.request_key = None;
        }
        self.draft = next;
        Ok(())
    }
    pub fn stage_requirement(&mut self, entity: &str, raw: &str, rationale: &str) -> Result<()> {
        self.editable()?;
        let next = draft::stage_requirement(self, entity, raw, rationale)?;
        if self.draft != next {
            self.request_key = None;
        }
        self.draft = next;
        Ok(())
    }
    pub fn undo(&mut self) {
        if self.submission.is_some() {
            return;
        }
        self.request_key = None;
        if let Some(d) = &mut self.draft {
            let e = d["edits"].as_array_mut().unwrap();
            e.pop();
            if e.is_empty() {
                self.draft = None
            } else {
                let technology = e.iter().any(|v| v["scope"] == "technology");
                let band = e.iter().any(|v| v["scope"] == "system");
                if !technology {
                    d.as_object_mut().unwrap().remove("technology_context");
                }
                if !band {
                    d.as_object_mut().unwrap().remove("band_context");
                }
            }
        }
    }
    pub fn transaction(&self, key: &str) -> Result<Value> {
        draft::transaction(self, key)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub selected_design: String,
    pub designs: BTreeMap<String, Work>,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub zoom: f64,
    pub pane: String,
}
impl Default for Session {
    fn default() -> Self {
        let w = Work::open(include_str!("development-seed.json"))
            .expect("Canonical recorded development seed");
        let id = w.id().to_string();
        Self {
            schema: "metaclaw.rust-array-session/1".into(),
            selected_design: id.clone(),
            designs: BTreeMap::from([(id, w)]),
            yaw_deg: 30.,
            pitch_deg: 40.,
            zoom: 1.,
            pane: "copper".into(),
        }
    }
}
impl Session {
    pub fn work(&self) -> &Work {
        &self.designs[&self.selected_design]
    }
    pub fn work_mut(&mut self) -> &mut Work {
        self.designs
            .get_mut(&self.selected_design)
            .expect("Validated selection")
    }
    pub fn open(&mut self, raw: &str) -> Result<()> {
        let mut w = Work::open(raw)?;
        let id = w.id().to_string();
        if self.designs.get(&id).is_some_and(|old| {
            old.submission.is_some()
                || old.beam.pending.is_some()
                || old.draft.is_some()
                || !old.pending.is_empty()
        }) {
            return Err("This design has retained drafts. Export or explicitly discard them before replacing its recorded bundle".into());
        }
        if self.designs.len() >= 4 && !self.designs.contains_key(&id) {
            return Err(
                "Four retained array designs are open; export work before opening another".into(),
            );
        }
        if let Some(old) = self.designs.get(&id) {
            w.beam = old.beam.clone();
        }
        self.designs.insert(id.clone(), w);
        self.selected_design = id;
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        if self.schema != "metaclaw.rust-array-session/1"
            || self.designs.is_empty()
            || self.designs.len() > 4
            || !self.designs.contains_key(&self.selected_design)
        {
            return Err("Invalid array session ownership".into());
        }
        if !self.yaw_deg.is_finite()
            || !(-180. ..=180.).contains(&self.yaw_deg)
            || !self.pitch_deg.is_finite()
            || !(5. ..=85.).contains(&self.pitch_deg)
            || !self.zoom.is_finite()
            || !(0.5..=4.).contains(&self.zoom)
            || !["copper", "circuit", "stack"].contains(&self.pane.as_str())
        {
            return Err("Invalid array view state".into());
        }
        for (id, w) in &self.designs {
            if w.id() != id {
                return Err("Array design owner differs".into());
            }
            w.validate()?
        }
        Ok(())
    }
    pub fn restore(raw: &str) -> Result<Self> {
        let value = crate::document::decode(raw, MAX_SESSION, 2_000_000)?;
        let mut session: Self =
            serde_json::from_value(value).map_err(|_| "Saved array session is incomplete")?;
        for w in session.designs.values_mut() {
            w.bundle = admission::bundle(&w.source)?;
        }
        session.validate()?;
        Ok(session)
    }
    pub fn persist(&self) -> Result<String> {
        self.validate()?;
        let s = serde_json::to_string(self).map_err(|_| "Array session serialization failed")?;
        if s.len() > MAX_SESSION {
            return Err("Array session exceeds 72 MiB".into());
        }
        Ok(s)
    }
    /// Original production view/draft format. Geometry remains in the separate
    /// untouched bundle, as required by the original browser session contract.
    pub fn export_drafts(&self) -> Result<String> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(&json!({"schema":"metahz.rfic-array4x4-session/1","design_id":self.selected_design,"context":"physical","grid_orientation":"physical_y_up","hidden_layer_ids":self.work().hidden_layers,"selected_entity_ids":[self.work().selected],"project_manager_id":self.work().selected,"designs":self.designs.iter().map(|(id,w)|(id,json!({"bits":w.bits,"draft":w.draft}))).collect::<BTreeMap<_,_>>() })).unwrap())
    }
    pub fn import_drafts(&mut self, raw: &str) -> Result<()> {
        let v = crate::document::decode(raw, 2 * 1024 * 1024, 100_000)?;
        if v["schema"] != "metahz.rfic-array4x4-session/1" {
            return Err("Open the original array view/draft session format".into());
        }
        let mut next = self.clone();
        let selected = text(&v["design_id"]);
        if !next.designs.contains_key(selected) {
            return Err(
                "Open the exact design bundle before importing its view/draft session".into(),
            );
        }
        for (id, item) in v["designs"]
            .as_object()
            .ok_or("Missing array session designs")?
        {
            let w = next
                .designs
                .get_mut(id)
                .ok_or("Open every referenced design bundle before importing its drafts")?;
            w.editable()?;
            w.bits = serde_json::from_value(item["bits"].clone())
                .map_err(|_| "Invalid array phase bits")?;
            w.draft = if item["draft"].is_null() {
                None
            } else {
                Some(item["draft"].clone())
            };
            w.pending.clear();
            w.request_key = None;
        }
        next.selected_design = selected.into();
        next.work_mut().hidden_layers = serde_json::from_value(v["hidden_layer_ids"].clone())
            .map_err(|_| "Invalid hidden layer list")?;
        if let Some(id) = v["selected_entity_ids"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(Value::as_str)
        {
            next.work_mut().select(id)?;
        }
        next.validate()?;
        *self = next;
        Ok(())
    }
}
