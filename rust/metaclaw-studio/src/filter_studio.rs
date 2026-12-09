//! Filter Studio desktop workspace (original `/filter` Studio on
//! `filterlib.branched_studio`).
//!
//! The draft specification, search budget and explicit physical design form one
//! committed, engine-normalized model with named copies; edited text fields wait as
//! pending edits until applied together. Bounded direct evaluation of one exact design
//! runs the actual Rust engine in the page. Searches are jobs owned by the paired
//! runtime: the exact request is saved before the sole POST and reconciled by its
//! client request identity. Results show only for the specification and design that
//! produced them; nothing is cached, synthesized or replayed.
pub mod analysis;
pub mod contract;
pub mod edit;
pub mod engine;
pub mod plots;
pub mod view;

use crate::model::{Result, same_data};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const STORAGE: &str = "filter-studio";
pub const SCHEMA: &str = "metahz.filter-studio-desktop/1";
pub const WORK_SCHEMA: &str = "metahz.filter-studio-work/1";
pub const HEADLINE: &str = "three-path-divider-2g45";
pub const MAX_MODELS: usize = 32;
const MAX_SESSION: usize = 2 << 20;

pub fn text(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
/// FNV-1a of canonical data (sorted keys, numbers as binary64). It binds rendered plots
/// to their exact inputs in the DOM; it is not a security digest.
pub fn key(v: &Value) -> String {
    fn canon(v: &Value, out: &mut String) {
        match v {
            Value::Object(o) => {
                let mut keys: Vec<&String> = o.keys().collect();
                keys.sort();
                out.push('{');
                for k in keys {
                    out.push_str(&serde_json::to_string(k).unwrap_or_default());
                    out.push(':');
                    canon(&o[k], out);
                    out.push(',');
                }
                out.push('}');
            }
            Value::Array(a) => {
                out.push('[');
                for x in a {
                    canon(x, out);
                    out.push(',');
                }
                out.push(']');
            }
            Value::Number(n) => out.push_str(&format!("{:?}", n.as_f64().unwrap_or(f64::NAN))),
            other => out.push_str(&other.to_string()),
        }
    }
    let mut s = String::new();
    canon(v, &mut s);
    fingerprint(&s)
}
pub fn fingerprint(text: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// One complete editable model: committed spec, search budget and explicit design.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub spec: Value,
    pub search: Value,
    pub design: Option<Value>,
    pub preset: Option<String>,
}
impl Model {
    pub fn validate(&self) -> Result<()> {
        engine::normalize(&self.spec)?;
        edit::check_search(&self.search)?;
        if let Some(design) = &self.design {
            edit::check_design(design)?;
        }
        if self.preset.as_deref().is_some_and(|p| !crate::model::identifier(p)) {
            return Err("Invalid preset reference".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Named {
    pub name: String,
    pub model: Model,
}
fn name_ok(name: &str) -> bool {
    (1..=80).contains(&name.chars().count()) && name.trim() == name && !name.chars().any(char::is_control)
}
pub fn preset_model(presets: &Value, id: &str) -> Result<Model> {
    let preset = presets["presets"]
        .as_array()
        .and_then(|a| a.iter().find(|p| p["id"] == id))
        .ok_or("Unknown engine preset")?;
    let search = if preset["search"].is_object() { preset["search"].clone() } else { edit::default_search() };
    edit::check_search(&search)?;
    Ok(Model { spec: engine::normalize(&preset["spec"])?, search, design: None, preset: Some(id.into()) })
}
fn fallback_model() -> Model {
    let raw = json!({"f_start_hz": 2.0e9, "f_stop_hz": 3.0e9, "points": 61,
        "topology": {"kind": "cascade", "resonators_per_path": [3]},
        "mask": {"passbands": [{"start_hz": 2.4e9, "stop_hz": 2.5e9}],
                 "stopbands": [{"start_hz": 2.0e9, "stop_hz": 2.2e9, "max_s21_db": -20.0}]}});
    Model { spec: engine::normalize(&raw).unwrap_or(raw), search: edit::default_search(), design: None, preset: None }
}

/// The portable workspace document: draft, previous draft and named models.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Work {
    pub schema: String,
    pub revision: u64,
    pub draft: Model,
    pub previous: Option<Model>,
    pub models: Vec<Named>,
}
impl Default for Work {
    fn default() -> Self {
        Self::from_presets(&engine::presets().unwrap_or(Value::Null))
    }
}
impl Work {
    pub fn from_presets(presets: &Value) -> Self {
        Self {
            schema: WORK_SCHEMA.into(),
            revision: 1,
            draft: preset_model(presets, HEADLINE).unwrap_or_else(|_| fallback_model()),
            previous: None,
            models: Vec::new(),
        }
    }
    pub fn validate(&self) -> Result<()> {
        if self.schema != WORK_SCHEMA || self.revision == 0 || self.models.len() > MAX_MODELS {
            return Err("Unsupported filter workspace".into());
        }
        self.draft.validate()?;
        if let Some(previous) = &self.previous {
            previous.validate()?;
        }
        let mut names = BTreeSet::new();
        for named in &self.models {
            if !name_ok(&named.name) || !names.insert(named.name.as_str()) {
                return Err("Named filter models need distinct names of 1–80 characters".into());
            }
            named.model.validate()?;
        }
        Ok(())
    }
    fn from_value(v: Value) -> Result<Self> {
        let mut work: Work = serde_json::from_value(v).map_err(|e| e.to_string())?;
        for model in std::iter::once(&mut work.draft)
            .chain(work.previous.iter_mut())
            .chain(work.models.iter_mut().map(|n| &mut n.model))
        {
            model.spec = engine::normalize(&model.spec)?;
        }
        work.validate()?;
        Ok(work)
    }
    pub fn parse(raw: &str) -> Result<Self> {
        Self::from_value(crate::document::decode(raw, 4 << 20, 400_000)?)
    }
    pub fn portable(&self) -> Result<String> {
        self.validate()?;
        metaclaw_contracts::yaml_output::encode_with_nodes(&json!(self), 4 << 20, 400_000).map_err(|e| e.to_string())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub base: String,
    pub namespace: String,
}
impl Owner {
    pub fn validate(&self) -> Result<()> {
        // Reuse the exact loopback-origin parser of the other runtime-owned workspaces.
        crate::amplifier::remote::Owner { base: self.base.clone(), namespace: "0".repeat(32) }
            .validate()
            .map_err(|_| "Filter runtime owner must be an exact loopback origin".to_string())?;
        if !contract::namespace(&self.namespace) {
            return Err("Invalid filter runtime namespace".into());
        }
        Ok(())
    }
}
/// The exact search request, durable before its sole POST.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    pub owner: Owner,
    pub body: Value,
}
/// Reference to one runtime-owned search; results are re-read from the runtime.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub owner: Owner,
    pub job_id: String,
    pub client_request_id: Option<String>,
    pub spec: Value,
    pub search: Value,
    /// Last status read from the runtime; refresh for the authority.
    pub status: String,
}
impl Run {
    pub fn validate(&self) -> Result<()> {
        self.owner.validate()?;
        if !contract::job_id(&self.job_id)
            || self.client_request_id.as_deref().is_some_and(|id| !contract::request_id(id))
            || !contract::STATUSES.contains(&self.status.as_str())
            || self.spec["schema"] != engine::SPEC_SCHEMA
            || !self.search.is_object()
        {
            return Err("Saved filter run reference is invalid".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ViewState {
    pub candidate: Option<String>,
    pub follow_best: bool,
    /// `s` (S-parameters) or `delay` (group delay).
    pub quantity: String,
    pub index: Option<u32>,
    pub step: Option<String>,
}
impl Default for ViewState {
    fn default() -> Self {
        Self { candidate: None, follow_best: true, quantity: "s".into(), index: None, step: None }
    }
}
impl ViewState {
    fn validate(&self) -> Result<()> {
        if !matches!(self.quantity.as_str(), "s" | "delay")
            || self.candidate.as_deref().is_some_and(|c| !contract::candidate_id(c))
            || self.step.as_deref().is_some_and(|s| !analysis::STEPS.iter().any(|(id, _)| *id == s))
            || self.index.is_some_and(|i| i > 100_000)
        {
            return Err("Invalid saved filter view".into());
        }
        Ok(())
    }
}
/// A bounded evaluation by this page's engine, bound to its exact inputs. Never persisted.
#[derive(Clone, Debug)]
pub struct Local {
    pub spec: Value,
    pub design: Option<Value>,
    pub candidate: Value,
}
/// The displayed candidate with the spec whose mask it was computed against.
pub struct Shown<'a> {
    pub candidate: &'a Value,
    pub spec: &'a Value,
    /// `best`, `search`, `observed`, `manual`, `seed` or `control`.
    pub tag: &'static str,
    /// The owning runtime still holds it for export.
    pub exportable: bool,
}
pub enum ExportPlan {
    Runtime { job: String, candidate: String, format: String },
    Local(engine::Export),
}
/// Inputs of the explicit report controls (text as typed; validated when run).
pub const REPORT_INPUTS: [&str; 5] = ["mc.samples", "mc.length_errors", "mc.seed", "loss.conductor", "loss.tan_d"];
/// One explicit engine report, bound to the exact inputs it was computed from:
/// candidate, spec and design keys (for `readback`, the pasted text's fingerprint).
/// Never persisted; any committed draft change clears it.
#[derive(Clone, Debug)]
pub struct Report {
    /// `ablation`, `conditions`, `monte_carlo` or `readback`.
    pub kind: String,
    pub candidate: Option<String>,
    pub spec: String,
    pub design: String,
    pub params: Value,
    pub value: Value,
}
fn numbers(text: Option<&String>, default: &[f64], range: (f64, f64), max: usize, label: &str) -> Result<Vec<f64>> {
    let Some(text) = text.map(|t| t.trim()).filter(|t| !t.is_empty()) else {
        return Ok(default.to_vec());
    };
    if text.eq_ignore_ascii_case("none") {
        return Ok(Vec::new());
    }
    let values = text.split(',').map(|part| edit::parse(part, label)).collect::<Result<Vec<f64>>>()?;
    if values.len() > max || values.iter().any(|v| !(range.0..=range.1).contains(v)) {
        return Err(format!("{label} must list at most {max} values from {} to {}", range.0, range.1));
    }
    Ok(values)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub work: Work,
    pub pending: BTreeMap<String, String>,
    pub design_pending: BTreeMap<String, String>,
    pub view: ViewState,
    pub owner: Option<Owner>,
    pub request: Option<Pending>,
    pub run: Option<Run>,
    pub run_choice: String,
    pub name_draft: String,
    #[serde(default)]
    pub report_inputs: BTreeMap<String, String>,
    #[serde(skip)]
    pub presets: Value,
    #[serde(skip)]
    pub report: Option<Report>,
    #[serde(skip)]
    pub local: Option<Local>,
    #[serde(skip)]
    pub job: Option<Value>,
    #[serde(skip)]
    pub caps: Option<Value>,
    /// Fingerprint of the pairing the capabilities were read for (memory only).
    #[serde(skip)]
    pub identity: Option<String>,
    #[serde(skip)]
    pub runs: Vec<Value>,
    #[serde(skip)]
    pub runs_more: bool,
    #[serde(skip)]
    pub observed: Vec<Value>,
    #[serde(skip)]
    pub samples: Vec<analysis::Sample>,
    #[serde(skip)]
    pub follow: bool,
    #[serde(skip)]
    pub failures: u32,
    #[serde(skip)]
    pub verification: Option<Value>,
}
impl Default for Session {
    fn default() -> Self {
        let presets = engine::presets().unwrap_or(Value::Null);
        Self {
            schema: SCHEMA.into(),
            work: Work::from_presets(&presets),
            pending: BTreeMap::new(),
            design_pending: BTreeMap::new(),
            view: ViewState::default(),
            owner: None,
            request: None,
            run: None,
            run_choice: String::new(),
            name_draft: String::new(),
            report_inputs: BTreeMap::new(),
            presets,
            report: None,
            local: None,
            job: None,
            caps: None,
            identity: None,
            runs: Vec::new(),
            runs_more: false,
            observed: Vec::new(),
            samples: Vec::new(),
            follow: false,
            failures: 0,
            verification: None,
        }
    }
}
fn exportable_ids(job: &Value) -> BTreeSet<&str> {
    let mut ids = BTreeSet::new();
    for c in [&job["best"], &job["result"]["best"]] {
        if let Some(id) = c["id"].as_str() {
            ids.insert(id);
        }
    }
    for key in ["candidates", "controls"] {
        for c in job["result"][key].as_array().into_iter().flatten() {
            if let Some(id) = c["id"].as_str() {
                ids.insert(id);
            }
        }
    }
    ids
}
fn listed_push<'a>(out: &mut Vec<(&'static str, &'a Value)>, seen: &mut BTreeSet<String>, tag: &'static str, c: &'a Value) {
    if c.is_object()
        && let Some(id) = c["id"].as_str()
        && seen.insert(id.to_string())
    {
        out.push((tag, c));
    }
}
fn fitness(c: &Value) -> f64 {
    c["fitness"].as_f64().unwrap_or(f64::INFINITY)
}

impl Session {
    pub fn validate(&self) -> Result<()> {
        if self.schema != SCHEMA {
            return Err("Unsupported Filter Studio desktop state".into());
        }
        self.work.validate()?;
        if self.pending.len() > 400 || self.pending.iter().any(|(k, v)| !edit::pending_key(k) || v.chars().count() > 200) {
            return Err("Invalid pending filter fields".into());
        }
        if self.design_pending.len() > 512
            || self.design_pending.iter().any(|(k, v)| !edit::parameter(k) || v.chars().count() > 64)
        {
            return Err("Invalid pending design parameters".into());
        }
        self.view.validate()?;
        if let Some(owner) = &self.owner {
            owner.validate()?;
        }
        if let Some(p) = &self.request {
            p.owner.validate()?;
            if self.owner.as_ref() != Some(&p.owner) {
                return Err("The saved search request belongs to another runtime".into());
            }
            contract::submission(&p.body)?;
        }
        if let Some(r) = &self.run {
            r.validate()?;
            if self.owner.as_ref() != Some(&r.owner) {
                return Err("The saved run belongs to another runtime".into());
            }
        }
        if (!self.run_choice.is_empty() && !contract::job_id(&self.run_choice)) || self.name_draft.chars().count() > 80 {
            return Err("Invalid saved filter selection".into());
        }
        if self.report_inputs.iter().any(|(k, v)| !REPORT_INPUTS.contains(&k.as_str()) || v.chars().count() > 120) {
            return Err("Invalid saved report inputs".into());
        }
        Ok(())
    }
    pub fn persist(&self) -> Result<String> {
        self.validate()?;
        let raw = serde_json::to_string(self).map_err(|e| e.to_string())?;
        if raw.len() > MAX_SESSION {
            return Err("Filter workspace exceeds 2 MiB".into());
        }
        Ok(raw)
    }
    pub fn restore(raw: &str) -> Result<Self> {
        let v = crate::document::decode(raw, MAX_SESSION, 400_000)?;
        let mut s: Self = serde_json::from_value(v).map_err(|e| e.to_string())?;
        s.presets = engine::presets()?;
        s.validate()?;
        Ok(s)
    }

    pub fn running(&self) -> bool {
        self.run.as_ref().is_some_and(|r| r.status == "running")
    }
    pub fn locked(&self) -> bool {
        self.request.is_some() || self.running()
    }
    pub fn editable(&self) -> Result<()> {
        if self.request.is_some() {
            return Err("A saved search request awaits reconciliation; find it, retry it exactly, or release it before editing".into());
        }
        if self.running() {
            return Err("The owned search is running; stop it or wait for it to finish before editing".into());
        }
        Ok(())
    }
    fn quiet(&self) -> Result<()> {
        self.editable()?;
        if !self.pending.is_empty() || !self.design_pending.is_empty() {
            return Err("Apply or discard the pending fields first".into());
        }
        Ok(())
    }
    pub fn local_allowed(&self) -> Result<()> {
        if self.running() {
            return Err("A runtime search is running on this computer; local evaluation waits so the search keeps its time budget".into());
        }
        Ok(())
    }
    fn bump(&mut self) -> Result<()> {
        self.work.revision = self.work.revision.checked_add(1).ok_or("Draft revision exhausted")?;
        Ok(())
    }
    pub fn substrates(&self) -> Vec<Value> {
        self.presets["substrates"].as_array().cloned().unwrap_or_default()
    }
    pub fn preset(&self, id: &str) -> Option<&Value> {
        self.presets["presets"].as_array()?.iter().find(|p| p["id"] == id)
    }
    /// The preset whose spec is exactly this spec (its story and claim limits apply).
    pub fn preset_for(&self, spec: &Value) -> Option<&Value> {
        self.presets["presets"].as_array()?.iter().find(|p| same_data(&p["spec"], spec))
    }
    fn preset_id(&self, spec: &Value) -> Option<String> {
        self.preset_for(spec).and_then(|p| p["id"].as_str()).map(str::to_string)
    }
    fn store_draft(&mut self, model: Model) -> Result<()> {
        model.validate()?;
        let old = std::mem::replace(&mut self.work.draft, model);
        if old != self.work.draft {
            self.work.previous = Some(old);
            self.bump()?;
        }
        self.design_pending.clear();
        self.view.index = None;
        self.changed();
        Ok(())
    }
    /// Committed input changed: results derived from the earlier input are cleared.
    fn changed(&mut self) {
        self.verification = None;
        self.report = None;
    }
    fn commit(&mut self, spec: Value, search: Value) -> Result<bool> {
        let changed = !same_data(&spec, &self.work.draft.spec) || !same_data(&search, &self.work.draft.search);
        if changed {
            self.work.draft.preset = self.preset_id(&spec);
            self.work.draft.spec = spec;
            self.work.draft.search = search;
            self.bump()?;
            self.changed();
        }
        Ok(changed)
    }

    pub fn set_pending(&mut self, key: &str, value: String) -> Result<()> {
        self.editable()?;
        if !edit::pending_key(key) || value.chars().count() > 200 {
            return Err("Unknown or oversized filter field".into());
        }
        if self.pending.len() >= 400 && !self.pending.contains_key(key) {
            return Err("Too many pending fields; apply or discard them".into());
        }
        self.pending.insert(key.into(), value);
        Ok(())
    }
    pub fn set_design_pending(&mut self, name: &str, value: String) -> Result<()> {
        self.editable()?;
        let known = self.work.draft.design.as_ref().is_some_and(|d| d.get(name).is_some());
        if !edit::parameter(name) || !known || value.chars().count() > 64 {
            return Err("Unknown design parameter".into());
        }
        self.design_pending.insert(name.into(), value);
        Ok(())
    }
    pub fn validate_pending(&self) -> Result<String> {
        self.editable()?;
        let (spec, search) = edit::apply(&self.work.draft.spec, &self.work.draft.search, &self.pending, &self.substrates())?;
        let problems = edit::control_problems(&spec, &search);
        Ok(if problems.is_empty() {
            format!("{} pending field(s) pass the engine's specification validation together. Nothing was committed.", self.pending.len())
        } else {
            format!("Pending fields are admissible, but a search would be refused: {}", problems.join(" "))
        })
    }
    pub fn apply_pending(&mut self) -> Result<String> {
        self.editable()?;
        if self.pending.is_empty() {
            return Ok("No pending fields to apply.".into());
        }
        let (spec, search) = edit::apply(&self.work.draft.spec, &self.work.draft.search, &self.pending, &self.substrates())?;
        let changed = self.commit(spec, search)?;
        self.pending.clear();
        Ok(if changed {
            "Pending fields committed together after the engine's validation. Results of earlier specifications stay with them and are hidden."
        } else {
            "Pending fields matched the committed draft; nothing changed."
        }
        .into())
    }
    pub fn discard_pending(&mut self) -> String {
        let n = self.pending.len();
        self.pending.clear();
        format!("{n} pending field(s) discarded; the committed draft is unchanged.")
    }
    /// Structural specification edits, each committed only after engine normalization.
    pub fn structure(&mut self, action: &str, index: Option<usize>) -> Result<String> {
        self.quiet()?;
        let item = || index.ok_or_else(|| "Choose an item".to_string());
        let spec = &self.work.draft.spec;
        let next = match action {
            "add-pass" => edit::add_band(spec, true)?,
            "add-stop" => edit::add_band(spec, false)?,
            "remove-pass" => edit::remove_band(spec, true, item()?)?,
            "remove-stop" => edit::remove_band(spec, false, item()?)?,
            "add-cross" => edit::add_cross(spec).ok_or("No further cross coupling fits the single-layer layout rules")?,
            "remove-cross" => edit::remove_cross(spec, item()?)?,
            "corners-single" => edit::set_corners(spec, "single")?,
            "corners-combined" => edit::set_corners(spec, "combined")?,
            "corners-default" => edit::set_corners(spec, "default")?,
            "add-corner" => edit::set_corners(spec, "add")?,
            "remove-corner" => edit::remove_corner(spec, item()?)?,
            "remove-seed" => edit::without_seed(spec),
            _ => return Err("Unknown specification edit".into()),
        };
        let problems = edit::cross_problems(&next);
        if !problems.is_empty() {
            return Err(problems.join(" "));
        }
        let normalized = engine::normalize(&next)?;
        let search = self.work.draft.search.clone();
        self.commit(normalized, search)?;
        Ok("Specification edited and committed after the engine's validation; no evaluation was run.".into())
    }
    pub fn open_preset(&mut self, id: &str) -> Result<String> {
        self.quiet()?;
        let model = preset_model(&self.presets, id)?;
        self.store_draft(model)?;
        self.view = ViewState::default();
        Ok(format!("Preset {id} opened as the draft with its own search budget; the previous draft is kept. No evaluation was run."))
    }
    pub fn save_model(&mut self) -> Result<String> {
        let name = self.name_draft.trim().to_string();
        if !name_ok(&name) {
            return Err("Name the model with 1–80 characters".into());
        }
        let model = self.work.draft.clone();
        if let Some(slot) = self.work.models.iter_mut().find(|n| n.name == name) {
            slot.model = model;
        } else {
            if self.work.models.len() >= MAX_MODELS {
                return Err(format!("At most {MAX_MODELS} named models; delete one first"));
            }
            self.work.models.push(Named { name: name.clone(), model });
        }
        Ok(format!("Committed draft saved as named model “{name}”. Pending fields were not included."))
    }
    pub fn open_model(&mut self, index: usize) -> Result<String> {
        self.quiet()?;
        let named = self.work.models.get(index).cloned().ok_or("That named model no longer exists")?;
        self.store_draft(named.model)?;
        Ok(format!("Named model “{}” opened as the draft; the previous draft is kept.", named.name))
    }
    pub fn delete_model(&mut self, index: usize) -> Result<String> {
        if index >= self.work.models.len() {
            return Err("That named model no longer exists".into());
        }
        let named = self.work.models.remove(index);
        Ok(format!("Named model “{}” deleted; the draft is unchanged.", named.name))
    }
    pub fn swap_previous(&mut self) -> Result<String> {
        self.quiet()?;
        let previous = self.work.previous.take().ok_or("No previous draft is kept")?;
        let current = std::mem::replace(&mut self.work.draft, previous);
        self.work.previous = Some(current);
        self.bump()?;
        self.view.index = None;
        self.changed();
        Ok("Previous draft reopened; the draft it replaced is now the previous draft.".into())
    }

    /// Runtime readback bound to the current draft spec; other specs' results stay hidden.
    pub fn bound_job(&self) -> Option<&Value> {
        let run = self.run.as_ref()?;
        let job = self.job.as_ref()?;
        (job["job_id"] == run.job_id.as_str() && same_data(&run.spec, &self.work.draft.spec)).then_some(job)
    }
    pub fn bound_local(&self) -> Option<&Local> {
        self.local.as_ref().filter(|l| same_data(&l.spec, &self.work.draft.spec))
    }
    /// Best so far, the result's candidates by fitness, polled bests, then local designs.
    pub fn listed(&self) -> Vec<(&'static str, &Value)> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        if let Some(job) = self.bound_job() {
            let best = if job["result"]["best"].is_object() { &job["result"]["best"] } else { &job["best"] };
            listed_push(&mut out, &mut seen, "best", best);
            let mut found: Vec<&Value> = job["result"]["candidates"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
            found.sort_by(|a, b| fitness(a).total_cmp(&fitness(b)));
            for c in found {
                listed_push(&mut out, &mut seen, "search", c);
            }
            let mut observed: Vec<&Value> = self.observed.iter().collect();
            observed.sort_by(|a, b| fitness(a).total_cmp(&fitness(b)));
            for c in observed {
                listed_push(&mut out, &mut seen, "observed", c);
            }
        }
        if let Some(local) = self.bound_local() {
            listed_push(&mut out, &mut seen, if local.design.is_some() { "manual" } else { "seed" }, &local.candidate);
        }
        out
    }
    pub fn controls(&self) -> &[Value] {
        self.bound_job().and_then(|j| j["result"]["controls"].as_array()).map(Vec::as_slice).unwrap_or(&[])
    }
    pub fn best_id(&self) -> Option<String> {
        self.listed().into_iter().find(|(tag, _)| *tag == "best").map(|(_, c)| text(&c["id"]).to_string())
    }
    fn shown_from<'a>(&'a self, tag: &'static str, candidate: &'a Value) -> Option<Shown<'a>> {
        let spec = match tag {
            "manual" | "seed" => &self.bound_local()?.spec,
            _ => &self.run.as_ref()?.spec,
        };
        let exportable = matches!(tag, "best" | "search")
            && self.bound_job().is_some_and(|job| exportable_ids(job).contains(text(&candidate["id"])));
        Some(Shown { candidate, spec, tag, exportable })
    }
    pub fn candidate(&self, id: &str) -> Option<Shown<'_>> {
        if let Some(c) = self.controls().iter().find(|c| c["id"] == id) {
            let spec = if c["control_spec"].is_object() { &c["control_spec"] } else { &self.work.draft.spec };
            return Some(Shown { candidate: c, spec, tag: "control", exportable: true });
        }
        let (tag, candidate) = self.listed().into_iter().find(|(_, c)| c["id"] == id)?;
        self.shown_from(tag, candidate)
    }
    pub fn shown(&self) -> Option<Shown<'_>> {
        let best = self.best_id();
        let wanted = if self.view.follow_best && best.is_some() { best } else { self.view.candidate.clone() };
        if let Some(id) = wanted
            && let Some(found) = self.candidate(&id)
        {
            return Some(found);
        }
        let (tag, candidate) = self.listed().first().copied()?;
        self.shown_from(tag, candidate)
    }
    pub fn select(&mut self, id: &str) -> Result<()> {
        if self.candidate(id).is_none() {
            return Err("That candidate is not shown for this draft".into());
        }
        self.view.follow_best = self.best_id().as_deref() == Some(id);
        self.view.candidate = Some(id.to_string());
        Ok(())
    }
    /// The inspected sample of a candidate (phasors and chart marker).
    pub fn inspected(&self, candidate: &Value) -> usize {
        let f = analysis::floats(&candidate["frequencies_hz"]);
        match self.view.index {
            Some(i) if (i as usize) < f.len() => i as usize,
            _ if f.is_empty() => 0,
            _ => analysis::nearest_index(&f, analysis::finite(&candidate["metrics"]["center_hz"]).unwrap_or(f[f.len() / 2])),
        }
    }

    pub fn adopt(&mut self, id: &str) -> Result<String> {
        self.quiet()?;
        let (candidate, spec, tag) = {
            let shown = self.candidate(id).ok_or("That candidate is not shown for this draft")?;
            (shown.candidate.clone(), shown.spec.clone(), shown.tag)
        };
        edit::check_design(&candidate["design"])?;
        if tag == "control" {
            let spec = engine::normalize(&spec)?;
            let preset = self.preset_id(&spec);
            let search = self.work.draft.search.clone();
            self.store_draft(Model { spec, search, design: Some(candidate["design"].clone()), preset })?;
            return Ok("The control's exact specification and drawn design are now the draft; the branched draft is kept as the previous draft. Evaluate to recompute it here.".into());
        }
        self.work.draft.design = Some(candidate["design"].clone());
        self.bump()?;
        self.design_pending.clear();
        self.changed();
        Ok(format!("Design of {id} adopted as the editable draft design. Edit its physical parameters, then evaluate that exact design."))
    }
    pub fn clear_design(&mut self) -> Result<String> {
        self.quiet()?;
        if self.work.draft.design.take().is_some() {
            self.bump()?;
            self.changed();
        }
        Ok("Draft design cleared; Evaluate seed uses the engine's coupling-matrix seed.".into())
    }
    pub fn discard_design(&mut self) -> String {
        self.design_pending.clear();
        "Pending design parameters discarded; the committed design is unchanged.".into()
    }
    /// Bounded engine evaluation of the committed spec's seed design.
    pub fn evaluate_seed(&mut self) -> Result<String> {
        self.local_allowed()?;
        if !self.pending.is_empty() {
            return Err("Apply or discard the pending fields first; evaluation uses the committed specification".into());
        }
        let spec = self.work.draft.spec.clone();
        let candidate = engine::evaluate(&spec, None)?;
        contract::candidate(&candidate)?;
        self.local = Some(Local { spec, design: None, candidate });
        self.view.follow_best = false;
        self.view.candidate = Some("seed-0".into());
        self.verification = None;
        Ok("Seed design from the coupling-matrix design equations evaluated by the actual Rust engine: a quasi-static microstrip network of the drawn dimensions, not a full-wave solve.".into())
    }
    /// Bounded engine evaluation of the exact draft design with its pending parameters;
    /// the design is committed only when the engine accepts it.
    pub fn evaluate_design(&mut self) -> Result<String> {
        self.local_allowed()?;
        self.editable()?;
        if !self.pending.is_empty() {
            return Err("Apply or discard the pending fields first; evaluation uses the committed specification".into());
        }
        let base = self.work.draft.design.clone().ok_or("No draft design; adopt a candidate's design first")?;
        let design = edit::apply_design(&base, &self.design_pending)?;
        let spec = self.work.draft.spec.clone();
        let candidate = engine::evaluate(&spec, Some(&design))?;
        contract::candidate(&candidate)?;
        if !same_data(&design, &base) {
            self.work.draft.design = Some(design.clone());
            self.bump()?;
        }
        self.design_pending.clear();
        self.local = Some(Local { spec, design: Some(design), candidate });
        self.view.follow_best = false;
        self.view.candidate = Some("manual-0".into());
        self.changed();
        Ok("Exact draft design evaluated by the actual Rust engine and committed; every plot shows this design's quasi-static response.".into())
    }
    /// Re-solves a runtime candidate's own design with this page's engine and records
    /// the largest sample differences; nothing replaces the runtime record.
    pub fn verify(&mut self) -> Result<String> {
        self.local_allowed()?;
        let (spec, candidate, tag) = {
            let shown = self.shown().ok_or("Select a search candidate first")?;
            (shown.spec.clone(), shown.candidate.clone(), shown.tag)
        };
        if matches!(tag, "manual" | "seed") {
            return Err("This design was evaluated by this page's engine already".into());
        }
        let again = engine::evaluate(&spec, Some(&candidate["design"]))?;
        let (fa, fb) = (analysis::floats(&again["frequencies_hz"]), analysis::floats(&candidate["frequencies_hz"]));
        let same_grid = fa.len() == fb.len() && fa.iter().zip(&fb).all(|(a, b)| (a - b).abs() <= 1e-6);
        let diff = |k: &str| {
            let (x, y) = (analysis::floats(&again[k]), analysis::floats(&candidate[k]));
            x.iter()
                .zip(&y)
                .filter(|(a, b)| a.is_finite() && b.is_finite())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max)
        };
        let (d21, d11) = (diff("s21_db"), diff("s11_db"));
        self.verification = Some(json!({
            "candidate": candidate["id"], "design": key(&candidate["design"]), "spec": key(&spec),
            "same_grid": same_grid, "max_s21_db": d21, "max_s11_db": d11,
            "margin_runtime": candidate["mask_margin_db"], "margin_local": again["mask_margin_db"],
            "engine": engine::identity(), "runtime_fidelity": candidate["fidelity"]
        }));
        Ok(if same_grid {
            format!("This page's engine re-solved the runtime design: max |ΔS21| {d21:.2e} dB and max |ΔS11| {d11:.2e} dB on the same grid. The runtime record is unchanged.")
        } else {
            "This page's engine re-solved the design, but its frequency grid differs from the runtime record; compare margins only.".into()
        })
    }

    /// Admits a capability document for this runtime origin; `Ok(true)` means a
    /// search may be submitted. An unavailable document never binds an owner.
    pub fn bind(&mut self, base: &str, caps: &Value) -> Result<bool> {
        let ready = contract::capabilities(caps)?;
        self.caps = Some(caps.clone());
        if caps["available"] != true {
            return Ok(false);
        }
        let owner = Owner { base: base.into(), namespace: text(&caps["namespace_id"]).into() };
        owner.validate()?;
        if self.owner.as_ref().is_some_and(|o| *o != owner) {
            if self.request.is_some() || self.run.is_some() {
                return Err("This workspace's search request or run belongs to another runtime namespace; reconcile or release it first".into());
            }
            self.runs.clear();
            self.run_choice.clear();
        }
        self.owner = Some(owner);
        Ok(ready)
    }
    pub fn search_ready(&self) -> bool {
        self.owner.as_ref().is_some_and(|o| {
            self.caps.as_ref().is_some_and(|c| {
                c["available"] == true
                    && c["search"]["available"] == true
                    && c["supports_client_request_id"] == true
                    && c["namespace_id"] == o.namespace.as_str()
            })
        })
    }
    pub fn start_problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Err(e) = self.editable() {
            out.push(e);
        }
        if !self.pending.is_empty() || !self.design_pending.is_empty() {
            out.push("Apply or discard the pending fields; a search uses only the committed draft.".into());
        }
        out.extend(edit::search_problems(&self.work.draft.search));
        out.extend(edit::control_problems(&self.work.draft.spec, &self.work.draft.search));
        if !self.search_ready() {
            out.push(match &self.caps {
                None => "Check the paired runtime's Filter Studio search owner first.".to_string(),
                Some(c) if c["available"] != true => format!("Runtime Filter Studio is unavailable: {}", text(&c["reason"])),
                Some(c) => format!("Runtime search is unavailable: {}", text(&c["search"]["reason"])),
            });
        }
        out
    }
    /// Saves the exact request (with its client identity) before the sole POST.
    pub fn begin_search(&mut self, client_request_id: &str) -> Result<Value> {
        let problems = self.start_problems();
        if !problems.is_empty() {
            return Err(problems.join(" "));
        }
        if !contract::request_id(client_request_id) {
            return Err("A secure 32-character request identity is required".into());
        }
        let owner = self.owner.clone().ok_or("Check the paired runtime first")?;
        // The engine's own pre-submission check, including each control's realizability.
        engine::validate_search(&self.work.draft.spec, &self.work.draft.search)?;
        let body = json!({"spec": self.work.draft.spec, "search": self.work.draft.search, "client_request_id": client_request_id});
        contract::submission(&body)?;
        self.request = Some(Pending { owner, body: body.clone() });
        Ok(body)
    }
    fn attach(&mut self, run: Run) {
        self.run_choice = run.job_id.clone();
        self.run = Some(run);
        self.job = None;
        self.observed.clear();
        self.samples.clear();
        self.verification = None;
        self.failures = 0;
        self.view.follow_best = true;
        self.view.candidate = None;
        self.view.index = None;
    }
    pub fn accept_start(&mut self, ack: &Value) -> Result<()> {
        let p = self.request.as_ref().ok_or("No durable filter search request")?;
        let (job_id, status) = contract::started(ack)?;
        if ack["client_request_id"] != p.body["client_request_id"] {
            return Err("The runtime acknowledged a different request identity".into());
        }
        let run = Run {
            owner: p.owner.clone(),
            job_id,
            client_request_id: Some(text(&p.body["client_request_id"]).into()),
            spec: p.body["spec"].clone(),
            search: p.body["search"].clone(),
            status,
        };
        run.validate()?;
        self.attach(run);
        self.request = None;
        Ok(())
    }
    /// A definitive refusal: the runtime did not accept the saved request.
    pub fn refuse_start(&mut self) {
        self.request = None;
    }
    /// `GET requests/<client_request_id>`: binds the exact saved request to its job.
    pub fn recover(&mut self, binding: &Value) -> Result<String> {
        contract::binding(binding)?;
        let p = self.request.as_ref().ok_or("No durable filter search request")?;
        if binding["client_request_id"] != p.body["client_request_id"]
            || binding["namespace_id"] != p.owner.namespace.as_str()
            || !same_data(&binding["body"], &p.body)
        {
            return Err("The runtime's saved request differs from this exact browser request".into());
        }
        let id = text(&binding["job_id"]).to_string();
        let status = if binding["status"].is_string() { binding["status"].clone() } else { json!("running") };
        self.accept_start(&json!({"job_id": id, "status": status, "client_request_id": binding["client_request_id"]}))?;
        Ok(id)
    }
    pub fn admit_job(&mut self, job: Value) -> Result<()> {
        contract::job(&job, None)?;
        let run = self.run.as_mut().ok_or("No owned filter run")?;
        if job["job_id"] != run.job_id.as_str() {
            return Err("The runtime returned a different search job".into());
        }
        if !same_data(&job["spec"], &run.spec) || !same_data(&job["search"], &run.search) {
            return Err("The runtime job differs from the exact specification and budget of this run".into());
        }
        run.status = text(&job["status"]).into();
        let running = run.status == "running";
        let best = if job["result"]["best"].is_object() { job["result"]["best"].clone() } else { job["best"].clone() };
        if best.is_object() {
            analysis::remember_best(&mut self.observed, best);
        }
        analysis::append_progress(&mut self.samples, &job["progress"]);
        if !running {
            self.follow = false;
        }
        self.failures = 0;
        self.job = Some(job);
        Ok(())
    }
    pub fn admit_stop(&self, reply: &Value) -> Result<()> {
        let run = self.run.as_ref().ok_or("No owned filter run")?;
        contract::stopped(reply, &run.job_id)
    }
    pub fn admit_runs(&mut self, list: &Value) -> Result<()> {
        let rows = contract::jobs(list)?.clone();
        self.runs = rows;
        self.runs_more = list["has_more"] == true;
        if !self.run_choice.is_empty()
            && self.run.as_ref().is_none_or(|r| r.job_id != self.run_choice)
            && !self.runs.iter().any(|r| r["job_id"] == self.run_choice.as_str())
        {
            self.run_choice.clear();
        }
        Ok(())
    }
    /// Reopens a saved run: its exact spec and budget become the draft (previous kept).
    pub fn open_run(&mut self, job: Value) -> Result<String> {
        self.quiet()?;
        contract::job(&job, None)?;
        let owner = self.owner.clone().ok_or("Check the paired runtime first")?;
        let run = Run {
            owner,
            job_id: text(&job["job_id"]).into(),
            client_request_id: None,
            spec: job["spec"].clone(),
            search: job["search"].clone(),
            status: text(&job["status"]).into(),
        };
        run.validate()?;
        let message = match engine::normalize(&run.spec).and_then(|_| edit::check_search(&run.search)) {
            Ok(()) => {
                let preset = self.preset_id(&run.spec);
                self.store_draft(Model { spec: run.spec.clone(), search: run.search.clone(), design: None, preset })?;
                "Saved run reopened: its exact specification and budget are the draft (the previous draft is kept). No search was started.".to_string()
            }
            Err(e) => format!(
                "Saved run reopened, but its specification is not admitted by this desktop's engine ({e}); its results stay hidden and the draft is unchanged."
            ),
        };
        self.attach(run);
        self.admit_job(job)?;
        Ok(message)
    }
    pub fn mark_gone(&mut self) -> String {
        let id = self.run.take().map(|r| r.job_id).unwrap_or_default();
        self.job = None;
        self.follow = false;
        self.observed.clear();
        self.samples.clear();
        if self.run_choice == id {
            self.run_choice.clear();
        }
        format!("Run {id} is no longer available to the connected runtime. The editor is unlocked; choose another saved run or start a new search.")
    }
    /// Gives up local reconciliation of an uncertain request. The runtime still lists
    /// any job it accepted under Saved runs, and it runs one search at a time.
    pub fn release_request(&mut self) -> Result<Value> {
        Ok(self.request.take().ok_or("No saved search request")?.body)
    }
    pub fn release_run(&mut self) -> Result<String> {
        let run = self.run.take().ok_or("No run is open")?;
        self.job = None;
        self.follow = false;
        Ok(format!("Run {} released from this workspace. The runtime keeps it; reopen it from Saved runs.", run.job_id))
    }
    pub fn restore_run_spec(&mut self) -> Result<String> {
        self.quiet()?;
        let run = self.run.as_ref().ok_or("No run is open")?;
        engine::normalize(&run.spec)?;
        let model = Model { spec: run.spec.clone(), search: run.search.clone(), design: None, preset: self.preset_id(&run.spec) };
        self.store_draft(model)?;
        Ok("The run's exact specification and budget are the draft again, so its results are shown.".into())
    }
    pub fn restore_local_spec(&mut self) -> Result<String> {
        self.quiet()?;
        let local = self.local.as_ref().ok_or("No local evaluation is kept")?;
        let model = Model {
            spec: local.spec.clone(),
            search: self.work.draft.search.clone(),
            design: local.design.clone(),
            preset: self.preset_id(&local.spec),
        };
        self.store_draft(model)?;
        Ok("The evaluated specification and design are the draft again, so that evaluation is shown.".into())
    }

    /// Runtime request lookup: `Ok(None)` when the runtime never accepted the saved
    /// request (`found: false`); otherwise the bound run's job identity.
    pub fn lookup(&mut self, reply: &Value) -> Result<Option<String>> {
        let p = self.request.as_ref().ok_or("No durable filter search request")?;
        let id = text(&p.body["client_request_id"]).to_string();
        if !contract::binding_found(reply, &id, &p.owner.namespace)? {
            return Ok(None);
        }
        self.recover(reply).map(Some)
    }

    pub fn set_report_input(&mut self, key: &str, value: String) -> Result<()> {
        if !REPORT_INPUTS.contains(&key) || value.chars().count() > 120 {
            return Err("Unknown or oversized report input".into());
        }
        self.report_inputs.insert(key.into(), value);
        Ok(())
    }
    /// Runs one report-only engine analysis on the shown candidate's exact design.
    /// Explicit and bounded: never part of rendering or of a search objective.
    pub fn run_report(&mut self, kind: &str) -> Result<String> {
        self.local_allowed()?;
        let (id, spec, design) = {
            let shown = self.shown().ok_or("Select an evaluated or searched candidate first")?;
            (text(&shown.candidate["id"]).to_string(), shown.spec.clone(), shown.candidate["design"].clone())
        };
        edit::check_design(&design)?;
        let (params, value, message) = match kind {
            "ablation" => (
                json!({}),
                engine::ablation(&spec, &design)?,
                "Cross-coupling ablation: the same drawn design solved with and without its cross-coupling lines (tap segments kept), nominal and the spec's corners.",
            ),
            "conditions" => {
                let factors = numbers(self.report_inputs.get("loss.conductor"), &engine::LOSS_CONDUCTOR_FACTORS, (0.5, 5.0), 6, "Conductor-loss factors")?;
                let tan_d = numbers(self.report_inputs.get("loss.tan_d"), &[engine::LOSS_TAN_D_FACTOR], (0.5, 5.0), 1, "Dielectric-loss factor")?;
                let tan_d = *tan_d.first().ok_or("Enter one dielectric-loss factor")?;
                (
                    json!({"conductor_factors": factors, "tan_d_factor": tan_d}),
                    engine::conditions(&spec, &design, &factors, tan_d)?,
                    "Loss and condition diagnostics: binding mask row, weakest passband path share over every condition and loss sensitivity of this exact design.",
                )
            }
            "monte_carlo" => {
                let samples = match self.report_inputs.get("mc.samples").map(|t| t.trim()).filter(|t| !t.is_empty()) {
                    Some(t) => edit::parse_int(t, "Boards", 1, engine::MONTE_CARLO_SAMPLES as u64)? as i64,
                    None => engine::MONTE_CARLO_SAMPLES,
                };
                let errors = numbers(self.report_inputs.get("mc.length_errors"), &engine::MONTE_CARLO_LENGTH_ERRORS_MM, (0.0, 0.5), 3, "Length errors (mm)")?;
                let seed = match self.report_inputs.get("mc.seed").map(|t| t.trim()).filter(|t| !t.is_empty()) {
                    Some(t) => edit::parse_int(t, "Monte Carlo seed", 0, 9_007_199_254_740_991)?,
                    None => engine::MONTE_CARLO_SEED,
                };
                (
                    json!({"samples": samples, "length_errors_mm": errors, "seed": seed}),
                    engine::monte_carlo(&spec, &design, samples, &errors, seed)?,
                    "Bounded tolerance Monte Carlo: random boards inside the substrate/etch box (and the listed length errors) re-solved from this exact design. Not a yield claim.",
                )
            }
            _ => return Err("Unknown report".into()),
        };
        self.report = Some(Report { kind: kind.into(), candidate: Some(id), spec: key(&spec), design: key(&design), params, value });
        Ok(message.into())
    }
    /// The report, when it belongs to exactly the shown candidate (or is a readback).
    pub fn bound_report(&self) -> Option<&Report> {
        let report = self.report.as_ref()?;
        if report.kind == "readback" {
            return Some(report);
        }
        let shown = self.shown()?;
        (report.candidate.as_deref() == Some(text(&shown.candidate["id"]))
            && report.spec == key(shown.spec)
            && report.design == key(&shown.candidate["design"]))
        .then_some(report)
    }
    /// CAD readback of pasted text: the design reconstructed from the copper polygons
    /// alone (stored responses and design records ignored), redrawn and verified.
    pub fn readback(&mut self, format: &str, pasted: &str) -> Result<String> {
        if !matches!(format, "yaml" | "dxf") {
            return Err("Read back YAML or DXF copper".into());
        }
        if pasted.trim().is_empty() || pasted.len() > contract::MAX_RESPONSE {
            return Err("Paste an exported YAML or DXF candidate (at most 16 MiB) into the document panel first".into());
        }
        let spec = (format == "dxf").then(|| self.work.draft.spec.clone());
        let value = engine::readback(pasted, format, spec.as_ref())?;
        if value["schema"] != engine::READBACK_SCHEMA {
            return Err("The engine returned an unrecognized readback report".into());
        }
        self.report = Some(Report {
            kind: "readback".into(),
            candidate: None,
            spec: key(&value["spec"]),
            design: fingerprint(pasted),
            params: json!({"format": format}),
            value,
        });
        Ok(format!(
            "Copper read back from the pasted {}: the design was reconstructed from its polygons and redrawn within the engine's tolerance. Nothing changed yet; use it explicitly.",
            format.to_uppercase()
        ))
    }
    pub fn adopt_readback(&mut self) -> Result<String> {
        self.quiet()?;
        let report = self.report.as_ref().filter(|r| r.kind == "readback").ok_or("Read back pasted CAD copper first")?;
        let spec = engine::normalize(&report.value["spec"])?;
        let design = report.value["design"].clone();
        edit::check_design(&design)?;
        let search = self.work.draft.search.clone();
        let preset = self.preset_id(&spec);
        self.store_draft(Model { spec, search, design: Some(design), preset })?;
        Ok("The design read back from the pasted copper, with its specification, is the draft (the previous draft is kept). Evaluate it to recompute its response.".into())
    }

    pub fn export_plan(&self, format: &str) -> Result<ExportPlan> {
        let shown = self.shown().ok_or("Select a candidate to export")?;
        let id = text(&shown.candidate["id"]);
        if shown.exportable {
            let run = self.run.as_ref().ok_or("No owning run")?;
            contract::export_path(&run.job_id, id, format)?;
            return Ok(ExportPlan::Runtime { job: run.job_id.clone(), candidate: id.into(), format: format.into() });
        }
        if matches!(shown.tag, "manual" | "seed") {
            return Ok(ExportPlan::Local(engine::export(shown.spec, shown.candidate, format)?));
        }
        Err("This earlier best is display-only; the runtime no longer holds it for export".into())
    }
    pub fn response_csv(&self) -> Result<(String, String)> {
        let shown = self.shown().ok_or("Select a candidate first")?;
        let id = text(&shown.candidate["id"]).replace(':', "-");
        Ok((analysis::response_csv(shown.candidate)?, format!("filter-{id}-response.csv")))
    }
    /// Opens pasted text: a workspace document, an exported candidate YAML
    /// (`{spec, candidate}`), a specification, or a `{spec, design?, search?}` request.
    /// Recorded responses are never imported; designs are re-evaluated on request.
    pub fn import(&mut self, raw: &str) -> Result<String> {
        self.quiet()?;
        let v = crate::document::decode(raw, contract::MAX_RESPONSE, 4_000_000)?;
        if v["schema"] == WORK_SCHEMA {
            let work = Work::from_value(v)?;
            let current = self.work.draft.clone();
            let revision = self.work.revision.max(work.revision).checked_add(1).ok_or("Draft revision exhausted")?;
            self.work = work;
            self.work.revision = revision;
            self.work.previous = Some(current);
            self.design_pending.clear();
            self.view = ViewState::default();
            self.changed();
            return Ok("Workspace document opened: its draft and named models replace this tab's; the previous draft is kept. No result was imported and nothing was evaluated.".into());
        }
        let keys: Vec<String> = v.as_object().ok_or("Paste a Filter Studio document")?.keys().cloned().collect();
        let search = self.work.draft.search.clone();
        let (model, message) = if v["schema"] == engine::SPEC_SCHEMA {
            let spec = engine::normalize(&v)?;
            (Model { preset: self.preset_id(&spec), spec, search, design: None }, "Specification opened as the draft after engine normalization; the previous draft is kept.")
        } else if keys.iter().any(|k| k == "candidate") {
            if keys.len() != 2 || !v["spec"].is_object() || !v["candidate"].is_object() {
                return Err("An exported candidate has exactly spec and candidate".into());
            }
            let spec = engine::normalize(&v["spec"])?;
            let design = v["candidate"]["design"].clone();
            edit::check_design(&design)?;
            (
                Model { preset: self.preset_id(&spec), spec, search, design: Some(design) },
                "Exported candidate opened: its specification and named physical design are the draft. Its recorded response was not imported; evaluate the design to recompute it here.",
            )
        } else if v["spec"].is_object() {
            if keys.iter().any(|k| !["spec", "design", "search", "client_request_id"].contains(&k.as_str())) {
                return Err("A request document has only spec, design and search".into());
            }
            let spec = engine::normalize(&v["spec"])?;
            let design = match &v["design"] {
                Value::Null => None,
                d => {
                    edit::check_design(d)?;
                    Some(d.clone())
                }
            };
            let search = if keys.iter().any(|k| k == "search") {
                edit::check_search(&v["search"])?;
                v["search"].clone()
            } else {
                search
            };
            (Model { preset: self.preset_id(&spec), spec, search, design }, "Request document opened as the draft; nothing was submitted or evaluated.")
        } else {
            return Err("Paste a Filter Studio workspace, an exported candidate YAML, a specification, or a {spec, design, search} document".into());
        };
        self.store_draft(model)?;
        self.view = ViewState::default();
        Ok(message.into())
    }
}
