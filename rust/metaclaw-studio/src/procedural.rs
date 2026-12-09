//! Compact square-cap authoring; recorded fields remain bound to their source.
use crate::{
    metasurface::{Draft, Field},
    model::{Result, same_data},
    view::{escape, pretty},
};
use metaclaw_lens::{radome_contract as contract, radome_result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fmt::Write};
pub const PRESET: &str = "radome-60ghz-10000x10000-3km";
/// This page authors and renders only the v1 square cap. The runtime also
/// evaluates the v2 HARP cell-table radome, which belongs to the website.
pub const V2_REFUSAL: &str = "This Studio page edits only the v1 square-cap scene; open the 1.19-million-cell HARP radome in Lens Studio on the website";
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Preset {
    pub id: String,
    pub name: String,
    pub scene: Value,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Workspace {
    pub schema: String,
    pub draft: Value,
    pub view: String,
    pub selected_run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<Value>,
    #[serde(default)]
    pub presets: Vec<Preset>,
    #[serde(default = "preset_id")]
    pub selected_preset_id: String,
}
fn preset_id() -> String {
    PRESET.into()
}
impl Default for Workspace {
    fn default() -> Self {
        Self {
            schema: "metahz.lens-radome-workspace/v1".into(),
            draft: contract::default_scene(),
            view: "draft".into(),
            selected_run_id: None,
            selected_result: None,
            job: None,
            presets: vec![],
            selected_preset_id: preset_id(),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub base: String,
    #[serde(default = "evaluate_action")]
    pub action: String,
    pub scene: Value,
    pub client_request_id: String,
    pub run_id: Option<String>,
    pub source_binding: Option<Value>,
    pub awaiting_acceptance: bool,
}
fn evaluate_action() -> String {
    "evaluate".into()
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub workspace: Workspace,
    pub pending: Draft,
    pub section: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<Owner>,
}
impl Default for Session {
    fn default() -> Self {
        Self {
            workspace: Workspace::default(),
            pending: Draft::new(),
            section: "geometry".into(),
            owner: None,
        }
    }
}
fn scene(s: &Value) -> Result<()> {
    if contract::is_v2(s) {
        return Err(V2_REFUSAL.into());
    }
    contract::validate_scene(s)
        .map(|_| ())
        .map_err(|e| e.to_string())
}
fn advance(s: &mut Value) -> Result<()> {
    let n = s["revision"]
        .as_u64()
        .filter(|n| *n < i32::MAX as u64)
        .ok_or("Revision exhausted")?;
    s["revision"] = json!(n + 1);
    Ok(())
}
fn req_id(s: &str) -> bool {
    (32..=128).contains(&s.len()) && s.bytes().all(|x| x.is_ascii_hexdigit())
}
pub fn job(value: &Value, id: Option<&str>) -> Result<()> {
    crate::hemisphere_jobs::analytical_job(value, id, &["evaluate", "optimize"])
}
impl Workspace {
    pub fn validate(&self) -> Result<()> {
        scene(&self.draft)?;
        if self.schema != "metahz.lens-radome-workspace/v1"
            || !["draft", "result"].contains(&self.view.as_str())
            || self.presets.len() > 32
        {
            return Err("Invalid square-cap workspace".into());
        }
        let mut ids = BTreeSet::new();
        for p in &self.presets {
            if !p.id.strip_prefix("radome-user-").is_some_and(|s| {
                !s.is_empty()
                    && s.len() <= 64
                    && s.bytes()
                        .all(|x| x.is_ascii_lowercase() || x.is_ascii_digit() || x == b'-')
            }) || !ids.insert(p.id.as_str())
                || p.name.trim().is_empty()
                || p.name.len() > 100
            {
                return Err("Invalid or duplicated square-cap preset".into());
            }
            scene(&p.scene)?;
        }
        if self.selected_preset_id != PRESET && !ids.contains(self.selected_preset_id.as_str()) {
            return Err("Selected preset is unavailable".into());
        }
        if self
            .selected_run_id
            .as_deref()
            .is_some_and(|id| !crate::metasurface::run_id(id))
        {
            return Err("Invalid selected result owner".into());
        }
        if let Some(r) = &self.selected_result {
            if r["schema"] == contract::RESULT_SCHEMA_V2 || contract::is_v2(&r["scene"]) {
                return Err(V2_REFUSAL.into());
            }
            radome_result::validate_result(
                r,
                Some(
                    self.selected_run_id
                        .as_deref()
                        .ok_or("Recorded result has no owner")?,
                ),
                None,
            )
            .map_err(|e| e.to_string())?;
        }
        if let Some(j) = &self.job {
            job(j, None)?;
        }
        Ok(())
    }
    pub fn import(raw: &str) -> Result<Self> {
        let v = crate::document::decode(raw, 4 * 1024 * 1024, 500000)?;
        let w = match v["schema"].as_str() {
            Some(contract::SCHEMA) => Self {
                draft: v,
                ..Self::default()
            },
            Some(contract::RESULT_SCHEMA) => Self {
                draft: v["source_scene"].clone(),
                view: "result".into(),
                selected_run_id: v["run_id"].as_str().map(str::to_owned),
                selected_result: Some(v),
                ..Self::default()
            },
            Some("metahz.lens-radome-workspace/v1") => {
                serde_json::from_value(v).map_err(|_| "Invalid square-cap workspace")?
            }
            Some(contract::SCHEMA_V2 | contract::RESULT_SCHEMA_V2) => return Err(V2_REFUSAL.into()),
            _ => return Err("Open a procedural cap scene, result or workspace".into()),
        };
        w.validate()?;
        Ok(w)
    }
    pub fn export(&self) -> Result<String> {
        self.validate()?;
        let raw = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        if raw.len() > 4 * 1024 * 1024 {
            return Err("Compact workspace exceeds 4 MiB".into());
        }
        Ok(raw)
    }
}
impl Session {
    pub fn open_workspace(&mut self, mut incoming: Workspace) -> Result<()> {
        self.editable()?;
        if !self.pending.is_empty() {
            return Err("Apply or discard pending properties before opening a document".into());
        }
        incoming.validate()?;
        // Keep the existing named catalog. Conflicting incoming identities get
        // a new explicit name; importing never overwrites a different preset.
        let selected = incoming.selected_preset_id.clone();
        let mut retained = self.workspace.presets.clone();
        for mut p in incoming.presets {
            if let Some(old) = retained.iter().find(|old| old.id == p.id) {
                if same_data(&old.scene, &p.scene) {
                    continue;
                }
                let mut n = 1;
                loop {
                    let id = format!("radome-user-imported-{n}");
                    if !retained.iter().any(|v| v.id == id) {
                        if p.id == selected {
                            incoming.selected_preset_id = id.clone();
                        }
                        p.id = id.clone();
                        p.scene["id"] = json!(id);
                        break;
                    }
                    n += 1;
                }
                p.name = format!("{} (imported)", p.name.chars().take(85).collect::<String>());
            }
            retained.push(p);
        }
        incoming.presets = retained;
        incoming.validate()?;
        self.workspace = incoming;
        self.owner = None;
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        self.workspace.validate()?;
        if !["geometry", "material", "phase", "observation", "budgets"]
            .contains(&self.section.as_str())
        {
            return Err("Invalid square-cap section".into());
        }
        let offered = fields(&self.workspace.draft);
        if self.pending.len() > offered.len()
            || self
                .pending
                .iter()
                .any(|(k, v)| v.len() > 65536 || !offered.iter().any(|f| &f.path == k))
        {
            return Err("Unknown square-cap pending property".into());
        }
        if let Some(o) = &self.owner {
            scene(&o.scene)?;
            if o.base.len() > 256
                || !["evaluate", "optimize"].contains(&o.action.as_str())
                || !o.base.starts_with("http")
                || o.base.contains(['\n', '\r'])
                || !req_id(&o.client_request_id)
                || o.run_id.as_deref().is_some_and(|s| !crate::metasurface::run_id(s))
                || !o.awaiting_acceptance
                    && (o.run_id.is_none()
                        || !o.source_binding.as_ref().is_some_and(Value::is_object))
            {
                return Err("Incomplete procedural runtime owner".into());
            }
        }
        Ok(())
    }
    pub fn editable(&self) -> Result<()> {
        if self.owner.as_ref().is_some_and(|o| o.awaiting_acceptance)
            || self.workspace.job.as_ref().is_some_and(|j| {
                !crate::hemisphere_jobs::terminal(j)
                    || !crate::hemisphere_jobs::cleanup_confirmed(j)
            })
        {
            return Err("Reconcile or finish the owned cap evaluation before editing".into());
        }
        Ok(())
    }
    pub fn apply(&mut self) -> Result<()> {
        self.editable()?;
        let mut next = self.workspace.draft.clone();
        let offered = fields(&next);
        for (path, raw) in &self.pending {
            let field = offered
                .iter()
                .find(|f| &f.path == path)
                .ok_or("Unknown cap property")?;
            *next.pointer_mut(path).ok_or("Missing property")? = field.parse(raw)?;
        }
        if self.pending.contains_key("/frequency_Hz") {
            next["material"]["reference_frequency_Hz"] = next["frequency_Hz"].clone();
        }
        if !same_data(&next, &self.workspace.draft) {
            advance(&mut next)?;
            scene(&next)?;
            self.workspace.draft = next;
        }
        self.pending.clear();
        Ok(())
    }
    pub fn save_preset(&mut self, name: &str) -> Result<()> {
        self.editable()?;
        if !self.pending.is_empty() {
            return Err("Apply properties before saving a preset".into());
        }
        if name.trim().is_empty() || name.len() > 100 || self.workspace.presets.len() >= 32 {
            return Err("Name requires 1–100 bytes; at most 32 presets".into());
        }
        let mut s = self.workspace.draft.clone();
        advance(&mut s)?;
        let id = format!(
            "radome-user-{}-{}",
            self.workspace.presets.len() + 1,
            s["revision"]
        );
        if self.workspace.presets.iter().any(|p| p.id == id) {
            return Err("Preset ID collision; prior preset retained".into());
        }
        self.retain_named();
        s["id"] = json!(id);
        s["name"] = json!(name.trim());
        scene(&s)?;
        self.workspace.presets.push(Preset {
            id: id.clone(),
            name: name.trim().into(),
            scene: s.clone(),
        });
        self.workspace.draft = s;
        self.workspace.selected_preset_id = id;
        Ok(())
    }
    fn retain_named(&mut self) {
        if let Some(p) = self
            .workspace
            .presets
            .iter_mut()
            .find(|p| p.id == self.workspace.selected_preset_id)
        {
            p.scene = self.workspace.draft.clone();
        }
    }
    pub fn select_preset(&mut self, id: &str) -> Result<()> {
        self.editable()?;
        if !self.pending.is_empty() {
            return Err("Apply or discard pending properties first".into());
        }
        if id == self.workspace.selected_preset_id {
            return Ok(());
        }
        let next = if id == PRESET {
            contract::default_scene()
        } else {
            self.workspace
                .presets
                .iter()
                .find(|p| p.id == id)
                .ok_or("Preset absent")?
                .scene
                .clone()
        };
        if self.workspace.selected_preset_id == PRESET
            && !same_data(&self.workspace.draft, &contract::default_scene())
        {
            return Err("Save the edited built-in as a named preset before switching".into());
        }
        self.retain_named();
        self.workspace.draft = next;
        self.workspace.selected_preset_id = id.into();
        Ok(())
    }
    pub fn begin(&mut self, base: &str, key: &str) -> Result<Value> {
        self.begin_action(base, key, "evaluate")
    }
    pub fn begin_action(&mut self, base: &str, key: &str, action: &str) -> Result<Value> {
        self.editable()?;
        if !self.pending.is_empty() || !req_id(key) || !["evaluate", "optimize"].contains(&action) {
            return Err("Apply pending properties and use a fresh request identity".into());
        }
        self.owner = Some(Owner {
            base: base.into(),
            action: action.into(),
            scene: self.workspace.draft.clone(),
            client_request_id: key.into(),
            run_id: None,
            source_binding: None,
            awaiting_acceptance: true,
        });
        self.pending_request(base)
    }
    pub fn pending_request(&self, base: &str) -> Result<Value> {
        self.validate()?;
        let o = self
            .owner
            .as_ref()
            .filter(|o| o.base == base && o.awaiting_acceptance)
            .ok_or("No pending request belongs to this runtime")?;
        Ok(
            json!({"scene":o.scene,"action":o.action,"solver":"analytical","search_mode":"ado","client_request_id":o.client_request_id}),
        )
    }
    pub fn accept(&mut self, base: &str, job: Value, input: &Value) -> Result<()> {
        self::job(&job, None)?;
        scene(&input["scene"])?;
        let id = job["run_id"].as_str().unwrap();
        if input["run_id"] != id
            || input["source_binding"] != job["source_binding"]
            || input["scene"]["revision"] != job["scene_revision"]
            || !matches!(input["action"].as_str(), Some("evaluate" | "optimize"))
            || input["action"] != job["action"]
            || input["solver"] != "analytical"
            || input["search_mode"] != "ado"
        {
            return Err("Procedural input/job binding differs".into());
        }
        if let Some(o) = &self.owner
            && (o.base != base
                || input["action"] != o.action
                || !same_data(&o.scene, &input["scene"])
                || input["client_request_id"] != o.client_request_id
                || o.run_id.as_deref().is_some_and(|v| v != id)
                || o.source_binding
                    .as_ref()
                    .is_some_and(|v| !same_data(v, &input["source_binding"])))
        {
            return Err("Procedural runtime owner differs".into());
        }
        if self.owner.is_none()
            && self.editable().is_err()
            && self
                .workspace
                .job
                .as_ref()
                .is_none_or(|j| j["run_id"] != id)
        {
            return Err("Another retained cap job requires reconciliation".into());
        }
        let key = input["client_request_id"]
            .as_str()
            .filter(|v| req_id(v))
            .ok_or("Owned request identity absent")?;
        self.owner = Some(Owner {
            base: base.into(),
            action: input["action"].as_str().unwrap().into(),
            scene: input["scene"].clone(),
            client_request_id: key.into(),
            run_id: Some(id.into()),
            source_binding: Some(input["source_binding"].clone()),
            awaiting_acceptance: false,
        });
        self.workspace.job = Some(job);
        Ok(())
    }
    pub fn admit_result(&mut self, result: Value) -> Result<()> {
        let o = self.owner.as_ref().ok_or("Runtime owner absent")?;
        let j = self.workspace.job.as_ref().ok_or("Job absent")?;
        if j["status"] != "succeeded"
            || j["outputs_verified"] != true
            || !crate::hemisphere_jobs::cleanup_confirmed(j)
        {
            return Err("Runtime outputs or process completion unverified".into());
        }
        radome_result::validate_result(&result, o.run_id.as_deref(), Some(&o.scene))
            .map_err(|e| e.to_string())?;
        if result["runtime"]["source_binding"] != j["source_binding"]
            || result["action"] != o.action
            || result["runtime"]["dispatch_counter"] != j["dispatch_counter"]
        {
            return Err("Recorded result differs from its native owner".into());
        }
        self.workspace.selected_run_id = o.run_id.clone();
        self.workspace.selected_result = Some(result);
        self.workspace.view = "result".into();
        Ok(())
    }
}
pub fn fields(s: &Value) -> Vec<Field> {
    let mut out = vec![];
    let mut add = |section: &str, path: String, label: String, kind: &'static str| {
        if s.pointer(&path).is_some() {
            out.push(Field {
                path,
                label,
                section: section.into(),
                kind,
                options: vec![],
            });
        }
    };
    for (k, label, kind) in [
        ("name", "Design name", "text"),
        ("frequency_Hz", "Frequency (Hz)", "number"),
        ("pitch_m", "Cell pitch (m)", "number"),
        ("cap_radius_m", "Cap radius (m)", "number"),
        ("source_m", "Source (m)", "numbers"),
        ("target_m", "Target (m)", "numbers"),
    ] {
        add("geometry", format!("/{k}"), label.into(), kind);
    }
    for i in 0..2 {
        add(
            "geometry",
            format!("/grid_shape/{i}"),
            format!("Grid {} cells", if i == 0 { "X" } else { "Y" }),
            "integer",
        );
    }
    for (k, label, kind) in [
        ("name", "Material name", "text"),
        ("epsilon_r", "Relative permittivity", "number"),
        ("loss_tangent", "Loss tangent", "number"),
    ] {
        add("material", format!("/material/{k}"), label.into(), kind);
    }
    for k in ["min_thickness_m", "max_thickness_m", "thickness_step_m"] {
        add(
            "material",
            format!("/realization/{k}"),
            k.replace('_', " "),
            "number",
        );
    }
    for i in 0..4 {
        add(
            "phase",
            format!("/design/coefficients_rad/{i}"),
            format!("{} (rad)", contract::COEFFICIENT_NAMES[i]),
            "number",
        );
        add(
            "phase",
            format!("/design/bounds_rad/{i}"),
            format!("Coefficient {i} bounds (rad)"),
            "numbers",
        );
    }
    add(
        "phase",
        "/design/coefficient_step_rad".into(),
        "Coefficient step (rad)".into(),
        "number",
    );
    for i in 0..s["observation"]["offsets_m"].as_array().map_or(0, Vec::len) {
        add(
            "observation",
            format!("/observation/offsets_m/{i}"),
            format!("Probe {i} offset (m)"),
            "numbers",
        );
    }
    add(
        "budgets",
        "/solver/cell_chunk_size".into(),
        "Cells per chunk".into(),
        "integer",
    );
    for k in ["seed", "max_evaluations", "max_seconds", "max_memory_mb"] {
        add(
            "budgets",
            format!("/optimization/{k}"),
            k.replace('_', " "),
            if ["seed", "max_evaluations"].contains(&k) {
                "integer"
            } else {
                "number"
            },
        );
    }
    out
}
/// The runtime admits `schema` when it is the current one or is listed as legacy.
fn admits(current: &Value, legacy: &Value, schema: &str) -> bool {
    current == schema
        || legacy
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == schema))
}
/// The v1 square cap is admitted either as the runtime's current procedural
/// schema or, on a runtime whose current scene is the v2 HARP radome, through
/// `legacy_scene_schemas` / `legacy_result_schemas`.
pub fn capability(c: &Value) -> Result<()> {
    let f = &c["procedural_radome"];
    if c["ready"] != true
        || f["supported"] != true
        || !admits(
            &f["scene_schema"],
            &f["legacy_scene_schemas"],
            contract::SCHEMA,
        )
        || !admits(
            &f["result_schema"],
            &f["legacy_result_schemas"],
            contract::RESULT_SCHEMA,
        )
        || f["full_wave"] != false
        || c["supports_client_request_id"] != true
    {
        return Err(
            "Runtime does not admit the procedural analytical cap with durable request ownership"
                .into(),
        );
    }
    Ok(())
}
pub fn search_capability(c: &Value) -> Result<()> {
    capability(c)?;
    if c["procedural_radome"]["ado_search_available"] != true
        || c["search_modes"]["ado"]["supported"] != true
        || !c["search_modes"]["ado"]["model"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
        || !c["procedural_radome"]["supported_actions"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == "optimize"))
    {
        return Err("Configure an installed model in this runtime before starting ADO".into());
    }
    Ok(())
}
pub fn geometry(s: &Value, result: Option<&Value>) -> String {
    let value = match result {
        Some(r) => Ok(r["geometry_preview"].clone()),
        None => metaclaw_lens::radome::compile_candidate(s, None, "design", "display-only")
            .and_then(|c| metaclaw_lens::radome::geometry_preview(s, &c)),
    };
    let Ok(preview) = value else {
        return "<p>Geometry preview unavailable for invalid input.</p>".into();
    };
    let r = s["cap_radius_m"].as_f64().unwrap();
    let source = &s["source_m"];
    let mut svg = String::from(
        "<svg viewBox=\"0 0 640 400\" role=\"img\" aria-label=\"Square spherical cap geometry and thickness samples\">",
    );
    for (i, p) in preview["points_m"].as_array().unwrap().iter().enumerate() {
        let x = p[0].as_f64().unwrap() - source[0].as_f64().unwrap();
        let y = p[1].as_f64().unwrap() - source[1].as_f64().unwrap();
        let z = p[2].as_f64().unwrap() - source[2].as_f64().unwrap();
        let h = preview["thickness_m"][i].as_f64().unwrap();
        let shade =
            (h / s["realization"]["max_thickness_m"].as_f64().unwrap() * 100.).clamp(0., 100.);
        let _ = write!(
            svg,
            "<circle cx=\"{}\" cy=\"{}\" r=\"2.4\" fill=\"hsl({},70%,55%)\"><title>Cell {} · thickness {:.6} m</title></circle>",
            320. + (x - y * 0.45) / r * 260.,
            360. - (z + y * 0.3) / r * 270.,
            220. - shade * 1.8,
            preview["cell_indices"][i],
            h
        );
    }
    svg.push_str("<circle cx=\"320\" cy=\"360\" r=\"5\" fill=\"#ff6b6b\"/><text x=\"330\" y=\"375\">Source; target outside this geometry scale</text></svg>");
    svg
}
pub fn render(
    s: &Session,
    document: &str,
    message: &str,
    error: bool,
    ready: bool,
    search_ready: bool,
    busy: bool,
) -> String {
    let w = &s.workspace;
    let result = if w.view == "result" {
        w.selected_result.as_ref()
    } else {
        None
    };
    let shown = result.map(|r| &r["scene"]).unwrap_or(&w.draft);
    let button = |action: &str, label: &str| {
        format!("<button data-action=\"cap-{action}\">{label}</button>")
    };
    let mut tree = String::new();
    for name in ["geometry", "material", "phase", "observation", "budgets"] {
        let _ = write!(
            tree,
            "<button class=\"tree-object\" data-action=\"cap-section\" data-section=\"{name}\">{name}</button>"
        );
    }
    let mut properties = String::new();
    for (i, f) in fields(&w.draft)
        .iter()
        .enumerate()
        .filter(|(_, f)| f.section == s.section)
    {
        let v = s.pending.get(&f.path).cloned().unwrap_or_else(|| {
            let v = w.draft.pointer(&f.path).unwrap();
            v.as_str().map(str::to_owned).unwrap_or_else(|| {
                v.as_array()
                    .map(|a| {
                        a.iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .unwrap_or_else(|| v.to_string())
            })
        });
        let _ = write!(
            properties,
            "<label for=\"cap-property-{i}\">{}</label><input id=\"cap-property-{i}\" data-cap-property=\"{}\" value=\"{}\">",
            escape(&f.label),
            escape(&f.path),
            escape(&v)
        );
    }
    let mut presets = format!("<option value=\"{PRESET}\">Original 100 million cell cap</option>");
    for p in &w.presets {
        let _ = write!(
            presets,
            "<option value=\"{}\" {}>{}</option>",
            escape(&p.id),
            if p.id == w.selected_preset_id {
                "selected"
            } else {
                ""
            },
            escape(&p.name)
        );
    }
    let result_view = if let Some(r) = result {
        format!(
            "<h2>Recorded scalar result · {}</h2><p>Evaluated {} / {} logical cells; {} probes. Full-wave: false.</p><pre>{}</pre><h3>Complex scalar probes</h3><pre>{}</pre>",
            escape(r["run_id"].as_str().unwrap_or("")),
            r["evaluation"]["evaluated_cell_count"],
            r["evaluation"]["physical_cell_count"],
            r["evaluation"]["probe_count"],
            escape(&pretty(&r["metrics"])),
            escape(&pretty(&r["observation"]))
        )
    } else {
        format!(
            "<h2>Compact phase design</h2><p>{} × {} logical cells. Geometry displays at most 1,089 samples; the evaluator visits every cell. No field is calculated in the browser.</p><pre>{}</pre>",
            shown["grid_shape"][0],
            shown["grid_shape"][1],
            escape(&pretty(&shown["design"]))
        )
    };
    let job = w
        .job
        .as_ref()
        .map(|j| {
            format!(
                "<p>Owned job {}: {}</p><details><summary>Design search and saved progress</summary><pre>{}</pre></details>",
                escape(j["run_id"].as_str().unwrap_or("")),
                escape(j["status"].as_str().unwrap_or("")),
                escape(&pretty(&j["search"]))
            )
        })
        .unwrap_or_default();
    let mut names = radome_result::artifacts(
        s.owner
            .as_ref()
            .map(|o| o.action.as_str())
            .unwrap_or("evaluate"),
    );
    if w.job.as_ref().is_some_and(|j| {
        j["checkpoint_artifacts"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == "radome-checkpoint.yaml"))
    }) {
        names.push("radome-checkpoint.yaml");
    }
    let artifacts = names
        .iter()
        .map(|n| format!("<option>{n}</option>"))
        .collect::<String>();
    let search_button = format!(
        "<button data-action=\"cap-optimize\" {}>Start ADO design search</button><p>Search changes four phase coefficients within the saved limits. The configured external model proposes edits; the selected solver evaluates every candidate and a fresh final design. Intermediate checkpoints remain incomplete.</p>",
        if !search_ready || busy || s.editable().is_err() || !s.pending.is_empty() {
            "disabled"
        } else {
            ""
        }
    );
    format!(
        "<header class=\"titlebar\"><div class=\"brand\">MetaClaw <span>Procedural square cap</span><small>Scalar Kirchhoff model</small></div></header><div role=\"status\" class=\"notice {}\">{}</div><main class=\"workbench\"><aside class=\"project\"><h2>{}</h2><p>Revision {} · {} pending edits</p>{tree}<h2>Presets</h2><select id=\"cap-preset\">{presets}</select>{}<input id=\"cap-preset-name\" aria-label=\"New cap preset name\">{}</aside><section class=\"center\"><nav class=\"pane-tabs\">{}{}</nav><div class=\"viewport\">{}</div><div class=\"results\">{result_view}<p>The target position is an objective. This scalar model does not establish a unique focus, full-wave accuracy or received power at 3 km.</p></div><details class=\"document\"><summary>Portable scene, result or workspace</summary><textarea id=\"cap-document\" data-cap-document>{}</textarea><div>{}{}{}</div></details></section><aside class=\"properties\"><h2>Draft properties</h2><fieldset {}>{properties}</fieldset>{}{}<h2>Runtime</h2>{}<button data-action=\"cap-evaluate\" {}>Evaluate analytical design</button>{search_button}{job}{}{}{}<input id=\"cap-run-id\" aria-label=\"Saved cap run ID\">{}<select id=\"cap-artifact\">{artifacts}</select>{}</aside></main>",
        if error { "error" } else { "" },
        escape(message),
        escape(w.draft["name"].as_str().unwrap_or("")),
        w.draft["revision"],
        s.pending.len(),
        button("preset", "Open preset"),
        button("save-preset", "Save named preset"),
        crate::view::pane_button("cap-draft", "Editable design", w.view == "draft", false),
        crate::view::pane_button("cap-result", "Recorded result", w.view == "result", false),
        geometry(shown, result),
        escape(document),
        button("open", "Open pasted document"),
        button("export", "Export workspace"),
        button("export-scene", "Export scene"),
        if busy || s.editable().is_err() || w.view == "result" {
            "disabled"
        } else {
            ""
        },
        button("apply", "Apply properties"),
        button("discard", "Discard properties"),
        button("connect", "Connect evaluator"),
        if !ready || busy || s.editable().is_err() || !s.pending.is_empty() {
            "disabled"
        } else {
            ""
        },
        button("refresh", "Refresh owned job"),
        button("cancel", "Cancel owned job"),
        if s.owner.as_ref().is_some_and(|o| o.awaiting_acceptance) {
            button("reconcile", "Reconcile original request")
        } else {
            String::new()
        },
        button("reopen", "Reopen exact saved run"),
        button("artifact", "Download verified artifact")
    )
}
