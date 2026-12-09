//! Compact hemisphere authoring and immutable scalar result views.
//! Physical contract and layout arithmetic are shared with the Rust runtime.
use crate::{
    metasurface::{Draft, Field},
    model::{Result, same_data},
    view::{escape, pretty},
};
use metaclaw_contracts::hemisphere as contract;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fmt::Write};

pub const PRESET: &str = "hemisphere-60ghz-r249-3km";
const MAX_DOCUMENT: usize = 4 * 1024 * 1024;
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
    pub selected_run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<Value>,
    pub presets: Vec<Preset>,
    pub selected_preset_id: String,
}
impl Default for Workspace {
    fn default() -> Self {
        Self {
            schema: "metahz.lens-hemisphere-workspace/v2".into(),
            draft: contract::default_scene(),
            selected_run_id: None,
            selected_result: None,
            job: None,
            presets: vec![],
            selected_preset_id: PRESET.into(),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub workspace: Workspace,
    pub pending: Draft,
    pub pane: String,
    pub section: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<crate::hemisphere_jobs::Owner>,
}
impl Default for Session {
    fn default() -> Self {
        Self {
            workspace: Workspace::default(),
            pending: Draft::new(),
            pane: "model".into(),
            section: "geometry".into(),
            owner: None,
        }
    }
}
fn scene(value: &Value) -> Result<()> {
    contract::validate_scene(value).map_err(|e| e.to_string())
}
impl Session {
    pub fn validate(&self) -> Result<()> {
        self.workspace.validate()?;
        if let Some(owner) = &self.owner {
            owner.validate()?;
            if owner.run_id.as_ref().is_some_and(|id| {
                self.workspace
                    .job
                    .as_ref()
                    .is_none_or(|job| job["run_id"] != *id)
            }) {
                return Err("Saved hemisphere job differs from its request owner".into());
            }
        }
        if !["model", "results"].contains(&self.pane.as_str())
            || !["geometry", "material", "phase", "observation", "budgets"]
                .contains(&self.section.as_str())
        {
            return Err("Invalid saved hemisphere view".into());
        }
        let fields = fields(&self.workspace.draft);
        if self.pending.len() > fields.len()
            || self
                .pending
                .iter()
                .any(|(path, text)| text.len() > 8192 || !fields.iter().any(|f| f.path == *path))
        {
            return Err("Pending hemisphere properties do not belong to this scene".into());
        }
        Ok(())
    }
}
impl Workspace {
    pub fn validate(&self) -> Result<()> {
        if self.schema != "metahz.lens-hemisphere-workspace/v2" {
            return Err("Unsupported hemisphere workspace".into());
        }
        scene(&self.draft)?;
        if self.presets.len() > 32 {
            return Err("Hemisphere workspace exceeds 32 named presets".into());
        }
        let mut ids = BTreeSet::new();
        for preset in &self.presets {
            if !preset.id.strip_prefix("hemisphere-user-").is_some_and(|s| {
                !s.is_empty()
                    && s.bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            }) || !ids.insert(preset.id.as_str())
                || preset.name.trim().is_empty()
                || preset.name.len() > 200
            {
                return Err("Invalid or duplicated named hemisphere preset".into());
            }
            scene(&preset.scene)?;
        }
        if self.selected_preset_id != PRESET && !ids.contains(self.selected_preset_id.as_str()) {
            return Err("Unknown selected hemisphere preset".into());
        }
        if self
            .selected_run_id
            .as_ref()
            .is_some_and(|s| !crate::metasurface::run_id(s))
        {
            return Err("Invalid selected hemisphere run".into());
        }
        if let Some(result) = &self.selected_result {
            contract::validate_result(
                result,
                Some(
                    self.selected_run_id
                        .as_deref()
                        .ok_or("Retained hemisphere result has no selected run")?,
                ),
                None,
            )
            .map_err(|e| e.to_string())?;
        }
        if let Some(job) = &self.job
            && (!job["run_id"].as_str().is_some_and(crate::metasurface::run_id)
                || job["status"].as_str().is_none())
        {
            return Err("Retained hemisphere job reference is invalid".into());
        }
        Ok(())
    }
    pub fn import(raw: &str) -> Result<Self> {
        let value = crate::document::decode(raw, MAX_DOCUMENT, 500_000)?;
        let work = match value["schema"].as_str() {
            Some("metahz.lens-hemisphere/v2") => {
                scene(&value)?;
                Self {
                    draft: value,
                    ..Default::default()
                }
            }
            Some("metahz.lens-hemisphere-result/v2") => {
                contract::validate_result(&value, None, None).map_err(|e| e.to_string())?;
                Self {
                    draft: value["source_scene"].clone(),
                    selected_run_id: Some(value["run_id"].as_str().ok_or("Missing run")?.into()),
                    selected_result: Some(value),
                    ..Default::default()
                }
            }
            Some("metahz.lens-hemisphere-workspace/v2") => {
                serde_json::from_value(value).map_err(|_| "Hemisphere workspace is incomplete")?
            }
            _ => return Err("Open a hemisphere scene, result or workspace with schema v2".into()),
        };
        work.validate()?;
        Ok(work)
    }
    pub fn export(&self) -> Result<String> {
        self.validate()?;
        let raw = serde_json::to_string_pretty(self).map_err(|_| "Hemisphere export failed")?;
        if raw.len() > MAX_DOCUMENT {
            return Err("Hemisphere workspace exceeds 4 MiB".into());
        }
        Ok(raw)
    }
    pub fn editable(&self) -> Result<()> {
        if self.job.as_ref().is_some_and(|j| {
            ![
                "succeeded",
                "completed",
                "failed",
                "cancelled",
                "canceled",
                "stopped",
            ]
            .contains(&j["status"].as_str().unwrap_or(""))
        }) {
            return Err("A retained hemisphere job has unresolved completion. Runtime owner readback is required before changing its input.".into());
        }
        Ok(())
    }
    pub fn current(&self) -> bool {
        self.selected_result
            .as_ref()
            .is_some_and(|r| same_data(&r["source_scene"], &self.draft))
    }
    pub fn apply(&mut self, pending: &Draft) -> Result<bool> {
        self.editable()?;
        let mut next = self.draft.clone();
        let offered = fields(&next);
        for (path, raw) in pending {
            let field = offered
                .iter()
                .find(|f| f.path == *path)
                .ok_or_else(|| format!("Hemisphere property {path} is not editable"))?;
            *next
                .pointer_mut(path)
                .ok_or("Hemisphere property is absent")? = field.parse(raw)?;
        }
        // The material declaration belongs to the single design frequency.
        if pending.contains_key("/frequency_Hz") {
            next["material"]["reference_frequency_Hz"] = next["frequency_Hz"].clone();
        }
        if same_data(&next, &self.draft) {
            return Ok(false);
        }
        advance(&mut next)?;
        scene(&next)?;
        self.draft = next;
        Ok(true)
    }
    pub fn save_preset(&mut self, name: &str) -> Result<()> {
        self.editable()?;
        if name.trim().is_empty() || name.len() > 100 {
            return Err("Enter a preset name of 1–100 bytes".into());
        }
        if self.presets.len() >= 32 {
            return Err("Hemisphere workspace already contains 32 named presets".into());
        }
        let mut next = self.draft.clone();
        advance(&mut next)?;
        let id = format!(
            "hemisphere-user-{}-{}",
            self.presets.len() + 1,
            next["revision"]
        );
        if self.presets.iter().any(|p| p.id == id) {
            return Err("Generated preset identity already exists; rename an imported preset before adding another".into());
        }
        next["id"] = json!(id);
        next["name"] = json!(name.trim());
        scene(&next)?;
        if let Some(previous) = self
            .presets
            .iter_mut()
            .find(|p| p.id == self.selected_preset_id)
        {
            previous.scene = self.draft.clone();
        }
        self.presets.push(Preset {
            id: id.clone(),
            name: name.trim().into(),
            scene: next.clone(),
        });
        self.draft = next;
        self.selected_preset_id = id;
        Ok(())
    }
    pub fn select_preset(&mut self, id: &str) -> Result<()> {
        self.editable()?;
        if id == self.selected_preset_id {
            return Ok(());
        }
        let next = if id == PRESET {
            contract::default_scene()
        } else {
            self.presets
                .iter()
                .find(|p| p.id == id)
                .ok_or("Unknown hemisphere preset")?
                .scene
                .clone()
        };
        if self.selected_preset_id == PRESET {
            if !same_data(&self.draft, &contract::default_scene()) {
                return Err("Save the edited built-in design as a named preset before switching; its draft is retained".into());
            }
        } else if let Some(previous) = self
            .presets
            .iter_mut()
            .find(|p| p.id == self.selected_preset_id)
        {
            previous.scene = self.draft.clone();
        }
        self.draft = next;
        self.selected_preset_id = id.into();
        Ok(())
    }
}
fn advance(value: &mut Value) -> Result<()> {
    let revision = value["revision"]
        .as_f64()
        .filter(|v| v.fract() == 0. && *v >= 0. && *v < f64::from(i32::MAX))
        .ok_or("Hemisphere revision cannot advance")?;
    value["revision"] = json!(revision as u64 + 1);
    Ok(())
}
pub fn fields(scene: &Value) -> Vec<Field> {
    let mut fields = vec![];
    let mut add = |section: &str, path: &str, label: &str, kind: &'static str| {
        if scene.pointer(path).is_some() {
            fields.push(Field {
                path: path.into(),
                label: label.into(),
                section: section.into(),
                kind,
                options: vec![],
            });
        }
    };
    add("geometry", "/name", "Design name", "text");
    add("geometry", "/frequency_Hz", "Frequency (Hz)", "number");
    add(
        "geometry",
        "/shell/inner_radius_m",
        "Inner radius (m)",
        "number",
    );
    add(
        "geometry",
        "/shell/nominal_pitch_m",
        "Nominal patch pitch (m)",
        "number",
    );
    for (key, label) in [
        ("center_m", "Center (m)"),
        ("source_m", "Prescribed source (m)"),
        ("target_m", "Target (m)"),
    ] {
        add("geometry", &format!("/{key}"), label, "numbers");
    }
    for (key, label) in [
        ("epsilon_r", "Relative permittivity (assumed)"),
        ("loss_tangent", "Loss tangent (assumed)"),
    ] {
        add("material", &format!("/material/{key}"), label, "number");
    }
    for (key, label) in [
        ("min_thickness_m", "Minimum wall thickness (m)"),
        ("max_thickness_m", "Maximum wall thickness (m)"),
        ("thickness_step_m", "Thickness step (m)"),
    ] {
        add("material", &format!("/realization/{key}"), label, "number");
    }
    for (index, label) in [
        "Piston (rad)",
        "Radial quadratic (rad)",
        "Radial quartic (rad)",
        "Azimuthal astigmatism (rad)",
    ]
    .iter()
    .enumerate()
    {
        add(
            "phase",
            &format!("/design/coefficients_rad/{index}"),
            label,
            "number",
        );
        for axis in 0..2 {
            add(
                "phase",
                &format!("/design/bounds_rad/{index}/{axis}"),
                &format!(
                    "Coefficient {} {} bound",
                    index + 1,
                    if axis == 0 { "lower" } else { "upper" }
                ),
                "number",
            );
        }
    }
    add(
        "phase",
        "/design/coefficient_step_rad",
        "Coefficient step (rad)",
        "number",
    );
    for (index, _) in scene["observation"]["offsets_m"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .skip(1)
    {
        add(
            "observation",
            &format!("/observation/offsets_m/{index}"),
            &format!("Probe {} offset from target (m)", index + 1),
            "numbers",
        );
    }
    for (key, label, kind) in [
        ("seed", "Random seed", "integer"),
        ("max_evaluations", "Maximum ADO evaluations", "integer"),
        ("max_seconds", "Time budget (s)", "number"),
        ("max_memory_mb", "Memory budget (MiB)", "integer"),
    ] {
        add("budgets", &format!("/optimization/{key}"), label, kind);
    }
    add(
        "budgets",
        "/solver/patch_chunk_size",
        "Patches per runtime chunk",
        "integer",
    );
    fields
}
fn button(action: &str, label: &str) -> String {
    format!(
        "<button data-action=\"hemisphere-{action}\">{}</button>",
        escape(label)
    )
}
pub fn render(session: &Session, document: &str, message: &str, error: bool) -> String {
    let workspace = &session.workspace;
    let result = if session.pane == "results" {
        workspace.selected_result.as_ref()
    } else {
        None
    };
    let shown = result.map(|r| &r["scene"]).unwrap_or(&workspace.draft);
    let layout = contract::layout(shown).expect("admitted hemisphere layout");
    let mut tree = String::new();
    for (id, label) in [
        ("geometry", "Shell, source and target"),
        ("material", "Material and wall thickness"),
        ("phase", "Phase coefficients"),
        ("observation", "Observation probes"),
        ("budgets", "Execution budgets"),
    ] {
        let _ = write!(
            tree,
            "<button class=\"tree-object {}\" data-action=\"hemisphere-section\" data-section=\"{id}\">{label}</button>",
            if id == session.section {
                "selected"
            } else {
                ""
            }
        );
    }
    let mut properties = String::new();
    for (index, f) in fields(&workspace.draft)
        .iter()
        .enumerate()
        .filter(|(_, f)| f.section == session.section)
    {
        let committed = workspace.draft.pointer(&f.path).expect("offered property");
        let value = session.pending.get(&f.path).cloned().unwrap_or_else(|| {
            committed.as_str().map(str::to_string).unwrap_or_else(|| {
                if let Some(a) = committed.as_array() {
                    a.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                } else {
                    committed.to_string()
                }
            })
        });
        let _ = write!(
            properties,
            "<label for=\"hemisphere-property-{index}\">{}</label><input id=\"hemisphere-property-{index}\" data-hemi-property=\"{}\" value=\"{}\">",
            escape(&f.label),
            escape(&f.path),
            escape(&value)
        );
    }
    let mut presets = format!(
        "<button class=\"tree-object\" data-action=\"hemisphere-preset\" data-preset=\"{PRESET}\">Built-in 60 GHz hemisphere</button>"
    );
    for preset in &workspace.presets {
        let _ = write!(
            presets,
            "<button class=\"tree-object\" data-action=\"hemisphere-preset\" data-preset=\"{}\">{}</button>",
            escape(&preset.id),
            escape(&preset.name)
        );
    }
    let result_view=result.map(results).unwrap_or_else(||if session.pane=="results"{"<p>No recorded hemisphere result. Import an exact v2 result or workspace to inspect scalar evidence.</p>".into()}else{design_summary(shown)});
    let preview = if document.len() <= 256 * 1024 {
        document
    } else {
        ""
    };
    format!(
        "<header class=\"titlebar\"><div class=\"brand\">MetaClaw <span>Hemispherical radome</span><small>Scalar simulation evidence</small></div></header><div class=\"ribbon\"><div><label>Portable work</label>{}{}{}{}</div></div><div class=\"notice {}\" role=\"status\">{}</div><main class=\"workbench\"><aside class=\"project\"><div class=\"project-title\">{}<small>revision {} · {} pending properties</small></div>{tree}<h2>Named presets</h2>{presets}<label for=\"hemisphere-preset-name\">New preset name</label><input id=\"hemisphere-preset-name\">{}<p>Named preset edits are retained when switching. Save an edited built-in scene as a named preset first.</p></aside><section class=\"center\"><nav class=\"pane-tabs\">{}{}</nav><div class=\"viewport\">{}</div><div class=\"model-caption\">{} polar rings · {} physical patches · {} sectors on the last ring. The drawing samples the upper hemisphere and open mounting rim. It is not the fabrication mesh or an RF field. {}</div><div class=\"results\">{result_view}</div><details class=\"document\"><summary>Portable hemisphere document</summary><p>Exact scene, result and workspace v2; maximum 4 MiB. Large documents remain available as downloads.</p><textarea id=\"lens-document\" data-hemi-document=\"true\" aria-label=\"Hemisphere portable document\">{}</textarea><div>{}</div></details></section><aside class=\"properties\"><h2>Editable physical draft</h2><fieldset class=\"property-fields\" {}>{properties}</fieldset>{}{}{}<p>Polar limit is fixed at π/2. Material remains an explicit user assumption. The first observation probe is the target itself.</p><h2>Runtime contract</h2><p>Evaluation requires the explicit runtime capability below. All-patch completion, calibration and whole-dome Maxwell qualification are separate facts.</p><p>Recorded scalar results retain exact source geometry, coefficients and probes. No result is synthesized in the browser.</p></aside></main>",
        button("save", "Save workspace"),
        button("export", "Export workspace"),
        button("export-scene", "Export scene"),
        format_args!(
            "{}{}",
            button("export-csv", "Export recorded probes CSV"),
            button("export-geometry", "Export geometry samples CSV")
        ),
        if error { "error" } else { "" },
        escape(message),
        escape(workspace.draft["name"].as_str().unwrap_or("")),
        workspace.draft["revision"],
        session.pending.len(),
        button("save-preset", "Save named preset"),
        crate::view::pane_button(
            "hemisphere-model",
            "Editable design",
            session.pane == "model",
            false
        ),
        crate::view::pane_button(
            "hemisphere-results",
            "Recorded scalar result",
            session.pane == "results",
            false
        ),
        geometry(shown, result),
        layout.rings,
        layout.patches,
        layout.rim_sectors,
        if result.is_some() && !workspace.current() {
            "The editable draft differs from this recorded source."
        } else {
            ""
        },
        escape(preview),
        button("open", "Open pasted document"),
        if session.editable().is_err() || session.pane == "results" {
            "disabled"
        } else {
            ""
        },
        button("validate", "Validate drafts"),
        button("apply", "Apply drafts"),
        button("discard", "Discard drafts")
    )
}
pub fn geometry(scene: &Value, result: Option<&Value>) -> String {
    let radius = scene["shell"]["inner_radius_m"].as_f64().unwrap_or(1.);
    let center = [0, 1, 2].map(|i| scene["center_m"][i].as_f64().unwrap_or(0.));
    let project = |p: [f64; 3]| {
        let p = [0, 1, 2].map(|i| (p[i] - center[i]) / radius);
        (
            380. + (p[0] - p[1]) * 130.,
            270. + (p[0] + p[1]) * 45. - p[2] * 200.,
        )
    };
    let mut svg = String::from(
        "<svg viewBox=\"0 0 760 410\" role=\"img\" aria-label=\"Hemispherical shell, mounting rim and prescribed source\"><rect width=\"760\" height=\"410\" fill=\"#edf4f1\"/>",
    );
    for j in 1..=48 {
        let theta = std::f64::consts::FRAC_PI_2 * j as f64 / 48.;
        let coordinates = (0..=96)
            .map(|k| {
                let phi = std::f64::consts::TAU * k as f64 / 96.;
                let (x, y) = project([
                    center[0] + radius * theta.sin() * phi.cos(),
                    center[1] + radius * theta.sin() * phi.sin(),
                    center[2] + radius * theta.cos(),
                ]);
                format!("{x:.3},{y:.3}")
            })
            .collect::<Vec<_>>()
            .join(" ");
        let _ = write!(
            svg,
            "<polyline points=\"{coordinates}\" fill=\"none\" stroke=\"#3f806a\" stroke-width=\"{}\" opacity=\"{}\"/>",
            if j == 48 { 2. } else { 0.5 },
            if j == 48 { 1. } else { 0.35 }
        );
    }
    for k in 0..12 {
        let phi = std::f64::consts::TAU * k as f64 / 12.;
        let coordinates = (0..=48)
            .map(|j| {
                let theta = std::f64::consts::FRAC_PI_2 * j as f64 / 48.;
                let (x, y) = project([
                    center[0] + radius * theta.sin() * phi.cos(),
                    center[1] + radius * theta.sin() * phi.sin(),
                    center[2] + radius * theta.cos(),
                ]);
                format!("{x:.3},{y:.3}")
            })
            .collect::<Vec<_>>()
            .join(" ");
        let _ = write!(
            svg,
            "<polyline points=\"{coordinates}\" fill=\"none\" stroke=\"#3f806a\" stroke-width=\".6\" opacity=\".4\"/>"
        );
    }
    let (x, y) = project([0, 1, 2].map(|i| scene["source_m"][i].as_f64().unwrap_or(0.)));
    let _ = write!(
        svg,
        "<circle cx=\"{x:.3}\" cy=\"{y:.3}\" r=\"5\" fill=\"#bd7840\"><title>Prescribed source</title></circle>"
    );
    let target = [0, 1, 2].map(|i| scene["target_m"][i].as_f64().unwrap_or(0.) - center[i]);
    let distance = target.iter().fold(0_f64, |n, v| n.hypot(*v));
    let (tx, ty) = project([0, 1, 2].map(|i| center[i] + radius * 1.15 * target[i] / distance));
    let (cx, cy) = project(center);
    let _ = write!(
        svg,
        "<defs><marker id=\"hemi-target-arrow\" viewBox=\"0 0 10 10\" refX=\"8\" refY=\"5\" markerWidth=\"5\" markerHeight=\"5\" orient=\"auto-start-reverse\"><path d=\"M 0 0 L 10 5 L 0 10 z\" fill=\"#397ed1\"/></marker></defs><line x1=\"{cx:.3}\" y1=\"{cy:.3}\" x2=\"{tx:.3}\" y2=\"{ty:.3}\" stroke=\"#397ed1\" stroke-width=\"2\" marker-end=\"url(#hemi-target-arrow)\"><title>Target direction; distance {distance:.6} m, arrow length normalized to the shell</title></line>"
    );
    let design_preview;
    let (preview, label) = if let Some(result) = result {
        (&result["geometry_preview"], "Recorded")
    } else {
        design_preview =
            contract::geometry_preview(scene, 17, 32).expect("admitted bounded preview");
        (&design_preview, "Design")
    };
    {
        let lo = scene["realization"]["min_thickness_m"]
            .as_f64()
            .unwrap_or(0.);
        let hi = scene["realization"]["max_thickness_m"]
            .as_f64()
            .unwrap_or(1.);
        for (i, p) in preview["points_m"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let (x, y) = project([0, 1, 2].map(|axis| p[axis].as_f64().unwrap_or(0.)));
            let height = preview["thickness_m"][i].as_f64().unwrap_or(0.);
            let hue = 210. - 180. * ((height - lo) / (hi - lo)).clamp(0., 1.);
            let _ = write!(
                svg,
                "<circle cx=\"{x:.3}\" cy=\"{y:.3}\" r=\"1.6\" fill=\"hsl({hue:.3},70%,45%)\"><title>{label} patch {} · thickness {height:.9} m</title></circle>",
                preview["patch_ids"][i]
            );
        }
    }
    svg.push_str("</svg>");
    svg
}
fn design_summary(scene: &Value) -> String {
    let count = contract::layout(scene).expect("admitted layout").patches;
    let samples =
        contract::patch_samples(scene, &[0, count / 2, count - 1]).expect("admitted samples");
    let mut html = String::from(
        "<h3>Compact phase and shell design</h3><p>Colored dots are bounded samples of the quantized design thickness. Phase below is the unwrapped geometric path plus the four design coefficients, before thickness compensation. These are design values; no field evaluation has run.</p><table><thead><tr><th>Patch</th><th>Center (m)</th><th>Design phase (rad)</th><th>Thickness (m)</th></tr></thead><tbody>",
    );
    for sample in samples {
        let _ = write!(
            html,
            "<tr><td>{}</td><td>{:?}</td><td>{:.12}</td><td>{:.9}</td></tr>",
            sample.id, sample.point_m, sample.phase_rad, sample.thickness_m
        );
    }
    html.push_str("</tbody></table>");
    html
}
/// Bounded geometry samples of the chosen model/result scene, never an expanded mesh.
pub fn geometry_csv(workspace: &Workspace, recorded: bool) -> Result<String> {
    let scene = if recorded {
        &workspace
            .selected_result
            .as_ref()
            .ok_or("Open a recorded hemisphere result first")?["scene"]
    } else {
        &workspace.draft
    };
    let preview = contract::geometry_preview(scene, 17, 32).map_err(|e| e.to_string())?;
    let ids = preview["patch_ids"]
        .as_array()
        .ok_or("Missing design samples")?
        .iter()
        .map(|v| v.as_u64().ok_or("Invalid sample index"))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let samples = contract::patch_samples(scene, &ids).map_err(|e| e.to_string())?;
    let mut csv = String::from(
        "patch_id,ring,sector,x_m,y_m,z_m,normal_x,normal_y,normal_z,area_m2,theta_rad,phi_rad,design_phase_rad,thickness_m\n",
    );
    for p in samples {
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            p.id,
            p.ring,
            p.sector,
            p.point_m[0],
            p.point_m[1],
            p.point_m[2],
            p.normal[0],
            p.normal[1],
            p.normal[2],
            p.area_m2,
            p.theta_rad,
            p.phi_rad,
            p.phase_rad,
            p.thickness_m
        );
    }
    Ok(csv)
}
fn results(result: &Value) -> String {
    let mut html = format!(
        "<h3>Recorded scalar run {}</h3><p>Candidate {} · {} patches evaluated · {} probes · full wave: no</p><table><thead><tr><th>Probe (m)</th><th>Bare complex field</th><th>With dome complex field</th><th>Dome phase (rad)</th></tr></thead><tbody>",
        escape(result["run_id"].as_str().unwrap_or("")),
        escape(result["candidate_id"].as_str().unwrap_or("")),
        result["evaluation"]["evaluated_patch_count"],
        result["evaluation"]["probe_count"]
    );
    for (i, p) in result["observation"]["points_m"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let obs = &result["observation"];
        let re = obs["lens"]["real"][i].as_f64().unwrap_or(0.);
        let im = obs["lens"]["imag"][i].as_f64().unwrap_or(0.);
        let _ = write!(
            html,
            "<tr><td>{}</td><td>{} + j {}</td><td>{re:.9e} + j {im:.9e}</td><td>{:.9}</td></tr>",
            escape(&p.to_string()),
            obs["bare"]["real"][i],
            obs["bare"]["imag"][i],
            im.atan2(re)
        );
    }
    html.push_str("</tbody></table>");
    for key in ["metrics", "provenance", "limitations"] {
        let _ = write!(
            html,
            "<details><summary>{key}</summary><pre>{}</pre></details>",
            escape(&pretty(&result[key]))
        );
    }
    html
}
pub fn csv(workspace: &Workspace) -> Result<String> {
    let result = workspace
        .selected_result
        .as_ref()
        .ok_or("Open a recorded hemisphere result first")?;
    let mut csv = String::from(
        "run_id,candidate_id,probe,x_m,y_m,z_m,bare_real,bare_imag,lens_real,lens_imag\n",
    );
    let quote = |v: &Value| {
        let text = v.as_str().unwrap_or("");
        let prefix = if text.trim_start().starts_with(['=', '+', '-', '@']) {
            "'"
        } else {
            ""
        };
        format!("\"{prefix}{}\"", text.replace('"', "\"\""))
    };
    for (i, p) in result["observation"]["points_m"]
        .as_array()
        .ok_or("Missing recorded probes")?
        .iter()
        .enumerate()
    {
        let obs = &result["observation"];
        let _ = writeln!(
            csv,
            "{},{},{i},{},{},{},{},{},{},{}",
            quote(&result["run_id"]),
            quote(&result["candidate_id"]),
            p[0],
            p[1],
            p[2],
            obs["bare"]["real"][i],
            obs["bare"]["imag"][i],
            obs["lens"]["real"][i],
            obs["lens"]["imag"][i]
        );
    }
    Ok(csv)
}
