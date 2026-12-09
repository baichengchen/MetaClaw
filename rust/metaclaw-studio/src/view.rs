//! Rust-authored desktop DOM. Every external string is escaped before HTML insertion.
use crate::model::{Workspace, bounds};
use serde_json::Value;
use std::fmt::Write;

#[cfg(target_arch = "wasm32")]
#[path = "view_browser.rs"]
pub mod browser;

/// A view selection preserves its original action and makes selection explicit.
pub fn pane_button(action: &str, label: &str, selected: bool, disabled: bool) -> String {
    format!(
        "<button data-action=\"{}\" aria-pressed=\"{selected}\" {}>{}</button>",
        escape(action),
        if disabled { "disabled" } else { "" },
        escape(label)
    )
}

/// View-only framing. Physical coordinates and the source model are untouched.
pub fn camera_viewbox(current: &str, action: &str) -> crate::model::Result<String> {
    if action == "antenna-view-fit" {
        return Ok("0 0 760 430".into());
    }
    let factor = match action {
        "antenna-view-in" => 0.8,
        "antenna-view-out" => 1.25,
        _ => return Err("Unknown antenna camera action".into()),
    };
    let values = current
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| "Antenna camera frame is invalid")?;
    if values.len() != 4
        || !values.iter().all(|v| v.is_finite())
        || values[2] <= 0.
        || values[3] <= 0.
    {
        return Err("Antenna camera frame is invalid".into());
    }
    let width = (values[2] * factor).clamp(95., 6080.);
    let height = width * 430. / 760.;
    Ok(format!(
        "{} {} {width} {height}",
        values[0] + (values[2] - width) / 2.,
        values[1] + (values[3] - height) / 2.
    ))
}

pub fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}
pub fn pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_else(|_| "null".into())
}
fn button(action: &str, label: &str, disabled: bool) -> String {
    format!(
        "<button data-action=\"{}\" {}>{}</button>",
        escape(action),
        if disabled { "disabled" } else { "" },
        escape(label)
    )
}

pub fn geometry(scene: &Value, selected: Option<&str>) -> String {
    geometry_projection(scene, selected, false)
}
fn geometry_projection(scene: &Value, selected: Option<&str>, recorded: bool) -> String {
    let mut objects = Vec::new();
    for (kind, color) in [("dielectrics", "#4e7397"), ("conductors", "#d5a665")] {
        for c in scene[kind].as_array().into_iter().flatten() {
            if let Ok(b) = bounds(&c["bounds_m"], c["kind"] == "sheet") {
                // Isometric projection of the declared input boxes, not electromagnetic fields.
                let corners: Vec<(f64, f64)> = (0..8)
                    .map(|i| {
                        let x = b[i & 1];
                        let y = b[2 + ((i >> 1) & 1)];
                        let z = b[4 + ((i >> 2) & 1)];
                        (x - y, (x + y) * 0.38 - z * 1.25)
                    })
                    .collect();
                let active = c["role"] != "design"
                    || scene["initial_conductor_ids"]
                        .as_array()
                        .is_some_and(|ids| ids.contains(&c["id"]));
                objects.push((
                    c["id"].as_str().unwrap_or("object"),
                    kind,
                    color,
                    corners,
                    active,
                    b,
                ));
            }
        }
    }
    let mut min = (f64::INFINITY, f64::INFINITY);
    let mut max = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (_, _, _, p, _, _) in &objects {
        for (x, y) in p {
            min.0 = min.0.min(*x);
            min.1 = min.1.min(*y);
            max.0 = max.0.max(*x);
            max.1 = max.1.max(*y);
        }
    }
    // Fit projected physical bounds inside the view, leaving room for labels
    // and the axis key. This changes only drawing coordinates, never geometry.
    let scale = (680. / (max.0 - min.0).max(1e-12)).min(300. / (max.1 - min.1).max(1e-12));
    let namespace = if recorded { "recorded" } else { "model" };
    let label = if recorded {
        "Recorded native candidate geometry"
    } else {
        "Unsolved input geometry"
    };
    let mut svg = format!(
        "<svg viewBox=\"0 0 760 430\" aria-label=\"{label}\" role=\"img\"><defs><pattern id=\"{namespace}-grid\" width=\"24\" height=\"24\" patternUnits=\"userSpaceOnUse\"><path d=\"M24 0H0V24\" fill=\"none\" stroke=\"#dce3e9\" stroke-width=\"0.5\"/></pattern></defs><rect width=\"760\" height=\"430\" fill=\"url(#{namespace}-grid)\"/>",
    );
    for (id, kind, color, points, active, bounds) in &objects {
        let _ = write!(
            svg,
            "<g data-geometry-object=\"{}\" data-geometry-section=\"{kind}\" data-geometry-active=\"{active}\" data-geometry-bounds=\"{}\">",
            escape(id),
            escape(&serde_json::to_string(bounds).unwrap())
        );
        let action = if recorded {
            String::new()
        } else {
            format!(
                " data-action=\"select\" data-section=\"{kind}\" data-object=\"{}\"",
                escape(id)
            )
        };
        for face in [[0, 1, 3, 2], [0, 2, 6, 4], [0, 1, 5, 4], [4, 5, 7, 6]] {
            let coords = face
                .iter()
                .map(|i| {
                    format!(
                        "{:.2},{:.2}",
                        (points[*i].0 - (min.0 + max.0) / 2.) * scale + 380.,
                        (points[*i].1 - (min.1 + max.1) / 2.) * scale + 205.
                    )
                })
                .collect::<Vec<_>>()
                .join(" ");
            let _ = write!(
                svg,
                "<polygon points=\"{coords}\" fill=\"{color}\" fill-opacity=\"{}\" stroke=\"{}\" stroke-width=\"{}\"{action}><title>{}</title></polygon>",
                if *kind == "dielectrics" {
                    "0.22"
                } else if !active {
                    "0.04"
                } else {
                    "0.8"
                },
                if selected == Some(*id) {
                    "#1c69a6"
                } else {
                    "#766047"
                },
                if selected == Some(*id) { "2.4" } else { "0.6" },
                escape(id)
            );
        }
        svg.push_str("</g>");
    }
    // The arrow is the declared positive-to-return integration path. It is not
    // a computed current contour or a field sample.
    let _ = write!(
        svg,
        "<defs><marker id=\"{namespace}-port-arrow\" markerWidth=\"8\" markerHeight=\"8\" refX=\"6\" refY=\"3\" orient=\"auto\"><path d=\"M0 0L6 3L0 6\" fill=\"none\" stroke=\"#146746\"/></marker></defs>"
    );
    for port in scene["ports"].as_array().into_iter().flatten() {
        let Some(id) = port["id"].as_str() else {
            continue;
        };
        let Some(line) = port["integration_line_m"]
            .as_array()
            .filter(|l| l.len() == 2)
        else {
            continue;
        };
        let mut projected = Vec::new();
        for point in line {
            if let Some(p) = point.as_array().filter(|p| p.len() == 3)
                && let (Some(x), Some(y), Some(z)) = (p[0].as_f64(), p[1].as_f64(), p[2].as_f64())
            {
                projected.push((
                    (x - y - (min.0 + max.0) / 2.) * scale + 380.,
                    ((x + y) * 0.38 - z * 1.25 - (min.1 + max.1) / 2.).mul_add(scale, 205.),
                ));
            }
        }
        if projected.len() == 2 {
            let (a, b) = (projected[0], projected[1]);
            let action = if recorded {
                String::new()
            } else {
                format!(
                    " data-action=\"select\" data-section=\"ports\" data-object=\"{}\"",
                    escape(id)
                )
            };
            let _ = write!(
                svg,
                "<g data-geometry-port=\"{}\" data-integration-line=\"{}\"{action}><title>{}: positive terminal to return; declared voltage path</title><line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"#146746\" stroke-width=\"3\" marker-end=\"url(#{namespace}-port-arrow)\"/><circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"4\" fill=\"#146746\"/><text x=\"{:.2}\" y=\"{:.2}\" fill=\"#146746\" font-size=\"12\">{}</text></g>",
                escape(id),
                escape(&port["integration_line_m"].to_string()),
                escape(id),
                a.0,
                a.1,
                b.0,
                b.1,
                a.0,
                a.1,
                a.0 + 8.,
                a.1 - 8.,
                escape(id)
            );
        }
    }
    let caption = if recorded {
        "Recorded geometry · metres · faint tiles are inactive design sites"
    } else {
        "Input geometry · metres · faint tiles are unselected design sites"
    };
    if recorded {
        let _ = write!(svg, "<text x=\"22\" y=\"395\" fill=\"#485e70\" font-size=\"13\">{caption}</text>");
    } else {
        // The visible input caption is HTML below the viewport, so it remains
        // readable when the physical projection is fitted into a short pane.
        let _ = write!(svg, "<desc>{caption}</desc>");
    }
    svg.push_str("<path d=\"M665 370l45 14M665 370l-26 27M665 370v-45\" stroke=\"#587489\"/><text x=\"714\" y=\"389\">x</text><text x=\"630\" y=\"412\">y</text><text x=\"662\" y=\"318\">z</text></svg>");
    svg
}

/// Complete response-bound geometry. The job is independently validated here;
/// no mutable workspace or draft selection can enter this read-only projection.
pub fn recorded_geometry(job: &Value) -> crate::model::Result<String> {
    crate::model::validate_job(job, None, None)?;
    let entry = job["candidates"]
        .as_array()
        .and_then(|v| v.first())
        .ok_or("No completed candidate geometry")?;
    let mut scene = job["scene"].clone();
    scene["initial_conductor_ids"] = entry["candidate"]["conductor_ids"].clone();
    let selected = scene["initial_conductor_ids"]
        .as_array()
        .ok_or("Recorded conductor selection absent")?;
    let fixed = scene["conductors"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["role"] != "design")
        .count();
    Ok(format!(
        "<figure class=\"recorded-geometry\" data-renderer=\"svg\" data-native-owner=\"{}\" data-candidate-owner=\"{}\" data-scene-owner=\"{}\" data-scene-revision=\"{}\"><h3>Recorded candidate geometry</h3>{}<figcaption>{} fixed conductors + {} selected design tiles; {} declared conductor entities and {} dielectric volumes. Faint tiles are inactive design sites. Port arrows retain the recorded voltage paths.</figcaption></figure>",
        escape(
            entry["result"]["evidence"]["native_run_id"]
                .as_str()
                .unwrap()
        ),
        escape(entry["candidate"]["id"].as_str().unwrap()),
        escape(scene["id"].as_str().unwrap()),
        escape(&scene["revision"].to_string()),
        geometry_projection(&scene, None, true),
        fixed,
        selected.len(),
        scene["conductors"].as_array().unwrap().len(),
        scene["dielectrics"].as_array().unwrap().len()
    ))
}

pub struct View<'a> {
    pub workspace: &'a Workspace,
    pub busy: bool,
    pub message: &'a str,
    pub error: bool,
    pub readiness: Option<&'a Value>,
    pub catalog: Option<&'a Value>,
    pub object_section: &'a str,
    pub document: &'a str,
    pub restore_blocked: bool,
    pub field_view: Option<&'a Value>,
    pub field_region: &'a str,
    pub property_drafts: Option<&'a crate::properties::Drafts>,
}
pub fn render(v: View<'_>) -> String {
    let w = v.workspace;
    let edit_blocked = v.busy || w.active() || w.unknown_submission || v.restore_blocked;
    let mut html = String::from(
        "<header class=\"titlebar\"><div class=\"brand\">M<span>MetaHz</span><small>EM Studio</small></div><nav aria-label=\"Application\"><button data-action=\"coverage\">Capabilities</button></nav></header><section class=\"ribbon\" aria-label=\"Desktop commands\"><div><label>Project</label>",
    );
    html.push_str(&button("export", "Copy workspace to editor", v.busy));
    html.push_str(&button("restore", "Open workspace text", edit_blocked));
    html.push_str(&button("save", "Save browser workspace", v.restore_blocked));
    html.push_str("</div><div><label>Model</label>");
    html.push_str(&button("apply-scene", "Apply scene text", edit_blocked));
    html.push_str("</div><div><label>Runtime</label>");
    html.push_str(&button("connect", "Connect / capabilities", v.busy));
    html.push_str("</div></section>");
    let _ = write!(
        html,
        "<div class=\"notice {}\" role=\"status\">{}</div>",
        if v.error { "error" } else { "" },
        escape(v.message)
    );
    if v.restore_blocked {
        html.push_str("<div class=\"notice error\">Saved state could not be admitted. It has not been overwritten. Inspect it in the text panel, or ");
        html.push_str(&button(
            "discard-invalid",
            "Discard invalid browser state",
            false,
        ));
        html.push_str("</div>");
    }
    if w.unknown_submission {
        if let Some(id) = &w.pending_evaluation_request_id {
            html.push_str(&format!("<div class=\"notice error\">Request completion is uncertain. Saved request {} will be looked up without submitting another solve.",escape(id)));
            html.push_str(&button("recover", "Find saved evaluation", v.busy));
        } else {
            html.push_str("<div class=\"notice error\">Request completion is uncertain. No automatic resubmission. Reconcile the runtime job by exact ID, then refresh or cancel it.<input id=\"recover-id\" aria-label=\"Owned runtime job ID\" placeholder=\"32-character job ID\">");
            html.push_str(&button("recover", "Read exact owned job", v.busy));
        }
        html.push_str("</div>");
    }
    html.push_str("<main class=\"workbench\"><aside class=\"project\"><h2>Project Manager</h2>");
    let _ = write!(
        html,
        "<div class=\"project-title\">◈ {}<small>revision {} · SI metres</small></div>",
        escape(w.scene["name"].as_str().unwrap_or("Model")),
        w.scene["revision"]
    );
    for (section, label) in [
        ("conductors", "Conductors"),
        ("dielectrics", "Dielectrics"),
        ("materials", "Materials"),
        ("ports", "Excitations / ports"),
    ] {
        let _ = write!(html, "<details open><summary>{label}</summary>");
        for object in w.scene[section].as_array().into_iter().flatten() {
            let id = object["id"].as_str().unwrap_or("");
            let _ = write!(
                html,
                "<button class=\"tree-object {}\" data-action=\"select\" data-section=\"{section}\" data-object=\"{}\">{} {}</button>",
                if w.selected.as_deref() == Some(id) {
                    "selected"
                } else {
                    ""
                },
                escape(id),
                if section == "materials" { "◇" } else { "▧" },
                escape(id)
            );
        }
        html.push_str("</details>");
    }
    for (section, label, items) in [
        ("excitations", "Sources", vec![("source", "Lumped source")]),
        (
            "boundary",
            "Boundaries",
            vec![("exterior", "Exterior / six faces")],
        ),
        (
            "mesh",
            "Mesh operations",
            vec![("cartesian", "Cartesian grid / PML")],
        ),
        (
            "setup",
            "Analysis setup",
            vec![("setup", "Solver and budgets")],
        ),
        (
            "frequencies",
            "Frequency sweep",
            vec![("sweep", "Requested frequencies")],
        ),
    ] {
        let _ = write!(html, "<details open><summary>{label}</summary>");
        for (id, title) in items {
            let _ = write!(
                html,
                "<button class=\"tree-object\" data-action=\"select\" data-section=\"{section}\" data-object=\"{id}\">{title}</button>"
            );
        }
        html.push_str("</details>");
    }
    let _ = write!(
        html,
        "<details open><summary>Analysis</summary><p>{} frequency samples<br>Boundary: {}<br>PML: {} cells</p></details>",
        w.scene["frequencies_hz"].as_array().map_or(0, Vec::len),
        escape(w.scene["boundary"]["type"].as_str().unwrap_or("")),
        w.scene["mesh"]["pml_cells"]
    );
    html.push_str("<details open><summary>Results</summary>");
    html.push_str(&button("results", "Simulation & results", false));
    html.push_str("</details></aside><section class=\"center\"><div class=\"pane-tabs\" aria-label=\"Antenna views\">");
    html.push_str(&pane_button(
        "model",
        "Model & placement",
        w.pane == "model",
        false,
    ));
    html.push_str(&pane_button(
        "results",
        "Simulation & results",
        w.pane == "results",
        false,
    ));
    html.push_str("</div>");
    html.push_str(&format!(
        "<section data-simulation-controls {}>",
        if w.pane == "results" { "" } else { "hidden" }
    ));
    html.push_str(&button("readiness", "Check readiness", edit_blocked));
    html.push_str(&button(
        "evaluate",
        "Evaluate once",
        edit_blocked || v.readiness.is_none_or(|r| r["ready"] != true),
    ));
    html.push_str(&button(
        "refresh",
        "Refresh owned job",
        v.busy || w.job.is_none(),
    ));
    html.push_str(&button("cancel", "Cancel owned job", v.busy || !w.active()));
    html.push_str(&format!("<div class=\"readiness\" data-readiness=\"{}\" data-scene-id=\"{}\" data-scene-revision=\"{}\"><h3>Exact scene readiness</h3><p>{}</p></div>",v.readiness.map_or("pending",|r|if r["ready"]==true {"ready"} else {"blocked"}),escape(w.scene["id"].as_str().unwrap_or("")),w.scene["revision"],v.readiness.map_or_else(||"Check the paired runtime before requesting a solve.".into(),|r|escape(&pretty(&r["requirements"])))));
    html.push_str("</section>");
    if w.pane == "coverage" {
        html.push_str("<article class=\"coverage\"><h1>Antenna capabilities</h1><p>Edit each named model independently, check the paired runtime for the exact scene, and read only results bound to that scene and candidate. Metamaterial offers one bounded Agentic Discovery (ADO) owner. MetaRayBan offers one HARP evaluation; its discovery adapter is pending.</p><p>Recorded whole geometry, RF and requested E/H point samples retain their native identity. Sampling support, model selection and solver availability are checked by the connected runtime. UI availability does not establish numerical convergence or physical qualification.</p><p>Dashboard, Lens, RFIC, RF Design and Learning have separate routes and runtime capability states.</p></article>");
    } else if w.pane == "results" {
        html.push_str(&results(w));
        if let Some(job) = w.current_job()
            && job["status"] == "succeeded"
        {
            html.push_str(&button("fields", "Load recorded E/H fields", v.busy));
            if let Some(fields) = v.field_view {
                if fields["schema"] == "metaclaw.rust-scene-field-view/1" {
                    if crate::antenna_fields::validate_view(fields, job).is_ok() {
                        html.push_str(&crate::antenna_fields::render_bound(
                            &fields["observations"],
                            &job["scene"],
                            fields["candidate"]["id"].as_str().unwrap(),
                            v.field_region.parse().unwrap_or(0),
                        ));
                    }
                } else {
                    html.push_str(&field_plot(fields, v.field_region));
                }
            } else if let Ok(o) = crate::antenna_fields::embedded(job) {
                html.push_str(&crate::antenna_fields::render_bound(
                    o,
                    &job["scene"],
                    job["best_candidate_id"].as_str().unwrap(),
                    v.field_region.parse().unwrap_or(0),
                ));
            }
        }
    } else {
        html.push_str("<div class=\"viewport\" data-antenna-view><nav class=\"viewport-controls\" aria-label=\"Antenna camera\"><span>Input model · isometric</span><button data-action=\"antenna-view-out\" aria-label=\"Zoom out antenna view\">−</button><button data-action=\"antenna-view-in\" aria-label=\"Zoom in antenna view\">+</button><button data-action=\"antenna-view-fit\">Fit design</button></nav>");
        html.push_str(&geometry(&w.scene, w.selected.as_deref()));
        html.push_str("</div><div class=\"model-caption\"><span class=\"input-geometry-caption\">Input geometry · metres · faint tiles are unselected design sites.</span> Select an object here or in the tree; edit in Properties. Scene changes hide previous results.</div>");
    }
    if w.pane == "results" && w.scene["id"] != crate::antenna_presets::METAMATERIAL {
        html.push_str("<section class=\"saved-result\" data-testid=\"saved-result-reader\"><h3>Open saved result</h3><p>Read a completed job from the paired runtime. Its scene and settings must match this draft. No solve or draft replacement.</p><label for=\"saved-result-id\">Saved job ID</label><input id=\"saved-result-id\" aria-label=\"Saved job ID\" maxlength=\"32\" spellcheck=\"false\" autocomplete=\"off\">");
        html.push_str(&button("open-saved-job", "Open saved result", edit_blocked));
        html.push_str("</section>");
    }
    html.push_str("<details class=\"document\"><summary>Advanced · scene / workspace / recorded job</summary><p>Paste a canonical YAML or JSON document. No file chooser or automatic solve.</p><textarea id=\"document\" spellcheck=\"false\" aria-label=\"Scene or workspace document\">");
    html.push_str(&escape(v.document));
    html.push_str("</textarea><div>");
    html.push_str(&button("show-scene", "Show scene text", v.busy));
    html.push_str(&button("apply-scene", "Apply scene text", edit_blocked));
    html.push_str(&button(
        "import-job",
        "Open finished job text",
        edit_blocked,
    ));
    html.push_str(&format!(
        "</div></details></section><aside class=\"properties\" {}><h2>Properties</h2>",
        if w.pane == "model" { "" } else { "hidden" }
    ));
    html.push_str(&crate::objects::controls(v.property_drafts, edit_blocked));
    html.push_str(&crate::ports::controls(w, v.property_drafts, edit_blocked));
    if let Some(id) = &w.selected
        && let Ok(fields) = crate::properties::fields(w, v.object_section, id)
    {
        let _ = write!(
            html,
            "<h3>{} · {}</h3><fieldset class=\"property-fields\" {}><legend>Editable parameters</legend>",
            escape(v.object_section),
            escape(id),
            if edit_blocked { "disabled" } else { "" }
        );
        let draft = v
            .property_drafts
            .and_then(|d| d.get(&crate::properties::key(v.object_section, id)));
        for f in fields {
            let value = draft.and_then(|d| d.get(&f.path)).unwrap_or(&f.value);
            let _ = write!(html, "<label>{}", escape(&f.label));
            match f.kind {
                crate::properties::Kind::Choice(choices) => {
                    let _ = write!(
                        html,
                        "<select aria-label=\"{}\" data-property=\"{}\">",
                        escape(&f.label),
                        escape(&f.path)
                    );
                    for choice in choices {
                        let _ = write!(
                            html,
                            "<option value=\"{choice}\" {}>{choice}</option>",
                            if value == choice { "selected" } else { "" }
                        );
                    }
                    html.push_str("</select>");
                }
                crate::properties::Kind::Numbers => {
                    let _ = write!(
                        html,
                        "<textarea rows=\"3\" aria-label=\"{}\" data-property=\"{}\">{}</textarea>",
                        escape(&f.label),
                        escape(&f.path),
                        escape(value)
                    );
                }
                kind => {
                    let _ = write!(
                        html,
                        "<input aria-label=\"{}\" data-property=\"{}\" type=\"text\" value=\"{}\" {}>",
                        escape(&f.label),
                        escape(&f.path),
                        escape(value),
                        if matches!(kind, crate::properties::Kind::ReadOnly) {
                            "readonly"
                        } else {
                            ""
                        }
                    );
                }
            }
            html.push_str("</label>");
        }
        html.push_str("</fieldset>");
        if v.object_section == "excitations" && w.scene.get("excitations").is_none() {
            html.push_str("<p class=\"property-note\">No explicit source is saved. These proposed source values take effect only on Apply.</p>");
        }
        if v.object_section == "excitations" {
            html.push_str("<p class=\"property-note\">Assign this source to the model's one current port. Removing an explicit source restores the backend default contract; it does not disable excitation. Runtime readiness decides support.</p>");
            if w.scene.get("excitations").is_some() {
                html.push_str(&button(
                    "remove-source",
                    "Remove explicit source",
                    edit_blocked,
                ));
            }
        }
        html.push_str(&button(
            "validate-properties",
            "Validate draft",
            edit_blocked,
        ));
        html.push_str(&button(
            "apply-properties",
            "Apply properties",
            edit_blocked,
        ));
        html.push_str(&button("cancel-properties", "Cancel edits", edit_blocked));
        if v.object_section == "ports" {
            html.push_str("<p class=\"property-note\">Port renaming updates its explicit source reference atomically. Polarity follows the positive-to-return arrow in the model. Reversal changes the physical input; amplitude and phase remain unchanged.</p>");
            html.push_str(&button(
                "reverse-port",
                "Reverse port polarity",
                edit_blocked,
            ));
        }
    }
    if let Some(id) = &w.selected
        && let Some(object) = w.scene[v.object_section]
            .as_array()
            .and_then(|a| a.iter().find(|x| x["id"] == *id))
    {
        let _ = write!(
            html,
            "<details class=\"advanced-properties\"><summary>Advanced object document · {}</summary><label for=\"object-editor\">{} · exact SI values</label><textarea id=\"object-editor\" spellcheck=\"false\">{}</textarea>",
            escape(id),
            escape(v.object_section),
            escape(&pretty(object))
        );
        html.push_str(&button("apply-object", "Apply object edit", edit_blocked));
        html.push_str("</details>");
    }
    html.push_str(
        "<details class=\"advanced-properties\"><summary>Advanced execution settings</summary><label for=\"solver\">Solver</label><select id=\"solver\">",
    );
    for (id, label) in [
        ("harp_v1", "HARP"),
        ("ansys_pyaedt", "Ansys PyAEDT"),
        ("witwin_maxwell", "WiTwin Maxwell"),
        ("pngf", "PNGF"),
    ] {
        let _ = write!(
            html,
            "<option value=\"{id}\" {}>{label}</option>",
            if w.solver == id { "selected" } else { "" }
        );
    }
    let _ = write!(
        html,
        "</select><label for=\"settings\">Resource / execution settings</label><textarea id=\"settings\" spellcheck=\"false\">{}</textarea>",
        escape(&pretty(&w.settings))
    );
    html.push_str(&button("apply-settings", "Apply setup", edit_blocked));
    html.push_str("</details>");
    if w.settings.get("numerical_profile_id").is_some() {
        html.push_str(&button(
            "close-profile",
            "Close owned profile session",
            v.busy || w.active() || w.unknown_submission,
        ));
    }
    if let Some(catalog) = v.catalog {
        html.push_str("<h3>Advertised private profiles</h3><select id=\"profile-scene\"><option value=\"\">Select a runtime scene</option>");
        for (pi, p) in catalog["preview_profiles"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            for (id, _) in p["scenes"].as_object().into_iter().flatten() {
                let _ = write!(
                    html,
                    "<option value=\"{}:{}\" {}>{} · {} {}</option>",
                    pi,
                    escape(id),
                    if p["enabled"] != true { "disabled" } else { "" },
                    escape(p["label"].as_str().unwrap_or("Profile")),
                    escape(id),
                    if p["enabled"] != true {
                        "(disabled)"
                    } else {
                        ""
                    }
                );
            }
        }
        html.push_str("</select>");
        html.push_str(&button(
            "load-profile",
            "Load exact advertised scene",
            edit_blocked,
        ));
    }
    html.push_str("</aside></main>");
    html
}

fn field_plot(v: &Value, region: &str) -> String {
    if v["schema"] == "metaclaw.rust-scene-field-view/1" {
        return crate::antenna_fields::render(&v["observations"], region.parse().unwrap_or(0));
    }
    let mut html = String::from(
        "<section class=\"field-results\"><h2>Recorded complex-vector field magnitude</h2><p>60 GHz · 1 W incident wave · zero incident phase. Physical sample locations in an x–y projection; no interpolation.</p><nav>",
    );
    for r in ["air_near", "air_far", "substrate_mid"] {
        let _ = write!(
            html,
            "<button data-action=\"field-region\" data-region=\"{r}\" aria-pressed=\"{}\">{r}</button>",
            region == r
        );
    }
    html.push_str("</nav><div class=\"field-pair\">");
    let points = v["points_m"].as_array().expect("admitted field view");
    let selected: Vec<_> = (0..points.len())
        .filter(|i| v["region_ids"][*i] == region)
        .collect();
    if selected.is_empty() {
        return "<p>No samples in selected region.</p>".into();
    }
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for i in &selected {
        for a in 0..3 {
            let x = points[*i][a].as_f64().unwrap();
            min[a] = min[a].min(x);
            max[a] = max[a].max(x);
        }
    }
    for (key, label, unit) in [
        ("E_magnitude_v_m", "E", "V/m"),
        ("H_magnitude_a_m", "H", "A/m"),
    ] {
        let peak = selected
            .iter()
            .map(|i| v[key][*i].as_f64().unwrap())
            .fold(0f64, f64::max);
        let _ = write!(
            html,
            "<article><h3>{label} · {region}</h3><svg viewBox=\"0 0 420 335\" role=\"img\" aria-label=\"Recorded {label} samples\"><rect x=\"35\" y=\"15\" width=\"360\" height=\"280\" fill=\"#f0f3f6\"/>"
        );
        for i in &selected {
            let p = &points[*i];
            let x = 35. + 360. * (p[0].as_f64().unwrap() - min[0]) / (max[0] - min[0]).max(1e-30);
            let y = 295. - 280. * (p[1].as_f64().unwrap() - min[1]) / (max[1] - min[1]).max(1e-30);
            let value = v[key][*i].as_f64().unwrap();
            let relative = if peak > 0. { value / peak } else { 0. };
            let hue = 240. * (1. - relative.sqrt());
            let _ = write!(
                html,
                "<circle cx=\"{x:.3}\" cy=\"{y:.3}\" r=\"3.2\" fill=\"hsl({hue:.2},85%,48%)\"><title>sample {i}: {value:.7e} {unit}</title></circle>"
            );
        }
        let _ = write!(
            html,
            "<text x=\"35\" y=\"316\" font-size=\"11\">x: {:.3}…{:.3} mm; y: {:.3}…{:.3} mm</text></svg><p>Blue 0 → red {peak:.5e} {unit}. Square-root color scale. {} samples; z {:.3}…{:.3} mm.</p></article>",
            min[0] * 1000.,
            max[0] * 1000.,
            min[1] * 1000.,
            max[1] * 1000.,
            selected.len(),
            min[2] * 1000.,
            max[2] * 1000.
        );
    }
    html.push_str("</div></section>");
    html
}

/// Render every recorded RF sample. Only the visual axis clips values below
/// -80 dB; target readings and the numeric table preserve the recorded value.
pub fn rf_chart(r: &Value, scene: &Value, candidate: &str) -> String {
    let fs = r["frequencies_hz"].as_array().expect("admitted RF result");
    let db = |i: usize| {
        let s = &r["s11"][i];
        20. * s[0].as_f64().unwrap().hypot(s[1].as_f64().unwrap()).log10()
    };
    let low = fs[0].as_f64().unwrap();
    let high = fs[fs.len() - 1].as_f64().unwrap();
    let mut points = String::new();
    for (i, f) in fs.iter().enumerate() {
        let x = 45. + (f.as_f64().unwrap() - low) / (high - low).max(1.) * 430.;
        let y = 20. - db(i).clamp(-80., 0.) / 80. * 220.;
        let _ = write!(points, "{x:.4},{y:.4} ");
    }
    let native = r["evidence"]["native_run_id"].as_str().unwrap_or("");
    let mut h = format!(
        "<figure class=\"recorded-rf\" data-native-owner=\"{}\" data-candidate-owner=\"{}\"><h3>Recorded S11</h3><svg viewBox=\"0 0 510 285\" role=\"img\" aria-label=\"Recorded full S11 scan\" data-rf-samples=\"{}\"><path d=\"M45 20V240H475\" fill=\"none\" stroke=\"currentColor\"/><polyline points=\"{points}\" fill=\"none\" stroke=\"#2460a5\" stroke-width=\"2\"/><text x=\"45\" y=\"270\">{:.3}–{:.3} GHz · S11 dB (axis −80…0)</text></svg><div data-testid=\"harp-discovery-targets\" data-sample-count=\"{}\">",
        escape(native),
        escape(candidate),
        fs.len(),
        low / 1e9,
        high / 1e9,
        fs.len()
    );
    for t in scene["targets"].as_array().into_iter().flatten() {
        if t["start_hz"] != t["stop_hz"] {
            continue;
        }
        let f = t["start_hz"].as_f64().unwrap();
        let reading = fs
            .iter()
            .position(|v| v.as_f64() == Some(f))
            .map(|i| {
                let value = db(i);
                if value.is_finite() {
                    format!("{value:.6} dB")
                } else {
                    "−∞ dB (recorded zero reflection)".into()
                }
            })
            .unwrap_or_else(|| "No exact recorded sample".into());
        let _ = write!(
            h,
            "<article data-target-frequency-hz=\"{f}\"><h4>{:.3} GHz</h4><p>{}</p><p>Requested limit {} dB</p></article>",
            f / 1e9,
            escape(&reading),
            escape(&t["max_s11_db"].to_string())
        );
    }
    h.push_str("</div><figcaption>All requested RF samples. Target readings use exact samples, with no fitting.</figcaption></figure>");
    h
}

fn results(w: &Workspace) -> String {
    let Some(job) = w.current_job() else {
        return "<article class=\"results\"><h1>No result bound to this model</h1><p>Check readiness, then explicitly evaluate. Edited geometry never inherits earlier RF data. Any saved previous job remains in the exported workspace.</p></article>".into();
    };
    let mut html = format!(
        "<article class=\"results\"><h1>Simulation & results</h1><dl><dt>Job</dt><dd>{}</dd><dt>State</dt><dd>{}</dd><dt>Solver</dt><dd>{}</dd></dl>",
        escape(job["id"].as_str().unwrap_or("")),
        escape(job["status"].as_str().unwrap_or("")),
        escape(w.solver.as_str())
    );
    if let Some(error) = job["error"].as_str() {
        let _ = write!(html, "<p class=\"error\">{}</p>", escape(error));
    }
    let entries = job["candidates"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if entries.is_empty() {
        html.push_str("<p>No completed native RF result has been published. Progress is the runtime's recorded state; no synthetic trace is displayed.</p>");
    }
    for e in entries {
        let r = &e["result"];
        let _ = write!(
            html,
            "<h3>Candidate {}</h3><p>Native owner: <code>{}</code>. Observed native output; independent scientific qualification is not established by this UI.</p>",
            escape(e["candidate"]["id"].as_str().unwrap_or("")),
            escape(r["evidence"]["native_run_id"].as_str().unwrap_or(""))
        );
        html.push_str("<div class=\"recorded-pair\">");
        match recorded_geometry(job) {
            Ok(geometry) => html.push_str(&geometry),
            Err(error) => {
                let _ = write!(
                    html,
                    "<p class=\"error\">Recorded geometry refused: {}</p>",
                    escape(&error)
                );
                continue;
            }
        }
        html.push_str(&rf_chart(
            r,
            &job["scene"],
            e["candidate"]["id"].as_str().unwrap_or(""),
        ));
        html.push_str("</div><details><summary>Complete recorded RF values</summary><table><tr><th>Frequency GHz</th><th>S11 real</th><th>S11 imaginary</th><th>|S11| dB</th><th>Z real Ω</th><th>Z imaginary Ω</th></tr>");
        for (i, f) in r["frequencies_hz"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let sr = r["s11"][i][0].as_f64().unwrap_or(0.);
            let si = r["s11"][i][1].as_f64().unwrap_or(0.);
            let magnitude = sr.hypot(si);
            let db = if magnitude == 0. {
                "−∞".into()
            } else {
                format!("{:.6}", 20. * magnitude.log10())
            };
            let _ = write!(
                html,
                "<tr><td>{:.9}</td><td>{sr:.8}</td><td>{si:.8}</td><td>{db}</td><td>{:.8}</td><td>{:.8}</td></tr>",
                f.as_f64().unwrap_or(0.) / 1e9,
                r["impedance_ohm"][i][0].as_f64().unwrap_or(0.),
                r["impedance_ohm"][i][1].as_f64().unwrap_or(0.)
            );
        }
        html.push_str("</table></details>");
        if r["powers"].is_object() {
            html.push_str("<h3>Independent power outputs · W per 1 W incident</h3><table><tr><th>Incident</th><th>Accepted</th><th>Radiated</th><th>Copper</th><th>Dielectric</th><th>Closure residual</th></tr><tr>");
            for key in ["pinc", "pacc", "prad", "pcu", "pdiel", "closure"] {
                let _ = write!(html, "<td>{}</td>", escape(&r["powers"][key].to_string()));
            }
            html.push_str("</tr></table>");
        }
        html.push_str("<details><summary>Recorded native evidence and resources</summary><pre>");
        html.push_str(&escape(&pretty(&r["evidence"])));
        html.push_str(&escape(&pretty(&r["resources"])));
        html.push_str("</pre></details>");
    }
    html.push_str("</article>");
    html
}
