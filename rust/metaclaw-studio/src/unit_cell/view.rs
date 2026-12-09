//! Rendering for the MetaHz Unit Cell Designer. Controls carry `data-action` or
//! `data-unit-property`; plots follow `native-design-workflow.js:17-31` and
//! `unit-cell-campaign.js:29-109` and draw only admitted native samples.
use super::design::{self, Design};
use super::{PRODUCT, SCHEMA, Session, kinds, remote};
use crate::view::escape;
use serde_json::Value;

/// Original features this editor does not provide, with their sources.
pub const UNSUPPORTED: &[(&str, &str)] = &[
    ("Three.js 3D viewport: orbit/pan/zoom, object picking, transform handles, render-quality selector, renderer facts, engine status and sim bar (replaced by the SVG top view and y = 0 section)", "python/simulation/templates/3d.html:222-257"),
    ("Draft & chat tab: box drafts, draft parameter table, browser draft storage and the Geometry IR viewer", "python/simulation/templates/3d.html:309-350, static/modeler-draft.js"),
    ("LLM geometry chat (Ollama extraction), its free-text examples and the chat-to-workflow 'Open native unit-cell workflow' handoff", "python/simulation/templates/3d.html:316-348, 1047-1147; POST /api/geometry (app.py)"),
    ("`metaclaw:geometry-changed` window event: exposed only as the explicit `unit-cell-geometry-changed` action", "python/simulation/static/native-design-workflow.js:39"),
    ("Canonical kinds v2 (hollow cube v2, PEC ground, grounded slab, strip grating, printed square patch): no route registers their builders, so they are validated drafts (builder order and messages, critic R1/R2/R4/R7 at normal incidence) with export only; SimIR emission and the critic R3/R9 rules are not reproduced", "python/simulation/simir/unit_cell_builders.py:35-322; metaclaw_core/unit_cell/critic.py:213-363"),
    ("structural_audit of v2 SimIR documents (needs a built SimIR document, which only the unregistered v2 builders emit)", "python/simulation/simir/unit_cell_builders.py:325-363"),
    ("Metasurface Designer scene workspace (array placement, phase design, coverage)", "python/simulation/templates/metasurface.html:31-37 -> /scene (scene.html, static/scene-house.js)"),
    ("Backend refusal text for non-2xx replies: the shared paired transport reports only the HTTP status, so builder refusals are shown from the identical local builder check and no refused mapping is sent", "python/simulation/design_workflows.py:114-120; browser.rs fetch()"),
    ("YAML 'Native job evidence' text and the mode-to-axis map keep sorted mapping keys instead of the reply's document order (statuses use the source order)", "python/simulation/static/native-design-workflow.js:11-16; unit-cell-campaign.js:93"),
];

/// `String(number)`.
pub fn js_string(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0. { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0. {
        return "0".into();
    }
    if (1e-6..1e21).contains(&x.abs()) {
        return format!("{x}");
    }
    let s = format!("{x:e}");
    match s.split_once('e') {
        Some((m, e)) if !e.starts_with('-') => format!("{m}e+{e}"),
        _ => s,
    }
}
/// `Number.prototype.toFixed(digits)`: exact decimal ties round away from zero.
pub fn to_fixed(x: f64, digits: usize) -> String {
    if !x.is_finite() || x.abs() >= 1e21 {
        return js_string(x);
    }
    let x = if x == 0. { 0. } else { x };
    let exact = format!("{:.1100}", x.abs());
    let dot = exact.find('.').unwrap_or(exact.len());
    let tail = exact.get(dot + 1 + digits..).unwrap_or("");
    let tie = tail.starts_with('5') && tail[1..].bytes().all(|b| b == b'0');
    if !tie {
        return format!("{:.*}", digits, x);
    }
    let mut kept: Vec<u8> = exact.as_bytes()[..dot + 1 + digits].to_vec();
    if digits == 0 {
        kept.pop();
    }
    let mut i = kept.len();
    loop {
        if i == 0 {
            kept.insert(0, b'1');
            break;
        }
        i -= 1;
        let digit = kept[i];
        if digit == b'9' {
            kept[i] = b'0';
        } else if digit != b'.' {
            kept[i] = digit + 1;
            break;
        }
    }
    let s = String::from_utf8(kept).unwrap_or_default();
    if x < 0. { format!("-{s}") } else { s }
}
/// `${value}` in a JavaScript template literal.
pub fn template(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.as_f64().map(js_string).unwrap_or_default(),
        Value::String(s) => s.clone(),
        Value::Array(a) => a
            .iter()
            .map(|v| if v.is_null() { String::new() } else { template(v) })
            .collect::<Vec<_>>()
            .join(","),
        Value::Object(_) => "[object Object]".into(),
    }
}

/// `MAT_COLORS` in its declaration order, matched like `matColor` (3d.html:367-384).
const MATERIAL_COLORS: &[(&str, &str)] = &[
    ("copper", "#B87333"),
    ("aluminum", "#A8A8A8"),
    ("pec", "#FFD700"),
    ("gold", "#FFD700"),
    ("silver", "#C0C0C0"),
    ("steel", "#708090"),
    ("PLA", "#4CAF50"),
    ("ABS", "#FF5722"),
    ("FR4", "#8B6914"),
    ("FR4_epoxy", "#8B6914"),
    ("Rogers RT/duroid 5880 (tm)", "#D4A574"),
    ("Rogers RT/duroid 5880", "#D4A574"),
    ("silicon", "#607D8B"),
    ("glass", "#88CCEE"),
    ("fused_silica", "#88CCEE"),
    ("TiO2", "#9C27B0"),
    ("Si3N4", "#3F51B5"),
    ("SiO2", "#88CCEE"),
    ("GaAs", "#795548"),
    ("vacuum", "#FFFFFF"),
    ("air", "#FFFFFF"),
    ("paper", "#F5DEB3"),
    ("nylon", "#DDD"),
    ("polyamide", "#DDD"),
];
pub fn material_color(name: &str) -> &'static str {
    let lower = name.to_lowercase();
    MATERIAL_COLORS
        .iter()
        .find(|(k, _)| !name.is_empty() && lower.contains(&k.to_lowercase()))
        .map_or("#888888", |(_, c)| *c)
}

/// One part of a canonical cell in millimetres; sheets have zero z size.
#[derive(Clone, Debug, PartialEq)]
pub struct Solid {
    pub id: String,
    pub center: [f64; 3],
    pub size: [f64; 3],
    pub material: String,
    /// `solid`, `sheet` (zero-thickness PEC) or `void` (outlined only).
    pub role: &'static str,
}
pub fn hollow_cube_solids(d: &Design) -> Vec<Solid> {
    let mut solids = vec![Solid {
        id: "ground".into(),
        center: [0.; 3],
        size: [d.pitch_mm, d.pitch_mm, 0.],
        material: "PEC".into(),
        role: "sheet",
    }];
    for (i, (center, size)) in d.slabs().iter().enumerate() {
        solids.push(Solid {
            id: format!("dielectric_wall_{i}"),
            center: *center,
            size: *size,
            material: d.material.clone(),
            role: "solid",
        });
    }
    solids.push(Solid {
        id: "void".into(),
        center: [0., 0., d.edge_mm / 2.],
        size: [d.void_mm, d.void_mm, d.void_mm],
        material: "vacuum".into(),
        role: "void",
    });
    solids
}
fn n3(v: f64) -> String {
    js_string((v * 1000.).round() / 1000.)
}
fn shape(s: &Solid, x: f64, y: f64, w: f64, h: f64, body: &mut String) {
    let title = format!(
        "<title>{}: centre ({}, {}, {}) mm; size {} × {} × {} mm; {}</title>",
        escape(&s.id),
        to_fixed(s.center[0], 4),
        to_fixed(s.center[1], 4),
        to_fixed(s.center[2], 4),
        to_fixed(s.size[0], 4),
        to_fixed(s.size[1], 4),
        to_fixed(s.size[2], 4),
        escape(&s.material)
    );
    let color = material_color(&s.material);
    let style = match s.role {
        "void" => "fill=\"none\" stroke=\"currentColor\" stroke-dasharray=\"4 3\"".to_string(),
        "sheet" => format!("fill=\"{color}\" fill-opacity=\".35\" stroke=\"{color}\""),
        _ => format!("fill=\"{color}\" fill-opacity=\".45\" stroke=\"currentColor\" stroke-width=\".5\""),
    };
    body.push_str(&format!(
        "<rect data-node=\"{}\" data-role=\"{}\" x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" {style}>{title}</rect>",
        escape(&s.id),
        s.role,
        n3(x),
        n3(y),
        n3(w),
        n3(h)
    ));
}
/// Top view (XY) and the y = 0 section (XZ) of one periodic cell, to scale.
pub fn cell_svg(pitch_mm: f64, solids: &[Solid], caption: &str) -> String {
    let top_scale = 180. / pitch_mm;
    let height = solids
        .iter()
        .map(|s| s.center[2] + s.size[2] / 2.)
        .fold(0f64, f64::max);
    let side_scale = top_scale.min(if height > 0. { 170. / height } else { top_scale });
    let mut body = String::new();
    for s in solids {
        let (x, y) = (110. + (s.center[0] - s.size[0] / 2.) * top_scale, 120. - (s.center[1] + s.size[1] / 2.) * top_scale);
        shape(s, x, y, s.size[0] * top_scale, s.size[1] * top_scale, &mut body);
    }
    for s in solids {
        if s.center[1] - s.size[1] / 2. > 0. || s.center[1] + s.size[1] / 2. < 0. {
            continue;
        }
        let x = 330. + (s.center[0] - s.size[0] / 2.) * side_scale;
        let z = 215. - (s.center[2] + s.size[2] / 2.) * side_scale;
        let h = (s.size[2] * side_scale).max(if s.role == "sheet" { 1.5 } else { 0. });
        shape(s, x, z, s.size[0] * side_scale, h, &mut body);
    }
    format!(
        "<svg viewBox=\"0 0 440 260\" role=\"img\" aria-label=\"{}\" style=\"width:100%\" data-scale-top=\"{}\" data-scale-section=\"{}\">\
<text x=\"20\" y=\"16\" fill=\"currentColor\" font-size=\"12\">Top (XY)</text>\
<text x=\"240\" y=\"16\" fill=\"currentColor\" font-size=\"12\">Section y = 0 (XZ)</text>\
<line x1=\"230\" y1=\"215\" x2=\"430\" y2=\"215\" stroke=\"currentColor\" stroke-dasharray=\"2 3\"></line>\
{body}<text x=\"20\" y=\"250\" fill=\"currentColor\" font-size=\"11\">{}</text></svg>",
        escape(caption),
        n3(top_scale),
        n3(side_scale),
        escape(caption)
    )
}

fn input(f: &design::Field, value: &str, invalid: bool) -> String {
    let numeric = if f.numeric {
        format!(" type=\"number\" min=\"{}\" max=\"{}\" step=\"{}\"", f.min, f.max, f.step)
    } else {
        format!(" maxlength=\"{}\"", design::MATERIAL_MAXLENGTH)
    };
    format!(
        "<label>{} <input id=\"{}\" data-unit-property=\"{}\"{numeric} value=\"{}\"{}></label>",
        escape(f.label),
        f.dom_id,
        f.key,
        escape(value),
        if invalid { " aria-invalid=\"true\"" } else { "" }
    )
}
fn disabled(enabled: bool) -> &'static str {
    if enabled { "" } else { " disabled" }
}
fn yaml_details(v: &Value) -> String {
    let text = serde_yaml_ng::to_string(v).unwrap_or_default();
    format!(
        "<details><summary>Native job evidence</summary><pre style=\"white-space:pre-wrap;max-height:240px;overflow:auto\">{}</pre></details>",
        escape(&text)
    )
}
fn svg_text(x: &str, y: &str, value: &str) -> String {
    format!("<text x=\"{x}\" y=\"{y}\" fill=\"currentColor\" font-size=\"12\">{}</text>", escape(value))
}
fn svg_line(x1: &str, y1: &str, x2: &str, y2: &str) -> String {
    format!("<line x1=\"{x1}\" y1=\"{y1}\" x2=\"{x2}\" y2=\"{y2}\" stroke=\"currentColor\"></line>")
}
/// `plot(host, evidence)` of native-design-workflow.js:17-31 for admitted evidence only.
pub fn s11_plot(evidence: &Value) -> String {
    let samples: Vec<(f64, f64)> = evidence["samples"]
        .as_array()
        .map(|s| {
            s.iter()
                .filter_map(|p| Some((p["frequencyHz"].as_f64()?, p["s11Db"].as_f64()?)))
                .collect()
        })
        .unwrap_or_default();
    let (Some(first), Some(last)) = (samples.first(), samples.last()) else {
        return String::new();
    };
    let (x0, x1) = (first.0, last.0);
    let min = samples.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max = samples.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    let y0 = (min / 5.).floor() * 5. - 5.;
    let y1 = 0f64.max((max / 5.).ceil() * 5.);
    let sx = |f: f64| 48. + 377. * (f - x0) / (x1 - x0);
    let sy = |db: f64| 210. - 190. * (db - y0) / (y1 - y0);
    let points = samples
        .iter()
        .map(|p| format!("{},{}", js_string(sx(p.0)), js_string(sy(p.1))))
        .collect::<Vec<_>>()
        .join(" ");
    let mut svg = String::from(
        "<svg viewBox=\"0 0 440 260\" style=\"width:100%\" role=\"img\" aria-label=\"Native HFSS sampled S11 in dB versus GHz\">",
    );
    svg += &svg_line("48", "20", "48", "210");
    svg += &svg_line("48", "210", "425", "210");
    svg += &svg_text("4", "25", &format!("{} dB", js_string(y1 + 0.)));
    svg += &svg_text("4", "210", &format!("{} dB", js_string(y0)));
    svg += &svg_text("45", "235", &format!("{} GHz", to_fixed(x0 / 1e9, 3)));
    svg += &svg_text("330", "235", &format!("{} GHz", to_fixed(x1 / 1e9, 3)));
    svg += &format!("<polyline points=\"{points}\" fill=\"none\" stroke=\"#39a9ff\" stroke-width=\"2\"></polyline>");
    for p in &samples {
        svg += &format!(
            "<circle cx=\"{}\" cy=\"{}\" r=\"2.5\" fill=\"#39a9ff\"></circle>",
            js_string(sx(p.0)),
            js_string(sy(p.1))
        );
    }
    svg += "</svg>";
    format!(
        "{svg}<p style=\"overflow-wrap:anywhere\">{} native frequency samples; connecting lines are visual guides, not additional solved frequencies. Adaptive convergence verified: {}. Scientific specification validation: false. CSV SHA-256 {}</p>",
        samples.len(),
        template(&evidence["convergenceVerified"]),
        escape(&template(&evidence["provenance"]["artifact"]["sha256"]))
    )
}

/// `styleFor(series)` of unit-cell-campaign.js:16-21: (stroke, dash, label, native, tier).
pub fn style_for(series: &Value) -> (&'static str, &'static str, &'static str, bool, String) {
    let tier = series["tier"].as_str().unwrap_or("");
    let style = |t: &str| match t {
        "native_not_admitted" => Some(("#3a86ff", "", "native (not admitted)")),
        "native_admitted_label" => Some(("#4caf50", "", "native admitted label")),
        "hfss_screen" => Some(("#3a86ff", "6 3", "hfss screen")),
        "advisory_interpolation" => Some(("#888", "4 4", "advisory interpolation")),
        "rule_verdict" => Some(("#888", "2 4", "rule verdict")),
        "estimate" => Some(("#888", "4 4", "estimate")),
        _ => None,
    };
    if remote::NATIVE_TIERS.contains(&tier) && series["native"] == true && series["style"] == "native"
        && let Some((stroke, dash, label)) = style(tier)
    {
        return (stroke, dash, label, true, tier.into());
    }
    let (_, dash, label) = style(tier).unwrap_or(("#888", "4 4", "estimate"));
    let tier = if tier.is_empty() { "estimate" } else { tier };
    ("#888", if dash.is_empty() { "4 4" } else { dash }, label, false, tier.into())
}
fn campaign_plot(view: &Value) -> String {
    let f = view["frequencies_ghz"].as_array().cloned().unwrap_or_default();
    let (Some(x0), Some(x1)) = (f.first().and_then(Value::as_f64), f.last().and_then(Value::as_f64)) else {
        return String::new();
    };
    let sx = |v: f64| 48. + 377. * (v - x0) / (x1 - x0);
    let sy = |p: f64| 210. - 190. * ((p + 180.) / 360.);
    let mut svg = String::from(
        "<svg viewBox=\"0 0 440 260\" role=\"img\" aria-label=\"Complex reflection phase per native Floquet mode versus GHz\" style=\"width:100%\">",
    );
    svg += &svg_line("48", "20", "48", "210");
    svg += &svg_line("48", "210", "425", "210");
    svg += &svg_text("4", "25", "+180°");
    svg += &svg_text("4", "210", "-180°");
    svg += &svg_text("45", "235", &format!("{} GHz", to_fixed(x0, 3)));
    svg += &svg_text("330", "235", &format!("{} GHz", to_fixed(x1, 3)));
    for series in view["series"].as_array().map(Vec::as_slice).unwrap_or_default() {
        if series["mode"] == "cross" {
            continue;
        }
        let (stroke, dash, _, native, tier) = style_for(series);
        let mode = escape(&template(&series["mode"]));
        let tier = escape(&tier);
        let points: Vec<(f64, f64)> = series["points"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .filter_map(|p| Some((p["frequency_ghz"].as_f64()?, p["phase_deg"].as_f64()?)))
            .collect();
        let line = points
            .iter()
            .map(|(f, p)| format!("{},{}", js_string(sx(*f)), js_string(sy(*p))))
            .collect::<Vec<_>>()
            .join(" ");
        let dash_attr = if dash.is_empty() {
            String::new()
        } else {
            format!(" stroke-dasharray=\"{dash}\"")
        };
        svg += &format!(
            "<polyline points=\"{line}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"2\"{dash_attr} data-tier=\"{tier}\" data-native=\"{native}\" data-mode=\"{mode}\"></polyline>"
        );
        for (f, p) in &points {
            svg += &format!(
                "<circle cx=\"{}\" cy=\"{}\" r=\"2.5\" fill=\"{}\" stroke=\"{stroke}\" data-tier=\"{tier}\" data-native=\"{native}\" data-mode=\"{mode}\"></circle>",
                js_string(sx(*f)),
                js_string(sy(*p)),
                if native { stroke } else { "none" }
            );
        }
    }
    svg + "</svg>"
}
fn campaign_table(view: &Value) -> String {
    let modes: Vec<String> = view["mode_order"]
        .as_array()
        .map(|m| m.iter().map(template).collect())
        .unwrap_or_default();
    let series = view["series"].as_array().map(Vec::as_slice).unwrap_or_default();
    let by_mode = |m: &str| series.iter().rev().find(|s| s["mode"] == m);
    let mut html = String::from("<table class=\"uc-table\"><tr>");
    let headers = ["GHz".to_string(), "row".to_string()]
        .into_iter()
        .chain(modes.iter().map(|m| format!("{m} |R|")))
        .chain(modes.iter().map(|m| format!("{m} phase°")))
        .chain(["tier".to_string()]);
    for h in headers {
        html += &format!("<th>{}</th>", escape(&h));
    }
    html += "</tr>";
    let tier = escape(&template(&view["display_tier"]));
    let label = modes
        .first()
        .and_then(|m| by_mode(m))
        .map_or("estimate", |s| style_for(s).2);
    for (i, f) in view["frequencies_ghz"].as_array().map(Vec::as_slice).unwrap_or_default().iter().enumerate() {
        let mut cells = vec![to_fixed(f.as_f64().unwrap_or(f64::NAN), 3), template(&view["row_tags"][i])];
        let point = |m: &str, key: &str, digits: usize| {
            by_mode(m)
                .and_then(|s| s["points"][i][key].as_f64())
                .map_or_else(String::new, |x| to_fixed(x, digits))
        };
        cells.extend(modes.iter().map(|m| point(m, "magnitude", 6)));
        cells.extend(modes.iter().map(|m| point(m, "phase_deg", 3)));
        cells.push(label.into());
        html += "<tr>";
        for c in cells {
            html += &format!("<td data-tier=\"{tier}\">{}</td>", escape(&c));
        }
        html += "</tr>";
    }
    html + "</table>"
}
/// `render(host, view)` of unit-cell-campaign.js:89-109.
pub fn campaign_view(v: &remote::RetainedView) -> String {
    let view = &v.view;
    let modes = view["mode_order"]
        .as_array()
        .map(|m| m.iter().map(template).collect::<Vec<_>>().join(", "))
        .unwrap_or_default();
    let summary = format!(
        "Run {} ({} v{}) · display tier {} (derived from rungs) · convergence scope {} · reference plane {}, port offset {} mm · Floquet reference impedance {} Ω · native mode order {} · mode-to-axis map {}",
        template(&view["run_id"]),
        template(&view["kind"]),
        template(&view["kind_version"]),
        template(&view["display_tier"]),
        template(&view["convergence_scope"]),
        template(&view["reference_plane"]["reference"]),
        to_fixed(view["reference_plane"]["port_offset_mm"].as_f64().unwrap_or(f64::NAN), 4),
        template(&view["reference_impedance_ohm"]),
        modes,
        v.axis_map.as_deref().unwrap_or("not established")
    );
    let mut html = format!("<p class=\"uc-summary\">{}</p><div class=\"uc-chips\" data-role=\"ladder\">", escape(&summary));
    for chip in view["chips"].as_array().map(Vec::as_slice).unwrap_or_default() {
        let established = chip["established"] == true;
        let variant = chip["variant"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(|s| format!(" [{s}]"))
            .unwrap_or_default();
        html += &format!(
            "<span class=\"uc-chip {}\" data-rung=\"{}\" data-established=\"{established}\" title=\"{}\">{}</span>",
            if established { "uc-chip-yes" } else { "uc-chip-no" },
            escape(&template(&chip["rung"])),
            escape(chip["basis"].as_str().unwrap_or("")),
            escape(&format!(
                "({}) {}{variant}: {}",
                template(&chip["letter"]),
                template(&chip["rung"]),
                if established { "yes" } else { "no" }
            ))
        );
    }
    html += "</div>";
    html += &campaign_plot(view);
    html += &campaign_table(view);
    let reasons = view["diagnosis"]["reasons"]
        .as_array()
        .map(|r| r.iter().map(template).collect::<Vec<_>>().join(" "))
        .unwrap_or_default();
    html += &format!(
        "<p class=\"uc-diagnosis\" data-role=\"diagnosis\">{}</p><ul class=\"uc-statuses\" data-role=\"statuses\">",
        escape(&format!("Diagnosis: {}. {reasons}", template(&view["diagnosis"]["summary"])))
    );
    for key in &v.status_order {
        html += &format!("<li>{}</li>", escape(&format!("{key}: {}", template(&view["statuses"][key.as_str()]))));
    }
    html += &format!(
        "</ul><p class=\"uc-footer\">{}</p>",
        escape(&format!(
            "Scientific validation: {}. Series are native samples; no interpolated series is drawn with native styling. R2 floor: {}.",
            template(&view["scientific_validation"]),
            template(&view["r2_floor_status"])
        ))
    );
    html
}

fn run_panel(s: &Session, busy: bool) -> String {
    let Some(run) = &s.run else {
        return String::new();
    };
    let state = match run.state {
        remote::RunState::Submitting => "submitting",
        remote::RunState::Unknown => "unknown outcome",
        remote::RunState::Absent => "absent on its runtime",
        remote::RunState::Accepted => "accepted",
        remote::RunState::Terminal => "terminal",
        remote::RunState::Refused => "refused",
    };
    let button = |action: &str, label: &str, enabled: bool| {
        format!(
            "<button type=\"button\" data-action=\"{action}\"{}>{label}</button>",
            disabled(enabled && !busy)
        )
    };
    let current = run.generation == s.generation;
    format!(
        "<section class=\"mh-unit-cell-run\" data-run-state=\"{}\" data-client-request=\"{}\"><p>Native request <code>{}</code> · runtime <code>{}</code> · {state} · job <code>{}</code>{}{}</p><div class=\"ws-actions\">{}{}{}{}{}</div></section>",
        escape(state),
        escape(&run.client_request_id),
        escape(&run.client_request_id),
        escape(&run.owner),
        escape(run.job_id.as_deref().unwrap_or("not bound")),
        if current { "" } else { " · built from earlier inputs" },
        run.note.as_deref().map(|n| format!(" · {}", escape(n))).unwrap_or_default(),
        button("unit-cell-refresh", "Refresh native job", run.job_id.is_some()),
        button("unit-cell-recover", "Recover request by id", matches!(run.state, remote::RunState::Unknown | remote::RunState::Absent)),
        button("unit-cell-retry", "Retry original request (same id)", run.state == remote::RunState::Absent),
        button("unit-cell-cancel", "Cancel native job", run.state == remote::RunState::Accepted),
        button("unit-cell-trace", "Read native S11 evidence", s.trace_job().is_some())
    )
}
fn unit_cell_pane(s: &Session, busy: bool) -> String {
    let mut html = String::from(
        "<h3>Metasurface unit cell</h3><p class=\"ws-lede\">Ground-backed hollow dielectric cube. Infinite periodic XY array, normal-incidence Floquet S11. λ₀ is the free-space wavelength.</p><div class=\"ws-fields\">",
    );
    for f in &design::FIELDS {
        html += &input(f, s.inputs.get(f.key).unwrap_or(""), s.invalid.contains(f.key));
    }
    html += "</div><details class=\"ws-notes\" data-ws-collapse open><summary>Sweep cost and material assumptions</summary><p>Odd point count includes the center. Each point is a native solve; no interpolated samples. The measured 77 GHz reference case took about 35 seconds per frequency, plus setup and adaptive meshing; other geometries may differ.</p><p>Material values are editable assumptions, not vendor or measured PLA data. Ideal zero-thickness PEC backing; vacuum void/background.</p></details>";
    let build = s.build_block().is_none() && !busy;
    html += &format!(
        "<div class=\"ws-actions\"><button type=\"button\" class=\"ws-primary\" id=\"buildUnitCell\" data-action=\"unit-cell-build\"{}>Build unit cell</button><button type=\"button\" id=\"runUnitCell\" data-action=\"unit-cell-run\"{}>Run native HFSS S11</button><button type=\"button\" data-action=\"unit-cell-example\" data-example=\"{}\"{}>Example: {}</button></div>",
        disabled(build),
        disabled(s.run_block().is_none() && !busy),
        escape(design::EXAMPLE_TEXT),
        disabled(build),
        escape(design::EXAMPLE_TEXT)
    );
    html += &format!(
        "<p id=\"unitCellStatus\" role=\"{}\">{}</p>",
        if s.status.alert { "alert" } else { "status" },
        escape(&s.status.text)
    );
    html + "<div class=\"mh-unit-cell-dynamic\">" + &dynamic(s, busy) + "</div>"
}
/// The run block, ownership panel, geometry preview and result, re-rendered in place.
pub fn dynamic(s: &Session, busy: bool) -> String {
    let mut html = String::new();
    if let Some(block) = s.run_block() {
        html += &format!(
            "<p class=\"mh-unit-cell-run-block\" data-run-block=\"true\">Run unavailable: {}</p>",
            escape(&block)
        );
    }
    html += &run_panel(s, busy);
    let (source, built) = match &s.prepared {
        Some(p) => ("prepared", p.design()),
        None => ("builder-arithmetic", Design::from_inputs(&s.inputs)),
    };
    html += &match built {
        Ok(d) => format!(
            "<figure class=\"mh-unit-cell-preview\" data-geometry-source=\"{source}\">{}<figcaption>Floquet port at the top, 2 modes, TE reference; port offset and de-embed λ₀/4 = {} mm; Discrete sweep {}–{} GHz, {} native points. Geometry only: no RF value is computed here.</figcaption></figure>",
            cell_svg(
                d.pitch_mm,
                &hollow_cube_solids(&d),
                &format!(
                    "Period {} mm · outer {} mm · void {} mm · wall {} mm · λ₀ {} mm",
                    to_fixed(d.pitch_mm, 4),
                    to_fixed(d.edge_mm, 4),
                    to_fixed(d.void_mm, 4),
                    to_fixed(d.wall_mm, 4),
                    to_fixed(d.wavelength_mm, 4)
                )
            ),
            to_fixed(d.port_offset_mm(), 4),
            js_string(0.9 * d.frequency_ghz),
            js_string(1.1 * d.frequency_ghz),
            d.points
        ),
        Err(e) => format!(
            "<p class=\"mh-unit-cell-preview\" data-geometry-source=\"none\">Geometry preview unavailable: {}</p>",
            escape(&e)
        ),
    };
    html += "<div id=\"unitCellResult\">";
    match (&s.run, &s.prepared) {
        (Some(run), _) if run.generation == s.generation => {
            if let Some(doc) = run.evidence_document() {
                html += &yaml_details(doc);
            }
            if let Some(evidence) = &run.evidence {
                html += &s11_plot(evidence);
            }
        }
        (_, Some(p)) => {
            let r = &p.reply;
            html += &yaml_details(&serde_json::json!({"request": r["request"], "dimensions": r["dimensions"],
                "assumptions": r["assumptions"], "compatibility": r["compatibility"]}));
        }
        _ => {}
    }
    html + "</div>"
}
fn campaign_pane(s: &Session, busy: bool) -> String {
    let c = &s.campaign;
    let options = c
        .runs
        .iter()
        .map(|r| {
            let id = template(&r["run_id"]);
            format!(
                "<option value=\"{}\"{}>{}</option>",
                escape(&id),
                if id == c.selected { " selected" } else { "" },
                escape(&remote::Campaign::option_text(r))
            )
        })
        .collect::<String>();
    format!(
        "<h3>Unit-cell campaign</h3><p class=\"ws-lede\">Complex reflection phase of both native Floquet modes for a retained canonical run. Read-only: nothing here launches a solver.</p><details class=\"ws-notes\" data-ws-collapse open><summary>How to read the chips and series</summary><p>Chips show the admission ladder (a)–(g); the display tier is derived from the rungs. Series drawn with native styling are native samples only; advisory or estimate series are dashed grey.</p></details><div class=\"ws-fields ws-fields-wide\"><label>Retained run <select id=\"ucCampaignRun\" data-unit-property=\"campaign_run\">{options}</select></label><label>R2 floor <span class=\"ws-hint\">(dB, optional; the proposal's 30 dB is a proposal, not an approved policy)</span> <input id=\"ucCampaignFloor\" data-unit-property=\"campaign_floor\" type=\"number\" min=\"1\" max=\"200\" step=\"1\" placeholder=\"not declared\" value=\"{}\"></label></div><div class=\"ws-actions\"><button type=\"button\" class=\"ws-primary\" id=\"ucCampaignLoad\" data-action=\"unit-cell-campaign-load\"{}>Show complex TE/TM phase</button><button type=\"button\" data-action=\"unit-cell-campaign-list\"{}>Re-read retained run list</button></div><p id=\"ucCampaignStatus\" role=\"status\">{}</p><div id=\"ucCampaignResult\">{}</div><p class=\"ws-caveat\">Statuses stay separate: UC-002 plan approval is not recorded; M0 is software; M1 is structural; M2/M3 native work is blocked on owner decisions and a seat allocation. Scientific validation: not established.</p>",
        escape(&c.floor),
        disabled(!c.runs.is_empty() && !busy),
        disabled(!busy),
        escape(&c.status),
        c.view.as_ref().map(campaign_view).unwrap_or_default()
    )
}
/// The whole editor; `busy` disables every control while storage or a request is pending.
pub fn render(s: &Session, busy: bool) -> String {
    let tab = |id: &str, label: &str, pane: &str| {
        let selected = s.tab == id;
        format!(
            "<button type=\"button\" class=\"ws-tab\" role=\"tab\" aria-selected=\"{selected}\" aria-controls=\"{pane}\" data-action=\"unit-cell-tab\" data-value=\"{id}\"{}>{label}</button>",
            if selected { "" } else { " tabindex=\"-1\"" }
        )
    };
    let editors = std::iter::once((design::KIND.to_string(), "Hollow cube (UC-001 · original build route)".to_string()))
        .chain(kinds::KINDS.iter().map(|k| (k.id.to_string(), format!("{} (structural draft · no route)", k.label))))
        .map(|(id, label)| {
            format!(
                "<option value=\"{}\"{}>{}</option>",
                escape(&id),
                if id == s.editor { " selected" } else { "" },
                escape(&label)
            )
        })
        .collect::<String>();
    let pane = if s.editor == design::KIND {
        unit_cell_pane(s, busy)
    } else {
        kinds::render(&s.drafts, &s.editor)
    };
    let unsupported = UNSUPPORTED
        .iter()
        .map(|(feature, source)| format!("<li>{} <code>{}</code></li>", escape(feature), escape(source)))
        .collect::<String>();
    format!(
        "<section class=\"mh-unit-cell\" data-product=\"{PRODUCT}\" data-schema=\"{SCHEMA}\" data-generation=\"{}\"><header class=\"mh-unit-cell-head\"><h1>{PRODUCT}</h1><p>Create and edit the geometry of a single cell. Set its dimensions and materials, and prepare supported electromagnetic verification.</p></header><div class=\"ws-tabs\" role=\"tablist\" aria-label=\"Workspace sections\">{}{}</div><section class=\"draft-controls\" id=\"unitCellPanel\" role=\"tabpanel\" data-ws-pane{}><label class=\"mh-unit-cell-kind\">Canonical kind <select data-unit-property=\"editor\">{editors}</select></label>{pane}</section><section class=\"draft-controls\" id=\"unitCellCampaignPanel\" role=\"tabpanel\" data-tier-styling=\"native-only-for-native-series\" data-ws-pane{}>{}</section><details class=\"mh-unit-cell-unsupported\"><summary>Original features not in this editor</summary><ul>{unsupported}</ul></details></section>",
        s.generation,
        tab("unit_cell", "Unit cell", "unitCellPanel"),
        tab("campaign", "Retained runs", "unitCellCampaignPanel"),
        if s.tab == "unit_cell" { "" } else { " hidden" },
        if s.tab == "campaign" { "" } else { " hidden" },
        campaign_pane(s, busy)
    )
}
