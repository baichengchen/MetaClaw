use super::{LAYERS, PARAMETERS, Session};
use crate::view::{escape, pretty};
use serde_json::Value;
use std::fmt::Write;
fn button(action: &str, label: &str) -> String {
    format!(
        "<button data-action=\"rfic-{action}\">{}</button>",
        escape(label)
    )
}
fn color(object: &Value) -> &'static str {
    match object["kind"].as_str().unwrap_or("") {
        "substrate" => "#8ca875",
        "package" => "#465c6d",
        "port" => "#b042ba",
        "via" => "#b17f27",
        _ => "#c9893c",
    }
}
fn hidden(session: &Session, object: &Value) -> bool {
    session
        .workspace
        .view_state
        .hidden_ids
        .iter()
        .any(|id| object["id"] == *id || object["layer"] == *id)
}
fn attrs(id: &str, selected: bool) -> String {
    format!(
        "data-action=\"rfic-select\" data-object=\"{}\" role=\"button\" tabindex=\"0\" aria-label=\"Select physical {}\" aria-pressed=\"{selected}\"",
        escape(id),
        escape(id)
    )
}
pub fn geometry(session: &Session, top: bool) -> String {
    let project = |p: [f64; 3]| {
        if top {
            return (380. + (p[0] - 45.) * 6., 190. - (p[1] - 30.) * 5.);
        }
        let (s, c) = session.yaw_deg.to_radians().sin_cos();
        let (sp, cp) = session.pitch_deg.to_radians().sin_cos();
        let x = p[0] - 45.;
        let y = p[1] - 30.;
        (
            380. + (x * c - y * s) * 5.4 * session.zoom,
            185. + ((x * s + y * c) * sp - p[2] * cp) * 5.4 * session.zoom,
        )
    };
    let points = |polygon: &Value, z: f64| -> Vec<(f64, f64)> {
        polygon
            .as_array()
            .into_iter()
            .flatten()
            .map(|p| project([p[0].as_f64().unwrap(), p[1].as_f64().unwrap(), z]))
            .collect()
    };
    let path = |pairs: Vec<(f64, f64)>| -> String {
        format!(
            "M{}Z",
            pairs
                .iter()
                .map(|(x, y)| format!("{x:.5},{y:.5}"))
                .collect::<Vec<_>>()
                .join("L")
        )
    };
    let design = &session.workspace.resolved_design;
    let selected = session.workspace.view_state.selected_id.as_deref();
    let selected_net = design["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["id"].as_str() == selected)
        .map(|o| &o["net_id"]);
    let mut objects: Vec<_> = design["objects"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| {
            !hidden(session, o)
                && (!top
                    || ["ground", "trace", "pad", "antenna", "via", "port"]
                        .contains(&o["kind"].as_str().unwrap_or("")))
        })
        .collect();
    objects.sort_by(|a, b| {
        a["z_min"]
            .as_f64()
            .unwrap()
            .total_cmp(&b["z_min"].as_f64().unwrap())
    });
    let mut svg = format!(
        "<svg viewBox=\"0 0 760 370\" role=\"img\" aria-label=\"{} of canonical board revision {}\"><rect width=\"760\" height=\"370\" fill=\"#edf3f6\"/>",
        if top {
            "Copper plane"
        } else {
            "Physical layer stack"
        },
        session.workspace.revision
    );
    for object in objects {
        let id = object["id"].as_str().unwrap();
        let selected = Some(id) == selected;
        let highlighted = selected_net.is_some_and(|n| !n.is_null() && *n == object["net_id"]);
        let stroke = if selected {
            "#006fc2"
        } else if highlighted {
            "#3b819e"
        } else {
            "#596568"
        };
        let width = if selected {
            3.
        } else if highlighted {
            1.5
        } else {
            0.6
        };
        let _ = write!(
            svg,
            "<g {}><title>{} · {} · {} mm thick · {}</title>",
            attrs(id, selected),
            escape(object["label"].as_str().unwrap()),
            escape(object["material"].as_str().unwrap()),
            object["thickness"],
            escape(object["coverage_role"].as_str().unwrap())
        );
        let z = object["z_min"].as_f64().unwrap();
        let h = object["thickness"].as_f64().unwrap();
        if object["kind"] == "port" {
            let p = &object["position"];
            let (x, y) = project([
                p[0].as_f64().unwrap(),
                p[1].as_f64().unwrap(),
                p[2].as_f64().unwrap(),
            ]);
            let (rx, ry) = project([33., 30., 0.]);
            let _ = write!(
                svg,
                "<line x1=\"{x:.5}\" y1=\"{y:.5}\" x2=\"{rx:.5}\" y2=\"{ry:.5}\" stroke=\"#b042ba\" stroke-width=\"3\"/><circle cx=\"{x:.5}\" cy=\"{y:.5}\" r=\"5\" fill=\"#b042ba\" stroke=\"{stroke}\" stroke-width=\"{width}\"/>"
            );
        } else {
            let polygon = if object["polygon"].is_array() {
                object["polygon"].clone()
            } else {
                let p = &object["position"];
                let d = &object["dimensions"];
                let x = p[0].as_f64().unwrap();
                let y = p[1].as_f64().unwrap();
                let a = d[0].as_f64().unwrap() / 2.;
                let b = d[1].as_f64().unwrap() / 2.;
                serde_json::json!([
                    [x - a, y - b],
                    [x + a, y - b],
                    [x + a, y + b],
                    [x - a, y + b]
                ])
            };
            let mut rings = vec![&polygon];
            if let Some(holes) = object["holes"].as_array() {
                rings.extend(holes);
            }
            if !top {
                for ring in &rings {
                    let base = points(ring, z);
                    let upper = points(ring, z + h);
                    for i in 0..base.len() {
                        let j = (i + 1) % base.len();
                        let side = path(vec![base[i], base[j], upper[j], upper[i]]);
                        let _ = write!(
                            svg,
                            "<path d=\"{side}\" fill=\"{}\" fill-opacity=\".72\" stroke=\"{stroke}\" stroke-width=\".35\"/>",
                            color(object)
                        );
                    }
                }
            }
            let top_path = rings
                .iter()
                .map(|ring| path(points(ring, z + h)))
                .collect::<Vec<_>>()
                .join(" ");
            let _ = write!(
                svg,
                "<path d=\"{top_path}\" fill-rule=\"evenodd\" fill=\"{}\" fill-opacity=\"{}\" stroke=\"{stroke}\" stroke-width=\"{width}\"/>",
                color(object),
                if object["kind"] == "ground" {
                    0.22
                } else {
                    0.8
                }
            );
        }
        svg.push_str("</g>");
    }
    svg.push_str("<text x=\"18\" y=\"350\" fill=\"#244559\">Canonical millimetres · selectable object IDs · geometry only</text></svg>");
    svg
}
pub fn schematic(session: &Session) -> String {
    let design = &session.workspace.resolved_design;
    let selected = design["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["id"].as_str() == session.workspace.view_state.selected_id.as_deref());
    let mut svg = String::from(
        "<svg viewBox=\"0 0 760 190\" role=\"img\" aria-label=\"Linked board electrical objects and fixed nets\"><rect width=\"760\" height=\"190\" fill=\"#f0f5f7\"/>",
    );
    for (id, x, label, model) in [
        ("TX1", 45, "TX1", "Behavioral source"),
        ("AMP1", 295, "AMP1", "Linear amplifier"),
        ("ANT1", 560, "ANT1", "Unsolved patch"),
    ] {
        let active = selected.is_some_and(|o| o["id"] == id || o["owner_part_id"] == id);
        let _ = write!(
            svg,
            "<g {}><rect x=\"{x}\" y=\"60\" width=\"155\" height=\"64\" rx=\"4\" fill=\"{}\" stroke=\"#2f5f80\"/><text x=\"{}\" y=\"84\">{label}</text><text x=\"{}\" y=\"106\">{model}</text></g>",
            attrs(id, active),
            if active { "#bee1fa" } else { "#e1edf4" },
            x + 12,
            x + 12
        );
    }
    for (id, x1, x2, label) in [
        ("tx_to_amp", 200, 295, "tx_to_amp"),
        ("antenna_feed", 450, 560, "antenna_feed"),
        ("ground_plane", 120, 640, "ground"),
    ] {
        let y = if id == "ground_plane" { 155 } else { 91 };
        let active = selected.is_some_and(|o| o["id"] == id || o["net_id"] == label);
        let _ = write!(
            svg,
            "<g {}><path d=\"M{x1} {y}H{x2}\" stroke=\"{}\" stroke-width=\"{}\"/><text x=\"{}\" y=\"{}\" font-size=\"11\">{label}</text></g>",
            attrs(id, active),
            if active { "#0075c7" } else { "#718695" },
            if active { 5 } else { 3 },
            x1 + 3,
            y - 10
        );
    }
    svg.push_str("<path d=\"M122 124V155M372 124V155M638 124V155\" fill=\"none\" stroke=\"#718695\" stroke-width=\"2\"/></svg>");
    svg
}
pub fn render(
    session: &Session,
    document: &str,
    message: &str,
    error: bool,
    blocked: bool,
) -> String {
    let w = &session.workspace;
    let design = &w.resolved_design;
    let mut tree = String::new();
    for id in LAYERS {
        let _ = write!(
            tree,
            "<button data-action=\"rfic-toggle\" data-object=\"{id}\" aria-pressed=\"{}\">{} {id}</button>",
            !w.view_state.hidden_ids.iter().any(|s| s == id),
            if w.view_state.hidden_ids.iter().any(|s| s == id) {
                "Show"
            } else {
                "Hide"
            }
        );
    }
    tree.push_str("<h2>Physical objects</h2>");
    for object in design["objects"].as_array().unwrap() {
        let id = object["id"].as_str().unwrap();
        let _ = write!(
            tree,
            "<button class=\"tree-object {}\" data-action=\"rfic-select\" data-object=\"{}\">{}</button>",
            if w.view_state.selected_id.as_deref() == Some(id) {
                "selected"
            } else {
                ""
            },
            escape(id),
            escape(object["label"].as_str().unwrap())
        );
    }
    let mut properties = String::new();
    for (key, label, lo, hi) in PARAMETERS {
        let text = session
            .pending
            .get(key)
            .cloned()
            .unwrap_or_else(|| w.parameters[key].to_string());
        let _ = write!(
            properties,
            "<label for=\"rfic-{key}\">{label}</label><input id=\"rfic-{key}\" data-rfic-property=\"{key}\" value=\"{}\"><small>{lo}–{hi} mm</small>",
            escape(&text)
        );
    }
    let selected = design["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["id"].as_str() == w.view_state.selected_id.as_deref());
    let mut details = String::new();
    if let Some(object) = selected {
        let id = object["id"].as_str().unwrap();
        let _ = write!(
            details,
            "<h2>Selected object {}</h2><p>{} · {} · material {}</p><p>Layer {} · z {} mm · thickness {} mm</p><p>Net {} · terminal {}</p><p>{}</p><button data-action=\"rfic-toggle\" data-object=\"{}\">{} selected object</button><details><summary>Exact object and terminal data</summary><pre>{}</pre></details>",
            escape(id),
            escape(object["label"].as_str().unwrap()),
            escape(object["kind"].as_str().unwrap()),
            escape(object["material"].as_str().unwrap()),
            escape(object["layer"].as_str().unwrap()),
            object["z_min"],
            object["thickness"],
            escape(object["net_id"].as_str().unwrap_or("none")),
            escape(object["terminal_id"].as_str().unwrap_or("none")),
            escape(object["coverage_role"].as_str().unwrap()),
            escape(id),
            if hidden(session, object) {
                "Show"
            } else {
                "Hide"
            },
            escape(&pretty(object))
        );
    }
    let camera = format!(
        "<nav class=\"viewport-controls\" aria-label=\"View camera\">{}{}{}{}{}{}</nav>",
        button("left", "Rotate left"),
        button("right", "Rotate right"),
        button("raise", "Raise view"),
        button("lower", "Lower view"),
        button("zoom", "Toggle zoom"),
        button("fit", "Fit board"),
    );
    format!(
        "<header class=\"titlebar\"><div class=\"brand\">MetaClaw <span>RFIC · Legacy board</span><small>Physical authoring · revision {}</small></div></header><div class=\"ribbon\"><div><label>Physical workspace</label>{}{}{}</div></div><div class=\"notice {}\" role=\"status\">{}</div><main class=\"workbench\"><aside class=\"project\"><div class=\"project-title\">Board/package assembly<small>90 × 60 mm · {} pending parameters</small></div>{tree}</aside><section class=\"center\">{camera}<h2>01 · Copper plane</h2><div class=\"rfic-copper\">{}</div><h2>02 · Linked electrical view</h2><div class=\"rfic-electrical\">{}</div><h2>03 · Physical layer stack</h2><div class=\"rfic-stack\">{}</div><p>Yaw {}° · elevation {}° · zoom {}×. Actual layer height and thickness; view controls preserve the physical revision.</p><details class=\"document\"><summary>Canonical physical workspace</summary><textarea id=\"rfic-document\" data-rfic-document=\"true\" aria-label=\"RFIC physical workspace document\">{}</textarea><div>{}</div></details><details><summary>Remaining RFIC workspaces</summary><p>4 × 4 transmitter physical array, amplifier physical layout, amplifier circuit/results, inverse physical optimization, 60 GHz circuit study and Circuit T1 ADO are separate owners pending migration. This generic board does not represent the IHP amplifier or transmitter die.</p></details></section><aside class=\"properties\"><h2>Board geometry parameters</h2><fieldset class=\"property-fields\" {}>{properties}</fieldset>{}{}{}{details}<h2>Evidence boundary</h2><p>The pads, finite copper traces, via bores, patch and substrate regenerate together. Package bodies are visual-only. No completed EM inclusion or circuit result is attached to this physical design.</p><p>The analytical dipole and board simulation workflows are not yet connected here. Editing, view changes, import and export do not request a solve.</p></aside></main>",
        w.revision,
        button("save", "Save workspace"),
        button("export", "Export physical workspace"),
        button("reset", "Reset geometry seed"),
        if error { "error" } else { "" },
        escape(message),
        session.pending.len(),
        geometry(session, true),
        schematic(session),
        geometry(session, false),
        session.yaw_deg,
        session.pitch_deg,
        session.zoom,
        escape(document),
        button("open", "Validate and open document"),
        if blocked { "disabled" } else { "" },
        button("validate", "Validate drafts"),
        button("apply", "Apply drafts"),
        button("discard", "Discard drafts")
    )
}
