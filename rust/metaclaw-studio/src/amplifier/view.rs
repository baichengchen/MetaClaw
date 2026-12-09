use super::{Session, reference, rows, text};
use crate::view::{escape, pretty};
use serde_json::Value;
use std::{collections::BTreeMap, fmt::Write};
fn button(action: &str, label: &str) -> String {
    format!(
        "<button data-action=\"amplifier-{action}\">{}</button>",
        escape(label)
    )
}
fn attrs(id: &str, selected: bool) -> String {
    format!(
        "data-action=\"amplifier-select\" data-object=\"{}\" role=\"button\" tabindex=\"0\" aria-pressed=\"{selected}\" aria-label=\"Inspect amplifier {}\"",
        escape(id),
        escape(id)
    )
}
fn ring_path(ring: &Value, z: f64, project: &impl Fn(f64, f64, f64) -> (f64, f64)) -> String {
    format!(
        "M{}Z",
        ring.as_array()
            .unwrap()
            .iter()
            .map(|p| {
                let (x, y) = project(p[0].as_f64().unwrap(), p[1].as_f64().unwrap(), z);
                format!("{x:.5},{y:.5}")
            })
            .collect::<Vec<_>>()
            .join("L")
    )
}
pub fn geometry(s: &Session, stack: bool) -> String {
    let layout = s.layout();
    let v = s.view();
    let (sy, cy) = s.yaw_deg.to_radians().sin_cos();
    let (sp, cp) = s.pitch_deg.to_radians().sin_cos();
    let raw_project = |x: f64, y: f64, z: f64| {
        if stack {
            (x * cy - y * sy, (x * sy + y * cy) * sp - z * cp)
        } else {
            (x, -y)
        }
    };
    let layers: BTreeMap<_, _> = rows(layout, "layers")
        .iter()
        .enumerate()
        .map(|(i, l)| (text(&l["id"]), (i, l)))
        .collect();
    // Fit actual transformed vertices, including physical height. A top-view
    // bounding box clips tall or rotated geometry. Isolating an instance also
    // fits its own real extents, so a small capacitor remains inspectable.
    let mut projected = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for shape in rows(layout, "flattened_shapes")
        .iter()
        .filter(|p| s.isolation().is_none_or(|id| p["instance_id"] == id))
    {
        let layer = layers[text(&shape["layer_id"])].1;
        let z = layer["z_min_um"].as_f64().unwrap_or(0.);
        let h = if ["conductor", "via", "device_region"].contains(&text(&layer["role"])) {
            layer["thickness_um"].as_f64().unwrap_or(0.)
        } else {
            0.
        };
        for p in rows(shape, "outer_um") {
            for height in [z, z + h] {
                let (x, y) = raw_project(p[0].as_f64().unwrap(), p[1].as_f64().unwrap(), height);
                projected[0] = projected[0].min(x);
                projected[1] = projected[1].min(y);
                projected[2] = projected[2].max(x);
                projected[3] = projected[3].max(y);
            }
        }
    }
    if !projected.iter().all(|v| v.is_finite()) {
        projected = [0., 0., 1., 1.];
    }
    let [x0, y0, x1, y1] = projected;
    let scale = (720. / (x1 - x0).max(1e-9)).min(410. / (y1 - y0).max(1e-9)) * s.zoom;
    let project = |x, y, z| {
        let (x, y) = raw_project(x, y, z);
        (
            400. + (x - (x0 + x1) / 2.) * scale,
            230. + (y - (y0 + y1) / 2.) * scale,
        )
    };
    let mut shapes: Vec<_> = rows(layout, "flattened_shapes")
        .iter()
        .filter(|p| {
            !v.hidden_layer_ids.iter().any(|id| p["layer_id"] == *id)
                && s.isolation().is_none_or(|id| p["instance_id"] == id)
        })
        .collect();
    shapes.sort_by(|a, b| {
        layers[text(&a["layer_id"])].1["z_min_um"]
            .as_f64()
            .unwrap_or(0.)
            .total_cmp(
                &layers[text(&b["layer_id"])].1["z_min_um"]
                    .as_f64()
                    .unwrap_or(0.),
            )
    });
    let mut out = format!(
        "<svg viewBox=\"0 0 800 480\" role=\"img\" aria-label=\"{} IHP polygons and holes\" data-layout-revision=\"{}\" data-physical-parameters=\"{}\"><rect width=\"800\" height=\"480\" fill=\"#eef3f4\"/>",
        if stack { "Physical stack" } else { "Top view" },
        escape(text(&layout["source"]["revision_id"])),
        escape(&layout["parameters"].to_string())
    );
    let palette = [
        "#7594a7", "#ad8665", "#74866b", "#976d9e", "#b4a96a", "#598e94", "#ba7475", "#82946f",
    ];
    for shape in shapes {
        let id = text(&shape["id"]);
        let (index, layer) = layers[text(&shape["layer_id"])];
        let selected = v.selected_shape_id.as_deref() == Some(id)
            || v.selected_instance_id.as_ref().is_some_and(|i| {
                shape["instance_id"] == *i
                    && (s.pane == "candidate" || shape["mapping"] == "confirmed")
            });
        let known = layer["z_min_um"].is_number()
            && layer["thickness_um"].as_f64().is_some_and(|n| n > 0.)
            && ["conductor", "via", "device_region"].contains(&text(&layer["role"]));
        let z = layer["z_min_um"].as_f64().unwrap_or(0.);
        let h = if known {
            layer["thickness_um"].as_f64().unwrap()
        } else {
            0.
        };
        let color = if selected {
            "#22a6bc"
        } else {
            palette[index % palette.len()]
        };
        let stroke = if selected { "#0075ac" } else { "#425565" };
        let _ = write!(
            out,
            "<g {} data-layer=\"{}\" data-source-object=\"{}\" data-physical-depth=\"{known}\" data-z-um=\"{z}\" data-thickness-um=\"{h}\"><title>{} · {} · {}</title>",
            attrs(id, selected),
            escape(text(&shape["layer_id"])),
            escape(text(&shape["source_object_id"])),
            escape(id),
            escape(text(&layer["name"])),
            escape(text(&shape["mapping"]))
        );
        let mut rings = vec![&shape["outer_um"]];
        rings.extend(rows(shape, "holes_um"));
        if stack && known {
            for ring in &rings {
                let pts = ring.as_array().unwrap();
                for i in 0..pts.len() {
                    let a = &pts[i];
                    let b = &pts[(i + 1) % pts.len()];
                    let points = [
                        project(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), z),
                        project(b[0].as_f64().unwrap(), b[1].as_f64().unwrap(), z),
                        project(b[0].as_f64().unwrap(), b[1].as_f64().unwrap(), z + h),
                        project(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), z + h),
                    ];
                    let _ = write!(
                        out,
                        "<path d=\"M{}Z\" fill=\"{color}\" stroke=\"{stroke}\" stroke-width=\".15\" fill-opacity=\".7\"/>",
                        points
                            .iter()
                            .map(|(x, y)| format!("{x:.5},{y:.5}"))
                            .collect::<Vec<_>>()
                            .join("L")
                    );
                }
            }
        }
        let _ = write!(
            out,
            "<path d=\"{}\" fill-rule=\"evenodd\" fill=\"{color}\" fill-opacity=\"{}\" stroke=\"{stroke}\" stroke-width=\"{}\"/></g>",
            rings
                .iter()
                .map(|r| ring_path(r, z + h, &project))
                .collect::<Vec<_>>()
                .join(" "),
            if known { 0.88 } else { 0.35 },
            if selected { 1.5 } else { 0.2 }
        );
    }
    out.push_str("<text x=\"15\" y=\"465\" fill=\"#244559\">Source polygons · µm · holes preserved · unknown thickness stays a flat annotation</text></svg>");
    out
}
pub fn schematic(s: &Session) -> String {
    let instances = rows(reference(), "instances");
    let layout = s.layout();
    let selected = s.view().selected_instance_id.as_deref();
    let circuit_selected = rows(layout, "instances")
        .iter()
        .find(|i| i["id"].as_str() == selected)
        .and_then(|i| i["circuit_instance_id"].as_str())
        .or(selected);
    let positions: Vec<_> = instances
        .iter()
        .enumerate()
        .map(|(i, _)| (140. + (i % 3) as f64 * 275., 80. + (i / 3) as f64 * 160.))
        .collect();
    let mut nets: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();
    for (instance, (x, y)) in instances.iter().zip(&positions) {
        for (i, (_, net)) in instance["terminal_nodes"]
            .as_object()
            .unwrap()
            .iter()
            .enumerate()
        {
            nets.entry(text(net)).or_default().push((
                x + if i % 2 == 0 { -42. } else { 42. },
                y + (i / 2) as f64 * 25.,
            ));
        }
    }
    let mut out = String::from(
        "<svg viewBox=\"0 0 840 650\" role=\"img\" aria-label=\"Eleven source circuit instances and actual named terminal nets\">",
    );
    for (net, pins) in nets {
        let _ = write!(
            out,
            "<g data-net-id=\"{}\" stroke=\"#a4b8c2\" fill=\"none\">",
            escape(net)
        );
        for &(x, y) in pins.iter().skip(1) {
            let _ = write!(
                out,
                "<path d=\"M{} {}H{}V{y}H{x}\"/>",
                pins[0].0,
                pins[0].1,
                (pins[0].0 + x) / 2.
            );
        }
        out.push_str("</g>");
    }
    for (instance, (x, y)) in instances.iter().zip(positions) {
        let id = text(&instance["id"]);
        let active = circuit_selected == Some(id);
        let _ = write!(
            out,
            "<g {} data-circuit-instance=\"{id}\"><rect x=\"{}\" y=\"{}\" width=\"84\" height=\"48\" rx=\"4\" fill=\"{}\" stroke=\"#466576\"/><text x=\"{x}\" y=\"{}\" text-anchor=\"middle\">{id}</text><text x=\"{x}\" y=\"{}\" text-anchor=\"middle\" font-size=\"11\">{}</text>",
            attrs(id, active),
            x - 42.,
            y - 15.,
            if active { "#a6d6ed" } else { "#e3edf1" },
            y - 25.,
            y + 52.,
            escape(&format!(
                "{} {}",
                instance
                    .get("value")
                    .map(Value::to_string)
                    .unwrap_or_else(|| text(&instance["model"]).into()),
                text(&instance["unit"])
            ))
        );
        for (i, (pin, net)) in instance["terminal_nodes"]
            .as_object()
            .unwrap()
            .iter()
            .enumerate()
        {
            let left = i % 2 == 0;
            let _ = write!(
                out,
                "<text x=\"{}\" y=\"{}\" text-anchor=\"{}\" font-size=\"10\">{}: {}</text>",
                x + if left { -46. } else { 46. },
                y + (i / 2) as f64 * 25.,
                if left { "end" } else { "start" },
                escape(pin),
                escape(text(net))
            );
        }
        out.push_str("</g>");
    }
    out.push_str("</svg>");
    out
}
fn inspector(s: &Session) -> String {
    let layout = s.layout();
    let v = s.view();
    let shape = rows(layout, "flattened_shapes")
        .iter()
        .find(|p| p["id"].as_str() == v.selected_shape_id.as_deref());
    let instance = rows(layout, "instances")
        .iter()
        .find(|p| p["id"].as_str() == v.selected_instance_id.as_deref());
    let circuit_id = instance
        .and_then(|i| i["circuit_instance_id"].as_str())
        .or(v.selected_instance_id.as_deref());
    let circuit = rows(reference(), "instances")
        .iter()
        .find(|p| p["id"].as_str() == circuit_id);
    let mut out = String::from("<h2>Selected source object</h2>");
    if let Some(shape) = shape {
        let layer = rows(layout, "layers")
            .iter()
            .find(|l| l["id"] == shape["layer_id"])
            .unwrap();
        let _ = write!(
            out,
            "<p data-selected-amplifier-shape=\"{}\"><strong>{}</strong></p><p>Layer {} · material {} · z {} µm · thickness {} µm</p><p>Mapping {} · named net {}</p><details><summary>Exact polygon, holes and layer</summary><pre>{}</pre><pre>{}</pre></details>",
            escape(text(&shape["id"])),
            escape(text(&shape["source_object_id"])),
            escape(text(&layer["name"])),
            escape(layer["material"].as_str().unwrap_or("Unknown")),
            layer["z_min_um"],
            layer["thickness_um"],
            escape(text(&shape["mapping"])),
            escape(shape["net_id"].as_str().unwrap_or("Not established")),
            escape(&pretty(shape)),
            escape(&pretty(layer))
        );
    }
    if let Some(i) = instance {
        let _ = write!(
            out,
            "<p data-selected-amplifier-instance=\"{}\">Layout instance {} · circuit {} · correspondence {}</p><details><summary>Instance coverage</summary><pre>{}</pre></details>",
            escape(text(&i["id"])),
            escape(text(&i["id"])),
            escape(
                i["circuit_instance_id"]
                    .as_str()
                    .unwrap_or("Not established")
            ),
            escape(text(&i["correspondence"])),
            escape(&pretty(i))
        );
    }
    if let Some(c) = circuit {
        let _ = write!(
            out,
            "<h3>Source circuit {}</h3><p>{} · {}</p><p>Electrical {} · physical {} · passive EM {}</p><dl>{}</dl>",
            escape(text(&c["id"])),
            escape(text(&c["kind"])),
            escape(c["model"].as_str().unwrap_or("")),
            escape(text(&c["electrical_basis"])),
            escape(text(&c["physical_representation"])),
            escape(text(&c["passive_em"])),
            c["terminal_nodes"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(p, n)| format!("<dt>{}</dt><dd>{}</dd>", escape(p), escape(text(n))))
                .collect::<String>()
        );
    }
    out
}
pub fn render(s: &Session, document: &str, message: &str, error: bool, blocked: bool) -> String {
    let layout = s.layout();
    let v = s.view();
    let mut tree = String::from("<h2>Source circuit</h2>");
    for i in rows(reference(), "instances") {
        let id = text(&i["id"]);
        let _ = write!(
            tree,
            "<button {}>{id} · {}</button>",
            attrs(id, false),
            escape(text(&i["kind"]))
        );
    }
    tree.push_str("<h2>Physical instances</h2>");
    for i in rows(layout, "instances") {
        let id = text(&i["id"]);
        let _ = write!(
            tree,
            "<button {}>{}</button>",
            attrs(id, v.selected_instance_id.as_deref() == Some(id)),
            escape(i["circuit_instance_id"].as_str().unwrap_or(id))
        );
    }
    tree.push_str(&button(
        "isolate",
        if s.isolation().is_some() {
            "Show whole layout"
        } else {
            "Isolate selected instance"
        },
    ));
    tree.push_str("<h2>Process layers</h2>");
    for l in rows(layout, "layers") {
        let id = text(&l["id"]);
        let visible = !v.hidden_layer_ids.iter().any(|i| i == id);
        let _ = write!(
            tree,
            "<button data-action=\"amplifier-layer\" data-object=\"{}\" aria-pressed=\"{visible}\">{} {} · {}</button>",
            escape(id),
            if visible { "Hide" } else { "Show" },
            escape(text(&l["name"])),
            escape(text(&l["role"]))
        );
    }
    let mut properties = String::new();
    if s.pane != "candidate" && !s.remote.displaying_result {
        properties.push_str("<h2>Source project settings</h2>");
        for (path, bound) in reference()["admitted_settings"].as_object().unwrap() {
            let (section, key) = path.split_once('.').unwrap();
            let raw = s
                .pending
                .get(path)
                .cloned()
                .unwrap_or_else(|| s.work.project[section][key].to_string());
            let _ = write!(
                properties,
                "<label for=\"amplifier-{path}\">{}</label>",
                escape(text(&bound["label"]))
            );
            if bound["type"] == "boolean" {
                let _ = write!(
                    properties,
                    "<select id=\"amplifier-{path}\" data-amplifier-property=\"{path}\"><option value=\"true\" {}>Enabled</option><option value=\"false\" {}>Disabled</option></select>",
                    if raw == "true" { "selected" } else { "" },
                    if raw == "false" { "selected" } else { "" }
                );
            } else {
                let _ = write!(
                    properties,
                    "<input id=\"amplifier-{path}\" data-amplifier-property=\"{path}\" value=\"{}\"><small>{}–{} {}</small>",
                    escape(&raw),
                    bound["min"],
                    bound["max"],
                    escape(text(&bound["unit"]))
                );
            }
        }
        let kind = s
            .pending
            .get("analysis.kind")
            .map(String::as_str)
            .unwrap_or_else(|| text(&s.work.project["analysis"]["kind"]));
        let _ = write!(
            properties,
            "<label for=\"amplifier-analysis.kind\">Analysis request</label><select id=\"amplifier-analysis.kind\" data-amplifier-property=\"analysis.kind\"><option value=\"dc_ac\" {}>DC + small signal</option><option value=\"nonlinear\" {}>Nonlinear power sweep</option></select><p>Fixed source reference: 50 Ω · temperature: 27 °C. Execution requires an admitted paired circuit service.</p>{}{}{}",
            if kind == "dc_ac" { "selected" } else { "" },
            if kind == "nonlinear" { "selected" } else { "" },
            button("validate", "Validate drafts"),
            button("apply", "Apply drafts"),
            button("discard", "Discard drafts")
        );
    } else if s.pane == "candidate" {
        properties.push_str("<h2>Generated candidate</h2><p>Read-only routed PDK geometry. Source-circuit targets are not extracted candidate values.</p>");
    } else {
        properties.push_str("<h2>Recorded input</h2><p>This geometry is bound to the displayed result. Return to Model draft to edit.</p>");
    }
    let canvas = if s.pane == "circuit" {
        schematic(s)
    } else {
        geometry(s, s.pane == "stack")
    };
    let title = if s.pane == "candidate" {
        "Routed physical candidate"
    } else if s.pane == "circuit" {
        "Source circuit"
    } else if s.pane == "stack" {
        "Source physical layer stack"
    } else {
        "Imported source core"
    };
    let pending_reference = if s.runtime_locked() {
        "A saved job reference is unresolved; edits remain locked until exact runtime reconciliation is available."
    } else if s.work.result_reference.is_some() {
        "A saved native result reference is retained for later exact-owner reopening; no result is loaded or inferred."
    } else {
        "No native result is attached."
    };
    let camera = format!(
        "<nav class=\"viewport-controls\" aria-label=\"View camera\">{}{}{}{}{}{}</nav>",
        button("left", "Rotate left"),
        button("right", "Rotate right"),
        button("raise", "Raise view"),
        button("lower", "Lower view"),
        button("zoom", "Zoom"),
        button("fit", "Fit layout"),
    );
    let mut result = format!(
        "<header class=\"titlebar\"><div class=\"brand\">MetaClaw <span>RFIC · IHP amplifier</span><small>Source project revision {}</small></div></header><nav class=\"pane-tabs\" aria-label=\"Amplifier views\">{}{}{}{}</nav><div class=\"ribbon\">{}{}{}</div><div class=\"notice {}\" role=\"status\">{}</div><main class=\"workbench\"><aside class=\"project\">{tree}</aside><section class=\"center\"><h2>{title}</h2><p data-amplifier-layout-revision=\"{}\">{} · {} shapes · {} source revision</p>{camera}<div class=\"amplifier-scene\">{canvas}</div><p>Yaw {}° · elevation {}° · zoom {}×. Camera and visibility preserve physics.</p><p>{}</p><p><strong>Geometry and circuit source only.</strong> Layout/circuit correspondence, matching network extraction and same-geometry fields remain unqualified. {pending_reference}</p><details class=\"document\"><summary>Portable amplifier workspace</summary><textarea id=\"amplifier-document\" data-amplifier-document=\"true\" aria-label=\"Amplifier workspace document\">{}</textarea><div>{}</div></details></section><aside class=\"properties\"><fieldset class=\"property-fields\" {}>{properties}</fieldset>{}<h2>Runtime availability</h2><p>Check the paired amplifier service for exact model, allocation and process admission. Physical extraction and E/H remain separate.</p></aside></main>",
        s.work.project["revision"],
        crate::view::pane_button("amplifier-core", "Source core", s.pane == "core", false),
        crate::view::pane_button(
            "amplifier-circuit",
            "Circuit & settings",
            s.pane == "circuit",
            false
        ),
        crate::view::pane_button(
            "amplifier-stack",
            "Physical stack",
            s.pane == "stack",
            false
        ),
        crate::view::pane_button(
            "amplifier-candidate",
            "Routed candidate",
            s.pane == "candidate",
            false
        ),
        button("save", "Save amplifier workspace"),
        button("export", "Export amplifier work"),
        button("export-layout", "Export displayed layout"),
        if error { "error" } else { "" },
        escape(message),
        escape(text(&layout["source"]["revision_id"])),
        escape(text(&layout["source"]["top_cell"])),
        rows(layout, "flattened_shapes").len(),
        escape(text(&layout["source"]["revision_id"])),
        s.yaw_deg,
        s.pitch_deg,
        s.zoom,
        escape(text(&layout["variant"]["target"])),
        escape(document),
        button("open", "Validate and open amplifier work")
            + &button("copy-retained", "Download pasted or retained text"),
        if blocked || s.runtime_locked() || s.remote.displaying_result {
            "disabled"
        } else {
            ""
        },
        inspector(s)
    );
    let navigation = crate::view::pane_button(
        "amplifier-draft",
        "Model draft",
        !s.remote.displaying_result,
        false,
    ) + &crate::view::pane_button(
        "amplifier-result",
        "Recorded result",
        s.remote.displaying_result,
        false,
    );
    result=result.replacen("<div class=\"ribbon\">",&format!("<nav class=\"pane-tabs\" aria-label=\"Amplifier input and results\">{navigation}</nav><div class=\"ribbon\">"),1);
    if s.remote.displaying_result && s.pane != "candidate" {
        result = result.replacen(
            "<details class=\"document\">",
            &format!("{}<details class=\"document\">", super::response::render(s)),
            1,
        );
    }
    result
}
