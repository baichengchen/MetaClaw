use super::{Session, Work, draft, rows, text};
use crate::view::{escape, pretty};
use serde_json::Value;
use std::fmt::Write;
fn button(action: &str, label: &str) -> String {
    format!(
        "<button data-action=\"array-{action}\">{}</button>",
        escape(label)
    )
}
fn select(id: &str, label: &str) -> String {
    format!(
        "<button data-action=\"array-select\" data-object=\"{}\">{}</button>",
        escape(id),
        escape(label)
    )
}
fn attrs(id: &str, active: bool) -> String {
    format!(
        "data-action=\"array-select\" data-object=\"{}\" role=\"button\" tabindex=\"0\" aria-label=\"Select array {}\" aria-pressed=\"{active}\"",
        escape(id),
        escape(id)
    )
}
fn active(w: &Work, s: &Value) -> bool {
    let owner = w.owner();
    s["id"] == w.selected
        || s["component_id"] == owner
        || w.entity(text(&s["component_id"]))
            .is_some_and(|c| c["master_id"] == w.selected)
}
pub fn geometry(session: &Session, top: bool) -> String {
    let w = session.work();
    let f = w.physical();
    let all = rows(f, "shapes");
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for s in all {
        for i in 0..3 {
            lo[i] = lo[i].min(s["bbox_m"][i].as_f64().unwrap());
            hi[i] = hi[i].max(s["bbox_m"][i + 3].as_f64().unwrap());
        }
    }
    let (sy, cy) = session.yaw_deg.to_radians().sin_cos();
    let (sp, cp) = session.pitch_deg.to_radians().sin_cos();
    let raw_project = |p: [f64; 3]| {
        let x = p[0] - (lo[0] + hi[0]) / 2.;
        let y = p[1] - (lo[1] + hi[1]) / 2.;
        if top {
            (x, -y)
        } else {
            (
                x * cy - y * sy,
                (x * sy + y * cy) * sp - (p[2] - lo[2]) * cp,
            )
        }
    };
    // Fit the projected three-dimensional bounds at every orientation. Camera
    // scaling cannot modify the canonical physical model or circuit values.
    let mut lower = [f64::INFINITY; 2];
    let mut upper = [f64::NEG_INFINITY; 2];
    for corner in 0..8 {
        let p = std::array::from_fn(|axis| {
            if corner & (1 << axis) == 0 {
                lo[axis]
            } else {
                hi[axis]
            }
        });
        let (x, y) = raw_project(p);
        lower[0] = lower[0].min(x);
        lower[1] = lower[1].min(y);
        upper[0] = upper[0].max(x);
        upper[1] = upper[1].max(y);
    }
    let scale = (720. / (upper[0] - lower[0]).max(1e-12))
        .min(410. / (upper[1] - lower[1]).max(1e-12))
        * session.zoom;
    let project = |p| {
        let (x, y) = raw_project(p);
        (
            390. + (x - (lower[0] + upper[0]) / 2.) * scale,
            245. + (y - (lower[1] + upper[1]) / 2.) * scale,
        )
    };
    let polygon = |p: Vec<[f64; 3]>| {
        p.into_iter()
            .map(|v| {
                let (x, y) = project(v);
                format!("{x:.4},{y:.4}")
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut shapes: Vec<_> = all
        .iter()
        .filter(|s| !w.hidden_layers.iter().any(|l| s["layer_id"] == *l))
        .collect();
    shapes.sort_by(|a, b| {
        a["bbox_m"][2]
            .as_f64()
            .unwrap()
            .total_cmp(&b["bbox_m"][2].as_f64().unwrap())
    });
    let mut svg = format!(
        "<svg viewBox=\"0 0 780 510\" role=\"img\" aria-label=\"Array {} of recorded revision {}\"><rect width=\"780\" height=\"510\" fill=\"#edf3f6\"/>",
        if top {
            "copper layout"
        } else {
            "physical stack"
        },
        escape(w.revision())
    );
    for s in shapes {
        let b = &s["bbox_m"];
        let [x0, y0, z0, x1, y1, z1] = std::array::from_fn(|i| b[i].as_f64().unwrap());
        let id = text(&s["id"]);
        let selected = active(w, s);
        let realized = text(&s["realization"]);
        let material = &w.project()["technology"]["materials"][text(&s["material_ref"])];
        let color = match realized {
            "future_device_insertion" => "#cad1d7",
            "analysis_object" => "#b24bb6",
            _ if material["kind"] == "dielectric" => "#89a883",
            _ => "#c88b3f",
        };
        let stroke = if selected { "#006dca" } else { "#566e79" };
        let width = if selected { 2.5 } else { 0.45 };
        let _ = write!(
            svg,
            "<g {} data-realization=\"{}\"><title>{} · {} · {} · analysis included: {}</title>",
            attrs(id, selected),
            escape(realized),
            escape(id),
            escape(text(&s["kind"])),
            escape(realized),
            s["analysis_included"]
        );
        if !top {
            for face in [
                vec![[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
                vec![[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
            ] {
                let _ = write!(
                    svg,
                    "<polygon points=\"{}\" fill=\"{color}\" fill-opacity=\".5\" stroke=\"{stroke}\" stroke-width=\".4\"/>",
                    polygon(face)
                );
            }
        }
        let points = polygon(vec![[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]);
        let _ = write!(
            svg,
            "<polygon points=\"{points}\" fill=\"{color}\" fill-opacity=\"{}\" stroke=\"{stroke}\" stroke-width=\"{width}\" {}/></g>",
            if realized == "generated_geometry" && material["kind"] == "conductor" {
                0.85
            } else {
                0.23
            },
            if realized == "future_device_insertion" {
                "stroke-dasharray=\"4 3\""
            } else {
                ""
            }
        );
    }
    if let Some(port) = rows(&f["port_map"], "ports")
        .iter()
        .find(|p| p["id"] == w.selected)
    {
        let coords = rows(&port["integration_path"], "points_m")
            .iter()
            .map(|p| {
                [
                    p[0].as_f64().unwrap(),
                    p[1].as_f64().unwrap(),
                    p[2].as_f64().unwrap(),
                ]
            })
            .collect();
        let _ = write!(
            svg,
            "<polyline points=\"{}\" fill=\"none\" stroke=\"#e30075\" stroke-width=\"4\"><title>Recorded voltage integration path</title></polyline>",
            polygon(coords)
        );
    }
    let _ = write!(
        svg,
        "<text x=\"15\" y=\"495\" fill=\"#234658\">{:.4} × {:.4} mm extent · physical layer heights · {} recorded shapes</text></svg>",
        (hi[0] - lo[0]) * 1e3,
        (hi[1] - lo[1]) * 1e3,
        all.len()
    );
    svg
}
pub fn circuit(w: &Work) -> String {
    let f = w.physical();
    let owner = w.owner();
    let channel = w
        .entity(owner)
        .and_then(|v| v["channel_id"].as_str())
        .unwrap_or("ch_00");
    let connections: Vec<_> = rows(f, "connections")
        .iter()
        .filter(|c| c["channel_id"] == channel)
        .collect();
    let mut ids = std::collections::BTreeSet::new();
    for c in &connections {
        for id in rows(c, "terminal_ids") {
            if let Some(t) = w.entity(text(id)) {
                ids.insert(text(&t["component_id"]).to_string());
            }
        }
    }
    let nodes: Vec<_> = ids.into_iter().collect();
    let mut svg = format!(
        "<svg viewBox=\"0 0 780 510\" role=\"img\" aria-label=\"Canonical electrical connectivity {channel}\"><rect width=\"780\" height=\"510\" fill=\"#edf3f6\"/><text x=\"20\" y=\"28\">{channel} · recorded terminals and intended/routed nets</text>"
    );
    let position = |i: usize| (40. + (i % 3) as f64 * 250., 75. + (i / 3) as f64 * 120.);
    for c in connections {
        let owners: Vec<_> = rows(c, "terminal_ids")
            .iter()
            .filter_map(|t| w.entity(text(t)))
            .filter_map(|t| nodes.iter().position(|id| t["component_id"] == *id))
            .collect();
        for pair in owners.windows(2) {
            let (a, b) = (position(pair[0]), position(pair[1]));
            let routed = c["route_status"] == "routed" && !rows(c, "physical_route_ids").is_empty();
            let _ = write!(
                svg,
                "<g {}><title>{} · {} · {}</title><line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"3\" {}/></g>",
                attrs(text(&c["id"]), c["id"] == w.selected),
                escape(text(&c["net_id"])),
                escape(text(&c["kind"])),
                escape(text(&c["route_status"])),
                a.0 + 90.,
                a.1 + 25.,
                b.0 + 90.,
                b.1 + 25.,
                if c["id"] == w.selected {
                    "#006dca"
                } else {
                    "#738891"
                },
                if routed {
                    ""
                } else {
                    "stroke-dasharray=\"5 5\""
                }
            );
        }
    }
    for (i, id) in nodes.iter().enumerate() {
        let (x, y) = position(i);
        let c = w.entity(id).unwrap();
        let label = if c["realization"] == "device_placeholder" {
            "Reserved footprint; no device"
        } else {
            text(&c["realization"])
        };
        let _ = write!(
            svg,
            "<g {}><rect x=\"{x}\" y=\"{y}\" width=\"200\" height=\"65\" fill=\"{}\" stroke=\"#51758c\"/><text x=\"{}\" y=\"{}\">{}</text><text x=\"{}\" y=\"{}\" font-size=\"11\">{}</text></g>",
            attrs(id, id == owner),
            if id == owner { "#b7dcf7" } else { "#e3edf3" },
            x + 8.,
            y + 23.,
            escape(id),
            x + 8.,
            y + 45.,
            escape(label)
        );
    }
    svg.push_str("<text x=\"20\" y=\"490\">Solid: recorded route · dashed: intended connection · no circuit solution</text></svg>");
    svg
}
fn field(w: &Work, key: &str, label: &str, default: &str) -> String {
    let key = if key.starts_with("param:") || key.starts_with("new-") {
        key.into()
    } else {
        format!("entity:{}:{key}", w.selected)
    };
    format!(
        "<label for=\"array-{key}\">{}</label><input id=\"array-{key}\" data-array-property=\"{key}\" value=\"{}\">",
        escape(label),
        escape(w.pending.get(&key).map(String::as_str).unwrap_or(default))
    )
}
fn properties(w: &Work) -> String {
    let entity = &w.selected;
    let p = w.project();
    let e = w.entity(entity).unwrap();
    let mut out = String::new();
    let owner = w.owner();
    let is_master = p["design"]["masters"].get(entity).is_some();
    let scope = if entity == "system_spec.frequency" {
        "system"
    } else if rows(&p["system_spec"], "requirements")
        .iter()
        .any(|r| r["id"] == *entity)
    {
        "requirement"
    } else if is_master {
        "master"
    } else {
        "instance"
    };
    let _ = write!(out, "<h2>{}</h2>", escape(entity));
    if scope == "system" {
        out.push_str("<p>Band endpoints are in GHz. Apply retains the center frequency and replaces the five canonical band samples; the center must remain inside the band.</p>");
    }
    if let Ok(params) = draft::parameters(w, scope, owner) {
        for v in params {
            let key = format!("param:{scope}:{owner}:{}", v.name);
            let staged = w.draft.as_ref().and_then(|d| {
                rows(d, "edits").iter().find(|e| {
                    e["entity_id"] == owner && e["scope"] == scope && e["parameter"] == v.name
                })
            });
            let shown = staged
                .filter(|e| !e["value"].is_null())
                .map(|e| &e["value"])
                .unwrap_or(&v.value);
            let raw = (shown["value"].as_f64().unwrap() / v.factor).to_string();
            if scope == "requirement" {
                let rationale = staged
                    .and_then(|e| e["rationale"].as_str())
                    .unwrap_or(text(&e["rationale"]));
                let _ = write!(
                    out,
                    "<p>Origin {} · {} · {}</p>{}{}<button data-action=\"array-stage-requirement\" data-entity=\"{}\" {}>Stage requirement target</button>",
                    escape(text(&e["origin"])),
                    escape(text(&e["comparator"])),
                    escape(text(&e["status"])),
                    field(w, &key, &format!("{} ({})", v.label, v.unit), &raw),
                    field(w, "rationale", "Rationale for target change", rationale),
                    escape(owner),
                    if v.editable { "" } else { "disabled" }
                );
                if !v.editable {
                    out.push_str("<p>User requirements are fixed. This source control edits provisional engineering targets only.</p>");
                }
                continue;
            }
            let _ = write!(
                out,
                "<div class=\"property-fields\">{}<small>Scope {} · canonical {} · master {} {}</small><button data-action=\"array-stage-parameter\" data-entity=\"{}\" data-scope=\"{scope}\" data-parameter=\"{}\" {}>Stage parameter</button>",
                field(w, &key, &format!("{} ({})", v.label, v.unit), &raw),
                scope,
                escape(text(&v.value["unit"])),
                v.master["value"],
                escape(text(&v.master["unit"])),
                escape(owner),
                escape(&v.name),
                if v.editable { "" } else { "disabled" }
            );
            if v.overridden {
                let _ = write!(
                    out,
                    "<button data-action=\"array-clear-override\" data-entity=\"{}\" data-scope=\"instance\" data-parameter=\"{}\">Return to master</button>",
                    escape(owner),
                    escape(&v.name)
                );
            }
            out.push_str("</div>");
        }
    }
    if e.get("reference_plane").is_some() {
        out.push_str("<h2>Complete recorded port</h2><p>Port geometry changes through its owning feed parameters. Arbitrary impedance, partial terminal and independent port edits are unsupported.</p>");
        let _ = write!(
            out,
            "<p>Reference {} Ω · {} · {}</p><p>Mode {} · plane {}</p><p>Voltage {} · circuit binding {}</p>{}",
            e["reference_impedance_ohm"],
            escape(text(&e["wave_definition"])),
            escape(text(&e["current_direction"])),
            escape(text(&e["mode_id"])),
            escape(text(&e["reference_plane_id"])),
            escape(text(&e["integration_path"]["voltage_polarity"])),
            escape(&pretty(&e["circuit_terminal_binding"])),
            select(owner, "Open owning geometry parameters")
        );
        for key in ["signal_terminal_ids", "return_terminal_ids"] {
            let _ = write!(out, "<h3>{}</h3>", escape(key));
            for id in rows(e, key) {
                out.push_str(&select(text(id), text(id)));
            }
        }
    }
    if let Some(layer) = rows(&p["technology"], "layers")
        .iter()
        .find(|l| l["layer_id"] == *entity)
    {
        out.push_str(&field(
            w,
            "layer-thickness",
            "Layer thickness (µm)",
            &(layer["thickness_m"].as_f64().unwrap() * 1e6).to_string(),
        ));
        out.push_str(&field(
            w,
            "layer-material",
            "Assigned material ID",
            text(&layer["material_ref"]),
        ));
        out.push_str(&button("stage-layer-thickness", "Stage layer thickness"));
        out.push_str(&button("stage-layer-material", "Stage material assignment"));
        let _ = write!(
            out,
            "<p>Recorded elevation {} m · {}. Apply must regenerate all downstream elevations, solids and ports.</p>",
            layer["z_bottom_m"],
            escape(text(&layer["provenance"]))
        );
    }
    let material = p["technology"]["materials"].get(entity);
    if let Some(m) = material {
        out.push_str(&field(
            w,
            "material-label",
            "Material label",
            text(&m["label"]),
        ));
        for (k, label) in [
            ("relative_permittivity", "Relative permittivity"),
            ("loss_tangent", "Loss tangent"),
            ("conductivity_s_per_m", "Conductivity (S/m)"),
        ] {
            if m["kind"] == "dielectric" || k == "conductivity_s_per_m" {
                out.push_str(&field(
                    w,
                    k,
                    label,
                    &m.get(k).map(Value::to_string).unwrap_or_else(|| "0".into()),
                ));
            }
        }
        out.push_str(&button("stage-material-update", "Stage material update"));
    }
    out.push_str(
        "<details><summary>Create development material</summary><div class=\"property-fields\">",
    );
    for (k, label, default) in [
        ("new-material-id", "New material ID", "user_dielectric"),
        (
            "new-material-kind",
            "Kind: dielectric or conductor",
            "dielectric",
        ),
        (
            "new-material-label",
            "Material label",
            "Custom development material",
        ),
        ("new-er", "Relative permittivity", "3.1"),
        ("new-loss", "Loss tangent", "0.002"),
        ("new-sigma", "Conductivity (S/m)", "0"),
    ] {
        out.push_str(&field(w, k, label, default));
    }
    out.push_str(&button("stage-material-create", "Stage material creation"));
    out.push_str("</div><p>All edits are user-defined, unqualified constant material assumptions. Foundry-owned values remain read-only.</p></details>");
    let _ = write!(
        out,
        "<details><summary>Exact recorded entity</summary><pre>{}</pre></details>",
        escape(&pretty(e))
    );
    out
}
pub fn render(s: &Session, document: &str, message: &str, error: bool, blocked: bool) -> String {
    let w = s.work();
    let p = w.project();
    let f = w.physical();
    let mut tree = String::from("<h2>Retained designs</h2>");
    for (id, work) in &s.designs {
        let _ = write!(
            tree,
            "<button data-action=\"array-design\" data-object=\"{}\" aria-pressed=\"{}\">{} · {}</button>",
            escape(id),
            id == &s.selected_design,
            escape(text(&work.project()["architecture"])),
            escape(work.revision())
        );
    }
    tree.push_str("<details open><summary>Masters</summary>");
    for (id, m) in p["design"]["masters"].as_object().unwrap() {
        tree.push_str(&select(id, text(&m["name"])));
    }
    tree.push_str("</details><details open><summary>Components</summary>");
    for c in rows(f, "components") {
        tree.push_str(&select(text(&c["id"]), text(&c["name"])));
    }
    tree.push_str("</details><details><summary>Requirements and band</summary>");
    tree.push_str(&select("system_spec.frequency", "Frequency band"));
    for r in rows(&p["system_spec"], "requirements") {
        tree.push_str(&select(text(&r["id"]), text(&r["metric"])));
    }
    tree.push_str("</details><details><summary>Materials</summary>");
    for (id, m) in p["technology"]["materials"].as_object().unwrap() {
        tree.push_str(&select(id, text(&m["label"])));
    }
    tree.push_str("</details><details><summary>Layers</summary>");
    for l in rows(&p["technology"], "layers") {
        let id = text(&l["layer_id"]);
        tree.push_str(&select(id, id));
        let _ = write!(
            tree,
            "<button data-action=\"array-layer\" data-object=\"{}\">{} layer</button>",
            escape(id),
            if w.hidden_layers.iter().any(|v| v == id) {
                "Show"
            } else {
                "Hide"
            }
        );
    }
    tree.push_str("</details><details><summary>Ports and terminals</summary>");
    for port in rows(&f["port_map"], "ports") {
        tree.push_str(&select(text(&port["id"]), text(&port["id"])));
    }
    tree.push_str("</details>");
    let graphic = match s.pane.as_str() {
        "circuit" => circuit(w),
        "stack" => geometry(s, false),
        _ => geometry(s, true),
    };
    let mut edits = String::new();
    for e in w.draft.as_ref().map(|d| rows(d, "edits")).unwrap_or(&[]) {
        let _ = write!(
            edits,
            "<li>{} {}.{} → {}</li>",
            escape(text(&e["scope"])),
            escape(text(&e["entity_id"])),
            escape(text(&e["parameter"])),
            escape(&pretty(&e["value"]))
        );
    }
    let mut bits = String::new();
    for (i, b) in w.bits.iter().enumerate() {
        let _ = write!(
            bits,
            "<button data-action=\"array-bit\" data-object=\"{i}\" aria-pressed=\"{}\">ch_{i:02}: {b}</button>",
            *b == 1
        );
    }
    let camera = format!(
        "<nav class=\"viewport-controls\" aria-label=\"View camera\">{}{}{}{}{}{}</nav>",
        button("left", "Rotate left"),
        button("right", "Rotate right"),
        button("raise", "Raise view"),
        button("lower", "Lower view"),
        button("zoom", "Zoom"),
        button("fit", "Fit design"),
    );
    format!(
        "<header class=\"titlebar\"><div class=\"brand\">MetaClaw <span>RFIC · 4 × 4 transmitter</span><small>Recorded geometry and uncommitted drafts</small></div></header><div class=\"ribbon\">{}{}{}{}</div><div class=\"notice {}\" role=\"status\">{}</div><main class=\"workbench\"><aside class=\"project\"><div class=\"project-title\">{}<small>{} · {}</small></div>{tree}</aside><section class=\"center\"><nav class=\"pane-tabs\">{}{}{}</nav>{camera}<div class=\"array-view\">{graphic}</div><p>Recorded revision {}. Drafts do not change displayed geometry until the canonical runtime regenerates it. Gray dashed footprints reserve future devices; purple surfaces are analysis objects.</p><details><summary>Requested channel word</summary>{bits}<button data-action=\"array-remote-word\" disabled>Store word in runtime</button><p>Channel i = 4r + c owns bit i. Editing is a draft. Store word commits only the canonical operating state, without programming hardware or evaluating RF.</p></details><details class=\"document\"><summary>Open a canonical array bundle</summary><textarea id=\"array-document\" data-array-document=\"true\" aria-label=\"Saved array bundle\">{}</textarea><div>{}</div><p>Plain original JSON/YAML bundle, up to 16 MiB. Every original byte and attachment is retained. The analytical beam panel retains evaluated words and cuts separately. Compressed transport and other result attachments remain pending.</p></details><details><summary>Recorded qualification and pending coverage</summary><p>{}</p><p>Analytical beam evaluation requires the paired array service and remains an ideal preview. Device circuit, process extraction, full-wave campaigns and explicit draft rebase remain separate pending workflows.</p></details></section><aside class=\"properties\"><fieldset {}>{}</fieldset><h2>Ordered uncommitted draft</h2><ol>{edits}</ol>{}{}{}<button data-action=\"array-remote-apply\" disabled title=\"Check the paired canonical source service first\">Apply to runtime — unavailable</button><p>Exported transactions retain their expected revision. Applying requires canonical backend admission and regenerated whole geometry; no revision is committed by this page.</p></aside></main>",
        button("save", "Save browser workspace"),
        button("export-bundle", "Export original bundle"),
        button("export-drafts", "Export compatible drafts"),
        button("export-transaction", "Export transaction"),
        if error { "error" } else { "" },
        escape(message),
        escape(text(&p["design_id"])),
        escape(text(&p["architecture"])),
        escape(w.revision()),
        crate::view::pane_button("array-copper", "Copper layout", s.pane == "copper", false),
        crate::view::pane_button(
            "array-circuit",
            "Electrical connectivity",
            s.pane == "circuit",
            false
        ),
        crate::view::pane_button("array-stack", "Physical 3D stack", s.pane == "stack", false),
        escape(w.revision()),
        escape(document),
        format_args!(
            "{}{}",
            button("open", "Validate and open bundle"),
            button("open-drafts", "Open compatible draft session")
        ),
        escape(text(&p["development_label"]["statement"])),
        if blocked || w.submission.is_some() {
            "disabled"
        } else {
            ""
        },
        properties(w),
        button("validate", "Validate ordered draft"),
        button("undo", "Undo last staged edit"),
        button("discard", "Discard drafts")
    )
}
