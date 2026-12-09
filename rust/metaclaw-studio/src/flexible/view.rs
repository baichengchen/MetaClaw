use super::*;
use crate::view::escape;
use std::fmt::Write;
fn action(id: &str, label: &str, blocked: bool) -> String {
    format!(
        "<button data-action=\"flexible-{id}\" {}>{}</button>",
        if blocked { "disabled" } else { "" },
        escape(label)
    )
}
fn select(key: &str, label: &str, value: &str, options: &[(&str, &str)], blocked: bool) -> String {
    let mut s = format!(
        "<label>{}<select id=\"flexible-{key}\" data-flexible-input=\"{key}\" {}>",
        escape(label),
        if blocked { "disabled" } else { "" }
    );
    for (v, l) in options {
        let _ = write!(
            s,
            "<option value=\"{}\" {}>{}</option>",
            escape(v),
            if *v == value { "selected" } else { "" },
            escape(l)
        );
    }
    s.push_str("</select></label>");
    s
}
pub fn render(s: &Session, document: &str, message: &str, error: bool, blocked: bool) -> String {
    let d = &s.work().display;
    let state = s.state();
    let q = curvature(state).unwrap_or(0.);
    let mut html = String::from(
        "<section aria-label=\"Flexible Antenna\"><h1>MetaHz EM Studio · Flexible</h1>",
    );
    html += &select(
        "model",
        "Physical model",
        s.model.key(),
        &[("printed", "Printed laminate"), ("wire", "Wire in air")],
        blocked,
    );
    html += &select(
        "solver",
        "Solver",
        &s.solver,
        &[("harp_v1", "HARP"), ("native", "Native integral equation")],
        blocked,
    );
    html += &action("model", "Model & placement", blocked);
    html += &action("simulation", "Simulation & results", blocked);
    let _ = write!(
        html,
        "<p role=\"status\" class=\"notice {}\">{}</p>",
        if error { "error" } else { "" },
        escape(message)
    );
    if s.pane == "model" {
        html.push_str("<p>This preset retains its fixed physical contract. Select a physical model and bend; geometry, material and source parameters below are fixed.</p><dl><dt>Tip to tip</dt><dd>58 mm</dd><dt>Feed interval / rigid centre</dt><dd>2 mm / ±2 mm</dd><dt>Material</dt><dd>Perfect electric conductor; lossless exterior</dd>");
        html.push_str(if s.model == Model::Printed {
            "<dt>Laminate</dt><dd>64 × 12 × 0.25 mm; εr 2.2; strip width 2 mm; no ground plane</dd>"
        } else {
            "<dt>Wire radius</dt><dd>50 µm; excluded field clearance 0.25 mm</dd>"
        });
        html.push_str(
            "<dt>Source</dt><dd>2.4 GHz; 50 Ω; 1 W incident; phase 0; peak exp(+jωt)</dd></dl>",
        );
        html += &geometry(s, None);
        html += &action("validate", "Validate physical model", blocked);
        html += &action(
            "scene-export",
            "Export exact HARP scene",
            blocked || scene::harp_scene(&project(s.model), state).is_err(),
        );
    } else if s.solver == "native" {
        html += &native::render(s, blocked);
        html += &sweep::render(s, blocked);
        html += &action(
            "play",
            if s.play_mode == "bend" {
                "Pause bend playback"
            } else {
                "Play 61 saved entries"
            },
            blocked
                || s.work()
                    .saved
                    .as_ref()
                    .is_none_or(|v| v["frames"].as_array().is_none_or(|a| a.len() != 31)),
        );
        html += &action(
            "phase-play",
            if s.play_mode == "phase" {
                "Pause phase animation"
            } else {
                "Animate recorded phase"
            },
            blocked || s.frame().is_none(),
        );
        html += &action(
            "previous",
            "Previous saved entry",
            blocked || d.position == 0,
        );
        html += &action("next", "Next saved entry", blocked || d.position == 60);
        html += &action("flat", "Return to flat", blocked);
        let _ = write!(
            html,
            "<label>Playback entry<input id=\"flexible-position\" data-flexible-input=\"position\" type=\"number\" min=\"0\" max=\"60\" value=\"{}\"></label><p>Entry {} / 61 · state {} · curvature {:.6} m⁻¹</p>",
            d.position,
            d.position + 1,
            state,
            q
        );
        html += &select(
            "field",
            "Field",
            &d.field,
            &[("e", "Electric E (V/m)"), ("h", "Magnetic H (A/m)")],
            blocked,
        );
        html += &select(
            "instantaneous",
            "Magnitude",
            if d.instantaneous { "true" } else { "false" },
            &[
                ("false", "Absolute RMS"),
                ("true", "Instantaneous at phase"),
            ],
            blocked,
        );
        for (key, label, on) in [
            ("show-fields", "Field samples", d.show_fields),
            ("show-mesh", "Mesh edges", d.show_mesh),
            ("show-currents", "Physical currents", d.show_currents),
        ] {
            html += &select(
                key,
                label,
                if on { "true" } else { "false" },
                &[("true", "Shown"), ("false", "Hidden")],
                blocked,
            );
        }
        if s.model == Model::Printed {
            html += &select(
                "current-layer",
                "Current layer",
                &d.current_layer,
                &[
                    ("conductor", "Conductor J (A/m)"),
                    ("electric", "Dielectric J (A/m)"),
                    ("magnetic", "Dielectric M (V/m)"),
                ],
                blocked,
            );
        }
        for (key, label, v) in [
            ("phase", "Phase (degrees)", d.phase),
            ("x-index", "Saved grid x index", s.x_index as f64),
            ("z-index", "Saved grid z index", s.z_index as f64),
        ] {
            let _ = write!(
                html,
                "<label>{label}<input id=\"flexible-{key}\" data-flexible-input=\"{key}\" type=\"number\" value=\"{v}\"></label>"
            );
        }
        if let (Some(f), Some(decoded)) = (s.frame(), s.decoded.as_deref()) {
            let _ = write!(
                html,
                "<section data-flexible-result=\"{}\" data-run=\"{}\" data-state=\"{state}\"><h2>Recorded native solution</h2><p>Run {} · solution {} · {}</p><dl><dt>Input impedance</dt><dd>{} Ω</dd><dt>S11</dt><dd>{}</dd><dt>Accepted / radiated</dt><dd>{} / {} W</dd></dl>",
                escape(f["solution_id"].as_str().unwrap_or("")),
                escape(f["run_id"].as_str().unwrap_or("")),
                escape(f["run_id"].as_str().unwrap_or("")),
                escape(f["solution_id"].as_str().unwrap_or("")),
                escape(
                    f["numerical_qualification"]
                        .as_str()
                        .unwrap_or("Recorded scoped qualification")
                ),
                escape(&f["port"]["impedance_ohm"].to_string()),
                escape(&f["port"]["s11"].to_string()),
                f["port"]["accepted_power_w"],
                f["port"]["radiated_power_w"]
            );
            html += &geometry(s, Some((decoded, f)));
            if let Ok(sample) = samples::field(f, decoded, s.x_index, s.z_index, d) {
                let _ = write!(
                    html,
                    "<h3>Exact saved field node</h3><pre data-flexible-sample=\"true\">{}</pre>",
                    escape(&serde_json::to_string_pretty(&sample).unwrap_or_default())
                );
            }
            html.push_str("</section>");
        } else {
            html += &geometry(s, None);
            html.push_str("<p>No saved native solution for this bend. Geometry shown is the physical draft; no fields or RF result are inferred.</p>");
        }
    }
    if s.pane == "simulation" && s.solver == "harp_v1" {
        html += &harp::render(s, blocked);
    }
    let reason = if s.solver == "native" {
        match s.native_catalog.as_ref().map(|(_,v)|v) {
            Some(v) if v["ready"]==true && v["model_availability"][s.model.key()]["ready"]==true =>
                "This runtime admits the selected integral-equation model. Calculation completion and each recorded state's numerical qualification remain separate.".to_string(),
            Some(_) => "This runtime has not admitted calculations for the selected physical model. Existing native results remain readable.".to_string(),
            None => "Check the native runtime to read its physical model admission. Existing native results remain readable without a connection.".to_string(),
        }
    } else {
        scene::harp_scene(&project(s.model),state).map(|_|"Exact flat printed scene is available for runtime admission. Source equivalence and mesh convergence remain unqualified; the HARP adapter does not emit the saved MoM field/current bundle.".into()).unwrap_or_else(|e|e)
    };
    let _ = write!(html, "<p class=\"notice\">{}</p>", escape(&reason));
    html += &action(
        "export",
        "Save project & fields",
        blocked || s.work().saved.is_none(),
    );
    html.push_str("<label>Saved Flexible project YAML<textarea id=\"flexible-document\" data-flexible-input=\"document\" spellcheck=\"false\">");
    html.push_str(&escape(document));
    html.push_str("</textarea></label>");
    html += &action(
        "import",
        "Open pasted project",
        blocked || document.trim().is_empty(),
    );
    html.push_str("</section>");
    html
}
fn projection(p: [f64; 3]) -> (f64, f64) {
    (
        350. + p[0] * 6500. - p[1] * 2200.,
        250. - p[2] * 6500. + p[1] * 1300.,
    )
}
fn geometry(s: &Session, recorded: Option<(&frame::Decoded, &Value)>) -> String {
    let mut html = String::from(
        "<svg viewBox=\"0 0 700 500\" role=\"img\" aria-label=\"Flexible physical geometry and saved samples\" style=\"width:100%;max-height:520px;background:#101c2e\">",
    );
    if let Some((d, f)) = recorded {
        let display = &s.work().display;
        if display.show_fields {
            let scale = number(
                &s.work().saved.as_ref().unwrap()["job"][if display.field == "e" {
                    "field_scale_v_per_m"
                } else {
                    "field_scale_a_per_m"
                }],
            )
            .unwrap_or(1.)
                * if display.instantaneous {
                    2.0_f64.sqrt()
                } else {
                    1.
                };
            for z in (0..129).step_by(4) {
                for x in (0..129).step_by(4) {
                    if let Ok(sample) = samples::field(f, d, x, z, display)
                        && sample["valid"] == true
                    {
                        let p = [
                            sample["position"][0].as_f64().unwrap_or(0.),
                            0.,
                            sample["position"][2].as_f64().unwrap_or(0.),
                        ];
                        let (a, b) = projection(p);
                        let m = sample["displayedMagnitude"].as_f64().unwrap_or(0.);
                        let hue = 240. * (1. - (m / scale).clamp(0., 1.));
                        let _ = write!(
                            html,
                            "<rect x=\"{a:.3}\" y=\"{b:.3}\" width=\"6\" height=\"6\" fill=\"hsl({hue:.2},85%,55%)\"/>"
                        );
                    }
                }
            }
        }
        let arity = if s.model == Model::Wire { 2 } else { 3 };
        let count = d.indices.len() / arity;
        let step = count.div_ceil(6000).max(1);
        let current = if display.show_currents {
            samples::currents(f, d, &display.current_layer).ok()
        } else {
            None
        };
        let magnitudes = current
            .as_ref()
            .map(|c| c.magnitudes(display.phase, display.instantaneous));
        let maximum = s.work().current_scales[match display.current_layer.as_str() {
            "electric" => 1,
            "magnetic" => 2,
            _ => 0,
        }] * if display.instantaneous {
            2.0_f64.sqrt()
        } else {
            1.
        };
        for t in (0..count).step_by(step) {
            let points = d.indices[arity * t..arity * t + arity]
                .iter()
                .map(|i| {
                    let i = *i as usize;
                    let (x, y) = projection([
                        d.vertices[3 * i],
                        d.vertices[3 * i + 1],
                        d.vertices[3 * i + 2],
                    ]);
                    format!("{x:.3},{y:.3}")
                })
                .collect::<Vec<_>>()
                .join(" ");
            let current_index = if arity == 2 {
                d.indices[2 * t] as usize
            } else {
                t
            };
            let color = if let (Some(c), Some(m)) = (&current, &magnitudes)
                && c.mask[current_index] == 1
                && maximum > 0.
            {
                format!(
                    "hsl({:.2},85%,55%)",
                    240. * (1. - (m[current_index] / maximum).clamp(0., 1.))
                )
            } else if arity == 2 {
                "#d9ad73".into()
            } else if d.regions[t] > 0 {
                "#d8a957".into()
            } else {
                "#35556b55".into()
            };
            let _ = write!(
                html,
                "<{} points=\"{}\" fill=\"{}\" stroke=\"{}\" stroke-width=\"{}\"/>",
                if arity == 2 { "polyline" } else { "polygon" },
                points,
                if arity == 2 { "none" } else { &color },
                if arity == 2 {
                    &color
                } else if display.show_mesh {
                    "#d9ad73"
                } else {
                    "none"
                },
                if arity == 2 { "2" } else { "0.6" }
            );
        }
        if let Some(c) = &current {
            let _ = write!(
                html,
                "<text x=\"12\" y=\"482\" fill=\"white\">Physical current {} · common saved-sequence scale {:.6e}</text>",
                c.units, maximum
            );
        }
    } else {
        let q = curvature(s.state()).unwrap_or(0.);
        let widths: Vec<f64> = if s.model == Model::Printed {
            vec![-0.006, 0.006, -0.001, 0.001]
        } else {
            vec![0.]
        };
        for v in widths {
            let span = if v == 0. {
                0.029
            } else if v.abs() > 0.001 {
                0.032
            } else {
                0.029
            };
            // Preserve the actual feed gap in either physical model. The
            // laminate edge stays continuous; conductive arms do not.
            let intervals = if v.abs() > 0.001 {
                vec![(-span, span)]
            } else {
                vec![(-span, -0.001), (0.001, span)]
            };
            for (start, end) in intervals {
                let points = (0..129)
                    .map(|i| {
                        let u = start + (end - start) * i as f64 / 128.;
                        let (x, y) = projection(bent_point(
                            u,
                            v,
                            if s.model == Model::Printed {
                                0.000125
                            } else {
                                0.
                            },
                            q,
                        ));
                        format!("{x:.3},{y:.3}")
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                let _ = write!(
                    html,
                    "<polyline points=\"{points}\" fill=\"none\" stroke=\"#d9ad73\" stroke-width=\"2\"/>"
                );
            }
        }
    }
    html.push_str("</svg>");
    html
}
