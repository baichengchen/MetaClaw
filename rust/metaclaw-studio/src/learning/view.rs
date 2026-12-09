//! Method, parameter and result presentation. The root browser owns all state;
//! this renders from the method id, SI inputs and an optional calculation.
use super::engine::{self, Circuit, Placement, Topology};
use super::registry::{self, FieldKind, Method};
use crate::view::escape;
use serde_json::Value;
use std::fmt::Write;

/// ECMAScript `Number.prototype.toString()` for finite and non-finite values.
pub fn js_number(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0.0 {
        return "0".into();
    }
    let sign = if x < 0.0 { "-" } else { "" };
    let e = format!("{:e}", x.abs());
    let (mantissa, exponent) = e.split_once('e').unwrap_or((&e, "0"));
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let k = digits.len() as i32;
    let n = exponent.parse::<i32>().unwrap_or(0) + 1;
    let body = if k <= n && n <= 21 {
        digits + &"0".repeat((n - k) as usize)
    } else if 0 < n && n <= 21 {
        format!("{}.{}", &digits[..n as usize], &digits[n as usize..])
    } else if -6 < n && n <= 0 {
        format!("0.{}{digits}", "0".repeat((-n) as usize))
    } else {
        let (first, rest) = digits.split_at(1);
        let dot = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        format!(
            "{first}{dot}e{}{}",
            if n > 0 { "+" } else { "-" },
            (n - 1).abs()
        )
    };
    format!("{sign}{body}")
}
/// The workbench `fmt`: six significant digits, shortest text.
pub fn fmt6(x: f64, unit: &str) -> String {
    let rounded = format!("{x:.5e}").parse::<f64>().unwrap_or(x);
    let text = js_number(if x.is_finite() { rounded } else { x });
    if unit.is_empty() {
        text
    } else {
        format!("{text} {unit}")
    }
}
fn component_scale(id: &str) -> (f64, &'static str) {
    if id.starts_with('C') {
        (1e-12, "pF")
    } else if id.starts_with('L') {
        (1e-9, "nH")
    } else {
        (1.0, "Ω")
    }
}

pub fn render(
    method_id: &str,
    input: &Value,
    result: Option<&Value>,
    error: Option<&str>,
) -> String {
    render_inner(method_id, input, result, error, None)
}
pub(super) fn render_workspace(state: &super::workspace::State, document: &str) -> String {
    let s = state.current();
    let mut h = render_inner(
        &state.selected,
        &s.draft.inputs,
        s.calculation.as_ref(),
        s.error.as_deref(),
        Some(s),
    );
    let mut controls = String::from(
        "<section aria-label=\"Saved method workspace\"><h3>Saved method work</h3><p>Each method keeps independent inputs, component edits and sweep settings. Saved drafts open without calculating. Exports remain analytical and unqualified.</p>",
    );
    if let Some(e) = &state.storage_error {
        controls.push_str(&format!(
            "<p role=\"alert\">Storage: {}. Existing saved work was not replaced.</p>",
            escape(e)
        ));
    }
    if let Some(e) = &state.notice {
        controls.push_str(&format!("<p role=\"status\">{}</p>", escape(e)));
    }
    for (action, label) in [
        ("learning-save", "Save locally"),
        ("learning-export-inputs", "Export exact inputs"),
        ("learning-export-result", "Export calculation"),
        ("learning-export-physical", "Export physical seed"),
        ("learning-export-workspace", "Export all method drafts"),
        ("learning-csv", "Export sweep CSV"),
    ] {
        controls.push_str(&format!(
            "<button data-action=\"{action}\">{label}</button>"
        ));
    }
    controls.push_str(&format!("<label>Portable method workspace / export<textarea id=\"learning-document\" data-learning-document spellcheck=\"false\">{}</textarea></label><button data-action=\"learning-import\">Open method workspace text</button></section>",escape(document)));
    if let Some(i) = h.rfind("</section>") {
        h.insert_str(i, &controls);
    }
    h
}
fn render_inner(
    method_id: &str,
    input: &Value,
    result: Option<&Value>,
    error: Option<&str>,
    slot: Option<&super::workspace::Slot>,
) -> String {
    let known = registry::find(method_id);
    let method = known.unwrap_or(&registry::registry()[0]);
    let mut h = format!(
        "<section class=\"learning\" aria-label=\"Executable RF lessons\" data-learning-method=\"{}\" data-learning-version=\"{}\"><header class=\"titlebar\"><div class=\"brand\">MetaHz <span>Learning Studio</span></div></header><p class=\"notice\">Calculate RF behavior using the equations below. Each method lists its assumptions and validity limits.</p>",
        escape(method.id),
        escape(method.version)
    );
    h.push_str("<label>Method <select id=\"learning-method\" aria-label=\"RF method selection\">");
    let mut category = "";
    for m in registry::registry() {
        if m.category != category {
            if !category.is_empty() {
                h.push_str("</optgroup>");
            }
            category = m.category;
            let _ = write!(h, "<optgroup label=\"{}\">", escape(category));
        }
        let _ = write!(
            h,
            "<option value=\"{}\"{}>{}</option>",
            escape(m.id),
            if known.is_some_and(|k| k.id == m.id) {
                " selected"
            } else {
                ""
            },
            escape(m.title)
        );
    }
    h.push_str("</optgroup></select></label>");
    if known.is_none() {
        let _ = write!(
            h,
            "<p role=\"alert\" class=\"notice error\">Unknown registered method {}. Showing {} inputs.</p>",
            escape(method_id),
            escape(method.title)
        );
    }
    let _ = write!(
        h,
        "<h2>{}</h2><p>{} · method {} · executable analytical · not physically qualified</p>",
        escape(method.title),
        escape(method.category),
        escape(method.version)
    );
    h.push_str(&editors(method, input, slot));
    h.push_str("<p><button data-action=\"learning-calculate\">Calculate</button></p>");
    let current = result.filter(|r| r.get("method_id").and_then(Value::as_str) == Some(method.id));
    if let Some(e) = error {
        let _ = write!(
            h,
            "<section role=\"alert\" class=\"notice error\" data-learning-error><strong>Current calculation unavailable</strong><p>{}</p><p>No current values are shown for these inputs.</p></section>",
            escape(e)
        );
    } else if let Some(c) = current {
        h.push_str(&outputs(method, c, slot));
    } else {
        h.push_str("<p class=\"notice\" data-learning-pending>Select Calculate to evaluate these inputs.</p>");
    }
    if let Some(slot) = slot {
        h.push_str(&workspace_editors(slot));
    }
    h.push_str(&limits(method, current));
    h.push_str("</section>");
    h
}

fn editors(method: &Method, input: &Value, slot: Option<&super::workspace::Slot>) -> String {
    let mut h = String::from(
        "<form class=\"learning-inputs\" aria-label=\"Method inputs\" onsubmit=\"return false\">",
    );
    for field in &method.inputs {
        let current = input
            .get(field.key)
            .cloned()
            .unwrap_or_else(|| field.initial());
        let _ = write!(h, "<label>{}", escape(field.label));
        match &field.kind {
            FieldKind::Choice { options, .. } => {
                let _ = write!(
                    h,
                    "<select data-learning-parameter=\"{}\" data-learning-kind=\"choice\" aria-label=\"{}\">",
                    escape(field.key),
                    escape(field.label)
                );
                for (id, label) in options {
                    let _ = write!(
                        h,
                        "<option value=\"{}\"{}>{}</option>",
                        escape(id),
                        if current.as_str() == Some(*id) {
                            " selected"
                        } else {
                            ""
                        },
                        escape(label)
                    );
                }
                h.push_str("</select>");
            }
            FieldKind::Number {
                display_scale,
                display_unit,
                nullable,
                ..
            } => {
                // Editors show display units; `parameter` converts edited text back to SI.
                let shown = if let Some(text) = slot.and_then(|s| s.draft.input_text.get(field.key))
                {
                    text.clone()
                } else {
                    match &current {
                        Value::Null => String::new(),
                        Value::Number(n) => n
                            .as_f64()
                            .map(|v| js_number(v / display_scale))
                            .unwrap_or_default(),
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    }
                };
                let _ = write!(
                    h,
                    "<span class=\"learning-input-unit\"><input type=\"text\" inputmode=\"decimal\" data-learning-parameter=\"{}\" data-learning-kind=\"number\" data-learning-scale=\"{}\" data-learning-unit=\"{}\"{} value=\"{}\" aria-label=\"{}\"><span>{}</span></span>",
                    escape(field.key),
                    js_number(*display_scale),
                    escape(field.unit),
                    if *nullable {
                        " data-learning-nullable=\"true\""
                    } else {
                        ""
                    },
                    escape(&shown),
                    escape(field.label),
                    escape(display_unit)
                );
            }
        }
        let _ = write!(
            h,
            "<small>{} · kernel unit {}</small></label>",
            escape(field.dimension),
            escape(field.unit)
        );
    }
    h.push_str("</form>");
    h
}

fn outputs(method: &Method, c: &Value, slot: Option<&super::workspace::Slot>) -> String {
    let mut h = String::from(
        "<section class=\"learning-output\" aria-label=\"Calculated outputs\" data-learning-result>",
    );
    let evidence = c["evidence_class"]
        .as_str()
        .unwrap_or("")
        .replace('_', " ")
        .to_lowercase();
    let _ = write!(
        h,
        "<dl class=\"learning-metrics\"><dt>Evidence class</dt><dd>{}</dd>",
        escape(&evidence)
    );
    let circuit = &c["circuit"];
    if circuit.is_object() {
        let f = |k: &str| circuit[k].as_f64().unwrap_or(f64::NAN);
        let parts = circuit["parts"].as_array().map_or(0, Vec::len);
        let _ = write!(
            h,
            "<dt>Source / actual load</dt><dd>{} / {} Ω</dd><dt>Explicit elements</dt><dd>{} · {} reference</dd>",
            escape(&fmt6(f("rs"), "")),
            escape(&fmt6(f("rl"), "")),
            parts,
            escape(&fmt6(f("fRefHz") / 1e9, "GHz"))
        );
    } else {
        let _ = write!(
            h,
            "<dt>Model</dt><dd>{}</dd>",
            escape(method.domain.first().copied().unwrap_or(""))
        );
    }
    h.push_str("</dl>");
    if circuit.is_object() {
        match registry::circuit_of(c) {
            Ok(Some(rc)) => h.push_str(&circuit_view(&rc, c, slot)),
            Ok(None) => {}
            Err(e) => {
                let _ = write!(
                    h,
                    "<p role=\"alert\" class=\"notice error\">Circuit view unavailable: {}</p>",
                    escape(&e)
                );
            }
        }
    }
    let _ = write!(
        h,
        "<h3>Calculated values</h3><div class=\"learning-values\" data-learning-values>{}</div><details{}><summary>Calculated outputs and check scope</summary><pre>{}</pre></details><details><summary>Intermediate values · normalized SI inputs</summary><div class=\"learning-values\">{}</div><pre>{}</pre></details></section>",
        tree(&c["result"]),
        if circuit.is_object() && method.id != "filter.lowpass-mask" {
            ""
        } else {
            " open"
        },
        escape(&crate::view::pretty(&c["result"])),
        tree(&c["intermediates"]),
        escape(&crate::view::pretty(
            &serde_json::json!({"inputs": c["inputs"], "intermediates": c["intermediates"]})
        ))
    );
    h
}

fn circuit_view(c: &Circuit, calculation: &Value, slot: Option<&super::workspace::Slot>) -> String {
    let mut h = String::from("<h3>Generated circuit</h3>");
    h.push_str(&schematic(c));
    let (lo, hi) = (c.f_ref / 10.0, c.f_ref * 10.0);
    if let Some(slot) = slot {
        if let Some(rows) = &slot.sweep_rows {
            h.push_str(&sweep_plot(rows));
        } else {
            h.push_str("<p data-learning-sweep-pending>Set an interval and select Calculate sweep for the current circuit.</p>");
        }
    } else {
        match engine::sweep(c, lo, hi, 321.0) {
            Ok(samples) => h.push_str(&response_plot(&samples)),
            Err(e) => {
                let _ = write!(
                    h,
                    "<p role=\"alert\" class=\"notice error\">Response sweep unavailable: {}</p>",
                    escape(&e)
                );
            }
        }
    }
    h.push_str("<table class=\"learning-components\"><caption>Circuit values in this revision</caption><thead><tr><th>Object</th><th>Placement / connection</th><th>Current value</th><th>Kernel value</th></tr></thead><tbody>");
    for s in &c.sections {
        for &i in &s.parts {
            let p = &c.parts[i];
            let (scale, unit) = component_scale(&p.id);
            let _ = write!(
                h,
                "<tr data-learning-component=\"{}\"><th scope=\"row\">{}</th><td>{}: {} / {}</td><td>{}</td><td>{} {}</td></tr>",
                escape(&p.id),
                escape(&p.id),
                escape(&s.id),
                s.placement.tag(),
                s.topology.tag(),
                escape(&fmt6(p.value / scale, unit)),
                js_number(p.value),
                p.kind.unit()
            );
        }
    }
    h.push_str("</tbody></table>");
    if c.parts.is_empty() {
        h.push_str("<p>Equal source and load: this synthesis uses a through circuit with no added elements.</p>");
    }
    let edits = calculation["component_values"]
        .as_object()
        .map_or(0, |m| m.len());
    let _ = write!(
        h,
        "<p class=\"notice\">{} explicit component edit(s) evaluated as the actual circuit. Component values are ideal lumped elements, not process geometry.</p>",
        edits
    );
    h
}

fn workspace_editors(s: &super::workspace::Slot) -> String {
    let mut h = String::from(
        "<section aria-label=\"Actual component edits\"><h3>Component values</h3><p>Values below are SI values applied to the actual circuit by Calculate. Changing topology can invalidate a retained component ID; it is never silently discarded.</p>",
    );
    let mut ids = std::collections::BTreeSet::new();
    for p in &s.parts {
        if let Some(id) = p["id"].as_str() {
            ids.insert(id.to_owned());
        }
    }
    ids.extend(s.draft.components.keys().cloned());
    for id in ids {
        let part = s.parts.iter().find(|p| p["id"] == id);
        let default = part
            .and_then(|p| p["value"].as_f64())
            .map(js_number)
            .unwrap_or_default();
        let unit = part
            .and_then(|p| p["kind"].as_str())
            .map(|k| match k {
                "C" => "F",
                "L" => "H",
                "R" => "ohm",
                _ => "SI",
            })
            .unwrap_or("SI");
        let value = s.draft.components.get(&id).unwrap_or(&default);
        let _ = write!(
            h,
            "<label>{} · {unit}<input data-learning-component-value=\"{}\" aria-label=\"{} value\" value=\"{}\" inputmode=\"decimal\"></label>",
            escape(&id),
            escape(&id),
            escape(&id),
            escape(value)
        );
    }
    h.push_str("<button data-action=\"learning-reset-components\">Reset component edits</button></section><section aria-label=\"Configured circuit sweep\"><h3>Frequency sweep</h3>");
    for (key, label, value) in [
        ("low", "Low frequency GHz", &s.draft.sweep_low_ghz),
        ("high", "High frequency GHz", &s.draft.sweep_high_ghz),
        ("count", "Sample count (2–4001)", &s.draft.sweep_count),
    ] {
        let _ = write!(
            h,
            "<label>{label}<input data-learning-sweep=\"{key}\" aria-label=\"{label}\" value=\"{}\" inputmode=\"decimal\"></label>",
            escape(value)
        );
    }
    h.push_str("<button data-action=\"learning-sweep\">Calculate sweep</button><p>Logarithmic spacing. A changed interval hides the old sweep; a changed input or component hides all current results.</p></section>");
    h
}

fn sweep_plot(rows: &Value) -> String {
    let Some(rows) = rows.as_array().filter(|v| v.len() >= 2) else {
        return "<p>No completed sweep.</p>".into();
    };
    let mut h = format!(
        "<section data-learning-sweep-result><h3>Configured circuit response</h3><svg class=\"rf-response\" viewBox=\"0 0 760 245\" role=\"img\" aria-label=\"Calculated configured frequency sweep\" data-sample-count=\"{}\">",
        rows.len()
    );
    for (key, class) in [
        ("reflectionDb", "reflection"),
        ("transmissionDb", "transmission"),
    ] {
        let mut path = String::new();
        for (i, row) in rows.iter().enumerate() {
            let x = 55. + i as f64 / (rows.len() - 1) as f64 * 680.;
            let y = 16. - row[key].as_f64().unwrap_or(-80.).clamp(-80., 0.) / 80. * 182.;
            let _ = write!(path, "{}{x:.3},{y:.3} ", if i == 0 { "M" } else { "L" });
        }
        let _ = write!(h, "<path class=\"{class}\" d=\"{path}\"/>");
    }
    let _ = write!(
        h,
        "<text x=\"55\" y=\"225\">{}–{} GHz · {} samples</text></svg><p>Blue S21; amber S11. Display clips below −80 dB; CSV retains exact values and blank values for undefined phase or exact-zero dB.</p></section>",
        fmt6(rows[0]["fHz"].as_f64().unwrap() / 1e9, ""),
        fmt6(rows[rows.len() - 1]["fHz"].as_f64().unwrap() / 1e9, ""),
        rows.len()
    );
    h
}

fn schematic(c: &Circuit) -> String {
    let width = 660.max(220 + c.sections.len() * 170);
    let (y, ground) = (85usize, 260usize);
    let mut cursor = 140usize;
    let mut body = String::new();
    let element = |id: &str, kind: engine::Kind, value: f64, x: usize, y: usize, vertical: bool| {
        let symbol = match kind {
            engine::Kind::R => "M-28 0H-21L-17 -8L-10 8L-3 -8L4 8L11 -8L18 8L22 0H28",
            engine::Kind::C => "M-28 0H-5 M-5 -11V11 M5 -11V11 M5 0H28",
            engine::Kind::L => {
                "M-28 0H-20 C-20 -16,-10 -16,-10 0 C-10 -16,0 -16,0 0 C0 -16,10 -16,10 0 C10 -16,20 -16,20 0 H28"
            }
        };
        let (scale, unit) = component_scale(id);
        let label = fmt6(value / scale, unit);
        let (tx, ty, ty2, anchor) = if vertical {
            (x + 20, y - 3, y + 13, "start")
        } else {
            (x, y - 27, y + 33, "middle")
        };
        format!(
            "<g class=\"rf-part\" data-learning-part=\"{}\" aria-label=\"{} {}\"><g transform=\"translate({x} {y}){}\"><path d=\"{symbol}\"/></g><text x=\"{tx}\" y=\"{ty}\" text-anchor=\"{anchor}\">{}</text><text class=\"rf-part-value\" x=\"{tx}\" y=\"{ty2}\" text-anchor=\"{anchor}\">{}</text></g>",
            escape(id),
            escape(id),
            escape(&label),
            if vertical { " rotate(90)" } else { "" },
            escape(id),
            escape(&label)
        )
    };
    for s in &c.sections {
        let x = cursor;
        cursor += 170;
        let p: Vec<_> = s.parts.iter().map(|&i| &c.parts[i]).collect();
        let e = |k: usize, px: usize, py: usize, v: bool| {
            element(&p[k].id, p[k].kind, p[k].value, px, py, v)
        };
        if s.placement == Placement::Series {
            if s.topology == Topology::Parallel {
                let _ = write!(
                    body,
                    "<path d=\"M{x} {y}V{}H{} M{} {}H{}V{}H{} M{} {}H{x}V{y}\"/>{}{}",
                    y - 40,
                    x + 57,
                    x + 113,
                    y - 40,
                    x + 170,
                    y + 55,
                    x + 113,
                    x + 57,
                    y + 55,
                    e(0, x + 85, y - 40, false),
                    e(1, x + 85, y + 55, false)
                );
            } else if p.len() == 2 {
                let _ = write!(
                    body,
                    "<path d=\"M{x} {y}H{} M{} {y}H{} M{} {y}H{}\"/>{}{}",
                    x + 15,
                    x + 71,
                    x + 99,
                    x + 155,
                    x + 170,
                    e(0, x + 43, y, false),
                    e(1, x + 127, y, false)
                );
            } else {
                let _ = write!(
                    body,
                    "<path d=\"M{x} {y}H{} M{} {y}H{}\"/>{}",
                    x + 57,
                    x + 113,
                    x + 170,
                    e(0, x + 85, y, false)
                );
            }
        } else {
            let (center, top) = (x + 60, 150usize);
            let _ = write!(
                body,
                "<path d=\"M{x} {y}H{}\"/><circle cx=\"{center}\" cy=\"{y}\" r=\"3\"/>",
                x + 170
            );
            if s.topology == Topology::Parallel {
                let _ = write!(
                    body,
                    "<path d=\"M{center} {y}V115H{} V{} M{center} 115H{}V{} M{} {}V{ground} M{} {}V{ground}\"/>{}{}",
                    center + 45,
                    top - 28,
                    center - 45,
                    top - 28,
                    center - 45,
                    top + 28,
                    center + 45,
                    top + 28,
                    e(0, center - 45, top, true),
                    e(1, center + 45, top, true)
                );
            } else if p.len() == 2 {
                let _ = write!(
                    body,
                    "<path d=\"M{center} {y}V{} M{center} {}V{} M{center} {}V{ground}\"/>{}{}",
                    top - 28,
                    top + 28,
                    top + 42,
                    top + 98,
                    e(0, center, top, true),
                    e(1, center, top + 70, true)
                );
            } else {
                let _ = write!(
                    body,
                    "<path d=\"M{center} {y}V{} M{center} {}V{ground}\"/>{}",
                    top - 28,
                    top + 28,
                    e(0, center, top, true)
                );
            }
        }
    }
    let end = cursor + 35;
    format!(
        "<div class=\"rf-schematic-scroll\"><svg class=\"rf-schematic\" viewBox=\"0 0 {width} 310\" role=\"img\" aria-label=\"Explicit circuit; shared lower conductor is circuit return, not process geometry\"><path d=\"M35 110V{y}H65 M105 {y}H140 M{cursor} {y}H{end}V145 M{end} 180V{ground}H35V160\"/><circle cx=\"35\" cy=\"135\" r=\"25\"/><text x=\"35\" y=\"141\" text-anchor=\"middle\">AC</text><rect x=\"65\" y=\"76\" width=\"40\" height=\"18\"/><text x=\"85\" y=\"52\" text-anchor=\"middle\">Rs {}</text>{body}<rect x=\"{}\" y=\"145\" width=\"18\" height=\"35\"/><text x=\"{}\" y=\"167\">Rl</text><text x=\"{end}\" y=\"289\" text-anchor=\"middle\">{}</text><text x=\"35\" y=\"287\">0 · return</text><text x=\"140\" y=\"25\">IN</text><text x=\"{end}\" y=\"25\">OUT</text></svg></div>",
        escape(&fmt6(c.rs, "Ω")),
        end - 9,
        end + 15,
        escape(&fmt6(c.rl, "Ω"))
    )
}

fn response_plot(samples: &[(f64, engine::Response)]) -> String {
    let (left, top, plot_w, plot_h, floor) = (55.0, 16.0, 680.0, 182.0, -80.0);
    let n = samples.len().max(2) - 1;
    let x = |i: usize| left + i as f64 / n as f64 * plot_w;
    let yy = |db: Option<f64>| top + (0.0 - db.unwrap_or(floor).clamp(floor, 0.0)) / 80.0 * plot_h;
    let path = |pick: &dyn Fn(&engine::Response) -> Option<f64>| {
        samples
            .iter()
            .enumerate()
            .map(|(i, (_, r))| {
                format!(
                    "{}{:.2},{:.2}",
                    if i == 0 { "M" } else { "L" },
                    x(i),
                    yy(pick(r))
                )
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut h = String::from(
        "<h3>Loaded circuit response</h3><svg class=\"rf-response\" viewBox=\"0 0 760 240\" role=\"img\" aria-label=\"Analytical circuit response: S21 and S11 from fRef/10 to 10 fRef\">",
    );
    for v in [0.0, -20.0, -40.0, -60.0, -80.0] {
        let _ = write!(
            h,
            "<g><line x1=\"{left}\" y1=\"{:.2}\" x2=\"{}\" y2=\"{:.2}\"/><text x=\"{}\" y=\"{:.2}\" text-anchor=\"end\">{} dB</text></g>",
            yy(Some(v)),
            left + plot_w,
            yy(Some(v)),
            left - 8.0,
            yy(Some(v)) + 4.0,
            js_number(v)
        );
    }
    for fr in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let i = (fr * n as f64).round() as usize;
        let _ = write!(
            h,
            "<text x=\"{:.2}\" y=\"222\" text-anchor=\"middle\">{}</text>",
            x(i),
            escape(&fmt6(samples[i].0 / 1e9, "GHz"))
        );
    }
    let _ = write!(
        h,
        "<path class=\"reflection\" d=\"{}\"/><path class=\"transmission\" d=\"{}\"/></svg><p class=\"rf-legend\">Blue: S21 · Amber: S11 · display floor −80 dB; exact zeros retained in data</p>",
        path(&|r: &engine::Response| r.reflection_db),
        path(&|r: &engine::Response| r.transmission_db)
    );
    if let Some((f, r)) = samples.get(n / 2) {
        let _ = write!(
            h,
            "<p class=\"rf-sample\" data-learning-sample=\"{}\"><strong>{}</strong> · S21 {} · Phase {} · Loss fraction {}</p>",
            js_number(*f),
            escape(&fmt6(f / 1e9, "GHz")),
            r.transmission_db
                .map_or("−∞ dB (exact zero)".into(), |v| escape(&fmt6(v, "dB"))),
            r.phase_rad
                .map_or("undefined at zero transmission".into(), |v| escape(&fmt6(
                    v, "rad"
                ))),
            escape(&fmt6(r.loss_fraction, ""))
        );
    }
    h
}

/// Structured, escaped result tree: complex values as a ± jb, exact numbers.
fn tree(v: &Value) -> String {
    match v {
        Value::Null => "<span class=\"learning-null\">null</span>".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.as_f64().map(js_number).unwrap_or_default(),
        Value::String(s) => escape(s),
        Value::Array(a) if a.iter().all(|x| !x.is_object() && !x.is_array()) => {
            a.iter().map(tree).collect::<Vec<_>>().join(", ")
        }
        Value::Array(a) => {
            let mut h = String::from("<ol>");
            for x in a {
                let _ = write!(h, "<li>{}</li>", tree(x));
            }
            h + "</ol>"
        }
        Value::Object(o) => {
            if o.len() == 2
                && let (Some(re), Some(im)) = (
                    o.get("re").and_then(Value::as_f64),
                    o.get("im").and_then(Value::as_f64),
                )
            {
                let sign = if im < 0.0 || (im == 0.0 && im.is_sign_negative()) {
                    "−"
                } else {
                    "+"
                };
                return format!("{} {sign} j{}", js_number(re), js_number(im.abs()));
            }
            let mut h = String::from("<dl>");
            for (k, x) in o {
                let _ = write!(h, "<dt>{}</dt><dd>{}</dd>", escape(k), tree(x));
            }
            h + "</dl>"
        }
    }
}

fn limits(method: &Method, current: Option<&Value>) -> String {
    let mut h = String::from(
        "<section class=\"learning-equations\" aria-label=\"Equations, sources and assumptions\"><h3>Method, derivation and limits</h3><ul data-learning-limits>",
    );
    for line in &method.domain {
        let _ = write!(h, "<li>{}</li>", escape(line));
    }
    h.push_str("</ul>");
    if let Some(list) = current.and_then(|c| c["circuit"]["limitations"].as_array()) {
        h.push_str("<h4>Generated circuit limitations</h4><ul>");
        for l in list {
            let _ = write!(h, "<li>{}</li>", escape(l.as_str().unwrap_or("")));
        }
        h.push_str("</ul>");
    }
    for e in &method.equations {
        let _ = write!(
            h,
            "<details data-learning-equation=\"{}\"><summary>{}</summary><p class=\"rf-equation\">{}</p><a href=\"{}\" target=\"_blank\" rel=\"noreferrer\">{}</a></details>",
            escape(e.id),
            escape(e.id),
            escape(e.text),
            escape(e.source.url),
            escape(e.source.title)
        );
    }
    h.push_str("<p class=\"notice\">Sources identify the analytical method. They do not qualify a process device or the 60 GHz transmitter.</p></section>");
    h
}
