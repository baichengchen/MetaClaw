//! Read-only original DC, complex two-port and nonlinear result presentation.
use super::{Session, rows, text};
use crate::view::escape;
use serde_json::Value;
use std::fmt::Write;
fn number(v: &Value) -> String {
    v.as_f64()
        .map(|n| {
            if n == 0. {
                "0".into()
            } else if n.abs() < 0.001 || n.abs() >= 1e6 {
                format!("{n:.6e}")
            } else {
                format!("{n:.7}")
            }
        })
        .unwrap_or_else(|| {
            if v.is_null() {
                "Unavailable".into()
            } else {
                escape(&v.to_string())
            }
        })
}
fn values(out: &mut String, v: &Value, prefix: &str, depth: usize) {
    if depth > 6 {
        let _ = write!(
            out,
            "<dt>{}</dt><dd>Complete data retained in result export.</dd>",
            escape(prefix)
        );
        return;
    }
    match v {
        Value::Object(map) => {
            for (k, x) in map {
                values(
                    out,
                    x,
                    &if prefix.is_empty() {
                        k.clone()
                    } else {
                        format!("{prefix}.{k}")
                    },
                    depth + 1,
                );
            }
        }
        Value::Array(a) if a.len() <= 32 => {
            for (i, x) in a.iter().enumerate() {
                values(out, x, &format!("{prefix}[{i}]"), depth + 1);
            }
        }
        Value::Array(a) => {
            let _ = write!(
                out,
                "<dt>{}</dt><dd>{} recorded samples; complete data in result export.</dd>",
                escape(prefix),
                a.len()
            );
        }
        _ => {
            let _ = write!(
                out,
                "<dt>{}</dt><dd>{}</dd>",
                escape(prefix),
                if let Some(s) = v.as_str() {
                    escape(s)
                } else {
                    number(v)
                }
            );
        }
    }
}
fn details(title: &str, v: &Value, open: bool) -> String {
    let mut h = format!(
        "<details {}><summary>{}</summary><dl>",
        if open { "open" } else { "" },
        escape(title)
    );
    values(&mut h, v, "", 0);
    h.push_str("</dl></details>");
    h
}
pub fn render(s: &Session) -> String {
    let Some(r) = &s.remote.result else {
        return "<p>No admitted recorded amplifier result.</p>".into();
    };
    let signal = &r["small_signal"];
    let fs = rows(signal, "frequencies_Hz");
    let gs = rows(signal, "s21_gain_dB");
    let finite = gs.iter().filter_map(Value::as_f64).collect::<Vec<_>>();
    let first = fs[0].as_f64().unwrap();
    let last = fs.last().unwrap().as_f64().unwrap();
    let low = finite.iter().copied().fold(f64::INFINITY, f64::min);
    let high = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut curve = String::new();
    let mut previous = false;
    for (f, g) in fs.iter().zip(gs) {
        if let Some(g) = g.as_f64() {
            let _ = write!(
                curve,
                "{}{},{} ",
                if previous { 'L' } else { 'M' },
                55. + (f.as_f64().unwrap() - first) / (last - first).max(1.) * 780.,
                150. - (g - low) / (high - low).max(1e-12) * 105.
            );
            previous = true;
        } else {
            previous = false;
        }
    }
    let mut h = format!(
        "<section data-amplifier-result=\"{}\" data-input-id=\"{}\"><h2>Recorded circuit result</h2><p>Run <code>{}</code> · input <code>{}</code> · generating revision {} · {} · {} {}</p><p>The recorded geometry and results use this exact input. The editable source draft is retained separately. Circuit results do not establish extracted layout, E/H or fabrication readiness.</p>",
        escape(text(&r["run_id"])),
        escape(text(&r["input_id"])),
        escape(text(&r["run_id"])),
        escape(text(&r["input_id"])),
        r["project"]["revision"],
        escape(text(&r["created_at"])),
        escape(text(&r["solver"]["engine"])),
        escape(text(&r["solver"]["version"]))
    );
    if !finite.is_empty() {
        let _ = write!(
            h,
            "<svg viewBox=\"0 0 900 192\" role=\"img\" aria-label=\"Recorded matched S21 gain over frequency\"><path d=\"M55 35V150H835\" fill=\"none\" stroke=\"#879b9e\"/><path data-s21-curve=\"true\" d=\"{curve}\" fill=\"none\" stroke=\"#087b80\" stroke-width=\"2\"/><text x=\"55\" y=\"170\">{:.3}</text><text x=\"780\" y=\"170\">{:.3}</text><text x=\"270\" y=\"188\">Frequency [GHz] · matched S21 gain [dB]</text></svg>",
            first / 1e9,
            last / 1e9
        );
    }
    h.push_str("<details><summary>Complete complex two-port response · 50 Ω / 50 Ω</summary><table><thead><tr><th>GHz</th><th>S11 re / im</th><th>S21 re / im</th><th>S12 re / im</th><th>S22 re / im</th><th>S21 dB</th><th>K</th><th>|Δ|</th><th>Local stability</th></tr></thead><tbody>");
    for (i, f) in fs.iter().enumerate() {
        let _ = write!(
            h,
            "<tr data-amplifier-frequency-hz=\"{}\"><th>{:.6}</th>",
            f,
            f.as_f64().unwrap() / 1e9
        );
        for (a, b) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let z = &signal["s_matrix"][i][a][b];
            let _ = write!(
                h,
                "<td data-complex=\"{},{}\">{} / {}</td>",
                z["re"],
                z["im"],
                number(&z["re"]),
                number(&z["im"])
            );
        }
        for k in ["s21_gain_dB", "k_factor", "delta_magnitude"] {
            let _ = write!(h, "<td>{}</td>", number(&signal[k][i]));
        }
        h.push_str(&format!(
            "<td>{}</td></tr>",
            match signal["unconditionally_stable"][i].as_bool() {
                Some(true) => "Satisfied at this sample",
                Some(false) => "Not satisfied at this sample",
                None => "Undefined",
            }
        ));
    }
    h.push_str("</tbody></table></details><p>Matched S21 and frequency-local linearized stability do not establish compression, large-signal gain or absence of all oscillation modes.</p>");
    h.push_str(&details(
        "Operating point: four-terminal devices, node voltages and supply powers",
        &r["dc"],
        false,
    ));
    h.push_str(&details(
        "Driven carrier and compact-model limits",
        &signal["carrier"],
        false,
    ));
    if r["nonlinear"].is_object() {
        h.push_str("<h3>Recorded nonlinear power sweep</h3><table><thead><tr><th>Available dBm</th><th>Output fundamental W</th><th>Transducer dB</th><th>Operating dB</th><th>Efficiency</th><th>PAE</th><th>Performance valid</th></tr></thead><tbody>");
        for p in rows(&r["nonlinear"], "points") {
            h.push_str("<tr data-amplifier-power-point=\"true\">");
            for k in [
                "available_source_power_dBm",
                "output_fundamental_W",
                "transducer_gain_dB",
                "operating_gain_dB",
                "fundamental_efficiency",
                "fundamental_PAE",
                "performance_valid",
            ] {
                let _ = write!(h, "<td>{}</td>", number(&p[k]));
            }
            h.push_str("</tr>");
        }
        h.push_str("</tbody></table>");
        h.push_str(&details(
            "Five harmonics, device extrema, settling, validity and compression",
            &r["nonlinear"],
            false,
        ));
    }
    h.push_str(&details(
        "Recorded validation and limitations",
        &r["validation"],
        true,
    ));
    h.push_str(&details(
        "Electrical and physical coverage",
        &r["coverage"],
        true,
    ));
    h.push_str("<button data-action=\"amplifier-export-result\">Export recorded result</button><button data-action=\"amplifier-export-recorded-input\">Export recorded input</button></section>");
    h
}
