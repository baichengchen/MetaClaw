//! SVG views of returned candidate data (original Filter Studio charts). Each plot
//! draws only the arrays of the one candidate it names in `data-filter-candidate`,
//! against the mask of the specification that candidate was computed for.
use super::analysis::{self as a, Flow, Layout, PhasorSum};
use crate::view::escape;
use serde_json::Value;
use std::fmt::Write;

const S21: &str = "#187465";
const S11: &str = "#b0643a";
const GD: &str = "#5a55a8";
const BAD: &str = "#c43d2f";
const INK: &str = "#1c3430";
const GRID: &str = "#dce3e9";
const TICK: &str = "#526b80";

/// Exact inputs a plot belongs to (canonical keys of the candidate's spec and design).
pub struct Binding<'a> {
    pub candidate: &'a str,
    pub spec: &'a str,
    pub design: &'a str,
}
impl Binding<'_> {
    fn attributes(&self) -> String {
        format!(
            "data-filter-candidate=\"{}\" data-filter-spec=\"{}\" data-filter-design=\"{}\"",
            escape(self.candidate),
            escape(self.spec),
            escape(self.design)
        )
    }
}

fn nice_step(raw: f64) -> f64 {
    let power = 10f64.powf(raw.max(1e-9).log10().floor());
    let unit = raw / power;
    (if unit <= 1.0 {
        1.0
    } else if unit <= 2.0 {
        2.0
    } else if unit <= 5.0 {
        5.0
    } else {
        10.0
    }) * power
}
fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}
/// Path through finite samples only; a missing sample breaks the line.
fn polyline(xs: &[f64], ys: &[f64], x: &dyn Fn(f64) -> f64, y: &dyn Fn(f64) -> f64, lo: f64, hi: f64) -> String {
    let mut d = String::new();
    let mut drawing = false;
    for (i, &v) in ys.iter().enumerate() {
        let Some(&xv) = xs.get(i) else {
            break;
        };
        if !v.is_finite() || !xv.is_finite() {
            drawing = false;
            continue;
        }
        let _ = write!(d, "{}{:.2} {:.2} ", if drawing { "L" } else { "M" }, x(xv), y(v.max(lo).min(hi)));
        drawing = true;
    }
    d
}

/// S21/S11 (or group delay) of one candidate with the mask it was evaluated against
/// (original `ResponseChart`); `marker` is the inspected sample.
pub fn response(c: &Value, mask: &Value, marker: Option<usize>, delay: bool, keys: &Binding) -> String {
    let (w, h, left, right, top, bottom) = (760.0, 320.0, 50.0, 16.0, 16.0, 40.0);
    let f = a::floats(&c["frequencies_hz"]);
    if f.len() < 2 {
        return "<p>This candidate has no sampled response.</p>".into();
    }
    let (f0, f1) = (f[0], f[f.len() - 1]);
    let (s21, s11, gd) = (a::floats(&c["s21_db"]), a::floats(&c["s11_db"]), a::floats(&c["group_delay_ns"]));
    let check = a::check_mask(c, mask);
    let robust = a::summary(c);
    let spans = a::violation_spans(&f, &check.violations);
    fn finite(v: &[f64]) -> Vec<f64> {
        v.iter().copied().filter(|x| x.is_finite()).collect()
    }
    let passbands = mask["passbands"].as_array().cloned().unwrap_or_default();
    let stopbands = mask["stopbands"].as_array().cloned().unwrap_or_default();
    let (y0, y1) = if delay {
        let v = finite(&gd);
        let lo = v.iter().copied().fold(0.0f64, f64::min);
        let hi = v.iter().copied().fold(1e-3f64, f64::max);
        (lo, hi + (hi - lo) * 0.08)
    } else {
        let mut limits: Vec<f64> =
            passbands.iter().flat_map(|b| [b["min_s21_db"].as_f64(), b["max_s11_db"].as_f64()]).flatten().collect();
        limits.extend(stopbands.iter().filter_map(|b| b["max_s21_db"].as_f64()));
        let curves: Vec<f64> = finite(&s21).into_iter().chain(finite(&s11)).collect();
        let lowest = curves.iter().chain(limits.iter()).copied().fold(f64::INFINITY, f64::min);
        let lowest = if lowest.is_finite() { lowest } else { -60.0 };
        let floor = (lowest / 10.0).floor() * 10.0 - if lowest % 10.0 == 0.0 { 10.0 } else { 0.0 };
        let highest = curves.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (floor.max(-120.0), if highest.is_finite() { ((highest / 5.0).ceil() * 5.0).max(0.0) } else { 0.0 })
    };
    let (iw, ih) = (w - left - right, h - top - bottom);
    let x = |hz: f64| left + (hz - f0) / (f1 - f0).max(1.0) * iw;
    let y = |v: f64| top + (y1 - v) / (y1 - y0).max(1e-12) * ih;
    let label = if delay { "Group delay versus frequency" } else { "S21 and S11 in dB versus frequency with the filter mask" };
    let mut s = format!(
        "<svg viewBox=\"0 0 760 320\" role=\"img\" aria-label=\"{label}\" data-filter-plot=\"response\" {} data-filter-samples=\"{}\" style=\"width:100%;max-width:1050px;display:block;background:#fff\"><defs><clipPath id=\"filter-response-clip\"><rect x=\"{left}\" y=\"{top}\" width=\"{iw}\" height=\"{ih}\"/></clipPath></defs><g clip-path=\"url(#filter-response-clip)\">",
        keys.attributes(),
        f.len()
    );
    for (bands, color) in [(&passbands, S21), (&stopbands, S11)] {
        for b in bands.iter() {
            let (sx, ex) = (x(number(&b["start_hz"])), x(number(&b["stop_hz"])));
            let _ = write!(
                s,
                "<rect x=\"{sx:.2}\" y=\"{top}\" width=\"{:.2}\" height=\"{ih}\" fill=\"{color}\" fill-opacity=\".08\"/>",
                (ex - sx).max(0.0)
            );
        }
    }
    for (start, stop) in &spans {
        let sx = x(*start);
        let _ = write!(
            s,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"6\" fill=\"{BAD}\"><title>Mask violation</title></rect>",
            sx - 1.5,
            top + ih - 6.0,
            (x(*stop) - sx + 3.0).max(3.0)
        );
    }
    s.push_str("</g>");
    let step = if delay { nice_step((y1 - y0) / 5.0) } else { 10.0 };
    let mut tick = (y0 / step).ceil() * step;
    let mut guard = 0;
    while tick <= y1 + 1e-9 && guard < 64 {
        let value = if tick.abs() < 1e-12 { 0.0 } else { tick };
        let text = if delay { format!("{:.*}", if step < 1.0 { 2 } else { 1 }, value) } else { format!("{value}") };
        let ty = y(value);
        let _ = write!(
            s,
            "<line x1=\"{left}\" x2=\"{:.2}\" y1=\"{ty:.2}\" y2=\"{ty:.2}\" stroke=\"{GRID}\"/><text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\" font-size=\"11\" fill=\"{TICK}\">{text}</text>",
            w - right,
            left - 7.0,
            ty + 4.0
        );
        tick += step;
        guard += 1;
    }
    for i in 0..6 {
        let hz = f0 + (f1 - f0) * i as f64 / 5.0;
        let tx = x(hz);
        let _ = write!(
            s,
            "<line x1=\"{tx:.2}\" x2=\"{tx:.2}\" y1=\"{top}\" y2=\"{:.2}\" stroke=\"{GRID}\"/><text x=\"{tx:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"11\" fill=\"{TICK}\">{}</text>",
            top + ih,
            h - 20.0,
            a::ghz(hz, 3)
        );
    }
    s.push_str("<g clip-path=\"url(#filter-response-clip)\">");
    if !delay {
        for (i, b) in passbands.iter().enumerate() {
            let (sx, ex) = (x(number(&b["start_hz"])), x(number(&b["stop_hz"])));
            for (key, color, relation) in [("min_s21_db", S21, "S21 ≥"), ("max_s11_db", S11, "S11 ≤")] {
                let v = number(&b[key]);
                let _ = write!(
                    s,
                    "<line x1=\"{sx:.2}\" x2=\"{ex:.2}\" y1=\"{:.2}\" y2=\"{:.2}\" stroke=\"{color}\" stroke-width=\"1.5\" stroke-dasharray=\"6 4\"><title>Passband {}: {relation} {} dB</title></line>",
                    y(v),
                    y(v),
                    i + 1,
                    a::trimmed(v, 3)
                );
            }
        }
        for (i, b) in stopbands.iter().enumerate() {
            let (sx, ex, v) = (x(number(&b["start_hz"])), x(number(&b["stop_hz"])), number(&b["max_s21_db"]));
            let _ = write!(
                s,
                "<line x1=\"{sx:.2}\" x2=\"{ex:.2}\" y1=\"{:.2}\" y2=\"{:.2}\" stroke=\"{S11}\" stroke-width=\"1.8\" stroke-dasharray=\"2 3\"><title>Stopband {}: S21 ≤ {} dB</title></line>",
                y(v),
                y(v),
                i + 1,
                a::trimmed(v, 3)
            );
        }
    }
    if delay {
        let _ = write!(
            s,
            "<path data-filter-curve=\"group_delay\" d=\"{}\" fill=\"none\" stroke=\"{GD}\" stroke-width=\"2.2\"/>",
            polyline(&f, &gd, &x, &y, y0, y1)
        );
    } else {
        let _ = write!(
            s,
            "<path data-filter-curve=\"s11\" d=\"{}\" fill=\"none\" stroke=\"{S11}\" stroke-width=\"2\"/><path data-filter-curve=\"s21\" d=\"{}\" fill=\"none\" stroke=\"{S21}\" stroke-width=\"2.4\"/>",
            polyline(&f, &s11, &x, &y, y0, y1),
            polyline(&f, &s21, &x, &y, y0, y1)
        );
        // Only nominal S-parameter rows sit on these curves; corner and other rows are listed elsewhere.
        for v in c["violations"].as_array().into_iter().flatten() {
            if v.get("corner").is_some() || !matches!(a::text(&v["kind"]), "passband_s21" | "passband_s11" | "stopband_s21") {
                continue;
            }
            let (fv, value) = (number(&v["frequency_hz"]), number(&v["value_db"]));
            if !fv.is_finite() || !value.is_finite() {
                continue;
            }
            let _ = write!(
                s,
                "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"4\" fill=\"none\" stroke=\"{BAD}\" stroke-width=\"2\"><title>{} · {}: {:.2} dB vs limit {:.2} dB at {} GHz</title></circle>",
                x(fv),
                y(value.max(y0).min(y1)),
                escape(a::text(&v["band"])),
                escape(a::text(&v["kind"])),
                value,
                number(&v["limit_db"]),
                a::ghz(fv, 4)
            );
        }
    }
    s.push_str("</g>");
    if !delay {
        for hz in a::floats(&c["metrics"]["transmission_zeros_hz"]) {
            if !(hz >= f0 && hz <= f1) {
                continue;
            }
            let (zx, zy) = (x(hz), top + ih);
            let _ = write!(
                s,
                "<path d=\"M{:.2} {:.2} L{:.2} {:.2} L{zx:.2} {:.2} Z\" fill=\"{S21}\"><title>Transmission zero near {} GHz</title></path>",
                zx - 5.0,
                zy + 9.0,
                zx + 5.0,
                zy + 9.0,
                zy + 2.0,
                a::ghz(hz, 4)
            );
        }
    }
    if let Some(i) = marker.filter(|i| *i < f.len()) {
        let mx = x(f[i]);
        let readout = if delay {
            format!("{} GHz · {} ns", a::ghz(f[i], 4), a::fmt(gd.get(i).copied(), 3, ""))
        } else {
            format!(
                "{} GHz · S21 {} dB · S11 {} dB",
                a::ghz(f[i], 4),
                a::fmt(s21.get(i).copied(), 2, ""),
                a::fmt(s11.get(i).copied(), 2, "")
            )
        };
        let anchor = if mx > w - 190.0 { "end" } else { "start" };
        let _ = write!(
            s,
            "<g pointer-events=\"none\" data-filter-marker=\"{i}\"><line x1=\"{mx:.2}\" x2=\"{mx:.2}\" y1=\"{top}\" y2=\"{:.2}\" stroke=\"{INK}\" stroke-opacity=\".45\"/><text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"{anchor}\" font-size=\"12\" fill=\"{INK}\">{readout}</text></g>",
            top + ih,
            (mx + 6.0).min(w - right - 4.0),
            top + 12.0
        );
    }
    let _ = write!(
        s,
        "<text x=\"14\" y=\"{:.2}\" transform=\"rotate(-90 14 {:.2})\" text-anchor=\"middle\" font-size=\"12\" fill=\"{TICK}\">{}</text><text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"12\" fill=\"{TICK}\">Frequency (GHz) · inspect phasors with the slider</text></svg>",
        top + ih / 2.0,
        top + ih / 2.0,
        if delay { "Group delay (ns)" } else { "dB" },
        left + iw / 2.0,
        h - 3.0
    );
    let legend = if delay {
        format!("<span style=\"color:{GD}\">■</span> Group delay (ns)")
    } else {
        format!("<span style=\"color:{S21}\">■</span> S21 <span style=\"color:{S11}\">■</span> S11")
    };
    let _ = write!(
        s,
        "<p class=\"property-note\">{legend} · shaded: passbands (green) and stopbands (amber) · <span style=\"color:{BAD}\">■</span> mask violation</p><p class=\"property-note\" data-filter-check=\"{}\">{}{} · reported nominal margin {}{} · {} samples, {}–{} GHz{}</p>",
        check.met,
        if check.met {
            "Every sampled mask point of this nominal response passes.".to_string()
        } else {
            format!(
                "{} sampled mask point{} of this nominal response fail",
                check.violations.len(),
                if check.violations.len() == 1 { "" } else { "s" }
            )
        },
        check.margin_db.map_or(String::new(), |m| format!(" · recomputed nominal margin {m:.2} dB")),
        a::fmt(Some(robust.nominal), 2, "dB"),
        if robust.mode == "worst_case" {
            format!(
                " · worst of nominal + {} corners {} ({})",
                robust.scored.saturating_sub(1),
                a::fmt(c["mask_margin_db"].as_f64(), 2, "dB"),
                escape(&robust.worst_corner)
            )
        } else {
            String::new()
        },
        f.len(),
        a::ghz(f0, 3),
        a::ghz(f1, 3),
        if check.unobserved.is_empty() {
            String::new()
        } else {
            format!(" · no samples inside {}", check.unobserved.join(", "))
        }
    );
    s
}

pub struct Trace {
    pub label: String,
    pub color: &'static str,
    pub dashed: bool,
    pub points: Vec<(f64, f64)>,
}
/// Original `LineChart`: solved samples connected, missing samples break the line.
pub fn line_chart(
    traces: &[Trace],
    x_label: &str,
    y_label: &str,
    threshold: Option<f64>,
    marker: Option<(f64, String)>,
) -> String {
    let all: Vec<(f64, f64)> =
        traces.iter().flat_map(|t| t.points.iter().copied()).filter(|(x, y)| x.is_finite() && y.is_finite()).collect();
    if all.is_empty() {
        return "<p class=\"property-note\">No samples to plot.</p>".into();
    }
    let mut x0 = all.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let mut x1 = all.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    if x0 == x1 {
        let pad = (x0.abs() * 0.01).max(0.01);
        x0 -= pad;
        x1 += pad;
    }
    let mut ys: Vec<f64> = all.iter().map(|p| p.1).collect();
    ys.extend(threshold);
    let r0 = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let r1 = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (r1 - r0).max(1e-9);
    let (y0, y1) = (r0 - span * 0.08, r1 + span * 0.08);
    let (w, left, right, bottom) = (520.0, 44.0, 12.0, 34.0);
    let (top, h) = if marker.is_some() { (41.0, 252.0) } else { (13.0, 224.0) };
    let (iw, ih) = (w - left - right, h - top - bottom);
    let x = |v: f64| left + (v - x0) / (x1 - x0) * iw;
    let y = |v: f64| top + (y1 - v) / (y1 - y0).max(1e-12) * ih;
    let mut s = format!(
        "<svg viewBox=\"0 0 {w} {h}\" role=\"img\" aria-label=\"{} plotted against {}\" data-filter-plot=\"line\" style=\"width:100%;max-width:640px;display:block;background:#fff\">",
        escape(y_label),
        escape(x_label)
    );
    for i in 0..4 {
        let v = y1 - (y1 - y0) * i as f64 / 3.0;
        let _ = write!(
            s,
            "<line x1=\"{left}\" x2=\"{:.2}\" y1=\"{:.2}\" y2=\"{:.2}\" stroke=\"{GRID}\"/><text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\" font-size=\"11\" fill=\"{TICK}\">{:.*}</text>",
            w - right,
            y(v),
            y(v),
            left - 8.0,
            y(v) + 4.0,
            if (y1 - y0).abs() < 4.0 { 1 } else { 0 },
            v
        );
    }
    for i in 0..3 {
        let v = x0 + (x1 - x0) * i as f64 / 2.0;
        let _ = write!(
            s,
            "<line x1=\"{:.2}\" x2=\"{:.2}\" y1=\"{top}\" y2=\"{:.2}\" stroke=\"{GRID}\"/><text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"11\" fill=\"{TICK}\">{:.*}</text>",
            x(v),
            x(v),
            h - bottom,
            x(v),
            h - 13.0,
            if x1 - x0 > 1.0 { 1 } else { 3 },
            v
        );
    }
    if let Some(t) = threshold {
        let _ = write!(s, "<line x1=\"{left}\" x2=\"{:.2}\" y1=\"{:.2}\" y2=\"{:.2}\" stroke=\"#8a99a6\" stroke-dasharray=\"4 4\"/>", w - right, y(t), y(t));
    }
    if let Some((mx, text)) = marker.filter(|(mx, _)| *mx >= x0 && *mx <= x1) {
        let _ = write!(
            s,
            "<line x1=\"{:.2}\" x2=\"{:.2}\" y1=\"{top}\" y2=\"{:.2}\" stroke=\"#64748b\" stroke-dasharray=\"5 4\"/><text x=\"{:.2}\" y=\"14\" text-anchor=\"middle\" font-size=\"12\" fill=\"#475569\">{}</text>",
            x(mx),
            x(mx),
            h - bottom,
            x(mx).max(left + 40.0).min(w - right - 40.0),
            escape(&text)
        );
    }
    for t in traces {
        let xs: Vec<f64> = t.points.iter().map(|p| p.0).collect();
        let ys: Vec<f64> = t.points.iter().map(|p| p.1).collect();
        let _ = write!(
            s,
            "<path d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"2.2\"{}><title>{}</title></path>",
            polyline(&xs, &ys, &x, &y, y0, y1),
            t.color,
            if t.dashed { " stroke-dasharray=\"7 5\"" } else { "" },
            escape(&t.label)
        );
    }
    let _ = write!(
        s,
        "<text transform=\"translate(13 {:.2}) rotate(-90)\" text-anchor=\"middle\" font-size=\"11\" fill=\"{TICK}\">{}</text><text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"11\" fill=\"{TICK}\">{}</text></svg><p class=\"property-note\">",
        top + ih / 2.0,
        escape(y_label),
        left + iw / 2.0,
        h - 1.0,
        escape(x_label)
    );
    for t in traces {
        let _ = write!(s, "<span style=\"color:{}\">{}</span> {} ", t.color, if t.dashed { "┄" } else { "■" }, escape(&t.label));
    }
    s.push_str("</p>");
    s
}

/// Head-to-tail phasor chain, resultant and returned S21 (original phasor diagram).
pub fn phasor(sum: &PhasorSum) -> String {
    let (size, c) = (300.0, 150.0);
    let extent = sum.extent() * 1.15;
    let scale = (c - 18.0) / extent;
    let px = |re: f64| c + re * scale;
    let py = |im: f64| c - im * scale;
    let mut s = String::from(
        "<svg viewBox=\"0 0 300 300\" role=\"img\" aria-label=\"Phasor diagram of path contributions and their sum\" data-filter-plot=\"phasor\" style=\"width:300px;max-width:100%;display:block;background:#fff\"><defs>",
    );
    for (i, p) in sum.phasors.iter().enumerate() {
        let _ = write!(
            s,
            "<marker id=\"filter-arrow-{i}\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto-start-reverse\"><path d=\"M0 0 L10 5 L0 10 Z\" fill=\"{}\"/></marker>",
            p.color
        );
    }
    let _ = write!(
        s,
        "<marker id=\"filter-arrow-total\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto-start-reverse\"><path d=\"M0 0 L10 5 L0 10 Z\" fill=\"{INK}\"/></marker></defs><line x1=\"8\" x2=\"{}\" y1=\"{c}\" y2=\"{c}\" stroke=\"{GRID}\"/><line x1=\"{c}\" x2=\"{c}\" y1=\"8\" y2=\"{}\" stroke=\"{GRID}\"/>",
        size - 8.0,
        size - 8.0
    );
    if extent >= 0.5 {
        let _ = write!(s, "<circle cx=\"{c}\" cy=\"{c}\" r=\"{scale:.3}\" fill=\"none\" stroke=\"#9fb1bd\" stroke-dasharray=\"3 3\"><title>|a| = 1 (full transmission)</title></circle>");
    }
    for (i, p) in sum.phasors.iter().enumerate() {
        let _ = write!(
            s,
            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"3\" marker-end=\"url(#filter-arrow-{i})\"><title>{}: {:.4} ∠ {:.1}°</title></line>",
            px(p.start.0),
            py(p.start.1),
            px(p.end.0),
            py(p.end.1),
            p.color,
            escape(&p.label),
            p.magnitude,
            p.phase_deg
        );
    }
    let (magnitude, phase) = a::polar(sum.total);
    let _ = write!(
        s,
        "<line x1=\"{c}\" y1=\"{c}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{INK}\" stroke-width=\"2\" stroke-dasharray=\"5 3\" marker-end=\"url(#filter-arrow-total)\"><title>Sum: {magnitude:.4} ∠ {phase:.1}°</title></line>",
        px(sum.total.0),
        py(sum.total.1)
    );
    if let Some(point) = sum.s21 {
        let (m, p) = a::polar(point);
        let _ = write!(
            s,
            "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"6\" fill=\"none\" stroke=\"{BAD}\" stroke-width=\"1.5\"><title>Returned S21: {m:.4} ∠ {p:.1}°</title></circle>",
            px(point.0),
            py(point.1)
        );
    }
    let _ = write!(
        s,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"end\" font-size=\"11\" fill=\"{TICK}\">Re</text><text x=\"{}\" y=\"18\" font-size=\"11\" fill=\"{TICK}\">Im</text></svg>",
        size - 10.0,
        c - 6.0,
        c + 6.0
    );
    s
}

/// Copper polygons exactly as returned in `candidate.geometry`, coloured by role.
pub fn layout(geometry: &Value, model: &Layout, keys: &Binding) -> String {
    let width = model.bounds.max_x - model.bounds.min_x;
    let height = model.bounds.max_y - model.bounds.min_y;
    if model.shapes.is_empty() || !width.is_finite() || !height.is_finite() {
        return "<p class=\"property-note\">This candidate did not include layout polygons.</p>".into();
    }
    let font = (width.min(height) / 28.0).max(0.8);
    let bar = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0].into_iter().find(|v| *v >= width / 8.0).unwrap_or(50.0);
    let (bx, by) = model.to_svg(model.board.min_x, model.board.max_y);
    let (bw, bh) = (number(&geometry["board"]["width_mm"]), number(&geometry["board"]["height_mm"]));
    let mut s = format!(
        "<svg viewBox=\"0 0 {width:.4} {height:.4}\" role=\"img\" aria-label=\"Top copper layout, board {} × {} mm\" data-filter-plot=\"layout\" {} preserveAspectRatio=\"xMidYMid meet\" style=\"width:100%;max-height:420px;display:block;background:#f4f7f5\"><rect x=\"{bx:.4}\" y=\"{by:.4}\" width=\"{bw:.4}\" height=\"{bh:.4}\" fill=\"#e3ebe5\" stroke=\"#6f8378\" stroke-width=\"{:.3}\"><title>Board outline {bw:.2} × {bh:.2} mm</title></rect>",
        a::trimmed(bw, 3),
        a::trimmed(bh, 3),
        keys.attributes(),
        font * 0.08
    );
    for shape in &model.shapes {
        let _ = write!(
            s,
            "<path d=\"{}\" fill=\"{}\" fill-opacity=\".92\" data-role=\"{}\"><title>{}</title></path>",
            shape.d,
            a::role_style(&shape.role).0,
            escape(&shape.role),
            escape(&shape.tooltip)
        );
    }
    for port in &model.ports {
        let (px, py) = model.to_svg(port.x, port.y);
        let _ = write!(
            s,
            "<g><circle cx=\"{px:.4}\" cy=\"{py:.4}\" r=\"{:.4}\" fill=\"#fff\" stroke=\"{INK}\" stroke-width=\"{:.3}\"/><text x=\"{px:.4}\" y=\"{:.4}\" text-anchor=\"middle\" font-size=\"{font:.3}\" fill=\"{INK}\">{}</text><title>{} · {:.2} mm wide · {}</title></g>",
            font * 0.45,
            font * 0.08,
            py - font * 0.8,
            escape(&port.name),
            escape(&port.name),
            port.width,
            escape(&port.direction)
        );
    }
    let _ = write!(
        s,
        "<g transform=\"translate({:.4} {:.4})\"><line x1=\"0\" x2=\"{bar}\" y1=\"0\" y2=\"0\" stroke=\"{INK}\" stroke-width=\"{:.3}\"/><text x=\"{:.4}\" y=\"{:.4}\" text-anchor=\"middle\" font-size=\"{font:.3}\" fill=\"{INK}\">{bar} mm</text></g></svg>",
        width - bar - font,
        height - font,
        font * 0.12,
        bar / 2.0,
        -font * 0.4
    );
    s
}

/// Signal flow drawn from the selected candidate, or the unsolved spec topology
/// (original `FlowDiagram`); stages outside the selected step are dimmed.
pub fn flow(model: &Flow, active: Option<&str>) -> String {
    let (p1, divider, lane_start, phase, phase_w, res0, res_end, combiner, p2) =
        (26.0, 116.0, 196.0, 214.0, 104.0, 352.0, 588.0, 664.0, 750.0);
    let (lane_h, top) = (78.0, 34.0);
    let n = model.branches.len().max(1);
    let h = top + n as f64 * lane_h + 30.0;
    let mid = top + n as f64 * lane_h / 2.0;
    let lane = |p: usize| top + p as f64 * lane_h + lane_h / 2.0;
    let res_x = |i: usize, count: usize| {
        if count <= 1 { (res0 + res_end) / 2.0 } else { res0 + i as f64 * (res_end - res0) / (count - 1) as f64 }
    };
    let half = |count: usize| if count <= 1 { 13.0 } else { (0.4 * (res_end - res0) / (count - 1) as f64).min(13.0) };
    let dim = |group: &str| match active {
        Some(step) if step != "spec" && step != "response" => {
            let owns = match group {
                "divider" => step == "divide",
                "phase" => step == "phase",
                "resonators" | "cross" => step == "filter",
                "combiner" => step == "recombine",
                _ => false,
            };
            if owns { 1.0 } else { 0.28 }
        }
        _ => 1.0,
    };
    let cascade = model.cascade;
    let mut s = format!(
        "<svg viewBox=\"0 0 780 {h:.0}\" role=\"img\" aria-label=\"{}\" data-filter-plot=\"flow\" style=\"width:100%;max-width:1000px;display:block;background:#fff\"><title>{}</title>",
        if cascade { "In-line cascade signal flow".to_string() } else { format!("{n}-way divider, {n} parallel paths and combiner") },
        if model.evaluated { "Signal flow of the selected candidate" } else { "Unsolved topology from the spec" }
    );
    let _ = write!(
        s,
        "<g opacity=\"{}\"><rect x=\"{:.0}\" y=\"{:.1}\" width=\"40\" height=\"28\" rx=\"6\" fill=\"#e8eef3\" stroke=\"#6a8193\"/><text x=\"{p1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12\">P1</text><rect x=\"{:.0}\" y=\"{:.1}\" width=\"40\" height=\"28\" rx=\"6\" fill=\"#e8eef3\" stroke=\"#6a8193\"/><text x=\"{p2}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12\">P2</text><line x1=\"{:.0}\" x2=\"{:.0}\" y1=\"{mid:.1}\" y2=\"{mid:.1}\" stroke=\"#56697a\" stroke-width=\"2\"/><line x1=\"{:.0}\" x2=\"{:.0}\" y1=\"{mid:.1}\" y2=\"{mid:.1}\" stroke=\"#56697a\" stroke-width=\"2\"/></g>",
        dim("ports"),
        p1 - 20.0,
        mid - 14.0,
        mid + 4.0,
        p2 - 20.0,
        mid - 14.0,
        mid + 4.0,
        p1 + 20.0,
        if cascade { lane_start } else { divider - 18.0 },
        if cascade { res_end + 30.0 } else { combiner + 18.0 },
        p2 - 20.0
    );
    if !cascade {
        for (cx, glyph, caption, group) in [(divider, format!("÷{n}"), "divider", "divider"), (combiner, "Σ".to_string(), "combiner", "combiner")] {
            let _ = write!(
                s,
                "<g opacity=\"{}\"><circle cx=\"{cx}\" cy=\"{mid:.1}\" r=\"18\" fill=\"#fff\" stroke=\"#3d5568\" stroke-width=\"2\"/><text x=\"{cx}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"13\">{glyph}</text><text x=\"{cx}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"11\" fill=\"{TICK}\">{caption}</text></g>",
                dim(group),
                mid + 4.0,
                mid + 34.0
            );
        }
    }
    for branch in &model.branches {
        let ly = if cascade { mid } else { lane(branch.path) };
        let color = a::PATH_COLORS[branch.path % 4];
        let count = branch.resonators;
        s.push_str(&format!("<g opacity=\"{}\">", dim("divider")));
        if !cascade {
            let _ = write!(
                s,
                "<path d=\"M{:.0} {mid:.1} C{:.0} {mid:.1}, {:.0} {ly:.1}, {lane_start} {ly:.1}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2\"/><text x=\"{:.0}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12\" fill=\"{color}\">{}<title>Solved net power entering this path at the divider junction at band centre</title></text>",
                divider + 18.0,
                divider + 50.0,
                lane_start - 40.0,
                lane_start - 36.0,
                ly - 10.0,
                branch.split.map_or("—".to_string(), |v| format!("{v:.1}%"))
            );
            if let Some(z) = branch.impedance {
                let _ = write!(s, "<text x=\"{:.0}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"11\" fill=\"{TICK}\">{z:.1} Ω</text>", lane_start - 36.0, ly + 18.0);
            }
        }
        s.push_str("</g>");
        let _ = write!(
            s,
            "<g opacity=\"{}\"><line x1=\"{lane_start}\" x2=\"{phase}\" y1=\"{ly:.1}\" y2=\"{ly:.1}\" stroke=\"{color}\" stroke-width=\"2\"/><rect x=\"{phase}\" y=\"{:.1}\" width=\"{phase_w}\" height=\"34\" rx=\"6\" fill=\"#fff\" stroke=\"{color}\" stroke-width=\"1.5\"/><text x=\"{:.0}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12\">{}</text><text x=\"{:.0}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"10\" fill=\"{TICK}\">{}</text><line x1=\"{:.0}\" x2=\"{:.0}\" y1=\"{ly:.1}\" y2=\"{ly:.1}\" stroke=\"{color}\" stroke-width=\"2\"/></g>",
            dim("phase"),
            ly - 17.0,
            phase + phase_w / 2.0,
            ly - 2.0,
            branch.phase.map_or("φ —".to_string(), |v| format!("φ {v:.1}°")),
            phase + phase_w / 2.0,
            ly + 11.0,
            branch.phase_mm.map_or("phase line".to_string(), |v| format!("{v:.2} mm line")),
            phase + phase_w,
            res0 - 14.0
        );
        let _ = write!(s, "<g opacity=\"{}\">", dim("resonators"));
        if count > 1 {
            let _ = write!(s, "<line x1=\"{:.1}\" x2=\"{:.1}\" y1=\"{ly:.1}\" y2=\"{ly:.1}\" stroke=\"{color}\" stroke-width=\"1\"/>", res_x(0, count), res_x(count - 1, count));
        }
        let hs = half(count);
        for i in 0..count {
            let rx = res_x(i, count);
            let _ = write!(s, "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"4\" fill=\"{color}\"/>", rx - hs, ly - hs, 2.0 * hs, 2.0 * hs);
            if hs >= 9.0 {
                let _ = write!(s, "<text x=\"{rx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"11\" fill=\"#fff\">{}</text>", ly + 4.0, i + 1);
            }
        }
        let _ = write!(
            s,
            "<text x=\"{:.0}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"11\" fill=\"{TICK}\">{count} resonator{}{}</text></g>",
            (res0 + res_end) / 2.0,
            ly + 30.0,
            if count == 1 { "" } else { "s" },
            if cascade { String::new() } else { format!(" · path {}", branch.path + 1) }
        );
        let _ = write!(s, "<g opacity=\"{}\">", dim("combiner"));
        if cascade {
            let _ = write!(s, "<line x1=\"{:.0}\" x2=\"{:.0}\" y1=\"{ly:.1}\" y2=\"{ly:.1}\" stroke=\"{color}\" stroke-width=\"2\"/>", res_end + 14.0, res_end + 30.0);
        } else {
            let _ = write!(
                s,
                "<path d=\"M{:.1} {ly:.1} L{:.0} {ly:.1} C{:.0} {ly:.1}, {:.0} {mid:.1}, {:.0} {mid:.1}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2\"/>",
                res_x(count.saturating_sub(1), count) + hs,
                res_end + 24.0,
                combiner - 40.0,
                combiner - 50.0,
                combiner - 18.0
            );
        }
        s.push_str("</g>");
    }
    if !cascade {
        let _ = write!(s, "<g opacity=\"{}\">", dim("cross"));
        for item in &model.cross {
            let count_a = model.branches.get(item.a.0).map_or(1, |b| b.resonators);
            let count_b = model.branches.get(item.b.0).map_or(1, |b| b.resonators);
            let (ax, ay, bx, by) = (res_x(item.a.1, count_a), lane(item.a.0), res_x(item.b.1, count_b), lane(item.b.0));
            let bend = 34.0 + 10.0 * (item.a.0 as f64 - item.b.0 as f64).abs();
            let down = by > ay;
            let _ = write!(
                s,
                "<path d=\"M{ax:.1} {:.1} C{:.1} {:.1}, {:.1} {:.1}, {bx:.1} {:.1}\" fill=\"none\" stroke=\"{}\" stroke-width=\"2\" stroke-dasharray=\"5 4\"/><text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12\" fill=\"{}\">{}</text>",
                ay + if down { half(count_a) } else { -half(count_a) },
                ax + bend,
                ay + (by - ay) / 3.0,
                bx + bend,
                by - (by - ay) / 3.0,
                by + if down { -half(count_b) } else { half(count_b) },
                a::CROSS_COLOR,
                (ax + bx) / 2.0 + bend * 0.75 + 6.0,
                (ay + by) / 2.0 + 4.0,
                a::CROSS_COLOR,
                item.deg.map_or("cross".to_string(), |d| format!("{d:.0}°"))
            );
        }
        s.push_str("</g>");
    }
    s.push_str("</svg>");
    s
}
