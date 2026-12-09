//! Port of `metaclaw_core.yaml_io` (`dumps` and `loads`), the bounded YAML data subset the
//! export writes and the readback reads.  Messages are the source's `YamlError` texts.
//!
//! `serde_json` maps here are sorted, while `dumps` writes Python dicts in insertion order, so the
//! writer takes a [`Shape`]: the source's insertion order for the normalized spec and for the
//! candidate built by `_candidate` (keys not in the shape follow in sorted order).
use super::py::{is_space, lstrip, rstrip, strip, R};
use super::super::pyfmt::{float_repr, num};
use serde_json::{Map, Number, Value};

pub(super) const MAX_BYTES: usize = 16 * 1024 * 1024;
pub(super) const MAX_DEPTH: usize = 64;
pub(super) const MAX_NODES: usize = 1_000_000;
const INDENT: usize = 2;

/// Key order of a mapping written by the source (`Any`: sorted keys, any children).
pub(super) enum Shape {
    Any,
    Obj(&'static [(&'static str, Shape)]),
    List(&'static Shape),
}

const ANY: Shape = Shape::Any;
const DELTAS: Shape = Shape::Obj(&[("er_delta", ANY), ("h_fraction", ANY), ("etch_mm", ANY)]);
const END: Shape = Shape::Obj(&[("path", ANY), ("resonator", ANY)]);
const SUBSTRATE: Shape = Shape::Obj(&[
    ("id", ANY),
    ("label", ANY),
    ("er", ANY),
    ("h_mm", ANY),
    ("tan_d", ANY),
    ("t_um", ANY),
    ("sigma_s_per_m", ANY),
]);
const SPEC_CROSS: Shape = Shape::Obj(&[("a", END), ("b", END)]);
const TOPOLOGY: Shape = Shape::Obj(&[
    ("kind", ANY),
    ("paths", ANY),
    ("resonators_per_path", ANY),
    ("cross_couplings", Shape::List(&SPEC_CROSS)),
    ("divider", Shape::Obj(&[("mode", ANY), ("split_percent", ANY)])),
    ("phase", Shape::Obj(&[("mode", ANY), ("deg", ANY)])),
    ("min_path_power_fraction", ANY),
]);
const PASSBAND: Shape = Shape::Obj(&[
    ("start_hz", ANY),
    ("stop_hz", ANY),
    ("min_s21_db", ANY),
    ("max_s11_db", ANY),
    ("max_dissipated_fraction", ANY),
    ("max_group_delay_ripple_ns", ANY),
]);
const STOPBAND: Shape = Shape::Obj(&[("start_hz", ANY), ("stop_hz", ANY), ("max_s21_db", ANY)]);
const SPEC_CORNER: Shape = Shape::Obj(&[("label", ANY), ("er_delta", ANY), ("h_fraction", ANY), ("etch_mm", ANY)]);
/// `normalize_spec` output order.
pub(super) const SPEC: Shape = Shape::Obj(&[
    ("schema", ANY),
    ("f_start_hz", ANY),
    ("f_stop_hz", ANY),
    ("points", ANY),
    ("z0_ohm", ANY),
    ("substrate", SUBSTRATE),
    ("topology", TOPOLOGY),
    ("mask", Shape::Obj(&[("passbands", Shape::List(&PASSBAND)), ("stopbands", Shape::List(&STOPBAND))])),
    ("robustness", Shape::Obj(&[("mode", ANY), ("corners", Shape::List(&SPEC_CORNER))])),
    ("seed", Shape::Obj(&[("kind", ANY), ("f0_hz", ANY), ("bw_hz", ANY), ("return_loss_db", ANY), ("tx_zeros", ANY)])),
]);
/// Mask-row, layout and path-power violations (every variant is an ordered subset of this).
const VIOLATION: Shape = Shape::Obj(&[
    ("band", ANY),
    ("kind", ANY),
    ("frequency_hz", ANY),
    ("value_db", ANY),
    ("limit_db", ANY),
    ("value", ANY),
    ("limit", ANY),
    ("unit", ANY),
    ("margin_db", ANY),
    ("path", ANY),
    ("corner", ANY),
]);
const OBJECTIVE: Shape = Shape::Obj(&[
    ("mode", ANY),
    ("corners_evaluated", ANY),
    ("nominal_margin_db", ANY),
    ("worst_corner_margin_db", ANY),
    ("worst_corner", ANY),
    ("worst_corner_deltas", DELTAS),
    ("condition_margins_db", ANY),
    ("aggregate", ANY),
    ("min_path_power_fraction", ANY),
    ("min_path_power_share", ANY),
    ("path_power_deficit_percent", ANY),
]);
const DIVIDER: Shape = Shape::Obj(&[
    ("split_percent", ANY),
    ("split_basis", ANY),
    ("split_frequency_hz", ANY),
    ("nominal_split_percent_from_impedance", ANY),
    ("branch_impedance_ohm", ANY),
    ("branch_length_mm", ANY),
]);
const RESONATOR: Shape = Shape::Obj(&[
    ("length_mm", ANY),
    ("width_mm", ANY),
    ("half_widths_mm", ANY),
    ("tap_segment_mm", ANY),
    ("tap_offset_mm", ANY),
]);
const SECTION: Shape = Shape::Obj(&[("gap_mm", ANY), ("width_mm", ANY), ("length_mm", ANY)]);
const PATH: Shape = Shape::Obj(&[
    ("index", ANY),
    ("phase_line_deg_at_center", ANY),
    ("phase_line_length_mm", ANY),
    ("line_width_mm", ANY),
    ("resonators", Shape::List(&RESONATOR)),
    ("sections", Shape::List(&SECTION)),
]);
const CROSS: Shape = Shape::Obj(&[
    ("a", END),
    ("b", END),
    ("line_length_mm", ANY),
    ("line_width_mm", ANY),
    ("electrical_deg_at_center", ANY),
    ("line_impedance_ohm", ANY),
]);
const CONTRIBUTION: Shape = Shape::Obj(&[("path", ANY), ("magnitude", ANY), ("phase_deg", ANY)]);
const METRICS: Shape = Shape::Obj(&[
    ("center_hz", ANY),
    ("bw_3db_hz", ANY),
    ("min_passband_s21_db", ANY),
    ("worst_passband_s11_db", ANY),
    ("worst_stopband_s21_db", ANY),
    ("transmission_zeros_hz", ANY),
    ("passband_max_dissipated_fraction", ANY),
    ("passband_group_delay_ripple_ns", ANY),
    ("center_dissipated_fraction", ANY),
    ("center_frequency_for_dissipation_hz", ANY),
    ("stopband_cancellation_depth_db", ANY),
    ("stopband_strongest_path_over_limit_db", ANY),
    ("passband_min_path_power_share", ANY),
    ("passband_min_path_power_share_hz", ANY),
    ("passband_min_path_power_path", ANY),
]);
const CORNER_ROW: Shape = Shape::Obj(&[
    ("corner", ANY),
    ("mask_margin_db", ANY),
    ("meets_mask", ANY),
    ("note", ANY),
    ("er_delta", ANY),
    ("h_fraction", ANY),
    ("etch_mm", ANY),
]);
const TOLERANCE: Shape = Shape::Obj(&[
    ("basis", ANY),
    ("tolerances", Shape::Obj(&[("er", ANY), ("h_fraction", ANY), ("etch_mm", ANY)])),
    ("corners", Shape::List(&CORNER_ROW)),
    ("worst_margin_db", ANY),
    ("worst_corner", ANY),
    ("worst_corner_deltas", DELTAS),
    ("all_corners_meet_mask", ANY),
    ("in_objective", ANY),
]);
const POLYGON: Shape = Shape::Obj(&[("layer", ANY), ("role", ANY), ("path", ANY), ("element", ANY), ("points", ANY)]);
const PORT: Shape = Shape::Obj(&[("name", ANY), ("x", ANY), ("y", ANY), ("width_mm", ANY), ("direction", ANY)]);
const ELEMENT: Shape = Shape::Obj(&[
    ("id", ANY),
    ("role", ANY),
    ("path", ANY),
    ("kind", ANY),
    ("width_mm", ANY),
    ("length_mm", ANY),
    ("centerline", ANY),
]);
const GEOMETRY: Shape = Shape::Obj(&[
    ("schema", ANY),
    ("units", ANY),
    ("board", Shape::Obj(&[("width_mm", ANY), ("height_mm", ANY)])),
    ("polygons", Shape::List(&POLYGON)),
    ("ports", Shape::List(&PORT)),
    ("elements", Shape::List(&ELEMENT)),
    ("substrate", SUBSTRATE),
    ("ground", ANY),
    ("layout_feasible", ANY),
    ("layout_shortfall_mm", ANY),
    ("row_order", ANY),
    ("orientation", ANY),
]);
const FIDELITY: Shape = Shape::Obj(&[
    ("model", ANY),
    ("full_wave_validation", ANY),
    ("neglected", ANY),
    ("verdict_scope", ANY),
    ("claim_limits", ANY),
    ("engine", ANY),
    ("studio", ANY),
    ("response_source", ANY),
]);
/// `_candidate` output order, then the keys `run_search` appends to a control's best candidate.
pub(super) const CANDIDATE: Shape = Shape::Obj(&[
    ("id", ANY),
    ("source", ANY),
    ("label", ANY),
    ("fitness", ANY),
    ("feasible", ANY),
    ("mask_margin_db", ANY),
    ("violations", Shape::List(&VIOLATION)),
    ("objective", OBJECTIVE),
    ("divider", DIVIDER),
    ("paths", Shape::List(&PATH)),
    ("cross_couplings", Shape::List(&CROSS)),
    ("design", ANY),
    ("frequencies_hz", ANY),
    ("s11_db", ANY),
    ("s21_db", ANY),
    ("s21_phase_deg", ANY),
    ("group_delay_ns", ANY),
    ("path_contributions", Shape::List(&CONTRIBUTION)),
    ("contribution_closure_max_abs", ANY),
    ("metrics", METRICS),
    ("robustness", TOLERANCE),
    ("geometry", GEOMETRY),
    ("topology_kind", ANY),
    ("fidelity", FIDELITY),
    ("control_spec", SPEC),
    ("budget_complete", ANY),
]);
/// The YAML export document `{"spec": ..., "candidate": ...}`.
pub(super) const EXPORT: Shape = Shape::Obj(&[("spec", SPEC), ("candidate", CANDIDATE)]);

fn entries<'a>(map: &'a Map<String, Value>, shape: &'a Shape) -> Vec<(&'a String, &'a Value, &'a Shape)> {
    let mut out = Vec::with_capacity(map.len());
    match shape {
        Shape::Obj(fields) => {
            for (name, child) in fields.iter() {
                if let Some((key, value)) = map.get_key_value(*name) {
                    out.push((key, value, child));
                }
            }
            for (key, value) in map {
                if !fields.iter().any(|(name, _)| *name == key.as_str()) {
                    out.push((key, value, &ANY));
                }
            }
        }
        _ => out.extend(map.iter().map(|(k, v)| (k, v, &ANY))),
    }
    out
}

fn item_shape(shape: &Shape) -> &'static Shape {
    match shape {
        Shape::List(inner) => inner,
        _ => &ANY,
    }
}

// ---------------------------------------------------------------------------------------------
// Scalars
// ---------------------------------------------------------------------------------------------

fn int_text(t: &str) -> bool {
    let body = t.strip_prefix(['-', '+']).unwrap_or(t);
    body == "0" || (body.starts_with(|c: char| ('1'..='9').contains(&c)) && body.chars().all(|c| c.is_ascii_digit()))
}

fn digits(s: &str) -> usize {
    s.chars().take_while(|c| c.is_ascii_digit()).count()
}

/// `_FLOAT` full match.
fn float_text(t: &str) -> bool {
    let s = t.strip_prefix(['-', '+']).unwrap_or(t);
    let int_part = |s: &str| -> Option<usize> {
        if s.starts_with('0') {
            Some(1)
        } else if s.starts_with(|c: char| ('1'..='9').contains(&c)) {
            Some(digits(s))
        } else {
            None
        }
    };
    let rest = if let Some(n) = int_part(s) {
        let after = &s[n..];
        if let Some(frac) = after.strip_prefix('.') {
            &frac[digits(frac)..]
        } else {
            after
        }
    } else if let Some(frac) = s.strip_prefix('.') {
        let d = digits(frac);
        if d == 0 {
            return false;
        }
        &frac[d..]
    } else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    let Some(exp) = rest.strip_prefix(['e', 'E']) else { return false };
    let exp = exp.strip_prefix(['-', '+']).unwrap_or(exp);
    !exp.is_empty() && exp.chars().all(|c| c.is_ascii_digit())
}

/// `_NONFINITE` full match (case-insensitive, with Python's Unicode case-insensitive `i`).
fn nonfinite(t: &str) -> bool {
    let s = t.strip_prefix(['-', '+']).unwrap_or(t);
    let lower: String = s
        .chars()
        .map(|c| match c {
            '\u{130}' | '\u{131}' => 'i',
            c => c.to_ascii_lowercase(),
        })
        .collect();
    matches!(lower.as_str(), "inf" | ".inf" | "nan" | ".nan" | "infinity")
}

/// `_scalar(text)`.
fn scalar(text: &str) -> R<Value> {
    match text {
        "null" | "Null" | "NULL" | "~" | "" => return Ok(Value::Null),
        "true" | "True" | "TRUE" => return Ok(Value::Bool(true)),
        "false" | "False" | "FALSE" => return Ok(Value::Bool(false)),
        _ => {}
    }
    if nonfinite(text) {
        return Err("Nonfinite numbers are not permitted".into());
    }
    if int_text(text) {
        if text == "-0" {
            return Ok(num(-0.0));
        }
        return int_value(text).ok_or_else(|| "Integer exceeds parser limits".to_string());
    }
    if float_text(text) && text.contains(['.', 'e', 'E']) {
        let x: f64 = text.parse().unwrap_or(f64::INFINITY);
        if !x.is_finite() {
            return Err("Nonfinite numbers are not permitted".into());
        }
        return Ok(num(x));
    }
    if text.starts_with(['!', '&', '*', '%', '`', '@']) {
        return Err("Tags, anchors, aliases and directives are not supported".into());
    }
    Ok(Value::String(text.to_string()))
}

/// A decimal integer as a JSON integer; integers beyond 64 bits keep their nearest float value
/// (the port has no arbitrary-precision integers); more than 4300 digits exceed Python's limit.
pub(super) fn int_value(text: &str) -> Option<Value> {
    if let Ok(i) = text.parse::<i64>() {
        return Some(Value::from(i));
    }
    if let Ok(u) = text.trim_start_matches('+').parse::<u64>() {
        return Some(Value::from(u));
    }
    if text.trim_start_matches(['-', '+']).len() > 4300 {
        return None;
    }
    Number::from_f64(text.parse::<f64>().ok()?).map(Value::Number)
}

// ---------------------------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------------------------

fn special(c: char) -> bool {
    (c as u32) < 32 || matches!(c, '\u{7f}' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

/// `_quote(text)`.
fn quote(text: &str) -> String {
    if text.chars().any(special) {
        let mut out = String::from("\"");
        for c in text.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if special(c) => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        return out;
    }
    format!("'{}'", text.replace('\'', "''"))
}

/// `_string(text)`: plain when it reads back as the same string, else quoted.
fn string(text: &str) -> String {
    let starts_number = {
        let s = text.strip_prefix(['-', '+']).unwrap_or(text);
        s.starts_with(|c: char| c.is_ascii_digit())
            || (s.starts_with('.') && s[1..].starts_with(|c: char| c.is_ascii_digit()))
    };
    let mut plain = !text.is_empty()
        && text == strip(text)
        && !matches!(text, "---" | "..." | "<<")
        && !text.starts_with(|c: char| "-?:,[]{}#&*!|>'\"%@`".contains(c))
        && !text.chars().any(|c| "\n\r\t#[]{}".contains(c))
        && !text.contains(": ")
        && !text.ends_with(':')
        && !text.chars().any(special)
        && !matches!(text.to_lowercase().as_str(), "yes" | "no" | "on" | "off" | "y" | "n")
        && !starts_number;
    if plain {
        plain = matches!(scalar(text), Ok(Value::String(_)));
    }
    if plain {
        text.to_string()
    } else {
        quote(text)
    }
}

struct Writer {
    count: usize,
}

fn tail(row: &str, n: usize) -> &str {
    row.get(n..).unwrap_or("")
}

impl Writer {
    fn render(&mut self, item: &Value, level: usize, depth: usize, shape: &Shape) -> R<Vec<String>> {
        self.count += 1;
        if depth > MAX_DEPTH || self.count > MAX_NODES {
            return Err("YAML nesting or item limit exceeded".into());
        }
        let prefix = " ".repeat(level);
        Ok(match item {
            Value::Null => vec![format!("{prefix}null")],
            Value::Bool(b) => vec![format!("{prefix}{b}")],
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    vec![format!("{prefix}{i}")]
                } else if let Some(u) = n.as_u64() {
                    vec![format!("{prefix}{u}")]
                } else {
                    let mut number = float_repr(n.as_f64().unwrap_or(f64::NAN));
                    if let Some((mant, _)) = number.split_once('e')
                        && !mant.contains('.') {
                            number = number.replacen('e', ".0e", 1);
                        }
                    vec![format!("{prefix}{number}")]
                }
            }
            Value::String(s) => {
                let block = depth > 0
                    && s.contains('\n')
                    && !s.contains('\r')
                    && !s.chars().any(|c| (c as u32) < 32 && c != '\n' && c != '\t');
                if block {
                    let suffix = if s.ends_with("\n\n") || s.trim_matches('\n').is_empty() {
                        "+"
                    } else if s.ends_with('\n') {
                        ""
                    } else {
                        "-"
                    };
                    let mut lines: Vec<&str> = s.split('\n').collect();
                    if s.ends_with('\n') {
                        lines.pop();
                    }
                    let pad = " ".repeat(level + INDENT);
                    let mut out = vec![format!("{prefix}|{INDENT}{suffix}")];
                    out.extend(lines.iter().map(|line| format!("{pad}{line}")));
                    out
                } else {
                    vec![format!("{prefix}{}", string(s))]
                }
            }
            Value::Array(items) => {
                if items.is_empty() {
                    return Ok(vec![format!("{prefix}[]")]);
                }
                let child_shape = item_shape(shape);
                let mut lines = Vec::new();
                for child in items {
                    let rows = self.render(child, level + INDENT, depth + 1, child_shape)?;
                    if matches!(child, Value::Array(c) if !c.is_empty()) {
                        lines.push(format!("{prefix}-"));
                        lines.extend(rows);
                        continue;
                    }
                    lines.push(format!("{prefix}- {}", tail(&rows[0], level + INDENT)));
                    if child.is_string() {
                        lines.extend(rows[1..].iter().map(|r| tail(r, INDENT).to_string()));
                    } else {
                        lines.extend(rows.into_iter().skip(1));
                    }
                }
                lines
            }
            Value::Object(map) => {
                if map.is_empty() {
                    return Ok(vec![format!("{prefix}{{}}")]);
                }
                let mut lines = Vec::new();
                for (key, child, child_shape) in entries(map, shape) {
                    self.count += 1;
                    if self.count > MAX_NODES {
                        return Err("YAML item limit exceeded".into());
                    }
                    let rendered_key = string(key);
                    let rows = self.render(child, level + INDENT, depth + 1, child_shape)?;
                    let nonempty_container = match child {
                        Value::Array(c) => !c.is_empty(),
                        Value::Object(c) => !c.is_empty(),
                        _ => false,
                    };
                    if nonempty_container {
                        lines.push(format!("{prefix}{rendered_key}:"));
                        lines.extend(rows);
                    } else {
                        lines.push(format!("{prefix}{rendered_key}: {}", tail(&rows[0], level + INDENT)));
                        lines.extend(rows[1..].iter().map(|r| tail(r, INDENT).to_string()));
                    }
                }
                lines
            }
        })
    }
}

/// `yaml_io.dumps(value)` (indent 2, insertion order given by `shape`).
pub(super) fn dumps(value: &Value, shape: &Shape) -> R<String> {
    let mut writer = Writer { count: 0 };
    let text = writer.render(value, 0, 0, shape)?.join("\n") + "\n";
    if text.len() > MAX_BYTES {
        return Err("YAML byte limit exceeded".into());
    }
    Ok(text)
}

// ---------------------------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------------------------

const LIMIT: &str = "YAML nesting or item limit exceeded";

struct Counter {
    nodes: usize,
}

impl Counter {
    fn tick(&mut self, depth: usize) -> R<()> {
        self.nodes += 1;
        if depth > MAX_DEPTH || self.nodes > MAX_NODES {
            return Err(LIMIT.into());
        }
        Ok(())
    }
}

/// Quote state shared by `_comment` and `_colon`.
struct Quotes {
    quote: Option<char>,
    escaped: bool,
}

impl Quotes {
    /// Advance over `chars[i]` while inside a quote; returns the (possibly advanced) index.
    fn inside(&mut self, chars: &[(usize, char)], i: usize) -> usize {
        let c = chars[i].1;
        match self.quote {
            Some('"') => {
                if self.escaped {
                    self.escaped = false;
                } else if c == '\\' {
                    self.escaped = true;
                } else if c == '"' {
                    self.quote = None;
                }
            }
            _ => {
                if c == '\'' {
                    if i + 1 < chars.len() && chars[i + 1].1 == '\'' {
                        return i + 1;
                    }
                    self.quote = None;
                }
            }
        }
        i
    }
    fn opens(chars: &[(usize, char)], i: usize) -> bool {
        let c = chars[i].1;
        (c == '"' || c == '\'') && (i == 0 || is_space(chars[i - 1].1) || "[{,:-".contains(chars[i - 1].1))
    }
}

/// `_comment(text)`: strip a comment outside quotes, then trailing whitespace.
fn comment(text: &str) -> &str {
    if !text.contains('#') {
        return rstrip(text);
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut q = Quotes { quote: None, escaped: false };
    let mut i = 0;
    while i < chars.len() {
        if q.quote.is_some() {
            i = q.inside(&chars, i);
        } else if Quotes::opens(&chars, i) {
            q.quote = Some(chars[i].1);
        } else if chars[i].1 == '#' && (i == 0 || is_space(chars[i - 1].1)) {
            return rstrip(&text[..chars[i].0]);
        }
        i += 1;
    }
    rstrip(text)
}

/// `_colon(text)`: byte offset of the mapping colon outside quotes and flow brackets.
fn colon(text: &str) -> Option<usize> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let ends_entry = |i: usize| i + 1 == chars.len() || is_space(chars[i + 1].1);
    if !(0..chars.len()).any(|i| chars[i].1 == ':' && ends_entry(i)) {
        return None;
    }
    let mut q = Quotes { quote: None, escaped: false };
    let mut depth = 0i64;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i].1;
        if q.quote.is_some() {
            i = q.inside(&chars, i);
        } else if Quotes::opens(&chars, i) {
            q.quote = Some(c);
        } else if c == '[' || c == '{' {
            depth += 1;
        } else if c == ']' || c == '}' {
            depth -= 1;
        } else if c == ':' && depth == 0 && ends_entry(i) {
            return Some(chars[i].0);
        }
        i += 1;
    }
    None
}

fn escape(c: char) -> Option<u32> {
    Some(match c {
        '0' => 0,
        'a' => 7,
        'b' => 8,
        't' => 9,
        'n' => 10,
        'v' => 11,
        'f' => 12,
        'r' => 13,
        'e' => 27,
        ' ' => 32,
        '"' => 34,
        '/' => 47,
        '\\' => 92,
        'N' => 0x85,
        '_' => 0xa0,
        'L' => 0x2028,
        'P' => 0x2029,
        _ => return None,
    })
}

/// The `utf-16-le` `surrogatepass` round trip: join surrogate pairs, reject lone surrogates.
fn join_surrogates(units: &[u32]) -> Option<String> {
    let mut out = String::with_capacity(units.len());
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if (0xd800..0xdc00).contains(&u) {
            let low = *units.get(i + 1)?;
            if !(0xdc00..0xe000).contains(&low) {
                return None;
            }
            out.push(char::from_u32(0x10000 + ((u - 0xd800) << 10) + (low - 0xdc00))?);
            i += 2;
            continue;
        }
        out.push(char::from_u32(u)?);
        i += 1;
    }
    Some(out)
}

fn ordinary(c: char, quote: char) -> bool {
    let v = c as u32;
    c != quote && !(quote == '"' && c == '\\') && !(v <= 0x08 || (0x0a..=0x1f).contains(&v))
}

/// `_Flow`: the flow-collection and scalar lexer.
struct Flow<'c> {
    text: Vec<char>,
    pos: usize,
    depth: usize,
    counter: &'c mut Counter,
}

impl Flow<'_> {
    fn skip(&mut self) {
        while self.pos < self.text.len() {
            let c = self.text[self.pos];
            if is_space(c) {
                self.pos += 1;
            } else if c == '#' {
                match self.text[self.pos..].iter().position(|&c| c == '\n') {
                    Some(off) => self.pos += off + 1,
                    None => self.pos = self.text.len(),
                }
            } else {
                break;
            }
        }
    }

    fn quoted(&mut self) -> R<String> {
        let quote = self.text[self.pos];
        self.pos += 1;
        let mut out: Vec<u32> = Vec::new();
        while self.pos < self.text.len() {
            let c = self.text[self.pos];
            if ordinary(c, quote) {
                out.push(c as u32);
                self.pos += 1;
                continue;
            }
            self.pos += 1;
            if c == quote {
                if quote == '\'' && self.text.get(self.pos) == Some(&'\'') {
                    out.push('\'' as u32);
                    self.pos += 1;
                    continue;
                }
                return join_surrogates(&out).ok_or_else(|| "Unpaired Unicode surrogate".to_string());
            }
            if c == '\r' || c == '\n' {
                return Err("Use a block scalar for multiline strings".into());
            }
            if c == '\\' && quote == '"' {
                let Some(&e) = self.text.get(self.pos) else {
                    return Err("Unterminated escape".into());
                };
                self.pos += 1;
                if let Some(v) = escape(e) {
                    out.push(v);
                } else if matches!(e, 'x' | 'u' | 'U') {
                    let width = match e {
                        'x' => 2,
                        'u' => 4,
                        _ => 8,
                    };
                    let end = (self.pos + width).min(self.text.len());
                    let digits: String = self.text[self.pos..end].iter().collect();
                    if digits.chars().count() != width || !digits.chars().all(|c| c.is_ascii_hexdigit()) {
                        return Err("Invalid Unicode escape".into());
                    }
                    self.pos += width;
                    let v = u32::from_str_radix(&digits, 16).unwrap_or(u32::MAX);
                    if v > 0x10ffff {
                        return Err("Invalid Unicode code point".into());
                    }
                    out.push(v);
                } else {
                    return Err("Unknown string escape".into());
                }
            } else {
                if (c as u32) < 32 && c != '\t' {
                    return Err("Unescaped control character".into());
                }
                out.push(c as u32);
            }
        }
        Err("Unterminated quoted string".into())
    }

    fn value(&mut self, depth: Option<usize>, key: bool, flow: bool) -> R<Value> {
        let depth = depth.unwrap_or(self.depth);
        self.counter.tick(depth)?;
        self.skip();
        let Some(&c) = self.text.get(self.pos) else {
            return Err("Missing flow value".into());
        };
        if c == '"' || c == '\'' {
            return Ok(Value::String(self.quoted()?));
        }
        if c == '[' || c == '{' {
            self.pos += 1;
            let mapping = c == '{';
            let close = if mapping { '}' } else { ']' };
            let (mut map, mut list) = (Map::new(), Vec::new());
            let done = |map: Map<String, Value>, list: Vec<Value>| if mapping { Value::Object(map) } else { Value::Array(list) };
            self.skip();
            if self.text.get(self.pos) == Some(&close) {
                self.pos += 1;
                return Ok(done(map, list));
            }
            loop {
                let item = self.value(Some(depth + 1), mapping, true)?;
                if mapping {
                    let Value::String(k) = item else {
                        return Err("Mapping keys must be strings".into());
                    };
                    self.skip();
                    if self.text.get(self.pos) != Some(&':') {
                        return Err("Expected a mapping colon".into());
                    }
                    self.pos += 1;
                    if map.contains_key(&k) {
                        return Err(format!("Duplicate mapping key: {k}"));
                    }
                    let v = self.value(Some(depth + 1), false, true)?;
                    map.insert(k, v);
                } else {
                    list.push(item);
                }
                self.skip();
                let Some(&delimiter) = self.text.get(self.pos) else {
                    return Err("Unterminated flow collection".into());
                };
                self.pos += 1;
                if delimiter == close {
                    return Ok(done(map, list));
                }
                if delimiter != ',' {
                    return Err("Expected flow comma or collection end".into());
                }
                self.skip();
                if self.text.get(self.pos) == Some(&close) {
                    self.pos += 1;
                    return Ok(done(map, list));
                }
            }
        }
        let start = self.pos;
        while self.pos < self.text.len() {
            let c = self.text[self.pos];
            if (flow && ",]}".contains(c))
                || (key && c == ':')
                || (c == '#' && (self.pos == start || is_space(self.text[self.pos - 1])))
            {
                break;
            }
            self.pos += 1;
        }
        let token: String = self.text[start..self.pos].iter().collect();
        let token = strip(&token);
        if token.is_empty() {
            return Err("Missing scalar".into());
        }
        if token.contains(": ") || token.contains('\n') || token.contains('\r') {
            return Err("Ambiguous plain scalar; quote it or use a block scalar".into());
        }
        if token == "<<" && key {
            return Err("Merge keys are not supported".into());
        }
        scalar(token)
    }
}

/// `_Reader`: the block-structure reader.
struct Reader {
    lines: Vec<String>,
    index: usize,
    counter: Counter,
}

fn is_item(text: &str) -> bool {
    text == "-" || text.starts_with("- ")
}

/// `raw[n:]` by characters.
fn chars_from(raw: &str, n: usize) -> &str {
    match raw.char_indices().nth(n) {
        Some((pos, _)) => &raw[pos..],
        None => "",
    }
}

impl Reader {
    fn peek(&mut self) -> R<Option<(usize, String)>> {
        while self.index < self.lines.len() {
            let raw = &self.lines[self.index];
            let indentation = raw.len() - raw.trim_start_matches(' ').len();
            let leading = raw.len() - lstrip(raw).len();
            if raw[..leading].contains('\t') {
                return Err(format!("Line {}: tabs cannot indent YAML", self.index + 1));
            }
            let content = comment(&raw[indentation..]);
            if content.is_empty() {
                self.index += 1;
                continue;
            }
            return Ok(Some((indentation, content.to_string())));
        }
        Ok(None)
    }

    fn inline(&mut self, text: &str, depth: usize) -> R<Value> {
        if (text.starts_with('[') || text.starts_with('{')) && text != "[]" && text != "{}" {
            // Flow data may span lines; the lexer consumes the complete value.
            let mut source = text.to_string();
            for line in &self.lines[self.index..] {
                source.push('\n');
                source.push_str(line);
            }
            let mut parser = Flow { text: source.chars().collect(), pos: 0, depth, counter: &mut self.counter };
            let value = parser.value(None, false, false)?;
            let (pos, chars) = (parser.pos, parser.text);
            let used = chars[..pos].iter().filter(|&&c| c == '\n').count();
            let tail: String = chars[pos..].iter().take_while(|&&c| c != '\n').collect();
            if !strip(comment(&tail)).is_empty() {
                return Err("Unexpected text after flow value".into());
            }
            self.index += used;
            return Ok(value);
        }
        let mut parser = Flow { text: text.chars().collect(), pos: 0, depth, counter: &mut self.counter };
        let value = parser.value(None, false, false)?;
        parser.skip();
        if parser.pos != parser.text.len() {
            return Err("Unexpected text after scalar".into());
        }
        Ok(value)
    }

    fn block_string(&mut self, header: &str, indent: usize) -> R<String> {
        let hc: Vec<char> = header.chars().collect();
        let rest: String = hc.iter().skip(1).collect();
        let digit = |c: char| ('1'..='9').contains(&c);
        let sign = |c: char| c == '+' || c == '-';
        let r: Vec<char> = rest.chars().collect();
        let valid = matches!(hc.first(), Some('|') | Some('>'))
            && match r.len() {
                0 => true,
                1 => digit(r[0]) || sign(r[0]),
                2 => (digit(r[0]) && sign(r[1])) || (sign(r[0]) && digit(r[1])),
                _ => false,
            };
        if !valid {
            return Err("Invalid block scalar header".into());
        }
        let style = hc[0];
        let chomp = if header.contains('+') {
            '+'
        } else if header.contains('-') {
            '-'
        } else {
            ' '
        };
        let explicit = hc.iter().find(|c| c.is_ascii_digit()).and_then(|c| c.to_digit(10)).map(|d| d as usize);
        let mut content_indent = explicit.map(|d| indent + d);
        let mut cursor = self.index;
        while cursor < self.lines.len() {
            let raw = &self.lines[cursor];
            if !strip(raw).is_empty() {
                let current = raw.len() - raw.trim_start_matches(' ').len();
                if current <= indent {
                    break;
                }
                if content_indent.is_none() {
                    content_indent = Some(current);
                }
                if current < content_indent.unwrap_or(0) {
                    break;
                }
            }
            cursor += 1;
        }
        let content_indent = content_indent.unwrap_or(indent + 2);
        let mut rows: Vec<String> =
            self.lines[self.index..cursor].iter().map(|raw| chars_from(raw, content_indent).to_string()).collect();
        // split('\n') produces a final sentinel, not an extra physical line.
        if cursor == self.lines.len() && !rows.is_empty() && self.lines.last().is_some_and(|l| l.is_empty()) {
            rows.pop();
        }
        self.index = cursor;
        let text = if style == '|' {
            rows.join("\n") + if rows.is_empty() { "" } else { "\n" }
        } else {
            let mut pieces = String::new();
            for (i, row) in rows.iter().enumerate() {
                pieces.push_str(row);
                if i + 1 == rows.len() {
                    pieces.push('\n');
                } else if !row.is_empty() && !rows[i + 1].is_empty() && !row.starts_with(' ') && !rows[i + 1].starts_with(' ') {
                    pieces.push(' ');
                } else if row.is_empty() && !rows[i + 1].is_empty() && i > 0 && !rows[i - 1].is_empty() && !rows[i - 1].starts_with(' ') {
                    // One empty line contributes one paragraph break, not two.
                } else {
                    pieces.push('\n');
                }
            }
            pieces
        };
        Ok(if chomp == '+' {
            text
        } else {
            text.trim_end_matches('\n').to_string() + if chomp != '-' && !rows.is_empty() { "\n" } else { "" }
        })
    }

    fn child(&mut self, rest: &str, indent: usize, depth: usize) -> R<Value> {
        if rest.starts_with('|') || rest.starts_with('>') {
            self.counter.tick(depth)?;
            return Ok(Value::String(self.block_string(rest, indent)?));
        }
        if !rest.is_empty() {
            return self.inline(rest, depth);
        }
        if let Some((fi, ft)) = self.peek()?
            && (fi > indent || (fi == indent && is_item(&ft))) {
                return self.block(fi, depth);
            }
        self.counter.tick(depth)?;
        Ok(Value::Null)
    }

    fn mapping(&mut self, indent: usize, depth: usize, mut first: Option<String>) -> R<Value> {
        let mut result = Map::new();
        loop {
            let text = if let Some(text) = first.take() {
                text
            } else {
                let Some((ri, rt)) = self.peek()? else { break };
                if ri < indent {
                    break;
                }
                if ri != indent {
                    return Err(format!("Line {}: unexpected indentation", self.index + 1));
                }
                if indent == 0 && (rt == "---" || rt == "...") {
                    break;
                }
                if is_item(&rt) {
                    break;
                }
                self.index += 1;
                rt
            };
            let Some(position) = colon(&text) else {
                return Err(format!("Line {}: expected a mapping entry", self.index));
            };
            let raw_key = strip(&text[..position]);
            if raw_key == "<<" {
                return Err("Merge keys are not supported".into());
            }
            let Value::String(key) = self.inline(raw_key, depth + 1)? else {
                return Err("Mapping keys must be strings; quote numeric keys".into());
            };
            if result.contains_key(&key) {
                return Err(format!("Duplicate mapping key: {key}"));
            }
            let value = self.child(strip(&text[position + 1..]), indent, depth + 1)?;
            result.insert(key, value);
        }
        Ok(Value::Object(result))
    }

    fn block(&mut self, indent: usize, depth: usize) -> R<Value> {
        let Some((_, text)) = self.peek()? else { return Ok(Value::Null) };
        if is_item(&text) {
            self.counter.tick(depth)?;
            let mut result = Vec::new();
            while let Some((ri, rt)) = self.peek()? {
                if ri < indent {
                    break;
                }
                if ri != indent || !is_item(&rt) {
                    if ri > indent {
                        return Err(format!("Line {}: unexpected list indentation", self.index + 1));
                    }
                    break;
                }
                let rest = strip(&rt[1..]).to_string();
                self.index += 1;
                if colon(&rest).is_some() {
                    self.counter.tick(depth + 1)?;
                    result.push(self.mapping(indent + 2, depth + 1, Some(rest))?);
                } else {
                    result.push(self.child(&rest, indent, depth + 1)?);
                }
            }
            return Ok(Value::Array(result));
        }
        if colon(&text).is_some() {
            self.counter.tick(depth)?;
            return self.mapping(indent, depth, None);
        }
        self.index += 1;
        self.child(&text, indent, depth)
    }
}

/// A Python `json` decode failure: fall back to the YAML lexer, or a `YamlError` raised from the hook.
enum JsonFail {
    Fallback,
    Hard(String),
}

/// `json.JSONDecoder(object_pairs_hook=..., parse_int=...).raw_decode` with the `visit` checks
/// recorded in pre-order (raised only when the whole document decodes).
struct Json<'a> {
    s: &'a str,
    b: &'a [u8],
    i: usize,
    nodes: usize,
    visit_error: Option<String>,
}

const JSON_RECURSION: usize = 900;

impl Json<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn visit(&mut self, depth: usize) {
        self.nodes += 1;
        if self.visit_error.is_none() && (depth > MAX_DEPTH || self.nodes > MAX_NODES) {
            self.visit_error = Some(LIMIT.into());
        }
    }
    fn fail_visit(&mut self, message: &str) {
        if self.visit_error.is_none() {
            self.visit_error = Some(message.into());
        }
    }
    fn hex4(&mut self) -> Result<u32, JsonFail> {
        let digits = self.s.get(self.i..self.i + 4).ok_or(JsonFail::Fallback)?;
        if !digits.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(JsonFail::Fallback);
        }
        self.i += 4;
        u32::from_str_radix(digits, 16).map_err(|_| JsonFail::Fallback)
    }
    /// A JSON string as code points (lone surrogates kept, as Python strings keep them).
    fn string(&mut self) -> Result<Vec<u32>, JsonFail> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            let c = self.peek().ok_or(JsonFail::Fallback)?;
            match c {
                b'"' => {
                    self.i += 1;
                    return Ok(out);
                }
                b'\\' => {
                    let e = *self.b.get(self.i + 1).ok_or(JsonFail::Fallback)?;
                    self.i += 2;
                    let v = match e {
                        b'"' => 34,
                        b'\\' => 92,
                        b'/' => 47,
                        b'b' => 8,
                        b'f' => 12,
                        b'n' => 10,
                        b'r' => 13,
                        b't' => 9,
                        b'u' => {
                            let v = self.hex4()?;
                            if (0xd800..0xdc00).contains(&v) && self.s[self.i..].starts_with("\\u") && self.i + 6 < self.b.len() {
                                let save = self.i;
                                self.i += 2;
                                let low = self.hex4()?;
                                if (0xdc00..0xe000).contains(&low) {
                                    out.push(0x10000 + ((v - 0xd800) << 10) + (low - 0xdc00));
                                    continue;
                                }
                                self.i = save;
                            }
                            v
                        }
                        _ => return Err(JsonFail::Fallback),
                    };
                    out.push(v);
                }
                c if c < 0x20 => return Err(JsonFail::Fallback),
                _ => {
                    let ch = self.s[self.i..].chars().next().ok_or(JsonFail::Fallback)?;
                    out.push(ch as u32);
                    self.i += ch.len_utf8();
                }
            }
        }
    }
    fn text(&mut self, units: &[u32]) -> String {
        join_surrogates(units).unwrap_or_else(|| {
            self.fail_visit("Unpaired Unicode surrogate");
            units.iter().map(|&u| char::from_u32(u).unwrap_or('\u{fffd}')).collect()
        })
    }
    fn literal(&mut self, word: &str) -> Result<(), JsonFail> {
        if self.s[self.i..].starts_with(word) {
            self.i += word.len();
            Ok(())
        } else {
            Err(JsonFail::Fallback)
        }
    }
    fn number(&mut self, depth: usize) -> Result<Value, JsonFail> {
        let (b, n, start) = (self.b, self.b.len(), self.i);
        let mut i = start;
        if b[i] == b'-' {
            i += 1;
            if i >= n {
                return Err(JsonFail::Fallback);
            }
        }
        if (b'1'..=b'9').contains(&b[i]) {
            i += 1;
            while i < n && b[i].is_ascii_digit() {
                i += 1;
            }
        } else if b[i] == b'0' {
            i += 1;
        } else {
            return Err(JsonFail::Fallback);
        }
        let mut is_float = false;
        if i + 1 < n && b[i] == b'.' && b[i + 1].is_ascii_digit() {
            is_float = true;
            i += 2;
            while i < n && b[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i + 1 < n && (b[i] == b'e' || b[i] == b'E') {
            let e_start = i;
            i += 1;
            if i + 1 < n && (b[i] == b'-' || b[i] == b'+') {
                i += 1;
            }
            while i < n && b[i].is_ascii_digit() {
                i += 1;
            }
            if b[i - 1].is_ascii_digit() {
                is_float = true;
            } else {
                i = e_start;
            }
        }
        self.i = i;
        let s = self.s;
        let text = &s[start..i];
        self.visit(depth);
        if is_float {
            let x: f64 = text.parse().map_err(|_| JsonFail::Fallback)?;
            if !x.is_finite() {
                self.fail_visit("Nonfinite numbers are not permitted");
                return Ok(Value::Null);
            }
            return Ok(num(x));
        }
        if text == "-0" {
            return Ok(num(-0.0));
        }
        int_value(text).ok_or(JsonFail::Fallback)
    }
    fn value(&mut self, depth: usize) -> Result<Value, JsonFail> {
        if depth > JSON_RECURSION {
            return Err(JsonFail::Hard(LIMIT.into()));
        }
        let c = self.peek().ok_or(JsonFail::Fallback)?;
        match c {
            b'"' => {
                self.visit(depth);
                let units = self.string()?;
                Ok(Value::String(self.text(&units)))
            }
            b'{' => {
                self.visit(depth);
                self.i += 1;
                self.ws();
                let mut pairs: Vec<(Vec<u32>, String, Value)> = Vec::new();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                } else {
                    loop {
                        if self.peek() != Some(b'"') {
                            return Err(JsonFail::Fallback);
                        }
                        self.visit(depth + 1);
                        let units = self.string()?;
                        let key = self.text(&units);
                        self.ws();
                        if self.peek() != Some(b':') {
                            return Err(JsonFail::Fallback);
                        }
                        self.i += 1;
                        self.ws();
                        let v = self.value(depth + 1)?;
                        pairs.push((units, key, v));
                        self.ws();
                        match self.peek() {
                            Some(b'}') => {
                                self.i += 1;
                                break;
                            }
                            Some(b',') => {
                                self.i += 1;
                                self.ws();
                            }
                            _ => return Err(JsonFail::Fallback),
                        }
                    }
                }
                // object_pairs_hook: duplicate keys raise when the object closes.
                let mut map = Map::new();
                let mut seen: Vec<&Vec<u32>> = Vec::new();
                for (units, key, _) in &pairs {
                    if seen.contains(&units) {
                        return Err(JsonFail::Hard(format!("Duplicate mapping key: {key}")));
                    }
                    seen.push(units);
                }
                for (_, key, v) in pairs {
                    map.insert(key, v);
                }
                Ok(Value::Object(map))
            }
            b'[' => {
                self.visit(depth);
                self.i += 1;
                self.ws();
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(Value::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.ws();
                    match self.peek() {
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Value::Array(items));
                        }
                        Some(b',') => {
                            self.i += 1;
                            self.ws();
                        }
                        _ => return Err(JsonFail::Fallback),
                    }
                }
            }
            b'n' => {
                self.literal("null")?;
                self.visit(depth);
                Ok(Value::Null)
            }
            b't' => {
                self.literal("true")?;
                self.visit(depth);
                Ok(Value::Bool(true))
            }
            b'f' => {
                self.literal("false")?;
                self.visit(depth);
                Ok(Value::Bool(false))
            }
            b'N' | b'I' => {
                self.literal(if c == b'N' { "NaN" } else { "Infinity" })?;
                self.visit(depth);
                self.fail_visit("Nonfinite numbers are not permitted");
                Ok(Value::Null)
            }
            b'-' if self.s[self.i..].starts_with("-Infinity") => {
                self.i += "-Infinity".len();
                self.visit(depth);
                self.fail_visit("Nonfinite numbers are not permitted");
                Ok(Value::Null)
            }
            _ => self.number(depth),
        }
    }
}

/// `_json_flow(text)`: `None` when the document is not a complete JSON value (YAML lexer follows).
fn json_flow(text: &str) -> R<Option<Value>> {
    let candidate = text.trim_start_matches(['\r', '\n']);
    if !candidate.starts_with('{') && !candidate.starts_with('[') {
        return Ok(None);
    }
    let mut parser = Json { s: candidate, b: candidate.as_bytes(), i: 0, nodes: 0, visit_error: None };
    let value = match parser.value(0) {
        Ok(v) => v,
        Err(JsonFail::Fallback) => return Ok(None),
        Err(JsonFail::Hard(message)) => return Err(message),
    };
    let tail = &candidate[parser.i..];
    if !tail.chars().all(|c| matches!(c, ' ' | '\t' | '\r' | '\n')) {
        return Ok(None);
    }
    // Tabs inside a flow collection are whitespace, but a later document line cannot use tabs as indentation.
    if tail.replace("\r\n", "\n").replace('\r', "\n").split('\n').skip(1).any(|line| line.contains('\t')) {
        return Err("Tabs cannot indent YAML".into());
    }
    if let Some(message) = parser.visit_error {
        return Err(message);
    }
    Ok(Some(value))
}

/// `yaml_io.loads(text)`: one inert YAML data document.
pub(super) fn loads(text: &str) -> R<Value> {
    if text.len() > MAX_BYTES {
        return Err("YAML byte limit exceeded".into());
    }
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    if text.chars().any(|c| matches!(c as u32, 0x00..=0x08 | 0x0b | 0x0c | 0x0e..=0x1f)) {
        return Err("Unescaped control character".into());
    }
    if let Some(value) = json_flow(text)? {
        return Ok(value);
    }
    let lines = text.replace("\r\n", "\n").replace('\r', "\n").split('\n').map(str::to_string).collect();
    let mut reader = Reader { lines, index: 0, counter: Counter { nodes: 0 } };
    let mut first = reader.peek()?;
    if first.as_ref().is_some_and(|(i, t)| *i == 0 && t == "---") {
        reader.index += 1;
        first = reader.peek()?;
    }
    let Some((first_indent, first_text)) = first else {
        reader.counter.tick(0)?;
        return Ok(Value::Null);
    };
    if first_indent == 0 && first_text == "..." {
        reader.counter.tick(0)?;
        reader.index += 1;
        if reader.peek()?.is_some() {
            return Err("Unexpected content after document end".into());
        }
        return Ok(Value::Null);
    }
    if first_indent != 0 {
        return Err("Root document must start without indentation".into());
    }
    let value = reader.block(0, 0)?;
    let mut tail = reader.peek()?;
    if tail.as_ref().is_some_and(|(i, t)| *i == 0 && t == "...") {
        reader.index += 1;
        tail = reader.peek()?;
    }
    if tail.is_some() {
        return Err(format!("Line {}: unexpected trailing document content", reader.index + 1));
    }
    Ok(value)
}
