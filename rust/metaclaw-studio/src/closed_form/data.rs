//! Ordered plain data and the JavaScript projections the original reader relies on.
use serde_json::Value;
use std::cmp::Ordering;
use std::fmt::Write;

/// JSON data in JavaScript own-property order. The workspace `serde_json` map is
/// key-sorted, so search text, exports and first-error order are computed here.
/// `Undefined` only appears while projecting a caller-supplied entry into a skill.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    List(Vec<Data>),
    Map(Vec<(String, Data)>),
}

fn array_index(key: &str) -> Option<u32> {
    if key.is_empty()
        || key.len() > 10
        || !key.bytes().all(|b| b.is_ascii_digit())
        || (key.len() > 1 && key.starts_with('0'))
    {
        return None;
    }
    key.parse::<u64>()
        .ok()
        .filter(|n| *n < u64::from(u32::MAX))
        .map(|n| n as u32)
}

pub fn map<K: Into<String>>(pairs: Vec<(K, Data)>) -> Data {
    Data::object(pairs.into_iter().map(|(k, v)| (k.into(), v)).collect())
}
pub fn text(s: &str) -> Data {
    Data::Text(s.to_string())
}
pub fn texts(items: &[&str]) -> Data {
    Data::List(items.iter().map(|s| text(s)).collect())
}
pub fn count(n: usize) -> Data {
    Data::Number(n as f64)
}

impl Data {
    /// JavaScript property order: array-index keys ascending, then insertion order.
    pub fn object(mut pairs: Vec<(String, Data)>) -> Data {
        pairs.sort_by_key(|(k, _)| array_index(k).map_or((1u8, 0u32), |i| (0, i)));
        Data::Map(pairs)
    }
    pub fn get(&self, key: &str) -> Option<&Data> {
        match self {
            Data::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    /// JavaScript property read on a non-nullish value; missing reads are `undefined`.
    pub fn prop(&self, key: &str) -> Data {
        self.get(key).cloned().unwrap_or(Data::Undefined)
    }
    pub fn text(&self) -> Option<&str> {
        match self {
            Data::Text(s) => Some(s),
            _ => None,
        }
    }
    pub fn list(&self) -> &[Data] {
        match self {
            Data::List(v) => v,
            _ => &[],
        }
    }
    pub fn str_at(&self, key: &str) -> &str {
        self.get(key).and_then(Data::text).unwrap_or("")
    }
    pub fn list_at(&self, key: &str) -> &[Data] {
        self.get(key).map(Data::list).unwrap_or_default()
    }
    pub fn strings_at(&self, key: &str) -> Vec<&str> {
        self.list_at(key).iter().filter_map(Data::text).collect()
    }

    pub fn from_json(v: &Value) -> Data {
        match v {
            Value::Null => Data::Null,
            Value::Bool(b) => Data::Bool(*b),
            Value::Number(n) => Data::Number(n.as_f64().unwrap_or_default()),
            Value::String(s) => Data::Text(s.clone()),
            Value::Array(a) => Data::List(a.iter().map(Data::from_json).collect()),
            Value::Object(m) => Data::object(
                m.iter()
                    .map(|(k, v)| (k.clone(), Data::from_json(v)))
                    .collect(),
            ),
        }
    }
    /// JSON value; `undefined` properties are omitted and `undefined` items become null.
    pub fn to_json(&self) -> Value {
        match self {
            Data::Undefined | Data::Null => Value::Null,
            Data::Bool(b) => Value::Bool(*b),
            Data::Number(x) => {
                if x.fract() == 0.0 && x.abs() <= 9_007_199_254_740_992.0 {
                    Value::from(*x as i64)
                } else {
                    serde_json::Number::from_f64(*x).map_or(Value::Null, Value::Number)
                }
            }
            Data::Text(s) => Value::String(s.clone()),
            Data::List(v) => Value::Array(v.iter().map(Data::to_json).collect()),
            Data::Map(m) => Value::Object(
                m.iter()
                    .filter(|(_, v)| !matches!(v, Data::Undefined))
                    .map(|(k, v)| (k.clone(), v.to_json()))
                    .collect(),
            ),
        }
    }
    /// Order-preserving YAML value for exports.
    pub fn to_yaml(&self) -> serde_yaml_ng::Value {
        use serde_yaml_ng::Value as Y;
        match self {
            Data::Undefined | Data::Null => Y::Null,
            Data::Bool(b) => Y::Bool(*b),
            Data::Number(x) => {
                if x.fract() == 0.0 && x.abs() <= 9_007_199_254_740_992.0 {
                    Y::Number((*x as i64).into())
                } else {
                    Y::Number((*x).into())
                }
            }
            Data::Text(s) => Y::String(s.clone()),
            Data::List(v) => Y::Sequence(v.iter().map(Data::to_yaml).collect()),
            Data::Map(m) => Y::Mapping(
                m.iter()
                    .filter(|(_, v)| !matches!(v, Data::Undefined))
                    .map(|(k, v)| (Y::String(k.clone()), v.to_yaml()))
                    .collect(),
            ),
        }
    }
    /// `JSON.stringify(value)` or, when `pretty`, `JSON.stringify(value, null, 2)`.
    pub fn stringify(&self, pretty: bool) -> String {
        let mut out = String::new();
        self.write(&mut out, pretty, 0);
        out
    }
    fn write(&self, out: &mut String, pretty: bool, level: usize) {
        let newline = |out: &mut String, level: usize| {
            if pretty {
                out.push('\n');
                out.push_str(&"  ".repeat(level));
            }
        };
        match self {
            Data::Undefined | Data::Null => out.push_str("null"),
            Data::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Data::Number(x) => out.push_str(&js_number(*x)),
            Data::Text(s) => quote(s, out),
            Data::List(v) if v.is_empty() => out.push_str("[]"),
            Data::List(v) => {
                out.push('[');
                for (i, item) in v.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    newline(out, level + 1);
                    item.write(out, pretty, level + 1);
                }
                newline(out, level);
                out.push(']');
            }
            Data::Map(m) => {
                let fields: Vec<_> = m
                    .iter()
                    .filter(|(_, v)| !matches!(v, Data::Undefined))
                    .collect();
                if fields.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    newline(out, level + 1);
                    quote(k, out);
                    out.push(':');
                    if pretty {
                        out.push(' ');
                    }
                    v.write(out, pretty, level + 1);
                }
                newline(out, level);
                out.push('}');
            }
        }
    }
}

fn quote(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `Number.prototype.toString()` for finite and nonfinite values.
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
    if (1e-6..1e21).contains(&x.abs()) {
        return format!("{x}");
    }
    let s = format!("{x:e}");
    match s.split_once('e') {
        Some((m, e)) if !e.starts_with('-') => format!("{m}e+{e}"),
        _ => s,
    }
}

/// JavaScript `String(value)`.
pub fn js_string(v: &Data) -> String {
    match v {
        Data::Undefined => "undefined".into(),
        Data::Null => "null".into(),
        Data::Bool(b) => b.to_string(),
        Data::Number(x) => js_number(*x),
        Data::Text(s) => s.clone(),
        Data::List(items) => items
            .iter()
            .map(|i| match i {
                Data::Undefined | Data::Null => String::new(),
                i => js_string(i),
            })
            .collect::<Vec<_>>()
            .join(","),
        Data::Map(_) => "[object Object]".into(),
    }
}

/// ECMAScript WhiteSpace and LineTerminator (`\s`, `trim`); excludes U+0085.
pub fn js_space(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n'
            | '\u{b}'
            | '\u{c}'
            | '\r'
            | ' '
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
            | '\u{feff}'
    )
}
pub fn js_trim(s: &str) -> &str {
    s.trim_matches(js_space)
}

/// Parse an owned YAML document into ordered data. Tags, nonfinite numbers and
/// collection keys reject; scalar keys become JavaScript property names.
pub fn from_yaml(source: &str) -> Result<Data, String> {
    let value: serde_yaml_ng::Value =
        serde_yaml_ng::from_str(source).map_err(|e| format!("Invalid closed-form YAML: {e}"))?;
    from_yaml_value(&value, 0)
}
fn from_yaml_value(v: &serde_yaml_ng::Value, depth: usize) -> Result<Data, String> {
    use serde_yaml_ng::Value as Y;
    if depth > 64 {
        return Err("Closed-form YAML nesting exceeds 64 levels".into());
    }
    Ok(match v {
        Y::Null => Data::Null,
        Y::Bool(b) => Data::Bool(*b),
        Y::Number(n) => match n.as_f64() {
            Some(x) if x.is_finite() => Data::Number(x),
            _ => return Err("Closed-form YAML numbers must be finite".into()),
        },
        Y::String(s) => Data::Text(s.clone()),
        Y::Sequence(items) => Data::List(
            items
                .iter()
                .map(|i| from_yaml_value(i, depth + 1))
                .collect::<Result<_, _>>()?,
        ),
        Y::Mapping(m) => {
            let mut pairs = Vec::with_capacity(m.len());
            for (k, v) in m {
                let key = match k {
                    Y::String(s) => s.clone(),
                    Y::Number(n) => js_number(n.as_f64().unwrap_or(f64::NAN)),
                    Y::Bool(b) => b.to_string(),
                    Y::Null => "null".into(),
                    _ => return Err("Closed-form YAML mapping keys must be scalars".into()),
                };
                pairs.push((key, from_yaml_value(v, depth + 1)?));
            }
            Data::object(pairs)
        }
        Y::Tagged(_) => return Err("Closed-form YAML tags are unsupported".into()),
    })
}

const PUNCTUATION: &str =
    "_-\u{2010}\u{2011}\u{2012}\u{2013}\u{2014}\u{2015},;:!¡?¿.…·'‘’‚‹›\"“”„«»()[]{}§¶@*/\\&#%‰†‡•`´˜^¯¨°©®";
const SYMBOLS: &str = "+±÷×<=>¬|¦~¤¢$£¥€";
const ACCENTED: [(&str, char); 19] = [
    ("àáâãäåāăą", 'a'),
    ("çćĉċč", 'c'),
    ("ďđ", 'd'),
    ("èéêëēĕėęě", 'e'),
    ("ĝğġģ", 'g'),
    ("ĥħ", 'h'),
    ("ìíîïĩīĭįı", 'i'),
    ("ĵ", 'j'),
    ("ķ", 'k'),
    ("ĺļľŀł", 'l'),
    ("ñńņňŉ", 'n'),
    ("òóôõöøōŏő", 'o'),
    ("ŕŗř", 'r'),
    ("śŝşš", 's'),
    ("ţťŧ", 't'),
    ("ùúûüũūŭůűų", 'u'),
    ("ŵ", 'w'),
    ("ýÿŷ", 'y'),
    ("źżž", 'z'),
];

fn elements(s: &str) -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.chars() {
        let lower = c.to_lowercase().next().unwrap_or(c);
        let tertiary = u32::from(lower != c);
        if js_space(c) {
            out.push([0x0100_0000 + (c as u32).min(0xffff), 0, 0]);
        } else if let Some(i) = PUNCTUATION.chars().position(|p| p == c) {
            out.push([0x0200_0000 + i as u32, 0, 0]);
        } else if let Some(i) = SYMBOLS.chars().position(|p| p == c) {
            out.push([0x0300_0000 + i as u32, 0, 0]);
        } else if let Some(d) = c.to_digit(10) {
            out.push([0x0400_0000 + d, 0, 0]);
        } else if lower.is_ascii_lowercase() {
            out.push([0x0500_0000 + lower as u32, 0, tertiary]);
        } else if lower == 'ß' {
            out.extend([[0x0500_0000 + 's' as u32, 1, 0]; 2]);
        } else if lower == 'æ' || lower == 'œ' {
            let first = if lower == 'æ' { 'a' } else { 'o' };
            out.push([0x0500_0000 + first as u32, 1, tertiary]);
            out.push([0x0500_0000 + 'e' as u32, 1, tertiary]);
        } else if let Some((accents, base)) = ACCENTED.iter().find(|(a, _)| a.contains(lower)) {
            let accent = accents.chars().position(|a| a == lower).unwrap_or(0) as u32 + 1;
            out.push([0x0500_0000 + *base as u32, accent, tertiary]);
        } else if ('\u{3b1}'..='\u{3c9}').contains(&lower) {
            let base = if lower == 'ς' { 'σ' } else { lower };
            out.push([0x0600_0000 + base as u32, u32::from(lower == 'ς'), tertiary]);
        } else if c.is_alphanumeric() {
            out.push([0x0700_0000 + lower as u32, 0, tertiary]);
        } else {
            out.push([0x0380_0000 + c as u32, 0, 0]);
        }
    }
    out
}

/// Approximates Node's default `String.prototype.localeCompare` (ICU root
/// collation) for catalog labels: non-ignorable punctuation before digits and
/// letters, case-insensitive letters, accents second and lowercase first.
/// Equal collation keys return `Equal`, so a stable sort keeps insertion order.
pub fn locale_compare(a: &str, b: &str) -> Ordering {
    let (x, y) = (elements(a), elements(b));
    for level in 0..3 {
        let order = x.iter().map(|w| w[level]).cmp(y.iter().map(|w| w[level]));
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}
