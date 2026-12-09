//! Metamaterial cube scene, catalogue, field metrics and qualification, ported from the Python solver.
//!
//! Port of `python/metaclaw_solvers/harp/metamaterial/` (HARP-011 discovery
//! numerics). Everything here is static construction or pure arithmetic on
//! records: no submodule starts a propagation. Native execution, the resident
//! mask-swap session, the worker process and the campaign journal are owned by
//! the Rust runtime (`metaclaw-runtime` ado_service / studio_service); the edit
//! catalogue enumeration is `metaclaw-runtime::ado_service::catalogue` and the
//! exact lowering is [`crate::scene::CatalogueSupport`].
//!
//! Python semantics that matter for byte-level parity are kept explicitly:
//! integer versus float JSON numbers, `round(x, 12)`, round-half-even, NaN
//! propagation of numpy `max`, Python `max`/`min` tie rules, and Python value
//! equality. serde_json in this workspace stores objects in key order, so a
//! policy object's insertion order is not available; where Python iterates a
//! policy dict (gate checks) the Rust port iterates keys in lexicographic order.
use serde_json::Value;

pub mod catalogue;
pub mod fields;
pub mod observer;
pub mod qualification;
pub mod refinement;
pub mod resources;
pub mod scene;

pub type Result<T> = core::result::Result<T, String>;

/// Python `round(x, 12)`: correctly rounded to 12 decimals and parsed back.
pub fn round12(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.12}").parse().unwrap_or(x)
}

/// Python `repr(float)` (shortest round-trip, Python exponent rules).
pub fn py_repr_f64(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0. { "inf".into() } else { "-inf".into() };
    }
    if x == 0. {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let text = format!("{x:e}");
    let (mantissa, exponent) = text.split_once('e').expect("LowerExp has an exponent");
    let exponent: i32 = exponent.parse().expect("LowerExp exponent");
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let decpt = exponent + 1;
    let mut out = String::from(if negative { "-" } else { "" });
    if -4 < decpt && decpt <= 16 {
        let n = digits.len() as i32;
        if decpt <= 0 {
            out.push_str("0.");
            out.push_str(&"0".repeat((-decpt) as usize));
            out.push_str(&digits);
        } else if decpt >= n {
            out.push_str(&digits);
            out.push_str(&"0".repeat((decpt - n) as usize));
            out.push_str(".0");
        } else {
            out.push_str(&digits[..decpt as usize]);
            out.push('.');
            out.push_str(&digits[decpt as usize..]);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        out.push_str(&format!("e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs()));
    }
    out
}

/// Python `repr` of a JSON value (lists, strings, None, numbers).
pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => i.to_string(),
            (_, Some(u)) => u.to_string(),
            _ => py_repr_f64(n.as_f64().unwrap_or(f64::NAN)),
        },
        Value::String(s) => py_repr_str(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("'{k}': {}", py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python `repr` of text: single quotes unless only a double quote avoids escaping.
fn py_repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `str` of a JSON value (strings unquoted).
pub fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// Python `==` on JSON values: numbers (and booleans) compare by value.
pub fn py_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            match (x.as_i64(), y.as_i64(), x.as_u64(), y.as_u64()) {
                (Some(p), Some(q), _, _) => p == q,
                (_, _, Some(p), Some(q)) => p == q,
                _ => x.as_f64() == y.as_f64(),
            }
        }
        (Value::Bool(_) | Value::Number(_), Value::Bool(_) | Value::Number(_)) => {
            number(a) == number(b)
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| py_eq(v, w)))
        }
        _ => a == b,
    }
}

/// Python truthiness of a JSON value.
pub fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// numpy `max` over a nonempty sequence: NaN propagates.
pub fn np_max(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut out = f64::NEG_INFINITY;
    let mut any = false;
    for v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        any = true;
        if v > out {
            out = v;
        }
    }
    if any { out } else { f64::NAN }
}

/// Python builtin `max(a, b)`: the first argument unless the second is greater.
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
