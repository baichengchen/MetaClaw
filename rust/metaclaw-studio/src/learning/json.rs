//! JSON numbers as `JSON.parse(JSON.stringify(x))` would see them.
//! Non-finite values become a private marker so the original finite-tree
//! refusals still apply after the result tree is assembled.
use serde_json::{Map, Value};

const NON_FINITE: &str = "\u{0}metaclaw-learning-non-finite";
pub fn num(x: f64) -> Value {
    if !x.is_finite() {
        return Value::String(NON_FINITE.into());
    }
    if x == x.trunc() && x.abs() < 1e21 {
        if x == 0.0 {
            return Value::from(0u64);
        }
        if x > 0.0 && x < 18_446_744_073_709_551_616.0 {
            return Value::from(x as u64);
        }
        if (-9_223_372_036_854_775_808.0..0.0).contains(&x) {
            return Value::from(x as i64);
        }
    }
    serde_json::Number::from_f64(x).map_or(Value::Null, Value::Number)
}
pub fn opt(x: Option<f64>) -> Value {
    x.map_or(Value::Null, num)
}
pub fn nums(xs: &[f64]) -> Value {
    Value::Array(xs.iter().copied().map(num).collect())
}
pub fn strs(xs: &[&str]) -> Value {
    Value::Array(xs.iter().map(|s| Value::from(*s)).collect())
}
/// True when every number in the tree is finite (original `check`/`finiteTree`).
pub fn finite_tree(v: &Value) -> bool {
    match v {
        Value::String(s) => s != NON_FINITE,
        Value::Array(a) => a.iter().all(finite_tree),
        Value::Object(o) => o.values().all(finite_tree),
        _ => true,
    }
}
pub fn check(v: &Value, label: &str) -> Result<(), String> {
    if finite_tree(v) {
        Ok(())
    } else {
        Err(format!("{label} must be a finite number"))
    }
}
/// Object from ordered pairs.
pub fn obj<const N: usize>(pairs: [(&str, Value); N]) -> Value {
    let mut m = Map::new();
    for (k, v) in pairs {
        m.insert(k.into(), v);
    }
    Value::Object(m)
}
/// `{...base, ...extra}` for two objects.
pub fn merge(base: &Value, extra: Value) -> Value {
    let mut m = base.as_object().cloned().unwrap_or_default();
    if let Value::Object(e) = extra {
        m.extend(e);
    }
    Value::Object(m)
}
/// `({intermediates, ...result} = sample)`.
pub fn split_intermediates(sample: Value) -> (Value, Value) {
    let mut m = match sample {
        Value::Object(m) => m,
        other => return (other, Value::Object(Map::new())),
    };
    let intermediates = m.remove("intermediates").unwrap_or(Value::Null);
    (Value::Object(m), intermediates)
}
/// ECMAScript `String(n)` for the integer-or-non-finite values used in messages.
pub fn js_integer_text(n: f64) -> String {
    if n.is_nan() {
        "NaN".into()
    } else if n.is_infinite() {
        if n > 0.0 { "Infinity" } else { "-Infinity" }.into()
    } else if n == 0.0 {
        "0".into()
    } else if n.abs() < 1e21 {
        format!("{n}")
    } else {
        let s = format!("{n:e}");
        s.replacen('e', "e+", 1).replace("e+-", "e-")
    }
}
