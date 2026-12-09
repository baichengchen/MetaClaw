//! Python built-in semantics the original operations depend on: `float()` / `int()` of decoded
//! values, `repr`, `format(x, ".Nf" / ".Ne")`, `str.isspace` / `strip` / `splitlines`, item
//! access and iteration of decoded values, and the codec error messages.
use super::super::pyfmt::{py_float, py_str};
use serde_json::Value;

pub(super) type R<T> = Result<T, String>;

/// `str.isspace` for one character (Unicode White_Space plus U+001C..U+001F).
pub(super) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub(super) fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

pub(super) fn lstrip(s: &str) -> &str {
    s.trim_start_matches(is_space)
}

pub(super) fn rstrip(s: &str) -> &str {
    s.trim_end_matches(is_space)
}

/// `str.splitlines()` (no trailing empty piece; `\r\n` is one boundary).
pub(super) fn splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes: Vec<(usize, char)> = s.char_indices().collect();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let (pos, c) = bytes[i];
        let boundary = matches!(
            c,
            '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        );
        if boundary {
            out.push(&s[start..pos]);
            let mut next = pos + c.len_utf8();
            if c == '\r' && i + 1 < bytes.len() && bytes[i + 1].1 == '\n' {
                next += 1;
                i += 1;
            }
            start = next;
        }
        i += 1;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Python type name of a decoded value.
pub(super) fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Approximation of `str.isprintable` for one character (controls, separators and format characters).
fn printable(c: char) -> bool {
    let v = c as u32;
    !(v < 0x20
        || (0x7f..=0xa0).contains(&v)
        || v == 0xad
        || v == 0x1680
        || (0x2000..=0x200f).contains(&v)
        || (0x2028..=0x202f).contains(&v)
        || (0x205f..=0x2064).contains(&v)
        || (0x2066..=0x206f).contains(&v)
        || v == 0x3000
        || v == 0xfeff
        || (0xe000..=0xf8ff).contains(&v)
        || (0xfff9..=0xfffb).contains(&v))
}

/// `repr(str)`.
pub(super) fn str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if !printable(c) => out.push_str(&char_escape(c)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `\xNN`, `\uNNNN` or `\UNNNNNNNN` of one character.
pub(super) fn char_escape(c: char) -> String {
    let v = c as u32;
    if v < 0x100 {
        format!("\\x{v:02x}")
    } else if v < 0x10000 {
        format!("\\u{v:04x}")
    } else {
        format!("\\U{v:08x}")
    }
}

/// `repr(value)` of a decoded value (mapping order is the decoded order).
pub(super) fn repr(v: &Value) -> String {
    match v {
        Value::String(s) => str_repr(s),
        Value::Array(items) => format!("[{}]", items.iter().map(repr).collect::<Vec<_>>().join(", ")),
        Value::Object(map) => {
            format!("{{{}}}", map.iter().map(|(k, v)| format!("{}: {}", str_repr(k), repr(v))).collect::<Vec<_>>().join(", "))
        }
        other => py_str(other),
    }
}

/// `float(value)`.
pub(super) fn float_of(v: &Value) -> R<f64> {
    match v {
        Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        Value::Number(n) => Ok(n.as_f64().unwrap_or(f64::NAN)),
        Value::String(s) => py_float(v).ok_or_else(|| format!("ValueError: could not convert string to float: {}", str_repr(s))),
        other => Err(format!(
            "TypeError: float() argument must be a string or a real number, not '{}'",
            type_name(other)
        )),
    }
}

/// `int(text)` for a string (base 10, surrounding whitespace, single underscores between digits).
fn int_of_str(s: &str) -> Option<i64> {
    let t = strip(s);
    let (neg, body) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
        return None;
    }
    let digits: String = body.chars().filter(|&c| c != '_').collect();
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let value: i64 = digits.parse().ok()?;
    Some(if neg { -value } else { value })
}

/// `int(value)`.
pub(super) fn int_of(v: &Value) -> R<i64> {
    match v {
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                return Ok(i);
            }
            if let Some(u) = n.as_u64() {
                return i64::try_from(u).map_err(|_| "OverflowError: Python int too large to convert to C long".to_string());
            }
            let f = n.as_f64().unwrap_or(f64::NAN);
            if f.is_nan() {
                Err("ValueError: cannot convert float NaN to integer".into())
            } else if f.is_infinite() {
                Err("OverflowError: cannot convert float infinity to integer".into())
            } else {
                Ok(f.trunc() as i64)
            }
        }
        Value::String(s) => {
            int_of_str(s).ok_or_else(|| format!("ValueError: invalid literal for int() with base 10: {}", str_repr(s)))
        }
        other => Err(format!(
            "TypeError: int() argument must be a string, a bytes-like object or a real number, not '{}'",
            type_name(other)
        )),
    }
}

/// `format(x, ".{prec}f")` for a float.
pub(super) fn fixed(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let body = format!("{:.*}", prec, x.abs());
    if x.is_sign_negative() {
        format!("-{body}")
    } else {
        body
    }
}

/// `format(x, ".{prec}e")` for a float (sign, mantissa, `e`, signed exponent of at least two digits).
pub(super) fn exp(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let s = format!("{:.*e}", prec, x.abs());
    let (mant, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    let sign = if x.is_sign_negative() { "-" } else { "" };
    format!("{sign}{mant}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// A Python number decoded from JSON (`bool` is an `int`).
#[derive(Clone, Copy, Debug)]
pub(super) enum Num {
    Int(i128),
    Float(f64),
}

impl Num {
    pub(super) fn of(v: &Value) -> Option<Num> {
        match v {
            Value::Bool(b) => Some(Num::Int(i128::from(*b))),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Some(Num::Int(i128::from(i)))
                } else if let Some(u) = n.as_u64() {
                    Some(Num::Int(i128::from(u)))
                } else {
                    n.as_f64().map(Num::Float)
                }
            }
            _ => None,
        }
    }
    pub(super) fn f(self) -> f64 {
        match self {
            Num::Int(i) => i as f64,
            Num::Float(x) => x,
        }
    }
}

/// `format(value, ".{prec}f")` for a decoded value, with the source's errors for non-numbers.
pub(super) fn format_fixed(v: &Value, prec: usize) -> R<String> {
    match Num::of(v) {
        Some(n) => Ok(fixed(n.f(), prec)),
        None => Err(match v {
            Value::String(_) => "ValueError: Unknown format code 'f' for object of type 'str'".to_string(),
            other => format!("TypeError: unsupported format string passed to {}.__format__", type_name(other)),
        }),
    }
}

/// `a - b` for decoded numbers.
pub(super) fn sub(a: &Value, b: &Value) -> R<Value> {
    match (Num::of(a), Num::of(b)) {
        (Some(Num::Int(x)), Some(Num::Int(y))) => Ok(Value::from((x - y) as i64)),
        (Some(x), Some(y)) => Ok(super::super::pyfmt::num(x.f() - y.f())),
        _ => Err(format!(
            "TypeError: unsupported operand type(s) for -: '{}' and '{}'",
            type_name(a),
            type_name(b)
        )),
    }
}

/// `a * k` for a decoded number and an integer.
pub(super) fn mul(a: &Value, k: i64) -> R<Value> {
    match (Num::of(a), a) {
        (Some(Num::Int(x)), _) => Ok(Value::from((x * i128::from(k)) as i64)),
        (Some(Num::Float(x)), _) => Ok(super::super::pyfmt::num(x * k as f64)),
        // Sequence repetition; the following numeric format then rejects it as the source does.
        (None, Value::String(s)) => Ok(Value::String(s.repeat(k.max(0) as usize))),
        (None, Value::Array(items)) => {
            Ok(Value::Array(items.iter().cloned().cycle().take(items.len() * k.max(0) as usize).collect()))
        }
        (None, other) => Err(format!("TypeError: unsupported operand type(s) for *: '{}' and 'int'", type_name(other))),
    }
}

/// `value[key]` for a string key.
pub(super) fn item<'a>(v: &'a Value, key: &str) -> R<&'a Value> {
    match v {
        Value::Object(map) => map.get(key).ok_or_else(|| format!("KeyError: {}", str_repr(key))),
        Value::Array(_) => Err("TypeError: list indices must be integers or slices, not str".into()),
        Value::String(_) => Err("TypeError: string indices must be integers, not 'str'".into()),
        other => Err(format!("TypeError: '{}' object is not subscriptable", type_name(other))),
    }
}

/// `mapping.get(key)` (`None` when absent); non-mappings have no `get`.
pub(super) fn get<'a>(v: &'a Value, key: &str) -> R<Option<&'a Value>> {
    match v {
        Value::Object(map) => Ok(map.get(key)),
        other => Err(format!("AttributeError: '{}' object has no attribute 'get'", type_name(other))),
    }
}

/// `list(value)` / `for x in value`: list items, mapping keys or string characters.
pub(super) fn iterate(v: &Value) -> R<Vec<Value>> {
    match v {
        Value::Array(items) => Ok(items.clone()),
        Value::Object(map) => Ok(map.keys().map(|k| Value::String(k.clone())).collect()),
        Value::String(s) => Ok(s.chars().map(|c| Value::String(c.to_string())).collect()),
        other => Err(format!("TypeError: '{}' object is not iterable", type_name(other))),
    }
}

/// `len(value)`.
pub(super) fn length(v: &Value) -> R<usize> {
    match v {
        Value::Array(items) => Ok(items.len()),
        Value::Object(map) => Ok(map.len()),
        Value::String(s) => Ok(s.chars().count()),
        other => Err(format!("TypeError: object of type '{}' has no len()", type_name(other))),
    }
}

/// `x, y = value` for a two-item unpack.
pub(super) fn unpack2(v: &Value) -> R<(Value, Value)> {
    let items = match v {
        Value::Array(_) | Value::Object(_) | Value::String(_) => iterate(v)?,
        other => return Err(format!("TypeError: cannot unpack non-iterable {} object", type_name(other))),
    };
    match items.len() {
        2 => Ok((items[0].clone(), items[1].clone())),
        n if n > 2 => Err("ValueError: too many values to unpack (expected 2)".into()),
        n => Err(format!("ValueError: not enough values to unpack (expected 2, got {n})")),
    }
}

/// `value[index]` for an integer index (lists and strings).
pub(super) fn index(v: &Value, i: usize) -> R<Value> {
    match v {
        Value::Array(items) => items.get(i).cloned().ok_or_else(|| "IndexError: list index out of range".to_string()),
        Value::String(s) => s
            .chars()
            .nth(i)
            .map(|c| Value::String(c.to_string()))
            .ok_or_else(|| "IndexError: string index out of range".to_string()),
        // A decoded mapping has string keys only, so an integer subscript never matches.
        Value::Object(_) => Err(format!("KeyError: {i}")),
        other => Err(format!("TypeError: '{}' object is not subscriptable", type_name(other))),
    }
}

/// Python truthiness of a decoded value.
pub(super) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// `text.encode("ascii")` with the codec's error message.
pub(super) fn ascii(text: String) -> R<Vec<u8>> {
    if text.is_ascii() {
        return Ok(text.into_bytes());
    }
    let chars: Vec<char> = text.chars().collect();
    let start = chars.iter().position(|c| !c.is_ascii()).unwrap_or(0);
    let mut end = start;
    while end < chars.len() && !chars[end].is_ascii() {
        end += 1;
    }
    Err(if end == start + 1 {
        format!(
            "UnicodeEncodeError: 'ascii' codec can't encode character '{}' in position {start}: ordinal not in range(128)",
            char_escape(chars[start])
        )
    } else {
        format!(
            "UnicodeEncodeError: 'ascii' codec can't encode characters in position {start}-{}: ordinal not in range(128)",
            end - 1
        )
    })
}

/// `body.decode("utf-8")` with the codec's error message.
pub(super) fn utf8(body: &[u8]) -> R<&str> {
    std::str::from_utf8(body).map_err(|e| {
        let start = e.valid_up_to();
        let (count, reason) = match e.error_len() {
            None => (body.len() - start, "unexpected end of data"),
            Some(n) => {
                let b = body[start];
                if (0x80..=0xc1).contains(&b) || b >= 0xf5 {
                    (1, "invalid start byte")
                } else {
                    (n, "invalid continuation byte")
                }
            }
        };
        if count == 1 {
            format!(
                "UnicodeDecodeError: 'utf-8' codec can't decode byte 0x{:02x} in position {start}: {reason}",
                body[start]
            )
        } else {
            format!(
                "UnicodeDecodeError: 'utf-8' codec can't decode bytes in position {start}-{}: {reason}",
                start + count - 1
            )
        }
    })
}

/// `max(a, b)` / `min(a, b)` with Python's first-wins rule (NaN never replaces).
pub(super) fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

pub(super) fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// First index of the minimum (`np.argmin`; the first NaN wins).
pub(super) fn argmin(xs: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if xs[best].is_nan() {
            return best;
        }
        if x.is_nan() || x < xs[best] {
            best = i;
        }
    }
    best
}
