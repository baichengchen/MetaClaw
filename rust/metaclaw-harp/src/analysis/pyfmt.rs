//! Python value semantics shared by the analysis ports: `repr`/`str` text in
//! reference messages, `%e` formatting, truthiness, equality and the
//! two-argument `min`/`max` tie rules. Only what the ported messages and
//! comparisons need is implemented.

use serde_json::Value;

/// Python `repr(float)`: shortest round-trip digits, positional for decimal
/// exponents -4..16, otherwise `1.5e-05`; `inf`, `-inf`, `nan`.
pub(crate) fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0. { "inf" } else { "-inf" }.into();
    }
    if value == 0. {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .into();
    }
    let text = format!("{value:e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits = mantissa.replace('.', "");
    if !(-4..16).contains(&exponent) {
        let fraction = if digits.len() > 1 {
            format!(".{}", &digits[1..])
        } else {
            String::new()
        };
        return format!(
            "{sign}{}{fraction}e{}{:02}",
            &digits[..1],
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        );
    }
    if exponent < 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-exponent - 1) as usize))
    } else {
        let point = exponent as usize + 1;
        if point < digits.len() {
            format!("{sign}{}.{}", &digits[..point], &digits[point..])
        } else {
            format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()))
        }
    }
}

/// Python `format(value, '.{precision}e')`, e.g. `5.500000e-04`.
pub(crate) fn format_e(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0. { "inf" } else { "-inf" }.into();
    }
    let text = format!("{value:.precision$e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    format!(
        "{mantissa}e{}{:02}",
        if exponent < 0 { '-' } else { '+' },
        exponent.abs()
    )
}

/// Python `format(value, 'g')` (six significant digits, trailing zeros removed).
pub(crate) fn format_g(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0. { "inf" } else { "-inf" }.into();
    }
    if value == 0. {
        return if value.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let text = format!("{value:.5e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |s: String| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if (-4..6).contains(&exponent) {
        trim(format!("{value:.*}", (5 - exponent) as usize))
    } else {
        format!(
            "{}e{}{:02}",
            trim(mantissa.to_string()),
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    }
}

fn string_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `repr` of a JSON-decoded value (dict keys keep JSON order).
pub(crate) fn repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => i.to_string(),
            (None, Some(u)) => u.to_string(),
            _ => float_repr(n.as_f64().unwrap_or(f64::NAN)),
        },
        Value::String(s) => string_repr(s),
        Value::Array(items) => {
            let inner: Vec<String> = items.iter().map(repr).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::Object(map) => {
            let inner: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", string_repr(k), repr(v)))
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
    }
}

/// Python `str` (f-string `{value}`): strings unquoted, everything else `repr`.
pub(crate) fn str_of(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => repr(other),
    }
}

/// Python truthiness of an optional JSON value (`None`, `False`, `0`, empty).
pub(crate) fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn number_value(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// Python `==` between JSON-decoded values (`1 == 1.0 == True`).
pub(crate) fn eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| eq(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| eq(v, w)))
        }
        _ => match (number_value(a), number_value(b)) {
            (Some(x), Some(y)) => {
                // Exact integers compare exactly; mixed kinds compare as Python
                // does for every value representable in binary64.
                match (a.as_i64(), b.as_i64()) {
                    (Some(i), Some(j)) => i == j,
                    _ => x == y,
                }
            }
            _ => a == b,
        },
    }
}

/// Python `min(a, b)`: the first argument unless the second is smaller.
pub(crate) fn min2(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python `max(a, b)`: the first argument unless the second is larger.
pub(crate) fn max2(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// A Python number decoded from JSON: an exact integer or a binary64 float.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PyNum {
    Int(i128),
    Float(f64),
}

impl PyNum {
    /// `None` for non-numbers. JSON `true`/`false` are Python bools (ints).
    pub(crate) fn from_value(value: &Value) -> Option<Self> {
        match value {
            Value::Bool(b) => Some(Self::Int(i128::from(*b))),
            Value::Number(n) => Some(match (n.as_i64(), n.as_u64()) {
                (Some(i), _) => Self::Int(i128::from(i)),
                (None, Some(u)) => Self::Int(i128::from(u)),
                _ => Self::Float(n.as_f64()?),
            }),
            _ => None,
        }
    }

    pub(crate) fn as_f64(self) -> f64 {
        match self {
            Self::Int(i) => i as f64,
            Self::Float(x) => x,
        }
    }

    /// Python `a - b` with int/float promotion.
    pub(crate) fn sub(self, other: Self) -> Self {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Self::Int(a - b),
            _ => Self::Float(self.as_f64() - other.as_f64()),
        }
    }

    /// Python ordering `<` (exact for every int that binary64 represents).
    pub(crate) fn lt(self, other: Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a < b,
            _ => self.as_f64() < other.as_f64(),
        }
    }

    pub(crate) fn repr(self) -> String {
        match self {
            Self::Int(i) => i.to_string(),
            Self::Float(x) => float_repr(x),
        }
    }

    /// JSON value; integers outside the 64-bit JSON range become floats.
    pub(crate) fn to_value(self) -> Value {
        match self {
            Self::Int(i) => int_value(i),
            Self::Float(x) => Value::from(x),
        }
    }
}

/// JSON integer for an exact Python int; beyond 64 bits it degrades to a float.
pub(crate) fn int_value(i: i128) -> Value {
    if let Ok(v) = i64::try_from(i) {
        Value::from(v)
    } else if let Ok(v) = u64::try_from(i) {
        Value::from(v)
    } else {
        Value::from(i as f64)
    }
}

/// Python `float.__eq__` aware `math.isclose(a, b, rel_tol, abs_tol)`.
pub(crate) fn isclose(a: f64, b: f64, rel_tol: f64, abs_tol: f64) -> bool {
    if a == b {
        return true;
    }
    if a.is_infinite() || b.is_infinite() {
        return false;
    }
    let diff = (b - a).abs();
    diff <= (rel_tol * b).abs() || diff <= (rel_tol * a).abs() || diff <= abs_tol
}

/// NumPy `np.sum` of a contiguous float64 array: pairwise summation inside
/// each 8192-element buffer, buffers accumulated left to right from `0.0`.
pub(crate) fn numpy_sum(values: &[f64]) -> f64 {
    let mut total = 0.;
    for chunk in values.chunks(8192) {
        total += pairwise_sum(chunk);
    }
    total
}

fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// NumPy `np.max` of a non-empty float64 array (NaN propagates).
pub(crate) fn numpy_max(values: &[f64]) -> Option<f64> {
    let mut iter = values.iter().copied();
    let mut best = iter.next()?;
    for x in iter {
        if best.is_nan() {
            break;
        }
        if x.is_nan() || x > best {
            best = x;
        }
    }
    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_matches_python() {
        for (x, s) in [
            (0.00055, "0.00055"),
            (1e-5, "1e-05"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (0.1, "0.1"),
            (-2.5e-7, "-2.5e-07"),
            (123.0, "123.0"),
            (1.0000000000000002, "1.0000000000000002"),
        ] {
            assert_eq!(float_repr(x), s);
        }
        assert_eq!(format_e(0.00055, 6), "5.500000e-04");
        assert_eq!(format_e(1e-3, 6), "1.000000e-03");
        assert_eq!(format_e(-12.5, 6), "-1.250000e+01");
    }
}
