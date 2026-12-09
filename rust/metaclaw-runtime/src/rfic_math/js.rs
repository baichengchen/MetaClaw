//! WEB-075: the few JavaScript built-in semantics the ported TypeScript relies
//! on, written out so the Rust routes refuse and accept exactly what the
//! browser did. Only what the `evidence` and `flexible` families need.

/// ECMAScript WhiteSpace and LineTerminator code points (`String.prototype.trim`,
/// regex `\s`). Unlike `char::is_whitespace` this includes U+FEFF and excludes U+0085.
pub fn is_ws(c: char) -> bool {
    matches!(
        c,
        '\u{9}' | '\u{A}' | '\u{B}' | '\u{C}' | '\u{D}' | ' ' | '\u{A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
                | '\u{FEFF}'
    )
}

/// `String.prototype.trim`.
pub fn trim(s: &str) -> &str {
    s.trim_matches(is_ws)
}

/// `text.split(/\r?\n/)`: a `\r` is removed only before a `\n`.
pub fn split_lines(text: &str) -> Vec<&str> {
    let mut parts: Vec<&str> = text.split('\n').collect();
    let last = parts.len() - 1;
    for part in &mut parts[..last] {
        *part = part.strip_suffix('\r').unwrap_or(part);
    }
    parts
}

/// `Math.sign`: zero keeps its sign, NaN stays NaN.
pub fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// `Math.round`: the nearest integer, halves toward +Infinity.
pub fn round(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let floor = x.floor();
    if x - floor >= 0.5 { floor + 1.0 } else { floor }
}

/// `Number(string)` (ECMAScript StringToNumber): surrounding whitespace is
/// ignored, an empty string is 0, `0x`/`0o`/`0b` integers take no sign,
/// `Infinity` is case-sensitive, and anything else is NaN.
pub fn number(s: &str) -> f64 {
    let s = trim(s);
    if s.is_empty() {
        return 0.0;
    }
    let bytes = s.as_bytes();
    if bytes.len() > 2 && bytes[0] == b'0' {
        let radix_bits = match bytes[1] {
            b'x' | b'X' => Some(4),
            b'o' | b'O' => Some(3),
            b'b' | b'B' => Some(1),
            _ => None,
        };
        if let Some(bits) = radix_bits {
            return radix_integer(&s[2..], bits);
        }
    }
    let (sign, body) = match bytes[0] {
        b'+' => (1.0, &s[1..]),
        b'-' => (-1.0, &s[1..]),
        _ => (1.0, s),
    };
    if body == "Infinity" {
        return sign * f64::INFINITY;
    }
    if !decimal_literal(body) {
        return f64::NAN;
    }
    // The grammar is checked above; Rust's parser is correctly rounded, as
    // StringToNumber is.
    sign * body.parse::<f64>().unwrap_or(f64::NAN)
}

/// StrUnsignedDecimalLiteral without `Infinity`: digits with an optional
/// fraction (at least one digit in all), then an optional exponent.
fn decimal_literal(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    let digits = |i: &mut usize| {
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        *i - start
    };
    let mut mantissa = digits(&mut i);
    if i < b.len() && b[i] == b'.' {
        i += 1;
        mantissa += digits(&mut i);
    }
    if mantissa == 0 {
        return false;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        if digits(&mut i) == 0 {
            return false;
        }
    }
    i == b.len()
}

/// A non-empty run of base-2^`bits` digits, rounded to nearest-even.
fn radix_integer(digits: &str, bits: u32) -> f64 {
    let radix = 1u32 << bits;
    let mut binary = Vec::with_capacity(digits.len() * bits as usize);
    for c in digits.chars() {
        let Some(d) = c.to_digit(radix) else {
            return f64::NAN;
        };
        for k in (0..bits).rev() {
            binary.push(((d >> k) & 1) as u8);
        }
    }
    let first = binary.iter().position(|&b| b == 1);
    let Some(first) = first else { return 0.0 };
    let significant = &binary[first..];
    if significant.len() <= 64 {
        let v = significant
            .iter()
            .fold(0u64, |v, &b| (v << 1) | u64::from(b));
        return v as f64;
    }
    // Top 63 bits plus a sticky bit: more than 54 bits, so the u64 -> f64
    // conversion rounds exactly as rounding the whole value would; scaling by
    // a power of two is then exact up to overflow.
    let top = significant[..63]
        .iter()
        .fold(0u64, |v, &b| (v << 1) | u64::from(b));
    let sticky = u64::from(significant[63..].contains(&1));
    let shift = (significant.len() - 64) as i32;
    ((top << 1) | sticky) as f64 * 2f64.powi(shift.min(2000))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_follows_string_to_number() {
        let cases: [(&str, f64); 24] = [
            ("", 0.0),
            ("  \t", 0.0),
            ("50", 50.0),
            ("+50", 50.0),
            ("-50", -50.0),
            ("050", 50.0),
            ("50.", 50.0),
            (".5e2", 50.0),
            ("5E1", 50.0),
            ("0x32", 50.0),
            ("0X32", 50.0),
            ("0o62", 50.0),
            ("0b110010", 50.0),
            ("\u{FEFF} 2.5\u{3000}", 2.5),
            ("Infinity", f64::INFINITY),
            ("-Infinity", f64::NEG_INFINITY),
            ("1e400", f64::INFINITY),
            ("1e-400", 0.0),
            ("0x", f64::NAN),
            ("-0x10", f64::NAN),
            ("inf", f64::NAN),
            ("NaN", f64::NAN),
            ("1_0", f64::NAN),
            ("\u{85}1", f64::NAN),
        ];
        for (text, expected) in cases {
            let got = number(text);
            assert!(
                got == expected || (got.is_nan() && expected.is_nan()),
                "Number({text:?}) = {got}, expected {expected}"
            );
        }
        for bad in [
            ".", "e1", "1e", "1e+", "--1", "+-1", "1.2.3", "0,5", "infinity",
        ] {
            assert!(number(bad).is_nan(), "{bad}");
        }
        assert_eq!(number("-0").to_bits(), (-0.0f64).to_bits());
        // 2^64 + 1 and a 2^70-scale hex value round like the float literal.
        assert_eq!(number("0x10000000000000001"), 18446744073709551616.0);
        assert_eq!(number("0x7FFFFFFFFFFFFFFFFF"), 2f64.powi(71));
        assert_eq!(number(&format!("0x1{}", "0".repeat(300))), f64::INFINITY);
    }

    #[test]
    fn sign_round_and_trim_follow_javascript() {
        assert_eq!(sign(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(sign(-0.0).to_bits(), (-0.0f64).to_bits());
        assert!(sign(f64::NAN).is_nan());
        assert_eq!(sign(-3.0), -1.0);
        assert_eq!(round(2.5), 3.0);
        assert_eq!(round(-2.5), -2.0);
        assert_eq!(round(0.49999999999999994), 0.0);
        assert_eq!(trim("\u{FEFF}\u{A0}x\u{2029}"), "x");
        assert_eq!(trim("\u{85}x"), "\u{85}x");
        assert_eq!(split_lines("a\r\nb\nc\r"), vec!["a", "b", "c\r"]);
        assert_eq!(split_lines(""), vec![""]);
    }
}
