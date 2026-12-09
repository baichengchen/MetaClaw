//! KiCad string quoting. Reading follows KiCad's lexer (DSNLEXER): `\"`, `\\`, the C letter escapes, 1-3
//! octal digits and `\x` with 1-2 hex digits give one byte each, and the decoded bytes are read as UTF-8 (so
//! `\303\251` is "é"); `\x` without a hex digit gives "x"; any other escape keeps its backslash. Writing
//! follows KiCad's formatter: only newline, carriage return, backslash and double quote are escaped.

use std::borrow::Cow;

/// The value of a quoted atom's source text (including its quotes). Bytes that do not form UTF-8 after
/// decoding become U+FFFD, as KiCad's conversion to a wxString does.
pub fn decode_kicad_string(raw: &str) -> Cow<'_, str> {
    let body = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    if !body.contains('\\') {
        return Cow::Borrowed(body);
    }
    let b = body.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c != b'\\' || i + 1 >= b.len() {
            out.push(c);
            i += 1;
            continue;
        }
        let e = b[i + 1];
        let letter = match e {
            b'"' => Some(b'"'),
            b'\\' => Some(b'\\'),
            b'a' => Some(0x07),
            b'b' => Some(0x08),
            b'f' => Some(0x0c),
            b'n' => Some(b'\n'),
            b'r' => Some(b'\r'),
            b't' => Some(b'\t'),
            b'v' => Some(0x0b),
            _ => None,
        };
        if let Some(v) = letter {
            out.push(v);
            i += 2;
            continue;
        }
        if e == b'x' {
            let mut j = i + 2;
            let mut value: u32 = 0;
            while j < b.len() && j < i + 4 && b[j].is_ascii_hexdigit() {
                value = value * 16 + (b[j] as char).to_digit(16).unwrap_or(0);
                j += 1;
            }
            // A goofed hex escape reads as a plain "x" in KiCad's lexer.
            out.push(if j > i + 2 { value as u8 } else { b'x' });
            i = j;
            continue;
        }
        if (b'0'..=b'7').contains(&e) {
            let mut j = i + 1;
            let mut value: u32 = 0;
            while j < b.len() && j < i + 4 && (b'0'..=b'7').contains(&b[j]) {
                value = value * 8 + u32::from(b[j] - b'0');
                j += 1;
            }
            out.push((value & 0xff) as u8);
            i = j;
            continue;
        }
        out.push(b'\\');
        i += 1;
    }
    match String::from_utf8(out) {
        Ok(s) => Cow::Owned(s),
        Err(e) => Cow::Owned(String::from_utf8_lossy(e.as_bytes()).into_owned()),
    }
}

/// Source text of a quoted atom holding `value`, written the way KiCad writes it.
pub fn quote_kicad_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Whether `text` can be written as a bare atom (non-empty, no whitespace, parenthesis or quote).
pub fn is_bare_symbol(text: &str) -> bool {
    !text.is_empty() && !text.bytes().any(crate::scan::is_delimiter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_octal_hex_and_unknown_escapes() {
        assert_eq!(decode_kicad_string(r#""a\tb\101\x41\q""#), "a\tbAA\\q");
        assert_eq!(decode_kicad_string(r#""x\"y\\z\n""#), "x\"y\\z\n");
        assert_eq!(decode_kicad_string(r#""\x""#), "x");
        assert_eq!(decode_kicad_string(r#""\xg1""#), "xg1");
        assert_eq!(decode_kicad_string(r#""\x4142""#), "A42");
        assert_eq!(decode_kicad_string(r#""\1011""#), "A1");
        assert_eq!(decode_kicad_string(r#""\0""#), "\0");
        assert_eq!(decode_kicad_string(r#""end\""#), "end\\");
    }

    #[test]
    fn octal_and_hex_escapes_are_utf8_bytes() {
        // "é" is C3 A9 in UTF-8; KiCad writes it raw but reads escaped bytes the same way.
        assert_eq!(decode_kicad_string(r#""caf\303\251""#), "café");
        assert_eq!(decode_kicad_string(r#""caf\xc3\xa9""#), "café");
        assert_eq!(decode_kicad_string(r#""\xe2\x84\xa6""#), "\u{2126}");
        // A lone byte that is not UTF-8 becomes the replacement character.
        assert_eq!(decode_kicad_string(r#""a\377b""#), "a\u{fffd}b");
        // Raw multi-byte text next to escapes is kept.
        assert_eq!(decode_kicad_string(r#""Ω\té""#), "Ω\té");
    }

    #[test]
    fn quoting_round_trips() {
        assert_eq!(quote_kicad_string("say \"hi\"\\\n"), r#""say \"hi\"\\\n""#);
        for v in ["x\"\\\n\r y", "", "Ω é", "\t tab"] {
            assert_eq!(decode_kicad_string(&quote_kicad_string(v)), v);
        }
        assert!(is_bare_symbol("F.Cu"));
        assert!(!is_bare_symbol("two words"));
        assert!(!is_bare_symbol(""));
        assert!(!is_bare_symbol("a(b"));
    }
}
