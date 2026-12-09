//! Byte-level scanning shared by the parser, the lazy materialiser and the point reader. Offsets are byte
//! offsets; every delimiter is ASCII, so a span found here always starts and ends on a UTF-8 boundary.

use crate::error::ParseError;

pub(crate) const OPEN: u8 = b'(';
pub(crate) const CLOSE: u8 = b')';
pub(crate) const QUOTE: u8 = b'"';
pub(crate) const BACKSLASH: u8 = b'\\';

/// Whitespace between tokens. Anything else that is not a parenthesis or a quote belongs to a bare atom.
#[inline]
pub(crate) fn is_ws(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
pub(crate) fn is_delimiter(c: u8) -> bool {
    c == OPEN || c == CLOSE || c == QUOTE || is_ws(c)
}

/// Index just after the closing quote of the string that opens at `at`, looking no further than `limit`.
#[inline]
pub(crate) fn string_end(b: &[u8], at: usize, limit: usize) -> Option<usize> {
    let mut i = at + 1;
    while i < limit {
        let j = i + b[i..limit]
            .iter()
            .position(|&c| c == QUOTE || c == BACKSLASH)?;
        if b[j] == QUOTE {
            return Some(j + 1);
        }
        i = j + 2;
    }
    None
}

/// Index just after the bare atom that starts at `at`.
#[inline]
pub(crate) fn bare_end(b: &[u8], at: usize, limit: usize) -> usize {
    let mut j = at + 1;
    while j < limit && !is_delimiter(b[j]) {
        j += 1;
    }
    j
}

/// Index of the parenthesis that closes the list opening at `at`, looking no further than `limit`.
pub(crate) fn match_close(b: &[u8], at: usize, limit: usize) -> Result<usize, ParseError> {
    let mut depth: usize = 0;
    let mut i = at;
    while i < limit {
        match b[i] {
            QUOTE => match string_end(b, i, limit) {
                Some(end) => {
                    i = end;
                    continue;
                }
                None => return Err(ParseError::at("Quoted string is not closed", b, i)),
            },
            OPEN => depth += 1,
            CLOSE => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Ok(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    Err(ParseError::at("A list is not closed", b, at))
}

/// Index of the first non-whitespace byte at or after `at` (or `limit`).
#[inline]
pub(crate) fn skip_ws(b: &[u8], at: usize, limit: usize) -> usize {
    let mut i = at;
    while i < limit && is_ws(b[i]) {
        i += 1;
    }
    i
}

/// Byte range of the head symbol of the list that opens at `open` and closes at `close`.
#[inline]
pub(crate) fn head_range(b: &[u8], open: usize, close: usize) -> Option<(usize, usize)> {
    let start = skip_ws(b, open + 1, close);
    if start >= close || b[start] == OPEN || b[start] == QUOTE {
        return None;
    }
    Some((start, bare_end(b, start, close)))
}

/// Whether `raw` reads back as exactly one atom: a bare token (no whitespace, parenthesis or quote) or one
/// closed quoted string with nothing after it.
pub fn is_atom_token(raw: &str) -> bool {
    let b = raw.as_bytes();
    let Some(&first) = b.first() else {
        return false;
    };
    if first == QUOTE {
        return string_end(b, 0, b.len()) == Some(b.len());
    }
    if first == OPEN || first == CLOSE || is_ws(first) {
        return false;
    }
    bare_end(b, 0, b.len()) == b.len()
}
