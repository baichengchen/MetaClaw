//! KiCad's s-expression layout. KiCad 8 and later pass every board, schematic, symbol and footprint file
//! through it before writing. The rules were read off KiCad-written files and are checked byte for byte
//! against the KiCad-written files of KiCad's demos (tests/layout.rs):
//!  - a list opens on a new line, indented by one tab per enclosing list;
//!  - its atoms follow on the same line, one space apart; at a space reached at column 72 or later the line
//!    breaks and continues one tab deeper (long `members` lists, image `data`), and the list's closing
//!    parenthesis then goes on a line of its own;
//!  - consecutive `(xy ...)` lists share a line while it is shorter than 99 columns, and are never broken at
//!    column 72;
//!  - a closing parenthesis that follows another one goes on its own line, indented like its list;
//!  - whitespace next to a parenthesis and outside every list is dropped.
//!
//! Columns count bytes, as KiCad's formatter does on its UTF-8 text; a tab counts as one.

use crate::scan::{CLOSE, OPEN, QUOTE, is_delimiter, is_ws};

const WRAP_COLUMN: usize = 72;
const XY_COLUMN: usize = 99;

/// The state of KiCad's writer between two characters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayoutState {
    /// Lists open before the next character.
    pub depth: usize,
    /// Column of the next character.
    pub column: usize,
    /// The last byte written that was not whitespace (0 at the start of a file).
    pub last: u8,
    /// The most recently opened list was `(xy `.
    pub in_xy: bool,
    /// A line was broken since the last closing parenthesis.
    pub multi_line: bool,
}

pub(crate) fn push_tabs(out: &mut Vec<u8>, n: usize) {
    out.extend(std::iter::repeat_n(b'\t', n));
}

/// Lay out `source` (tokens separated by any whitespace) continuing from `state`, which is updated. A whole
/// file starts from `LayoutState::default()`, and KiCad then appends one newline. `newline` is written for
/// each line break (KiCad writes "\n"; a file checked out with CRLF line ends keeps them when edited here).
pub fn prettify_from(source: &str, state: &mut LayoutState, newline: &str) -> String {
    let src = source.as_bytes();
    let nl = newline.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(src.len() + src.len() / 4);
    let LayoutState {
        mut depth,
        mut column,
        mut last,
        mut in_xy,
        mut multi_line,
    } = *state;
    let mut in_quote = false;
    let mut spaced = false;
    let mut slashes = 0usize;
    let length = src.len();
    let mut i = 0;
    while i < length {
        let c = src[i];
        if in_quote {
            let mut j = i;
            while j < length && src[j] != QUOTE && src[j] != b'\\' {
                j += 1;
            }
            if j > i {
                out.extend_from_slice(&src[i..j]);
                column += j - i;
                last = src[j - 1];
                slashes = 0;
                i = j;
                continue;
            }
            if c == b'\\' {
                slashes += 1;
            } else {
                if slashes.is_multiple_of(2) {
                    in_quote = false;
                }
                slashes = 0;
            }
            out.push(c);
            column += 1;
            last = c;
            i += 1;
            continue;
        }
        if is_ws(c) {
            let mut j = i + 1;
            while j < length && is_ws(src[j]) {
                j += 1;
            }
            let next = if j < length { src[j] } else { 0 };
            if !(last == OPEN || next == CLOSE || next == OPEN || depth == 0 || next == 0)
                && !spaced
            {
                if column >= WRAP_COLUMN && !in_xy {
                    out.extend_from_slice(nl);
                    push_tabs(&mut out, depth);
                    column = depth;
                    multi_line = true;
                } else {
                    out.push(b' ');
                    column += 1;
                }
                spaced = true;
            }
            i = j;
            continue;
        }
        spaced = false;
        if c == OPEN {
            let mut h = i + 1;
            while h < length && is_ws(src[h]) {
                h += 1;
            }
            let is_xy = src[h..].starts_with(b"xy") && h + 2 < length && is_ws(src[h + 2]);
            if last == 0 && column == 0 {
                out.push(OPEN);
                column += 1;
            } else if in_xy && is_xy && column < XY_COLUMN {
                out.extend_from_slice(b" (");
                column += 2;
            } else {
                out.extend_from_slice(nl);
                push_tabs(&mut out, depth);
                out.push(OPEN);
                column = depth + 1;
            }
            in_xy = is_xy;
            depth += 1;
            last = c;
            i += 1;
        } else if c == CLOSE {
            depth = depth.saturating_sub(1);
            if last == CLOSE || multi_line {
                out.extend_from_slice(nl);
                push_tabs(&mut out, depth);
                out.push(CLOSE);
                column = depth + 1;
                multi_line = false;
            } else {
                out.push(CLOSE);
                column += 1;
            }
            last = c;
            i += 1;
        } else if c == QUOTE {
            in_quote = true;
            slashes = 0;
            out.push(QUOTE);
            column += 1;
            last = c;
            i += 1;
        } else {
            let mut j = i + 1;
            while j < length && !is_delimiter(src[j]) {
                j += 1;
            }
            out.extend_from_slice(&src[i..j]);
            column += j - i;
            last = src[j - 1];
            i = j;
        }
    }
    *state = LayoutState {
        depth,
        column,
        last,
        in_xy,
        multi_line,
    };
    // Only ASCII bytes were inserted, and copies are cut at ASCII bytes, so the text stays UTF-8.
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

/// KiCad's layout of a whole file's text, ending with the newline KiCad appends.
pub fn prettify(source: &str, newline: &str) -> String {
    let mut text = prettify_from(source, &mut LayoutState::default(), newline);
    text.push_str(newline);
    text
}

/// Text of a node as KiCad writes it at `depth` (the number of lists around it), starting with its own line
/// break and indentation. Used to build large lists (point lists) directly as text.
pub fn layout_text(text: &str, depth: usize, newline: &str) -> String {
    let mut state = LayoutState {
        depth,
        column: depth + 1,
        last: CLOSE,
        in_xy: false,
        multi_line: false,
    };
    prettify_from(text, &mut state, newline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lays_out_a_small_file_as_kicad_does() {
        let text = "(kicad_pcb (version 20260206) (general (thickness 1.6)) (layers (0 \"F.Cu\" signal)) \
                    (zone (polygon (pts (xy 1 2) (xy 3 4)))) (group \"\" (members \"a\" \"b\")))";
        let want = [
            "(kicad_pcb",
            "\t(version 20260206)",
            "\t(general",
            "\t\t(thickness 1.6)",
            "\t)",
            "\t(layers",
            "\t\t(0 \"F.Cu\" signal)",
            "\t)",
            "\t(zone",
            "\t\t(polygon",
            "\t\t\t(pts",
            "\t\t\t\t(xy 1 2) (xy 3 4)",
            "\t\t\t)",
            "\t\t)",
            "\t)",
            "\t(group \"\"",
            "\t\t(members \"a\" \"b\")",
            "\t)",
            ")",
            "",
        ]
        .join("\n");
        assert_eq!(prettify(text, "\n"), want);
    }

    #[test]
    fn long_lists_wrap_at_column_72_and_points_at_99() {
        let members: Vec<String> = (0..12).map(|k| format!("\"{k:08}\"")).collect();
        let text = format!("(a (group \"\" (members {})))", members.join(" "));
        let out = prettify(&text, "\n");
        let lines: Vec<&str> = out.lines().collect();
        assert!(lines.len() > 4, "{out}");
        assert!(lines.iter().all(|l| l.len() < 72 + 12));
        assert_eq!(lines[lines.len() - 3], "\t\t)");
        let pts: Vec<String> = (0..20)
            .map(|k| format!("(xy {k}.123456 {k}.654321)"))
            .collect();
        let out = prettify(&format!("(a (pts {}))", pts.join(" ")), "\n");
        for line in out.lines().filter(|l| l.contains("(xy")) {
            assert!(line.len() <= 99 + 30);
        }
    }

    #[test]
    fn escaped_quotes_do_not_end_a_string() {
        let out = prettify("(a \"x\\\" (y)\" \"\\\\\" (b))", "\n");
        assert_eq!(out, "(a \"x\\\" (y)\" \"\\\\\"\n\t(b)\n)\n");
    }
}
