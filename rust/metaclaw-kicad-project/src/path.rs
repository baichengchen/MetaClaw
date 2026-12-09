//! Workspace-relative paths.
//!
//! A workspace path is a non-empty sequence of segments joined by `/`, relative to the workspace root: no leading
//! `/`, no drive letter, no empty, `.` or `..` segment. Rules applied by [`normalize`]:
//!
//! - `\` is read as a separator (archives written on Windows sometimes use it; KiCad files never need it in a name);
//! - empty and `.` segments are dropped, `..` removes the segment before it; a `..` with nothing left to remove
//!   escapes the root and is refused ([`PathError::Escapes`]);
//! - an absolute path (`/x`, `//server/x`, `C:/x`, `C:x`) is refused, as is any segment with `:` (a drive or an NTFS
//!   stream), a control character, or a trailing `.` or space (Windows drops those, so two different names would
//!   land on one file);
//! - names Windows cannot create are refused: `< > " | ? *`, device names (`CON`, `nul.txt`, `COM1`, ...) and
//!   names longer than 255 UTF-16 units, so every accepted workspace can be written out on Windows, macOS and
//!   Linux and extracted from the archives this crate writes;
//! - case is kept as written. Two paths that differ only in case are different paths, but a workspace refuses to
//!   hold both (they would collide on Windows and macOS); lookups are exact, and a reference that only matches
//!   with another case is reported as missing with the existing spelling as a hint.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathError {
    Empty,
    Absolute(String),
    Escapes(String),
    BadSegment {
        path: String,
        segment: String,
        reason: &'static str,
    },
    TooLong {
        path: String,
        limit: usize,
    },
}

impl fmt::Display for PathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PathError::Empty => write!(f, "empty path"),
            PathError::Absolute(p) => write!(
                f,
                "{p:?} is absolute; only paths relative to the workspace are accepted"
            ),
            PathError::Escapes(p) => write!(f, "{p:?} leaves the workspace folder through \"..\""),
            PathError::BadSegment {
                path,
                segment,
                reason,
            } => {
                write!(f, "{path:?}: the name {segment:?} {reason}")
            }
            PathError::TooLong { path, limit } => {
                write!(f, "{path:?} is longer than {limit} bytes")
            }
        }
    }
}

impl std::error::Error for PathError {}

/// The normalized form of a workspace-relative path (see the module documentation).
pub fn normalize(input: &str) -> Result<String, PathError> {
    let mut out: Vec<&str> = Vec::new();
    push_segments(&mut out, input, input)?;
    if out.is_empty() {
        return Err(PathError::Empty);
    }
    Ok(out.join("/"))
}

/// Resolve `reference` relative to the folder `base` (a normalized workspace path, `""` for the root).
pub fn join(base: &str, reference: &str) -> Result<String, PathError> {
    if is_absolute(reference) {
        return Err(PathError::Absolute(reference.to_string()));
    }
    let mut out: Vec<&str> = Vec::new();
    if !base.is_empty() {
        out.extend(base.split('/'));
    }
    push_segments(&mut out, reference, reference)?;
    if out.is_empty() {
        return Err(PathError::Empty);
    }
    Ok(out.join("/"))
}

fn push_segments<'a>(out: &mut Vec<&'a str>, text: &'a str, whole: &str) -> Result<(), PathError> {
    if text.is_empty() {
        return Err(PathError::Empty);
    }
    if is_absolute(text) {
        return Err(PathError::Absolute(whole.to_string()));
    }
    for segment in text.split(['/', '\\']) {
        match segment {
            "" | "." => {}
            ".." => {
                if out.pop().is_none() {
                    return Err(PathError::Escapes(whole.to_string()));
                }
            }
            s => {
                check_segment(whole, s)?;
                out.push(s);
            }
        }
    }
    Ok(())
}

/// `/x`, `\x`, `C:x`, `C:/x`: anything that names a place outside a relative tree.
pub fn is_absolute(path: &str) -> bool {
    let b = path.as_bytes();
    if b.first().is_some_and(|c| *c == b'/' || *c == b'\\') {
        return true;
    }
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

fn check_segment(path: &str, segment: &str) -> Result<(), PathError> {
    let bad = |reason| {
        Err(PathError::BadSegment {
            path: path.to_string(),
            segment: segment.to_string(),
            reason,
        })
    };
    if segment.chars().any(|c| c.is_control()) {
        return bad("contains a control character");
    }
    if segment.contains(':') {
        return bad("contains ':' (a drive or stream name)");
    }
    if segment.ends_with('.') || segment.ends_with(' ') {
        return bad("ends with a dot or a space");
    }
    if segment.contains(['<', '>', '"', '|', '?', '*']) {
        return bad("contains one of < > \" | ? * (not allowed in Windows file names)");
    }
    if is_device_name(segment) {
        return bad("is a Windows device name (CON, PRN, AUX, NUL, COM1-9, LPT1-9)");
    }
    if segment.encode_utf16().count() > MAX_SEGMENT_UNITS {
        return bad("is longer than 255 characters (no common file system stores it)");
    }
    Ok(())
}

/// Longest file or folder name NTFS, ext4 (in bytes, for ASCII) and APFS accept, in UTF-16 units.
pub const MAX_SEGMENT_UNITS: usize = 255;

/// `CON`, `nul.kicad_sch`, `COM1.txt`: Windows opens a device for these names whatever the extension.
fn is_device_name(segment: &str) -> bool {
    let base = segment.split('.').next().unwrap_or(segment).trim_end();
    let upper = base.to_uppercase();
    match upper.as_str() {
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$" => true,
        _ => upper
            .strip_prefix("COM")
            .or_else(|| upper.strip_prefix("LPT"))
            .is_some_and(|tail| {
                let mut c = tail.chars();
                matches!(
                    (c.next(), c.next()),
                    (Some('0'..='9' | '\u{b9}' | '\u{b2}' | '\u{b3}'), None)
                )
            }),
    }
}

/// The folder of a normalized path (`""` at the root).
pub fn parent(path: &str) -> &str {
    path.rfind('/').map_or("", |i| &path[..i])
}

/// The last segment.
pub fn file_name(path: &str) -> &str {
    path.rfind('/').map_or(path, |i| &path[i + 1..])
}

/// The last segment without its last extension (`"a/b.kicad_pro"` -> `"b"`).
pub fn stem(path: &str) -> &str {
    let name = file_name(path);
    match name.rfind('.') {
        Some(0) | None => name,
        Some(i) => &name[..i],
    }
}

/// The last extension without the dot, as written (`"x.KiCad_Pcb"` -> `"KiCad_Pcb"`).
pub fn extension(path: &str) -> Option<&str> {
    let name = file_name(path);
    match name.rfind('.') {
        Some(0) | None => None,
        Some(i) => Some(&name[i + 1..]),
    }
}

/// `a/b` joined: `child("", "x") == "x"`.
pub fn child(folder: &str, name: &str) -> String {
    if folder.is_empty() {
        name.to_string()
    } else {
        format!("{folder}/{name}")
    }
}

/// Whether `path` lies inside `folder` (the root contains everything).
pub fn is_inside(path: &str, folder: &str) -> bool {
    folder.is_empty()
        || (path.len() > folder.len()
            && path.starts_with(folder)
            && path.as_bytes()[folder.len()] == b'/')
}

/// The case-folded key used to detect paths that differ only in case.
pub fn fold(path: &str) -> String {
    path.to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes() {
        assert_eq!(normalize("a/b").unwrap(), "a/b");
        assert_eq!(normalize("a\\b//./c").unwrap(), "a/b/c");
        assert_eq!(normalize("a/../b").unwrap(), "b");
        assert_eq!(normalize("./a/").unwrap(), "a");
        assert!(matches!(normalize("../a"), Err(PathError::Escapes(_))));
        assert!(matches!(normalize("a/../../b"), Err(PathError::Escapes(_))));
        assert!(matches!(normalize("/a"), Err(PathError::Absolute(_))));
        assert!(matches!(normalize("\\a"), Err(PathError::Absolute(_))));
        assert!(matches!(normalize("C:/a"), Err(PathError::Absolute(_))));
        assert!(matches!(normalize("c:a"), Err(PathError::Absolute(_))));
        assert!(matches!(
            normalize("a/b:c"),
            Err(PathError::BadSegment { .. })
        ));
        assert!(matches!(
            normalize("a/b."),
            Err(PathError::BadSegment { .. })
        ));
        assert!(matches!(
            normalize("a/b\u{0}"),
            Err(PathError::BadSegment { .. })
        ));
        assert!(matches!(normalize(""), Err(PathError::Empty)));
        assert!(matches!(normalize("./."), Err(PathError::Empty)));
        assert_eq!(normalize("Ünï/ß.kicad_sch").unwrap(), "Ünï/ß.kicad_sch");
    }

    #[test]
    fn joins() {
        assert_eq!(
            join("board", "../lib/a.kicad_sym").unwrap(),
            "lib/a.kicad_sym"
        );
        assert_eq!(join("", "a").unwrap(), "a");
        assert!(matches!(
            join("board", "../../x"),
            Err(PathError::Escapes(_))
        ));
        assert!(matches!(join("a", "/x"), Err(PathError::Absolute(_))));
    }

    #[test]
    fn parts() {
        assert_eq!(parent("a/b/c.x"), "a/b");
        assert_eq!(parent("c.x"), "");
        assert_eq!(stem("a/b.kicad_pro"), "b");
        assert_eq!(stem("a/.hidden"), ".hidden");
        assert_eq!(extension("a/b.c.kicad_mod"), Some("kicad_mod"));
        assert_eq!(extension("a/sym-lib-table"), None);
        assert!(is_inside("a/b", "a"));
        assert!(!is_inside("ab/c", "a"));
        assert!(is_inside("x", ""));
    }
}
