//! Errors, warnings, identifier generation and the record line builder shared by the writers.

use serde::{Deserialize, Serialize};
use std::fmt;

/// A value the format cannot hold, or a broken cross reference. Names the object it is about.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteError {
    /// The object, e.g. `Track #12 (TOP)`, `Component U3`, `Sheet power.SchDoc: NetLabel #4`.
    pub object: String,
    /// What is wrong.
    pub reason: String,
}

impl WriteError {
    pub fn new(object: impl Into<String>, reason: impl Into<String>) -> Self {
        WriteError {
            object: object.into(),
            reason: reason.into(),
        }
    }
}

impl fmt::Display for WriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.object, self.reason)
    }
}

impl std::error::Error for WriteError {}

/// Something written in an approximated form. Nothing is dropped without one of these.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Warning {
    pub object: String,
    pub message: String,
}

impl Warning {
    pub fn new(object: impl Into<String>, message: impl Into<String>) -> Self {
        Warning {
            object: object.into(),
            message: message.into(),
        }
    }
}

/// Bytes of one document plus the warnings of writing it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Output {
    pub bytes: Vec<u8>,
    pub warnings: Vec<Warning>,
}

/// Source of Altium UNIQUEID values (8 capital letters). The caller supplies it, so output is deterministic.
pub trait IdSource {
    fn next_id(&mut self) -> String;
}

/// Deterministic identifier source (xorshift64*), for tests and for reproducible exports.
#[derive(Clone, Debug)]
pub struct SeededIds {
    state: u64,
}

impl SeededIds {
    pub fn new(seed: u64) -> Self {
        SeededIds {
            state: seed ^ 0x9E37_79B9_7F4A_7C15 | 1,
        }
    }
}

impl IdSource for SeededIds {
    fn next_id(&mut self) -> String {
        let mut s = String::with_capacity(8);
        for _ in 0..8 {
            self.state ^= self.state >> 12;
            self.state ^= self.state << 25;
            self.state ^= self.state >> 27;
            let v = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            s.push((b'A' + ((v >> 33) % 26) as u8) as char);
        }
        s
    }
}

/// Identifiers taken from a list (e.g. stable ids derived by the caller); panics never: falls back to a seeded source.
#[derive(Clone, Debug)]
pub struct ListIds {
    ids: std::collections::VecDeque<String>,
    fallback: SeededIds,
}

impl ListIds {
    pub fn new(ids: Vec<String>, fallback_seed: u64) -> Self {
        ListIds {
            ids: ids.into(),
            fallback: SeededIds::new(fallback_seed),
        }
    }
}

impl IdSource for ListIds {
    fn next_id(&mut self) -> String {
        self.ids
            .pop_front()
            .unwrap_or_else(|| self.fallback.next_id())
    }
}

/// Text encodings of an Altium ASCII value.
pub(crate) enum Encoded {
    /// The value is Latin-1: write it as is.
    Latin1(Vec<u8>),
    /// Characters outside Latin-1: `fallback` holds '?' for them, `wide` the comma-separated code points.
    Wide {
        fallback: Vec<u8>,
        wide: String,
        utf8: String,
    },
}

/// Check a value for the characters the record syntax cannot hold. `|` and line breaks are refused (the PCB form
/// has no escape for them); other control characters are refused too.
pub(crate) fn check_value(object: &str, key: &str, v: &str) -> Result<(), WriteError> {
    if let Some(c) = v
        .chars()
        .find(|c| *c == '|' || *c == '\r' || *c == '\n' || (c.is_control() && *c != '\t'))
    {
        let what = match c {
            '|' => "the record separator '|'".to_string(),
            '\r' | '\n' => "a line break".to_string(),
            other => format!("the control character U+{:04X}", other as u32),
        };
        return Err(WriteError::new(
            object,
            format!("{key} value {v:?} contains {what}, which the Altium ASCII form cannot hold"),
        ));
    }
    if v.contains('\t') {
        return Err(WriteError::new(
            object,
            format!("{key} value {v:?} contains a tab"),
        ));
    }
    Ok(())
}

pub(crate) fn encode(v: &str) -> Encoded {
    if v.chars().all(|c| (c as u32) < 0x100) {
        Encoded::Latin1(v.chars().map(|c| c as u32 as u8).collect())
    } else {
        let fallback = v
            .chars()
            .map(|c| {
                if (c as u32) < 0x100 {
                    c as u32 as u8
                } else {
                    b'?'
                }
            })
            .collect();
        let wide = v
            .chars()
            .map(|c| (c as u32).to_string())
            .collect::<Vec<_>>()
            .join(",");
        Encoded::Wide {
            fallback,
            wide,
            utf8: v.to_string(),
        }
    }
}

/// Builds one `|KEY=VALUE|...` record line as Latin-1 bytes.
pub(crate) struct Rec {
    buf: Vec<u8>,
}

impl Rec {
    /// A record starting with `|RECORD=<kind>` (or `RECORD=<kind>` without the leading bar when `bar` is false).
    pub fn new(kind: &str, bar: bool) -> Self {
        let mut buf = Vec::with_capacity(256);
        if bar {
            buf.push(b'|');
        }
        buf.extend_from_slice(b"RECORD=");
        buf.extend_from_slice(kind.as_bytes());
        Rec { buf }
    }

    /// The schematic header line starts with `|HEADER=` instead.
    pub fn header(text: &str) -> Self {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(b"|HEADER=");
        buf.extend_from_slice(text.as_bytes());
        Rec { buf }
    }

    /// Plain field (the value must be ASCII-safe: numbers, tokens, formatted lengths).
    pub fn f(&mut self, key: &str, v: impl AsRef<str>) -> &mut Self {
        self.buf.push(b'|');
        self.buf.extend_from_slice(key.as_bytes());
        self.buf.push(b'=');
        self.buf.extend_from_slice(v.as_ref().as_bytes());
        self
    }

    pub fn i(&mut self, key: &str, v: i64) -> &mut Self {
        self.f(key, v.to_string())
    }

    pub fn b(&mut self, key: &str, v: bool) -> &mut Self {
        self.f(key, if v { "TRUE" } else { "FALSE" })
    }

    /// Schematic boolean: `T` when true, field omitted when false (Altium's own habit).
    pub fn t(&mut self, key: &str, v: bool) -> &mut Self {
        if v { self.f(key, "T") } else { self }
    }

    /// Free text field, checked; Latin-1 bytes written directly. Returns the encoding so the caller can add a
    /// wide-string companion field.
    pub fn text(
        &mut self,
        object: &str,
        key: &str,
        v: &str,
    ) -> Result<Option<(String, String)>, WriteError> {
        check_value(object, key, v)?;
        self.buf.push(b'|');
        self.buf.extend_from_slice(key.as_bytes());
        self.buf.push(b'=');
        match encode(v) {
            Encoded::Latin1(b) => {
                self.buf.extend_from_slice(&b);
                Ok(None)
            }
            Encoded::Wide {
                fallback,
                wide,
                utf8,
            } => {
                self.buf.extend_from_slice(&fallback);
                Ok(Some((wide, utf8)))
            }
        }
    }

    /// Raw UTF-8 bytes of a field (the schematic's `%UTF8%KEY=` duplicate).
    pub fn utf8(&mut self, key: &str, v: &str) -> &mut Self {
        self.buf.push(b'|');
        self.buf.extend_from_slice(key.as_bytes());
        self.buf.push(b'=');
        self.buf.extend_from_slice(v.as_bytes());
        self
    }

    pub fn finish(self) -> Vec<u8> {
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_ids_are_deterministic_capitals() {
        let mut a = SeededIds::new(7);
        let mut b = SeededIds::new(7);
        let xs: Vec<String> = (0..50).map(|_| a.next_id()).collect();
        let ys: Vec<String> = (0..50).map(|_| b.next_id()).collect();
        assert_eq!(xs, ys);
        assert!(
            xs.iter()
                .all(|s| s.len() == 8 && s.bytes().all(|c| c.is_ascii_uppercase()))
        );
        let set: std::collections::HashSet<_> = xs.iter().collect();
        assert_eq!(set.len(), 50);
        let mut c = SeededIds::new(8);
        assert_ne!(c.next_id(), xs[0]);
    }

    #[test]
    fn refusals_name_the_object() {
        let e = check_value("Net #3", "NAME", "A|B").unwrap_err();
        assert_eq!(e.object, "Net #3");
        assert!(e.reason.contains("'|'"));
        assert!(
            check_value("Text #1", "TEXT", "a\nb")
                .unwrap_err()
                .reason
                .contains("line break")
        );
        assert!(check_value("Text #1", "TEXT", "a\u{7}b").is_err());
        assert!(check_value("Text #1", "TEXT", "Ω ok").is_ok());
    }

    #[test]
    fn wide_encoding() {
        let mut r = Rec::new("Text", true);
        let wide = r.text("t", "TEXT", "UΩ").unwrap();
        assert_eq!(wide, Some(("85,937".to_string(), "UΩ".to_string())));
        assert_eq!(r.finish(), b"|RECORD=Text|TEXT=U?".to_vec());
        let mut r = Rec::new("Text", true);
        assert_eq!(r.text("t", "TEXT", "µm").unwrap(), None);
        assert_eq!(r.finish(), b"|RECORD=Text|TEXT=\xb5m".to_vec());
    }
}
