//! A JSON reader that keeps byte spans, and text edits that change only the bytes of the edited value.
//!
//! KiCad writes `.kicad_pro` with nlohmann::json: two-space indentation, `"key": value`, one array element per
//! line, `{}` / `[]` when empty, numbers in their shortest round-trip form with `.0` on whole doubles. Files written
//! by scripts keep their own key order and spacing. [`JsonText`] never re-formats what it did not change: an
//! untouched file prints byte for byte, and an edit replaces one value's span or inserts one member, laid out like
//! its neighbours.

use std::fmt;

/// Nesting deeper than this is refused (KiCad's project files are 5 levels deep).
pub const MAX_DEPTH: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    pub message: String,
    pub offset: usize,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.message, self.offset)
    }
}

impl std::error::Error for JsonError {}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonNode {
    /// Byte range of the value in the text.
    pub start: usize,
    pub end: usize,
    pub kind: JsonKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsonKind {
    Null,
    Bool(bool),
    /// The number's text as written.
    Number(String),
    String(String),
    Array(Vec<JsonNode>),
    Object(Vec<JsonMember>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonMember {
    pub key: String,
    /// Byte offset of the key's opening quote.
    pub key_start: usize,
    pub value: JsonNode,
}

/// One step of a path into a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key<'a> {
    Name(&'a str),
    Index(usize),
}

impl<'a> From<&'a str> for Key<'a> {
    fn from(s: &'a str) -> Self {
        Key::Name(s)
    }
}

impl From<usize> for Key<'_> {
    fn from(i: usize) -> Self {
        Key::Index(i)
    }
}

impl JsonNode {
    pub fn get(&self, key: &str) -> Option<&JsonNode> {
        match &self.kind {
            JsonKind::Object(m) => m.iter().find(|m| m.key == key).map(|m| &m.value),
            _ => None,
        }
    }

    pub fn index(&self, i: usize) -> Option<&JsonNode> {
        match &self.kind {
            JsonKind::Array(a) => a.get(i),
            _ => None,
        }
    }

    pub fn at(&self, path: &[Key<'_>]) -> Option<&JsonNode> {
        let mut n = self;
        for k in path {
            n = match k {
                Key::Name(s) => n.get(s)?,
                Key::Index(i) => n.index(*i)?,
            };
        }
        Some(n)
    }

    pub fn as_f64(&self) -> Option<f64> {
        match &self.kind {
            JsonKind::Number(raw) => raw.parse().ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match &self.kind {
            JsonKind::Number(raw) => raw.parse().ok().or_else(|| {
                let v: f64 = raw.parse().ok()?;
                (v.fract() == 0.0 && v.abs() < 9.0e15).then_some(v as i64)
            }),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match &self.kind {
            JsonKind::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match &self.kind {
            JsonKind::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonNode]> {
        match &self.kind {
            JsonKind::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[JsonMember]> {
        match &self.kind {
            JsonKind::Object(m) => Some(m),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self.kind, JsonKind::Null)
    }

    /// The owned value (for comparisons and copies).
    pub fn to_value(&self) -> JsonValue {
        match &self.kind {
            JsonKind::Null => JsonValue::Null,
            JsonKind::Bool(b) => JsonValue::Bool(*b),
            JsonKind::Number(raw) => JsonValue::Raw(raw.clone()),
            JsonKind::String(s) => JsonValue::Str(s.clone()),
            JsonKind::Array(a) => JsonValue::Array(a.iter().map(JsonNode::to_value).collect()),
            JsonKind::Object(m) => JsonValue::Object(
                m.iter()
                    .map(|m| (m.key.clone(), m.value.to_value()))
                    .collect(),
            ),
        }
    }
}

/// A value to write.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    /// Written in KiCad's form (see [`format_number`]); must be finite.
    Float(f64),
    /// A number written exactly as given (copied from a document).
    Raw(String),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn str(s: impl Into<String>) -> Self {
        JsonValue::Str(s.into())
    }

    fn number(&self) -> Option<f64> {
        match self {
            JsonValue::Int(i) => Some(*i as f64),
            JsonValue::Float(f) => Some(*f),
            JsonValue::Raw(r) => r.parse().ok(),
            _ => None,
        }
    }

    /// Whether the node already holds this value (numbers compare by value, objects by key and order).
    pub fn same_as(&self, node: &JsonNode) -> bool {
        match (self, &node.kind) {
            (JsonValue::Null, JsonKind::Null) => true,
            (JsonValue::Bool(a), JsonKind::Bool(b)) => a == b,
            (JsonValue::Str(a), JsonKind::String(b)) => a == b,
            (v, JsonKind::Number(_)) => match (v.number(), node.as_f64()) {
                (Some(a), Some(b)) => a == b,
                _ => false,
            },
            (JsonValue::Array(a), JsonKind::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same_as(y))
            }
            (JsonValue::Object(a), JsonKind::Object(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|((k, v), m)| *k == m.key && v.same_as(&m.value))
            }
            _ => false,
        }
    }

    /// The value as KiCad writes it, nested at `indent` spaces (the indentation of the line it starts on), with
    /// `\n` line ends.
    pub fn write(&self, indent: usize, out: &mut String) -> Result<(), JsonError> {
        self.write_with(indent, "\n", out)
    }

    /// [`JsonValue::write`] with the given line end (`"\r\n"` for a file written that way).
    pub fn write_with(
        &self,
        indent: usize,
        newline: &str,
        out: &mut String,
    ) -> Result<(), JsonError> {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Int(i) => out.push_str(&i.to_string()),
            JsonValue::Float(f) => out.push_str(&format_number(*f).ok_or_else(|| JsonError {
                message: format!("{f} is not a finite number"),
                offset: 0,
            })?),
            JsonValue::Raw(r) => {
                if !is_number(r) {
                    return Err(JsonError {
                        message: format!("{r:?} is not a JSON number"),
                        offset: 0,
                    });
                }
                out.push_str(r)
            }
            JsonValue::Str(s) => quote_into(s, out),
            JsonValue::Array(a) if a.is_empty() => out.push_str("[]"),
            JsonValue::Object(m) if m.is_empty() => out.push_str("{}"),
            JsonValue::Array(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(newline);
                    pad(out, indent + 2);
                    v.write_with(indent + 2, newline, out)?;
                }
                out.push_str(newline);
                pad(out, indent);
                out.push(']');
            }
            JsonValue::Object(m) => {
                for (i, (k, _)) in m.iter().enumerate() {
                    if m[..i].iter().any(|(j, _)| j == k) {
                        return Err(JsonError {
                            message: format!("key {k:?} occurs twice"),
                            offset: 0,
                        });
                    }
                }
                out.push('{');
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(newline);
                    pad(out, indent + 2);
                    quote_into(k, out);
                    out.push_str(": ");
                    v.write_with(indent + 2, newline, out)?;
                }
                out.push_str(newline);
                pad(out, indent);
                out.push('}');
            }
        }
        Ok(())
    }

    /// A whole document: the value at indentation 0.
    pub fn to_text(&self) -> Result<String, JsonError> {
        self.to_text_with("\n")
    }

    pub fn to_text_with(&self, newline: &str) -> Result<String, JsonError> {
        let mut s = String::new();
        self.write_with(0, newline, &mut s)?;
        Ok(s)
    }
}

/// Whether `s` is exactly one JSON number.
pub fn is_number(s: &str) -> bool {
    let mut p = Parser {
        s: s.as_bytes(),
        text: s,
        i: 0,
    };
    matches!(s.as_bytes().first(), Some(c) if *c == b'-' || c.is_ascii_digit())
        && p.number().is_ok()
        && p.i == s.len()
}

fn pad(out: &mut String, n: usize) {
    out.extend(std::iter::repeat_n(' ', n));
}

/// A double as nlohmann::json writes it: the shortest text that reads back to the same value, `.0` on whole
/// numbers, exponent form below 1e-4 and from 1e15 on (`1e-05`, `1e+15`). `None` for NaN and infinities.
pub fn format_number(v: f64) -> Option<String> {
    if !v.is_finite() {
        return None;
    }
    if v == 0.0 {
        return Some(if v.is_sign_negative() { "-0.0" } else { "0.0" }.to_string());
    }
    let a = v.abs();
    if (1e-4..1e15).contains(&a) {
        let s = format!("{v}");
        return Some(if s.contains('.') { s } else { format!("{s}.0") });
    }
    // `{:e}` gives the shortest digits as d.ddde-5; nlohmann writes at least two exponent digits with a sign.
    let s = format!("{v:e}");
    let (mantissa, exp) = s.split_once('e')?;
    let exp: i32 = exp.parse().ok()?;
    let sign = if exp < 0 { '-' } else { '+' };
    Some(format!("{mantissa}e{sign}{:02}", exp.abs()))
}

/// A JSON string literal with nlohmann's escapes (`"`, `\`, control characters; other text as UTF-8).
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    quote_into(s, &mut out);
    out
}

fn quote_into(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parse a whole document (one value, surrounded by whitespace only).
pub fn parse(text: &str) -> Result<JsonNode, JsonError> {
    let mut p = Parser {
        s: text.as_bytes(),
        text,
        i: 0,
    };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    if p.i != p.s.len() {
        return Err(p.err("text after the JSON value"));
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    text: &'a str,
    i: usize,
}

impl Parser<'_> {
    fn err(&self, m: &str) -> JsonError {
        JsonError {
            message: m.to_string(),
            offset: self.i,
        }
    }

    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn value(&mut self, depth: usize) -> Result<JsonNode, JsonError> {
        if depth > MAX_DEPTH {
            return Err(self.err("nested too deeply"));
        }
        let start = self.i;
        let kind = match self.s.get(self.i) {
            None => return Err(self.err("unexpected end")),
            Some(b'{') => {
                self.i += 1;
                let mut members = Vec::new();
                let mut keys = std::collections::BTreeSet::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                } else {
                    loop {
                        self.ws();
                        if self.s.get(self.i) != Some(&b'"') {
                            return Err(self.err("expected a key"));
                        }
                        let key_start = self.i;
                        let key = self.string()?;
                        if !keys.insert(key.clone()) {
                            return Err(JsonError {
                                message: format!("key {key:?} occurs twice in one object"),
                                offset: key_start,
                            });
                        }
                        self.ws();
                        if self.s.get(self.i) != Some(&b':') {
                            return Err(self.err("expected ':'"));
                        }
                        self.i += 1;
                        self.ws();
                        let value = self.value(depth + 1)?;
                        members.push(JsonMember {
                            key,
                            key_start,
                            value,
                        });
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                break;
                            }
                            _ => return Err(self.err("expected ',' or '}'")),
                        }
                    }
                }
                JsonKind::Object(members)
            }
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                } else {
                    loop {
                        self.ws();
                        items.push(self.value(depth + 1)?);
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b']') => {
                                self.i += 1;
                                break;
                            }
                            _ => return Err(self.err("expected ',' or ']'")),
                        }
                    }
                }
                JsonKind::Array(items)
            }
            Some(b'"') => JsonKind::String(self.string()?),
            Some(b't') => self.word("true", JsonKind::Bool(true))?,
            Some(b'f') => self.word("false", JsonKind::Bool(false))?,
            Some(b'n') => self.word("null", JsonKind::Null)?,
            Some(c) if *c == b'-' || c.is_ascii_digit() => JsonKind::Number(self.number()?),
            Some(_) => return Err(self.err("unexpected character")),
        };
        Ok(JsonNode {
            start,
            end: self.i,
            kind,
        })
    }

    fn word(&mut self, w: &str, kind: JsonKind) -> Result<JsonKind, JsonError> {
        if self.s[self.i..].starts_with(w.as_bytes()) {
            self.i += w.len();
            Ok(kind)
        } else {
            Err(self.err("unexpected word"))
        }
    }

    fn number(&mut self) -> Result<String, JsonError> {
        let start = self.i;
        let digits = |p: &mut Self| {
            let s = p.i;
            while p.i < p.s.len() && p.s[p.i].is_ascii_digit() {
                p.i += 1;
            }
            p.i - s
        };
        if self.s[self.i] == b'-' {
            self.i += 1;
        }
        let int_start = self.i;
        let n = digits(self);
        if n == 0 || (n > 1 && self.s[int_start] == b'0') {
            return Err(self.err("bad number"));
        }
        if self.s.get(self.i) == Some(&b'.') {
            self.i += 1;
            if digits(self) == 0 {
                return Err(self.err("bad number"));
            }
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if digits(self) == 0 {
                return Err(self.err("bad number"));
            }
        }
        Ok(self.text[start..self.i].to_string())
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let run = self.i;
            while self.i < self.s.len()
                && !matches!(self.s[self.i], b'"' | b'\\')
                && self.s[self.i] >= 0x20
            {
                self.i += 1;
            }
            out.push_str(&self.text[run..self.i]);
            match self.s.get(self.i) {
                None => return Err(self.err("unterminated string")),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let c = *self
                        .s
                        .get(self.i)
                        .ok_or_else(|| self.err("unterminated string"))?;
                    self.i += 1;
                    match c {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&hi) {
                                if !self.s[self.i..].starts_with(b"\\u") {
                                    return Err(self.err("lone surrogate"));
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(self.err("lone surrogate"));
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else {
                                hi
                            };
                            out.push(
                                char::from_u32(code).ok_or_else(|| self.err("bad \\u escape"))?,
                            );
                        }
                        _ => return Err(self.err("bad escape")),
                    }
                }
                Some(_) => return Err(self.err("control character in a string")),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let h = self
            .s
            .get(self.i..self.i + 4)
            .ok_or_else(|| self.err("bad \\u escape"))?;
        if !h.iter().all(u8::is_ascii_hexdigit) {
            return Err(self.err("bad \\u escape"));
        }
        let h = std::str::from_utf8(h).map_err(|_| self.err("bad \\u escape"))?;
        let v = u32::from_str_radix(h, 16).map_err(|_| self.err("bad \\u escape"))?;
        self.i += 4;
        Ok(v)
    }
}

/// A JSON document as text with its parsed tree. Edits splice the text and re-read it, so the tree always
/// describes the current bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonText {
    text: String,
    root: JsonNode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonEditError {
    /// The path goes through a value that is not an object (for a name) or not an array (for an index).
    NotAContainer(String),
    /// An array index beyond the end (appending at `len` is allowed).
    IndexOutOfRange(String),
    /// The value cannot be written (a non-finite number).
    Value(String),
    EmptyPath,
}

impl fmt::Display for JsonEditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JsonEditError::NotAContainer(p) => write!(f, "{p} is not an object or array"),
            JsonEditError::IndexOutOfRange(p) => write!(f, "{p}: index out of range"),
            JsonEditError::Value(m) => write!(f, "{m}"),
            JsonEditError::EmptyPath => write!(f, "empty path"),
        }
    }
}

impl std::error::Error for JsonEditError {}

fn describe(path: &[Key<'_>]) -> String {
    let mut s = String::from("$");
    for k in path {
        match k {
            Key::Name(n) => {
                s.push('.');
                s.push_str(n);
            }
            Key::Index(i) => s.push_str(&format!("[{i}]")),
        }
    }
    s
}

impl JsonText {
    pub fn parse(text: impl Into<String>) -> Result<Self, JsonError> {
        let text = text.into();
        let root = parse(&text)?;
        Ok(JsonText { text, root })
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    /// The line end of the document: `\r\n` when its first line ends so, else `\n`.
    pub fn newline(&self) -> &'static str {
        match self.text.find('\n') {
            Some(i) if i > 0 && self.text.as_bytes()[i - 1] == b'\r' => "\r\n",
            _ => "\n",
        }
    }

    pub fn into_text(self) -> String {
        self.text
    }

    pub fn root(&self) -> &JsonNode {
        &self.root
    }

    pub fn at(&self, path: &[Key<'_>]) -> Option<&JsonNode> {
        self.root.at(path)
    }

    /// Replace `range` with `with` and re-read the document. An edit that would leave invalid JSON (a value
    /// whose own text is malformed, an object with a key twice) restores the text and is refused.
    fn splice(&mut self, range: std::ops::Range<usize>, with: &str) -> Result<(), JsonEditError> {
        let mut text = self.text.clone();
        text.replace_range(range, with);
        let root = parse(&text)
            .map_err(|e| JsonEditError::Value(format!("the edit gives invalid JSON: {e}")))?;
        self.text = text;
        self.root = root;
        Ok(())
    }

    /// Indentation (spaces and tabs) of the line containing `pos`.
    fn line_indent(&self, pos: usize) -> usize {
        let line_start = self.text[..pos].rfind('\n').map_or(0, |i| i + 1);
        self.text[line_start..]
            .bytes()
            .take_while(|b| *b == b' ' || *b == b'\t')
            .count()
    }

    fn written(&self, value: &JsonValue, indent: usize) -> Result<String, JsonEditError> {
        let mut s = String::new();
        value
            .write_with(indent, self.newline(), &mut s)
            .map_err(|e| JsonEditError::Value(e.message))?;
        Ok(s)
    }

    /// Set the value at `path`, creating missing object members (and objects on the way) and appending to an
    /// array when the index equals its length. Returns false when the value was already there (nothing changes).
    pub fn set(&mut self, path: &[Key<'_>], value: JsonValue) -> Result<bool, JsonEditError> {
        if path.is_empty() {
            return Err(JsonEditError::EmptyPath);
        }
        // A value that cannot be written is refused even where the document already holds an equal one.
        self.written(&value, 0)?;
        if let Some(node) = self.root.at(path) {
            if value.same_as(node) {
                return Ok(false);
            }
            let (start, end) = (node.start, node.end);
            let text = self.written(&value, self.line_indent(start))?;
            self.splice(start..end, &text)?;
            return Ok(true);
        }
        // The deepest existing container, and the value to put into it.
        let mut depth = path.len() - 1;
        while depth > 0 && self.root.at(&path[..depth]).is_none() {
            depth -= 1;
        }
        let mut wrapped = value;
        for k in path[depth + 1..].iter().rev() {
            wrapped = match k {
                Key::Name(n) => JsonValue::Object(vec![(n.to_string(), wrapped)]),
                Key::Index(_) => return Err(JsonEditError::IndexOutOfRange(describe(path))),
            };
        }
        let container = self.root.at(&path[..depth]).expect("found above").clone();
        match (&container.kind, path[depth]) {
            (JsonKind::Object(members), Key::Name(name)) => {
                let sorted = members.windows(2).all(|w| w[0].key <= w[1].key);
                let before = if sorted {
                    members.iter().position(|m| m.key.as_str() > name)
                } else {
                    None
                };
                self.insert_item(&container, before, Some(name), &wrapped)?;
                Ok(true)
            }
            (JsonKind::Array(items), Key::Index(i)) if i == items.len() => {
                self.insert_item(&container, None, None, &wrapped)?;
                Ok(true)
            }
            (JsonKind::Array(_), Key::Index(_)) => {
                Err(JsonEditError::IndexOutOfRange(describe(path)))
            }
            _ => Err(JsonEditError::NotAContainer(describe(&path[..depth]))),
        }
    }

    /// Insert an element into the array at `path` before `index` (`index == len` appends).
    pub fn insert(
        &mut self,
        path: &[Key<'_>],
        index: usize,
        value: JsonValue,
    ) -> Result<(), JsonEditError> {
        let container = self
            .root
            .at(path)
            .ok_or_else(|| JsonEditError::NotAContainer(describe(path)))?
            .clone();
        let Some(items) = container.as_array() else {
            return Err(JsonEditError::NotAContainer(describe(path)));
        };
        if index > items.len() {
            return Err(JsonEditError::IndexOutOfRange(describe(path)));
        }
        let before = (index < items.len()).then_some(index);
        self.insert_item(&container, before, None, &value)
    }

    /// Insert a member (`key` set) or an element before item `before`, or after the last item. The separator
    /// between items is copied from the container, so a multi-line object stays one item per line and a compact
    /// one stays compact.
    fn insert_item(
        &mut self,
        container: &JsonNode,
        before: Option<usize>,
        key: Option<&str>,
        value: &JsonValue,
    ) -> Result<(), JsonEditError> {
        let starts: Vec<(usize, usize)> = match &container.kind {
            JsonKind::Object(m) => m.iter().map(|m| (m.key_start, m.value.end)).collect(),
            JsonKind::Array(a) => a.iter().map(|n| (n.start, n.end)).collect(),
            _ => unreachable!("callers pass containers"),
        };
        let item = |this: &Self, indent: usize| -> Result<String, JsonEditError> {
            let mut s = String::new();
            if let Some(k) = key {
                s.push_str(&quote(k));
                s.push_str(": ");
            }
            s.push_str(&this.written(value, indent)?);
            Ok(s)
        };
        if starts.is_empty() {
            let indent = self.line_indent(container.start);
            let open = &self.text[container.start..container.start + 1];
            let close = if open == "{" { "}" } else { "]" };
            let newline = self.newline();
            let mut s = String::from(open);
            s.push_str(newline);
            pad(&mut s, indent + 2);
            s.push_str(&item(self, indent + 2)?);
            s.push_str(newline);
            pad(&mut s, indent);
            s.push_str(close);
            self.splice(container.start..container.end, &s)?;
            return Ok(());
        }
        // The whitespace after a comma between two items; with one item, the whitespace after the opening
        // bracket when it holds a line break, else one space.
        let gap = if starts.len() >= 2 {
            let between = &self.text[starts[0].1..starts[1].0];
            between[between.find(',').map_or(0, |c| c + 1)..].to_string()
        } else {
            let open = &self.text[container.start + 1..starts[0].0];
            if open.contains('\n') {
                open.to_string()
            } else {
                " ".to_string()
            }
        };
        let indent = self.line_indent(starts[0].0);
        let body = item(self, indent)?;
        match before {
            Some(i) => {
                let at = starts[i].0;
                self.splice(at..at, &format!("{body},{gap}"))?;
            }
            None => {
                let at = starts[starts.len() - 1].1;
                self.splice(at..at, &format!(",{gap}{body}"))?;
            }
        }
        Ok(())
    }

    /// Remove the member or element at `path`. Returns false when there was none.
    pub fn remove(&mut self, path: &[Key<'_>]) -> Result<bool, JsonEditError> {
        let Some((last, parent_path)) = path.split_last() else {
            return Err(JsonEditError::EmptyPath);
        };
        let Some(parent) = self.root.at(parent_path) else {
            return Ok(false);
        };
        let spans: Vec<(usize, usize)> = match (&parent.kind, last) {
            (JsonKind::Object(m), Key::Name(_)) => {
                m.iter().map(|m| (m.key_start, m.value.end)).collect()
            }
            (JsonKind::Array(a), Key::Index(_)) => a.iter().map(|n| (n.start, n.end)).collect(),
            _ => return Err(JsonEditError::NotAContainer(describe(parent_path))),
        };
        let index = match (&parent.kind, last) {
            (JsonKind::Object(m), Key::Name(n)) => m.iter().position(|m| m.key == *n),
            (JsonKind::Array(a), Key::Index(i)) => (*i < a.len()).then_some(*i),
            _ => None,
        };
        let Some(i) = index else {
            return Ok(false);
        };
        let (pstart, pend) = (parent.start, parent.end);
        let range = if spans.len() == 1 {
            let open = &self.text[pstart..pstart + 1];
            let empty = if open == "{" { "{}" } else { "[]" };
            self.splice(pstart..pend, empty)?;
            return Ok(true);
        } else if i + 1 == spans.len() {
            spans[i - 1].1..spans[i].1
        } else {
            spans[i].0..spans[i + 1].0
        };
        self.splice(range, "")?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_like_nlohmann() {
        assert_eq!(format_number(0.09).unwrap(), "0.09");
        assert_eq!(format_number(0.0).unwrap(), "0.0");
        assert_eq!(format_number(12.0).unwrap(), "12.0");
        assert_eq!(format_number(0.0001).unwrap(), "0.0001");
        assert_eq!(format_number(0.00001).unwrap(), "1e-05");
        assert_eq!(format_number(1.5e20).unwrap(), "1.5e+20");
        assert_eq!(format_number(-0.25).unwrap(), "-0.25");
        assert!(format_number(f64::NAN).is_none());
    }

    #[test]
    fn edits_keep_other_bytes() {
        let src = "{\n  \"a\": 1,\n  \"c\": {\n    \"x\": [\n      1.0\n    ]\n  }\n}";
        let mut j = JsonText::parse(src).unwrap();
        assert!(!j.set(&["a".into()], JsonValue::Float(1.0)).unwrap());
        assert_eq!(j.text(), src);
        assert!(j.set(&["a".into()], JsonValue::Float(2.5)).unwrap());
        assert_eq!(j.text(), src.replace("\"a\": 1", "\"a\": 2.5"));
        j.set(&["b".into()], JsonValue::str("q\"")).unwrap();
        assert!(
            j.text()
                .contains("\"a\": 2.5,\n  \"b\": \"q\\\"\",\n  \"c\"")
        );
        j.set(&["c".into(), "x".into(), 1.into()], JsonValue::Float(2.0))
            .unwrap();
        assert!(j.text().contains("[\n      1.0,\n      2.0\n    ]"));
        j.set(&["d".into(), "e".into()], JsonValue::Object(vec![]))
            .unwrap();
        assert!(
            j.text()
                .ends_with("  },\n  \"d\": {\n    \"e\": {}\n  }\n}")
        );
        assert!(j.remove(&["d".into()]).unwrap());
        assert!(j.remove(&["b".into()]).unwrap());
        assert!(j.remove(&["c".into(), "x".into(), 1.into()]).unwrap());
        j.set(&["a".into()], JsonValue::Int(1)).unwrap();
        assert_eq!(j.text(), src);
        j.remove(&["c".into(), "x".into(), 0.into()]).unwrap();
        assert!(j.text().contains("\"x\": []"));
        j.insert(&["c".into(), "x".into()], 0, JsonValue::Int(7))
            .unwrap();
        assert!(j.text().contains("\"x\": [\n      7\n    ]"));
    }

    #[test]
    fn compact_stays_compact() {
        let mut j = JsonText::parse("{\"b\": 1, \"d\": 2}").unwrap();
        j.set(&["c".into()], JsonValue::Int(3)).unwrap();
        assert_eq!(j.text(), "{\"b\": 1, \"c\": 3, \"d\": 2}");
        j.set(&["a".into()], JsonValue::Int(0)).unwrap();
        assert_eq!(j.text(), "{\"a\": 0, \"b\": 1, \"c\": 3, \"d\": 2}");
    }

    #[test]
    fn refuses_bad_json() {
        for bad in [
            "",
            "{",
            "[1,]",
            "{\"a\" 1}",
            "01",
            "1.",
            "\"\\x\"",
            "\"\u{1}\"",
            "{} x",
            "nul",
            "\"\\ud800\"",
            "-",
            "1e",
            "[",
            "{\"a\":}",
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
        let deep = "[".repeat(MAX_DEPTH + 2) + &"]".repeat(MAX_DEPTH + 2);
        assert!(parse(&deep).is_err());
        assert_eq!(
            parse("\"\\u00e9\\ud83d\\ude00\"").unwrap().as_str(),
            Some("é😀")
        );
    }
}
