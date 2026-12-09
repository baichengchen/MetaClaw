//! Small typed readers over the lossless tree. They read, never edit.

use std::cell::RefCell;

use metaclaw_kicad::{Document, NodeId};

use crate::geom::Pt;
use crate::model::{Fill, Stroke, TextStyle};

/// A child of a list as the readers need it: the head of a child list, or the raw text of a bare atom.
#[derive(Clone, Copy)]
struct Kid<'a> {
    head: Option<&'a str>,
    bare: Option<&'a str>,
    node: NodeId,
}

/// An atom read from a list's text: present, or the list ended before it.
enum Lead<'a> {
    Atom(&'a str),
    Absent,
}

/// How many lists' children the reader keeps at hand (an element's lookups alternate between a few lists).
const KID_CACHE: usize = 6;

pub(crate) struct R<'a> {
    pub doc: &'a Document,
    cache: RefCell<Vec<(NodeId, Vec<Kid<'a>>)>>,
}

impl<'a> R<'a> {
    pub fn new(doc: &'a Document) -> R<'a> {
        R {
            doc,
            cache: RefCell::new(Vec::with_capacity(KID_CACHE)),
        }
    }

    /// Run `f` over the children of a list, read once while it is among the last few lists asked about.
    /// Entries are recycled, so a lookup allocates nothing once the cache is warm.
    fn with_kids<T>(&self, list: NodeId, f: impl FnOnce(&[Kid<'a>]) -> T) -> T {
        let mut cache = self.cache.borrow_mut();
        let i = match cache.iter().position(|(n, _)| *n == list) {
            Some(i) => i,
            None => {
                let mut kids = if cache.len() >= KID_CACHE {
                    cache.pop().map(|e| e.1).unwrap_or_default()
                } else {
                    Vec::with_capacity(24)
                };
                kids.clear();
                let doc = self.doc;
                kids.extend(doc.iter_children(list).map(|c| {
                    if doc.is_list(c) {
                        Kid {
                            head: doc.head(c),
                            bare: None,
                            node: c,
                        }
                    } else {
                        Kid {
                            head: None,
                            bare: doc.raw(c).filter(|r| !r.starts_with('"')),
                            node: c,
                        }
                    }
                }));
                cache.push((list, kids));
                cache.len() - 1
            }
        };
        if i != 0 {
            cache[..=i].rotate_right(1);
        }
        f(&cache[0].1)
    }

    pub fn head(&self, n: NodeId) -> &'a str {
        self.doc.head(n).unwrap_or("")
    }

    pub fn find(&self, list: NodeId, head: &str) -> Option<NodeId> {
        self.with_kids(list, |k| {
            k.iter().find(|k| k.head == Some(head)).map(|k| k.node)
        })
    }

    /// The decoded string atom at `index`.
    pub fn s(&self, list: NodeId, index: usize) -> Option<String> {
        if let Some(raw) = self.leading_atom(list, index) {
            return Some(match raw {
                Lead::Atom(r) if r.starts_with('"') => {
                    metaclaw_kicad::decode_kicad_string(r).into_owned()
                }
                Lead::Atom(r) => r.to_string(),
                Lead::Absent => return None,
            });
        }
        self.doc.str_at(list, index).map(|c| c.into_owned())
    }

    /// Atom `index` of an unedited list read from its text, when it comes before the list's first nested
    /// list; `None` means "read the tree instead".
    fn leading_atom(&self, list: NodeId, index: usize) -> Option<Lead<'a>> {
        let text = self.doc.span_text(list)?;
        let b = text.as_bytes();
        let mut i = 1;
        let mut k = 0;
        loop {
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= b.len() || b[i] == b'(' {
                return None;
            }
            if b[i] == b')' {
                return Some(Lead::Absent);
            }
            let start = i;
            if b[i] == b'"' {
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    if b[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                i += 1;
            } else {
                while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'(' && b[i] != b')' {
                    i += 1;
                }
            }
            if k == index {
                return text.get(start..i).map(Lead::Atom);
            }
            k += 1;
        }
    }

    /// A number at `index`, quoted numbers accepted (some writers quote them).
    pub fn f(&self, list: NodeId, index: usize) -> Option<f64> {
        match self.leading_atom(list, index) {
            Some(Lead::Absent) => return None,
            Some(Lead::Atom(r)) => {
                let r = r.trim_matches('"');
                return r.parse::<f64>().ok().filter(|v| v.is_finite());
            }
            None => {}
        }
        if let Some(v) = self.doc.f64_at(list, index) {
            return Some(v);
        }
        self.doc
            .str_at(list, index)?
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
    }

    /// `(head "value")` child's value.
    pub fn child_s(&self, list: NodeId, head: &str) -> Option<String> {
        self.find(list, head).and_then(|c| self.s(c, 1))
    }

    pub fn child_f(&self, list: NodeId, head: &str) -> Option<f64> {
        self.find(list, head).and_then(|c| self.f(c, 1))
    }

    /// A boolean written as `(name yes|no)`, `(name)` or a bare `name` atom; `None` when absent.
    pub fn flag(&self, list: NodeId, name: &str) -> Option<bool> {
        let hit = self.with_kids(list, |kids| {
            kids.iter()
                .skip(1)
                .find(|k| k.bare == Some(name) || k.head == Some(name))
                .copied()
        });
        if let Some(k) = hit {
            if k.bare == Some(name) {
                return Some(true);
            }
            if k.head == Some(name) {
                return Some(match self.leading_atom(k.node, 1) {
                    Some(Lead::Atom(a)) => a != "no" && a != "false",
                    Some(Lead::Absent) => true,
                    None => !matches!(
                        self.doc.str_at(k.node, 1).as_deref(),
                        Some("no") | Some("false")
                    ),
                });
            }
        }
        None
    }

    pub fn flag_or(&self, list: NodeId, name: &str, default: bool) -> bool {
        self.flag(list, name).unwrap_or(default)
    }

    /// Whether a bare atom `word` follows the head (e.g. `(justify left bottom)`).
    pub fn has_word(&self, list: NodeId, word: &str) -> bool {
        self.with_kids(list, |k| k.iter().skip(1).any(|k| k.bare == Some(word)))
    }

    /// Child lists with this head, in order.
    pub fn all(&self, list: NodeId, head: &str) -> Vec<NodeId> {
        self.with_kids(list, |k| {
            k.iter()
                .filter(|k| k.head == Some(head))
                .map(|k| k.node)
                .collect()
        })
    }

    pub fn xy(&self, list: NodeId) -> Option<Pt> {
        Some(Pt::new(self.f(list, 1)?, self.f(list, 2)?))
    }

    /// `(at x y [angle])` child.
    pub fn at(&self, list: NodeId) -> Option<(Pt, f64)> {
        let at = self.find(list, "at")?;
        Some((self.xy(at)?, self.f(at, 3).unwrap_or(0.0)))
    }

    pub fn child_xy(&self, list: NodeId, head: &str) -> Option<Pt> {
        self.find(list, head).and_then(|c| self.xy(c))
    }

    /// The points of a `(pts (xy ..) ..)` child; arcs inside `pts` are skipped.
    pub fn pts(&self, list: NodeId) -> Vec<Pt> {
        let Some(pts) = self.find(list, "pts") else {
            return Vec::new();
        };
        self.doc
            .lists_with_head(pts, "xy")
            .filter_map(|xy| self.xy(xy))
            .collect()
    }

    pub fn uuid(&self, list: NodeId) -> String {
        self.child_s(list, "uuid").unwrap_or_default()
    }

    pub fn color(&self, list: NodeId) -> Option<[f64; 4]> {
        let c = self.find(list, "color")?;
        let rgba = [
            self.f(c, 1)?,
            self.f(c, 2)?,
            self.f(c, 3)?,
            self.f(c, 4).unwrap_or(1.0),
        ];
        (rgba != [0.0; 4]).then_some(rgba)
    }

    pub fn stroke(&self, list: NodeId) -> Stroke {
        match self.find(list, "stroke") {
            None => Stroke::default(),
            Some(s) => Stroke {
                width: self.child_f(s, "width").unwrap_or(0.0),
                kind: self.child_s(s, "type").unwrap_or_else(|| "default".into()),
                color: self.color(s),
            },
        }
    }

    pub fn fill(&self, list: NodeId) -> Fill {
        match self.find(list, "fill") {
            None => Fill::default(),
            Some(f) => Fill {
                kind: self
                    .child_s(f, "type")
                    .or_else(|| self.s(f, 1))
                    .unwrap_or_else(|| "none".into()),
                color: self.color(f),
            },
        }
    }

    /// Text style of an item with `(effects ..)`; `hide` may sit on the item or in `effects`.
    pub fn text_style(&self, owner: NodeId) -> TextStyle {
        let mut st = TextStyle::default();
        let effects = self.find(owner, "effects");
        // An unedited `(effects ..)` is read from its text, which keeps its three levels of lists unbuilt.
        if let Some(text) = effects.and_then(|e| self.doc.span_text(e))
            && effects_from_text(text, &mut st)
        {
            if self.flag(owner, "hide") == Some(true) {
                st.hidden = true;
            }
            return st;
        }
        self.text_style_tree(owner, effects)
    }

    /// `text_style` read through the tree only.
    pub fn text_style_tree(&self, owner: NodeId, effects: Option<NodeId>) -> TextStyle {
        let mut st = TextStyle::default();
        if let Some(e) = effects {
            if let Some(font) = self.find(e, "font") {
                if let Some(size) = self.find(font, "size") {
                    st.height = self.f(size, 1).unwrap_or(st.height);
                    st.width = self.f(size, 2).unwrap_or(st.height);
                }
                st.thickness = self.child_f(font, "thickness");
                st.bold = self.flag_or(font, "bold", false);
                st.italic = self.flag_or(font, "italic", false);
                st.face = self.child_s(font, "face");
                st.color = self.color(font);
            }
            if let Some(j) = self.find(e, "justify") {
                st.h_justify = if self.has_word(j, "left") {
                    -1
                } else if self.has_word(j, "right") {
                    1
                } else {
                    0
                };
                st.v_justify = if self.has_word(j, "top") {
                    -1
                } else if self.has_word(j, "bottom") {
                    1
                } else {
                    0
                };
                st.mirrored = self.has_word(j, "mirror");
            }
            if self.flag(e, "hide") == Some(true) {
                st.hidden = true;
            }
        }
        if self.flag(owner, "hide") == Some(true) {
            st.hidden = true;
        }
        st
    }
}

/// Read an `(effects ..)` list from its source text into `st`; `false` when the text holds something this
/// reader does not expect (the caller then reads the tree).
fn effects_from_text(text: &str, st: &mut TextStyle) -> bool {
    const DEPTH: usize = 8;
    let b = text.as_bytes();
    let mut i = 0;
    // Heads of the open lists and where each one's atoms start in `atoms`.
    let mut heads: [&str; DEPTH] = [""; DEPTH];
    let mut marks = [0usize; DEPTH];
    let mut depth = 0;
    let mut atoms: Vec<&str> = Vec::with_capacity(16);
    let mut expect_head = false;
    while i < b.len() {
        let c = b[i];
        match c {
            b'(' => {
                if depth == DEPTH {
                    return false;
                }
                marks[depth] = atoms.len();
                heads[depth] = "";
                depth += 1;
                expect_head = true;
                i += 1;
                continue;
            }
            b')' => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
                let mine = &atoms[marks[depth]..];
                if !apply_effect(&heads[..depth], heads[depth], mine, st) {
                    return false;
                }
                atoms.truncate(marks[depth]);
                i += 1;
            }
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            _ => {
                let start = i;
                if c == b'"' {
                    i += 1;
                    while i < b.len() && b[i] != b'"' {
                        if b[i] == b'\\' {
                            i += 1;
                        }
                        i += 1;
                    }
                    i = (i + 1).min(b.len());
                } else {
                    while i < b.len() && !matches!(b[i], b' ' | b'\t' | b'\r' | b'\n' | b'(' | b')')
                    {
                        i += 1;
                    }
                }
                let Some(tok) = text.get(start..i) else {
                    return false;
                };
                if depth == 0 {
                    return false;
                }
                if expect_head {
                    if c == b'"' {
                        return false;
                    }
                    heads[depth - 1] = tok;
                } else {
                    atoms.push(tok);
                }
            }
        }
        expect_head = false;
    }
    depth == 0
}

fn yes(atoms: &[&str]) -> bool {
    !matches!(atoms.first(), Some(&"no") | Some(&"false"))
}

fn apply_effect(parent: &[&str], head: &str, atoms: &[&str], st: &mut TextStyle) -> bool {
    let num = |k: usize| atoms.get(k).and_then(|a| a.parse::<f64>().ok());
    match (parent, head) {
        ([], "effects") => {
            for a in atoms {
                match *a {
                    "hide" => st.hidden = true,
                    _ => return false,
                }
            }
        }
        (["effects"], "font") => {
            for a in atoms {
                match *a {
                    "bold" => st.bold = true,
                    "italic" => st.italic = true,
                    _ => return false,
                }
            }
        }
        (["effects"], "justify") => {
            for a in atoms {
                match *a {
                    "left" => st.h_justify = -1,
                    "right" => st.h_justify = 1,
                    "top" => st.v_justify = -1,
                    "bottom" => st.v_justify = 1,
                    "mirror" => st.mirrored = true,
                    _ => return false,
                }
            }
        }
        (["effects"], "hide") => {
            if yes(atoms) {
                st.hidden = true;
            }
        }
        (["effects"], "href") => {}
        (["effects", "font"], "size") => {
            let Some(h) = num(0) else { return false };
            st.height = h;
            st.width = num(1).unwrap_or(h);
        }
        (["effects", "font"], "thickness") => st.thickness = num(0),
        (["effects", "font"], "bold") => st.bold = yes(atoms),
        (["effects", "font"], "italic") => st.italic = yes(atoms),
        (["effects", "font"], "face") => {
            st.face = atoms
                .first()
                .map(|a| metaclaw_kicad::decode_kicad_string(a).into_owned())
        }
        (["effects", "font"], "line_spacing") => {}
        (["effects", "font"], "color") => {
            let c = [num(0), num(1), num(2), num(3)];
            if c.iter().take(3).any(Option::is_none) {
                return false;
            }
            let rgba = [
                c[0].unwrap(),
                c[1].unwrap(),
                c[2].unwrap(),
                c[3].unwrap_or(1.0),
            ];
            st.color = (rgba != [0.0; 4]).then_some(rgba);
        }
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effects_text_reads_like_the_tree() {
        let cases = [
            "(property \"A\" \"1\" (at 0 0 0) (effects (font (size 1.27 1.524))))",
            "(property \"A\" \"1\" (at 0 0 0) (hide yes) (effects (font (size 1 1) (bold yes) (italic no)) (justify left bottom)))",
            "(label \"X\" (at 0 0 0) (effects (font (face \"Arial\") (size 2 2) (thickness 0.3) bold (color 255 0 0 1)) (justify right top mirror) hide))",
            "(text \"T\" (effects (font (size 1 1) (color 0 0 0 0)) (hide no)))",
            "(text \"T\" (effects (font (size 1 1)) (href \"x\")))",
            "(text \"T\" (effects (font (size 1 1) (line_spacing 1.2))))",
        ];
        for c in cases {
            let doc = metaclaw_kicad::parse(c).unwrap();
            let r = R::new(&doc);
            let root = doc.root();
            let from_text = r.text_style(root);
            let from_tree = r.text_style_tree(root, r.find(root, "effects"));
            assert_eq!(from_text, from_tree, "{c}");
        }
    }
}
