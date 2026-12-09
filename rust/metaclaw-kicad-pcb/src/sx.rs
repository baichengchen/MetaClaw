//! Small readers over the lossless tree. Every function reads; none changes the document.

use metaclaw_kicad::{Document, NodeId, POINT_ARC};

use crate::geom::{Pt, arc_points_into};

pub(crate) fn num(doc: &Document, list: NodeId, i: usize) -> Option<f64> {
    doc.f64_at(list, i)
}

/// `(head x y ...)` -> (x, y).
pub(crate) fn xy(doc: &Document, list: NodeId) -> Option<Pt> {
    Some(Pt::new(doc.f64_at(list, 1)?, doc.f64_at(list, 2)?))
}

pub(crate) fn sub(doc: &Document, list: NodeId, head: &str) -> Option<NodeId> {
    doc.find_list(list, head)
}

pub(crate) fn sub_xy(doc: &Document, list: NodeId, head: &str) -> Option<Pt> {
    xy(doc, sub(doc, list, head)?)
}

/// First number of child `(head n ...)`.
pub(crate) fn sub_num(doc: &Document, list: NodeId, head: &str) -> Option<f64> {
    doc.f64_at(sub(doc, list, head)?, 1)
}

/// Decoded first atom of child `(head "value")`.
pub(crate) fn sub_str(doc: &Document, list: NodeId, head: &str) -> Option<String> {
    Some(doc.str_at(sub(doc, list, head)?, 1)?.into_owned())
}

/// Decoded atom `i` of `list`.
pub(crate) fn str_at(doc: &Document, list: NodeId, i: usize) -> Option<String> {
    Some(doc.str_at(list, i)?.into_owned())
}

/// `(head yes)` / `(head no)` / `(head)`; a bare `(head)` means yes (older files).
pub(crate) fn flag_of(doc: &Document, list: NodeId) -> bool {
    match doc.child(list, 1) {
        None => true,
        Some(a) => match doc.raw(a) {
            Some(r) => !matches!(r, "no" | "false" | "\"no\""),
            None => true,
        },
    }
}

pub(crate) fn sub_flag(doc: &Document, list: NodeId, head: &str) -> Option<bool> {
    sub(doc, list, head).map(|l| flag_of(doc, l))
}

/// Whether one of the atoms after the head is the bare symbol `sym` (for `locked`, `hide`, `blind`).
pub(crate) fn has_symbol(doc: &Document, list: NodeId, sym: &str) -> bool {
    doc.iter_children(list)
        .skip(1)
        .any(|c| doc.raw(c) == Some(sym))
}

/// Atom values after the head, as owned strings.
pub(crate) fn atoms(doc: &Document, list: NodeId) -> Vec<String> {
    doc.iter_children(list)
        .skip(1)
        .filter(|&c| doc.is_atom(c))
        .filter_map(|c| doc.value(c).map(|v| v.into_owned()))
        .collect()
}

/// `(xyz x y z)` inside `(head (xyz ..))`.
pub(crate) fn sub_xyz(doc: &Document, list: NodeId, head: &str) -> Option<[f64; 3]> {
    let l = sub(doc, list, head)?;
    let x = sub(doc, l, "xyz")?;
    Some([doc.f64_at(x, 1)?, doc.f64_at(x, 2)?, doc.f64_at(x, 3)?])
}

/// The child lists of one list by head, read once (items have a handful of children, so a linear scan of
/// this small vector is faster than walking the tree again for every field).
pub(crate) struct Kids<'d> {
    doc: &'d Document,
    inline: [(&'d str, NodeId); 12],
    n: usize,
    more: Vec<(&'d str, NodeId)>,
}

impl<'d> Kids<'d> {
    pub(crate) fn of(doc: &'d Document, list: NodeId) -> Kids<'d> {
        let mut k = Kids {
            doc,
            inline: [("", list); 12],
            n: 0,
            more: Vec::new(),
        };
        for c in doc.child_lists(list) {
            let Some(h) = doc.head(c) else { continue };
            if k.n < k.inline.len() {
                k.inline[k.n] = (h, c);
                k.n += 1;
            } else {
                k.more.push((h, c));
            }
        }
        k
    }
    pub(crate) fn get(&self, head: &str) -> Option<NodeId> {
        self.inline[..self.n]
            .iter()
            .chain(self.more.iter())
            .find(|(h, _)| *h == head)
            .map(|&(_, n)| n)
    }
    pub(crate) fn xy(&self, head: &str) -> Option<Pt> {
        xy(self.doc, self.get(head)?)
    }
    pub(crate) fn num(&self, head: &str) -> Option<f64> {
        self.doc.f64_at(self.get(head)?, 1)
    }
    pub(crate) fn str(&self, head: &str) -> Option<String> {
        str_at(self.doc, self.get(head)?, 1)
    }
    pub(crate) fn flag(&self, head: &str) -> Option<bool> {
        self.get(head).map(|l| flag_of(self.doc, l))
    }
    /// The item's `(uuid ..)` or `(tstamp ..)` as a key; none when absent or empty.
    pub(crate) fn uuid(&self) -> Option<crate::model::ItemKey> {
        let l = self.get("uuid").or_else(|| self.get("tstamp"))?;
        let v = self.doc.str_at(l, 1)?;
        (!v.is_empty()).then(|| crate::model::ItemKey::parse(&v))
    }

    /// Decoded first atom of `(head ..)`, borrowed when it has no escapes.
    pub(crate) fn cow(&self, head: &str) -> Option<std::borrow::Cow<'d, str>> {
        self.doc.str_at(self.get(head)?, 1)
    }
}

/// The points of a `(pts ...)` list with arcs tessellated (chord error `tol`). Malformed text gives the
/// points read before the error (the tree parsed the list, so this only happens for unexpected entries).
pub(crate) fn polyline(doc: &Document, pts: NodeId, tol: f64) -> Vec<Pt> {
    let Ok(list) = doc.read_points(pts) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(list.count());
    for k in 0..list.count() {
        let o = list.offsets[k] as usize;
        let c = &list.coords;
        if list.kinds[k] == POINT_ARC {
            let s = Pt::new(c[o], c[o + 1]);
            let m = Pt::new(c[o + 2], c[o + 3]);
            let e = Pt::new(c[o + 4], c[o + 5]);
            if out.last() == Some(&s) {
                out.pop();
            }
            arc_points_into(s, m, e, tol, &mut out);
        } else {
            out.push(Pt::new(c[o], c[o + 1]));
        }
    }
    out
}
