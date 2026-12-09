//! Turning a command into tree edits. Planning reads the current models and documents and decides every
//! edit (with the node ids it touches and the text of new nodes) before anything changes; the command then
//! applies the plan through the session's `Recording`, so revert and redo replay exactly those changes.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use metaclaw_kicad::{Document, Documents, EditError, Layout, NodeId, Recording};

use crate::edit::command::{NewLabelKind, SchCommand, SymbolFlag};
use crate::edit::text::{self, a, n, q};
use crate::error::SchError;
use crate::geom::{Mirror, Pt, Transform, on_segment};
use crate::model::{LabelKind, LibSymbol, Schematic, Symbol};
use crate::place::{PlacedPin, placed_pins};
use crate::project::{Project, resolve_sheet_file};
use crate::uuid::UuidSource;

/// Where a new node goes in its parent.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Anchor {
    Before(NodeId),
    After(NodeId),
    End,
}

/// One planned tree edit on document `doc`.
#[derive(Clone, Debug)]
pub(crate) enum Edit {
    /// Child `index` of `list` (0 is the head) becomes the number `value`.
    Number {
        doc: String,
        list: NodeId,
        index: usize,
        value: f64,
        decimals: Option<u32>,
    },
    /// Child `index` of `list` gets this raw atom text.
    Atom {
        doc: String,
        list: NodeId,
        index: usize,
        raw: String,
    },
    /// A new node read from `text`, laid out as KiCad writes it.
    Insert {
        doc: String,
        parent: NodeId,
        at: Anchor,
        text: String,
    },
    Remove {
        doc: String,
        node: NodeId,
    },
}

/// A command's label, the documents it changes and its edits in order.
pub(crate) struct Plan {
    pub label: String,
    pub docs: Vec<String>,
    pub edits: Vec<Edit>,
}

/// Apply a plan inside a command body.
pub(crate) fn run(rec: &mut Recording<'_>, edits: &[Edit]) -> Result<(), EditError> {
    for e in edits {
        match e {
            Edit::Number {
                doc,
                list,
                index,
                value,
                decimals,
            } => rec.edit(doc, |d| d.set_number_at(*list, *index, *value, *decimals))?,
            Edit::Atom {
                doc,
                list,
                index,
                raw,
            } => rec.edit(doc, |d| {
                let len = d.len(*list);
                let atom = d
                    .child(*list, *index)
                    .ok_or(EditError::IndexOutOfRange { index: *index, len })?;
                d.set_atom(atom, raw)
            })?,
            Edit::Insert {
                doc,
                parent,
                at,
                text,
            } => {
                let node = rec.doc_mut(doc)?.parse_node(text)?;
                rec.edit(doc, |d| {
                    let index = match *at {
                        Anchor::Before(n) | Anchor::After(n) => {
                            if d.parent(n) != Some(*parent) {
                                return Err(EditError::NotAttached);
                            }
                            let i = d.index_of(n).ok_or(EditError::NotAttached)?;
                            if matches!(at, Anchor::After(_)) {
                                i + 1
                            } else {
                                i
                            }
                        }
                        Anchor::End => d.len(*parent),
                    };
                    d.insert_child(*parent, index, node, Layout::Kicad)
                })?
            }
            Edit::Remove { doc, node } => rec.edit(doc, |d| d.remove_node(*node))?,
        }
    }
    Ok(())
}

/// What planning reads.
pub(crate) struct Ctx<'a> {
    pub project: &'a Project,
    pub docs: &'a Documents,
    pub libraries: &'a BTreeMap<String, Document>,
    pub project_name: &'a str,
}

/// A sheet file being edited: its model, document and the units of its first instance.
struct Sheet<'a> {
    file: String,
    sch: &'a Schematic,
    doc: &'a Document,
    units: Vec<u32>,
    /// Instance paths of every use of the file, in hierarchy order.
    paths: Vec<String>,
}

/// An item of a sheet found by uuid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Found {
    Symbol(usize),
    Line(usize),
    BusEntry(usize),
    Junction(usize),
    NoConnect(usize),
    Label(usize),
    Sheet(usize),
    SheetPin(usize, usize),
    Text(usize),
    TextBox(usize),
    Graphic(usize),
    Image(usize),
}

fn err(m: impl Into<String>) -> SchError {
    SchError::new(m)
}

/// Heads of the lists holding a point of an item (moved by a translation).
const POS_HEADS: [&str; 6] = ["at", "xy", "start", "end", "center", "mid"];
/// Lists that hold no point of the item (not walked).
const NO_POS: [&str; 5] = ["effects", "instances", "stroke", "fill", "lib_symbols"];

fn xy(doc: &Document, list: NodeId) -> Pt {
    Pt::new(
        doc.f64_at(list, 1).unwrap_or(0.0),
        doc.f64_at(list, 2).unwrap_or(0.0),
    )
}

fn uuid_of(doc: &Document, node: NodeId) -> String {
    doc.find_list(node, "uuid")
        .and_then(|u| doc.str_at(u, 1).map(|s| s.into_owned()))
        .unwrap_or_default()
}

/// The point lists inside an item, in tree order.
fn pos_lists(doc: &Document, node: NodeId, out: &mut Vec<NodeId>) {
    for c in doc.child_lists(node) {
        let head = doc.head(c).unwrap_or("");
        if POS_HEADS.contains(&head) {
            if doc.f64_at(c, 1).is_some() && doc.f64_at(c, 2).is_some() {
                out.push(c);
            }
        } else if !NO_POS.contains(&head) {
            pos_lists(doc, c, out);
        }
    }
}

/// Rank of an item kind in the order KiCad 10 saves a sheet (items of one kind sorted by uuid).
fn rank_of_head(head: &str) -> Option<u8> {
    Some(match head {
        "text" | "text_box" => 0,
        "junction" => 1,
        "no_connect" => 2,
        "bus_entry" => 3,
        "wire" | "bus" | "polyline" => 4,
        "label" => 5,
        "global_label" => 6,
        "hierarchical_label" => 7,
        "netclass_flag" | "directive_label" => 8,
        "symbol" => 9,
        "sheet" => 10,
        _ => return None,
    })
}

/// Where a new top-level item goes: before the first item that KiCad would write after it, else before
/// the trailing lists (`sheet_instances`, embedded files), else at the end.
fn top_anchor(sheet: &Sheet, head: &str, uuid: &str) -> Anchor {
    let (sch, doc) = (sheet.sch, sheet.doc);
    let rank = rank_of_head(head).unwrap_or(4);
    let key = (rank, uuid);
    let mut best: Option<(usize, NodeId)> = None;
    let mut consider = |node: NodeId, r: u8, u: &str| {
        if (r, u) > key
            && let Some(i) = doc.index_of(node)
            && best.is_none_or(|(b, _)| i < b)
        {
            best = Some((i, node));
        }
    };
    for x in &sch.texts {
        consider(x.node, 0, &x.uuid);
    }
    for x in &sch.text_boxes {
        consider(x.node, 0, &x.uuid);
    }
    for x in &sch.junctions {
        consider(x.node, 1, &x.uuid);
    }
    for x in &sch.no_connects {
        consider(x.node, 2, &x.uuid);
    }
    for x in &sch.bus_entries {
        consider(x.node, 3, &x.uuid);
    }
    for x in &sch.lines {
        consider(x.node, 4, &x.uuid);
    }
    for x in &sch.labels {
        let r = match x.kind {
            LabelKind::Local => 5,
            LabelKind::Global => 6,
            LabelKind::Hierarchical => 7,
            LabelKind::Directive => 8,
        };
        consider(x.node, r, &x.uuid);
    }
    for x in &sch.symbols {
        consider(x.node, 9, &x.uuid);
    }
    for x in &sch.sheets {
        consider(x.node, 10, &x.uuid);
    }
    if let Some((_, node)) = best {
        return Anchor::Before(node);
    }
    for c in doc.child_lists(doc.root()) {
        if matches!(
            doc.head(c),
            Some("sheet_instances" | "symbol_instances" | "embedded_fonts" | "embedded_files")
        ) {
            return Anchor::Before(c);
        }
    }
    Anchor::End
}

/// Next free references, numbered as KiCad's annotation does ("first free number"; power and flag symbols
/// get `0` before the number, `#PWR01`).
struct Refs {
    used: HashMap<String, BTreeSet<u64>>,
}

/// `U101` -> ("U", Some(101)); `#PWR0001` -> ("#PWR", Some(1)); `R?` -> ("R", None).
fn split_reference(r: &str) -> (String, Option<u64>) {
    let t = r.trim_end_matches('?');
    let digits = t.len() - t.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    let (p, d) = t.split_at(t.len() - digits);
    (p.to_string(), d.parse().ok())
}

impl Refs {
    fn new(project: &Project) -> Refs {
        let mut used: HashMap<String, BTreeSet<u64>> = HashMap::new();
        for (_, _, r, _) in project.placed_symbols() {
            if let (p, Some(k)) = split_reference(&r) {
                used.entry(p).or_default().insert(k);
            }
        }
        Refs { used }
    }
    fn next(&mut self, prefix: &str) -> String {
        let set = self.used.entry(prefix.to_string()).or_default();
        let mut k = 1;
        while set.contains(&k) {
            k += 1;
        }
        set.insert(k);
        if prefix.starts_with('#') {
            format!("{prefix}0{k}")
        } else {
            format!("{prefix}{k}")
        }
    }
}

/// Collects edits of one plan, with at most one new position per point list.
struct Builder {
    edits: Vec<Edit>,
    targets: Vec<(String, NodeId, Pt)>,
    targeted: HashSet<NodeId>,
    /// Items that moved with the command (not dragged again).
    moved: HashSet<NodeId>,
    docs: Vec<String>,
}

impl Builder {
    fn new(doc: &str) -> Builder {
        Builder {
            edits: Vec::new(),
            targets: Vec::new(),
            targeted: HashSet::new(),
            moved: HashSet::new(),
            docs: vec![doc.to_string()],
        }
    }
    fn touch(&mut self, doc: &str) {
        if !self.docs.iter().any(|d| d == doc) {
            self.docs.push(doc.to_string());
        }
    }
    fn set_pos(&mut self, doc: &str, list: NodeId, p: Pt) {
        if self.targeted.insert(list) {
            self.targets.push((doc.to_string(), list, p));
        }
    }
    fn shift(&mut self, sheet: &Sheet, node: NodeId, d: Pt) {
        let mut lists = Vec::new();
        pos_lists(sheet.doc, node, &mut lists);
        for l in lists {
            let p = xy(sheet.doc, l);
            self.set_pos(&sheet.file, l, p + d);
        }
    }
    fn atom(&mut self, doc: &str, list: NodeId, index: usize, raw: String) {
        self.edits.push(Edit::Atom {
            doc: doc.to_string(),
            list,
            index,
            raw,
        });
    }
    fn insert(&mut self, doc: &str, parent: NodeId, at: Anchor, text: String) {
        self.touch(doc);
        self.edits.push(Edit::Insert {
            doc: doc.to_string(),
            parent,
            at,
            text,
        });
    }
    fn remove(&mut self, doc: &str, node: NodeId) {
        self.edits.push(Edit::Remove {
            doc: doc.to_string(),
            node,
        });
    }
    /// The edits, point moves first, with unchanged numbers left out (their text stays as it is).
    fn finish(self, docs: &Documents, label: String) -> Plan {
        let mut edits = Vec::new();
        for (doc, list, p) in self.targets {
            let Some(d) = docs.get(&doc) else { continue };
            for (index, v) in [(1, p.x), (2, p.y)] {
                let now = d.child(list, index).and_then(|c| d.raw(c));
                if now != Some(n(v).as_str()) {
                    edits.push(Edit::Number {
                        doc: doc.clone(),
                        list,
                        index,
                        value: v,
                        decimals: Some(metaclaw_kicad::SCHEMATIC_DECIMALS),
                    });
                }
            }
        }
        edits.extend(self.edits);
        Plan {
            label,
            docs: self.docs,
            edits,
        }
    }
}

impl<'a> Ctx<'a> {
    /// The other units of a multi-unit part, as (file, symbol index): placed symbols of the same `lib_id`
    /// that carry one of this symbol's annotated references in some sheet instance. KiCad's symbol
    /// properties dialog copies fields and attribute flags to every other unit; left unequal, KiCad's
    /// netlist takes one unit's value in an order that depends on its spatial index (measured on
    /// tinytapeout J4), so the field and flag commands keep the units equal too.
    fn other_units(&self, sheet: &Sheet, i: usize) -> Vec<(String, usize)> {
        let sym = &sheet.sch.symbols[i];
        if sheet.sch.lib_of(sym).is_none_or(|l| l.unit_count <= 1) {
            return Vec::new();
        }
        let refs: HashSet<&str> = sheet
            .paths
            .iter()
            .map(|p| sym.reference_for(p).0)
            .filter(|r| !crate::checks::is_unannotated(r))
            .collect();
        if refs.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (file, sch) in &self.project.files {
            let paths: Vec<&str> = self
                .project
                .instances_of(file)
                .map(|k| self.project.instances[k].path.as_str())
                .collect();
            for (k, s) in sch.symbols.iter().enumerate() {
                if (file == &sheet.file && k == i) || s.lib_id != sym.lib_id {
                    continue;
                }
                if paths.iter().any(|p| refs.contains(s.reference_for(p).0)) {
                    out.push((file.clone(), k));
                }
            }
        }
        out
    }

    fn sheet(&self, file: &str) -> Result<Sheet<'a>, SchError> {
        let key = crate::project::normalize_path(file)
            .ok_or_else(|| err(format!("{file:?} is not a usable path")))?;
        let sch = self
            .project
            .files
            .get(&key)
            .ok_or_else(|| err(format!("{key} is not a schematic of the project")))?;
        let doc = self
            .docs
            .get(&key)
            .ok_or_else(|| err(format!("{key} is not open")))?;
        let insts: Vec<usize> = self.project.instances_of(&key).collect();
        let units = match insts.first() {
            Some(&i) => self.project.units(i),
            None => sch.symbols.iter().map(|s| s.unit).collect(),
        };
        let paths = insts
            .iter()
            .map(|&i| self.project.instances[i].path.clone())
            .collect();
        Ok(Sheet {
            file: key,
            sch,
            doc,
            units,
            paths,
        })
    }
}

fn find(sheet: &Sheet, uuid: &str) -> Option<Found> {
    let s = sheet.sch;
    if let Some(i) = s.symbols.iter().position(|x| x.uuid == uuid) {
        return Some(Found::Symbol(i));
    }
    if let Some(i) = s.lines.iter().position(|x| x.uuid == uuid) {
        return Some(Found::Line(i));
    }
    if let Some(i) = s.labels.iter().position(|x| x.uuid == uuid) {
        return Some(Found::Label(i));
    }
    if let Some(i) = s.junctions.iter().position(|x| x.uuid == uuid) {
        return Some(Found::Junction(i));
    }
    if let Some(i) = s.no_connects.iter().position(|x| x.uuid == uuid) {
        return Some(Found::NoConnect(i));
    }
    if let Some(i) = s.bus_entries.iter().position(|x| x.uuid == uuid) {
        return Some(Found::BusEntry(i));
    }
    if let Some(i) = s.sheets.iter().position(|x| x.uuid == uuid) {
        return Some(Found::Sheet(i));
    }
    for (i, sh) in s.sheets.iter().enumerate() {
        if let Some(k) = sh.pins.iter().position(|p| p.uuid == uuid) {
            return Some(Found::SheetPin(i, k));
        }
    }
    if let Some(i) = s.texts.iter().position(|x| x.uuid == uuid) {
        return Some(Found::Text(i));
    }
    if let Some(i) = s.text_boxes.iter().position(|x| x.uuid == uuid) {
        return Some(Found::TextBox(i));
    }
    if let Some(i) = s.images.iter().position(|x| x.uuid == uuid) {
        return Some(Found::Image(i));
    }
    s.graphics
        .iter()
        .position(|g| uuid_of(sheet.doc, g.node) == uuid)
        .map(Found::Graphic)
}

fn node_of(sheet: &Sheet, f: Found) -> NodeId {
    let s = sheet.sch;
    match f {
        Found::Symbol(i) => s.symbols[i].node,
        Found::Line(i) => s.lines[i].node,
        Found::BusEntry(i) => s.bus_entries[i].node,
        Found::Junction(i) => s.junctions[i].node,
        Found::NoConnect(i) => s.no_connects[i].node,
        Found::Label(i) => s.labels[i].node,
        Found::Sheet(i) => s.sheets[i].node,
        Found::SheetPin(i, k) => s.sheets[i].pins[k].node,
        Found::Text(i) => s.texts[i].node,
        Found::TextBox(i) => s.text_boxes[i].node,
        Found::Graphic(i) => s.graphics[i].node,
        Found::Image(i) => s.images[i].node,
    }
}

/// The point that snaps to the grid when an item moves.
fn anchor_of(sheet: &Sheet, f: Found) -> Pt {
    let s = sheet.sch;
    match f {
        Found::Symbol(i) => s.symbols[i].at,
        Found::Line(i) => s.lines[i].points.first().copied().unwrap_or_default(),
        Found::BusEntry(i) => s.bus_entries[i].at,
        Found::Junction(i) => s.junctions[i].at,
        Found::NoConnect(i) => s.no_connects[i].at,
        Found::Label(i) => s.labels[i].at,
        Found::Sheet(i) => s.sheets[i].at,
        Found::SheetPin(i, k) => s.sheets[i].pins[k].at,
        Found::Text(i) => s.texts[i].at,
        Found::TextBox(i) => s.text_boxes[i].at,
        Found::Image(i) => s.images[i].at,
        Found::Graphic(i) => {
            let mut v = Vec::new();
            pos_lists(sheet.doc, s.graphics[i].node, &mut v);
            v.first().map(|&l| xy(sheet.doc, l)).unwrap_or_default()
        }
    }
}

fn resolve(sheet: &Sheet, uuids: &[String]) -> Result<Vec<Found>, SchError> {
    let mut out: Vec<Found> = Vec::new();
    for u in uuids {
        let f = find(sheet, u).ok_or_else(|| err(format!("{}: no item {u}", sheet.file)))?;
        if !out.contains(&f) {
            out.push(f);
        }
    }
    if out.is_empty() {
        return Err(err("no items given"));
    }
    Ok(out)
}

fn symbol_by_uuid(sheet: &Sheet, uuid: &str) -> Result<usize, SchError> {
    match find(sheet, uuid) {
        Some(Found::Symbol(i)) => Ok(i),
        Some(_) => Err(err(format!("{uuid} is not a symbol"))),
        None => Err(err(format!("{}: no symbol {uuid}", sheet.file))),
    }
}

/// Pins of every symbol of the sheet as its first instance shows them.
fn all_pins(sheet: &Sheet) -> Vec<Vec<PlacedPin>> {
    sheet
        .sch
        .symbols
        .iter()
        .enumerate()
        .map(|(i, s)| match sheet.sch.lib_of(s) {
            Some(lib) => placed_pins(lib, s, sheet.units[i]),
            None => Vec::new(),
        })
        .collect()
}

/// Keep what touches `old` connected when a pin (or sheet pin) goes from `old` to `new`, its outward
/// direction turning by `turn` degrees. Labels, no-connects and junctions there follow and wire ends there
/// stretch; when something that stays put also touches `old` (another symbol's pin, a sheet pin, the inside
/// of a wire) a wire from `old` to `new` is added instead.
fn attach(
    b: &mut Builder,
    sheet: &Sheet,
    pins: &[Vec<PlacedPin>],
    old: Pt,
    new: Pt,
    turn: f64,
    uuids: &mut dyn UuidSource,
) {
    let s = sheet.sch;
    let o = old.iu();
    let moves = o != new.iu();
    let fixed = s
        .symbols
        .iter()
        .enumerate()
        .any(|(i, sym)| !b.moved.contains(&sym.node) && pins[i].iter().any(|p| p.end_iu == o))
        || s.sheets
            .iter()
            .any(|sh| !b.moved.contains(&sh.node) && sh.pins.iter().any(|p| p.at.iu() == o))
        || s.lines.iter().any(|l| {
            !b.moved.contains(&l.node)
                && l.points.windows(2).any(|w| {
                    let (p, q) = (w[0].iu(), w[1].iu());
                    o != p && o != q && on_segment(o, p, q)
                })
        });
    if fixed {
        if moves {
            let u = uuids.next_uuid();
            let at = top_anchor(sheet, "wire", &u);
            b.insert(
                &sheet.file,
                sheet.doc.root(),
                at,
                text::wire(old, new, false, &u),
            );
        }
        return;
    }
    let d = new - old;
    for l in &s.labels {
        if l.at.iu() != o || b.moved.contains(&l.node) {
            continue;
        }
        b.moved.insert(l.node);
        b.shift(sheet, l.node, d);
        if turn.rem_euclid(360.0) != 0.0 {
            let angle = (l.angle + turn).rem_euclid(360.0);
            if let Some(at) = sheet.doc.find_list(l.node, "at")
                && sheet.doc.len(at) > 3
            {
                b.atom(&sheet.file, at, 3, a(angle));
            }
            set_label_justify(b, sheet, l.node, angle);
        }
    }
    for x in &s.no_connects {
        if x.at.iu() == o && b.moved.insert(x.node) {
            b.shift(sheet, x.node, d);
        }
    }
    for x in &s.junctions {
        if x.at.iu() == o && b.moved.insert(x.node) {
            b.shift(sheet, x.node, d);
        }
    }
    if !moves {
        return;
    }
    for l in &s.lines {
        if b.moved.contains(&l.node) || l.bus {
            continue;
        }
        let Some(pts) = sheet.doc.find_list(l.node, "pts") else {
            continue;
        };
        let xys: Vec<NodeId> = sheet.doc.lists_with_head(pts, "xy").collect();
        if let (Some(&first), Some(&last)) = (xys.first(), xys.last()) {
            for end in [first, last] {
                if xy(sheet.doc, end).iu() == o {
                    b.set_pos(&sheet.file, end, new);
                }
            }
        }
    }
}

/// `(head yes|no)` of a placed symbol set to `word`.
fn set_flag(b: &mut Builder, sheet: &Sheet, sym: NodeId, head: &str, word: &str) {
    let doc = sheet.doc;
    match doc.find_list(sym, head) {
        Some(l) if doc.len(l) >= 2 => {
            if doc.child(l, 1).and_then(|c| doc.raw(c)) != Some(word) {
                b.atom(&sheet.file, l, 1, word.to_string());
            }
        }
        Some(l) => {
            b.remove(&sheet.file, l);
            b.insert(
                &sheet.file,
                sym,
                Anchor::Before(l),
                format!("({head} {word})"),
            );
        }
        None => {
            let at = doc
                .find_list(sym, "uuid")
                .map_or(Anchor::End, Anchor::Before);
            b.insert(&sheet.file, sym, at, format!("({head} {word})"));
        }
    }
}

/// The horizontal justification KiCad writes for a label at `angle` (`left` .. or `right` ..).
fn set_label_justify(b: &mut Builder, sheet: &Sheet, label: NodeId, angle: f64) {
    let doc = sheet.doc;
    let Some(j) = doc
        .find_list(label, "effects")
        .and_then(|e| doc.find_list(e, "justify"))
    else {
        return;
    };
    let want = text::label_h_justify(angle);
    for (k, c) in doc.iter_children(j).enumerate().skip(1) {
        if let Some(raw) = doc.raw(c)
            && (raw == "left" || raw == "right")
        {
            if raw != want {
                b.atom(&sheet.file, j, k, want.to_string());
            }
            return;
        }
    }
}

/// The text of a placed copy of a library property: its `at` placed at `at`, its value replaced by `value`.
fn placed_property(doc: &Document, prop: NodeId, at: Pt, value: Option<&str>) -> String {
    let mut out = String::from("(");
    for (k, c) in doc.iter_children(prop).enumerate() {
        if k > 0 {
            out.push(' ');
        }
        if k == 2
            && let Some(v) = value
        {
            out.push_str(&q(v));
        } else if doc.head(c) == Some("at") {
            let angle = doc.f64_at(c, 3).unwrap_or(0.0);
            out.push_str(&text::at3(at, angle));
        } else {
            out.push_str(&doc.print_bare(c));
        }
    }
    out.push(')');
    out
}

/// A copy of an item moved by `d`, with new uuids. For a symbol, `symbol` holds the text of its new
/// `(instances ..)` and the reference its `Reference` field shows.
fn rewrite(
    doc: &Document,
    node: NodeId,
    d: Pt,
    top_uuid: &str,
    symbol: Option<&(String, String)>,
    uuids: &mut dyn UuidSource,
) -> String {
    struct W<'a> {
        doc: &'a Document,
        d: Pt,
        top_uuid: &'a str,
        symbol: Option<&'a (String, String)>,
    }
    fn walk(w: &W, node: NodeId, depth: usize, uuids: &mut dyn UuidSource, out: &mut String) {
        let doc = w.doc;
        let head = doc.head(node).unwrap_or("");
        if head == "uuid" {
            let u = if depth == 1 {
                w.top_uuid.to_string()
            } else {
                uuids.next_uuid()
            };
            out.push_str(&format!("(uuid {})", q(&u)));
            return;
        }
        if head == "instances"
            && depth == 1
            && let Some((t, _)) = w.symbol
        {
            out.push_str(t);
            return;
        }
        let reference = match w.symbol {
            Some((_, r)) if depth == 1 && head == "property" => {
                (doc.str_at(node, 1).as_deref() == Some("Reference")).then_some(r.as_str())
            }
            _ => None,
        };
        let shift = POS_HEADS.contains(&head)
            && doc.f64_at(node, 1).is_some()
            && doc.f64_at(node, 2).is_some();
        out.push('(');
        for (k, c) in doc.iter_children(node).enumerate() {
            if k > 0 {
                out.push(' ');
            }
            if doc.is_atom(c) {
                if shift && (k == 1 || k == 2) {
                    let v = doc.f64_at(node, k).unwrap_or(0.0) + if k == 1 { w.d.x } else { w.d.y };
                    out.push_str(&n(v));
                } else if k == 2
                    && let Some(r) = reference
                {
                    out.push_str(&q(r));
                } else {
                    out.push_str(doc.raw(c).unwrap_or(""));
                }
            } else if NO_POS.contains(&doc.head(c).unwrap_or(""))
                && doc.head(c) != Some("instances")
            {
                out.push_str(&doc.print_bare(c));
            } else {
                walk(w, c, depth + 1, uuids, out);
            }
        }
        out.push(')');
    }
    let w = W {
        doc,
        d,
        top_uuid,
        symbol,
    };
    let mut out = String::new();
    walk(&w, node, 0, uuids, &mut out);
    out
}

/// `(instances (project "name" (path ".." (reference "..") (unit n)) ..))`.
fn instances_text(project: &str, rows: &[(String, String, u32)]) -> String {
    let mut t = format!("(instances (project {}", q(project));
    for (path, r, unit) in rows {
        t.push_str(&format!(
            " (path {} (reference {}) (unit {unit}))",
            q(path),
            q(r)
        ));
    }
    t.push_str("))");
    t
}

const MANDATORY: [&str; 5] = [
    "Reference",
    "Value",
    "Footprint",
    "Datasheet",
    "Description",
];

impl Ctx<'_> {
    /// Plan a command. Uuids are drawn from `uuids` only for new items.
    pub(crate) fn plan(
        &self,
        cmd: &SchCommand,
        uuids: &mut dyn UuidSource,
    ) -> Result<Plan, SchError> {
        cmd.validate().map_err(err)?;
        let cmd = &cmd.normalized();
        let plan = self.plan_valid(cmd, uuids)?;
        // Moved points stay inside what a file can hold (a valid vector can still push an item out).
        for e in &plan.edits {
            if let Edit::Number { value, .. } = e
                && !(value.is_finite()
                    && value.abs() <= 2.0 * crate::edit::command::MAX_COORDINATE_MM)
            {
                return Err(err(format!(
                    "the command would write the coordinate {value}"
                )));
            }
        }
        Ok(plan)
    }

    fn plan_valid(&self, cmd: &SchCommand, uuids: &mut dyn UuidSource) -> Result<Plan, SchError> {
        match cmd {
            SchCommand::Move {
                file,
                items,
                delta,
                snap,
            } => self.plan_move(file, items, *delta, *snap, uuids),
            SchCommand::Rotate { file, symbol, ccw } => {
                let step = Transform::rotate_step(*ccw);
                self.plan_orient(file, symbol, step, "Rotate", uuids)
            }
            SchCommand::Mirror { file, symbol, axis } => {
                let step = Transform::mirror_step(*axis);
                self.plan_orient(file, symbol, step, "Mirror", uuids)
            }
            SchCommand::SetField {
                file,
                symbol,
                name,
                value,
            } => {
                if name == "Reference" {
                    return self.plan_reference(file, symbol, None, value);
                }
                let sheet = self.sheet(file)?;
                let i = symbol_by_uuid(&sheet, symbol)?;
                let sym = &sheet.sch.symbols[i];
                let f = sym
                    .field(name)
                    .ok_or_else(|| err(format!("{} has no field {name}", sym.uuid)))?;
                let mut b = Builder::new(&sheet.file);
                b.atom(&sheet.file, f.node, 2, q(value));
                for (file2, k) in self.other_units(&sheet, i) {
                    let other = self.sheet(&file2)?;
                    if let Some(f2) = other.sch.symbols[k].field(name)
                        && f2.value != *value
                    {
                        b.touch(&other.file);
                        b.atom(&other.file, f2.node, 2, q(value));
                    }
                }
                Ok(b.finish(self.docs, format!("Set {name}")))
            }
            SchCommand::SetReference {
                file,
                symbol,
                path,
                reference,
            } => self.plan_reference(file, symbol, path.as_deref(), reference),
            SchCommand::AddField {
                file,
                symbol,
                name,
                value,
                visible,
            } => {
                let sheet = self.sheet(file)?;
                let i = symbol_by_uuid(&sheet, symbol)?;
                let sym = &sheet.sch.symbols[i];
                if name.is_empty() || sym.field(name).is_some() {
                    return Err(err(format!("{} already has a field {name:?}", sym.uuid)));
                }
                let after = sym
                    .fields
                    .last()
                    .map(|f| f.node)
                    .or_else(|| sheet.doc.find_list(sym.node, "uuid"))
                    .ok_or_else(|| err("the symbol has neither fields nor a uuid"))?;
                let mut b = Builder::new(&sheet.file);
                b.insert(
                    &sheet.file,
                    sym.node,
                    Anchor::After(after),
                    text::property(name, value, sym.at, !visible),
                );
                for (file2, k) in self.other_units(&sheet, i) {
                    let other = self.sheet(&file2)?;
                    let s2 = &other.sch.symbols[k];
                    if s2.field(name).is_some() {
                        continue;
                    }
                    if let Some(after) = s2
                        .fields
                        .last()
                        .map(|f| f.node)
                        .or_else(|| other.doc.find_list(s2.node, "uuid"))
                    {
                        b.insert(
                            &other.file,
                            s2.node,
                            Anchor::After(after),
                            text::property(name, value, s2.at, !visible),
                        );
                    }
                }
                Ok(b.finish(self.docs, format!("Add field {name}")))
            }
            SchCommand::RemoveField { file, symbol, name } => {
                let sheet = self.sheet(file)?;
                let i = symbol_by_uuid(&sheet, symbol)?;
                let sym = &sheet.sch.symbols[i];
                if MANDATORY.contains(&name.as_str()) {
                    return Err(err(format!("{name} is a mandatory field")));
                }
                let f = sym
                    .field(name)
                    .ok_or_else(|| err(format!("{} has no field {name}", sym.uuid)))?;
                let mut b = Builder::new(&sheet.file);
                b.remove(&sheet.file, f.node);
                for (file2, k) in self.other_units(&sheet, i) {
                    let other = self.sheet(&file2)?;
                    if let Some(f2) = other.sch.symbols[k].field(name) {
                        b.touch(&other.file);
                        b.remove(&other.file, f2.node);
                    }
                }
                Ok(b.finish(self.docs, format!("Remove field {name}")))
            }
            SchCommand::SetFieldVisible {
                file,
                symbol,
                name,
                visible,
            } => self.plan_visible(file, symbol, name, *visible),
            SchCommand::SetFlag {
                file,
                symbol,
                flag,
                value,
            } => {
                let sheet = self.sheet(file)?;
                let i = symbol_by_uuid(&sheet, symbol)?;
                let sym = &sheet.sch.symbols[i];
                let (head, yes) = match flag {
                    SymbolFlag::Dnp => ("dnp", *value),
                    SymbolFlag::ExcludeFromBom => ("in_bom", !*value),
                    SymbolFlag::ExcludeFromBoard => ("on_board", !*value),
                    SymbolFlag::ExcludeFromSim => ("exclude_from_sim", *value),
                };
                let word = if yes { "yes" } else { "no" };
                let mut b = Builder::new(&sheet.file);
                set_flag(&mut b, &sheet, sym.node, head, word);
                for (file2, k) in self.other_units(&sheet, i) {
                    let other = self.sheet(&file2)?;
                    b.touch(&other.file);
                    set_flag(&mut b, &other, other.sch.symbols[k].node, head, word);
                }
                Ok(b.finish(self.docs, format!("Set {head} {word}")))
            }
            SchCommand::Delete { file, items } => self.plan_delete(file, items),
            SchCommand::AddWire { file, points, bus } => self.plan_wire(file, points, *bus, uuids),
            SchCommand::AddJunction { file, at } => {
                let sheet = self.sheet(file)?;
                let u = uuids.next_uuid();
                let mut b = Builder::new(&sheet.file);
                let anchor = top_anchor(&sheet, "junction", &u);
                b.insert(
                    &sheet.file,
                    sheet.doc.root(),
                    anchor,
                    text::junction(*at, &u),
                );
                Ok(b.finish(self.docs, "Add junction".into()))
            }
            SchCommand::AddNoConnect { file, at } => {
                let sheet = self.sheet(file)?;
                let u = uuids.next_uuid();
                let mut b = Builder::new(&sheet.file);
                let anchor = top_anchor(&sheet, "no_connect", &u);
                b.insert(
                    &sheet.file,
                    sheet.doc.root(),
                    anchor,
                    text::no_connect(*at, &u),
                );
                Ok(b.finish(self.docs, "Add no-connect flag".into()))
            }
            SchCommand::AddLabel {
                file,
                kind,
                text: t,
                at,
                angle,
                shape,
            } => {
                let sheet = self.sheet(file)?;
                if t.is_empty() {
                    return Err(err("a label needs a text"));
                }
                let u = uuids.next_uuid();
                let head = match kind {
                    NewLabelKind::Local => "label",
                    NewLabelKind::Global => "global_label",
                    NewLabelKind::Hierarchical => "hierarchical_label",
                };
                let mut b = Builder::new(&sheet.file);
                let anchor = top_anchor(&sheet, head, &u);
                b.insert(
                    &sheet.file,
                    sheet.doc.root(),
                    anchor,
                    text::label(*kind, t, *at, *angle, shape, &u),
                );
                Ok(b.finish(self.docs, format!("Add label {t}")))
            }
            SchCommand::AddText {
                file,
                text: t,
                at,
                angle,
            } => {
                let sheet = self.sheet(file)?;
                let u = uuids.next_uuid();
                let mut b = Builder::new(&sheet.file);
                let anchor = top_anchor(&sheet, "text", &u);
                b.insert(
                    &sheet.file,
                    sheet.doc.root(),
                    anchor,
                    text::text(t, *at, *angle, &u),
                );
                Ok(b.finish(self.docs, "Add text".into()))
            }
            SchCommand::AddSymbol {
                file,
                lib_id,
                library,
                at,
                angle,
                mirror,
                unit,
                annotate,
            } => self.plan_add_symbol(
                file,
                lib_id,
                library.as_deref(),
                *at,
                *angle,
                *mirror,
                *unit,
                *annotate,
                uuids,
            ),
            SchCommand::Duplicate { file, items, delta } => {
                self.plan_duplicate(file, items, *delta, uuids)
            }
            SchCommand::AddSheetPin {
                file,
                sheet,
                name,
                shape,
                at,
                label_at,
                label_angle,
            } => self.plan_sheet_pin(
                file,
                sheet,
                name,
                shape,
                *at,
                *label_at,
                *label_angle,
                uuids,
            ),
            SchCommand::RenameLabel {
                file,
                label,
                text: t,
            } => {
                let sheet = self.sheet(file)?;
                let i = match find(&sheet, label) {
                    Some(Found::Label(i)) => i,
                    _ => return Err(err(format!("{}: no label {label}", sheet.file))),
                };
                if t.is_empty() {
                    return Err(err("a label needs a text"));
                }
                let mut b = Builder::new(&sheet.file);
                b.atom(&sheet.file, sheet.sch.labels[i].node, 1, q(t));
                Ok(b.finish(self.docs, format!("Rename label to {t}")))
            }
        }
    }

    fn plan_move(
        &self,
        file: &str,
        items: &[String],
        delta: Pt,
        snap: Option<f64>,
        uuids: &mut dyn UuidSource,
    ) -> Result<Plan, SchError> {
        let sheet = self.sheet(file)?;
        let found = resolve(&sheet, items)?;
        let mut d = delta;
        if let Some(g) = snap.filter(|g| *g > 0.0) {
            let p = anchor_of(&sheet, found[0]);
            let t = p + d;
            d = Pt::new((t.x / g).round() * g - p.x, (t.y / g).round() * g - p.y);
        }
        let mut b = Builder::new(&sheet.file);
        for &f in &found {
            let node = match f {
                Found::SheetPin(i, _) => sheet.sch.sheets[i].node,
                _ => node_of(&sheet, f),
            };
            if !matches!(f, Found::SheetPin(..)) {
                b.moved.insert(node);
            }
        }
        for &f in &found {
            b.shift(&sheet, node_of(&sheet, f), d);
        }
        let pins = all_pins(&sheet);
        for &f in &found {
            match f {
                Found::Symbol(i) => {
                    for p in &pins[i] {
                        attach(&mut b, &sheet, &pins, p.end, p.end + d, 0.0, uuids);
                    }
                }
                Found::Sheet(i) => {
                    for p in &sheet.sch.sheets[i].pins {
                        attach(&mut b, &sheet, &pins, p.at, p.at + d, 0.0, uuids);
                    }
                }
                _ => {}
            }
        }
        let label = if found.len() == 1 {
            "Move item".to_string()
        } else {
            format!("Move {} items", found.len())
        };
        Ok(b.finish(self.docs, label))
    }

    fn plan_orient(
        &self,
        file: &str,
        symbol: &str,
        step: Transform,
        verb: &str,
        uuids: &mut dyn UuidSource,
    ) -> Result<Plan, SchError> {
        let sheet = self.sheet(file)?;
        let i = symbol_by_uuid(&sheet, symbol)?;
        let sym = &sheet.sch.symbols[i];
        let doc = sheet.doc;
        let t = sym.transform.then(&step);
        let (angle, mirror) = t
            .orientation()
            .ok_or_else(|| err("the new orientation is not one KiCad writes"))?;
        let at = doc
            .find_list(sym.node, "at")
            .ok_or_else(|| err("the symbol has no (at ..)"))?;
        let mut b = Builder::new(&sheet.file);
        b.moved.insert(sym.node);
        if doc.len(at) > 3 {
            if doc.child(at, 3).and_then(|c| doc.raw(c)) != Some(a(angle).as_str()) {
                b.atom(&sheet.file, at, 3, a(angle));
            }
        } else {
            b.insert(&sheet.file, at, Anchor::End, a(angle));
        }
        let word = |m: Mirror| match m {
            Mirror::X => "x",
            Mirror::Y => "y",
        };
        match (doc.find_list(sym.node, "mirror"), mirror) {
            (Some(m), None) => b.remove(&sheet.file, m),
            (Some(m), Some(x)) => {
                if doc.child(m, 1).and_then(|c| doc.raw(c)) != Some(word(x)) {
                    b.atom(&sheet.file, m, 1, word(x).to_string());
                }
            }
            (None, Some(x)) => b.insert(
                &sheet.file,
                sym.node,
                Anchor::After(at),
                format!("(mirror {})", word(x)),
            ),
            (None, None) => {}
        }
        if let Some(lib) = sheet.sch.lib_of(sym) {
            let mut turned: Symbol = sym.clone();
            turned.transform = t;
            turned.angle = angle;
            turned.mirror = mirror;
            let unit = sheet.units[i];
            let before = placed_pins(lib, sym, unit);
            let after = placed_pins(lib, &turned, unit);
            let pins = all_pins(&sheet);
            for (p, q2) in before.iter().zip(&after) {
                attach(
                    &mut b,
                    &sheet,
                    &pins,
                    p.end,
                    q2.end,
                    q2.angle - p.angle,
                    uuids,
                );
            }
        }
        let r = sym
            .reference_for(sheet.paths.first().map_or("", |p| p.as_str()))
            .0;
        Ok(b.finish(self.docs, format!("{verb} {r}")))
    }

    fn plan_reference(
        &self,
        file: &str,
        symbol: &str,
        path: Option<&str>,
        reference: &str,
    ) -> Result<Plan, SchError> {
        let sheet = self.sheet(file)?;
        let i = symbol_by_uuid(&sheet, symbol)?;
        let sym = &sheet.sch.symbols[i];
        if reference.is_empty() {
            return Err(err("a reference cannot be empty"));
        }
        let path = match path {
            Some(p) if sheet.paths.iter().any(|x| x == p) => p.to_string(),
            Some(p) => {
                return Err(err(format!(
                    "{p} is not an instance path of {} (it has {:?})",
                    sheet.file, sheet.paths
                )));
            }
            None if sheet.paths.len() == 1 => sheet.paths[0].clone(),
            None => {
                return Err(err(format!(
                    "{} is used {} times; name the instance path",
                    sheet.file,
                    sheet.paths.len()
                )));
            }
        };
        let doc = sheet.doc;
        let mut b = Builder::new(&sheet.file);
        let field = sym.field("Reference");
        match sym.instances.iter().find(|x| x.path == path) {
            Some(inst) => {
                let r = doc
                    .find_list(inst.node, "reference")
                    .ok_or_else(|| err("the instance entry has no (reference ..)"))?;
                b.atom(&sheet.file, r, 1, q(reference));
                if let Some(f) = field
                    && (f.value == inst.reference || sheet.paths.len() == 1)
                    && f.value != reference
                {
                    b.atom(&sheet.file, f.node, 2, q(reference));
                }
            }
            // Without an entry for the path KiCad shows the first entry of `instances` there (any
            // project's; tests/fixtures/probes/no_instance), so the path gets an entry of its own, beside
            // this project's entries or in a new list for this project.
            None if !sym.instances.is_empty() => {
                let unit = sym.reference_for(&path).1;
                let entry = format!(
                    "(path {} (reference {}) (unit {unit}))",
                    q(&path),
                    q(reference)
                );
                let own = sym
                    .instances
                    .iter()
                    .rev()
                    .find(|x| x.project == self.project_name)
                    .and_then(|x| doc.parent(x.node).map(|list| (list, x.node)));
                match own {
                    Some((list, last)) => b.insert(&sheet.file, list, Anchor::After(last), entry),
                    None => {
                        let all = doc
                            .find_list(sym.node, "instances")
                            .ok_or_else(|| err("the symbol has no (instances ..)"))?;
                        b.insert(
                            &sheet.file,
                            all,
                            Anchor::End,
                            format!("(project {} {entry})", q(self.project_name)),
                        );
                    }
                }
            }
            // Without any entry KiCad shows the Reference field.
            None => {
                let f = field.ok_or_else(|| {
                    err(format!(
                        "{} has neither an instance entry for {path} nor a Reference field",
                        sym.uuid
                    ))
                })?;
                b.atom(&sheet.file, f.node, 2, q(reference));
            }
        }
        Ok(b.finish(self.docs, format!("Set reference {reference}")))
    }

    fn plan_visible(
        &self,
        file: &str,
        symbol: &str,
        name: &str,
        visible: bool,
    ) -> Result<Plan, SchError> {
        let sheet = self.sheet(file)?;
        let i = symbol_by_uuid(&sheet, symbol)?;
        let sym = &sheet.sch.symbols[i];
        let f = sym
            .field(name)
            .ok_or_else(|| err(format!("{} has no field {name}", sym.uuid)))?;
        let doc = sheet.doc;
        let prop = f.node;
        let mut b = Builder::new(&sheet.file);
        let own = doc.find_list(prop, "hide");
        let effects = doc.find_list(prop, "effects");
        let in_effects_list = effects.and_then(|e| doc.find_list(e, "hide"));
        let in_effects_atom = effects.and_then(|e| {
            doc.iter_children(e)
                .skip(1)
                .find(|&c| doc.raw(c) == Some("hide"))
        });
        let is_yes =
            |l: NodeId| doc.len(l) < 2 || doc.child(l, 1).and_then(|c| doc.raw(c)) != Some("no");
        if visible {
            for l in [own, in_effects_list].into_iter().flatten() {
                if is_yes(l) {
                    b.remove(&sheet.file, l);
                }
            }
            if let Some(atom) = in_effects_atom {
                b.remove(&sheet.file, atom);
            }
        } else if !f.style.hidden {
            match own {
                Some(l) if doc.len(l) >= 2 => b.atom(&sheet.file, l, 1, "yes".into()),
                _ => {
                    let at = doc
                        .find_list(prop, "at")
                        .map(Anchor::After)
                        .or_else(|| effects.map(Anchor::Before))
                        .unwrap_or(Anchor::End);
                    b.insert(&sheet.file, prop, at, "(hide yes)".into());
                }
            }
        }
        let verb = if visible { "Show" } else { "Hide" };
        Ok(b.finish(self.docs, format!("{verb} {name}")))
    }

    fn plan_delete(&self, file: &str, items: &[String]) -> Result<Plan, SchError> {
        let sheet = self.sheet(file)?;
        let found = resolve(&sheet, items)?;
        let mut b = Builder::new(&sheet.file);
        let mut gone_symbols: HashSet<usize> = HashSet::new();
        let gone_sheets: HashSet<usize> = found
            .iter()
            .filter_map(|f| match f {
                Found::Sheet(i) => Some(*i),
                _ => None,
            })
            .collect();
        for &f in &found {
            if let Found::SheetPin(i, _) = f
                && gone_sheets.contains(&i)
            {
                continue;
            }
            if let Found::Symbol(i) = f {
                gone_symbols.insert(i);
            }
            b.remove(&sheet.file, node_of(&sheet, f));
        }
        // A library symbol no other symbol of the sheet uses leaves lib_symbols.
        let mut keys: Vec<&str> = gone_symbols
            .iter()
            .map(|&i| sheet.sch.symbols[i].lib_key.as_str())
            .collect();
        keys.sort();
        keys.dedup();
        for key in keys {
            let still = sheet
                .sch
                .symbols
                .iter()
                .enumerate()
                .any(|(i, s)| !gone_symbols.contains(&i) && s.lib_key == key);
            if !still && let Some(lib) = sheet.sch.lib_symbol(key) {
                b.remove(&sheet.file, lib.node);
            }
        }
        let label = if found.len() == 1 {
            "Delete item".to_string()
        } else {
            format!("Delete {} items", found.len())
        };
        Ok(b.finish(self.docs, label))
    }

    fn plan_wire(
        &self,
        file: &str,
        points: &[Pt],
        bus: bool,
        uuids: &mut dyn UuidSource,
    ) -> Result<Plan, SchError> {
        let sheet = self.sheet(file)?;
        let mut pts: Vec<Pt> = Vec::new();
        for p in points {
            if pts.last().is_none_or(|l| l.iu() != p.iu()) {
                pts.push(*p);
            }
        }
        if pts.len() < 2 {
            return Err(err("a wire needs two different points"));
        }
        let mut b = Builder::new(&sheet.file);
        let root = sheet.doc.root();
        for w in pts.windows(2) {
            let u = uuids.next_uuid();
            let head = if bus { "bus" } else { "wire" };
            let at = top_anchor(&sheet, head, &u);
            b.insert(&sheet.file, root, at, text::wire(w[0], w[1], bus, &u));
        }
        for end in [pts[0], *pts.last().unwrap_or(&pts[0])] {
            let e = end.iu();
            let s = sheet.sch;
            if s.junctions.iter().any(|j| j.at.iu() == e) {
                continue;
            }
            let same_kind = |l: &&crate::model::Line| l.bus == bus;
            let inside = s.lines.iter().filter(same_kind).any(|l| {
                l.points.windows(2).any(|w| {
                    let (p, q2) = (w[0].iu(), w[1].iu());
                    e != p && e != q2 && on_segment(e, p, q2)
                })
            });
            let ends = s
                .lines
                .iter()
                .filter(same_kind)
                .flat_map(|l| [l.points.first(), l.points.last()])
                .flatten()
                .filter(|p| p.iu() == e)
                .count();
            if inside || ends >= 2 {
                let u = uuids.next_uuid();
                let at = top_anchor(&sheet, "junction", &u);
                b.insert(&sheet.file, root, at, text::junction(end, &u));
            }
        }
        let label = if bus { "Add bus" } else { "Add wire" };
        Ok(b.finish(self.docs, label.into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_add_symbol(
        &self,
        file: &str,
        lib_id: &str,
        library: Option<&str>,
        at: Pt,
        angle: f64,
        mirror: Option<Mirror>,
        unit: u32,
        annotate: bool,
        uuids: &mut dyn UuidSource,
    ) -> Result<Plan, SchError> {
        let sheet = self.sheet(file)?;
        let mut b = Builder::new(&sheet.file);
        // The library symbol, the document and nodes its properties are read from.
        let temp;
        let (lib, prop_doc): (LibSymbol, &Document) = match sheet.sch.lib_symbol(lib_id) {
            Some(l) => (l.clone(), sheet.doc),
            None => {
                let nick = library.ok_or_else(|| {
                    err(format!(
                        "{lib_id} is not in the sheet's lib_symbols and no library was named"
                    ))
                })?;
                let lib_doc = self
                    .libraries
                    .get(nick)
                    .ok_or_else(|| err(format!("library {nick} is not open")))?;
                let name = lib_id.split_once(':').map_or(lib_id, |(_, n)| n);
                let node = lib_doc
                    .lists_with_head(lib_doc.root(), "symbol")
                    .find(|&s| lib_doc.str_at(s, 1).as_deref() == Some(name))
                    .ok_or_else(|| err(format!("library {nick} has no symbol {name}")))?;
                if lib_doc.find_list(node, "extends").is_some() {
                    return Err(err(format!(
                        "{nick}:{name} extends another symbol; derived symbols are not copied yet"
                    )));
                }
                let mut t = format!("(symbol {}", q(lib_id));
                for c in lib_doc.iter_children(node).skip(2) {
                    t.push(' ');
                    t.push_str(&lib_doc.print_bare(c));
                }
                t.push(')');
                temp = metaclaw_kicad::parse(format!(
                    "(kicad_sch (version {}) (lib_symbols {t}))",
                    sheet.sch.version
                ))
                .map_err(|e| err(format!("library symbol: {e}")))?;
                let tsch = Schematic::read(&temp)?;
                let l = tsch
                    .lib_symbols
                    .first()
                    .cloned()
                    .ok_or_else(|| err("the library symbol did not read"))?;
                let libs = sheet
                    .doc
                    .find_list(sheet.doc.root(), "lib_symbols")
                    .ok_or_else(|| err("the sheet has no (lib_symbols)"))?;
                let before = sheet
                    .sch
                    .lib_symbols
                    .iter()
                    .filter(|x| x.id.as_str() > lib_id)
                    .min_by_key(|x| sheet.doc.index_of(x.node))
                    .map(|x| x.node);
                b.insert(
                    &sheet.file,
                    libs,
                    before.map_or(Anchor::End, Anchor::Before),
                    t,
                );
                (l, &temp)
            }
        };
        if unit == 0 || unit > lib.unit_count {
            return Err(err(format!(
                "{lib_id} has {} unit(s); unit {unit} does not exist",
                lib.unit_count
            )));
        }
        let prefix = lib
            .property("Reference")
            .map(|r| split_reference(r).0)
            .unwrap_or_else(|| "U".into());
        let mut refs = Refs::new(self.project);
        let rows: Vec<(String, String, u32)> = sheet
            .paths
            .iter()
            .map(|p| {
                let r = if annotate {
                    refs.next(&prefix)
                } else {
                    format!("{prefix}?")
                };
                (p.clone(), r, unit)
            })
            .collect();
        let first_ref = rows
            .first()
            .map_or_else(|| format!("{prefix}?"), |r| r.1.clone());
        let u = uuids.next_uuid();
        let t = Transform::of(angle, mirror);
        let (angle, mirror) = t.orientation().unwrap_or((0.0, None));
        let flag = |v: bool| if v { "yes" } else { "no" };
        let mut s = format!("(symbol (lib_id {}) {}", q(lib_id), text::at3(at, angle));
        if let Some(m) = mirror {
            s.push_str(match m {
                Mirror::X => " (mirror x)",
                Mirror::Y => " (mirror y)",
            });
        }
        s.push_str(&format!(
            " (unit {unit}) (body_style 1) (exclude_from_sim {}) (in_bom {}) (on_board {}) (in_pos_files yes) \
             (dnp no) (uuid {})",
            flag(lib.exclude_from_sim),
            flag(lib.in_bom),
            flag(lib.on_board),
            q(&u)
        ));
        for f in &lib.properties {
            if f.name.starts_with("ki_") {
                continue;
            }
            let place = Pt::new(at.x + f.at.x, at.y - f.at.y);
            let value = (f.name == "Reference").then_some(first_ref.as_str());
            s.push(' ');
            s.push_str(&placed_property(prop_doc, f.node, place, value));
        }
        let mut seen: HashSet<&str> = HashSet::new();
        for p in &lib.pins {
            if seen.insert(p.number.as_str()) {
                s.push_str(&format!(
                    " (pin {} (uuid {}))",
                    q(&p.number),
                    q(&uuids.next_uuid())
                ));
            }
        }
        s.push(' ');
        s.push_str(&instances_text(self.project_name, &rows));
        s.push(')');
        let anchor = top_anchor(&sheet, "symbol", &u);
        b.insert(&sheet.file, sheet.doc.root(), anchor, s);
        Ok(b.finish(self.docs, format!("Add {first_ref}")))
    }

    fn plan_duplicate(
        &self,
        file: &str,
        items: &[String],
        delta: Pt,
        uuids: &mut dyn UuidSource,
    ) -> Result<Plan, SchError> {
        let sheet = self.sheet(file)?;
        let found = resolve(&sheet, items)?;
        let mut refs = Refs::new(self.project);
        let mut b = Builder::new(&sheet.file);
        let root = sheet.doc.root();
        for &f in &found {
            if matches!(f, Found::Sheet(_) | Found::SheetPin(..)) {
                return Err(err(
                    "sheets and sheet pins are not duplicated (a copy would be a new sheet instance)",
                ));
            }
            let node = node_of(&sheet, f);
            let u = uuids.next_uuid();
            let instances = match f {
                Found::Symbol(i) => {
                    let sym = &sheet.sch.symbols[i];
                    let rows: Vec<(String, String, u32)> = sheet
                        .paths
                        .iter()
                        .map(|p| {
                            let (r, unit) = sym.reference_for(p);
                            let (prefix, num) = split_reference(r);
                            let r = if num.is_some() {
                                refs.next(&prefix)
                            } else {
                                format!("{prefix}?")
                            };
                            (p.clone(), r, unit)
                        })
                        .collect();
                    let first = rows.first().map(|r| r.1.clone()).unwrap_or_default();
                    Some((instances_text(self.project_name, &rows), first))
                }
                _ => None,
            };
            let t = rewrite(sheet.doc, node, delta, &u, instances.as_ref(), uuids);
            let head = sheet.doc.head(node).unwrap_or("wire");
            let at = top_anchor(&sheet, head, &u);
            b.insert(&sheet.file, root, at, t);
        }
        let label = format!("Duplicate {} item(s)", found.len());
        Ok(b.finish(self.docs, label))
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_sheet_pin(
        &self,
        file: &str,
        sheet_uuid: &str,
        name: &str,
        shape: &str,
        at: Pt,
        label_at: Pt,
        label_angle: f64,
        uuids: &mut dyn UuidSource,
    ) -> Result<Plan, SchError> {
        let parent = self.sheet(file)?;
        let k = match find(&parent, sheet_uuid) {
            Some(Found::Sheet(k)) => k,
            _ => return Err(err(format!("{}: no sheet {sheet_uuid}", parent.file))),
        };
        let sh = &parent.sch.sheets[k];
        if name.is_empty() || sh.pins.iter().any(|p| p.name == name) {
            return Err(err(format!("sheet {} already has a pin {name:?}", sh.name)));
        }
        let child_file = resolve_sheet_file(&parent.file, &sh.file)
            .ok_or_else(|| err(format!("sheet file {:?} is not usable", sh.file)))?;
        let child = self.sheet(&child_file)?;
        // Onto the nearer vertical edge, inside the sheet's height.
        let left = (at.x - sh.at.x).abs() <= (at.x - (sh.at.x + sh.size.x)).abs();
        let x = if left { sh.at.x } else { sh.at.x + sh.size.x };
        // min/max rather than clamp: a sheet read from a file may have a negative size.
        let (y0, y1) = (
            sh.at.y.min(sh.at.y + sh.size.y),
            sh.at.y.max(sh.at.y + sh.size.y),
        );
        let y = at.y.max(y0).min(y1);
        let angle = if left { 180.0 } else { 0.0 };
        let mut b = Builder::new(&parent.file);
        let pin_uuid = uuids.next_uuid();
        let after = sh
            .pins
            .last()
            .map(|p| Anchor::After(p.node))
            .or_else(|| {
                parent
                    .doc
                    .find_list(sh.node, "instances")
                    .map(Anchor::Before)
            })
            .unwrap_or(Anchor::End);
        b.insert(
            &parent.file,
            sh.node,
            after,
            text::sheet_pin(name, shape, Pt::new(x, y), angle, &pin_uuid),
        );
        let u = uuids.next_uuid();
        let anchor = top_anchor(&child, "hierarchical_label", &u);
        b.insert(
            &child.file,
            child.doc.root(),
            anchor,
            text::label(
                NewLabelKind::Hierarchical,
                name,
                label_at,
                label_angle,
                shape,
                &u,
            ),
        );
        Ok(b.finish(self.docs, format!("Add sheet pin {name}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_split_and_number_like_kicad() {
        assert_eq!(split_reference("U101"), ("U".into(), Some(101)));
        assert_eq!(split_reference("#PWR0001"), ("#PWR".into(), Some(1)));
        assert_eq!(split_reference("R?"), ("R".into(), None));
        let mut r = Refs {
            used: HashMap::new(),
        };
        r.used.entry("R".into()).or_default().extend([1, 2, 4]);
        assert_eq!(r.next("R"), "R3");
        assert_eq!(r.next("R"), "R5");
        assert_eq!(r.next("#PWR"), "#PWR01");
    }
}
