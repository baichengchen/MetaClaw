//! Group 4 (feature `sch`): the schematic of an open project, read side (step W3). Pure Rust, tested natively;
//! `wasm_sch.rs` only converts. Shapes are the site's `lib/kicad-doc/types/sch.ts` and `types/common.ts`
//! (signed at gate 0), field for field.
//!
//! What this module adds on top of `metaclaw-kicad-sch`:
//! - **Addresses in the page's terms** (`SchItem`, WAVE2.md 2.4): the top-level item's `node`
//!   (`NodeId::as_u32`, stable while the document is open: ids are never reused, and an item removed and
//!   restored by undo is the same node) and `kind`, plus at most one part named by its text: a pin by its
//!   number, a field by its name, a sheet pin by its name. The crate's `Target` names parts by list index; this
//!   module turns one into the other. On RX32 no placed unit shows two pins with one number (tested), so a pin
//!   number names one pin; where a symbol has such a pair, the first in the library symbol's order is meant.
//! - **The sheet tree, drawings, hits, rectangles and attached items per sheet instance** (`SheetNode.path`),
//!   with that instance's references and units.
//! - **Property sheets** of one item ("This instance" and "All N instances" groups), **nets**, **where a net
//!   appears**, **find**, the placeable library symbols, and **cross-probe targets** in KiCad's footprint path
//!   form (`/<sheet uuid>/.../<symbol uuid>`, the root's uuid omitted), so a board footprint's `(path ..)` and
//!   a schematic symbol name each other exactly.
//! - **The KiCad netlist as text** (`kicadsexpr`, version "E"), written from the crate's `Netlist` (which is
//!   equal to KiCad's in components, partition, names and node attributes): what `kicad-cli sch export netlist`
//!   writes for components and nets, without `libparts` and `libraries` and without a net `class` (the crate
//!   reads no net classes).
//!
//! The model is rebuilt whole from the session's documents after a step that names a schematic file (hub:
//! models and hierarchy about 15 ms native); the crate's incremental `SchEditor` joins with the commands (W4).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use metaclaw_kicad::Document;
use metaclaw_kicad_sch::draw::{SheetDrawing, draw_instance};
use metaclaw_kicad_sch::model::{ItemKind, ItemRef, LabelKind, Schematic};
use metaclaw_kicad_sch::netlist::{Component, str_num_cmp};
use metaclaw_kicad_sch::query::Target;
use metaclaw_kicad_sch::{Conn, IPt, Netlist, Project, Pt, Rect, SheetQuery, build_netlist};
use serde::{Deserialize, Serialize};

use crate::error::{ApiError, ErrorKind};
use crate::wire::{CrossProbe, NetRow};

/// Rows of one `find` answer at most (the site's `FindRow` contract).
pub const FIND_LIMIT: usize = 200;
/// Largest hit tolerance accepted, millimetres (a sheet is at most about 1,200 mm wide).
pub const MAX_TOLERANCE_MM: f64 = 100.0;
/// Largest coordinate accepted in a query, millimetres (the crate's `MAX_COORDINATE_MM`).
pub const MAX_COORDINATE_MM: f64 = 100_000.0;

// ------------------------------------------------------------------------------------------- wire shapes

/// `SchItem`: how the page names a schematic item (the sheet instance path is passed beside it).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchItem {
    pub node: u32,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(rename = "sheetPin", default, skip_serializing_if = "Option::is_none")]
    pub sheet_pin: Option<String>,
}

impl SchItem {
    fn top(node: u32, kind: ItemKind) -> SchItem {
        SchItem {
            node,
            kind: kind_word(kind).to_string(),
            pin: None,
            field: None,
            sheet_pin: None,
        }
    }
}

/// `SheetNode`: one row per sheet instance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SheetNode {
    pub path: String,
    pub file: String,
    pub name: String,
    pub human_path: String,
    pub page: String,
    pub parent: Option<usize>,
    pub instances_of_file: usize,
}

/// `drawing(sheet)`: `SheetDrawing & { revision, file }`.
#[derive(Clone, Debug, Serialize)]
pub struct DrawingReply {
    #[serde(flatten)]
    pub drawing: SheetDrawing,
    pub revision: u32,
    pub file: String,
}

/// `SchHit`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SchHit {
    pub item: SchItem,
    pub distance: f64,
}

/// One wire end of `SchAttached.wires`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AttachedWire {
    pub item: SchItem,
    pub end: u8,
    pub fixed: [f64; 2],
}

/// `SchAttached`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SchAttached {
    pub follow: Vec<SchItem>,
    pub wires: Vec<AttachedWire>,
}

/// `{ sheet, item }`: where a net appears, a cross-probe target, a find target.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Place {
    pub sheet: String,
    pub item: SchItem,
}

/// `FindRow.target` of the schematic side.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum SchFindTarget {
    Item { sheet: String, item: SchItem },
    Net { net: String },
}

/// `FindRow` (schematic kinds: `symbol`, `label`, `sheet`, `net`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SchFindRow {
    pub kind: &'static str,
    pub label: String,
    pub detail: String,
    pub target: SchFindTarget,
}

/// `SchSymbolRow`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SchSymbolRow {
    pub lib_id: String,
    pub name: String,
    pub description: String,
    pub power: bool,
    pub units: u32,
}

/// `PropertyRow` of the schematic side (`key` is the field name `sch_set_field` takes, or a fact's word).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SchPropertyRow {
    pub key: String,
    pub label: String,
    pub value: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<&'static str>,
    pub editable: bool,
    pub kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probe: Option<CrossProbe>,
}

/// `PropertyGroup`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SchPropertyGroup {
    pub label: String,
    pub scope: &'static str,
    pub rows: Vec<SchPropertyRow>,
}

/// `PropertySheet` with `item: { sheet, item }`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SchPropertySheet {
    pub title: String,
    pub item: Place,
    pub groups: Vec<SchPropertyGroup>,
}

/// The snake_case word of an `ItemKind` (the crate's serde form, `SchItemKind` of the site).
pub fn kind_word(k: ItemKind) -> &'static str {
    match k {
        ItemKind::Symbol => "symbol",
        ItemKind::Wire => "wire",
        ItemKind::Bus => "bus",
        ItemKind::BusEntry => "bus_entry",
        ItemKind::Junction => "junction",
        ItemKind::NoConnect => "no_connect",
        ItemKind::Label => "label",
        ItemKind::Sheet => "sheet",
        ItemKind::Text => "text",
        ItemKind::TextBox => "text_box",
        ItemKind::Graphic => "graphic",
        ItemKind::Image => "image",
        ItemKind::BusAlias => "bus_alias",
        ItemKind::Other => "other",
    }
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorKind::BadCommand, message)
}

fn unknown(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorKind::UnknownItem, message)
}

fn finite(name: &str, v: f64, limit: f64) -> Result<f64, ApiError> {
    if v.is_finite() && v.abs() <= limit {
        Ok(v)
    } else {
        Err(bad(format!(
            "{name} must be a finite number within {limit} mm"
        )))
    }
}

fn point(x: f64, y: f64) -> Result<Pt, ApiError> {
    Ok(Pt::new(
        finite("x", x, MAX_COORDINATE_MM)?,
        finite("y", y, MAX_COORDINATE_MM)?,
    ))
}

/// `/<root>/<a>/<b>` -> `/<a>/<b>` (KiCad's footprint path prefix; `""` for the root).
fn without_root(path: &str) -> &str {
    match path[1.min(path.len())..].find('/') {
        Some(i) => &path[i + 1..],
        None => "",
    }
}

/// Natural order rank of a find candidate: 0 exact, 1 prefix, 2 contains (case-insensitive).
fn rank(text: &str, q: &str) -> Option<u8> {
    let t = text.to_lowercase();
    if t == q {
        Some(0)
    } else if t.starts_with(q) {
        Some(1)
    } else if t.contains(q) {
        Some(2)
    } else {
        None
    }
}

fn number_value(v: f64) -> serde_json::Value {
    let r = (v * 1e6).round() / 1e6;
    serde_json::Number::from_f64(if r == 0.0 { 0.0 } else { r })
        .map_or(serde_json::Value::Null, serde_json::Value::Number)
}

fn text_row(key: &str, label: &str, value: &str, editable: bool) -> SchPropertyRow {
    SchPropertyRow {
        key: key.to_string(),
        label: label.to_string(),
        value: serde_json::Value::String(value.to_string()),
        unit: None,
        editable,
        kind: "text",
        reason: None,
        probe: None,
    }
}

fn fact(key: &str, label: &str, value: &str) -> SchPropertyRow {
    text_row(key, label, value, false)
}

fn mm_row(key: &str, label: &str, v: f64) -> SchPropertyRow {
    SchPropertyRow {
        value: number_value(v),
        unit: Some("mm"),
        kind: "number",
        ..fact(key, label, "")
    }
}

fn deg_row(key: &str, label: &str, v: f64) -> SchPropertyRow {
    SchPropertyRow {
        unit: Some("deg"),
        ..mm_row(key, label, v)
    }
}

fn flag_row(key: &str, label: &str, v: bool) -> SchPropertyRow {
    SchPropertyRow {
        value: serde_json::Value::Bool(v),
        kind: "flag",
        ..fact(key, label, "")
    }
}

fn link_row(key: &str, label: &str, probe: CrossProbe) -> SchPropertyRow {
    SchPropertyRow {
        value: serde_json::Value::String(label.to_string()),
        kind: "link",
        probe: Some(probe),
        ..fact(key, label, "")
    }
}

// --------------------------------------------------------------------------------------------- the model

/// The schematic of a session: the crate's `Project` (every sheet file once, every instance), a node -> item
/// map per file, and the netlist (built on first use).
pub struct SchModel {
    pub project: Project,
    nodes: BTreeMap<String, HashMap<u32, ItemRef>>,
    netlist: Option<Netlist>,
    /// Journal position of each file when its model was last read (step W4: the model follows the session's
    /// documents through their change journals, as the crate's `SchEditor::refresh` does).
    positions: BTreeMap<String, u64>,
}

fn sch_error(e: &metaclaw_kicad_sch::SchError) -> ApiError {
    let mut err = ApiError::new(ErrorKind::Schematic, e.message.clone());
    if let Some(f) = &e.file {
        err = err.with_path(f);
    }
    err
}

impl SchModel {
    /// Build the model from the session's documents: `root` is the root schematic's workspace path, `docs`
    /// every schematic file of the project (workspace paths).
    pub fn open<'a>(
        root: &str,
        docs: impl IntoIterator<Item = (&'a str, &'a Document)>,
    ) -> Result<SchModel, ApiError> {
        let docs: Vec<(&'a str, &'a Document)> = docs.into_iter().collect();
        let positions = docs
            .iter()
            .map(|(p, d)| ((*p).to_string(), d.journal_end()))
            .collect();
        let project = Project::build(root, docs).map_err(|e| sch_error(&e))?;
        let nodes = project
            .files
            .iter()
            .map(|(f, s)| (f.clone(), s.items().map(|(n, r)| (n.as_u32(), r)).collect()))
            .collect();
        Ok(SchModel {
            project,
            nodes,
            netlist: None,
            positions,
        })
    }

    /// Bring the model up to date after steps on the session's documents: each file whose journal has entries
    /// since the last read re-reads only the top-level items they name (`Schematic::refresh`), a file whose
    /// journal was trimmed is read whole, then the hierarchy is rebuilt from the models. Answers the files that
    /// changed. An error leaves the model unusable (the caller rebuilds it whole).
    pub fn refresh<'a>(
        &mut self,
        docs: impl IntoIterator<Item = (&'a str, &'a Document)>,
    ) -> Result<Vec<String>, ApiError> {
        let mut changed = Vec::new();
        for (key, doc) in docs {
            let Some(sch) = self.project.files.get_mut(key) else {
                continue;
            };
            let pos = self.positions.get(key).copied().unwrap_or(0);
            match doc.journal_since(pos) {
                Ok([]) => continue,
                Ok(entries) => {
                    sch.refresh(doc, &metaclaw_kicad::NetChanges::of(entries));
                }
                Err(_) => {
                    *sch = Schematic::read(doc).map_err(|e| sch_error(&e))?;
                }
            }
            self.positions.insert(key.to_string(), doc.journal_end());
            self.nodes.insert(
                key.to_string(),
                sch.items().map(|(n, r)| (n.as_u32(), r)).collect(),
            );
            changed.push(key.to_string());
        }
        if !changed.is_empty() {
            self.project
                .rebuild_hierarchy()
                .map_err(|e| sch_error(&e))?;
            self.netlist = None;
        }
        Ok(changed)
    }

    /// The uuid by which the schematic crate's commands name an item of an instance (a symbol, line, label,
    /// junction, no-connect, bus entry, sheet, sheet pin, text, text box or image), and the item's file.
    pub fn uuid_of(&self, inst: usize, item: &SchItem) -> Result<String, ApiError> {
        let t = self.target_of(inst, item)?;
        let s = self.sch(inst);
        let uuid = match t {
            Target::Symbol { index } => s.symbols[index].uuid.clone(),
            Target::Line { index } => s.lines[index].uuid.clone(),
            Target::BusEntry { index } => s.bus_entries[index].uuid.clone(),
            Target::Junction { index } => s.junctions[index].uuid.clone(),
            Target::NoConnect { index } => s.no_connects[index].uuid.clone(),
            Target::Label { index } => s.labels[index].uuid.clone(),
            Target::Sheet { index } => s.sheets[index].uuid.clone(),
            Target::SheetPin { sheet, pin } => s.sheets[sheet].pins[pin].uuid.clone(),
            Target::Text { index } => s.texts[index].uuid.clone(),
            Target::TextBox { index } => s.text_boxes[index].uuid.clone(),
            Target::Image { index } => s.images[index].uuid.clone(),
            Target::Pin { .. } | Target::Field { .. } => {
                return Err(bad(
                    "a pin or a field is not an item of its own here: name its symbol",
                ));
            }
            Target::Graphic { .. } => {
                return Err(bad(
                    "a drawing of the sheet has no uuid of its own and cannot be edited here",
                ));
            }
        };
        if uuid.is_empty() {
            return Err(bad(
                "the item has no uuid in its file and cannot be edited here",
            ));
        }
        Ok(uuid)
    }

    /// The reference a symbol item shows in an instance.
    pub fn reference_of(&self, inst: usize, item: &SchItem) -> Option<String> {
        match self.target_of(inst, item) {
            Ok(Target::Symbol { index }) => {
                let s = self.sch(inst);
                Some(
                    self.project
                        .reference(inst, &s.symbols[index])
                        .0
                        .to_string(),
                )
            }
            _ => None,
        }
    }

    /// Whether a symbol item is a power symbol (its library symbol says so).
    pub fn is_power(&self, inst: usize, item: &SchItem) -> bool {
        match self.target_of(inst, item) {
            Ok(Target::Symbol { index }) => {
                let s = self.sch(inst);
                s.lib_of(&s.symbols[index])
                    .is_some_and(|l| l.power.is_some())
            }
            _ => false,
        }
    }

    /// The page's address of the top-level item `node` of `file`, if the model has it.
    pub fn item_at(&self, file: &str, node: u32) -> Option<SchItem> {
        let r = self.nodes.get(file)?.get(&node)?;
        Some(SchItem::top(node, r.kind))
    }

    pub fn netlist(&mut self) -> &Netlist {
        self.netlist
            .get_or_insert_with(|| build_netlist(&self.project))
    }

    /// The instance a `SheetNode.path` names.
    pub fn instance(&self, sheet: &str) -> Result<usize, ApiError> {
        self.project
            .instance_by_path(sheet)
            .ok_or_else(|| unknown(format!("no sheet instance has the path {sheet:?}")))
    }

    fn sch(&self, inst: usize) -> &Schematic {
        self.project.schematic(inst)
    }

    pub fn tree(&self) -> Vec<SheetNode> {
        let p = &self.project;
        p.instances
            .iter()
            .map(|s| SheetNode {
                path: s.path.clone(),
                file: s.file.clone(),
                name: s.name.clone(),
                human_path: s.human_path.clone(),
                page: s.page.clone(),
                parent: s.parent,
                instances_of_file: p.instances_of(&s.file).count(),
            })
            .collect()
    }

    pub fn drawing(&self, sheet: &str, revision: u32) -> Result<DrawingReply, ApiError> {
        let inst = self.instance(sheet)?;
        Ok(DrawingReply {
            drawing: draw_instance(&self.project, inst),
            revision,
            file: self.project.instances[inst].file.clone(),
        })
    }

    // ---- addresses

    /// The page's address of a crate target in one instance.
    fn item_of(&self, inst: usize, t: &Target) -> SchItem {
        let s = self.sch(inst);
        let node = |n: metaclaw_kicad::NodeId| n.as_u32();
        match *t {
            Target::Symbol { index } => SchItem::top(node(s.symbols[index].node), ItemKind::Symbol),
            Target::Pin { symbol, lib_pin } => {
                let sym = &s.symbols[symbol];
                let number = s
                    .lib_of(sym)
                    .and_then(|l| l.pins.get(lib_pin))
                    .map(|p| p.shown_number().to_string())
                    .unwrap_or_default();
                SchItem {
                    pin: Some(number),
                    ..SchItem::top(node(sym.node), ItemKind::Symbol)
                }
            }
            Target::Field { symbol, field } => {
                let sym = &s.symbols[symbol];
                SchItem {
                    field: sym.fields.get(field).map(|f| f.name.clone()),
                    ..SchItem::top(node(sym.node), ItemKind::Symbol)
                }
            }
            Target::Line { index } => {
                let l = &s.lines[index];
                SchItem::top(
                    node(l.node),
                    if l.bus { ItemKind::Bus } else { ItemKind::Wire },
                )
            }
            Target::BusEntry { index } => {
                SchItem::top(node(s.bus_entries[index].node), ItemKind::BusEntry)
            }
            Target::Junction { index } => {
                SchItem::top(node(s.junctions[index].node), ItemKind::Junction)
            }
            Target::NoConnect { index } => {
                SchItem::top(node(s.no_connects[index].node), ItemKind::NoConnect)
            }
            Target::Label { index } => SchItem::top(node(s.labels[index].node), ItemKind::Label),
            Target::Sheet { index } => SchItem::top(node(s.sheets[index].node), ItemKind::Sheet),
            Target::SheetPin { sheet, pin } => {
                let sh = &s.sheets[sheet];
                SchItem {
                    sheet_pin: sh.pins.get(pin).map(|p| p.name.clone()),
                    ..SchItem::top(node(sh.node), ItemKind::Sheet)
                }
            }
            Target::Text { index } => SchItem::top(node(s.texts[index].node), ItemKind::Text),
            Target::TextBox { index } => {
                SchItem::top(node(s.text_boxes[index].node), ItemKind::TextBox)
            }
            Target::Graphic { index } => {
                SchItem::top(node(s.graphics[index].node), ItemKind::Graphic)
            }
            Target::Image { index } => SchItem::top(node(s.images[index].node), ItemKind::Image),
        }
    }

    /// The crate target a page address names in one instance (`unknown_item` when it names nothing).
    pub fn target_of(&self, inst: usize, item: &SchItem) -> Result<Target, ApiError> {
        let file = &self.project.instances[inst].file;
        let s = self.sch(inst);
        let Some(r) = self
            .nodes
            .get(file)
            .and_then(|m| m.get(&item.node))
            .copied()
        else {
            return Err(unknown(format!(
                "no item of {file} has the node {}",
                item.node
            )));
        };
        let word = kind_word(r.kind);
        let same = word == item.kind
            || matches!(
                (word, item.kind.as_str()),
                ("wire", "bus") | ("bus", "wire")
            );
        if !same {
            return Err(unknown(format!(
                "the node {} is a {word}, not a {}",
                item.node, item.kind
            )));
        }
        let parts = usize::from(item.pin.is_some())
            + usize::from(item.field.is_some())
            + usize::from(item.sheet_pin.is_some());
        if parts > 1 {
            return Err(bad(
                "a schematic item names at most one part (pin, field or sheetPin)",
            ));
        }
        let i = r.index;
        let t = match r.kind {
            ItemKind::Symbol => {
                let sym = &s.symbols[i];
                if item.sheet_pin.is_some() {
                    return Err(bad("a symbol has no sheet pins"));
                }
                if let Some(number) = &item.pin {
                    let unit = self.project.reference(inst, sym).1;
                    let lib = s
                        .lib_of(sym)
                        .ok_or_else(|| unknown("the symbol's library symbol is missing"))?;
                    let found = lib
                        .pins_of(unit, sym.body_style)
                        .find(|(_, p)| p.shown_number() == number)
                        .map(|(k, _)| k);
                    match found {
                        Some(lib_pin) => Target::Pin { symbol: i, lib_pin },
                        None => {
                            return Err(unknown(format!(
                                "the symbol shows no pin {number:?} in this instance"
                            )));
                        }
                    }
                } else if let Some(name) = &item.field {
                    match sym.fields.iter().position(|f| f.name == *name) {
                        Some(field) => Target::Field { symbol: i, field },
                        None => return Err(unknown(format!("the symbol has no field {name:?}"))),
                    }
                } else {
                    Target::Symbol { index: i }
                }
            }
            ItemKind::Sheet => match &item.sheet_pin {
                Some(name) => match s.sheets[i].pins.iter().position(|p| p.name == *name) {
                    Some(pin) => Target::SheetPin { sheet: i, pin },
                    None => return Err(unknown(format!("the sheet has no pin {name:?}"))),
                },
                None if item.pin.is_some() || item.field.is_some() => {
                    return Err(bad("a sheet names its pins with sheetPin"));
                }
                None => Target::Sheet { index: i },
            },
            _ if parts > 0 => {
                return Err(bad(format!("a {word} has no pins, fields or sheet pins")));
            }
            ItemKind::Wire | ItemKind::Bus => Target::Line { index: i },
            ItemKind::BusEntry => Target::BusEntry { index: i },
            ItemKind::Junction => Target::Junction { index: i },
            ItemKind::NoConnect => Target::NoConnect { index: i },
            ItemKind::Label => Target::Label { index: i },
            ItemKind::Text => Target::Text { index: i },
            ItemKind::TextBox => Target::TextBox { index: i },
            ItemKind::Graphic => Target::Graphic { index: i },
            ItemKind::Image => Target::Image { index: i },
            ItemKind::BusAlias | ItemKind::Other => {
                return Err(unknown(format!("a {word} is not an item of the drawing")));
            }
        };
        Ok(t)
    }

    // ---- geometry queries

    fn query(&self, inst: usize) -> SheetQuery<'_> {
        SheetQuery::for_instance(&self.project, inst)
    }

    /// Items within `tol` of (x, y), nearest first (the crate's order).
    pub fn hit(&self, sheet: &str, x: f64, y: f64, tol: f64) -> Result<Vec<SchHit>, ApiError> {
        let inst = self.instance(sheet)?;
        let p = point(x, y)?;
        let tol = finite("tol", tol, MAX_TOLERANCE_MM)?.max(0.0);
        let q = self.query(inst);
        Ok(q.hit_test(p, tol)
            .iter()
            .map(|h| SchHit {
                item: self.item_of(inst, &h.target),
                distance: h.distance,
            })
            .collect())
    }

    /// Top-level items inside (or touching) a rectangle.
    pub fn rect(
        &self,
        sheet: &str,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        touching: bool,
    ) -> Result<Vec<SchItem>, ApiError> {
        let inst = self.instance(sheet)?;
        let r = Rect::from_points(point(x0, y0)?, point(x1, y1)?);
        let q = self.query(inst);
        Ok(q.items_in_rect(r, touching)
            .iter()
            .map(|t| self.item_of(inst, t))
            .collect())
    }

    /// What moves with `items` (labels, no-connect flags, junctions and power symbols on their pins) and, with
    /// `stretch`, the wire ends there that follow while their other end stays.
    pub fn attached(
        &self,
        sheet: &str,
        items: &[SchItem],
        stretch: bool,
    ) -> Result<SchAttached, ApiError> {
        let inst = self.instance(sheet)?;
        let s = self.sch(inst);
        let q = self.query(inst);
        let mut moving: BTreeSet<SchItem> = BTreeSet::new();
        let mut points: Vec<Pt> = Vec::new();
        for it in items {
            let t = self.target_of(inst, it)?;
            moving.insert(SchItem {
                pin: None,
                field: None,
                sheet_pin: None,
                ..it.clone()
            });
            match t {
                Target::Symbol { index }
                | Target::Pin { symbol: index, .. }
                | Target::Field { symbol: index, .. } => {
                    points.extend(q.pins(index).iter().map(|p| p.end));
                }
                Target::Sheet { index } | Target::SheetPin { sheet: index, .. } => {
                    points.extend(s.sheets[index].pins.iter().map(|p| p.at));
                }
                _ => {}
            }
        }
        let mut out = SchAttached::default();
        let mut seen: BTreeSet<SchItem> = BTreeSet::new();
        let mut seen_ends: BTreeSet<(u32, u8)> = BTreeSet::new();
        for p in points {
            let ip: IPt = p.iu();
            for c in q.attached_at(p).items {
                let item = match c {
                    Conn::Label { index } => {
                        Some(SchItem::top(s.labels[index].node.as_u32(), ItemKind::Label))
                    }
                    Conn::NoConnect { index } => Some(SchItem::top(
                        s.no_connects[index].node.as_u32(),
                        ItemKind::NoConnect,
                    )),
                    Conn::Junction { index } => Some(SchItem::top(
                        s.junctions[index].node.as_u32(),
                        ItemKind::Junction,
                    )),
                    Conn::Pin { symbol, .. } => {
                        let sym = &s.symbols[symbol];
                        s.lib_of(sym)
                            .is_some_and(|l| l.power.is_some())
                            .then(|| SchItem::top(sym.node.as_u32(), ItemKind::Symbol))
                    }
                    Conn::Wire { line, .. } | Conn::Bus { line, .. } if stretch => {
                        let l = &s.lines[line];
                        let n = l.points.len();
                        if n >= 2 {
                            let item = SchItem::top(
                                l.node.as_u32(),
                                if l.bus { ItemKind::Bus } else { ItemKind::Wire },
                            );
                            let ends = [
                                (0u8, l.points[0], l.points[1]),
                                (1u8, l.points[n - 1], l.points[n - 2]),
                            ];
                            for (end, at, other) in ends {
                                if at.iu() == ip
                                    && !moving.contains(&item)
                                    && seen_ends.insert((item.node, end))
                                {
                                    out.wires.push(AttachedWire {
                                        item: item.clone(),
                                        end,
                                        fixed: [other.x, other.y],
                                    });
                                }
                            }
                        }
                        None
                    }
                    _ => None,
                };
                if let Some(item) = item
                    && !moving.contains(&item)
                    && seen.insert(item.clone())
                {
                    out.follow.push(item);
                }
            }
        }
        Ok(out)
    }

    // ---- nets

    /// The nets in KiCad's netlist order, with KiCad's codes (`kicad_net_order`).
    pub fn nets(&mut self) -> Vec<NetRow> {
        let nl = self.netlist();
        let codes = kicad_net_codes(nl);
        kicad_net_order(nl)
            .iter()
            .map(|&i| NetRow {
                code: codes[i],
                name: nl.nets[i].name.clone(),
                net_class: None,
                nodes: nl.nets[i].nodes.len() as u32,
            })
            .collect()
    }

    /// The net name of a connectable item of an instance (nets and buses), if any; the netlist must be built
    /// (`netlist()`) first.
    fn net_name(&self, inst: usize, c: &Conn) -> Option<String> {
        self.netlist
            .as_ref()
            .and_then(|n| n.net_name_of(inst, c))
            .map(str::to_string)
    }

    /// Where a net (or bus) appears: one entry per (instance, item), instances in hierarchy order, items in the
    /// sheet's connectivity order (pins with their numbers, sheet pins with their names).
    pub fn net(&mut self, name: &str) -> Result<Vec<Place>, ApiError> {
        self.netlist();
        let Some(nl) = self.netlist.as_ref() else {
            return Ok(Vec::new());
        };
        let Some(index) = nl.all_net_names.iter().position(|n| n == name) else {
            let bus = nl.buses.iter().any(|b| b.name == name);
            if !bus {
                return Err(unknown(format!("no net is named {name:?}")));
            }
            return Ok(self.places_of(nl, |inst, g| {
                inst.group_bus[g].is_some_and(|b| nl.buses[b].name == name)
            }));
        };
        Ok(self.places_of(nl, |inst, g| inst.group_net[g] == Some(index)))
    }

    fn places_of(
        &self,
        nl: &Netlist,
        on: impl Fn(&metaclaw_kicad_sch::netlist::InstanceNets, usize) -> bool,
    ) -> Vec<Place> {
        let mut out = Vec::new();
        for (i, inst) in nl.instances.iter().enumerate() {
            let conn = &nl.connectivity[inst.connectivity];
            let path = &self.project.instances[i].path;
            let mut seen: BTreeSet<SchItem> = BTreeSet::new();
            for (k, c) in conn.items.iter().enumerate() {
                if !on(inst, conn.group_of[k]) {
                    continue;
                }
                let item = self.conn_item(i, c);
                if seen.insert(item.clone()) {
                    out.push(Place {
                        sheet: path.clone(),
                        item,
                    });
                }
            }
        }
        out
    }

    fn conn_item(&self, inst: usize, c: &Conn) -> SchItem {
        let t = match *c {
            Conn::Wire { line, .. } | Conn::Bus { line, .. } => Target::Line { index: line },
            Conn::BusEntry { index } => Target::BusEntry { index },
            Conn::Junction { index } => Target::Junction { index },
            Conn::NoConnect { index } => Target::NoConnect { index },
            Conn::Label { index } => Target::Label { index },
            Conn::Pin { symbol, lib_pin } => Target::Pin { symbol, lib_pin },
            Conn::SheetPin { sheet, pin } => Target::SheetPin { sheet, pin },
        };
        self.item_of(inst, &t)
    }

    // ---- find

    /// Symbols (reference and value, per instance), labels, sheets and nets matching `query` (exact, prefix,
    /// contains; case-insensitive), at most `FIND_LIMIT` rows.
    pub fn find(&mut self, query: &str) -> Vec<SchFindRow> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        let mut rows: Vec<(u8, u8, SchFindRow)> = Vec::new();
        let p = &self.project;
        for (i, inst) in p.instances.iter().enumerate() {
            let s = p.schematic(i);
            for sym in &s.symbols {
                let (reference, _) = sym.reference_for(&inst.path);
                if reference.starts_with('#') {
                    continue;
                }
                let value = sym.field_value("Value");
                let best = match (rank(reference, &q), rank(value, &q)) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                if let Some(k) = best {
                    rows.push((
                        k,
                        0,
                        SchFindRow {
                            kind: "symbol",
                            label: reference.to_string(),
                            detail: format!("{value} · {}", inst.name),
                            target: SchFindTarget::Item {
                                sheet: inst.path.clone(),
                                item: SchItem::top(sym.node.as_u32(), ItemKind::Symbol),
                            },
                        },
                    ));
                }
            }
            for l in &s.labels {
                if l.kind == LabelKind::Directive {
                    continue;
                }
                if let Some(k) = rank(&l.text, &q) {
                    rows.push((
                        k,
                        2,
                        SchFindRow {
                            kind: "label",
                            label: l.text.clone(),
                            detail: inst.name.clone(),
                            target: SchFindTarget::Item {
                                sheet: inst.path.clone(),
                                item: SchItem::top(l.node.as_u32(), ItemKind::Label),
                            },
                        },
                    ));
                }
            }
            if let (Some(parent), Some(sheet_symbol)) = (inst.parent, inst.sheet_symbol)
                && let Some(k) = rank(&inst.name, &q)
            {
                let ps = p.schematic(parent);
                if let Some(sh) = ps.sheets.get(sheet_symbol) {
                    rows.push((
                        k,
                        3,
                        SchFindRow {
                            kind: "sheet",
                            label: inst.name.clone(),
                            detail: inst.human_path.clone(),
                            target: SchFindTarget::Item {
                                sheet: p.instances[parent].path.clone(),
                                item: SchItem::top(sh.node.as_u32(), ItemKind::Sheet),
                            },
                        },
                    ));
                }
            }
        }
        for n in &self.netlist().nets {
            if let Some(k) = rank(&n.name, &q) {
                rows.push((
                    k,
                    1,
                    SchFindRow {
                        kind: "net",
                        label: n.name.clone(),
                        detail: format!("{} pins", n.nodes.len()),
                        target: SchFindTarget::Net {
                            net: n.name.clone(),
                        },
                    },
                ));
            }
        }
        rows.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.cmp(&b.1))
                .then_with(|| str_num_cmp(&a.2.label, &b.2.label))
        });
        rows.into_iter().take(FIND_LIMIT).map(|r| r.2).collect()
    }

    /// Placeable library symbols: every `lib_symbols` entry of the project's files, once per id.
    pub fn symbols(&self) -> Vec<SchSymbolRow> {
        let mut by_id: BTreeMap<String, SchSymbolRow> = BTreeMap::new();
        for s in self.project.files.values() {
            for l in &s.lib_symbols {
                by_id.entry(l.id.clone()).or_insert_with(|| SchSymbolRow {
                    lib_id: l.id.clone(),
                    name: l.id.rsplit(':').next().unwrap_or(&l.id).to_string(),
                    description: l.property("Description").unwrap_or("").to_string(),
                    power: l.power.is_some(),
                    units: l.unit_count,
                });
            }
        }
        by_id.into_values().collect()
    }

    // ---- cross-probe

    /// KiCad's footprint path of a symbol placed in an instance: `/<sheet uuids>/<symbol uuid>`.
    fn symbol_path(&self, inst: usize, symbol: usize) -> String {
        let sym = &self.sch(inst).symbols[symbol];
        format!(
            "{}/{}",
            without_root(&self.project.instances[inst].path),
            sym.uuid
        )
    }

    /// The cross-probe target of an item: a symbol or one of its fields is its component, a pin is that pin;
    /// a power symbol, wire, bus, label, junction, no-connect, bus entry or sheet pin is its net; anything else
    /// (text, graphics, a sheet) is none.
    pub fn probe_of(
        &mut self,
        sheet: &str,
        item: &SchItem,
    ) -> Result<Option<CrossProbe>, ApiError> {
        self.netlist();
        let inst = self.instance(sheet)?;
        let t = self.target_of(inst, item)?;
        let s = self.sch(inst);
        let conn = match t {
            Target::Symbol { index } | Target::Field { symbol: index, .. } => {
                let sym = &s.symbols[index];
                let power = s.lib_of(sym).is_some_and(|l| l.power.is_some());
                if !power {
                    let reference = self.project.reference(inst, sym).0.to_string();
                    return Ok(Some(CrossProbe::Component {
                        path: self.symbol_path(inst, index),
                        reference,
                    }));
                }
                // A power symbol names its net: the net of its (first) pin.
                let q = self.query(inst);
                match q.pins(index).first() {
                    Some(p) => Conn::Pin {
                        symbol: index,
                        lib_pin: p.lib_pin,
                    },
                    None => return Ok(None),
                }
            }
            Target::Pin { symbol, lib_pin } => {
                let sym = &s.symbols[symbol];
                let power = s.lib_of(sym).is_some_and(|l| l.power.is_some());
                if power {
                    Conn::Pin { symbol, lib_pin }
                } else {
                    let reference = self.project.reference(inst, sym).0.to_string();
                    return Ok(Some(CrossProbe::Pin {
                        path: self.symbol_path(inst, symbol),
                        reference,
                        pin: item.pin.clone().unwrap_or_default(),
                    }));
                }
            }
            Target::Line { index } => {
                let bus = s.lines[index].bus;
                if bus {
                    Conn::Bus {
                        line: index,
                        segment: 0,
                    }
                } else {
                    Conn::Wire {
                        line: index,
                        segment: 0,
                    }
                }
            }
            Target::BusEntry { index } => Conn::BusEntry { index },
            Target::Junction { index } => Conn::Junction { index },
            Target::NoConnect { index } => Conn::NoConnect { index },
            Target::Label { index } => Conn::Label { index },
            Target::SheetPin { sheet, pin } => Conn::SheetPin { sheet, pin },
            _ => return Ok(None),
        };
        Ok(self
            .net_name(inst, &conn)
            .map(|name| CrossProbe::Net { name }))
    }

    /// Where a cross-probe target is in the schematic: a component by its footprint path, else by its
    /// reference (the first unit in hierarchy order); a pin is that pin of whichever unit shows it; a net its
    /// first place. `None` when the schematic lacks it.
    pub fn locate(&mut self, probe: &CrossProbe) -> Option<Place> {
        match probe {
            CrossProbe::Component { path, reference } => {
                let (inst, symbol) = self.symbol_of_probe(path, reference, None)?;
                Some(Place {
                    sheet: self.project.instances[inst].path.clone(),
                    item: SchItem::top(
                        self.sch(inst).symbols[symbol].node.as_u32(),
                        ItemKind::Symbol,
                    ),
                })
            }
            CrossProbe::Pin {
                path,
                reference,
                pin,
            } => {
                let (inst, symbol) = self.symbol_of_probe(path, reference, Some(pin))?;
                let item = SchItem {
                    pin: Some(pin.clone()),
                    ..SchItem::top(
                        self.sch(inst).symbols[symbol].node.as_u32(),
                        ItemKind::Symbol,
                    )
                };
                let shows = self.target_of(inst, &item).is_ok();
                Some(Place {
                    sheet: self.project.instances[inst].path.clone(),
                    item: if shows {
                        item
                    } else {
                        SchItem { pin: None, ..item }
                    },
                })
            }
            CrossProbe::Net { name } => self.net(name).ok()?.into_iter().next(),
        }
    }

    /// (instance, symbol) of a component probe. With `pin`, a unit that shows that pin is preferred (a
    /// multi-unit part's pins are spread over its units; the footprint path names one of them).
    fn symbol_of_probe(
        &self,
        path: &str,
        reference: &str,
        pin: Option<&str>,
    ) -> Option<(usize, usize)> {
        let p = &self.project;
        let mut by_path = None;
        let mut by_ref: Vec<(usize, usize)> = Vec::new();
        for (i, inst) in p.instances.iter().enumerate() {
            let prefix = without_root(&inst.path);
            for (k, sym) in p.schematic(i).symbols.iter().enumerate() {
                if by_path.is_none()
                    && !path.is_empty()
                    && path.len() == prefix.len() + 1 + sym.uuid.len()
                    && path.starts_with(prefix)
                    && path[prefix.len()..].starts_with('/')
                    && path.ends_with(sym.uuid.as_str())
                {
                    by_path = Some((i, k));
                }
                if sym.reference_for(&inst.path).0 == reference {
                    by_ref.push((i, k));
                }
            }
        }
        let shows = |(i, k): (usize, usize), pin: &str| {
            let s = p.schematic(i);
            let sym = &s.symbols[k];
            let unit = p.reference(i, sym).1;
            s.lib_of(sym).is_some_and(|l| {
                l.pins_of(unit, sym.body_style)
                    .any(|(_, lp)| lp.shown_number() == pin)
            })
        };
        // A path names one symbol exactly; with a pin it stands only when that unit shows the pin, else the
        // unit of the same reference that does.
        let reference = by_path
            .map(|(i, k)| p.reference(i, &p.schematic(i).symbols[k]).0.to_string())
            .unwrap_or_else(|| reference.to_string());
        if let Some(pin) = pin {
            if let Some(hit) = by_path.filter(|&h| shows(h, pin)) {
                return Some(hit);
            }
            let same: Vec<(usize, usize)> = if by_path.is_some() {
                p.instances
                    .iter()
                    .enumerate()
                    .flat_map(|(i, inst)| {
                        p.schematic(i)
                            .symbols
                            .iter()
                            .enumerate()
                            .filter(|(_, s)| s.reference_for(&inst.path).0 == reference)
                            .map(move |(k, _)| (i, k))
                    })
                    .collect()
            } else {
                by_ref.clone()
            };
            if let Some(hit) = same.into_iter().find(|&h| shows(h, pin)) {
                return Some(hit);
            }
        }
        by_path.or_else(|| by_ref.first().copied())
    }

    // ---- properties

    /// The property sheet of one item of one instance.
    pub fn properties(
        &mut self,
        sheet: &str,
        item: &SchItem,
    ) -> Result<SchPropertySheet, ApiError> {
        self.netlist();
        let inst = self.instance(sheet)?;
        let t = self.target_of(inst, item)?;
        let n_inst = self
            .project
            .instances_of(&self.project.instances[inst].file)
            .count();
        let place = Place {
            sheet: sheet.to_string(),
            item: item.clone(),
        };
        let file_group_label = if n_inst > 1 {
            format!("All {n_inst} instances")
        } else {
            "Sheet".to_string()
        };
        let mut groups = Vec::new();
        let title;
        let s = self.sch(inst);
        match t {
            Target::Symbol { index }
            | Target::Field { symbol: index, .. }
            | Target::Pin { symbol: index, .. } => {
                let sym = &s.symbols[index];
                let lib = s.lib_of(sym);
                let power = lib.is_some_and(|l| l.power.is_some());
                let (reference, unit) = self.project.reference(inst, sym);
                let units = s.unit_count(sym);
                let value = sym.shown_field("Value", &self.project.instances[inst].path);
                title = if power {
                    format!("{value} · power")
                } else if value.is_empty() {
                    reference.to_string()
                } else {
                    format!("{reference} · {value}")
                };
                if let Target::Pin { lib_pin, .. } = t
                    && let Some(lp) = lib.and_then(|l| l.pins.get(lib_pin))
                {
                    let conn = Conn::Pin {
                        symbol: index,
                        lib_pin,
                    };
                    let mut rows = vec![
                        fact("pin", "Pin", lp.shown_number()),
                        fact("pin_name", "Name", lp.shown_name()),
                        fact("pin_type", "Electrical type", &lp.electrical_type),
                    ];
                    let reference = reference.to_string();
                    let probe_pin = (!power).then(|| CrossProbe::Pin {
                        path: self.symbol_path(inst, index),
                        reference,
                        pin: lp.shown_number().to_string(),
                    });
                    let net = self.net_name(inst, &conn);
                    rows.push(fact("net", "Net", net.as_deref().unwrap_or("")));
                    if let Some(p) = probe_pin {
                        rows.push(link_row("show_in_pcb", "Show in PCB layout", p));
                    }
                    groups.push(SchPropertyGroup {
                        label: "Pin".into(),
                        scope: "item",
                        rows,
                    });
                    return Ok(SchPropertySheet {
                        title,
                        item: place,
                        groups,
                    });
                }
                let mut this = vec![text_row("Reference", "Reference", reference, true)];
                if units > 1 {
                    this.push(SchPropertyRow {
                        value: serde_json::Value::from(unit),
                        kind: "number",
                        ..fact("unit", "Unit", "")
                    });
                }
                groups.push(SchPropertyGroup {
                    label: "This instance".into(),
                    scope: "instance",
                    rows: this,
                });
                let mut rows = Vec::new();
                for f in &sym.fields {
                    if f.name == "Reference" {
                        continue;
                    }
                    rows.push(text_row(&f.name, &f.name, &f.value, true));
                }
                rows.push(fact("lib_id", "Library symbol", &sym.lib_id));
                rows.push(mm_row("x", "X", sym.at.x));
                rows.push(mm_row("y", "Y", sym.at.y));
                rows.push(deg_row("angle", "Rotation", sym.angle));
                rows.push(fact(
                    "mirror",
                    "Mirror",
                    match sym.mirror {
                        Some(metaclaw_kicad_sch::Mirror::X) => "x",
                        Some(metaclaw_kicad_sch::Mirror::Y) => "y",
                        None => "",
                    },
                ));
                rows.push(flag_row("dnp", "Do not populate", sym.dnp));
                rows.push(flag_row("in_bom", "In BOM", sym.in_bom));
                rows.push(flag_row("on_board", "On board", sym.on_board));
                groups.push(SchPropertyGroup {
                    label: file_group_label,
                    scope: "file",
                    rows,
                });
                if !power {
                    let probe = CrossProbe::Component {
                        path: self.symbol_path(inst, index),
                        reference: reference.to_string(),
                    };
                    groups.push(SchPropertyGroup {
                        label: "Board".into(),
                        scope: "item",
                        rows: vec![link_row("show_in_pcb", "Show in PCB layout", probe)],
                    });
                    // The pin-to-net table of the drawn unit (lane C's request W-C-2), in the library
                    // symbol's pin order: key `pin:<number>` (a second pin with the same number gets `#2`,
                    // so keys stay distinct), label "<number> <name>", value the net of this instance: the
                    // same net as the "net" row of that pin's own sheet.
                    if let Some(l) = lib {
                        let mut rows = Vec::new();
                        let mut seen: std::collections::HashMap<&str, u32> =
                            std::collections::HashMap::new();
                        for (lib_pin, lp) in l.pins_of(unit, sym.body_style) {
                            let number = lp.shown_number();
                            let n = seen.entry(number).or_insert(0);
                            *n += 1;
                            let key = if *n == 1 {
                                format!("pin:{number}")
                            } else {
                                format!("pin:{number}#{n}")
                            };
                            let name = lp.shown_name();
                            let label = if name.is_empty() || name == "~" {
                                number.to_string()
                            } else {
                                format!("{number} {name}")
                            };
                            let net = self.net_name(
                                inst,
                                &Conn::Pin {
                                    symbol: index,
                                    lib_pin,
                                },
                            );
                            rows.push(fact(&key, &label, net.as_deref().unwrap_or("")));
                        }
                        if !rows.is_empty() {
                            groups.push(SchPropertyGroup {
                                label: "Pins".into(),
                                scope: "item",
                                rows,
                            });
                        }
                    }
                }
            }
            Target::Label { index } => {
                let l = &s.labels[index];
                title = l.text.clone();
                let kind = match l.kind {
                    LabelKind::Local => "local",
                    LabelKind::Global => "global",
                    LabelKind::Hierarchical => "hierarchical",
                    LabelKind::Directive => "directive",
                };
                let mut rows = vec![
                    fact("text", "Text", &l.text),
                    fact("label_kind", "Kind", kind),
                    fact("shape", "Shape", l.shape.as_deref().unwrap_or("")),
                    mm_row("x", "X", l.at.x),
                    mm_row("y", "Y", l.at.y),
                    deg_row("angle", "Rotation", l.angle),
                ];
                let net = self.net_name(inst, &Conn::Label { index });
                rows.push(fact("net", "Net", net.as_deref().unwrap_or("")));
                groups.push(SchPropertyGroup {
                    label: file_group_label,
                    scope: "file",
                    rows,
                });
            }
            Target::Sheet { index } | Target::SheetPin { sheet: index, .. } => {
                let sh = &s.sheets[index];
                title = sh.name.clone();
                if let Target::SheetPin { pin, .. } = t
                    && let Some(sp) = sh.pins.get(pin)
                {
                    let net = self.net_name(inst, &Conn::SheetPin { sheet: index, pin });
                    groups.push(SchPropertyGroup {
                        label: "Sheet pin".into(),
                        scope: "file",
                        rows: vec![
                            fact("name", "Name", &sp.name),
                            fact("shape", "Shape", &sp.shape),
                            fact("net", "Net", net.as_deref().unwrap_or("")),
                        ],
                    });
                } else {
                    let child = self
                        .project
                        .instances
                        .iter()
                        .find(|c| c.parent == Some(inst) && c.sheet_symbol == Some(index));
                    groups.push(SchPropertyGroup {
                        label: file_group_label,
                        scope: "file",
                        rows: vec![
                            fact("Sheetname", "Sheet name", &sh.name),
                            fact("Sheetfile", "Sheet file", &sh.file),
                            fact("page", "Page", child.map_or("", |c| c.page.as_str())),
                            mm_row("x", "X", sh.at.x),
                            mm_row("y", "Y", sh.at.y),
                            mm_row("width", "Width", sh.size.x),
                            mm_row("height", "Height", sh.size.y),
                        ],
                    });
                }
            }
            Target::Line { index } => {
                let l = &s.lines[index];
                title = if l.bus { "Bus".into() } else { "Wire".into() };
                let conn = if l.bus {
                    Conn::Bus {
                        line: index,
                        segment: 0,
                    }
                } else {
                    Conn::Wire {
                        line: index,
                        segment: 0,
                    }
                };
                let net = self.net_name(inst, &conn);
                let (a, b) = (l.points[0], l.points[l.points.len().saturating_sub(1)]);
                groups.push(SchPropertyGroup {
                    label: file_group_label,
                    scope: "file",
                    rows: vec![
                        fact("net", "Net", net.as_deref().unwrap_or("")),
                        mm_row("x1", "Start X", a.x),
                        mm_row("y1", "Start Y", a.y),
                        mm_row("x2", "End X", b.x),
                        mm_row("y2", "End Y", b.y),
                    ],
                });
            }
            other => {
                let (word, at) = match other {
                    Target::Junction { index } => ("Junction", s.junctions[index].at),
                    Target::NoConnect { index } => ("No connect", s.no_connects[index].at),
                    Target::BusEntry { index } => ("Bus entry", s.bus_entries[index].at),
                    Target::Text { index } => ("Text", s.texts[index].at),
                    Target::TextBox { index } => ("Text box", s.text_boxes[index].at),
                    Target::Image { index } => ("Image", s.images[index].at),
                    _ => ("Graphic", Pt::default()),
                };
                title = word.to_string();
                let mut rows = Vec::new();
                match other {
                    Target::Text { index } => rows.push(fact("text", "Text", &s.texts[index].text)),
                    Target::TextBox { index } => {
                        rows.push(fact("text", "Text", &s.text_boxes[index].text));
                    }
                    _ => {}
                }
                if !matches!(other, Target::Graphic { .. }) {
                    rows.push(mm_row("x", "X", at.x));
                    rows.push(mm_row("y", "Y", at.y));
                }
                let conn = match other {
                    Target::Junction { index } => Some(Conn::Junction { index }),
                    Target::NoConnect { index } => Some(Conn::NoConnect { index }),
                    Target::BusEntry { index } => Some(Conn::BusEntry { index }),
                    _ => None,
                };
                if let Some(c) = conn {
                    let net = self.net_name(inst, &c);
                    rows.push(fact("net", "Net", net.as_deref().unwrap_or("")));
                }
                groups.push(SchPropertyGroup {
                    label: file_group_label,
                    scope: "file",
                    rows,
                });
            }
        }
        Ok(SchPropertySheet {
            title,
            item: place,
            groups,
        })
    }

    // ---- netlist text

    /// The KiCad netlist (`kicadsexpr`, version "E") of the project: design header with every sheet, the
    /// components and the nets as `kicad-cli sch export netlist` writes them. `source` is written as the
    /// design's source (KiCad writes the root schematic's absolute path), `date` when given.
    pub fn netlist_text(&mut self, source: &str, date: Option<&str>) -> String {
        self.netlist();
        let Some(nl) = self.netlist.as_ref() else {
            return String::new();
        };
        let p = &self.project;
        let mut o = String::with_capacity(1 << 20);
        o.push_str("(export\n\t(version \"E\")\n\t(design\n");
        let _ = writeln!(o, "\t\t(source {})", q(source));
        if let Some(d) = date {
            let _ = writeln!(o, "\t\t(date {})", q(d));
        }
        let _ = writeln!(
            o,
            "\t\t(tool {})",
            q(&format!("metaclaw-kicad {}", env!("CARGO_PKG_VERSION")))
        );
        for (i, inst) in p.instances.iter().enumerate() {
            let tb = &p.schematic(i).title_block;
            let _ = writeln!(o, "\t\t(sheet\n\t\t\t(number {})", q(&(i + 1).to_string()));
            let _ = writeln!(o, "\t\t\t(name {})", q(&inst.human_path));
            let _ = writeln!(o, "\t\t\t(tstamps {})", q(&tstamps(&inst.path)));
            o.push_str("\t\t\t(title_block\n");
            let _ = writeln!(o, "\t\t\t\t(title {})", q(&tb.title));
            let _ = writeln!(o, "\t\t\t\t(company {})", q(&tb.company));
            let _ = writeln!(o, "\t\t\t\t(rev {})", q(&tb.rev));
            let _ = writeln!(o, "\t\t\t\t(date {})", q(&tb.date));
            let _ = writeln!(o, "\t\t\t\t(source {})", q(base_name(&inst.file)));
            for n in 1..=9i64 {
                let v = tb
                    .comments
                    .iter()
                    .find(|(k, _)| *k == n)
                    .map_or("", |(_, v)| v.as_str());
                let _ = writeln!(
                    o,
                    "\t\t\t\t(comment\n\t\t\t\t\t(number {})\n\t\t\t\t\t(value {})\n\t\t\t\t)",
                    q(&n.to_string()),
                    q(v)
                );
            }
            o.push_str("\t\t\t)\n\t\t)\n");
        }
        o.push_str("\t)\n\t(components\n");
        for c in &nl.components {
            write_component(&mut o, p, c);
        }
        o.push_str("\t)\n\t(nets\n");
        let codes = kicad_net_codes(nl);
        for &i in &kicad_net_order(nl) {
            let n = &nl.nets[i];
            let _ = writeln!(
                o,
                "\t\t(net\n\t\t\t(code {})\n\t\t\t(name {})",
                q(&codes[i].to_string()),
                q(&n.name)
            );
            let mut nodes: Vec<&metaclaw_kicad_sch::NetNode> = n.nodes.iter().collect();
            // KiCad's exporter sorts a net's nodes by reference, then pin, as plain strings.
            nodes.sort_by(|a, b| {
                a.reference
                    .cmp(&b.reference)
                    .then_with(|| a.pin.cmp(&b.pin))
            });
            for nd in nodes {
                let _ = writeln!(
                    o,
                    "\t\t\t(node\n\t\t\t\t(ref {})\n\t\t\t\t(pin {})",
                    q(&nd.reference),
                    q(&nd.pin)
                );
                if let Some(f) = &nd.pin_function {
                    let _ = writeln!(o, "\t\t\t\t(pinfunction {})", q(f));
                }
                let _ = writeln!(o, "\t\t\t\t(pintype {})\n\t\t\t)", q(&nd.pin_type));
            }
            o.push_str("\t\t)\n");
        }
        o.push_str("\t)\n)\n");
        o
    }
}

/// KiCad's `StrNumCmp`: runs of digits compare as numbers, other characters one by one (as `wxUniChar`, or
/// upper-cased with `ignore_case`), including KiCad's step after a number run (the characters that follow two
/// equal numbers are compared before both sides advance).
pub fn kicad_str_num_cmp(a: &str, b: &str, ignore_case: bool) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (mut c1, mut c2) = (a[i], b[j]);
        if c1.is_ascii_digit() && c2.is_ascii_digit() {
            let mut n1: u128 = 0;
            loop {
                n1 = n1
                    .saturating_mul(10)
                    .saturating_add(u128::from(a[i] as u32 - '0' as u32));
                i += 1;
                if i >= a.len() || !a[i].is_ascii_digit() {
                    break;
                }
            }
            let mut n2: u128 = 0;
            loop {
                n2 = n2
                    .saturating_mul(10)
                    .saturating_add(u128::from(b[j] as u32 - '0' as u32));
                j += 1;
                if j >= b.len() || !b[j].is_ascii_digit() {
                    break;
                }
            }
            match n1.cmp(&n2) {
                Ordering::Equal => {}
                o => return o,
            }
            c1 = a.get(i).copied().unwrap_or('\0');
            c2 = b.get(j).copied().unwrap_or('\0');
        }
        let (u1, u2) = if ignore_case {
            (
                c1.to_uppercase().next().unwrap_or(c1),
                c2.to_uppercase().next().unwrap_or(c2),
            )
        } else {
            (c1, c2)
        };
        match u1.cmp(&u2) {
            Ordering::Equal => {}
            o => return o,
        }
        if i < a.len() {
            i += 1;
        }
        if j < b.len() {
            j += 1;
        }
    }
    match (i >= a.len(), j >= b.len()) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        _ => Ordering::Equal,
    }
}

/// Indices of `netlist.nets` in the order KiCad's netlist lists them: names by `StrNumCmp`, case-sensitive
/// (measured on RX32 hub and arm against kicad-cli 10.0.8: case-insensitive puts `unconnected-(..)` nets
/// before `USB_DM`, KiCad after `VIN_MAIN`).
pub fn kicad_net_order(nl: &Netlist) -> Vec<usize> {
    let mut order: Vec<usize> = (0..nl.nets.len()).collect();
    order.sort_by(|&x, &y| kicad_str_num_cmp(&nl.nets[x].name, &nl.nets[y].name, false));
    order
}

/// KiCad's code of each net of `netlist.nets` (by index): its position plus one among *every* named net in
/// KiCad's order, pinless ones included. KiCad's exporter numbers the nets of its net map and leaves the ones
/// without a node out of the file, so a net named by a label alone takes a code that no listed net has
/// (measured with kicad-cli 10.0.8, step W4: a label on a wire with no pin on the hub's power sheet made the
/// codes after it skip one).
pub fn kicad_net_codes(nl: &Netlist) -> Vec<u32> {
    let mut all: Vec<&str> = nl.all_net_names.iter().map(String::as_str).collect();
    all.sort_by(|a, b| kicad_str_num_cmp(a, b, false));
    all.dedup();
    let pos: HashMap<&str, u32> = all
        .iter()
        .enumerate()
        .map(|(k, n)| (*n, k as u32 + 1))
        .collect();
    nl.nets
        .iter()
        .enumerate()
        .map(|(i, n)| pos.get(n.name.as_str()).copied().unwrap_or(i as u32 + 1))
        .collect()
}

/// A quoted s-expression string as KiCad writes it (`\` and `"` escaped, line breaks as `\n`).
fn q(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn base_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// `/<root>/<a>/<b>` -> `/<a>/<b>/` (KiCad's netlist `tstamps`; `/` for the root).
fn tstamps(path: &str) -> String {
    format!("{}/", without_root(path))
}

fn write_component(o: &mut String, p: &Project, c: &Component) {
    let _ = writeln!(o, "\t\t(comp\n\t\t\t(ref {})", q(&c.reference));
    let _ = writeln!(o, "\t\t\t(value {})", q(&c.value));
    if !c.footprint.is_empty() {
        let _ = writeln!(o, "\t\t\t(footprint {})", q(&c.footprint));
    }
    if !c.datasheet.is_empty() {
        let _ = writeln!(o, "\t\t\t(datasheet {})", q(&c.datasheet));
    }
    if !c.description.is_empty() {
        let _ = writeln!(o, "\t\t\t(description {})", q(&c.description));
    }
    // User fields first, then the mandatory Footprint, Datasheet, Description (KiCad's order).
    const MANDATORY: [&str; 3] = ["Footprint", "Datasheet", "Description"];
    let mut fields: Vec<(&str, &str)> = c
        .fields
        .iter()
        .filter(|(k, _)| !MANDATORY.contains(&k.as_str()))
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    for m in MANDATORY {
        let v = match c.fields.get(m) {
            Some(v) => v.as_str(),
            None if m == "Description" => c.description.as_str(),
            None => continue,
        };
        fields.push((m, v));
    }
    o.push_str("\t\t\t(fields\n");
    for (k, v) in fields {
        if v.is_empty() {
            let _ = writeln!(o, "\t\t\t\t(field\n\t\t\t\t\t(name {})\n\t\t\t\t)", q(k));
        } else {
            let _ = writeln!(o, "\t\t\t\t(field\n\t\t\t\t\t(name {}) {})", q(k), q(v));
        }
    }
    o.push_str("\t\t\t)\n");
    let (lib, part) = match c.lib_id.split_once(':') {
        Some((l, pt)) => (l, pt),
        None => ("", c.lib_id.as_str()),
    };
    let _ = writeln!(
        o,
        "\t\t\t(libsource\n\t\t\t\t(lib {})\n\t\t\t\t(part {})\n\t\t\t\t(description {})\n\t\t\t)",
        q(lib),
        q(part),
        q(&c.description)
    );
    let first = c.placements.first().copied();
    if let Some((inst, _)) = first {
        let si = &p.instances[inst];
        let _ = writeln!(
            o,
            "\t\t\t(property\n\t\t\t\t(name \"Sheetname\")\n\t\t\t\t(value {})\n\t\t\t)",
            q(&si.name)
        );
        let _ = writeln!(
            o,
            "\t\t\t(property\n\t\t\t\t(name \"Sheetfile\")\n\t\t\t\t(value {})\n\t\t\t)",
            q(base_name(&si.file))
        );
    }
    if c.dnp {
        o.push_str("\t\t\t(property\n\t\t\t\t(name \"dnp\")\n\t\t\t)\n");
    }
    if !c.in_bom {
        o.push_str("\t\t\t(property\n\t\t\t\t(name \"exclude_from_bom\")\n\t\t\t)\n");
    }
    if !c.on_board {
        o.push_str("\t\t\t(property\n\t\t\t\t(name \"exclude_from_board\")\n\t\t\t)\n");
    }
    let _ = writeln!(
        o,
        "\t\t\t(sheetpath\n\t\t\t\t(names {})\n\t\t\t\t(tstamps {})\n\t\t\t)",
        q(&c.sheet_names),
        q(&c.sheet_tstamps)
    );
    let _ = writeln!(o, "\t\t\t(tstamps {})", q(&c.uuids.join(" ")));
    o.push_str("\t\t)\n");
}
