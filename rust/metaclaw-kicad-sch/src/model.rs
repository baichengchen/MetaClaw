//! Typed model of one `.kicad_sch` document. Every element keeps the `NodeId` of its list in the tree, so an
//! editor edits the tree and re-reads the element; what the model does not interpret stays in the tree and is
//! written back untouched.

use std::collections::{HashMap, HashSet};

use metaclaw_kicad::{Document, NetChanges, NodeId};
use serde::Serialize;

use crate::error::SchError;
use crate::geom::{Mirror, Pt, Transform};
use crate::read::R;

/// Text appearance, as written in `(effects ..)`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TextStyle {
    /// Glyph height and width in millimetres (`(size h w)`).
    pub height: f64,
    pub width: f64,
    pub thickness: Option<f64>,
    pub bold: bool,
    pub italic: bool,
    pub face: Option<String>,
    pub color: Option<[f64; 4]>,
    /// -1 left, 0 centre, 1 right.
    pub h_justify: i8,
    /// -1 top, 0 centre, 1 bottom.
    pub v_justify: i8,
    pub mirrored: bool,
    pub hidden: bool,
}

impl Default for TextStyle {
    fn default() -> Self {
        TextStyle {
            height: 1.27,
            width: 1.27,
            thickness: None,
            bold: false,
            italic: false,
            face: None,
            color: None,
            h_justify: 0,
            v_justify: 0,
            mirrored: false,
            hidden: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Stroke {
    /// 0 means the default width of the item's kind.
    pub width: f64,
    /// default, solid, dash, dot, dash_dot, dash_dot_dot.
    pub kind: String,
    pub color: Option<[f64; 4]>,
}

impl Default for Stroke {
    fn default() -> Self {
        Stroke {
            width: 0.0,
            kind: "default".into(),
            color: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Fill {
    /// none, outline, background, color (and hatch kinds of newer files).
    pub kind: String,
    pub color: Option<[f64; 4]>,
}

impl Default for Fill {
    fn default() -> Self {
        Fill {
            kind: "none".into(),
            color: None,
        }
    }
}

/// A `(property "Name" "Value" ..)` of a symbol, sheet or label.
#[derive(Clone, Debug, Serialize)]
pub struct Field {
    #[serde(skip)]
    pub node: NodeId,
    pub name: String,
    pub value: String,
    /// Sheet coordinates for placed items; library coordinates (y up) inside `lib_symbols`.
    pub at: Pt,
    pub angle: f64,
    pub style: TextStyle,
    pub show_name: bool,
    pub do_not_autoplace: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Shape {
    Polyline {
        points: Vec<Pt>,
    },
    Bezier {
        points: Vec<Pt>,
    },
    Rectangle {
        start: Pt,
        end: Pt,
    },
    Circle {
        center: Pt,
        radius: f64,
    },
    Arc {
        start: Pt,
        mid: Pt,
        end: Pt,
    },
    Text {
        text: String,
        at: Pt,
        angle: f64,
        style: TextStyle,
    },
}

/// A drawn primitive: of a library body (library coordinates, y up) or of a sheet.
#[derive(Clone, Debug, Serialize)]
pub struct Graphic {
    #[serde(skip)]
    pub node: NodeId,
    pub shape: Shape,
    pub stroke: Stroke,
    pub fill: Fill,
    /// Library unit (0 = every unit); 0 for sheet graphics.
    pub unit: u32,
    /// Library body style (0 = every style, 2 = De Morgan); 0 for sheet graphics.
    pub body_style: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct PinAlternate {
    pub name: String,
    pub electrical_type: String,
    pub shape: String,
}

/// A pin of a library symbol, in library coordinates (y up). `at` is the electrical end.
#[derive(Clone, Debug, Serialize)]
pub struct LibPin {
    #[serde(skip)]
    pub node: NodeId,
    pub unit: u32,
    pub body_style: u32,
    pub at: Pt,
    /// Direction from the electrical end to the body: 0 right, 90 up, 180 left, 270 down (library frame).
    pub angle: f64,
    pub length: f64,
    pub electrical_type: String,
    pub shape: String,
    pub hidden: bool,
    /// As KiCad holds it: the text of the file with every space replaced by `_` (`SCH_PIN::SetName` and
    /// `SetNumber`: "pin name string does not support spaces"; a pin `G ATE` is `G_ATE` in net names and
    /// in the netlist's nodes). `~` means no name in files older than `TILDE_LITERAL_VERSION`.
    pub name: String,
    pub number: String,
    pub name_style: TextStyle,
    pub number_style: TextStyle,
    pub alternates: Vec<PinAlternate>,
    /// Files older than format 20250318 write `~` for "no name"; newer ones write `""` and `~` is a name.
    pub tilde_is_empty: bool,
}

/// The first format version in which `~` is a literal pin name (measured with kicad-cli 10.0).
pub const TILDE_LITERAL_VERSION: i64 = 20250318;

/// The first format version in which a library symbol must declare a De Morgan body (`(body_styles
/// demorgan)`); KiCad 10.0 ignores an undeclared `_N_2` body in such files (measured with kicad-cli).
pub const BODY_STYLES_DECLARED_VERSION: i64 = 20250827;

impl LibPin {
    /// KiCad's shown name (empty for no name).
    pub fn shown_name(&self) -> &str {
        if self.tilde_is_empty && self.name == "~" {
            ""
        } else {
            &self.name
        }
    }
    pub fn shown_number(&self) -> &str {
        if self.tilde_is_empty && self.number == "~" {
            ""
        } else {
            &self.number
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerKind {
    Global,
    Local,
}

/// An entry of `lib_symbols`.
#[derive(Clone, Debug, Serialize)]
pub struct LibSymbol {
    #[serde(skip)]
    pub node: NodeId,
    pub id: String,
    pub extends: Option<String>,
    pub power: Option<PowerKind>,
    pub pin_names_offset: f64,
    pub pin_names_hidden: bool,
    pub pin_numbers_hidden: bool,
    pub in_bom: bool,
    pub on_board: bool,
    pub exclude_from_sim: bool,
    pub properties: Vec<Field>,
    /// Highest unit number (at least 1).
    pub unit_count: u32,
    /// Whether a De Morgan body (style 2) exists.
    pub has_alternate_body: bool,
    pub unit_names: Vec<(u32, String)>,
    pub pins: Vec<LibPin>,
    pub graphics: Vec<Graphic>,
    pub duplicate_pin_numbers_are_jumpers: bool,
    pub jumper_pin_groups: Vec<Vec<String>>,
}

impl LibSymbol {
    pub fn property(&self, name: &str) -> Option<&str> {
        self.properties
            .iter()
            .find(|f| f.name == name)
            .map(|f| f.value.as_str())
    }
    /// Pins a unit and body style shows (unit 0 and style 0 items belong to all).
    pub fn pins_of(&self, unit: u32, body_style: u32) -> impl Iterator<Item = (usize, &LibPin)> {
        self.pins.iter().enumerate().filter(move |(_, p)| {
            (p.unit == 0 || p.unit == unit) && (p.body_style == 0 || p.body_style == body_style)
        })
    }
    pub fn graphics_of(&self, unit: u32, body_style: u32) -> impl Iterator<Item = &Graphic> {
        self.graphics.iter().filter(move |g| {
            (g.unit == 0 || g.unit == unit) && (g.body_style == 0 || g.body_style == body_style)
        })
    }
}

/// `(pin "n" (uuid ..) (alternate ..))` of a placed symbol.
#[derive(Clone, Debug, Serialize)]
pub struct SymbolPin {
    #[serde(skip)]
    pub node: NodeId,
    pub number: String,
    pub uuid: String,
    pub alternate: Option<String>,
}

/// One `(project .. (path ..))` entry of a placed symbol's `instances`.
#[derive(Clone, Debug, Serialize)]
pub struct SymbolInstance {
    #[serde(skip)]
    pub node: NodeId,
    pub project: String,
    /// The sheet instance path (`/rootUuid/sheetUuid..`).
    pub path: String,
    pub reference: String,
    pub unit: Option<u32>,
}

/// A placed symbol (part or power symbol).
#[derive(Clone, Debug, Serialize)]
pub struct Symbol {
    #[serde(skip)]
    pub node: NodeId,
    pub uuid: String,
    pub lib_id: String,
    pub lib_name: Option<String>,
    /// Key into the document's `lib_symbols` (`lib_name` when present, else `lib_id`).
    pub lib_key: String,
    pub at: Pt,
    pub angle: f64,
    pub mirror: Option<Mirror>,
    pub transform: Transform,
    pub unit: u32,
    pub body_style: u32,
    pub dnp: bool,
    pub in_bom: bool,
    pub on_board: bool,
    pub exclude_from_sim: bool,
    pub in_pos_files: bool,
    pub fields_autoplaced: bool,
    pub fields: Vec<Field>,
    pub pins: Vec<SymbolPin>,
    pub instances: Vec<SymbolInstance>,
}

impl Symbol {
    pub fn field(&self, name: &str) -> Option<&Field> {
        self.fields.iter().find(|f| f.name == name)
    }
    pub fn field_value(&self, name: &str) -> &str {
        self.field(name).map_or("", |f| f.value.as_str())
    }
    /// A field's shown text: `${NAME}` references to the symbol's own fields (names compared ignoring case,
    /// `REFERENCE` per instance path) are resolved; project and sheet variables are left as written.
    pub fn shown_field(&self, name: &str, path: &str) -> String {
        let mut text = self.field_value(name).to_string();
        for _ in 0..4 {
            if !text.contains("${") {
                break;
            }
            let mut out = String::with_capacity(text.len());
            let mut rest = text.as_str();
            while let Some(i) = rest.find("${") {
                out.push_str(&rest[..i]);
                let tail = &rest[i + 2..];
                let Some(j) = tail.find('}') else {
                    out.push_str(&rest[i..]);
                    rest = "";
                    break;
                };
                let var = &tail[..j];
                let up = var.to_uppercase();
                let value = if up == "REFERENCE" {
                    Some(self.reference_for(path).0.to_string())
                } else {
                    self.fields
                        .iter()
                        .find(|f| f.name.to_uppercase() == up)
                        .map(|f| f.value.clone())
                };
                match value {
                    Some(v) => out.push_str(&v),
                    None => {
                        out.push_str("${");
                        out.push_str(var);
                        out.push('}');
                    }
                }
                rest = &tail[j + 1..];
            }
            out.push_str(rest);
            if out == text {
                break;
            }
            text = out;
        }
        text
    }
    /// Reference and unit for a sheet instance path. Where the path is not listed KiCad shows the first
    /// entry of `instances` (of any project and path: `SCH_SYMBOL::AddHierarchicalReference` copies the
    /// first entry it reads into the Reference field and the unit; measured with kicad-cli,
    /// tests/fixtures/probes/no_instance), and the `Reference` property and `(unit)` only when there is no
    /// entry at all.
    pub fn reference_for(&self, path: &str) -> (&str, u32) {
        match self
            .instances
            .iter()
            .find(|i| i.path == path)
            .or_else(|| self.instances.first())
        {
            Some(i) => (i.reference.as_str(), i.unit.unwrap_or(self.unit)),
            None => (self.field_value("Reference"), self.unit),
        }
    }
    pub fn alternate_of(&self, number: &str) -> Option<&str> {
        self.pins
            .iter()
            .find(|p| p.number == number)
            .and_then(|p| p.alternate.as_deref())
    }
}

/// A wire or a bus (`(wire ..)`, `(bus ..)`); KiCad writes two points, more are read as a chain.
#[derive(Clone, Debug, Serialize)]
pub struct Line {
    #[serde(skip)]
    pub node: NodeId,
    pub bus: bool,
    pub points: Vec<Pt>,
    pub stroke: Stroke,
    pub uuid: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct BusEntry {
    #[serde(skip)]
    pub node: NodeId,
    pub at: Pt,
    pub size: Pt,
    pub stroke: Stroke,
    pub uuid: String,
}

impl BusEntry {
    pub fn end(&self) -> Pt {
        self.at + self.size
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Junction {
    #[serde(skip)]
    pub node: NodeId,
    pub at: Pt,
    pub diameter: f64,
    pub color: Option<[f64; 4]>,
    pub uuid: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct NoConnect {
    #[serde(skip)]
    pub node: NodeId,
    pub at: Pt,
    pub uuid: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelKind {
    Local,
    Global,
    Hierarchical,
    /// `netclass_flag`: attaches to a net, never names it.
    Directive,
}

#[derive(Clone, Debug, Serialize)]
pub struct Label {
    #[serde(skip)]
    pub node: NodeId,
    pub kind: LabelKind,
    pub text: String,
    pub at: Pt,
    /// 0 text runs right of the anchor, 90 up, 180 left, 270 down.
    pub angle: f64,
    /// input, output, bidirectional, tri_state, passive (global, hierarchical); dot, round, .. (directive).
    pub shape: Option<String>,
    pub style: TextStyle,
    pub uuid: String,
    pub fields: Vec<Field>,
    pub fields_autoplaced: bool,
    /// Stem length of a directive label.
    pub length: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SheetPin {
    #[serde(skip)]
    pub node: NodeId,
    pub name: String,
    pub shape: String,
    pub at: Pt,
    /// 0 right edge, 180 left edge, 90 top, 270 bottom.
    pub angle: f64,
    pub style: TextStyle,
    pub uuid: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct SheetInstanceEntry {
    #[serde(skip)]
    pub node: NodeId,
    pub project: String,
    /// The parent instance path.
    pub path: String,
    pub page: String,
}

/// A sheet symbol: a child sheet placed on this sheet.
#[derive(Clone, Debug, Serialize)]
pub struct SheetSymbol {
    #[serde(skip)]
    pub node: NodeId,
    pub uuid: String,
    pub at: Pt,
    pub size: Pt,
    pub name: String,
    /// The `Sheetfile` property exactly as written (relative to the file that holds the sheet symbol).
    pub file: String,
    pub fields: Vec<Field>,
    pub pins: Vec<SheetPin>,
    pub stroke: Stroke,
    pub fill: Fill,
    pub dnp: bool,
    pub in_bom: bool,
    pub on_board: bool,
    pub exclude_from_sim: bool,
    pub instances: Vec<SheetInstanceEntry>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Text {
    #[serde(skip)]
    pub node: NodeId,
    pub text: String,
    pub at: Pt,
    pub angle: f64,
    pub style: TextStyle,
    pub uuid: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct TextBox {
    #[serde(skip)]
    pub node: NodeId,
    pub text: String,
    pub at: Pt,
    pub size: Pt,
    pub angle: f64,
    pub stroke: Stroke,
    pub fill: Fill,
    pub style: TextStyle,
    pub uuid: String,
}

/// An embedded bitmap; its data stays in the tree.
#[derive(Clone, Debug, Serialize)]
pub struct Image {
    #[serde(skip)]
    pub node: NodeId,
    pub at: Pt,
    pub scale: f64,
    pub uuid: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct BusAlias {
    #[serde(skip)]
    pub node: NodeId,
    pub name: String,
    pub members: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Paper {
    pub name: String,
    pub width: f64,
    pub height: f64,
    pub portrait: bool,
}

impl Default for Paper {
    fn default() -> Self {
        Paper {
            name: "A4".into(),
            width: 297.0,
            height: 210.0,
            portrait: false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TitleBlock {
    pub title: String,
    pub date: String,
    pub rev: String,
    pub company: String,
    pub comments: Vec<(i64, String)>,
}

/// What a top-level node of the document is in the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemKind {
    Symbol,
    Wire,
    Bus,
    BusEntry,
    Junction,
    NoConnect,
    Label,
    Sheet,
    Text,
    TextBox,
    Graphic,
    Image,
    BusAlias,
    /// A top-level node the model does not interpret (tables, rule areas, groups, ..).
    Other,
}

/// A top-level item: its kind and index in the matching list of `Schematic`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct ItemRef {
    pub kind: ItemKind,
    pub index: usize,
}

/// One `.kicad_sch` document read into typed elements.
#[derive(Clone, Debug)]
pub struct Schematic {
    pub root: NodeId,
    pub version: i64,
    pub generator: String,
    pub generator_version: String,
    pub uuid: String,
    pub paper: Paper,
    pub title_block: TitleBlock,
    pub lib_symbols: Vec<LibSymbol>,
    pub symbols: Vec<Symbol>,
    /// Wires and buses (`Line::bus`).
    pub lines: Vec<Line>,
    pub bus_entries: Vec<BusEntry>,
    pub junctions: Vec<Junction>,
    pub no_connects: Vec<NoConnect>,
    pub labels: Vec<Label>,
    pub sheets: Vec<SheetSymbol>,
    pub texts: Vec<Text>,
    pub text_boxes: Vec<TextBox>,
    pub graphics: Vec<Graphic>,
    pub images: Vec<Image>,
    pub bus_aliases: Vec<BusAlias>,
    /// `sheet_instances` of a root file: (path, page).
    pub sheet_instances: Vec<(String, String)>,
    /// Top-level nodes not interpreted (kept in the tree, written back as they are), with their heads.
    pub other: Vec<(NodeId, String)>,
    /// Problems that did not stop reading (an unknown library symbol, an odd rotation, ..).
    pub warnings: Vec<String>,
    lib_index: HashMap<String, usize>,
    items: HashMap<NodeId, ItemRef>,
}

/// Landscape paper sizes in millimetres, as KiCad defines them.
fn paper_size(name: &str) -> Option<(f64, f64)> {
    Some(match name {
        "A5" => (210.0, 148.0),
        "A4" => (297.0, 210.0),
        "A3" => (420.0, 297.0),
        "A2" => (594.0, 420.0),
        "A1" => (841.0, 594.0),
        "A0" => (1189.0, 841.0),
        "A" | "USLetter" => (279.4, 215.9),
        "B" | "USLedger" => (431.8, 279.4),
        "C" => (558.8, 431.8),
        "D" => (863.6, 558.8),
        "E" => (1117.6, 863.6),
        "USLegal" => (355.6, 215.9),
        "GERBER" => (812.8, 812.8),
        _ => return None,
    })
}

/// Heads of the document-wide lists before and after the items (not items of the sheet).
pub fn is_header_head(head: &str) -> bool {
    matches!(
        head,
        "version"
            | "generator"
            | "generator_version"
            | "uuid"
            | "paper"
            | "title_block"
            | "lib_symbols"
            | "sheet_instances"
            | "embedded_fonts"
            | "embedded_files"
    )
}

/// "NAME_unit_style" of a library sub-symbol.
fn unit_and_style(name: &str) -> Option<(u32, u32)> {
    let (rest, style) = name.rsplit_once('_')?;
    let (_, unit) = rest.rsplit_once('_')?;
    Some((unit.parse().ok()?, style.parse().ok()?))
}

impl Schematic {
    /// Read a parsed `.kicad_sch`. Refuses a document that is not a schematic; tolerates everything else and
    /// records what it could not interpret in `warnings`.
    pub fn read(doc: &Document) -> Result<Schematic, SchError> {
        let r = R::new(doc);
        let root = doc.root();
        if r.head(root) != "kicad_sch" {
            return Err(SchError::new(
                "this is not a KiCad schematic: it does not start with (kicad_sch",
            ));
        }
        let mut s = Schematic {
            root,
            version: 0,
            generator: String::new(),
            generator_version: String::new(),
            uuid: String::new(),
            paper: Paper::default(),
            title_block: TitleBlock::default(),
            lib_symbols: Vec::new(),
            symbols: Vec::new(),
            lines: Vec::new(),
            bus_entries: Vec::new(),
            junctions: Vec::new(),
            no_connects: Vec::new(),
            labels: Vec::new(),
            sheets: Vec::new(),
            texts: Vec::new(),
            text_boxes: Vec::new(),
            graphics: Vec::new(),
            images: Vec::new(),
            bus_aliases: Vec::new(),
            sheet_instances: Vec::new(),
            other: Vec::new(),
            warnings: Vec::new(),
            lib_index: HashMap::new(),
            items: HashMap::new(),
        };
        for item in doc.child_lists(root) {
            s.read_top(&r, item);
        }
        s.finish();
        Ok(s)
    }

    /// Read one top-level item into the model (appended to its list).
    fn read_top(&mut self, r: &R, item: NodeId) {
        let doc = r.doc;
        let head = r.head(item);
        let kind = match head {
            "version" => {
                self.version = doc.i64_at(item, 1).unwrap_or(0);
                return;
            }
            "generator" => {
                self.generator = r.s(item, 1).unwrap_or_default();
                return;
            }
            "generator_version" => {
                self.generator_version = r.s(item, 1).unwrap_or_default();
                return;
            }
            "uuid" => {
                self.uuid = r.s(item, 1).unwrap_or_default();
                return;
            }
            "paper" => {
                self.paper = read_paper(r, item);
                return;
            }
            "title_block" => {
                self.title_block = read_title_block(r, item);
                return;
            }
            "lib_symbols" => {
                for ls in doc.lists_with_head(item, "symbol") {
                    let sym = read_lib_symbol(r, ls, self.version);
                    self.lib_index
                        .insert(sym.id.clone(), self.lib_symbols.len());
                    self.lib_symbols.push(sym);
                }
                flatten_extends(&mut self.lib_symbols, &self.lib_index);
                return;
            }
            "sheet_instances" => {
                for p in doc.lists_with_head(item, "path") {
                    self.sheet_instances.push((
                        r.s(p, 1).unwrap_or_default(),
                        r.child_s(p, "page").unwrap_or_default(),
                    ));
                }
                return;
            }
            "symbol" => {
                let sym = read_symbol(r, item);
                self.symbols.push(sym);
                ItemRef {
                    kind: ItemKind::Symbol,
                    index: self.symbols.len() - 1,
                }
            }
            "wire" | "bus" => {
                self.lines.push(Line {
                    node: item,
                    bus: head == "bus",
                    points: r.pts(item),
                    stroke: r.stroke(item),
                    uuid: r.uuid(item),
                });
                ItemRef {
                    kind: if head == "bus" {
                        ItemKind::Bus
                    } else {
                        ItemKind::Wire
                    },
                    index: self.lines.len() - 1,
                }
            }
            "bus_entry" => {
                self.bus_entries.push(BusEntry {
                    node: item,
                    at: r.at(item).map_or(Pt::default(), |a| a.0),
                    size: r.child_xy(item, "size").unwrap_or_default(),
                    stroke: r.stroke(item),
                    uuid: r.uuid(item),
                });
                ItemRef {
                    kind: ItemKind::BusEntry,
                    index: self.bus_entries.len() - 1,
                }
            }
            "junction" => {
                self.junctions.push(Junction {
                    node: item,
                    at: r.at(item).map_or(Pt::default(), |a| a.0),
                    diameter: r.child_f(item, "diameter").unwrap_or(0.0),
                    color: r.color(item),
                    uuid: r.uuid(item),
                });
                ItemRef {
                    kind: ItemKind::Junction,
                    index: self.junctions.len() - 1,
                }
            }
            "no_connect" => {
                self.no_connects.push(NoConnect {
                    node: item,
                    at: r.at(item).map_or(Pt::default(), |a| a.0),
                    uuid: r.uuid(item),
                });
                ItemRef {
                    kind: ItemKind::NoConnect,
                    index: self.no_connects.len() - 1,
                }
            }
            "label" | "global_label" | "hierarchical_label" | "netclass_flag"
            | "directive_label" => {
                let kind = match head {
                    "label" => LabelKind::Local,
                    "global_label" => LabelKind::Global,
                    "hierarchical_label" => LabelKind::Hierarchical,
                    _ => LabelKind::Directive,
                };
                let (at, angle) = r.at(item).unwrap_or_default();
                self.labels.push(Label {
                    node: item,
                    kind,
                    text: r.s(item, 1).unwrap_or_default(),
                    at,
                    angle: angle.rem_euclid(360.0),
                    shape: r.child_s(item, "shape"),
                    style: r.text_style(item),
                    uuid: r.uuid(item),
                    fields: read_fields(r, item),
                    fields_autoplaced: r.flag_or(item, "fields_autoplaced", false),
                    length: r.child_f(item, "length"),
                });
                ItemRef {
                    kind: ItemKind::Label,
                    index: self.labels.len() - 1,
                }
            }
            "sheet" => {
                self.sheets.push(read_sheet(r, item));
                ItemRef {
                    kind: ItemKind::Sheet,
                    index: self.sheets.len() - 1,
                }
            }
            "text" => {
                let (at, angle) = r.at(item).unwrap_or_default();
                self.texts.push(Text {
                    node: item,
                    text: r.s(item, 1).unwrap_or_default(),
                    at,
                    angle,
                    style: r.text_style(item),
                    uuid: r.uuid(item),
                });
                ItemRef {
                    kind: ItemKind::Text,
                    index: self.texts.len() - 1,
                }
            }
            "text_box" => {
                let (at, angle) = r.at(item).unwrap_or_default();
                self.text_boxes.push(TextBox {
                    node: item,
                    text: r.s(item, 1).unwrap_or_default(),
                    at,
                    size: r.child_xy(item, "size").unwrap_or_default(),
                    angle,
                    stroke: r.stroke(item),
                    fill: r.fill(item),
                    style: r.text_style(item),
                    uuid: r.uuid(item),
                });
                ItemRef {
                    kind: ItemKind::TextBox,
                    index: self.text_boxes.len() - 1,
                }
            }
            "image" => {
                self.images.push(Image {
                    node: item,
                    at: r.at(item).map_or(Pt::default(), |a| a.0),
                    scale: r.child_f(item, "scale").unwrap_or(1.0),
                    uuid: r.uuid(item),
                });
                ItemRef {
                    kind: ItemKind::Image,
                    index: self.images.len() - 1,
                }
            }
            "bus_alias" => {
                let members = r
                    .find(item, "members")
                    .map(|m| {
                        doc.atom_values(m)
                            .into_iter()
                            .map(|v| v.into_owned())
                            .collect()
                    })
                    .unwrap_or_default();
                self.bus_aliases.push(BusAlias {
                    node: item,
                    name: r.s(item, 1).unwrap_or_default(),
                    members,
                });
                ItemRef {
                    kind: ItemKind::BusAlias,
                    index: self.bus_aliases.len() - 1,
                }
            }
            "polyline" | "bezier" | "rectangle" | "circle" | "arc" => match read_shape(r, item) {
                Some(shape) => {
                    self.graphics.push(Graphic {
                        node: item,
                        shape,
                        stroke: r.stroke(item),
                        fill: r.fill(item),
                        unit: 0,
                        body_style: 0,
                    });
                    ItemRef {
                        kind: ItemKind::Graphic,
                        index: self.graphics.len() - 1,
                    }
                }
                None => {
                    self.other.push((item, head.to_string()));
                    ItemRef {
                        kind: ItemKind::Other,
                        index: self.other.len() - 1,
                    }
                }
            },
            "embedded_fonts" | "embedded_files" => return,
            _ => {
                self.other.push((item, head.to_string()));
                ItemRef {
                    kind: ItemKind::Other,
                    index: self.other.len() - 1,
                }
            }
        };
        self.items.insert(item, kind);
    }

    /// Recompute what depends on the whole document: the warnings.
    fn finish(&mut self) {
        self.warnings.clear();
        for sym in &self.symbols {
            if sym.angle % 90.0 != 0.0 {
                self.warnings.push(format!(
                    "symbol {} is rotated by {} degrees; KiCad schematics use multiples of 90",
                    sym.lib_id, sym.angle
                ));
            }
        }
        for sym in &self.symbols {
            if !self.lib_index.contains_key(&sym.lib_key) {
                self.warnings.push(format!(
                    "symbol {} uses library symbol {}, which lib_symbols does not hold",
                    sym.uuid, sym.lib_key
                ));
            }
        }
    }

    /// Bring the model up to date with edits of its document, given the net effect of the document's journal
    /// entries since the model last read it (`NetChanges::of(doc.journal_since(pos))`). Only the items the
    /// entries name are read again (and the header lists when one of them changed); returns how many
    /// top-level items were read. Afterwards the model equals `Schematic::read(doc)`.
    pub fn refresh(&mut self, doc: &Document, net: &NetChanges) -> usize {
        let root = self.root;
        let affected: HashSet<NodeId> = net
            .removed
            .iter()
            .chain(&net.changed)
            .chain(&net.inserted)
            .copied()
            .collect();
        if affected.is_empty() {
            return 0;
        }
        let header = affected
            .iter()
            .any(|&n| doc.head(n).is_some_and(is_header_head));
        let gone = |n: &NodeId| affected.contains(n);
        self.symbols.retain(|x| !gone(&x.node));
        self.lines.retain(|x| !gone(&x.node));
        self.bus_entries.retain(|x| !gone(&x.node));
        self.junctions.retain(|x| !gone(&x.node));
        self.no_connects.retain(|x| !gone(&x.node));
        self.labels.retain(|x| !gone(&x.node));
        self.sheets.retain(|x| !gone(&x.node));
        self.texts.retain(|x| !gone(&x.node));
        self.text_boxes.retain(|x| !gone(&x.node));
        self.graphics.retain(|x| !gone(&x.node));
        self.images.retain(|x| !gone(&x.node));
        self.bus_aliases.retain(|x| !gone(&x.node));
        self.other.retain(|x| !gone(&x.0));
        let r = R::new(doc);
        let mut read = 0;
        if header {
            self.version = 0;
            self.generator.clear();
            self.generator_version.clear();
            self.uuid.clear();
            self.paper = Paper::default();
            self.title_block = TitleBlock::default();
            self.lib_symbols.clear();
            self.lib_index.clear();
            self.sheet_instances.clear();
            // The version first: it decides how lib_symbols' pin names are read.
            let heads: Vec<NodeId> = doc
                .child_lists(root)
                .filter(|&n| r.head(n) != "lib_symbols" && is_header_head(r.head(n)))
                .chain(
                    doc.child_lists(root)
                        .filter(|&n| r.head(n) == "lib_symbols"),
                )
                .collect();
            for item in heads {
                self.read_top(&r, item);
                read += 1;
            }
        }
        let mut fresh: Vec<NodeId> = net
            .changed
            .iter()
            .chain(&net.inserted)
            .copied()
            .filter(|&n| doc.parent(n) == Some(root) && doc.is_list(n))
            .filter(|&n| !doc.head(n).is_some_and(is_header_head))
            .collect();
        fresh.sort_by_key(|&n| doc.index_of(n));
        fresh.dedup();
        for n in fresh {
            self.read_top(&r, n);
            read += 1;
        }
        let pos = |n: NodeId| doc.index_of(n).unwrap_or(usize::MAX);
        self.symbols.sort_by_key(|x| pos(x.node));
        self.lines.sort_by_key(|x| pos(x.node));
        self.bus_entries.sort_by_key(|x| pos(x.node));
        self.junctions.sort_by_key(|x| pos(x.node));
        self.no_connects.sort_by_key(|x| pos(x.node));
        self.labels.sort_by_key(|x| pos(x.node));
        self.sheets.sort_by_key(|x| pos(x.node));
        self.texts.sort_by_key(|x| pos(x.node));
        self.text_boxes.sort_by_key(|x| pos(x.node));
        self.graphics.sort_by_key(|x| pos(x.node));
        self.images.sort_by_key(|x| pos(x.node));
        self.bus_aliases.sort_by_key(|x| pos(x.node));
        self.other.sort_by_key(|x| pos(x.0));
        self.reindex();
        self.finish();
        read
    }

    /// Rebuild the node -> item map from the element lists.
    fn reindex(&mut self) {
        let mut items = HashMap::with_capacity(self.items.len());
        let mut put = |n: NodeId, kind: ItemKind, index: usize| {
            items.insert(n, ItemRef { kind, index });
        };
        for (i, x) in self.symbols.iter().enumerate() {
            put(x.node, ItemKind::Symbol, i);
        }
        for (i, x) in self.lines.iter().enumerate() {
            let kind = if x.bus { ItemKind::Bus } else { ItemKind::Wire };
            put(x.node, kind, i);
        }
        for (i, x) in self.bus_entries.iter().enumerate() {
            put(x.node, ItemKind::BusEntry, i);
        }
        for (i, x) in self.junctions.iter().enumerate() {
            put(x.node, ItemKind::Junction, i);
        }
        for (i, x) in self.no_connects.iter().enumerate() {
            put(x.node, ItemKind::NoConnect, i);
        }
        for (i, x) in self.labels.iter().enumerate() {
            put(x.node, ItemKind::Label, i);
        }
        for (i, x) in self.sheets.iter().enumerate() {
            put(x.node, ItemKind::Sheet, i);
        }
        for (i, x) in self.texts.iter().enumerate() {
            put(x.node, ItemKind::Text, i);
        }
        for (i, x) in self.text_boxes.iter().enumerate() {
            put(x.node, ItemKind::TextBox, i);
        }
        for (i, x) in self.graphics.iter().enumerate() {
            put(x.node, ItemKind::Graphic, i);
        }
        for (i, x) in self.images.iter().enumerate() {
            put(x.node, ItemKind::Image, i);
        }
        for (i, x) in self.bus_aliases.iter().enumerate() {
            put(x.node, ItemKind::BusAlias, i);
        }
        for (i, x) in self.other.iter().enumerate() {
            put(x.0, ItemKind::Other, i);
        }
        self.items = items;
    }

    pub fn lib_symbol(&self, key: &str) -> Option<&LibSymbol> {
        self.lib_index.get(key).map(|&i| &self.lib_symbols[i])
    }

    /// The library symbol a placed symbol uses.
    pub fn lib_of(&self, sym: &Symbol) -> Option<&LibSymbol> {
        self.lib_symbol(&sym.lib_key)
    }

    /// What a top-level node is in the model.
    pub fn item(&self, node: NodeId) -> Option<ItemRef> {
        self.items.get(&node).copied()
    }

    /// Every modelled top-level item.
    pub fn items(&self) -> impl Iterator<Item = (NodeId, ItemRef)> + '_ {
        self.items.iter().map(|(&n, &r)| (n, r))
    }

    /// Library unit count of a placed symbol (1 when its library symbol is absent).
    pub fn unit_count(&self, sym: &Symbol) -> u32 {
        self.lib_of(sym).map_or(1, |l| l.unit_count)
    }
}

fn read_paper(r: &R, item: NodeId) -> Paper {
    let name = r.s(item, 1).unwrap_or_else(|| "A4".into());
    let portrait = r.has_word(item, "portrait");
    if name == "User" {
        return Paper {
            name,
            width: r.f(item, 2).unwrap_or(297.0),
            height: r.f(item, 3).unwrap_or(210.0),
            portrait: false,
        };
    }
    let (w, h) = paper_size(&name).unwrap_or((297.0, 210.0));
    let (width, height) = if portrait { (h, w) } else { (w, h) };
    Paper {
        name,
        width,
        height,
        portrait,
    }
}

fn read_title_block(r: &R, item: NodeId) -> TitleBlock {
    TitleBlock {
        title: r.child_s(item, "title").unwrap_or_default(),
        date: r.child_s(item, "date").unwrap_or_default(),
        rev: r.child_s(item, "rev").unwrap_or_default(),
        company: r.child_s(item, "company").unwrap_or_default(),
        comments: r
            .all(item, "comment")
            .into_iter()
            .map(|c| {
                (
                    r.doc.i64_at(c, 1).unwrap_or(0),
                    r.s(c, 2).unwrap_or_default(),
                )
            })
            .collect(),
    }
}

fn read_fields(r: &R, owner: NodeId) -> Vec<Field> {
    r.all(owner, "property")
        .into_iter()
        .map(|p| {
            let (at, angle) = r.at(p).unwrap_or_default();
            Field {
                node: p,
                name: r.s(p, 1).unwrap_or_default(),
                value: r.s(p, 2).unwrap_or_default(),
                at,
                angle,
                style: r.text_style(p),
                show_name: r.flag_or(p, "show_name", false),
                do_not_autoplace: r.flag_or(p, "do_not_autoplace", false),
            }
        })
        .collect()
}

fn read_shape(r: &R, item: NodeId) -> Option<Shape> {
    Some(match r.head(item) {
        "polyline" => Shape::Polyline {
            points: r.pts(item),
        },
        "bezier" => Shape::Bezier {
            points: r.pts(item),
        },
        "rectangle" => Shape::Rectangle {
            start: r.child_xy(item, "start")?,
            end: r.child_xy(item, "end")?,
        },
        "circle" => Shape::Circle {
            center: r.child_xy(item, "center")?,
            radius: r.child_f(item, "radius")?,
        },
        "arc" => Shape::Arc {
            start: r.child_xy(item, "start")?,
            mid: r.child_xy(item, "mid")?,
            end: r.child_xy(item, "end")?,
        },
        "text" => {
            let (at, angle) = r.at(item)?;
            Shape::Text {
                text: r.s(item, 1).unwrap_or_default(),
                at,
                angle,
                style: r.text_style(item),
            }
        }
        _ => return None,
    })
}

/// A pin name or number as KiCad holds it: spaces become underscores.
fn pin_text(text: String) -> String {
    if text.contains(' ') {
        text.replace(' ', "_")
    } else {
        text
    }
}

fn read_lib_pin(r: &R, p: NodeId, unit: u32, body_style: u32, version: i64) -> LibPin {
    let (at, angle) = r.at(p).unwrap_or_default();
    let name = r.find(p, "name");
    let number = r.find(p, "number");
    LibPin {
        node: p,
        unit,
        body_style,
        at,
        angle,
        length: r.child_f(p, "length").unwrap_or(0.0),
        electrical_type: r.s(p, 1).unwrap_or_else(|| "passive".into()),
        shape: r
            .doc
            .atom_at(p, 2)
            .and_then(|a| r.doc.value(a))
            .map_or_else(|| "line".into(), |v| v.into_owned()),
        hidden: r.flag(p, "hide") == Some(true),
        name: pin_text(name.and_then(|n| r.s(n, 1)).unwrap_or_default()),
        number: pin_text(number.and_then(|n| r.s(n, 1)).unwrap_or_default()),
        name_style: name.map(|n| r.text_style(n)).unwrap_or_default(),
        number_style: number.map(|n| r.text_style(n)).unwrap_or_default(),
        alternates: r
            .all(p, "alternate")
            .into_iter()
            .map(|a| PinAlternate {
                name: r.s(a, 1).unwrap_or_default(),
                electrical_type: r.s(a, 2).unwrap_or_default(),
                shape: r.s(a, 3).unwrap_or_default(),
            })
            .collect(),
        tilde_is_empty: version < TILDE_LITERAL_VERSION,
    }
}

fn read_lib_body(r: &R, body: NodeId, unit: u32, style: u32, sym: &mut LibSymbol, version: i64) {
    for c in r.doc.child_lists(body) {
        match r.head(c) {
            "pin" => sym.pins.push(read_lib_pin(r, c, unit, style, version)),
            "unit_name" => {
                if let Some(n) = r.s(c, 1) {
                    sym.unit_names.push((unit, n));
                }
            }
            _ => {
                if let Some(shape) = read_shape(r, c) {
                    sym.graphics.push(Graphic {
                        node: c,
                        shape,
                        stroke: r.stroke(c),
                        fill: r.fill(c),
                        unit,
                        body_style: style,
                    });
                }
            }
        }
    }
}

fn read_lib_symbol(r: &R, item: NodeId, version: i64) -> LibSymbol {
    let pin_names = r.find(item, "pin_names");
    let pin_numbers = r.find(item, "pin_numbers");
    let power = r.find(item, "power").map(|p| match r.s(p, 1).as_deref() {
        Some("local") => PowerKind::Local,
        _ => PowerKind::Global,
    });
    let power = power.or_else(|| r.has_word(item, "power").then_some(PowerKind::Global));
    let mut sym = LibSymbol {
        node: item,
        id: r.s(item, 1).unwrap_or_default(),
        extends: r.child_s(item, "extends"),
        power,
        pin_names_offset: pin_names
            .and_then(|p| r.child_f(p, "offset"))
            .unwrap_or(0.508),
        pin_names_hidden: pin_names.is_some_and(|p| r.flag(p, "hide") == Some(true)),
        pin_numbers_hidden: pin_numbers.is_some_and(|p| r.flag(p, "hide") == Some(true)),
        in_bom: r.flag_or(item, "in_bom", true),
        on_board: r.flag_or(item, "on_board", true),
        exclude_from_sim: r.flag_or(item, "exclude_from_sim", false),
        properties: read_fields(r, item),
        unit_count: 1,
        has_alternate_body: false,
        unit_names: Vec::new(),
        pins: Vec::new(),
        graphics: Vec::new(),
        duplicate_pin_numbers_are_jumpers: r.flag_or(
            item,
            "duplicate_pin_numbers_are_jumpers",
            false,
        ),
        jumper_pin_groups: r
            .find(item, "jumper_pin_groups")
            .map(|g| {
                r.doc
                    .child_lists(g)
                    .map(|l| {
                        r.doc
                            .atom_values(l)
                            .into_iter()
                            .map(|v| v.into_owned())
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default(),
    };
    // Items written directly under the symbol (older writers) belong to every unit.
    read_lib_body(r, item, 0, 0, &mut sym, version);
    // From format 20250827 a symbol declares its bodies (`(body_styles demorgan)` or named styles) and
    // KiCad ignores bodies beyond them; older files imply a De Morgan body by a `_N_2` sub-symbol.
    let declared = r.find(item, "body_styles").map(|b| {
        let names = r.doc.atom_values(b);
        if names.iter().any(|n| n == "demorgan") {
            2
        } else {
            names.len().max(1) as u32
        }
    });
    let style_limit = match declared {
        Some(n) => n,
        None if version >= BODY_STYLES_DECLARED_VERSION => 1,
        None => u32::MAX,
    };
    for body in r.all(item, "symbol").into_iter() {
        let name = r.s(body, 1).unwrap_or_default();
        let (unit, style) = unit_and_style(&name).unwrap_or((0, 0));
        if style > style_limit {
            continue;
        }
        sym.unit_count = sym.unit_count.max(unit);
        if style > 1 {
            sym.has_alternate_body = true;
        }
        read_lib_body(r, body, unit, style, &mut sym, version);
    }
    sym
}

/// Library symbols written with `(extends "parent")` take the parent's body (KiCad flattens them when it saves
/// a schematic; older files may still hold the link).
fn flatten_extends(libs: &mut [LibSymbol], index: &HashMap<String, usize>) {
    for i in 0..libs.len() {
        let Some(parent) = libs[i].extends.clone() else {
            continue;
        };
        // The parent's id in lib_symbols carries the library prefix of the child.
        let key = match libs[i].id.split_once(':') {
            Some((lib, _)) => format!("{lib}:{parent}"),
            None => parent.clone(),
        };
        let Some(&p) = index.get(&key).or_else(|| index.get(&parent)) else {
            continue;
        };
        if p == i || !libs[i].pins.is_empty() || !libs[i].graphics.is_empty() {
            continue;
        }
        let (pins, graphics, units, alt, power) = {
            let par = &libs[p];
            (
                par.pins.clone(),
                par.graphics.clone(),
                par.unit_count,
                par.has_alternate_body,
                par.power,
            )
        };
        let child = &mut libs[i];
        child.pins = pins;
        child.graphics = graphics;
        child.unit_count = units;
        child.has_alternate_body = alt;
        child.power = child.power.or(power);
    }
}

fn read_symbol(r: &R, item: NodeId) -> Symbol {
    let lib_id = r.child_s(item, "lib_id").unwrap_or_default();
    let lib_name = r.child_s(item, "lib_name");
    let (at, angle0) = r.at(item).unwrap_or_default();
    let angle = angle0.rem_euclid(360.0);
    let mirror = match r.child_s(item, "mirror").as_deref() {
        Some("x") => Some(Mirror::X),
        Some("y") => Some(Mirror::Y),
        _ => None,
    };
    let unit = r.child_f(item, "unit").map_or(1, |u| u as u32);
    let mut instances = Vec::new();
    if let Some(inst) = r.find(item, "instances") {
        for project in r.all(inst, "project").into_iter() {
            let pname = r.s(project, 1).unwrap_or_default();
            for path in r.all(project, "path").into_iter() {
                instances.push(SymbolInstance {
                    node: path,
                    project: pname.clone(),
                    path: r.s(path, 1).unwrap_or_default(),
                    reference: r.child_s(path, "reference").unwrap_or_default(),
                    unit: r.child_f(path, "unit").map(|u| u as u32),
                });
            }
        }
    }
    Symbol {
        node: item,
        uuid: r.uuid(item),
        lib_key: lib_name.clone().unwrap_or_else(|| lib_id.clone()),
        lib_id,
        lib_name,
        at,
        angle,
        mirror,
        transform: Transform::of(angle, mirror),
        unit,
        body_style: r
            .child_f(item, "body_style")
            .or_else(|| r.child_f(item, "convert"))
            .map_or(1, |u| u as u32),
        dnp: r.flag_or(item, "dnp", false),
        in_bom: r.flag_or(item, "in_bom", true),
        on_board: r.flag_or(item, "on_board", true),
        exclude_from_sim: r.flag_or(item, "exclude_from_sim", false),
        in_pos_files: r.flag_or(item, "in_pos_files", true),
        fields_autoplaced: r.flag_or(item, "fields_autoplaced", false),
        fields: read_fields(r, item),
        pins: r
            .all(item, "pin")
            .into_iter()
            .map(|p| SymbolPin {
                node: p,
                number: pin_text(r.s(p, 1).unwrap_or_default()),
                uuid: r.uuid(p),
                alternate: r.child_s(p, "alternate"),
            })
            .collect(),
        instances,
    }
}

fn read_sheet(r: &R, item: NodeId) -> SheetSymbol {
    let fields = read_fields(r, item);
    let find = |names: &[&str]| {
        fields
            .iter()
            .find(|f| names.contains(&f.name.as_str()))
            .map(|f| f.value.clone())
    };
    let file = find(&["Sheetfile", "Sheet file"]).unwrap_or_default();
    let name = find(&["Sheetname", "Sheet name"]).unwrap_or_else(|| file.clone());
    let mut instances = Vec::new();
    if let Some(inst) = r.find(item, "instances") {
        for project in r.all(inst, "project").into_iter() {
            let pname = r.s(project, 1).unwrap_or_default();
            for path in r.all(project, "path").into_iter() {
                instances.push(SheetInstanceEntry {
                    node: path,
                    project: pname.clone(),
                    path: r.s(path, 1).unwrap_or_default(),
                    page: r.child_s(path, "page").unwrap_or_default(),
                });
            }
        }
    }
    SheetSymbol {
        node: item,
        uuid: r.uuid(item),
        at: r.at(item).map_or(Pt::default(), |a| a.0),
        size: r.child_xy(item, "size").unwrap_or_default(),
        name,
        file,
        pins: r
            .all(item, "pin")
            .into_iter()
            .map(|p| {
                let (at, angle) = r.at(p).unwrap_or_default();
                SheetPin {
                    node: p,
                    name: r.s(p, 1).unwrap_or_default(),
                    shape: r
                        .doc
                        .atom_at(p, 2)
                        .and_then(|a| r.doc.value(a))
                        .map_or_else(|| "passive".into(), |v| v.into_owned()),
                    at,
                    angle: angle.rem_euclid(360.0),
                    style: r.text_style(p),
                    uuid: r.uuid(p),
                }
            })
            .collect(),
        fields,
        stroke: r.stroke(item),
        fill: r.fill(item),
        dnp: r.flag_or(item, "dnp", false),
        in_bom: r.flag_or(item, "in_bom", true),
        on_board: r.flag_or(item, "on_board", true),
        exclude_from_sim: r.flag_or(item, "exclude_from_sim", false),
        instances,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_names() {
        assert_eq!(unit_and_style("R_0_1"), Some((0, 1)));
        assert_eq!(unit_and_style("LM358_2_2"), Some((2, 2)));
        assert_eq!(unit_and_style("A_B_3_1"), Some((3, 1)));
        assert_eq!(unit_and_style("X"), None);
    }
}
