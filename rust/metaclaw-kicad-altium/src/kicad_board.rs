//! KiCad board input (plain data in KiCad's terms, mm, y down) and its conversion to the Altium [`Board`].
//!
//! `metaclaw-kicad-pcb` will fill [`KicadBoard`]; today `scripts/altium_verify/kicad_board_json.py` writes it from
//! pcbnew (schema `metaclaw.kicad_board/1`). Decisions of the coordinator applied here: the board is flipped about
//! its outline so it reads the same from the top (Altium y up); F.Cu = TOP, In<k>.Cu = MID<k>, B.Cu = BOTTOM; silk
//! -> overlays, mask -> solder, paste -> paste; Edge.Cuts -> the board outline plus cut-outs; every other KiCad layer
//! in use -> a named mechanical layer; zones -> polygons with their fills as poured copper; rule areas -> keep-out
//! regions per layer; net classes and project rules -> net classes and Width / Clearance / RoutingVias rules;
//! footprints -> components whose primitives carry COMPONENT=n, with one extruded body from the courtyard.

use crate::common::{Warning, WriteError};
use crate::geom;
use crate::pcb::*;
use crate::units::{Coord, Point, mil_to_coord, mm_to_coord};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

pub const KICAD_BOARD_SCHEMA: &str = "metaclaw.kicad_board/1";

/// A point in KiCad's frame (mm, x right, y down).
pub type Mm = [f64; 2];

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KPoly {
    pub outer: Vec<Mm>,
    #[serde(default)]
    pub holes: Vec<Vec<Mm>>,
}

/// One edge of an outline contour as KiCad draws it: from `start` to the start of the next edge (the last edge
/// closes on the first), straight, or an arc through `mid`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KEdge {
    pub start: Mm,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mid: Option<Mm>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KCopper {
    /// Canonical layer name (`F.Cu`, `In1.Cu`, `B.Cu`).
    pub name: String,
    pub thickness_mm: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KDielectric {
    /// `core` or `prepreg` (between copper) / `mask` (surface).
    pub kind: String,
    pub thickness_mm: f64,
    #[serde(default)]
    pub material: String,
    #[serde(default)]
    pub epsilon_r: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KStack {
    /// Copper top to bottom.
    pub copper: Vec<KCopper>,
    /// `dielectrics[i]` between copper i and i + 1.
    pub dielectrics: Vec<KDielectric>,
    #[serde(default)]
    pub top_mask: Option<KDielectric>,
    #[serde(default)]
    pub bottom_mask: Option<KDielectric>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KNetClass {
    pub name: String,
    pub clearance_mm: f64,
    pub track_width_mm: f64,
    pub via_diameter_mm: f64,
    pub via_drill_mm: f64,
    /// Nets whose effective class this is.
    #[serde(default)]
    pub members: Vec<String>,
}

/// Board constraints of the .kicad_pro (`board.design_settings.rules`), mm.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KRules {
    #[serde(default)]
    pub min_clearance: f64,
    #[serde(default)]
    pub min_track_width: f64,
    #[serde(default)]
    pub min_via_diameter: f64,
    #[serde(default)]
    pub min_through_hole_diameter: f64,
    #[serde(default)]
    pub min_hole_to_hole: f64,
    #[serde(default)]
    pub min_hole_clearance: f64,
    #[serde(default)]
    pub min_copper_edge_clearance: f64,
    #[serde(default)]
    pub min_silk_clearance: f64,
    /// Minimum solder-mask web (KiCad `solder_mask_min_width`).
    #[serde(default)]
    pub solder_mask_min_width: f64,
    /// Board pad-to-mask clearance and paste margin.
    #[serde(default)]
    pub pad_to_mask_clearance: f64,
    #[serde(default)]
    pub pad_to_paste_clearance: f64,
    /// KiCad DRC severities of the .kicad_pro (`rule_severities`), e.g. `silk_overlap` -> `ignore`.
    #[serde(default)]
    pub severities: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KDrill {
    /// `circle` or `oval`.
    pub shape: String,
    /// Size in the pad's frame (x, y), mm.
    pub size: Mm,
}

/// Per-layer copper shape of a pad (padstack modes other than "normal").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KPadLayerShape {
    pub shape: String,
    pub size: Mm,
    #[serde(default)]
    pub roundrect_rratio: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KPad {
    pub number: String,
    #[serde(default)]
    pub net: String,
    /// Absolute position (the hole / anchor), mm.
    pub at: Mm,
    /// Absolute orientation, degrees (KiCad's GetOrientation).
    pub orientation: f64,
    /// circle, rect, oval, roundrect, chamfered_rect, trapezoid, custom.
    pub shape: String,
    pub size: Mm,
    #[serde(default)]
    pub roundrect_rratio: f64,
    /// smd, thru_hole, np_thru_hole, connect.
    pub attribute: String,
    /// Layers the pad is on (canonical names).
    pub layers: Vec<String>,
    #[serde(default)]
    pub drill: Option<KDrill>,
    /// Offset of the shape from the anchor (pad frame), mm.
    #[serde(default)]
    pub offset: Mm,
    /// Effective copper polygon on its front copper layer, absolute mm; given for shapes Altium has no pad shape for.
    #[serde(default)]
    pub polygon: Vec<KPoly>,
    /// Anchor shape of a custom pad (circle / rect).
    #[serde(default)]
    pub anchor_shape: String,
    /// Effective solder mask expansion, mm (None: not reported).
    #[serde(default)]
    pub mask_margin_mm: Option<f64>,
    /// Effective solder paste expansion, mm.
    #[serde(default)]
    pub paste_margin_mm: Option<f64>,
    /// normal, front_inner_back, custom.
    #[serde(default)]
    pub padstack_mode: String,
    /// [front, inner, back] shapes when the padstack mode is not normal.
    #[serde(default)]
    pub padstack: Vec<KPadLayerShape>,
}

/// Graphic shape on a layer. Units mm, KiCad frame, absolute positions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KGraphic {
    pub layer: String,
    /// segment, arc, circle, rect, poly, bezier.
    pub kind: String,
    #[serde(default)]
    pub start: Mm,
    #[serde(default)]
    pub end: Mm,
    #[serde(default)]
    pub mid: Mm,
    #[serde(default)]
    pub center: Mm,
    #[serde(default)]
    pub radius: f64,
    /// Polygon / bezier points (polygon: one outline per KPoly).
    #[serde(default)]
    pub polys: Vec<KPoly>,
    /// Rotated rectangle corners (4 points) when the rect is rotated.
    #[serde(default)]
    pub corners: Vec<Mm>,
    pub width: f64,
    #[serde(default)]
    pub filled: bool,
    /// Net of a shape on a copper layer (KiCad lets copper shapes carry a net); empty = none.
    #[serde(default)]
    pub net: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KText {
    pub layer: String,
    pub text: String,
    /// Position (KiCad text anchor per justification), mm.
    pub at: Mm,
    pub rotation: f64,
    /// Text size (height) and stroke thickness, mm.
    pub height: f64,
    #[serde(default)]
    pub width: f64,
    pub thickness: f64,
    #[serde(default)]
    pub mirrored: bool,
    /// reference, value, user.
    #[serde(default)]
    pub role: String,
    #[serde(default = "yes")]
    pub visible: bool,
    /// Bounding box of the drawn text, absolute mm [x1, y1, x2, y2] (KiCad frame).
    #[serde(default)]
    pub bbox: Option<[f64; 4]>,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KFootprint {
    pub reference: String,
    #[serde(default)]
    pub value: String,
    /// `library:footprint`.
    pub lib_id: String,
    pub at: Mm,
    pub rotation: f64,
    /// top / bottom.
    pub side: String,
    /// Schematic path `/sheet-uuid/.../symbol-uuid`.
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub uuid: String,
    #[serde(default)]
    pub sheet_name: String,
    #[serde(default)]
    pub sheet_file: String,
    pub pads: Vec<KPad>,
    #[serde(default)]
    pub graphics: Vec<KGraphic>,
    #[serde(default)]
    pub texts: Vec<KText>,
    #[serde(default)]
    pub dnp: bool,
    /// Net-tie footprint (`net_tie_pad_groups`): its pads may short by design.
    #[serde(default)]
    pub net_tie: bool,
    /// Body height given by the producer (the board crate's `body_height`, so the editor's 3D view and the Altium
    /// body agree), mm; None: the conversion's own rule (`BoardOptions::body_height_*`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_height_mm: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KTrack {
    pub layer: String,
    #[serde(default)]
    pub net: String,
    pub start: Mm,
    pub end: Mm,
    pub width: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KArc {
    pub layer: String,
    #[serde(default)]
    pub net: String,
    pub start: Mm,
    pub mid: Mm,
    pub end: Mm,
    pub width: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KVia {
    #[serde(default)]
    pub net: String,
    pub at: Mm,
    pub diameter: f64,
    pub drill: f64,
    /// Canonical copper layer names of the span.
    pub top_layer: String,
    pub bottom_layer: String,
    /// through, blind, buried, micro.
    #[serde(default)]
    pub via_type: String,
}

/// Rule-area restrictions: `true` = not allowed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KKeepout {
    pub tracks: bool,
    pub vias: bool,
    pub pads: bool,
    pub pour: bool,
    pub footprints: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KZone {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub net: String,
    pub layers: Vec<String>,
    #[serde(default)]
    pub priority: u32,
    pub outline: Vec<KPoly>,
    /// Filled copper per layer.
    #[serde(default)]
    pub fills: BTreeMap<String, Vec<KPoly>>,
    #[serde(default)]
    pub keepout: Option<KKeepout>,
    /// Reference of the footprint that owns the zone.
    #[serde(default)]
    pub footprint: Option<String>,
    #[serde(default)]
    pub min_thickness_mm: f64,
}

/// The board as KiCad holds it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KicadBoard {
    #[serde(default)]
    pub schema: String,
    #[serde(default)]
    pub name: String,
    pub stack: KStack,
    /// User names of layers (`User.1` -> `Stiffener`).
    #[serde(default)]
    pub layer_user_names: BTreeMap<String, String>,
    /// Board outline polygons from Edge.Cuts; holes are cut-outs.
    pub outline: Vec<KPoly>,
    /// The outer contour of the largest outline polygon as KiCad draws it (lines and arcs, in order), when the
    /// producer has it: the Altium board outline then carries KiCad's arcs as arc vertices instead of the chords of
    /// `outline` (a tessellation differs from pcbnew's in vertex count and area). Empty: `outline` is written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outline_edges: Vec<KEdge>,
    pub nets: Vec<String>,
    #[serde(default)]
    pub net_classes: Vec<KNetClass>,
    #[serde(default)]
    pub rules: KRules,
    pub footprints: Vec<KFootprint>,
    #[serde(default)]
    pub tracks: Vec<KTrack>,
    #[serde(default)]
    pub arcs: Vec<KArc>,
    #[serde(default)]
    pub vias: Vec<KVia>,
    #[serde(default)]
    pub zones: Vec<KZone>,
    #[serde(default)]
    pub graphics: Vec<KGraphic>,
    #[serde(default)]
    pub texts: Vec<KText>,
    #[serde(default)]
    pub tenting: [bool; 2],
    /// KiCad items or attributes the producer of this structure did not carry, by kind (e.g. `PCB_DIM_ALIGNED`,
    /// `locked flag`): reported as warnings so that nothing is dropped silently.
    #[serde(default)]
    pub skipped: BTreeMap<String, usize>,
}

/// Options of the board conversion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoardOptions {
    /// Absolute Altium position of the outline's lower-left corner (= the board origin), mil.
    pub origin_mil: [f64; 2],
    /// Schematic links per KiCad footprint path (filled by the schematic conversion); a footprint without an entry
    /// gets SOURCEDESIGNATOR = its reference and empty ids.
    #[serde(default)]
    pub links: HashMap<String, SourceLink>,
    /// Component body height rule: height = clamp(factor * shorter side of the body outline, min, max), mm.
    pub body_height_factor: f64,
    pub body_height_min_mm: f64,
    pub body_height_max_mm: f64,
    /// Maximum track width of the Width rules (KiCad has no maximum), mm.
    pub max_track_width_mm: f64,
    /// Altium DRC violation limit written to the board (None = Altium's 500).
    #[serde(default)]
    pub drc_max_violations: Option<u32>,
}

impl Default for BoardOptions {
    fn default() -> Self {
        BoardOptions {
            origin_mil: [1000.0, 1000.0],
            links: HashMap::new(),
            body_height_factor: 0.3,
            body_height_min_mm: 0.2,
            body_height_max_mm: 2.0,
            max_track_width_mm: 10.0,
            drc_max_violations: Some(100_000),
        }
    }
}

/// Result of the conversion.
#[derive(Clone, Debug)]
pub struct BoardConversion {
    pub board: Board,
    pub warnings: Vec<Warning>,
    /// KiCad layer name -> Altium layer used.
    pub layer_map: BTreeMap<String, Layer>,
}

/// Mechanical layer for component bodies.
pub const BODY_MECH: u8 = 13;

/// Order in which KiCad's non-copper, non-mapped layers get mechanical numbers.
const MECH_ORDER: &[&str] = &[
    "Dwgs.User",
    "Cmts.User",
    "Eco1.User",
    "Eco2.User",
    "F.Fab",
    "B.Fab",
    "F.CrtYd",
    "B.CrtYd",
    "F.Adhes",
    "B.Adhes",
    "Margin",
    "User.1",
    "User.2",
    "User.3",
    "User.4",
    "User.5",
    "User.6",
    "User.7",
    "User.8",
    "User.9",
];

struct Conv<'a> {
    k: &'a KicadBoard,
    opt: &'a BoardOptions,
    x0: f64,
    y1: f64,
    ox: Coord,
    oy: Coord,
    layers: BTreeMap<String, Layer>,
    warnings: Vec<Warning>,
    counts: BTreeMap<String, usize>,
    /// KiCad net name -> name written to Altium (Latin-1, no record separator, unique).
    nets: HashMap<String, String>,
    /// KiCad net class name -> Altium class name.
    classes: HashMap<String, String>,
}

/// A name Altium's ASCII form can hold and that stays distinct: `|` -> `/`, line breaks and other control characters
/// -> space, characters outside Latin-1 -> `_U<hex>_` (Altium PCB net / class / designator fields have no wide-string
/// companion, so such characters would all become `?` and different names could merge).
fn latin1_name(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '|' => out.push('/'),
            c if c.is_control() => out.push(' '),
            c if (c as u32) > 0xFF => out.push_str(&format!("_U{:04X}_", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Text for a free-text field: `|` -> `/`, line breaks -> ` / `, other control characters -> space. Characters outside
/// Latin-1 are kept (text records carry them in `WIDESTRING`).
fn clean_text(s: &str) -> String {
    let joined = s
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .replace('\n', " / ");
    joined
        .chars()
        .map(|c| match c {
            '|' => '/',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect()
}

/// Map names to unique written names (`latin1_name`, then `_2`, `_3`... on a collision).
fn unique_names<'s>(names: impl Iterator<Item = &'s String>) -> (HashMap<String, String>, usize) {
    let mut map = HashMap::new();
    let mut taken = std::collections::HashSet::new();
    let mut changed = 0;
    let names: Vec<&String> = names.collect();
    // names that need no change keep them; they are reserved first
    for n in &names {
        if latin1_name(n) == **n && taken.insert((*n).clone()) {
            map.insert((*n).clone(), (*n).clone());
        }
    }
    for n in &names {
        if map.contains_key(*n) {
            continue;
        }
        let base = latin1_name(n);
        let mut cand = base.clone();
        let mut k = 2;
        while !taken.insert(cand.clone()) {
            cand = format!("{base}_{k}");
            k += 1;
        }
        changed += 1;
        map.insert((*n).clone(), cand);
    }
    (map, changed)
}

impl<'a> Conv<'a> {
    /// Altium name of a KiCad net (None for the unconnected net "").
    fn net(&self, n: &str) -> Option<String> {
        if n.is_empty() {
            None
        } else {
            Some(self.nets.get(n).cloned().unwrap_or_else(|| latin1_name(n)))
        }
    }

    /// A name field (designator, footprint, layer / zone / rule-area name): see [`latin1_name`]; counted when changed.
    fn name(&mut self, s: &str) -> String {
        let out = latin1_name(s);
        if out != s {
            self.note("names with '|', control characters or characters outside Latin-1 (rewritten: '|' -> '/', non-Latin-1 -> _U<hex>_)");
        }
        out
    }

    /// Dot of a zero-length segment: Altium 24 drops zero-length tracks on load (measured on the RX32 arm of 2026-11-15 (a removed design): 10 of 10
    /// lost), so KiCad's round-capped dot becomes a full circle of the same outer diameter.
    fn dot(&mut self, layer: Layer, net: Option<String>, at: Mm, width_mm: f64) -> Arc {
        self.note("zero-length segments (written as dots: full-circle arcs of the same diameter; Altium drops zero-length tracks)");
        let w = self.len(width_mm).max(2);
        Arc {
            layer,
            net,
            center: self.pt(at),
            radius: (w / 4).max(1),
            start_angle: 0.0,
            end_angle: 360.0,
            width: w / 2,
            keepout: None,
        }
    }

    fn pt(&self, p: Mm) -> Point {
        Point::new(
            self.ox + mm_to_coord(p[0] - self.x0),
            self.oy + mm_to_coord(self.y1 - p[1]),
        )
    }

    /// KiCad mm -> Altium frame as f64 Coord (for geometry that is computed before rounding).
    fn ptf(&self, p: Mm) -> (f64, f64) {
        (
            self.ox as f64 + (p[0] - self.x0) * 1.0e6 * 50.0 / 127.0,
            self.oy as f64 + (self.y1 - p[1]) * 1.0e6 * 50.0 / 127.0,
        )
    }

    fn len(&self, mm: f64) -> Coord {
        mm_to_coord(mm)
    }

    fn note(&mut self, what: &str) {
        *self.counts.entry(what.to_string()).or_insert(0) += 1;
    }

    fn layer(&self, name: &str) -> Option<Layer> {
        self.layers.get(name).copied()
    }

    /// Points in the Altium frame with repeated consecutive points (and a repeated closing point) removed.
    fn ring(&self, pts: &[Mm]) -> Vec<Point> {
        let mut v: Vec<Point> = Vec::with_capacity(pts.len());
        for q in pts {
            let p = self.pt(*q);
            if v.last() != Some(&p) {
                v.push(p);
            }
        }
        while v.len() > 1 && v.first() == v.last() {
            v.pop();
        }
        v
    }

    /// A filled shape; None (counted under `what`) when its outer contour has fewer than 3 distinct points. Holes with
    /// fewer than 3 distinct points are dropped (counted).
    fn shape(&mut self, p: &KPoly, what: &str) -> Option<Shape> {
        let outer = self.ring(&p.outer);
        if outer.len() < 3 {
            self.note(&format!(
                "{what} with fewer than 3 distinct points (not written)"
            ));
            return None;
        }
        let mut holes = Vec::new();
        for h in &p.holes {
            let r = self.ring(h);
            if r.len() < 3 {
                self.note(&format!(
                    "holes of {what} with fewer than 3 distinct points (not written)"
                ));
            } else {
                holes.push(r);
            }
        }
        Some(Shape::from_points(&outer, holes))
    }
}

/// KiCad's own nets of pins that connect to nothing: named `unconnected-(...)` by KiCad, used by at most one pad and
/// by no track, arc, via, zone or copper shape. Altium's schematic netlist leaves single-pin nets out
/// (`NetlistSinglePinNets=0`), so a board that keeps them makes Altium's Import Changes propose removing every one
/// (measured on the RX32 board-v2 export, 2026-11-15: "Remove Nets (1227)").
pub fn unconnected_single_pad_nets(k: &KicadBoard) -> std::collections::BTreeSet<String> {
    let mut pads: HashMap<&str, usize> = HashMap::new();
    for f in &k.footprints {
        for p in &f.pads {
            if !p.net.is_empty() {
                *pads.entry(p.net.as_str()).or_default() += 1;
            }
        }
    }
    let mut other: std::collections::HashSet<&str> = std::collections::HashSet::new();
    other.extend(k.tracks.iter().map(|t| t.net.as_str()));
    other.extend(k.arcs.iter().map(|t| t.net.as_str()));
    other.extend(k.vias.iter().map(|t| t.net.as_str()));
    other.extend(k.zones.iter().map(|t| t.net.as_str()));
    other.extend(k.graphics.iter().map(|t| t.net.as_str()));
    for f in &k.footprints {
        other.extend(f.graphics.iter().map(|g| g.net.as_str()));
    }
    k.nets
        .iter()
        .filter(|n| {
            n.starts_with("unconnected-(")
                && pads.get(n.as_str()).copied().unwrap_or(0) <= 1
                && !other.contains(n.as_str())
        })
        .cloned()
        .collect()
}

/// Write the pads of [`unconnected_single_pad_nets`] without a net and drop those nets (also from the net classes'
/// member lists, where KiCad's Default class names them); returns how many.
pub fn drop_unconnected_single_pad_nets(k: &mut KicadBoard) -> usize {
    let drop = unconnected_single_pad_nets(k);
    if drop.is_empty() {
        return 0;
    }
    for f in &mut k.footprints {
        for p in &mut f.pads {
            if drop.contains(&p.net) {
                p.net.clear();
            }
        }
    }
    for c in &mut k.net_classes {
        c.members.retain(|m| !drop.contains(m));
    }
    k.nets.retain(|n| !drop.contains(n));
    drop.len()
}

/// Convert a KiCad board to the Altium model.
pub fn convert_board(k: &KicadBoard, opt: &BoardOptions) -> Result<BoardConversion, WriteError> {
    if !k.schema.is_empty() && k.schema != KICAD_BOARD_SCHEMA {
        return Err(WriteError::new(
            "KiCad board",
            format!("schema {:?}, expected {KICAD_BOARD_SCHEMA}", k.schema),
        ));
    }
    let outer: Vec<&Mm> = k.outline.iter().flat_map(|p| p.outer.iter()).collect();
    if outer.is_empty() {
        return Err(WriteError::new(
            "KiCad board outline",
            "no Edge.Cuts outline polygon",
        ));
    }
    let x0 = outer.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let y1 = outer.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let mut c = Conv {
        k,
        opt,
        x0,
        y1,
        ox: mil_to_coord(opt.origin_mil[0]),
        oy: mil_to_coord(opt.origin_mil[1]),
        layers: BTreeMap::new(),
        warnings: Vec::new(),
        counts: BTreeMap::new(),
        nets: HashMap::new(),
        classes: HashMap::new(),
    };
    for (kind, n) in &k.skipped {
        if *n > 0 {
            c.warnings.push(Warning::new(
                "KiCad board",
                format!("{n} {kind} not carried by the KiCad input (not written)"),
            ));
        }
    }
    let (net_map, renamed) = unique_names(k.nets.iter().filter(|n| !n.is_empty()));
    if renamed > 0 {
        c.warnings.push(Warning::new(
            "KiCad board nets",
            format!("{renamed} net names with '|', control characters or characters outside Latin-1 renamed (non-Latin-1 -> _U<hex>_; Altium PCB net names have no wide form)"),
        ));
    }
    c.nets = net_map;
    let (class_map, renamed) = unique_names(k.net_classes.iter().map(|n| &n.name));
    if renamed > 0 {
        c.warnings.push(Warning::new(
            "KiCad net classes",
            format!("{renamed} class names renamed (as net names)"),
        ));
    }
    c.classes = class_map;
    let mut b = Board {
        origin: Point::new(c.ox, c.oy),
        drc_max_violations: opt.drc_max_violations,
        ..Default::default()
    };

    // ---- stack and layers
    let n = k.stack.copper.len();
    if n < 2 {
        return Err(WriteError::new(
            "KiCad layer stack",
            format!("{n} copper layers"),
        ));
    }
    for (i, cu) in k.stack.copper.iter().enumerate() {
        b.stack.copper.push(CopperLayer {
            name: cu.name.clone(),
            thickness: c.len(cu.thickness_mm),
        });
        let l = if i == 0 {
            Layer::Top
        } else if i == n - 1 {
            Layer::Bottom
        } else {
            Layer::Mid(i as u8)
        };
        c.layers.insert(cu.name.clone(), l);
    }
    let diel = |d: &KDielectric, kind: u8| Dielectric {
        kind,
        thickness: mm_to_coord(d.thickness_mm),
        dk: d.epsilon_r,
        material: d.material.clone(),
    };
    if k.stack.dielectrics.len() != n - 1 {
        return Err(WriteError::new(
            "KiCad layer stack",
            format!(
                "{} dielectrics between {n} copper layers",
                k.stack.dielectrics.len()
            ),
        ));
    }
    for d in &k.stack.dielectrics {
        let kind = match d.kind.as_str() {
            "core" => 0,
            "prepreg" => 1,
            other => {
                c.warnings.push(Warning::new(
                    "KiCad layer stack",
                    format!("dielectric type {other:?} written as core"),
                ));
                0
            }
        };
        b.stack.dielectrics.push(diel(d, kind));
    }
    b.stack.top_surface = k.stack.top_mask.as_ref().map(|d| diel(d, 3));
    b.stack.bottom_surface = k.stack.bottom_mask.as_ref().map(|d| diel(d, 3));
    for (kl, al) in [
        ("F.SilkS", Layer::TopOverlay),
        ("B.SilkS", Layer::BottomOverlay),
        ("F.Mask", Layer::TopSolder),
        ("B.Mask", Layer::BottomSolder),
        ("F.Paste", Layer::TopPaste),
        ("B.Paste", Layer::BottomPaste),
    ] {
        c.layers.insert(kl.to_string(), al);
    }
    // mechanical layers for every other layer in use
    let mut used: Vec<String> = Vec::new();
    {
        let mut add = |l: &str| {
            if !used.iter().any(|u| u == l) {
                used.push(l.to_string());
            }
        };
        for g in &k.graphics {
            add(&g.layer);
        }
        for t in &k.texts {
            add(&t.layer);
        }
        for f in &k.footprints {
            for g in &f.graphics {
                add(&g.layer);
            }
            for t in &f.texts {
                add(&t.layer);
            }
        }
    }
    let mut mech: Vec<String> = used
        .iter()
        .filter(|l| !c.layers.contains_key(*l) && l.as_str() != "Edge.Cuts")
        .cloned()
        .collect();
    mech.sort_by_key(|l| {
        (
            MECH_ORDER.iter().position(|m| m == l).unwrap_or(usize::MAX),
            l.clone(),
        )
    });
    let mut numbers = (1u8..=16).filter(|n| *n != BODY_MECH);
    let mut overflow: Option<u8> = None;
    for l in &mech {
        let name = k
            .layer_user_names
            .get(l)
            .filter(|s| !s.is_empty())
            .cloned()
            .map(|s| latin1_name(&s))
            .unwrap_or_else(|| latin1_name(l));
        match numbers.next() {
            Some(num) => {
                b.mechanical_layers
                    .push(MechanicalLayer { number: num, name });
                c.layers.insert(l.clone(), Layer::Mechanical(num));
                if num == 16 {
                    overflow = Some(16);
                }
            }
            None => {
                let num = overflow.unwrap_or(16);
                c.warnings.push(Warning::new(
                    format!("KiCad layer {l}"),
                    format!("more than 15 mechanical layers in use: shares Mechanical {num}"),
                ));
                c.layers.insert(l.clone(), Layer::Mechanical(num));
            }
        }
    }
    b.mechanical_layers.push(MechanicalLayer {
        number: BODY_MECH,
        name: "Component bodies".into(),
    });
    b.mechanical_layers.sort_by_key(|m| m.number);

    // ---- outline and cut-outs
    let mut polys: Vec<&KPoly> = k.outline.iter().collect();
    polys.sort_by(|a, b| {
        let aa = geom::signed_area(&a.outer.iter().map(|p| (p[0], p[1])).collect::<Vec<_>>()).abs();
        let ba = geom::signed_area(&b.outer.iter().map(|p| (p[0], p[1])).collect::<Vec<_>>()).abs();
        ba.partial_cmp(&aa).unwrap_or(std::cmp::Ordering::Equal)
    });
    let main = polys[0];
    let ring = c.ring(&main.outer);
    if ring.len() < 3 {
        return Err(WriteError::new(
            "KiCad board outline",
            format!(
                "the largest outline polygon has {} distinct points; need at least 3",
                ring.len()
            ),
        ));
    }
    b.outline = match exact_outline(&c, &k.outline_edges, &ring) {
        Some(vs) => vs,
        None => ring.into_iter().map(|p| Vertex { p, arc: None }).collect(),
    };
    for h in &main.holes {
        let ring = c.ring(h);
        if ring.len() < 3 {
            c.note("board cut-outs with fewer than 3 distinct points (not written)");
            continue;
        }
        b.cutouts.push(Shape::from_points(&ring, vec![]));
    }
    if polys.len() > 1 {
        c.warnings.push(Warning::new(
            "KiCad board outline",
            format!("{} separate outline polygons; Altium keeps one board shape: the largest is the outline, the others are not written", polys.len()),
        ));
    }

    // ---- nets, classes, rules
    let mut seen_nets = std::collections::HashSet::new();
    for nm in &k.nets {
        if !nm.is_empty() && seen_nets.insert(nm.as_str()) {
            b.nets.push(Net {
                name: c.net(nm).unwrap_or_default(),
            });
        } else if !nm.is_empty() {
            c.note("duplicate entries in the KiCad net list (written once)");
        }
    }
    rules(&mut c, &mut b);

    // ---- footprints
    let mut comp_of: HashMap<&str, usize> = HashMap::new();
    for (fi, f) in k.footprints.iter().enumerate() {
        let comp = footprint(&mut c, f)?;
        comp_of.entry(f.reference.as_str()).or_insert(fi);
        b.components.push(comp);
    }

    // ---- tracks, arcs, vias
    for (i, t) in k.tracks.iter().enumerate() {
        let l = c.layer(&t.layer).filter(|l| l.is_signal()).ok_or_else(|| {
            WriteError::new(
                format!("KiCad track #{i}"),
                format!("layer {:?} is not a copper layer of the stack", t.layer),
            )
        })?;
        let (s, mut e) = (c.pt(t.start), c.pt(t.end));
        if s == e {
            // Altium 24 drops a zero-length track on load (see `Conv::dot`). A KiCad track stays a track: its end
            // moves one Altium unit (0.0001 mil = 2.54 nm) along +x, so the copper, net, layer and the track count
            // are KiCad's and the routed length is 2.54 nm. A circle dot would be an arc and change both counts
            // (measured on StickHub 2026-11-29: two KiCad tracks became two Altium arcs)
            c.note("zero-length tracks (written one Altium unit long, 0.0001 mil: Altium drops zero-length tracks)");
            e = Point::new(e.x + 1, e.y);
        }
        b.free.tracks.push(Track {
            layer: l,
            net: c.net(&t.net),
            start: s,
            end: e,
            width: c.len(t.width),
            keepout: None,
        });
    }
    for (i, a) in k.arcs.iter().enumerate() {
        let obj = format!("KiCad arc #{i}");
        let l = c.layer(&a.layer).filter(|l| l.is_signal()).ok_or_else(|| {
            WriteError::new(&obj, format!("layer {:?} is not a copper layer", a.layer))
        })?;
        match arc_from(&c, a.start, a.mid, a.end) {
            Some((center, r, sa, ea)) => b.free.arcs.push(Arc {
                layer: l,
                net: c.net(&a.net),
                center,
                radius: r,
                start_angle: sa,
                end_angle: ea,
                width: c.len(a.width),
                keepout: None,
            }),
            None if c.pt(a.start) == c.pt(a.end) => {
                let net = c.net(&a.net);
                let dot = c.dot(l, net, a.start, a.width);
                b.free.arcs.push(dot);
            }
            None => {
                c.warnings
                    .push(Warning::new(&obj, "collinear arc written as a track"));
                b.free.tracks.push(Track {
                    layer: l,
                    net: c.net(&a.net),
                    start: c.pt(a.start),
                    end: c.pt(a.end),
                    width: c.len(a.width),
                    keepout: None,
                });
            }
        }
    }
    for (i, v) in k.vias.iter().enumerate() {
        let obj = format!("KiCad via #{i}");
        let s = c.layer(&v.top_layer).filter(|l| l.is_signal());
        let e = c.layer(&v.bottom_layer).filter(|l| l.is_signal());
        let (Some(s), Some(e)) = (s, e) else {
            return Err(WriteError::new(
                obj,
                format!("span {}-{} not in the stack", v.top_layer, v.bottom_layer),
            ));
        };
        let (s, e) = if s.v6() <= e.v6() { (s, e) } else { (e, s) };
        b.free.vias.push(Via {
            net: c.net(&v.net),
            position: c.pt(v.at),
            diameter: c.len(v.diameter),
            hole: c.len(v.drill),
            start_layer: s,
            end_layer: e,
            tented_top: k.tenting[0],
            tented_bottom: k.tenting[1],
        });
    }

    // ---- zones
    let mut order: Vec<(usize, &KZone)> = k.zones.iter().enumerate().collect();
    // Altium pours lower POURINDEX first; KiCad fills higher priority first
    order.sort_by_key(|(i, z)| (std::cmp::Reverse(z.priority), *i));
    let mut pour_rank = 0u32;
    let mut rooms = Rooms::default();
    for (zi, z) in order {
        let obj = format!("KiCad zone #{zi} {:?}", z.name);
        if let Some(ko) = &z.keepout {
            let mut bits = 0u8;
            if ko.vias {
                bits |= keepout::VIA;
            }
            if ko.tracks {
                bits |= keepout::TRACK;
            }
            if ko.pour {
                bits |= keepout::COPPER;
            }
            if ko.pads {
                bits |= keepout::SMD_PAD | keepout::TH_PAD;
            }
            if ko.footprints {
                if z.footprint.is_some() {
                    c.note("rule areas of footprints that forbid footprints (no Altium keep-out bit; written without it)");
                } else {
                    // Altium's analogue of KiCad's "footprints not allowed": a room that keeps every component of
                    // that side outside (Room Definition rule, confinement "Keep Objects Outside")
                    room_rules(&mut c, &mut b, z, &mut rooms);
                }
            }
            if bits == 0 {
                if ko.footprints && z.footprint.is_none() {
                    c.note("rule areas that forbid footprints only (written as rooms, no keep-out region)");
                } else {
                    c.note("rule areas with no copper restriction (not written)");
                }
                continue;
            }
            let owner = z
                .footprint
                .as_ref()
                .and_then(|r| comp_of.get(r.as_str()).copied());
            for ln in &z.layers {
                let Some(l) = c.layer(ln).filter(|l| l.is_signal()) else {
                    c.note("rule-area layers that are not copper (not written)");
                    continue;
                };
                let zname = c.name(&z.name);
                for p in &z.outline {
                    let Some(shape) = c.shape(p, "rule-area outlines") else {
                        continue;
                    };
                    let region = Region {
                        layer: l,
                        net: None,
                        kind: RegionKind::Copper,
                        shape,
                        keepout: Some(bits),
                        name: zname.clone(),
                    };
                    match owner {
                        Some(ci) => b.components[ci].primitives.regions.push(region),
                        None => b.free.regions.push(region),
                    }
                }
            }
            continue;
        }
        if z.outline.is_empty() {
            c.warnings
                .push(Warning::new(&obj, "zone without outline not written"));
            continue;
        }
        let net = c.net(&z.net);
        let base = c.name(if z.name.is_empty() {
            if z.net.is_empty() { "NoNet" } else { &z.net }
        } else {
            &z.name
        });
        for ln in &z.layers {
            let Some(l) = c.layer(ln).filter(|l| l.is_signal()) else {
                c.warnings.push(Warning::new(
                    &obj,
                    format!("zone on non-copper layer {ln} not written"),
                ));
                continue;
            };
            // one Altium polygon per outline polygon of the zone; each fill island goes to the outline that holds it
            let outlines: Vec<(Vec<Point>, &KPoly)> = z
                .outline
                .iter()
                .map(|p| (c.ring(&p.outer), p))
                .filter(|(r, _)| r.len() >= 3)
                .collect();
            if outlines.len() < z.outline.len() {
                c.note("zone outline polygons with fewer than 3 distinct points (not written)");
            }
            if outlines.is_empty() {
                continue;
            }
            if outlines.len() > 1 {
                c.note("zones with several outline polygons (one Altium polygon each)");
            }
            let fills = z.fills.get(ln).cloned().unwrap_or_default();
            if fills.is_empty() {
                c.note("zone layers with no filled copper (written as unpoured polygons)");
            }
            let mut poured: Vec<Vec<Shape>> = vec![Vec::new(); outlines.len()];
            for f in &fills {
                let Some(s) = c.shape(f, "zone fill islands") else {
                    continue;
                };
                let probe = s.outer[0].p;
                let k = outlines
                    .iter()
                    .position(|(r, _)| geom::point_in_ring(probe, r))
                    .unwrap_or(0);
                poured[k].push(s);
            }
            for (k, ((ring, src), pour)) in outlines.iter().zip(poured).enumerate() {
                let name = if outlines.len() > 1 {
                    format!("{base}_{ln}_{}", k + 1)
                } else {
                    format!("{base}_{ln}")
                };
                // holes of the zone outline: polygon cut-outs, so that a repour in Altium leaves them empty
                for h in &src.holes {
                    let hr = c.ring(h);
                    if hr.len() < 3 {
                        continue;
                    }
                    c.note(
                        "zone outline holes (written as polygon cut-out regions on the zone layer)",
                    );
                    b.free.regions.push(Region {
                        layer: l,
                        net: None,
                        kind: RegionKind::PolygonCutout,
                        shape: Shape::from_points(&hr, vec![]),
                        keepout: None,
                        name: format!("{name}_cutout"),
                    });
                }
                b.polygons.push(Polygon {
                    name,
                    layer: l,
                    net: net.clone(),
                    outline: ring.iter().map(|p| Vertex { p: *p, arc: None }).collect(),
                    pour_over: true,
                    remove_dead: false,
                    grid: mil_to_coord(1.0),
                    track_width: c.len(if z.min_thickness_mm > 0.0 {
                        z.min_thickness_mm
                    } else {
                        0.1
                    }),
                    min_prim_length: mil_to_coord(1.0),
                    pour_index: pour_rank,
                    poured: pour,
                });
                pour_rank += 1;
            }
        }
    }

    // ---- board graphics and text
    let mut prims = Primitives::default();
    for g in &k.graphics {
        if g.layer == "Edge.Cuts" {
            continue; // the outline polygon carries Edge.Cuts
        }
        graphic(&mut c, g, &mut prims, None);
    }
    for t in &k.texts {
        if let Some(tx) = text(&mut c, t, TextRole::Free, false) {
            prims.texts.push(tx);
        }
    }
    b.free.tracks.extend(prims.tracks);
    b.free.arcs.extend(prims.arcs);
    b.free.regions.extend(prims.regions);
    b.free.texts.extend(prims.texts);

    // nets used by copper but missing from the KiCad net list: add them rather than fail in the writer
    let mut known: std::collections::HashSet<String> =
        b.nets.iter().map(|n| n.name.clone()).collect();
    let mut missing: Vec<String> = Vec::new();
    {
        let mut see = |n: &Option<String>| {
            if let Some(n) = n
                && !known.contains(n)
            {
                known.insert(n.clone());
                missing.push(n.clone());
            }
        };
        for p in std::iter::once(&b.free).chain(b.components.iter().map(|c| &c.primitives)) {
            p.pads.iter().for_each(|x| see(&x.net));
            p.tracks.iter().for_each(|x| see(&x.net));
            p.arcs.iter().for_each(|x| see(&x.net));
            p.vias.iter().for_each(|x| see(&x.net));
            p.regions.iter().for_each(|x| see(&x.net));
        }
        b.polygons.iter().for_each(|x| see(&x.net));
    }
    if !missing.is_empty() {
        c.warnings.push(Warning::new(
            "KiCad board nets",
            format!(
                "{} nets used by copper but absent from the net list were added: {:?}",
                missing.len(),
                missing.iter().take(5).collect::<Vec<_>>()
            ),
        ));
        b.nets.extend(missing.into_iter().map(|name| Net { name }));
    }

    let mut warnings = c.warnings;
    for (what, n) in c.counts {
        warnings.push(Warning::new("KiCad board", format!("{n} {what}")));
    }
    Ok(BoardConversion {
        board: b,
        warnings,
        layer_map: c.layers,
    })
}

/// The board outline from KiCad's own edges (see [`KicadBoard::outline_edges`]): each arc edge becomes an arc
/// vertex (Altium reads its direction from the end of the arc the vertex lies on: native AD24 contours hold both
/// forms), each line a line vertex. None (the chords are written) when there are fewer than 3 edges, an edge
/// start is not within 0.02 mm of a vertex of the tessellated ring (the edges belong to another polygon), or fewer than 3 distinct
/// vertices remain.
fn exact_outline(c: &Conv, edges: &[KEdge], ring: &[Point]) -> Option<Vec<Vertex>> {
    if edges.len() < 3 {
        return None;
    }
    // KiCad joins edge ends closer than its chaining epsilon (0.02 mm), so a start may sit that far from the
    // ring vertex the chain kept
    let eps = mm_to_coord(0.02) as f64;
    let mut out: Vec<Vertex> = Vec::with_capacity(edges.len());
    for (i, e) in edges.iter().enumerate() {
        let p = c.pt(e.start);
        let near = |q: &Point| ((q.x - p.x) as f64).hypot((q.y - p.y) as f64) <= eps;
        if !ring.iter().any(near) {
            return None;
        }
        let next = edges[(i + 1) % edges.len()].start;
        if c.pt(next) == p {
            continue; // a zero-length edge
        }
        let arc = e.mid.and_then(|m| arc_from(c, e.start, m, next)).map(
            |(center, radius, start_angle, end_angle)| ArcEdge {
                center,
                radius,
                start_angle,
                end_angle,
            },
        );
        out.push(Vertex { p, arc });
    }
    (out.len() >= 3).then_some(out)
}

fn arc_from(c: &Conv, s: Mm, m: Mm, e: Mm) -> Option<(Point, Coord, f64, f64)> {
    let (cx, cy, r, sa, ea) = geom::arc_ccw(c.ptf(s), c.ptf(m), c.ptf(e))?;
    if r > 1.0e9 {
        return None;
    }
    Some((
        Point::new(cx.round() as Coord, cy.round() as Coord),
        r.round() as Coord,
        sa,
        ea,
    ))
}

/// Names and priorities of the rooms written so far (Altium rule names are unique per kind).
#[derive(Default)]
struct Rooms {
    names: std::collections::HashSet<String>,
    priority: u32,
}

/// A KiCad rule area that forbids footprints, as Altium Room Definition rules with "Keep Objects Outside" for
/// the components of that side (scope `OnTopLayer` / `OnBottomLayer`): one room per board side the area covers
/// (`F.Cu` top, `B.Cu` bottom; KiCad places footprints on those two layers only). The room is a board-level rule with its own outline; holes of the area
/// have no room form (noted). Record form: the room rules of Altium's own example `MiniPC.PcbDoc` (AD24).
fn room_rules(c: &mut Conv, b: &mut Board, z: &KZone, rooms: &mut Rooms) {
    let sides: Vec<(&str, &str)> = [("F.Cu", "TOP"), ("B.Cu", "BOTTOM")]
        .into_iter()
        .filter(|(k, _)| z.layers.iter().any(|l| l == k))
        .collect();
    if sides.is_empty() {
        c.note("rule areas that forbid footprints on inner layers only (no room: footprints sit on F.Cu / B.Cu)");
        return;
    }
    let base = {
        let n = c.name(&z.name).replace(['\'', ' '], "_");
        if n.is_empty() {
            "RuleArea".to_string()
        } else {
            n
        }
    };
    for (oi, p) in z.outline.iter().enumerate() {
        let Some(shape) = c.shape(p, "room outlines") else {
            continue;
        };
        if !p.holes.is_empty() {
            c.note("holes of rule areas that forbid footprints (a room has no holes; outer outline kept)");
        }
        for (side, layer) in &sides {
            let mut name = format!("Room_{base}");
            if z.outline.len() > 1 {
                name.push_str(&format!("_{}", oi + 1));
            }
            if sides.len() > 1 {
                name.push_str(if *side == "F.Cu" { "_Top" } else { "_Bottom" });
            }
            let mut unique = name.clone();
            let mut k = 2;
            while !rooms.names.insert(unique.clone()) {
                unique = format!("{name}_{k}");
                k += 1;
            }
            rooms.priority += 1;
            let mut fields: Vec<(String, String)> = vec![
                ("SELECTION".into(), "FALSE".into()),
                ("LAYER".into(), (*layer).into()),
                ("LOCKED".into(), "FALSE".into()),
                ("POLYGONOUTLINE".into(), "FALSE".into()),
                ("USERROUTED".into(), "TRUE".into()),
                ("KEEPOUT".into(), "FALSE".into()),
                ("UNIONINDEX".into(), "0".into()),
                ("DEFINEDBYLOGICALDOCUMENT".into(), "FALSE".into()),
            ];
            let zero = crate::units::fmt_altium_float(0.0);
            let pts: Vec<Point> = shape
                .outer
                .iter()
                .map(|v| v.p)
                .chain(shape.outer.first().map(|v| v.p))
                .collect();
            for (i, q) in pts.iter().enumerate() {
                fields.push((format!("KIND{i}"), "0".into()));
                fields.push((format!("VX{i}"), crate::units::fmt_mil(q.x)));
                fields.push((format!("VY{i}"), crate::units::fmt_mil(q.y)));
                fields.push((format!("CX{i}"), "0mil".into()));
                fields.push((format!("CY{i}"), "0mil".into()));
                fields.push((format!("SA{i}"), zero.clone()));
                fields.push((format!("EA{i}"), zero.clone()));
                fields.push((format!("R{i}"), "0mil".into()));
            }
            fields.push(("CONFINEMENTSTYLE".into(), "ConfineOut".into()));
            fields.push(("FORMATCOPY".into(), "FALSE".into()));
            fields.push(("LOCKCOMPONENTS".into(), "FALSE".into()));
            b.rules.push(Rule::Other {
                kind: "RoomDefinition".into(),
                name: unique,
                // measured (RX32 board, 2026-11-15): with scope `All` Altium's DRC flagged the bottom antennas and
                // their match parts in top rooms (the room's LAYER does not limit "Keep Objects Outside"); the scope
                // names the side's components
                scope1: if *side == "F.Cu" {
                    "OnTopLayer"
                } else {
                    "OnBottomLayer"
                }
                .into(),
                scope2: "All".into(),
                priority: rooms.priority,
                fields,
                enabled: true,
            });
            c.note("rooms written for rule areas that forbid footprints (Keep Objects Outside, every component)");
        }
    }
}

fn rules(c: &mut Conv, b: &mut Board) {
    let k = c.k;
    let r = &k.rules;
    let default = k.net_classes.iter().find(|n| n.name == "Default");
    let mut prio_clear = 1u32;
    let mut prio_width = 1u32;
    let mut prio_via = 1u32;
    let max_w = mm_to_coord(c.opt.max_track_width_mm);
    let largest_via = k.vias.iter().map(|v| v.diameter).fold(0.0, f64::max);
    let largest_drill = k.vias.iter().map(|v| v.drill).fold(0.0, f64::max);
    // KiCad has a minimum hole size and no maximum: Altium's HoleSize maximum is the largest hole on the board
    let largest_hole = k
        .footprints
        .iter()
        .flat_map(|f| f.pads.iter())
        .filter_map(|p| p.drill.as_ref().map(|d| d.size[0].max(d.size[1])))
        .chain(k.vias.iter().map(|v| v.drill))
        .fold(0.0, f64::max);
    let mut classes: Vec<&KNetClass> = k
        .net_classes
        .iter()
        .filter(|n| n.name != "Default")
        .collect();
    // KiCad uses the larger of two classes' clearances; Altium the highest-priority matching rule: larger first.
    classes.sort_by(|a, b| {
        b.clearance_mm
            .partial_cmp(&a.clearance_mm)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let known: std::collections::HashSet<&str> = b.nets.iter().map(|n| n.name.as_str()).collect();
    // Altium class name per KiCad class (Latin-1, unique, no quote: the name goes into a query `InNetClass('...')`)
    let cname: HashMap<String, String> = classes
        .iter()
        .map(|nc| {
            let n = c
                .classes
                .get(&nc.name)
                .cloned()
                .unwrap_or_else(|| latin1_name(&nc.name))
                .replace('\'', "_");
            (nc.name.clone(), n)
        })
        .collect();
    for nc in &classes {
        let members: Vec<String> = nc
            .members
            .iter()
            .filter_map(|m| c.net(m))
            .filter(|m| known.contains(m.as_str()))
            .collect();
        if members.len() != nc.members.len() {
            c.warnings.push(Warning::new(
                format!("Net class {:?}", nc.name),
                "members that are not board nets were left out",
            ));
        }
        b.net_classes.push(NetClass {
            name: cname[&nc.name].clone(),
            members,
        });
    }
    let scope = |n: &str| format!("InNetClass('{n}')");
    // KiCad lets copper touch a rule area's edge (rule areas have no clearance); Altium applies the clearance rule
    // between copper and keep-out objects, and the highest-priority matching rule wins: a top-priority 0 gap for
    // keep-outs leaves only real intrusions (measured on the RX32 arm of 2026-11-15 (a removed design): 763 violations without it, 1 when a class rule
    // outranked it).
    b.rules.push(Rule::Clearance {
        name: "Clearance_KeepOut".into(),
        scope1: "IsKeepOut".into(),
        scope2: "All".into(),
        gap: 0,
        priority: prio_clear,
    });
    prio_clear += 1;
    for nc in &classes {
        b.rules.push(Rule::Clearance {
            name: format!("Clearance_{}", cname[&nc.name]),
            scope1: scope(&cname[&nc.name]),
            scope2: "All".into(),
            gap: mm_to_coord(nc.clearance_mm.max(r.min_clearance)),
            priority: prio_clear,
        });
        prio_clear += 1;
    }
    let dclr = default
        .map(|d| d.clearance_mm)
        .unwrap_or(0.0)
        .max(r.min_clearance);
    b.rules.push(Rule::Clearance {
        name: "Clearance".into(),
        scope1: "All".into(),
        scope2: "All".into(),
        gap: mm_to_coord(dclr),
        priority: prio_clear,
    });
    let mut by_width = classes.clone();
    by_width.sort_by(|a, b| a.name.cmp(&b.name));
    for nc in &by_width {
        let pref = mm_to_coord(nc.track_width_mm);
        let min = mm_to_coord(r.min_track_width).min(pref);
        b.rules.push(Rule::Width {
            name: format!("Width_{}", cname[&nc.name]),
            scope: scope(&cname[&nc.name]),
            min,
            preferred: pref,
            max: max_w.max(pref),
            priority: prio_width,
        });
        prio_width += 1;
        let vd = mm_to_coord(nc.via_diameter_mm);
        let vh = mm_to_coord(nc.via_drill_mm);
        b.rules.push(Rule::RoutingVias {
            name: format!("RoutingVias_{}", cname[&nc.name]),
            scope: scope(&cname[&nc.name]),
            width: vd,
            hole: vh,
            min_width: mm_to_coord(r.min_via_diameter).min(vd),
            max_width: mm_to_coord(largest_via).max(vd),
            min_hole: mm_to_coord(r.min_through_hole_diameter).min(vh),
            max_hole: mm_to_coord(largest_drill).max(vh),
            priority: prio_via,
        });
        prio_via += 1;
    }
    let (dw, dvd, dvh) = default
        .map(|d| (d.track_width_mm, d.via_diameter_mm, d.via_drill_mm))
        .unwrap_or((
            r.min_track_width,
            r.min_via_diameter,
            r.min_through_hole_diameter,
        ));
    let pref = mm_to_coord(dw);
    b.rules.push(Rule::Width {
        name: "Width".into(),
        scope: "All".into(),
        min: mm_to_coord(r.min_track_width).min(pref),
        preferred: pref,
        max: max_w.max(pref),
        priority: prio_width,
    });
    let vd = mm_to_coord(dvd);
    let vh = mm_to_coord(dvh);
    b.rules.push(Rule::RoutingVias {
        name: "RoutingVias".into(),
        scope: "All".into(),
        width: vd,
        hole: vh,
        min_width: mm_to_coord(r.min_via_diameter).min(vd),
        max_width: mm_to_coord(largest_via).max(vd),
        min_hole: mm_to_coord(r.min_through_hole_diameter).min(vh),
        max_hole: mm_to_coord(largest_drill).max(vh),
        priority: prio_via,
    });
    // KiCad board constraints with an Altium rule of the same meaning; a KiCad check set to "ignore" is written
    // disabled.
    let on = |key: &str| r.severities.get(key).map(|s| s != "ignore").unwrap_or(true);
    let mil = |v: f64| crate::units::fmt_mil(mm_to_coord(v));
    let mut other = |kind: &str, fields: Vec<(&str, String)>, enabled: bool| {
        b.rules.push(Rule::Other {
            kind: kind.into(),
            name: kind.into(),
            scope1: "All".into(),
            scope2: "All".into(),
            priority: 1,
            fields: fields
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            enabled,
        });
    };
    other(
        "HoleSize",
        vec![
            ("ABSOLUTEVALUES", "TRUE".into()),
            ("MAXLIMIT", mil(largest_hole.max(2.54))),
            ("MINLIMIT", mil(r.min_through_hole_diameter.max(0.0254))),
            ("MAXPERCENT", "80.000".into()),
            ("MINPERCENT", "20.000".into()),
        ],
        true,
    );
    other(
        "HoleToHoleClearance",
        vec![
            ("GAP", mil(r.min_hole_to_hole)),
            ("ALLOWSTACKEDMICROVIAS", "TRUE".into()),
        ],
        on("hole_to_hole"),
    );
    // KiCad checks the mask web only when solder_mask_min_width > 0
    other(
        "MinimumSolderMaskSliver",
        vec![("MINSOLDERMASKWIDTH", mil(r.solder_mask_min_width))],
        on("solder_mask_bridge") && r.solder_mask_min_width > 0.0,
    );
    // KiCad's silk_over_copper flags silk on exposed copper / mask openings (an overlap, gap 0)
    other(
        "SilkToSolderMaskClearance",
        vec![
            ("MINSILKSCREENTOMASKGAP", mil(0.0)),
            ("CLEARANCETOEXPOSEDCOPPER", "TRUE".into()),
        ],
        on("silk_over_copper"),
    );
    other(
        "SilkToSilkClearance",
        vec![("SILKTOSILKCLEARANCE", mil(r.min_silk_clearance))],
        on("silk_overlap"),
    );
    other(
        "SolderMaskExpansion",
        vec![
            ("EXPANSION", mil(r.pad_to_mask_clearance)),
            ("ISTENTINGTOP", "FALSE".into()),
        ],
        true,
    );
    other(
        "PasteMaskExpansion",
        vec![("EXPANSION", mil(r.pad_to_paste_clearance))],
        true,
    );
    // KiCad's courtyards_overlap: bodies (made from the courtyards) must not overlap, gap 0
    other(
        "ComponentClearance",
        vec![
            ("GAP", mil(0.0)),
            ("COLLISIONCHECKMODE", "3".into()),
            ("VERTICALGAP", mil(0.0)),
            ("SHOWDISTANCES", "FALSE".into()),
        ],
        on("courtyards_overlap"),
    );
}

fn pad_size(shape: &str, size: Mm, rratio: f64, c: &Conv) -> Option<PadSize> {
    let (x, y) = (c.len(size[0]), c.len(size[1]));
    let s = match shape {
        "circle" | "oval" => PadShape::Round,
        "rect" => PadShape::Rectangle,
        "roundrect" => PadShape::RoundedRectangle {
            corner_pct: (rratio * 200.0).round().clamp(0.0, 100.0) as u8,
        },
        _ => return None,
    };
    Some(PadSize { shape: s, x, y })
}

fn footprint(c: &mut Conv, f: &KFootprint) -> Result<Component, WriteError> {
    let obj = format!("KiCad footprint {}", f.reference);
    let layer = if f.side == "bottom" {
        Layer::Bottom
    } else {
        Layer::Top
    };
    let pattern = c.name(f.lib_id.rsplit(':').next().unwrap_or(&f.lib_id));
    let designator = c.name(&f.reference);
    let footprint_library = c.name(f.lib_id.split(':').next().unwrap_or(""));
    let source = c
        .opt
        .links
        .get(&f.path)
        .cloned()
        .unwrap_or_else(|| SourceLink {
            designator: designator.clone(),
            lib_reference: pattern.clone(),
            footprint_library,
            ..Default::default()
        });
    let mut p = Primitives::default();
    for (pi, pad) in f.pads.iter().enumerate() {
        let on_copper = pad.layers.iter().any(|l| l.ends_with(".Cu"));
        if !on_copper {
            // mask / paste aperture without copper: a region of the pad's shape on each of its layers
            let outline = if pad.polygon.is_empty() {
                KPoly {
                    outer: pad_outline_mm(pad),
                    holes: vec![],
                }
            } else {
                pad.polygon[0].clone()
            };
            let Some(shape) = c.shape(&outline, "pad apertures") else {
                continue;
            };
            let mut layers: Vec<&str> = Vec::new();
            for l in &pad.layers {
                match l.as_str() {
                    "*.Mask" => layers.extend(["F.Mask", "B.Mask"]),
                    "*.Paste" => layers.extend(["F.Paste", "B.Paste"]),
                    "*.SilkS" => layers.extend(["F.SilkS", "B.SilkS"]),
                    other => layers.push(other),
                }
            }
            let aname = c.name(&format!("{}_aperture", pad.number));
            for l in layers {
                match c.layer(l) {
                    Some(al) => p.regions.push(Region {
                        layer: al,
                        net: None,
                        kind: RegionKind::Copper,
                        shape: shape.clone(),
                        keepout: None,
                        name: aname.clone(),
                    }),
                    None => c.note("pad aperture layers with no Altium layer (not written)"),
                }
            }
            c.note(
                "pads without copper (mask / paste apertures written as regions on their layers)",
            );
            continue;
        }
        p.pads.push(convert_pad(
            c,
            &format!("{obj} pad #{pi} {:?}", pad.number),
            pad,
        )?);
    }
    let mut name_on = false;
    let mut comment_on = false;
    let mut have_designator = false;
    for t in &f.texts {
        let role = match t.role.as_str() {
            "reference" if !have_designator => {
                have_designator = true;
                name_on = t.visible;
                TextRole::Designator
            }
            "value" => {
                comment_on = t.visible;
                TextRole::Comment
            }
            _ => TextRole::Free,
        };
        if !t.visible && role == TextRole::Free {
            c.note("hidden footprint texts (not written)");
            continue;
        }
        let text_val = if t.text.contains("${REFERENCE}") {
            t.text.replace("${REFERENCE}", &designator)
        } else {
            t.text.clone()
        };
        let t2 = KText {
            text: text_val,
            ..t.clone()
        };
        if let Some(tx) = text(c, &t2, role, true) {
            p.texts.push(tx);
        }
    }
    let mut crt: Vec<(f64, f64)> = Vec::new();
    let mut fab: Vec<(f64, f64)> = Vec::new();
    for g in &f.graphics {
        if g.layer.ends_with("CrtYd") {
            crt.extend(graphic_points(c, g));
        } else if g.layer.ends_with("Fab") {
            fab.extend(graphic_points(c, g));
        }
        graphic(c, g, &mut p, Some(f));
    }
    let base = if crt.len() >= 3 { crt } else { fab };
    let hull = geom::convex_hull(&base);
    let mut height = 0;
    if hull.len() >= 3 {
        let xs = hull.iter().map(|q| q.0);
        let ys = hull.iter().map(|q| q.1);
        let (minx, maxx) = xs
            .clone()
            .fold((f64::MAX, f64::MIN), |a, v| (a.0.min(v), a.1.max(v)));
        let (miny, maxy) = ys
            .clone()
            .fold((f64::MAX, f64::MIN), |a, v| (a.0.min(v), a.1.max(v)));
        let short_mm = crate::units::coord_to_mm(((maxx - minx).min(maxy - miny)) as Coord);
        let h_mm = match f.body_height_mm {
            Some(h) if h > 0.0 && h.is_finite() => h,
            _ => (c.opt.body_height_factor * short_mm)
                .clamp(c.opt.body_height_min_mm, c.opt.body_height_max_mm),
        };
        height = mm_to_coord(h_mm);
        p.bodies.push(ComponentBody {
            layer: Layer::Mechanical(BODY_MECH),
            outline: hull
                .iter()
                .map(|q| Point::new(q.0.round() as Coord, q.1.round() as Coord))
                .collect(),
            standoff: 0,
            overall_height: height,
            name: format!("{designator} body"),
            color: 12_632_256,
        });
    } else {
        c.note("footprints without courtyard or fab outline (no 3D body)");
    }
    Ok(Component {
        designator,
        layer,
        position: c.pt(f.at),
        rotation: f.rotation,
        pattern,
        comment: clean_text(&f.value),
        name_on,
        comment_on,
        source,
        unique_id: None,
        height,
        kind: if f.net_tie { 3 } else { 0 },
        parameters: Vec::new(),
        primitives: p,
    })
}

fn convert_pad(c: &mut Conv, obj: &str, pad: &KPad) -> Result<Pad, WriteError> {
    let th = matches!(pad.attribute.as_str(), "thru_hole" | "np_thru_hole");
    let has = |l: &str| {
        pad.layers.iter().any(|x| {
            x == l
                || x == "*.Cu" && l.ends_with(".Cu")
                || x == "*.Mask" && l.ends_with(".Mask")
                || x == "*.Paste" && l.ends_with(".Paste")
        })
    };
    let copper_front = has("F.Cu");
    let copper_back = has("B.Cu");
    let layer = if th {
        Layer::MultiLayer
    } else if copper_front {
        Layer::Top
    } else if copper_back {
        Layer::Bottom
    } else {
        // an SMD pad on an inner layer only, or a pad without copper (mask / paste aperture)
        let inner = pad
            .layers
            .iter()
            .find_map(|l| c.layer(l).filter(|x| x.is_signal()));
        match inner {
            Some(l) => l,
            None => {
                return Err(WriteError::new(
                    obj,
                    format!(
                        "pad on no copper layer ({:?}); Altium pads need copper",
                        pad.layers
                    ),
                ));
            }
        }
    };
    let hole = match &pad.drill {
        Some(d) if th && d.size[0] > 0.0 => {
            let plated = pad.attribute == "thru_hole";
            if d.shape == "oval" && (d.size[0] - d.size[1]).abs() > 1e-6 {
                let (w, l, rot) = if d.size[0] >= d.size[1] {
                    (d.size[1], d.size[0], 0.0)
                } else {
                    (d.size[0], d.size[1], 90.0)
                };
                Some(Hole {
                    size: c.len(w),
                    kind: HoleKind::Slot {
                        length: c.len(l),
                        rotation: rot,
                    },
                    plated,
                })
            } else {
                Some(Hole {
                    size: c.len(d.size[0]),
                    kind: HoleKind::Round,
                    plated,
                })
            }
        }
        _ => None,
    };
    let custom_needed = matches!(
        pad.shape.as_str(),
        "custom" | "chamfered_rect" | "trapezoid"
    ) || pad.offset[0].abs() > 1e-9
        || pad.offset[1].abs() > 1e-9;
    let mut size = pad_size(&pad.shape, pad.size, pad.roundrect_rratio, c);
    let mut custom = None;
    if custom_needed {
        if pad.polygon.is_empty() {
            return Err(WriteError::new(
                obj,
                format!("{} pad without its copper polygon", pad.shape),
            ));
        }
        let anchor = if pad.shape == "custom" {
            pad.anchor_shape.as_str()
        } else {
            "rect"
        };
        // anchor: KiCad's anchor for custom pads, else a small rectangle inside the shape
        let anchor_size = if pad.shape == "custom" {
            pad.size
        } else {
            [
                pad.size[0].min(pad.size[1]) * 0.5,
                pad.size[0].min(pad.size[1]) * 0.5,
            ]
        };
        size = pad_size(
            if anchor == "circle" { "circle" } else { "rect" },
            anchor_size,
            0.0,
            c,
        );
        let mut layers = Vec::new();
        for l in &pad.layers {
            if let Some(al) = c.layer(l)
                && !layers.contains(&al)
                && !matches!(al, Layer::Mechanical(_))
            {
                layers.push(al);
            }
        }
        if layers.is_empty() {
            layers.push(layer);
        }
        if pad.polygon.len() > 1 {
            c.note("custom pads with several copper polygons (each written as a region)");
        }
        let mut shapes: Vec<Shape> = Vec::new();
        for poly in &pad.polygon {
            if let Some(s) = c.shape(poly, "custom pad copper polygons (anchor pad kept)") {
                shapes.push(s);
            }
        }
        if !shapes.is_empty() {
            let shape = shapes.remove(0);
            custom = Some(CustomPadShape {
                shape,
                extra: shapes,
                layers,
            });
        }
        c.note(
            "custom / chamfered / trapezoid / offset pads (anchor pad + copper region per layer)",
        );
    }
    let size = match size {
        Some(s) => s,
        None => {
            return Err(WriteError::new(
                obj,
                format!("unknown pad shape {:?}", pad.shape),
            ));
        }
    };
    let mut size = size;
    if let Some(h) = &hole {
        // Altium pads must be at least their hole: KiCad NPTH pads often have size = drill or smaller
        if size.x < h.size || size.y < h.size {
            size.x = size.x.max(h.size);
            size.y = size.y.max(h.size);
            if pad.attribute == "thru_hole" {
                c.note("plated pads smaller than their hole (pad grown to the hole)");
            }
        }
    }
    let stack = if !pad.padstack_mode.is_empty()
        && pad.padstack_mode != "normal"
        && pad.padstack.len() == 3
    {
        let mut out = [size; 3];
        for (i, s) in pad.padstack.iter().enumerate() {
            match pad_size(&s.shape, s.size, s.roundrect_rratio, c) {
                Some(ps) => out[i] = ps,
                None => c.note("padstack layers with a custom shape (front shape used)"),
            }
        }
        Some(out)
    } else {
        None
    };
    let has_mask = pad.layers.iter().any(|l| l.ends_with(".Mask"));
    let has_paste = pad.layers.iter().any(|l| l.ends_with(".Paste"));
    let mask = if has_mask {
        Expansion::Manual(pad.mask_margin_mm.map(mm_to_coord).unwrap_or(0))
    } else {
        Expansion::NoOpening
    };
    let paste = if has_paste {
        Expansion::Manual(pad.paste_margin_mm.map(mm_to_coord).unwrap_or(0))
    } else {
        Expansion::NoOpening
    };
    let out = Pad {
        name: c.name(&pad.number),
        layer,
        position: c.pt(pad.at),
        rotation: pad.orientation,
        net: c.net(&pad.net),
        size,
        stack,
        hole,
        mask,
        paste,
        custom,
    };
    Ok(out)
}

/// Outline of a simple pad shape, absolute KiCad mm (rect, roundrect, circle, oval).
pub fn pad_outline_mm(pad: &KPad) -> Vec<Mm> {
    let (w, h) = (pad.size[0], pad.size[1]);
    let r = match pad.shape.as_str() {
        "circle" | "oval" => w.min(h) / 2.0,
        "roundrect" => pad.roundrect_rratio * w.min(h),
        _ => 0.0,
    };
    let mut local: Vec<(f64, f64)> = Vec::new();
    if r <= 0.0 {
        local = vec![
            (-w / 2.0, -h / 2.0),
            (w / 2.0, -h / 2.0),
            (w / 2.0, h / 2.0),
            (-w / 2.0, h / 2.0),
        ];
    } else {
        let (ax, ay) = (w / 2.0 - r, h / 2.0 - r);
        for (k, (cx, cy)) in [(ax, ay), (-ax, ay), (-ax, -ay), (ax, -ay)]
            .into_iter()
            .enumerate()
        {
            for i in 0..=8 {
                let a = (k as f64 * 90.0 + i as f64 * 90.0 / 8.0).to_radians();
                local.push((cx + r * a.cos(), cy + r * a.sin()));
            }
        }
    }
    // KiCad frame is y down; its angles turn counter-clockwise as seen, i.e. negative in y-down maths
    let (s, co) = (-pad.orientation).to_radians().sin_cos();
    local
        .iter()
        .map(|(x, y)| [pad.at[0] + x * co - y * s, pad.at[1] + x * s + y * co])
        .collect()
}

/// Absolute points of a graphic, Altium frame (f64 Coord), for hulls.
fn graphic_points(c: &Conv, g: &KGraphic) -> Vec<(f64, f64)> {
    match g.kind.as_str() {
        "segment" => vec![c.ptf(g.start), c.ptf(g.end)],
        "rect" => {
            if g.corners.len() == 4 {
                g.corners.iter().map(|p| c.ptf(*p)).collect()
            } else {
                vec![
                    c.ptf(g.start),
                    c.ptf([g.end[0], g.start[1]]),
                    c.ptf(g.end),
                    c.ptf([g.start[0], g.end[1]]),
                ]
            }
        }
        "circle" => geom::circle_points(c.ptf(g.center), g.radius * 1.0e6 * 50.0 / 127.0, 16),
        "arc" => vec![c.ptf(g.start), c.ptf(g.mid), c.ptf(g.end)],
        _ => g
            .polys
            .iter()
            .flat_map(|p| p.outer.iter().map(|q| c.ptf(*q)))
            .collect(),
    }
}

fn graphic(c: &mut Conv, g: &KGraphic, p: &mut Primitives, fp: Option<&KFootprint>) {
    let Some(l) = c.layer(&g.layer) else {
        if g.layer == "Edge.Cuts" {
            c.note("footprint graphics on Edge.Cuts (the board outline comes from the outline polygon; not written)");
        } else {
            c.note("graphics on unmapped layers (not written)");
        }
        return;
    };
    let _ = fp;
    // KiCad copper shapes may carry a net; other layers have none
    let net = if l.is_signal() { c.net(&g.net) } else { None };
    let w = c.len(g.width);
    // one straight edge: a zero-length edge of an outline is skipped, a zero-length lone segment becomes a dot
    let edge = |c: &mut Conv, p: &mut Primitives, a: Mm, b: Mm, lone: bool| {
        let (s, e) = (c.pt(a), c.pt(b));
        if s != e {
            p.tracks.push(Track {
                layer: l,
                net: net.clone(),
                start: s,
                end: e,
                width: w,
                keepout: None,
            });
        } else if lone {
            let dot = c.dot(l, net.clone(), a, g.width);
            p.arcs.push(dot);
        } else {
            c.note("zero-length outline edges of graphics (repeated points; skipped)");
        }
    };
    let region = |c: &mut Conv, p: &mut Primitives, poly: &KPoly, what: &str| {
        if let Some(shape) = c.shape(poly, what) {
            p.regions.push(Region {
                layer: l,
                net: net.clone(),
                kind: RegionKind::Copper,
                shape,
                keepout: None,
                name: String::new(),
            });
        }
    };
    match g.kind.as_str() {
        "segment" => edge(c, p, g.start, g.end, true),
        "rect" => {
            let pts: Vec<Mm> = if g.corners.len() == 4 {
                g.corners.clone()
            } else {
                vec![
                    g.start,
                    [g.end[0], g.start[1]],
                    g.end,
                    [g.start[0], g.end[1]],
                ]
            };
            if g.filled {
                let poly = KPoly {
                    outer: pts.clone(),
                    holes: vec![],
                };
                region(c, p, &poly, "filled rectangles");
            }
            if w > 0 || !g.filled {
                for i in 0..4 {
                    edge(c, p, pts[i], pts[(i + 1) % 4], false);
                }
            }
        }
        "circle" => {
            let r = c.len(g.radius);
            if g.filled {
                let pts: Vec<Mm> =
                    geom::circle_points((g.center[0], g.center[1]), g.radius + g.width / 2.0, 32)
                        .into_iter()
                        .map(|q| [q.0, q.1])
                        .collect();
                let poly = KPoly {
                    outer: pts,
                    holes: vec![],
                };
                region(c, p, &poly, "filled circles");
                c.note("filled circles (written as 32-gon regions)");
            } else if r > 0 {
                p.arcs.push(Arc {
                    layer: l,
                    net: net.clone(),
                    center: c.pt(g.center),
                    radius: r,
                    start_angle: 0.0,
                    end_angle: 360.0,
                    width: w,
                    keepout: None,
                });
            } else {
                let dot = c.dot(l, net.clone(), g.center, g.width);
                p.arcs.push(dot);
            }
        }
        "arc" => match arc_from(c, g.start, g.mid, g.end) {
            Some((center, r, sa, ea)) => p.arcs.push(Arc {
                layer: l,
                net: net.clone(),
                center,
                radius: r,
                start_angle: sa,
                end_angle: ea,
                width: w,
                keepout: None,
            }),
            None => edge(c, p, g.start, g.end, true),
        },
        "poly" | "bezier" => {
            for poly in &g.polys {
                if g.filled {
                    region(c, p, poly, "filled polygons");
                }
                if (w > 0 && g.filled) || !g.filled {
                    let n = poly.outer.len();
                    if n == 1 {
                        edge(c, p, poly.outer[0], poly.outer[0], true);
                        continue;
                    }
                    let closed = g.kind == "poly";
                    let segs = if closed { n } else { n.saturating_sub(1) };
                    for i in 0..segs {
                        edge(c, p, poly.outer[i], poly.outer[(i + 1) % n], false);
                    }
                }
            }
            if g.kind == "bezier" {
                c.note("bezier curves (written as their KiCad polyline approximation)");
            }
        }
        other => c.warnings.push(Warning::new(
            format!("KiCad graphic on {}", g.layer),
            format!("shape kind {other:?} not written"),
        )),
    }
}

/// KiCad text -> Altium stroke text. KiCad anchors text per justification (centre by default); Altium anchors stroke
/// text at its lower-left corner. The lower-left corner comes from the text's drawn box when the dump gives it.
fn text(c: &mut Conv, t: &KText, role: TextRole, in_fp: bool) -> Option<Text> {
    let l = match c.layer(&t.layer) {
        Some(l) => l,
        None => {
            c.note("texts on unmapped layers (not written)");
            return None;
        }
    };
    if t.text.contains('\n') || t.text.contains('\r') {
        c.note("multi-line texts (lines joined with ' / ')");
    }
    let value = clean_text(&t.text);
    if value
        != t.text
            .replace("\r\n", "\n")
            .replace('\r', "\n")
            .replace('\n', " / ")
    {
        c.note("texts with '|' or control characters (written as '/' and spaces)");
    }
    if value.trim().is_empty() {
        c.note("empty texts (not written)");
        return None;
    }
    let h = c.len(t.height);
    let est_w = t.height * 0.9 * value.chars().count() as f64;
    // centre of the drawn text
    let centre = match t.bbox {
        Some(bb) => [(bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0],
        None => t.at,
    };
    let (cx, cy) = c.ptf(centre);
    let half = (mm_to_coord(est_w) as f64 / 2.0, h as f64 / 2.0);
    let (dx, dy) = geom::rotate(
        if t.mirrored {
            (half.0, -half.1)
        } else {
            (-half.0, -half.1)
        },
        t.rotation,
    );
    c.note("texts (lower-left anchor estimated from the KiCad text centre)");
    let _ = in_fp;
    Some(Text {
        layer: l,
        position: Point::new((cx + dx).round() as Coord, (cy + dy).round() as Coord),
        height: h,
        width: c.len(t.thickness),
        rotation: t.rotation,
        mirror: t.mirrored,
        text: value,
        role,
        font_name: None,
        bold: false,
        italic: false,
    })
}
