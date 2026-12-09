//! KiCad schematic input (plain data in KiCad's terms, FLATTENED: one sheet per instance of the hierarchy) and its
//! conversion to Altium sheets.
//!
//! `metaclaw-kicad-sch` will fill [`KicadSchematic`]. Coordinator decisions applied here:
//! (i) every instance of a sheet becomes its own .SchDoc, `<stem>_<instance>.SchDoc` for repeated files, so the
//!     designators equal KiCad's per-instance references (Altium's Repeat() would rename them);
//! (ii) global labels -> net labels plus the project net-identifier scope that connects same-named net labels
//!      across sheets ([`GlobalLabels::GlobalNetLabels`], `HierarchyMode=3`); hierarchical labels -> ports, sheet
//!      pins -> sheet entries, power symbols -> power ports. Measured in Altium 24 (FORMAT_NOTES 5): only
//!      `HierarchyMode=3` ("Global") joins same-named net labels across sheets, and it also makes every net label
//!      and port global and ignores sheet entries. So in that mode local labels carry the instance path
//!      (`/Element3/L`, KiCad's own net name) and every sheet-pin connection carries a unique name on both sides.
//!      [`GlobalLabels::PowerPorts`] is the alternative: global labels as power ports (global in every scope),
//!      `HierarchyMode=0`, local labels, ports and entries as drawn;
//! (iii) a label or power symbol that touches a pin end without a wire gets a wire stub only when
//!      [`SchematicOptions::stub_unwired_labels`] is set (the measured Altium behaviour decides the default);
//! (iv) KiCad's y-down sheet is flipped about its height rounded up to 50 mil, so KiCad's 1.27 mm grid lands on
//!      Altium's 50 mil grid.
//!
//! Library coordinates follow KiCad's library convention (mm, y up, pin position = electrical end, pin angle =
//! direction from the electrical end into the body). The placement transform is KiCad's: rotate by the symbol's
//! angle (counter-clockwise as seen), then mirror (`x` = about the horizontal axis, `y` = about the vertical axis).

use crate::common::{IdSource, Warning, WriteError};
use crate::pcb::SourceLink;
use crate::project::ProjectSettings;
use crate::sch::*;
use crate::units::{Coord, PER_SCH_UNIT, Point, ceil_to, mm_to_coord};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

pub const KICAD_SCH_SCHEMA: &str = "metaclaw.kicad_schematic/1";

pub type Mm = [f64; 2];

/// Library body primitive of a symbol unit (library coordinates, mm, y up).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum KSymGraphic {
    Rectangle {
        start: Mm,
        end: Mm,
        filled: bool,
    },
    Polyline {
        points: Vec<Mm>,
        filled: bool,
    },
    Circle {
        center: Mm,
        radius: f64,
        filled: bool,
    },
    /// Arc through start, mid, end.
    Arc {
        start: Mm,
        mid: Mm,
        end: Mm,
    },
    Text {
        at: Mm,
        text: String,
        rotation: f64,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KSymBody {
    /// Unit 1.. (0 = common to all units).
    pub unit: u32,
    pub graphic: KSymGraphic,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KSymPin {
    pub number: String,
    pub name: String,
    /// Unit 1.. (0 = common).
    pub unit: u32,
    /// Electrical end, library coordinates.
    pub at: Mm,
    /// Direction from the electrical end into the body: 0, 90, 180, 270.
    pub angle: f64,
    pub length: f64,
    /// input, output, bidirectional, tri_state, passive, free, unspecified, power_in, power_out, open_collector,
    /// open_emitter, no_connect.
    pub electrical: String,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default = "yes")]
    pub name_visible: bool,
    #[serde(default = "yes")]
    pub number_visible: bool,
    /// Text height of the pin name and number, mm (KiCad's library effects; 1.27 when not given).
    #[serde(default = "kicad_text")]
    pub name_size: f64,
    #[serde(default = "kicad_text")]
    pub number_size: f64,
}

fn yes() -> bool {
    true
}

/// KiCad's default text height, mm.
pub const KICAD_TEXT_MM: f64 = 1.27;

fn kicad_text() -> f64 {
    KICAD_TEXT_MM
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KField {
    pub name: String,
    pub value: String,
    /// Absolute sheet position of the text anchor, mm (y down).
    pub at: Mm,
    /// The angle the text is DRAWN at on the sheet, 0 or 90 (KiCad turns a field with a symbol rotated by 90 or
    /// 270: the stored angle is the symbol's own).
    #[serde(default)]
    pub rotation: f64,
    #[serde(default)]
    pub visible: bool,
    /// Where the anchor sits on the drawn text, in the text's reading frame: -1 left, 0 centre, 1 right. KiCad's
    /// default for symbol fields is the centre; a mirrored or turned symbol flips the stored justification.
    #[serde(default = "left")]
    pub h_justify: i8,
    /// -1 top, 0 centre, 1 bottom.
    #[serde(default = "bottom")]
    pub v_justify: i8,
    /// Text height, mm.
    #[serde(default = "kicad_text")]
    pub size: f64,
}

fn left() -> i8 {
    -1
}

fn bottom() -> i8 {
    1
}

/// Altium's `JUSTIFICATION` of a text anchored as KiCad says: rows bottom / centre / top, columns left / centre /
/// right (0 bottom-left ... 4 centre ... 8 top-right).
pub fn altium_justification(h_justify: i8, v_justify: i8) -> u8 {
    let col = (h_justify.signum() + 1) as u8;
    let row = (1 - v_justify.signum()) as u8;
    row * 3 + col
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KSymbol {
    pub lib_id: String,
    pub uuid: String,
    /// Per-instance reference.
    pub reference: String,
    #[serde(default)]
    pub value: String,
    #[serde(default)]
    pub footprint: String,
    pub unit: u32,
    pub unit_count: u32,
    pub at: Mm,
    /// 0, 90, 180, 270.
    pub rotation: f64,
    /// "", "x" or "y".
    #[serde(default)]
    pub mirror: String,
    #[serde(default)]
    pub fields: Vec<KField>,
    /// Power symbol (lib symbol marked `(power)`): becomes a power port named by `value`.
    #[serde(default)]
    pub power: bool,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub body: Vec<KSymBody>,
    #[serde(default)]
    pub pins: Vec<KSymPin>,
    /// KiCad's "do not populate" mark (drawn crossed out, left out of the fitted BOM).
    #[serde(default)]
    pub dnp: bool,
    /// KiCad's "exclude from bill of materials" is `in_bom = false`.
    #[serde(default = "yes")]
    pub in_bom: bool,
    /// KiCad's "exclude from board" is `on_board = false`: the part has no footprint on the board.
    #[serde(default = "yes")]
    pub on_board: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KLabel {
    /// local, global, hierarchical.
    pub kind: String,
    pub text: String,
    /// Connection point, sheet mm.
    pub at: Mm,
    #[serde(default)]
    pub rotation: f64,
    /// input, output, bidirectional, tri_state, passive (global / hierarchical).
    #[serde(default)]
    pub shape: String,
    /// KiCad's resolved name of the net the label is on (empty: not known). With
    /// [`GlobalLabels::GlobalNetLabels`] every net label the conversion writes for this label carries it, so each
    /// Altium net has one name and it is KiCad's (Altium picks one of several names by its own rule).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub net: String,
    /// Text height, mm.
    #[serde(default = "kicad_text")]
    pub size: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KSheetPin {
    pub name: String,
    /// Connection point on the sheet edge, mm.
    pub at: Mm,
    /// left, right, top, bottom.
    pub side: String,
    #[serde(default)]
    pub shape: String,
    /// KiCad's resolved net name at the pin on the parent sheet (empty: not known); see [`KLabel::net`].
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub net: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KSheetSymbol {
    /// Top-left corner, mm (y down).
    pub at: Mm,
    pub size: Mm,
    pub name: String,
    /// Instance path of the child sheet (`KSheet::path` of the child).
    pub child_path: String,
    pub pins: Vec<KSheetPin>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KBusEntry {
    pub at: Mm,
    pub size: Mm,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KSchText {
    pub text: String,
    pub at: Mm,
    #[serde(default)]
    pub rotation: f64,
    /// Text box size (text_box); None = plain text.
    #[serde(default)]
    pub box_size: Option<Mm>,
    /// Text height, mm.
    #[serde(default = "kicad_text")]
    pub size: f64,
}

/// KiCad's title block of a sheet file (`title_block`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KTitleBlock {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub date: String,
    #[serde(default)]
    pub rev: String,
    #[serde(default)]
    pub company: String,
    /// Comments 1..9 in KiCad's numbering: (number, text).
    #[serde(default)]
    pub comments: Vec<(i64, String)>,
}

/// One sheet INSTANCE.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KSheet {
    /// Instance path of uuids (`/` for the root, `/<uuid>/` ...).
    pub path: String,
    /// Human path (`/`, `/Element3/`).
    #[serde(default)]
    pub path_names: String,
    pub name: String,
    /// Source file (`element.kicad_sch`).
    pub file: String,
    /// Paper size, mm.
    pub paper: Mm,
    #[serde(default)]
    pub symbols: Vec<KSymbol>,
    #[serde(default)]
    pub wires: Vec<Vec<Mm>>,
    #[serde(default)]
    pub buses: Vec<Vec<Mm>>,
    #[serde(default)]
    pub bus_entries: Vec<KBusEntry>,
    #[serde(default)]
    pub junctions: Vec<Mm>,
    #[serde(default)]
    pub no_connects: Vec<Mm>,
    #[serde(default)]
    pub labels: Vec<KLabel>,
    #[serde(default)]
    pub sheet_symbols: Vec<KSheetSymbol>,
    #[serde(default)]
    pub texts: Vec<KSchText>,
    /// Sheet graphics (same primitives as symbol bodies, sheet coordinates mm y down, unit ignored).
    #[serde(default)]
    pub graphics: Vec<KSymGraphic>,
    #[serde(default)]
    pub title_block: KTitleBlock,
    /// KiCad's page number of the instance ("1", "2", ...).
    #[serde(default)]
    pub page: String,
}

/// The flattened schematic.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KicadSchematic {
    #[serde(default)]
    pub schema: String,
    pub project_name: String,
    /// Root first, then the instances in hierarchy order.
    pub sheets: Vec<KSheet>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SchematicOptions {
    /// How KiCad global labels connect across sheets (sets `HierarchyMode`).
    pub global_labels: GlobalLabels,
    /// Draw a wire stub where a label / power symbol / sheet pin touches a pin end without a wire.
    pub stub_unwired_labels: bool,
    /// Hidden power-input pins join the net named by the pin (KiCad's implicit connection).
    pub hidden_power_pins_join_name: bool,
    /// Point size that draws KiCad's 1.27 mm text (font 1, the sheet's system font: pins, ports, sheet entries);
    /// every other KiCad text height gets its own sheet font of `font_size x height / 1.27 mm` points, rounded.
    #[serde(default = "default_font_size")]
    pub font_size: u32,
    /// Face of every sheet font.
    #[serde(default = "default_font_name")]
    pub font_name: String,
    /// A label that sits on a pin end where Altium would draw the pin's number under it is moved out on a wire stub
    /// (a multiple of 50 mil, only where the stub touches nothing else).
    #[serde(default = "yes")]
    pub clear_pin_numbers: bool,
    /// Net labels whose text is longer than KiCad's (the instance path of a local name, a resolved net name) are
    /// drawn in the font of KiCad's 1.016 mm text.
    #[serde(default = "yes")]
    pub small_long_names: bool,
    /// Altium's standard title block with KiCad's title block fields.
    #[serde(default = "yes")]
    pub title_block: bool,
    /// KiCad's "do not populate" parts are drawn crossed out, as KiCad draws them.
    #[serde(default = "yes")]
    pub dnp_cross: bool,
}

/// Default of [`SchematicOptions::font_size`].
pub fn default_font_size() -> u32 {
    DEFAULT_FONT_SIZE
}

/// Default of [`SchematicOptions::font_name`].
pub fn default_font_name() -> String {
    DEFAULT_FONT_NAME.to_string()
}

/// Point size that draws KiCad's 1.27 mm text. Measured in Altium Designer 24 (font probes of 2026-11-15, ink of
/// three strings against KiCad's own plot of them): Verdana 9 pt is 1.07 / 1.03 / 0.96 of KiCad's width and 0.96 of
/// its height; Verdana 7 pt is 1.04 / 1.00 / 0.94 and 0.91 of KiCad's 1.016 mm text. The 8 pt Times New Roman used
/// before was 0.87 of KiCad's capital height and 0.78-1.03 of its width (serif).
pub const DEFAULT_FONT_SIZE: u32 = 9;

/// Largest point size of a sheet font: KiCad's largest text height (250 mm) at the default 9 pt per 1.27 mm, rounded
/// up. A text height beyond KiCad's range (hand-made input) is drawn at this size instead of an absurd one.
pub const MAX_FONT_SIZE: u32 = 1800;

/// Face of the sheet fonts: a sans face on every Windows installation, the closest of Arial, Verdana, Tahoma,
/// Segoe UI and Calibri to KiCad's stroke font in width and height together (font probes of 2026-11-15).
pub const DEFAULT_FONT_NAME: &str = "Verdana";

/// Width of a text in the sheet font, Coord: Verdana's average advance of 0.64 em at 8.2 mil per point (measured,
/// "ABCDEFGHIJ0123456789" at 9 pt is 941 mil wide).
pub fn text_width(chars: usize, pt: u32) -> Coord {
    (chars as f64 * 0.64 * 8.2 * pt as f64 * 10_000.0).round() as Coord
}

/// The sheet's font table: font 1 is KiCad's 1.27 mm text; other heights are added as they are used.
struct Fonts {
    name: String,
    base_pt: u32,
    list: Vec<Font>,
}

impl Fonts {
    fn new(name: &str, base_pt: u32) -> Fonts {
        let base_pt = base_pt.clamp(1, MAX_FONT_SIZE);
        Fonts {
            name: name.to_string(),
            base_pt,
            list: vec![Font {
                name: name.to_string(),
                size: base_pt,
                bold: false,
                italic: false,
            }],
        }
    }
    /// Points for a KiCad text height (mm).
    fn pt(&self, mm: f64) -> u32 {
        if mm.is_nan() || mm <= 0.0 || (mm - KICAD_TEXT_MM).abs() < 1e-6 {
            self.base_pt
        } else {
            ((self.base_pt as f64) * mm / KICAD_TEXT_MM)
                .round()
                .clamp(1.0, MAX_FONT_SIZE as f64) as u32
        }
    }
    /// Font id (1-based) of a point size, added on first use.
    fn id_pt(&mut self, pt: u32) -> u32 {
        if let Some(i) = self
            .list
            .iter()
            .position(|f| f.size == pt && f.name == self.name)
        {
            return i as u32 + 1;
        }
        self.list.push(Font {
            name: self.name.clone(),
            size: pt,
            bold: false,
            italic: false,
        });
        self.list.len() as u32
    }
    /// Font id of a KiCad text height.
    fn id(&mut self, mm: f64) -> u32 {
        let pt = self.pt(mm);
        self.id_pt(pt)
    }
    /// Font id of a KiCad text height for a pin's per-pin font: 0 (the system font) when it is font 1's size.
    fn pin_id(&mut self, mm: f64) -> u32 {
        let pt = self.pt(mm);
        if pt == self.base_pt {
            0
        } else {
            self.id_pt(pt)
        }
    }
}

/// Form of KiCad global labels in Altium.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlobalLabels {
    /// Net labels with `HierarchyMode=3` (the coordinator's decision (ii)); local names made unique per instance.
    GlobalNetLabels,
    /// Power ports (global by name in every scope) with `HierarchyMode=0`.
    PowerPorts,
}

impl GlobalLabels {
    pub fn hierarchy_mode(self) -> u8 {
        match self {
            GlobalLabels::GlobalNetLabels => 3,
            GlobalLabels::PowerPorts => 0,
        }
    }
}

impl Default for SchematicOptions {
    fn default() -> Self {
        SchematicOptions {
            global_labels: GlobalLabels::GlobalNetLabels,
            stub_unwired_labels: false,
            hidden_power_pins_join_name: true,
            font_size: DEFAULT_FONT_SIZE,
            font_name: default_font_name(),
            clear_pin_numbers: true,
            small_long_names: true,
            title_block: true,
            dnp_cross: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SchematicConversion {
    pub sheets: Vec<Sheet>,
    pub settings: ProjectSettings,
    /// KiCad symbol path (`<sheet path><symbol uuid>`, the footprint's `path`) -> PCB component link.
    pub links: HashMap<String, SourceLink>,
    pub warnings: Vec<Warning>,
    /// KiCad's "do not populate" parts: (designator, the unique-id path Altium gives the component, the PCB
    /// link's), once per designator, in sheet order. The caller writes them as a project variant.
    pub not_fitted: Vec<(String, String)>,
}

/// Altium's standard title block: 3500 x 800 mil in the sheet's lower-right corner, cells Title (300 mil high),
/// Size / Number / Revision (300), Date / Sheet of (100), File / Drawn By (100). Measured in Altium Designer 24
/// (polish probe, 2026-11-15: crosses at the corners written by hand fell on the block's corners).
pub const TITLE_BLOCK_W: Coord = 35_000_000;
pub const TITLE_BLOCK_H: Coord = 8_000_000;

/// Gap between the end of a pin number and a label on the pin's end that makes the label clear the number, Coord.
const NUMBER_CLEARANCE: Coord = 200_000;

/// What sits at a pin's electrical end: the direction from the body to the end, the pin length and the width of
/// the pin number Altium draws against the body (0: no number shown).
#[derive(Clone, Copy, Debug)]
struct PinEnd {
    dir: u8,
    length: Coord,
    number_width: Coord,
}

fn step(dir: u8, d: Coord) -> Point {
    match dir & 3 {
        0 => Point::new(d, 0),
        1 => Point::new(0, d),
        2 => Point::new(-d, 0),
        _ => Point::new(0, -d),
    }
}

fn electrical(e: &str) -> PinElectrical {
    match e {
        "input" => PinElectrical::Input,
        "output" => PinElectrical::Output,
        "bidirectional" => PinElectrical::InputOutput,
        "tri_state" => PinElectrical::HiZ,
        "power_in" | "power_out" => PinElectrical::Power,
        "open_collector" => PinElectrical::OpenCollector,
        "open_emitter" => PinElectrical::OpenEmitter,
        _ => PinElectrical::Passive,
    }
}

fn port_io(shape: &str) -> PortIo {
    match shape {
        "input" => PortIo::Input,
        "output" => PortIo::Output,
        "bidirectional" | "tri_state" => PortIo::Bidirectional,
        _ => PortIo::Unspecified,
    }
}

/// KiCad placement: library point (y up) -> offset in a y-up "as seen" frame.
pub fn place(lib: Mm, rotation: f64, mirror: &str) -> Mm {
    let (s, c) = rotation.to_radians().sin_cos();
    let (x, y) = (lib[0] * c - lib[1] * s, lib[0] * s + lib[1] * c);
    match mirror {
        "x" => [x, -y],
        "y" => [-x, y],
        _ => [x, y],
    }
}

/// Direction (0..3, CCW quarter turns) of a library angle after placement.
fn place_dir(angle: f64, rotation: f64, mirror: &str) -> u8 {
    let v = place(
        [angle.to_radians().cos(), angle.to_radians().sin()],
        rotation,
        mirror,
    );
    let a = v[1].atan2(v[0]).to_degrees().rem_euclid(360.0);
    (((a + 45.0) / 90.0).floor() as i64).rem_euclid(4) as u8
}

struct SheetFrame {
    height: Coord,
}

impl SheetFrame {
    /// Sheet mm (y down) -> Altium Coord (y up).
    fn pt(&self, p: Mm) -> Point {
        Point::new(mm_to_coord(p[0]), self.height - mm_to_coord(p[1]))
    }
    /// Offset in an "as seen" y-up frame added to a sheet point.
    fn pt_off(&self, base: Mm, off: Mm) -> Point {
        Point::new(
            mm_to_coord(base[0] + off[0]),
            self.height - mm_to_coord(base[1] - off[1]),
        )
    }
}

/// Whether `p` lies on the segment `a`..`b` (ends included).
fn on_segment(p: Point, a: Point, b: Point) -> bool {
    let cross =
        (b.x - a.x) as i128 * (p.y - a.y) as i128 - (b.y - a.y) as i128 * (p.x - a.x) as i128;
    cross == 0
        && p.x >= a.x.min(b.x)
        && p.x <= a.x.max(b.x)
        && p.y >= a.y.min(b.y)
        && p.y <= a.y.max(b.y)
}

/// The two ends of a port (Altium connects a port at both).
fn port_ends(p: &Port) -> (Point, Point) {
    let far = if p.vertical {
        Point::new(p.location.x, p.location.y + p.width)
    } else {
        Point::new(p.location.x + p.width, p.location.y)
    };
    (p.location, far)
}

/// Makes every port of `ports` (index, connection point, quarter turn) whose free end lies on another connection
/// point (pin end, label, power port, junction, sheet entry, the end of another port) or on a wire or bus longer in
/// 50 mil steps, away from its connection point, until the free end is clear (at most 200 steps). Returns the
/// number of ports changed.
pub(crate) fn lengthen_port_free_ends(
    sh: &mut Sheet,
    ports: &[(usize, Point, u8)],
    pin_ends: &[Point],
    entry_points: &[Point],
) -> usize {
    let step = 5 * PER_SCH_UNIT;
    let mut changed = 0;
    for &(pi, conn, q) in ports {
        let mut moved = false;
        for _ in 0..200 {
            let (a, b) = port_ends(&sh.ports[pi]);
            let free = if a == conn { b } else { a };
            let hit = pin_ends.contains(&free)
                || entry_points.contains(&free)
                || sh.net_labels.iter().any(|l| l.location == free)
                || sh.power_ports.iter().any(|p| p.location == free)
                || sh.junctions.contains(&free)
                || sh.ports.iter().enumerate().any(|(k, p)| {
                    let (x, y) = port_ends(p);
                    k != pi && (x == free || y == free)
                })
                || sh
                    .wires
                    .iter()
                    .chain(sh.buses.iter())
                    .any(|w| w.points.windows(2).any(|s| on_segment(free, s[0], s[1])));
            if !hit {
                break;
            }
            let p = &mut sh.ports[pi];
            p.width += step;
            // the connection point stays: a port lying left of or below its connection point moves its location
            match q {
                2 => p.location.x -= step,
                3 => p.location.y -= step,
                _ => {}
            }
            moved = true;
        }
        if moved {
            changed += 1;
        }
    }
    changed
}

/// Length of the wire that carries a label away from a sheet-symbol edge: 50 mil, one step of KiCad's 1.27 mm grid.
const SHEET_PIN_STUB: Coord = 5 * PER_SCH_UNIT;

/// Point size of the net label that repeats a port's name on the port's connection point (global scope).
pub const CARRIER_LABEL_FONT_SIZE: u32 = 1;

/// Away from a sheet symbol at one of its sides: unit step, the orientation of a text that reads along it
/// (0 horizontal, 1 vertical) and whether the text ends at the point (right-justified) instead of starting there.
fn outward(side: Side) -> (Point, Orientation, bool) {
    match side {
        Side::Left => (Point::new(-1, 0), 0, true),
        Side::Right => (Point::new(1, 0), 0, false),
        Side::Top => (Point::new(0, 1), 1, false),
        Side::Bottom => (Point::new(0, -1), 1, true),
    }
}

/// KiCad's instance prefix of a sheet's local names: `/` for the root, `/Element3/` for an instance.
fn instance_prefix(s: &KSheet) -> String {
    if s.path_names.is_empty() {
        "/".to_string()
    } else {
        s.path_names.clone()
    }
}

/// Hierarchical connections whose global-scope name is shared by a differently named connection of the same
/// sheet instance, as `(child sheet index, pin / hierarchical label text)`. In the global scope an entry and its
/// child's port are named by KiCad's resolved net name; where two pins are on one net (ColdFire 5213: `VRH` tied
/// to `VCCA`, both resolve to `/VCCA`) that gives two same-named entries under one parent and two same-named child
/// ports (Altium's duplicate sheet-entry / port errors, measured on `kit-dev-coldfire-xilinx_5213`). Each such
/// connection keeps its own instance-path name (`/<sheet>/VRH`) on its entry and its port, so every entry pairs
/// with its own port, and a net label of the shared net name on each side carries the connection: the net
/// partition is unchanged. Parent pins and child labels are collected together so both sides agree.
pub fn shared_net_connections(k: &KicadSchematic) -> std::collections::HashSet<(usize, String)> {
    let by_path: HashMap<&str, usize> = k
        .sheets
        .iter()
        .enumerate()
        .map(|(i, s)| (s.path.as_str(), i))
        .collect();
    // (sheet instance, effective name) -> distinct connection names
    let mut groups: BTreeMap<(usize, String), std::collections::BTreeSet<String>> = BTreeMap::new();
    for (si, s) in k.sheets.iter().enumerate() {
        for ss in &s.sheet_symbols {
            let Some(&c) = by_path.get(ss.child_path.as_str()) else {
                continue;
            };
            for p in &ss.pins {
                let effective = if p.net.is_empty() {
                    format!("{}{}", instance_prefix(&k.sheets[c]), p.name)
                } else {
                    p.net.clone()
                };
                groups
                    .entry((c, effective))
                    .or_default()
                    .insert(p.name.clone());
            }
        }
        for l in s.labels.iter().filter(|l| l.kind == "hierarchical") {
            let effective = if l.net.is_empty() {
                format!("{}{}", instance_prefix(s), l.text)
            } else {
                l.net.clone()
            };
            groups
                .entry((si, effective))
                .or_default()
                .insert(l.text.clone());
        }
    }
    groups
        .into_iter()
        .filter(|(_, names)| names.len() > 1)
        .flat_map(|((c, _), names)| names.into_iter().map(move |n| (c, n)))
        .collect()
}

fn quarter(rot: f64) -> u8 {
    ((rot / 90.0).round() as i64).rem_euclid(4) as u8
}

/// The stem a KiCad sheet file gives its Altium documents: the file name without folders and extension, with the
/// characters a Windows file name (and Altium's `|` separated text) cannot hold replaced by `_`.
fn sheet_stem(file: &str) -> String {
    let base = file.rsplit(['/', '\\']).next().unwrap_or(file);
    let base = base
        .strip_suffix(".kicad_sch")
        .or_else(|| base.strip_suffix(".KICAD_SCH"))
        .unwrap_or(base);
    let mut stem: String = base
        .chars()
        .map(|c| {
            if c.is_control() || "<>:\"/\\|?*".contains(c) {
                '_'
            } else {
                c
            }
        })
        .collect();
    let trimmed = stem
        .trim_matches(|c: char| c == '.' || c == ' ')
        .to_string();
    stem = if trimmed.is_empty() {
        "sheet".to_string()
    } else {
        trimmed
    };
    stem
}

/// File names of the flattened sheets: `<stem>.SchDoc` when a KiCad file is used once, else `<stem>_<k>.SchDoc`.
/// Plain file names always (a sheet in a sub-folder or outside the project, `../shared/x.kicad_sch`, gives
/// `x.SchDoc`), and distinct without regard to case: a name already taken gets the next free `_<k>`.
pub fn sheet_file_names(k: &KicadSchematic) -> Vec<String> {
    let mut uses: BTreeMap<&str, usize> = BTreeMap::new();
    for s in &k.sheets {
        *uses.entry(s.file.as_str()).or_insert(0) += 1;
    }
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    let mut taken: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    k.sheets
        .iter()
        .map(|s| {
            let stem = sheet_stem(&s.file);
            let n = seen.entry(s.file.as_str()).or_insert(0);
            *n += 1;
            let mut name = if uses[s.file.as_str()] > 1 {
                format!("{stem}_{}.SchDoc", n)
            } else {
                format!("{stem}.SchDoc")
            };
            let mut extra = 1;
            while !taken.insert(name.to_lowercase()) {
                extra += 1;
                name = format!("{stem}_{extra}.SchDoc");
            }
            name
        })
        .collect()
}

/// Convert the flattened KiCad schematic.
pub fn convert_schematic(
    k: &KicadSchematic,
    opt: &SchematicOptions,
    ids: &mut dyn IdSource,
) -> Result<SchematicConversion, WriteError> {
    if !k.schema.is_empty() && k.schema != KICAD_SCH_SCHEMA {
        return Err(WriteError::new(
            "KiCad schematic",
            format!("schema {:?}, expected {KICAD_SCH_SCHEMA}", k.schema),
        ));
    }
    if k.sheets.is_empty() {
        return Err(WriteError::new("KiCad schematic", "no sheets"));
    }
    let names = sheet_file_names(k);
    let by_path: HashMap<&str, usize> = k
        .sheets
        .iter()
        .enumerate()
        .map(|(i, s)| (s.path.as_str(), i))
        .collect();
    // ids: sheet documents, sheet symbols (per parent sheet), components
    let sheet_ids: Vec<String> = k.sheets.iter().map(|_| ids.next_id()).collect();
    let mut warnings = Vec::new();
    let mut out_sheets = Vec::new();
    // unique-id path of each sheet instance: "\SYM1\SYM2" for nested sheet symbols
    let mut sheet_uid_path: HashMap<String, String> = HashMap::new();
    sheet_uid_path.insert(k.sheets[0].path.clone(), String::new());
    let mut links: HashMap<String, SourceLink> = HashMap::new();
    let shared = if opt.global_labels == GlobalLabels::GlobalNetLabels {
        shared_net_connections(k)
    } else {
        Default::default()
    };
    let mut sym_ids: Vec<Vec<String>> = Vec::new();
    for s in &k.sheets {
        sym_ids.push(s.sheet_symbols.iter().map(|_| ids.next_id()).collect());
    }
    for (si, s) in k.sheets.iter().enumerate() {
        let parent_path = sheet_uid_path.get(&s.path).cloned().unwrap_or_default();
        for (ki, ss) in s.sheet_symbols.iter().enumerate() {
            sheet_uid_path.insert(
                ss.child_path.clone(),
                format!("{parent_path}\\{}", sym_ids[si][ki]),
            );
        }
    }
    // "do not populate" parts, once per designator
    let mut dnp_seen: std::collections::HashSet<String> = Default::default();
    let mut dnp_refs: Vec<String> = Vec::new();
    // parts KiCad keeps off the board, once per designator
    let mut off_board: Vec<String> = Vec::new();
    for (si, s) in k.sheets.iter().enumerate() {
        let obj = format!("KiCad sheet {} ({})", s.path_names, s.file);
        let height = ceil_to(mm_to_coord(s.paper[1]), 5 * PER_SCH_UNIT);
        let width = ceil_to(mm_to_coord(s.paper[0]), 5 * PER_SCH_UNIT);
        let fr = SheetFrame { height };
        let mut fonts = Fonts::new(&opt.font_name, opt.font_size);
        let mut sh = Sheet {
            file_name: names[si].clone(),
            unique_id: sheet_ids[si].clone(),
            width,
            height,
            fonts: vec![],
            components: vec![],
            wires: vec![],
            buses: vec![],
            bus_entries: vec![],
            junctions: vec![],
            net_labels: vec![],
            power_ports: vec![],
            ports: vec![],
            sheet_symbols: vec![],
            no_ercs: vec![],
            graphics: vec![],
            text_frames: vec![],
            title_block: false,
            sheet_style: altium_sheet_style(s.paper),
            parameters: vec![],
        };
        let mut pin_ends: Vec<Point> = Vec::new();
        // electrical ends of the placed pins with what Altium draws beside them (labels on a pin end)
        let mut pin_end_at: HashMap<Point, PinEnd> = HashMap::new();
        let hier_path_text = {
            let mut parts: Vec<String> = vec![k.project_name.clone()];
            parts.extend(
                s.path_names
                    .split('/')
                    .filter(|p| !p.is_empty())
                    .map(str::to_string),
            );
            parts.join("\\")
        };
        // ---- symbols
        let mut first_unit_id: HashMap<String, (u32, String)> = HashMap::new();
        let mut hidden_ports: Vec<PowerPort> = Vec::new();
        let mut hidden_shown = 0usize;
        for sym in &s.symbols {
            if sym.power {
                // power symbol -> power port at its (single) pin's electrical end
                let pin = sym.pins.iter().find(|p| p.unit == 0 || p.unit == sym.unit);
                let off = pin
                    .map(|p| place(p.at, sym.rotation, &sym.mirror))
                    .unwrap_or([0.0, 0.0]);
                let loc = fr.pt_off(sym.at, off);
                let lname = sym
                    .lib_id
                    .rsplit(':')
                    .next()
                    .unwrap_or("")
                    .to_ascii_uppercase();
                let style = if lname.contains("GND") || lname.contains("VSS") {
                    PowerStyle::PowerGround
                } else {
                    PowerStyle::Bar
                };
                // the port's bar points away from the pin: the pin's body direction
                let dir = pin
                    .map(|p| place_dir(p.angle + 180.0, sym.rotation, &sym.mirror))
                    .unwrap_or(1);
                let orientation = if style == PowerStyle::PowerGround {
                    (dir + 2) % 4
                } else {
                    dir
                };
                sh.power_ports.push(PowerPort {
                    location: loc,
                    text: sym.value.clone(),
                    style,
                    orientation,
                    show_net_name: true,
                });
                continue;
            }
            let uid = ids.next_id();
            let altium_rot = if sym.mirror == "x" {
                180.0 - sym.rotation
            } else if sym.mirror == "y" {
                -sym.rotation
            } else {
                sym.rotation
            };
            let mut comp = SchComponent {
                lib_reference: sym
                    .lib_id
                    .rsplit(':')
                    .next()
                    .unwrap_or(&sym.lib_id)
                    .to_string(),
                description: sym.description.clone(),
                part_count: sym.unit_count.max(1),
                current_part: sym.unit.max(1),
                location: fr.pt(sym.at),
                orientation: quarter(altium_rot),
                mirrored: !sym.mirror.is_empty(),
                unique_id: uid.clone(),
                designator: Parameter {
                    name: "Designator".into(),
                    text: sym.reference.clone(),
                    location: fr.pt(sym.at),
                    hidden: false,
                    orientation: 0,
                    font_id: 1,
                    justification: 0,
                },
                parameters: vec![],
                footprint: None,
                pins: vec![],
                graphics: vec![],
                // KiCad's "exclude from bill of materials" is Altium's "Standard (No BOM)"; a part KiCad keeps off
                // the board is "Mechanical" (in the BOM) or "Graphical" (not), the kinds Altium does not
                // synchronize to the PCB
                kind: match (sym.on_board, sym.in_bom) {
                    (true, true) => ComponentKind::Standard,
                    (true, false) => ComponentKind::StandardNoBom,
                    (false, true) => ComponentKind::Mechanical,
                    (false, false) => ComponentKind::Graphical,
                },
            };
            for f in &sym.fields {
                let p = Parameter {
                    name: f.name.clone(),
                    text: f.value.clone(),
                    location: fr.pt(f.at),
                    hidden: !f.visible,
                    orientation: quarter(f.rotation),
                    font_id: fonts.id(f.size),
                    justification: altium_justification(f.h_justify, f.v_justify),
                };
                match f.name.as_str() {
                    "Reference" => {
                        comp.designator.location = p.location;
                        comp.designator.hidden = p.hidden;
                        comp.designator.orientation = p.orientation;
                        comp.designator.justification = p.justification;
                        comp.designator.font_id = p.font_id;
                    }
                    "Value" => comp.parameters.insert(
                        0,
                        Parameter {
                            name: "Comment".into(),
                            ..p
                        },
                    ),
                    "Footprint" | "Datasheet" | "Description" if f.value.is_empty() => {}
                    "Footprint" => {}
                    _ => comp.parameters.push(p),
                }
            }
            if !comp.parameters.iter().any(|p| p.name == "Comment") {
                comp.parameters.insert(
                    0,
                    Parameter {
                        name: "Comment".into(),
                        text: sym.value.clone(),
                        location: fr.pt(sym.at),
                        hidden: true,
                        orientation: 0,
                        font_id: 1,
                        justification: 0,
                    },
                );
            }
            if !sym.footprint.is_empty() {
                let name = sym
                    .footprint
                    .rsplit(':')
                    .next()
                    .unwrap_or(&sym.footprint)
                    .to_string();
                comp.footprint = Some(Footprint {
                    model_name: name,
                    description: sym.footprint.clone(),
                });
            }
            // ends of the placed unit's pins and its longest pin, for the cross over a part that is not fitted
            let mut pin_points: Vec<Point> = Vec::new();
            let mut longest_pin: Coord = 0;
            for p in &sym.pins {
                let hot = place(p.at, sym.rotation, &sym.mirror);
                let dir_in = [
                    p.angle.to_radians().cos() * p.length,
                    p.angle.to_radians().sin() * p.length,
                ];
                let body = place(
                    [p.at[0] + dir_in[0], p.at[1] + dir_in[1]],
                    sym.rotation,
                    &sym.mirror,
                );
                let orientation = place_dir(p.angle + 180.0, sym.rotation, &sym.mirror);
                let hot_pt = fr.pt_off(sym.at, hot);
                if p.unit.max(1) == sym.unit.max(1) {
                    pin_ends.push(hot_pt);
                    if !p.hidden {
                        pin_points.push(hot_pt);
                        pin_points.push(fr.pt_off(sym.at, body));
                        longest_pin = longest_pin.max(mm_to_coord(p.length.abs()));
                    }
                }
                // Altium does not connect a hidden pin by name (measured: neither HIDDENNETNAME nor a pin named
                // like the net joins it, FORMAT_NOTES 5): a hidden power input is drawn visible with a power port
                // of its name on its end (a power port on a pin end connects without a wire, measured)
                let join =
                    p.hidden && opt.hidden_power_pins_join_name && p.electrical == "power_in";
                if join && p.unit.max(1) == sym.unit.max(1) {
                    let dir = place_dir(p.angle + 180.0, sym.rotation, &sym.mirror);
                    hidden_ports.push(PowerPort {
                        location: hot_pt,
                        text: p.name.clone(),
                        style: PowerStyle::Bar,
                        orientation: dir,
                        show_net_name: true,
                    });
                }
                // Altium connects a hidden pin nowhere (measured on the RX32 hub of 2026-11-15 (a removed design): KiCad's stacked hidden pins, e.g.
                // the TPS62130's SW pins 2 and 3 under pin 1, were left out of their nets), while KiCad connects it
                // at its end: other hidden pins are drawn visible with name and number hidden
                let shown_hidden = p.hidden && !join;
                if shown_hidden && p.unit.max(1) == sym.unit.max(1) {
                    hidden_shown += 1;
                }
                let (name_visible, number_visible) = (
                    p.name_visible && !shown_hidden,
                    p.number_visible && !shown_hidden,
                );
                // name and number against the body, KiCad's text heights by per-pin fonts (measured: Altium's
                // default number position is near the free end, where the label on that end runs into it)
                let text = PinText {
                    at_body: name_visible || number_visible,
                    name_font: if name_visible {
                        fonts.pin_id(p.name_size)
                    } else {
                        0
                    },
                    number_font: if number_visible {
                        fonts.pin_id(p.number_size)
                    } else {
                        0
                    },
                };
                if p.unit.max(1) == sym.unit.max(1) {
                    let number_width = if number_visible {
                        text_width(p.number.chars().count(), fonts.pt(p.number_size))
                    } else {
                        0
                    };
                    pin_end_at.insert(
                        hot_pt,
                        PinEnd {
                            dir: orientation,
                            length: mm_to_coord(p.length),
                            number_width,
                        },
                    );
                }
                comp.pins.push(Pin {
                    // Altium compiles no pin with OWNERPARTID=-1 (measured): KiCad's common (unit 0) pins go to
                    // part 1
                    owner_part: p.unit.max(1),
                    location: fr.pt_off(sym.at, body),
                    length: mm_to_coord(p.length),
                    orientation,
                    name: p.name.clone(),
                    designator: p.number.clone(),
                    electrical: electrical(&p.electrical),
                    name_visible,
                    number_visible,
                    hidden: false,
                    hidden_net: None,
                    text,
                });
            }
            // KiCad draws a "do not populate" part crossed out from corner to corner of the box around its body,
            // widened on every side by about its pin length (KiCad's plot of the RX32 arm of 2026-11-15 (a removed design): the cross over C322, an
            // 80 x 60 mil body with 110 mil pins, is 268 x 242 mil; over Y301 292 x 381 mil). A cross over the body
            // alone is a flat red blot on a capacitor or a resistor lying down (seen in Altium, polish review
            // 2026-11-15); a part without body graphics is crossed over its pins.
            if sym.dnp && opt.dnp_cross {
                let body: Vec<Graphic> = sym
                    .body
                    .iter()
                    .filter(|b| b.unit == 0 || b.unit == sym.unit.max(1))
                    .map(|b| sym_graphic(&fr, sym.at, sym.rotation, &sym.mirror, &b.graphic))
                    .collect();
                let mut pts = graphics_points(&body);
                if pts.is_empty() {
                    pts = pin_points.clone();
                }
                if let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
                    pts.iter().map(|p| p.x).min(),
                    pts.iter().map(|p| p.x).max(),
                    pts.iter().map(|p| p.y).min(),
                    pts.iter().map(|p| p.y).max(),
                ) {
                    // at least 50 mil on each side, so a body that is one line still gets a cross with two arms
                    let m = longest_pin.clamp(DNP_CROSS_MARGIN_MIN, DNP_CROSS_MARGIN_MAX);
                    let (lo, hi) = (Point::new(x0 - m, y0 - m), Point::new(x1 + m, y1 + m));
                    for (a, b) in [(lo, hi), (Point::new(lo.x, hi.y), Point::new(hi.x, lo.y))] {
                        comp.graphics.push(PartGraphic {
                            owner_part: sym.unit.max(1),
                            graphic: Graphic::Line {
                                start: a,
                                end: b,
                                line_width: DNP_CROSS_LINE_WIDTH,
                                color: DNP_CROSS_COLOR,
                            },
                        });
                    }
                }
            }
            if sym.dnp && dnp_seen.insert(sym.reference.clone()) {
                dnp_refs.push(sym.reference.clone());
            }
            if !sym.on_board && !off_board.contains(&sym.reference) {
                off_board.push(sym.reference.clone());
            }
            for b in &sym.body {
                let g = sym_graphic(&fr, sym.at, sym.rotation, &sym.mirror, &b.graphic);
                // common (unit 0) graphics are drawn in every part
                let parts: Vec<u32> = if b.unit == 0 {
                    (1..=sym.unit_count.max(1)).collect()
                } else {
                    vec![b.unit]
                };
                for part in parts {
                    comp.graphics.push(PartGraphic {
                        owner_part: part,
                        graphic: g.clone(),
                    });
                }
            }
            // PCB link: the footprint's path names one unit's uuid; every unit maps to the id of the highest part.
            // Altium gives a multi-part component the UNIQUEID of its last part (measured on the RX32 hub of 2026-11-15 (a removed design)'s U501:
            // part 8's id; a shared id for all parts was replaced by a new one), and the parts are written in
            // ascending part order below, so the last part is the highest
            let key = format!("{}{}", s.path, sym.uuid);
            let e = first_unit_id
                .entry(sym.reference.clone())
                .or_insert((sym.unit, uid.clone()));
            if sym.unit > e.0 {
                *e = (sym.unit, uid.clone());
            }
            links.insert(
                key,
                SourceLink {
                    designator: sym.reference.clone(),
                    unique_id: String::new(), // filled below with the lowest unit's id
                    hierarchical_path: hier_path_text.clone(),
                    lib_reference: comp.lib_reference.clone(),
                    ..Default::default()
                },
            );
            sh.components.push(comp);
        }
        // the parts of a multi-part component in ascending part order (in the places they take in the list)
        let mut slots: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, c) in sh.components.iter().enumerate() {
            if c.part_count > 1 {
                slots.entry(c.designator.text.clone()).or_default().push(i);
            }
        }
        for idx in slots.values() {
            let mut parts: Vec<SchComponent> =
                idx.iter().map(|&i| sh.components[i].clone()).collect();
            parts.sort_by_key(|c| c.current_part);
            for (&i, c) in idx.iter().zip(parts) {
                sh.components[i] = c;
            }
        }
        if !hidden_ports.is_empty() {
            warnings.push(Warning::new(
                &obj,
                format!(
                    "{} hidden power pins drawn visible with a power port of their name",
                    hidden_ports.len()
                ),
            ));
        }
        sh.power_ports.extend(hidden_ports);
        if hidden_shown > 0 {
            warnings.push(Warning::new(
                &obj,
                format!(
                    "{hidden_shown} hidden pins drawn visible with name and number hidden (Altium connects hidden pins nowhere)"
                ),
            ));
        }
        // fill link ids for this sheet. HierarchyMode 3 compiles the project flat: Altium's unique id of a component on
        // a child sheet is `\<component id>` (measured on the RX32 hub of 2026-11-15 (a removed design): 406 of 410 unmatched with the sheet-symbol
        // prefix, which the other modes use)
        let prefix = if opt.global_labels == GlobalLabels::GlobalNetLabels {
            String::new()
        } else {
            sheet_uid_path.get(&s.path).cloned().unwrap_or_default()
        };
        for sym in s.symbols.iter().filter(|x| !x.power) {
            let key = format!("{}{}", s.path, sym.uuid);
            if let (Some(l), Some((_, id))) =
                (links.get_mut(&key), first_unit_id.get(&sym.reference))
            {
                l.unique_id = format!("{prefix}\\{id}");
            }
        }
        // ---- wires, buses, entries, junctions, no-connects
        for w in &s.wires {
            sh.wires.push(Wire {
                points: w.iter().map(|p| fr.pt(*p)).collect(),
            });
        }
        for b in &s.buses {
            sh.buses.push(Wire {
                points: b.iter().map(|p| fr.pt(*p)).collect(),
            });
        }
        for e in &s.bus_entries {
            sh.bus_entries.push(BusEntry {
                location: fr.pt(e.at),
                corner: fr.pt([e.at[0] + e.size[0], e.at[1] + e.size[1]]),
            });
        }
        sh.junctions = s.junctions.iter().map(|p| fr.pt(*p)).collect();
        sh.no_ercs = s.no_connects.iter().map(|p| fr.pt(*p)).collect();
        // ---- labels
        let global_scope = opt.global_labels == GlobalLabels::GlobalNetLabels;
        // local names carry the instance path, KiCad's own net name (`/Element3/L`): in the global scope they must
        // be unique to stay local, and in the hierarchical scope Altium reports same-named local nets on several
        // sheets as a "Duplicate nets" error (measured, probe kscope_powerports)
        let local_name = |text: &str| format!("{}{text}", instance_prefix(s));
        // hierarchical connections: in the global scope sheet entries are ignored and ports join only ports, so
        // each instance's connection is a unique net label on both sides (child port end, parent sheet pin)
        let port_name = |text: &str| {
            if global_scope {
                local_name(text)
            } else {
                text.to_string()
            }
        };
        // with the global scope, every net label of a KiCad label carries KiCad's resolved net name when it is known
        let resolved = |given: String, net: &str| {
            if global_scope && !net.is_empty() {
                net.to_string()
            } else {
                given
            }
        };
        // sheet-pin points of this sheet with the side of their sheet symbol: a KiCad label that sits on one is
        // drawn outside the symbol on a short wire (Altium fills its sheet symbols: a label that ends on the edge
        // loses its last letter under it, seen on the RX32 root sheets)
        let mut pin_side: HashMap<Point, Side> = HashMap::new();
        for ss in &s.sheet_symbols {
            for p in &ss.pins {
                let side = match p.side.as_str() {
                    "left" => Side::Left,
                    "right" => Side::Right,
                    "top" => Side::Top,
                    _ => Side::Bottom,
                };
                pin_side.insert(fr.pt(p.at), side);
            }
        }
        // net-label names already placed on a sheet-pin point (the sheet pin then needs no label of its own)
        let mut labelled_pins: HashMap<Point, Vec<String>> = HashMap::new();
        // the label that carries a hierarchical label's net beside its port repeats the port's name: a 1 pt font
        let mut carrier_font = 0u32;
        let (mut stubbed, mut carriers) = (0usize, 0usize);
        // ports with their connection point and quarter turn, and the sheet-entry points: for the free-end check
        let mut port_conn: Vec<(usize, Point, u8)> = Vec::new();
        let mut entry_points: Vec<Point> = Vec::new();
        // points where something connects, for the pin-number stubs: a stub must end on and cross none of them
        let mut occupied: std::collections::HashSet<Point> = pin_ends.iter().copied().collect();
        occupied.extend(s.labels.iter().map(|l| fr.pt(l.at)));
        occupied.extend(sh.power_ports.iter().map(|p| p.location));
        occupied.extend(pin_side.keys().copied());
        occupied.extend(sh.junctions.iter().copied());
        occupied.extend(sh.no_ercs.iter().copied());
        for w in &sh.wires {
            occupied.extend(w.points.iter().copied());
        }
        let wires_now: Vec<Wire> = sh.wires.clone();
        let (mut number_stubs, mut number_stubs_blocked, mut small_names) =
            (0usize, 0usize, 0usize);
        for l in &s.labels {
            let loc = fr.pt(l.at);
            let q = quarter(l.rotation);
            match l.kind.as_str() {
                "global" if !global_scope => sh.power_ports.push(PowerPort {
                    location: loc,
                    text: l.text.clone(),
                    style: PowerStyle::Circle,
                    orientation: quarter(l.rotation + 180.0),
                    show_net_name: true,
                }),
                "global" | "local" => {
                    let text = if l.kind == "global" {
                        resolved(l.text.clone(), &l.net)
                    } else {
                        resolved(local_name(&l.text), &l.net)
                    };
                    // the text stands on the line of its connection point (bottom row of Altium's justification,
                    // 0 left / 2 right): a text centred on the point (rows 3 / 5, KiCad's global-label form) runs
                    // into the end of the pin or wire it names (seen on the RX32 hub of 2026-11-15 (a removed design) root, review 2026-11-15)
                    let (mut location, mut orientation, mut justification) =
                        (loc, q & 1, if q >= 2 { 2 } else { 0 });
                    if let Some(side) = pin_side.get(&loc).copied() {
                        let (out, o, right) = outward(side);
                        location = Point::new(
                            loc.x + out.x * SHEET_PIN_STUB,
                            loc.y + out.y * SHEET_PIN_STUB,
                        );
                        orientation = o;
                        justification = if right { 2 } else { 0 };
                        sh.wires.push(Wire {
                            points: vec![loc, location],
                        });
                        stubbed += 1;
                        labelled_pins.entry(loc).or_default().push(text.clone());
                    } else if let Some(pe) = pin_end_at.get(&loc).copied().filter(|pe| {
                        opt.clear_pin_numbers
                            && pe.number_width > 0
                            && pe.number_width + NUMBER_CLEARANCE > pe.length
                    }) {
                        // Altium draws the pin number against the body (PinText::at_body); where it reaches the
                        // pin's free end, the label there would cover it: the label moves out on a wire stub
                        // along the pin, in 50 mil steps, when the stub touches nothing else (a stub can only
                        // add a connection where it ends on or crosses another connection point)
                        let grid = 5 * PER_SCH_UNIT;
                        let len =
                            ceil_to(pe.number_width + NUMBER_CLEARANCE - pe.length, grid).max(grid);
                        let d = step(pe.dir, len);
                        let to = Point::new(loc.x + d.x, loc.y + d.y);
                        let blocked = occupied.iter().any(|&p| p != loc && on_segment(p, loc, to))
                            || wires_now.iter().chain(sh.wires.iter()).any(|w| {
                                w.points.windows(2).any(|s| {
                                    on_segment(to, s[0], s[1])
                                        || on_segment(s[0], loc, to) && s[0] != loc
                                        || on_segment(s[1], loc, to) && s[1] != loc
                                })
                            });
                        if blocked {
                            number_stubs_blocked += 1;
                        } else {
                            sh.wires.push(Wire {
                                points: vec![loc, to],
                            });
                            occupied.insert(to);
                            location = to;
                            number_stubs += 1;
                        }
                    }
                    // a name longer than KiCad's text (the instance path of a local label, a resolved net name)
                    // in the font of KiCad's 1.016 mm text, so it takes about the room KiCad's text takes
                    let longer = text.chars().count() > l.text.chars().count();
                    let font_id = if opt.small_long_names && longer {
                        small_names += 1;
                        fonts.id(SMALL_TEXT_MM.min(l.size))
                    } else {
                        fonts.id(l.size)
                    };
                    sh.net_labels.push(NetLabel {
                        location,
                        text,
                        orientation,
                        justification,
                        font_id,
                    });
                }
                "hierarchical" => {
                    // the port is as long as the name it shows: KiCad's resolved net name in the global scope, which
                    // can be longer than the label's text (`FLASH_EN` on the sheet, `FLASH_EN_A2` in the port: the
                    // RX32 hub's ports cut their first and last letters before the review of 2026-11-15)
                    let carried = resolved(port_name(&l.text), &l.net);
                    // a net shared with another hierarchical connection: the port keeps its own name and the
                    // carrier label below carries the shared net (see shared_net_connections)
                    let name = if shared.contains(&(si, l.text.clone())) {
                        local_name(&l.text)
                    } else {
                        carried.clone()
                    };
                    let width = mm_to_coord(1.27 * (name.chars().count() as f64 + 2.0));
                    let width = ceil_to(width, 5 * PER_SCH_UNIT);
                    // the port lies where KiCad draws the label: away from the connection point along its angle
                    // (0 right, 90 up, 180 left, 270 down); a vertical port runs upwards from its location
                    let location = match q {
                        0 | 1 => loc,
                        2 => Point::new(loc.x - width, loc.y),
                        _ => Point::new(loc.x, loc.y - width),
                    };
                    port_conn.push((sh.ports.len(), loc, q));
                    sh.ports.push(Port {
                        location,
                        name: name.clone(),
                        width,
                        io: port_io(&l.shape),
                        unique_id: Some(ids.next_id()),
                        vertical: q & 1 == 1,
                    });
                    if global_scope {
                        // the net label that carries the connection (ports join only ports in the global scope)
                        // repeats the port's name on the same point: written in the small font, along the port
                        carrier_font = fonts.id_pt(CARRIER_LABEL_FONT_SIZE);
                        carriers += 1;
                        sh.net_labels.push(NetLabel {
                            location: loc,
                            text: carried,
                            orientation: q & 1,
                            justification: if q >= 2 { 2 } else { 0 },
                            font_id: carrier_font,
                        });
                    }
                }
                other => warnings.push(Warning::new(
                    &obj,
                    format!("label kind {other:?} not written"),
                )),
            }
        }
        // ---- sheet symbols
        for (ki, ss) in s.sheet_symbols.iter().enumerate() {
            let Some(&child) = by_path.get(ss.child_path.as_str()) else {
                return Err(WriteError::new(
                    &obj,
                    format!(
                        "sheet symbol {:?} points to no flattened sheet {:?}",
                        ss.name, ss.child_path
                    ),
                ));
            };
            let mut tl = fr.pt(ss.at);
            let (mut size_x, mut size_y) = (mm_to_coord(ss.size[0]), mm_to_coord(ss.size[1]));
            if ss.pins.is_empty() {
                // nothing connects to a sheet symbol without pins: it is put on the 50 mil grid (Altium warns
                // "Off grid Sheet Symbol", seen on the RX32 arm of 2026-11-15 (a removed design), whose two pin-less symbols sit at y = 170 mm)
                let grid = 5 * PER_SCH_UNIT;
                let snap = |c: Coord| (c + grid / 2).div_euclid(grid) * grid;
                if snap(tl.x) != tl.x || snap(tl.y) != tl.y {
                    warnings.push(Warning::new(
                        &obj,
                        format!(
                            "sheet symbol {:?} without pins moved onto the 50 mil grid",
                            ss.name
                        ),
                    ));
                }
                tl = Point::new(snap(tl.x), snap(tl.y));
                size_x = snap(size_x).max(grid);
                size_y = snap(size_y).max(grid);
            }
            let mut sym = SheetSymbol {
                location: tl,
                size_x,
                size_y,
                unique_id: sym_ids[si][ki].clone(),
                sheet_name: ss.name.clone(),
                file_name: names[child].clone(),
                entries: vec![],
            };
            for p in &ss.pins {
                let (side, dist) = match p.side.as_str() {
                    "left" => (Side::Left, mm_to_coord(p.at[1] - ss.at[1])),
                    "right" => (Side::Right, mm_to_coord(p.at[1] - ss.at[1])),
                    "top" => (Side::Top, mm_to_coord(p.at[0] - ss.at[0])),
                    _ => (Side::Bottom, mm_to_coord(p.at[0] - ss.at[0])),
                };
                // the child's port carries the child's instance prefix; so does the entry, and in the global
                // scope (entries ignored) a net label of that name at the entry joins the parent's wire
                // (KiCad's resolved net name when known: Altium warns "Nets with multiple names" when the entry, the
                // child's port and the net labels differ, measured on the RX32 hub of 2026-11-15 (a removed design)'s arm-port sheets)
                let name = if global_scope && !p.net.is_empty() {
                    p.net.clone()
                } else if global_scope {
                    format!("{}{}", instance_prefix(&k.sheets[child]), p.name)
                } else {
                    p.name.clone()
                };
                // a net shared with another pin of this sheet symbol: the entry keeps its own name, paired with
                // its own child port, and the net label at the entry carries the shared net
                let entry_name = if shared.contains(&(child, p.name.clone())) {
                    format!("{}{}", instance_prefix(&k.sheets[child]), p.name)
                } else {
                    name.clone()
                };
                let at = fr.pt(p.at);
                entry_points.push(at);
                let already = labelled_pins
                    .get(&at)
                    .is_some_and(|names| names.contains(&name));
                if global_scope && !already {
                    // no KiCad label of this net on the pin (a wire leaves it): the label reads outwards
                    let (_, orientation, right) = outward(side);
                    let font_id =
                        if opt.small_long_names && name.chars().count() > p.name.chars().count() {
                            small_names += 1;
                            fonts.id(SMALL_TEXT_MM)
                        } else {
                            1
                        };
                    sh.net_labels.push(NetLabel {
                        location: at,
                        text: name.clone(),
                        orientation,
                        justification: if right { 2 } else { 0 },
                        font_id,
                    });
                }
                sym.entries.push(SheetEntry {
                    side,
                    distance: dist,
                    name: entry_name,
                    io: port_io(&p.shape),
                });
            }
            sh.sheet_symbols.push(sym);
        }
        // ---- power ports whose only partner is a power flag (KiCad: PWR_FLAG on a GND symbol). The flag is a
        // No-ERC mark here, and the port with nothing else on it is Altium's "Floating Power Object" warning while
        // its net loses nothing (a power port joins its net by name): port and mark are left out. A power symbol
        // that touches nothing at all stays, and Altium reports it
        {
            let mut hot: std::collections::HashSet<Point> = pin_ends.iter().copied().collect();
            hot.extend(sh.net_labels.iter().map(|l| l.location));
            hot.extend(sh.junctions.iter().copied());
            hot.extend(pin_side.keys().copied());
            for port in &sh.ports {
                hot.insert(port.location);
                hot.insert(if port.vertical {
                    Point::new(port.location.x, port.location.y + port.width)
                } else {
                    Point::new(port.location.x + port.width, port.location.y)
                });
            }
            let mut count: HashMap<Point, usize> = HashMap::new();
            for pp in &sh.power_ports {
                *count.entry(pp.location).or_insert(0) += 1;
            }
            let on_wire = |p: Point| {
                sh.wires
                    .iter()
                    .chain(sh.buses.iter())
                    .any(|w| w.points.windows(2).any(|s| on_segment(p, s[0], s[1])))
            };
            let floating: std::collections::HashSet<Point> = sh
                .power_ports
                .iter()
                .map(|pp| pp.location)
                .filter(|p| {
                    sh.no_ercs.contains(p) && !hot.contains(p) && count[p] == 1 && !on_wire(*p)
                })
                .collect();
            if !floating.is_empty() {
                sh.power_ports.retain(|pp| !floating.contains(&pp.location));
                sh.no_ercs.retain(|p| !floating.contains(p));
                warnings.push(Warning::new(
                    &obj,
                    format!(
                        "{} power symbols with nothing but a power flag on them not written (they join no pin; Altium reports them as floating)",
                        floating.len()
                    ),
                ));
            }
        }
        // ---- the free end of a port. Altium connects a port at both ends (measured on the RX32 board, 2026-11-15:
        // the vertical port of the element sheet's VCTL label, 850 mil long, ended on a GND symbol 850 mil above
        // the label and joined 32 VCTL nets and GND into one net). A port whose free end lands on another
        // connection point or wire is made longer in 50 mil steps until the end is clear.
        let lengthened = lengthen_port_free_ends(&mut sh, &port_conn, &pin_ends, &entry_points);
        if lengthened > 0 {
            warnings.push(Warning::new(
                &obj,
                format!(
                    "{lengthened} ports made longer so their free end touches no other connection (Altium connects a port at both ends)"
                ),
            ));
        }
        if number_stubs > 0 || number_stubs_blocked > 0 {
            warnings.push(Warning::new(
                &obj,
                format!(
                    "{number_stubs} labels on a pin end moved out on a wire stub along the pin, clear of the pin number Altium draws there{}",
                    if number_stubs_blocked > 0 {
                        format!("; {number_stubs_blocked} left on the pin end (a stub would touch another connection)")
                    } else {
                        String::new()
                    }
                ),
            ));
        }
        if small_names > 0 {
            warnings.push(Warning::new(
                &obj,
                format!(
                    "{small_names} net labels longer than KiCad's text (instance path or resolved net name) drawn in the font of KiCad's {SMALL_TEXT_MM} mm text"
                ),
            ));
        }
        if stubbed > 0 {
            warnings.push(Warning::new(
                &obj,
                format!(
                    "{stubbed} labels on sheet pins drawn outside their sheet symbol on a 50 mil wire"
                ),
            ));
        }
        if carriers > 0 {
            warnings.push(Warning::new(
                &obj,
                format!(
                    "{carriers} hierarchical labels written as a port plus a net label of the same name in a {CARRIER_LABEL_FONT_SIZE} pt font on the port's connection point (the label carries the connection: renaming the port alone does not rename the net)"
                ),
            ));
        }
        // ---- text and graphics
        for t in &s.texts {
            match t.box_size {
                Some(sz) => sh.text_frames.push(TextFrame {
                    corner1: fr.pt([t.at[0], t.at[1] + sz[1]]),
                    corner2: fr.pt([t.at[0] + sz[0], t.at[1]]),
                    text: t.text.clone(),
                    show_border: true,
                    font_id: fonts.id(t.size),
                }),
                None if t.text.contains('\n') => {
                    let lines = t.text.lines().count().max(1) as f64;
                    let w =
                        t.text.lines().map(|l| l.chars().count()).max().unwrap_or(1) as f64 * 1.27;
                    sh.text_frames.push(TextFrame {
                        corner1: fr.pt([t.at[0], t.at[1] + lines * 2.54]),
                        corner2: fr.pt([t.at[0] + w, t.at[1] - 1.27]),
                        text: t.text.clone(),
                        show_border: false,
                        font_id: fonts.id(t.size),
                    });
                    warnings.push(Warning::new(
                        &obj,
                        "multi-line text written as a borderless text frame",
                    ));
                }
                None => sh.graphics.push(Graphic::Label {
                    location: fr.pt(t.at),
                    text: t.text.clone(),
                    font_id: fonts.id(t.size),
                    orientation: quarter(t.rotation),
                }),
            }
        }
        for g in &s.graphics {
            // sheet graphics are in sheet coordinates (y down): place with a y flip about the origin
            sh.graphics.push(sheet_graphic(&fr, g));
        }
        // ---- stubs where a label / power port / port end touches a pin end with no wire
        if opt.stub_unwired_labels {
            let mut ends: Vec<Point> = Vec::new();
            for w in &sh.wires {
                ends.extend(w.points.iter().copied());
            }
            let mut stubs = Vec::new();
            let points: Vec<Point> = sh
                .net_labels
                .iter()
                .map(|l| l.location)
                .chain(sh.power_ports.iter().map(|p| p.location))
                .collect();
            for p in points {
                if pin_ends.contains(&p) && !ends.contains(&p) {
                    stubs.push(Wire { points: vec![p, p] });
                }
            }
            if !stubs.is_empty() {
                warnings.push(Warning::new(
                    &obj,
                    format!(
                        "{} zero-length wire stubs at unwired label / pin contacts",
                        stubs.len()
                    ),
                ));
            }
            sh.wires.extend(stubs);
        }
        let _ = carrier_font;
        // ---- title block
        if opt.title_block {
            title_block(&mut sh, &mut fonts, s, k.sheets.len(), &obj, &mut warnings);
        }
        sh.fonts = fonts.list;
        out_sheets.push(sh);
    }
    let settings = ProjectSettings {
        hierarchy_mode: opt.global_labels.hierarchy_mode(),
        ..Default::default()
    };
    // the not-fitted parts with the unique-id path of their component (the PCB link's)
    let mut uid_of: HashMap<&str, &str> = HashMap::new();
    for l in links.values() {
        uid_of.insert(l.designator.as_str(), l.unique_id.as_str());
    }
    let not_fitted = dnp_refs
        .iter()
        .filter_map(|d| uid_of.get(d.as_str()).map(|u| (d.clone(), u.to_string())))
        .collect();
    if !off_board.is_empty() {
        let shown: Vec<&str> = off_board.iter().take(20).map(String::as_str).collect();
        warnings.push(Warning::new(
            "KiCad schematic",
            format!(
                "{} parts excluded from the board in KiCad are Altium's Mechanical (in the BOM) or Graphical (not in the BOM) component kind, which Altium does not synchronize to the PCB: {}{}",
                off_board.len(),
                shown.join(", "),
                if off_board.len() > shown.len() { ", ..." } else { "" }
            ),
        ));
    }
    Ok(SchematicConversion {
        sheets: out_sheets,
        settings,
        links,
        warnings,
        not_fitted,
    })
}

/// KiCad's text height of the smaller labels, mm.
pub const SMALL_TEXT_MM: f64 = 1.016;

/// Colour of the cross over a "do not populate" part (Altium BGR: red), as KiCad's DNP marker.
pub const DNP_CROSS_COLOR: u32 = 255;

/// Altium's standard sheet style whose name is KiCad's paper (either orientation, within 1 mm): 0 A4 .. 4 A0, 5 A
/// .. 9 E; 0 for any other size (Altium's default style, A4). Only the name shown in the title block's Size cell
/// depends on it: the sheet keeps KiCad's size as a custom sheet.
pub fn altium_sheet_style(paper: Mm) -> u8 {
    const SIZES: [(f64, f64, u8); 10] = [
        (297.0, 210.0, 0),
        (420.0, 297.0, 1),
        (594.0, 420.0, 2),
        (841.0, 594.0, 3),
        (1189.0, 841.0, 4),
        (279.4, 215.9, 5),
        (431.8, 279.4, 6),
        (558.8, 431.8, 7),
        (863.6, 558.8, 8),
        (1117.6, 863.6, 9),
    ];
    let (long, short) = (paper[0].max(paper[1]), paper[0].min(paper[1]));
    SIZES
        .iter()
        .find(|(l, s, _)| (long - l).abs() <= 1.0 && (short - s).abs() <= 1.0)
        .map_or(0, |x| x.2)
}

/// Margin of the cross over a part that is not fitted beyond its body box: the part's longest pin, within these
/// limits (Coord: 50 and 200 mil).
pub const DNP_CROSS_MARGIN_MIN: Coord = 500_000;
pub const DNP_CROSS_MARGIN_MAX: Coord = 2_000_000;

/// Altium line width of the cross (0 smallest, 1 small, 2 medium, 3 large): small, the nearest to KiCad's
/// 18 mil stroke that leaves the part readable under it (medium hid a capacitor's plates, polish review).
pub const DNP_CROSS_LINE_WIDTH: u8 = 1;

/// Corner and end points of graphics, Coord.
fn graphics_points(gs: &[Graphic]) -> Vec<Point> {
    let mut pts: Vec<Point> = Vec::new();
    for g in gs {
        match g {
            Graphic::Rectangle {
                corner1, corner2, ..
            } => pts.extend([*corner1, *corner2]),
            Graphic::Line { start, end, .. } => pts.extend([*start, *end]),
            Graphic::Polyline { points, .. } | Graphic::Polygon { points, .. } => {
                pts.extend(points.iter().copied())
            }
            Graphic::Arc { center, radius, .. } => pts.extend([
                Point::new(center.x - radius, center.y - radius),
                Point::new(center.x + radius, center.y + radius),
            ]),
            Graphic::Ellipse {
                center,
                radius_x,
                radius_y,
                ..
            } => pts.extend([
                Point::new(center.x - radius_x, center.y - radius_y),
                Point::new(center.x + radius_x, center.y + radius_y),
            ]),
            Graphic::Label { .. } => {}
        }
    }
    pts
}

/// Altium's standard title block filled with KiCad's: the sheet parameters (`Title`, `Revision`, `DocumentNumber`
/// = KiCad's sheet path, `SheetNumber`, `SheetTotal`, `Date`, `CompanyName`, `Comment<k>`) and the special strings
/// placed in the block's cells. Measured (polish probe, 2026-11-15): the block shows a parameter's value only
/// where a `=<name>` text stands in it, and its Date row always shows Altium's current date, so KiCad's date and
/// company stand on the Title row's right and the comments in lines just above the block.
fn title_block(
    sh: &mut Sheet,
    fonts: &mut Fonts,
    s: &KSheet,
    sheet_count: usize,
    obj: &str,
    warnings: &mut Vec<Warning>,
) {
    let tb = &s.title_block;
    sh.title_block = true;
    let path = if s.path_names.is_empty() {
        "/".to_string()
    } else {
        s.path_names.clone()
    };
    // a title block text is one line of a record: the record separator and control characters (a line break) would
    // make the writer refuse the whole sheet, so they are replaced here and said so
    let mut replaced = 0usize;
    let mut clean = |v: &str| -> String {
        let out: String = v
            .chars()
            .map(|c| match c {
                '|' => '/',
                c if c.is_control() => ' ',
                c => c,
            })
            .collect();
        if out != v {
            replaced += 1;
        }
        out
    };
    let mut params: Vec<(String, String)> = vec![
        ("Title".into(), clean(&tb.title)),
        ("Revision".into(), clean(&tb.rev)),
        ("Date".into(), clean(&tb.date)),
        ("CompanyName".into(), clean(&tb.company)),
        ("DocumentNumber".into(), clean(&path)),
        ("SheetNumber".into(), clean(&s.page)),
        ("SheetTotal".into(), sheet_count.to_string()),
    ];
    // KiCad numbers its comments 1..9, each once
    let mut comments: Vec<(i64, String)> = Vec::new();
    let mut dropped = 0usize;
    for (n, c) in &tb.comments {
        if (1..=9).contains(n) && !comments.iter().any(|(m, _)| m == n) {
            comments.push((*n, clean(c)));
        } else {
            dropped += 1;
        }
    }
    for (n, c) in &comments {
        params.push((format!("Comment{n}"), c.clone()));
    }
    if replaced > 0 {
        warnings.push(Warning::new(
            obj,
            format!(
                "{replaced} title block texts held '|' or control characters: replaced by '/' and spaces"
            ),
        ));
    }
    if dropped > 0 {
        warnings.push(Warning::new(
            obj,
            format!(
                "{dropped} title block comments with a number outside 1..9 or given twice not written"
            ),
        ));
    }
    let mil = |m: i64| m * 10_000;
    // the title in a font that fits the block (at most the size of KiCad's 1.27 mm text)
    let room = TITLE_BLOCK_W - mil(200);
    let mut title_pt = fonts.base_pt;
    while title_pt > 4 && text_width(tb.title.chars().count(), title_pt) > room {
        title_pt -= 1;
    }
    let title_font = fonts.id_pt(title_pt);
    let small = fonts.id(SMALL_TEXT_MM);
    let x0 = sh.width - TITLE_BLOCK_W;
    let mut texts: Vec<(Point, String, u32)> = vec![
        (
            Point::new(x0 + mil(100), mil(560)),
            "=Title".into(),
            title_font,
        ),
        (
            Point::new(x0 + mil(600), mil(240)),
            "=DocumentNumber".into(),
            small,
        ),
        (
            Point::new(x0 + mil(2600), mil(240)),
            "=Revision".into(),
            small,
        ),
        (
            Point::new(x0 + mil(2280), mil(120)),
            "=SheetNumber".into(),
            small,
        ),
        (
            Point::new(x0 + mil(2440), mil(120)),
            "=SheetTotal".into(),
            small,
        ),
    ];
    if !tb.company.is_empty() {
        texts.push((
            Point::new(x0 + mil(1200), mil(720)),
            "=CompanyName".into(),
            small,
        ));
    }
    if !tb.date.is_empty() {
        texts.push((Point::new(x0 + mil(2600), mil(720)), "=Date".into(), small));
    }
    for (k, (n, _)) in comments.iter().enumerate() {
        texts.push((
            Point::new(x0 + mil(50), TITLE_BLOCK_H + mil(40 + 90 * k as i64)),
            format!("=Comment{n}"),
            small,
        ));
    }
    for (location, text, font_id) in texts {
        sh.graphics.push(Graphic::Label {
            location,
            text,
            font_id,
            orientation: 0,
        });
    }
    sh.parameters = params;
}

fn sym_graphic(fr: &SheetFrame, at: Mm, rot: f64, mirror: &str, g: &KSymGraphic) -> Graphic {
    let p = |q: Mm| fr.pt_off(at, place(q, rot, mirror));
    match g {
        KSymGraphic::Rectangle { start, end, filled } => {
            let (a, b) = (p(*start), p(*end));
            Graphic::Rectangle {
                corner1: Point::new(a.x.min(b.x), a.y.min(b.y)),
                corner2: Point::new(a.x.max(b.x), a.y.max(b.y)),
                line_width: 1,
                solid: *filled,
            }
        }
        KSymGraphic::Polyline { points, filled } => {
            let pts: Vec<Point> = points.iter().map(|q| p(*q)).collect();
            if *filled && pts.len() >= 3 {
                Graphic::Polygon {
                    points: pts,
                    line_width: 1,
                    solid: true,
                }
            } else {
                Graphic::Polyline {
                    points: pts,
                    line_width: 1,
                }
            }
        }
        KSymGraphic::Circle {
            center,
            radius,
            filled,
        } => {
            let r = mm_to_coord(*radius);
            Graphic::Ellipse {
                center: p(*center),
                radius_x: r,
                radius_y: r,
                solid: *filled,
                line_width: 1,
            }
        }
        KSymGraphic::Arc { start, mid, end } => {
            let f = |q: Mm| {
                let pt = p(q);
                (pt.x as f64, pt.y as f64)
            };
            match crate::geom::arc_ccw(f(*start), f(*mid), f(*end)) {
                Some((cx, cy, r, sa, ea)) => Graphic::Arc {
                    center: Point::new(cx.round() as Coord, cy.round() as Coord),
                    radius: r.round() as Coord,
                    start_angle: sa,
                    end_angle: ea,
                    line_width: 1,
                },
                None => Graphic::Line {
                    start: p(*start),
                    end: p(*end),
                    line_width: 1,
                    color: 0,
                },
            }
        }
        KSymGraphic::Text {
            at: t,
            text,
            rotation,
        } => Graphic::Label {
            location: p(*t),
            text: text.clone(),
            font_id: 1,
            orientation: quarter(*rotation + rot),
        },
    }
}

fn sheet_graphic(fr: &SheetFrame, g: &KSymGraphic) -> Graphic {
    // sheet coordinates are y down: place() with no rotation and negate y through pt()
    let p = |q: Mm| fr.pt(q);
    match g {
        KSymGraphic::Rectangle { start, end, filled } => {
            let (a, b) = (p(*start), p(*end));
            Graphic::Rectangle {
                corner1: Point::new(a.x.min(b.x), a.y.min(b.y)),
                corner2: Point::new(a.x.max(b.x), a.y.max(b.y)),
                line_width: 1,
                solid: *filled,
            }
        }
        KSymGraphic::Polyline { points, filled } => {
            let pts: Vec<Point> = points.iter().map(|q| p(*q)).collect();
            if *filled && pts.len() >= 3 {
                Graphic::Polygon {
                    points: pts,
                    line_width: 1,
                    solid: true,
                }
            } else {
                Graphic::Polyline {
                    points: pts,
                    line_width: 1,
                }
            }
        }
        KSymGraphic::Circle {
            center,
            radius,
            filled,
        } => {
            let r = mm_to_coord(*radius);
            Graphic::Ellipse {
                center: p(*center),
                radius_x: r,
                radius_y: r,
                solid: *filled,
                line_width: 1,
            }
        }
        KSymGraphic::Arc { start, mid, end } => {
            let f = |q: Mm| {
                let pt = p(q);
                (pt.x as f64, pt.y as f64)
            };
            match crate::geom::arc_ccw(f(*start), f(*mid), f(*end)) {
                Some((cx, cy, r, sa, ea)) => Graphic::Arc {
                    center: Point::new(cx.round() as Coord, cy.round() as Coord),
                    radius: r.round() as Coord,
                    start_angle: sa,
                    end_angle: ea,
                    line_width: 1,
                },
                None => Graphic::Line {
                    start: p(*start),
                    end: p(*end),
                    line_width: 1,
                    color: 0,
                },
            }
        }
        KSymGraphic::Text { at, text, rotation } => Graphic::Label {
            location: p(*at),
            text: text.clone(),
            font_id: 1,
            orientation: quarter(*rotation),
        },
    }
}
