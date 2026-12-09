//! Plain-data model of an Altium schematic sheet (.SchDoc), in Altium's own terms (FORMAT_NOTES.md section 2).
//!
//! Coordinates are absolute sheet coordinates in [`Coord`] (1/10000 mil, y up). The writer turns them into the
//! 10-mil unit plus `_FRAC`. Ownership (`OWNERINDEX`) is structural here: a pin lives in its component, an entry in
//! its sheet symbol; the writer numbers the records.

use crate::units::{Coord, Point};
use serde::{Deserialize, Serialize};

/// Font table entry (`FONTIDCOUNT`, `SIZE<k>`, `FONTNAME<k>` ...). FONTID 1 is the first entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Font {
    pub name: String,
    /// Point size.
    pub size: u32,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
}

/// 90-degree orientation, counter-clockwise (0 = 0 deg, 1 = 90, 2 = 180, 3 = 270).
pub type Orientation = u8;

/// Pin electrical type (`ELECTRICAL=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PinElectrical {
    Input = 0,
    InputOutput = 1,
    Output = 2,
    OpenCollector = 3,
    Passive = 4,
    HiZ = 5,
    OpenEmitter = 6,
    Power = 7,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pin {
    /// Part number this pin belongs to (1-based). Altium has no pin common to all parts (a pin written with
    /// OWNERPARTID=-1 is not compiled, measured): the writer refuses 0.
    pub owner_part: u32,
    /// Body end of the pin; the electrical end is `length` further along `orientation`.
    pub location: Point,
    pub length: Coord,
    /// Direction from the body end to the electrical end: 0 right, 1 up, 2 left, 3 down.
    pub orientation: Orientation,
    pub name: String,
    pub designator: String,
    pub electrical: PinElectrical,
    pub name_visible: bool,
    pub number_visible: bool,
    /// Hidden pin (KiCad invisible power pin); `hidden_net` names the net it joins.
    #[serde(default)]
    pub hidden: bool,
    #[serde(default)]
    pub hidden_net: Option<String>,
    /// Where and in which font the pin's name and number are drawn (Altium's per-pin text settings).
    #[serde(default)]
    pub text: PinText,
}

/// Per-pin text settings (`PinName_PositionConglomerate` / `Name_CustomFontID`, `PinDesignator_PositionConglomerate`
/// / `Designator_CustomFontID`). Measured in Altium Designer 24 (polish probes, 2026-11-15): position bit 1 puts the
/// name against the body edge (about 24 mil inside it) and the number against the body end of the pin, right-aligned
/// to the body, instead of Altium's defaults (name 70 mil inside, number near the free end); bit 16 makes the
/// custom font apply (a font id alone, or with `*_FontMode`, is ignored); `*_CustomPosition_Margin` had no effect in
/// any unit tried.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinText {
    /// Name and number at the body edge (position bit 1).
    #[serde(default)]
    pub at_body: bool,
    /// Font of the name (1-based sheet font id); 0 = the sheet's system font.
    #[serde(default)]
    pub name_font: u32,
    /// Font of the number; 0 = the system font.
    #[serde(default)]
    pub number_font: u32,
}

impl Pin {
    /// The electrical (hot) end.
    pub fn hot_end(&self) -> Point {
        let l = self.length;
        let p = self.location;
        match self.orientation & 3 {
            0 => Point::new(p.x + l, p.y),
            1 => Point::new(p.x, p.y + l),
            2 => Point::new(p.x - l, p.y),
            _ => Point::new(p.x, p.y - l),
        }
    }
}

/// Body graphics of a component part, and free graphics of a sheet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Graphic {
    Rectangle {
        corner1: Point,
        corner2: Point,
        line_width: u8,
        solid: bool,
    },
    Line {
        start: Point,
        end: Point,
        line_width: u8,
        /// Altium colour (BGR); 0 = the writer's default line colour.
        #[serde(default)]
        color: u32,
    },
    Polyline {
        points: Vec<Point>,
        line_width: u8,
    },
    Polygon {
        points: Vec<Point>,
        line_width: u8,
        solid: bool,
    },
    /// Arc CCW from `start_angle` to `end_angle` (degrees).
    Arc {
        center: Point,
        radius: Coord,
        start_angle: f64,
        end_angle: f64,
        line_width: u8,
    },
    Ellipse {
        center: Point,
        radius_x: Coord,
        radius_y: Coord,
        solid: bool,
        line_width: u8,
    },
    Label {
        location: Point,
        text: String,
        font_id: u32,
        orientation: Orientation,
    },
}

/// A part graphic with the part it belongs to (0 = all parts).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartGraphic {
    pub owner_part: u32,
    pub graphic: Graphic,
}

/// Designator or parameter text of a component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Parameter {
    pub name: String,
    pub text: String,
    pub location: Point,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default)]
    pub orientation: Orientation,
    #[serde(default = "one")]
    pub font_id: u32,
    /// Text placement about the location (`JUSTIFICATION`, as [`NetLabel::justification`]: row x 3 + column, rows
    /// bottom / centre / top, columns left / centre / right; 0 = bottom-left, 4 = centre). Measured in Altium
    /// Designer 24: records 34 and 41 take the field (the review's RX32 runs, 2026-11-15).
    #[serde(default)]
    pub justification: u8,
}

fn one() -> u32 {
    1
}

/// Footprint implementation (records 44 / 45 / 46 / 48).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Footprint {
    pub model_name: String,
    #[serde(default)]
    pub description: String,
}

/// Altium's component kind (`COMPONENTKIND` 1..4, `COMPONENTKINDVERSION2` for the kinds after 4, as Altium's own
/// sheets carry them: `COMPONENTKIND=1`, `COMPONENTKIND=4` and `COMPONENTKINDVERSION2=5` in the examples of Altium
/// Designer 24). Measured in Altium Designer 24 (polish probe, 2026-11-15): `COMPONENTKINDVERSION2=5` and
/// `COMPONENTKIND=5` both read back as 5, "Standard (No BOM)"; polish review: `COMPONENTKIND=1` / `2` read back as
/// 1 "Mechanical" / 2 "Graphical", and Altium's component mapping leaves both out of the board's side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComponentKind {
    #[default]
    Standard,
    /// Mechanical: in the bill of materials, not on the board (not synchronized to the PCB).
    Mechanical,
    /// Graphical: neither in the bill of materials nor on the board.
    Graphical,
    /// Standard (No BOM): a part that is placed and routed but left out of the bill of materials.
    StandardNoBom,
    /// Net Tie (In BOM): the part's footprint may short its own pads (KiCad's net-tie footprints). Altium's Import
    /// Changes compares this kind with the PCB component's kind (`COMPONENTKIND=3`).
    NetTie,
    /// Net Tie (No BOM).
    NetTieNoBom,
}

/// One placed part of a component. A multi-part component is several of these with the same designator, each
/// with its own `current_part` and `unique_id`, each carrying the pins and graphics of every part (Altium's form).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SchComponent {
    pub lib_reference: String,
    #[serde(default)]
    pub description: String,
    /// Number of parts in the component (the writer writes `PARTCOUNT` = parts + 1, as Altium does).
    pub part_count: u32,
    /// The part this placement shows (1-based).
    pub current_part: u32,
    pub location: Point,
    #[serde(default)]
    pub orientation: Orientation,
    #[serde(default)]
    pub mirrored: bool,
    pub unique_id: String,
    pub designator: Parameter,
    /// Comment first (`NAME=Comment`), then other parameters.
    #[serde(default)]
    pub parameters: Vec<Parameter>,
    #[serde(default)]
    pub footprint: Option<Footprint>,
    pub pins: Vec<Pin>,
    #[serde(default)]
    pub graphics: Vec<PartGraphic>,
    #[serde(default)]
    pub kind: ComponentKind,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Wire {
    pub points: Vec<Point>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BusEntry {
    pub location: Point,
    pub corner: Point,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetLabel {
    pub location: Point,
    pub text: String,
    #[serde(default)]
    pub orientation: Orientation,
    /// Text placement about the location (`JUSTIFICATION`, Altium's TTextJustification: 0 bottom-left, 2
    /// bottom-right, ...); the connection point stays at the location.
    #[serde(default)]
    pub justification: u8,
    /// Font of the text (`FONTID`, 1-based index into the sheet's fonts).
    #[serde(default = "one")]
    pub font_id: u32,
}

/// Power port style (`STYLE=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PowerStyle {
    Circle = 0,
    Arrow = 1,
    Bar = 2,
    Wave = 3,
    PowerGround = 4,
    SignalGround = 5,
    Earth = 6,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerPort {
    pub location: Point,
    pub text: String,
    pub style: PowerStyle,
    #[serde(default)]
    pub orientation: Orientation,
    #[serde(default = "yes")]
    pub show_net_name: bool,
}

fn yes() -> bool {
    true
}

/// Port I/O type (`IOTYPE=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortIo {
    Unspecified = 0,
    Output = 1,
    Input = 2,
    Bidirectional = 3,
}

/// Port: connection points at `location` and `location + width` along x (horizontal) or along y, upwards
/// (`vertical`, Altium's styles 4..7).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Port {
    pub location: Point,
    pub name: String,
    pub width: Coord,
    pub io: PortIo,
    #[serde(default)]
    pub unique_id: Option<String>,
    #[serde(default)]
    pub vertical: bool,
}

/// Side of a sheet symbol (`SIDE=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Left = 0,
    Right = 1,
    Top = 2,
    Bottom = 3,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SheetEntry {
    pub side: Side,
    /// Distance from the symbol's top (left / right sides) or left edge (top / bottom), Coord.
    pub distance: Coord,
    pub name: String,
    pub io: PortIo,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SheetSymbol {
    /// Top-left corner.
    pub location: Point,
    pub size_x: Coord,
    pub size_y: Coord,
    pub unique_id: String,
    pub sheet_name: String,
    /// File name of the child sheet, relative to the project.
    pub file_name: String,
    pub entries: Vec<SheetEntry>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextFrame {
    pub corner1: Point,
    pub corner2: Point,
    /// Lines separated by '\n' (written as `~1`).
    pub text: String,
    #[serde(default = "yes")]
    pub show_border: bool,
    #[serde(default = "one")]
    pub font_id: u32,
}

/// One .SchDoc.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sheet {
    /// File name in the project (`power.SchDoc`).
    pub file_name: String,
    /// Header UNIQUEID (= the project's DocumentUniqueId).
    pub unique_id: String,
    /// Sheet size (custom sheet), Coord.
    pub width: Coord,
    pub height: Coord,
    pub fonts: Vec<Font>,
    #[serde(default)]
    pub components: Vec<SchComponent>,
    #[serde(default)]
    pub wires: Vec<Wire>,
    #[serde(default)]
    pub buses: Vec<Wire>,
    #[serde(default)]
    pub bus_entries: Vec<BusEntry>,
    #[serde(default)]
    pub junctions: Vec<Point>,
    #[serde(default)]
    pub net_labels: Vec<NetLabel>,
    #[serde(default)]
    pub power_ports: Vec<PowerPort>,
    #[serde(default)]
    pub ports: Vec<Port>,
    #[serde(default)]
    pub sheet_symbols: Vec<SheetSymbol>,
    #[serde(default)]
    pub no_ercs: Vec<Point>,
    /// Free graphics and labels of the sheet.
    #[serde(default)]
    pub graphics: Vec<Graphic>,
    #[serde(default)]
    pub text_frames: Vec<TextFrame>,
    /// Draw Altium's standard title block (`TITLEBLOCKON`): 3500 x 800 mil in the sheet's lower-right corner,
    /// measured; it shows the values of special strings (`=Title`, ...) placed in its cells as sheet graphics.
    #[serde(default)]
    pub title_block: bool,
    /// Altium's standard sheet style (`SHEETSTYLE`: 0 A4, 1 A3, 2 A2, 3 A1, 4 A0, 5 A, 6 B, 7 C, 8 D, 9 E). The
    /// sheet is drawn at `width` x `height` (custom sheet) whatever the style; the title block's Size cell shows
    /// the style's name (measured, polish review 2026-11-15: "A4" stood on KiCad's A0 sheets without it).
    #[serde(default)]
    pub sheet_style: u8,
    /// Sheet parameters (`Title`, `Revision`, `SheetNumber`, ...), written as parameter records of the sheet.
    #[serde(default)]
    pub parameters: Vec<(String, String)>,
}
