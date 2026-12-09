//! Plain-data model of an Altium PCB document, in Altium's own terms (FORMAT_NOTES.md section 1).
//!
//! Cross references are by name / position in this model, never by record index: a primitive names its net, a
//! footprint primitive lives inside its [`Component`], poured copper lives inside its [`Polygon`]. The writer computes
//! `NET=`, `COMPONENT=`, `POLYGON=` and `INDEXFORSAVE` from the order of the lists, so a caller can reorder anything.

use crate::units::{Coord, Point};
use serde::{Deserialize, Serialize};

/// Altium layer. Tokens as written in `LAYER=`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Layer {
    Top,
    /// Mid-layer 1..=30 (signal).
    Mid(u8),
    Bottom,
    TopOverlay,
    BottomOverlay,
    TopPaste,
    BottomPaste,
    TopSolder,
    BottomSolder,
    /// Internal plane 1..=16.
    Plane(u8),
    DrillGuide,
    KeepOut,
    /// Mechanical 1..=16.
    Mechanical(u8),
    DrillDrawing,
    MultiLayer,
}

impl Layer {
    /// The `LAYER=` token; `None` when the number is out of range.
    pub fn token(self) -> Option<String> {
        Some(match self {
            Layer::Top => "TOP".into(),
            Layer::Mid(k) if (1..=30).contains(&k) => format!("MID{k}"),
            Layer::Bottom => "BOTTOM".into(),
            Layer::TopOverlay => "TOPOVERLAY".into(),
            Layer::BottomOverlay => "BOTTOMOVERLAY".into(),
            Layer::TopPaste => "TOPPASTE".into(),
            Layer::BottomPaste => "BOTTOMPASTE".into(),
            Layer::TopSolder => "TOPSOLDER".into(),
            Layer::BottomSolder => "BOTTOMSOLDER".into(),
            Layer::Plane(k) if (1..=16).contains(&k) => format!("PLANE{k}"),
            Layer::DrillGuide => "DRILLGUIDE".into(),
            Layer::KeepOut => "KEEPOUT".into(),
            Layer::Mechanical(k) if (1..=16).contains(&k) => format!("MECHANICAL{k}"),
            Layer::DrillDrawing => "DRILLDRAWING".into(),
            Layer::MultiLayer => "MULTILAYER".into(),
            _ => return None,
        })
    }

    /// Parse a `LAYER=` token.
    pub fn from_token(t: &str) -> Option<Layer> {
        let num = |p: &str| t.strip_prefix(p).and_then(|s| s.parse::<u8>().ok());
        Some(match t {
            "TOP" => Layer::Top,
            "BOTTOM" => Layer::Bottom,
            "TOPOVERLAY" => Layer::TopOverlay,
            "BOTTOMOVERLAY" => Layer::BottomOverlay,
            "TOPPASTE" => Layer::TopPaste,
            "BOTTOMPASTE" => Layer::BottomPaste,
            "TOPSOLDER" => Layer::TopSolder,
            "BOTTOMSOLDER" => Layer::BottomSolder,
            "DRILLGUIDE" => Layer::DrillGuide,
            "KEEPOUT" => Layer::KeepOut,
            "DRILLDRAWING" => Layer::DrillDrawing,
            "MULTILAYER" => Layer::MultiLayer,
            _ => {
                if let Some(k) = num("MID") {
                    Layer::Mid(k)
                } else if let Some(k) = num("PLANE") {
                    Layer::Plane(k)
                } else {
                    Layer::Mechanical(num("MECHANICAL")?)
                }
            }
        })
    }

    /// Altium's V6 layer number (what the scripting API reports as `Layer`).
    pub fn v6(self) -> u32 {
        match self {
            Layer::Top => 1,
            Layer::Mid(k) => 1 + k as u32,
            Layer::Bottom => 32,
            Layer::TopOverlay => 33,
            Layer::BottomOverlay => 34,
            Layer::TopPaste => 35,
            Layer::BottomPaste => 36,
            Layer::TopSolder => 37,
            Layer::BottomSolder => 38,
            Layer::Plane(k) => 38 + k as u32,
            Layer::DrillGuide => 55,
            Layer::KeepOut => 56,
            Layer::Mechanical(k) => 56 + k as u32,
            Layer::DrillDrawing => 73,
            Layer::MultiLayer => 74,
        }
    }

    pub fn is_signal(self) -> bool {
        matches!(self, Layer::Top | Layer::Mid(_) | Layer::Bottom)
    }
}

/// `KEEPOUTRESTRICTIONS` bits (FORMAT_NOTES 1, keep-outs).
pub mod keepout {
    /// Vias forbidden.
    pub const VIA: u8 = 1;
    /// Tracks and arcs forbidden.
    pub const TRACK: u8 = 2;
    /// Copper (fills, regions, polygons) forbidden.
    pub const COPPER: u8 = 4;
    /// SMD pads forbidden.
    pub const SMD_PAD: u8 = 8;
    /// Through-hole pads forbidden.
    pub const TH_PAD: u8 = 16;
    /// Everything (Altium's default).
    pub const ALL: u8 = 31;
}

/// A vertex of a contour; when `arc` is set the edge from this vertex to the next one is that arc (CCW from
/// `start_angle` to `end_angle`), else a straight line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Vertex {
    pub p: Point,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arc: Option<ArcEdge>,
}

impl Vertex {
    pub fn line(x: Coord, y: Coord) -> Self {
        Vertex {
            p: Point::new(x, y),
            arc: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArcEdge {
    pub center: Point,
    pub radius: Coord,
    /// Degrees, CCW from +x.
    pub start_angle: f64,
    pub end_angle: f64,
}

/// A filled shape: outer contour (lines and arcs) and holes (straight-edged; Altium stores holes as point lists).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Shape {
    pub outer: Vec<Vertex>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub holes: Vec<Vec<Point>>,
}

impl Shape {
    pub fn from_points(outer: &[Point], holes: Vec<Vec<Point>>) -> Self {
        Shape {
            outer: outer.iter().map(|p| Vertex { p: *p, arc: None }).collect(),
            holes,
        }
    }
}

/// Dielectric below a copper layer (`LAYER<n>DIEL*`) or a surface layer (`TOP*` / `BOTTOM*`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dielectric {
    /// 0 core, 1 prepreg, 3 surface material (solder resist / coverlay).
    pub kind: u8,
    pub thickness: Coord,
    pub dk: f64,
    pub material: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CopperLayer {
    pub name: String,
    pub thickness: Coord,
}

/// The layer stack: copper top to bottom, `dielectrics[i]` sits between copper i and i + 1.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LayerStack {
    pub copper: Vec<CopperLayer>,
    pub dielectrics: Vec<Dielectric>,
    pub top_surface: Option<Dielectric>,
    pub bottom_surface: Option<Dielectric>,
}

impl LayerStack {
    /// Altium layer of copper index i (0 = top).
    pub fn copper_layer(&self, i: usize) -> Option<Layer> {
        let n = self.copper.len();
        if i >= n {
            None
        } else if i == 0 {
            Some(Layer::Top)
        } else if i == n - 1 {
            Some(Layer::Bottom)
        } else {
            Some(Layer::Mid(i as u8))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MechanicalLayer {
    /// 1..=16.
    pub number: u8,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Net {
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetClass {
    pub name: String,
    /// Net names.
    pub members: Vec<String>,
}

/// Design rules (DXPRule records; Altium makes the legacy Rule copy). Lengths in Coord.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Rule {
    Width {
        name: String,
        scope: String,
        min: Coord,
        preferred: Coord,
        max: Coord,
        priority: u32,
    },
    Clearance {
        name: String,
        scope1: String,
        scope2: String,
        gap: Coord,
        priority: u32,
    },
    RoutingVias {
        name: String,
        scope: String,
        width: Coord,
        hole: Coord,
        min_width: Coord,
        max_width: Coord,
        min_hole: Coord,
        max_hole: Coord,
        priority: u32,
    },
    /// Any other rule kind with its value fields as Altium names them (values already formatted).
    Other {
        kind: String,
        name: String,
        scope1: String,
        scope2: String,
        priority: u32,
        fields: Vec<(String, String)>,
        #[serde(default = "enabled")]
        enabled: bool,
    },
}

fn enabled() -> bool {
    true
}

/// Link of a PCB component to its schematic part (FORMAT_NOTES 1, component).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SourceLink {
    pub designator: String,
    /// `\<sheet symbol ids>\<component UNIQUEID>`.
    pub unique_id: String,
    pub hierarchical_path: String,
    pub lib_reference: String,
    #[serde(default)]
    pub footprint_library: String,
    #[serde(default)]
    pub component_library: String,
    #[serde(default)]
    pub description: String,
}

/// Pad copper shape kinds of the simple / full-stack modes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PadShape {
    /// Circle when x == y, else obround (KiCad oval).
    Round,
    Rectangle,
    Octagonal,
    /// Corner radius in percent of half the smaller side (100 = fully round ends).
    RoundedRectangle {
        corner_pct: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PadSize {
    pub shape: PadShape,
    pub x: Coord,
    pub y: Coord,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum HoleKind {
    Round,
    Square,
    /// Slot of `length` along the pad's x axis turned by `rotation` degrees; the hole size is its width.
    Slot {
        length: Coord,
        rotation: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hole {
    pub size: Coord,
    pub kind: HoleKind,
    pub plated: bool,
}

/// A copper shape a pad stands for (KiCad custom, chamfered or trapezoid pads): written as the anchor pad plus one
/// region per layer, with the pad's net and component (TESTED form, FORMAT_NOTES 1, pads).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomPadShape {
    pub shape: Shape,
    /// Further copper polygons of the same pad (KiCad custom pads whose primitives are not merged into one
    /// outline): each is written like `shape`, on the same layers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra: Vec<Shape>,
    /// Copper and mask / paste layers that carry the shape.
    pub layers: Vec<Layer>,
}

/// Solder / paste mask opening of a pad (`SOLDERMASKEXPANSIONMODE` / `PASTEMASKEXPANSIONMODE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum Expansion {
    /// From the design rule.
    #[default]
    Rule,
    /// Manual expansion beyond the pad shape.
    Manual(Coord),
    /// No opening (`None`, Altium's mode for tracks and vias).
    NoOpening,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pad {
    pub name: String,
    /// TOP / BOTTOM for SMD, MULTILAYER for through-hole.
    pub layer: Layer,
    pub position: Point,
    pub rotation: f64,
    #[serde(default)]
    pub net: Option<String>,
    /// Simple mode (PADMODE=0): one shape for all layers.
    pub size: PadSize,
    /// Full-stack mode (PADMODE=2): top / mid / bottom shapes differ.
    #[serde(default)]
    pub stack: Option<[PadSize; 3]>,
    #[serde(default)]
    pub hole: Option<Hole>,
    #[serde(default)]
    pub mask: Expansion,
    #[serde(default)]
    pub paste: Expansion,
    #[serde(default)]
    pub custom: Option<CustomPadShape>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub layer: Layer,
    #[serde(default)]
    pub net: Option<String>,
    pub start: Point,
    pub end: Point,
    pub width: Coord,
    /// Keep-out restrictions when the track is a keep-out.
    #[serde(default)]
    pub keepout: Option<u8>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Arc {
    pub layer: Layer,
    #[serde(default)]
    pub net: Option<String>,
    pub center: Point,
    pub radius: Coord,
    /// Degrees CCW from +x; the arc runs CCW from start to end.
    pub start_angle: f64,
    pub end_angle: f64,
    pub width: Coord,
    #[serde(default)]
    pub keepout: Option<u8>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Via {
    #[serde(default)]
    pub net: Option<String>,
    pub position: Point,
    pub diameter: Coord,
    pub hole: Coord,
    pub start_layer: Layer,
    pub end_layer: Layer,
    #[serde(default)]
    pub tented_top: bool,
    #[serde(default)]
    pub tented_bottom: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fill {
    pub layer: Layer,
    #[serde(default)]
    pub net: Option<String>,
    pub corner1: Point,
    pub corner2: Point,
    pub rotation: f64,
    #[serde(default)]
    pub keepout: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RegionKind {
    Copper,
    /// Polygon pour cut-out.
    PolygonCutout,
    /// Board cut-out (hole through the board).
    BoardCutout,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Region {
    pub layer: Layer,
    #[serde(default)]
    pub net: Option<String>,
    pub kind: RegionKind,
    pub shape: Shape,
    #[serde(default)]
    pub keepout: Option<u8>,
    #[serde(default)]
    pub name: String,
}

/// A polygon pour with the copper it has poured (one region per poured island, with holes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Polygon {
    pub name: String,
    pub layer: Layer,
    #[serde(default)]
    pub net: Option<String>,
    /// Closed outline (the writer repeats the first vertex).
    pub outline: Vec<Vertex>,
    pub pour_over: bool,
    pub remove_dead: bool,
    pub grid: Coord,
    pub track_width: Coord,
    pub min_prim_length: Coord,
    pub pour_index: u32,
    /// Poured copper. Empty = the polygon is written unpoured.
    pub poured: Vec<Shape>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextRole {
    Free,
    Designator,
    Comment,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Text {
    pub layer: Layer,
    /// Lower-left corner of the text (Altium's anchor for stroke text), before rotation.
    pub position: Point,
    pub height: Coord,
    /// Stroke width.
    pub width: Coord,
    pub rotation: f64,
    pub mirror: bool,
    pub text: String,
    pub role: TextRole,
    /// TrueType font name; None = Altium's stroke font.
    #[serde(default)]
    pub font_name: Option<String>,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
}

/// Extruded 3D body (the ASCII form cannot embed STEP models).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComponentBody {
    pub layer: Layer,
    pub outline: Vec<Point>,
    pub standoff: Coord,
    pub overall_height: Coord,
    #[serde(default)]
    pub name: String,
    /// Body colour as Altium's BGR integer.
    #[serde(default = "default_body_color")]
    pub color: u32,
}

fn default_body_color() -> u32 {
    12_632_256
}

/// Primitive lists, used at board level (free primitives) and inside components.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Primitives {
    #[serde(default)]
    pub pads: Vec<Pad>,
    #[serde(default)]
    pub tracks: Vec<Track>,
    #[serde(default)]
    pub arcs: Vec<Arc>,
    #[serde(default)]
    pub vias: Vec<Via>,
    #[serde(default)]
    pub fills: Vec<Fill>,
    #[serde(default)]
    pub regions: Vec<Region>,
    #[serde(default)]
    pub texts: Vec<Text>,
    #[serde(default)]
    pub bodies: Vec<ComponentBody>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Component {
    pub designator: String,
    /// TOP or BOTTOM.
    pub layer: Layer,
    /// Footprint reference point.
    pub position: Point,
    pub rotation: f64,
    /// Footprint name.
    pub pattern: String,
    #[serde(default)]
    pub comment: String,
    pub name_on: bool,
    pub comment_on: bool,
    #[serde(default)]
    pub source: SourceLink,
    #[serde(default)]
    pub unique_id: Option<String>,
    #[serde(default)]
    pub height: Coord,
    /// `COMPONENTKIND`: 0 standard, 1 mechanical, 2 graphical, 3 net tie (in BOM), 4 net tie (no BOM),
    /// 5 standard (no BOM), 6 jumper. Net-tie components may short their own pads.
    #[serde(default)]
    pub kind: u8,
    /// Component parameters (`ParamItem` records, `PRIMITIVEINDEX=Component#<n>`, as Altium's own saves carry the
    /// parameters its Import Changes copies from the schematic): (name, value).
    #[serde(default)]
    pub parameters: Vec<(String, String)>,
    pub primitives: Primitives,
}

/// The whole PCB document.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Board {
    /// Absolute position of the board origin marker (ORIGINX / ORIGINY).
    pub origin: Point,
    /// Closed board outline (first vertex not repeated).
    pub outline: Vec<Vertex>,
    /// Board cut-outs (holes through the board inside the outline).
    #[serde(default)]
    pub cutouts: Vec<Shape>,
    pub stack: LayerStack,
    #[serde(default)]
    pub mechanical_layers: Vec<MechanicalLayer>,
    pub nets: Vec<Net>,
    #[serde(default)]
    pub net_classes: Vec<NetClass>,
    #[serde(default)]
    pub rules: Vec<Rule>,
    pub components: Vec<Component>,
    #[serde(default)]
    pub polygons: Vec<Polygon>,
    /// Primitives that belong to no component.
    #[serde(default)]
    pub free: Primitives,
    /// Design rule checker: stop after this many violations (Altium's default is 500). None = Altium's default.
    #[serde(default)]
    pub drc_max_violations: Option<u32>,
}
