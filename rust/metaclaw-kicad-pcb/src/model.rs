//! The typed board model. Every item names the tree node it was read from (`node`); anything the model does
//! not interpret stays in the tree, untouched. Coordinates are millimetres in KiCad's board frame.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use metaclaw_kicad::NodeId;

use crate::geom::{BBox, Placement, Pt};
use crate::layers::{LayerIdx, LayerSet, Layers};
use crate::outline::Outline;
use crate::rules::EffectiveClass;
use crate::stackup::Stackup;

/// Index into `Board::nets`; 0 is the unconnected net "".
pub type NetIdx = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ItemKind {
    Footprint,
    Pad,
    Track,
    Via,
    Zone,
    Graphic,
    Text,
    Dimension,
    Group,
}

/// The stable identity of an item: KiCad's uuid where the file has one (held as a number, written back
/// in KiCad's lower-case 8-4-4-4-12 form), otherwise a key derived from the item's place:
/// `<parent key>/<head>#<n>` for the n-th item of that head under the same parent (`<head>#<n>` at the top
/// level), stable while the items before it are unchanged. A uuid that occurs a second time gets
/// `<uuid>~2` (and so on) and is listed in `Board::duplicate_keys`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ItemKey {
    Uuid(u128),
    Derived(String),
}

impl ItemKey {
    /// The key of a written key: a canonical lower-case uuid becomes `Uuid`, anything else `Derived`.
    pub fn parse(s: &str) -> ItemKey {
        let b = s.as_bytes();
        if b.len() == 36 && [8, 13, 18, 23].iter().all(|&i| b[i] == b'-') {
            let mut v: u128 = 0;
            let mut ok = true;
            for (i, &c) in b.iter().enumerate() {
                if [8, 13, 18, 23].contains(&i) {
                    continue;
                }
                let d = match c {
                    b'0'..=b'9' => c - b'0',
                    b'a'..=b'f' => c - b'a' + 10,
                    _ => {
                        ok = false;
                        break;
                    }
                };
                v = (v << 4) | d as u128;
            }
            if ok {
                return ItemKey::Uuid(v);
            }
        }
        ItemKey::Derived(s.to_string())
    }
}

impl std::fmt::Display for ItemKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ItemKey::Uuid(v) => {
                let h = format!("{v:032x}");
                write!(
                    f,
                    "{}-{}-{}-{}-{}",
                    &h[0..8],
                    &h[8..12],
                    &h[12..16],
                    &h[16..20],
                    &h[20..32]
                )
            }
            ItemKey::Derived(s) => f.write_str(s),
        }
    }
}

/// Bits of an item number (`Board::item_id`) that hold the index within its kind.
pub const ITEM_INDEX_BITS: u32 = 27;

/// The item number of a reference (see `Board::item_id`).
pub fn item_id_of(r: ItemRef) -> u32 {
    let k = Board::KINDS.iter().position(|&k| k == r.kind).unwrap_or(0) as u32;
    (k << ITEM_INDEX_BITS) | (r.index & ((1 << ITEM_INDEX_BITS) - 1))
}

/// The reference of an item number (not checked against a board).
pub fn item_ref_of(id: u32) -> Option<ItemRef> {
    let kind = *Board::KINDS.get((id >> ITEM_INDEX_BITS) as usize)?;
    Some(ItemRef {
        kind,
        index: id & ((1 << ITEM_INDEX_BITS) - 1),
    })
}

/// A typed reference to an item: its kind and its index in the board's list of that kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ItemRef {
    pub kind: ItemKind,
    pub index: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Net {
    pub name: String,
    /// The number of the file's net table (KiCad 6 to 9); KiCad 10 files name nets only.
    pub code: Option<i32>,
    pub node: Option<NodeId>,
    /// Filled by `Board::apply_rules`.
    pub class: Option<EffectiveClass>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TitleBlock {
    pub title: Option<String>,
    pub date: Option<String>,
    pub rev: Option<String>,
    pub company: Option<String>,
    /// (number, text).
    pub comments: Vec<(i64, String)>,
    pub node: Option<NodeId>,
}

/// Values of `(setup ...)` besides the stackup; everything else in it stays in the tree.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Setup {
    pub pad_to_mask_clearance: Option<f64>,
    pub solder_mask_min_width: Option<f64>,
    pub pad_to_paste_clearance: Option<f64>,
    pub pad_to_paste_clearance_ratio: Option<f64>,
    pub allow_soldermask_bridges_in_footprints: Option<bool>,
    pub aux_axis_origin: Option<Pt>,
    pub grid_origin: Option<Pt>,
    /// (front, back) of `(tenting ...)`; KiCad 6-8 write `(tenting front back)`.
    pub tenting: Option<(bool, bool)>,
    pub node: Option<NodeId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Front,
    Back,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Line {
        a: Pt,
        b: Pt,
    },
    Arc {
        start: Pt,
        mid: Pt,
        end: Pt,
    },
    Circle {
        center: Pt,
        radius: f64,
    },
    /// Axis-aligned in the frame it is given in; in board coordinates a rectangle of a rotated footprint
    /// becomes a `Poly`.
    Rect {
        a: Pt,
        b: Pt,
    },
    /// Closed polygon, arcs of the file tessellated.
    Poly {
        points: Vec<Pt>,
    },
    Bezier {
        points: [Pt; 4],
    },
}

impl Shape {
    /// The shape moved by a placement. Circles stay circles; rectangles stay rectangles when the turn is a
    /// multiple of 90 degrees (corners re-ordered), otherwise they become polygons.
    pub fn placed(&self, p: &Placement) -> Shape {
        match self {
            Shape::Line { a, b } => Shape::Line {
                a: p.apply(*a),
                b: p.apply(*b),
            },
            Shape::Arc { start, mid, end } => Shape::Arc {
                start: p.apply(*start),
                mid: p.apply(*mid),
                end: p.apply(*end),
            },
            Shape::Circle { center, radius } => Shape::Circle {
                center: p.apply(*center),
                radius: *radius,
            },
            Shape::Rect { a, b } => {
                let q = (p.angle / 90.0).round();
                if (p.angle - q * 90.0).abs() < 1e-9 {
                    let (pa, pb) = (p.apply(*a), p.apply(*b));
                    Shape::Rect {
                        a: Pt::new(pa.x.min(pb.x), pa.y.min(pb.y)),
                        b: Pt::new(pa.x.max(pb.x), pa.y.max(pb.y)),
                    }
                } else {
                    Shape::Poly {
                        points: [
                            Pt::new(a.x, a.y),
                            Pt::new(b.x, a.y),
                            Pt::new(b.x, b.y),
                            Pt::new(a.x, b.y),
                        ]
                        .iter()
                        .map(|&c| p.apply(c))
                        .collect(),
                    }
                }
            }
            Shape::Poly { points } => Shape::Poly {
                points: points.iter().map(|&c| p.apply(c)).collect(),
            },
            Shape::Bezier { points } => Shape::Bezier {
                points: points.map(|c| p.apply(c)),
            },
        }
    }

    pub fn bbox(&self) -> BBox {
        match self {
            Shape::Line { a, b } | Shape::Rect { a, b } => BBox::of_points(&[*a, *b]),
            Shape::Arc { start, mid, end } => {
                BBox::of_points(&crate::geom::arc_points(*start, *mid, *end, 0.01))
            }
            Shape::Circle { center, radius } => BBox::around(*center, *radius),
            Shape::Poly { points } => BBox::of_points(points),
            Shape::Bezier { points } => BBox::of_points(points),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Graphic {
    pub node: NodeId,
    pub key: ItemKey,
    /// Footprint index for `fp_*` graphics.
    pub owner: Option<u32>,
    /// The file's head ("gr_line", "fp_poly", ...).
    pub head: &'static str,
    pub layer: LayerIdx,
    /// In footprint-local coordinates for footprint graphics (equal to `shape` for board graphics).
    pub local: Shape,
    /// In board coordinates.
    pub shape: Shape,
    pub width: f64,
    pub fill: bool,
    pub net: NetIdx,
    pub locked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TextKind {
    /// `gr_text` on the board.
    Board,
    /// `fp_text reference|value|user`.
    Footprint(String),
    /// A footprint `property` (KiCad 8+), with its name.
    Property(String),
    /// `gr_text_box` / `fp_text_box`; the box corners are in `Text::box_points`.
    TextBox,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub node: NodeId,
    pub key: ItemKey,
    pub owner: Option<u32>,
    pub kind: TextKind,
    /// As written ("${REFERENCE}" stays as it is).
    pub text: String,
    pub local: Pt,
    pub pos: Pt,
    /// Angle as written in the file (degrees).
    pub angle: f64,
    pub layer: LayerIdx,
    /// (width, height) of a character (mm).
    pub size: (f64, f64),
    pub thickness: Option<f64>,
    pub bold: bool,
    pub italic: bool,
    pub face: Option<String>,
    /// Words of `(justify ...)`: left, right, top, bottom, mirror.
    pub justify: Vec<String>,
    pub hidden: bool,
    pub knockout: bool,
    pub box_points: Vec<Pt>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model3d {
    pub node: NodeId,
    pub path: String,
    pub offset: [f64; 3],
    pub scale: [f64; 3],
    pub rotate: [f64; 3],
    pub hide: bool,
    pub opacity: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Attributes {
    /// "smd", "through_hole" or none.
    pub kind: Option<String>,
    pub board_only: bool,
    pub exclude_from_pos_files: bool,
    pub exclude_from_bom: bool,
    pub allow_missing_courtyard: bool,
    pub dnp: bool,
    pub allow_soldermask_bridges: bool,
    /// Every word of `(attr ...)` as written.
    pub words: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Property {
    pub name: String,
    pub value: String,
    pub node: NodeId,
    /// Index into `Board::texts` of this property's text.
    pub text: Option<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Footprint {
    pub node: NodeId,
    pub key: ItemKey,
    pub lib_id: String,
    pub reference: String,
    pub value: String,
    pub properties: Vec<Property>,
    pub descr: Option<String>,
    pub tags: Option<String>,
    pub at: Pt,
    pub rotation: f64,
    pub side: Side,
    pub layer: LayerIdx,
    pub locked: bool,
    pub placed: bool,
    pub attributes: Attributes,
    /// Schematic link: `(path "/sheet-uuid/symbol-uuid")`, `(sheetname ..)`, `(sheetfile ..)`.
    pub path: Option<String>,
    pub sheetname: Option<String>,
    pub sheetfile: Option<String>,
    pub clearance: Option<f64>,
    pub solder_mask_margin: Option<f64>,
    pub solder_paste_margin: Option<f64>,
    pub solder_paste_margin_ratio: Option<f64>,
    pub zone_connect: Option<i64>,
    /// `(net_tie_pad_groups "1, 2" ...)`: pad numbers whose nets are tied inside this footprint.
    pub net_tie_pad_groups: Vec<Vec<String>>,
    pub pads: Range<u32>,
    pub graphics: Range<u32>,
    pub texts: Range<u32>,
    pub zones: Vec<u32>,
    pub dimensions: Vec<u32>,
    pub models: Vec<Model3d>,
    /// Box of pads and graphics in board coordinates.
    pub bbox: BBox,
}

impl Footprint {
    pub fn placement(&self) -> Placement {
        Placement::new(self.at, self.rotation)
    }

    /// Whether pads `a` and `b` (numbers) are in one net-tie group.
    pub fn net_tied(&self, a: &str, b: &str) -> bool {
        self.net_tie_pad_groups
            .iter()
            .any(|g| g.iter().any(|x| x == a) && g.iter().any(|x| x == b))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadKind {
    Smd,
    ThruHole,
    NpThruHole,
    Connect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadShape {
    Circle,
    Rect,
    Oval,
    Trapezoid,
    RoundRect,
    Custom,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drill {
    /// Slots are ovals of `width` x `height`; round drills have width == height.
    pub oval: bool,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Primitive {
    pub shape: Shape,
    pub width: f64,
    pub fill: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pad {
    pub node: NodeId,
    pub key: ItemKey,
    pub footprint: u32,
    pub number: String,
    pub kind: PadKind,
    pub shape: PadShape,
    /// Footprint-local position.
    pub local: Pt,
    /// Board position (the hole's centre for drilled pads).
    pub pos: Pt,
    /// Absolute orientation as written (KiCad stores pad angles including the footprint's rotation).
    pub angle: f64,
    pub size: (f64, f64),
    pub rect_delta: Option<(f64, f64)>,
    pub drill: Option<Drill>,
    /// Offset of the pad shape from the pad position (the hole's centre), in the pad's frame.
    pub offset: Pt,
    pub layers: LayerSet,
    pub net: NetIdx,
    pub pinfunction: Option<String>,
    pub pintype: Option<String>,
    pub roundrect_rratio: Option<f64>,
    pub chamfer_ratio: Option<f64>,
    /// Bits: 1 top_left, 2 top_right, 4 bottom_left, 8 bottom_right.
    pub chamfer: u8,
    pub solder_mask_margin: Option<f64>,
    pub solder_paste_margin: Option<f64>,
    pub solder_paste_margin_ratio: Option<f64>,
    pub clearance: Option<f64>,
    pub zone_connect: Option<i64>,
    pub thermal_bridge_width: Option<f64>,
    pub thermal_gap: Option<f64>,
    pub thermal_bridge_angle: Option<f64>,
    /// Custom pads: `(options (anchor rect|circle) (clearance outline|convexhull))` and the primitives in
    /// the pad frame.
    pub anchor: Option<String>,
    pub custom_clearance: Option<String>,
    pub primitives: Vec<Primitive>,
    /// `(property pad_prop_bga ...)` and similar.
    pub property: Option<String>,
    pub die_length: Option<f64>,
    pub locked: bool,
    /// KiCad 9+ padstack mode when the pad has one (per-layer shapes are not interpreted, see README).
    pub padstack_mode: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub node: NodeId,
    pub key: ItemKey,
    pub start: Pt,
    /// Set for arcs.
    pub mid: Option<Pt>,
    pub end: Pt,
    pub width: f64,
    pub layer: LayerIdx,
    pub net: NetIdx,
    pub locked: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaKind {
    Through,
    Blind,
    Buried,
    Micro,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Via {
    pub node: NodeId,
    pub key: ItemKey,
    pub kind: ViaKind,
    pub at: Pt,
    pub size: f64,
    pub drill: f64,
    /// The two layers of `(layers a b)`.
    pub from: LayerIdx,
    pub to: LayerIdx,
    /// Every copper layer from `from` to `to`.
    pub span: LayerSet,
    pub net: NetIdx,
    pub locked: bool,
    pub free: bool,
    pub remove_unused_layers: bool,
    pub keep_end_layers: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Keepout {
    /// true = not allowed.
    pub tracks: bool,
    pub vias: bool,
    pub pads: bool,
    pub copperpour: bool,
    pub footprints: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ZoneFillSettings {
    /// `(fill yes)`.
    pub filled: bool,
    /// "hatch" when hatched; solid otherwise.
    pub mode: Option<String>,
    pub thermal_gap: Option<f64>,
    pub thermal_bridge_width: Option<f64>,
    pub smoothing: Option<String>,
    pub radius: Option<f64>,
    pub island_removal_mode: Option<i64>,
    pub island_area_min: Option<f64>,
    pub hatch_thickness: Option<f64>,
    pub hatch_gap: Option<f64>,
    pub hatch_orientation: Option<f64>,
}

/// One `(filled_polygon ...)`: decoded on demand with `Board::fill_points`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FillRef {
    pub node: NodeId,
    pub pts: NodeId,
    pub layer: LayerIdx,
    pub island: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Zone {
    pub node: NodeId,
    pub key: ItemKey,
    pub owner: Option<u32>,
    pub net: NetIdx,
    pub layers: LayerSet,
    pub name: Option<String>,
    pub priority: i64,
    /// Outline polygons in board coordinates: the first is the outline, the others are holes in it (as
    /// KiCad reads them).
    pub polygons: Vec<Vec<Pt>>,
    pub keepout: Option<Keepout>,
    pub connect_pads: Option<String>,
    pub connect_clearance: Option<f64>,
    pub min_thickness: Option<f64>,
    pub hatch: Option<(String, f64)>,
    pub fill: ZoneFillSettings,
    pub fills: Vec<FillRef>,
    pub locked: bool,
    pub bbox: BBox,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dimension {
    pub node: NodeId,
    pub key: ItemKey,
    pub owner: Option<u32>,
    /// "aligned", "orthogonal", "leader", "center", "radial" (KiCad 6+).
    pub kind: String,
    pub layer: LayerIdx,
    pub points: Vec<Pt>,
    pub height: Option<f64>,
    pub text: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub node: NodeId,
    pub key: ItemKey,
    pub name: Option<String>,
    pub locked: bool,
    /// Members as written.
    pub members: Vec<ItemKey>,
    /// Members found on the board.
    pub items: Vec<ItemRef>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Counts {
    pub footprints: usize,
    pub pads: usize,
    pub segments: usize,
    pub arcs: usize,
    pub vias: usize,
    pub zones: usize,
    pub keepout_zones: usize,
    pub footprint_zones: usize,
    pub filled_polygons: usize,
    pub nets: usize,
    pub graphics: usize,
    pub board_graphics: usize,
    pub texts: usize,
    pub board_texts: usize,
    /// Board-level dimensions; those inside footprints are `footprint_dimensions`.
    pub dimensions: usize,
    pub footprint_dimensions: usize,
    pub groups: usize,
    pub models: usize,
}

/// The board: everything read from a `.kicad_pcb` tree.
#[derive(Clone, Debug, Default)]
pub struct Board {
    pub version: Option<i64>,
    pub generator: Option<String>,
    pub generator_version: Option<String>,
    /// `(general (thickness t))`.
    pub thickness: Option<f64>,
    pub paper: Option<String>,
    pub title_block: TitleBlock,
    pub layers: Layers,
    pub stackup: Stackup,
    pub setup: Setup,
    pub outline: Outline,
    pub nets: Vec<Net>,
    pub footprints: Vec<Footprint>,
    pub pads: Vec<Pad>,
    pub tracks: Vec<Track>,
    pub vias: Vec<Via>,
    pub zones: Vec<Zone>,
    pub graphics: Vec<Graphic>,
    pub texts: Vec<Text>,
    pub dimensions: Vec<Dimension>,
    pub groups: Vec<Group>,
    /// Chord tolerance used for arcs (mm).
    pub tolerance: f64,
    /// Keys that occurred more than once (the second and later items got a derived key).
    pub duplicate_keys: Vec<ItemKey>,
    pub(crate) net_index: HashMap<String, NetIdx>,
    pub(crate) keys: HashMap<ItemKey, ItemRef>,
    /// Slots of items removed by edits (`BoardEditor`); every reader skips them.
    pub(crate) dead: HashSet<ItemRef>,
    /// KiCad's order of the nets where it differs from the index (`net_rank`): a net renamed by an
    /// edit is appended to the list but keeps the place of the net it replaces.
    pub(crate) net_ranks: HashMap<NetIdx, NetIdx>,
}

impl Board {
    pub fn net(&self, i: NetIdx) -> &Net {
        &self.nets[i as usize]
    }

    /// The place of a net in KiCad's net codes as KiCad would number the board's file now (codes follow
    /// the net table, or the first mention in the file): the index, except for a net an edit renamed
    /// (it is appended to the list, but its first mention is where the replaced net's was). Ties fall
    /// to the index.
    pub fn net_rank(&self, i: NetIdx) -> (NetIdx, NetIdx) {
        (self.net_ranks.get(&i).copied().unwrap_or(i), i)
    }

    pub fn net_by_name(&self, name: &str) -> Option<NetIdx> {
        self.net_index.get(name).copied()
    }

    /// The item with this key written as text (a uuid or a derived key).
    pub fn find_key(&self, key: &str) -> Option<ItemRef> {
        self.keys.get(&ItemKey::parse(key)).copied()
    }

    pub fn find_item(&self, key: &ItemKey) -> Option<ItemRef> {
        self.keys.get(key).copied()
    }

    pub fn key_of(&self, r: ItemRef) -> &ItemKey {
        let i = r.index as usize;
        match r.kind {
            ItemKind::Footprint => &self.footprints[i].key,
            ItemKind::Pad => &self.pads[i].key,
            ItemKind::Track => &self.tracks[i].key,
            ItemKind::Via => &self.vias[i].key,
            ItemKind::Zone => &self.zones[i].key,
            ItemKind::Graphic => &self.graphics[i].key,
            ItemKind::Text => &self.texts[i].key,
            ItemKind::Dimension => &self.dimensions[i].key,
            ItemKind::Group => &self.groups[i].key,
        }
    }

    pub fn node_of(&self, r: ItemRef) -> NodeId {
        let i = r.index as usize;
        match r.kind {
            ItemKind::Footprint => self.footprints[i].node,
            ItemKind::Pad => self.pads[i].node,
            ItemKind::Track => self.tracks[i].node,
            ItemKind::Via => self.vias[i].node,
            ItemKind::Zone => self.zones[i].node,
            ItemKind::Graphic => self.graphics[i].node,
            ItemKind::Text => self.texts[i].node,
            ItemKind::Dimension => self.dimensions[i].node,
            ItemKind::Group => self.groups[i].node,
        }
    }

    pub fn len_of(&self, k: ItemKind) -> usize {
        match k {
            ItemKind::Footprint => self.footprints.len(),
            ItemKind::Pad => self.pads.len(),
            ItemKind::Track => self.tracks.len(),
            ItemKind::Via => self.vias.len(),
            ItemKind::Zone => self.zones.len(),
            ItemKind::Graphic => self.graphics.len(),
            ItemKind::Text => self.texts.len(),
            ItemKind::Dimension => self.dimensions.len(),
            ItemKind::Group => self.groups.len(),
        }
    }

    /// Every item kind in the order of `item_id`.
    pub const KINDS: [ItemKind; 9] = [
        ItemKind::Footprint,
        ItemKind::Pad,
        ItemKind::Track,
        ItemKind::Via,
        ItemKind::Zone,
        ItemKind::Graphic,
        ItemKind::Text,
        ItemKind::Dimension,
        ItemKind::Group,
    ];

    /// The item number of an item: its kind in the top bits (the position of the kind in `KINDS`, 4 bits)
    /// and its index in the list of that kind below (`ITEM_INDEX_BITS`). Numbers stay the same while a
    /// board is edited (items are appended and removed items keep their slot), so the render buffers and the
    /// pick index can be updated item by item.
    pub fn item_id(&self, r: ItemRef) -> u32 {
        item_id_of(r)
    }

    pub fn item_ref(&self, id: u32) -> Option<ItemRef> {
        let r = item_ref_of(id)?;
        ((r.index as usize) < self.len_of(r.kind)).then_some(r)
    }

    /// Live items (removed slots of an edited board not counted).
    pub fn item_count(&self) -> usize {
        Board::KINDS.iter().map(|&k| self.len_of(k)).sum::<usize>() - self.dead.len()
    }

    /// Whether the slot holds an item (false for an item removed by an edit; see `BoardEditor`).
    #[inline]
    pub fn is_live(&self, r: ItemRef) -> bool {
        self.dead.is_empty() || !self.dead.contains(&r)
    }

    #[inline]
    pub(crate) fn live(&self, kind: ItemKind, index: usize) -> bool {
        self.is_live(ItemRef {
            kind,
            index: index as u32,
        })
    }

    /// Removed slots (empty for a board read from a file).
    pub fn removed_items(&self) -> impl Iterator<Item = ItemRef> + '_ {
        self.dead.iter().copied()
    }

    pub fn footprint_by_reference(&self, reference: &str) -> Option<u32> {
        self.footprints
            .iter()
            .enumerate()
            .position(|(i, f)| f.reference == reference && self.live(ItemKind::Footprint, i))
            .map(|i| i as u32)
    }

    pub fn counts(&self) -> Counts {
        let fps = || {
            self.footprints
                .iter()
                .enumerate()
                .filter(|(i, _)| self.live(ItemKind::Footprint, *i))
                .map(|(_, f)| f)
        };
        let tracks = || {
            self.tracks
                .iter()
                .enumerate()
                .filter(|(i, _)| self.live(ItemKind::Track, *i))
                .map(|(_, t)| t)
        };
        let zones = || {
            self.zones
                .iter()
                .enumerate()
                .filter(|(i, _)| self.live(ItemKind::Zone, *i))
                .map(|(_, z)| z)
        };
        let graphics = || {
            self.graphics
                .iter()
                .enumerate()
                .filter(|(i, _)| self.live(ItemKind::Graphic, *i))
                .map(|(_, g)| g)
        };
        let texts = || {
            self.texts
                .iter()
                .enumerate()
                .filter(|(i, _)| self.live(ItemKind::Text, *i))
                .map(|(_, t)| t)
        };
        let dims = || {
            self.dimensions
                .iter()
                .enumerate()
                .filter(|(i, _)| self.live(ItemKind::Dimension, *i))
                .map(|(_, d)| d)
        };
        let n = |k: ItemKind| (0..self.len_of(k)).filter(|&i| self.live(k, i)).count();
        Counts {
            footprints: fps().count(),
            pads: n(ItemKind::Pad),
            segments: tracks().filter(|t| t.mid.is_none()).count(),
            arcs: tracks().filter(|t| t.mid.is_some()).count(),
            vias: n(ItemKind::Via),
            zones: zones().filter(|z| z.owner.is_none()).count(),
            keepout_zones: zones()
                .filter(|z| z.owner.is_none() && z.keepout.is_some())
                .count(),
            footprint_zones: zones().filter(|z| z.owner.is_some()).count(),
            filled_polygons: zones().map(|z| z.fills.len()).sum(),
            nets: self.nets.len() - 1,
            graphics: graphics().count(),
            board_graphics: graphics().filter(|g| g.owner.is_none()).count(),
            texts: texts().count(),
            board_texts: texts().filter(|t| t.owner.is_none()).count(),
            dimensions: dims().filter(|d| d.owner.is_none()).count(),
            footprint_dimensions: dims().filter(|d| d.owner.is_some()).count(),
            groups: n(ItemKind::Group),
            models: fps().map(|f| f.models.len()).sum(),
        }
    }
}
