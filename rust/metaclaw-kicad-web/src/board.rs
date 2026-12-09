//! Group 3 (feature `pcb`): the board of an open project, read side (step W1). Pure Rust, tested natively;
//! `wasm_project.rs` only converts. Shapes are the site's `lib/kicad-doc/types/board.ts` and `types/common.ts`
//! (signed at gate 0), field for field.
//!
//! What this module adds on top of `metaclaw-kicad-pcb`:
//! - **Stable ids** (`IdMap`, WAVE2.md 2.4): the crate's `item_id` is positional (kind and index), so every id
//!   that leaves the worker is rewritten to a `u32` keyed on the item's `ItemKey` (KiCad's uuid, or the crate's
//!   derived key), allocated upward and kept across model rebuilds. `itemCapacity` is reserved in blocks of
//!   16,384.
//! - **The two expansions** the page must not do (WAVE2.md 3.4): polylines (graphic strokes, zone outlines,
//!   the board outline) become one 5-float record per straight piece, and mesh runs become one item per
//!   vertex. Every array of a `Slot` is ready for `bufferData` as it is.
//! - **Zone slots** built apart from the rest: the first `layers()` answer carries no fill unless asked;
//!   afterwards `zone_step` triangulates the remaining layers in units of `ZONE_STEP_POINTS` fill points (the
//!   worker runs one unit per idle task, so hover and pick run between them) and keeps each layer's slot.
//! - Queries in the page's terms: visible and active layer (`set_view`), active-layer-first picks, anchors,
//!   members and owners, nets, find, parts, cross-probe targets, the 3D buffers with the substrate
//!   triangulated by the crate's `earcut`, and property sheets (`props.rs`).
//!
//! Two cores (step W2). A board opens **read** (`Core::Read`: the crate's `Board`, `RenderGeometry` without
//! fills and `PickIndex`, the fastest first frame). At the first edit it becomes **editable** (`Core::Edit`:
//! the crate's `BoardEditor`, which keeps the model, pick index, render geometry, copper and connectivity up
//! to date from the document's journal after every step). The read core is dropped then, so the board is held
//! once. Editing is in `board_edit.rs`.
//!
//! Since 2026-11-15 (W-V-1) the editor is never built as background work: its `open` is one call of about a
//! second on a large board (most of it triangulating every fill again), and a view request (`scene3d` for
//! the 2D -> 3D switch) that arrived during it waited for all of it. The read core answers the ratsnest, the
//! drag lines and the unrouted count itself (`ReadConnectivity`: the crate's `Copper` and `Connectivity` on
//! the read core's `Board`, built on the first such request: the same two calls the editor's `open` makes,
//! so the answers are equal), and the editor is built by the first step that edits the board.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use metaclaw_kicad::Document;
use metaclaw_kicad_pcb::geom::point_in_ring;
use metaclaw_kicad_pcb::{
    AnchorKind, BBox, Board, BoardEditor, BodySource, HoleOf, ItemKey, ItemKind, ItemRef, LayerIdx,
    LayerSet, Mesh, PickIndex, Polylines, ProjectRules, Pt, RectMode, RenderGeometry,
    RenderOptions, Scene3d, Side, StackKind, TextKind, earcut, item_ref_of,
};
use serde::Serialize;

use crate::error::{ApiError, ErrorKind};

/// "No item" (`NO_ITEM` of the site): hover misses, outline rings, an anchor without an item.
pub const NO_ITEM: u32 = u32::MAX;
/// `itemCapacity` grows in blocks of this many ids (`ITEM_CAPACITY_BLOCK`).
pub const ITEM_CAPACITY_BLOCK: u32 = 16_384;
/// `layer` of the two board-wide slots (`BOARD_WIDE_LAYER`).
pub const BOARD_WIDE_LAYER: u32 = 255;

/// Class bits of a render slot (`SLOT_CLASS`).
pub mod cls {
    pub const SEG: u32 = 1;
    pub const CIRCLE: u32 = 2;
    pub const SHAPE: u32 = 4;
    pub const ZONE: u32 = 8;
    pub const LINE: u32 = 16;
    pub const ZONE_OUTLINE: u32 = 32;
    pub const TEXT: u32 = 64;
    pub const DRILL: u32 = 128;
    /// Rule areas (keep-outs): outline and hatch, hairlines like `LINE`. Drawn in 2D only (not a physical object).
    pub const KEEPOUT: u32 = 256;
    /// Every per-layer class, in the order `layers()` answers them.
    pub const LAYER_ORDER: [u32; 8] = [SEG, CIRCLE, SHAPE, ZONE, LINE, ZONE_OUTLINE, KEEPOUT, TEXT];
    pub const LAYER_ALL: u32 = 127 | KEEPOUT;
}

/// Bits of `textFlags` beyond the justify bits 0-4 (`TEXT_FLAG`).
pub mod text_flag {
    pub const BOLD: u16 = 32;
    pub const ITALIC: u16 = 64;
    /// A footprint text that pcbnew keeps upright (`PCB_TEXT::IsKeepUpright`): every footprint text and field
    /// unless the file marks it `(unlocked yes)` (KiCad 8 and later) or `unlocked` inside its `(at ...)`
    /// (KiCad 6 and 7). The view brings its drawn angle into (-90, 90] degrees (lane B's request W-B-2).
    pub const KEEP_UPRIGHT: u16 = 128;
    pub const REFERENCE: u16 = 256;
    pub const VALUE: u16 = 512;
}

/// Floats per record of the 3D arrays (`SCENE3D_STRIDE`).
pub const DRILL3D_STRIDE: usize = 7;
pub const BODY_STRIDE: usize = 11;
/// Holes of at least this diameter are cut from the substrate faces (WAVE2.md 2.3).
pub const SUBSTRATE_HOLE_MIN: f64 = 1.0;

// ------------------------------------------------------------------------------------------------ ids

/// What one id update did, in page ids (`BoardStepPart.added` / `changed` / `removed`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdDelta {
    pub added: BTreeSet<u32>,
    pub changed: BTreeSet<u32>,
    pub removed: BTreeSet<u32>,
}

impl IdDelta {
    /// `later` happened after `self`: an id removed then added is changed, added then removed is gone.
    pub fn then(&mut self, later: IdDelta) {
        for id in later.removed {
            if self.added.remove(&id) {
                continue;
            }
            self.changed.remove(&id);
            self.removed.insert(id);
        }
        for id in later.added {
            if self.removed.remove(&id) {
                self.changed.insert(id);
            } else {
                self.added.insert(id);
            }
        }
        for id in later.changed {
            if !self.added.contains(&id) {
                self.changed.insert(id);
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.changed.is_empty() && self.removed.is_empty()
    }
}

/// Page ids (WAVE2.md 2.4). The crate's item numbers (`kind << 27 | index`) stay valid while editing, but
/// they are far above `itemCapacity` (the page's state texture is indexed by id), so each crate number maps to
/// a dense `u32`, allocated upward and never reused. The map follows the crate's numbers: an item edited in
/// place keeps its slot and so its id without a lookup. Only where the crate gives an item a new slot (an item
/// added; a footprint whose children changed in number, re-appended with new slots; an item restored by undo)
/// is the item's `ItemKey` (KiCad's uuid) looked up, so such an item gets the id its key had before.
#[derive(Clone, Debug, Default)]
pub struct IdMap {
    by_key: HashMap<ItemKey, u32>,
    next: u32,
    /// For the current model: the stable id of each item, by kind (the order of `Board::KINDS`) and index.
    per_kind: [Vec<u32>; 9],
    /// For the current model: the item of each stable id (`None` for ids of items not in it).
    refs: Vec<Option<ItemRef>>,
}

fn kind_slot(kind: ItemKind) -> usize {
    Board::KINDS.iter().position(|&k| k == kind).unwrap_or(0)
}

impl IdMap {
    /// Give every live item of `board` its id (old ids for known keys, new ones above every id so far).
    pub fn bind(&mut self, board: &Board) {
        for v in &mut self.per_kind {
            v.clear();
        }
        self.refs.fill(None);
        for kind in Board::KINDS {
            let n = board.len_of(kind);
            let slot = kind_slot(kind);
            self.per_kind[slot] = vec![NO_ITEM; n];
            for index in 0..n as u32 {
                let r = ItemRef { kind, index };
                if !board.is_live(r) {
                    continue;
                }
                let key = board.key_of(r);
                let id = match self.by_key.get(key) {
                    Some(&id) => id,
                    None => {
                        let id = self.next;
                        self.next += 1;
                        self.by_key.insert(key.clone(), id);
                        id
                    }
                };
                self.per_kind[slot][index as usize] = id;
                let at = id as usize;
                if self.refs.len() <= at {
                    self.refs.resize(at + 1, None);
                }
                self.refs[at] = Some(r);
            }
        }
    }

    /// Follow an edit: `touched` are the crate's refreshed items (changed, added, and removed as dead slots).
    /// Removed slots give up their id; new slots take the id of their key, or a new one.
    pub fn update(&mut self, board: &Board, touched: &[ItemRef]) -> IdDelta {
        let mut d = IdDelta::default();
        for kind in Board::KINDS {
            let n = board.len_of(kind);
            let v = &mut self.per_kind[kind_slot(kind)];
            if v.len() < n {
                v.resize(n, NO_ITEM);
            }
        }
        let mut freed: HashSet<u32> = HashSet::new();
        for &r in touched {
            if board.is_live(r) {
                continue;
            }
            let slot = &mut self.per_kind[kind_slot(r.kind)];
            let Some(id) = slot
                .get(r.index as usize)
                .copied()
                .filter(|&i| i != NO_ITEM)
            else {
                continue;
            };
            slot[r.index as usize] = NO_ITEM;
            if self.refs.get(id as usize).copied().flatten() == Some(r) {
                self.refs[id as usize] = None;
            }
            freed.insert(id);
        }
        for &r in touched {
            if !board.is_live(r) {
                continue;
            }
            let known = self.per_kind[kind_slot(r.kind)]
                .get(r.index as usize)
                .copied()
                .filter(|&i| i != NO_ITEM);
            let id = match known {
                Some(id) => id,
                None => {
                    let key = board.key_of(r);
                    match self.by_key.get(key) {
                        Some(&id) => id,
                        None => {
                            let id = self.next;
                            self.next += 1;
                            self.by_key.insert(key.clone(), id);
                            id
                        }
                    }
                }
            };
            let at = id as usize;
            if self.refs.len() <= at {
                self.refs.resize(at + 1, None);
            }
            let was_live = self.refs[at].is_some() || freed.contains(&id);
            if let Some(old) = self.refs[at]
                && old != r
            {
                // The key moved to a new slot while its old slot is still live (a duplicate key): the old
                // slot keeps nothing.
                self.per_kind[kind_slot(old.kind)][old.index as usize] = NO_ITEM;
            }
            self.refs[at] = Some(r);
            self.per_kind[kind_slot(r.kind)][r.index as usize] = id;
            freed.remove(&id);
            if was_live {
                d.changed.insert(id);
            } else {
                d.added.insert(id);
            }
        }
        d.removed = freed.into_iter().collect();
        d
    }

    /// Whether this key ever had an id (fresh uuids avoid every key the session has seen).
    pub fn knows(&self, key: &ItemKey) -> bool {
        self.by_key.contains_key(key)
    }

    /// Every live id now.
    pub fn live_ids(&self) -> BTreeSet<u32> {
        self.refs
            .iter()
            .enumerate()
            .filter(|(_, r)| r.is_some())
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// The stable id of a crate item number (`u32::MAX` stays `NO_ITEM`).
    pub fn stable(&self, crate_id: u32) -> u32 {
        if crate_id == u32::MAX {
            return NO_ITEM;
        }
        item_ref_of(crate_id).map_or(NO_ITEM, |r| self.of(r))
    }

    pub fn of(&self, r: ItemRef) -> u32 {
        self.per_kind[kind_slot(r.kind)]
            .get(r.index as usize)
            .copied()
            .unwrap_or(NO_ITEM)
    }

    /// The item of a stable id in the current model.
    pub fn item(&self, id: u32) -> Option<ItemRef> {
        self.refs.get(id as usize).copied().flatten()
    }

    /// Ids ever given (the highest is `allocated() - 1`).
    pub fn allocated(&self) -> u32 {
        self.next
    }

    /// `itemCapacity`: every id is below it; a multiple of `ITEM_CAPACITY_BLOCK`, at least one block.
    pub fn capacity(&self) -> u32 {
        self.next.div_ceil(ITEM_CAPACITY_BLOCK).max(1) * ITEM_CAPACITY_BLOCK
    }
}

// ---------------------------------------------------------------------------------------------- slots

/// One render slot: one (layer, class) pair, in the arrays of the site's `SlotBuffers`. Which array means
/// what depends on `cls` (see `Slot::fields`); unused arrays are empty.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Slot {
    pub layer: u32,
    pub cls: u32,
    /// Records: segments, circles, triangles, runs or holes.
    pub count: u32,
    /// `segments` (5), `circles` (3), `positions` (2), `textMetrics` (7) or `drills` (5).
    pub floats: Vec<f32>,
    /// `segmentItems`, `circleItems`, `vertexItems`, `textItems` or `drillItems` (stable ids).
    pub items: Vec<u32>,
    /// `indices` (meshes) or `textOffsets` (texts).
    pub indices: Vec<u32>,
    /// `textUtf8` or `drillPlated`.
    pub bytes: Vec<u8>,
    /// `textFlags`.
    pub flags: Vec<u16>,
}

/// Array names of a `SlotBuffers` variant, in the order (floats, items, indices, bytes, flags); `None` for an
/// array the class does not have.
pub struct SlotFields {
    pub floats: &'static str,
    pub items: &'static str,
    pub indices: Option<&'static str>,
    pub bytes: Option<&'static str>,
    pub flags: Option<&'static str>,
}

impl Slot {
    fn new(layer: u32, cls: u32) -> Slot {
        Slot {
            layer,
            cls,
            ..Slot::default()
        }
    }

    pub fn fields(cls: u32) -> SlotFields {
        match cls {
            cls::CIRCLE => SlotFields {
                floats: "circles",
                items: "circleItems",
                indices: None,
                bytes: None,
                flags: None,
            },
            cls::SHAPE | cls::ZONE => SlotFields {
                floats: "positions",
                items: "vertexItems",
                indices: Some("indices"),
                bytes: None,
                flags: None,
            },
            cls::TEXT => SlotFields {
                floats: "textMetrics",
                items: "textItems",
                indices: Some("textOffsets"),
                bytes: Some("textUtf8"),
                flags: Some("textFlags"),
            },
            cls::DRILL => SlotFields {
                floats: "drills",
                items: "drillItems",
                indices: None,
                bytes: Some("drillPlated"),
                flags: None,
            },
            _ => SlotFields {
                floats: "segments",
                items: "segmentItems",
                indices: None,
                bytes: None,
                flags: None,
            },
        }
    }

    /// Bytes of the arrays as transferred.
    pub fn byte_len(&self) -> usize {
        4 * (self.floats.len() + self.items.len() + self.indices.len())
            + self.bytes.len()
            + 2 * self.flags.len()
    }
}

/// `SEG` from a layer's segments, as they are.
fn segment_slot(layer: u32, segments: &[f32], items: &[u32], ids: &IdMap) -> Slot {
    let mut s = Slot::new(layer, cls::SEG);
    s.floats = segments.to_vec();
    s.items = items.iter().map(|&i| ids.stable(i)).collect();
    s.count = s.items.len() as u32;
    s
}

/// Polylines expanded to one 5-float record per straight piece (closed rings closed), with the line's width.
pub fn polyline_slot(layer: u32, class: u32, p: &Polylines, ids: &IdMap) -> Slot {
    let mut s = Slot::new(layer, class);
    let pieces: usize = (0..p.len())
        .map(|k| {
            let n = (p.starts[k + 1] - p.starts[k]) as usize;
            n.saturating_sub(1) + usize::from(p.closed[k] != 0 && n > 2)
        })
        .sum();
    s.floats.reserve(5 * pieces);
    s.items.reserve(pieces);
    for k in 0..p.len() {
        let (a, b) = (p.starts[k] as usize, p.starts[k + 1] as usize);
        if b < a + 2 {
            continue;
        }
        let w = p.widths[k];
        let item = ids.stable(p.items[k]);
        let pt = |i: usize| (p.coords[2 * i], p.coords[2 * i + 1]);
        let mut push = |(x1, y1): (f32, f32), (x2, y2): (f32, f32)| {
            s.floats.extend([x1, y1, x2, y2, w]);
            s.items.push(item);
        };
        for i in a..b - 1 {
            push(pt(i), pt(i + 1));
        }
        if p.closed[k] != 0 && b - a > 2 {
            push(pt(b - 1), pt(a));
        }
    }
    s.count = s.items.len() as u32;
    s
}

/// A mesh with its runs expanded to one item per vertex.
pub fn mesh_slot(layer: u32, class: u32, m: &Mesh, ids: &IdMap) -> Slot {
    let mut s = Slot::new(layer, class);
    s.floats = m.positions.clone();
    s.indices = m.indices.clone();
    s.items = vec![NO_ITEM; m.positions.len() / 2];
    for &[item, first, n] in m.runs.as_chunks::<3>().0 {
        let item = ids.stable(item);
        let (first, n) = (first as usize, n as usize);
        for &v in &m.indices[first..first + n] {
            if let Some(slot) = s.items.get_mut(v as usize) {
                *slot = item;
            }
        }
    }
    s.count = (m.indices.len() / 3) as u32;
    s
}

/// Fill points one background unit reads at most (about 30-60 ms of triangulation natively, so a request that
/// arrives during the zone build waits at most that long).
pub const ZONE_STEP_POINTS: usize = 16_384;

/// A zone layer being triangulated, fill by fill: the next zone and fill to read.
#[derive(Debug, Default)]
pub(crate) struct ZoneBuild {
    layer: LayerIdx,
    mesh: Mesh,
    zone: usize,
    fill: usize,
}

impl ZoneBuild {
    fn new(layer: LayerIdx) -> ZoneBuild {
        ZoneBuild {
            layer,
            ..ZoneBuild::default()
        }
    }
}

// -------------------------------------------------------------------------------------------- wire shapes

/// `BoardLayer`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BoardLayerWire {
    pub index: u32,
    pub name: String,
    pub user_name: Option<String>,
    pub kind: String,
    pub side: &'static str,
    pub copper_index: Option<u32>,
    pub empty: bool,
}

/// `StackRow`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StackRowWire {
    pub name: String,
    pub kind: &'static str,
    pub thickness: f64,
    pub z_bottom: f64,
    pub z_top: f64,
    pub material: Option<String>,
}

/// `BoardRuleClass`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuleClassWire {
    pub name: String,
    pub clearance: Option<f64>,
    pub track_width: Option<f64>,
    pub via_diameter: Option<f64>,
    pub via_drill: Option<f64>,
    pub nets: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BoardRulesWire {
    pub source: &'static str,
    pub min_clearance: Option<f64>,
    pub min_track_width: Option<f64>,
    pub classes: Vec<RuleClassWire>,
}

/// The crate's `Counts`, with its own snake_case names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CountsWire {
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
    pub dimensions: usize,
    pub footprint_dimensions: usize,
    pub groups: usize,
    pub models: usize,
}

/// `BoardSummary`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BoardSummary {
    pub file: String,
    pub bbox: [f64; 4],
    pub item_capacity: u32,
    pub layers: Vec<BoardLayerWire>,
    pub stack: Vec<StackRowWire>,
    pub stack_assumed: bool,
    pub thickness: f64,
    pub counts: CountsWire,
    pub rules: BoardRulesWire,
    /// The crate's unconnected count; null while the board is read only (before the editor is built).
    pub unrouted: Option<u32>,
}

/// `BoardAnchor`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AnchorWire {
    pub x: f64,
    pub y: f64,
    pub kind: &'static str,
    pub item: u32,
    pub net: Option<u32>,
}

/// `NetRow` and `CrossProbe` are shared with the schematic (`wire.rs`).
pub use crate::wire::{CrossProbe, NetRow};

/// `FindRow.target`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum FindTarget {
    Board { board: u32 },
    Net { net: String },
}

/// `FindRow`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FindRow {
    pub kind: &'static str,
    pub label: String,
    pub detail: String,
    pub target: FindTarget,
}

/// `PartRow`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PartRow {
    pub id: u32,
    pub reference: String,
    pub value: String,
    pub lib_id: String,
    pub side: &'static str,
    pub x: f64,
    pub y: f64,
    pub rotation: f64,
}

/// `LayerZRow`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LayerZRow {
    pub layer: Option<u32>,
    pub name: String,
    pub z_bottom: f64,
    pub z_top: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DielectricRow {
    pub name: String,
    pub material: Option<String>,
    pub z_bottom: f64,
    pub z_top: f64,
}

/// `Scene3dBuffers`: the JSON part and the arrays.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scene3dBuffers {
    pub laminate_bottom: f64,
    pub laminate_top: f64,
    pub total_thickness: f64,
    pub stack_assumed: bool,
    pub copper: Vec<LayerZRow>,
    pub masks: Vec<LayerZRow>,
    pub dielectrics: Vec<DielectricRow>,
    pub substrate_positions: Vec<f32>,
    pub substrate_indices: Vec<u32>,
    pub wall_coords: Vec<f32>,
    pub wall_starts: Vec<u32>,
    pub wall_hole: Vec<u8>,
    pub drills: Vec<f32>,
    pub drill_flags: Vec<u8>,
    pub drill_items: Vec<u32>,
    pub bodies: Vec<f32>,
    pub body_flags: Vec<u8>,
    pub body_items: Vec<u32>,
    /// Drill holes cut from the substrate (>= `SUBSTRATE_HOLE_MIN`, round, inside the outline, apart from
    /// each other); the others are barrels only. Not part of the wire shape.
    pub cut_holes: usize,
}

// ------------------------------------------------------------------------------------------ the model

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorKind::BadCommand, message)
}

fn unknown(id: u32) -> ApiError {
    ApiError::new(
        ErrorKind::UnknownItem,
        format!("no board item has the id {id}"),
    )
}

/// Where the net classes came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RulesSource {
    Project,
    Defaults,
}

/// The model behind a `BoardModel`: read only (first frame) or the crate's editor (see the module head).
pub enum Core {
    Read {
        board: Box<Board>,
        geometry: Box<RenderGeometry>,
        pick: Box<PickIndex>,
    },
    Edit(Box<BoardEditor>),
}

/// The render geometry of a core (the editor re-assembles the layers whose items changed first).
pub(crate) fn geometry_of(core: &mut Core) -> &RenderGeometry {
    match core {
        Core::Read { geometry, .. } => geometry,
        Core::Edit(e) => e.render(),
    }
}

/// The board of an open project: the model, the render geometry (without zone fills while read only), the
/// pick index, the stable ids, the zone slots built so far and the page's view (visible and active layer).
pub struct BoardModel {
    pub path: String,
    pub(crate) core: Core,
    pub ids: IdMap,
    pub rules: ProjectRules,
    pub rules_source: RulesSource,
    /// Zone slots built so far, by layer (a layer without fills is never built). Read core only: the editor's
    /// geometry holds every fill.
    pub(crate) zones: HashMap<LayerIdx, Slot>,
    /// Layers with at least one fill.
    pub(crate) fill_layers: Vec<LayerIdx>,
    /// Zone layers the background build still has to triangulate, in order.
    pub(crate) zone_queue: VecDeque<LayerIdx>,
    /// The background build was started (after the first `layers` answer).
    pub(crate) zone_build_started: bool,
    /// The zone layer `zone_step` is triangulating, fill by fill.
    pub(crate) zone_build: Option<ZoneBuild>,
    visible: LayerSet,
    active: Option<LayerIdx>,
    /// (layer, class) pairs the page has loaded (step replies carry their fresh buffers).
    pub(crate) loaded: BTreeSet<(u32, u32)>,
    /// Pads per net.
    pub(crate) net_nodes: Vec<u32>,
    /// Counter of the uuids this session gives new items (`board_edit.rs`; deterministic, so the command line
    /// and the browser write the same bytes for the same commands).
    pub(crate) uuid_seq: u64,
    /// Copper and connectivity of the read core (see the module head), built on the first ratsnest request;
    /// dropped when the editor is built (it holds its own).
    pub(crate) read_conn: Option<Box<ReadConnectivity>>,
    /// The 3D part models (`parts3d()`), kept for the incremental `parts3d_update()`.
    #[cfg(feature = "parts3d")]
    pub(crate) parts3d: Option<Box<metaclaw_kicad_parts3d::PartsScene>>,
}

/// The crate's copper and connectivity of the read core's `Board`, under `FillPolicy::AsFile` (every stored
/// fill counts, as in KiCad until the next refill): what `BoardEditor::open` builds, by the same two calls.
pub struct ReadConnectivity {
    pub copper: metaclaw_kicad_pcb::Copper,
    pub conn: metaclaw_kicad_pcb::Connectivity,
}

/// Layers with at least one fill of a live zone, sorted.
pub(crate) fn fill_layers_of(board: &Board) -> Vec<LayerIdx> {
    let mut out: Vec<LayerIdx> = Vec::new();
    for (i, z) in board.zones.iter().enumerate() {
        if !board.is_live(ItemRef {
            kind: ItemKind::Zone,
            index: i as u32,
        }) {
            continue;
        }
        for f in &z.fills {
            if !out.contains(&f.layer) {
                out.push(f.layer);
            }
        }
    }
    out.sort_unstable();
    out
}

/// Live pads per net (`NetRow.nodes`).
pub(crate) fn net_nodes_of(board: &Board) -> Vec<u32> {
    let mut out = vec![0u32; board.nets.len()];
    for (i, p) in board.pads.iter().enumerate() {
        if board.is_live(ItemRef {
            kind: ItemKind::Pad,
            index: i as u32,
        }) && let Some(n) = out.get_mut(p.net as usize)
        {
            *n += 1;
        }
    }
    out
}

fn all_layers(n: usize) -> LayerSet {
    let mut s = LayerSet::default();
    for l in 0..n.min(128) {
        s.insert(l as LayerIdx);
    }
    s
}

impl BoardModel {
    /// Build the model of `doc` (the board document at `path`) with the project's `.kicad_pro` text (net
    /// classes; KiCad's defaults without one or when it does not read). `ids` keeps the ids of an earlier
    /// model of the same document (a rebuild).
    pub fn open(
        path: &str,
        doc: &Document,
        kicad_pro: Option<&str>,
        ids: Option<IdMap>,
    ) -> Result<BoardModel, ApiError> {
        let mut board = Board::build(doc)
            .map_err(|e| ApiError::new(ErrorKind::Board, e.to_string()).with_path(path))?;
        let (rules, rules_source) = match kicad_pro.map(ProjectRules::parse) {
            Some(Ok(r)) => (r, RulesSource::Project),
            _ => (ProjectRules::kicad_defaults(), RulesSource::Defaults),
        };
        board.apply_rules(&rules);
        let geometry =
            RenderGeometry::build_with(&board, doc, &RenderOptions { zone_fills: false });
        let pick = PickIndex::build(&board);
        let mut ids = ids.unwrap_or_default();
        ids.bind(&board);
        let fill_layers = fill_layers_of(&board);
        let net_nodes = net_nodes_of(&board);
        let visible = all_layers(board.layers.list.len());
        let active = board.layers.copper.first().copied();
        Ok(BoardModel {
            path: path.to_string(),
            core: Core::Read {
                board: Box::new(board),
                geometry: Box::new(geometry),
                pick: Box::new(pick),
            },
            ids,
            rules,
            rules_source,
            zones: HashMap::new(),
            fill_layers,
            zone_queue: VecDeque::new(),
            zone_build_started: false,
            zone_build: None,
            visible,
            active,
            loaded: BTreeSet::new(),
            net_nodes,
            uuid_seq: 0,
            read_conn: None,
            #[cfg(feature = "parts3d")]
            parts3d: None,
        })
    }

    /// Take the ids out (for a rebuild of the same document).
    pub fn into_ids(self) -> IdMap {
        self.ids
    }

    /// The board model (the editor's once editing).
    pub fn board(&self) -> &Board {
        match &self.core {
            Core::Read { board, .. } => board,
            Core::Edit(e) => e.board(),
        }
    }

    pub fn pick(&self) -> &PickIndex {
        match &self.core {
            Core::Read { pick, .. } => pick,
            Core::Edit(e) => e.pick(),
        }
    }

    /// The editor, once the board is editable.
    pub fn editor(&self) -> Option<&BoardEditor> {
        match &self.core {
            Core::Edit(e) => Some(e),
            Core::Read { .. } => None,
        }
    }

    pub fn is_editing(&self) -> bool {
        matches!(self.core, Core::Edit(_))
    }

    /// The render geometry now (re-assembled where the editor changed items).
    pub fn geometry(&mut self) -> &RenderGeometry {
        geometry_of(&mut self.core)
    }

    fn layer_count(&self) -> usize {
        self.board().layers.list.len()
    }

    fn layer_name(&self, l: LayerIdx) -> &str {
        self.board().layers.name(l)
    }

    // ---- summary ----

    pub fn summary(&mut self) -> BoardSummary {
        let g = self.geometry();
        let gbox = g.bbox;
        let empty_layers: Vec<bool> = g.layers.iter().map(|l| l.is_empty()).collect();
        let unrouted = match (&self.core, &self.read_conn) {
            (Core::Edit(e), _) => Some(e.connectivity().unconnected() as u32),
            (Core::Read { .. }, Some(rc)) => Some(rc.conn.unconnected() as u32),
            (Core::Read { .. }, None) => None,
        };
        let b = self.board();
        let mut bb = BBox::empty();
        let g = gbox;
        if g != [0.0; 4] {
            bb.add(Pt::new(g[0], g[1]));
            bb.add(Pt::new(g[2], g[3]));
        }
        if !b.outline.bbox.is_empty() {
            bb.union(&b.outline.bbox);
        }
        for (i, z) in b.zones.iter().enumerate() {
            if b.is_live(ItemRef {
                kind: ItemKind::Zone,
                index: i as u32,
            }) && !z.bbox.is_empty()
            {
                bb.union(&z.bbox);
            }
        }
        let bbox = if bb.is_empty() {
            [0.0; 4]
        } else {
            [bb.min.x, bb.min.y, bb.max.x, bb.max.y]
        };
        let layers = b
            .layers
            .list
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let side = if l.name.starts_with("F.") {
                    "front"
                } else if l.name.starts_with("B.") {
                    "back"
                } else if l.is_copper() {
                    "inner"
                } else {
                    "none"
                };
                let empty = empty_layers.get(i).is_none_or(|&e| e)
                    && !self.fill_layers.contains(&(i as LayerIdx));
                BoardLayerWire {
                    index: i as u32,
                    name: l.name.clone(),
                    user_name: l.user_name.clone(),
                    kind: l.kind.clone(),
                    side,
                    copper_index: l.copper_index.map(u32::from),
                    empty,
                }
            })
            .collect();
        let stack = b
            .stackup
            .layers
            .iter()
            .map(|s| StackRowWire {
                name: s.name.clone(),
                kind: match s.kind {
                    StackKind::Copper => "copper",
                    StackKind::Dielectric => "dielectric",
                    StackKind::Mask => "mask",
                    StackKind::Paste => "paste",
                    StackKind::Silk => "silk",
                    StackKind::Other => "other",
                },
                thickness: s.thickness,
                z_bottom: s.z_bottom,
                z_top: s.z_top,
                material: s.material.clone(),
            })
            .collect();
        let (lb, lt) = b.stackup.laminate_z();
        let c = b.counts();
        let counts = CountsWire {
            footprints: c.footprints,
            pads: c.pads,
            segments: c.segments,
            arcs: c.arcs,
            vias: c.vias,
            zones: c.zones,
            keepout_zones: c.keepout_zones,
            footprint_zones: c.footprint_zones,
            filled_polygons: c.filled_polygons,
            nets: c.nets,
            graphics: c.graphics,
            board_graphics: c.board_graphics,
            texts: c.texts,
            board_texts: c.board_texts,
            dimensions: c.dimensions,
            footprint_dimensions: c.footprint_dimensions,
            groups: c.groups,
            models: c.models,
        };
        let mut classes: Vec<RuleClassWire> = Vec::new();
        for n in b.nets.iter().skip(1) {
            let Some(ec) = &n.class else { continue };
            match classes.iter_mut().find(|r| r.name == ec.name) {
                Some(r) => r.nets += 1,
                None => classes.push(RuleClassWire {
                    name: ec.name.clone(),
                    clearance: Some(ec.clearance),
                    track_width: Some(ec.track_width),
                    via_diameter: Some(ec.via_diameter),
                    via_drill: Some(ec.via_drill),
                    nets: 1,
                }),
            }
        }
        BoardSummary {
            file: self.path.clone(),
            bbox,
            item_capacity: self.ids.capacity(),
            layers,
            stack,
            stack_assumed: b.stackup.assumed,
            thickness: b.thickness.unwrap_or(lt - lb),
            counts,
            rules: BoardRulesWire {
                source: match self.rules_source {
                    RulesSource::Project => "project",
                    RulesSource::Defaults => "defaults",
                },
                min_clearance: self.rules.minimums.min_clearance,
                min_track_width: self.rules.minimums.min_track_width,
                classes,
            },
            unrouted,
        }
    }

    // ---- slots ----

    fn check_layer(&self, l: u32) -> Result<LayerIdx, ApiError> {
        if (l as usize) < self.layer_count() {
            Ok(l as LayerIdx)
        } else {
            Err(bad(format!(
                "layer {l} is not a layer of this board (it has {})",
                self.layer_count()
            )))
        }
    }

    /// The slot of one (layer, class) pair now (the zone slot is triangulated here when it is not built).
    pub(crate) fn slot(&mut self, doc: &Document, l: LayerIdx, class: u32) -> Slot {
        let layer = u32::from(l);
        if class == cls::ZONE && !self.is_editing() {
            return self.zone_slot(doc, l).clone();
        }
        let ids = &self.ids;
        let Some(g) = geometry_of(&mut self.core).layers.get(l as usize) else {
            return Slot::new(layer, class);
        };
        match class {
            cls::SEG => segment_slot(layer, &g.segments, &g.segment_items, ids),
            cls::CIRCLE => {
                let mut s = Slot::new(layer, cls::CIRCLE);
                s.floats = g.circles.clone();
                s.items = g.circle_items.iter().map(|&i| ids.stable(i)).collect();
                s.count = s.items.len() as u32;
                s
            }
            cls::SHAPE => mesh_slot(layer, cls::SHAPE, &g.shapes, ids),
            cls::ZONE => mesh_slot(layer, cls::ZONE, &g.zones, ids),
            cls::LINE => polyline_slot(layer, cls::LINE, &g.lines, ids),
            cls::ZONE_OUTLINE => polyline_slot(layer, cls::ZONE_OUTLINE, &g.zone_outlines, ids),
            cls::KEEPOUT => polyline_slot(layer, cls::KEEPOUT, &g.keepouts, ids),
            _ => {
                let texts = g.texts.clone();
                self.text_slot(doc, l, &texts)
            }
        }
    }

    /// Whether pcbnew keeps this text upright: a footprint's own text or field that is not marked unlocked
    /// (`(unlocked yes)` since KiCad 8, the word `unlocked` inside `(at ...)` in KiCad 6 and 7).
    fn keeps_upright(doc: &Document, text: &metaclaw_kicad_pcb::Text) -> bool {
        if text.owner.is_none() {
            return false;
        }
        if let Some(u) = doc.find_list(text.node, "unlocked") {
            let word = doc.child(u, 1).and_then(|w| doc.raw(w));
            if word != Some("no") {
                return false;
            }
        }
        if let Some(at) = doc.find_list(text.node, "at") {
            for k in 1..doc.len(at) {
                if doc.atom_at(at, k).and_then(|a| doc.raw(a)) == Some("unlocked") {
                    return false;
                }
            }
        }
        true
    }

    fn text_slot(
        &self,
        doc: &Document,
        l: LayerIdx,
        texts: &[metaclaw_kicad_pcb::TextRun],
    ) -> Slot {
        let mut s = Slot::new(u32::from(l), cls::TEXT);
        s.indices.push(0);
        for t in texts {
            s.bytes.extend_from_slice(t.text.as_bytes());
            s.indices.push(s.bytes.len() as u32);
            s.floats
                .extend([t.x, t.y, t.angle, t.width, t.height, t.thickness, 0.0]);
            let mut flags = u16::from(t.justify & 31);
            if t.bold {
                flags |= text_flag::BOLD;
            }
            if t.italic {
                flags |= text_flag::ITALIC;
            }
            if let Some(r) = item_ref_of(t.item).filter(|r| r.kind == ItemKind::Text)
                && let Some(text) = self.board().texts.get(r.index as usize)
            {
                // The reference or value field, or a footprint's own text that shows nothing but it
                // (`${REFERENCE}` on a fabrication layer). On both RX32 boards every reference and value
                // field is hidden and the designators a visitor sees are such texts (hub 400, arm 493), so
                // without the second rule the layer panel's "references" row would hide nothing there.
                flags |= match &text.kind {
                    TextKind::Footprint(k) if k == "reference" => text_flag::REFERENCE,
                    TextKind::Footprint(k) if k == "value" => text_flag::VALUE,
                    TextKind::Property(n) if n == "Reference" => text_flag::REFERENCE,
                    TextKind::Property(n) if n == "Value" => text_flag::VALUE,
                    _ if text.owner.is_some() && text.text.trim() == "${REFERENCE}" => {
                        text_flag::REFERENCE
                    }
                    _ if text.owner.is_some() && text.text.trim() == "${VALUE}" => text_flag::VALUE,
                    _ => 0,
                };
                if Self::keeps_upright(doc, text) {
                    flags |= text_flag::KEEP_UPRIGHT;
                }
            }
            s.flags.push(flags);
            s.items.push(self.ids.stable(t.item));
        }
        s.count = texts.len() as u32;
        if s.count == 0 {
            s.indices.clear();
        }
        s
    }

    /// Triangulate fills of `build`'s layer (zones in index order, each zone's fills in file order: the order
    /// of the crate's `zone_fill_mesh`, so the result is the same mesh) until `budget` fill points were read or
    /// the layer is done. Returns whether it is done.
    fn advance(&self, doc: &Document, build: &mut ZoneBuild, budget: usize) -> bool {
        let mut points = 0usize;
        while build.zone < self.board().zones.len() {
            let r = ItemRef {
                kind: ItemKind::Zone,
                index: build.zone as u32,
            };
            let z = &self.board().zones[build.zone];
            if self.board().is_live(r) {
                let item = self.board().item_id(r);
                while build.fill < z.fills.len() {
                    let f = &z.fills[build.fill];
                    build.fill += 1;
                    if f.layer == build.layer {
                        points += metaclaw_kicad_pcb::fill_mesh(&mut build.mesh, doc, f, item);
                        if points >= budget {
                            return false;
                        }
                    }
                }
            }
            build.zone += 1;
            build.fill = 0;
        }
        true
    }

    fn finish_zone(&mut self, build: ZoneBuild) {
        let l = build.layer;
        let slot = mesh_slot(u32::from(l), cls::ZONE, &build.mesh, &self.ids);
        self.zones.insert(l, slot);
        self.zone_queue.retain(|&q| q != l);
    }

    /// The zone slot of a layer, triangulated on first use (continuing the background build when it is at this
    /// layer) and kept.
    fn zone_slot(&mut self, doc: &Document, l: LayerIdx) -> &Slot {
        if !self.zones.contains_key(&l) {
            if self.fill_layers.contains(&l) {
                let mut build = match self.zone_build.take() {
                    Some(b) if b.layer == l => b,
                    other => {
                        self.zone_build = other;
                        ZoneBuild::new(l)
                    }
                };
                self.advance(doc, &mut build, usize::MAX);
                self.finish_zone(build);
            } else {
                self.zones.insert(l, Slot::new(u32::from(l), cls::ZONE));
                self.zone_queue.retain(|&q| q != l);
            }
        }
        &self.zones[&l]
    }

    /// Slots of `layers` (in that order) for the class bits of `class_mask`: one per non-empty pair. Marks
    /// each asked pair loaded. After the first call the remaining zone layers are queued for `zone_step`
    /// (the asked layers first). A layer named more than once answers once, at its first place: the answer
    /// is bounded by the board, never by the length of the request (10,000 repeats of one layer used to copy
    /// its slots 10,000 times and end in an out-of-memory trap).
    pub fn layers(
        &mut self,
        doc: &Document,
        layers: &[u8],
        class_mask: u32,
    ) -> Result<Vec<Slot>, ApiError> {
        if class_mask & !cls::LAYER_ALL != 0 {
            return Err(bad(format!(
                "class mask {class_mask} has bits outside the per-layer classes ({})",
                cls::LAYER_ALL
            )));
        }
        let mut asked: Vec<LayerIdx> = Vec::new();
        for &l in layers {
            let l = self.check_layer(u32::from(l))?;
            if !asked.contains(&l) {
                asked.push(l);
            }
        }
        let mut out = Vec::new();
        for &l in &asked {
            for class in cls::LAYER_ORDER {
                if class_mask & class == 0 {
                    continue;
                }
                self.loaded.insert((u32::from(l), class));
                let s = self.slot(doc, l, class);
                if s.count > 0 {
                    out.push(s);
                }
            }
        }
        if !self.zone_build_started && !self.is_editing() {
            self.zone_build_started = true;
            let mut order: Vec<LayerIdx> = asked
                .iter()
                .copied()
                .filter(|l| self.fill_layers.contains(l))
                .collect();
            for &l in &self.fill_layers {
                if !order.contains(&l) {
                    order.push(l);
                }
            }
            self.zone_queue = order
                .into_iter()
                .filter(|l| !self.zones.contains_key(l))
                .collect();
        }
        Ok(out)
    }

    /// One unit of the background zone build: triangulate fills of the first queued layer until
    /// `ZONE_STEP_POINTS` fill points were read (so a request waits at most one unit). Returns the layer worked
    /// on and whether it is now built; `None` when nothing is queued.
    pub fn zone_step(&mut self, doc: &Document) -> Option<(LayerIdx, bool)> {
        let mut build = match self.zone_build.take() {
            Some(b) => b,
            None => {
                let l = *self.zone_queue.front()?;
                ZoneBuild::new(l)
            }
        };
        let l = build.layer;
        if self.advance(doc, &mut build, ZONE_STEP_POINTS) {
            self.finish_zone(build);
            Some((l, true))
        } else {
            self.zone_build = Some(build);
            Some((l, false))
        }
    }

    /// Zone layers still queued for the background build (the one in progress included).
    pub fn zones_pending(&self) -> usize {
        self.zone_queue.len()
    }

    /// Zone layers built so far.
    pub fn zones_built(&self) -> usize {
        self.zones.len()
    }

    /// Layers with fills.
    pub fn fill_layers(&self) -> &[LayerIdx] {
        &self.fill_layers
    }

    /// A first-frame priority order the command line uses (the page passes its own): F.Cu, B.Cu, the inner
    /// copper layers top to bottom, then every other layer in table order.
    pub fn default_priority(&self) -> Vec<u8> {
        let copper = &self.board().layers.copper;
        let mut out: Vec<u8> = Vec::new();
        if let Some(&f) = copper.first() {
            out.push(f);
        }
        if copper.len() > 1
            && let Some(&b) = copper.last()
        {
            out.push(b);
        }
        for &l in copper.iter().skip(1).take(copper.len().saturating_sub(2)) {
            out.push(l);
        }
        for l in 0..self.layer_count().min(128) as u8 {
            if !out.contains(&l) {
                out.push(l);
            }
        }
        out
    }

    /// The board-wide drill slot.
    pub fn drills(&mut self) -> Slot {
        self.loaded.insert((BOARD_WIDE_LAYER, cls::DRILL));
        self.drill_slot()
    }

    pub(crate) fn drill_slot(&mut self) -> Slot {
        let ids = &self.ids;
        let d = &geometry_of(&mut self.core).drills;
        let mut s = Slot::new(BOARD_WIDE_LAYER, cls::DRILL);
        s.floats = d.holes.clone();
        s.items = d.items.iter().map(|&i| ids.stable(i)).collect();
        s.bytes = d.plated.clone();
        s.count = s.items.len() as u32;
        s
    }

    /// The board-wide outline slot (rings chained from Edge.Cuts, items `NO_ITEM`).
    pub fn outline(&mut self) -> Slot {
        self.loaded.insert((BOARD_WIDE_LAYER, cls::LINE));
        self.outline_slot()
    }

    pub(crate) fn outline_slot(&mut self) -> Slot {
        let ids = &self.ids;
        let g = geometry_of(&mut self.core);
        polyline_slot(BOARD_WIDE_LAYER, cls::LINE, &g.outline, ids)
    }

    /// The (layer, class) pairs loaded so far.
    pub fn loaded(&self) -> &BTreeSet<(u32, u32)> {
        &self.loaded
    }

    // ---- view and picking ----

    /// One byte per layer index (non-zero = visible; missing bytes = hidden) and the active layer.
    pub fn set_view(&mut self, visible: &[u8], active: u32) -> Result<(), ApiError> {
        let n = self.layer_count();
        if visible.len() > 255 {
            return Err(bad("the visibility list has more than 255 entries"));
        }
        let active = if (active as usize) < n {
            Some(active as LayerIdx)
        } else if active == BOARD_WIDE_LAYER {
            None
        } else {
            return Err(bad(format!(
                "the active layer {active} is not a layer of this board"
            )));
        };
        let mut set = LayerSet::default();
        for (i, &v) in visible.iter().enumerate().take(n.min(128)) {
            if v != 0 {
                set.insert(i as LayerIdx);
            }
        }
        self.visible = set;
        self.active = active;
        Ok(())
    }

    /// The layers an item draws on (for the active-layer partition of picks).
    pub fn item_layers(&self, r: ItemRef) -> LayerSet {
        let b = self.board();
        let i = r.index as usize;
        match r.kind {
            ItemKind::Footprint => LayerSet::single(b.footprints[i].layer),
            ItemKind::Pad => b.pads[i].layers,
            ItemKind::Track => LayerSet::single(b.tracks[i].layer),
            ItemKind::Via => b.vias[i].span,
            ItemKind::Zone => b.zones[i].layers,
            ItemKind::Graphic => LayerSet::single(b.graphics[i].layer),
            ItemKind::Text => LayerSet::single(b.texts[i].layer),
            ItemKind::Dimension => LayerSet::single(b.dimensions[i].layer),
            ItemKind::Group => LayerSet::default(),
        }
    }

    /// Items within `tol` of (x, y) on visible layers: those on the active layer first, then the others, each
    /// part in the crate's order (size, kind, distance).
    pub fn hits(&self, x: f64, y: f64, tol: f64) -> Vec<u32> {
        let hits = self
            .pick()
            .hit_test(Pt::new(x, y), tol.max(0.0), self.visible);
        let (mut on, mut off): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
        for h in hits {
            let id = self.ids.of(h.item);
            if id == NO_ITEM {
                continue;
            }
            match self.active {
                Some(a) if self.item_layers(h.item).contains(a) => on.push(id),
                _ => off.push(id),
            }
        }
        on.extend(off);
        on
    }

    pub fn hover(&self, x: f64, y: f64, tol: f64) -> u32 {
        self.hits(x, y, tol).first().copied().unwrap_or(NO_ITEM)
    }

    pub fn rect(&self, x0: f64, y0: f64, x1: f64, y1: f64, touching: bool) -> Vec<u32> {
        let mut bb = BBox::empty();
        bb.add(Pt::new(x0, y0));
        bb.add(Pt::new(x1, y1));
        let mode = if touching {
            RectMode::Touching
        } else {
            RectMode::Inside
        };
        let mut out: Vec<u32> = self
            .pick()
            .in_rect(bb, self.visible, mode)
            .into_iter()
            .map(|r| self.ids.of(r))
            .filter(|&id| id != NO_ITEM)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn anchor(&self, x: f64, y: f64, radius: f64) -> Option<AnchorWire> {
        let a = self.pick().nearest_anchor(
            self.board(),
            Pt::new(x, y),
            radius.max(0.0),
            self.visible,
        )?;
        let i = a.item.index as usize;
        let net = match a.item.kind {
            ItemKind::Pad => self.board().pads[i].net,
            ItemKind::Track => self.board().tracks[i].net,
            ItemKind::Via => self.board().vias[i].net,
            _ => 0,
        };
        Some(AnchorWire {
            x: a.pos.x,
            y: a.pos.y,
            kind: match a.kind {
                AnchorKind::PadCenter => "pad_center",
                AnchorKind::TrackEnd => "track_end",
                AnchorKind::ViaCenter => "via_center",
            },
            item: self.ids.of(a.item),
            net: (net != 0).then_some(net),
        })
    }

    /// The item of a stable id, or `unknown_item`.
    pub fn item(&self, id: u32) -> Result<ItemRef, ApiError> {
        self.ids.item(id).ok_or_else(|| unknown(id))
    }

    /// A footprint's pads, graphics, texts, zones and dimensions (empty for other items).
    pub fn members(&self, id: u32) -> Result<Vec<u32>, ApiError> {
        let r = self.item(id)?;
        if r.kind != ItemKind::Footprint {
            return Ok(Vec::new());
        }
        let f = &self.board().footprints[r.index as usize];
        let mut out = Vec::new();
        let mut add = |kind: ItemKind, index: u32| {
            let id = self.ids.of(ItemRef { kind, index });
            if id != NO_ITEM {
                out.push(id);
            }
        };
        for i in f.pads.clone() {
            add(ItemKind::Pad, i);
        }
        for i in f.graphics.clone() {
            add(ItemKind::Graphic, i);
        }
        for i in f.texts.clone() {
            add(ItemKind::Text, i);
        }
        for &i in &f.zones {
            add(ItemKind::Zone, i);
        }
        for &i in &f.dimensions {
            add(ItemKind::Dimension, i);
        }
        Ok(out)
    }

    /// The footprint index owning an item, if any.
    pub fn owner_of(&self, r: ItemRef) -> Option<u32> {
        let b = self.board();
        let i = r.index as usize;
        match r.kind {
            ItemKind::Pad => Some(b.pads[i].footprint),
            ItemKind::Graphic => b.graphics[i].owner,
            ItemKind::Text => b.texts[i].owner,
            ItemKind::Zone => b.zones[i].owner,
            ItemKind::Dimension => b.dimensions[i].owner,
            _ => None,
        }
    }

    /// For each id its footprint's id (the id itself without an owner); `unknown_item` for an unknown id.
    pub fn owners(&self, ids: &[u32]) -> Result<Vec<u32>, ApiError> {
        ids.iter()
            .map(|&id| {
                let r = self.item(id)?;
                Ok(match self.owner_of(r) {
                    Some(f) => self.ids.of(ItemRef {
                        kind: ItemKind::Footprint,
                        index: f,
                    }),
                    None => id,
                })
            })
            .collect()
    }

    // ---- nets, find, parts ----

    pub fn nets(&self) -> Vec<NetRow> {
        self.board()
            .nets
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, n)| NetRow {
                code: i as u32,
                name: n.name.clone(),
                net_class: n.class.as_ref().map(|c| c.name.clone()),
                nodes: self.net_nodes.get(i).copied().unwrap_or(0),
            })
            .collect()
    }

    /// Items on a net (by code or name): pads, tracks, vias, zones and graphics, in that order.
    pub fn net_items(&self, net: &serde_json::Value) -> Result<Vec<u32>, ApiError> {
        let b = self.board();
        let code = match net {
            serde_json::Value::Number(n) => n
                .as_u64()
                .filter(|&c| c >= 1 && (c as usize) < b.nets.len())
                .map(|c| c as u32)
                .ok_or_else(|| {
                    ApiError::new(ErrorKind::UnknownItem, format!("the board has no net {n}"))
                })?,
            serde_json::Value::String(s) => {
                b.net_by_name(s).filter(|&c| c != 0).ok_or_else(|| {
                    ApiError::new(
                        ErrorKind::UnknownItem,
                        format!("the board has no net {s:?}"),
                    )
                })?
            }
            _ => return Err(bad("a net is a NetRow code or a net name")),
        };
        let mut out = Vec::new();
        let mut take = |kind: ItemKind, n: usize, on: &dyn Fn(usize) -> bool| {
            for i in 0..n {
                let r = ItemRef {
                    kind,
                    index: i as u32,
                };
                if b.is_live(r) && on(i) {
                    out.push(self.ids.of(r));
                }
            }
        };
        take(ItemKind::Pad, b.pads.len(), &|i| b.pads[i].net == code);
        take(ItemKind::Track, b.tracks.len(), &|i| {
            b.tracks[i].net == code
        });
        take(ItemKind::Via, b.vias.len(), &|i| b.vias[i].net == code);
        take(ItemKind::Zone, b.zones.len(), &|i| b.zones[i].net == code);
        take(ItemKind::Graphic, b.graphics.len(), &|i| {
            b.graphics[i].net == code
        });
        out.retain(|&id| id != NO_ITEM);
        Ok(out)
    }

    /// Up to 200 rows whose text contains `query` (case ignored): footprint references and values, net names,
    /// board texts. Exact matches first, then prefixes, then the rest; within each, footprints, nets, texts.
    pub fn find(&self, query: &str) -> Vec<FindRow> {
        const LIMIT: usize = 200;
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        let rank = |text: &str| -> Option<u8> {
            let t = text.to_lowercase();
            if t == q {
                Some(0)
            } else if t.starts_with(&q) {
                Some(1)
            } else if t.contains(&q) {
                Some(2)
            } else {
                None
            }
        };
        let b = self.board();
        let mut rows: Vec<(u8, u8, FindRow)> = Vec::new();
        for (i, f) in b.footprints.iter().enumerate() {
            let r = ItemRef {
                kind: ItemKind::Footprint,
                index: i as u32,
            };
            if !b.is_live(r) {
                continue;
            }
            let best = match (rank(&f.reference), rank(&f.value)) {
                (Some(a), Some(v)) => Some(a.min(v)),
                (a, v) => a.or(v),
            };
            if let Some(k) = best {
                rows.push((
                    k,
                    0,
                    FindRow {
                        kind: "footprint",
                        label: f.reference.clone(),
                        detail: format!("{} · {}", f.value, self.layer_name(f.layer)),
                        target: FindTarget::Board {
                            board: self.ids.of(r),
                        },
                    },
                ));
            }
        }
        for (i, n) in b.nets.iter().enumerate().skip(1) {
            if let Some(k) = rank(&n.name) {
                let pads = self.net_nodes.get(i).copied().unwrap_or(0);
                rows.push((
                    k,
                    1,
                    FindRow {
                        kind: "net",
                        label: n.name.clone(),
                        detail: format!("{pads} pads"),
                        target: FindTarget::Net {
                            net: n.name.clone(),
                        },
                    },
                ));
            }
        }
        for (i, t) in b.texts.iter().enumerate() {
            let r = ItemRef {
                kind: ItemKind::Text,
                index: i as u32,
            };
            if t.owner.is_some() || !b.is_live(r) {
                continue;
            }
            if let Some(k) = rank(&t.text) {
                rows.push((
                    k,
                    2,
                    FindRow {
                        kind: "text",
                        label: t.text.clone(),
                        detail: self.layer_name(t.layer).to_string(),
                        target: FindTarget::Board {
                            board: self.ids.of(r),
                        },
                    },
                ));
            }
        }
        rows.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.cmp(&b.1))
                .then_with(|| natural(&a.2.label, &b.2.label))
        });
        rows.into_iter().take(LIMIT).map(|(_, _, r)| r).collect()
    }

    /// Every footprint, in board order.
    pub fn parts(&self) -> Vec<PartRow> {
        let b = self.board();
        b.footprints
            .iter()
            .enumerate()
            .filter_map(|(i, f)| {
                let r = ItemRef {
                    kind: ItemKind::Footprint,
                    index: i as u32,
                };
                b.is_live(r).then(|| PartRow {
                    id: self.ids.of(r),
                    reference: f.reference.clone(),
                    value: f.value.clone(),
                    lib_id: f.lib_id.clone(),
                    side: side_word(f.side),
                    x: f.at.x,
                    y: f.at.y,
                    rotation: f.rotation,
                })
            })
            .collect()
    }

    // ---- cross-probe ----

    fn footprint_of_probe(&self, path: &str, reference: &str) -> Option<u32> {
        let b = self.board();
        let live = |i: usize| {
            b.is_live(ItemRef {
                kind: ItemKind::Footprint,
                index: i as u32,
            })
        };
        if !path.is_empty()
            && let Some(i) = b
                .footprints
                .iter()
                .enumerate()
                .position(|(i, f)| live(i) && f.path.as_deref() == Some(path))
        {
            return Some(i as u32);
        }
        b.footprint_by_reference(reference)
    }

    /// The board id of a cross-probe target, or `NO_ITEM`. A component is found by its symbol path, else by
    /// its reference; a pin is that footprint's pad of that number; a net gives its first pad (else its first
    /// track, via or zone).
    pub fn locate(&self, probe: &CrossProbe) -> u32 {
        let b = self.board();
        match probe {
            CrossProbe::Component { path, reference } => self
                .footprint_of_probe(path, reference)
                .map_or(NO_ITEM, |f| {
                    self.ids.of(ItemRef {
                        kind: ItemKind::Footprint,
                        index: f,
                    })
                }),
            CrossProbe::Pin {
                path,
                reference,
                pin,
            } => {
                let Some(f) = self.footprint_of_probe(path, reference) else {
                    return NO_ITEM;
                };
                let fp = &b.footprints[f as usize];
                fp.pads
                    .clone()
                    .find(|&i| b.pads[i as usize].number == *pin)
                    .map_or(NO_ITEM, |i| {
                        self.ids.of(ItemRef {
                            kind: ItemKind::Pad,
                            index: i,
                        })
                    })
            }
            CrossProbe::Net { name } => {
                let items = self
                    .net_items(&serde_json::Value::String(name.clone()))
                    .unwrap_or_default();
                items.first().copied().unwrap_or(NO_ITEM)
            }
        }
    }

    /// The cross-probe target of an item: a footprint (or its text) is its component, a pad its pin, a
    /// copper item with a net its net; null otherwise. A footprint without a schematic link has path "".
    pub fn probe_of(&self, id: u32) -> Result<Option<CrossProbe>, ApiError> {
        let r = self.item(id)?;
        let b = self.board();
        let i = r.index as usize;
        let component = |f: u32| {
            let fp = &b.footprints[f as usize];
            CrossProbe::Component {
                path: fp.path.clone().unwrap_or_default(),
                reference: fp.reference.clone(),
            }
        };
        let net = |n: u32| {
            (n != 0).then(|| CrossProbe::Net {
                name: b.nets[n as usize].name.clone(),
            })
        };
        Ok(match r.kind {
            ItemKind::Footprint => Some(component(r.index)),
            ItemKind::Pad => {
                let p = &b.pads[i];
                let fp = &b.footprints[p.footprint as usize];
                Some(CrossProbe::Pin {
                    path: fp.path.clone().unwrap_or_default(),
                    reference: fp.reference.clone(),
                    pin: p.number.clone(),
                })
            }
            ItemKind::Text => b.texts[i].owner.map(component),
            ItemKind::Track => net(b.tracks[i].net),
            ItemKind::Via => net(b.vias[i].net),
            ItemKind::Zone => net(b.zones[i].net),
            ItemKind::Graphic => match b.graphics[i].owner {
                Some(f) => Some(component(f)),
                None => net(b.graphics[i].net),
            },
            ItemKind::Dimension | ItemKind::Group => None,
        })
    }

    // ---- 3D ----

    /// `scene3d()`: the crate's `Scene3d` as arrays, the substrate faces triangulated with the crate's
    /// `earcut` (the outline's own holes and round drill holes >= 1.0 mm that lie inside it, apart from each
    /// other, are cut and get wall rings).
    pub fn scene3d(&self) -> Scene3dBuffers {
        let b = self.board();
        let s = Scene3d::build(b);
        let layer_row = |l: &metaclaw_kicad_pcb::LayerZ| LayerZRow {
            layer: l.layer.map(u32::from),
            name: l.name.clone(),
            z_bottom: l.z_bottom,
            z_top: l.z_top,
        };
        let mut out = Scene3dBuffers {
            laminate_bottom: s.z_bottom,
            laminate_top: s.z_top,
            total_thickness: s.total_thickness,
            stack_assumed: s.stack_assumed,
            copper: s.copper.iter().map(layer_row).collect(),
            masks: s.masks.iter().map(layer_row).collect(),
            dielectrics: b
                .stackup
                .layers
                .iter()
                .filter(|l| l.kind == StackKind::Dielectric)
                .map(|l| DielectricRow {
                    name: l.name.clone(),
                    material: l.material.clone(),
                    z_bottom: l.z_bottom,
                    z_top: l.z_top,
                })
                .collect(),
            ..Scene3dBuffers::default()
        };
        // Round holes that may be cut, with their circle as a ring.
        let tol = b.tolerance.max(0.005);
        let mut candidates: Vec<(Pt, f64)> = s
            .drills
            .iter()
            .filter(|d| (d.width - d.height).abs() < 1e-9 && d.width >= SUBSTRATE_HOLE_MIN)
            .map(|d| (d.at, d.width / 2.0))
            .collect();
        candidates.sort_by(|a, c| a.0.x.total_cmp(&c.0.x).then(a.0.y.total_cmp(&c.0.y)));
        let mut cut: Vec<BBox> = Vec::new();
        out.wall_starts.push(0);
        for poly in &s.outline {
            if poly.outer.len() < 3 {
                continue;
            }
            let mut rings: Vec<(&[Pt], u8)> = vec![(&poly.outer, 0)];
            for h in &poly.holes {
                if h.len() >= 3 {
                    rings.push((h, 1));
                }
            }
            let hole_boxes: Vec<BBox> = poly.holes.iter().map(|h| BBox::of_points(h)).collect();
            let mut circles: Vec<Vec<Pt>> = Vec::new();
            for &(c, r) in &candidates {
                let ring = circle_ring(c, r, tol);
                let bb = BBox::around(c, r);
                let inside = ring.iter().all(|&p| point_in_ring(p, &poly.outer))
                    && !hole_boxes.iter().any(|h| h.intersects(&bb))
                    && !cut.iter().any(|o| o.intersects(&bb.inflate(1e-3)));
                if inside {
                    cut.push(bb);
                    circles.push(ring);
                }
            }
            for ring in &circles {
                rings.push((ring, 1));
            }
            let mut coords: Vec<f64> = Vec::new();
            let mut holes: Vec<usize> = Vec::new();
            for (k, (ring, hole)) in rings.iter().enumerate() {
                if k > 0 {
                    holes.push(coords.len() / 2);
                }
                for p in ring.iter() {
                    coords.extend([p.x, p.y]);
                    out.wall_coords.extend([p.x as f32, p.y as f32]);
                }
                out.wall_starts.push((out.wall_coords.len() / 2) as u32);
                out.wall_hole.push(*hole);
            }
            let base = (out.substrate_positions.len() / 2) as u32;
            let tri = earcut(&coords, &holes);
            out.substrate_positions
                .extend(coords.iter().map(|&v| v as f32));
            out.substrate_indices.extend(tri.iter().map(|&i| i + base));
            out.cut_holes += circles.len();
        }
        if out.wall_hole.is_empty() {
            out.wall_starts.clear();
        }
        for d in &s.drills {
            out.drills.extend([
                d.at.x as f32,
                d.at.y as f32,
                d.width as f32,
                d.height as f32,
                d.angle as f32,
                d.z_bottom as f32,
                d.z_top as f32,
            ]);
            out.drill_flags
                .push(u8::from(d.plated) | (u8::from(d.of == HoleOf::Via) << 1));
            out.drill_items.push(self.ids.stable(d.item));
        }
        for body in &s.bodies {
            let f = &b.footprints[body.footprint as usize];
            for c in body.corners {
                out.bodies.extend([c.x as f32, c.y as f32]);
            }
            out.bodies
                .extend([body.z_base as f32, body.height as f32, f.rotation as f32]);
            let source = match body.source {
                BodySource::Fab => 0u8,
                BodySource::Courtyard => 1,
                BodySource::Pads => 2,
            };
            out.body_flags.push(
                u8::from(body.side == Side::Back)
                    | (source << 1)
                    | (u8::from(!f.models.is_empty()) << 3),
            );
            out.body_items.push(self.ids.of(ItemRef {
                kind: ItemKind::Footprint,
                index: body.footprint,
            }));
        }
        out
    }
}

/// The 3D part models (feature `parts3d`; INTERFACE.md of the parts3d crate, version 1). Part ids are the
/// page ids of the footprints (`IdMap`), the same as `Scene3dBuffers.body_items`.
#[cfg(feature = "parts3d")]
impl BoardModel {
    fn parts3d_input(&self) -> metaclaw_kicad_parts3d::PartsInput {
        let ids = &self.ids;
        metaclaw_kicad_parts3d::input_from_board(self.board(), &|i| {
            ids.of(ItemRef {
                kind: ItemKind::Footprint,
                index: i as u32,
            })
        })
    }

    /// `parts3d()`: a fresh scene of every live footprint; kept for `parts3d_update`.
    pub fn parts3d(&mut self) -> metaclaw_kicad_parts3d::PartsArrays {
        let input = self.parts3d_input();
        let scene = metaclaw_kicad_parts3d::PartsScene::build(&input, &Default::default());
        let arrays = scene.arrays();
        self.parts3d = Some(Box::new(scene));
        arrays
    }

    /// `parts3dUpdate()`: the delta from the scene of the last `parts3d()` to the board as it is now (any
    /// number of edits since). Without a scene (never built, or the model was rebuilt) a `Board` error: the
    /// page then asks `parts3d()` again.
    pub fn parts3d_update(&mut self) -> Result<metaclaw_kicad_parts3d::PartsDelta, ApiError> {
        if self.parts3d.is_none() {
            return Err(ApiError::new(
                ErrorKind::Board,
                "parts3d: no part scene to update; ask parts3d() first",
            ));
        }
        let input = self.parts3d_input();
        let Some(scene) = self.parts3d.as_mut() else {
            return Err(ApiError::new(ErrorKind::Board, "parts3d: no part scene"));
        };
        Ok(scene.update(&input))
    }
}

/// A circle as a ring of points within `tol` of the arc (at least 16).
fn circle_ring(c: Pt, r: f64, tol: f64) -> Vec<Pt> {
    let n = if r > tol {
        (std::f64::consts::PI / (1.0 - tol / r).acos()).ceil() as usize
    } else {
        16
    };
    let n = n.clamp(16, 128);
    (0..n)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / n as f64;
            Pt::new(c.x + r * a.cos(), c.y + r * a.sin())
        })
        .collect()
}

pub fn side_word(s: Side) -> &'static str {
    match s {
        Side::Front => "front",
        Side::Back => "back",
    }
}

/// Order of labels as a person reads them: digit runs compare by value ("C2" before "C10").
pub fn natural(a: &str, b: &str) -> std::cmp::Ordering {
    let (mut x, mut y) = (a.as_bytes(), b.as_bytes());
    loop {
        match (x.first(), y.first()) {
            (None, None) => return a.cmp(b),
            (None, _) => return std::cmp::Ordering::Less,
            (_, None) => return std::cmp::Ordering::Greater,
            (Some(p), Some(q)) if p.is_ascii_digit() && q.is_ascii_digit() => {
                let nx = x.iter().take_while(|c| c.is_ascii_digit()).count();
                let ny = y.iter().take_while(|c| c.is_ascii_digit()).count();
                let (dx, dy) = (&x[..nx], &y[..ny]);
                let tx = dx.iter().skip_while(|&&c| c == b'0').count();
                let ty = dy.iter().skip_while(|&&c| c == b'0').count();
                let o = tx.cmp(&ty).then_with(|| dx[nx - tx..].cmp(&dy[ny - ty..]));
                if o != std::cmp::Ordering::Equal {
                    return o;
                }
                x = &x[nx..];
                y = &y[ny..];
            }
            (Some(p), Some(q)) => {
                let o = p.to_ascii_lowercase().cmp(&q.to_ascii_lowercase());
                if o != std::cmp::Ordering::Equal {
                    return o;
                }
                x = &x[1..];
                y = &y[1..];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_order() {
        let mut v = vec!["C10", "C2", "c1", "U101", "U11"];
        v.sort_by(|a, b| natural(a, b));
        assert_eq!(v, ["c1", "C2", "C10", "U11", "U101"]);
    }

    #[test]
    fn polylines_expand_with_closing_piece() {
        let p = Polylines {
            coords: vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 5.0, 5.0, 6.0, 5.0],
            starts: vec![0, 3, 5],
            widths: vec![0.1, 0.0],
            closed: vec![1, 0],
            items: vec![u32::MAX, u32::MAX],
        };
        let s = polyline_slot(3, cls::LINE, &p, &IdMap::default());
        assert_eq!(s.count, 4);
        assert_eq!(s.floats.len(), 20);
        assert_eq!(&s.floats[10..15], &[1.0, 1.0, 0.0, 0.0, 0.1]);
        assert_eq!(&s.floats[15..20], &[5.0, 5.0, 6.0, 5.0, 0.0]);
        assert!(s.items.iter().all(|&i| i == NO_ITEM));
    }

    #[test]
    fn capacity_in_blocks() {
        let mut m = IdMap::default();
        assert_eq!(m.capacity(), ITEM_CAPACITY_BLOCK);
        m.next = 16_384;
        assert_eq!(m.capacity(), 16_384);
        m.next = 21_794;
        assert_eq!(m.capacity(), 32_768);
    }

    #[test]
    fn circle_rings_are_fine_enough() {
        let r = circle_ring(Pt::new(0.0, 0.0), 1.0, 0.005);
        assert!(r.len() >= 16);
        for w in r.windows(2) {
            let mid = Pt::new((w[0].x + w[1].x) / 2.0, (w[0].y + w[1].y) / 2.0);
            assert!(1.0 - mid.dist(Pt::new(0.0, 0.0)) <= 0.0051);
        }
    }
}
