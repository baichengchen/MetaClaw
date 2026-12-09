//! Step W2 (feature `pcb`): board commands across the boundary. Pure Rust, tested natively; `project.rs` runs
//! the steps in the session and `wasm_board.rs` only converts.
//!
//! The page sends the signed `BoardCommand` union of `lib/kicad-doc/types/board.ts` (`pcb_move`,
//! `pcb_rotate`, `pcb_flip`, `pcb_delete`, `pcb_set`, `pcb_add_track`, `pcb_add_via`; `pcb_adopt` is group 6).
//! Each page command is translated here into one or more of the board crate's own commands
//! (`metaclaw_kicad_pcb::BoardCommand`, items named by their key), planned on the crate's `BoardEditor`, run in
//! the project's session and followed by the editor's journal refresh. The translation is written down once,
//! in `translate` (and in this crate's README, "Board commands"):
//!
//! | Page command | Crate commands |
//! | --- | --- |
//! | `pcb_move {items, dx, dy, drag?}` | `move_footprints` (a pad, footprint text or graphic moves its footprint, as pcbnew does without free pads), `move_tracks`, `move_vias` (`drag`: connected track ends follow), `move_graphics` (board drawings, texts, dimensions), `move_zone` per zone; groups by their members |
//! | `pcb_rotate {items, angle, about?}` | per footprint `rotate_footprint` about its origin, then `move_footprints` by the origin's turn about the pivot; vias `move_vias`; straight tracks two `move_track_end`. Pivot: `about`, else the footprint's origin when it is the only item, else the centre of the items' box (pcbnew's reference point) |
//! | `pcb_flip {items, direction?}` | per footprint `flip_footprint` about its origin (`top_bottom` by default, the crate's and pcbnew's), then for several footprints `move_footprints` mirroring the origin about the selection's centre |
//! | `pcb_delete {items}` | `delete` (a group with its members) |
//! | `pcb_set {items, key, value}` | `x` / `y`: `move_footprints` / `move_vias` to the value; `rotation`: `rotate_footprint` by the difference; `side`: `flip_footprint`; `reference` / `value`: `set_footprint_field`; `locked`: `set_locked`; `width`: `set_track_width`; `layer`: `set_track_layer`; `net`: `set_net` (tracks, vias, zones) and `set_pad_net` (pads). Via `diameter` / `drill` are refused (the crate has no command for them) |
//! | `pcb_add_track {net?, layer, width, points}` | one `add_track` per straight piece |
//! | `pcb_add_via {at, net?, diameter, drill, from, to}` | `add_via` |
//!
//! A refused command changes nothing: every crate command of a step is planned against the board before any
//! of them runs, and the whole step runs in a history group of its own that is cancelled on a later failure
//! (`project.rs`). Uuids of new items are deterministic per session (`FreshUuids`), never one the board or the
//! session has seen, so the command line and the browser write the same bytes for the same commands.

use std::collections::{BTreeSet, HashMap, HashSet};

use metaclaw_kicad::{Document, Session};
use metaclaw_kicad_pcb::{
    BBox, Board, BoardCommand as Crate, BoardEditor, FlipDirection, ItemKey, ItemKind, ItemRef,
    LayerIdx, Pt, Refresh, TrackEnd, UuidSource,
};
use serde::Deserialize;

use crate::board::{
    BOARD_WIDE_LAYER, BoardModel, Core, IdDelta, NO_ITEM, Slot, cls, fill_layers_of, net_nodes_of,
};
use crate::error::{ApiError, ErrorKind};

// ---------------------------------------------------------------------------------------- page commands

/// The page's board command (`BoardCommand` of `types/board.ts`): tag `op`, unknown fields refused. `drag`
/// and `direction` are the additions of W2 (GATE0.md differences, request `REL-W-5.md`).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum PageCommand {
    #[serde(rename = "pcb_move")]
    Move {
        items: Vec<u32>,
        dx: f64,
        dy: f64,
        #[serde(default)]
        drag: bool,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "pcb_rotate")]
    Rotate {
        items: Vec<u32>,
        angle: f64,
        #[serde(default)]
        about: Option<[f64; 2]>,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "pcb_flip")]
    Flip {
        items: Vec<u32>,
        #[serde(default)]
        direction: Option<FlipDirection>,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "pcb_delete")]
    Delete {
        items: Vec<u32>,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "pcb_set")]
    Set {
        items: Vec<u32>,
        key: String,
        value: serde_json::Value,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "pcb_add_track")]
    AddTrack {
        #[serde(default)]
        net: Option<String>,
        layer: String,
        width: f64,
        points: Vec<[f64; 2]>,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "pcb_add_via")]
    AddVia {
        at: [f64; 2],
        #[serde(default)]
        net: Option<String>,
        diameter: f64,
        drill: f64,
        from: String,
        to: String,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "pcb_adopt")]
    Adopt {
        path: String,
        scope: String,
        #[serde(default)]
        label: Option<String>,
    },
}

/// What a page command became: the undo label, the crate commands in order, and what to select afterwards.
#[derive(Clone, Debug, PartialEq)]
pub struct Translated {
    pub label: String,
    pub steps: Vec<Crate>,
    /// Ids to select after the step: the items the command named (`Some`), or the items it added (`None`).
    pub select: Option<Vec<u32>>,
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorKind::BadCommand, message)
}

fn refused(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorKind::Refused, message)
}

/// The largest `pcb_rotate` angle in degrees, either sign (ten whole turns).
pub const MAX_ROTATE_DEGREES: f64 = 3600.0;

fn finite(v: f64, what: &str) -> Result<f64, ApiError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(bad(format!("{what} must be a finite number")))
    }
}

fn a2(p: Pt) -> [f64; 2] {
    [p.x, p.y]
}

/// `p` turned by `angle` degrees about `c` (common.ts: positive is counter-clockwise on screen, y down).
fn turn(p: Pt, c: Pt, angle: f64) -> Pt {
    p.minus(c).rotated(angle).plus(c)
}

/// Board-level items of a selection, by kind (footprint children already mapped to their footprint).
#[derive(Default)]
struct Selection {
    footprints: Vec<u32>,
    tracks: Vec<u32>,
    vias: Vec<u32>,
    zones: Vec<u32>,
    /// Board graphics, board texts and board dimensions.
    drawings: Vec<ItemRef>,
}

impl Selection {
    fn len(&self) -> usize {
        self.footprints.len()
            + self.tracks.len()
            + self.vias.len()
            + self.zones.len()
            + self.drawings.len()
    }
}

fn push_unique<T: PartialEq>(v: &mut Vec<T>, x: T) {
    if !v.contains(&x) {
        v.push(x);
    }
}

// ------------------------------------------------------------------------------------------ uuids

/// Uuids for new items: a fixed prefix and a counter kept by the session (`BoardModel::uuid_seq`), skipping
/// any key the board holds or the session has seen. Deterministic: the same commands on the same files give
/// the same uuids on the command line and in the browser.
pub struct FreshUuids<'a> {
    seq: &'a mut u64,
    board: &'a Board,
    ids: &'a crate::board::IdMap,
}

impl UuidSource for FreshUuids<'_> {
    fn next_uuid(&mut self) -> String {
        loop {
            *self.seq += 1;
            let n = *self.seq;
            let text = format!(
                "6d686b77-6564-4974-8{:03x}-{:012x}",
                (n >> 48) & 0xfff,
                n & 0xffff_ffff_ffff
            );
            let key = ItemKey::parse(&text);
            if self.board.find_item(&key).is_none() && !self.ids.knows(&key) {
                return text;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------ the part

/// The board part of a step reply (`BoardStepPart` of `types/board.ts`). `stale_zones` (`staleZones`) is the
/// W2 addition: every zone whose fill needs a refill now (the whole set, so the view sets its dim flag).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoardStepPart {
    pub slots: Vec<(u32, u32)>,
    pub buffers: Vec<Slot>,
    pub added: Vec<u32>,
    pub changed: Vec<u32>,
    pub removed: Vec<u32>,
    pub item_capacity: u32,
    pub drills: bool,
    pub outline: bool,
    pub ratsnest: bool,
    pub scene3d: &'static str,
    pub markers_stale: bool,
    pub stale_zones: Vec<u32>,
}

/// What the steps since the last reply changed (several crate commands, or one refresh).
#[derive(Clone, Debug, Default)]
pub struct Pending {
    pub delta: IdDelta,
    pub items: Vec<ItemRef>,
    pub rebuilt: bool,
    pub nets: bool,
    pub zones: bool,
}

impl Pending {
    fn absorb(&mut self, r: Refresh, d: IdDelta) {
        self.delta.then(d);
        self.rebuilt |= r.rebuilt;
        self.nets |= !r.nets.is_empty();
        self.zones |= !r.zones.is_empty();
        self.items.extend(r.items);
    }
}

/// Slot classes an item of this kind draws into (`render.rs` of the crate: tracks are segments, vias discs,
/// pads discs or triangles, graphics strokes or triangles, zones fills and outlines, texts runs).
fn classes_of(kind: ItemKind) -> u32 {
    match kind {
        ItemKind::Track => cls::SEG,
        ItemKind::Via => cls::CIRCLE,
        ItemKind::Pad => cls::CIRCLE | cls::SHAPE,
        ItemKind::Graphic => cls::LINE | cls::SHAPE,
        ItemKind::Zone => cls::ZONE | cls::ZONE_OUTLINE | cls::KEEPOUT,
        ItemKind::Text => cls::TEXT,
        ItemKind::Footprint | ItemKind::Dimension | ItemKind::Group => 0,
    }
}

/// The ratsnest as the page takes it (`RatsnestBuffers`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RatsnestOut {
    pub lines: Vec<f32>,
    pub nets: Vec<u32>,
    pub open: u32,
}

/// The drag transform of `ratsnestOf` (`MoveTransform` of lane B: rotate about the pivot, then translate).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DragTransform {
    pub dx: f64,
    pub dy: f64,
    pub angle: f64,
    pub pivot_x: f64,
    pub pivot_y: f64,
}

impl DragTransform {
    fn apply(&self, p: Pt) -> Pt {
        let q = if self.angle == 0.0 {
            p
        } else {
            turn(p, Pt::new(self.pivot_x, self.pivot_y), self.angle)
        };
        Pt::new(q.x + self.dx, q.y + self.dy)
    }

    pub fn checked(self) -> Result<DragTransform, ApiError> {
        for (v, w) in [
            (self.dx, "dx"),
            (self.dy, "dy"),
            (self.angle, "angle"),
            (self.pivot_x, "pivotX"),
            (self.pivot_y, "pivotY"),
        ] {
            finite(v, w)?;
        }
        Ok(self)
    }
}

/// At most this many lines in a `ratsnestOf` answer (WAVE2.md 3.4: bounded dynamic lines).
pub const RATSNEST_OF_LIMIT: usize = 512;

fn board_error(path: &str, e: impl std::fmt::Display) -> ApiError {
    ApiError::new(ErrorKind::Board, e.to_string()).with_path(path)
}

fn delta_between(old: &BTreeSet<u32>, new: &BTreeSet<u32>) -> IdDelta {
    IdDelta {
        added: new.difference(old).copied().collect(),
        changed: new.intersection(old).copied().collect(),
        removed: old.difference(new).copied().collect(),
    }
}

impl BoardModel {
    fn editor_ref(&self) -> Result<&BoardEditor, ApiError> {
        self.editor()
            .ok_or_else(|| ApiError::new(ErrorKind::Board, "the board is not editable yet"))
    }

    /// Make the board editable: open the crate's editor on `doc` (the document as the read core saw it, or as
    /// it is now after a change made elsewhere), keep the ids by key, drop the read core and its zone slots.
    /// Returns whether it converted.
    pub fn ensure_editor(&mut self, doc: &Document) -> Result<bool, ApiError> {
        if self.is_editing() {
            return Ok(false);
        }
        // Linear memory never shrinks, so the high-water mark is what counts: free the read core's zone slots,
        // render geometry and pick index before the editor is built (the editor builds its own from the
        // document). Only the read core's `Board` stays until the editor exists; a failed open builds the
        // other two again.
        self.zones = HashMap::new();
        self.zone_build = None;
        self.read_conn = None;
        if let Core::Read { geometry, pick, .. } = &mut self.core {
            **geometry = Default::default();
            **pick = Default::default();
        }
        let opened = BoardEditor::open(self.path.clone(), doc, Some(self.rules.clone()));
        let mut e = match opened {
            Ok(e) => e,
            Err(x) => {
                if let Core::Read {
                    board,
                    geometry,
                    pick,
                } = &mut self.core
                {
                    **geometry = metaclaw_kicad_pcb::RenderGeometry::build_with(
                        board,
                        doc,
                        &metaclaw_kicad_pcb::RenderOptions { zone_fills: false },
                    );
                    **pick = metaclaw_kicad_pcb::PickIndex::build(board);
                }
                self.zone_build_started = false;
                return Err(board_error(&self.path, x));
            }
        };
        e.render();
        e.live_render().take_changed_layers();
        self.ids.bind(e.board());
        self.fill_layers = fill_layers_of(e.board());
        self.net_nodes = net_nodes_of(e.board());
        self.core = Core::Edit(Box::new(e));
        self.zones.clear();
        self.zone_queue.clear();
        self.zone_build = None;
        Ok(true)
    }

    /// The board document changed outside a board command (a tree command, undo, redo, a cancelled group):
    /// bring the model up to date and record what changed.
    pub fn refresh_after(&mut self, doc: &Document, p: &mut Pending) -> Result<(), ApiError> {
        if !self.is_editing() {
            let old = self.ids.live_ids();
            self.ensure_editor(doc)?;
            let new = self.ids.live_ids();
            p.delta.then(delta_between(&old, &new));
            p.rebuilt = true;
            p.nets = true;
            p.zones = true;
            return Ok(());
        }
        let path = self.path.clone();
        let Core::Edit(e) = &mut self.core else {
            return Ok(());
        };
        let r = match e.refresh(doc) {
            Ok(r) => r,
            Err(_) => e.rebuild(doc).map_err(|x| board_error(&path, x))?,
        };
        let d = if r.rebuilt {
            let old = self.ids.live_ids();
            self.ids.bind(e.board());
            delta_between(&old, &self.ids.live_ids())
        } else {
            self.ids.update(e.board(), &r.items)
        };
        p.absorb(r, d);
        Ok(())
    }

    /// Plan every crate command against the board as it is (nothing runs): a refusal here leaves everything
    /// unchanged. The uuid counter is put back, so the run gives the same uuids.
    pub fn preplan(&mut self, doc: &Document, steps: &[Crate]) -> Result<(), ApiError> {
        let seq0 = self.uuid_seq;
        let Core::Edit(e) = &self.core else {
            return Err(ApiError::new(
                ErrorKind::Board,
                "the board is not editable yet",
            ));
        };
        let mut result = Ok(());
        for c in steps {
            let mut u = FreshUuids {
                seq: &mut self.uuid_seq,
                board: e.board(),
                ids: &self.ids,
            };
            if let Err(x) = e.command(doc, c, &mut u) {
                result = Err(x.0);
                break;
            }
        }
        self.uuid_seq = seq0;
        result.map_err(|m| refused(self.humanize(&m)))
    }

    /// Run planned crate commands in `session` one after the other, refreshing the editor after each (a later
    /// command plans on the result of the earlier ones). On an error the caller cancels its group and calls
    /// `refresh_after`.
    pub fn run_steps(
        &mut self,
        session: &mut Session,
        steps: &[Crate],
        p: &mut Pending,
    ) -> Result<(), ApiError> {
        let path = self.path.clone();
        for c in steps {
            let planned = {
                let Some(doc) = session.document(&path) else {
                    return Err(board_error(&path, "the board document is not open"));
                };
                let Core::Edit(e) = &self.core else {
                    return Err(ApiError::new(
                        ErrorKind::Board,
                        "the board is not editable yet",
                    ));
                };
                let mut u = FreshUuids {
                    seq: &mut self.uuid_seq,
                    board: e.board(),
                    ids: &self.ids,
                };
                e.command(doc, c, &mut u).map_err(|x| x.0)
            };
            let tc = planned.map_err(|m| refused(self.humanize(&m)))?;
            session
                .execute(Box::new(tc))
                .map_err(|e| ApiError::edit(&e))?;
            let Some(doc) = session.document(&path) else {
                return Err(board_error(&path, "the board document is not open"));
            };
            let Core::Edit(e) = &mut self.core else {
                return Err(ApiError::new(
                    ErrorKind::Board,
                    "the board is not editable yet",
                ));
            };
            let r = e
                .refresh(doc)
                .map_err(|x| refused(format!("The edited board could not be read ({x}).")))?;
            let d = if r.rebuilt {
                let old = self.ids.live_ids();
                self.ids.bind(e.board());
                delta_between(&old, &self.ids.live_ids())
            } else {
                self.ids.update(e.board(), &r.items)
            };
            p.absorb(r, d);
        }
        Ok(())
    }

    /// The board part of a reply from what `p` recorded: the dirty (layer, classes) pairs, fresh buffers of the
    /// loaded ones, the ids, and the flags of `BoardStepPart`.
    pub fn finish_part(&mut self, doc: &Document, p: Pending) -> BoardStepPart {
        let mut part = BoardStepPart {
            scene3d: "none",
            item_capacity: self.ids.capacity(),
            ..BoardStepPart::default()
        };
        let Core::Edit(e) = &mut self.core else {
            return part;
        };
        e.render();
        let changed: BTreeSet<LayerIdx> =
            e.live_render().take_changed_layers().into_iter().collect();
        let b = e.board();
        let n_layers = b.layers.list.len();
        let mut mask = 0u32;
        let mut drills = p.rebuilt;
        let mut outline = p.rebuilt;
        let mut bodies = false;
        for r in &p.items {
            mask |= classes_of(r.kind);
            match r.kind {
                ItemKind::Via => drills = true,
                ItemKind::Pad => {
                    drills |= b
                        .pads
                        .get(r.index as usize)
                        .is_some_and(|p| p.drill.is_some_and(|d| d.width > 0.0));
                    bodies = true;
                }
                ItemKind::Graphic => {
                    if let Some(g) = b.graphics.get(r.index as usize) {
                        outline |= g.owner.is_none() && b.layers.name(g.layer) == "Edge.Cuts";
                        bodies |= g.owner.is_some();
                    }
                }
                ItemKind::Footprint => bodies = true,
                _ => {}
            }
        }
        let layers: Vec<LayerIdx> = if p.rebuilt {
            mask = cls::LAYER_ALL;
            (0..n_layers.min(128) as LayerIdx).collect()
        } else {
            changed.into_iter().collect()
        };
        self.net_nodes = net_nodes_of(b);
        self.fill_layers = fill_layers_of(b);
        part.stale_zones = e
            .stale_zones()
            .iter()
            .map(|&z| {
                self.ids.of(ItemRef {
                    kind: ItemKind::Zone,
                    index: z,
                })
            })
            .filter(|&id| id != NO_ITEM)
            .collect();
        part.stale_zones.sort_unstable();
        if mask != 0 {
            for &l in &layers {
                part.slots.push((u32::from(l), mask));
            }
        }
        part.drills = drills;
        part.outline = outline;
        part.ratsnest = p.nets || p.zones || p.rebuilt;
        part.markers_stale = !p.items.is_empty() || p.rebuilt;
        part.scene3d = if drills || outline || p.rebuilt {
            "all"
        } else if bodies {
            "bodies"
        } else {
            "none"
        };
        part.added = p.delta.added.iter().copied().collect();
        part.changed = p.delta.changed.iter().copied().collect();
        part.removed = p.delta.removed.iter().copied().collect();
        // Fresh buffers of the dirty pairs the page has loaded.
        let mut buffers = Vec::new();
        for &l in &layers {
            for class in cls::LAYER_ORDER {
                if mask & class != 0 && self.loaded.contains(&(u32::from(l), class)) {
                    buffers.push(self.slot(doc, l, class));
                }
            }
        }
        if drills {
            if self.loaded.contains(&(BOARD_WIDE_LAYER, cls::DRILL)) {
                buffers.push(self.drill_slot());
            }
            part.slots.push((BOARD_WIDE_LAYER, cls::DRILL));
        }
        if outline {
            if self.loaded.contains(&(BOARD_WIDE_LAYER, cls::LINE)) {
                buffers.push(self.outline_slot());
            }
            part.slots.push((BOARD_WIDE_LAYER, cls::LINE));
        }
        part.buffers = buffers;
        part.item_capacity = self.ids.capacity();
        part
    }

    // ------------------------------------------------------------------------------ names and refusals

    /// How the visitor names an item ("U101", "U101 pad 3", "via").
    pub fn display_name(&self, r: ItemRef) -> String {
        let b = self.board();
        let i = r.index as usize;
        match r.kind {
            ItemKind::Footprint => b.footprints[i].reference.clone(),
            ItemKind::Pad => {
                let p = &b.pads[i];
                format!(
                    "{} pad {}",
                    b.footprints[p.footprint as usize].reference, p.number
                )
            }
            ItemKind::Track => {
                if b.tracks[i].mid.is_some() {
                    "arc".into()
                } else {
                    "track".into()
                }
            }
            ItemKind::Via => "via".into(),
            ItemKind::Zone => match &b.zones[i].name {
                Some(n) if !n.is_empty() => format!("zone {n}"),
                _ => "zone".into(),
            },
            ItemKind::Graphic => "drawing".into(),
            ItemKind::Text => match b.texts[i].owner {
                Some(f) => format!("{} text", b.footprints[f as usize].reference),
                None => "text".into(),
            },
            ItemKind::Dimension => "dimension".into(),
            ItemKind::Group => b.groups[i].name.clone().unwrap_or_else(|| "group".into()),
        }
    }

    /// The crate's sentence with every item key (a uuid) replaced by the item's name.
    pub fn humanize(&self, text: &str) -> String {
        let bytes = text.as_bytes();
        let is_hex = |c: u8| c.is_ascii_hexdigit();
        let mut out = String::with_capacity(text.len());
        let mut i = 0;
        while i < bytes.len() {
            if i + 36 <= bytes.len() {
                let w = &bytes[i..i + 36];
                let shaped = w.iter().enumerate().all(|(k, &c)| {
                    if matches!(k, 8 | 13 | 18 | 23) {
                        c == b'-'
                    } else {
                        is_hex(c)
                    }
                });
                if shaped && let Some(r) = self.board().find_key(&text[i..i + 36]) {
                    out.push_str(&self.display_name(r));
                    i += 36;
                    continue;
                }
            }
            let ch = text[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
        let mut chars = out.chars();
        match chars.next() {
            Some(c) => c.to_uppercase().chain(chars).collect(),
            None => out,
        }
    }

    // ------------------------------------------------------------------------------- translation

    fn resolve(&self, ids: &[u32]) -> Result<Vec<ItemRef>, ApiError> {
        if ids.is_empty() {
            return Err(bad("the command names no items"));
        }
        let b = self.board();
        let mut out: Vec<ItemRef> = Vec::new();
        let mut stack: Vec<ItemRef> = Vec::new();
        for &id in ids {
            let r = self.item(id)?;
            stack.push(r);
        }
        let mut seen: HashSet<ItemRef> = HashSet::new();
        while let Some(r) = stack.pop() {
            if !seen.insert(r) {
                continue;
            }
            if r.kind == ItemKind::Group {
                stack.extend(b.groups[r.index as usize].items.iter().copied());
            }
            out.push(r);
        }
        out.sort();
        Ok(out)
    }

    fn owner_of_ref(&self, r: ItemRef) -> Option<u32> {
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

    /// Board-level items of a selection; footprint children become their footprint; groups were expanded.
    fn selection(&self, refs: &[ItemRef]) -> Selection {
        let mut s = Selection::default();
        for &r in refs {
            if let Some(f) = self.owner_of_ref(r) {
                push_unique(&mut s.footprints, f);
                continue;
            }
            match r.kind {
                ItemKind::Footprint => push_unique(&mut s.footprints, r.index),
                ItemKind::Track => push_unique(&mut s.tracks, r.index),
                ItemKind::Via => push_unique(&mut s.vias, r.index),
                ItemKind::Zone => push_unique(&mut s.zones, r.index),
                ItemKind::Graphic | ItemKind::Text | ItemKind::Dimension => {
                    push_unique(&mut s.drawings, r)
                }
                ItemKind::Pad | ItemKind::Group => {}
            }
        }
        s
    }

    fn key(&self, kind: ItemKind, index: u32) -> String {
        self.board().key_of(ItemRef { kind, index }).to_string()
    }

    fn locked(&self, kind: ItemKind, index: u32) -> bool {
        let b = self.board();
        let i = index as usize;
        match kind {
            ItemKind::Footprint => b.footprints[i].locked,
            ItemKind::Track => b.tracks[i].locked,
            ItemKind::Via => b.vias[i].locked,
            ItemKind::Zone => b.zones[i].locked,
            ItemKind::Graphic => b.graphics[i].locked,
            _ => false,
        }
    }

    /// Refuse a selection with a locked item, naming it (the sentence of the Inspector's locked rows).
    fn check_unlocked(&self, s: &Selection) -> Result<(), ApiError> {
        let lists: [(ItemKind, &Vec<u32>); 4] = [
            (ItemKind::Footprint, &s.footprints),
            (ItemKind::Track, &s.tracks),
            (ItemKind::Via, &s.vias),
            (ItemKind::Zone, &s.zones),
        ];
        for (kind, list) in lists {
            for &i in list {
                if self.locked(kind, i) {
                    let r = ItemRef { kind, index: i };
                    return Err(refused(format!("{} is locked.", self.display_name(r))));
                }
            }
        }
        for &r in &s.drawings {
            if r.kind == ItemKind::Graphic && self.locked(r.kind, r.index) {
                return Err(refused(format!("This {} is locked.", self.display_name(r))));
            }
        }
        Ok(())
    }

    fn name_of_selection(&self, s: &Selection) -> String {
        if s.len() == 1 {
            if let Some(&f) = s.footprints.first() {
                return self.board().footprints[f as usize].reference.clone();
            }
            if !s.tracks.is_empty() {
                return "track".into();
            }
            if !s.vias.is_empty() {
                return "via".into();
            }
            if !s.zones.is_empty() {
                return "zone".into();
            }
            if let Some(&r) = s.drawings.first() {
                return self.display_name(r);
            }
        }
        format!("{} items", s.len())
    }

    /// The box of a selection (footprint boxes, track ends, via pads, zone boxes, drawing boxes).
    fn selection_box(&self, s: &Selection) -> BBox {
        let b = self.board();
        let mut bb = BBox::empty();
        for &f in &s.footprints {
            let fp = &b.footprints[f as usize];
            if fp.bbox.is_empty() {
                bb.add(fp.at);
            } else {
                bb.union(&fp.bbox);
            }
        }
        for &t in &s.tracks {
            let tr = &b.tracks[t as usize];
            bb.add(tr.start);
            bb.add(tr.end);
            if let Some(m) = tr.mid {
                bb.add(m);
            }
        }
        for &v in &s.vias {
            bb.add(b.vias[v as usize].at);
        }
        for &z in &s.zones {
            bb.union(&b.zones[z as usize].bbox);
        }
        for &r in &s.drawings {
            match r.kind {
                ItemKind::Graphic => bb.union(&b.graphics[r.index as usize].shape.bbox()),
                ItemKind::Text => bb.add(b.texts[r.index as usize].pos),
                _ => {}
            }
        }
        bb
    }

    /// The page command as crate commands (see the module head for the table). Nothing changes here.
    pub fn translate(&self, cmd: &PageCommand) -> Result<Translated, ApiError> {
        let b = self.board();
        let own = |l: &Option<String>, default: String| match l {
            Some(s) if !s.trim().is_empty() => s.clone(),
            _ => default,
        };
        match cmd {
            PageCommand::Move {
                items,
                dx,
                dy,
                drag,
                label,
            } => {
                let by = [finite(*dx, "dx")?, finite(*dy, "dy")?];
                if by == [0.0, 0.0] {
                    return Err(bad("pcb_move: the move is zero"));
                }
                let refs = self.resolve(items)?;
                let s = self.selection(&refs);
                if s.len() == 0 {
                    return Err(refused("Nothing selected can be moved."));
                }
                self.check_unlocked(&s)?;
                let mut steps = Vec::new();
                if !s.footprints.is_empty() {
                    steps.push(Crate::MoveFootprints {
                        footprints: s
                            .footprints
                            .iter()
                            .map(|&f| self.key(ItemKind::Footprint, f))
                            .collect(),
                        by,
                    });
                }
                if !s.tracks.is_empty() {
                    steps.push(Crate::MoveTracks {
                        tracks: s
                            .tracks
                            .iter()
                            .map(|&t| self.key(ItemKind::Track, t))
                            .collect(),
                        by,
                        drag: *drag,
                    });
                }
                if !s.vias.is_empty() {
                    steps.push(Crate::MoveVias {
                        vias: s.vias.iter().map(|&v| self.key(ItemKind::Via, v)).collect(),
                        by,
                        drag: *drag,
                    });
                }
                for &z in &s.zones {
                    steps.push(Crate::MoveZone {
                        zone: self.key(ItemKind::Zone, z),
                        by,
                    });
                }
                if !s.drawings.is_empty() {
                    steps.push(Crate::MoveGraphics {
                        items: s
                            .drawings
                            .iter()
                            .map(|&r| b.key_of(r).to_string())
                            .collect(),
                        by,
                    });
                }
                Ok(Translated {
                    label: own(label, format!("Move {}", self.name_of_selection(&s))),
                    steps,
                    select: Some(items.clone()),
                })
            }
            PageCommand::Rotate {
                items,
                angle,
                about,
                label,
            } => {
                let angle = finite(*angle, "angle")?;
                // A turn beyond ten whole turns is no edit a page makes: 1e308 degrees is finite, but its
                // remainder has no precision left (review of 2026-11-15, hostile command JSON).
                if angle.abs() > MAX_ROTATE_DEGREES {
                    return Err(bad(format!(
                        "pcb_rotate: the angle must be within ±{MAX_ROTATE_DEGREES} degrees"
                    )));
                }
                if angle.rem_euclid(360.0) == 0.0 {
                    return Err(bad("pcb_rotate: the angle is a whole turn"));
                }
                let refs = self.resolve(items)?;
                let s = self.selection(&refs);
                if s.len() == 0 {
                    return Err(refused("Nothing selected can be turned."));
                }
                if !s.zones.is_empty() || !s.drawings.is_empty() {
                    return Err(refused(
                        "Zones, board drawings and texts cannot be turned here yet.",
                    ));
                }
                if s.tracks.iter().any(|&t| b.tracks[t as usize].mid.is_some()) {
                    return Err(refused("Arc tracks cannot be turned here yet."));
                }
                self.check_unlocked(&s)?;
                let pivot = match about {
                    Some(p) => Pt::new(finite(p[0], "about")?, finite(p[1], "about")?),
                    None if s.len() == 1 && s.footprints.len() == 1 => {
                        b.footprints[s.footprints[0] as usize].at
                    }
                    None => self.selection_box(&s).center(),
                };
                let mut steps = Vec::new();
                for &f in &s.footprints {
                    let fp = &b.footprints[f as usize];
                    let key = self.key(ItemKind::Footprint, f);
                    steps.push(Crate::RotateFootprint {
                        footprint: key.clone(),
                        angle,
                    });
                    let to = turn(fp.at, pivot, angle);
                    let by = [to.x - fp.at.x, to.y - fp.at.y];
                    if by[0].abs() > 1e-9 || by[1].abs() > 1e-9 {
                        steps.push(Crate::MoveFootprints {
                            footprints: vec![key],
                            by,
                        });
                    }
                }
                for &v in &s.vias {
                    let at = b.vias[v as usize].at;
                    let to = turn(at, pivot, angle);
                    let by = [to.x - at.x, to.y - at.y];
                    if by[0].abs() > 1e-9 || by[1].abs() > 1e-9 {
                        steps.push(Crate::MoveVias {
                            vias: vec![self.key(ItemKind::Via, v)],
                            by,
                            drag: false,
                        });
                    }
                }
                for &t in &s.tracks {
                    let tr = &b.tracks[t as usize];
                    let key = self.key(ItemKind::Track, t);
                    for (end, p) in [(TrackEnd::Start, tr.start), (TrackEnd::End, tr.end)] {
                        steps.push(Crate::MoveTrackEnd {
                            track: key.clone(),
                            end,
                            to: a2(turn(p, pivot, angle)),
                            drag: false,
                        });
                    }
                }
                Ok(Translated {
                    label: own(label, format!("Rotate {}", self.name_of_selection(&s))),
                    steps,
                    select: Some(items.clone()),
                })
            }
            PageCommand::Flip {
                items,
                direction,
                label,
            } => {
                let refs = self.resolve(items)?;
                let s = self.selection(&refs);
                if s.footprints.is_empty() || s.len() != s.footprints.len() {
                    return Err(refused("Only footprints can be flipped here."));
                }
                self.check_unlocked(&s)?;
                let direction = direction.unwrap_or_default();
                let centre = self.selection_box(&s).center();
                let several = s.footprints.len() > 1;
                let mut steps = Vec::new();
                for &f in &s.footprints {
                    let fp = &b.footprints[f as usize];
                    let key = self.key(ItemKind::Footprint, f);
                    steps.push(Crate::FlipFootprint {
                        footprint: key.clone(),
                        direction,
                    });
                    if several {
                        let by = match direction {
                            FlipDirection::TopBottom => [0.0, 2.0 * (centre.y - fp.at.y)],
                            FlipDirection::LeftRight => [2.0 * (centre.x - fp.at.x), 0.0],
                        };
                        if by[0].abs() > 1e-9 || by[1].abs() > 1e-9 {
                            steps.push(Crate::MoveFootprints {
                                footprints: vec![key],
                                by,
                            });
                        }
                    }
                }
                Ok(Translated {
                    label: own(label, format!("Flip {}", self.name_of_selection(&s))),
                    steps,
                    select: Some(items.clone()),
                })
            }
            PageCommand::Delete { items, label } => {
                let refs = self.resolve(items)?;
                let mut keys: Vec<String> = Vec::new();
                for &r in &refs {
                    push_unique(&mut keys, b.key_of(r).to_string());
                }
                let s = self.selection(&refs);
                let name = if refs.len() == 1 {
                    self.display_name(refs[0])
                } else {
                    format!("{} items", s.len().max(1))
                };
                Ok(Translated {
                    label: own(label, format!("Delete {name}")),
                    steps: vec![Crate::Delete { items: keys }],
                    select: Some(Vec::new()),
                })
            }
            PageCommand::Set {
                items,
                key,
                value,
                label,
            } => self.translate_set(items, key, value, label.as_deref()),
            PageCommand::AddTrack {
                net,
                layer,
                width,
                points,
                label,
            } => {
                finite(*width, "width")?;
                let mut pts: Vec<[f64; 2]> = Vec::new();
                for p in points {
                    let q = [finite(p[0], "a point")?, finite(p[1], "a point")?];
                    if pts.last() != Some(&q) {
                        pts.push(q);
                    }
                }
                if pts.len() < 2 {
                    return Err(bad("pcb_add_track: a track needs two different points"));
                }
                let net = net.clone().unwrap_or_default();
                let steps = pts
                    .windows(2)
                    .map(|w| Crate::AddTrack {
                        start: w[0],
                        end: w[1],
                        mid: None,
                        width: *width,
                        layer: layer.clone(),
                        net: net.clone(),
                    })
                    .collect();
                Ok(Translated {
                    label: own(label, "Add track".into()),
                    steps,
                    select: None,
                })
            }
            PageCommand::AddVia {
                at,
                net,
                diameter,
                drill,
                from,
                to,
                label,
            } => Ok(Translated {
                label: own(label, "Add via".into()),
                steps: vec![Crate::AddVia {
                    at: [finite(at[0], "at")?, finite(at[1], "at")?],
                    size: finite(*diameter, "diameter")?,
                    drill: finite(*drill, "drill")?,
                    from: Some(from.clone()),
                    to: Some(to.clone()),
                    net: net.clone().unwrap_or_default(),
                }],
                select: None,
            }),
            // The studio does no routing (owner, 2026-11-15): `fills` is the only scope.
            PageCommand::Adopt { scope, .. } if scope != "fills" => Err(bad(format!(
                "pcb_adopt: unknown scope {scope:?}; the only scope is \"fills\""
            ))),
            PageCommand::Adopt { .. } => Err(ApiError::new(
                ErrorKind::Unavailable,
                "pcb_adopt: adopting fills comes with group 6",
            )),
        }
    }

    fn translate_set(
        &self,
        items: &[u32],
        key: &str,
        value: &serde_json::Value,
        label: Option<&str>,
    ) -> Result<Translated, ApiError> {
        let b = self.board();
        let refs = self.resolve(items)?;
        let number = || -> Result<f64, ApiError> {
            value
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| bad(format!("pcb_set {key}: the value must be a finite number")))
        };
        let string = || -> Result<String, ApiError> {
            value
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| bad(format!("pcb_set {key}: the value must be a string")))
        };
        let only = |kinds: &[ItemKind]| -> Vec<ItemRef> {
            refs.iter()
                .copied()
                .filter(|r| kinds.contains(&r.kind))
                .collect()
        };
        let none = || refused(format!("No selected item has the property {key}."));
        let unlocked = |rs: &[ItemRef]| -> Result<(), ApiError> {
            for &r in rs {
                if self.locked(r.kind, r.index) {
                    return Err(refused(format!("{} is locked.", self.display_name(r))));
                }
            }
            Ok(())
        };
        let mut steps: Vec<Crate> = Vec::new();
        let field_label = match key {
            "x" => "X",
            "y" => "Y",
            "rotation" => "rotation",
            "side" => "side",
            "reference" => "Reference",
            "value" => "Value",
            "locked" => "lock",
            "width" => "width",
            "layer" => "layer",
            "net" => "net",
            "diameter" => "diameter",
            "drill" => "drill",
            other => return Err(bad(format!("pcb_set: no property {other:?}"))),
        };
        match key {
            "x" | "y" => {
                let v = number()?;
                let fps = only(&[ItemKind::Footprint]);
                let vias = only(&[ItemKind::Via]);
                if fps.is_empty() && vias.is_empty() {
                    return Err(none());
                }
                unlocked(&fps)?;
                unlocked(&vias)?;
                let by_of = |at: Pt| {
                    if key == "x" {
                        [v - at.x, 0.0]
                    } else {
                        [0.0, v - at.y]
                    }
                };
                for r in fps {
                    let at = b.footprints[r.index as usize].at;
                    steps.push(Crate::MoveFootprints {
                        footprints: vec![b.key_of(r).to_string()],
                        by: by_of(at),
                    });
                }
                for r in vias {
                    let at = b.vias[r.index as usize].at;
                    steps.push(Crate::MoveVias {
                        vias: vec![b.key_of(r).to_string()],
                        by: by_of(at),
                        drag: false,
                    });
                }
            }
            "rotation" => {
                let v = number()?;
                let fps = only(&[ItemKind::Footprint]);
                if fps.is_empty() {
                    return Err(none());
                }
                unlocked(&fps)?;
                for r in fps {
                    let now = b.footprints[r.index as usize].rotation;
                    let mut d = (v - now).rem_euclid(360.0);
                    if d > 180.0 {
                        d -= 360.0;
                    }
                    if d.abs() > 1e-9 {
                        steps.push(Crate::RotateFootprint {
                            footprint: b.key_of(r).to_string(),
                            angle: d,
                        });
                    }
                }
            }
            "side" => {
                let side = string()?;
                let want = match side.as_str() {
                    "front" => metaclaw_kicad_pcb::Side::Front,
                    "back" => metaclaw_kicad_pcb::Side::Back,
                    _ => return Err(bad("pcb_set side: the value is front or back")),
                };
                let fps = only(&[ItemKind::Footprint]);
                if fps.is_empty() {
                    return Err(none());
                }
                unlocked(&fps)?;
                for r in fps {
                    if b.footprints[r.index as usize].side != want {
                        steps.push(Crate::FlipFootprint {
                            footprint: b.key_of(r).to_string(),
                            direction: FlipDirection::default(),
                        });
                    }
                }
            }
            "reference" | "value" => {
                let v = string()?;
                let fps = only(&[ItemKind::Footprint]);
                if fps.is_empty() {
                    return Err(none());
                }
                if key == "reference" && fps.len() > 1 {
                    return Err(refused("A reference names one footprint."));
                }
                for r in fps {
                    steps.push(Crate::SetFootprintField {
                        footprint: b.key_of(r).to_string(),
                        name: field_label.into(),
                        value: v.clone(),
                    });
                }
            }
            "locked" => {
                let v = value
                    .as_bool()
                    .ok_or_else(|| bad("pcb_set locked: the value is true or false"))?;
                let rs: Vec<ItemRef> = only(&[
                    ItemKind::Footprint,
                    ItemKind::Track,
                    ItemKind::Via,
                    ItemKind::Zone,
                    ItemKind::Graphic,
                ])
                .into_iter()
                .filter(|&r| r.kind != ItemKind::Graphic || self.owner_of_ref(r).is_none())
                .collect();
                if rs.is_empty() {
                    return Err(none());
                }
                steps.push(Crate::SetLocked {
                    items: rs.iter().map(|&r| b.key_of(r).to_string()).collect(),
                    locked: v,
                });
            }
            "width" => {
                let v = number()?;
                let ts = only(&[ItemKind::Track]);
                if ts.is_empty() {
                    return Err(none());
                }
                steps.push(Crate::SetTrackWidth {
                    tracks: ts.iter().map(|&r| b.key_of(r).to_string()).collect(),
                    width: v,
                });
            }
            "layer" => {
                let v = string()?;
                let ts = only(&[ItemKind::Track]);
                if ts.is_empty() {
                    return Err(none());
                }
                steps.push(Crate::SetTrackLayer {
                    tracks: ts.iter().map(|&r| b.key_of(r).to_string()).collect(),
                    layer: v,
                });
            }
            "net" => {
                let v = string()?;
                let copper = only(&[ItemKind::Track, ItemKind::Via, ItemKind::Zone]);
                let pads = only(&[ItemKind::Pad]);
                if copper.is_empty() && pads.is_empty() {
                    return Err(none());
                }
                if !copper.is_empty() {
                    steps.push(Crate::SetNet {
                        items: copper.iter().map(|&r| b.key_of(r).to_string()).collect(),
                        net: v.clone(),
                    });
                }
                for r in pads {
                    steps.push(Crate::SetPadNet {
                        pad: b.key_of(r).to_string(),
                        net: v.clone(),
                    });
                }
            }
            _ => {
                return Err(refused("Via sizes cannot be changed here yet."));
            }
        }
        if steps.is_empty() {
            return Err(refused("The value is already set."));
        }
        let s = self.selection(&refs);
        let who = self.name_of_selection(&s);
        let default = match (key, value.as_bool()) {
            ("locked", Some(true)) => format!("Lock {who}"),
            ("locked", _) => format!("Unlock {who}"),
            _ => format!("Set {field_label} of {who}"),
        };
        Ok(Translated {
            label: match label {
                Some(l) if !l.trim().is_empty() => l.to_string(),
                _ => default,
            },
            steps,
            select: Some(items.to_vec()),
        })
    }

    // --------------------------------------------------------------------------------- ratsnest

    /// The read core's copper and connectivity, built on the first call (`ReadConnectivity`); `None` once
    /// the board is editable (the editor's own are used then).
    fn read_connectivity(&mut self, doc: &Document) -> Option<&crate::board::ReadConnectivity> {
        let Core::Read { board, .. } = &self.core else {
            return None;
        };
        if self.read_conn.is_none() {
            let copper = metaclaw_kicad_pcb::Copper::build(board, doc);
            let conn = metaclaw_kicad_pcb::Connectivity::build(
                board,
                &copper,
                &metaclaw_kicad_pcb::Untrusted::new(),
            );
            self.read_conn = Some(Box::new(crate::board::ReadConnectivity { copper, conn }));
        }
        self.read_conn.as_deref()
    }

    /// `ratsnest()`: every unrouted connection. On a board that is not editable yet the read core answers
    /// (`ReadConnectivity`); the editor is not built for it.
    pub fn ratsnest(&mut self, doc: &Document) -> Result<RatsnestOut, ApiError> {
        let r = match self.read_connectivity(doc) {
            Some(rc) => rc.conn.ratsnest(),
            None => self.editor_ref()?.connectivity().ratsnest(),
        };
        Ok(RatsnestOut {
            open: (r.lines.len() / 4) as u32,
            lines: r.lines,
            nets: r.nets,
        })
    }

    /// `ratsnestOf(ids, { transform })`: for the copper of the moving items (a footprint's pads, tracks, vias),
    /// one line per anchor from the anchor (untransformed: lane B draws the first point through the move
    /// transform) to the nearest anchor of the same net that does not move, the nearest measured from the
    /// transformed anchor. At most `RATSNEST_OF_LIMIT` lines, the shortest first.
    pub fn ratsnest_of(
        &mut self,
        doc: &Document,
        ids: &[u32],
        t: DragTransform,
    ) -> Result<Vec<f32>, ApiError> {
        let t = t.checked()?;
        let refs = self.resolve(ids)?;
        let none = metaclaw_kicad_pcb::Untrusted::new();
        self.read_connectivity(doc);
        // The copper and the fills connectivity leaves out (W-pcb-1: `left_out_fills`, empty under the crate's
        // default `FillPolicy::AsFile`; the read core counts every stored fill, as that policy does).
        let (b, copper, untrusted) = match (&self.core, &self.read_conn) {
            (Core::Edit(e), _) => (e.board(), e.copper(), e.left_out_fills()),
            (Core::Read { board, .. }, Some(rc)) => (&**board, &rc.copper, &none),
            (Core::Read { .. }, None) => {
                return Err(ApiError::new(
                    ErrorKind::Board,
                    "the board has no copper model",
                ));
            }
        };
        let mut moving: HashSet<ItemRef> = HashSet::new();
        for &r in &refs {
            moving.insert(r);
            if r.kind == ItemKind::Footprint {
                let f = &b.footprints[r.index as usize];
                for p in f.pads.clone() {
                    moving.insert(ItemRef {
                        kind: ItemKind::Pad,
                        index: p,
                    });
                }
            }
        }
        let mut statics: HashMap<u32, Vec<Pt>> = HashMap::new();
        let mut lines: Vec<(f64, [f32; 4])> = Vec::new();
        let mut order: Vec<ItemRef> = moving.iter().copied().collect();
        order.sort();
        for r in order {
            if !matches!(r.kind, ItemKind::Pad | ItemKind::Track | ItemKind::Via) {
                continue;
            }
            for &cid in copper.of_item(r) {
                let Some(cu) = copper.get(cid) else { continue };
                if cu.net == 0 || cu.is_fill() {
                    continue;
                }
                let targets = statics.entry(cu.net).or_insert_with(|| {
                    let mut v = Vec::new();
                    for id in copper.net_ids(cu.net) {
                        let Some(o) = copper.get(id) else { continue };
                        if moving.contains(&o.item)
                            || (o.is_fill() && untrusted.contains(&o.item.index))
                        {
                            continue;
                        }
                        v.extend(o.anchors());
                    }
                    v
                });
                for a in cu.anchors() {
                    let at = t.apply(a);
                    let best = targets
                        .iter()
                        .map(|&q| (q.dist(at), q))
                        .min_by(|x, y| x.0.total_cmp(&y.0));
                    if let Some((d, q)) = best {
                        lines.push((d, [a.x as f32, a.y as f32, q.x as f32, q.y as f32]));
                    }
                }
            }
        }
        lines.sort_by(|x, y| x.0.total_cmp(&y.0));
        lines.truncate(RATSNEST_OF_LIMIT);
        Ok(lines.into_iter().flat_map(|(_, l)| l).collect())
    }
}
