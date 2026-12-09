//! Render geometry kept up to date item by item: the geometry of every item is kept on its own
//! (`ItemGeometry`), and the flat buffers of a layer are put together again from those pieces only when
//! one of its items changed. Nothing is re-triangulated except the items that changed.

use std::collections::{BTreeSet, HashMap};

use metaclaw_kicad::Document;

use crate::layers::LayerIdx;
use crate::model::{Board, ItemRef, item_id_of};
use crate::render::{
    DRAW_ORDER, Drills, ItemGeometry, LayerGeometry, Mesh, Polylines, RenderGeometry,
};

fn rank(r: ItemRef) -> Option<u8> {
    DRAW_ORDER
        .iter()
        .position(|&k| k == r.kind)
        .map(|p| p as u8)
}

fn append_mesh(to: &mut Mesh, from: &Mesh) {
    let base = (to.positions.len() / 2) as u32;
    let first = to.indices.len() as u32;
    to.positions.extend_from_slice(&from.positions);
    to.indices.extend(from.indices.iter().map(|&i| i + base));
    for r in from.runs.chunks(3) {
        to.runs.extend([r[0], r[1] + first, r[2]]);
    }
}

fn append_lines(to: &mut Polylines, from: &Polylines) {
    if from.items.is_empty() {
        return;
    }
    if to.starts.is_empty() {
        to.starts.push(0);
    }
    let base = (to.coords.len() / 2) as u32;
    to.coords.extend_from_slice(&from.coords);
    to.starts.extend(from.starts[1..].iter().map(|&s| s + base));
    to.widths.extend_from_slice(&from.widths);
    to.closed.extend_from_slice(&from.closed);
    to.items.extend_from_slice(&from.items);
}

fn append_layer(to: &mut LayerGeometry, from: &LayerGeometry) {
    to.segments.extend_from_slice(&from.segments);
    to.segment_items.extend_from_slice(&from.segment_items);
    to.circles.extend_from_slice(&from.circles);
    to.circle_items.extend_from_slice(&from.circle_items);
    append_mesh(&mut to.shapes, &from.shapes);
    append_mesh(&mut to.zones, &from.zones);
    append_lines(&mut to.lines, &from.lines);
    append_lines(&mut to.zone_outlines, &from.zone_outlines);
    append_lines(&mut to.keepouts, &from.keepouts);
    to.texts.extend(from.texts.iter().cloned());
}

fn append_drills(to: &mut Drills, from: &Drills) {
    to.holes.extend_from_slice(&from.holes);
    to.items.extend_from_slice(&from.items);
    to.plated.extend_from_slice(&from.plated);
}

#[derive(Clone, Debug, Default)]
pub struct LiveRender {
    zone_fills: bool,
    pieces: HashMap<u32, ItemGeometry>,
    /// Per layer: the items drawing on it, in draw order (rank in `DRAW_ORDER`, index).
    layer_items: Vec<BTreeSet<(u8, u32)>>,
    drill_items: BTreeSet<(u8, u32)>,
    geometry: RenderGeometry,
    dirty: BTreeSet<LayerIdx>,
    drills_dirty: bool,
    outline_dirty: bool,
    /// Layers re-assembled since the last `take_changed_layers`.
    changed: BTreeSet<LayerIdx>,
    fill_points: usize,
}

impl LiveRender {
    /// The geometry of every live item; `geometry()` then equals `RenderGeometry::build_with` with the
    /// same `zone_fills`.
    pub fn build(board: &Board, doc: &Document, zone_fills: bool) -> LiveRender {
        let mut lr = LiveRender {
            zone_fills,
            geometry: RenderGeometry::empty_for(board),
            outline_dirty: true,
            drills_dirty: true,
            ..LiveRender::default()
        };
        let mut items = Vec::new();
        for kind in DRAW_ORDER {
            for i in 0..board.len_of(kind) {
                let r = ItemRef {
                    kind,
                    index: i as u32,
                };
                if board.is_live(r) {
                    items.push(r);
                }
            }
        }
        lr.update(board, doc, &items);
        lr
    }

    fn ensure_layers(&mut self, board: &Board) {
        let n = board.layers.list.len();
        if self.layer_items.len() < n {
            self.layer_items.resize(n, BTreeSet::new());
        }
        while self.geometry.layers.len() < n {
            let i = self.geometry.layers.len();
            let l = &board.layers.list[i];
            self.geometry.layers.push(LayerGeometry {
                layer: i as LayerIdx,
                name: l.name.clone(),
                copper: l.is_copper(),
                ..LayerGeometry::default()
            });
            self.dirty.insert(i as LayerIdx);
        }
    }

    /// Recompute the geometry of changed, added or removed items (`Board::is_live` tells removal).
    pub fn update(&mut self, board: &Board, doc: &Document, items: &[ItemRef]) {
        self.ensure_layers(board);
        for &r in items {
            let Some(rk) = rank(r) else { continue };
            let id = item_id_of(r);
            if let Some(old) = self.pieces.remove(&id) {
                for lg in &old.layers {
                    self.layer_items[lg.layer as usize].remove(&(rk, r.index));
                    self.dirty.insert(lg.layer);
                }
                if !old.drills.items.is_empty() {
                    self.drill_items.remove(&(rk, r.index));
                    self.drills_dirty = true;
                }
                self.fill_points -= old.fill_points;
            }
            if !board.is_live(r) {
                continue;
            }
            let g = ItemGeometry::of(board, doc, r, self.zone_fills);
            if g.layers.is_empty() && g.drills.items.is_empty() {
                continue;
            }
            for lg in &g.layers {
                self.layer_items[lg.layer as usize].insert((rk, r.index));
                self.dirty.insert(lg.layer);
            }
            if !g.drills.items.is_empty() {
                self.drill_items.insert((rk, r.index));
                self.drills_dirty = true;
            }
            self.fill_points += g.fill_points;
            self.pieces.insert(id, g);
        }
    }

    /// The board outline changed (an Edge.Cuts graphic was edited).
    pub fn outline_changed(&mut self) {
        self.outline_dirty = true;
    }

    fn piece(&self, rk: u8, index: u32) -> Option<&ItemGeometry> {
        let r = ItemRef {
            kind: DRAW_ORDER[rk as usize],
            index,
        };
        self.pieces.get(&item_id_of(r))
    }

    /// The flat buffers, re-assembled for the layers whose items changed.
    pub fn geometry(&mut self, board: &Board) -> &RenderGeometry {
        self.ensure_layers(board);
        let any = !self.dirty.is_empty() || self.drills_dirty || self.outline_dirty;
        for l in std::mem::take(&mut self.dirty) {
            let li = l as usize;
            let mut lg = LayerGeometry {
                layer: l,
                name: self.geometry.layers[li].name.clone(),
                copper: self.geometry.layers[li].copper,
                ..LayerGeometry::default()
            };
            for &(rk, index) in &self.layer_items[li] {
                if let Some(p) = self.piece(rk, index)
                    && let Some(from) = p.layers.iter().find(|g| g.layer == l)
                {
                    append_layer(&mut lg, from);
                }
            }
            self.geometry.layers[li] = lg;
            self.changed.insert(l);
        }
        if self.drills_dirty {
            let mut d = Drills::default();
            for &(rk, index) in &self.drill_items {
                if let Some(p) = self.piece(rk, index) {
                    append_drills(&mut d, &p.drills);
                }
            }
            self.geometry.drills = d;
            self.drills_dirty = false;
        }
        if self.outline_dirty {
            self.geometry.outline = Polylines::default();
            self.geometry.add_outline(board);
            self.outline_dirty = false;
        }
        if any {
            self.geometry.stats.fill_points = self.fill_points;
            self.geometry.finish();
        }
        &self.geometry
    }

    /// Layers whose buffers were re-assembled since the last call (what a view uploads again).
    pub fn take_changed_layers(&mut self) -> Vec<LayerIdx> {
        std::mem::take(&mut self.changed).into_iter().collect()
    }

    /// The stored geometry of one item.
    pub fn item(&self, r: ItemRef) -> Option<&ItemGeometry> {
        self.pieces.get(&item_id_of(r))
    }
}
