//! Connectivity of copper per net: islands (connected pieces), the unconnected items as KiCad counts them,
//! the ratsnest between islands, and dangling track ends and vias.
//!
//! Rules (as KiCad's connectivity algorithm, measured against pcbnew and `kicad-cli pcb drc` on KiCad's
//! demo boards; see README):
//! - Only copper of the same net connects; net 0 (no net) is not computed. NPTH pads are not copper.
//! - Pads, vias, tracks and board drawings on copper with a net (`gr_rect`, `gr_line`, ... with `(net n)`)
//!   connect when their shapes touch on a copper layer they share (a via spans its layers, a through-hole
//!   pad its copper layers).
//! - A track connects to a zone fill when one of its ends lies in the fill; a pad or via when its shape
//!   touches the fill; two fills of the net on one layer when they touch.
//! - Every filled polygon is a node of its own (one island of the zone on one layer). Fills are used as
//!   stored, also those of zones that need a refill (KiCad's rule until the next refill); the caller may
//!   name fills to leave out (`Untrusted`, `BoardEditor::left_out_fills` under
//!   `FillPolicy::LeaveOutStale`).
//! - The unconnected count of a net is its number of islands minus one, where an island made of a single
//!   fill and nothing else does not count (KiCad leaves such zone islands out of the ratsnest); islands
//!   without a pad (a floating track) do count.
//! - Net propagation (KiCad's `CN_CONNECTIVITY_ALGO::PropagateNets`, which pcbnew and `kicad-cli pcb drc`
//!   run whenever they compute the ratsnest): copper touching copper of another net is linked when at least
//!   one of the two can change its net (a track, arc or via that is not free; pads, drawings and free vias
//!   cannot); zone fills take no part. In
//!   every cluster of linked tracks, vias and pads whose pads (other than free pads) all have one net,
//!   every track and via takes that net; a cluster without pads takes the net of its first track or via
//!   in the file; a cluster with pads of two nets (a short) keeps its nets. Before that, a via linked
//!   to nothing but zone fills, none of its own net, takes the lowest net of those fills. The islands, the ratsnest and
//!   the unconnected count use the propagated nets (`Connectivity::propagated`); the file is not changed.
//! - Dangling track ends and vias count every linked copper, of any net (KiCad's
//!   `TestTrackEndpointDangling` does not compare nets).

use std::collections::{HashMap, HashSet};

use crate::copper::{Copper, CuGeom, CuItem, TOUCH, gap, signed_gap};

/// Half a nanometre: round copper must reach this far into another piece to connect.
const STRICT: f64 = 5e-7;
use crate::geom::{BBox, Pt};
use crate::layers::LayerSet;
use crate::model::{Board, ItemKind, ItemRef, NetIdx};

/// One connected piece of a net's copper.
#[derive(Clone, Debug, PartialEq)]
pub struct Island {
    /// Copper ids (`Copper::get`), sorted.
    pub copper: Vec<u32>,
    pub pads: usize,
    /// Whether it takes part in the ratsnest and the unconnected count.
    pub counted: bool,
}

/// A ratsnest line: the nearest anchors of two islands (an edge of the minimum spanning tree over the
/// net's counted islands).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RatsEdge {
    pub net: NetIdx,
    pub from: ItemRef,
    pub from_pos: Pt,
    pub to: ItemRef,
    pub to_pos: Pt,
}

impl RatsEdge {
    pub fn length(&self) -> f64 {
        self.from_pos.dist(self.to_pos)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct NetConnectivity {
    pub islands: Vec<Island>,
    pub edges: Vec<RatsEdge>,
}

impl NetConnectivity {
    pub fn unconnected(&self) -> usize {
        self.edges.len()
    }
}

/// Flat ratsnest buffers for a view: `lines` x1 y1 x2 y2 per line, `nets[k]` the net index of line k.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RatsnestLines {
    pub lines: Vec<f32>,
    pub nets: Vec<u32>,
}

/// Connectivity of every net (net 0 excluded), recomputed per net, with KiCad's net propagation.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Contact {
    nets: (NetIdx, NetIdx),
    items: (ItemRef, ItemRef),
}

#[derive(Clone, Debug, Default)]
pub struct Connectivity {
    /// Per net, by the nets written in the file.
    nets: HashMap<NetIdx, NetConnectivity>,
    /// Links between copper of different nets: (lower id, higher id) -> their file nets and items.
    contacts: HashMap<(u32, u32), Contact>,
    /// Copper (tracks and vias) whose net KiCad's propagation changes: id -> (file net, KiCad's net).
    moved: HashMap<u32, (NetIdx, NetIdx)>,
    /// Nets whose connectivity with the propagated nets differs from `nets` (empty islands: the net has
    /// no copper left).
    propagated: HashMap<NetIdx, NetConnectivity>,
    /// The links and the nets of the clusters the last propagation looked at (it is reused while
    /// neither changes).
    prop_keys: Vec<(u32, u32)>,
    prop_nets: HashSet<NetIdx>,
    /// The result of the last cluster propagation.
    cluster_moved: HashMap<u32, (NetIdx, NetIdx)>,
    /// Vias linked to zone fills only, none of their net: KiCad gives them the lowest net code of
    /// those fills (id -> file net, zone net).
    zone_vias: HashMap<u32, (NetIdx, NetIdx)>,
}

/// Fills that connectivity does not use (zones by index): empty for KiCad's rule, the zones that need a
/// refill under `FillPolicy::LeaveOutStale`.
pub type Untrusted = HashSet<u32>;

fn usable(cu: &CuItem, untrusted: &Untrusted) -> bool {
    !(cu.is_fill() && untrusted.contains(&cu.item.index))
}

/// Copper that KiCad's net propagation may give another net: tracks, arcs and vias, except a free via
/// (`(free yes)`, a stitching via: KiCad's `CN_LIST::Add` gives it `CanChangeNet() == !GetIsFree()`).
fn changeable(board: &Board, cu: &CuItem) -> bool {
    match cu.item.kind {
        ItemKind::Track => true,
        ItemKind::Via => board
            .vias
            .get(cu.item.index as usize)
            .is_some_and(|v| !v.free),
        _ => false,
    }
}

/// Whether KiCad's connectivity graph links two pieces of copper whatever their nets: as `connects`,
/// except that two pieces that cannot change net (pads, fills, free vias, drawings) of different nets
/// are never linked.
///
/// Between nets, a via whose unused layers are removed (`(remove_unused_layers yes)`) has its pad only
/// on the layers where it is flashed (its end layers when it keeps them, and the layers where a track,
/// arc or pad of its own net touches it: KiCad's `PCB_VIA::FlashLayer`); on the others only its hole is
/// copper (vme-wren: a track on In8.Cu crossing the annulus of an unflashed P3V3 via is not linked to
/// it).
pub fn links(board: &Board, copper: &Copper, a: &CuItem, b: &CuItem) -> bool {
    if a.net != b.net {
        if !changeable(board, a) && !changeable(board, b) {
            return false;
        }
        if let Some(linked) = unflashed_via_links(board, copper, a, b) {
            return linked;
        }
    }
    connects(a, b)
}

/// `links` between nets where one side is a via with its unused layers removed: `None` when neither is.
fn unflashed_via_links(board: &Board, copper: &Copper, a: &CuItem, b: &CuItem) -> Option<bool> {
    let via_of = |c: &CuItem| {
        (c.item.kind == ItemKind::Via)
            .then(|| board.vias.get(c.item.index as usize))
            .flatten()
            .filter(|v| v.remove_unused_layers)
    };
    let (v, me, other) = match (via_of(a), via_of(b)) {
        (Some(v), _) => (v, a, b),
        (None, Some(v)) => (v, b, a),
        (None, None) => return None,
    };
    let shared = LayerSet(me.layers.0 & other.layers.0);
    let mut flashed = LayerSet::EMPTY;
    for l in shared.iter() {
        let end = v.keep_end_layers && (l == v.from || l == v.to);
        if end || own_net_on_layer(copper, me, l) {
            flashed = flashed.union(LayerSet::single(l));
        }
    }
    let hole_layers = LayerSet(shared.0 & !flashed.0);
    let mut pad = me.clone();
    pad.layers = flashed;
    let mut hole = me.clone();
    hole.layers = hole_layers;
    if let CuGeom::Round { r, .. } = &mut hole.geom {
        *r = v.drill / 2.0;
    }
    Some(
        (!flashed.is_empty() && connects(&pad, other))
            || (!hole_layers.is_empty() && connects(&hole, other)),
    )
}

/// Whether a track, arc or pad of the via's own net touches the via's pad on layer `l`.
fn own_net_on_layer(copper: &Copper, via: &CuItem, l: crate::layers::LayerIdx) -> bool {
    let mut on_l = via.clone();
    on_l.layers = LayerSet::single(l);
    let mut found = false;
    copper.query(&via.bbox.inflate(TOUCH), on_l.layers, |_, o| {
        if !found
            && o.item != via.item
            && o.net == via.net
            && matches!(o.item.kind, ItemKind::Track | ItemKind::Pad)
            && connects(&on_l, o)
        {
            found = true;
        }
    });
    found
}

/// Whether two pieces of copper of one net that share a layer are connected.
pub fn connects(a: &CuItem, b: &CuItem) -> bool {
    if !a.layers.intersects(b.layers) {
        return false;
    }
    // KiCad's `CN_VISITOR::checkZoneItemConnection`: a track end inside the fill, or else the track's
    // shape overlapping it (a teardrop's fill lies over the track's side, not over its end).
    let track_in_fill = |t: &CuItem, f: &CuItem| match &t.geom {
        CuGeom::Round { pts, .. } => {
            let ends = [pts[0], pts[pts.len() - 1]];
            ends.iter().any(|&p| f.covers(p)) || signed_gap(t, f, TOUCH).0 < -STRICT
        }
        _ => false,
    };
    match (a.is_fill(), b.is_fill()) {
        (false, true) if a.item.kind == ItemKind::Track => track_in_fill(a, b),
        (true, false) if b.item.kind == ItemKind::Track => track_in_fill(b, a),
        // KiCad's collision tests on integer nanometres are strict: a track or via whose edge only
        // meets another piece (distance exactly zero) is not connected to it.
        _ if matches!(a.geom, CuGeom::Round { .. }) || matches!(b.geom, CuGeom::Round { .. }) => {
            signed_gap(a, b, TOUCH).0 < -STRICT
        }
        _ => gap(a, b, TOUCH).0 <= TOUCH,
    }
}

struct Uf(Vec<u32>);

impl Uf {
    fn new(n: usize) -> Uf {
        Uf((0..n as u32).collect())
    }
    fn find(&mut self, mut x: u32) -> u32 {
        while self.0[x as usize] != x {
            let p = self.0[x as usize];
            self.0[x as usize] = self.0[p as usize];
            x = p;
        }
        x
    }
    fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra.max(rb) as usize] = ra.min(rb);
        }
    }
}

/// The islands and ratsnest of one net (by the nets written in the file, without propagation).
pub fn net_connectivity(copper: &Copper, net: NetIdx, untrusted: &Untrusted) -> NetConnectivity {
    let ids: Vec<u32> = copper
        .net_ids(net)
        .into_iter()
        .filter(|&id| copper.get(id).is_some_and(|c| usable(c, untrusted)))
        .collect();
    islands_of(copper, net, ids)
}

/// The islands and ratsnest of the given copper (sorted ids, all usable), taken as one net.
fn islands_of(copper: &Copper, net: NetIdx, ids: Vec<u32>) -> NetConnectivity {
    let local: HashMap<u32, u32> = ids
        .iter()
        .enumerate()
        .map(|(k, &id)| (id, k as u32))
        .collect();
    let mut uf = Uf::new(ids.len());
    for (k, &id) in ids.iter().enumerate() {
        let Some(cu) = copper.get(id) else { continue };
        copper.query(&cu.bbox.inflate(TOUCH), cu.layers, |oid, o| {
            if oid <= id {
                return;
            }
            let Some(&ok) = local.get(&oid) else { return };
            if uf.find(k as u32) != uf.find(ok) && connects(cu, o) {
                uf.union(k as u32, ok);
            }
        });
    }
    let mut groups: HashMap<u32, Vec<u32>> = HashMap::new();
    for (k, &id) in ids.iter().enumerate() {
        groups.entry(uf.find(k as u32)).or_default().push(id);
    }
    let mut islands: Vec<Island> = groups
        .into_values()
        .map(|mut v| {
            v.sort_unstable();
            let pads = v
                .iter()
                .filter(|&&id| copper.get(id).is_some_and(|c| c.item.kind == ItemKind::Pad))
                .count();
            let lone_fill = v.len() == 1 && copper.get(v[0]).is_some_and(CuItem::is_fill);
            Island {
                copper: v,
                pads,
                counted: !lone_fill,
            }
        })
        .collect();
    islands.sort_by_key(|i| i.copper[0]);
    let edges = spanning_edges(copper, net, &islands);
    NetConnectivity { islands, edges }
}

/// Prim's minimum spanning tree over the counted islands, with the distance between two islands the
/// shortest distance between their anchors.
fn spanning_edges(copper: &Copper, net: NetIdx, islands: &[Island]) -> Vec<RatsEdge> {
    let counted: Vec<&Island> = islands.iter().filter(|i| i.counted).collect();
    let k = counted.len();
    if k < 2 {
        return Vec::new();
    }
    let anchors: Vec<Vec<(Pt, ItemRef)>> = counted
        .iter()
        .map(|i| {
            i.copper
                .iter()
                .filter_map(|&id| copper.get(id))
                .flat_map(|c| c.anchors().into_iter().map(move |p| (p, c.item)))
                .collect()
        })
        .collect();
    let nearest = |a: usize, b: usize| {
        let mut best = (f64::INFINITY, 0usize, 0usize);
        for (x, &(p, _)) in anchors[a].iter().enumerate() {
            for (y, &(q, _)) in anchors[b].iter().enumerate() {
                let d = (p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y);
                if d < best.0 {
                    best = (d, x, y);
                }
            }
        }
        best
    };
    let mut in_tree = vec![false; k];
    // For each island outside the tree: (squared distance, tree island, anchor there, anchor here).
    let mut best: Vec<(f64, usize, usize, usize)> = vec![(f64::INFINITY, 0, 0, 0); k];
    in_tree[0] = true;
    for (j, slot) in best.iter_mut().enumerate().skip(1) {
        let (d, x, y) = nearest(0, j);
        *slot = (d, 0, x, y);
    }
    let mut edges = Vec::with_capacity(k - 1);
    for _ in 1..k {
        let mut pick = None;
        for j in 0..k {
            if !in_tree[j] && pick.is_none_or(|p: usize| best[j].0 < best[p].0) {
                pick = Some(j);
            }
        }
        let Some(j) = pick else { break };
        in_tree[j] = true;
        let (_, t, x, y) = best[j];
        let (pa, ia) = anchors[t][x];
        let (pb, ib) = anchors[j][y];
        edges.push(RatsEdge {
            net,
            from: ia,
            from_pos: pa,
            to: ib,
            to_pos: pb,
        });
        for o in 0..k {
            if !in_tree[o] {
                let (d, x2, y2) = nearest(j, o);
                if d < best[o].0 {
                    best[o] = (d, j, x2, y2);
                }
            }
        }
    }
    edges
}

/// KiCad's free pad (`PAD::IsFreePad`): pin type `free` on a net named `unconnected-(...)`. It does not
/// give its net to a cluster.
fn free_pad(board: &Board, cu: &CuItem) -> bool {
    if cu.item.kind != ItemKind::Pad {
        return false;
    }
    let Some(p) = board.pads.get(cu.item.index as usize) else {
        return false;
    };
    let name = &board.net(p.net).name;
    let short = name.rsplit('/').next().unwrap_or(name);
    p.pintype.as_deref() == Some("free") && short.starts_with("unconnected-(")
}

/// KiCad's deferred via net (`CN_VISITOR::checkZoneItemConnection`, applied before clustering): a via
/// linked to nothing but zone fills, none of them of its own net, takes the lowest net of those fills.
fn zone_via_net(
    board: &Board,
    copper: &Copper,
    id: u32,
    cu: &CuItem,
    untrusted: &Untrusted,
) -> Option<NetIdx> {
    if cu.item.kind != ItemKind::Via {
        return None;
    }
    let mut zones: Vec<NetIdx> = Vec::new();
    let mut other = false;
    copper.query(&cu.bbox.inflate(TOUCH), cu.layers, |oid, o| {
        if other || oid == id || !usable(o, untrusted) || !links(board, copper, cu, o) {
            return;
        }
        if o.is_fill() {
            zones.push(o.net);
        } else {
            other = true;
        }
    });
    if other || zones.is_empty() || zones.contains(&cu.net) {
        return None;
    }
    zones
        .into_iter()
        .filter(|&n| n != 0)
        .min_by_key(|&n| board.net_rank(n))
}

/// The place of a track or via in the file (KiCad's item list follows it).
fn file_order(board: &Board, r: ItemRef) -> Option<u32> {
    let i = r.index as usize;
    match r.kind {
        ItemKind::Track => board.tracks.get(i).map(|t| t.node.as_u32()),
        ItemKind::Via => board.vias.get(i).map(|v| v.node.as_u32()),
        _ => None,
    }
}

/// KiCad's net propagation (`PropagateNets`, clusters searched without zones): from every link between
/// nets, the cluster of tracks, vias and pads linked to it (fills are not part of it); when the
/// cluster's pads other than free pads have exactly one net, its tracks and vias of other nets take
/// that net; a cluster without such pads takes the net of its first track or via in the file. Returns the moved copper (id -> file net, new net) and the nets of every cluster.
fn propagate(
    board: &Board,
    copper: &Copper,
    links_between: &[(u32, u32)],
) -> (HashMap<u32, (NetIdx, NetIdx)>, HashSet<NetIdx>) {
    let mut moved = HashMap::new();
    let mut all_nets = HashSet::new();
    let mut seen: HashSet<u32> = HashSet::new();
    for &(start, _) in links_between {
        if !seen.insert(start) {
            continue;
        }
        let mut queue = vec![start];
        let mut members = Vec::new();
        let mut pad_nets: Vec<NetIdx> = Vec::new();
        while let Some(id) = queue.pop() {
            let Some(cu) = copper.get(id) else { continue };
            members.push(id);
            all_nets.insert(cu.net);
            if cu.item.kind == ItemKind::Pad && cu.net != 0 && !free_pad(board, cu) {
                pad_nets.push(cu.net);
            }
            copper.query(&cu.bbox.inflate(TOUCH), cu.layers, |oid, o| {
                if !o.is_fill() && !seen.contains(&oid) && links(board, copper, cu, o) {
                    seen.insert(oid);
                    queue.push(oid);
                }
            });
        }
        pad_nets.sort_unstable();
        pad_nets.dedup();
        let to = match pad_nets[..] {
            [n] => n,
            // No pad: KiCad takes the net of the cluster's first item in its item list (tracks and
            // vias in file order) that has a net.
            [] => {
                let first = members
                    .iter()
                    .filter_map(|&id| copper.get(id))
                    .filter(|c| c.net != 0)
                    .filter_map(|c| file_order(board, c.item).map(|o| (o, c.net)))
                    .min();
                match first {
                    Some((_, n)) => n,
                    None => continue,
                }
            }
            _ => continue,
        };
        for id in members {
            if let Some(cu) = copper.get(id)
                && changeable(board, cu)
                && cu.net != to
            {
                moved.insert(id, (cu.net, to));
            }
        }
    }
    (moved, all_nets)
}

impl Connectivity {
    pub fn build(board: &Board, copper: &Copper, untrusted: &Untrusted) -> Connectivity {
        let mut c = Connectivity::default();
        let nets: Vec<NetIdx> = copper.nets();
        for &n in &nets {
            if n == 0 {
                continue;
            }
            let nc = net_connectivity(copper, n, untrusted);
            if !nc.islands.is_empty() {
                c.nets.insert(n, nc);
            }
        }
        // Every link between nets has a track or via on one side: look from those only.
        for (id, cu) in copper.iter() {
            if changeable(board, cu) {
                c.scan_contacts(board, copper, id, cu);
            }
        }
        for (id, cu) in copper.iter() {
            if let Some(to) = zone_via_net(board, copper, id, cu, untrusted) {
                c.zone_vias.insert(id, (cu.net, to));
            }
        }
        c.repropagate(board, copper, &nets, untrusted);
        c
    }

    /// Recompute the deferred zone net of the given vias (others keep theirs); entries of copper that is
    /// gone are dropped.
    fn rescan_zone_vias(
        &mut self,
        board: &Board,
        copper: &Copper,
        vias: &HashSet<u32>,
        untrusted: &Untrusted,
    ) {
        self.zone_vias
            .retain(|&id, _| copper.get(id).is_some_and(|c| c.item.kind == ItemKind::Via));
        for &id in vias {
            self.zone_vias.remove(&id);
            if let Some(cu) = copper.get(id)
                && let Some(to) = zone_via_net(board, copper, id, cu, untrusted)
            {
                self.zone_vias.insert(id, (cu.net, to));
            }
        }
    }

    /// Vias near the given copper and near the given boxes.
    fn via_candidates(copper: &Copper, near: &[u32], boxes: &[(BBox, LayerSet)]) -> HashSet<u32> {
        let mut out = HashSet::new();
        for (bb, layers) in boxes {
            copper.query(&bb.inflate(TOUCH), *layers, |oid, o| {
                if o.item.kind == ItemKind::Via {
                    out.insert(oid);
                }
            });
        }
        for &id in near {
            let Some(cu) = copper.get(id) else { continue };
            copper.query(&cu.bbox.inflate(TOUCH), cu.layers, |oid, o| {
                if o.item.kind == ItemKind::Via {
                    out.insert(oid);
                }
            });
        }
        out
    }

    /// Record the links of one piece of copper with copper of other nets (fills are left out: KiCad's
    /// propagation does not look at zones).
    fn scan_contacts(&mut self, board: &Board, copper: &Copper, id: u32, cu: &CuItem) {
        if cu.is_fill() {
            return;
        }
        let mine = changeable(board, cu);
        copper.query(&cu.bbox.inflate(TOUCH), cu.layers, |oid, o| {
            if o.net == cu.net || oid == id || !(mine || changeable(board, o)) || o.is_fill() {
                return;
            }
            if links(board, copper, cu, o) {
                let (key, nets, items) = if id < oid {
                    ((id, oid), (cu.net, o.net), (cu.item, o.item))
                } else {
                    ((oid, id), (o.net, cu.net), (o.item, cu.item))
                };
                self.contacts.insert(key, Contact { nets, items });
            }
        });
    }

    /// Recompute the named nets (others are kept as they are). `nets` must name every net that gained or
    /// lost copper (as `Copper::update` returns them, net 0 included) or whose fills `untrusted` now
    /// leaves out or takes in again.
    pub fn update(
        &mut self,
        board: &Board,
        copper: &Copper,
        nets: &[NetIdx],
        untrusted: &Untrusted,
    ) {
        for &n in nets {
            if n == 0 {
                continue;
            }
            let nc = net_connectivity(copper, n, untrusted);
            if nc.islands.is_empty() {
                self.nets.remove(&n);
            } else {
                self.nets.insert(n, nc);
            }
        }
        let touched: HashSet<NetIdx> = nets.iter().copied().collect();
        self.contacts
            .retain(|_, c| !touched.contains(&c.nets.0) && !touched.contains(&c.nets.1));
        for &n in nets {
            for id in copper.net_ids(n) {
                if let Some(cu) = copper.get(id)
                    && usable(cu, untrusted)
                {
                    self.scan_contacts(board, copper, id, cu);
                }
            }
        }
        let vias: HashSet<u32> = copper
            .iter()
            .filter(|(_, c)| c.item.kind == ItemKind::Via)
            .map(|(id, _)| id)
            .collect();
        self.rescan_zone_vias(board, copper, &vias, untrusted);
        self.repropagate(board, copper, nets, untrusted);
    }

    /// As `update`, when the only copper that changed is that of `items` (changed, added or removed;
    /// `nets` as for `update`) and the left-out fills are the same: the links between nets are looked
    /// for around those items only. `before`: the boxes and layers of the items' copper other than
    /// fills before the change (vias they touched are looked at again).
    pub fn update_items(
        &mut self,
        board: &Board,
        copper: &Copper,
        nets: &[NetIdx],
        items: &[ItemRef],
        before: &[(BBox, LayerSet)],
        untrusted: &Untrusted,
    ) {
        for &n in nets {
            if n == 0 {
                continue;
            }
            let nc = net_connectivity(copper, n, untrusted);
            if nc.islands.is_empty() {
                self.nets.remove(&n);
            } else {
                self.nets.insert(n, nc);
            }
        }
        let touched: HashSet<ItemRef> = items.iter().copied().collect();
        // Vias that lose a link to a touched item of another net are looked at again.
        let mut near: Vec<u32> = Vec::new();
        for (&(a, b), c) in &self.contacts {
            if touched.contains(&c.items.0) && !touched.contains(&c.items.1) {
                near.push(b);
            } else if touched.contains(&c.items.1) && !touched.contains(&c.items.0) {
                near.push(a);
            }
        }
        self.contacts
            .retain(|_, c| !touched.contains(&c.items.0) && !touched.contains(&c.items.1));
        near.extend(
            items
                .iter()
                .flat_map(|&r| copper.of_item(r).iter().copied()),
        );
        let vias = Connectivity::via_candidates(copper, &near, before);
        self.rescan_zone_vias(board, copper, &vias, untrusted);
        // A via with its unused layers removed is flashed where its own net touches it: an edit nearby
        // can add or take away its pad on a layer, and with it a link to another net.
        let unflashed: HashSet<u32> = vias
            .iter()
            .copied()
            .filter(|&id| {
                copper.get(id).is_some_and(|c| {
                    board
                        .vias
                        .get(c.item.index as usize)
                        .is_some_and(|v| v.remove_unused_layers)
                })
            })
            .collect();
        if !unflashed.is_empty() {
            self.contacts
                .retain(|&(a, b), _| !unflashed.contains(&a) && !unflashed.contains(&b));
            for &id in &unflashed {
                if let Some(cu) = copper.get(id) {
                    self.scan_contacts(board, copper, id, cu);
                }
            }
        }
        for &r in items {
            for &id in copper.of_item(r) {
                if let Some(cu) = copper.get(id)
                    && usable(cu, untrusted)
                {
                    self.scan_contacts(board, copper, id, cu);
                }
            }
        }
        self.repropagate(board, copper, nets, untrusted);
    }

    /// KiCad's net propagation over the recorded links, then the propagated connectivity of every net it
    /// concerns (`touched`: nets whose copper changed).
    fn repropagate(
        &mut self,
        board: &Board,
        copper: &Copper,
        touched: &[NetIdx],
        untrusted: &Untrusted,
    ) {
        let mut keys: Vec<(u32, u32)> = self.contacts.keys().copied().collect();
        keys.sort_unstable();
        let reuse = keys == self.prop_keys && !touched.iter().any(|n| self.prop_nets.contains(n));
        if !reuse {
            let (moved, nets) = propagate(board, copper, &keys);
            self.prop_nets = nets;
            self.cluster_moved = moved;
        }
        self.prop_keys = keys;
        let mut moved = self.cluster_moved.clone();
        for (&id, &m) in &self.zone_vias {
            moved.entry(id).or_insert(m);
        }
        // Nets whose propagated connectivity must be recomputed.
        let touched: HashSet<NetIdx> = touched.iter().copied().collect();
        let mut redo: HashSet<NetIdx> = touched.clone();
        for (id, &(from, to)) in self.moved.iter().chain(moved.iter()) {
            if self.moved.get(id) != moved.get(id) || touched.contains(&from) {
                redo.insert(from);
                redo.insert(to);
            }
        }
        self.moved = moved;
        let mut into: HashMap<NetIdx, Vec<u32>> = HashMap::new();
        let mut concerned: HashSet<NetIdx> = HashSet::new();
        for (&id, &(from, to)) in &self.moved {
            into.entry(to).or_default().push(id);
            concerned.insert(from);
            concerned.insert(to);
        }
        for n in redo {
            if n == 0 {
                continue;
            }
            if !concerned.contains(&n) {
                self.propagated.remove(&n);
                continue;
            }
            let mut ids: Vec<u32> = copper
                .net_ids(n)
                .into_iter()
                .filter(|id| !self.moved.contains_key(id))
                .chain(into.get(&n).into_iter().flatten().copied())
                .filter(|&id| copper.get(id).is_some_and(|c| usable(c, untrusted)))
                .collect();
            ids.sort_unstable();
            ids.dedup();
            self.propagated.insert(n, islands_of(copper, n, ids));
        }
    }

    /// The connectivity of a net, with KiCad's propagated nets.
    pub fn net(&self, n: NetIdx) -> Option<&NetConnectivity> {
        match self.propagated.get(&n) {
            Some(nc) => (!nc.islands.is_empty()).then_some(nc),
            None => self.nets.get(&n),
        }
    }

    /// The connectivity of a net by the nets written in the file (no propagation).
    pub fn file_net(&self, n: NetIdx) -> Option<&NetConnectivity> {
        self.nets.get(&n)
    }

    /// Tracks and vias whose net KiCad's propagation changes, sorted by copper id: (copper id, the net
    /// in the file, KiCad's net). Empty on a consistent board.
    pub fn propagated(&self) -> Vec<(u32, NetIdx, NetIdx)> {
        let mut v: Vec<(u32, NetIdx, NetIdx)> =
            self.moved.iter().map(|(&id, &(a, b))| (id, a, b)).collect();
        v.sort_unstable();
        v
    }

    /// Links between copper of different nets (copper ids, lower first), sorted: shorts, or copper that
    /// KiCad's propagation may give another net.
    pub fn cross_links(&self) -> Vec<(u32, u32)> {
        let mut v: Vec<(u32, u32)> = self.contacts.keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// The net KiCad gives a piece of copper whose file net is `file_net`.
    pub fn net_of(&self, id: u32, file_net: NetIdx) -> NetIdx {
        self.moved.get(&id).map_or(file_net, |&(_, to)| to)
    }

    /// Nets with copper (after propagation), sorted.
    pub fn nets(&self) -> Vec<NetIdx> {
        let mut v: Vec<NetIdx> = self
            .nets
            .keys()
            .chain(self.propagated.keys())
            .copied()
            .filter(|&n| self.net(n).is_some())
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// KiCad's unconnected item count: the ratsnest lines of every net.
    pub fn unconnected(&self) -> usize {
        self.nets()
            .into_iter()
            .filter_map(|n| self.net(n))
            .map(|n| n.edges.len())
            .sum()
    }

    /// Every ratsnest line, by net then in tree order.
    pub fn edges(&self) -> Vec<RatsEdge> {
        let mut out = Vec::new();
        for n in self.nets() {
            if let Some(nc) = self.net(n) {
                out.extend(nc.edges.iter().copied());
            }
        }
        out
    }

    pub fn ratsnest(&self) -> RatsnestLines {
        let mut r = RatsnestLines::default();
        for e in self.edges() {
            r.lines.extend([
                e.from_pos.x as f32,
                e.from_pos.y as f32,
                e.to_pos.x as f32,
                e.to_pos.y as f32,
            ]);
            r.nets.push(e.net);
        }
        r
    }
}

/// A track end that no linked copper (of any net, see `links`) covers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DanglingEnd {
    pub track: ItemRef,
    pub pos: Pt,
}

/// Distance from `p` to a piece of copper (0 inside it).
fn dist_to(cu: &CuItem, p: Pt) -> f64 {
    match &cu.geom {
        CuGeom::Round { pts, r } => {
            let d = if pts.len() == 1 {
                p.dist(pts[0])
            } else {
                pts.windows(2)
                    .map(|w| crate::geom::dist_to_segment(p, w[0], w[1]))
                    .fold(f64::INFINITY, f64::min)
            };
            (d - r).max(0.0)
        }
        CuGeom::Polys { rings, r } => {
            if rings.iter().any(|q| crate::geom::point_in_ring(p, q)) {
                0.0
            } else {
                let d = rings
                    .iter()
                    .map(|q| crate::geom::dist_to_polyline(p, q, true))
                    .fold(f64::INFINITY, f64::min);
                (d - r).max(0.0)
            }
        }
        CuGeom::Fill(f) => {
            if f.contains(p) {
                0.0
            } else {
                f.boundary_dist(p, 1.0)
            }
        }
    }
}

/// KiCad's `getMinDist`: a track's nearer end, otherwise the item's position.
fn anchor_dist(board: &Board, cu: &CuItem, p: Pt) -> f64 {
    let i = cu.item.index as usize;
    match cu.item.kind {
        ItemKind::Track => {
            let t = &board.tracks[i];
            p.dist(t.start).min(p.dist(t.end))
        }
        ItemKind::Via => p.dist(board.vias[i].at),
        ItemKind::Pad => p.dist(board.pads[i].pos),
        _ => f64::INFINITY,
    }
}

/// Tracks of the given nets (all nets when `None`) with an end that nothing connected to the track
/// reaches, following KiCad's `CONNECTIVITY_DATA::TestTrackEndpointDangling` as the DRC calls it (tracks
/// inside pads ignored): every piece of copper linked to the track (any net) counts for the end it reaches
/// within half the track's width; a fill, pad or via reaching both ends makes the track connected; any
/// other piece reaching both counts for the end nearer to its own ends or position (the end on a tie).
pub fn dangling_track_ends(
    board: &Board,
    copper: &Copper,
    untrusted: &Untrusted,
    nets: Option<&[NetIdx]>,
) -> Vec<DanglingEnd> {
    let mut out = Vec::new();
    for (i, t) in board.tracks.iter().enumerate() {
        let r = ItemRef {
            kind: ItemKind::Track,
            index: i as u32,
        };
        if !board.is_live(r) || t.net == 0 || nets.is_some_and(|n| !n.contains(&t.net)) {
            continue;
        }
        let Some(me) = copper.of_item(r).first().and_then(|&id| copper.get(id)) else {
            continue;
        };
        // KiCad compares integer nanometres strictly (closer than half the width).
        let acc = t.width / 2.0 - 5e-7;
        let (mut at_start, mut at_end, mut inside) = (0usize, 0usize, false);
        copper.query(&me.bbox.inflate(TOUCH), me.layers, |_, o| {
            if inside || o.item == r || !usable(o, untrusted) || !links(board, copper, me, o) {
                return;
            }
            let hs = dist_to(o, t.start) < acc;
            let he = dist_to(o, t.end) < acc;
            if hs && he {
                if matches!(o.item.kind, ItemKind::Zone | ItemKind::Pad | ItemKind::Via) {
                    inside = true;
                } else if anchor_dist(board, o, t.start) < anchor_dist(board, o, t.end) {
                    at_start += 1;
                } else {
                    at_end += 1;
                }
            } else if hs {
                at_start += 1;
            } else if he {
                at_end += 1;
            }
        });
        if !inside && (at_start == 0 || at_end == 0) {
            out.push(DanglingEnd {
                track: r,
                pos: if at_start == 0 { t.start } else { t.end },
            });
        }
    }
    out
}

/// Vias of the given nets (all when `None`) linked to other copper (of any net) on fewer than two
/// layers (KiCad: "via is not connected or connected on only one layer").
pub fn dangling_vias(
    board: &Board,
    copper: &Copper,
    untrusted: &Untrusted,
    nets: Option<&[NetIdx]>,
) -> Vec<ItemRef> {
    let mut out = Vec::new();
    for (i, v) in board.vias.iter().enumerate() {
        let r = ItemRef {
            kind: ItemKind::Via,
            index: i as u32,
        };
        if !board.is_live(r) || v.net == 0 || nets.is_some_and(|n| !n.contains(&v.net)) {
            continue;
        }
        let Some(&id) = copper.of_item(r).first() else {
            continue;
        };
        let Some(me) = copper.get(id) else { continue };
        let mut layers = LayerSet::EMPTY;
        copper.query(&me.bbox.inflate(TOUCH), me.layers, |_, o| {
            if o.item != r && usable(o, untrusted) && links(board, copper, me, o) {
                layers = layers.union(LayerSet(o.layers.0 & me.layers.0));
            }
        });
        if layers.len() < 2 {
            out.push(r);
        }
    }
    out
}
