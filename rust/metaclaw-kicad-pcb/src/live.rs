//! The board being edited: the model, the pick index, the render geometry, the copper and its
//! connectivity, all kept up to date from the document's change journal after every session step
//! (`BoardEditor::refresh`), item by item (see the `metaclaw-kicad` README, "Keeping derived data
//! consistent").
//!
//! Item slots are stable while editing: an item changed in place keeps its index, a new item is appended,
//! a removed item leaves a dead slot (`Board::is_live`). A top-level item whose children change in number
//! (a footprint that lost a pad) is removed and appended again.
//!
//! Zone fills: a fill is the one KiCad computed. After an edit that can change it, its zone "needs a
//! refill" (`stale_zones`) until the zone is back to the state it was trusted in (undo) or the caller
//! calls `trust_fills` (after a refill by KiCad). Staleness is a state of its own: under the default
//! `FillPolicy::AsFile` every stored fill, stale or not, stays in connectivity, the ratsnest, the
//! unconnected count and the dangling tests, exactly as pcbnew and `kicad-cli pcb drc` (without
//! `--refill-zones`) count them; clearance checks and the routing verdict still leave a stale fill out.
//! `FillPolicy::LeaveOutStale` (the earlier rule) leaves stale fills out of connectivity as well.
//! A zone needs a refill when, compared with the trusted state, (a) the zone itself (or the footprint it
//! belongs to) differs, or (b) any differing item has copper of another net, or is a zone or keep-out,
//! whose box meets the box of the zone's fill on a layer of the fill (the item's old and new places both
//! count). Copper of the zone's own net does not make it stale.

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use metaclaw_kicad::{Document, NetChanges, NodeId};

use crate::connect::{Connectivity, Untrusted};
use crate::copper::Copper;
use crate::geom::BBox;
use crate::layers::LayerSet;
use crate::liverender::LiveRender;
use crate::model::*;
use crate::pick::PickIndex;
use crate::read::BoardError;
use crate::rules::ProjectRules;

/// Which stored zone fills connectivity, the ratsnest, the unconnected count and the dangling tests use.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FillPolicy {
    /// KiCad's rule: every fill as stored in the file, also the fills of zones that need a refill (pcbnew
    /// and `kicad-cli pcb drc` without `--refill-zones` count connections through the stored fills until
    /// the next refill). Staleness is still reported (`stale_zones`) and clearance checks still leave a
    /// stale fill out.
    #[default]
    AsFile,
    /// Fills of zones that need a refill are left out (no connection is claimed that the next refill may
    /// cut): the stricter rule this crate used before 2026-11-15.
    LeaveOutStale,
}

/// The model items one top-level node produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Top {
    Footprint(u32),
    Track(u32),
    Via(u32),
    Zone(u32),
    Graphic(u32),
    Text(u32),
    Dimension(u32),
    Group(u32),
    /// Anything else (setup, layers, nets, title block ...): a change rebuilds everything.
    Other,
}

/// A piece of an item for deciding which zones need a refill.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Piece {
    bbox: BBox,
    layers: LayerSet,
    net: NetIdx,
    /// A zone or keep-out: changes any fill it overlaps, whatever its net.
    zone: bool,
}

/// What one `refresh` did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Refresh {
    /// Items whose geometry changed, that were added or removed (removed ones are dead slots).
    pub items: Vec<ItemRef>,
    /// Nets whose connectivity was recomputed.
    pub nets: Vec<NetIdx>,
    /// Zones whose need for a refill changed.
    pub zones: Vec<u32>,
    /// Everything was rebuilt from the tree (the journal was trimmed, or a board-wide part changed).
    pub rebuilt: bool,
    /// Milliseconds spent: model, pick index, render pieces, copper, connectivity.
    pub ms: [f64; 5],
}

pub struct BoardEditor {
    key: String,
    board: Board,
    rules: ProjectRules,
    pos: u64,
    top: HashMap<NodeId, Top>,
    pick: PickIndex,
    render: LiveRender,
    copper: Copper,
    conn: Connectivity,
    /// The trusted text of each top-level node: a range of the source, or text set by `trust_fills`
    /// (`None`: the node was not there).
    base_spans: HashMap<NodeId, Range<usize>>,
    base_text: HashMap<NodeId, Option<String>>,
    /// Nodes that differ from the trusted state, with their pieces in that state.
    delta: HashMap<NodeId, Vec<Piece>>,
    stale: Untrusted,
    policy: FillPolicy,
    /// Always empty: the fills left out under `FillPolicy::AsFile`.
    none: Untrusted,
}

fn now() -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64() * 1e3)
            .unwrap_or(0.0)
    }
    #[cfg(target_arch = "wasm32")]
    {
        0.0
    }
}

impl BoardEditor {
    /// Build everything from the document `key` (`rules` from the `.kicad_pro`, KiCad's defaults when
    /// `None`). The current fills are trusted; connectivity follows `FillPolicy::AsFile`.
    pub fn open(
        key: impl Into<String>,
        doc: &Document,
        rules: Option<ProjectRules>,
    ) -> Result<BoardEditor, BoardError> {
        BoardEditor::open_with_policy(key, doc, rules, FillPolicy::default())
    }

    /// `open` with the given fill policy.
    pub fn open_with_policy(
        key: impl Into<String>,
        doc: &Document,
        rules: Option<ProjectRules>,
        policy: FillPolicy,
    ) -> Result<BoardEditor, BoardError> {
        let rules = rules.unwrap_or_else(ProjectRules::kicad_defaults);
        let mut board = Board::build(doc)?;
        board.apply_rules(&rules);
        let mut base_spans = HashMap::new();
        for c in doc.child_lists(doc.root()) {
            if let Some(r) = doc.source_range(c) {
                base_spans.insert(c, r);
            }
        }
        let mut e = BoardEditor {
            key: key.into(),
            board,
            rules,
            pos: doc.journal_end(),
            top: HashMap::new(),
            pick: PickIndex::default(),
            render: LiveRender::default(),
            copper: Copper::default(),
            conn: Connectivity::default(),
            base_spans,
            base_text: HashMap::new(),
            delta: HashMap::new(),
            stale: Untrusted::new(),
            policy,
            none: Untrusted::new(),
        };
        e.derive(doc);
        Ok(e)
    }

    /// Every derived structure from the model.
    fn derive(&mut self, doc: &Document) {
        self.top = top_map(&self.board, doc);
        self.pick = PickIndex::build(&self.board);
        self.render = LiveRender::build(&self.board, doc, true);
        self.copper = Copper::build(&self.board, doc);
        self.stale = self.compute_stale(doc);
        self.conn = Connectivity::build(&self.board, &self.copper, self.left_out_fills());
    }

    /// The fill policy in force.
    pub fn fill_policy(&self) -> FillPolicy {
        self.policy
    }

    /// Change the fill policy; the connectivity of the nets of zones that need a refill is recomputed
    /// (returned, sorted). Staleness itself does not change.
    pub fn set_fill_policy(&mut self, policy: FillPolicy) -> Vec<NetIdx> {
        if policy == self.policy {
            return Vec::new();
        }
        self.policy = policy;
        let mut nets = self.stale_nets(&self.stale);
        nets.sort_unstable();
        nets.dedup();
        self.update_conn(&nets);
        nets
    }

    /// The zone fills (by zone index) that connectivity, the ratsnest and the dangling tests leave out:
    /// empty under `FillPolicy::AsFile`, the zones that need a refill under `FillPolicy::LeaveOutStale`.
    pub fn left_out_fills(&self) -> &Untrusted {
        match self.policy {
            FillPolicy::AsFile => &self.none,
            FillPolicy::LeaveOutStale => &self.stale,
        }
    }

    fn stale_nets(&self, zones: &Untrusted) -> Vec<NetIdx> {
        zones
            .iter()
            .map(|&z| self.board.zones[z as usize].net)
            .collect()
    }

    fn update_conn(&mut self, nets: &[NetIdx]) {
        let left_out = match self.policy {
            FillPolicy::AsFile => &self.none,
            FillPolicy::LeaveOutStale => &self.stale,
        };
        self.conn.update(&self.board, &self.copper, nets, left_out);
    }

    pub fn key(&self) -> &str {
        &self.key
    }
    pub fn board(&self) -> &Board {
        &self.board
    }
    pub fn rules(&self) -> &ProjectRules {
        &self.rules
    }
    pub fn pick(&self) -> &PickIndex {
        &self.pick
    }
    pub fn copper(&self) -> &Copper {
        &self.copper
    }
    pub fn connectivity(&self) -> &Connectivity {
        &self.conn
    }
    /// The render buffers (layers whose items changed are re-assembled here).
    pub fn render(&mut self) -> &crate::render::RenderGeometry {
        self.render.geometry(&self.board)
    }
    pub fn live_render(&mut self) -> &mut LiveRender {
        &mut self.render
    }
    /// The model items of a top-level node.
    pub fn top_of(&self, node: NodeId) -> Option<Top> {
        self.top.get(&node).copied()
    }

    /// Zones (by index) that need a refill (see the module documentation). Whether connectivity uses
    /// their fills is the fill policy's business (`left_out_fills`).
    pub fn stale_zones(&self) -> &Untrusted {
        &self.stale
    }

    /// Keys of the zones that need a refill, sorted.
    pub fn stale_zone_keys(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .stale
            .iter()
            .map(|&z| self.board.zones[z as usize].key.to_string())
            .collect();
        v.sort();
        v
    }

    /// Use the given untrusted zones (by key) instead of computing them: for comparing a board rebuilt
    /// from printed text with an edited one.
    pub fn set_stale_zones(&mut self, keys: &[String]) {
        let mut s = Untrusted::new();
        for k in keys {
            if let Some(r) = self.board.find_key(k)
                && r.kind == ItemKind::Zone
            {
                s.insert(r.index);
            }
        }
        let changed: Untrusted = s.symmetric_difference(&self.stale).copied().collect();
        self.stale = s;
        if self.policy == FillPolicy::LeaveOutStale {
            let nets = self.stale_nets(&changed);
            self.update_conn(&nets);
        }
    }

    /// Accept the current fills (after the caller refilled the zones with KiCad and replaced their
    /// filled polygons): the present state becomes the trusted one.
    pub fn trust_fills(&mut self, doc: &Document) {
        for &node in self.delta.keys() {
            let text = (doc.parent(node) == Some(doc.root())).then(|| doc.print_bare(node));
            self.base_text.insert(node, text);
        }
        self.delta.clear();
        let nets = self.stale_nets(&self.stale);
        self.stale.clear();
        if self.policy == FillPolicy::LeaveOutStale {
            self.update_conn(&nets);
        }
    }

    /// The trusted text of a top-level node (`None`: not in the trusted state).
    fn base_of<'d>(&'d self, doc: &'d Document, node: NodeId) -> Option<&'d str> {
        if let Some(t) = self.base_text.get(&node) {
            return t.as_deref();
        }
        self.base_spans.get(&node).map(|r| &doc.source()[r.clone()])
    }

    fn pieces(&self, top: Top) -> Vec<Piece> {
        let b = &self.board;
        let mut out = Vec::new();
        let pad = |p: &Pad| Piece {
            bbox: BBox::around(p.pos, p.size.0.max(p.size.1)),
            layers: LayerSet(p.layers.0 & b.layers.copper_set().0),
            net: p.net,
            zone: false,
        };
        let zone = |z: &Zone| Piece {
            bbox: z.bbox,
            layers: z.layers,
            net: z.net,
            zone: true,
        };
        match top {
            Top::Footprint(fi) => {
                let f = &b.footprints[fi as usize];
                for p in &b.pads[f.pads.start as usize..f.pads.end as usize] {
                    out.push(pad(p));
                }
                for &z in &f.zones {
                    out.push(zone(&b.zones[z as usize]));
                }
            }
            Top::Track(i) => {
                let t = &b.tracks[i as usize];
                let mut bb = BBox::of_points(&[t.start, t.end]);
                if let Some(m) = t.mid {
                    bb.add(m);
                }
                out.push(Piece {
                    bbox: bb.inflate(t.width),
                    layers: LayerSet::single(t.layer),
                    net: t.net,
                    zone: false,
                });
            }
            Top::Via(i) => {
                let v = &b.vias[i as usize];
                out.push(Piece {
                    bbox: BBox::around(v.at, v.size),
                    layers: v.span,
                    net: v.net,
                    zone: false,
                });
            }
            Top::Zone(i) => out.push(zone(&b.zones[i as usize])),
            _ => {}
        }
        out
    }

    fn compute_stale(&self, _doc: &Document) -> Untrusted {
        let mut out = Untrusted::new();
        if self.delta.is_empty() {
            return out;
        }
        // Pieces of every differing node, old and new.
        let mut pieces: Vec<(NodeId, Piece)> = Vec::new();
        for (&node, base) in &self.delta {
            pieces.extend(base.iter().map(|&p| (node, p)));
            if let Some(&t) = self.top.get(&node) {
                pieces.extend(self.pieces(t).into_iter().map(|p| (node, p)));
            }
        }
        let b = &self.board;
        for (zi, z) in b.zones.iter().enumerate() {
            let r = ItemRef {
                kind: ItemKind::Zone,
                index: zi as u32,
            };
            if !b.is_live(r) || z.fills.is_empty() || z.keepout.is_some() {
                continue;
            }
            let own = if z.owner.is_some() {
                b.footprints[z.owner.unwrap_or(0) as usize].node
            } else {
                z.node
            };
            if self.delta.contains_key(&own) {
                out.insert(zi as u32);
                continue;
            }
            let fills: Vec<(BBox, LayerSet)> = self
                .copper
                .of_item(r)
                .iter()
                .filter_map(|&id| self.copper.get(id))
                .map(|c| (c.bbox, c.layers))
                .collect();
            let hit = pieces.iter().any(|(node, p)| {
                *node != own
                    && (p.zone || p.net != z.net)
                    && fills
                        .iter()
                        .any(|(bb, l)| l.intersects(p.layers) && bb.intersects(&p.bbox))
            });
            if hit {
                out.insert(zi as u32);
            }
        }
        out
    }

    fn register(&mut self, key: ItemKey, r: ItemRef) -> ItemKey {
        let taken = |b: &Board, k: &ItemKey| b.keys.get(k).is_some_and(|&o| o != r && b.is_live(o));
        if !taken(&self.board, &key) {
            self.board.keys.insert(key.clone(), r);
            return key;
        }
        let text = key.to_string();
        let mut n = 2;
        loop {
            let alt = ItemKey::Derived(format!("{text}~{n}"));
            if !taken(&self.board, &alt) {
                self.board.keys.insert(alt.clone(), r);
                return alt;
            }
            n += 1;
        }
    }

    fn unregister(&mut self, r: ItemRef) {
        let k = self.board.key_of(r).clone();
        if self.board.keys.get(&k) == Some(&r) {
            self.board.keys.remove(&k);
        }
    }

    /// Every item ref a top-level node owns.
    fn refs_of(&self, top: Top) -> Vec<ItemRef> {
        let r = |kind, index| ItemRef { kind, index };
        match top {
            Top::Footprint(fi) => {
                let f = &self.board.footprints[fi as usize];
                let mut v = vec![r(ItemKind::Footprint, fi)];
                v.extend(f.pads.clone().map(|i| r(ItemKind::Pad, i)));
                v.extend(f.graphics.clone().map(|i| r(ItemKind::Graphic, i)));
                v.extend(f.texts.clone().map(|i| r(ItemKind::Text, i)));
                v.extend(f.zones.iter().map(|&i| r(ItemKind::Zone, i)));
                v.extend(f.dimensions.iter().map(|&i| r(ItemKind::Dimension, i)));
                v
            }
            Top::Track(i) => vec![r(ItemKind::Track, i)],
            Top::Via(i) => vec![r(ItemKind::Via, i)],
            Top::Zone(i) => vec![r(ItemKind::Zone, i)],
            Top::Graphic(i) => vec![r(ItemKind::Graphic, i)],
            Top::Text(i) => vec![r(ItemKind::Text, i)],
            Top::Dimension(i) => vec![r(ItemKind::Dimension, i)],
            Top::Group(i) => vec![r(ItemKind::Group, i)],
            Top::Other => Vec::new(),
        }
    }

    fn kill(&mut self, top: Top, touched: &mut Vec<ItemRef>) {
        for r in self.refs_of(top) {
            self.unregister(r);
            self.board.dead.insert(r);
            touched.push(r);
        }
    }

    /// Append the items of a fragment (one top-level item read on its own).
    fn append(&mut self, mut f: Board, touched: &mut Vec<ItemRef>) -> Top {
        let b = &mut self.board;
        let r = |kind, index| ItemRef { kind, index };
        if let Some(mut fp) = f.footprints.pop() {
            let fi = b.footprints.len() as u32;
            let (p0, g0, t0, z0, d0) = (
                b.pads.len() as u32,
                b.graphics.len() as u32,
                b.texts.len() as u32,
                b.zones.len() as u32,
                b.dimensions.len() as u32,
            );
            fp.pads = p0 + fp.pads.start..p0 + fp.pads.end;
            fp.graphics = g0 + fp.graphics.start..g0 + fp.graphics.end;
            fp.texts = t0 + fp.texts.start..t0 + fp.texts.end;
            fp.zones = fp.zones.iter().map(|z| z + z0).collect();
            fp.dimensions = fp.dimensions.iter().map(|d| d + d0).collect();
            for p in fp.properties.iter_mut() {
                p.text = p.text.map(|t| t + t0);
            }
            let mut keyed: Vec<(ItemKey, ItemRef)> = Vec::new();
            for mut p in f.pads {
                p.footprint = fi;
                keyed.push((p.key.clone(), r(ItemKind::Pad, b.pads.len() as u32)));
                b.pads.push(p);
            }
            for mut g in f.graphics {
                g.owner = Some(fi);
                keyed.push((g.key.clone(), r(ItemKind::Graphic, b.graphics.len() as u32)));
                b.graphics.push(g);
            }
            for mut t in f.texts {
                t.owner = Some(fi);
                keyed.push((t.key.clone(), r(ItemKind::Text, b.texts.len() as u32)));
                b.texts.push(t);
            }
            for mut z in f.zones {
                z.owner = Some(fi);
                keyed.push((z.key.clone(), r(ItemKind::Zone, b.zones.len() as u32)));
                b.zones.push(z);
            }
            for mut d in f.dimensions {
                d.owner = Some(fi);
                keyed.push((
                    d.key.clone(),
                    r(ItemKind::Dimension, b.dimensions.len() as u32),
                ));
                b.dimensions.push(d);
            }
            keyed.push((fp.key.clone(), r(ItemKind::Footprint, fi)));
            b.footprints.push(fp);
            for (k, rr) in keyed {
                let k2 = self.register(k.clone(), rr);
                if k2 != k {
                    self.set_key(rr, k2);
                }
                touched.push(rr);
            }
            return Top::Footprint(fi);
        }
        macro_rules! single {
            ($list:ident, $kind:expr, $top:ident) => {
                if let Some(item) = f.$list.pop() {
                    let i = b.$list.len() as u32;
                    let k = item.key.clone();
                    b.$list.push(item);
                    let rr = r($kind, i);
                    let k2 = self.register(k.clone(), rr);
                    if k2 != k {
                        self.set_key(rr, k2);
                    }
                    touched.push(rr);
                    return Top::$top(i);
                }
            };
        }
        single!(tracks, ItemKind::Track, Track);
        single!(vias, ItemKind::Via, Via);
        single!(zones, ItemKind::Zone, Zone);
        single!(graphics, ItemKind::Graphic, Graphic);
        single!(texts, ItemKind::Text, Text);
        single!(dimensions, ItemKind::Dimension, Dimension);
        single!(groups, ItemKind::Group, Group);
        Top::Other
    }

    fn set_key(&mut self, r: ItemRef, k: ItemKey) {
        let b = &mut self.board;
        let i = r.index as usize;
        match r.kind {
            ItemKind::Footprint => b.footprints[i].key = k,
            ItemKind::Pad => b.pads[i].key = k,
            ItemKind::Track => b.tracks[i].key = k,
            ItemKind::Via => b.vias[i].key = k,
            ItemKind::Zone => b.zones[i].key = k,
            ItemKind::Graphic => b.graphics[i].key = k,
            ItemKind::Text => b.texts[i].key = k,
            ItemKind::Dimension => b.dimensions[i].key = k,
            ItemKind::Group => b.groups[i].key = k,
        }
    }

    /// Put a fragment over the slots of `old` when it has the same shape; otherwise remove the old
    /// items and append. Returns the node's new `Top`.
    fn merge(&mut self, old: Top, mut f: Board, touched: &mut Vec<ItemRef>) -> Top {
        let same = match old {
            Top::Footprint(fi) => {
                f.footprints.len() == 1 && {
                    let o = &self.board.footprints[fi as usize];
                    let n = &f.footprints[0];
                    o.pads.len() == n.pads.len()
                        && o.graphics.len() == n.graphics.len()
                        && o.texts.len() == n.texts.len()
                        && o.zones.len() == n.zones.len()
                        && o.dimensions.len() == n.dimensions.len()
                }
            }
            Top::Track(_) => f.tracks.len() == 1,
            Top::Via(_) => f.vias.len() == 1,
            Top::Zone(_) => f.zones.len() == 1,
            Top::Graphic(_) => f.graphics.len() == 1,
            Top::Text(_) => f.texts.len() == 1,
            Top::Dimension(_) => f.dimensions.len() == 1,
            Top::Group(_) => f.groups.len() == 1,
            Top::Other => false,
        };
        if !same {
            self.kill(old, touched);
            return self.append(f, touched);
        }
        let refs = self.refs_of(old);
        for &r in &refs {
            self.unregister(r);
        }
        let b = &mut self.board;
        match old {
            Top::Footprint(fi) => {
                let o = b.footprints[fi as usize].clone();
                let mut n = f.footprints.pop().unwrap_or_else(|| o.clone());
                let (p0, g0, t0) = (o.pads.start, o.graphics.start, o.texts.start);
                for (k, mut p) in f.pads.into_iter().enumerate() {
                    p.footprint = fi;
                    b.pads[p0 as usize + k] = p;
                }
                for (k, mut g) in f.graphics.into_iter().enumerate() {
                    g.owner = Some(fi);
                    b.graphics[g0 as usize + k] = g;
                }
                for (k, mut t) in f.texts.into_iter().enumerate() {
                    t.owner = Some(fi);
                    b.texts[t0 as usize + k] = t;
                }
                for (k, mut z) in f.zones.into_iter().enumerate() {
                    z.owner = Some(fi);
                    b.zones[o.zones[k] as usize] = z;
                }
                for (k, mut d) in f.dimensions.into_iter().enumerate() {
                    d.owner = Some(fi);
                    b.dimensions[o.dimensions[k] as usize] = d;
                }
                n.pads = o.pads.clone();
                n.graphics = o.graphics.clone();
                n.texts = o.texts.clone();
                n.zones = o.zones.clone();
                n.dimensions = o.dimensions.clone();
                for p in n.properties.iter_mut() {
                    p.text = p.text.map(|t| t + t0);
                }
                b.footprints[fi as usize] = n;
            }
            Top::Track(i) => b.tracks[i as usize] = f.tracks.remove(0),
            Top::Via(i) => b.vias[i as usize] = f.vias.remove(0),
            Top::Zone(i) => b.zones[i as usize] = f.zones.remove(0),
            Top::Graphic(i) => b.graphics[i as usize] = f.graphics.remove(0),
            Top::Text(i) => b.texts[i as usize] = f.texts.remove(0),
            Top::Dimension(i) => b.dimensions[i as usize] = f.dimensions.remove(0),
            Top::Group(i) => b.groups[i as usize] = f.groups.remove(0),
            Top::Other => {}
        }
        for &r in &refs {
            let k = self.board.key_of(r).clone();
            let k2 = self.register(k.clone(), r);
            if k2 != k {
                self.set_key(r, k2);
            }
            touched.push(r);
        }
        old
    }

    /// Nets that reading a changed item appended (`n0` and later) where the item had another net in the
    /// same place (the same pad, or the item's own net): a rename, so the new net keeps the old net's
    /// place in KiCad's order (`Board::net_rank`).
    fn keep_net_ranks(&mut self, old: Top, new: &Board, n0: NetIdx) {
        let old_nets: Vec<NetIdx> = match old {
            Top::Footprint(fi) => self.board.footprints[fi as usize]
                .pads
                .clone()
                .map(|p| self.board.pads[p as usize].net)
                .collect(),
            Top::Track(i) => vec![self.board.tracks[i as usize].net],
            Top::Via(i) => vec![self.board.vias[i as usize].net],
            Top::Zone(i) => vec![self.board.zones[i as usize].net],
            _ => return,
        };
        let new_nets: Vec<NetIdx> = match old {
            Top::Footprint(_) => new.pads.iter().map(|p| p.net).collect(),
            Top::Track(_) => new.tracks.iter().map(|t| t.net).collect(),
            Top::Via(_) => new.vias.iter().map(|v| v.net).collect(),
            Top::Zone(_) => new.zones.iter().take(1).map(|z| z.net).collect(),
            _ => Vec::new(),
        };
        if old_nets.len() != new_nets.len() {
            return;
        }
        for (&o, &n) in old_nets.iter().zip(&new_nets) {
            if n >= n0 && o != 0 && o != n {
                let rank = self.board.net_rank(o).0;
                let e = self.board.net_ranks.entry(n).or_insert(rank);
                *e = (*e).min(rank);
            }
        }
    }

    fn read(
        &mut self,
        doc: &Document,
        node: NodeId,
        key: Option<ItemKey>,
    ) -> Result<Board, BoardError> {
        let n0 = self.board.nets.len();
        let f = self.board.read_item(doc, node, key)?;
        for i in n0..self.board.nets.len() {
            let name = self.board.nets[i].name.clone();
            self.board.nets[i].class = Some(self.rules.effective(&name));
        }
        Ok(f)
    }

    /// Rebuild everything from the tree (after a board-wide change or a trimmed journal).
    pub fn rebuild(&mut self, doc: &Document) -> Result<Refresh, BoardError> {
        let mut board = Board::build(doc)?;
        board.apply_rules(&self.rules);
        self.board = board;
        self.delta.clear();
        for c in doc.child_lists(doc.root()) {
            if self.base_of(doc, c).is_none_or(|t| t != doc.print_bare(c)) {
                self.delta.insert(c, Vec::new());
            }
        }
        self.derive(doc);
        self.pos = doc.journal_end();
        Ok(Refresh {
            rebuilt: true,
            ..Refresh::default()
        })
    }

    /// Bring everything up to date with the document after a session step (execute, undo, redo, a
    /// closed or cancelled group). Only the top-level items the journal names are read again.
    pub fn refresh(&mut self, doc: &Document) -> Result<Refresh, BoardError> {
        let entries = match doc.journal_since(self.pos) {
            Ok(e) => e.to_vec(),
            Err(_) => return self.rebuild(doc),
        };
        if entries.is_empty() {
            return Ok(Refresh::default());
        }
        let nc = NetChanges::of(&entries);
        if nc.root {
            return self.rebuild(doc);
        }
        let t0 = now();
        let mut touched: Vec<ItemRef> = Vec::new();
        let mut nodes: Vec<NodeId> = Vec::new();
        for &node in nc.removed.iter().chain(nc.changed.iter()) {
            if matches!(self.top.get(&node), Some(Top::Other)) {
                return self.rebuild(doc);
            }
        }
        for &node in nc.inserted.iter().chain(nc.changed.iter()) {
            if !is_item_head(doc.head(node).unwrap_or("")) {
                return self.rebuild(doc);
            }
        }
        // Read every changed and inserted node before anything is changed, so that a node the model
        // cannot read leaves the editor as it was (the caller then rolls the step back).
        let mut read_changed: Vec<Board> = Vec::with_capacity(nc.changed.len());
        for &node in &nc.changed {
            let old = self.top.get(&node).copied();
            let key = match old {
                Some(Top::Footprint(fi)) => Some(self.board.footprints[fi as usize].key.clone()),
                Some(t) => self
                    .refs_of(t)
                    .last()
                    .map(|&r| self.board.key_of(r).clone()),
                None => None,
            };
            let n0 = self.board.nets.len() as NetIdx;
            let f = self.read(doc, node, key)?;
            if let Some(o) = old {
                self.keep_net_ranks(o, &f, n0);
            }
            read_changed.push(f);
        }
        let mut read_inserted: Vec<Board> = Vec::with_capacity(nc.inserted.len());
        for &node in &nc.inserted {
            read_inserted.push(self.read(
                doc,
                node,
                Some(ItemKey::Derived(format!("new#{}", node.as_u32()))),
            )?);
        }
        // Pieces in the trusted state, recorded when a node first leaves it.
        for &node in nc.removed.iter().chain(nc.changed.iter()) {
            if !self.delta.contains_key(&node) {
                let p = self
                    .top
                    .get(&node)
                    .map(|&t| self.pieces(t))
                    .unwrap_or_default();
                self.delta.insert(node, p);
            }
            nodes.push(node);
        }
        for &node in &nc.removed {
            if let Some(t) = self.top.remove(&node) {
                self.kill(t, &mut touched);
            }
        }
        let mut outline = false;
        for (&node, f) in nc.changed.iter().zip(read_changed) {
            let old = self.top.get(&node).copied();
            if let Some(Top::Graphic(i)) = old {
                outline |= self.is_edge(i);
            }
            let t = match old {
                Some(o) => self.merge(o, f, &mut touched),
                None => self.append(f, &mut touched),
            };
            if let Top::Graphic(i) = t {
                outline |= self.is_edge(i);
            }
            self.top.insert(node, t);
        }
        for (&node, f) in nc.inserted.iter().zip(read_inserted) {
            let t = self.append(f, &mut touched);
            if let Top::Graphic(i) = t {
                outline |= self.is_edge(i);
            }
            self.top.insert(node, t);
            self.delta.entry(node).or_default();
            nodes.push(node);
        }
        for &r in &touched {
            if r.kind == ItemKind::Graphic {
                outline |= self.is_edge(r.index);
            }
        }
        // Nodes back in their trusted state leave the delta.
        for node in nodes {
            let attached = doc.parent(node) == Some(doc.root());
            let back = match self.base_of(doc, node) {
                Some(t) => attached && t == doc.print_bare(node),
                None => !attached,
            };
            if back {
                self.delta.remove(&node);
            }
        }
        // Groups and the outline.
        for gi in 0..self.board.groups.len() {
            let items: Vec<ItemRef> = self.board.groups[gi]
                .members
                .iter()
                .filter_map(|k| self.board.keys.get(k).copied())
                .filter(|&r| self.board.is_live(r))
                .collect();
            self.board.groups[gi].items = items;
        }
        if outline {
            self.board.rebuild_outline();
            self.render.outline_changed();
        }
        touched.sort();
        touched.dedup();
        let t1 = now();
        self.pick.update(&self.board, &touched);
        let t2 = now();
        self.render.update(&self.board, doc, &touched);
        let t3 = now();
        let before: Vec<(BBox, LayerSet)> = touched
            .iter()
            .flat_map(|&r| self.copper.of_item(r).iter().copied())
            .filter_map(|id| self.copper.get(id))
            .filter(|c| !c.is_fill())
            .map(|c| (c.bbox, c.layers))
            .collect();
        let mut nets = self.copper.update(&self.board, doc, &touched);
        let t4 = now();
        let stale = self.compute_stale(doc);
        let zones: Vec<u32> = stale.symmetric_difference(&self.stale).copied().collect();
        self.stale = stale;
        if self.policy == FillPolicy::LeaveOutStale {
            nets.extend(zones.iter().map(|&z| self.board.zones[z as usize].net));
        }
        nets.sort_unstable();
        nets.dedup();
        if self.policy == FillPolicy::LeaveOutStale && !zones.is_empty() {
            // Fills now left out or taken in again: look for links of those nets everywhere.
            self.update_conn(&nets);
        } else {
            let left_out = match self.policy {
                FillPolicy::AsFile => &self.none,
                FillPolicy::LeaveOutStale => &self.stale,
            };
            self.conn.update_items(
                &self.board,
                &self.copper,
                &nets,
                &touched,
                &before,
                left_out,
            );
        }
        let t5 = now();
        self.pos = doc.journal_end();
        Ok(Refresh {
            items: touched,
            nets,
            zones,
            rebuilt: false,
            ms: [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4],
        })
    }

    /// A graphic on Edge.Cuts, the board's own or a footprint's (both make the outline, as in KiCad; a
    /// footprint with an edge cut-out changes the outline when it moves, turns, flips or goes).
    fn is_edge(&self, gi: u32) -> bool {
        let g = &self.board.graphics[gi as usize];
        self.board.layers.name(g.layer) == "Edge.Cuts"
    }

    /// Nets with copper whose islands are recorded.
    pub fn nets_with_copper(&self) -> BTreeSet<NetIdx> {
        self.conn.nets().into_iter().collect()
    }
}

fn is_item_head(h: &str) -> bool {
    matches!(
        h,
        "footprint"
            | "module"
            | "segment"
            | "arc"
            | "via"
            | "zone"
            | "gr_line"
            | "gr_arc"
            | "gr_circle"
            | "gr_rect"
            | "gr_poly"
            | "gr_curve"
            | "gr_bezier"
            | "gr_text"
            | "gr_text_box"
            | "dimension"
            | "group"
    )
}

/// The model items of every top-level node of a freshly built board.
fn top_map(b: &Board, doc: &Document) -> HashMap<NodeId, Top> {
    let mut m: HashMap<NodeId, Top> = HashMap::new();
    for c in doc.child_lists(doc.root()) {
        m.insert(c, Top::Other);
    }
    let live = |k, i: usize| {
        b.is_live(ItemRef {
            kind: k,
            index: i as u32,
        })
    };
    for (i, f) in b.footprints.iter().enumerate() {
        if live(ItemKind::Footprint, i) {
            m.insert(f.node, Top::Footprint(i as u32));
        }
    }
    for (i, t) in b.tracks.iter().enumerate() {
        if live(ItemKind::Track, i) {
            m.insert(t.node, Top::Track(i as u32));
        }
    }
    for (i, v) in b.vias.iter().enumerate() {
        if live(ItemKind::Via, i) {
            m.insert(v.node, Top::Via(i as u32));
        }
    }
    for (i, z) in b.zones.iter().enumerate() {
        if z.owner.is_none() && live(ItemKind::Zone, i) {
            m.insert(z.node, Top::Zone(i as u32));
        }
    }
    for (i, g) in b.graphics.iter().enumerate() {
        if g.owner.is_none() && live(ItemKind::Graphic, i) {
            m.insert(g.node, Top::Graphic(i as u32));
        }
    }
    for (i, t) in b.texts.iter().enumerate() {
        if t.owner.is_none() && live(ItemKind::Text, i) {
            m.insert(t.node, Top::Text(i as u32));
        }
    }
    for (i, d) in b.dimensions.iter().enumerate() {
        if d.owner.is_none() && live(ItemKind::Dimension, i) {
            m.insert(d.node, Top::Dimension(i as u32));
        }
    }
    for (i, g) in b.groups.iter().enumerate() {
        if live(ItemKind::Group, i) {
            m.insert(g.node, Top::Group(i as u32));
        }
    }
    // Item heads the model skips (a graphic without layer) are items with nothing to show, not
    // board-wide parts.
    for c in doc.child_lists(doc.root()) {
        if m.get(&c) == Some(&Top::Other) && is_item_head(doc.head(c).unwrap_or("")) {
            m.remove(&c);
        }
    }
    m
}
