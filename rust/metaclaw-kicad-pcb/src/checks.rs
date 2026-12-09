//! Local design checks with markers: copper clearance between nets (net class and project rules), track
//! width and via sizes against the project minimums, copper outside the outline or too near its edge,
//! unconnected items, dangling track ends and vias, courtyard overlap, and zones that need a refill.
//! KiCad's DRC remains the referee for release (the runtime's board service runs it); this is the fast
//! check a view runs after an edit.

use serde::Serialize;

use crate::connect::{dangling_track_ends, dangling_vias};
use crate::copper::{CuGeom, CuItem, TOUCH, gap, seg_seg};
use crate::geom::{BBox, Pt, point_in_ring};
use crate::layers::LayerSet;
use crate::live::BoardEditor;
use crate::model::*;
use crate::outline::Outline;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Rule {
    Clearance,
    TrackWidth,
    ViaDiameter,
    ViaDrill,
    ViaAnnularRing,
    CopperEdgeClearance,
    CopperOutsideOutline,
    Unconnected,
    TrackDangling,
    ViaDangling,
    CourtyardOverlap,
    ZoneNeedsRefill,
}

/// One finding: where, which items, the rule, the measured value and the limit (mm).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Marker {
    pub rule: Rule,
    pub pos: [f64; 2],
    /// Layer name, when the finding is on one layer.
    pub layer: Option<String>,
    /// Item keys.
    pub items: Vec<String>,
    pub measured: Option<f64>,
    pub limit: Option<f64>,
    pub message: String,
}

/// Which checks to run (all by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckOptions {
    pub clearance: bool,
    pub sizes: bool,
    pub edge: bool,
    pub connections: bool,
    pub courtyards: bool,
}

impl Default for CheckOptions {
    fn default() -> Self {
        CheckOptions {
            clearance: true,
            sizes: true,
            edge: true,
            connections: true,
            courtyards: true,
        }
    }
}

/// Sizes smaller than the limit by less than this (mm) pass: KiCad compares integer nanometres.
const SLACK: f64 = 5e-7;

/// Clearances shorter than the limit by less than this (mm) pass: KiCad's DRC epsilon (advanced setting
/// `DRCEpsilon`, 0.0005 mm by default).
const DRC_EPSILON: f64 = 0.0005;

/// KiCad's courtyards lie this far (mm) inside the centre line of their graphics (measured with pcbnew:
/// `FOOTPRINT::GetCourtyard` of KiCad 10 on the CM5 demo, every edge 0.005 mm inside), so courtyards
/// that overlap by less than twice this do not overlap for KiCad.
const COURTYARD_INSET: f64 = 0.005;

/// KiCad's `DRC_ENGINE::MatchDpSuffix`: the name of the other net of a differential pair (digits and
/// `_` at the end are skipped, then `+` / `-` or `P` / `N` is swapped), or None.
pub fn coupled_net_name(name: &str) -> Option<String> {
    let chars: Vec<char> = name.chars().collect();
    let mut count = 0;
    for &ch in chars.iter().rev() {
        count += 1;
        let other = match ch {
            '0'..='9' | '_' => continue,
            '+' => '-',
            '-' => '+',
            'N' => 'P',
            'P' => 'N',
            _ => return None,
        };
        let head: String = chars[..chars.len() - count].iter().collect();
        let tail: String = chars[chars.len() - count + 1..].iter().collect();
        return Some(format!("{head}{other}{tail}"));
    }
    None
}

impl BoardEditor {
    /// A pad's own clearance (or its footprint's) when set: KiCad's local override, which takes the
    /// place of the net class rules for the pair.
    fn clearance_override(&self, cu: &CuItem) -> Option<f64> {
        let b = self.board();
        if cu.item.kind != ItemKind::Pad {
            return None;
        }
        let p = &b.pads[cu.item.index as usize];
        p.clearance
            .or(b.footprints[p.footprint as usize].clearance)
            .filter(|&c| c > 0.0)
    }

    /// A net's class clearance and diff-pair gap.
    fn class_of(&self, net: NetIdx) -> (f64, f64) {
        let b = self.board();
        match &b.net(net).class {
            Some(c) => (c.clearance, c.diff_pair_gap),
            None => {
                let c = self.rules().effective(&b.net(net).name);
                (c.clearance, c.diff_pair_gap)
            }
        }
    }

    fn min_clearance(&self) -> f64 {
        self.rules().minimums.min_clearance.unwrap_or(0.0)
    }

    /// The largest clearance any copper asks for (the search radius).
    pub(crate) fn search_clearance(&self) -> f64 {
        let b = self.board();
        let mut m = self.min_clearance();
        for n in &b.nets {
            if let Some(c) = &n.class {
                m = m.max(c.clearance);
            }
        }
        for p in &b.pads {
            m = m.max(p.clearance.unwrap_or(0.0));
        }
        for f in &b.footprints {
            m = m.max(f.clearance.unwrap_or(0.0));
        }
        m
    }

    /// The required clearance between two pieces of copper (0 when none applies), as KiCad's DRC engine
    /// resolves it: a pad's local clearance (or its footprint's), when either piece has one, takes the
    /// place of the net class rules (the larger of the two overrides); else the larger net class
    /// clearance, except between the two nets of a differential pair (`coupled_net_name`), where a net
    /// class's diff-pair gap smaller than its clearance is the clearance (KiCad's implicit rule
    /// "netclass (diff pair)"). The board minimum applies in every case.
    pub fn required_clearance(&self, a: &CuItem, b: &CuItem) -> f64 {
        let over = match (self.clearance_override(a), self.clearance_override(b)) {
            (Some(x), Some(y)) => Some(x.max(y)),
            (x, y) => x.or(y),
        };
        let rule = match over {
            Some(v) => v,
            None => {
                let (ca, cb) = (self.class_of(a.net), self.class_of(b.net));
                let board = self.board();
                let coupled = a.net != 0
                    && b.net != 0
                    && coupled_net_name(&board.net(a.net).name)
                        .is_some_and(|n| n == board.net(b.net).name);
                let gap = |(clearance, dp): (f64, f64)| (dp > 0.0 && dp < clearance).then_some(dp);
                match (coupled, gap(ca), gap(cb)) {
                    (true, Some(x), Some(y)) => x.max(y),
                    (true, Some(x), None) | (true, None, Some(x)) => x,
                    _ => ca.0.max(cb.0),
                }
            }
        };
        rule.max(self.min_clearance())
    }

    /// Copper of two nets a net-tie footprint ties: pads of one of its tie groups, or a pad of such a
    /// group and copper of another net of the group (KiCad allows these to touch).
    fn net_tied(&self, a: &CuItem, o: &CuItem) -> bool {
        let b = self.board();
        let pad =
            |c: &CuItem| (c.item.kind == ItemKind::Pad).then(|| &b.pads[c.item.index as usize]);
        let group_nets = |p: &Pad| -> Vec<NetIdx> {
            let f = &b.footprints[p.footprint as usize];
            b.pads[f.pads.start as usize..f.pads.end as usize]
                .iter()
                .filter(|q| f.net_tied(&p.number, &q.number))
                .map(|q| q.net)
                .collect()
        };
        for (x, y) in [(a, o), (o, a)] {
            if let Some(p) = pad(x)
                && !b.footprints[p.footprint as usize]
                    .net_tie_pad_groups
                    .is_empty()
                && group_nets(p).contains(&y.net)
            {
                return true;
            }
        }
        false
    }

    fn is_arc(&self, cu: &CuItem) -> bool {
        cu.item.kind == ItemKind::Track && self.board().tracks[cu.item.index as usize].mid.is_some()
    }

    /// An arc track's copper with chords of 10 nm sagitta (None for other copper).
    fn fine_arc(&self, cu: &CuItem) -> Option<CuItem> {
        if !self.is_arc(cu) {
            return None;
        }
        let t = &self.board().tracks[cu.item.index as usize];
        let pts = crate::geom::arc_points(t.start, t.mid?, t.end, 1e-5);
        Some(CuItem {
            geom: CuGeom::Round {
                pts,
                r: t.width / 2.0,
            },
            ..cu.clone()
        })
    }

    fn usable_cu(&self, cu: &CuItem) -> bool {
        !(cu.is_fill() && self.stale_zones().contains(&cu.item.index))
    }

    /// Clearance violations of copper of different nets (items without a net count as a net of their
    /// own each). With `only`, just the pairs that involve those items.
    pub fn clearance_markers(&self, only: Option<&[ItemRef]>) -> Vec<Marker> {
        let b = self.board();
        let cu = self.copper();
        let radius = self.search_clearance();
        let mut out = Vec::new();
        let ids: Vec<u32> = match only {
            Some(items) => items
                .iter()
                .flat_map(|&r| cu.of_item(r).iter().copied())
                .collect(),
            None => cu.iter().map(|(id, _)| id).collect(),
        };
        let mut seen = std::collections::HashSet::new();
        for id in ids {
            let Some(a) = cu.get(id) else { continue };
            if !self.usable_cu(a) {
                continue;
            }
            cu.query(&a.bbox.inflate(radius), a.layers, |oid, o| {
                if oid == id || !self.usable_cu(o) {
                    return;
                }
                if a.net == o.net && a.net != 0 {
                    return;
                }
                if a.net == 0 && o.net == 0 && a.item == o.item {
                    return;
                }
                // Pads of one footprint without a net are not checked against each other.
                if a.net == 0
                    && o.net == 0
                    && a.item.kind == ItemKind::Pad
                    && o.item.kind == ItemKind::Pad
                    && b.pads[a.item.index as usize].footprint
                        == b.pads[o.item.index as usize].footprint
                {
                    return;
                }
                if self.net_tied(a, o) {
                    return;
                }
                let pair = (id.min(oid), id.max(oid));
                if !seen.insert(pair) {
                    return;
                }
                let req = self.required_clearance(a, o);
                if req <= 0.0 {
                    return;
                }
                let (mut d, mut at) = gap(a, o, req);
                // Arc tracks are chords within `ARC_TOLERANCE` of the arc, which can make a gap up to
                // that much shorter than KiCad's (exact arcs): measure a flagged pair again on arcs
                // cut into chords of 10 nm sagitta.
                if d < req - DRC_EPSILON && (self.is_arc(a) || self.is_arc(o)) {
                    let (fa, fo) = (self.fine_arc(a), self.fine_arc(o));
                    (d, at) = gap(fa.as_ref().unwrap_or(a), fo.as_ref().unwrap_or(o), req);
                }
                if d < req - DRC_EPSILON {
                    let common = LayerSet(a.layers.0 & o.layers.0);
                    let layer = common.iter().next().map(|l| b.layers.name(l).to_string());
                    out.push(Marker {
                        rule: Rule::Clearance,
                        pos: [at.x, at.y],
                        layer,
                        items: vec![b.key_of(a.item).to_string(), b.key_of(o.item).to_string()],
                        measured: Some(d),
                        limit: Some(req),
                        message: format!(
                            "clearance {:.4} mm < {:.4} mm ({} / {})",
                            d,
                            req,
                            b.net(a.net).name,
                            b.net(o.net).name
                        ),
                    });
                }
            });
        }
        out
    }

    fn size_markers(&self) -> Vec<Marker> {
        let b = self.board();
        let m = &self.rules().minimums;
        let mut out = Vec::new();
        let mut push =
            |rule, pos: Pt, layer: Option<String>, key: String, v: f64, lim: f64, what: &str| {
                out.push(Marker {
                    rule,
                    pos: [pos.x, pos.y],
                    layer,
                    items: vec![key],
                    measured: Some(v),
                    limit: Some(lim),
                    message: format!("{what} {v:.4} mm < {lim:.4} mm"),
                })
            };
        for (i, t) in b.tracks.iter().enumerate() {
            let r = ItemRef {
                kind: ItemKind::Track,
                index: i as u32,
            };
            if !b.is_live(r) {
                continue;
            }
            if let Some(lim) = m.min_track_width
                && t.width < lim - SLACK
            {
                push(
                    Rule::TrackWidth,
                    t.start.plus(t.end).scale(0.5),
                    Some(b.layers.name(t.layer).to_string()),
                    t.key.to_string(),
                    t.width,
                    lim,
                    "track width",
                );
            }
        }
        for (i, v) in b.vias.iter().enumerate() {
            let r = ItemRef {
                kind: ItemKind::Via,
                index: i as u32,
            };
            if !b.is_live(r) {
                continue;
            }
            let micro = v.kind == ViaKind::Micro;
            let (dmin, hmin) = if micro {
                (m.min_microvia_diameter, m.min_microvia_drill)
            } else {
                (m.min_via_diameter, m.min_through_hole_diameter)
            };
            if let Some(lim) = dmin
                && v.size < lim - SLACK
            {
                push(
                    Rule::ViaDiameter,
                    v.at,
                    None,
                    v.key.to_string(),
                    v.size,
                    lim,
                    "via diameter",
                );
            }
            if let Some(lim) = hmin
                && v.drill < lim - SLACK
            {
                push(
                    Rule::ViaDrill,
                    v.at,
                    None,
                    v.key.to_string(),
                    v.drill,
                    lim,
                    "via drill",
                );
            }
            if let Some(lim) = m.min_via_annular_width
                && !micro
                && (v.size - v.drill) / 2.0 < lim - SLACK
            {
                push(
                    Rule::ViaAnnularRing,
                    v.at,
                    None,
                    v.key.to_string(),
                    (v.size - v.drill) / 2.0,
                    lim,
                    "via annular ring",
                );
            }
        }
        out
    }

    fn edge_markers(&self) -> Vec<Marker> {
        let b = self.board();
        let outline: &Outline = &b.outline;
        if outline.polygons.is_empty() {
            return Vec::new();
        }
        let lim = self
            .rules()
            .minimums
            .min_copper_edge_clearance
            .unwrap_or(0.0);
        // The edges as zero-width copper-like chains.
        let mut rings: Vec<CuItem> = Vec::new();
        for p in &outline.polygons {
            for ring in std::iter::once(&p.outer).chain(p.holes.iter()) {
                let mut pts = ring.clone();
                if let Some(&f) = ring.first() {
                    pts.push(f);
                }
                rings.push(CuItem {
                    item: ItemRef {
                        kind: ItemKind::Graphic,
                        index: u32::MAX,
                    },
                    fill: None,
                    net: 0,
                    layers: LayerSet::ALL,
                    bbox: BBox::of_points(&pts),
                    geom: CuGeom::Round { pts, r: 0.0 },
                });
            }
        }
        let mut out = Vec::new();
        for (_, cu) in self.copper().iter() {
            if cu.is_fill() {
                continue;
            }
            let c = cu.bbox.center();
            let key = b.key_of(cu.item).to_string();
            let layer = cu
                .layers
                .iter()
                .next()
                .map(|l| b.layers.name(l).to_string());
            if !outline.contains(c) {
                out.push(Marker {
                    rule: Rule::CopperOutsideOutline,
                    pos: [c.x, c.y],
                    layer,
                    items: vec![key],
                    measured: None,
                    limit: None,
                    message: "copper outside the board outline".into(),
                });
                continue;
            }
            for r in &rings {
                let (d, at) = gap(cu, r, lim);
                if d < lim - DRC_EPSILON {
                    out.push(Marker {
                        rule: Rule::CopperEdgeClearance,
                        pos: [at.x, at.y],
                        layer: layer.clone(),
                        items: vec![key.clone()],
                        measured: Some(d),
                        limit: Some(lim),
                        message: format!("copper {d:.4} mm from the board edge < {lim:.4} mm"),
                    });
                }
            }
        }
        out
    }

    fn connection_markers(&self) -> Vec<Marker> {
        let b = self.board();
        let mut out = Vec::new();
        for e in self.connectivity().edges() {
            out.push(Marker {
                rule: Rule::Unconnected,
                pos: [e.from_pos.x, e.from_pos.y],
                layer: None,
                items: vec![b.key_of(e.from).to_string(), b.key_of(e.to).to_string()],
                measured: Some(e.length()),
                limit: None,
                message: format!("missing connection on net {}", b.net(e.net).name),
            });
        }
        for d in dangling_track_ends(b, self.copper(), self.left_out_fills(), None) {
            let t = &b.tracks[d.track.index as usize];
            out.push(Marker {
                rule: Rule::TrackDangling,
                pos: [d.pos.x, d.pos.y],
                layer: Some(b.layers.name(t.layer).to_string()),
                items: vec![t.key.to_string()],
                measured: None,
                limit: None,
                message: "track has an unconnected end".into(),
            });
        }
        for v in dangling_vias(b, self.copper(), self.left_out_fills(), None) {
            let via = &b.vias[v.index as usize];
            out.push(Marker {
                rule: Rule::ViaDangling,
                pos: [via.at.x, via.at.y],
                layer: None,
                items: vec![via.key.to_string()],
                measured: None,
                limit: None,
                message: "via is not connected or connected on only one layer".into(),
            });
        }
        let message = match self.fill_policy() {
            crate::live::FillPolicy::AsFile => {
                "zone fill is out of date; connectivity uses the stored fill until a refill"
            }
            crate::live::FillPolicy::LeaveOutStale => {
                "zone fill is out of date; its fill is not used for connectivity"
            }
        };
        let mut stale: Vec<u32> = self.stale_zones().iter().copied().collect();
        stale.sort_unstable();
        for z in stale {
            let zone = &b.zones[z as usize];
            let p = zone
                .polygons
                .first()
                .and_then(|r| r.first())
                .copied()
                .unwrap_or_default();
            out.push(Marker {
                rule: Rule::ZoneNeedsRefill,
                pos: [p.x, p.y],
                layer: None,
                items: vec![zone.key.to_string()],
                measured: None,
                limit: None,
                message: message.into(),
            });
        }
        out
    }

    /// Courtyard rings of every live footprint, by side.
    pub fn courtyards(&self) -> Vec<(u32, Side, Vec<Vec<Pt>>)> {
        let b = self.board();
        let (fl, bl) = (b.layers.get("F.CrtYd"), b.layers.get("B.CrtYd"));
        let mut out = Vec::new();
        for (fi, f) in b.footprints.iter().enumerate() {
            if !b.is_live(ItemRef {
                kind: ItemKind::Footprint,
                index: fi as u32,
            }) {
                continue;
            }
            for (side, layer) in [(Side::Front, fl), (Side::Back, bl)] {
                let Some(layer) = layer else { continue };
                let shapes: Vec<(u32, &Shape)> = (f.graphics.start..f.graphics.end)
                    .filter(|&g| b.graphics[g as usize].layer == layer)
                    .map(|g| (g, &b.graphics[g as usize].shape))
                    .collect();
                if shapes.is_empty() {
                    continue;
                }
                let o = Outline::build(&shapes, b.tolerance);
                let rings: Vec<Vec<Pt>> = o.polygons.into_iter().map(|p| p.outer).collect();
                if !rings.is_empty() {
                    out.push((fi as u32, side, rings));
                }
            }
        }
        out
    }

    fn courtyard_markers(&self) -> Vec<Marker> {
        let b = self.board();
        let cy: Vec<(u32, Side, Vec<Vec<Pt>>)> = self
            .courtyards()
            .into_iter()
            .map(|(f, side, rings)| {
                let rings = rings
                    .iter()
                    .map(|r| inset_ring(r, COURTYARD_INSET))
                    .collect();
                (f, side, rings)
            })
            .collect();
        let boxes: Vec<BBox> = cy
            .iter()
            .map(|(_, _, rings)| {
                let mut bb = BBox::empty();
                for r in rings {
                    bb.union(&BBox::of_points(r));
                }
                bb
            })
            .collect();
        let mut out = Vec::new();
        for i in 0..cy.len() {
            for j in i + 1..cy.len() {
                if cy[i].1 != cy[j].1 || cy[i].0 == cy[j].0 || !boxes[i].intersects(&boxes[j]) {
                    continue;
                }
                let hit = cy[i]
                    .2
                    .iter()
                    .flat_map(|a| cy[j].2.iter().map(move |c| (a, c)))
                    .find_map(|(a, c)| rings_overlap(a, c));
                if let Some(p) = hit {
                    let (fa, fb) = (
                        &b.footprints[cy[i].0 as usize],
                        &b.footprints[cy[j].0 as usize],
                    );
                    out.push(Marker {
                        rule: Rule::CourtyardOverlap,
                        pos: [p.x, p.y],
                        layer: Some(
                            if cy[i].1 == Side::Front {
                                "F.CrtYd"
                            } else {
                                "B.CrtYd"
                            }
                            .into(),
                        ),
                        items: vec![fa.key.to_string(), fb.key.to_string()],
                        measured: None,
                        limit: None,
                        message: format!(
                            "courtyards of {} and {} overlap",
                            fa.reference, fb.reference
                        ),
                    });
                }
            }
        }
        out
    }

    /// Run the checks; markers sorted by rule, then position.
    pub fn checks(&self, opts: &CheckOptions) -> Vec<Marker> {
        let mut out = Vec::new();
        if opts.clearance {
            out.extend(self.clearance_markers(None));
        }
        if opts.sizes {
            out.extend(self.size_markers());
        }
        if opts.edge {
            out.extend(self.edge_markers());
        }
        if opts.connections {
            out.extend(self.connection_markers());
        }
        if opts.courtyards {
            out.extend(self.courtyard_markers());
        }
        out.sort_by(|a, b| {
            a.rule
                .cmp(&b.rule)
                .then(a.pos[0].total_cmp(&b.pos[0]))
                .then(a.pos[1].total_cmp(&b.pos[1]))
        });
        out
    }
}

/// Whether two rings overlap with area (touching edges do not count); a point of the overlap.
/// A closed ring moved inwards by `d` (mm): each vertex to the point `d` inside both of its edges' lines
/// (KiCad's courtyard inset; `d` is small against the edges, so no edge vanishes).
fn inset_ring(r: &[Pt], d: f64) -> Vec<Pt> {
    let n = r.len();
    if n < 3 {
        return r.to_vec();
    }
    let area2: f64 = (0..n)
        .map(|i| {
            let (p, q) = (r[i], r[(i + 1) % n]);
            p.x * q.y - q.x * p.y
        })
        .sum();
    // The inward normal of an edge p -> q: left of it for a counter-clockwise ring (positive area).
    let sign = if area2 >= 0.0 { 1.0 } else { -1.0 };
    let normal = |p: Pt, q: Pt| {
        let (dx, dy) = (q.x - p.x, q.y - p.y);
        let l = (dx * dx + dy * dy).sqrt();
        if l == 0.0 {
            Pt::new(0.0, 0.0)
        } else {
            Pt::new(-dy / l * sign, dx / l * sign)
        }
    };
    (0..n)
        .map(|i| {
            let (prev, cur, next) = (r[(i + n - 1) % n], r[i], r[(i + 1) % n]);
            let (n0, n1) = (normal(prev, cur), normal(cur, next));
            let dot = 1.0 + n0.x * n1.x + n0.y * n1.y;
            if dot < 1e-9 {
                return cur.plus(n0.scale(d));
            }
            // The miter point: d away from both edges' lines.
            cur.plus(n0.plus(n1).scale(d / dot))
        })
        .collect()
}

fn rings_overlap(a: &[Pt], b: &[Pt]) -> Option<Pt> {
    let strictly_in =
        |p: Pt, r: &[Pt]| point_in_ring(p, r) && crate::geom::dist_to_polyline(p, r, true) > TOUCH;
    // Vertices, edge middles and the vertex mean of each ring (rings sharing edges, or one shifted along
    // the other's sides, have no vertex strictly inside the other).
    let samples = |r: &[Pt]| -> Vec<Pt> {
        let n = r.len();
        let mut v: Vec<Pt> = r.to_vec();
        v.extend((0..n).map(|i| r[i].plus(r[(i + 1) % n]).scale(0.5)));
        if n > 0 {
            let s = r.iter().fold(Pt::default(), |acc, &q| acc.plus(q));
            v.push(s.scale(1.0 / n as f64));
        }
        v
    };
    if let Some(p) = samples(a)
        .into_iter()
        .find(|&p| strictly_in(p, b) && point_in_ring(p, a))
    {
        return Some(p);
    }
    if let Some(p) = samples(b)
        .into_iter()
        .find(|&p| strictly_in(p, a) && point_in_ring(p, b))
    {
        return Some(p);
    }
    let n = a.len();
    let m = b.len();
    for i in 0..n {
        let (a0, a1) = (a[i], a[(i + 1) % n]);
        for k in 0..m {
            let (b0, b1) = (b[k], b[(k + 1) % m]);
            let (d, p, _) = seg_seg(a0, a1, b0, b1);
            // A proper crossing (not at an end of either edge).
            if d == 0.0
                && p.dist(a0) > TOUCH
                && p.dist(a1) > TOUCH
                && p.dist(b0) > TOUCH
                && p.dist(b1) > TOUCH
            {
                return Some(p);
            }
        }
    }
    // Same rings (one footprint on top of a copy of itself).
    if n == m && n > 0 && a.iter().all(|p| b.iter().any(|q| q.dist(*p) <= TOUCH)) {
        return a.first().copied();
    }
    None
}
