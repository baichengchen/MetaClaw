//! Picking: a packed R-tree over tracks, vias, pads, footprints, zone outlines, graphics and texts, kept
//! up to date item by item while a board is edited (`PickIndex::update`).

use std::collections::HashSet;

use crate::geom::{
    BBox, Placement, Pt, dist_to_arc, dist_to_polyline, dist_to_segment, point_in_ring, signed_area,
};
use crate::layers::LayerSet;
use crate::model::{Board, ItemKind, ItemRef, Shape};
use crate::shapes::{Area, PadOutline, pad_outline, shape_areas, shape_polyline};

#[derive(Clone, Debug)]
enum Geom {
    Segment {
        a: Pt,
        b: Pt,
        half: f64,
    },
    Arc {
        start: Pt,
        mid: Pt,
        end: Pt,
        half: f64,
    },
    Circle {
        c: Pt,
        r: f64,
    },
    Areas(Vec<Area>),
    /// Filled rings with holes (zone outlines: first ring outer, others holes); also hit near the edge.
    Zone(Vec<BandedRing>),
    Polyline {
        pts: Vec<Pt>,
        closed: bool,
        half: f64,
    },
}

/// A ring with its edges sorted into horizontal bands, so the inside test and the near-edge test look at
/// the few edges around the point's y only (zone outlines have hundreds of points).
#[derive(Clone, Debug)]
struct BandedRing {
    pts: Vec<Pt>,
    min_y: f64,
    band: f64,
    /// For band k, the edges `edges[starts[k]..starts[k + 1]]` (edge i joins point i to point i + 1).
    starts: Vec<u32>,
    edges: Vec<u32>,
}

impl BandedRing {
    fn new(pts: Vec<Pt>) -> BandedRing {
        let n = pts.len();
        let bb = BBox::of_points(&pts);
        let bands = (n / 4).clamp(1, 256);
        let band = (bb.height() / bands as f64).max(1e-9);
        let index = |y: f64| (((y - bb.min.y) / band).floor().max(0.0) as usize).min(bands - 1);
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); bands];
        for i in 0..n {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            for list in &mut lists[index(a.y.min(b.y))..=index(a.y.max(b.y))] {
                list.push(i as u32);
            }
        }
        let mut starts = Vec::with_capacity(bands + 1);
        let mut edges = Vec::new();
        for l in lists {
            starts.push(edges.len() as u32);
            edges.extend(l);
        }
        starts.push(edges.len() as u32);
        BandedRing {
            pts,
            min_y: bb.min.y,
            band,
            starts,
            edges,
        }
    }

    fn bands(&self, y0: f64, y1: f64) -> std::ops::Range<usize> {
        let nb = self.starts.len() - 1;
        let k = |y: f64| ((y - self.min_y) / self.band).floor();
        let (a, b) = (k(y0), k(y1));
        if b < 0.0 || a >= nb as f64 {
            return 0..0;
        }
        (a.max(0.0) as usize)..((b as usize).min(nb - 1) + 1)
    }

    fn edge(&self, i: u32) -> (Pt, Pt) {
        let i = i as usize;
        (self.pts[i], self.pts[(i + 1) % self.pts.len()])
    }

    fn contains(&self, p: Pt) -> bool {
        let r = self.bands(p.y, p.y);
        if r.is_empty() {
            return false;
        }
        let k = r.start;
        let mut inside = false;
        for &e in &self.edges[self.starts[k] as usize..self.starts[k + 1] as usize] {
            let (a, b) = self.edge(e);
            if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
                inside = !inside;
            }
        }
        inside
    }

    /// Distance to the nearest edge when it is within `tol`, otherwise infinity.
    fn near(&self, p: Pt, tol: f64) -> f64 {
        let r = self.bands(p.y - tol, p.y + tol);
        if r.is_empty() {
            return f64::INFINITY;
        }
        let mut d = f64::INFINITY;
        for &e in &self.edges[self.starts[r.start] as usize..self.starts[r.end] as usize] {
            let (a, b) = self.edge(e);
            d = d.min(dist_to_segment(p, a, b));
        }
        if d <= tol { d } else { f64::INFINITY }
    }
}

#[derive(Clone, Debug)]
struct Entry {
    item: ItemRef,
    id: u32,
    layers: LayerSet,
    bbox: BBox,
    geom: Geom,
    /// Size used to order hits (mm^2).
    area: f64,
}

#[derive(Clone, Copy, Debug)]
struct RNode {
    bbox: BBox,
    first: u32,
    count: u32,
    leaf: bool,
}

const FANOUT: usize = 16;

/// A hit of `PickIndex::hit_test`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub item: ItemRef,
    pub id: u32,
    /// Distance from the point to the item's copper / stroke (0 inside).
    pub distance: f64,
    /// The item's size, the first sort key (small before large).
    pub area: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorKind {
    PadCenter,
    TrackEnd,
    ViaCenter,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    pub pos: Pt,
    pub kind: AnchorKind,
    pub item: ItemRef,
    pub distance: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RectMode {
    /// Items whose box lies inside the rectangle.
    Inside,
    /// Items that touch the rectangle.
    Touching,
}

#[derive(Clone, Debug, Default)]
pub struct PickIndex {
    entries: Vec<Entry>,
    /// Items larger than an eighth of the board in either direction (pours, outlines), scanned one by one:
    /// mixed into the tree they would widen every node they land in.
    large: Vec<Entry>,
    nodes: Vec<RNode>,
    root: Option<u32>,
    /// Entries of items added or changed since the tree was packed (scanned one by one).
    extra: Vec<Entry>,
    /// Item numbers whose packed entry (in `entries` or `large`) no longer holds.
    gone: HashSet<u32>,
}

fn kind_rank(k: ItemKind) -> u8 {
    match k {
        ItemKind::Via => 0,
        ItemKind::Pad => 1,
        ItemKind::Track => 2,
        ItemKind::Text => 3,
        ItemKind::Graphic => 4,
        ItemKind::Dimension => 5,
        ItemKind::Footprint => 6,
        ItemKind::Zone => 7,
        ItemKind::Group => 8,
    }
}

fn areas_contain(areas: &[Area], p: Pt) -> bool {
    areas
        .iter()
        .any(|a| point_in_ring(p, &a.outer) && !a.holes.iter().any(|h| point_in_ring(p, h)))
}

fn areas_dist(areas: &[Area], p: Pt) -> f64 {
    if areas_contain(areas, p) {
        return 0.0;
    }
    let mut d = f64::INFINITY;
    for a in areas {
        d = d.min(dist_to_polyline(p, &a.outer, true));
        for h in &a.holes {
            d = d.min(dist_to_polyline(p, h, true));
        }
    }
    d
}

impl Geom {
    fn distance(&self, p: Pt, tol: f64) -> f64 {
        match self {
            Geom::Segment { a, b, half } => (dist_to_segment(p, *a, *b) - half).max(0.0),
            Geom::Arc {
                start,
                mid,
                end,
                half,
            } => (dist_to_arc(p, *start, *mid, *end) - half).max(0.0),
            Geom::Circle { c, r } => (p.dist(*c) - r).max(0.0),
            Geom::Areas(a) => areas_dist(a, p),
            Geom::Zone(rings) => {
                let inside = rings
                    .first()
                    .is_some_and(|o| o.contains(p) && !rings[1..].iter().any(|h| h.contains(p)));
                if inside {
                    0.0
                } else {
                    rings
                        .iter()
                        .map(|r| r.near(p, tol))
                        .fold(f64::INFINITY, f64::min)
                }
            }
            Geom::Polyline { pts, closed, half } => {
                (dist_to_polyline(p, pts, *closed) - half).max(0.0)
            }
        }
    }

    fn touches(&self, r: &BBox, bbox: &BBox) -> bool {
        match self {
            Geom::Segment { a, b, half } => segment_meets_box(*a, *b, &r.inflate(*half)),
            Geom::Circle { c, r: rad } => {
                let q = Pt::new(
                    crate::geom::clamp_safe(c.x, r.min.x, r.max.x),
                    crate::geom::clamp_safe(c.y, r.min.y, r.max.y),
                );
                q.dist(*c) <= *rad
            }
            Geom::Polyline { pts, closed, half } => {
                let b = r.inflate(*half);
                pts.windows(2).any(|w| segment_meets_box(w[0], w[1], &b))
                    || (*closed
                        && pts.len() > 2
                        && segment_meets_box(pts[pts.len() - 1], pts[0], &b))
            }
            _ => r.intersects(bbox),
        }
    }
}

/// Liang-Barsky clip: whether segment a-b meets the box.
fn segment_meets_box(a: Pt, b: Pt, r: &BBox) -> bool {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    let d = b.minus(a);
    for (p, q) in [
        (-d.x, a.x - r.min.x),
        (d.x, r.max.x - a.x),
        (-d.y, a.y - r.min.y),
        (d.y, r.max.y - a.y),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return false;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 {
                return false;
            }
        }
    }
    true
}

fn hilbert(x: u32, y: u32) -> u32 {
    // Hilbert index of (x, y) on a 2^16 grid (after Rawson's fast Hilbert curve).
    let mut a = x ^ y;
    let mut b = 0xFFFF ^ a;
    let mut c = 0xFFFF ^ (x | y);
    let mut d = x & (y ^ 0xFFFF);
    let mut aa = a | (b >> 1);
    let mut bb = (a >> 1) ^ a;
    let mut cc = ((c >> 1) ^ (b & (d >> 1))) ^ c;
    let mut dd = ((a & (c >> 1)) ^ (d >> 1)) ^ d;
    a = aa;
    b = bb;
    c = cc;
    d = dd;
    aa = (a & (a >> 2)) ^ (b & (b >> 2));
    bb = (a & (b >> 2)) ^ (b & ((a ^ b) >> 2));
    cc ^= (a & (c >> 2)) ^ (b & (d >> 2));
    dd ^= (b & (c >> 2)) ^ ((a ^ b) & (d >> 2));
    a = aa;
    b = bb;
    c = cc;
    d = dd;
    aa = (a & (a >> 4)) ^ (b & (b >> 4));
    bb = (a & (b >> 4)) ^ (b & ((a ^ b) >> 4));
    cc ^= (a & (c >> 4)) ^ (b & (d >> 4));
    dd ^= (b & (c >> 4)) ^ ((a ^ b) & (d >> 4));
    a = aa;
    b = bb;
    c = cc;
    d = dd;
    cc ^= (a & (c >> 8)) ^ (b & (d >> 8));
    dd ^= (b & (c >> 8)) ^ ((a ^ b) & (d >> 8));
    a = cc ^ (cc >> 1);
    b = dd ^ (dd >> 1);
    let mut i0 = x ^ y;
    let mut i1 = b | (0xFFFF ^ (i0 | a));
    i0 = (i0 | (i0 << 8)) & 0x00FF_00FF;
    i0 = (i0 | (i0 << 4)) & 0x0F0F_0F0F;
    i0 = (i0 | (i0 << 2)) & 0x3333_3333;
    i0 = (i0 | (i0 << 1)) & 0x5555_5555;
    i1 = (i1 | (i1 << 8)) & 0x00FF_00FF;
    i1 = (i1 | (i1 << 4)) & 0x0F0F_0F0F;
    i1 = (i1 | (i1 << 2)) & 0x3333_3333;
    i1 = (i1 | (i1 << 1)) & 0x5555_5555;
    (i1 << 1) | i0
}

/// The footprint's pick area in its own frame: the box of its courtyard; without a courtyard, the box of
/// its fab drawing together with its pads (a fab layer can hold only a pin-1 mark, and the pads must be
/// inside the area, as in KiCad's footprint bounding box).
fn courtyard_or_box(board: &Board, fi: usize) -> (Vec<Pt>, f64) {
    let f = &board.footprints[fi];
    let back = f.side == crate::model::Side::Back;
    let graphics_box = |name: &str| {
        let mut bb = BBox::empty();
        if let Some(l) = board.layers.get(name) {
            for g in &board.graphics[f.graphics.start as usize..f.graphics.end as usize] {
                if g.layer == l {
                    bb.union(&g.local.bbox());
                }
            }
        }
        bb
    };
    let mut bb = graphics_box(if back { "B.CrtYd" } else { "F.CrtYd" });
    if bb.is_empty() || bb.area() <= 0.0 {
        bb = graphics_box(if back { "B.Fab" } else { "F.Fab" });
        let pl = Placement::new(f.at, f.rotation);
        for p in &board.pads[f.pads.start as usize..f.pads.end as usize] {
            bb.union(&BBox::around(
                pl.invert(p.pos),
                p.size.0.max(p.size.1) / 2.0,
            ));
        }
    }
    if bb.is_empty() {
        bb = BBox::around(Pt::default(), 0.1);
    }
    let pl = Placement::new(f.at, f.rotation);
    let ring = vec![
        pl.apply(bb.min),
        pl.apply(Pt::new(bb.max.x, bb.min.y)),
        pl.apply(bb.max),
        pl.apply(Pt::new(bb.min.x, bb.max.y)),
    ];
    (ring, bb.area())
}

fn bbox_of(geom: &Geom) -> BBox {
    match geom {
        Geom::Segment { a, b, half } => BBox::of_points(&[*a, *b]).inflate(*half),
        Geom::Arc {
            start,
            mid,
            end,
            half,
        } => Shape::Arc {
            start: *start,
            mid: *mid,
            end: *end,
        }
        .bbox()
        .inflate(*half),
        Geom::Circle { c, r } => BBox::around(*c, *r),
        Geom::Areas(a) => {
            let mut b = BBox::empty();
            for x in a {
                b.union(&BBox::of_points(&x.outer));
            }
            b
        }
        Geom::Zone(r) => r
            .first()
            .map(|o| BBox::of_points(&o.pts))
            .unwrap_or_default(),
        Geom::Polyline { pts, half, .. } => BBox::of_points(pts).inflate(*half),
    }
}

/// The pick entry of one live item (`None` for items that cannot be hit: hidden or empty texts, zones
/// without outline, groups).
fn entry_for(board: &Board, item: ItemRef) -> Option<Entry> {
    let tol = board.tolerance;
    let i = item.index as usize;
    let (layers, geom, area) = match item.kind {
        ItemKind::Track => {
            let t = &board.tracks[i];
            let half = t.width / 2.0;
            let len = t.start.dist(t.end);
            let geom = match t.mid {
                Some(mid) => Geom::Arc {
                    start: t.start,
                    mid,
                    end: t.end,
                    half,
                },
                None => Geom::Segment {
                    a: t.start,
                    b: t.end,
                    half,
                },
            };
            (LayerSet::single(t.layer), geom, (len * t.width).max(1e-9))
        }
        ItemKind::Via => {
            let v = &board.vias[i];
            let rad = v.size / 2.0;
            (
                v.span,
                Geom::Circle { c: v.at, r: rad },
                std::f64::consts::PI * rad * rad,
            )
        }
        ItemKind::Pad => {
            let p = &board.pads[i];
            let (geom, area) = match pad_outline(p, tol) {
                PadOutline::Circle { center, radius } => (
                    Geom::Circle {
                        c: center,
                        r: radius,
                    },
                    std::f64::consts::PI * radius * radius,
                ),
                PadOutline::Areas(a) => {
                    let area = a.iter().map(Area::area).sum::<f64>();
                    (Geom::Areas(a), area)
                }
            };
            (p.layers, geom, area)
        }
        ItemKind::Footprint => {
            let (ring, area) = courtyard_or_box(board, i);
            (
                LayerSet::single(board.footprints[i].layer),
                Geom::Areas(vec![Area::ring(ring)]),
                area,
            )
        }
        ItemKind::Zone => {
            let z = &board.zones[i];
            if z.polygons.is_empty() {
                return None;
            }
            let area = z
                .polygons
                .iter()
                .enumerate()
                .map(|(k, ring)| signed_area(ring).abs() * if k == 0 { 1.0 } else { -1.0 })
                .sum::<f64>()
                .abs();
            (
                z.layers,
                Geom::Zone(
                    z.polygons
                        .iter()
                        .map(|ring| BandedRing::new(ring.clone()))
                        .collect(),
                ),
                area,
            )
        }
        ItemKind::Graphic => {
            let g = &board.graphics[i];
            let layers = LayerSet::single(g.layer);
            if g.fill {
                let a = shape_areas(&g.shape, g.width, true, tol);
                let area = a.iter().map(Area::area).sum::<f64>();
                (layers, Geom::Areas(a), area)
            } else {
                let (pts, closed) = shape_polyline(&g.shape, tol);
                let len: f64 = pts.windows(2).map(|w| w[0].dist(w[1])).sum();
                let half = g.width / 2.0;
                (
                    layers,
                    Geom::Polyline { pts, closed, half },
                    (len * g.width.max(0.01)).max(1e-9),
                )
            }
        }
        ItemKind::Text => {
            let t = &board.texts[i];
            if t.hidden || t.text.is_empty() {
                return None;
            }
            // The string's box is estimated (no font here): 0.9 x the character width per character.
            let n = t.text.chars().count().max(1) as f64;
            let (w, h) = (0.9 * t.size.0 * n, t.size.1);
            let ring: Vec<Pt> = [
                Pt::new(-w / 2.0, -h / 2.0),
                Pt::new(w / 2.0, -h / 2.0),
                Pt::new(w / 2.0, h / 2.0),
                Pt::new(-w / 2.0, h / 2.0),
            ]
            .iter()
            .map(|c| c.rotated(t.angle).plus(t.pos))
            .collect();
            (
                LayerSet::single(t.layer),
                Geom::Areas(vec![Area::ring(ring)]),
                w * h,
            )
        }
        ItemKind::Dimension => {
            let d = &board.dimensions[i];
            if d.points.len() < 2 {
                return None;
            }
            (
                LayerSet::single(d.layer),
                Geom::Polyline {
                    pts: d.points.clone(),
                    closed: false,
                    half: 0.1,
                },
                d.points[0].dist(d.points[1]) * 0.2,
            )
        }
        ItemKind::Group => return None,
    };
    let bbox = bbox_of(&geom);
    if bbox.is_empty() {
        return None;
    }
    Some(Entry {
        item,
        id: board.item_id(item),
        layers,
        bbox,
        geom,
        area,
    })
}

/// The kinds in the order the index was first built from (the order of hits of equal size and kind does
/// not depend on it).
const PICK_ORDER: [ItemKind; 8] = [
    ItemKind::Track,
    ItemKind::Via,
    ItemKind::Pad,
    ItemKind::Footprint,
    ItemKind::Zone,
    ItemKind::Graphic,
    ItemKind::Text,
    ItemKind::Dimension,
];

/// Entries added since the tree was packed are scanned one by one; past this many the index is packed
/// again from its live entries.
const REPACK_AT: usize = 2048;

impl PickIndex {
    pub fn build(board: &Board) -> PickIndex {
        let mut entries: Vec<Entry> = Vec::with_capacity(board.item_count());
        for kind in PICK_ORDER {
            for i in 0..board.len_of(kind) {
                let r = ItemRef {
                    kind,
                    index: i as u32,
                };
                if board.is_live(r)
                    && let Some(e) = entry_for(board, r)
                {
                    entries.push(e);
                }
            }
        }
        PickIndex::from_entries(entries)
    }

    fn from_entries(entries: Vec<Entry>) -> PickIndex {
        let mut all = BBox::empty();
        for e in &entries {
            all.union(&e.bbox);
        }
        let (lw, lh) = (all.width() / 8.0, all.height() / 8.0);
        let (large, entries): (Vec<Entry>, Vec<Entry>) = entries
            .into_iter()
            .partition(|e| e.bbox.width() > lw || e.bbox.height() > lh);
        let mut idx = PickIndex {
            entries,
            large,
            ..PickIndex::default()
        };
        idx.pack();
        idx
    }

    /// Bring the index up to date for items whose geometry changed, that were added, or that were removed
    /// (`items` names each once; removed slots are recognised by `Board::is_live`). Changed entries go to a
    /// list scanned beside the tree; when it grows past `REPACK_AT` the tree is packed again from the live
    /// entries (no item geometry is recomputed then).
    pub fn update(&mut self, board: &Board, items: &[ItemRef]) {
        for &r in items {
            let id = board.item_id(r);
            if let Some(k) = self.extra.iter().position(|e| e.id == id) {
                self.extra.swap_remove(k);
            }
            self.gone.insert(id);
            if board.is_live(r)
                && let Some(e) = entry_for(board, r)
            {
                self.extra.push(e);
            }
        }
        if self.extra.len() > REPACK_AT {
            self.repack();
        }
    }

    /// Pack the tree again from the live entries.
    pub fn repack(&mut self) {
        let gone = std::mem::take(&mut self.gone);
        let mut entries: Vec<Entry> = std::mem::take(&mut self.entries)
            .into_iter()
            .chain(std::mem::take(&mut self.large))
            .filter(|e| !gone.contains(&e.id))
            .collect();
        entries.append(&mut self.extra);
        *self = PickIndex::from_entries(entries);
    }

    /// Entries added or changed since the last packing.
    pub fn pending(&self) -> usize {
        self.extra.len()
    }

    /// The item numbers of every live entry, sorted (for comparing an updated index with a fresh one).
    pub fn ids(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .entries
            .iter()
            .chain(self.large.iter())
            .filter(|e| !self.gone.contains(&e.id))
            .chain(self.extra.iter())
            .map(|e| e.id)
            .collect();
        v.sort_unstable();
        v
    }

    fn pack(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        let mut all = BBox::empty();
        for e in &self.entries {
            all.union(&e.bbox);
        }
        let (w, h) = (all.width().max(1e-9), all.height().max(1e-9));
        let key = |b: &BBox| {
            let c = b.center();
            let x = (((c.x - all.min.x) / w) * 65535.0) as u32;
            let y = (((c.y - all.min.y) / h) * 65535.0) as u32;
            hilbert(x.min(65535), y.min(65535))
        };
        self.entries.sort_by_cached_key(|e| key(&e.bbox));
        // Leaves over entries, then levels of nodes over nodes, until one remains.
        let mut level: Vec<u32> = Vec::new();
        for (k, chunk) in self.entries.chunks(FANOUT).enumerate() {
            let mut bb = BBox::empty();
            for e in chunk {
                bb.union(&e.bbox);
            }
            level.push(self.nodes.len() as u32);
            self.nodes.push(RNode {
                bbox: bb,
                first: (k * FANOUT) as u32,
                count: chunk.len() as u32,
                leaf: true,
            });
        }
        while level.len() > 1 {
            let mut next = Vec::new();
            for chunk in level.chunks(FANOUT) {
                let mut bb = BBox::empty();
                for &n in chunk {
                    bb.union(&self.nodes[n as usize].bbox);
                }
                next.push(self.nodes.len() as u32);
                self.nodes.push(RNode {
                    bbox: bb,
                    first: chunk[0],
                    count: chunk.len() as u32,
                    leaf: false,
                });
            }
            level = next;
        }
        self.root = level.first().copied();
    }

    pub fn len(&self) -> usize {
        self.ids().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn query(&self, q: &BBox, visible: LayerSet, mut f: impl FnMut(&Entry)) {
        let gone = &self.gone;
        let live = |e: &Entry| gone.is_empty() || !gone.contains(&e.id);
        for e in &self.extra {
            if e.layers.intersects(visible) && e.bbox.intersects(q) {
                f(e);
            }
        }
        for e in &self.large {
            if e.layers.intersects(visible) && e.bbox.intersects(q) && live(e) {
                f(e);
            }
        }
        let Some(root) = self.root else { return };
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            let node = self.nodes[n as usize];
            if !node.bbox.intersects(q) {
                continue;
            }
            if node.leaf {
                for e in &self.entries[node.first as usize..(node.first + node.count) as usize] {
                    if e.layers.intersects(visible) && e.bbox.intersects(q) && live(e) {
                        f(e);
                    }
                }
            } else {
                // Child nodes of one parent were created consecutively.
                for c in node.first..node.first + node.count {
                    stack.push(c);
                }
            }
        }
    }

    /// Items within `tol` of `p` on the visible layers, small before large (by item size, then kind:
    /// vias, pads, tracks, texts, graphics, dimensions, footprints, zones; then distance).
    pub fn hit_test(&self, p: Pt, tol: f64, visible: LayerSet) -> Vec<Hit> {
        let mut hits = Vec::new();
        self.query(&BBox::around(p, tol), visible, |e| {
            let d = e.geom.distance(p, tol);
            if d <= tol {
                hits.push(Hit {
                    item: e.item,
                    id: e.id,
                    distance: d,
                    area: e.area,
                });
            }
        });
        hits.sort_by(|a, b| {
            a.area
                .total_cmp(&b.area)
                .then(kind_rank(a.item.kind).cmp(&kind_rank(b.item.kind)))
                .then(a.distance.total_cmp(&b.distance))
        });
        hits
    }

    /// Items in a rectangle on the visible layers.
    pub fn in_rect(&self, rect: BBox, visible: LayerSet, mode: RectMode) -> Vec<ItemRef> {
        let mut out = Vec::new();
        self.query(&rect, visible, |e| {
            let ok = match mode {
                RectMode::Inside => rect.contains_box(&e.bbox),
                RectMode::Touching => e.geom.touches(&rect, &e.bbox),
            };
            if ok {
                out.push(e.item);
            }
        });
        out.sort();
        out
    }

    /// The nearest pad centre, via centre or track end within `radius` of `p`, for snapping.
    pub fn nearest_anchor(
        &self,
        board: &Board,
        p: Pt,
        radius: f64,
        visible: LayerSet,
    ) -> Option<Anchor> {
        let mut best: Option<Anchor> = None;
        let mut consider = |pos: Pt, kind: AnchorKind, item: ItemRef| {
            let d = pos.dist(p);
            if d <= radius && best.is_none_or(|b| d < b.distance) {
                best = Some(Anchor {
                    pos,
                    kind,
                    item,
                    distance: d,
                });
            }
        };
        self.query(&BBox::around(p, radius), visible, |e| {
            let i = e.item.index as usize;
            match e.item.kind {
                ItemKind::Pad => consider(board.pads[i].pos, AnchorKind::PadCenter, e.item),
                ItemKind::Via => consider(board.vias[i].at, AnchorKind::ViaCenter, e.item),
                ItemKind::Track => {
                    consider(board.tracks[i].start, AnchorKind::TrackEnd, e.item);
                    consider(board.tracks[i].end, AnchorKind::TrackEnd, e.item);
                }
                _ => {}
            }
        });
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_box() {
        let r = BBox {
            min: Pt::new(0.0, 0.0),
            max: Pt::new(1.0, 1.0),
        };
        assert!(segment_meets_box(Pt::new(-1.0, 0.5), Pt::new(2.0, 0.5), &r));
        assert!(!segment_meets_box(
            Pt::new(-1.0, 2.0),
            Pt::new(2.0, 2.0),
            &r
        ));
        assert!(segment_meets_box(Pt::new(0.5, 0.5), Pt::new(0.6, 0.6), &r));
        assert!(!segment_meets_box(
            Pt::new(2.0, -1.0),
            Pt::new(3.0, 0.5),
            &r
        ));
    }

    #[test]
    fn hilbert_is_a_permutation_of_a_small_grid() {
        let mut seen = std::collections::HashSet::new();
        for x in 0..64 {
            for y in 0..64 {
                seen.insert(hilbert(x, y));
            }
        }
        assert_eq!(seen.len(), 64 * 64);
    }
}
