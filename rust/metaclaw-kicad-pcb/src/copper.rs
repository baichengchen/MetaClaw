//! The copper of a board as shapes for connectivity, clearance checks and the routing helper: pads (not
//! NPTH), tracks, arcs, vias, zone fills and board drawings on copper with a net, each with its net and copper layers, in a uniform grid that
//! is updated item by item while the board is edited.
//!
//! Distances are between true shapes: a track is its centre line (arcs tessellated with the board's
//! tolerance, chords inside the arc) swept by half its width, a via or round pad a disc, other pads their
//! outline polygon (`pad_outline`), a fill KiCad's filled polygon (one ring, holes joined by cuts).

use std::collections::{HashMap, HashSet};

use metaclaw_kicad::Document;

use crate::geom::{BBox, Pt, arc_points, circle_points, dist_to_segment};
use crate::layers::LayerSet;
use crate::model::{Board, ItemKind, ItemRef, NetIdx, PadKind, PadShape, Shape};
use crate::shapes::{PadOutline, pad_outline};

/// Two shapes closer than this (mm) touch.
pub const TOUCH: f64 = 1e-6;

/// A ring with its edges sorted into horizontal bands: the inside test and the near-edge queries look at
/// the edges around the query's y only (fills have up to tens of thousands of points).
#[derive(Clone, Debug)]
pub struct RingIndex {
    pub pts: Vec<Pt>,
    pub bbox: BBox,
    band: f64,
    starts: Vec<u32>,
    edges: Vec<u32>,
}

impl RingIndex {
    pub fn new(pts: Vec<Pt>) -> RingIndex {
        let n = pts.len();
        let bbox = BBox::of_points(&pts);
        let bands = (n / 8).clamp(1, 2048);
        let band = (bbox.height() / bands as f64).max(1e-9);
        let index = |y: f64| (((y - bbox.min.y) / band).floor().max(0.0) as usize).min(bands - 1);
        let mut counts = vec![0u32; bands + 1];
        for i in 0..n {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            for k in index(a.y.min(b.y))..=index(a.y.max(b.y)) {
                counts[k + 1] += 1;
            }
        }
        for k in 0..bands {
            counts[k + 1] += counts[k];
        }
        let mut fill = counts.clone();
        let mut edges = vec![0u32; counts[bands] as usize];
        for i in 0..n {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            for k in index(a.y.min(b.y))..=index(a.y.max(b.y)) {
                edges[fill[k] as usize] = i as u32;
                fill[k] += 1;
            }
        }
        RingIndex {
            pts,
            bbox,
            band,
            starts: counts,
            edges,
        }
    }

    fn bands(&self, y0: f64, y1: f64) -> std::ops::Range<usize> {
        let nb = self.starts.len() - 1;
        let k = |y: f64| ((y - self.bbox.min.y) / self.band).floor();
        let (a, b) = (k(y0), k(y1));
        if b < 0.0 || a >= nb as f64 || self.pts.len() < 2 {
            return 0..0;
        }
        (a.max(0.0) as usize)..((b as usize).min(nb - 1) + 1)
    }

    fn edge(&self, i: u32) -> (Pt, Pt) {
        let i = i as usize;
        (self.pts[i], self.pts[(i + 1) % self.pts.len()])
    }

    /// Even-odd inside test.
    pub fn contains(&self, p: Pt) -> bool {
        if !self.bbox.contains(p) || self.pts.len() < 3 {
            return false;
        }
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

    /// Every edge whose box meets `q` (an edge may come more than once).
    pub fn edges_in(&self, q: &BBox, mut f: impl FnMut(Pt, Pt)) {
        if !self.bbox.intersects(q) {
            return;
        }
        let r = self.bands(q.min.y, q.max.y);
        if r.is_empty() {
            return;
        }
        let one_band = r.len() == 1;
        let mut seen: HashSet<u32> = HashSet::new();
        for &e in &self.edges[self.starts[r.start] as usize..self.starts[r.end] as usize] {
            let (a, b) = self.edge(e);
            if a.x.max(b.x) < q.min.x
                || a.x.min(b.x) > q.max.x
                || a.y.max(b.y) < q.min.y
                || a.y.min(b.y) > q.max.y
            {
                continue;
            }
            if one_band || seen.insert(e) {
                f(a, b);
            }
        }
    }

    /// Distance from `p` to the ring's boundary when it is within `limit`, otherwise infinity.
    pub fn boundary_dist(&self, p: Pt, limit: f64) -> f64 {
        let mut d = f64::INFINITY;
        self.edges_in(&BBox::around(p, limit), |a, b| {
            d = d.min(dist_to_segment(p, a, b))
        });
        d
    }
}

/// The geometry of one piece of copper.
#[derive(Clone, Debug)]
pub enum CuGeom {
    /// A disc of radius `r` swept along a polyline: one point is a disc (via, round pad), two a track
    /// segment, more an arc track.
    Round { pts: Vec<Pt>, r: f64 },
    /// Polygons (a pad outline), each one outer ring, grown by `r` (a rounded rectangle is its inner
    /// rectangle grown by the corner radius, exactly).
    Polys { rings: Vec<Vec<Pt>>, r: f64 },
    /// A zone fill.
    Fill(Box<RingIndex>),
}

/// One piece of copper.
#[derive(Clone, Debug)]
pub struct CuItem {
    pub item: ItemRef,
    /// For a fill: its index in `Zone::fills`.
    pub fill: Option<u16>,
    pub net: NetIdx,
    pub layers: LayerSet,
    pub geom: CuGeom,
    pub bbox: BBox,
}

impl CuItem {
    pub fn is_fill(&self) -> bool {
        self.fill.is_some()
    }

    /// Points where ratsnest lines start: pad shape centre, via centre, track ends, some fill vertices.
    pub fn anchors(&self) -> Vec<Pt> {
        match &self.geom {
            CuGeom::Round { pts, .. } => {
                if pts.len() <= 2 {
                    pts.clone()
                } else {
                    vec![pts[0], pts[pts.len() - 1]]
                }
            }
            CuGeom::Polys { .. } => vec![self.bbox.center()],
            CuGeom::Fill(r) => {
                let step = (r.pts.len() / 64).max(1);
                r.pts.iter().step_by(step).copied().collect()
            }
        }
    }

    /// Whether the copper covers the point (within `TOUCH`).
    pub fn covers(&self, p: Pt) -> bool {
        if !self.bbox.inflate(TOUCH).contains(p) {
            return false;
        }
        match &self.geom {
            CuGeom::Round { pts, r } => chain_dist(pts, p) <= r + TOUCH,
            CuGeom::Polys { rings, r } => rings
                .iter()
                .any(|ring| point_in(ring, p) || ring_boundary_dist(ring, p) <= r + TOUCH),
            CuGeom::Fill(ring) => ring.contains(p) || ring.boundary_dist(p, TOUCH) <= TOUCH,
        }
    }
}

fn point_in(ring: &[Pt], p: Pt) -> bool {
    crate::geom::point_in_ring(p, ring)
}

fn chain_dist(pts: &[Pt], p: Pt) -> f64 {
    if pts.len() == 1 {
        return p.dist(pts[0]);
    }
    pts.windows(2)
        .map(|w| dist_to_segment(p, w[0], w[1]))
        .fold(f64::INFINITY, f64::min)
}

fn ring_boundary_dist(ring: &[Pt], p: Pt) -> f64 {
    crate::geom::dist_to_polyline(p, ring, true)
}

fn cross(o: Pt, a: Pt, b: Pt) -> f64 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

fn on_segment(p: Pt, a: Pt, b: Pt) -> bool {
    p.x >= a.x.min(b.x) - 1e-12
        && p.x <= a.x.max(b.x) + 1e-12
        && p.y >= a.y.min(b.y) - 1e-12
        && p.y <= a.y.max(b.y) + 1e-12
}

fn closest_on_segment(p: Pt, a: Pt, b: Pt) -> Pt {
    let d = b.minus(a);
    let l2 = d.x * d.x + d.y * d.y;
    if l2 == 0.0 {
        return a;
    }
    let t = (((p.x - a.x) * d.x + (p.y - a.y) * d.y) / l2).clamp(0.0, 1.0);
    Pt::new(a.x + t * d.x, a.y + t * d.y)
}

/// Distance between segments a0-a1 and b0-b1 with the nearest points (0 when they cross).
pub fn seg_seg(a0: Pt, a1: Pt, b0: Pt, b1: Pt) -> (f64, Pt, Pt) {
    let (d1, d2) = (cross(b0, b1, a0), cross(b0, b1, a1));
    let (d3, d4) = (cross(a0, a1, b0), cross(a0, a1, b1));
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        // Proper crossing.
        let t = d1 / (d1 - d2);
        let p = Pt::new(a0.x + t * (a1.x - a0.x), a0.y + t * (a1.y - a0.y));
        return (0.0, p, p);
    }
    let mut best = (f64::INFINITY, a0, b0);
    for (p, a, b, first) in [
        (a0, b0, b1, true),
        (a1, b0, b1, true),
        (b0, a0, a1, false),
        (b1, a0, a1, false),
    ] {
        let q = closest_on_segment(p, a, b);
        let d = p.dist(q);
        if d < best.0 {
            best = if first { (d, p, q) } else { (d, q, p) };
        }
    }
    // Collinear touching counts as 0 through the point distances above.
    if d1 == 0.0 && on_segment(a0, b0, b1) {
        best = (0.0, a0, a0);
    }
    best
}

fn segments(pts: &[Pt]) -> impl Iterator<Item = (Pt, Pt)> + '_ {
    let single = (pts.len() == 1).then(|| (pts[0], pts[0]));
    single
        .into_iter()
        .chain(pts.windows(2).map(|w| (w[0], w[1])))
}

fn ring_edges(ring: &[Pt]) -> impl Iterator<Item = (Pt, Pt)> + '_ {
    let n = ring.len();
    (0..n).map(move |i| (ring[i], ring[(i + 1) % n]))
}

/// The gap between two pieces of copper: 0 when they overlap or touch, otherwise the distance between
/// them, with the middle of the nearest points. A result larger than `limit` may be reported as
/// infinity (pieces of a fill farther than `limit` are not looked at).
pub fn gap(a: &CuItem, b: &CuItem, limit: f64) -> (f64, Pt) {
    let (d, p) = signed_gap(a, b, limit);
    (d.max(0.0), p)
}

/// As `gap`, but negative when the pieces overlap: minus the depth by which a track or via (a round
/// piece) reaches into the other piece. Two pieces without a round one give 0 for any overlap.
pub(crate) fn signed_gap(a: &CuItem, b: &CuItem, limit: f64) -> (f64, Pt) {
    let lim = limit.max(0.0) + TOUCH;
    if !a.bbox.inflate(lim).intersects(&b.bbox) {
        return (f64::INFINITY, a.bbox.center());
    }
    let mid = |p: Pt, q: Pt| p.plus(q).scale(0.5);
    let mut best = (f64::INFINITY, a.bbox.center());
    let mut consider = |d: f64, p: Pt, q: Pt| {
        if d < best.0 {
            best = (d, mid(p, q));
        }
    };
    match (&a.geom, &b.geom) {
        (CuGeom::Round { pts: pa, r: ra }, CuGeom::Round { pts: pb, r: rb }) => {
            for (a0, a1) in segments(pa) {
                for (b0, b1) in segments(pb) {
                    let (d, p, q) = seg_seg(a0, a1, b0, b1);
                    consider(d - ra - rb, p, q);
                }
            }
        }
        (CuGeom::Round { pts, r }, CuGeom::Polys { rings, r: rp })
        | (CuGeom::Polys { rings, r: rp }, CuGeom::Round { pts, r }) => {
            let r = &(r + rp);
            for ring in rings {
                if let Some(&p) = pts.iter().find(|&&p| point_in(ring, p)) {
                    consider(-r, p, p);
                    continue;
                }
                for (a0, a1) in segments(pts) {
                    for (b0, b1) in ring_edges(ring) {
                        let (d, p, q) = seg_seg(a0, a1, b0, b1);
                        consider(d - r, p, q);
                    }
                }
            }
        }
        (CuGeom::Polys { rings: ra, r: r1 }, CuGeom::Polys { rings: rb, r: r2 }) => {
            let rr = r1 + r2;
            let mut consider = |d: f64, p: Pt, q: Pt| consider(d - rr, p, q);
            for x in ra {
                for y in rb {
                    if let Some(&p) = x.iter().find(|&&p| point_in(y, p)) {
                        consider(0.0, p, p);
                        continue;
                    }
                    if let Some(&p) = y.iter().find(|&&p| point_in(x, p)) {
                        consider(0.0, p, p);
                        continue;
                    }
                    for (a0, a1) in ring_edges(x) {
                        for (b0, b1) in ring_edges(y) {
                            let (d, p, q) = seg_seg(a0, a1, b0, b1);
                            consider(d, p, q);
                        }
                    }
                }
            }
        }
        (CuGeom::Round { pts, r }, CuGeom::Fill(f))
        | (CuGeom::Fill(f), CuGeom::Round { pts, r }) => {
            if let Some(&p) = pts.iter().find(|&&p| f.contains(p)) {
                consider(-r, p, p);
            } else {
                for (a0, a1) in segments(pts) {
                    let q = BBox::of_points(&[a0, a1]).inflate(r + lim);
                    f.edges_in(&q, |b0, b1| {
                        let (d, p, q) = seg_seg(a0, a1, b0, b1);
                        consider(d - r, p, q);
                    });
                }
            }
        }
        (CuGeom::Polys { rings, r: rp }, CuGeom::Fill(f))
        | (CuGeom::Fill(f), CuGeom::Polys { rings, r: rp }) => {
            let rp = *rp;
            let lim = lim + rp;
            let mut consider = |d: f64, p: Pt, q: Pt| consider(d - rp, p, q);
            for ring in rings {
                if let Some(&p) = ring.iter().find(|&&p| f.contains(p)) {
                    consider(0.0, p, p);
                    continue;
                }
                let q = BBox::of_points(ring).inflate(lim);
                let mut inside = None;
                f.edges_in(&q, |b0, _| {
                    if inside.is_none() && point_in(ring, b0) {
                        inside = Some(b0);
                    }
                });
                if let Some(p) = inside {
                    consider(0.0, p, p);
                    continue;
                }
                for (a0, a1) in ring_edges(ring) {
                    let q = BBox::of_points(&[a0, a1]).inflate(lim);
                    f.edges_in(&q, |b0, b1| {
                        let (d, p, q) = seg_seg(a0, a1, b0, b1);
                        consider(d, p, q);
                    });
                }
            }
        }
        (CuGeom::Fill(fa), CuGeom::Fill(fb)) => {
            if let Some(&p) = fa.pts.first().filter(|&&p| fb.contains(p)) {
                consider(0.0, p, p);
            } else if let Some(&p) = fb.pts.first().filter(|&&p| fa.contains(p)) {
                consider(0.0, p, p);
            } else {
                let mut q = fa.bbox.inflate(lim);
                let ob = fb.bbox.inflate(lim);
                q = BBox {
                    min: Pt::new(q.min.x.max(ob.min.x), q.min.y.max(ob.min.y)),
                    max: Pt::new(q.max.x.min(ob.max.x), q.max.y.min(ob.max.y)),
                };
                fa.edges_in(&q, |a0, a1| {
                    if best.0 <= 0.0 {
                        return;
                    }
                    if fb.contains(a0) {
                        best = (0.0, a0);
                        return;
                    }
                    let e = BBox::of_points(&[a0, a1]).inflate(lim);
                    fb.edges_in(&e, |b0, b1| {
                        let (d, p, q) = seg_seg(a0, a1, b0, b1);
                        if d < best.0 {
                            best = (d, p.plus(q).scale(0.5));
                        }
                    });
                });
            }
        }
    }
    best
}

/// A uniform grid over boxes, by id, with a list for boxes spanning many cells.
#[derive(Clone, Debug, Default)]
struct Grid {
    cell: f64,
    cells: HashMap<(i32, i32), Vec<u32>>,
    spans: HashMap<u32, (i32, i32, i32, i32)>,
    large: HashSet<u32>,
}

const LARGE_CELLS: i64 = 256;

impl Grid {
    fn new(cell: f64) -> Grid {
        Grid {
            cell,
            ..Grid::default()
        }
    }

    fn span(&self, b: &BBox) -> (i32, i32, i32, i32) {
        let c = |v: f64| (v / self.cell).floor().clamp(-1e9, 1e9) as i32;
        (c(b.min.x), c(b.min.y), c(b.max.x), c(b.max.y))
    }

    fn insert(&mut self, id: u32, b: &BBox) {
        let s = self.span(b);
        let n = (s.2 - s.0 + 1) as i64 * (s.3 - s.1 + 1) as i64;
        if n > LARGE_CELLS {
            self.large.insert(id);
            return;
        }
        for x in s.0..=s.2 {
            for y in s.1..=s.3 {
                self.cells.entry((x, y)).or_default().push(id);
            }
        }
        self.spans.insert(id, s);
    }

    fn remove(&mut self, id: u32) {
        if self.large.remove(&id) {
            return;
        }
        if let Some(s) = self.spans.remove(&id) {
            for x in s.0..=s.2 {
                for y in s.1..=s.3 {
                    if let Some(v) = self.cells.get_mut(&(x, y)) {
                        if let Some(k) = v.iter().position(|&i| i == id) {
                            v.swap_remove(k);
                        }
                        if v.is_empty() {
                            self.cells.remove(&(x, y));
                        }
                    }
                }
            }
        }
    }

    /// Ids whose cells meet the box (each once), large ones included.
    fn query(&self, b: &BBox, out: &mut Vec<u32>) {
        out.clear();
        out.extend(self.large.iter().copied());
        let s = self.span(b);
        let n = (s.2 - s.0 + 1) as i64 * (s.3 - s.1 + 1) as i64;
        if n > 4 * LARGE_CELLS {
            out.extend(self.spans.keys().copied());
            return;
        }
        let first = out.len();
        for x in s.0..=s.2 {
            for y in s.1..=s.3 {
                if let Some(v) = self.cells.get(&(x, y)) {
                    out.extend_from_slice(v);
                }
            }
        }
        out[first..].sort_unstable();
        let mut w = first;
        for r in first..out.len() {
            if r == first || out[r] != out[w - 1] {
                out[w] = out[r];
                w += 1;
            }
        }
        out.truncate(w);
    }
}

/// The copper of a board, kept up to date item by item.
#[derive(Clone, Debug, Default)]
pub struct Copper {
    items: Vec<Option<CuItem>>,
    free: Vec<u32>,
    of_item: HashMap<ItemRef, Vec<u32>>,
    by_net: HashMap<NetIdx, HashSet<u32>>,
    grid: Grid,
}

/// The copper pieces one item contributes (nothing for items that are not copper).
pub fn copper_of(board: &Board, doc: &Document, r: ItemRef) -> Vec<CuItem> {
    let i = r.index as usize;
    let copper = board.layers.copper_set();
    let tol = board.tolerance;
    let mut out = Vec::new();
    match r.kind {
        ItemKind::Track => {
            let t = &board.tracks[i];
            let pts = match t.mid {
                Some(m) => arc_points(t.start, m, t.end, tol),
                None => vec![t.start, t.end],
            };
            let half = t.width / 2.0;
            let bbox = BBox::of_points(&pts).inflate(half);
            out.push(CuItem {
                item: r,
                fill: None,
                net: t.net,
                layers: LayerSet::single(t.layer),
                geom: CuGeom::Round { pts, r: half },
                bbox,
            });
        }
        ItemKind::Via => {
            let v = &board.vias[i];
            out.push(CuItem {
                item: r,
                fill: None,
                net: v.net,
                layers: LayerSet(v.span.0 & copper.0),
                geom: CuGeom::Round {
                    pts: vec![v.at],
                    r: v.size / 2.0,
                },
                bbox: BBox::around(v.at, v.size / 2.0),
            });
        }
        ItemKind::Pad => {
            let p = &board.pads[i];
            let layers = LayerSet(p.layers.0 & copper.0);
            if p.kind == PadKind::NpThruHole || layers.is_empty() {
                return out;
            }
            let to_board = |q: Pt| q.plus(p.offset).rotated(p.angle).plus(p.pos);
            let (w, h) = p.size;
            let exact = match p.shape {
                // A rounded rectangle without chamfers: its inner rectangle grown by the corner radius.
                PadShape::RoundRect if p.chamfer == 0 || p.chamfer_ratio.unwrap_or(0.0) == 0.0 => {
                    let rr = crate::geom::clamp_safe(
                        p.roundrect_rratio.unwrap_or(0.25) * w.min(h),
                        0.0,
                        w.min(h) / 2.0,
                    );
                    let (a, c) = (w / 2.0 - rr, h / 2.0 - rr);
                    let ring: Vec<Pt> = [
                        Pt::new(-a, -c),
                        Pt::new(a, -c),
                        Pt::new(a, c),
                        Pt::new(-a, c),
                    ]
                    .iter()
                    .map(|&q| to_board(q))
                    .collect();
                    let bb = BBox::of_points(&ring).inflate(rr);
                    Some((
                        CuGeom::Polys {
                            rings: vec![ring],
                            r: rr,
                        },
                        bb,
                    ))
                }
                // An oval: a capsule.
                PadShape::Oval if (w - h).abs() > 1e-12 => {
                    let d = (w - h).abs() / 2.0;
                    let (a, b) = if w > h {
                        (Pt::new(-d, 0.0), Pt::new(d, 0.0))
                    } else {
                        (Pt::new(0.0, -d), Pt::new(0.0, d))
                    };
                    let pts = vec![to_board(a), to_board(b)];
                    let rr = w.min(h) / 2.0;
                    let bb = BBox::of_points(&pts).inflate(rr);
                    Some((CuGeom::Round { pts, r: rr }, bb))
                }
                _ => None,
            };
            let (geom, bbox) = match exact {
                Some(x) => x,
                None => match pad_outline(p, tol) {
                    PadOutline::Circle { center, radius } => (
                        CuGeom::Round {
                            pts: vec![center],
                            r: radius,
                        },
                        BBox::around(center, radius),
                    ),
                    PadOutline::Areas(areas) => {
                        let rings: Vec<Vec<Pt>> = areas
                            .into_iter()
                            .map(|a| a.outer)
                            .filter(|r| r.len() >= 3)
                            .collect();
                        let mut b = BBox::empty();
                        for ring in &rings {
                            b.union(&BBox::of_points(ring));
                        }
                        (CuGeom::Polys { rings, r: 0.0 }, b)
                    }
                },
            };
            if bbox.is_empty() {
                return out;
            }
            out.push(CuItem {
                item: r,
                fill: None,
                net: p.net,
                layers,
                geom,
                bbox,
            });
        }
        ItemKind::Zone => {
            let z = &board.zones[i];
            if z.keepout.is_some() {
                return out;
            }
            for (k, f) in z.fills.iter().enumerate() {
                if !copper.contains(f.layer) {
                    continue;
                }
                let pts = crate::sx::polyline(doc, f.pts, tol);
                if pts.len() < 3 {
                    continue;
                }
                let ring = RingIndex::new(pts);
                let bbox = ring.bbox;
                out.push(CuItem {
                    item: r,
                    fill: Some(k as u16),
                    net: z.net,
                    layers: LayerSet::single(f.layer),
                    geom: CuGeom::Fill(Box::new(ring)),
                    bbox,
                });
            }
        }
        // A board drawing on a copper layer with a net (KiCad 9+: `gr_rect`, `gr_line`, ... with `(net
        // n)`) is connected copper in KiCad: its stroke, and for a filled shape its inside too. Drawings
        // without a net and footprint drawings are not.
        ItemKind::Graphic => {
            let g = &board.graphics[i];
            if g.owner.is_some() || g.net == 0 || !copper.contains(g.layer) {
                return out;
            }
            if let Some((geom, bbox)) = graphic_copper(&g.shape, g.width / 2.0, g.fill, tol) {
                out.push(CuItem {
                    item: r,
                    fill: None,
                    net: g.net,
                    layers: LayerSet::single(g.layer),
                    geom,
                    bbox,
                });
            }
        }
        _ => {}
    }
    out
}

/// The copper of a drawing: its outline swept by half the stroke width; a filled closed shape is its
/// polygon grown by half the stroke width.
fn graphic_copper(shape: &Shape, half: f64, fill: bool, tol: f64) -> Option<(CuGeom, BBox)> {
    let round = |pts: Vec<Pt>, r: f64| {
        let bbox = BBox::of_points(&pts).inflate(r);
        (CuGeom::Round { pts, r }, bbox)
    };
    let closed = |mut ring: Vec<Pt>| -> Option<(CuGeom, BBox)> {
        if ring.len() < 2 {
            return None;
        }
        if fill && ring.len() >= 3 {
            let bbox = BBox::of_points(&ring).inflate(half);
            return Some((
                CuGeom::Polys {
                    rings: vec![ring],
                    r: half,
                },
                bbox,
            ));
        }
        ring.push(ring[0]);
        Some(round(ring, half))
    };
    match shape {
        Shape::Line { a, b } => Some(round(vec![*a, *b], half)),
        Shape::Arc { start, mid, end } => Some(round(arc_points(*start, *mid, *end, tol), half)),
        Shape::Bezier {
            points: [p0, p1, p2, p3],
        } => {
            let pts = (0..=32)
                .map(|k| {
                    let t = k as f64 / 32.0;
                    let u = 1.0 - t;
                    let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
                    Pt::new(
                        a * p0.x + b * p1.x + c * p2.x + d * p3.x,
                        a * p0.y + b * p1.y + c * p2.y + d * p3.y,
                    )
                })
                .collect();
            Some(round(pts, half))
        }
        Shape::Circle { center, radius } => {
            if fill {
                Some(round(vec![*center], radius + half))
            } else {
                closed(circle_points(*center, *radius, tol))
            }
        }
        Shape::Rect { a, b } => closed(vec![
            Pt::new(a.x, a.y),
            Pt::new(b.x, a.y),
            Pt::new(b.x, b.y),
            Pt::new(a.x, b.y),
        ]),
        Shape::Poly { points } => closed(points.clone()),
    }
}

/// Kinds that can hold copper.
pub(crate) fn is_copper_kind(k: ItemKind) -> bool {
    matches!(
        k,
        ItemKind::Track | ItemKind::Via | ItemKind::Pad | ItemKind::Zone | ItemKind::Graphic
    )
}

impl Copper {
    pub fn build(board: &Board, doc: &Document) -> Copper {
        let mut c = Copper {
            grid: Grid::new(1.0),
            ..Copper::default()
        };
        for kind in [
            ItemKind::Pad,
            ItemKind::Track,
            ItemKind::Via,
            ItemKind::Zone,
            ItemKind::Graphic,
        ] {
            for i in 0..board.len_of(kind) {
                let r = ItemRef {
                    kind,
                    index: i as u32,
                };
                if board.is_live(r) {
                    for cu in copper_of(board, doc, r) {
                        c.add(cu);
                    }
                }
            }
        }
        c
    }

    fn add(&mut self, cu: CuItem) -> u32 {
        let id = match self.free.pop() {
            Some(id) => id,
            None => {
                self.items.push(None);
                (self.items.len() - 1) as u32
            }
        };
        self.grid.insert(id, &cu.bbox);
        self.of_item.entry(cu.item).or_default().push(id);
        self.by_net.entry(cu.net).or_default().insert(id);
        self.items[id as usize] = Some(cu);
        id
    }

    /// Remove an item's copper; returns the nets it had.
    fn remove_item(&mut self, r: ItemRef) -> Vec<NetIdx> {
        let mut nets = Vec::new();
        for id in self.of_item.remove(&r).unwrap_or_default() {
            self.grid.remove(id);
            if let Some(cu) = self.items[id as usize].take() {
                if let Some(s) = self.by_net.get_mut(&cu.net) {
                    s.remove(&id);
                }
                nets.push(cu.net);
            }
            self.free.push(id);
        }
        nets
    }

    /// Bring the copper up to date for changed, added or removed items; returns every net that lost or
    /// gained copper.
    pub fn update(&mut self, board: &Board, doc: &Document, items: &[ItemRef]) -> Vec<NetIdx> {
        let mut nets: Vec<NetIdx> = Vec::new();
        for &r in items {
            if !is_copper_kind(r.kind) {
                continue;
            }
            nets.extend(self.remove_item(r));
            if board.is_live(r) {
                for cu in copper_of(board, doc, r) {
                    nets.push(cu.net);
                    self.add(cu);
                }
            }
        }
        nets.sort_unstable();
        nets.dedup();
        nets
    }

    pub fn get(&self, id: u32) -> Option<&CuItem> {
        self.items.get(id as usize).and_then(|c| c.as_ref())
    }

    /// The copper ids of an item.
    pub fn of_item(&self, r: ItemRef) -> &[u32] {
        self.of_item.get(&r).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Copper ids of a net (unordered).
    pub fn net_ids(&self, net: NetIdx) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .by_net
            .get(&net)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        v.sort_unstable();
        v
    }

    pub fn nets(&self) -> Vec<NetIdx> {
        let mut v: Vec<NetIdx> = self
            .by_net
            .iter()
            .filter(|(_, s)| !s.is_empty())
            .map(|(&n, _)| n)
            .collect();
        v.sort_unstable();
        v
    }

    /// Copper whose box meets `b` on one of `layers`.
    pub fn query(&self, b: &BBox, layers: LayerSet, mut f: impl FnMut(u32, &CuItem)) {
        let mut ids = Vec::new();
        self.grid.query(b, &mut ids);
        for id in ids {
            if let Some(cu) = self.get(id)
                && cu.layers.intersects(layers)
                && cu.bbox.intersects(b)
            {
                f(id, cu);
            }
        }
    }

    /// Every live copper piece.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &CuItem)> {
        self.items
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.as_ref().map(|c| (i as u32, c)))
    }

    pub fn len(&self) -> usize {
        self.items.iter().filter(|c| c.is_some()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(pts: Vec<Pt>, r: f64) -> CuItem {
        let bbox = BBox::of_points(&pts).inflate(r);
        CuItem {
            item: ItemRef {
                kind: ItemKind::Track,
                index: 0,
            },
            fill: None,
            net: 1,
            layers: LayerSet::single(0),
            geom: CuGeom::Round { pts, r },
            bbox,
        }
    }

    #[test]
    fn gaps() {
        let a = round(vec![Pt::new(0.0, 0.0), Pt::new(10.0, 0.0)], 0.1);
        let b = round(vec![Pt::new(0.0, 0.5), Pt::new(10.0, 0.5)], 0.1);
        assert!((gap(&a, &b, 1.0).0 - 0.3).abs() < 1e-12);
        let c = round(vec![Pt::new(5.0, -1.0), Pt::new(5.0, 1.0)], 0.1);
        assert_eq!(gap(&a, &c, 1.0).0, 0.0);
        let square = vec![
            Pt::new(2.0, 2.0),
            Pt::new(4.0, 2.0),
            Pt::new(4.0, 4.0),
            Pt::new(2.0, 4.0),
        ];
        let fill = CuItem {
            fill: Some(0),
            bbox: BBox::of_points(&square),
            geom: CuGeom::Fill(Box::new(RingIndex::new(square.clone()))),
            ..a.clone()
        };
        let pad = CuItem {
            bbox: BBox::of_points(&square),
            geom: CuGeom::Polys {
                rings: vec![square],
                r: 0.0,
            },
            ..a.clone()
        };
        assert!((gap(&a, &fill, 5.0).0 - 1.9).abs() < 1e-12);
        assert!((gap(&a, &pad, 5.0).0 - 1.9).abs() < 1e-12);
        let via = round(vec![Pt::new(3.0, 3.0)], 0.2);
        assert_eq!(gap(&via, &fill, 1.0).0, 0.0);
        assert_eq!(gap(&via, &pad, 1.0).0, 0.0);
        assert!(fill.covers(Pt::new(2.0, 3.0)));
        assert!(!fill.covers(Pt::new(1.9, 3.0)));
        let (d, p, q) = seg_seg(
            Pt::new(0.0, 0.0),
            Pt::new(1.0, 0.0),
            Pt::new(2.0, 0.0),
            Pt::new(3.0, 0.0),
        );
        assert!((d - 1.0).abs() < 1e-12 && p == Pt::new(1.0, 0.0) && q == Pt::new(2.0, 0.0));
    }

    #[test]
    fn ring_index_matches_brute_force() {
        let mut pts = Vec::new();
        for k in 0..400 {
            let t = k as f64 / 400.0 * std::f64::consts::TAU;
            let r = 5.0 + (7.0 * t).sin();
            pts.push(Pt::new(r * t.cos(), r * t.sin()));
        }
        let ri = RingIndex::new(pts.clone());
        for i in 0..50 {
            for j in 0..50 {
                let p = Pt::new(-7.0 + i as f64 * 0.28, -7.0 + j as f64 * 0.28);
                assert_eq!(ri.contains(p), point_in(&pts, p), "{p:?}");
                let d = ring_boundary_dist(&pts, p);
                let near = ri.boundary_dist(p, 0.5);
                if d <= 0.5 {
                    assert!((near - d).abs() < 1e-12);
                } else {
                    assert!(near > 0.5);
                }
            }
        }
    }
}
