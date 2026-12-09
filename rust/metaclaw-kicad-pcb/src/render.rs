//! Render geometry per layer as flat numeric buffers a WebGL view takes without further parsing (they
//! cross the WebAssembly boundary as typed arrays). Coordinates are f32 millimetres in the board frame;
//! item numbers are `Board::item_id` (u32, kept out of the f32 buffers because f32 holds integers exactly
//! only up to 2^24).

use metaclaw_kicad::{Document, POINT_ARC};

use crate::earcut::earcut;
use crate::geom::{BBox, Pt, arc_points};
use crate::layers::LayerIdx;
use crate::model::{Board, FillRef, ItemKind, ItemRef, PadKind, TextKind};
use crate::shapes::{Area, PadOutline, pad_outline, shape_areas, shape_polyline};

/// Triangles with their vertices: `positions` x y pairs, `indices` three per triangle into `positions`,
/// `runs` triples (item, first index, index count): each item's triangles are one run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub positions: Vec<f32>,
    pub indices: Vec<u32>,
    pub runs: Vec<u32>,
}

impl Mesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Triangulate an area (rings with holes) into the mesh; returns the triangles' area.
    pub fn add_area(&mut self, area: &Area, item: u32) -> f64 {
        if area.outer.len() < 3 {
            return 0.0;
        }
        let mut coords: Vec<f64> = Vec::with_capacity(
            2 * (area.outer.len() + area.holes.iter().map(Vec::len).sum::<usize>()),
        );
        let mut holes = Vec::new();
        for p in &area.outer {
            coords.extend([p.x, p.y]);
        }
        for h in &area.holes {
            if h.len() >= 3 {
                holes.push(coords.len() / 2);
                for p in h {
                    coords.extend([p.x, p.y]);
                }
            }
        }
        self.add_coords(&coords, &holes, item)
    }

    /// Triangulate flat coordinates (outer ring, then holes starting at the vertex indices `holes`).
    pub fn add_coords(&mut self, coords: &[f64], holes: &[usize], item: u32) -> f64 {
        let tri = earcut(coords, holes);
        if tri.is_empty() {
            return 0.0;
        }
        let base = (self.positions.len() / 2) as u32;
        self.positions.extend(coords.iter().map(|&v| v as f32));
        let first = self.indices.len() as u32;
        let mut a = 0.0;
        for t in tri.chunks(3) {
            a += crate::earcut::triangle_area(coords, t[0], t[1], t[2]).abs();
        }
        self.indices.extend(tri.iter().map(|&i| i + base));
        self.runs.extend([item, first, tri.len() as u32]);
        a
    }
}

/// Polylines: `coords` x y pairs, line k has the points `starts[k]..starts[k+1]` (`starts` has one entry
/// more than there are lines), its stroke width `widths[k]` (0 = hairline), `closed[k]` 1 when the last
/// point joins the first, and `items[k]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Polylines {
    pub coords: Vec<f32>,
    pub starts: Vec<u32>,
    pub widths: Vec<f32>,
    pub closed: Vec<u8>,
    pub items: Vec<u32>,
}

impl Polylines {
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn push(&mut self, pts: &[Pt], width: f64, closed: bool, item: u32) {
        if pts.len() < 2 {
            return;
        }
        if self.starts.is_empty() {
            self.starts.push(0);
        }
        for p in pts {
            self.coords.extend([p.x as f32, p.y as f32]);
        }
        self.starts.push((self.coords.len() / 2) as u32);
        self.widths.push(width as f32);
        self.closed.push(closed as u8);
        self.items.push(item);
    }
}

/// Text for the view to draw: the string and its placement (no glyphs are generated here; KiCad's
/// stroke font is the view's business). Justify bits: 1 left, 2 right, 4 top, 8 bottom, 16 mirrored.
#[derive(Clone, Debug, PartialEq)]
pub struct TextRun {
    pub item: u32,
    /// With `${REFERENCE}` and `${VALUE}` of footprint texts replaced.
    pub text: String,
    pub x: f32,
    pub y: f32,
    pub angle: f32,
    pub width: f32,
    pub height: f32,
    pub thickness: f32,
    pub justify: u8,
    pub bold: bool,
    pub italic: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerGeometry {
    pub layer: LayerIdx,
    pub name: String,
    pub copper: bool,
    /// Tracks and track arcs (tessellated): x1 y1 x2 y2 width per segment.
    pub segments: Vec<f32>,
    pub segment_items: Vec<u32>,
    /// Vias and round pads: x y radius.
    pub circles: Vec<f32>,
    pub circle_items: Vec<u32>,
    /// Pads (true shapes) and filled graphics, triangulated.
    pub shapes: Mesh,
    /// Zone fills, triangulated.
    pub zones: Mesh,
    /// Graphic strokes (lines, arcs, circles, rectangles, polygon edges, Bezier curves).
    pub lines: Polylines,
    /// Zone and keep-out outlines on this layer.
    pub zone_outlines: Polylines,
    /// Rule areas (keep-outs): each area's outline and its 45-degree hatch, hairlines. A rule area is a design
    /// rule, not a physical object: the 2D view draws this class whatever the fill display, a 3D view leaves it out.
    pub keepouts: Polylines,
    pub texts: Vec<TextRun>,
}

impl LayerGeometry {
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
            && self.circles.is_empty()
            && self.shapes.indices.is_empty()
            && self.zones.indices.is_empty()
            && self.lines.is_empty()
            && self.zone_outlines.is_empty()
            && self.keepouts.is_empty()
            && self.texts.is_empty()
    }
}

/// Holes: x y width height angle per hole (round holes have width == height); `plated[k]` 1 for plated.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drills {
    pub holes: Vec<f32>,
    pub items: Vec<u32>,
    pub plated: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RenderStats {
    pub segments: usize,
    pub circles: usize,
    pub shape_triangles: usize,
    pub zone_triangles: usize,
    pub fill_points: usize,
    pub polylines: usize,
    pub texts: usize,
    pub holes: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RenderGeometry {
    /// One entry per layer of `Board::layers`, in that order (empty layers included).
    pub layers: Vec<LayerGeometry>,
    pub drills: Drills,
    /// The board outline (closed rings) and any open Edge.Cuts chains.
    pub outline: Polylines,
    /// min x, min y, max x, max y of everything drawn.
    pub bbox: [f64; 4],
    pub stats: RenderStats,
}

fn justify_bits(words: &[String]) -> u8 {
    let mut b = 0;
    for w in words {
        b |= match w.as_str() {
            "left" => 1,
            "right" => 2,
            "top" => 4,
            "bottom" => 8,
            "mirror" => 16,
            _ => 0,
        };
    }
    b
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderOptions {
    /// Triangulate zone fills (most of the time on boards with large pours; a view can draw the rest first
    /// and add each layer's fills with `zone_fill_mesh`).
    pub zone_fills: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions { zone_fills: true }
    }
}

/// Where emitted geometry goes: the layers of a whole `RenderGeometry`, or the few layers of one item.
pub(crate) trait Sink {
    fn layer(&mut self, l: LayerIdx) -> &mut LayerGeometry;
    fn drills(&mut self) -> &mut Drills;
}

impl Sink for RenderGeometry {
    fn layer(&mut self, l: LayerIdx) -> &mut LayerGeometry {
        &mut self.layers[l as usize]
    }
    fn drills(&mut self) -> &mut Drills {
        &mut self.drills
    }
}

/// The geometry of one item: only the layers it draws on (each `LayerGeometry::layer` says which), its
/// holes, and the number of zone fill points it read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ItemGeometry {
    pub layers: Vec<LayerGeometry>,
    pub drills: Drills,
    pub fill_points: usize,
}

impl Sink for ItemGeometry {
    fn layer(&mut self, l: LayerIdx) -> &mut LayerGeometry {
        let k = match self.layers.iter().position(|g| g.layer == l) {
            Some(k) => k,
            None => {
                self.layers.push(LayerGeometry {
                    layer: l,
                    ..LayerGeometry::default()
                });
                self.layers.len() - 1
            }
        };
        &mut self.layers[k]
    }
    fn drills(&mut self) -> &mut Drills {
        &mut self.drills
    }
}

impl ItemGeometry {
    /// The geometry `RenderGeometry::build` draws for one item.
    pub fn of(board: &Board, doc: &Document, r: ItemRef, zone_fills: bool) -> ItemGeometry {
        let mut g = ItemGeometry::default();
        g.fill_points = emit_item(board, doc, r, zone_fills, &mut g);
        g.layers.retain(|l| !l.is_empty());
        g
    }
}

/// The order in which `RenderGeometry::build` draws the kinds of items; within a kind, by index. Every
/// buffer of a layer holds its items in this order.
pub const DRAW_ORDER: [ItemKind; 6] = [
    ItemKind::Track,
    ItemKind::Via,
    ItemKind::Pad,
    ItemKind::Graphic,
    ItemKind::Zone,
    ItemKind::Text,
];

/// Triangulate one filled polygon into `mesh` (triangles numbered `item`, normally the zone's
/// `Board::item_id`); returns its point count (0 when its points cannot be read). An arc point gives its
/// middle and end points, as in every other fill mesh of this crate, so a caller that builds a layer
/// fill by fill gets exactly the triangles of `zone_fill_mesh`.
pub fn fill_mesh(mesh: &mut Mesh, doc: &Document, fill: &FillRef, item: u32) -> usize {
    add_fill(mesh, doc, fill, item)
}

fn add_fill(mesh: &mut Mesh, doc: &Document, f: &FillRef, item: u32) -> usize {
    let Ok(list) = doc.read_points(f.pts) else {
        return 0;
    };
    let points = list.count();
    let coords = if list.arcs == 0 {
        list.coords
    } else {
        let mut c = Vec::new();
        for k in 0..list.count() {
            let o = list.offsets[k] as usize;
            c.extend([list.coords[o], list.coords[o + 1]]);
            if list.kinds[k] == POINT_ARC {
                c.extend([list.coords[o + 4], list.coords[o + 5]]);
            }
        }
        c
    };
    mesh.add_coords(&coords, &[], item);
    points
}

/// The triangulated zone fills of one layer (item numbers are the zones').
/// Spacing of the hatch lines of a rule area (mm): KiCad's default border hatch pitch is 0.5 mm; drawn across the
/// whole area at 1 mm it reads as a keep-out at fit zoom without hiding what lies under it.
pub const KEEPOUT_HATCH_PITCH_MM: f64 = 1.0;

/// The 45-degree hatch segments (lines x + y = c every `pitch` mm) inside polygons given as rings (the first is the
/// outline, the others holes; even-odd), each segment two points. Bounded: at most 4,096 lines per area.
pub fn keepout_hatch(rings: &[Vec<Pt>], pitch: f64) -> Vec<[Pt; 2]> {
    let mut out = Vec::new();
    if pitch.is_nan() || pitch <= 0.0 {
        return out;
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for r in rings {
        for p in r {
            lo = lo.min(p.x + p.y);
            hi = hi.max(p.x + p.y);
        }
    }
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return out;
    }
    let pitch = pitch.max((hi - lo) / 4096.0);
    let mut c = (lo / pitch).floor() * pitch + pitch;
    let mut xs: Vec<Pt> = Vec::new();
    while c < hi {
        xs.clear();
        for r in rings {
            let n = r.len();
            if n < 3 {
                continue;
            }
            for k in 0..n {
                let (a, b) = (r[k], r[(k + 1) % n]);
                let (ua, ub) = (a.x + a.y, b.x + b.y);
                if (ua <= c) != (ub <= c) {
                    let t = (c - ua) / (ub - ua);
                    xs.push(Pt {
                        x: a.x + t * (b.x - a.x),
                        y: a.y + t * (b.y - a.y),
                    });
                }
            }
        }
        xs.sort_by(|p, q| p.x.total_cmp(&q.x));
        for pair in xs.as_chunks::<2>().0 {
            out.push(*pair);
        }
        c += pitch;
    }
    out
}

pub fn zone_fill_mesh(board: &Board, doc: &Document, layer: LayerIdx) -> (Mesh, usize) {
    let mut mesh = Mesh::default();
    let mut points = 0;
    for (i, z) in board.zones.iter().enumerate() {
        let r = ItemRef {
            kind: ItemKind::Zone,
            index: i as u32,
        };
        if !board.is_live(r) {
            continue;
        }
        let item = board.item_id(r);
        for f in z.fills.iter().filter(|f| f.layer == layer) {
            points += add_fill(&mut mesh, doc, f, item);
        }
    }
    (mesh, points)
}

/// Draw one item into a sink; returns the zone fill points read. Footprints, dimensions and groups draw
/// nothing of their own (a footprint's pads, graphics and texts are items).
pub(crate) fn emit_item(
    board: &Board,
    doc: &Document,
    r: ItemRef,
    zone_fills: bool,
    s: &mut impl Sink,
) -> usize {
    let tol = board.tolerance;
    let i = r.index as usize;
    let item = board.item_id(r);
    match r.kind {
        ItemKind::Track => {
            let t = &board.tracks[i];
            let lg = s.layer(t.layer);
            let pts = match t.mid {
                Some(m) => arc_points(t.start, m, t.end, tol),
                None => vec![t.start, t.end],
            };
            for w in pts.windows(2) {
                lg.segments.extend([
                    w[0].x as f32,
                    w[0].y as f32,
                    w[1].x as f32,
                    w[1].y as f32,
                    t.width as f32,
                ]);
                lg.segment_items.push(item);
            }
        }
        ItemKind::Via => {
            let v = &board.vias[i];
            for l in v.span.iter() {
                let lg = s.layer(l);
                lg.circles
                    .extend([v.at.x as f32, v.at.y as f32, (v.size / 2.0) as f32]);
                lg.circle_items.push(item);
            }
            let d = s.drills();
            d.holes.extend([
                v.at.x as f32,
                v.at.y as f32,
                v.drill as f32,
                v.drill as f32,
                0.0,
            ]);
            d.items.push(item);
            d.plated.push(1);
        }
        ItemKind::Pad => {
            let p = &board.pads[i];
            let outline = pad_outline(p, tol);
            for l in p.layers.iter() {
                let lg = s.layer(l);
                match &outline {
                    PadOutline::Circle { center, radius } => {
                        lg.circles
                            .extend([center.x as f32, center.y as f32, *radius as f32]);
                        lg.circle_items.push(item);
                    }
                    PadOutline::Areas(areas) => {
                        for a in areas {
                            lg.shapes.add_area(a, item);
                        }
                    }
                }
            }
            if let Some(d) = p.drill.filter(|d| d.width > 0.0) {
                let dr = s.drills();
                dr.holes.extend([
                    p.pos.x as f32,
                    p.pos.y as f32,
                    d.width as f32,
                    d.height as f32,
                    p.angle as f32,
                ]);
                dr.items.push(item);
                dr.plated.push((p.kind != PadKind::NpThruHole) as u8);
            }
        }
        ItemKind::Graphic => {
            let gr = &board.graphics[i];
            let lg = s.layer(gr.layer);
            if gr.fill {
                for a in shape_areas(&gr.shape, 0.0, true, tol) {
                    lg.shapes.add_area(&a, item);
                }
            }
            if gr.width > 0.0 || !gr.fill {
                let (pts, closed) = shape_polyline(&gr.shape, tol);
                lg.lines.push(&pts, gr.width, closed, item);
            }
        }
        ItemKind::Zone => {
            let z = &board.zones[i];
            // A rule area (keep-out) has no fill: KiCad draws it hatched whatever the fill display. Its outline and
            // a 45-degree hatch go to the layer's keep-out class, which the 2D view draws under every fill display
            // (request SHOW-3d-2) and the 3D view leaves out (a rule area is not a physical object).
            let hatch = if z.keepout.is_some() {
                keepout_hatch(&z.polygons, KEEPOUT_HATCH_PITCH_MM)
            } else {
                Vec::new()
            };
            for l in z.layers.iter() {
                for ring in &z.polygons {
                    s.layer(l).zone_outlines.push(ring, 0.0, true, item);
                    if z.keepout.is_some() {
                        s.layer(l).keepouts.push(ring, 0.0, true, item);
                    }
                }
                for seg in &hatch {
                    s.layer(l).keepouts.push(seg, 0.0, false, item);
                }
            }
            if zone_fills {
                let mut points = 0;
                for f in &z.fills {
                    points += add_fill(&mut s.layer(f.layer).zones, doc, f, item);
                }
                return points;
            }
        }
        ItemKind::Text => {
            let t = &board.texts[i];
            if t.hidden || t.text.is_empty() {
                return 0;
            }
            let mut text = t.text.clone();
            if let Some(o) = t.owner {
                let f = &board.footprints[o as usize];
                text = text
                    .replace("${REFERENCE}", &f.reference)
                    .replace("${VALUE}", &f.value);
            }
            let mut justify = justify_bits(&t.justify);
            if matches!(t.kind, TextKind::TextBox) {
                justify |= 1 | 4;
            }
            s.layer(t.layer).texts.push(TextRun {
                item,
                text,
                x: t.pos.x as f32,
                y: t.pos.y as f32,
                angle: t.angle as f32,
                width: t.size.0 as f32,
                height: t.size.1 as f32,
                thickness: t.thickness.unwrap_or(t.size.1 * 0.15) as f32,
                justify,
                bold: t.bold,
                italic: t.italic,
            });
        }
        ItemKind::Footprint | ItemKind::Dimension | ItemKind::Group => {}
    }
    0
}

impl RenderGeometry {
    pub fn build(board: &Board, doc: &Document) -> RenderGeometry {
        RenderGeometry::build_with(board, doc, &RenderOptions::default())
    }

    /// Empty geometry with one (empty) entry per layer of the board.
    pub(crate) fn empty_for(board: &Board) -> RenderGeometry {
        RenderGeometry {
            layers: board
                .layers
                .list
                .iter()
                .enumerate()
                .map(|(i, l)| LayerGeometry {
                    layer: i as LayerIdx,
                    name: l.name.clone(),
                    copper: l.is_copper(),
                    ..LayerGeometry::default()
                })
                .collect(),
            ..RenderGeometry::default()
        }
    }

    pub fn build_with(board: &Board, doc: &Document, opts: &RenderOptions) -> RenderGeometry {
        let mut g = RenderGeometry::empty_for(board);
        let mut fill_points = 0;
        for kind in DRAW_ORDER {
            for i in 0..board.len_of(kind) {
                let r = ItemRef {
                    kind,
                    index: i as u32,
                };
                if board.is_live(r) {
                    fill_points += emit_item(board, doc, r, opts.zone_fills, &mut g);
                }
            }
        }
        g.stats.fill_points = fill_points;
        g.add_outline(board);
        g.finish();
        g
    }

    pub(crate) fn add_outline(&mut self, board: &Board) {
        let g = self;
        // Outline rings are built from several graphics, so they carry no item (u32::MAX); the Edge.Cuts
        // graphics themselves are on the Edge.Cuts layer with their items.
        for p in &board.outline.polygons {
            g.outline.push(&p.outer, 0.0, true, u32::MAX);
            for h in &p.holes {
                g.outline.push(h, 0.0, true, u32::MAX);
            }
        }
        for o in &board.outline.open {
            g.outline.push(o, 0.0, false, u32::MAX);
        }
    }

    pub(crate) fn finish(&mut self) {
        let mut bb = BBox::empty();
        let mut add = |x: f32, y: f32| bb.add(Pt::new(x as f64, y as f64));
        let mut s = RenderStats {
            fill_points: self.stats.fill_points,
            ..RenderStats::default()
        };
        for l in &self.layers {
            for c in l.segments.chunks(5) {
                add(c[0], c[1]);
                add(c[2], c[3]);
            }
            for c in l.circles.chunks(3) {
                add(c[0] - c[2], c[1] - c[2]);
                add(c[0] + c[2], c[1] + c[2]);
            }
            for m in [&l.shapes, &l.zones] {
                for c in m.positions.chunks(2) {
                    add(c[0], c[1]);
                }
            }
            for c in l.lines.coords.chunks(2).chain(l.keepouts.coords.chunks(2)) {
                add(c[0], c[1]);
            }
            s.segments += l.segment_items.len();
            s.circles += l.circle_items.len();
            s.shape_triangles += l.shapes.triangle_count();
            s.zone_triangles += l.zones.triangle_count();
            s.polylines += l.lines.len() + l.zone_outlines.len() + l.keepouts.len();
            s.texts += l.texts.len();
            s.bytes += 4
                * (l.segments.len()
                    + l.segment_items.len()
                    + l.circles.len()
                    + l.circle_items.len()
                    + l.shapes.positions.len()
                    + l.shapes.indices.len()
                    + l.shapes.runs.len()
                    + l.zones.positions.len()
                    + l.zones.indices.len()
                    + l.zones.runs.len()
                    + l.lines.coords.len()
                    + l.lines.starts.len()
                    + l.lines.widths.len()
                    + l.lines.items.len()
                    + l.zone_outlines.coords.len()
                    + l.zone_outlines.starts.len()
                    + l.zone_outlines.widths.len()
                    + l.zone_outlines.items.len()
                    + l.keepouts.coords.len()
                    + l.keepouts.starts.len()
                    + l.keepouts.widths.len()
                    + l.keepouts.items.len())
                + l.lines.closed.len()
                + l.zone_outlines.closed.len()
                + l.keepouts.closed.len()
                + l.texts.iter().map(|t| 40 + t.text.len()).sum::<usize>();
        }
        for c in self.outline.coords.chunks(2) {
            add(c[0], c[1]);
        }
        s.holes = self.drills.items.len();
        s.bytes +=
            4 * (self.drills.holes.len() + self.drills.items.len()) + self.drills.plated.len();
        self.stats = s;
        self.bbox = if bb.is_empty() {
            [0.0; 4]
        } else {
            [bb.min.x, bb.min.y, bb.max.x, bb.max.y]
        };
    }
}
