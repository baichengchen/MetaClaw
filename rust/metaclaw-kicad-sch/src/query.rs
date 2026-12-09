//! Geometry queries for an editor over one sheet (one instance's units): symbol bounding boxes, placed pin
//! positions, what is electrically attached at a point, hit tests and rectangle selection.

use serde::Serialize;

use crate::bus::Aliases;
use crate::connect::{Conn, SheetConnectivity, sheet_connectivity};
use crate::draw::{arc_bbox, prims_bbox};
use crate::geom::{IPt, Pt, Rect, dist_to_segment, on_segment};
use crate::model::{ItemKind, Schematic, Shape};
use crate::place::{PlacedPin, lib_to_sheet, placed_pins};

/// What a hit or a selection found. Indices are into the lists of `Schematic`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Target {
    Symbol { index: usize },
    Pin { symbol: usize, lib_pin: usize },
    Field { symbol: usize, field: usize },
    Line { index: usize },
    BusEntry { index: usize },
    Junction { index: usize },
    NoConnect { index: usize },
    Label { index: usize },
    Sheet { index: usize },
    SheetPin { sheet: usize, pin: usize },
    Text { index: usize },
    TextBox { index: usize },
    Graphic { index: usize },
    Image { index: usize },
}

impl Target {
    /// The top-level item the target is part of.
    pub fn item_kind(&self) -> ItemKind {
        match self {
            Target::Symbol { .. } | Target::Pin { .. } | Target::Field { .. } => ItemKind::Symbol,
            Target::Line { .. } => ItemKind::Wire,
            Target::BusEntry { .. } => ItemKind::BusEntry,
            Target::Junction { .. } => ItemKind::Junction,
            Target::NoConnect { .. } => ItemKind::NoConnect,
            Target::Label { .. } => ItemKind::Label,
            Target::Sheet { .. } | Target::SheetPin { .. } => ItemKind::Sheet,
            Target::Text { .. } => ItemKind::Text,
            Target::TextBox { .. } => ItemKind::TextBox,
            Target::Graphic { .. } => ItemKind::Graphic,
            Target::Image { .. } => ItemKind::Image,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Hit {
    pub target: Target,
    /// Distance from the query point in millimetres (0 inside an area).
    pub distance: f64,
}

/// What touches a point electrically.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Attached {
    /// Items with a connection point exactly here.
    pub items: Vec<Conn>,
    /// Wires and buses that pass through the point without ending there (not connected in KiCad unless the
    /// segment is split there).
    pub on_line_interior: Vec<Conn>,
    /// Subgraphs of the items at the point.
    pub groups: Vec<usize>,
}

/// Approximate box of a single line of text: KiCad's stroke font is about 0.9 of the height wide per glyph.
pub fn text_box(text: &str, at: Pt, angle: f64, height: f64, h: i8, v: i8) -> Rect {
    let w = text.chars().count() as f64 * height * 0.9;
    let (x0, x1) = match h {
        -1 => (0.0, w),
        1 => (-w, 0.0),
        _ => (-w / 2.0, w / 2.0),
    };
    let (y0, y1) = match v {
        -1 => (0.0, height),
        1 => (-height, 0.0),
        _ => (-height / 2.0, height / 2.0),
    };
    let vertical = (angle.rem_euclid(180.0) - 90.0).abs() < 1.0;
    if vertical {
        Rect::from_points(Pt::new(at.x + y0, at.y - x1), Pt::new(at.x + y1, at.y - x0))
    } else {
        Rect::from_points(Pt::new(at.x + x0, at.y + y0), Pt::new(at.x + x1, at.y + y1))
    }
}

fn rect_dist(r: &Rect, p: Pt) -> f64 {
    let dx = (r.min.x - p.x).max(0.0).max(p.x - r.max.x);
    let dy = (r.min.y - p.y).max(0.0).max(p.y - r.max.y);
    (dx * dx + dy * dy).sqrt()
}

/// Queries over one sheet with the units of one instance.
pub struct SheetQuery<'a> {
    pub sch: &'a Schematic,
    pub conn: SheetConnectivity,
    units: Vec<u32>,
    pins: Vec<Vec<PlacedPin>>,
    bodies: Vec<Rect>,
}

impl<'a> SheetQuery<'a> {
    /// `units[i]` is the unit symbol `i` shows; symbols past the end of `units` show the unit their own
    /// file entry names.
    pub fn new(sch: &'a Schematic, units: Vec<u32>, aliases: &Aliases) -> SheetQuery<'a> {
        let mut units = units;
        units.truncate(sch.symbols.len());
        for s in &sch.symbols[units.len()..] {
            units.push(s.unit);
        }
        let conn = sheet_connectivity(sch, &|i| units[i], aliases);
        let mut pins = Vec::with_capacity(sch.symbols.len());
        let mut bodies = Vec::with_capacity(sch.symbols.len());
        for (i, sym) in sch.symbols.iter().enumerate() {
            let (p, b) = match sch.lib_of(sym) {
                Some(lib) => {
                    let p = placed_pins(lib, sym, units[i]);
                    let mut r = Rect::empty();
                    for g in lib.graphics_of(units[i], sym.body_style) {
                        let q = |x: Pt| lib_to_sheet(sym, x);
                        match &g.shape {
                            Shape::Polyline { points } | Shape::Bezier { points } => {
                                for &x in points {
                                    r.include(q(x));
                                }
                            }
                            Shape::Rectangle { start, end } => {
                                r.include(q(*start));
                                r.include(q(*end));
                            }
                            Shape::Circle { center, radius } => {
                                let c = q(*center);
                                r.include(Pt::new(c.x - radius, c.y - radius));
                                r.include(Pt::new(c.x + radius, c.y + radius));
                            }
                            Shape::Arc { start, mid, end } => {
                                r.union(&arc_bbox(q(*start), q(*mid), q(*end)))
                            }
                            Shape::Text { at, .. } => r.include(q(*at)),
                        }
                    }
                    for pp in &p {
                        r.include(pp.end);
                        r.include(pp.inner);
                    }
                    (p, r)
                }
                None => (Vec::new(), Rect::empty()),
            };
            pins.push(p);
            bodies.push(if b.is_empty() {
                Rect::from_points(sym.at, sym.at)
            } else {
                b
            });
        }
        SheetQuery {
            sch,
            conn,
            units,
            pins,
            bodies,
        }
    }

    /// Queries over one sheet instance of a project (its units, the project's bus aliases).
    pub fn for_instance(project: &'a crate::project::Project, instance: usize) -> SheetQuery<'a> {
        let aliases = crate::netlist::project_aliases(project);
        SheetQuery::new(
            project.schematic(instance),
            project.units(instance),
            &aliases,
        )
    }

    /// The unit symbol `symbol` shows (0 for an index past the sheet's symbols).
    pub fn unit(&self, symbol: usize) -> u32 {
        self.units.get(symbol).copied().unwrap_or(0)
    }

    /// Body and pins of a placed symbol (fields excluded); empty for an index past the sheet's symbols.
    pub fn symbol_bbox(&self, symbol: usize) -> Rect {
        self.bodies.get(symbol).copied().unwrap_or_else(Rect::empty)
    }

    /// Body, pins and visible fields.
    pub fn symbol_bbox_with_fields(&self, symbol: usize) -> Rect {
        let mut r = self.symbol_bbox(symbol);
        let Some(sym) = self.sch.symbols.get(symbol) else {
            return r;
        };
        for f in &sym.fields {
            if !f.style.hidden && !f.value.is_empty() {
                r.union(&self.field_box(symbol, f));
            }
        }
        r
    }

    fn field_box(&self, symbol: usize, f: &crate::model::Field) -> Rect {
        let sym = &self.sch.symbols[symbol];
        let swaps = sym.transform.x1 == 0;
        let a = if swaps { f.angle + 90.0 } else { f.angle };
        text_box(
            &f.value,
            f.at,
            a,
            f.style.height,
            f.style.h_justify,
            f.style.v_justify,
        )
    }

    /// Pins of a placed symbol with their sheet positions (rotation and mirror applied).
    pub fn pins(&self, symbol: usize) -> &[PlacedPin] {
        self.pins.get(symbol).map_or(&[], |v| v.as_slice())
    }

    /// Items connected at a point (exact, KiCad units), and lines passing through it.
    pub fn attached_at(&self, p: Pt) -> Attached {
        let ip = p.iu();
        let mut out = Attached::default();
        if let Some(list) = self.conn.at_point.get(&ip) {
            for &i in list {
                out.items.push(self.conn.items[i]);
                let g = self.conn.group_of[i];
                if !out.groups.contains(&g) {
                    out.groups.push(g);
                }
            }
        }
        for (i, c) in self.conn.items.iter().enumerate() {
            if let Conn::Wire { .. } | Conn::Bus { .. } = c {
                let (a, b) = (self.conn.points[i][0], self.conn.points[i][1]);
                if ip != a && ip != b && on_segment(ip, a, b) {
                    out.on_line_interior.push(*c);
                }
            }
        }
        out
    }

    /// Every target within `tolerance` of `p`, nearest first; pins and small items before the symbols and
    /// areas that contain them at equal distance.
    pub fn hit_test(&self, p: Pt, tolerance: f64) -> Vec<Hit> {
        let mut hits = Vec::new();
        let mut push = |t: Target, d: f64| {
            if d <= tolerance {
                hits.push(Hit {
                    target: t,
                    distance: d,
                });
            }
        };
        let s = self.sch;
        for (i, pins) in self.pins.iter().enumerate() {
            let body = &self.bodies[i];
            if rect_dist(&body.inflate(tolerance), p) > 0.0 {
                // Fields can lie outside the body.
            } else {
                for pp in pins {
                    push(
                        Target::Pin {
                            symbol: i,
                            lib_pin: pp.lib_pin,
                        },
                        dist_to_segment(p, pp.end, pp.inner),
                    );
                }
                push(Target::Symbol { index: i }, rect_dist(body, p));
            }
            for (k, f) in s.symbols[i].fields.iter().enumerate() {
                if !f.style.hidden && !f.value.is_empty() {
                    push(
                        Target::Field {
                            symbol: i,
                            field: k,
                        },
                        rect_dist(&self.field_box(i, f), p),
                    );
                }
            }
        }
        for (i, l) in s.lines.iter().enumerate() {
            let d = l
                .points
                .windows(2)
                .map(|w| dist_to_segment(p, w[0], w[1]))
                .fold(f64::INFINITY, f64::min);
            push(Target::Line { index: i }, d);
        }
        for (i, e) in s.bus_entries.iter().enumerate() {
            push(
                Target::BusEntry { index: i },
                dist_to_segment(p, e.at, e.end()),
            );
        }
        for (i, j) in s.junctions.iter().enumerate() {
            let r = if j.diameter > 0.0 {
                j.diameter / 2.0
            } else {
                0.4572
            };
            push(Target::Junction { index: i }, (p.dist(j.at) - r).max(0.0));
        }
        for (i, n) in s.no_connects.iter().enumerate() {
            push(
                Target::NoConnect { index: i },
                (p.dist(n.at) - 0.635).max(0.0),
            );
        }
        for (i, l) in s.labels.iter().enumerate() {
            let b = text_box(
                &l.text,
                l.at,
                l.angle,
                l.style.height,
                if l.angle == 180.0 { 1 } else { -1 },
                1,
            );
            push(
                Target::Label { index: i },
                rect_dist(&b, p).min(p.dist(l.at)),
            );
        }
        for (i, sh) in s.sheets.iter().enumerate() {
            for (k, pin) in sh.pins.iter().enumerate() {
                push(Target::SheetPin { sheet: i, pin: k }, p.dist(pin.at));
            }
            let r = Rect::from_points(sh.at, sh.at + sh.size);
            push(Target::Sheet { index: i }, rect_dist(&r, p));
        }
        for (i, t) in s.texts.iter().enumerate() {
            let b = text_box(
                &t.text,
                t.at,
                t.angle,
                t.style.height,
                t.style.h_justify,
                t.style.v_justify,
            );
            push(Target::Text { index: i }, rect_dist(&b, p));
        }
        for (i, t) in s.text_boxes.iter().enumerate() {
            let r = Rect::from_points(t.at, t.at + t.size);
            push(Target::TextBox { index: i }, rect_dist(&r, p));
        }
        for (i, g) in s.graphics.iter().enumerate() {
            let r = prims_bbox(&[crate::draw::sheet_prim(&g.shape, &g.stroke, &g.fill)]);
            let d = match &g.shape {
                Shape::Polyline { points } => points
                    .windows(2)
                    .map(|w| dist_to_segment(p, w[0], w[1]))
                    .fold(f64::INFINITY, f64::min),
                _ => rect_dist(&r, p),
            };
            push(Target::Graphic { index: i }, d);
        }
        for (i, im) in s.images.iter().enumerate() {
            push(Target::Image { index: i }, p.dist(im.at));
        }
        let rank = |t: &Target| match t {
            Target::Pin { .. } | Target::SheetPin { .. } | Target::Junction { .. } => 0,
            Target::NoConnect { .. } | Target::Label { .. } | Target::Field { .. } => 1,
            Target::Line { .. } | Target::BusEntry { .. } => 2,
            Target::Symbol { .. } | Target::Text { .. } | Target::Graphic { .. } => 3,
            _ => 4,
        };
        hits.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| rank(&a.target).cmp(&rank(&b.target)))
        });
        hits
    }

    /// Top-level items inside (or, with `touching`, intersecting) a rectangle.
    pub fn items_in_rect(&self, rect: Rect, touching: bool) -> Vec<Target> {
        let s = self.sch;
        let ok = |r: &Rect| {
            if touching {
                r.intersects(&rect)
            } else {
                rect.contains_rect(r)
            }
        };
        let mut out = Vec::new();
        for i in 0..s.symbols.len() {
            if ok(&self.bodies[i]) {
                out.push(Target::Symbol { index: i });
            }
        }
        for (i, l) in s.lines.iter().enumerate() {
            let mut r = Rect::empty();
            for &q in &l.points {
                r.include(q);
            }
            if ok(&r) {
                out.push(Target::Line { index: i });
            }
        }
        for (i, e) in s.bus_entries.iter().enumerate() {
            if ok(&Rect::from_points(e.at, e.end())) {
                out.push(Target::BusEntry { index: i });
            }
        }
        for (i, j) in s.junctions.iter().enumerate() {
            if ok(&Rect::from_points(j.at, j.at)) {
                out.push(Target::Junction { index: i });
            }
        }
        for (i, n) in s.no_connects.iter().enumerate() {
            if ok(&Rect::from_points(n.at, n.at)) {
                out.push(Target::NoConnect { index: i });
            }
        }
        for (i, l) in s.labels.iter().enumerate() {
            if ok(&Rect::from_points(l.at, l.at)) {
                out.push(Target::Label { index: i });
            }
        }
        for (i, sh) in s.sheets.iter().enumerate() {
            if ok(&Rect::from_points(sh.at, sh.at + sh.size)) {
                out.push(Target::Sheet { index: i });
            }
        }
        for (i, t) in s.texts.iter().enumerate() {
            if ok(&Rect::from_points(t.at, t.at)) {
                out.push(Target::Text { index: i });
            }
        }
        for (i, t) in s.text_boxes.iter().enumerate() {
            if ok(&Rect::from_points(t.at, t.at + t.size)) {
                out.push(Target::TextBox { index: i });
            }
        }
        for (i, g) in s.graphics.iter().enumerate() {
            if ok(&prims_bbox(&[crate::draw::sheet_prim(
                &g.shape, &g.stroke, &g.fill,
            )])) {
                out.push(Target::Graphic { index: i });
            }
        }
        for (i, im) in s.images.iter().enumerate() {
            if ok(&Rect::from_points(im.at, im.at)) {
                out.push(Target::Image { index: i });
            }
        }
        out
    }

    /// The subgraph of a connection point, if any item connects there.
    pub fn group_at(&self, p: IPt) -> Option<usize> {
        self.conn
            .at_point
            .get(&p)
            .and_then(|v| v.first())
            .map(|&i| self.conn.group_of[i])
    }
}
