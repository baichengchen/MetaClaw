//! Drawing data for a schematic view, as plain serialisable structures: per sheet, every symbol body (from
//! `lib_symbols`, placed), pins with names and numbers, wires, buses, junctions, labels, sheet symbols, text
//! and graphics, each with the id of the item it belongs to. Coordinates are sheet millimetres, y down.

use metaclaw_kicad::NodeId;
use serde::Serialize;

use crate::geom::{Pt, Rect};
use crate::model::{Fill, ItemKind, LabelKind, Schematic, Shape, Stroke, Symbol, TextStyle};
use crate::place::{lib_to_sheet, placed_pins};

/// Which model item a drawn thing belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ItemId {
    /// `NodeId::as_u32` of the item's top-level list (stable while the document is open).
    pub node: u32,
    pub kind: ItemKind,
    /// Index in the matching list of `Schematic`.
    pub index: usize,
}

impl ItemId {
    pub fn new(node: NodeId, kind: ItemKind, index: usize) -> ItemId {
        ItemId {
            node: node.as_u32(),
            kind,
            index,
        }
    }
}

/// A drawing primitive in sheet coordinates.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Prim {
    Polyline {
        points: Vec<Pt>,
        stroke: Stroke,
        fill: Fill,
    },
    Bezier {
        points: Vec<Pt>,
        stroke: Stroke,
        fill: Fill,
    },
    Rectangle {
        start: Pt,
        end: Pt,
        stroke: Stroke,
        fill: Fill,
    },
    Circle {
        center: Pt,
        radius: f64,
        stroke: Stroke,
        fill: Fill,
    },
    Arc {
        start: Pt,
        mid: Pt,
        end: Pt,
        stroke: Stroke,
        fill: Fill,
    },
    Text {
        text: String,
        at: Pt,
        /// Degrees, counter-clockwise on screen.
        angle: f64,
        style: TextStyle,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct PinDrawing {
    pub lib_pin: usize,
    pub number: String,
    pub name: String,
    /// Electrical end and body end.
    pub end: Pt,
    pub inner: Pt,
    /// Sheet angle from the electrical end to the body.
    pub angle: f64,
    pub length: f64,
    pub electrical_type: String,
    pub shape: String,
    pub hidden: bool,
    pub name_visible: bool,
    pub number_visible: bool,
    pub name_offset: f64,
    pub name_size: f64,
    pub number_size: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct FieldDrawing {
    pub name: String,
    pub value: String,
    pub at: Pt,
    /// The stored angle.
    pub angle: f64,
    /// The angle the text is drawn at (a field turns with a symbol rotated by 90 or 270).
    pub draw_angle: f64,
    pub style: TextStyle,
    pub visible: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct SymbolDrawing {
    pub id: ItemId,
    pub uuid: String,
    pub lib_id: String,
    pub reference: String,
    pub unit: u32,
    /// How many units the library symbol has (1 when the sheet lacks the library symbol).
    pub unit_count: u32,
    pub power: bool,
    pub dnp: bool,
    /// False for a symbol left off the board (`(on_board no)`). With `reference` and `unit_count` it says
    /// which symbols are one part of the netlist (`netlist::build_components`): `#` references and symbols
    /// not on the board are none; a symbol of a multi-unit library symbol is one part per reference, any other
    /// one part per reference and sheet instance.
    pub on_board: bool,
    pub body: Vec<Prim>,
    pub pins: Vec<PinDrawing>,
    pub fields: Vec<FieldDrawing>,
    pub bbox: Rect,
}

#[derive(Clone, Debug, Serialize)]
pub struct LineDrawing {
    pub id: ItemId,
    pub bus: bool,
    pub points: Vec<Pt>,
    pub stroke: Stroke,
}

#[derive(Clone, Debug, Serialize)]
pub struct PointDrawing {
    pub id: ItemId,
    pub at: Pt,
    /// Junction diameter (0 = default); bus entry size.
    pub size: Pt,
}

#[derive(Clone, Debug, Serialize)]
pub struct LabelDrawing {
    pub id: ItemId,
    pub kind: LabelKind,
    pub text: String,
    pub at: Pt,
    pub angle: f64,
    pub shape: Option<String>,
    pub style: TextStyle,
    pub fields: Vec<FieldDrawing>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SheetPinDrawing {
    pub pin: usize,
    pub name: String,
    pub shape: String,
    pub at: Pt,
    pub angle: f64,
    pub style: TextStyle,
}

#[derive(Clone, Debug, Serialize)]
pub struct SheetSymbolDrawing {
    pub id: ItemId,
    pub name: String,
    pub file: String,
    pub at: Pt,
    pub size: Pt,
    pub stroke: Stroke,
    pub fill: Fill,
    pub pins: Vec<SheetPinDrawing>,
    pub fields: Vec<FieldDrawing>,
}

#[derive(Clone, Debug, Serialize)]
pub struct TextDrawing {
    pub id: ItemId,
    pub text: String,
    pub at: Pt,
    pub angle: f64,
    pub style: TextStyle,
    /// Box size of a text box (`None` for plain text).
    pub size: Option<Pt>,
    pub stroke: Option<Stroke>,
    pub fill: Option<Fill>,
}

#[derive(Clone, Debug, Serialize)]
pub struct GraphicDrawing {
    pub id: ItemId,
    pub prim: Prim,
}

/// Everything a view draws for one sheet (one instance: references and units are those of the instance).
#[derive(Clone, Debug, Serialize)]
pub struct SheetDrawing {
    pub paper: crate::model::Paper,
    pub symbols: Vec<SymbolDrawing>,
    pub lines: Vec<LineDrawing>,
    pub bus_entries: Vec<PointDrawing>,
    pub junctions: Vec<PointDrawing>,
    pub no_connects: Vec<PointDrawing>,
    pub labels: Vec<LabelDrawing>,
    pub sheets: Vec<SheetSymbolDrawing>,
    pub texts: Vec<TextDrawing>,
    pub graphics: Vec<GraphicDrawing>,
    pub images: Vec<PointDrawing>,
}

fn place_shape(sym: &Symbol, shape: &Shape, stroke: &Stroke, fill: &Fill) -> Prim {
    let p = |q: Pt| lib_to_sheet(sym, q);
    let (stroke, fill) = (stroke.clone(), fill.clone());
    match shape {
        Shape::Polyline { points } => Prim::Polyline {
            points: points.iter().map(|&q| p(q)).collect(),
            stroke,
            fill,
        },
        Shape::Bezier { points } => Prim::Bezier {
            points: points.iter().map(|&q| p(q)).collect(),
            stroke,
            fill,
        },
        Shape::Rectangle { start, end } => Prim::Rectangle {
            start: p(*start),
            end: p(*end),
            stroke,
            fill,
        },
        Shape::Circle { center, radius } => Prim::Circle {
            center: p(*center),
            radius: *radius,
            stroke,
            fill,
        },
        Shape::Arc { start, mid, end } => Prim::Arc {
            start: p(*start),
            mid: p(*mid),
            end: p(*end),
            stroke,
            fill,
        },
        Shape::Text {
            text,
            at,
            angle,
            style,
        } => Prim::Text {
            text: text.clone(),
            at: p(*at),
            angle: turned(sym, *angle),
            style: style.clone(),
        },
    }
}

/// Sheet primitive for a sheet-level shape (no transform).
pub fn sheet_prim(shape: &Shape, stroke: &Stroke, fill: &Fill) -> Prim {
    let (stroke, fill) = (stroke.clone(), fill.clone());
    match shape {
        Shape::Polyline { points } => Prim::Polyline {
            points: points.clone(),
            stroke,
            fill,
        },
        Shape::Bezier { points } => Prim::Bezier {
            points: points.clone(),
            stroke,
            fill,
        },
        Shape::Rectangle { start, end } => Prim::Rectangle {
            start: *start,
            end: *end,
            stroke,
            fill,
        },
        Shape::Circle { center, radius } => Prim::Circle {
            center: *center,
            radius: *radius,
            stroke,
            fill,
        },
        Shape::Arc { start, mid, end } => Prim::Arc {
            start: *start,
            mid: *mid,
            end: *end,
            stroke,
            fill,
        },
        Shape::Text {
            text,
            at,
            angle,
            style,
        } => Prim::Text {
            text: text.clone(),
            at: *at,
            angle: *angle,
            style: style.clone(),
        },
    }
}

/// A text angle of a symbol (0 or 90) as KiCad draws it: rotating the symbol by 90 or 270 turns it.
fn turned(sym: &Symbol, angle: f64) -> f64 {
    let swaps = sym.transform.x1 == 0;
    let a = angle.rem_euclid(180.0);
    if swaps {
        if a == 0.0 { 90.0 } else { 0.0 }
    } else {
        a
    }
}

fn field_drawing(f: &crate::model::Field, sym: Option<&Symbol>) -> FieldDrawing {
    FieldDrawing {
        name: f.name.clone(),
        value: f.value.clone(),
        at: f.at,
        angle: f.angle,
        draw_angle: sym.map_or(f.angle, |s| turned(s, f.angle)),
        style: f.style.clone(),
        visible: !f.style.hidden,
    }
}

/// Bounding box of primitives.
pub fn prims_bbox(prims: &[Prim]) -> Rect {
    let mut r = Rect::empty();
    for p in prims {
        match p {
            Prim::Polyline { points, .. } | Prim::Bezier { points, .. } => {
                for &q in points {
                    r.include(q);
                }
            }
            Prim::Rectangle { start, end, .. } => {
                r.include(*start);
                r.include(*end);
            }
            Prim::Circle { center, radius, .. } => {
                r.include(Pt::new(center.x - radius, center.y - radius));
                r.include(Pt::new(center.x + radius, center.y + radius));
            }
            Prim::Arc {
                start, mid, end, ..
            } => r.union(&arc_bbox(*start, *mid, *end)),
            Prim::Text { at, .. } => r.include(*at),
        }
    }
    r
}

/// Exact bounding box of a three-point arc.
pub fn arc_bbox(a: Pt, m: Pt, b: Pt) -> Rect {
    let mut r = Rect::from_points(a, b);
    r.include(m);
    let d = 2.0 * (a.x * (m.y - b.y) + m.x * (b.y - a.y) + b.x * (a.y - m.y));
    if d.abs() < 1e-12 {
        return r;
    }
    let sq = |p: Pt| p.x * p.x + p.y * p.y;
    let ux = (sq(a) * (m.y - b.y) + sq(m) * (b.y - a.y) + sq(b) * (a.y - m.y)) / d;
    let uy = (sq(a) * (b.x - m.x) + sq(m) * (a.x - b.x) + sq(b) * (m.x - a.x)) / d;
    let c = Pt::new(ux, uy);
    let rad = c.dist(a);
    let ang = |p: Pt| (p.y - c.y).atan2(p.x - c.x);
    let (sa, ma, ea) = (ang(a), ang(m), ang(b));
    // Whether angle t lies on the arc from sa through ma to ea.
    let norm = |x: f64| x.rem_euclid(std::f64::consts::TAU);
    let ccw_has = |from: f64, to: f64, t: f64| norm(t - from) <= norm(to - from);
    let ccw = ccw_has(sa, ea, ma);
    for k in 0..4 {
        let t = k as f64 * std::f64::consts::FRAC_PI_2;
        let on = if ccw {
            ccw_has(sa, ea, t)
        } else {
            ccw_has(ea, sa, t)
        };
        if on {
            r.include(Pt::new(c.x + rad * t.cos(), c.y + rad * t.sin()));
        }
    }
    r
}

/// Drawing of one sheet instance of a project, with that instance's references and units.
pub fn draw_instance(project: &crate::project::Project, instance: usize) -> SheetDrawing {
    let sch = project.schematic(instance);
    let path = &project.instances[instance].path;
    draw_sheet(sch, &|i| sch.symbols[i].reference_for(path).1, &|i| {
        sch.symbols[i].reference_for(path).0.to_string()
    })
}

/// Drawing of a sheet; `unit_of` and `reference_of` give each symbol's unit and reference in the instance.
pub fn draw_sheet(
    sch: &Schematic,
    unit_of: &dyn Fn(usize) -> u32,
    reference_of: &dyn Fn(usize) -> String,
) -> SheetDrawing {
    let mut symbols = Vec::with_capacity(sch.symbols.len());
    for (i, sym) in sch.symbols.iter().enumerate() {
        let unit = unit_of(i);
        let lib = sch.lib_of(sym);
        let mut body = Vec::new();
        let mut pins = Vec::new();
        if let Some(lib) = lib {
            for g in lib.graphics_of(unit, sym.body_style) {
                body.push(place_shape(sym, &g.shape, &g.stroke, &g.fill));
            }
            for p in placed_pins(lib, sym, unit) {
                let lp = &lib.pins[p.lib_pin];
                pins.push(PinDrawing {
                    lib_pin: p.lib_pin,
                    number: lp.shown_number().to_string(),
                    name: lp.shown_name().to_string(),
                    end: p.end,
                    inner: p.inner,
                    angle: p.angle,
                    length: lp.length,
                    electrical_type: lp.electrical_type.clone(),
                    shape: lp.shape.clone(),
                    hidden: lp.hidden,
                    name_visible: !lib.pin_names_hidden && !lp.shown_name().is_empty(),
                    number_visible: !lib.pin_numbers_hidden,
                    name_offset: lib.pin_names_offset,
                    name_size: lp.name_style.height,
                    number_size: lp.number_style.height,
                });
            }
        }
        let mut bbox = prims_bbox(&body);
        for p in &pins {
            bbox.include(p.end);
            bbox.include(p.inner);
        }
        if bbox.is_empty() {
            bbox = Rect::from_points(sym.at, sym.at);
        }
        symbols.push(SymbolDrawing {
            id: ItemId::new(sym.node, ItemKind::Symbol, i),
            uuid: sym.uuid.clone(),
            lib_id: sym.lib_id.clone(),
            reference: reference_of(i),
            unit,
            unit_count: lib.map_or(1, |l| l.unit_count),
            power: lib.is_some_and(|l| l.power.is_some()),
            dnp: sym.dnp,
            on_board: sym.on_board,
            body,
            pins,
            fields: sym
                .fields
                .iter()
                .map(|f| field_drawing(f, Some(sym)))
                .collect(),
            bbox,
        });
    }
    SheetDrawing {
        paper: sch.paper.clone(),
        symbols,
        lines: sch
            .lines
            .iter()
            .enumerate()
            .map(|(i, l)| LineDrawing {
                id: ItemId::new(
                    l.node,
                    if l.bus { ItemKind::Bus } else { ItemKind::Wire },
                    i,
                ),
                bus: l.bus,
                points: l.points.clone(),
                stroke: l.stroke.clone(),
            })
            .collect(),
        bus_entries: sch
            .bus_entries
            .iter()
            .enumerate()
            .map(|(i, e)| PointDrawing {
                id: ItemId::new(e.node, ItemKind::BusEntry, i),
                at: e.at,
                size: e.size,
            })
            .collect(),
        junctions: sch
            .junctions
            .iter()
            .enumerate()
            .map(|(i, j)| PointDrawing {
                id: ItemId::new(j.node, ItemKind::Junction, i),
                at: j.at,
                size: Pt::new(j.diameter, j.diameter),
            })
            .collect(),
        no_connects: sch
            .no_connects
            .iter()
            .enumerate()
            .map(|(i, n)| PointDrawing {
                id: ItemId::new(n.node, ItemKind::NoConnect, i),
                at: n.at,
                size: Pt::default(),
            })
            .collect(),
        labels: sch
            .labels
            .iter()
            .enumerate()
            .map(|(i, l)| LabelDrawing {
                id: ItemId::new(l.node, ItemKind::Label, i),
                kind: l.kind,
                text: l.text.clone(),
                at: l.at,
                angle: l.angle,
                shape: l.shape.clone(),
                style: l.style.clone(),
                fields: l.fields.iter().map(|f| field_drawing(f, None)).collect(),
            })
            .collect(),
        sheets: sch
            .sheets
            .iter()
            .enumerate()
            .map(|(i, s)| SheetSymbolDrawing {
                id: ItemId::new(s.node, ItemKind::Sheet, i),
                name: s.name.clone(),
                file: s.file.clone(),
                at: s.at,
                size: s.size,
                stroke: s.stroke.clone(),
                fill: s.fill.clone(),
                pins: s
                    .pins
                    .iter()
                    .enumerate()
                    .map(|(k, p)| SheetPinDrawing {
                        pin: k,
                        name: p.name.clone(),
                        shape: p.shape.clone(),
                        at: p.at,
                        angle: p.angle,
                        style: p.style.clone(),
                    })
                    .collect(),
                fields: s.fields.iter().map(|f| field_drawing(f, None)).collect(),
            })
            .collect(),
        texts: sch
            .texts
            .iter()
            .enumerate()
            .map(|(i, t)| TextDrawing {
                id: ItemId::new(t.node, ItemKind::Text, i),
                text: t.text.clone(),
                at: t.at,
                angle: t.angle,
                style: t.style.clone(),
                size: None,
                stroke: None,
                fill: None,
            })
            .chain(sch.text_boxes.iter().enumerate().map(|(i, t)| TextDrawing {
                id: ItemId::new(t.node, ItemKind::TextBox, i),
                text: t.text.clone(),
                at: t.at,
                angle: t.angle,
                style: t.style.clone(),
                size: Some(t.size),
                stroke: Some(t.stroke.clone()),
                fill: Some(t.fill.clone()),
            }))
            .collect(),
        graphics: sch
            .graphics
            .iter()
            .enumerate()
            .map(|(i, g)| GraphicDrawing {
                id: ItemId::new(g.node, ItemKind::Graphic, i),
                prim: sheet_prim(&g.shape, &g.stroke, &g.fill),
            })
            .collect(),
        images: sch
            .images
            .iter()
            .enumerate()
            .map(|(i, im)| PointDrawing {
                id: ItemId::new(im.node, ItemKind::Image, i),
                at: im.at,
                size: Pt::new(im.scale, im.scale),
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arc_bounds_cover_the_bulge() {
        // Half circle of radius 1 from (1,0) through (0,1) to (-1,0).
        let r = arc_bbox(Pt::new(1.0, 0.0), Pt::new(0.0, 1.0), Pt::new(-1.0, 0.0));
        assert!((r.max.y - 1.0).abs() < 1e-9);
        assert!((r.min.y - 0.0).abs() < 1e-9);
        assert!((r.min.x + 1.0).abs() < 1e-9 && (r.max.x - 1.0).abs() < 1e-9);
        // The other half.
        let r = arc_bbox(Pt::new(1.0, 0.0), Pt::new(0.0, -1.0), Pt::new(-1.0, 0.0));
        assert!((r.min.y + 1.0).abs() < 1e-9 && r.max.y.abs() < 1e-9);
    }
}
