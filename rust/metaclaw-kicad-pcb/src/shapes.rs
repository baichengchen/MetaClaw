//! True pad shapes as polygons, and shapes as polylines.

use std::f64::consts::FRAC_PI_2;

use crate::geom::{Pt, arc_points, bezier_points, capsule, circle_points, signed_area};
use crate::model::{Pad, PadShape, Shape};

/// A filled area: an outer ring and holes (rings not closed: the first point is not repeated).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Area {
    pub outer: Vec<Pt>,
    pub holes: Vec<Vec<Pt>>,
}

impl Area {
    pub fn ring(outer: Vec<Pt>) -> Area {
        Area {
            outer,
            holes: Vec::new(),
        }
    }
    pub fn area(&self) -> f64 {
        signed_area(&self.outer).abs()
            - self.holes.iter().map(|h| signed_area(h).abs()).sum::<f64>()
    }
    fn map(&mut self, f: impl Fn(Pt) -> Pt) {
        for p in self.outer.iter_mut() {
            *p = f(*p);
        }
        for h in self.holes.iter_mut() {
            for p in h.iter_mut() {
                *p = f(*p);
            }
        }
    }
}

/// A pad's copper outline in board coordinates.
#[derive(Clone, Debug, PartialEq)]
pub enum PadOutline {
    Circle {
        center: Pt,
        radius: f64,
    },
    /// One or more areas (custom pads have one per primitive plus the anchor; they may overlap).
    Areas(Vec<Area>),
}

fn rect(w: f64, h: f64) -> Vec<Pt> {
    let (a, b) = (w / 2.0, h / 2.0);
    vec![
        Pt::new(-a, -b),
        Pt::new(a, -b),
        Pt::new(a, b),
        Pt::new(-a, b),
    ]
}

fn quarter_steps(r: f64, tol: f64) -> usize {
    if r <= tol {
        return 1;
    }
    let step = 2.0 * (1.0 - tol / r).clamp(-1.0, 1.0).acos();
    ((FRAC_PI_2 / step.max(1e-4)).ceil() as usize).max(1)
}

/// Rectangle `w` x `h` centred on the origin with rounded corners of radius `r` and chamfered corners
/// (bits 1 top-left, 2 top-right, 4 bottom-left, 8 bottom-right) of size `c`.
pub fn round_chamfer_rect(w: f64, h: f64, r: f64, c: f64, chamfer: u8, tol: f64) -> Vec<Pt> {
    let (a, b) = (w / 2.0, h / 2.0);
    let r = crate::geom::clamp_safe(r, 0.0, a.min(b));
    let c = crate::geom::clamp_safe(c, 0.0, a.min(b) * 2.0);
    // Corners in ring order (y down): top-left, top-right, bottom-right, bottom-left, with their bit, the
    // corner point and the directions to the previous and next corners.
    let corners = [
        (1u8, Pt::new(-a, -b), Pt::new(0.0, 1.0), Pt::new(1.0, 0.0)),
        (2u8, Pt::new(a, -b), Pt::new(-1.0, 0.0), Pt::new(0.0, 1.0)),
        (8u8, Pt::new(a, b), Pt::new(0.0, -1.0), Pt::new(-1.0, 0.0)),
        (4u8, Pt::new(-a, b), Pt::new(1.0, 0.0), Pt::new(0.0, -1.0)),
    ];
    let n = quarter_steps(r, tol);
    let mut out = Vec::new();
    for (bit, p, to_prev, to_next) in corners {
        if chamfer & bit != 0 && c > 0.0 {
            out.push(p.plus(to_prev.scale(c)));
            out.push(p.plus(to_next.scale(c)));
        } else if r > 0.0 {
            // Arc around the centre inset by r from both sides.
            let center = p.plus(to_prev.scale(r)).plus(to_next.scale(r));
            let from = p.plus(to_prev.scale(r)).minus(center);
            let to = p.plus(to_next.scale(r)).minus(center);
            for i in 0..=n {
                let t = i as f64 / n as f64 * FRAC_PI_2;
                let v = from.scale(t.cos()).plus(to.scale(t.sin()));
                out.push(center.plus(v));
            }
        } else {
            out.push(p);
        }
    }
    out.dedup();
    if out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    out
}

/// Polygons of a stroked shape of width `w` (each piece of the stroke as its own ring) or of a filled one.
pub fn shape_areas(shape: &Shape, width: f64, fill: bool, tol: f64) -> Vec<Area> {
    let w = width;
    let strokes = |pts: &[Pt], closed: bool| -> Vec<Area> {
        if w <= 0.0 {
            return Vec::new();
        }
        let mut v: Vec<Area> = pts
            .windows(2)
            .map(|s| Area::ring(capsule(s[0], s[1], w, tol)))
            .collect();
        if closed && pts.len() > 2 {
            v.push(Area::ring(capsule(pts[pts.len() - 1], pts[0], w, tol)));
        }
        v
    };
    match shape {
        Shape::Line { a, b } => strokes(&[*a, *b], false),
        Shape::Arc { start, mid, end } => strokes(&arc_points(*start, *mid, *end, tol), false),
        Shape::Bezier { points } => strokes(&bezier_points(*points, tol), false),
        Shape::Circle { center, radius } => {
            if fill {
                vec![Area::ring(circle_points(*center, radius + w / 2.0, tol))]
            } else if w > 0.0 {
                let mut inner = circle_points(*center, (radius - w / 2.0).max(0.0), tol);
                inner.reverse();
                vec![Area {
                    outer: circle_points(*center, radius + w / 2.0, tol),
                    holes: if *radius > w / 2.0 {
                        vec![inner]
                    } else {
                        Vec::new()
                    },
                }]
            } else {
                Vec::new()
            }
        }
        Shape::Rect { a, b } => {
            let ring = vec![*a, Pt::new(b.x, a.y), *b, Pt::new(a.x, b.y)];
            let mut v = if fill {
                vec![Area::ring(ring.clone())]
            } else {
                Vec::new()
            };
            v.extend(strokes(&ring, true));
            v
        }
        Shape::Poly { points } => {
            let mut v = if fill && points.len() >= 3 {
                vec![Area::ring(points.clone())]
            } else {
                Vec::new()
            };
            v.extend(strokes(points, true));
            v
        }
    }
}

/// Polyline of a shape's centre line (closed shapes: first point not repeated; `closed` says so).
pub fn shape_polyline(shape: &Shape, tol: f64) -> (Vec<Pt>, bool) {
    match shape {
        Shape::Line { a, b } => (vec![*a, *b], false),
        Shape::Arc { start, mid, end } => (arc_points(*start, *mid, *end, tol), false),
        Shape::Bezier { points } => (bezier_points(*points, tol), false),
        Shape::Circle { center, radius } => (circle_points(*center, *radius, tol), true),
        Shape::Rect { a, b } => (vec![*a, Pt::new(b.x, a.y), *b, Pt::new(a.x, b.y)], true),
        Shape::Poly { points } => (points.clone(), true),
    }
}

/// The copper outline of a pad in board coordinates: KiCad's shapes (circle, rect, oval, trapezoid,
/// rounded and chamfered rectangle, custom with its primitives and anchor), the pad offset and the pad's
/// absolute orientation applied.
pub fn pad_outline(pad: &Pad, tol: f64) -> PadOutline {
    let (w, h) = pad.size;
    let to_board = |p: Pt| p.plus(pad.offset).rotated(pad.angle).plus(pad.pos);
    let mut areas: Vec<Area> = match pad.shape {
        PadShape::Circle => {
            return PadOutline::Circle {
                center: to_board(Pt::default()),
                radius: w / 2.0,
            };
        }
        PadShape::Rect => vec![Area::ring(rect(w, h))],
        PadShape::Oval => {
            if (w - h).abs() < 1e-12 {
                return PadOutline::Circle {
                    center: to_board(Pt::default()),
                    radius: w / 2.0,
                };
            }
            let d = (w - h).abs() / 2.0;
            let (a, b) = if w > h {
                (Pt::new(-d, 0.0), Pt::new(d, 0.0))
            } else {
                (Pt::new(0.0, -d), Pt::new(0.0, d))
            };
            vec![Area::ring(capsule(a, b, w.min(h), tol))]
        }
        PadShape::Trapezoid => {
            let (dx, dy) = pad.rect_delta.unwrap_or((0.0, 0.0));
            let (hx, hy) = (w / 2.0, h / 2.0);
            let (ddx, ddy) = (dx / 2.0, dy / 2.0);
            vec![Area::ring(vec![
                Pt::new(-hx - ddy, hy + ddx),
                Pt::new(-hx + ddy, -hy - ddx),
                Pt::new(hx - ddy, -hy + ddx),
                Pt::new(hx + ddy, hy - ddx),
            ])]
        }
        PadShape::RoundRect => {
            let m = w.min(h);
            let r = pad.roundrect_rratio.unwrap_or(0.25) * m;
            let c = pad.chamfer_ratio.unwrap_or(0.0) * m;
            vec![Area::ring(round_chamfer_rect(w, h, r, c, pad.chamfer, tol))]
        }
        PadShape::Custom => {
            let mut v = Vec::new();
            match pad.anchor.as_deref() {
                Some("circle") => v.push(Area::ring(circle_points(Pt::default(), w / 2.0, tol))),
                _ => v.push(Area::ring(rect(w, h))),
            }
            for p in &pad.primitives {
                v.extend(shape_areas(&p.shape, p.width, p.fill, tol));
            }
            v
        }
    };
    for a in areas.iter_mut() {
        a.map(to_board);
    }
    PadOutline::Areas(areas)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_and_chamfered() {
        let r = round_chamfer_rect(2.0, 1.0, 0.25, 0.0, 0, 0.0001);
        let exact = 2.0 - (4.0 - std::f64::consts::PI) * 0.0625;
        // Inscribed corners lose at most the chord tolerance times the arc length.
        let lost = exact - signed_area(&r).abs();
        assert!(
            (0.0..0.0001 * 2.0 * std::f64::consts::PI * 0.25).contains(&lost),
            "{lost}"
        );
        let c = round_chamfer_rect(2.0, 1.0, 0.0, 0.25, 15, 0.001);
        assert!((signed_area(&c).abs() - (2.0 - 4.0 * 0.03125)).abs() < 1e-12);
        assert_eq!(c.len(), 8);
        let plain = round_chamfer_rect(2.0, 1.0, 0.0, 0.0, 0, 0.001);
        assert_eq!(plain.len(), 4);
    }
}
