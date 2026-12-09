//! The board outline: Edge.Cuts graphics of the board and of footprints chained into closed polygons with
//! holes.

use crate::geom::{BBox, Pt, arc_points, bezier_points, circle_points, point_in_ring, signed_area};
use crate::model::Shape;

/// Ends closer than this (mm) are joined, as KiCad's outline builder does with its chaining epsilon.
pub const CHAIN_EPSILON: f64 = 0.02;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutlinePolygon {
    /// Outer ring with positive `signed_area` (clockwise on screen); first point not repeated.
    pub outer: Vec<Pt>,
    /// Holes (cut-outs) with negative `signed_area`.
    pub holes: Vec<Vec<Pt>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outline {
    pub polygons: Vec<OutlinePolygon>,
    /// Chains that did not close (an outline KiCad would refuse); empty for a valid board.
    pub open: Vec<Vec<Pt>>,
    /// Indices into `Board::graphics` of the Edge.Cuts graphics used.
    pub graphics: Vec<u32>,
    pub bbox: BBox,
    pub tolerance: f64,
}

impl Outline {
    pub fn area(&self) -> f64 {
        self.polygons
            .iter()
            .map(|p| signed_area(&p.outer) + p.holes.iter().map(|h| signed_area(h)).sum::<f64>())
            .sum()
    }

    /// Whether `p` lies on the board (inside an outer ring and outside its holes).
    pub fn contains(&self, p: Pt) -> bool {
        self.polygons.iter().any(|poly| {
            point_in_ring(p, &poly.outer) && !poly.holes.iter().any(|h| point_in_ring(p, h))
        })
    }

    pub(crate) fn build(shapes: &[(u32, &Shape)], tol: f64) -> Outline {
        let mut out = Outline {
            tolerance: tol,
            ..Outline::default()
        };
        let mut loops: Vec<Vec<Pt>> = Vec::new();
        let mut pieces: Vec<Vec<Pt>> = Vec::new();
        for &(g, s) in shapes {
            out.graphics.push(g);
            match s {
                Shape::Circle { center, radius } => {
                    loops.push(circle_points(*center, *radius, tol))
                }
                Shape::Rect { a, b } => {
                    loops.push(vec![*a, Pt::new(b.x, a.y), *b, Pt::new(a.x, b.y)])
                }
                Shape::Poly { points } => {
                    let mut p = points.clone();
                    if p.len() > 1 && p.first() == p.last() {
                        p.pop();
                    }
                    if p.len() >= 3 {
                        loops.push(p);
                    }
                }
                Shape::Line { a, b } => {
                    if a.dist(*b) > 0.0 {
                        pieces.push(vec![*a, *b]);
                    }
                }
                Shape::Arc { start, mid, end } => pieces.push(arc_points(*start, *mid, *end, tol)),
                Shape::Bezier { points } => pieces.push(bezier_points(*points, tol)),
            }
        }
        chain(pieces, &mut loops, &mut out.open);
        for l in &loops {
            for &p in l {
                out.bbox.add(p);
            }
        }
        out.polygons = nest(loops);
        out
    }
}

fn chain(mut pieces: Vec<Vec<Pt>>, loops: &mut Vec<Vec<Pt>>, open: &mut Vec<Vec<Pt>>) {
    let mut used = vec![false; pieces.len()];
    for i in 0..pieces.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut cur = std::mem::take(&mut pieces[i]);
        loop {
            let start = cur[0];
            let end = *cur.last().unwrap_or(&start);
            if cur.len() > 2 && start.dist(end) <= CHAIN_EPSILON {
                cur.pop();
                loops.push(cur);
                break;
            }
            let mut best: Option<(usize, bool, f64)> = None;
            for (j, p) in pieces.iter().enumerate() {
                if used[j] || p.is_empty() {
                    continue;
                }
                let ds = p[0].dist(end);
                let de = p[p.len() - 1].dist(end);
                let (d, rev) = if ds <= de { (ds, false) } else { (de, true) };
                if d <= CHAIN_EPSILON && best.is_none_or(|b| d < b.2) {
                    best = Some((j, rev, d));
                }
            }
            match best {
                Some((j, rev, _)) => {
                    used[j] = true;
                    let mut p = std::mem::take(&mut pieces[j]);
                    if rev {
                        p.reverse();
                    }
                    cur.extend_from_slice(&p[1..]);
                }
                None => {
                    open.push(cur);
                    break;
                }
            }
        }
    }
}

/// Loops nested into polygons: a loop inside an even number of others is an outer ring, inside an odd
/// number a hole of the smallest outer ring around it.
fn nest(loops: Vec<Vec<Pt>>) -> Vec<OutlinePolygon> {
    let n = loops.len();
    let areas: Vec<f64> = loops.iter().map(|l| signed_area(l).abs()).collect();
    let probe = |l: &Vec<Pt>| {
        // The middle of the first edge: on the loop, so inside every loop that contains it.
        l[0].plus(l[1]).scale(0.5)
    };
    let mut parents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let p = probe(&loops[i]);
        for j in 0..n {
            if i != j && areas[j] > areas[i] && point_in_ring(p, &loops[j]) {
                parents[i].push(j);
            }
        }
    }
    let mut polys: Vec<OutlinePolygon> = Vec::new();
    let mut slot = vec![usize::MAX; n];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]));
    for &i in &order {
        if parents[i].len().is_multiple_of(2) {
            let mut outer = loops[i].clone();
            if signed_area(&outer) < 0.0 {
                outer.reverse();
            }
            slot[i] = polys.len();
            polys.push(OutlinePolygon {
                outer,
                holes: Vec::new(),
            });
        }
    }
    for &i in &order {
        if parents[i].len() % 2 == 1 {
            let owner = parents[i]
                .iter()
                .copied()
                .filter(|&j| parents[j].len().is_multiple_of(2))
                .min_by(|&a, &b| areas[a].total_cmp(&areas[b]));
            if let Some(o) = owner {
                let mut h = loops[i].clone();
                if signed_area(&h) > 0.0 {
                    h.reverse();
                }
                polys[slot[o]].holes.push(h);
            }
        }
    }
    polys
}
