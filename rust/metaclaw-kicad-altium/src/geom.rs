//! Small geometry helpers in f64 (mm or Coord as f64).

/// Circle through three points: (cx, cy, r); None when collinear.
pub fn circle_through(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> Option<(f64, f64, f64)> {
    let d = 2.0 * (a.0 * (b.1 - c.1) + b.0 * (c.1 - a.1) + c.0 * (a.1 - b.1));
    if d.abs() < 1e-18 {
        return None;
    }
    let a2 = a.0 * a.0 + a.1 * a.1;
    let b2 = b.0 * b.0 + b.1 * b.1;
    let c2 = c.0 * c.0 + c.1 * c.1;
    let ux = (a2 * (b.1 - c.1) + b2 * (c.1 - a.1) + c2 * (a.1 - b.1)) / d;
    let uy = (a2 * (c.0 - b.0) + b2 * (a.0 - c.0) + c2 * (b.0 - a.0)) / d;
    Some((ux, uy, ((a.0 - ux).powi(2) + (a.1 - uy).powi(2)).sqrt()))
}

/// Angle of p seen from c, degrees in [0, 360), y up.
pub fn angle_deg(c: (f64, f64), p: (f64, f64)) -> f64 {
    crate::units::norm_deg((p.1 - c.1).atan2(p.0 - c.0).to_degrees())
}

/// Arc through start, mid, end in a y-up frame -> (cx, cy, r, start_angle, end_angle) running CCW.
pub fn arc_ccw(s: (f64, f64), m: (f64, f64), e: (f64, f64)) -> Option<(f64, f64, f64, f64, f64)> {
    let (cx, cy, r) = circle_through(s, m, e)?;
    let cross = (m.0 - s.0) * (e.1 - s.1) - (m.1 - s.1) * (e.0 - s.0);
    let (a, b) = if cross > 0.0 { (s, e) } else { (e, s) };
    // cross > 0: s -> m -> e turns left = counter-clockwise
    Some((cx, cy, r, angle_deg((cx, cy), a), angle_deg((cx, cy), b)))
}

/// Signed area (shoelace), positive for CCW in a y-up frame.
pub fn signed_area(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..n {
        let (x1, y1) = pts[i];
        let (x2, y2) = pts[(i + 1) % n];
        s += x1 * y2 - x2 * y1;
    }
    s / 2.0
}

/// Convex hull (Andrew's monotone chain), CCW, no repeated point.
pub fn convex_hull(points: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut p: Vec<(f64, f64)> = points
        .iter()
        .copied()
        .filter(|q| q.0.is_finite() && q.1.is_finite())
        .collect();
    p.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut lower: Vec<(f64, f64)> = Vec::new();
    for &q in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], q) <= 0.0 {
            lower.pop();
        }
        lower.push(q);
    }
    let mut upper: Vec<(f64, f64)> = Vec::new();
    for &q in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], q) <= 0.0 {
            upper.pop();
        }
        upper.push(q);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Points of a circle (n segments).
pub fn circle_points(c: (f64, f64), r: f64, n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            (c.0 + r * a.cos(), c.1 + r * a.sin())
        })
        .collect()
}

/// Even-odd point-in-polygon test on integer points (boundary points may go either way).
pub fn point_in_ring(p: crate::units::Point, ring: &[crate::units::Point]) -> bool {
    let n = ring.len();
    let mut inside = false;
    let (px, py) = (p.x as f64, p.y as f64);
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        let (ax, ay, bx, by) = (a.x as f64, a.y as f64, b.x as f64, b.y as f64);
        if (ay > py) != (by > py) && px < ax + (py - ay) * (bx - ax) / (by - ay) {
            inside = !inside;
        }
    }
    inside
}

/// Rotate (x, y) by deg counter-clockwise (y up).
pub fn rotate(p: (f64, f64), deg: f64) -> (f64, f64) {
    let (s, c) = deg.to_radians().sin_cos();
    (p.0 * c - p.1 * s, p.0 * s + p.1 * c)
}

/// Even-odd point-in-polygon test in f64.
pub fn point_in_ring_f(p: (f64, f64), ring: &[(f64, f64)]) -> bool {
    let n = ring.len();
    let mut inside = false;
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        if (a.1 > p.1) != (b.1 > p.1) && p.0 < a.0 + (p.1 - a.1) * (b.0 - a.0) / (b.1 - a.1) {
            inside = !inside;
        }
    }
    inside
}

/// One area of a polygon union: the outer ring (positive [`signed_area`]) and its holes (negative).
#[derive(Clone, Debug, PartialEq)]
pub struct UnionArea {
    pub outer: Vec<(f64, f64)>,
    pub holes: Vec<Vec<(f64, f64)>>,
}

/// Union of simple polygons (rings without holes, either orientation, overlapping or touching), as pcbnew's merged
/// outline of a custom pad: every edge is cut where it meets another ring, a piece is kept when the point just
/// outside it lies in no ring (one copy of edges two rings share on the same side; none of edges they share from
/// opposite sides), and the pieces are chained into rings. `eps` is the length below which two points are one
/// (the caller's unit; 1e-6 for millimetres). Collinear vertices are dropped from the result.
///
/// A ring that crosses or touches itself (a bow tie) is first cut into its simple loops ([`simple_loops`]), each
/// counted as area whichever way it runs, so no loop is lost because the ring's signed area cancels (polish review,
/// 2026-11-15: a bow tie of two 0.25 mm2 triangles has signed area 0 and was dropped whole).
pub fn polygon_union(rings: &[Vec<(f64, f64)>], eps: f64) -> Vec<UnionArea> {
    // normalised rings: no repeated points, positive orientation, at least three points
    let mut rs: Vec<Vec<(f64, f64)>> = Vec::new();
    let split: Vec<Vec<(f64, f64)>> = rings.iter().flat_map(|r| simple_loops(r, eps)).collect();
    for r in &split {
        let mut v: Vec<(f64, f64)> = Vec::with_capacity(r.len());
        for &p in r {
            if !(p.0.is_finite() && p.1.is_finite()) {
                continue;
            }
            if v.last()
                .is_none_or(|q: &(f64, f64)| (q.0 - p.0).abs() > eps || (q.1 - p.1).abs() > eps)
            {
                v.push(p);
            }
        }
        while v.len() > 1 {
            let (f, l) = (v[0], v[v.len() - 1]);
            if (f.0 - l.0).abs() <= eps && (f.1 - l.1).abs() <= eps {
                v.pop();
            } else {
                break;
            }
        }
        if v.len() < 3 || signed_area(&v).abs() <= eps * eps {
            continue;
        }
        if signed_area(&v) < 0.0 {
            v.reverse();
        }
        rs.push(v);
    }
    if rs.len() <= 1 {
        return rs
            .into_iter()
            .map(|outer| UnionArea {
                outer: drop_collinear(outer, eps),
                holes: vec![],
            })
            .collect();
    }
    // edges with their cut points (parameter along the edge, the point itself, shared by both edges of a crossing)
    struct Edge {
        a: (f64, f64),
        b: (f64, f64),
        ring: usize,
        cuts: Vec<(f64, (f64, f64))>,
    }
    let mut edges: Vec<Edge> = Vec::new();
    for (ri, r) in rs.iter().enumerate() {
        for i in 0..r.len() {
            edges.push(Edge {
                a: r[i],
                b: r[(i + 1) % r.len()],
                ring: ri,
                cuts: vec![],
            });
        }
    }
    let bbox = |e: &Edge| {
        (
            e.a.0.min(e.b.0) - eps,
            e.a.1.min(e.b.1) - eps,
            e.a.0.max(e.b.0) + eps,
            e.a.1.max(e.b.1) + eps,
        )
    };
    let param = |e: &Edge, p: (f64, f64)| {
        let (dx, dy) = (e.b.0 - e.a.0, e.b.1 - e.a.1);
        ((p.0 - e.a.0) * dx + (p.1 - e.a.1) * dy) / (dx * dx + dy * dy)
    };
    let dist_to = |e: &Edge, p: (f64, f64)| {
        let t = param(e, p).clamp(0.0, 1.0);
        let q = (e.a.0 + t * (e.b.0 - e.a.0), e.a.1 + t * (e.b.1 - e.a.1));
        ((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)).sqrt()
    };
    for i in 0..edges.len() {
        for j in i + 1..edges.len() {
            if edges[i].ring == edges[j].ring {
                continue;
            }
            let (bi, bj) = (bbox(&edges[i]), bbox(&edges[j]));
            if bi.2 < bj.0 || bj.2 < bi.0 || bi.3 < bj.1 || bj.3 < bi.1 {
                continue;
            }
            // end points of one edge that lie on the other (touching, collinear overlaps)
            let mut found: Vec<(f64, f64)> = Vec::new();
            for p in [edges[j].a, edges[j].b] {
                if dist_to(&edges[i], p) <= eps {
                    found.push(p);
                }
            }
            for p in [edges[i].a, edges[i].b] {
                if dist_to(&edges[j], p) <= eps {
                    found.push(p);
                }
            }
            // a proper crossing
            let (p, r) = (
                edges[i].a,
                (edges[i].b.0 - edges[i].a.0, edges[i].b.1 - edges[i].a.1),
            );
            let (q, s) = (
                edges[j].a,
                (edges[j].b.0 - edges[j].a.0, edges[j].b.1 - edges[j].a.1),
            );
            let den = r.0 * s.1 - r.1 * s.0;
            if den.abs() > 1e-18 {
                let t = ((q.0 - p.0) * s.1 - (q.1 - p.1) * s.0) / den;
                let u = ((q.0 - p.0) * r.1 - (q.1 - p.1) * r.0) / den;
                if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                    found.push((p.0 + t * r.0, p.1 + t * r.1));
                }
            }
            for x in found {
                let (ti, tj) = (param(&edges[i], x), param(&edges[j], x));
                edges[i].cuts.push((ti, x));
                edges[j].cuts.push((tj, x));
            }
        }
    }
    // pieces on the boundary of the union
    let key = |p: (f64, f64)| ((p.0 / eps).round() as i64, (p.1 / eps).round() as i64);
    let mut pieces: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut seen: std::collections::HashSet<((i64, i64), (i64, i64))> = Default::default();
    for e in &edges {
        let mut pts: Vec<(f64, (f64, f64))> = vec![(0.0, e.a), (1.0, e.b)];
        pts.extend(e.cuts.iter().filter(|c| c.0 > 0.0 && c.0 < 1.0).copied());
        pts.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        for w in pts.windows(2) {
            let (a, b) = (w[0].1, w[1].1);
            let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
            if len <= eps || key(a) == key(b) {
                continue;
            }
            let m = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
            // left of the direction is inside a positively oriented ring: probe a little to the right
            let off = (eps * 20.0).min(len / 4.0);
            let out = (m.0 + (b.1 - a.1) / len * off, m.1 - (b.0 - a.0) / len * off);
            if rs
                .iter()
                .enumerate()
                .any(|(ri, r)| ri != e.ring && point_in_ring_f(out, r))
            {
                continue;
            }
            if seen.insert((key(a), key(b))) {
                pieces.push((a, b));
            }
        }
    }
    // chain the pieces into rings
    let mut from: std::collections::HashMap<(i64, i64), Vec<usize>> = Default::default();
    for (i, p) in pieces.iter().enumerate() {
        from.entry(key(p.0)).or_default().push(i);
    }
    let mut used = vec![false; pieces.len()];
    let mut loops: Vec<Vec<(f64, f64)>> = Vec::new();
    for start in 0..pieces.len() {
        if used[start] {
            continue;
        }
        let mut ring = vec![pieces[start].0];
        used[start] = true;
        let mut cur = start;
        let first = key(pieces[start].0);
        for _ in 0..pieces.len() {
            let end = pieces[cur].1;
            if key(end) == first {
                break;
            }
            ring.push(end);
            let next = from
                .get(&key(end))
                .and_then(|v| v.iter().copied().find(|&k| !used[k]));
            match next {
                Some(k) => {
                    used[k] = true;
                    cur = k;
                }
                None => break,
            }
        }
        let ring = drop_collinear(ring, eps);
        if ring.len() >= 3 && signed_area(&ring).abs() > eps * eps {
            loops.push(ring);
        }
    }
    let mut out: Vec<UnionArea> = loops
        .iter()
        .filter(|r| signed_area(r) > 0.0)
        .map(|r| UnionArea {
            outer: r.clone(),
            holes: vec![],
        })
        .collect();
    for h in loops.iter().filter(|r| signed_area(r) < 0.0) {
        // the smallest outer ring that holds the hole's first point
        let mut best: Option<(usize, f64)> = None;
        for (i, a) in out.iter().enumerate() {
            let area = signed_area(&a.outer);
            if point_in_ring_f(h[0], &a.outer) && best.is_none_or(|b| area < b.1) {
                best = Some((i, area));
            }
        }
        if let Some((i, _)) = best {
            out[i].holes.push(h.clone());
        }
    }
    out
}

/// The simple loops of a ring: the ring cut wherever it passes through one of its own points again or two of its
/// edges cross (a bow tie gives its two triangles). A simple ring comes back as it is. Non-finite points are
/// dropped. At most `MAX_LOOP_SPLITS` cuts are made; what is left then is returned uncut.
pub fn simple_loops(ring: &[(f64, f64)], eps: f64) -> Vec<Vec<(f64, f64)>> {
    const MAX_LOOP_SPLITS: usize = 4096;
    /// Vertex index before the cut, vertex / edge index where the ring comes back, the crossing point (None: a
    /// vertex met twice).
    type Cut = (usize, usize, Option<(f64, f64)>);
    let same = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() <= eps && (a.1 - b.1).abs() <= eps;
    let mut first: Vec<(f64, f64)> = Vec::with_capacity(ring.len());
    for &p in ring {
        if p.0.is_finite() && p.1.is_finite() && first.last().is_none_or(|&q| !same(q, p)) {
            first.push(p);
        }
    }
    while first.len() > 1 && same(first[0], first[first.len() - 1]) {
        first.pop();
    }
    let mut work = vec![first];
    let mut done: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut cuts = 0usize;
    while let Some(r) = work.pop() {
        let n = r.len();
        if n < 3 {
            continue;
        }
        if n == 3 || cuts >= MAX_LOOP_SPLITS {
            done.push(r);
            continue;
        }
        // (i, j, point): the ring leaves the point after vertex i and comes back to it at edge / vertex j
        let mut cut: Option<Cut> = None;
        'search: for i in 0..n {
            for j in i + 1..n {
                if same(r[i], r[j]) {
                    cut = Some((i, j, None));
                    break 'search;
                }
            }
        }
        if cut.is_none() {
            'cross: for i in 0..n {
                let (a, b) = (r[i], r[(i + 1) % n]);
                for j in i + 2..n {
                    if i == 0 && j == n - 1 {
                        continue; // neighbours around the end of the list
                    }
                    let (c, d) = (r[j], r[(j + 1) % n]);
                    let (rx, ry, sx, sy) = (b.0 - a.0, b.1 - a.1, d.0 - c.0, d.1 - c.1);
                    let den = rx * sy - ry * sx;
                    if den.abs() <= 1e-18 {
                        continue;
                    }
                    let t = ((c.0 - a.0) * sy - (c.1 - a.1) * sx) / den;
                    let u = ((c.0 - a.0) * ry - (c.1 - a.1) * rx) / den;
                    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                        cut = Some((i, j, Some((a.0 + t * rx, a.1 + t * ry))));
                        break 'cross;
                    }
                }
            }
        }
        match cut {
            None => done.push(r),
            Some((i, j, x)) => {
                cuts += 1;
                // inner loop: (x,) v[i+1] .. v[j]; outer loop: v[0] .. v[i], (x,) v[j+1] ..
                let mut inner: Vec<(f64, f64)> = Vec::new();
                let mut outer: Vec<(f64, f64)> = r[..=i].to_vec();
                match x {
                    Some(x) => {
                        inner.push(x);
                        inner.extend_from_slice(&r[i + 1..=j]);
                        outer.push(x);
                    }
                    // the same point twice: v[i] .. v[j-1] closes on itself
                    None => inner.extend_from_slice(&r[i + 1..=j]),
                }
                outer.extend_from_slice(&r[j + 1..]);
                for mut l in [inner, outer] {
                    l.dedup_by(|p, q| same(*p, *q));
                    while l.len() > 1 && same(l[0], l[l.len() - 1]) {
                        l.pop();
                    }
                    // a cut that does not shorten the ring (a crossing in a shared end point) is not repeated
                    if l.len() < n {
                        work.push(l);
                    } else {
                        done.push(l);
                    }
                }
            }
        }
    }
    done
}

/// Drop points that lie on the line through their neighbours.
fn drop_collinear(mut r: Vec<(f64, f64)>, eps: f64) -> Vec<(f64, f64)> {
    let mut changed = true;
    while changed && r.len() > 3 {
        changed = false;
        let n = r.len();
        for i in 0..n {
            let (a, b, c) = (r[(i + n - 1) % n], r[i], r[(i + 1) % n]);
            let (ux, uy, vx, vy) = (b.0 - a.0, b.1 - a.1, c.0 - b.0, c.1 - b.1);
            let lu = (ux * ux + uy * uy).sqrt();
            let lv = (vx * vx + vy * vy).sqrt();
            let cross = ux * vy - uy * vx;
            if lu <= eps
                || lv <= eps
                || (cross.abs() <= eps * lu.max(lv) && ux * vx + uy * vy > 0.0)
            {
                r.remove(i);
                changed = true;
                break;
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arcs_and_circles() {
        let (cx, cy, r) = circle_through((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)).unwrap();
        assert!(cx.abs() < 1e-12 && cy.abs() < 1e-12 && (r - 1.0).abs() < 1e-12);
        // CCW quarter from +x to +y
        let (_, _, _, a, b) = arc_ccw(
            (1.0, 0.0),
            (
                std::f64::consts::FRAC_1_SQRT_2,
                std::f64::consts::FRAC_1_SQRT_2,
            ),
            (0.0, 1.0),
        )
        .unwrap();
        assert!((a - 0.0).abs() < 1e-9 && (b - 90.0).abs() < 1e-9);
        // same arc given clockwise: start and end swap so the arc still runs CCW
        let (_, _, _, a, b) = arc_ccw(
            (0.0, 1.0),
            (
                std::f64::consts::FRAC_1_SQRT_2,
                std::f64::consts::FRAC_1_SQRT_2,
            ),
            (1.0, 0.0),
        )
        .unwrap();
        assert!((a - 0.0).abs() < 1e-9 && (b - 90.0).abs() < 1e-9);
        assert!(circle_through((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)).is_none());
    }

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<(f64, f64)> {
        vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    }

    fn total(u: &[UnionArea]) -> f64 {
        u.iter()
            .map(|a| signed_area(&a.outer) + a.holes.iter().map(|h| signed_area(h)).sum::<f64>())
            .sum()
    }

    #[test]
    fn union_of_overlapping_touching_and_apart() {
        // two overlapping squares: one outline of area 4 + 4 - 1
        let u = polygon_union(&[rect(0.0, 0.0, 2.0, 2.0), rect(1.0, 1.0, 3.0, 3.0)], 1e-9);
        assert_eq!(u.len(), 1);
        assert!((total(&u) - 7.0).abs() < 1e-9, "{u:?}");
        assert_eq!(u[0].outer.len(), 8);
        // squares sharing an edge (opposite sides): one rectangle, the shared edge gone, collinear points dropped
        let u = polygon_union(&[rect(0.0, 0.0, 1.0, 1.0), rect(1.0, 0.0, 2.0, 1.0)], 1e-9);
        assert_eq!(u.len(), 1);
        assert_eq!(u[0].outer.len(), 4, "{u:?}");
        assert!((total(&u) - 2.0).abs() < 1e-9);
        // the same square twice, one given clockwise: one square
        let mut cw = rect(0.0, 0.0, 1.0, 1.0);
        cw.reverse();
        let u = polygon_union(&[rect(0.0, 0.0, 1.0, 1.0), cw], 1e-9);
        assert_eq!(u.len(), 1);
        assert!((total(&u) - 1.0).abs() < 1e-9);
        // a square inside another: the outer one
        let u = polygon_union(&[rect(0.0, 0.0, 4.0, 4.0), rect(1.0, 1.0, 2.0, 2.0)], 1e-9);
        assert_eq!(u.len(), 1);
        assert!((total(&u) - 16.0).abs() < 1e-9);
        // apart: two areas
        let u = polygon_union(&[rect(0.0, 0.0, 1.0, 1.0), rect(3.0, 0.0, 4.0, 1.0)], 1e-9);
        assert_eq!(u.len(), 2);
        // a ring of four bars leaves a hole
        let u = polygon_union(
            &[
                rect(0.0, 0.0, 3.0, 1.0),
                rect(0.0, 2.0, 3.0, 3.0),
                rect(0.0, 0.0, 1.0, 3.0),
                rect(2.0, 0.0, 3.0, 3.0),
            ],
            1e-9,
        );
        assert_eq!(u.len(), 1);
        assert_eq!(u[0].holes.len(), 1, "{u:?}");
        assert!((total(&u) - 8.0).abs() < 1e-9);
        // a cross of two bars (edges crossing in their interiors)
        let u = polygon_union(
            &[rect(-3.0, -1.0, 3.0, 1.0), rect(-1.0, -3.0, 1.0, 3.0)],
            1e-9,
        );
        assert_eq!(u.len(), 1);
        assert_eq!(u[0].outer.len(), 12);
        assert!((total(&u) - 20.0).abs() < 1e-9);
        // a bow tie (signed area 0) beside a square: its two triangles are kept, 0.25 + 0.25 + 1
        let bow = vec![(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)];
        assert_eq!(simple_loops(&bow, 1e-9).len(), 2);
        let u = polygon_union(&[bow.clone(), rect(5.0, 0.0, 6.0, 1.0)], 1e-9);
        assert!((total(&u) - 1.5).abs() < 1e-9, "{u:?}");
        // alone too, and a ring through one of its own points twice (two squares joined at a corner)
        assert!((total(&polygon_union(&[bow], 1e-9)) - 0.5).abs() < 1e-9);
        let pinched = vec![
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (2.0, 1.0),
            (2.0, 2.0),
            (1.0, 2.0),
            (1.0, 1.0),
            (0.0, 1.0),
        ];
        assert_eq!(simple_loops(&pinched, 1e-9).len(), 2);
        assert!((total(&polygon_union(&[pinched], 1e-9)) - 2.0).abs() < 1e-9);
        // a simple ring is one loop; garbage is none or itself, never a panic
        assert_eq!(simple_loops(&rect(0.0, 0.0, 1.0, 1.0), 1e-9).len(), 1);
        assert!(simple_loops(&[(f64::NAN, 0.0), (1.0, f64::INFINITY)], 1e-9).is_empty());
        let _ = polygon_union(&[vec![(0.0, 0.0); 50], rect(0.0, 0.0, 1.0, 1.0)], 0.0);
        // degenerate input is dropped, a single ring comes back as it is
        assert!(polygon_union(&[vec![(0.0, 0.0), (1.0, 1.0)]], 1e-9).is_empty());
        assert_eq!(polygon_union(&[rect(0.0, 0.0, 1.0, 1.0)], 1e-9).len(), 1);
    }

    #[test]
    fn hull_and_area() {
        let h = convex_hull(&[
            (0.0, 0.0),
            (2.0, 0.0),
            (1.0, 1.0),
            (2.0, 2.0),
            (0.0, 2.0),
            (1.0, 0.0),
        ]);
        assert_eq!(h.len(), 4);
        assert!((signed_area(&h) - 4.0).abs() < 1e-12);
        let cw: Vec<_> = h.iter().rev().copied().collect();
        assert!((signed_area(&cw) + 4.0).abs() < 1e-12);
    }
}
