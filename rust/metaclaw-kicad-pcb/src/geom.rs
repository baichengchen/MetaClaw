//! Plane geometry in KiCad's board frame: millimetres, x to the right, y down, angles in degrees with a
//! positive angle turning counter-clockwise on screen (KiCad's convention).

use std::f64::consts::PI;

/// Default chord tolerance for arcs and circles (mm): KiCad's default `max_error`.
pub const ARC_TOLERANCE: f64 = 0.005;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pt {
    pub x: f64,
    pub y: f64,
}

impl Pt {
    pub const fn new(x: f64, y: f64) -> Pt {
        Pt { x, y }
    }
    pub fn dist(self, o: Pt) -> f64 {
        (self.x - o.x).hypot(self.y - o.y)
    }
    pub fn plus(self, o: Pt) -> Pt {
        Pt::new(self.x + o.x, self.y + o.y)
    }
    pub fn minus(self, o: Pt) -> Pt {
        Pt::new(self.x - o.x, self.y - o.y)
    }
    pub fn scale(self, k: f64) -> Pt {
        Pt::new(self.x * k, self.y * k)
    }
    /// Rotated by `deg` about the origin in KiCad's sense (counter-clockwise on a y-down screen).
    pub fn rotated(self, deg: f64) -> Pt {
        if deg == 0.0 {
            return self;
        }
        let (s, c) = deg.to_radians().sin_cos();
        Pt::new(self.x * c + self.y * s, -self.x * s + self.y * c)
    }
}

/// Axis-aligned box; `empty()` has min > max.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BBox {
    pub min: Pt,
    pub max: Pt,
}

impl Default for BBox {
    fn default() -> Self {
        BBox::empty()
    }
}

impl BBox {
    pub const fn empty() -> BBox {
        BBox {
            min: Pt::new(f64::INFINITY, f64::INFINITY),
            max: Pt::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }
    pub fn of_points(points: &[Pt]) -> BBox {
        let mut b = BBox::empty();
        for &p in points {
            b.add(p);
        }
        b
    }
    pub fn around(p: Pt, r: f64) -> BBox {
        BBox {
            min: Pt::new(p.x - r, p.y - r),
            max: Pt::new(p.x + r, p.y + r),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y
    }
    pub fn add(&mut self, p: Pt) {
        self.min.x = self.min.x.min(p.x);
        self.min.y = self.min.y.min(p.y);
        self.max.x = self.max.x.max(p.x);
        self.max.y = self.max.y.max(p.y);
    }
    pub fn union(&mut self, o: &BBox) {
        if !o.is_empty() {
            self.add(o.min);
            self.add(o.max);
        }
    }
    pub fn inflate(&self, d: f64) -> BBox {
        BBox {
            min: Pt::new(self.min.x - d, self.min.y - d),
            max: Pt::new(self.max.x + d, self.max.y + d),
        }
    }
    pub fn width(&self) -> f64 {
        (self.max.x - self.min.x).max(0.0)
    }
    pub fn height(&self) -> f64 {
        (self.max.y - self.min.y).max(0.0)
    }
    pub fn area(&self) -> f64 {
        self.width() * self.height()
    }
    pub fn center(&self) -> Pt {
        Pt::new(
            (self.min.x + self.max.x) / 2.0,
            (self.min.y + self.max.y) / 2.0,
        )
    }
    pub fn contains(&self, p: Pt) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }
    pub fn intersects(&self, o: &BBox) -> bool {
        self.min.x <= o.max.x
            && o.min.x <= self.max.x
            && self.min.y <= o.max.y
            && o.min.y <= self.max.y
    }
    pub fn contains_box(&self, o: &BBox) -> bool {
        o.min.x >= self.min.x
            && o.max.x <= self.max.x
            && o.min.y >= self.min.y
            && o.max.y <= self.max.y
    }
}

/// A footprint's placement: footprint-local to board coordinates. KiCad writes the children of a footprint
/// on the back side already mirrored, so the transform is a rotation and a translation only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub origin: Pt,
    pub angle: f64,
    sin: f64,
    cos: f64,
}

impl Placement {
    pub fn new(origin: Pt, angle: f64) -> Placement {
        let (sin, cos) = angle.to_radians().sin_cos();
        Placement {
            origin,
            angle,
            sin,
            cos,
        }
    }
    pub fn identity() -> Placement {
        Placement::new(Pt::default(), 0.0)
    }
    pub fn apply(&self, p: Pt) -> Pt {
        Pt::new(
            self.origin.x + p.x * self.cos + p.y * self.sin,
            self.origin.y - p.x * self.sin + p.y * self.cos,
        )
    }
    /// Board to footprint-local.
    pub fn invert(&self, p: Pt) -> Pt {
        let d = p.minus(self.origin);
        Pt::new(
            d.x * self.cos - d.y * self.sin,
            d.x * self.sin + d.y * self.cos,
        )
    }
}

/// `v` limited to `[lo, hi]` without `f64::clamp`'s panic: a reversed bound or a NaN value gives `lo`
/// (0 when `lo` is NaN). Geometry read from a hostile file may have negative or NaN sizes.
pub fn clamp_safe(v: f64, lo: f64, hi: f64) -> f64 {
    if lo.is_nan() {
        return 0.0;
    }
    if hi.is_nan() || lo > hi || v.is_nan() {
        return lo;
    }
    v.max(lo).min(hi)
}

/// Signed area (shoelace) of a closed ring; positive for a ring that turns clockwise on a y-down screen
/// (counter-clockwise in y-up mathematics).
pub fn signed_area(ring: &[Pt]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        s += a.x * b.y - b.x * a.y;
    }
    s / 2.0
}

/// Even-odd point in ring test.
pub fn point_in_ring(p: Pt, ring: &[Pt]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (ring[i], ring[j]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
        j = i;
    }
    inside
}

pub fn dist_to_segment(p: Pt, a: Pt, b: Pt) -> f64 {
    let d = b.minus(a);
    let l2 = d.x * d.x + d.y * d.y;
    if l2 == 0.0 {
        return p.dist(a);
    }
    let t = (((p.x - a.x) * d.x + (p.y - a.y) * d.y) / l2).clamp(0.0, 1.0);
    p.dist(Pt::new(a.x + t * d.x, a.y + t * d.y))
}

/// Distance from `p` to the boundary of a ring (closed) or polyline (open).
pub fn dist_to_polyline(p: Pt, pts: &[Pt], closed: bool) -> f64 {
    let mut best = f64::INFINITY;
    if pts.len() == 1 {
        return p.dist(pts[0]);
    }
    for w in pts.windows(2) {
        best = best.min(dist_to_segment(p, w[0], w[1]));
    }
    if closed && pts.len() > 2 {
        best = best.min(dist_to_segment(p, pts[pts.len() - 1], pts[0]));
    }
    best
}

/// Centre and radius of the circle through three points; `None` when they are collinear.
pub fn circle_through(a: Pt, b: Pt, c: Pt) -> Option<(Pt, f64)> {
    let d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
    if d.abs() < 1e-12 {
        return None;
    }
    let (a2, b2, c2) = (
        a.x * a.x + a.y * a.y,
        b.x * b.x + b.y * b.y,
        c.x * c.x + c.y * c.y,
    );
    let ux = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d;
    let uy = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d;
    let u = Pt::new(ux, uy);
    Some((u, u.dist(a)))
}

/// Angle step for a chord error of at most `tol` on radius `r`.
fn step_for(r: f64, tol: f64) -> f64 {
    if r > tol {
        2.0 * (1.0 - tol / r).clamp(-1.0, 1.0).acos()
    } else {
        PI / 4.0
    }
    .max(1e-4)
}

/// Points along the arc start -> mid -> end with chord error at most `tol` (both ends included).
pub fn arc_points(start: Pt, mid: Pt, end: Pt, tol: f64) -> Vec<Pt> {
    let mut out = Vec::new();
    arc_points_into(start, mid, end, tol, &mut out);
    out
}

/// Like `arc_points`, appended to `out`.
pub fn arc_points_into(start: Pt, mid: Pt, end: Pt, tol: f64, out: &mut Vec<Pt>) {
    let Some((u, r)) = circle_through(start, mid, end) else {
        out.push(start);
        if mid != start && mid != end {
            out.push(mid);
        }
        out.push(end);
        return;
    };
    // Angles in y-up mathematics (negate y), so a sweep has a definite sign.
    let ang = |p: Pt| (-(p.y - u.y)).atan2(p.x - u.x);
    let (a1, a2, a3) = (ang(start), ang(mid), ang(end));
    let two_pi = 2.0 * PI;
    let mut sweep = (a3 - a1).rem_euclid(two_pi);
    if (a2 - a1).rem_euclid(two_pi) > sweep {
        sweep -= two_pi;
    }
    if start == end {
        sweep = two_pi.copysign(sweep);
    }
    let n = ((sweep.abs() / step_for(r, tol)).ceil() as usize).max(2);
    out.push(start);
    for i in 1..n {
        let a = a1 + sweep * i as f64 / n as f64;
        out.push(Pt::new(u.x + r * a.cos(), u.y - r * a.sin()));
    }
    out.push(end);
}

/// Closed ring approximating a circle (first point not repeated), with chord error at most `tol`.
pub fn circle_points(center: Pt, r: f64, tol: f64) -> Vec<Pt> {
    let n = ((2.0 * PI / step_for(r, tol)).ceil() as usize).max(8);
    (0..n)
        .map(|i| {
            let a = 2.0 * PI * i as f64 / n as f64;
            Pt::new(center.x + r * a.cos(), center.y + r * a.sin())
        })
        .collect()
}

/// Cubic Bezier as a polyline (KiCad's `bezier` / `gr_curve`), ends included.
pub fn bezier_points(p: [Pt; 4], tol: f64) -> Vec<Pt> {
    let len = p[0].dist(p[1]) + p[1].dist(p[2]) + p[2].dist(p[3]);
    let n = ((len / (tol * 20.0).max(1e-3)).sqrt().ceil() as usize).clamp(4, 256);
    (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            let u = 1.0 - t;
            let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            Pt::new(
                a * p[0].x + b * p[1].x + c * p[2].x + d * p[3].x,
                a * p[0].y + b * p[1].y + c * p[2].y + d * p[3].y,
            )
        })
        .collect()
}

/// Ring of a segment of width `w` with round ends (a capsule), as KiCad draws a track.
pub fn capsule(a: Pt, b: Pt, w: f64, tol: f64) -> Vec<Pt> {
    let r = w / 2.0;
    if r <= 0.0 {
        return vec![a, b];
    }
    let d = b.minus(a);
    let len = d.x.hypot(d.y);
    if len < 1e-12 {
        return circle_points(a, r, tol);
    }
    // Direction in screen angle (atan2 on y-down coordinates).
    let base = d.y.atan2(d.x);
    let n = ((PI / step_for(r, tol)).ceil() as usize).max(4);
    let mut out = Vec::with_capacity(2 * n + 2);
    for i in 0..=n {
        let t = base - PI / 2.0 + PI * i as f64 / n as f64;
        out.push(Pt::new(b.x + r * t.cos(), b.y + r * t.sin()));
    }
    for i in 0..=n {
        let t = base + PI / 2.0 + PI * i as f64 / n as f64;
        out.push(Pt::new(a.x + r * t.cos(), a.y + r * t.sin()));
    }
    out
}

/// Arc data of a three-point arc: centre, radius, start angle and signed sweep (radians, y-up sense).
pub fn arc_geometry(start: Pt, mid: Pt, end: Pt) -> Option<(Pt, f64, f64, f64)> {
    let (u, r) = circle_through(start, mid, end)?;
    let ang = |p: Pt| (-(p.y - u.y)).atan2(p.x - u.x);
    let (a1, a2, a3) = (ang(start), ang(mid), ang(end));
    let two_pi = 2.0 * PI;
    let mut sweep = (a3 - a1).rem_euclid(two_pi);
    if (a2 - a1).rem_euclid(two_pi) > sweep {
        sweep -= two_pi;
    }
    Some((u, r, a1, sweep))
}

/// Distance from `p` to the three-point arc (to its curve, not its disc).
pub fn dist_to_arc(p: Pt, start: Pt, mid: Pt, end: Pt) -> f64 {
    let Some((u, r, a1, sweep)) = arc_geometry(start, mid, end) else {
        return dist_to_segment(p, start, end);
    };
    let a = (-(p.y - u.y)).atan2(p.x - u.x);
    let rel = if sweep >= 0.0 {
        (a - a1).rem_euclid(2.0 * PI)
    } else {
        (a1 - a).rem_euclid(2.0 * PI)
    };
    if rel <= sweep.abs() {
        (p.dist(u) - r).abs()
    } else {
        p.dist(start).min(p.dist(end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_never_panics() {
        assert_eq!(clamp_safe(0.5, 0.0, 1.0), 0.5);
        assert_eq!(clamp_safe(2.0, 0.0, 1.0), 1.0);
        assert_eq!(clamp_safe(0.5, 0.0, -1.0), 0.0);
        assert_eq!(clamp_safe(f64::NAN, 0.0, 1.0), 0.0);
        assert_eq!(clamp_safe(0.5, 0.0, f64::NAN), 0.0);
        assert_eq!(clamp_safe(0.5, f64::NAN, 1.0), 0.0);
    }

    #[test]
    fn rotation_follows_kicad() {
        // KiCad: a footprint at 90 degrees puts a local +x offset at board -y (up on screen).
        let p = Placement::new(Pt::new(10.0, 10.0), 90.0).apply(Pt::new(1.0, 0.0));
        assert!((p.x - 10.0).abs() < 1e-12 && (p.y - 9.0).abs() < 1e-12);
        let q = Placement::new(Pt::new(3.0, 4.0), 33.0);
        let back = q.invert(q.apply(Pt::new(1.5, -2.0)));
        assert!(back.dist(Pt::new(1.5, -2.0)) < 1e-12);
    }

    #[test]
    fn arc_tolerance_holds() {
        let s = Pt::new(1.0, 0.0);
        let m = Pt::new(0.0, -1.0);
        let e = Pt::new(-1.0, 0.0);
        let pts = arc_points(s, m, e, 0.001);
        for w in pts.windows(2) {
            let mid = w[0].plus(w[1]).scale(0.5);
            assert!(1.0 - mid.dist(Pt::default()) <= 0.001 + 1e-12);
            assert!((w[0].dist(Pt::default()) - 1.0).abs() < 1e-12);
        }
        // The arc passes through its middle point (y < 0 side).
        assert!(pts.iter().all(|p| p.y <= 1e-12));
        assert!((dist_to_arc(Pt::new(0.0, -2.0), s, m, e) - 1.0).abs() < 1e-12);
        // On the other side the nearest points are the ends.
        assert!((dist_to_arc(Pt::new(0.0, 2.0), s, m, e) - 5f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn rings() {
        let sq = [
            Pt::new(0.0, 0.0),
            Pt::new(2.0, 0.0),
            Pt::new(2.0, 2.0),
            Pt::new(0.0, 2.0),
        ];
        assert_eq!(signed_area(&sq), 4.0);
        assert!(point_in_ring(Pt::new(1.0, 1.0), &sq));
        assert!(!point_in_ring(Pt::new(3.0, 1.0), &sq));
        let c = circle_points(Pt::default(), 1.0, 0.001);
        assert!((signed_area(&c).abs() - PI).abs() < 0.01);
        let cap = capsule(Pt::new(0.0, 0.0), Pt::new(4.0, 0.0), 2.0, 0.001);
        assert!((signed_area(&cap).abs() - (8.0 + PI)).abs() < 0.01);
    }
}
