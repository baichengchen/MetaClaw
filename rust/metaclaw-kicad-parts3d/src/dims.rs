//! Dimensions in the part frame (DESIGN.md 3.1): the body rectangle, pad extents, lead directions, and the
//! affine transforms of instances.

use crate::input::{PadIn, PartIn, pad_number};

/// An axis-aligned rectangle in the part frame (mm), x0 <= x1, y0 <= y1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Rect {
    pub fn of(b: [f64; 4]) -> Option<Rect> {
        if b.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let r = Rect {
            x0: b[0].min(b[2]),
            y0: b[1].min(b[3]),
            x1: b[0].max(b[2]),
            y1: b[1].max(b[3]),
        };
        (r.w() > 0.0 && r.h() > 0.0).then_some(r)
    }
    pub fn w(&self) -> f64 {
        self.x1 - self.x0
    }
    pub fn h(&self) -> f64 {
        self.y1 - self.y0
    }
    pub fn cx(&self) -> f64 {
        (self.x0 + self.x1) / 2.0
    }
    pub fn cy(&self) -> f64 {
        (self.y0 + self.y1) / 2.0
    }
    pub fn area(&self) -> f64 {
        self.w() * self.h()
    }
    pub fn inflate(&self, d: f64) -> Rect {
        Rect {
            x0: self.x0 - d,
            y0: self.y0 - d,
            x1: self.x1 + d,
            y1: self.y1 + d,
        }
    }
    pub fn contains(&self, x: f64, y: f64, tol: f64) -> bool {
        x >= self.x0 - tol && x <= self.x1 + tol && y >= self.y0 - tol && y <= self.y1 + tol
    }
}

/// The body rectangle: the fab box, else the courtyard box shrunk by 0.25 mm per side (per axis unshrunk when
/// that side would fall under 0.5 mm; `unshrunk` keeps the courtyard as it is, for the `box` family), else
/// the pads' box (each pad a square of side max(w, h) around its position). None when nothing has area.
///
/// A fab or courtyard box whose area is under 1 % of the pads' box is not a body outline (a pin-1 dot or a
/// stray mark, e.g. easyeda2kicad footprints with a 0.06 mm fab circle and pads 80 mm apart) and is skipped.
pub fn body_rect(part: &PartIn, pads: &[PadIn], unshrunk: bool) -> Option<Rect> {
    outline_rect(part, pads, unshrunk).or_else(|| pads_rect(pads))
}

/// The body for a leaded package (gull-wing rows): the outline as in `body_rect`, else the rectangle inside
/// the pad rows (`inner_rect`), else the pads' box. Without it, a footprint with no usable fab or courtyard
/// (easyeda2kicad's TSSOP and SOT footprints) got a body over all its pads and therefore no leads at all
/// (referee 2026-11-15, One-Air-Max: 11 parts floating 0.1 mm on their standoff).
pub fn leaded_body_rect(part: &PartIn, pads: &[PadIn]) -> Option<Rect> {
    outline_rect(part, pads, false)
        .or_else(|| inner_rect(pads))
        .or_else(|| pads_rect(pads))
}

/// The rectangle bounded by the inner edges of the pad rows: a pad whose centre lies further out in x than in
/// y (relative to the pads' box) belongs to a left / right row and limits x by its inner edge; the others
/// limit y. An axis with no row keeps the pads' extent. None when the result has no area.
pub fn inner_rect(pads: &[PadIn]) -> Option<Rect> {
    let b = pads_rect(pads)?;
    let (hw, hh) = (b.w() / 2.0, b.h() / 2.0);
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
    );
    let (mut rows_x, mut rows_y) = (false, false);
    let (mut ex0, mut ex1, mut ey0, mut ey1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in pads {
        let (px, py) = (p.at[0] - b.cx(), p.at[1] - b.cy());
        let (ux, uy) = pad_half(p);
        if !(px.is_finite() && py.is_finite()) {
            continue;
        }
        if px.abs() / hw.max(1e-9) > py.abs() / hh.max(1e-9) {
            rows_x = true;
            if px < 0.0 {
                x0 = x0.max(p.at[0] + ux);
            } else {
                x1 = x1.min(p.at[0] - ux);
            }
            ey0 = ey0.min(p.at[1] - uy);
            ey1 = ey1.max(p.at[1] + uy);
        } else {
            rows_y = true;
            if py < 0.0 {
                y0 = y0.max(p.at[1] + uy);
            } else {
                y1 = y1.min(p.at[1] - uy);
            }
            ex0 = ex0.min(p.at[0] - ux);
            ex1 = ex1.max(p.at[0] + ux);
        }
    }
    let (x0, x1) = if rows_x && x0.is_finite() && x1.is_finite() {
        (x0, x1)
    } else if rows_y {
        (ex0, ex1)
    } else {
        (b.x0, b.x1)
    };
    let (y0, y1) = if rows_y && y0.is_finite() && y1.is_finite() {
        (y0, y1)
    } else if rows_x {
        (ey0, ey1)
    } else {
        (b.y0, b.y1)
    };
    Rect::of([x0, y0, x1, y1])
}

fn outline_rect(part: &PartIn, pads: &[PadIn], unshrunk: bool) -> Option<Rect> {
    let pads_area = pads_rect(pads).map_or(0.0, |r| r.area());
    let plausible = |r: &Rect| r.area() >= 0.01 * pads_area;
    if let Some(r) = part.fab.and_then(Rect::of).filter(plausible) {
        return Some(r);
    }
    if let Some(mut r) = part.courtyard.and_then(Rect::of).filter(plausible) {
        if !unshrunk {
            if r.w() - 0.5 >= 0.5 {
                r.x0 += 0.25;
                r.x1 -= 0.25;
            }
            if r.h() - 0.5 >= 0.5 {
                r.y0 += 0.25;
                r.y1 -= 0.25;
            }
        }
        return Some(r);
    }
    None
}

/// The pads' box (each pad a square of side max(w, h) around its position).
pub fn pads_rect(pads: &[PadIn]) -> Option<Rect> {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in pads {
        let r = p.size[0].max(p.size[1]).abs() / 2.0;
        if !(r.is_finite() && p.at[0].is_finite() && p.at[1].is_finite()) {
            continue;
        }
        b[0] = b[0].min(p.at[0] - r);
        b[1] = b[1].min(p.at[1] - r);
        b[2] = b[2].max(p.at[0] + r);
        b[3] = b[3].max(p.at[1] + r);
    }
    Rect::of(b)
}

/// Half extents (x, y) of a pad turned by its part-frame angle.
pub fn pad_half(p: &PadIn) -> (f64, f64) {
    let a = p.angle.to_radians();
    let (w, h) = (p.size[0].abs(), p.size[1].abs());
    let (s, c) = (a.sin().abs(), a.cos().abs());
    ((w * c + h * s) / 2.0, (w * s + h * c) / 2.0)
}

/// The pad of pin 1: number `1`, else `A1`, else the first.
pub fn pin1(pads: &[PadIn]) -> Option<usize> {
    pads.iter()
        .position(|p| p.number & pad_number::ONE != 0)
        .or_else(|| pads.iter().position(|p| p.number & pad_number::A1 != 0))
        .or(if pads.is_empty() { None } else { Some(0) })
}

/// A side of the body rectangle: the outward direction of a lead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Xp,
    Xm,
    Yp,
    Ym,
}

impl Dir {
    /// Angle about z (degrees) that turns +x into this direction.
    pub fn angle(self) -> f64 {
        match self {
            Dir::Xp => 0.0,
            Dir::Yp => 90.0,
            Dir::Xm => 180.0,
            Dir::Ym => 270.0,
        }
    }
    pub fn is_x(self) -> bool {
        matches!(self, Dir::Xp | Dir::Xm)
    }
    /// The outward sign.
    pub fn sign(self) -> f64 {
        match self {
            Dir::Xp | Dir::Yp => 1.0,
            Dir::Xm | Dir::Ym => -1.0,
        }
    }
}

/// The body side nearest to the pad centre (distance to each side as a segment, so a pad beyond a corner
/// belongs to the side it lies beyond most).
pub fn nearest_side(r: &Rect, x: f64, y: f64) -> Dir {
    let off_y = (r.y0 - y).max(y - r.y1).max(0.0);
    let off_x = (r.x0 - x).max(x - r.x1).max(0.0);
    let d = [
        ((x - r.x1).hypot(off_y), Dir::Xp),
        ((x - r.x0).hypot(off_y), Dir::Xm),
        ((y - r.y1).hypot(off_x), Dir::Yp),
        ((y - r.y0).hypot(off_x), Dir::Ym),
    ];
    let mut best = d[0];
    for e in d.iter().skip(1) {
        if e.0 < best.0 {
            best = *e;
        }
    }
    best.1
}

/// A pad seen from a body side: outward coordinates (`u` along the outward direction, `v` across).
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub dir: Dir,
    /// Outward coordinate of the body edge.
    pub edge: f64,
    /// Outward coordinate of the pad centre and half extent along `u`.
    pub pu: f64,
    pub hu: f64,
    /// Lateral coordinate of the pad centre (y for x sides, x for y sides) and half extent across.
    pub pv: f64,
    pub hv: f64,
}

impl Seen {
    pub fn of(r: &Rect, p: &PadIn) -> Seen {
        let dir = nearest_side(r, p.at[0], p.at[1]);
        Seen::with(r, p, dir)
    }
    pub fn with(r: &Rect, p: &PadIn, dir: Dir) -> Seen {
        let (hx, hy) = pad_half(p);
        let s = dir.sign();
        match dir {
            Dir::Xp | Dir::Xm => Seen {
                dir,
                edge: if s > 0.0 { r.x1 } else { -r.x0 },
                pu: s * p.at[0],
                hu: hx,
                pv: p.at[1],
                hv: hy,
            },
            Dir::Yp | Dir::Ym => Seen {
                dir,
                edge: if s > 0.0 { r.y1 } else { -r.y0 },
                pu: s * p.at[1],
                hu: hy,
                pv: p.at[0],
                hv: hx,
            },
        }
    }
    pub fn outer(&self) -> f64 {
        self.pu + self.hu
    }
    pub fn inner(&self) -> f64 {
        self.pu - self.hu
    }
    /// The lead tip: `max(edge + 0.1, outer - 0.3 x len)`.
    pub fn tip(&self) -> f64 {
        (self.edge + 0.1).max(self.outer() - 0.6 * self.hu)
    }
    /// Part-frame (x, y) of an outward coordinate `u` at the lateral coordinate `v`.
    pub fn point(&self, u: f64, v: f64) -> (f64, f64) {
        let s = self.dir.sign();
        if self.dir.is_x() {
            (s * u, v)
        } else {
            (v, s * u)
        }
    }
}

/// An affine transform `q = M v + t` (part frame).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Xf {
    pub m: [[f64; 3]; 3],
    pub t: [f64; 3],
}

const MIN_SCALE: f64 = 1e-3;
/// Largest coordinate or size kept (mm); anything beyond is a hostile file, clamped so f32 stays finite.
pub const MAX_MM: f64 = 1e6;

fn sane(v: f64) -> f64 {
    if v.is_finite() {
        v.abs().clamp(MIN_SCALE, MAX_MM)
    } else {
        MIN_SCALE
    }
}
fn fin(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(-MAX_MM, MAX_MM)
    } else {
        0.0
    }
}

impl Xf {
    /// Scale (sx, sy, sz), then turn by `deg` about z, then move by `t`. Scales are made positive (>= 1e-3)
    /// so det > 0 always.
    pub fn szt(sx: f64, sy: f64, sz: f64, deg: f64, t: [f64; 3]) -> Xf {
        let (s, c) = fin(deg).to_radians().sin_cos();
        let (sx, sy, sz) = (sane(sx), sane(sy), sane(sz));
        Xf {
            m: [
                [c * sx, -s * sy, 0.0],
                [s * sx, c * sy, 0.0],
                [0.0, 0.0, sz],
            ],
            t: [fin(t[0]), fin(t[1]), fin(t[2])],
        }
    }
    /// A unit mesh whose axis is z (cylinders), laid along +x turned by `deg` about z: the mesh's z becomes
    /// the length `len` from `start`, its x and y the diameter `d`, centred at height `zc`.
    pub fn lying(start: (f64, f64), deg: f64, len: f64, d: f64, zc: f64) -> Xf {
        let (s, c) = fin(deg).to_radians().sin_cos();
        let (len, d) = (sane(len), sane(d));
        // Ry(90): (x, y, z) -> (z, y, -x); then Rz(deg).
        // Columns of M: image of unit x = Rz (0, 0, -1) d; unit y = Rz (0, 1, 0) d; unit z = Rz (1, 0, 0) len.
        Xf {
            m: [
                [0.0, -s * d, c * len],
                [0.0, c * d, s * len],
                [-d, 0.0, 0.0],
            ],
            t: [fin(start.0), fin(start.1), fin(zc)],
        }
    }
    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        let m = &self.m;
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + self.t[0],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + self.t[1],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + self.t[2],
        ]
    }
    pub fn det(&self) -> f64 {
        let m = &self.m;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }
    /// The 12 floats of the instance record (three rows `m0 m1 m2 t`).
    pub fn rows(&self) -> [f32; 12] {
        let m = &self.m;
        let t = &self.t;
        [
            m[0][0] as f32,
            m[0][1] as f32,
            m[0][2] as f32,
            t[0] as f32,
            m[1][0] as f32,
            m[1][1] as f32,
            m[1][2] as f32,
            t[1] as f32,
            m[2][0] as f32,
            m[2][1] as f32,
            m[2][2] as f32,
            t[2] as f32,
        ]
    }
    /// The box of the transformed bounds (lo, hi) of a unit mesh.
    pub fn bounds(&self, lo: [f32; 3], hi: [f32; 3]) -> ([f64; 3], [f64; 3]) {
        let mut a = [f64::INFINITY; 3];
        let mut b = [f64::NEG_INFINITY; 3];
        for i in 0..8 {
            let v = [
                if i & 1 == 0 { lo[0] } else { hi[0] } as f64,
                if i & 2 == 0 { lo[1] } else { hi[1] } as f64,
                if i & 4 == 0 { lo[2] } else { hi[2] } as f64,
            ];
            let q = self.apply(v);
            for k in 0..3 {
                a[k] = a[k].min(q[k]);
                b[k] = b[k].max(q[k]);
            }
        }
        (a, b)
    }
}
