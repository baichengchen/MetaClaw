//! The unit-mesh catalogue (DESIGN.md 4.1, INTERFACE.md 3.1): twelve small closed meshes, the same for every
//! board of a version. Every part is a handful of instances of them.
//!
//! Winding: counter-clockwise seen from outside in the mesh's own right-handed x, y, z (the face normal
//! `(b - a) x (c - a)` points out). Every face is built with its outward direction and its triangles are
//! oriented against it, so the rule holds by construction; `tests/mesh.rs` checks it.

use std::sync::OnceLock;

use crate::material::{INSTANCE, TIN};

/// Mesh numbers of version 1 (the order of `catalogue()`).
pub mod id {
    pub const BOX: u8 = 0;
    pub const MOLDED: u8 = 1;
    pub const CHIP15: u8 = 2;
    pub const CHIP22: u8 = 3;
    pub const CHIP30: u8 = 4;
    pub const ROUNDBOX: u8 = 5;
    pub const CYL16: u8 = 6;
    pub const CYL8: u8 = 7;
    pub const BALL: u8 = 8;
    pub const GULL: u8 = 9;
    pub const DOME: u8 = 10;
    pub const DISC: u8 = 11;
    pub const COUNT: usize = 12;
}

#[derive(Clone, Debug, PartialEq)]
pub struct UnitMesh {
    pub name: &'static str,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// Material class per vertex; 0 = take the instance's.
    pub material: Vec<u8>,
    /// Triangles, local vertex indices.
    pub indices: Vec<[u32; 3]>,
    /// Whether the mesh is convex (the face-normal test of `tests/mesh.rs` applies).
    pub convex: bool,
    /// Bounding box (min, max) of the positions.
    pub bounds: ([f32; 3], [f32; 3]),
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l > 0.0 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[derive(Default)]
struct Mb {
    p: Vec<V3>,
    n: Vec<V3>,
    m: Vec<u8>,
    t: Vec<[u32; 3]>,
}

impl Mb {
    fn vert(&mut self, p: V3, n: V3, m: u8) -> u32 {
        self.p.push(p);
        self.n.push(unit(n));
        self.m.push(m);
        (self.p.len() - 1) as u32
    }
    /// A triangle oriented so that its face normal points along `out`.
    fn tri(&mut self, a: u32, b: u32, c: u32, out: V3) {
        let (pa, pb, pc) = (self.p[a as usize], self.p[b as usize], self.p[c as usize]);
        if dot(cross(sub(pb, pa), sub(pc, pa)), out) >= 0.0 {
            self.t.push([a, b, c]);
        } else {
            self.t.push([a, c, b]);
        }
    }
    /// A flat convex polygon (points in order around it), fanned, normal `out`.
    fn flat(&mut self, pts: &[V3], out: V3, m: u8) {
        let v: Vec<u32> = pts.iter().map(|&p| self.vert(p, out, m)).collect();
        for i in 1..v.len().saturating_sub(1) {
            self.tri(v[0], v[i], v[i + 1], out);
        }
    }
    /// An axis-aligned cuboid, six flat faces of material `m`.
    fn cuboid(&mut self, lo: V3, hi: V3, m: u8) {
        let [x0, y0, z0] = lo;
        let [x1, y1, z1] = hi;
        self.flat(
            &[[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]],
            [0.0, 0.0, -1.0],
            m,
        );
        self.flat(
            &[[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
            m,
        );
        self.flat(
            &[[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
            m,
        );
        self.flat(
            &[[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 1.0, 0.0],
            m,
        );
        self.flat(
            &[[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]],
            [-1.0, 0.0, 0.0],
            m,
        );
        self.flat(
            &[[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
            [1.0, 0.0, 0.0],
            m,
        );
    }
    fn finish(self, name: &'static str, convex: bool) -> UnitMesh {
        let f = |v: &V3| [v[0] as f32, v[1] as f32, v[2] as f32];
        let positions: Vec<[f32; 3]> = self.p.iter().map(f).collect();
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        UnitMesh {
            name,
            positions,
            normals: self.n.iter().map(f).collect(),
            material: self.m,
            indices: self.t,
            convex,
            bounds: (lo, hi),
        }
    }
}

fn mesh_box() -> UnitMesh {
    let mut b = Mb::default();
    b.cuboid([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], INSTANCE);
    b.finish("box", true)
}

/// Box with a chamfer on the top edges: inset 0.1 at z = 1, from z = 0.88.
fn mesh_molded() -> UnitMesh {
    let (zc, i) = (0.88, 0.4);
    let mut b = Mb::default();
    let m = INSTANCE;
    b.flat(
        &[
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
        [0.0, 0.0, -1.0],
        m,
    );
    b.flat(
        &[[-i, -i, 1.0], [i, -i, 1.0], [i, i, 1.0], [-i, i, 1.0]],
        [0.0, 0.0, 1.0],
        m,
    );
    // Four sides (z 0..zc) and four chamfers (zc..1), by the outward direction (dx, dy).
    for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        // Two corners of the side, along the edge: e = (-dy, dx).
        let (ex, ey) = (-dy, dx);
        let c = |r: f64, s: f64, z: f64| -> V3 { [dx * r + ex * s, dy * r + ey * s, z] };
        b.flat(
            &[
                c(0.5, -0.5, 0.0),
                c(0.5, 0.5, 0.0),
                c(0.5, 0.5, zc),
                c(0.5, -0.5, zc),
            ],
            [dx, dy, 0.0],
            m,
        );
        let slope = [dx * (1.0 - zc), dy * (1.0 - zc), 0.5 - i];
        b.flat(
            &[
                c(0.5, -0.5, zc),
                c(0.5, 0.5, zc),
                c(i, i, 1.0),
                c(i, -i, 1.0),
            ],
            slope,
            m,
        );
    }
    b.finish("molded", true)
}

/// Box in three x segments: tin end / body / tin end; `e` the end fraction of the length.
fn mesh_chip(name: &'static str, e: f64) -> UnitMesh {
    let xs = [-0.5, -0.5 + e, 0.5 - e, 0.5];
    let mut b = Mb::default();
    for s in 0..3 {
        let m = if s == 1 { INSTANCE } else { TIN };
        let (x0, x1) = (xs[s], xs[s + 1]);
        b.flat(
            &[
                [x0, -0.5, 0.0],
                [x1, -0.5, 0.0],
                [x1, 0.5, 0.0],
                [x0, 0.5, 0.0],
            ],
            [0.0, 0.0, -1.0],
            m,
        );
        b.flat(
            &[
                [x0, -0.5, 1.0],
                [x1, -0.5, 1.0],
                [x1, 0.5, 1.0],
                [x0, 0.5, 1.0],
            ],
            [0.0, 0.0, 1.0],
            m,
        );
        b.flat(
            &[
                [x0, -0.5, 0.0],
                [x1, -0.5, 0.0],
                [x1, -0.5, 1.0],
                [x0, -0.5, 1.0],
            ],
            [0.0, -1.0, 0.0],
            m,
        );
        b.flat(
            &[
                [x0, 0.5, 0.0],
                [x1, 0.5, 0.0],
                [x1, 0.5, 1.0],
                [x0, 0.5, 1.0],
            ],
            [0.0, 1.0, 0.0],
            m,
        );
    }
    b.flat(
        &[
            [-0.5, -0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [-0.5, 0.5, 1.0],
            [-0.5, -0.5, 1.0],
        ],
        [-1.0, 0.0, 0.0],
        TIN,
    );
    b.flat(
        &[
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 1.0],
            [0.5, -0.5, 1.0],
        ],
        [1.0, 0.0, 0.0],
        TIN,
    );
    b.finish(name, true)
}

/// Box with four rounded vertical edges (4 segments per corner, radius 0.25), flat-shaded.
fn mesh_roundbox() -> UnitMesh {
    let r = 0.25;
    let mut ring: Vec<(f64, f64)> = Vec::new();
    for (k, (cx, cy)) in [
        (0.5 - r, 0.5 - r),
        (-(0.5 - r), 0.5 - r),
        (-(0.5 - r), -(0.5 - r)),
        (0.5 - r, -(0.5 - r)),
    ]
    .iter()
    .enumerate()
    {
        for s in 0..=4 {
            let a = (k as f64 * 90.0 + s as f64 * 22.5).to_radians();
            ring.push((cx + r * a.cos(), cy + r * a.sin()));
        }
    }
    let mut b = Mb::default();
    let n = ring.len();
    for i in 0..n {
        let (p, q) = (ring[i], ring[(i + 1) % n]);
        let mid = ((p.0 + q.0) / 2.0, (p.1 + q.1) / 2.0);
        b.flat(
            &[
                [p.0, p.1, 0.0],
                [q.0, q.1, 0.0],
                [q.0, q.1, 1.0],
                [p.0, p.1, 1.0],
            ],
            [mid.0, mid.1, 0.0],
            INSTANCE,
        );
    }
    let bottom: Vec<V3> = ring.iter().map(|&(x, y)| [x, y, 0.0]).collect();
    let top: Vec<V3> = ring.iter().map(|&(x, y)| [x, y, 1.0]).collect();
    b.flat(&bottom, [0.0, 0.0, -1.0], INSTANCE);
    b.flat(&top, [0.0, 0.0, 1.0], INSTANCE);
    b.finish("roundbox", true)
}

/// Closed cylinder, axis z, radius 0.5, z in [0, 1], `n` sides; smooth sides, flat caps.
fn mesh_cylinder(name: &'static str, n: usize) -> UnitMesh {
    let mut b = Mb::default();
    let pt = |i: usize| {
        let a = (i as f64 / n as f64) * std::f64::consts::TAU;
        (0.5 * a.cos(), 0.5 * a.sin())
    };
    let lower: Vec<u32> = (0..n)
        .map(|i| {
            let (x, y) = pt(i);
            b.vert([x, y, 0.0], [x, y, 0.0], INSTANCE)
        })
        .collect();
    let upper: Vec<u32> = (0..n)
        .map(|i| {
            let (x, y) = pt(i);
            b.vert([x, y, 1.0], [x, y, 0.0], INSTANCE)
        })
        .collect();
    for i in 0..n {
        let j = (i + 1) % n;
        let (x, y) = pt(i);
        let (x2, y2) = pt(j);
        let out = [(x + x2) / 2.0, (y + y2) / 2.0, 0.0];
        b.tri(lower[i], lower[j], upper[j], out);
        b.tri(lower[i], upper[j], upper[i], out);
    }
    let bottom: Vec<V3> = (0..n).map(|i| [pt(i).0, pt(i).1, 0.0]).collect();
    let top: Vec<V3> = (0..n).map(|i| [pt(i).0, pt(i).1, 1.0]).collect();
    b.flat(&bottom, [0.0, 0.0, -1.0], INSTANCE);
    b.flat(&top, [0.0, 0.0, 1.0], INSTANCE);
    b.finish(name, true)
}

/// Low-poly sphere, radius 0.5, centre (0, 0, 0.5): 8 longitudes, 4 latitude bands.
fn mesh_ball() -> UnitMesh {
    let mut b = Mb::default();
    let c = [0.0, 0.0, 0.5];
    let at = |pol: f64, az: f64| -> V3 {
        [
            0.5 * pol.sin() * az.cos(),
            0.5 * pol.sin() * az.sin(),
            0.5 + 0.5 * pol.cos(),
        ]
    };
    let v = |b: &mut Mb, p: V3| b.vert(p, sub(p, c), INSTANCE);
    let top = v(&mut b, [0.0, 0.0, 1.0]);
    let mut rings = Vec::new();
    for k in 1..4 {
        let pol = k as f64 * std::f64::consts::FRAC_PI_4;
        let r: Vec<u32> = (0..8)
            .map(|i| v(&mut b, at(pol, i as f64 * std::f64::consts::FRAC_PI_4)))
            .collect();
        rings.push(r);
    }
    let bot = v(&mut b, [0.0, 0.0, 0.0]);
    let out = |b: &Mb, ids: [u32; 3]| {
        let s = ids.iter().fold([0.0; 3], |a, &i| {
            let p = b.p[i as usize];
            [a[0] + p[0], a[1] + p[1], a[2] + p[2]]
        });
        sub([s[0] / 3.0, s[1] / 3.0, s[2] / 3.0], c)
    };
    for i in 0..8 {
        let j = (i + 1) % 8;
        let t = [top, rings[0][i], rings[0][j]];
        let o = out(&b, t);
        b.tri(t[0], t[1], t[2], o);
        for k in 0..2 {
            let (a0, a1, b0, b1) = (rings[k][i], rings[k][j], rings[k + 1][i], rings[k + 1][j]);
            let o = out(&b, [a0, b1, b0]);
            b.tri(a0, b1, b0, o);
            let o = out(&b, [a0, a1, b1]);
            b.tri(a0, a1, b1, o);
        }
        let t = [bot, rings[2][i], rings[2][j]];
        let o = out(&b, t);
        b.tri(t[0], t[1], t[2], o);
    }
    b.finish("ball", true)
}

/// Gull-wing lead: the profile of DESIGN.md 4.1 in x-z, extruded over y in [-0.5, 0.5].
fn mesh_gull() -> UnitMesh {
    let prof: [(f64, f64); 8] = [
        (0.0, 1.0),
        (0.32, 1.0),
        (0.52, 0.2),
        (1.0, 0.2),
        (1.0, 0.0),
        (0.45, 0.0),
        (0.25, 0.8),
        (0.0, 0.8),
    ];
    let area: f64 = (0..8)
        .map(|i| {
            let (p, q) = (prof[i], prof[(i + 1) % 8]);
            p.0 * q.1 - q.0 * p.1
        })
        .sum();
    let mut b = Mb::default();
    for i in 0..8 {
        let (p, q) = (prof[i], prof[(i + 1) % 8]);
        let d = (q.0 - p.0, q.1 - p.1);
        // Outward normal in x-z: right of the edge for a counter-clockwise profile, left otherwise.
        let nrm = if area > 0.0 { (d.1, -d.0) } else { (-d.1, d.0) };
        b.flat(
            &[
                [p.0, -0.5, p.1],
                [q.0, -0.5, q.1],
                [q.0, 0.5, q.1],
                [p.0, 0.5, p.1],
            ],
            [nrm.0, 0.0, nrm.1],
            INSTANCE,
        );
    }
    let quads = [[0usize, 1, 6, 7], [1, 2, 5, 6], [2, 3, 4, 5]];
    for (y, out) in [(-0.5, [0.0, -1.0, 0.0]), (0.5, [0.0, 1.0, 0.0])] {
        for q in quads {
            let pts: Vec<V3> = q.iter().map(|&k| [prof[k].0, y, prof[k].1]).collect();
            b.flat(&pts, out, INSTANCE);
        }
    }
    b.finish("gull", false)
}

/// Hemisphere radius 0.5 on z = 0 (8 longitudes, 3 bands), closed by its base.
fn mesh_dome() -> UnitMesh {
    let mut b = Mb::default();
    let c = [0.0, 0.0, 0.0];
    let at = |pol: f64, az: f64| -> V3 {
        [
            0.5 * pol.sin() * az.cos(),
            0.5 * pol.sin() * az.sin(),
            0.5 * pol.cos(),
        ]
    };
    let top = b.vert([0.0, 0.0, 0.5], [0.0, 0.0, 1.0], INSTANCE);
    let mut rings = Vec::new();
    for k in 1..4 {
        let pol = k as f64 * std::f64::consts::FRAC_PI_6;
        let r: Vec<u32> = (0..8)
            .map(|i| {
                let p = at(pol, i as f64 * std::f64::consts::FRAC_PI_4);
                b.vert(p, sub(p, c), INSTANCE)
            })
            .collect();
        rings.push(r);
    }
    let out = |b: &Mb, ids: [u32; 3]| {
        let s = ids.iter().fold([0.0; 3], |a, &i| {
            let p = b.p[i as usize];
            [a[0] + p[0], a[1] + p[1], a[2] + p[2]]
        });
        [s[0], s[1], s[2]]
    };
    for i in 0..8 {
        let j = (i + 1) % 8;
        let t = [top, rings[0][i], rings[0][j]];
        let o = out(&b, t);
        b.tri(t[0], t[1], t[2], o);
        for k in 0..2 {
            let (a0, a1, b0, b1) = (rings[k][i], rings[k][j], rings[k + 1][i], rings[k + 1][j]);
            let o = out(&b, [a0, b1, b0]);
            b.tri(a0, b1, b0, o);
            let o = out(&b, [a0, a1, b1]);
            b.tri(a0, a1, b1, o);
        }
    }
    let base: Vec<V3> = (0..8)
        .map(|i| {
            at(
                std::f64::consts::FRAC_PI_2,
                i as f64 * std::f64::consts::FRAC_PI_4,
            )
        })
        .map(|p| [p[0], p[1], 0.0])
        .collect();
    b.flat(&base, [0.0, 0.0, -1.0], INSTANCE);
    b.finish("dome", true)
}

/// The catalogue of version 1, in mesh-number order.
pub fn catalogue() -> &'static [UnitMesh] {
    static C: OnceLock<Vec<UnitMesh>> = OnceLock::new();
    C.get_or_init(|| {
        vec![
            mesh_box(),
            mesh_molded(),
            mesh_chip("chip15", 0.15),
            mesh_chip("chip22", 0.22),
            mesh_chip("chip30", 0.30),
            mesh_roundbox(),
            mesh_cylinder("cyl16", 16),
            mesh_cylinder("cyl8", 8),
            mesh_ball(),
            mesh_gull(),
            mesh_dome(),
            mesh_cylinder("disc", 12),
        ]
    })
}

/// Triangles of mesh `m` (0 for an unknown number).
pub fn triangles_of(m: u8) -> usize {
    catalogue()
        .get(m as usize)
        .map(|u| u.indices.len())
        .unwrap_or(0)
}
