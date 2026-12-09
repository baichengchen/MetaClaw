//! Grid choice, z plan and rasterisation of a unit-cell request into per-edge
//! E coefficients.
//!
//! Rules (stated in the result's `models` and in the README):
//! - Lateral and vertical spacing: at most `lambda_min / cells_per_wavelength`
//!   (densest dielectric, highest frequency) and at most
//!   `feature / min_cells_per_feature`; among the counts from that minimum to
//!   1.25 times it, the one that puts the faces of unrotated boxes (and, in z,
//!   every face of a part) closest to node planes is used.
//! - Volume material: each Yee cell's permittivity and conductivity are the
//!   volume averages of its contents, from `SUPERSAMPLE^2` lateral samples per
//!   cell and the exact z overlap; each E edge takes the arithmetic mean of
//!   its four cells (the periodic-cell rule). Later parts override earlier ones.
//! - Metal (PEC, or a conductor whose skin depth at the band centre is below
//!   `GOOD_CONDUCTOR_CELLS` of the smallest cell): thicker than one dz it is a
//!   PEC volume (an edge whose midpoint lies inside it is PEC); thinner it is a
//!   zero-thickness PEC sheet on the nearest node plane (tangential edges whose
//!   midpoint lies on the sheet's footprint). A later non-metal part overrides
//!   a metal only in its open interior. Metal surface loss is not modelled.
//! - A resistive conductor (skin depth above that limit) is a volume
//!   conductivity; a layer thinner than a cell keeps its sheet conductance.
//! - Loss tangent: constant conductivity `2 pi f_c eps0 eps_r tan(delta)` at
//!   the band centre `f_c`.
use super::request::{MaterialKind, Part, Request, Shape, ZMin};
use crate::periodic_cell::layout::{C0, EPS0, MU0};

/// Vacuum cells between z = 0 and the lower CPML of an open cell.
pub const GAP_BELOW: usize = 10;
/// Cells between the reflection plane and the source plane.
pub const SOURCE_GAP: usize = 6;
/// Cells between the source plane and the upper CPML.
pub const TOP_GAP: usize = 8;
/// Lateral samples per Yee cell side for volume fractions (a power of two,
/// so whole-cell fills are exact).
pub const SUPERSAMPLE: usize = 8;
/// A conductor whose skin depth at the band centre is below this fraction of
/// the smallest cell is treated as PEC.
pub const GOOD_CONDUCTOR_CELLS: f64 = 0.1;
/// Largest field array admitted (kernel thread index range).
pub const MAX_FIELD_WORDS: u64 = u32::MAX as u64;

/// z plan of one run. Node planes are `0..=nz`; z = 0 is node plane `k0`.
#[derive(Clone, Debug, PartialEq)]
pub struct ZPlan {
    pub nz: usize,
    pub pz_lo: usize,
    pub pz_hi: usize,
    pub k0: usize,
    pub k_src: usize,
    pub k_refl: usize,
    pub k_trans: usize,
    /// Node planes `mat_lo..mat_hi` carry stored E coefficients.
    pub mat_lo: usize,
    pub mat_hi: usize,
}

/// Mesh of one run.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    pub dt: f64,
    pub z: ZPlan,
}

impl Grid {
    pub fn columns(&self) -> usize {
        self.nx * self.ny
    }
    pub fn nzp(&self) -> usize {
        self.z.nz + 1
    }
    pub fn field_words(&self) -> usize {
        self.columns() * self.nzp()
    }
    pub fn planes(&self) -> usize {
        self.z.mat_hi - self.z.mat_lo
    }
    pub fn yee_cells(&self) -> u64 {
        self.columns() as u64 * self.z.nz as u64
    }
}

/// How a part enters the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Role {
    /// Volume-averaged `epsilon_r - 1` and conductivity.
    Volume { chi: f64, sigma: f64 },
    /// PEC volume.
    ThickMetal,
    /// Zero-thickness PEC sheet on node plane `k`.
    Sheet { k: usize },
}

/// Models chosen for one request (reported in the result).
#[derive(Clone, Debug, PartialEq)]
pub struct Models {
    pub loss: &'static str,
    pub thin_metal: &'static str,
    pub thick_metal: &'static str,
    pub resistive_conductor: bool,
    pub band_centre_hz: f64,
}

/// Everything the solver needs for one request.
#[derive(Clone, Debug)]
pub struct Plan {
    pub grid: Grid,
    /// One-column vacuum grid for the incident reference (same dx, dy, dz, dt).
    pub reference: Grid,
    /// CAX, CBX, CAY, CBY, CAZ, CBZ on `columns * planes` words each.
    pub coefficients: [Vec<f64>; 6],
    pub roles: Vec<Role>,
    pub models: Models,
    pub pec_edges: usize,
    /// z of the reflection observation plane above z = 0.
    pub z_refl: f64,
    pub cells_per_wavelength_effective: f64,
}

/// Part-local lateral coordinates after undoing the rotation.
fn local(p: &Part, x: f64, y: f64) -> (f64, f64) {
    let (dx, dy) = (x - p.center[0], y - p.center[1]);
    if p.rotation_deg == 0.0 {
        return (dx, dy);
    }
    let (s, c) = p.rotation_deg.to_radians().sin_cos();
    (dx * c + dy * s, -dx * s + dy * c)
}

/// Whether `(x, y)` is in the part's footprint, grown by `tol` (shrunk when
/// negative).
pub fn inside_xy(p: &Part, x: f64, y: f64, tol: f64) -> bool {
    let (u, v) = local(p, x, y);
    match p.shape {
        Shape::Box { size } => u.abs() <= 0.5 * size[0] + tol && v.abs() <= 0.5 * size[1] + tol,
        Shape::Cylinder { radius, .. } => {
            let r = radius + tol;
            r > 0.0 && u * u + v * v <= r * r
        }
        Shape::Ring {
            outer, inner, gap, ..
        } => {
            let r2 = u * u + v * v;
            let ro = outer + tol;
            let ri = (inner - tol).max(0.0);
            let in_ring = r2 <= ro * ro && r2 >= ri * ri;
            let in_slot = gap > 0.0 && u > tol && v.abs() < 0.5 * gap - tol;
            in_ring && !in_slot
        }
    }
}

/// z extent of a part.
pub fn z_range(p: &Part) -> (f64, f64) {
    let h = match p.shape {
        Shape::Box { size } => size[2],
        Shape::Cylinder { height, .. } | Shape::Ring { height, .. } => height,
    };
    (p.center[2] - 0.5 * h, p.center[2] + 0.5 * h)
}

fn inside3(p: &Part, x: f64, y: f64, z: f64, tol: f64) -> bool {
    let (z0, z1) = z_range(p);
    z >= z0 - tol && z <= z1 + tol && inside_xy(p, x, y, tol)
}

/// Half extents of the part's lateral bounding box.
fn half_extent(p: &Part) -> (f64, f64) {
    match p.shape {
        Shape::Box { size } => {
            if p.rotation_deg == 0.0 {
                (0.5 * size[0], 0.5 * size[1])
            } else {
                let (s, c) = p.rotation_deg.to_radians().sin_cos();
                (
                    0.5 * (size[0] * c.abs() + size[1] * s.abs()),
                    0.5 * (size[0] * s.abs() + size[1] * c.abs()),
                )
            }
        }
        Shape::Cylinder { radius, .. } => (radius, radius),
        Shape::Ring { outer, .. } => (outer, outer),
    }
}

/// Smallest lateral feature of a part.
fn lateral_feature(p: &Part) -> f64 {
    match p.shape {
        Shape::Box { size } => size[0].min(size[1]),
        Shape::Cylinder { radius, .. } => 2.0 * radius,
        Shape::Ring {
            outer, inner, gap, ..
        } => {
            let w = outer - inner;
            if gap > 0.0 { w.min(gap) } else { w }
        }
    }
}

/// Count of cells along a length `length` with spacing at most `dmax`,
/// choosing among `n_min..=1.25 n_min` the count that puts the face
/// fractions `faces` (in `[0, 1]` of the length) closest to nodes.
fn choose_count(length: f64, dmax: f64, faces: &[f64]) -> usize {
    let n_min = ((length / dmax) - 1e-9).ceil().max(1.0) as usize;
    if faces.is_empty() {
        return n_min;
    }
    let n_hi = ((1.25 * n_min as f64).ceil() as usize).max(n_min);
    let score = |n: usize| -> f64 {
        faces
            .iter()
            .map(|f| {
                let v = f * n as f64;
                (v - v.round()).abs()
            })
            .sum()
    };
    let mut best = (n_min, score(n_min));
    for n in n_min + 1..=n_hi {
        let s = score(n);
        if s < best.1 - 1e-9 {
            best = (n, s);
        }
    }
    best.0
}

fn is_metal_kind(kind: MaterialKind) -> bool {
    matches!(kind, MaterialKind::Pec | MaterialKind::Conductor { .. })
}

/// Plan a request: grid, z plan, roles and per-edge coefficients.
pub fn plan(r: &Request) -> Result<Plan, String> {
    let f_lo = r.frequencies_hz[0];
    let f_hi = *r.frequencies_hz.last().unwrap();
    let f_c = 0.5 * (f_lo + f_hi);
    let tol_len = 1e-9 * r.pitch_x.min(r.pitch_y);

    // Higher Floquet orders in the vacuum half spaces.
    let lambda_min0 = C0 / f_hi;
    if r.pitch_x >= lambda_min0 || r.pitch_y >= lambda_min0 {
        return Err(format!(
            "The cell period reaches one free-space wavelength at {:.4} GHz, so higher Floquet orders propagate and version 1 has no higher-order bookkeeping.",
            f_hi * 1e-9
        ));
    }
    // Lateral fit and z >= 0.
    for p in &r.parts {
        let (hx, hy) = half_extent(p);
        if p.center[0].abs() + hx > 0.5 * r.pitch_x + tol_len
            || p.center[1].abs() + hy > 0.5 * r.pitch_y + tol_len
        {
            return Err(format!("Part `{}` extends outside the cell.", p.id));
        }
        let (z0, _) = z_range(p);
        if z0 < -tol_len {
            return Err(format!(
                "Part `{}` extends below z = 0, the bottom face of the cell.",
                p.id
            ));
        }
    }

    // Spacing rules.
    let mut max_eps: f64 = 1.0;
    for p in &r.parts {
        if let MaterialKind::Dielectric { epsilon_r, .. } = r.materials[p.material].kind {
            max_eps = max_eps.max(epsilon_r);
        }
    }
    let lambda_min = C0 / (f_hi * max_eps.sqrt());
    let dmax = lambda_min / r.mesh.cells_per_wavelength;
    let mcf = r.mesh.min_cells_per_feature;
    let mut dmax_xy = dmax;
    let mut dmax_z = dmax;
    for p in &r.parts {
        dmax_xy = dmax_xy.min(lateral_feature(p) / mcf);
        let (z0, z1) = z_range(p);
        if !is_metal_kind(r.materials[p.material].kind) {
            dmax_z = dmax_z.min((z1 - z0) / mcf);
        }
    }
    let faces_of = |axis: usize, pitch: f64| -> Vec<f64> {
        let mut out = Vec::new();
        for p in &r.parts {
            if let Shape::Box { size } = p.shape
                && p.rotation_deg == 0.0
            {
                for s in [-0.5, 0.5] {
                    let f = (p.center[axis] + s * size[axis] + 0.5 * pitch) / pitch;
                    out.push(f.clamp(0.0, 1.0));
                }
            }
        }
        out
    };
    let nx = match r.mesh.cells_x {
        Some(n) => n,
        None => choose_count(r.pitch_x, dmax_xy, &faces_of(0, r.pitch_x)),
    };
    let ny = match r.mesh.cells_y {
        Some(n) => n,
        None => choose_count(r.pitch_y, dmax_xy, &faces_of(1, r.pitch_y)),
    };
    let dx = r.pitch_x / nx as f64;
    let dy = r.pitch_y / ny as f64;
    // z faces of every part that is not a thin metal sheet candidate.
    let mut z_faces = Vec::new();
    for p in &r.parts {
        let (z0, z1) = z_range(p);
        if is_metal_kind(r.materials[p.material].kind) && z1 - z0 < dmax_z {
            continue;
        }
        z_faces.push(z0);
        z_faces.push(z1);
    }
    let z_span = z_faces.iter().copied().fold(0.0_f64, f64::max);
    let dz = match r.mesh.dz_m {
        Some(dz) => dz,
        None if z_span > 0.0 => {
            let fr: Vec<f64> = z_faces.iter().map(|z| z / z_span).collect();
            z_span / choose_count(z_span, dmax_z, &fr) as f64
        }
        None => dmax_z,
    };
    let dmin = dx.min(dy).min(dz);

    // Roles.
    let mut resistive = false;
    let mut lossy = false;
    let mut sheets = false;
    let mut thick = false;
    let mut roles = Vec::with_capacity(r.parts.len());
    let k0 = match r.z_min {
        ZMin::Pec => 0,
        ZMin::Open => r.mesh.cpml_cells + GAP_BELOW,
    };
    for p in &r.parts {
        let (z0, z1) = z_range(p);
        let metal = match r.materials[p.material].kind {
            MaterialKind::Pec => true,
            MaterialKind::Conductor { conductivity } => {
                let skin = (2.0 / (2.0 * std::f64::consts::PI * f_c * MU0 * conductivity)).sqrt();
                skin < GOOD_CONDUCTOR_CELLS * dmin
            }
            _ => false,
        };
        let role = if metal {
            if lateral_feature(p) < dx.max(dy) * (1.0 - 1e-9) {
                return Err(format!(
                    "Metal part `{}` has a lateral feature narrower than one mesh cell.",
                    p.id
                ));
            }
            if z1 - z0 < dz * (1.0 - 1e-9) {
                sheets = true;
                Role::Sheet {
                    k: k0 + (0.5 * (z0 + z1) / dz).round().max(0.0) as usize,
                }
            } else {
                thick = true;
                Role::ThickMetal
            }
        } else {
            match r.materials[p.material].kind {
                MaterialKind::Vacuum => Role::Volume {
                    chi: 0.0,
                    sigma: 0.0,
                },
                MaterialKind::Dielectric {
                    epsilon_r,
                    loss_tangent,
                } => {
                    if loss_tangent > 0.0 {
                        lossy = true;
                    }
                    Role::Volume {
                        chi: epsilon_r - 1.0,
                        sigma: 2.0 * std::f64::consts::PI * f_c * EPS0 * epsilon_r * loss_tangent,
                    }
                }
                MaterialKind::Conductor { conductivity } => {
                    if z1 - z0 <= 0.0 {
                        return Err(format!(
                            "Conductor part `{}` is too resistive to treat as a metal sheet and needs a positive thickness.",
                            p.id
                        ));
                    }
                    resistive = true;
                    Role::Volume {
                        chi: 0.0,
                        sigma: conductivity,
                    }
                }
                MaterialKind::Pec => unreachable!(),
            }
        };
        roles.push(role);
    }

    // z plan.
    let mut k_top = k0;
    for (p, role) in r.parts.iter().zip(&roles) {
        let k = match role {
            Role::Sheet { k } => *k,
            _ => k0 + (z_range(p).1 / dz - 1e-9).ceil().max(0.0) as usize,
        };
        k_top = k_top.max(k);
    }
    let z_top = r.parts.iter().map(|p| z_range(p).1).fold(0.0_f64, f64::max);
    if r.reference_plane_z < z_top - tol_len {
        return Err(format!(
            "excitation.reference_plane_z_m = {:e} m is below the highest part surface at {z_top:e} m.",
            r.reference_plane_z
        ));
    }
    let k_refl = k0 + ((r.reference_plane_z / dz).round() as usize).max(k_top - k0);
    let k_src = k_refl + SOURCE_GAP;
    let pz = r.mesh.cpml_cells;
    let nz = k_src + TOP_GAP + pz;
    let (mat_lo, mat_hi) = if r.parts.is_empty() {
        (k0, k0)
    } else {
        (k0, k_top + 1)
    };
    let z = ZPlan {
        nz,
        pz_lo: if r.z_min == ZMin::Open { pz } else { 0 },
        pz_hi: pz,
        k0,
        k_src,
        k_refl,
        k_trans: k0,
        mat_lo,
        mat_hi,
    };
    let dt = r.mesh.cfl / (C0 * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz)).sqrt());
    let grid = Grid {
        nx,
        ny,
        dx,
        dy,
        dz,
        dt,
        z,
    };
    let words = grid.field_words() as u64;
    if words > MAX_FIELD_WORDS {
        return Err(format!(
            "The grid of {nx} x {ny} x {} cells exceeds the kernel index range.",
            grid.z.nz
        ));
    }
    let shift = match r.z_min {
        ZMin::Open => 0,
        ZMin::Pec => pz + GAP_BELOW,
    };
    let reference = Grid {
        nx: 1,
        ny: 1,
        dx,
        dy,
        dz,
        dt,
        z: ZPlan {
            nz: nz + shift,
            pz_lo: pz,
            pz_hi: pz,
            k0: k0 + shift,
            k_src: k_src + shift,
            k_refl: k_refl + shift,
            k_trans: k0 + shift,
            mat_lo: 0,
            mat_hi: 0,
        },
    };
    let (coefficients, pec_edges) = rasterise(r, &grid, &roles)?;
    let models = Models {
        loss: if lossy {
            "constant_conductivity_at_band_centre"
        } else {
            "lossless"
        },
        thin_metal: if sheets { "pec_sheet" } else { "none" },
        thick_metal: if thick { "pec_volume" } else { "none" },
        resistive_conductor: resistive,
        band_centre_hz: f_c,
    };
    Ok(Plan {
        z_refl: (k_refl - k0) as f64 * dz,
        cells_per_wavelength_effective: lambda_min / dx.max(dy).max(dz),
        grid,
        reference,
        coefficients,
        roles,
        models,
        pec_edges,
    })
}

/// Per-edge coefficients and the number of PEC edges.
fn rasterise(r: &Request, g: &Grid, roles: &[Role]) -> Result<([Vec<f64>; 6], usize), String> {
    let (nx, ny) = (g.nx, g.ny);
    let planes = g.planes();
    let columns = g.columns();
    let stored = columns * planes;
    if planes == 0 {
        return Ok((Default::default(), 0));
    }
    let k0 = g.z.k0;
    // Cell layers k0..k0 + layers hold material.
    let layers = g.z.mat_hi - 1 - k0;
    // Distinct (chi, sigma) volume materials that differ from vacuum.
    let mut slots: Vec<(f64, f64)> = Vec::new();
    let mut slot_of = vec![None; roles.len()];
    for (n, role) in roles.iter().enumerate() {
        if let Role::Volume { chi, sigma } = *role
            && (chi != 0.0 || sigma != 0.0)
        {
            let s = match slots.iter().position(|&c| c == (chi, sigma)) {
                Some(s) => s,
                None => {
                    slots.push((chi, sigma));
                    slots.len() - 1
                }
            };
            slot_of[n] = Some(s);
        }
    }
    let cells = columns * layers;
    let mut frac = vec![vec![0.0f64; cells]; slots.len()];
    let painters: Vec<usize> = roles
        .iter()
        .enumerate()
        .filter(|(_, role)| !matches!(role, Role::Sheet { .. }))
        .map(|(n, _)| n)
        .collect();
    let s = SUPERSAMPLE;
    let x0 = -0.5 * r.pitch_x;
    let y0 = -0.5 * r.pitch_y;
    let mut segs: Vec<(f64, f64, Option<usize>)> = Vec::new();
    let mut next: Vec<(f64, f64, Option<usize>)> = Vec::new();
    if !slots.is_empty() {
        for i in 0..nx {
            for j in 0..ny {
                let col = i * ny + j;
                for a in 0..s {
                    let x = x0 + (i as f64 + (a as f64 + 0.5) / s as f64) * g.dx;
                    for b in 0..s {
                        let y = y0 + (j as f64 + (b as f64 + 0.5) / s as f64) * g.dy;
                        segs.clear();
                        for &n in &painters {
                            let p = &r.parts[n];
                            if !inside_xy(p, x, y, 0.0) {
                                continue;
                            }
                            let (z0, z1) = z_range(p);
                            next.clear();
                            for &(a0, a1, t) in &segs {
                                if a1 <= z0 || a0 >= z1 {
                                    next.push((a0, a1, t));
                                } else {
                                    if a0 < z0 {
                                        next.push((a0, z0, t));
                                    }
                                    if a1 > z1 {
                                        next.push((z1, a1, t));
                                    }
                                }
                            }
                            next.push((z0, z1, slot_of[n]));
                            std::mem::swap(&mut segs, &mut next);
                        }
                        for &(a0, a1, t) in &segs {
                            let Some(t) = t else { continue };
                            let l_lo = ((a0 / g.dz).floor().max(0.0)) as usize;
                            let l_hi = (((a1 / g.dz).ceil()) as usize).min(layers);
                            for l in l_lo..l_hi {
                                let zl = l as f64 * g.dz;
                                let lo = a0.max(zl);
                                let hi = a1.min(zl + g.dz);
                                if hi <= lo {
                                    continue;
                                }
                                let mut f = (hi - lo) / g.dz;
                                if f > 1.0 - 1e-9 {
                                    f = 1.0;
                                } else if f < 1e-9 {
                                    continue;
                                }
                                frac[t][col * layers + l] += f;
                            }
                        }
                    }
                }
            }
        }
    }
    // Power-of-two divisor: whole-cell fills stay exact.
    let norm = 1.0 / (s * s) as f64;
    let cell = |i: usize, j: usize, kc: isize| -> (f64, f64) {
        if kc < k0 as isize || kc >= (k0 + layers) as isize {
            return (1.0, 0.0);
        }
        let n = (i * ny + j) * layers + (kc as usize - k0);
        let (mut eps, mut sig) = (1.0, 0.0);
        for (t, &(chi, sigma)) in slots.iter().enumerate() {
            let f = frac[t][n] * norm;
            if f > 0.0 {
                eps += chi * f;
                sig += sigma * f;
            }
        }
        (eps, sig)
    };
    let mut out: [Vec<f64>; 6] = Default::default();
    for v in out.iter_mut() {
        *v = vec![0.0; stored];
    }
    let metal: Vec<usize> = roles
        .iter()
        .enumerate()
        .filter(|(_, role)| !matches!(role, Role::Volume { .. }))
        .map(|(n, _)| n)
        .collect();
    let tol = 1e-6 * g.dx.min(g.dy).min(g.dz);
    let is_pec = |comp: usize, x: f64, y: f64, z: f64, k: usize| -> bool {
        for &n in &metal {
            let p = &r.parts[n];
            let hit = match roles[n] {
                Role::ThickMetal => inside3(p, x, y, z, tol),
                Role::Sheet { k: ks } => comp < 2 && k == ks && inside_xy(p, x, y, tol),
                Role::Volume { .. } => false,
            };
            if !hit {
                continue;
            }
            let overridden = (n + 1..r.parts.len()).any(|q| {
                matches!(roles[q], Role::Volume { .. }) && inside3(&r.parts[q], x, y, z, -tol)
            });
            if !overridden {
                return true;
            }
        }
        false
    };
    let mut pec_edges = 0;
    for i in 0..nx {
        let im = (i + nx - 1) % nx;
        for j in 0..ny {
            let jm = (j + ny - 1) % ny;
            let col = i * ny + j;
            for k in g.z.mat_lo..g.z.mat_hi {
                let m = col * planes + (k - g.z.mat_lo);
                let kc = k as isize;
                let z = (k as f64 - k0 as f64) * g.dz;
                let zh = z + 0.5 * g.dz;
                let xs = x0 + i as f64 * g.dx;
                let ys = y0 + j as f64 * g.dy;
                let xh = x0 + (i as f64 + 0.5) * g.dx;
                let yh = y0 + (j as f64 + 0.5) * g.dy;
                let sets = [
                    [
                        cell(i, jm, kc - 1),
                        cell(i, j, kc - 1),
                        cell(i, jm, kc),
                        cell(i, j, kc),
                    ],
                    [
                        cell(im, j, kc - 1),
                        cell(i, j, kc - 1),
                        cell(im, j, kc),
                        cell(i, j, kc),
                    ],
                    [
                        cell(im, jm, kc),
                        cell(i, jm, kc),
                        cell(im, j, kc),
                        cell(i, j, kc),
                    ],
                ];
                let mids = [(xh, ys, z), (xs, yh, z), (xs, ys, zh)];
                for comp in 0..3 {
                    let f = sets[comp];
                    let (mx, my, mz) = mids[comp];
                    if !metal.is_empty() && is_pec(comp, mx, my, mz, k) {
                        out[2 * comp][m] = 0.0;
                        out[2 * comp + 1][m] = 0.0;
                        pec_edges += 1;
                        continue;
                    }
                    let eps_r = (f[0].0 + f[1].0 + f[2].0 + f[3].0) / 4.0;
                    let sig = (f[0].1 + f[1].1 + f[2].1 + f[3].1) / 4.0;
                    let eps = EPS0 * eps_r;
                    let sc = sig * g.dt / (2.0 * eps);
                    out[2 * comp][m] = (1.0 - sc) / (1.0 + sc);
                    out[2 * comp + 1][m] = (g.dt / eps) / (1.0 + sc);
                }
            }
        }
    }
    Ok((out, pec_edges))
}

#[cfg(test)]
mod tests {
    use super::super::request::parse;
    use super::*;
    use serde_json::json;

    fn request(parts: serde_json::Value, z_min: &str) -> Request {
        let v = json!({
            "schema": "metaclaw.harp-unit-cell/1",
            "cell": { "pitch_x_m": 0.0025, "pitch_y_m": 0.0025 },
            "materials": [
                { "id": "d", "kind": "dielectric", "epsilon_r": 2.55, "loss_tangent": 0.0 },
                { "id": "m", "kind": "pec" },
                { "id": "air", "kind": "vacuum" }
            ],
            "parts": parts,
            "z_min": z_min,
            "excitation": { "incidence_theta_deg": 0, "polarizations": ["x"], "reference_plane_z_m": 0.002015 },
            "frequencies_hz": [5.7e10, 7.1e10],
            "mesh": { "cells_per_wavelength": 30, "min_cells_per_feature": 4 }
        });
        parse(v.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn slab_aligns_its_faces_and_fills_whole_cells() {
        let r = request(
            json!([{ "id": "s", "shape": "box", "material": "d",
                     "center_m": [0, 0, 0.0005], "size_m": [0.0025, 0.0025, 0.001] }]),
            "pec",
        );
        let p = plan(&r).unwrap();
        let g = &p.grid;
        let n = (0.001 / g.dz).round();
        assert!((n * g.dz - 0.001).abs() < 1e-15);
        assert!(g.dx <= C0 / (7.1e10 * 2.55f64.sqrt()) / 30.0 + 1e-15);
        // Ex inside the slab: eps 2.55 exactly; above it: vacuum.
        let planes = g.planes();
        let inside = 3 - g.z.mat_lo;
        let cb_inside = p.coefficients[1][inside];
        assert!((cb_inside - g.dt / (EPS0 * 2.55)).abs() < 1e-18 * cb_inside.abs().max(1.0));
        // The top face plane averages slab and air.
        let top = planes - 1;
        assert_eq!(p.coefficients[0][top], 1.0);
        let cb_top = g.dt / (EPS0 * 1.775);
        assert!((p.coefficients[1][top] - cb_top).abs() < 1e-12 * cb_top);
        assert_eq!(p.pec_edges, 0);
        assert_eq!(g.z.pz_lo, 0);
        assert!(p.z_refl >= 0.002015 - g.dz);
    }

    #[test]
    fn sheet_patch_is_symmetric_under_transposition() {
        let r = request(
            json!([
                { "id": "s", "shape": "box", "material": "d",
                  "center_m": [0, 0, 0.00025], "size_m": [0.0025, 0.0025, 0.0005] },
                { "id": "p", "shape": "box", "material": "m",
                  "center_m": [0, 0, 0.0005], "size_m": [0.0016, 0.0016, 0.0] }
            ]),
            "pec",
        );
        let p = plan(&r).unwrap();
        let g = &p.grid;
        assert!(matches!(p.roles[1], Role::Sheet { .. }));
        assert!(p.pec_edges > 0);
        let planes = g.planes();
        for i in 0..g.nx {
            for j in 0..g.ny {
                for k in 0..planes {
                    let a = (i * g.ny + j) * planes + k;
                    let b = (j * g.ny + i) * planes + k;
                    assert_eq!(p.coefficients[0][a], p.coefficients[2][b]);
                    assert_eq!(p.coefficients[1][a], p.coefficients[3][b]);
                    assert_eq!(p.coefficients[4][a], p.coefficients[4][b]);
                }
            }
        }
    }

    #[test]
    fn refusals() {
        let wide = request(
            json!([{ "id": "s", "shape": "box", "material": "d",
                     "center_m": [0.001, 0, 0.0005], "size_m": [0.0025, 0.0025, 0.001] }]),
            "pec",
        );
        assert!(plan(&wide).unwrap_err().contains("outside the cell"));
        let mut low = request(
            json!([{ "id": "s", "shape": "box", "material": "d",
                     "center_m": [0, 0, 0.0005], "size_m": [0.0025, 0.0025, 0.001] }]),
            "open",
        );
        low.reference_plane_z = 0.0005;
        assert!(plan(&low).unwrap_err().contains("below the highest part"));
        let mut big = low.clone();
        big.reference_plane_z = 0.002;
        big.pitch_x = 0.005;
        big.pitch_y = 0.005;
        assert!(plan(&big).unwrap_err().contains("higher Floquet orders"));
    }

    #[test]
    fn hollow_void_and_ring_rasterise() {
        let r = request(
            json!([
                { "id": "c", "shape": "box", "material": "d",
                  "center_m": [0, 0, 0.0008], "size_m": [0.0016, 0.0016, 0.0016] },
                { "id": "v", "shape": "box", "material": "air",
                  "center_m": [0, 0, 0.0008], "size_m": [0.0008, 0.0008, 0.0008] },
                { "id": "r", "shape": "ring", "material": "d", "center_m": [0, 0, 0.0017],
                  "outer_radius_m": 0.0009, "inner_radius_m": 0.0005, "height_m": 0.0002,
                  "gap_width_m": 0.0003, "rotation_z_deg": 45 }
            ]),
            "pec",
        );
        let p = plan(&r).unwrap();
        let g = &p.grid;
        let planes = g.planes();
        // The column through the centre: dielectric below the void, vacuum in it.
        let c = (g.nx / 2) * g.ny + g.ny / 2;
        let k_void = ((0.0008 / g.dz) as usize).max(1);
        let k_wall = ((0.0002 / g.dz) as usize).max(1);
        let cb_void = p.coefficients[5][c * planes + k_void];
        let cb_wall = p.coefficients[5][c * planes + k_wall];
        assert!((cb_void - g.dt / EPS0).abs() < 1e-9 * cb_void);
        assert!((cb_wall - g.dt / (EPS0 * 2.55)).abs() < 1e-9 * cb_wall);
    }
}
