//! HARP-039 Work Package 2: opt-in conformal coefficient update of one planar
//! PEC copper layer.
//!
//! Lowers the WP1 cut survey of a copper plane into the prepared CPU
//! coefficient arrays of a [`PhysicalMesh`] (`pec`, `mass`, `ie`, `sh`) and
//! into native `metaclaw.edge-overrides/1` entries, by the rule frozen in
//! `docs/harp/HARP039_CONFORMAL_BOARD_WP0_20261129.md`: whole PEC edges,
//! `mass /= f_l` with `ie = 1 / sqrt(mass)` on admitted partial edges and
//! `sh /= sqrt(f_A_eff)` on admitted partial faces, clocked at
//! `dt3 = s * 0.8 * vacuum_CFL`. Out-of-plane entities keep their full metric.
//!
//! Nothing calls this by default. [`CopperMode::Staircase`], the default, is
//! the whole-edge rasterization of the cell-centre staircase. On copper whose
//! edges lie on mesh lines (every `/1`, `/2` and `/4` input) both modes reduce
//! to the existing whole-edge rule bit for bit. No schema, scene or solve path
//! selects the conformal mode yet.
use super::{CLAMP_SCALE, EdgeAxis, EdgeRef, Layer, MAX_CLAMP_AREA_RATIO, Result, Survey, check_axis, survey};
use crate::layout_em::geometry::via_round::{Edge, Entries};
use crate::physical::{EPS0, MU0, PhysicalMesh};
use std::collections::{BTreeMap, BTreeSet};

pub const CONTRACT: &str = "metaclaw.harp-conformal-board-update/1";
/// Frozen ceiling: each certified `omega_upper * dt` stays strictly below it.
pub const MAX_OMEGA_DT: f64 = 1.9;
/// Clock factor of the existing route, `dt = 0.8 * vacuum_CFL`.
pub const BARE_CLOCK: f64 = 0.8;
/// Largest `1 / f_l` admitted by `metaclaw.edge-overrides/1`.
pub const NATIVE_MAX_MASS_SCALE: f64 = 20.;
/// Largest `1 / sqrt(f_A_eff)` admitted by `metaclaw.edge-overrides/1`
/// (`f_A_eff >= 0.0625`). Owner Decision 112 (2026-12-04) widened it from 2
/// so the generic rotated directions (3,1), (3,2), (4,1) and (4,3), which
/// need up to 3.623 at `s = 0.7`, emit natively.
pub const NATIVE_MAX_SH_SCALE: f64 = 4.;

/// How one copper plane enters the coefficient arrays.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CopperMode {
    /// Cells whose centre lies in closed copper are metal; all their edges
    /// are whole PEC edges. No metric changes.
    #[default]
    Staircase,
    /// Cut edges and faces with clamp scale `s` in (0, 1].
    Conformal { s: f64 },
}

impl CopperMode {
    /// The frozen candidate, `s = 0.7`.
    pub fn conformal() -> Self {
        Self::Conformal { s: CLAMP_SCALE }
    }

    /// Factor on the bare clock `0.8 * vacuum_CFL`.
    pub fn clock_scale(self) -> f64 {
        match self {
            Self::Staircase => 1.,
            Self::Conformal { s } => s,
        }
    }
}

/// Coefficient changes of one copper plane on the in-plane axes `xs`, `ys`.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneUpdate {
    pub mode: CopperMode,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub pec_edges: BTreeSet<EdgeRef>,
    /// `1 / f_l` of every admitted partial edge.
    pub mass_scales: BTreeMap<EdgeRef, f64>,
    /// `1 / sqrt(f_A_eff)` of every admitted partial face with a live row.
    pub sh_scales: BTreeMap<[usize; 2], f64>,
    /// The WP1 survey behind a conformal plan.
    pub survey: Option<Survey>,
}

/// What [`PlaneUpdate::apply`] changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApplyReport {
    pub pec_edges: usize,
    pub scaled_edges: usize,
    pub scaled_faces: usize,
    /// Edges on the outer primary boundary: already PEC, not stored.
    pub boundary_edges: usize,
}

/// Certified clock of a prepared mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clock {
    pub vacuum_cfl: f64,
    pub dt: f64,
    pub omega_upper: f64,
    pub omega_dt: f64,
    pub admitted: bool,
}

fn rim(face: [usize; 2]) -> [EdgeRef; 4] {
    let [i, j] = face;
    [
        EdgeRef { axis: EdgeAxis::X, i, j },
        EdgeRef { axis: EdgeAxis::X, i, j: j + 1 },
        EdgeRef { axis: EdgeAxis::Y, i, j },
        EdgeRef { axis: EdgeAxis::Y, i: i + 1, j },
    ]
}

fn component(edge: &EdgeRef) -> usize {
    match edge.axis {
        EdgeAxis::X => 0,
        EdgeAxis::Y => 1,
    }
}

fn electric(mesh: &PhysicalMesh, edge: &EdgeRef, k: usize) -> Option<usize> {
    mesh.layout.electric_index(component(edge), [edge.i as i32, edge.j as i32, k as i32])
}

fn magnetic(mesh: &PhysicalMesh, face: [usize; 2], k: usize) -> Option<usize> {
    mesh.layout.magnetic_index(2, [face[0] as i32, face[1] as i32, k as i32])
}

/// Bare absolute curl coefficient `B_fe = ie[e] * sh[h] / width` of the
/// prepared arrays on node plane `k`, as in the native metric curl. Edges on
/// the outer boundary are not states and enter with zero weight.
pub fn mesh_bare(mesh: &PhysicalMesh, k: usize) -> impl Fn([usize; 2], EdgeRef) -> f64 + '_ {
    move |face, edge| {
        let (Some(h), Some(e)) = (magnetic(mesh, face, k), electric(mesh, &edge, k)) else {
            return 0.;
        };
        // Ex differences across the face's y width, Ey across its x width.
        let (axis, cell) = match edge.axis {
            EdgeAxis::X => (1, face[1]),
            EdgeAxis::Y => (0, face[0]),
        };
        mesh.ie[e] * mesh.sh[h] / mesh.widths[mesh.layout.v[28 + axis] as usize + cell]
    }
}

/// Plan the coefficient changes of `layer` on `xs` x `ys`. A conformal plan
/// fails closed on any cut-topology refusal or a clamp budget above
/// `MAX_CLAMP_AREA_RATIO` (5 % since Owner Decision 112, 2026-12-04).
pub fn plan(
    layer: &Layer,
    xs: &[f64],
    ys: &[f64],
    mode: CopperMode,
    bare: impl Fn([usize; 2], EdgeRef) -> f64,
) -> Result<PlaneUpdate> {
    let tol = layer.tolerance();
    check_axis(xs, tol, "x")?;
    check_axis(ys, tol, "y")?;
    let mut out = PlaneUpdate {
        mode,
        xs: xs.to_vec(),
        ys: ys.to_vec(),
        pec_edges: BTreeSet::new(),
        mass_scales: BTreeMap::new(),
        sh_scales: BTreeMap::new(),
        survey: None,
    };
    match mode {
        CopperMode::Staircase => {
            for j in 0..ys.len() - 1 {
                for i in 0..xs.len() - 1 {
                    let centre = [0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])];
                    if layer.contains_closed(centre) {
                        out.pec_edges.extend(rim([i, j]));
                    }
                }
            }
        }
        CopperMode::Conformal { s } => {
            let cut = survey(layer, xs, ys, s, bare)?;
            if let Some((edge, reason)) = cut.refused_edges.first() {
                return Err(format!(
                    "Conformal copper refused: {} cut edges fail the topology rule; first {edge:?}: {reason:?}",
                    cut.refused_edges.len()
                ));
            }
            if let Some((face, reason)) = cut.refused_faces.first() {
                return Err(format!(
                    "Conformal copper refused: {} cut faces fail the topology rule; first {face:?}: {reason:?}",
                    cut.refused_faces.len()
                ));
            }
            if !cut.budget.admitted {
                return Err(format!(
                    "Conformal clamp adds {:.4} % of the cut free area, above the {} % budget (Owner Decision 112)",
                    100. * cut.budget.ratio,
                    100. * MAX_CLAMP_AREA_RATIO
                ));
            }
            lower_survey(&mut out, cut);
        }
    }
    Ok(out)
}

/// Whole PEC edges, `1 / f_l` and `1 / sqrt(f_A_eff)` from an admitted survey.
fn lower_survey(out: &mut PlaneUpdate, cut: Survey) {
    out.pec_edges.extend(cut.pec_edges.iter().copied());
    out.mass_scales.extend(cut.partial_edges.iter().map(|(edge, f_l)| (*edge, 1. / f_l)));
    for (face, clamp) in &cut.partial_faces {
        // A face bounded only by PEC edges has a zero curl row already.
        if !rim(*face).iter().all(|edge| out.pec_edges.contains(edge)) {
            out.sh_scales.insert(*face, 1. / clamp.f_a_eff.sqrt());
        }
    }
    out.survey = Some(cut);
}

impl PlaneUpdate {
    fn bind(&self, mesh: &PhysicalMesh, k: usize, unit_m: f64) -> Result<()> {
        if !(unit_m.is_finite() && unit_m > 0.) {
            return Err("Conformal plane unit must be a positive finite length in metres".into());
        }
        for (axis, plane) in [&self.xs, &self.ys].into_iter().enumerate() {
            let prepared = &mesh.axes[axis];
            let tol = 1e-9 * (plane[plane.len() - 1] - plane[0]) * unit_m;
            if prepared.len() != plane.len()
                || prepared.iter().zip(plane).any(|(m, p)| (m - p * unit_m).abs() > tol)
            {
                return Err("Conformal plane axes do not match the prepared mesh".into());
            }
        }
        if k >= mesh.axes[2].len() {
            return Err("Conformal plane lies outside the prepared z nodes".into());
        }
        Ok(())
    }

    /// Apply the plan to the prepared arrays on node plane `k` (`unit_m`
    /// metres per plan unit). Everything is checked before anything changes,
    /// so a refusal leaves `mesh` untouched. The arithmetic is the native
    /// edge-override arithmetic (`mass *= m`, `ie = 1 / sqrt(mass)`, `sh *= s`).
    pub fn apply(&self, mesh: &mut PhysicalMesh, k: usize, unit_m: f64) -> Result<ApplyReport> {
        self.bind(mesh, k, unit_m)?;
        let mut report = ApplyReport::default();
        let mut pec = Vec::with_capacity(self.pec_edges.len());
        for edge in &self.pec_edges {
            match electric(mesh, edge, k) {
                Some(i) => pec.push(i),
                None => report.boundary_edges += 1,
            }
        }
        let mut mass = Vec::with_capacity(self.mass_scales.len());
        for (edge, &m) in &self.mass_scales {
            let Some(i) = electric(mesh, edge, k) else {
                report.boundary_edges += 1;
                continue;
            };
            if mesh.pec[i] != 0 {
                return Err(format!("Conformal partial edge {edge:?} is already PEC in the prepared mesh"));
            }
            mass.push((i, m));
        }
        let mut sh = Vec::with_capacity(self.sh_scales.len());
        for (face, &s) in &self.sh_scales {
            let i = magnetic(mesh, *face, k).ok_or("Conformal face lies outside native storage")?;
            if mesh.h_excluded[i] != 0 || mesh.sh[i] == 0. {
                return Err(format!("Conformal face {face:?} is excluded in the prepared mesh"));
            }
            sh.push((i, s));
        }
        for &i in &pec {
            mesh.pec[i] = 1;
        }
        for &(i, m) in &mass {
            mesh.mass[i] *= m;
            mesh.ie[i] = 1. / mesh.mass[i].sqrt();
        }
        for &(i, s) in &sh {
            mesh.sh[i] *= s;
        }
        report.pec_edges = pec.len();
        report.scaled_edges = mass.len();
        report.scaled_faces = sh.len();
        Ok(report)
    }

    /// Add the plan to native `metaclaw.edge-overrides/1` entries on node
    /// plane `k`. Existing entries are kept; a scaled entity that another
    /// override already owns, or a scale outside the native schema range, is
    /// refused before any entry is added.
    #[cfg_attr(not(test), expect(dead_code, reason = "no /3 board compiler consumes it yet"))]
    pub(crate) fn emit(&self, k: usize, entries: &mut Entries) -> Result<()> {
        let (nx, ny) = (self.xs.len(), self.ys.len());
        let stored = |edge: &EdgeRef| match edge.axis {
            EdgeAxis::X => edge.j > 0 && edge.j + 1 < ny,
            EdgeAxis::Y => edge.i > 0 && edge.i + 1 < nx,
        };
        let q = |edge: &EdgeRef| -> Edge { [component(edge), edge.i, edge.j, k] };
        let mass: Vec<_> = self.mass_scales.iter().filter(|(e, _)| stored(e)).collect();
        let thin = mass.iter().filter(|(_, m)| **m > NATIVE_MAX_MASS_SCALE).count();
        let small = self.sh_scales.values().filter(|s| **s > NATIVE_MAX_SH_SCALE).count();
        if thin + small > 0 {
            return Err(format!(
                "Conformal coefficients exceed metaclaw.edge-overrides/1: {thin} edges with f_l < 0.05 and {small} faces with f_A_eff < 0.0625"
            ));
        }
        for edge in self.pec_edges.iter().filter(|e| stored(e)) {
            if entries.electric.get(&q(edge)).is_some_and(Option::is_some) {
                return Err(format!("Conformal PEC edge {edge:?} overlaps a scaled edge override"));
            }
        }
        for (edge, _) in &mass {
            if entries.electric.contains_key(&q(edge)) {
                return Err(format!("Conformal partial edge {edge:?} overlaps an existing edge override"));
            }
        }
        for face in self.sh_scales.keys() {
            if entries.magnetic.contains_key(&[2, face[0], face[1], k]) {
                return Err(format!("Conformal face {face:?} overlaps an existing face override"));
            }
        }
        for edge in self.pec_edges.iter().filter(|e| stored(e)) {
            entries.pec(q(edge));
        }
        for (edge, &m) in mass {
            entries.electric.insert(q(edge), Some(m));
        }
        for (face, &s) in &self.sh_scales {
            entries.magnetic.insert([2, face[0], face[1], k], s);
        }
        Ok(())
    }
}

/// Plan `layer` against the mesh's own bare arrays on node plane `k`, then
/// apply it. `unit_m` converts plan units (the layout route uses mm) to metres.
pub fn lower_onto(
    layer: &Layer,
    mesh: &mut PhysicalMesh,
    k: usize,
    unit_m: f64,
    mode: CopperMode,
) -> Result<PlaneUpdate> {
    if !(unit_m.is_finite() && unit_m > 0.) {
        return Err("Conformal plane unit must be a positive finite length in metres".into());
    }
    let xs: Vec<f64> = mesh.axes[0].iter().map(|x| x / unit_m).collect();
    let ys: Vec<f64> = mesh.axes[1].iter().map(|y| y / unit_m).collect();
    let update = plan(layer, &xs, &ys, mode, mesh_bare(mesh, k))?;
    update.apply(mesh, k, unit_m)?;
    Ok(update)
}

/// Vacuum CFL limit from the global minimum spacing on each axis (metres).
pub fn vacuum_cfl(axes: &[Vec<f64>; 3]) -> f64 {
    let speed = 1. / (EPS0 * MU0).sqrt();
    let sum: f64 = axes
        .iter()
        .map(|a| {
            let width = a.windows(2).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min);
            1. / (width * width)
        })
        .sum();
    1. / (speed * sum.sqrt())
}

/// Certify `dt = clock_scale * 0.8 * vacuum_CFL` against the certified curl
/// bound of the prepared arrays (`edge_hodge::omega_max`).
pub fn certify(mesh: &PhysicalMesh, clock_scale: f64) -> Result<Clock> {
    if !(clock_scale.is_finite() && clock_scale > 0. && clock_scale <= 1.) {
        return Err("Clock scale must lie in (0, 1]".into());
    }
    let vacuum_cfl = vacuum_cfl(&mesh.axes);
    let dt = clock_scale * BARE_CLOCK * vacuum_cfl;
    let omega_upper = crate::edge_hodge::omega_max(mesh).map_err(|error| error.to_string())?;
    let omega_dt = omega_upper * dt;
    Ok(Clock {
        vacuum_cfl,
        dt,
        omega_upper,
        omega_dt,
        admitted: omega_dt.is_finite() && omega_dt < MAX_OMEGA_DT,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::BoundaryWalls;
    use crate::filter_observers::modal_energy::native_curl;
    use crate::layout_em::board;

    const TOL: f64 = 1e-9;
    const MM: f64 = 1e-3;
    const SPAN: [f64; 2] = [2., 1.6];
    const PITCH: f64 = 0.1;

    fn uniform(lo: f64, hi: f64, n: usize) -> Vec<f64> {
        (0..=n).map(|k| lo + (hi - lo) * k as f64 / n as f64).collect()
    }

    fn axes() -> (Vec<f64>, Vec<f64>) {
        let n = SPAN.map(|s| (s / PITCH).round() as usize);
        (uniform(0., SPAN[0], n[0]), uniform(0., SPAN[1], n[1]))
    }

    /// Vacuum mesh. With magnetic z walls the single active node plane
    /// `k = 1` carries z-uniform Ex/Ey/Hz, a 2-D TE problem in the native
    /// operator. The certified bound refuses the zeroed magnetic-wall rows,
    /// so clocks are certified on the PEC-walled twin, whose operator contains
    /// the magnetic-wall operator as a row restriction.
    fn mesh_with(pmc: bool) -> PhysicalMesh {
        let (xs, ys) = axes();
        let zs = vec![0., 5., 10.];
        let axes = [xs, ys, zs].map(|a| a.iter().map(|v| v * MM).collect());
        let mut mesh = PhysicalMesh::compile_with(axes, &[], &[], &[], false).unwrap();
        BoundaryWalls { pmc: [false, false, false, false, pmc, pmc] }.apply(&mut mesh).unwrap();
        mesh
    }

    fn mesh() -> PhysicalMesh {
        mesh_with(true)
    }

    fn outer() -> Vec<[f64; 2]> {
        vec![[-1., -1.], [SPAN[0] + 1., -1.], [SPAN[0] + 1., SPAN[1] + 1.], [-1., SPAN[1] + 1.]]
    }

    /// Copper everywhere except a free rectangular cavity with corner `p0`
    /// and sides `m u`, `n v` along the lattice direction `u = step * PITCH`
    /// and its normal `v`. Corners on mesh nodes keep every cut edge to one
    /// free interval reaching an endpoint; an oblique corner inside an edge
    /// is refused by the frozen topology rule.
    struct Cavity {
        p0: [f64; 2],
        step: [f64; 2],
        m: f64,
        n: f64,
    }

    impl Cavity {
        fn sides(&self) -> ([f64; 2], [f64; 2]) {
            let u = [self.m * self.step[0] * PITCH, self.m * self.step[1] * PITCH];
            let v = [-self.n * self.step[1] * PITCH, self.n * self.step[0] * PITCH];
            (u, v)
        }
        fn a(&self) -> f64 {
            let (u, _) = self.sides();
            u[0].hypot(u[1])
        }
        fn layer(&self) -> Layer {
            let (u, v) = self.sides();
            let p = self.p0;
            let hole = vec![p, [p[0] + u[0], p[1] + u[1]], [p[0] + u[0] + v[0], p[1] + u[1] + v[1]], [p[0] + v[0], p[1] + v[1]]];
            Layer::new(&[outer(), hole], TOL).unwrap()
        }
        /// Exact TE(1,0) angular frequency along the long side: `c pi / a`.
        fn omega(&self) -> f64 {
            std::f64::consts::PI / ((EPS0 * MU0).sqrt() * self.a() * MM)
        }
        /// TE(1,0) Hz pattern `cos(pi t)`, `t` the fraction along `u`, on the
        /// active plane's free face centres.
        fn pattern(&self, mesh: &PhysicalMesh) -> Vec<f64> {
            let (xs, ys) = axes();
            let (u, v) = self.sides();
            let (uu, vv) = (u[0] * u[0] + u[1] * u[1], v[0] * v[0] + v[1] * v[1]);
            let mut h = vec![0.; mesh.sh.len()];
            for j in 0..ys.len() - 1 {
                for i in 0..xs.len() - 1 {
                    let p = [0.5 * (xs[i] + xs[i + 1]) - self.p0[0], 0.5 * (ys[j] + ys[j + 1]) - self.p0[1]];
                    let (t, w) = ((p[0] * u[0] + p[1] * u[1]) / uu, (p[0] * v[0] + p[1] * v[1]) / vv);
                    if (0. ..1.).contains(&t) && (0. ..1.).contains(&w) {
                        h[magnetic(mesh, [i, j], 1).unwrap()] = (std::f64::consts::PI * t).cos();
                    }
                }
            }
            h
        }
    }

    /// Lattice directions (2, 1) and (1, 1): walls at 26.6 degrees cut
    /// edges and faces at generic fractions; at 45 degrees through nodes they
    /// halve faces and leave edges whole. Both stay below 1 %.
    const ROTATED: [Cavity; 2] = [
        Cavity { p0: [0.6, 0.2], step: [2., 1.], m: 5., n: 3. },
        Cavity { p0: [0.7, 0.2], step: [1., 1.], m: 8., n: 5. },
    ];
    /// Generic rotated lattice directions (3,1), (3,2), (4,1) and (4,3) with
    /// their clamp ratios at `s = 0.7`: refused by the WP0 1 % budget,
    /// admitted by the 5 % budget of Owner Decision 112 (2026-12-04). The
    /// ratio depends on the direction only, not on the cavity size.
    const GENERIC: [(Cavity, f64); 4] = [
        (Cavity { p0: [0.5, 0.3], step: [3., 1.], m: 4., n: 2. }, 0.01771),
        (Cavity { p0: [0.8, 0.1], step: [3., 2.], m: 3., n: 2. }, 0.01396),
        (Cavity { p0: [0.5, 0.3], step: [4., 1.], m: 3., n: 2. }, 0.02937),
        (Cavity { p0: [0.6, 0.2], step: [4., 3.], m: 2., n: 1. }, 0.01151),
    ];
    /// A weaker clamp `s = 0.9` on the same directions adds 5.7 to 12.5 %.
    const OVER_BUDGET_SCALE: f64 = 0.9;
    const ALIGNED: Cavity = Cavity { p0: [0.4, 0.4], step: [1., 0.], m: 12., n: 7. };

    struct Ring {
        /// Spatial (dispersion-corrected) angular frequency of the peak.
        omega: f64,
        energy_drift: f64,
        finite: bool,
    }

    /// Lossless leapfrog of the native metric curl `C` from the pattern:
    /// `e += dt C^T h`, `h -= dt C e`. The record `<pattern, h>` is windowed
    /// and its spectral peak inverted through `sin(w dt / 2) = dt lambda / 2`,
    /// so the result is the operator eigenvalue `lambda`, not the clock.
    fn ring(mesh: &PhysicalMesh, dt: f64, pattern: &[f64], expected: f64, periods: f64) -> Ring {
        let curl = native_curl(mesh).unwrap();
        let free: Vec<f64> = mesh.pec.iter().map(|&p| f64::from(u8::from(p == 0))).collect();
        let mut h = pattern.to_vec();
        let mut e = vec![0.; curl.cols];
        let steps = (periods * std::f64::consts::TAU / (expected * dt)).ceil() as usize;
        let mut record = Vec::with_capacity(steps);
        let (mut first, mut drift, mut finite) = (None, 0f64, true);
        for _ in 0..steps {
            let d = curl.transpose_matvec(&h);
            for ((x, d), f) in e.iter_mut().zip(d).zip(&free) {
                *x += dt * d * f;
            }
            let d = curl.matvec(&e);
            let old = h.clone();
            for (x, d) in h.iter_mut().zip(d) {
                *x -= dt * d;
            }
            // The leapfrog invariant |e^n|^2 + <h^(n-1/2), h^(n+1/2)>.
            let energy = e.iter().map(|x| x * x).sum::<f64>()
                + old.iter().zip(&h).map(|(a, b)| a * b).sum::<f64>();
            finite &= energy.is_finite() && h.iter().chain(&e).all(|x| x.is_finite());
            let reference = *first.get_or_insert(energy);
            drift = drift.max((energy / reference - 1.).abs());
            record.push(pattern.iter().zip(&h).map(|(a, b)| a * b).sum::<f64>());
        }
        let n = record.len();
        let windowed: Vec<f64> = record
            .iter()
            .enumerate()
            .map(|(k, x)| x * (1. - (std::f64::consts::TAU * k as f64 / (n - 1) as f64).cos()))
            .collect();
        let power = |omega: f64| {
            let (mut re, mut im) = (0., 0.);
            for (k, x) in windowed.iter().enumerate() {
                let phase = omega * dt * k as f64;
                re += x * phase.cos();
                im -= x * phase.sin();
            }
            re * re + im * im
        };
        let (lo, hi) = (0.85 * expected, 1.15 * expected);
        let grid = 300;
        let step = (hi - lo) / grid as f64;
        let best = (0..=grid)
            .map(|g| lo + step * g as f64)
            .max_by(|a, b| power(*a).total_cmp(&power(*b)))
            .unwrap();
        let (mut a, mut b) = (best - step, best + step);
        let golden = 0.5 * (5f64.sqrt() - 1.);
        for _ in 0..60 {
            let (c, d) = (b - golden * (b - a), a + golden * (b - a));
            if power(c) > power(d) {
                b = d;
            } else {
                a = c;
            }
        }
        let peak = 0.5 * (a + b);
        Ring { omega: 2. / dt * (0.5 * peak * dt).sin(), energy_drift: drift, finite }
    }

    /// Lower `cavity` onto the magnetic-wall run mesh and its PEC-walled
    /// twin; return the run mesh, the twin's certified clock and the plan.
    fn lowered(cavity: &Cavity, mode: CopperMode) -> (PhysicalMesh, Clock, PlaneUpdate) {
        let layer = cavity.layer();
        let (mut run, mut twin) = (mesh_with(true), mesh_with(false));
        let update = lower_onto(&layer, &mut run, 1, MM, mode).unwrap();
        assert_eq!(lower_onto(&layer, &mut twin, 1, MM, mode).unwrap(), update);
        (run, certify(&twin, mode.clock_scale()).unwrap(), update)
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn grid_aligned_copper_is_bit_identical_in_both_modes_and_matches_whole_edges() {
        let hole = vec![[0.4, 0.4], [1.6, 0.4], [1.6, 1.1], [0.4, 1.1]];
        let rings = vec![outer(), hole];
        let layer = Layer::new(&rings, TOL).unwrap();
        let untouched = mesh();
        let (mut staircase, mut conformal) = (mesh(), mesh());
        let s = lower_onto(&layer, &mut staircase, 1, MM, CopperMode::default()).unwrap();
        let c = lower_onto(&layer, &mut conformal, 1, MM, CopperMode::conformal()).unwrap();
        assert_eq!(CopperMode::default(), CopperMode::Staircase);
        assert!(c.mass_scales.is_empty() && c.sh_scales.is_empty());
        assert_eq!(s.pec_edges, c.pec_edges);
        assert_eq!(c.survey.as_ref().unwrap().budget.cut_faces, 0);
        for (a, b) in [(&staircase, &conformal), (&untouched, &staircase)] {
            assert_eq!(bits(&a.mass), bits(&b.mass));
            assert_eq!(bits(&a.ie), bits(&b.ie));
            assert_eq!(bits(&a.sh), bits(&b.sh));
            assert_eq!(bits(&a.widths), bits(&b.widths));
            assert_eq!(a.h_excluded, b.h_excluded);
        }
        assert_eq!(staircase.pec, conformal.pec);
        assert_ne!(untouched.pec, staircase.pec);
        // The board route's whole-edge rule on its own rectangle lowering.
        let rects = board::rectangles(&rings).unwrap();
        let (xs, ys) = axes();
        let mut expected = BTreeSet::new();
        for j in 0..ys.len() {
            for i in 0..xs.len() {
                if i + 1 < xs.len() && board::covers_line(&rects, 1, ys[j], xs[i], xs[i + 1]) {
                    expected.insert(EdgeRef { axis: EdgeAxis::X, i, j });
                }
                if j + 1 < ys.len() && board::covers_line(&rects, 0, xs[i], ys[j], ys[j + 1]) {
                    expected.insert(EdgeRef { axis: EdgeAxis::Y, i, j });
                }
            }
        }
        assert_eq!(c.pec_edges, expected);
        let (mut a, mut b) = (Entries::default(), Entries::default());
        s.emit(1, &mut a).unwrap();
        c.emit(1, &mut b).unwrap();
        assert_eq!(a.json().unwrap().to_string(), b.json().unwrap().to_string());
    }

    #[test]
    fn emission_keeps_existing_overrides_and_refuses_conflicts() {
        let (xs, ys) = axes();
        let mut via = Entries::default();
        via.mass([0, 3, 3, 1], 1.5).unwrap();
        via.face([2, 3, 3, 1], 1.25).unwrap();
        let before = via.json().unwrap().to_string();
        let mut update = PlaneUpdate {
            mode: CopperMode::conformal(),
            xs,
            ys,
            pec_edges: BTreeSet::new(),
            mass_scales: BTreeMap::new(),
            sh_scales: BTreeMap::new(),
            survey: None,
        };
        let mut entries = Entries { electric: via.electric.clone(), magnetic: via.magnetic.clone() };
        update.emit(1, &mut entries).unwrap();
        assert_eq!(entries.json().unwrap().to_string(), before);
        let partial = EdgeRef { axis: EdgeAxis::X, i: 7, j: 5 };
        update.mass_scales.insert(partial, 1. / 0.4);
        update.sh_scales.insert([7, 5], 1. / 0.6f64.sqrt());
        // Edges on the outer boundary are implicit PEC and never emitted.
        update.pec_edges.insert(EdgeRef { axis: EdgeAxis::X, i: 0, j: 0 });
        update.pec_edges.insert(EdgeRef { axis: EdgeAxis::Y, i: 8, j: 5 });
        update.emit(1, &mut entries).unwrap();
        assert_eq!(entries.electric[&[0, 7, 5, 1]], Some(2.5));
        assert_eq!(entries.electric[&[1, 8, 5, 1]], None);
        assert!(!entries.electric.contains_key(&[0, 0, 0, 1]));
        assert_eq!(entries.electric[&[0, 3, 3, 1]], Some(1.5));
        let mut conflict = Entries { electric: via.electric.clone(), magnetic: via.magnetic.clone() };
        let mut overlapping = update.clone();
        overlapping.mass_scales.insert(EdgeRef { axis: EdgeAxis::X, i: 3, j: 3 }, 2.);
        assert!(overlapping.emit(1, &mut conflict).unwrap_err().contains("overlaps"));
        assert_eq!(conflict.json().unwrap().to_string(), before);
        let mut thin = update.clone();
        thin.mass_scales.insert(EdgeRef { axis: EdgeAxis::Y, i: 9, j: 5 }, 1. / 0.04);
        assert!(thin.emit(1, &mut Entries::default()).unwrap_err().contains("f_l < 0.05"));
        let mut small = update;
        let mut edge = small.clone();
        edge.sh_scales.insert([9, 5], NATIVE_MAX_SH_SCALE);
        edge.emit(1, &mut Entries::default()).unwrap();
        small.sh_scales.insert([9, 5], NATIVE_MAX_SH_SCALE.next_up());
        assert!(small.emit(1, &mut Entries::default()).unwrap_err().contains("f_A_eff < 0.0625"));
        small.sh_scales.insert([9, 5], 1. / 0.05f64.sqrt());
        assert!(small.emit(1, &mut Entries::default()).unwrap_err().contains("f_A_eff < 0.0625"));
    }

    #[test]
    fn apply_binds_axes_and_refuses_before_mutating() {
        let cavity = &ROTATED[0];
        let mut mesh = mesh();
        let (xs, ys) = axes();
        let update = plan(&cavity.layer(), &xs, &ys, CopperMode::conformal(), mesh_bare(&mesh, 1)).unwrap();
        let pristine = mesh.clone();
        assert!(update.apply(&mut mesh, 1, 1e-6).unwrap_err().contains("do not match"));
        assert!(update.apply(&mut mesh, 3, MM).unwrap_err().contains("z nodes"));
        let mut blocked = update.clone();
        let (&edge, _) = blocked.mass_scales.iter().find(|(e, _)| electric(&mesh, e, 1).is_some()).unwrap();
        blocked.pec_edges.clear();
        let index = electric(&mesh, &edge, 1).unwrap();
        mesh.pec[index] = 1;
        let marked = mesh.clone();
        assert!(blocked.apply(&mut mesh, 1, MM).unwrap_err().contains("already PEC"));
        assert_eq!(bits(&mesh.mass), bits(&marked.mass));
        assert_eq!(bits(&mesh.sh), bits(&pristine.sh));
        let mut fresh = pristine.clone();
        let report = update.apply(&mut fresh, 1, MM).unwrap();
        assert_eq!(report.scaled_faces, update.sh_scales.len());
        assert_eq!(report.scaled_edges + report.pec_edges + report.boundary_edges,
            update.mass_scales.len() + update.pec_edges.len());
        for (edge, m) in &update.mass_scales {
            if let Some(i) = electric(&fresh, edge, 1) {
                assert_eq!(fresh.mass[i], pristine.mass[i] * m);
                assert_eq!(fresh.ie[i], 1. / fresh.mass[i].sqrt());
            }
        }
    }

    #[test]
    fn grid_aligned_cavity_recovers_the_analytic_mode() {
        let cavity = &ALIGNED;
        let (mesh, clock, update) = lowered(cavity, CopperMode::default());
        assert_eq!(lowered(cavity, CopperMode::conformal()).2.pec_edges, update.pec_edges);
        let run = ring(&mesh, clock.dt, &cavity.pattern(&mesh), cavity.omega(), 120.);
        // Yee dispersion only: (2 / h) sin(k h / 2) against k at 12 cells.
        let kh = std::f64::consts::PI * PITCH / cavity.a();
        let yee = 2. / kh * (kh / 2.).sin() - 1.;
        let error = run.omega / cavity.omega() - 1.;
        assert!((error - yee).abs() < 1e-5, "{error} vs {yee}");
    }

    #[test]
    fn conformal_halves_the_rotated_cavity_frequency_error() {
        for cavity in &ROTATED {
            let exact = cavity.omega();
            let mut errors = [0.; 2];
            for (slot, mode) in [CopperMode::Staircase, CopperMode::conformal()].into_iter().enumerate() {
                let (mesh, clock, update) = lowered(cavity, mode);
                let run = ring(&mesh, clock.dt, &cavity.pattern(&mesh), exact, 120.);
                errors[slot] = run.omega / exact - 1.;
                if let Some(survey) = &update.survey {
                    assert!(!update.sh_scales.is_empty() && survey.admitted());
                }
            }
            let [staircase, conformal] = errors;
            eprintln!("step {:?}: staircase {staircase:+.5}, conformal {conformal:+.5}", cavity.step);
            assert!(conformal.abs() <= 0.5 * staircase.abs(), "{conformal} vs {staircase}");
            assert!(conformal.abs() < 0.01, "{conformal}");
        }
    }

    #[test]
    fn conformal_clock_is_certified_and_the_lossless_run_stays_bounded() {
        // The bare certificate is on the prepared arrays before any cut.
        let bare = certify(&mesh_with(false), 1.).unwrap();
        for cavity in &ROTATED {
            let (mesh, clock, update) = lowered(cavity, CopperMode::conformal());
            // Diagnostic only: the same arrays at the bare clock.
            let diagnostic = clock.omega_upper * BARE_CLOCK * clock.vacuum_cfl;
            eprintln!(
                "step {:?}: bare {:.4}, dt3 {:.4}, bare clock {:.4}, clamped {} of {}, ratio {:.5}",
                cavity.step,
                bare.omega_dt,
                clock.omega_dt,
                diagnostic,
                update.survey.as_ref().unwrap().budget.clamped_faces,
                update.survey.as_ref().unwrap().budget.cut_faces,
                update.survey.as_ref().unwrap().budget.ratio
            );
            assert!(bare.admitted && clock.admitted, "{bare:?} {clock:?}");
            assert!(clock.dt == CLAMP_SCALE * BARE_CLOCK * clock.vacuum_cfl);
            // Clamped faces bound the row sums by the bare ones over s^2.
            assert!(clock.omega_upper <= bare.omega_upper / CLAMP_SCALE);
            let run = ring(&mesh, clock.dt, &cavity.pattern(&mesh), cavity.omega(), 120.);
            assert!(run.finite);
            assert!(run.energy_drift < 1e-9, "{}", run.energy_drift);
        }
    }

    #[test]
    fn generic_rotated_angles_admit_under_the_decision_112_budget() {
        let bare = certify(&mesh_with(false), 1.).unwrap();
        let mut worst_sh: f64 = 1.;
        for (cavity, expected) in &GENERIC {
            let (mesh, clock, update) = lowered(cavity, CopperMode::conformal());
            let survey = update.survey.as_ref().unwrap();
            let budget = &survey.budget;
            assert!(survey.admitted(), "{:?}", cavity.step);
            assert!((budget.ratio - expected).abs() < 1e-4, "{:?}: {}", cavity.step, budget.ratio);
            // Refused by the WP0 1 % budget, inside the Decision 112 budget.
            assert!(budget.ratio > 0.01 && budget.ratio <= MAX_CLAMP_AREA_RATIO);
            assert!(budget.clamped_faces > 0 && !update.sh_scales.is_empty());
            // The clock is unchanged by the wider budget and still certified.
            assert!(clock.dt == CLAMP_SCALE * BARE_CLOCK * clock.vacuum_cfl);
            assert!(clock.admitted && clock.omega_dt < MAX_OMEGA_DT, "{clock:?}");
            assert!(clock.omega_upper <= bare.omega_upper / CLAMP_SCALE, "{clock:?} vs {bare:?}");
            let exact = cavity.omega();
            let run = ring(&mesh, clock.dt, &cavity.pattern(&mesh), exact, 120.);
            assert!(run.finite, "{:?}", cavity.step);
            assert!(run.energy_drift < 1e-9, "{:?}: {}", cavity.step, run.energy_drift);
            let (stair_mesh, stair_clock, _) = lowered(cavity, CopperMode::Staircase);
            let stair = ring(&stair_mesh, stair_clock.dt, &cavity.pattern(&stair_mesh), exact, 120.);
            let (staircase, conformal) = (stair.omega / exact - 1., run.omega / exact - 1.);
            assert!(conformal.abs() <= 0.5 * staircase.abs(), "{conformal} vs {staircase}");
            assert!(conformal.abs() < 0.01, "{conformal}");
            // Native emission follows the metaclaw.edge-overrides/1 range.
            let max_sh = update.sh_scales.values().copied().fold(1., f64::max);
            let max_mass = update.mass_scales.values().copied().fold(1., f64::max);
            // Owner Decision 112 widened the native sh range to 4, so every
            // generic direction now emits.
            let emitted = update.emit(1, &mut Entries::default());
            assert!(max_sh <= NATIVE_MAX_SH_SCALE && max_mass <= NATIVE_MAX_MASS_SCALE, "{max_sh} {max_mass}");
            assert!(emitted.is_ok(), "{:?}: {emitted:?}", cavity.step);
            worst_sh = worst_sh.max(max_sh);
            eprintln!(
                "step {:?}: clamped {} of {}, ratio {:.5}, omega dt3 {:.4}, drift {:.2e}, error staircase {:+.5} conformal {:+.5}, max sh {:.3} max mass {:.3}, emit {}",
                cavity.step,
                budget.clamped_faces,
                budget.cut_faces,
                budget.ratio,
                clock.omega_dt,
                run.energy_drift,
                staircase,
                conformal,
                max_sh,
                max_mass,
                emitted.err().unwrap_or_else(|| "ok".into())
            );
        }
        // The widening was needed: at least one direction exceeds the old cap of 2.
        assert!(worst_sh > 2. && worst_sh <= NATIVE_MAX_SH_SCALE, "{worst_sh}");
    }

    #[test]
    fn clamp_above_five_percent_is_refused_and_the_clamp_lowers_the_bound() {
        let (xs, ys) = axes();
        let mesh = mesh_with(false);
        let weak = CopperMode::Conformal { s: OVER_BUDGET_SCALE };
        for (cavity, _) in &GENERIC {
            let layer = cavity.layer();
            let cut = survey(&layer, &xs, &ys, OVER_BUDGET_SCALE, mesh_bare(&mesh, 1)).unwrap();
            assert!(cut.refused_edges.is_empty() && cut.refused_faces.is_empty());
            assert!(cut.budget.ratio > MAX_CLAMP_AREA_RATIO && !cut.admitted(), "{}", cut.budget.ratio);
            let error = plan(&layer, &xs, &ys, weak, mesh_bare(&mesh, 1)).unwrap_err();
            assert!(error.contains("above the 5 % budget (Owner Decision 112)"), "{error}");
            let mut refused = mesh.clone();
            assert!(lower_onto(&layer, &mut refused, 1, MM, weak).is_err());
            assert_eq!(bits(&refused.sh), bits(&mesh.sh));
            assert_eq!(bits(&refused.mass), bits(&mesh.mass));
            assert_eq!(refused.pec, mesh.pec);
        }
        // Lower the admitted (3, 1) survey clamped and unclamped to show the
        // clamp is what holds the certified bound.
        let layer = GENERIC[0].0.layer();
        let cut = survey(&layer, &xs, &ys, CLAMP_SCALE, mesh_bare(&mesh, 1)).unwrap();
        assert_eq!((cut.budget.clamped_faces, cut.budget.cut_faces), (12, 36));
        assert!((cut.budget.ratio - 0.0177).abs() < 1e-4, "{}", cut.budget.ratio);
        assert!(cut.admitted());
        let empty = PlaneUpdate {
            mode: CopperMode::conformal(),
            xs,
            ys,
            pec_edges: BTreeSet::new(),
            mass_scales: BTreeMap::new(),
            sh_scales: BTreeMap::new(),
            survey: None,
        };
        let mut clamped = empty.clone();
        lower_survey(&mut clamped, cut.clone());
        let mut raw = clamped.clone();
        for (face, clamp) in &cut.partial_faces {
            if raw.sh_scales.contains_key(face) {
                raw.sh_scales.insert(*face, 1. / clamp.f_a.sqrt());
            }
        }
        assert_ne!(raw.sh_scales, clamped.sh_scales);
        let (mut c, mut u) = (mesh.clone(), mesh);
        clamped.apply(&mut c, 1, MM).unwrap();
        raw.apply(&mut u, 1, MM).unwrap();
        let (c, u) = (certify(&c, CLAMP_SCALE).unwrap(), certify(&u, CLAMP_SCALE).unwrap());
        eprintln!("(3, 1): clamped omega dt3 {:.4}, unclamped {:.4}", c.omega_dt, u.omega_dt);
        assert!(u.omega_upper > c.omega_upper, "{u:?} vs {c:?}");
        assert!(c.admitted);
    }
}
