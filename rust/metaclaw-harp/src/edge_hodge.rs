//! Thin-conductor edge correction (singular Hodge factors) and its certified curl bound, ported from the Python solver.
//!
//! Reference owner: `python/metaclaw_solvers/harp/edge_singular_hodge.py`
//! (`singular_hodge_v1`). Near the knife edge of a zero-thickness PEC sheet
//! the transverse fields follow the static `sqrt(w)` singularity,
//! `w = n + i t` (`n` in-plane normal away from the metal, `t` sheet normal).
//! For each transverse footprint the local Hodge factor
//! `gamma = (dual flux of E) / (standard Hodge estimate)` is evaluated in
//! closed form from `phi = Re sqrt(w)` and `psi = Im sqrt(w)`. Electric edges
//! get `mass * gamma`, magnetic faces `sh * sqrt(gamma)`: positive diagonal
//! scalings, so symmetry, reciprocity and losslessness are preserved and
//! leapfrog stability is checked explicitly with a certified bound.
//!
//! Every floating-point operation is evaluated in the same order as the NumPy
//! owner, including NumPy's FreeBSD-derived complex square root and the
//! `nextafter(+inf)` rounding of the curl-norm certificate, so results are
//! bitwise identical on the same C runtime `hypot`. Structural parity only:
//! this is not convergence or scientific validation of the edge model.
//!
//! Not ported: `omega_method='eigsh'` (the historical, uncertified ARPACK
//! comparison estimate) and the CUDA kernel (`curl_bound.cu`). The CPU bound
//! here performs the identical rounded arithmetic the CUDA twin documents.
use crate::{
    Layout,
    physical::{EPS0, PhysicalMesh},
};
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// Method identifier of the retained Python owner.
pub const METHOD: &str = "singular_hodge_v1";
/// Leapfrog needs `omega_max * dt < 2`; the declared CPML margin is retained.
pub const STABILITY_LIMIT: f64 = 1.9;
/// Default planar-dielectric admission tolerance of `correction`/`apply`.
pub const PLANAR_TOLERANCE: f64 = 1e-12;

/// NumPy `npy_csqrt` overflow threshold, `0x1.a827999fcef32p+1022`.
const CSQRT_THRESHOLD: f64 = f64::from_bits(0x7fda_8279_99fc_ef32);

/// Admission failures, with the Python owner's `ValueError` messages.
#[derive(Clone, Debug, PartialEq)]
pub enum EdgeHodgeError {
    /// `radius_m` is not a positive finite length.
    InvalidRadius,
    /// `dt` is not finite and positive.
    InvalidTimestep,
    /// A metric (`ie`, `sh` or `widths`) is not finite positive binary64.
    InvalidMetric(&'static str),
    /// The certificate overflowed.
    NonfiniteBound,
    /// The corrected certified `omega_max * dt` is not below [`STABILITY_LIMIT`].
    Unstable { product: f64 },
    /// Array lengths disagree with the layout or axes.
    Shape(&'static str),
    /// An excluded electric index lies outside the electric state.
    InvalidIndex(usize),
}

impl core::fmt::Display for EdgeHodgeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidRadius => f.write_str("radius_m must be a positive finite length"),
            Self::InvalidTimestep => {
                f.write_str("thin_conductor_edges: dt must be finite and positive")
            }
            Self::InvalidMetric(name) => write!(
                f,
                "thin_conductor_edges: {name} requires finite positive float64 metrics"
            ),
            Self::NonfiniteBound => f.write_str("thin_conductor_edges: nonfinite curl norm bound"),
            Self::Unstable { product } => write!(
                f,
                "thin_conductor_edges: corrected omega_max*dt = {product:.4} >= {STABILITY_LIMIT}; reduce dt_scale"
            ),
            Self::Shape(what) => write!(f, "thin_conductor_edges: inconsistent {what}"),
            Self::InvalidIndex(index) => {
                write!(
                    f,
                    "thin_conductor_edges: excluded electric index {index} out of range"
                )
            }
        }
    }
}

impl std::error::Error for EdgeHodgeError {}

pub type Result<T> = core::result::Result<T, EdgeHodgeError>;

/// NumPy's complex square root (`npy_csqrt`, FreeBSD algorithm 312) on `a + ib`.
fn csqrt(a: f64, b: f64) -> (f64, f64) {
    if a == 0. && b == 0. {
        return (0., b);
    }
    if b.is_infinite() {
        return (f64::INFINITY, b);
    }
    // The owner's `b - b` is 0 for finite b and NaN for NaN b (inf b returned above).
    let b_minus_b = if b.is_nan() { f64::NAN } else { 0. };
    if a.is_nan() {
        return (a, f64::NAN);
    }
    if a.is_infinite() {
        return if a.is_sign_negative() {
            (b_minus_b.abs(), a.copysign(b))
        } else {
            (a, b_minus_b.copysign(b))
        };
    }
    // Unreachable for physical coordinates; sqrt(z) = 2 sqrt(z / 4).
    let scale = a.abs() >= CSQRT_THRESHOLD || b.abs() >= CSQRT_THRESHOLD;
    let (a, b) = if scale { (a * 0.25, b * 0.25) } else { (a, b) };
    let (re, im) = if a >= 0. {
        let t = ((a + a.hypot(b)) * 0.5).sqrt();
        (t, b / (2. * t))
    } else {
        let t = ((-a + a.hypot(b)) * 0.5).sqrt();
        (b.abs() / (2. * t), t.copysign(b))
    };
    if scale { (re * 2., im * 2.) } else { (re, im) }
}

/// `phi = Re sqrt(w)`, `psi = Im sqrt(w)` on the principal branch; the cut
/// (`n < 0`, `t = 0`) is the sheet. As NumPy's `n + 1j*t`, a zero `t` of
/// either sign becomes `+0`.
pub fn potentials(n: f64, t: f64) -> (f64, f64) {
    csqrt(n, t + 0.)
}

/// Footprint of an n-directed primal segment `[n_a, n_b]` at `t0` with dual extent `[t_lo, t_hi]`.
pub fn normal_factor(n_a: f64, n_b: f64, t0: f64, t_lo: f64, t_hi: f64) -> f64 {
    let (phi_b, _) = potentials(n_b, t0);
    let (phi_a, _) = potentials(n_a, t0);
    let n_m = (n_a + n_b) / 2.;
    let (_, psi_hi) = potentials(n_m, t_hi);
    let (_, psi_lo) = potentials(n_m, t_lo);
    let voltage = -(phi_b - phi_a);
    let flux = -(psi_hi - psi_lo);
    flux * (n_b - n_a) / ((t_hi - t_lo) * voltage)
}

/// Footprint of a t-directed primal segment `[t_a, t_b]` at `n0` with dual extent `[n_lo, n_hi]`.
pub fn tangent_factor(t_a: f64, t_b: f64, n0: f64, n_lo: f64, n_hi: f64) -> f64 {
    let (phi_b, _) = potentials(n0, t_b);
    let (phi_a, _) = potentials(n0, t_a);
    let t_m = (t_a + t_b) / 2.;
    let (_, psi_hi) = potentials(n_hi, t_m);
    let (_, psi_lo) = potentials(n_lo, t_m);
    let voltage = -(phi_b - phi_a);
    let flux = psi_hi - psi_lo;
    flux * (t_b - t_a) / ((n_hi - n_lo) * voltage)
}

/// NumPy `minimum`/`maximum` on scalars (NaN propagating).
fn minimum(a: f64, b: f64) -> f64 {
    if a <= b || a.is_nan() { a } else { b }
}
fn maximum(a: f64, b: f64) -> f64 {
    if a >= b || a.is_nan() { a } else { b }
}

fn others(s: usize) -> (usize, usize) {
    match s {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

/// Index arithmetic for HARP's native 31-integer layout (`_Grid`).
pub struct EdgeGrid<'a> {
    pub axes: [&'a [f64]; 3],
    pub n: [usize; 3],
    pub layout: Layout,
    pub dual_lo: [Vec<f64>; 3],
    pub dual_hi: [Vec<f64>; 3],
    pub mid: [Vec<f64>; 3],
}

impl<'a> EdgeGrid<'a> {
    pub fn new(axes: [&'a [f64]; 3], layout: Layout) -> Result<Self> {
        layout
            .validate()
            .map_err(|_| EdgeHodgeError::Shape("layout"))?;
        let n: [usize; 3] = core::array::from_fn(|a| layout.v[a] as usize);
        if (0..3).any(|a| axes[a].len() != n[a] + 1) {
            return Err(EdgeHodgeError::Shape("axes"));
        }
        let half = |a: &[f64]| a.windows(2).map(|w| (w[0] + w[1]) / 2.).collect::<Vec<_>>();
        let mid: [Vec<f64>; 3] = core::array::from_fn(|a| half(axes[a]));
        let dual_lo = core::array::from_fn(|a| {
            core::iter::once(axes[a][0])
                .chain(mid[a].iter().copied())
                .collect()
        });
        let dual_hi = core::array::from_fn(|a| {
            mid[a]
                .iter()
                .copied()
                .chain(core::iter::once(axes[a][n[a]]))
                .collect()
        });
        Ok(Self {
            axes,
            n,
            layout,
            dual_lo,
            dual_hi,
            mid,
        })
    }

    /// E_c edge at cell `g[c]` along c and full node `g[a]` elsewhere; None on boundary nodes.
    pub fn e_index(&self, c: usize, g: [i64; 3]) -> Option<usize> {
        let d = self.layout.dims(true, c);
        let mut v = [0usize; 3];
        for a in 0..3 {
            let x = g[a] - i64::from(a != c);
            if x < 0 || x >= d[a] as i64 {
                return None;
            }
            v[a] = x as usize;
        }
        Some(self.layout.offset(true, c) + (v[0] * d[1] + v[1]) * d[2] + v[2])
    }

    /// H_c face at node `g[c]` along c and cell `g[a]` elsewhere.
    pub fn h_index(&self, c: usize, g: [i64; 3]) -> Option<usize> {
        let d = self.layout.dims(false, c);
        let mut v = [0usize; 3];
        for a in 0..3 {
            if g[a] < 0 || g[a] >= d[a] as i64 {
                return None;
            }
            v[a] = g[a] as usize;
        }
        Some(self.layout.offset(false, c) + (v[0] * d[1] + v[1]) * d[2] + v[2])
    }

    /// PEC flag of E_c on full node coordinates; the outer boundary counts as metal.
    fn pec_full(&self, pec: &[u8], c: usize, g: [i64; 3]) -> bool {
        if (0..3).any(|a| a != c && (g[a] == 0 || g[a] == self.n[a] as i64)) {
            return true;
        }
        self.e_index(c, g).is_some_and(|e| pec[e] != 0)
    }

    /// Cell in the plane normal to `p` at p-node `g[p]` (cells `g[a]`, `g[b]`) bounded by four PEC edges.
    fn metal(&self, pec: &[u8], p: usize, g: [i64; 3]) -> bool {
        let (a, b) = others(p);
        let shifted = |axis: usize| {
            let mut q = g;
            q[axis] += 1;
            q
        };
        self.pec_full(pec, a, g)
            && self.pec_full(pec, a, shifted(b))
            && self.pec_full(pec, b, g)
            && self.pec_full(pec, b, shifted(a))
    }

    fn axis_width(&self, a: usize, i: usize) -> f64 {
        self.axes[a][i + 1] - self.axes[a][i]
    }

    fn axis_dual(&self, a: usize, j: usize) -> f64 {
        self.dual_hi[a][j] - self.dual_lo[a][j]
    }

    /// Relative permittivity of the E_c edge at raw `eps_relative[c]` indices,
    /// with NumPy indexing semantics (one negative wrap). None when out of range.
    pub fn eps_relative(&self, mass: &[f64], c: usize, g: [i64; 3]) -> Option<f64> {
        let d = self.layout.dims(true, c);
        let mut v = [0usize; 3];
        for a in 0..3 {
            let x = if g[a] < 0 { g[a] + d[a] as i64 } else { g[a] };
            if x < 0 || x >= d[a] as i64 {
                return None;
            }
            v[a] = x as usize;
        }
        let f: [f64; 3] = core::array::from_fn(|a| {
            if a == c {
                self.axis_width(a, v[a])
            } else {
                self.axis_dual(a, v[a] + 1)
            }
        });
        let volume = f[0] * f[1] * f[2];
        let index = self.layout.offset(true, c) + (v[0] * d[1] + v[1]) * d[2] + v[2];
        Some(mass[index] / (EPS0 * volume))
    }
}

/// A free knife-edge segment: PEC edge along `s` with exactly one adjacent metal cell.
/// `t` is the sheet normal, `n` the in-plane axis and `sigma = +1` when the
/// metal lies on the negative `n` side (`(s, cell_s, node_u, node_v, T, N, sigma)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeSegment {
    pub s: usize,
    pub cell_s: usize,
    pub node_u: usize,
    pub node_v: usize,
    pub t: usize,
    pub n: usize,
    pub sigma: i32,
}

impl FreeSegment {
    fn node(&self, axis: usize) -> usize {
        let (u, v) = others(self.s);
        if axis == self.s {
            self.cell_s
        } else if axis == u {
            self.node_u
        } else {
            debug_assert_eq!(axis, v);
            self.node_v
        }
    }
}

/// Free segments in the owner's order: edge axis `s`, then the four
/// (T, N, side) categories, then edges in C order.
pub fn free_edges(grid: &EdgeGrid<'_>, pec: &[u8]) -> Vec<FreeSegment> {
    let mut rows = Vec::new();
    for s in 0..3 {
        let (u, v) = others(s);
        let d = grid.layout.dims(true, s);
        let offset = grid.layout.offset(true, s);
        // (T, N, side, sigma) in the owner's `found` order.
        let categories = [
            (u, v, -1i64, 1i32),
            (u, v, 0, -1),
            (v, u, -1, 1),
            (v, u, 0, -1),
        ];
        let mut found: [Vec<FreeSegment>; 4] = Default::default();
        for local in 0..d[0] * d[1] * d[2] {
            if pec[offset + local] == 0 {
                continue;
            }
            let q = [local / (d[1] * d[2]), (local / d[2]) % d[1], local % d[2]];
            let mut node = [0i64; 3];
            for a in 0..3 {
                node[a] = q[a] as i64 + i64::from(a != s);
            }
            let mut flags = [false; 4];
            for (k, &(t, n, side, _)) in categories.iter().enumerate() {
                let (n_t, n_n) = (node[t], node[n]);
                let cell_n = n_n + side;
                let (count_n, count_t) = (grid.n[n] as i64, grid.n[t] as i64);
                let valid = cell_n >= 0
                    && cell_n < count_n
                    && n_n > 0
                    && n_n < count_n
                    && n_t > 0
                    && n_t < count_t;
                if valid {
                    let mut g = [0i64; 3];
                    g[s] = node[s];
                    g[t] = n_t;
                    g[n] = cell_n;
                    flags[k] = grid.metal(pec, t, g);
                }
            }
            if flags.iter().filter(|&&f| f).count() != 1 {
                continue;
            }
            let k = flags.iter().position(|&f| f).expect("one flag");
            let (t, n, _, sigma) = categories[k];
            found[k].push(FreeSegment {
                s,
                cell_s: node[s] as usize,
                node_u: node[u] as usize,
                node_v: node[v] as usize,
                t,
                n,
                sigma,
            });
        }
        for list in found {
            rows.extend(list);
        }
    }
    rows
}

fn free_edges_selected(grid: &EdgeGrid<'_>, selected: &BTreeSet<usize>) -> Vec<FreeSegment> {
    let pec_full = |c: usize, g: [i64; 3]| {
        (0..3).any(|a| a != c && (g[a] == 0 || g[a] == grid.n[a] as i64))
            || grid.e_index(c, g).is_some_and(|e| selected.contains(&e))
    };
    let metal = |p: usize, g: [i64; 3]| {
        let (a, b) = others(p);
        let mut gb = g;
        gb[b] += 1;
        let mut ga = g;
        ga[a] += 1;
        pec_full(a, g) && pec_full(a, gb) && pec_full(b, g) && pec_full(b, ga)
    };
    let mut rows = Vec::new();
    for s in 0..3 {
        let (u, v) = others(s);
        let d = grid.layout.dims(true, s);
        let offset = grid.layout.offset(true, s);
        let categories = [
            (u, v, -1i64, 1i32),
            (u, v, 0, -1),
            (v, u, -1, 1),
            (v, u, 0, -1),
        ];
        let mut found: [Vec<FreeSegment>; 4] = Default::default();
        for &state in selected.range(offset..offset + d[0] * d[1] * d[2]) {
            let local = state - offset;
            let q = [local / (d[1] * d[2]), (local / d[2]) % d[1], local % d[2]];
            let node: [i64; 3] = core::array::from_fn(|a| q[a] as i64 + i64::from(a != s));
            let mut flags = [false; 4];
            for (k, &(t, n, side, _)) in categories.iter().enumerate() {
                let (n_t, n_n) = (node[t], node[n]);
                let cell_n = n_n + side;
                let (count_n, count_t) = (grid.n[n] as i64, grid.n[t] as i64);
                if cell_n >= 0
                    && cell_n < count_n
                    && n_n > 0
                    && n_n < count_n
                    && n_t > 0
                    && n_t < count_t
                {
                    let mut g = [0; 3];
                    g[s] = node[s];
                    g[t] = n_t;
                    g[n] = cell_n;
                    flags[k] = metal(t, g);
                }
            }
            if flags.iter().filter(|&&f| f).count() == 1 {
                let k = flags.iter().position(|&f| f).expect("one flag");
                let (t, n, _, sigma) = categories[k];
                found[k].push(FreeSegment {
                    s,
                    cell_s: node[s] as usize,
                    node_u: node[u] as usize,
                    node_v: node[v] as usize,
                    t,
                    n,
                    sigma,
                });
            }
        }
        for list in found {
            rows.extend(list);
        }
    }
    rows
}

/// Free-segment discovery from sparse PEC supports, in exactly the same
/// axis/category/state order as [`free_edges`], without a full-grid mask.
pub fn free_edges_sparse(grid: &EdgeGrid<'_>, pec_indices: &[usize]) -> Result<Vec<FreeSegment>> {
    if let Some(&index) = pec_indices.iter().find(|&&e| e >= grid.layout.count(true)) {
        return Err(EdgeHodgeError::InvalidIndex(index));
    }
    Ok(free_edges_selected(
        grid,
        &pec_indices.iter().copied().collect(),
    ))
}

/// Shared singular-Hodge segment factors on a compact assembly plan. Only
/// authored PEC supports, local factor candidates and pointwise permittivity
/// samples are allocated; the GPU applies the returned sparse metric changes
/// and computes the full certified curl bound on resident arrays.
pub fn correction_from_plan(
    plan: &crate::physical::PhysicalAssemblyPlan,
    pec_indices: &[usize],
    radius_m: f64,
    exclude_e: &[usize],
) -> Result<EdgeCorrection> {
    let mut profile = crate::scene::SetupProfile::new("sparse_edge_correction");
    if !(radius_m.is_finite() && radius_m > 0.) {
        return Err(EdgeHodgeError::InvalidRadius);
    }
    plan.validate()
        .map_err(|_| EdgeHodgeError::Shape("assembly plan"))?;
    let ne = plan.layout.count(true);
    if let Some(&index) = pec_indices.iter().chain(exclude_e).find(|&&e| e >= ne) {
        return Err(EdgeHodgeError::InvalidIndex(index));
    }
    let selected: BTreeSet<_> = pec_indices.iter().copied().collect();
    let excluded: BTreeSet<_> = exclude_e.iter().copied().collect();
    let grid = EdgeGrid::new(plan.axes.each_ref().map(Vec::as_slice), plan.layout)?;
    let segments = free_edges_selected(&grid, &selected);
    profile.stage("free_segments");
    let factors = segment_factors(
        &grid,
        &segments,
        |t, g| {
            plan.eps_relative(t, g)
                .ok_or(EdgeHodgeError::Shape("eps_relative index"))
        },
        radius_m,
        PLANAR_TOLERANCE,
    )?;
    profile.stage("segment_factors");
    let correction = correction_result(
        &factors,
        |e| !selected.contains(&e) && !excluded.contains(&e),
        radius_m,
        segments.len(),
    );
    profile.stage("nearest_factors");
    Ok(correction)
}

/// The four T-edge samples of a segment's planar-dielectric admission, as raw
/// (unwrapped) `eps_relative[T]` indices paired (below, above) at T-cell
/// `k0 - 1`, then at `k0`; None when the segment is not interior.
pub fn planarity_points(grid: &EdgeGrid<'_>, segment: &FreeSegment) -> Option<[[i64; 3]; 4]> {
    let (t, n, s) = (segment.t, segment.n, segment.s);
    let k0 = segment.node(t) as i64;
    let e0 = segment.node(n) as i64;
    let (count_n, count_t) = (grid.n[n] as i64, grid.n[t] as i64);
    // Owner: 1 <= e0 - 1 and e0 + 1 <= n[N] - 1 and 1 <= k0 <= n[T] - 1 (integers).
    if !(1 < e0 && e0 < count_n - 1 && 0 < k0 && k0 < count_t) {
        return None;
    }
    let mut points = [[0i64; 3]; 4];
    let mut k = 0;
    for cell_t in [k0 - 1, k0] {
        for nn in [e0 - 1, e0 + 1] {
            let mut c = [0i64; 3];
            c[t] = cell_t;
            c[n] = nn;
            c[s] = segment.cell_s as i64;
            points[k] = core::array::from_fn(|a| c[a] - i64::from(a != t));
            k += 1;
        }
    }
    Some(points)
}

/// One candidate factor for an entity, with the distance used to pick the nearest segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub index: usize,
    pub distance: f64,
    pub gamma: f64,
}

/// Candidate rows of every admitted free segment and the skipped (nonplanar) count.
pub struct SegmentFactors {
    pub electric: Vec<Candidate>,
    pub magnetic: Vec<Candidate>,
    pub nonplanar: usize,
}

fn window(x: &[f64], centre: f64, radius_m: f64) -> Vec<usize> {
    let reach = radius_m + 1e-15;
    x.iter()
        .enumerate()
        .filter(|(_, v)| (**v - centre).abs() <= reach)
        .map(|(i, _)| i)
        .collect()
}

struct Footprint {
    i: usize,
    k: usize,
    distance: f64,
    gamma: f64,
    keep: bool,
}

/// Candidate `(entity, distance, gamma)` rows in the owner's row order.
/// `eps_at(T, g)` returns `eps_relative[T][g]` with NumPy indexing semantics;
/// an error propagates (the owner raises IndexError).
pub fn segment_factors<F>(
    grid: &EdgeGrid<'_>,
    segments: &[FreeSegment],
    mut eps_at: F,
    radius_m: f64,
    planar_tolerance: f64,
) -> Result<SegmentFactors>
where
    F: FnMut(usize, [i64; 3]) -> Result<f64>,
{
    let mut electric = Vec::new();
    let mut magnetic = Vec::new();
    let mut nonplanar = 0;
    for segment in segments {
        let (s, t, n) = (segment.s, segment.t, segment.n);
        let sigma = f64::from(segment.sigma);
        let cs = segment.cell_s as i64;
        // Planar-dielectric admission: T-directed edges one node to each side match above and below.
        let Some(points) = planarity_points(grid, segment) else {
            nonplanar += 1;
            continue;
        };
        let mut ok = true;
        for pair in [&points[..2], &points[2..]] {
            let v0 = eps_at(t, pair[0])?;
            let v1 = eps_at(t, pair[1])?;
            let scale = if 1. > v0.abs() { 1. } else { v0.abs() };
            ok &= (v0 - v1).abs() <= planar_tolerance * scale;
        }
        if !ok {
            nonplanar += 1;
            continue;
        }
        let k0 = segment.node(t);
        let e0 = segment.node(n);
        let (x_t, x_n) = (grid.axes[t], grid.axes[n]);
        let (t_edge, n_edge) = (x_t[k0], x_n[e0]);
        let nodes_t = window(x_t, t_edge, radius_m);
        let nodes_n = window(x_n, n_edge, radius_m);
        let cells_t = window(&grid.mid[t], t_edge, radius_m);
        let cells_n = window(&grid.mid[n], n_edge, radius_m);

        // Footprint A: N-cell i at T-node k -> E_N edges (S-nodes cs, cs+1) and H_T faces (S-cell cs).
        let mut rows = Vec::with_capacity(cells_n.len() * nodes_t.len());
        for &i in &cells_n {
            for &k in &nodes_t {
                let n_a0 = sigma * (x_n[i] - n_edge);
                let n_b0 = sigma * (x_n[i + 1] - n_edge);
                let (n_a, n_b) = (minimum(n_a0, n_b0), maximum(n_a0, n_b0));
                let t0 = x_t[k] - t_edge;
                let t_lo = grid.dual_lo[t][k] - t_edge;
                let t_hi = grid.dual_hi[t][k] - t_edge;
                let distance = ((n_a + n_b) / 2.).hypot(t0);
                let inside_sheet = t0 == 0. && (n_a + n_b) / 2. < 0.;
                let gamma = normal_factor(n_a, n_b, t0, t_lo, t_hi);
                let keep = distance <= radius_m && !inside_sheet && gamma.is_finite() && gamma > 0.;
                rows.push(Footprint {
                    i,
                    k,
                    distance,
                    gamma,
                    keep,
                });
            }
        }
        for snode in [cs, cs + 1] {
            for r in &rows {
                let mut c = [0i64; 3];
                c[n] = r.i as i64;
                c[t] = r.k as i64;
                c[s] = snode;
                if let (true, Some(e)) = (r.keep, grid.e_index(n, c)) {
                    electric.push(Candidate {
                        index: e,
                        distance: r.distance,
                        gamma: r.gamma,
                    });
                }
            }
        }
        for r in &rows {
            let mut c = [0i64; 3];
            c[t] = r.k as i64;
            c[n] = r.i as i64;
            c[s] = cs;
            if let (true, Some(h)) = (r.keep, grid.h_index(t, c)) {
                magnetic.push(Candidate {
                    index: h,
                    distance: r.distance,
                    gamma: r.gamma,
                });
            }
        }

        // Footprint B: N-node i at T-cell k -> E_T edges (S-nodes cs, cs+1) and H_N faces (S-cell cs).
        rows.clear();
        for &i in &nodes_n {
            for &k in &cells_t {
                let n0 = sigma * (x_n[i] - n_edge);
                let n_lo0 = sigma * (grid.dual_lo[n][i] - n_edge);
                let n_hi0 = sigma * (grid.dual_hi[n][i] - n_edge);
                let (n_lo, n_hi) = (minimum(n_lo0, n_hi0), maximum(n_lo0, n_hi0));
                let t_a = x_t[k] - t_edge;
                let t_b = x_t[k + 1] - t_edge;
                let distance = n0.hypot((t_a + t_b) / 2.);
                let gamma = tangent_factor(t_a, t_b, n0, n_lo, n_hi);
                let keep = distance <= radius_m && gamma.is_finite() && gamma > 0.;
                rows.push(Footprint {
                    i,
                    k,
                    distance,
                    gamma,
                    keep,
                });
            }
        }
        for snode in [cs, cs + 1] {
            for r in &rows {
                let mut c = [0i64; 3];
                c[n] = r.i as i64;
                c[t] = r.k as i64;
                c[s] = snode;
                if let (true, Some(e)) = (r.keep, grid.e_index(t, c)) {
                    electric.push(Candidate {
                        index: e,
                        distance: r.distance,
                        gamma: r.gamma,
                    });
                }
            }
        }
        for r in &rows {
            let mut c = [0i64; 3];
            c[n] = r.i as i64;
            c[t] = r.k as i64;
            c[s] = cs;
            if let (true, Some(h)) = (r.keep, grid.h_index(n, c)) {
                magnetic.push(Candidate {
                    index: h,
                    distance: r.distance,
                    gamma: r.gamma,
                });
            }
        }
    }
    Ok(SegmentFactors {
        electric,
        magnetic,
        nonplanar,
    })
}

/// Per entity (ascending), the gamma of its nearest candidate; ties keep the first in row order.
pub fn nearest(rows: &[Candidate]) -> (Vec<usize>, Vec<f64>) {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    // Stable, as np.lexsort: by entity, then distance.
    order.sort_by(|&x, &y| {
        rows[x]
            .index
            .cmp(&rows[y].index)
            .then(rows[x].distance.total_cmp(&rows[y].distance))
    });
    let mut index = Vec::new();
    let mut gamma = Vec::new();
    for (k, &r) in order.iter().enumerate() {
        if k == 0 || rows[r].index != rows[order[k - 1]].index {
            index.push(rows[r].index);
            gamma.push(rows[r].gamma);
        }
    }
    (index, gamma)
}

/// The owner's `thin_conductor_edges` audit record.
#[derive(Clone, Debug, PartialEq)]
pub struct CorrectionAudit {
    pub method: &'static str,
    pub radius_m: f64,
    pub free_segments: usize,
    pub nonplanar_segments_skipped: usize,
    pub corrected_electric: usize,
    pub corrected_magnetic: usize,
    pub excluded_segments: usize,
    pub excluded_entities: usize,
    pub gamma_range: [f64; 2],
    /// Always `"uncorrected"`: corner singularities are left alone.
    pub corners: &'static str,
    /// Always `"excluded"`: port source edges are never modified.
    pub port_edges: &'static str,
    /// Present only when `apply` received a `dt`.
    pub omega_max_dt: Option<f64>,
    pub omega_max_method: Option<&'static str>,
    pub omega_max_certified: Option<bool>,
}

impl CorrectionAudit {
    /// JSON object with the owner's key names; omega keys only when evaluated.
    pub fn to_json(&self) -> Value {
        let mut value = json!({
            "method": self.method,
            "radius_m": self.radius_m,
            "free_segments": self.free_segments,
            "nonplanar_segments_skipped": self.nonplanar_segments_skipped,
            "corrected_electric": self.corrected_electric,
            "corrected_magnetic": self.corrected_magnetic,
            "gamma_range": self.gamma_range,
            "corners": self.corners,
            "port_edges": self.port_edges,
        });
        if let Some(product) = self.omega_max_dt {
            value["omega_max_dt"] = json!(product);
        }
        if let Some(method) = self.omega_max_method {
            value["omega_max_method"] = json!(method);
        }
        if let Some(certified) = self.omega_max_certified {
            value["omega_max_certified"] = json!(certified);
        }
        value
    }
}

/// Per-entity electric `gamma` and magnetic `gamma` (applied as `sqrt(gamma)` to `sh`).
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeCorrection {
    pub electric_index: Vec<usize>,
    pub electric_gamma: Vec<f64>,
    pub magnetic_index: Vec<usize>,
    pub magnetic_gamma: Vec<f64>,
    pub audit: CorrectionAudit,
}

/// Nearest factors, electric entities restricted by `free_electric(index)`, and the audit.
pub fn correction_result(
    factors: &SegmentFactors,
    mut free_electric: impl FnMut(usize) -> bool,
    radius_m: f64,
    free_segments: usize,
) -> EdgeCorrection {
    let (e_all, g_all) = nearest(&factors.electric);
    let (mut electric_index, mut electric_gamma) = (Vec::new(), Vec::new());
    for (e, g) in e_all.into_iter().zip(g_all) {
        if free_electric(e) {
            electric_index.push(e);
            electric_gamma.push(g);
        }
    }
    let (magnetic_index, magnetic_gamma) = nearest(&factors.magnetic);
    let audit = CorrectionAudit {
        method: METHOD,
        radius_m,
        free_segments,
        nonplanar_segments_skipped: factors.nonplanar,
        corrected_electric: electric_index.len(),
        corrected_magnetic: magnetic_index.len(),
        excluded_segments: 0,
        excluded_entities: 0,
        gamma_range: gamma_range(&electric_gamma, &magnetic_gamma),
        corners: "uncorrected",
        port_edges: "excluded",
        omega_max_dt: None,
        omega_max_method: None,
        omega_max_certified: None,
    };
    EdgeCorrection {
        electric_index,
        electric_gamma,
        magnetic_index,
        magnetic_gamma,
        audit,
    }
}

fn gamma_range(electric_gamma: &[f64], magnetic_gamma: &[f64]) -> [f64; 2] {
    // np.min/np.max with initial=1 (NaN propagating), then Python's builtin min/max.
    let reduce = |values: &[f64], pick: fn(f64, f64) -> f64| {
        values.iter().fold(1., |acc: f64, &v| {
            if acc.is_nan() || v.is_nan() {
                f64::NAN
            } else {
                pick(acc, v)
            }
        })
    };
    let lower = |x: f64, y: f64| if y < x { y } else { x };
    let upper = |x: f64, y: f64| if y > x { y } else { x };
    let (e_min, h_min) = (
        reduce(electric_gamma, lower),
        reduce(magnetic_gamma, lower),
    );
    let (e_max, h_max) = (
        reduce(electric_gamma, upper),
        reduce(magnetic_gamma, upper),
    );
    [lower(e_min, h_min), upper(e_max, h_max)]
}

fn check_mesh(mesh: &PhysicalMesh) -> Result<()> {
    let ne = mesh.layout.count(true);
    let nh = mesh.layout.count(false);
    let nw: usize = (0..3).map(|a| mesh.layout.v[a] as usize).sum();
    if mesh.mass.len() != ne || mesh.ie.len() != ne || mesh.pec.len() != ne {
        return Err(EdgeHodgeError::Shape("electric arrays"));
    }
    if mesh.sh.len() != nh {
        return Err(EdgeHodgeError::Shape("magnetic arrays"));
    }
    if mesh.widths.len() != nw {
        return Err(EdgeHodgeError::Shape("widths"));
    }
    Ok(())
}

/// Electric/magnetic factors and audit. Factors for an entity come from its
/// nearest admitted free segment within `radius_m`. `exclude_e` (the port
/// source edges in the owner's `apply` default) and PEC edges are never corrected.
pub fn correction(
    mesh: &PhysicalMesh,
    radius_m: f64,
    exclude_e: &[usize],
    planar_tolerance: f64,
) -> Result<EdgeCorrection> {
    correction_with_exclusions(
        mesh, radius_m, exclude_e, planar_tolerance, None, &BTreeSet::new(), &BTreeSet::new(),
    )
}

pub fn correction_excluding(
    mesh: &PhysicalMesh,
    radius_m: f64,
    exclude_e: &[usize],
    boxes: &[[f64; 6]],
    protected_e: &BTreeSet<usize>,
    protected_h: &BTreeSet<usize>,
) -> Result<EdgeCorrection> {
    let excluded = |point| inside_exclusion(point, boxes);
    correction_with_exclusions(
        mesh, radius_m, exclude_e, PLANAR_TOLERANCE,
        (!boxes.is_empty()).then_some(&excluded as &dyn Fn([f64; 3]) -> bool),
        protected_e, protected_h,
    )
}

/// An exclusion over a round barrel, using the nearest copper layer's radius.
#[derive(Clone, Debug)]
pub struct Cylinder {
    pub center: [f64; 2],
    pub z: [f64; 2],
    pub layers: Vec<(f64, f64)>,
}

pub fn inside_cylinder(point: [f64; 3], cylinder: &Cylinder) -> bool {
    if point[2] < cylinder.z[0] - 1e-12 || point[2] > cylinder.z[1] + 1e-12 {
        return false;
    }
    cylinder.layers.iter().enumerate().min_by(|(i, (z1, _)), (j, (z2, _))| {
        (point[2] - z1).abs().total_cmp(&(point[2] - z2).abs()).then(i.cmp(j))
    }).is_some_and(|(_, &(_, radius))| {
        (point[0] - cylinder.center[0]).hypot(point[1] - cylinder.center[1]) <= radius + 1e-12
    })
}

pub fn correction_excluding_cylinders(
    mesh: &PhysicalMesh,
    radius_m: f64,
    exclude_e: &[usize],
    cylinders: &[Cylinder],
    protected_e: &BTreeSet<usize>,
    protected_h: &BTreeSet<usize>,
) -> Result<EdgeCorrection> {
    let excluded = |point| cylinders.iter().any(|cylinder| inside_cylinder(point, cylinder));
    correction_with_exclusions(
        mesh, radius_m, exclude_e, PLANAR_TOLERANCE,
        (!cylinders.is_empty()).then_some(&excluded as &dyn Fn([f64; 3]) -> bool),
        protected_e, protected_h,
    )
}

fn correction_with_exclusions(
    mesh: &PhysicalMesh,
    radius_m: f64,
    exclude_e: &[usize],
    planar_tolerance: f64,
    excluded_point: Option<&dyn Fn([f64; 3]) -> bool>,
    protected_e: &BTreeSet<usize>,
    protected_h: &BTreeSet<usize>,
) -> Result<EdgeCorrection> {
    let mut profile = crate::scene::SetupProfile::new("edge_correction");
    if !(radius_m.is_finite() && radius_m > 0.) {
        return Err(EdgeHodgeError::InvalidRadius);
    }
    check_mesh(mesh)?;
    let axes = [&mesh.axes[0][..], &mesh.axes[1][..], &mesh.axes[2][..]];
    let grid = EdgeGrid::new(axes, mesh.layout)?;
    let mut segments = free_edges(&grid, &mesh.pec);
    let free_segments = segments.len();
    if let Some(excluded) = excluded_point {
        segments.retain(|segment| {
            let midpoint = core::array::from_fn(|a| {
                if a == segment.s {
                    grid.mid[a][segment.cell_s]
                } else {
                    grid.axes[a][segment.node(a)]
                }
            });
            !excluded(midpoint)
        });
    }
    profile.stage("free_segments");
    let ne = mesh.mass.len();
    let mut excluded = vec![false; ne];
    for &e in exclude_e {
        *excluded.get_mut(e).ok_or(EdgeHodgeError::InvalidIndex(e))? = true;
    }
    profile.stage("exclusion");
    let factors = segment_factors(
        &grid,
        &segments,
        |t, g| {
            grid.eps_relative(&mesh.mass, t, g)
                .ok_or(EdgeHodgeError::Shape("eps_relative index"))
        },
        radius_m,
        planar_tolerance,
    )?;
    profile.stage("segment_factors");
    let mut correction = correction_result(
        &factors,
        |e| mesh.pec[e] == 0 && !excluded[e],
        radius_m,
        segments.len(),
    );
    if excluded_point.is_some() || !protected_e.is_empty() || !protected_h.is_empty() {
        let audit = &mut correction.audit;
        audit.excluded_segments = free_segments - segments.len();
        let before = audit.corrected_electric + audit.corrected_magnetic;
        retain_entities(&grid, true, &mut correction.electric_index, &mut correction.electric_gamma,
            excluded_point, protected_e);
        retain_entities(&grid, false, &mut correction.magnetic_index, &mut correction.magnetic_gamma,
            excluded_point, protected_h);
        audit.corrected_electric = correction.electric_index.len();
        audit.corrected_magnetic = correction.magnetic_index.len();
        audit.excluded_entities = before - audit.corrected_electric - audit.corrected_magnetic;
        audit.gamma_range = gamma_range(&correction.electric_gamma, &correction.magnetic_gamma);
    }
    profile.stage("nearest_factors");
    Ok(correction)
}

fn inside_exclusion(point: [f64; 3], boxes: &[[f64; 6]]) -> bool {
    boxes.iter().any(|b| {
        (0..3).all(|a| b[2 * a] - 1e-12 <= point[a] && point[a] <= b[2 * a + 1] + 1e-12)
    })
}

fn retain_entities(
    grid: &EdgeGrid<'_>,
    electric: bool,
    indices: &mut Vec<usize>,
    gamma: &mut Vec<f64>,
    excluded_point: Option<&dyn Fn([f64; 3]) -> bool>,
    protected: &BTreeSet<usize>,
) {
    let mut row = 0;
    let mut retained = 0;
    indices.retain(|&i| {
        let keep = !protected.contains(&i) && excluded_point.is_none_or(|excluded| {
            let (c, p) = grid.layout.decode(i, electric);
            let midpoint = core::array::from_fn(|a| {
                if (a == c) == electric {
                    grid.mid[a][p[a]]
                } else {
                    grid.axes[a][p[a] + usize::from(electric)]
                }
            });
            !excluded(midpoint)
        });
        if keep {
            gamma[retained] = gamma[row];
            retained += 1;
        }
        row += 1;
        keep
    });
    gamma.truncate(retained);
}

/// Corrected mesh and its correction record.
#[derive(Clone, Debug)]
pub struct Applied {
    /// `mass * gamma` on electric edges, `sh * sqrt(gamma)` on magnetic faces,
    /// `ie = 1 / sqrt(mass)` everywhere. Losses, PEC, widths and the recorded
    /// minimum epsilon/mu are unchanged, as in the owner; `cfl_limit` is
    /// therefore not a certificate for the corrected mesh.
    pub mesh: PhysicalMesh,
    pub correction: EdgeCorrection,
}

/// Owner `apply`: correct the mesh; with `dt`, compute the certified
/// corrected-operator `omega_max * dt` and refuse (fail closed) a value at or
/// above [`STABILITY_LIMIT`] instead of shortening `dt`. Pass the port source
/// edge indices as `exclude_e` (the owner's default `mesh.port_indices`).
pub fn apply(
    mesh: &PhysicalMesh,
    radius_m: f64,
    exclude_e: &[usize],
    dt: Option<f64>,
) -> Result<Applied> {
    let mut profile = crate::scene::SetupProfile::new("edge_apply");
    let correction = correction(mesh, radius_m, exclude_e, PLANAR_TOLERANCE)?;
    profile.stage("correction");
    let corrected = mesh.clone();
    profile.stage("mesh_clone");
    finish_apply(corrected, correction, dt, profile)
}

/// Consuming form of [`apply`], for a freshly prepared mesh whose full arrays
/// need no retained uncorrected copy. Arithmetic and the stability gate are
/// identical; ownership avoids copying every electric/magnetic/loss buffer.
pub fn apply_owned(
    mesh: PhysicalMesh,
    radius_m: f64,
    exclude_e: &[usize],
    dt: Option<f64>,
) -> Result<Applied> {
    let mut profile = crate::scene::SetupProfile::new("edge_apply");
    let correction = correction(&mesh, radius_m, exclude_e, PLANAR_TOLERANCE)?;
    profile.stage("correction");
    finish_apply(mesh, correction, dt, profile)
}

pub fn apply_owned_excluding(
    mesh: PhysicalMesh,
    radius_m: f64,
    exclude_e: &[usize],
    boxes: &[[f64; 6]],
    protected_e: &BTreeSet<usize>,
    protected_h: &BTreeSet<usize>,
    dt: Option<f64>,
) -> Result<Applied> {
    let mut profile = crate::scene::SetupProfile::new("edge_apply");
    let correction = correction_excluding(&mesh, radius_m, exclude_e, boxes, protected_e, protected_h)?;
    profile.stage("correction");
    finish_apply(mesh, correction, dt, profile)
}

pub fn apply_owned_excluding_cylinders(
    mesh: PhysicalMesh,
    radius_m: f64,
    exclude_e: &[usize],
    cylinders: &[Cylinder],
    protected_e: &BTreeSet<usize>,
    protected_h: &BTreeSet<usize>,
    dt: Option<f64>,
) -> Result<Applied> {
    let mut profile = crate::scene::SetupProfile::new("edge_apply");
    let correction = correction_excluding_cylinders(
        &mesh, radius_m, exclude_e, cylinders, protected_e, protected_h,
    )?;
    profile.stage("correction");
    finish_apply(mesh, correction, dt, profile)
}

fn finish_apply(
    mut corrected: PhysicalMesh,
    mut correction: EdgeCorrection,
    dt: Option<f64>,
    mut profile: crate::scene::SetupProfile,
) -> Result<Applied> {
    for (&e, &g) in correction
        .electric_index
        .iter()
        .zip(&correction.electric_gamma)
    {
        corrected.mass[e] *= g;
    }
    for (&h, &g) in correction
        .magnetic_index
        .iter()
        .zip(&correction.magnetic_gamma)
    {
        corrected.sh[h] *= g.sqrt();
    }
    for (ie, &mass) in corrected.ie.iter_mut().zip(&corrected.mass) {
        *ie = 1. / mass.sqrt();
    }
    profile.stage("metric_application");
    if let Some(dt) = dt {
        if !(dt.is_finite() && dt > 0.) {
            return Err(EdgeHodgeError::InvalidTimestep);
        }
        let product = omega_max(&corrected)? * dt;
        correction.audit.omega_max_dt = Some(product);
        correction.audit.omega_max_method = Some("bound");
        correction.audit.omega_max_certified = Some(true);
        // NaN must refuse too, as Python's `not product < limit` does.
        if product.is_nan() || product >= STABILITY_LIMIT {
            return Err(EdgeHodgeError::Unstable { product });
        }
    }
    profile.stage("certified_bound");
    Ok(Applied {
        mesh: corrected,
        correction,
    })
}

/// Certified stability bound of the mesh's lossless unstretched operator
/// (owner `omega_max(method='bound')`). Never an eigensolver estimate.
pub fn omega_max(mesh: &PhysicalMesh) -> Result<f64> {
    curl_norm_bound(&mesh.layout, &mesh.ie, &mesh.sh, &mesh.widths, &mesh.pec)
}

/// Certified bound `sqrt(max(B.T @ B @ 1))`, `B = abs(C_free)` (owner `_curl_norm_bound`).
///
/// `||C_free||_2 <= ||B||_2`, and the nonnegative symmetric `B.T @ B` has
/// spectral radius at most its largest row sum (Gershgorin). Each nonnegative
/// operation is rounded towards +infinity with `next_up`, including the final
/// square root, in the NumPy accumulation order, so the value is bitwise the
/// owner's (and the CUDA twin's) and roundoff cannot underestimate the operator
/// defined by the stored positive FP64 metrics. PEC columns are zero, but each
/// still takes its rounded accumulation steps, as in the owner.
pub fn curl_norm_bound(
    layout: &Layout,
    ie: &[f64],
    sh: &[f64],
    widths: &[f64],
    pec: &[u8],
) -> Result<f64> {
    curl_norm_bound_impl(layout, ie, sh, widths, pec, None)
}

/// [`curl_norm_bound`] that also writes every per-electric-state column sum
/// (the CUDA twin's optional diagnostic `columns`). Untouched when the bound
/// is trivially zero (no free electric state).
pub fn curl_norm_bound_with_columns(
    layout: &Layout,
    ie: &[f64],
    sh: &[f64],
    widths: &[f64],
    pec: &[u8],
    columns: &mut [f64],
) -> Result<f64> {
    if columns.len() != ie.len() {
        return Err(EdgeHodgeError::Shape("columns"));
    }
    curl_norm_bound_impl(layout, ie, sh, widths, pec, Some(columns))
}

/// One E_c column's stencil entry: (H state, width index) for H component `a` and shift.
#[inline(always)]
fn stencil_entry(
    layout: &Layout,
    c: usize,
    a: usize,
    shift_zero: bool,
    i: [usize; 3],
) -> (usize, usize) {
    let b = 3 - a - c;
    let hd = layout.dims(false, a);
    let mut j = i;
    j[a] = i[a] + 1;
    j[b] = if shift_zero { i[b] + 1 } else { i[b] };
    let h = layout.offset(false, a) + (j[0] * hd[1] + j[1]) * hd[2] + j[2];
    (h, layout.v[28 + b] as usize + j[b])
}

fn curl_norm_bound_impl(
    layout: &Layout,
    ie: &[f64],
    sh: &[f64],
    widths: &[f64],
    pec: &[u8],
    mut columns: Option<&mut [f64]>,
) -> Result<f64> {
    layout
        .validate()
        .map_err(|_| EdgeHodgeError::Shape("layout"))?;
    let ne = layout.count(true);
    let nh = layout.count(false);
    let nw: usize = (0..3).map(|a| layout.v[a] as usize).sum();
    for (name, values) in [("ie", ie), ("sh", sh), ("widths", widths)] {
        if values.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(EdgeHodgeError::InvalidMetric(name));
        }
    }
    if ie.len() != ne || pec.len() != ne || sh.len() != nh || widths.len() != nw {
        return Err(EdgeHodgeError::Shape("curl bound arrays"));
    }
    if !pec.contains(&0) {
        return Ok(0.);
    }
    let up = f64::next_up;
    let coefficient = |e: usize, h: usize, w: usize| {
        let value = up(up(ie[e] * sh[h]) / widths[w]);
        if pec[e] != 0 { 0. } else { value }
    };
    // Pass 1: rows = B @ 1 per magnetic state; per row the owner's order is
    // E components c ascending, then shift 0 before shift -1.
    let mut rows = vec![0f64; nh];
    for c in 0..3 {
        let ed = layout.dims(true, c);
        let offset = layout.offset(true, c);
        for a in (0..3).filter(|&a| a != c) {
            for shift_zero in [true, false] {
                for local in 0..ed[0] * ed[1] * ed[2] {
                    let i = [
                        local / (ed[1] * ed[2]),
                        (local / ed[2]) % ed[1],
                        local % ed[2],
                    ];
                    let e = offset + local;
                    let (h, w) = stencil_entry(layout, c, a, shift_zero, i);
                    rows[h] = up(rows[h] + coefficient(e, h, w));
                }
            }
        }
    }
    // Pass 2: per electric state, H components a ascending, shift 0 then -1.
    let mut largest = 0f64;
    for c in 0..3 {
        let ed = layout.dims(true, c);
        let offset = layout.offset(true, c);
        // np.max(initial=0) propagates NaN; Python's max() then keeps the old value.
        let mut component_max = 0f64;
        for local in 0..ed[0] * ed[1] * ed[2] {
            let i = [
                local / (ed[1] * ed[2]),
                (local / ed[2]) % ed[1],
                local % ed[2],
            ];
            let e = offset + local;
            let mut sum = 0f64;
            for a in (0..3).filter(|&a| a != c) {
                for shift_zero in [true, false] {
                    let (h, w) = stencil_entry(layout, c, a, shift_zero, i);
                    sum = up(sum + up(coefficient(e, h, w) * rows[h]));
                }
            }
            if let Some(out) = columns.as_deref_mut() {
                out[e] = sum;
            }
            if component_max.is_nan() || sum.is_nan() {
                component_max = f64::NAN;
            } else if sum > component_max {
                component_max = sum;
            }
        }
        if component_max > largest {
            largest = component_max;
        }
    }
    let result = up(largest.sqrt());
    if !result.is_finite() {
        return Err(EdgeHodgeError::NonfiniteBound);
    }
    Ok(result)
}
