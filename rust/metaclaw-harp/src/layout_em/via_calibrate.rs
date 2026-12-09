//! Static FIT calibration of a via cross-section on the actual graded grid.
use super::{
    via,
    via_round::{self, Entries, Window},
};
use crate::layout_em::Result;
use std::f64::consts::TAU;

pub(crate) struct Calibration {
    pub nodes: Window,
    pub region: Window,
    pub r0: f64,
    pub w: f64,
    pub second_shell_weight: f64,
    pub second_shell_limit: Option<f64>,
    pub k: i32,
    pub unweighted: f64,
    pub residual: f64,
}

fn inside(s: Window, i: usize, j: usize) -> bool {
    (s[0]..=s[1]).contains(&i) && (s[2]..=s[3]).contains(&j)
}

struct Fit {
    neighbors: Vec<[(usize, f64, bool); 4]>,
    fixed: Vec<f64>,
    nodes: Vec<usize>,
    ring: Vec<(usize, f64)>,
}

struct Workspace {
    diagonal: Vec<f64>,
    residual: Vec<f64>,
    direction: Vec<f64>,
    product: Vec<f64>,
    potential: Vec<f64>,
}

impl Workspace {
    fn new(n: usize) -> Self {
        Self {
            diagonal: vec![0.; n],
            residual: vec![0.; n],
            direction: vec![0.; n],
            product: vec![0.; n],
            potential: vec![0.; n],
        }
    }
}

fn fit(
    axes: [&[f64]; 2],
    at: [f64; 2],
    rb: f64,
    s: Window,
    b: Window,
    r0: f64,
    shell: Option<Window>,
) -> Fit {
    let ny = b[3] - b[2] + 1;
    let n = (b[1] - b[0] + 1) * ny;
    let idx = |i, j| (i - b[0]) * ny + j - b[2];
    let mut fixed = vec![f64::NAN; n];
    let mut nodes = Vec::new();
    let mut neighbors = vec![[(0, 0., false); 4]; n];
    let mut ring = Vec::new();
    for i in b[0]..=b[1] {
        for j in b[2]..=b[3] {
            let t = idx(i, j);
            if inside(s, i, j) {
                fixed[t] = 1.;
            } else if i == b[0] || i == b[1] || j == b[2] || j == b[3] {
                let rho = (axes[0][i] - at[0]).hypot(axes[1][j] - at[1]);
                fixed[t] = (rho / r0).ln() / (rb / r0).ln();
            } else {
                nodes.push(t);
            }
            if i > b[0] && i < b[1] && j > b[2] && j < b[3] {
                let xd = (axes[0][i + 1] - axes[0][i - 1]) / 2.;
                let yd = (axes[1][j + 1] - axes[1][j - 1]) / 2.;
                let adjacent = [
                    (i - 1, j, yd / (axes[0][i] - axes[0][i - 1])),
                    (i + 1, j, yd / (axes[0][i + 1] - axes[0][i])),
                    (i, j - 1, xd / (axes[1][j] - axes[1][j - 1])),
                    (i, j + 1, xd / (axes[1][j + 1] - axes[1][j])),
                ];
                for (k, (u, v, c)) in adjacent.into_iter().enumerate() {
                    let outer = shell.is_some_and(|s| inside(s, i, j) != inside(s, u, v));
                    neighbors[t][k] = (idx(u, v), c, outer);
                    if inside(s, i, j) && !inside(s, u, v) {
                        ring.push((idx(u, v), c));
                    }
                }
            }
        }
    }
    Fit {
        neighbors,
        fixed,
        nodes,
        ring,
    }
}

impl Fit {
    fn flux(&self, w: f64, workspace: &mut Workspace) -> Option<f64> {
        self.weighted_flux(w, 1., workspace)
    }

    fn weighted_flux(&self, w: f64, w2: f64, workspace: &mut Workspace) -> Option<f64> {
        let Workspace {
            diagonal: diag,
            residual: r,
            direction: p,
            product: ap,
            potential: x,
        } = workspace;
        let mut rhs_squared = 0.;
        for &t in &self.nodes {
            let mut diagonal = 0.;
            let mut rhs = 0.;
            let mut adjacent = 0.;
            for &(u, c, outer) in &self.neighbors[t] {
                let f = self.fixed[u];
                let c = if f == 1. {
                    w * c
                } else if outer {
                    w2 * c
                } else {
                    c
                };
                diagonal += c;
                if f.is_finite() {
                    rhs += c * f;
                } else {
                    adjacent += c * x[u];
                }
            }
            // Re-evaluate the residual on the new diagonal before starting CG.
            // Reuse the previous potential only as a deterministic initial guess.
            rhs_squared += rhs * rhs;
            diag[t] = diagonal;
            r[t] = rhs - (diagonal * x[t] - adjacent);
            p[t] = r[t] / diag[t];
        }
        let dot = |a: &[f64], b: &[f64]| self.nodes.iter().map(|&t| a[t] * b[t]).sum::<f64>();
        let threshold = rhs_squared * 1e-26;
        let mut rr = dot(r, p);
        for _ in 0..20_000 {
            if dot(r, r) <= threshold {
                return Some(
                    self.ring
                        .iter()
                        .map(|&(t, c)| {
                            let phi = if self.fixed[t].is_finite() {
                                self.fixed[t]
                            } else {
                                x[t]
                            };
                            w * c * (1. - phi)
                        })
                        .sum(),
                );
            }
            for &t in &self.nodes {
                ap[t] = diag[t] * p[t]
                    - self.neighbors[t]
                        .iter()
                        .filter(|&&(u, _, _)| self.fixed[u].is_nan())
                        .map(|&(u, c, outer)| (if outer { w2 * c } else { c }) * p[u])
                        .sum::<f64>();
            }
            let alpha = rr / dot(p, ap);
            if !alpha.is_finite() {
                return None;
            }
            for &t in &self.nodes {
                x[t] += alpha * p[t];
                r[t] -= alpha * ap[t];
            }
            let next = self
                .nodes
                .iter()
                .map(|&t| r[t] * r[t] / diag[t])
                .sum::<f64>();
            let beta = next / rr;
            for &t in &self.nodes {
                p[t] = r[t] / diag[t] + beta * p[t];
            }
            rr = next;
        }
        None
    }
}

fn seed(axis: &[f64], center: f64, half: f64) -> [usize; 2] {
    let a = axis.partition_point(|&x| x < center - half - 1e-9);
    let b = axis.partition_point(|&x| x <= center + half + 1e-9);
    if b > a {
        return [a, b - 1];
    }
    let i = axis
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - center).abs().total_cmp(&(*b - center).abs()))
        .unwrap()
        .0;
    [i, i]
}

fn fit_refusal(id: &str) -> String {
    format!(
        "Via {id}: no barrel node rectangle and ring weight in [1, 1.5] reproduce the round barrel on this mesh"
    )
}

fn center_refusal(id: &str) -> String {
    format!("Via {id}: no centred barrel node rectangle")
}

pub(crate) fn is_mesh_fit_refusal(id: &str, reason: &str) -> bool {
    reason == fit_refusal(id) || reason == center_refusal(id)
}

fn search(
    axes: [&[f64]; 2],
    at: [f64; 2],
    rb: f64,
    mut s: Window,
    b: Window,
    r0: f64,
    id: &str,
) -> Result<Calibration> {
    let refuse = || fit_refusal(id);
    let failed = || format!("Via {id}: barrel calibration did not converge");
    let require_centred = |nodes: Window| {
        if (0..2).any(|axis| {
            ((axes[axis][nodes[2 * axis]] + axes[axis][nodes[2 * axis + 1]]) / 2. - at[axis]).abs()
                > 1e-9
        }) {
            Err(center_refusal(id))
        } else {
            Ok(())
        }
    };
    require_centred(s)?;
    let target = TAU / (r0 / rb).ln();
    let mut k = 0i32;
    let mut previous = s;
    loop {
        if (0..2).any(|a| s[2 * a] <= b[2 * a] || s[2 * a + 1] >= b[2 * a + 1]) {
            return Err(refuse());
        }
        let system = fit(axes, at, rb, s, b, r0, None);
        let mut workspace = Workspace::new(system.fixed.len());
        let low = system.flux(1., &mut workspace).ok_or_else(failed)?;
        let high = system.flux(1.5, &mut workspace).ok_or_else(failed)?;
        if low <= target && high >= target {
            require_centred(s)?;
            let (mut lo, mut hi): (f64, f64) = (1., 1.5);
            for _ in 0..60 {
                let mid = (lo * hi).sqrt();
                if mid == lo || mid == hi {
                    break;
                }
                if system.flux(mid, &mut workspace).ok_or_else(failed)? < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let w = (lo * hi).sqrt();
            let residual = system.flux(w, &mut workspace).ok_or_else(failed)? / target - 1.;
            if residual.abs() > 1e-6 {
                return Err(refuse());
            }
            return Ok(Calibration {
                nodes: s,
                region: b,
                r0,
                w,
                second_shell_weight: 1.,
                second_shell_limit: None,
                k,
                unweighted: low / target,
                residual,
            });
        }
        let grow = high < target;
        if (grow && k < 0) || (!grow && k > 0) {
            let (sm, small_k) = if grow { (s, k) } else { (previous, k - 1) };
            // A trial rectangle may bracket a gap on a graded grid. The
            // smaller rectangle is the one emitted with the second shell.
            require_centred(sm)?;
            if sm[0] <= b[0] + 2 || sm[1] + 2 >= b[1] || sm[2] <= b[2] + 2 || sm[3] + 2 >= b[3] {
                return Err(format!(
                    "Via {id} is too close to the board edge for barrel calibration"
                ));
            }
            let system = fit(axes, at, rb, sm, b, r0, Some(grow_window(sm)));
            let mut wk = Workspace::new(system.fixed.len());
            let unweighted = system.flux(1., &mut wk).ok_or_else(failed)? / target;
            let upper = system.weighted_flux(1.5, 1.5, &mut wk).ok_or_else(failed)? / target;
            if upper < 1. {
                return Err(refuse());
            }
            let (mut lo, mut hi): (f64, f64) = (1., 1.5);
            for _ in 0..60 {
                let mid = (lo * hi).sqrt();
                if mid == lo || mid == hi {
                    break;
                }
                if system.weighted_flux(1.5, mid, &mut wk).ok_or_else(failed)? < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let w2 = (lo * hi).sqrt();
            let residual = system.weighted_flux(1.5, w2, &mut wk).ok_or_else(failed)? / target - 1.;
            if residual.abs() > 1e-6 {
                return Err(refuse());
            }
            return Ok(Calibration {
                nodes: sm,
                region: b,
                r0,
                w: 1.5,
                second_shell_weight: w2,
                second_shell_limit: Some(upper),
                k: small_k,
                unweighted,
                residual,
            });
        }
        if k.abs() >= 12 || (!grow && (s[1] - s[0] < 2 || s[3] - s[2] < 2)) {
            return Err(refuse());
        }
        previous = s;
        s = if grow {
            grow_window(s)
        } else {
            [s[0] + 1, s[1] - 1, s[2] + 1, s[3] - 1]
        };
        k += if grow { 1 } else { -1 };
    }
}

fn centered_pairs(
    axis: &[f64],
    center: f64,
    half: f64,
    local_width: f64,
    [lo, hi]: [usize; 2],
) -> Vec<[usize; 2]> {
    let mut pairs = Vec::new();
    let radius = half + 2. * local_width;
    for i in lo + 1..hi {
        if axis[i] < center - radius || axis[i] > center + 1e-9 {
            continue;
        }
        let reflected = 2. * center - axis[i];
        let j = axis.partition_point(|&value| value < reflected - 2e-9);
        for j in j.max(i)..hi {
            if axis[j] > reflected + 2e-9 {
                break;
            }
            if ((axis[i] + axis[j]) / 2. - center).abs() <= 1e-9 {
                pairs.push([i, j]);
            }
        }
    }
    let distance = |pair: &[usize; 2]| (((axis[pair[1]] - axis[pair[0]]) / 2.) - half).abs();
    pairs.sort_by(|a, b| distance(a).total_cmp(&distance(b)).then_with(|| a.cmp(b)));
    pairs
}

fn bounded_trial(calibration: &Calibration) -> bool {
    calibration.r0.is_finite()
        && calibration.r0 > 0.
        && (1. ..=1.5).contains(&calibration.w)
        && (1. ..=1.5).contains(&calibration.second_shell_weight)
        && calibration.second_shell_limit.is_none_or(f64::is_finite)
        && calibration.unweighted.is_finite()
        && calibration.residual.abs() <= 1e-6
}

#[allow(clippy::too_many_arguments)]
fn alternative_seed(
    axes: [&[f64]; 2],
    at: [f64; 2],
    rb: f64,
    original: Window,
    bounds: Window,
    r0: f64,
    id: &str,
    half: f64,
    local_width: f64,
) -> Option<Calibration> {
    // Authored lines and the graded mesh stay fixed. Sample a bounded set
    // of existing centered spans independently along each Cartesian axis.
    let x = centered_pairs(axes[0], at[0], half, local_width, [bounds[0], bounds[1]]);
    let y = centered_pairs(axes[1], at[1], half, local_width, [bounds[2], bounds[3]]);
    let mut seeds: Vec<_> = x
        .iter()
        .take(8)
        .flat_map(|&x| y.iter().take(8).map(move |&y| [x[0], x[1], y[0], y[1]]))
        .filter(|seed| *seed != original)
        .collect();
    let score = |seed: Window| {
        let dx = (axes[0][seed[1]] - axes[0][seed[0]]) / 2.;
        let dy = (axes[1][seed[3]] - axes[1][seed[2]]) / 2.;
        ((dx - half).abs() + (dy - half).abs(), (dx - dy).abs())
    };
    seeds.sort_by(|&a, &b| {
        let a = score(a);
        let b = score(b);
        a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1))
    });
    seeds.into_iter().find_map(|seed| {
        search(axes, at, rb, seed, bounds, r0, id)
            .ok()
            .filter(bounded_trial)
    })
}

pub(crate) fn calibrate(
    axes: &[Vec<f64>; 3],
    bounds: [f64; 4],
    at: [f64; 2],
    rb: f64,
    id: &str,
) -> Result<Calibration> {
    let a = via::equivalent_square(rb)?.square_side_mm;
    let h = axes[..2]
        .iter()
        .zip(at)
        .flat_map(|(axis, c)| {
            axis.windows(2)
                .filter(move |w| w[0] < c + 2. * a && w[1] > c - 2. * a)
                .map(|w| w[1] - w[0])
        })
        .fold(0., f64::max);
    let rho = (4. * a).max(a / 2. + 6. * h);
    let required = a / 2. + 3. * h;
    let mut box_nodes = [0; 4];
    let mut s = [0; 4];
    for c in 0..2 {
        let axis = &axes[c];
        let lo = axis.partition_point(|&x| x < bounds[2 * c] - 1e-9);
        let hi = axis.partition_point(|&x| x <= bounds[2 * c + 1] + 1e-9) - 1;
        box_nodes[2 * c] = axis
            .partition_point(|&x| x <= at[c] - rho)
            .saturating_sub(1)
            .max(lo);
        box_nodes[2 * c + 1] = axis.partition_point(|&x| x < at[c] + rho).min(hi);
        if axis[box_nodes[2 * c]] > at[c] - required + 1e-9
            || axis[box_nodes[2 * c + 1]] < at[c] + required - 1e-9
        {
            return Err(format!(
                "Via {id} is too close to the board edge for barrel calibration"
            ));
        }
        s[2 * c..2 * c + 2].copy_from_slice(&seed(axis, at[c], a / 2.));
    }
    let axes: [&[f64]; 2] = [&axes[0], &axes[1]];
    let r0 = 4. * rho;
    match search(axes, at, rb, s, box_nodes, r0, id) {
        Err(reason) if is_mesh_fit_refusal(id, &reason) => {
            alternative_seed(axes, at, rb, s, box_nodes, r0, id, a / 2., h).ok_or(reason)
        }
        original => original,
    }
}

pub(crate) fn planar_edges(s: Window, k: usize) -> impl Iterator<Item = (via_round::Edge, bool)> {
    (s[0] - 1..=s[1]).flat_map(move |i| {
        (s[2] - 1..=s[3]).flat_map(move |j| {
            (0..2).filter_map(move |c| {
                let a = inside(s, i, j);
                let b = inside(s, i + usize::from(c == 0), j + usize::from(c == 1));
                (a || b).then_some(([c, i, j, k], a && b))
            })
        })
    })
}

impl Calibration {
    pub fn outer_edges(&self, z: usize) -> impl Iterator<Item = via_round::Edge> {
        (self.second_shell_weight > 1.)
            .then(|| grow_window(self.nodes))
            .into_iter()
            .flat_map(move |s| planar_edges(s, z))
            .filter_map(|(q, internal)| (!internal).then_some(q))
    }

    pub fn emit(
        &self,
        k: [usize; 2],
        sheet: impl Fn(usize) -> bool,
        entries: &mut Entries,
    ) -> Result<()> {
        let s = self.nodes;
        for z in k[0]..=k[1] {
            if z < k[1] {
                for i in s[0]..=s[1] {
                    for j in s[2]..=s[3] {
                        entries.pec([2, i, j, z]);
                    }
                }
            }
            for (q, internal) in planar_edges(s, z) {
                let [c, i, j, _] = q;
                if internal {
                    entries.pec(q);
                } else {
                    if !sheet(z) {
                        entries.mass(q, self.w)?;
                    }
                    if z < k[1] {
                        entries.face([1 - c, i, j, z], self.w.sqrt())?;
                    }
                }
            }
            for q in self.outer_edges(z) {
                let [c, i, j, _] = q;
                if !sheet(z) {
                    entries.mass(q, self.second_shell_weight)?;
                }
                if z < k[1] {
                    entries.face([1 - c, i, j, z], self.second_shell_weight.sqrt())?;
                }
            }
        }
        Ok(())
    }
}

fn grow_window(s: Window) -> Window {
    [s[0] - 1, s[1] + 1, s[2] - 1, s[3] + 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn displaced_seed_uses_existing_centered_nodes() {
        let y: Vec<_> = (-50..=50).map(|n| f64::from(n) / 40.).collect();
        let mut x = y.clone();
        x[55] = 0.130;
        let axes = [x, y, Vec::new()];
        let at = [0., 0.];
        let rb = 0.15;
        let half = via::equivalent_square(rb).unwrap().square_side_mm / 2.;
        let [left, right] = seed(&axes[0], at[0], half);
        assert!(((axes[0][left] + axes[0][right]) / 2. - at[0]).abs() > 1e-9);

        let trial = calibrate(&axes, [-1.25, 1.25, -1.25, 1.25], at, rb, "synthetic").unwrap();
        assert!((1. ..=1.5).contains(&trial.w));
        assert!((1. ..=1.5).contains(&trial.second_shell_weight));
        assert!(trial.residual.abs() <= 1e-6);
        for axis in 0..2 {
            let coord = &axes[axis];
            let [left, right] = [trial.nodes[2 * axis], trial.nodes[2 * axis + 1]];
            assert!(((coord[left] + coord[right]) / 2. - at[axis]).abs() <= 1e-9);
        }
    }

    #[test]
    fn alternative_seed_refuses_bad_calibration_reports() {
        let mut trial = Calibration {
            nodes: [2, 3, 2, 3],
            region: [0, 5, 0, 5],
            r0: 4.,
            w: 1.5,
            second_shell_weight: 1.,
            second_shell_limit: None,
            k: 0,
            unweighted: 0.9,
            residual: 0.,
        };
        assert!(bounded_trial(&trial));
        for residual in [f64::NAN, f64::INFINITY, -f64::INFINITY, 1.01e-6] {
            trial.residual = residual;
            assert!(!bounded_trial(&trial));
        }
        trial.residual = 0.;
        trial.unweighted = f64::INFINITY;
        assert!(!bounded_trial(&trial));
        trial.unweighted = 0.9;
        trial.second_shell_weight = 1.500001;
        assert!(!bounded_trial(&trial));
        trial.second_shell_weight = 1.25;
        trial.second_shell_limit = Some(f64::NAN);
        assert!(!bounded_trial(&trial));
    }

    #[test]
    fn nonfinite_flux_iteration_has_no_search_candidate() {
        let mut workspace = Workspace::new(2);
        let system = Fit {
            fixed: vec![f64::NAN, 1.],
            nodes: vec![0],
            neighbors: vec![[(1, f64::NAN, false); 4], [(0, 0., false); 4]],
            ring: vec![(0, 1.)],
        };
        assert!(system.flux(1., &mut workspace).is_none());
    }

    #[test]
    fn uniform_box_matches_reference_roots() {
        let axis: Vec<_> = (-30..=30).map(|n| n as f64 / 10.).collect();
        let at = [0., 0.];
        let b = [0, 60, 0, 60];
        let s = [29, 31, 29, 31];
        let target = TAU / (12_f64 / 0.15).ln();
        let f = fit([&axis, &axis], at, 0.15, s, b, 12., None);
        let mut workspace = Workspace::new(f.fixed.len());
        for (w, want) in [(1., 0.9519852635320022), (1.5625, 1.0112938842389891)] {
            let q = f.flux(w, &mut workspace).unwrap() / target;
            assert!((q - want).abs() < 1e-7, "{q} vs {want}");
        }
        for (radius, w, k) in [
            (0.15, 1.4180650754287165, 0),
            (0.03, 1.3566406419519716, -1),
        ] {
            let result = search([&axis, &axis], at, radius, s, b, 12., "test").unwrap();
            assert_eq!(result.k, k);
            assert_eq!(result.nodes, if k == -1 { [30; 4] } else { s });
            assert!((result.w - w).abs() / w < 1e-7, "{} vs {w}", result.w);
        }
        let shell = search([&axis, &axis], at, 0.04, s, b, 12., "test").unwrap();
        assert_eq!(shell.nodes, [30; 4]);
        assert_eq!(shell.k, -1);
        assert_eq!(shell.w, 1.5);
        assert!((shell.second_shell_weight / 1.4551466590415418 - 1.).abs() < 1e-7);
    }
}
