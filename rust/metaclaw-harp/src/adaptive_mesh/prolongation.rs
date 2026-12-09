//! Native edge geometry and nested Lagrange prolongation between tensor meshes
//! (Python `native_layout`, `edge_positions`, `_window_weights`, `_lagrange`,
//! `nested_prolongation`).
use super::numeric::{EPS, max_abs, ptp, py_max, searchsorted_left, searchsorted_right, unique};
use super::sparse::Csr;
use super::{Result, error};
use crate::physical::PhysicalMesh;

/// Mesh facts the prolongation and estimator read: axes, native electric
/// edge masses (`ne` entries) and PEC flags.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshFacts {
    pub axes: [Vec<f64>; 3],
    pub mass: Vec<f64>,
    pub pec: Vec<u8>,
}

impl MeshFacts {
    pub fn ne(&self) -> usize {
        self.mass.len()
    }

    /// Mesh without PEC edges (Python `_MeshAdapter`).
    pub fn without_pec(axes: [Vec<f64>; 3], mass: Vec<f64>) -> Self {
        let pec = vec![0; mass.len()];
        Self { axes, mass, pec }
    }
}

impl From<&PhysicalMesh> for MeshFacts {
    fn from(mesh: &PhysicalMesh) -> Self {
        Self {
            axes: mesh.axes.clone(),
            mass: mesh.mass.clone(),
            pec: mesh.pec.clone(),
        }
    }
}

/// AntennaMesh layout vector for closed-wall native storage of these axes
/// (31 entries; identical to [`crate::Layout`] where that type admits the
/// cell counts).
pub fn native_layout(axes: &[Vec<f64>; 3]) -> [i64; 31] {
    let n: [i64; 3] = core::array::from_fn(|a| axes[a].len() as i64 - 1);
    let mut v = [0i64; 31];
    v[..3].copy_from_slice(&n);
    let (mut eoff, mut hoff) = (0i64, 0i64);
    for c in 0..3 {
        let (mut ec, mut hc) = (1i64, 1i64);
        for a in 0..3 {
            let ed = if a == c { n[a] } else { n[a] - 1 };
            let hd = if a == c { n[a] + 1 } else { n[a] };
            v[4 + 3 * c + a] = ed;
            v[16 + 3 * c + a] = hd;
            ec *= ed;
            hc *= hd;
        }
        v[13 + c] = eoff;
        v[25 + c] = hoff;
        eoff += ec;
        hoff += hc;
    }
    let mut w = 0;
    for a in 0..3 {
        v[28 + a] = w;
        w += n[a];
    }
    v
}

/// Sample coordinates of electric component `component` along each axis:
/// cell centres along the component, interior nodes across it.
pub fn component_grid(axes: &[Vec<f64>; 3], component: usize) -> [Vec<f64>; 3] {
    core::array::from_fn(|q| {
        let a = &axes[q];
        if q == component {
            a.windows(2).map(|w| (w[0] + w[1]) / 2.).collect()
        } else {
            a[1..a.len() - 1].to_vec()
        }
    })
}

/// Native-order electric edge centres, Ex/Ey/Ez blocks in C order.
pub fn edge_positions(axes: &[Vec<f64>; 3]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for c in 0..3 {
        let g = component_grid(axes, c);
        for &x in &g[0] {
            for &y in &g[1] {
                for &z in &g[2] {
                    out.push([x, y, z]);
                }
            }
        }
    }
    out
}

/// Lagrange stencil rows for `targets` over sorted `positions`: returns the
/// stencil width `m`, the local sample indices and the weights (row major).
fn window_weights(
    positions: &[f64],
    targets: &[f64],
    order: usize,
) -> Result<(usize, Vec<usize>, Vec<f64>)> {
    let m = (order + 1).min(positions.len());
    if m < 1 {
        return Err(error("an interpolation segment without samples"));
    }
    let tolerance = 64. * EPS * py_max(1., max_abs(positions));
    let mut index = Vec::with_capacity(targets.len() * m);
    let mut weights = Vec::with_capacity(targets.len() * m);
    for &t in targets {
        let j = searchsorted_right(positions, t) as isize;
        let start = (j - (m / 2) as isize).clamp(0, (positions.len() - m) as isize) as usize;
        let xs = &positions[start..start + m];
        let mut w = vec![1.; m];
        for (k, wk) in w.iter_mut().enumerate() {
            for q in 0..m {
                if q != k {
                    *wk *= (t - xs[q]) / (xs[k] - xs[q]);
                }
            }
        }
        let hit: Vec<bool> = xs.iter().map(|x| (t - x).abs() <= tolerance).collect();
        if hit.iter().any(|h| *h) {
            for (wk, h) in w.iter_mut().zip(&hit) {
                *wk = if *h { 1. } else { 0. };
            }
        }
        index.extend(start..start + m);
        weights.extend(w);
    }
    Ok((m, index, weights))
}

/// One-dimensional Lagrange interpolation matrix (rows: target samples).
///
/// `walls` adds zero-valued PEC wall samples. With `breaks` (geometry
/// anchors) a stencil only uses samples inside the closed anchor interval
/// that holds its target, so it never interpolates across a source sheet,
/// material interface or conductor plane. Too few samples there lower the
/// order locally.
pub fn lagrange(
    source: &[f64],
    target: &[f64],
    order: usize,
    walls: Option<(f64, f64)>,
    breaks: Option<&[f64]>,
) -> Result<Csr<f64>> {
    let positions: Vec<f64> = match walls {
        None => source.to_vec(),
        Some((lo, hi)) => core::iter::once(lo)
            .chain(source.iter().copied())
            .chain(core::iter::once(hi))
            .collect(),
    };
    let tolerance = 64. * EPS * py_max(1., max_abs(&positions));
    let groups: Vec<(Vec<usize>, Vec<usize>)> = match breaks {
        None => vec![((0..target.len()).collect(), (0..positions.len()).collect())],
        Some(breaks) => {
            if breaks.len() < 2 {
                return Err(error("at least two interpolation breaks required"));
            }
            let last = breaks.len() as isize - 2;
            let owner: Vec<usize> = target
                .iter()
                .map(|&t| (searchsorted_right(breaks, t) as isize - 1).clamp(0, last) as usize)
                .collect();
            let mut segments: Vec<usize> = owner.clone();
            segments.sort_unstable();
            segments.dedup();
            segments
                .into_iter()
                .map(|s| {
                    let inside = (0..positions.len())
                        .filter(|&p| {
                            positions[p] >= breaks[s] - tolerance
                                && positions[p] <= breaks[s + 1] + tolerance
                        })
                        .collect();
                    let members = (0..target.len()).filter(|&t| owner[t] == s).collect();
                    (members, inside)
                })
                .collect()
        }
    };
    let mut triplets = Vec::new();
    for (targets, members) in &groups {
        let local_positions: Vec<f64> = members.iter().map(|&p| positions[p]).collect();
        let local_targets: Vec<f64> = targets.iter().map(|&t| target[t]).collect();
        let (m, local, weights) = window_weights(&local_positions, &local_targets, order)?;
        for (row, &t) in targets.iter().enumerate() {
            for k in 0..m {
                let column = members[local[row * m + k]];
                let keep = walls.is_none() || (column > 0 && column < positions.len() - 1);
                if keep {
                    let column = if walls.is_some() { column - 1 } else { column };
                    triplets.push((t, column, weights[row * m + k]));
                }
            }
        }
    }
    Csr::from_triplets(target.len(), source.len(), &triplets, true)
}

/// `sqrt(mass) > 0`, false for NaN.
fn positive_root(mass: f64) -> bool {
    mass.sqrt() > 0.
}

fn identical(source: &[f64], target: &[f64]) -> bool {
    source.len() == target.len()
        && source
            .iter()
            .zip(target)
            .all(|(a, b)| (a - b).abs() <= 1e-15 + 0. * b.abs())
}

fn check_nested(coarse: &[f64], fine: &[f64]) -> Result<()> {
    let refuse = || error("nested axes with identical domain bounds required");
    if coarse.len() < 3 || fine.is_empty() {
        return Err(refuse());
    }
    let tolerance = 64. * EPS * py_max(max_abs(fine), ptp(fine));
    if (coarse[0] - fine[0]).abs() > tolerance
        || (coarse[coarse.len() - 1] - fine[fine.len() - 1]).abs() > tolerance
    {
        return Err(refuse());
    }
    for &x in coarse {
        let k = searchsorted_left(fine, x).min(fine.len() - 1);
        let below = k.saturating_sub(1);
        let distance = super::numeric::np_min((fine[k] - x).abs(), (fine[below] - x).abs());
        if distance > tolerance {
            return Err(refuse());
        }
    }
    Ok(())
}

/// Energy-state transfer between nested meshes, Lagrange of `order` per axis.
///
/// `order = 1` without breaks is multilinear. Odd orders use centred
/// even-point stencils; order 3 is exact for cubics away from walls.
/// `breaks[a]` (geometry anchors of axis `a`, or `None`) stops stencils
/// crossing non-smooth planes. Axes that do not change map by identity.
/// Outer-wall tangential samples are zero endpoints; fine PEC rows are zero.
/// Accuracy next to conductor edges is not claimed. Entries are bitwise equal
/// to the scipy product `diag(sqrt m_f) kron(...) diag(1/sqrt m_c)`.
pub fn nested_prolongation(
    coarse: &MeshFacts,
    fine: &MeshFacts,
    order: usize,
    breaks: Option<&[Option<Vec<f64>>; 3]>,
) -> Result<Csr<f64>> {
    if order < 1 || order.is_multiple_of(2) {
        return Err(error("a positive odd interpolation order is required"));
    }
    for (c, f) in coarse.axes.iter().zip(&fine.axes) {
        check_nested(c, f)?;
    }
    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();
    let (mut row_offset, mut col_offset) = (0usize, 0usize);
    for c in 0..3 {
        let source_grid = component_grid(&coarse.axes, c);
        let target_grid = component_grid(&fine.axes, c);
        let mut factors = Vec::with_capacity(3);
        for q in 0..3 {
            let (source, target) = (&source_grid[q], &target_grid[q]);
            if identical(source, target) {
                factors.push(Csr::identity(source.len()));
            } else {
                let walls = (q != c).then(|| {
                    let a = &coarse.axes[q];
                    (a[0], a[a.len() - 1])
                });
                let anchors = breaks.and_then(|b| b[q].as_deref());
                factors.push(lagrange(source, target, order, walls, anchors)?);
            }
        }
        let (f0, f1, f2) = (&factors[0], &factors[1], &factors[2]);
        for r0 in 0..f0.rows {
            let (c0s, v0s) = f0.row(r0);
            for r1 in 0..f1.rows {
                let (c1s, v1s) = f1.row(r1);
                for r2 in 0..f2.rows {
                    let (c2s, v2s) = f2.row(r2);
                    let row = row_offset + (r0 * f1.rows + r1) * f2.rows + r2;
                    for (&k0, &a) in c0s.iter().zip(v0s) {
                        for (&k1, &b) in c1s.iter().zip(v1s) {
                            let ab = a * b;
                            for (&k2, &w) in c2s.iter().zip(v2s) {
                                let col = col_offset + (k0 * f1.cols + k1) * f2.cols + k2;
                                triplets.push((row, col, ab * w));
                            }
                        }
                    }
                }
            }
        }
        row_offset += f0.rows * f1.rows * f2.rows;
        col_offset += f0.cols * f1.cols * f2.cols;
    }
    if coarse.mass.iter().any(|m| !positive_root(*m))
        || fine.mass.iter().any(|m| !positive_root(*m))
        || row_offset != fine.ne()
        || col_offset != coarse.ne()
        || fine.pec.len() != fine.ne()
    {
        return Err(error(
            "positive masses and native layouts matching the axes required",
        ));
    }
    let inverse_coarse: Vec<f64> = coarse.mass.iter().map(|m| 1. / m.sqrt()).collect();
    for t in &mut triplets {
        let scale_fine = if fine.pec[t.0] != 0 {
            0.
        } else {
            fine.mass[t.0].sqrt()
        };
        t.2 = scale_fine * t.2 * inverse_coarse[t.1];
    }
    Csr::from_triplets(fine.ne(), coarse.ne(), &triplets, true)
}

/// Sorted, de-duplicated anchor coordinates usable as `breaks`.
pub fn anchor_breaks(anchors: [&[f64]; 3]) -> [Option<Vec<f64>>; 3] {
    anchors.map(|a| Some(unique(a.to_vec())))
}
