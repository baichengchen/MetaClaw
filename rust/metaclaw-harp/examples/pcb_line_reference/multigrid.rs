//! Optional DC-only fixed symmetric Galerkin V-cycle. The finest A is immutable.
use super::diagnostics::Journal;
use super::operator::System;
use super::{C, Result, require};
use nalgebra::DMatrix;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const PROFILE: &str = "dc-geometric-spd-vcycle/1";
const COARSE: usize = 96;
const LEVELS: usize = 16;
const OMEGA: f64 = 0.5;
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Cell {
    pub x: usize,
    pub y: usize,
    pub z: usize,
    pub region: u8,
}
#[derive(Clone)]
struct Graph {
    mass: Vec<f64>,
    edges: Vec<(usize, usize, f64)>,
    boundary: Vec<(usize, usize, f64)>,
}
#[derive(Clone)]
struct Block {
    a: usize,
    b: usize,
    coupling: f64,
    outside_a: f64,
    outside_b: f64,
}
#[derive(Clone)]
struct Level {
    graph: Graph,
    cells: Vec<Cell>,
    map: Vec<usize>,
    blocks: Vec<Block>,
    inverse: Option<DMatrix<f64>>,
}
#[derive(Clone)]
pub struct Hierarchy {
    levels: Vec<Level>,
    memory_bound: usize,
}
fn real(v: C) -> Result<f64> {
    require(
        v.im == 0. && v.re.is_finite() && v.re >= 0.,
        "multigrid requires finite real nonnegative DC coefficients",
    )?;
    Ok(v.re)
}
impl Graph {
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self
            .mass
            .iter()
            .zip(x)
            .map(|(m, x)| m * x)
            .collect::<Vec<_>>();
        for &(a, b, g) in &self.edges {
            let v = g * (x[a] - x[b]);
            out[a] += v;
            out[b] -= v;
        }
        for &(a, _, g) in &self.boundary {
            out[a] += g * x[a];
        }
        out
    }
    fn anchored(&self) -> Result<()> {
        let n = self.mass.len();
        let mut parent = (0..n).collect::<Vec<_>>();
        fn root(p: &mut [usize], mut a: usize) -> usize {
            while p[a] != a {
                p[a] = p[p[a]];
                a = p[a];
            }
            a
        }
        for &(a, b, g) in &self.edges {
            require(
                a < n && b < n && a != b && g.is_finite() && g > 0.,
                "invalid multigrid edge",
            )?;
            let (a, b) = (root(&mut parent, a), root(&mut parent, b));
            parent[a] = b;
        }
        let mut anchored = vec![false; n];
        for (a, &m) in self.mass.iter().enumerate() {
            require(m.is_finite() && m >= 0., "invalid multigrid mass")?;
            if m > 0. {
                let r = root(&mut parent, a);
                anchored[r] = true;
            }
        }
        for &(a, _, g) in &self.boundary {
            require(
                a < n && g.is_finite() && g > 0.,
                "invalid multigrid boundary",
            )?;
            let r = root(&mut parent, a);
            anchored[r] = true;
        }
        for a in 0..n {
            let r = root(&mut parent, a);
            require(anchored[r], "multigrid refuses unanchored/gauge component")?;
        }
        Ok(())
    }
    fn blocks(&self) -> Result<Vec<Block>> {
        let n = self.mass.len();
        let mut used = vec![false; n];
        let mut result = Vec::new();
        let mut incident = vec![Vec::new(); n];
        for &(a, b, g) in &self.edges {
            incident[a].push((b, g));
            incident[b].push((a, g));
        }
        let mut anchors = self.mass.clone();
        for &(a, _, g) in &self.boundary {
            anchors[a] += g;
        }
        for a in 0..n {
            if used[a] {
                continue;
            }
            let partner = incident[a].iter().find(|(b, _)| !used[*b]).map(|(b, _)| *b);
            let b = partner.unwrap_or(a);
            let mut ga = anchors[a];
            let mut gb = if a == b { 0. } else { anchors[b] };
            let mut coupling = 0.;
            for &(j, g) in &incident[a] {
                if j == b {
                    coupling += g;
                } else {
                    ga += g;
                }
            }
            if a != b {
                for &(j, g) in &incident[b] {
                    if j != a {
                        gb += g;
                    }
                }
            }
            let det = if a == b {
                ga
            } else {
                coupling * (ga + gb) + ga * gb
            };
            require(det.is_finite() && det > 0., "multigrid block is not SPD")?;
            result.push(Block {
                a,
                b,
                coupling,
                outside_a: ga,
                outside_b: gb,
            });
            used[a] = true;
            used[b] = true;
        }
        Ok(result)
    }
    fn dense(&self) -> DMatrix<f64> {
        let n = self.mass.len();
        let mut a = DMatrix::zeros(n, n);
        for i in 0..n {
            a[(i, i)] = self.mass[i];
        }
        for &(i, j, g) in &self.edges {
            a[(i, i)] += g;
            a[(j, j)] += g;
            a[(i, j)] -= g;
            a[(j, i)] -= g;
        }
        for &(i, _, g) in &self.boundary {
            a[(i, i)] += g;
        }
        a
    }
}
impl Hierarchy {
    #[cfg(test)]
    pub fn build(a: &System, cells: Vec<Cell>, memory_cap: usize) -> Result<Self> {
        Self::build_checked(a, cells, memory_cap, || Ok(()))
    }
    pub fn build_checked(
        a: &System,
        cells: Vec<Cell>,
        memory_cap: usize,
        check: impl Fn() -> Result<()>,
    ) -> Result<Self> {
        check()?;
        let n = a.diagonal.len();
        require(
            n.checked_mul(768).is_some_and(|v| v <= memory_cap),
            "multigrid finest memory preflight refused",
        )?;
        require(
            !a.gauge_transformed,
            "multigrid refuses magnetic gauge transformation",
        )?;
        require(
            n > 0 && cells.len() == n && a.mass.len() == n,
            "multigrid coordinate dimension",
        )?;
        require(
            cells.iter().all(|c| matches!(c.region, 1..=3)),
            "multigrid unsupported region",
        )?;
        require(
            cells
                .iter()
                .map(|c| (c.x, c.y, c.z))
                .collect::<BTreeSet<_>>()
                .len()
                == n,
            "multigrid duplicate physical cell",
        )?;
        let mut graph = Graph {
            mass: a.mass.iter().map(|m| real(*m)).collect::<Result<_>>()?,
            edges: Vec::new(),
            boundary: Vec::new(),
        };
        require(
            a.diagonal
                .iter()
                .all(|v| v.im == 0. && v.re.is_finite() && v.re > 0.),
            "multigrid real positive finest diagonal required",
        )?;
        let mut seen = BTreeSet::new();
        for e in &a.edges {
            require(e.a < n && e.b < n, "multigrid edge index")?;
            let (u, v) = (cells[e.a], cells[e.b]);
            require(
                u.x.abs_diff(v.x)
                    .checked_add(u.y.abs_diff(v.y))
                    .and_then(|s| s.checked_add(u.z.abs_diff(v.z)))
                    == Some(1),
                "multigrid finest edge is not actual cell-neighbor adjacency",
            )?;
            graph.edges.push((e.a, e.b, real(e.g)?));
            require(
                seen.insert((e.a.min(e.b), e.a.max(e.b))),
                "multigrid duplicate finest face",
            )?;
        }
        for e in &a.boundary {
            graph.boundary.push((e.cell, e.terminal, real(e.g)?));
        }
        let mut diagonal = graph.mass.clone();
        for &(i, j, g) in &graph.edges {
            diagonal[i] += g;
            diagonal[j] += g;
        }
        for &(i, _, g) in &graph.boundary {
            require(i < n, "multigrid boundary index")?;
            diagonal[i] += g;
        }
        require(
            diagonal
                .iter()
                .zip(&a.diagonal)
                .all(|(x, y)| (*x - y.re).abs() <= 64. * f64::EPSILON * x.abs().max(y.re.abs())),
            "multigrid diagonal inconsistent with physical graph",
        )?;
        let mut levels = Vec::new();
        let mut cells = cells;
        let mut bytes = n.checked_mul(768).ok_or("multigrid memory overflow")?;
        loop {
            check()?;
            require(
                levels.len() < LEVELS,
                "multigrid level cap/no dense fallback",
            )?;
            graph.anchored()?;
            let added = graph
                .mass
                .len()
                .checked_mul(208)
                .and_then(|v| v.checked_add(graph.edges.len().checked_mul(64)?))
                .and_then(|v| v.checked_add(graph.boundary.len().checked_mul(32)?))
                .ok_or("multigrid memory overflow")?;
            bytes = bytes
                .checked_add(added)
                .ok_or("multigrid memory overflow")?;
            require(
                bytes <= memory_cap,
                "multigrid full hierarchy memory preflight refused",
            )?;
            let blocks = graph.blocks()?;
            if graph.mass.len() <= COARSE {
                bytes = bytes
                    .checked_add(graph.mass.len() * graph.mass.len() * 24)
                    .ok_or("multigrid coarse memory overflow")?;
                require(
                    bytes <= memory_cap,
                    "multigrid coarse memory preflight refused",
                )?;
                let inverse = graph
                    .dense()
                    .cholesky()
                    .ok_or("multigrid coarsest Cholesky not SPD")?
                    .inverse();
                require(
                    inverse.iter().all(|v| v.is_finite()),
                    "multigrid nonfinite coarsest inverse",
                )?;
                levels.push(Level {
                    graph,
                    cells,
                    map: Vec::new(),
                    blocks,
                    inverse: Some(inverse),
                });
                break;
            }
            let mut keys = BTreeMap::new();
            for c in &cells {
                keys.insert(
                    Cell {
                        x: c.x / 2,
                        y: c.y / 2,
                        z: c.z / 2,
                        region: c.region,
                    },
                    0usize,
                );
            }
            for (id, v) in keys.values_mut().enumerate() {
                *v = id;
            }
            require(
                keys.len() < cells.len(),
                "multigrid aggregation made no progress",
            )?;
            let next_cells = keys.keys().copied().collect::<Vec<_>>();
            let map = cells
                .iter()
                .map(|c| {
                    keys[&Cell {
                        x: c.x / 2,
                        y: c.y / 2,
                        z: c.z / 2,
                        region: c.region,
                    }]
                })
                .collect::<Vec<_>>();
            let mut mass = vec![0.; keys.len()];
            for (i, m) in graph.mass.iter().enumerate() {
                mass[map[i]] += m;
            }
            let mut edge = BTreeMap::<(usize, usize), f64>::new();
            for &(a, b, g) in &graph.edges {
                let (a, b) = (map[a], map[b]);
                if a != b {
                    *edge.entry((a.min(b), a.max(b))).or_default() += g;
                }
            }
            let mut boundary = BTreeMap::<(usize, usize), f64>::new();
            for &(a, t, g) in &graph.boundary {
                *boundary.entry((map[a], t)).or_default() += g;
            }
            let next = Graph {
                mass,
                edges: edge.into_iter().map(|((a, b), g)| (a, b, g)).collect(),
                boundary: boundary.into_iter().map(|((a, t), g)| (a, t, g)).collect(),
            };
            levels.push(Level {
                graph,
                cells,
                map,
                blocks,
                inverse: None,
            });
            graph = next;
            cells = next_cells;
        }
        Ok(Self {
            levels,
            memory_bound: bytes,
        })
    }
    fn cycle(&self, level: usize, r: &[f64]) -> Vec<f64> {
        let l = &self.levels[level];
        if let Some(inv) = &l.inverse {
            return (0..r.len())
                .map(|i| (0..r.len()).map(|j| inv[(i, j)] * r[j]).sum())
                .collect();
        }
        let smooth = |x: &mut [f64]| {
            let ax = l.graph.apply(x);
            let q = r.iter().zip(ax).map(|(r, a)| r - a).collect::<Vec<_>>();
            for b in &l.blocks {
                if b.a == b.b {
                    x[b.a] += OMEGA * q[b.a] / b.outside_a;
                } else {
                    let det = b.coupling * (b.outside_a + b.outside_b) + b.outside_a * b.outside_b;
                    let sum = q[b.a] + q[b.b];
                    x[b.a] += OMEGA * (b.outside_b * q[b.a] + b.coupling * sum) / det;
                    x[b.b] += OMEGA * (b.outside_a * q[b.b] + b.coupling * sum) / det;
                }
            }
        };
        let mut x = vec![0.; r.len()];
        for _ in 0..2 {
            smooth(&mut x);
        }
        let ax = l.graph.apply(&x);
        let mut restricted = vec![0.; self.levels[level + 1].graph.mass.len()];
        for (i, (&r, a)) in r.iter().zip(ax).enumerate() {
            restricted[l.map[i]] += r - a;
        }
        let correction = self.cycle(level + 1, &restricted);
        for (i, x) in x.iter_mut().enumerate() {
            *x += correction[l.map[i]];
        }
        for _ in 0..2 {
            smooth(&mut x);
        }
        x
    }
    pub fn apply(&self, r: &[C]) -> Result<Vec<C>> {
        require(
            r.len() == self.levels[0].cells.len()
                && r.iter().all(|v| v.im == 0. && v.re.is_finite()),
            "multigrid DC-only RHS",
        )?;
        let x = self.cycle(0, &r.iter().map(|v| v.re).collect::<Vec<_>>());
        require(
            x.iter().all(|v| v.is_finite()),
            "multigrid nonfinite result",
        )?;
        Ok(x.into_iter().map(|v| C::new(v, 0.)).collect())
    }
    pub fn summary(&self) -> Value {
        json!({"profile":PROFILE,"finest_operator_unchanged":true,"aggregation":"region-preserving integer2x2x2, Pij=1 iff cell belongs to aggregate","galerkin":"all cross-aggregate edge sums; all terminal boundary/mass sums; no threshold/drop/average","sweeps_pre":2,"sweeps_post":2,"block_jacobi_weight":OMEGA,"coarsest_node_cap":COARSE,"level_cap":LEVELS,"memory_preflight_bytes":self.memory_bound,"levels":self.levels.iter().map(|l|json!({"nodes":l.cells.len(),"edges":l.graph.edges.len(),"boundary":l.graph.boundary.len(),"blocks":l.blocks.len(),"direct":l.inverse.is_some()})).collect::<Vec<_>>()})
    }
    pub fn artifact_bound(&self) -> usize {
        self.levels
            .iter()
            .map(|l| {
                l.cells.len() * 80
                    + l.map.len() * 8
                    + l.graph.edges.len() * 24
                    + l.graph.boundary.len() * 24
                    + l.blocks.len() * 40
                    + l.inverse.as_ref().map_or(0, |a| a.len() * 8)
            })
            .sum::<usize>()
            + 16384
    }
    pub fn retain(&self, j: &mut Journal, id: usize) -> Result<()> {
        j.record("multigrid-hierarchy", &self.summary())?;
        for (i, l) in self.levels.iter().enumerate() {
            let mut data = Vec::new();
            for c in &l.cells {
                for v in [c.x, c.y, c.z, c.region as usize] {
                    data.extend((v as u64).to_le_bytes());
                }
            }
            j.write(&format!("solve{id}-mg{i}-cells-u64x4.bin"), &data)?;
            data.clear();
            for &v in &l.map {
                data.extend((v as u64).to_le_bytes());
            }
            j.write(&format!("solve{id}-mg{i}-P-map-u64.bin"), &data)?;
            data.clear();
            for &v in &l.graph.mass {
                data.extend(v.to_le_bytes());
            }
            j.write(&format!("solve{id}-mg{i}-mass-f64.bin"), &data)?;
            data.clear();
            for &(a, b, g) in &l.graph.edges {
                data.extend((a as u64).to_le_bytes());
                data.extend((b as u64).to_le_bytes());
                data.extend(g.to_le_bytes());
            }
            j.write(&format!("solve{id}-mg{i}-edges-u64x2-f64.bin"), &data)?;
            data.clear();
            for &(a, t, g) in &l.graph.boundary {
                data.extend((a as u64).to_le_bytes());
                data.extend((t as u64).to_le_bytes());
                data.extend(g.to_le_bytes());
            }
            j.write(&format!("solve{id}-mg{i}-boundary-u64x2-f64.bin"), &data)?;
            data.clear();
            for b in &l.blocks {
                data.extend((b.a as u64).to_le_bytes());
                data.extend((b.b as u64).to_le_bytes());
                for v in [b.coupling, b.outside_a, b.outside_b] {
                    data.extend(v.to_le_bytes());
                }
            }
            j.write(&format!("solve{id}-mg{i}-blocks-u64x2-f64x3.bin"), &data)?;
            if let Some(a) = &l.inverse {
                data.clear();
                for v in a.iter() {
                    data.extend(v.to_le_bytes());
                }
                j.write(
                    &format!("solve{id}-mg{i}-coarsest-inverse-column-major-f64.bin"),
                    &data,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::operator::Limits;
    use super::*;
    #[test]
    fn balanced_copper_correction_and_hierarchy_preserve_analytic_weak_mode() {
        let (mut a, cells) = bar(128, 58e6, 0.02);
        let mut constant = vec![0.; 128];
        let mut linear = vec![0.; 128];
        for i in 0..64 {
            constant[i] = 1.;
            linear[i] = (i as f64 - 31.5) / 64.;
        }
        a.set_dc_coarse(vec![constant, linear]).unwrap();
        a.multigrid = Some(Hierarchy::build(&a, cells, 16 << 20).unwrap());
        let voltage = [C::default(), C::new(1., 0.)];
        let expected = 1. / (0.5 / 58e6 + 0.5 / 0.02);
        let s = a
            .solve(&a.rhs(&voltage), &Limits::new(10.).unwrap())
            .unwrap();
        let current = a.currents(&s.x, &voltage);
        assert!((current[0].re / expected + 1.).abs() < 1e-8);
        assert!((current[1].re / expected - 1.).abs() < 1e-8);
        assert!(s.fresh.passed());
    }
    fn bar(n: usize, left_sigma: f64, right_sigma: f64) -> (System, Vec<Cell>) {
        let sigma = |i: usize| if i < n / 2 { left_sigma } else { right_sigma };
        let h = 1. / n as f64;
        let mut a = System::new(n);
        for i in 0..n - 1 {
            a.edge(
                i,
                i + 1,
                C::new(1. / (h / 2. / sigma(i) + h / 2. / sigma(i + 1)), 0.),
            )
            .unwrap();
        }
        a.boundary(0, 0, C::new(2. * sigma(0) / h, 0.)).unwrap();
        a.boundary(n - 1, 1, C::new(2. * sigma(n - 1) / h, 0.))
            .unwrap();
        let cells = (0..n)
            .map(|x| Cell {
                x,
                y: 0,
                z: 0,
                region: if x < n / 2 { 1 } else { 3 },
            })
            .collect();
        (a, cells)
    }
    #[test]
    fn uniform_bar_has_analytic_current_field_and_energy() {
        let (mut a, cells) = bar(128, 2.3, 2.3);
        a.multigrid = Some(Hierarchy::build(&a, cells, 16 << 20).unwrap());
        let voltage = [C::new(0., 0.), C::new(1., 0.)];
        let b = a.rhs(&voltage);
        let s = a.solve(&b, &Limits::new(10.).unwrap()).unwrap();
        for (i, x) in s.x.iter().enumerate() {
            assert!((x.re - (i as f64 + 0.5) / 128.).abs() < 1e-10);
        }
        let i = a.currents(&s.x, &voltage);
        assert!((i[1].re / 2.3 - 1.).abs() < 1e-9);
        assert!((a.energy(&s.x, &voltage).re / 2.3 - 1.).abs() < 1e-9);
        assert!(s.fresh.passed());
    }
    #[test]
    fn multiple_galerkin_levels_preserve_each_energy_and_known_bar_flux() {
        let (mut a, cells) = bar(512, 2.3, 2.3);
        let mg = Hierarchy::build(&a, cells, 16 << 20).unwrap();
        assert!(mg.levels.len() >= 3);
        for pair in mg.levels.windows(2) {
            let (fine, coarse) = (&pair[0], &pair[1]);
            let z = (0..coarse.cells.len())
                .map(|i| (i as f64 / 7.).cos())
                .collect::<Vec<_>>();
            let p = fine.map.iter().map(|&i| z[i]).collect::<Vec<_>>();
            let fine_energy = fine
                .graph
                .edges
                .iter()
                .map(|&(i, j, g)| g * (p[i] - p[j]).powi(2))
                .sum::<f64>()
                + fine
                    .graph
                    .boundary
                    .iter()
                    .map(|&(i, _, g)| g * p[i] * p[i])
                    .sum::<f64>()
                + fine
                    .graph
                    .mass
                    .iter()
                    .zip(&p)
                    .map(|(m, p)| m * p * p)
                    .sum::<f64>();
            let dense = coarse.graph.dense();
            let coarse_energy = (0..z.len())
                .map(|i| z[i] * (0..z.len()).map(|j| dense[(i, j)] * z[j]).sum::<f64>())
                .sum::<f64>();
            assert!((fine_energy - coarse_energy).abs() < 1e-12 * fine_energy);
            for (i, &j) in fine.map.iter().enumerate() {
                assert_eq!(fine.cells[i].region, coarse.cells[j].region);
            }
        }
        a.multigrid = Some(mg);
        let v = [C::default(), C::new(1., 0.)];
        let s = a.solve(&a.rhs(&v), &Limits::new(10.).unwrap()).unwrap();
        assert!((a.currents(&s.x, &v)[1].re / 2.3 - 1.).abs() < 1e-8);
        assert!(s.fresh.passed());
    }
    #[test]
    fn layered_actual_conductivity_contrast_matches_integrated_series_resistance() {
        let (mut a, cells) = bar(128, 58e6, 0.02);
        a.multigrid = Some(Hierarchy::build(&a, cells, 16 << 20).unwrap());
        let voltage = [C::new(0., 0.), C::new(1., 0.)];
        let expected = 1. / (0.5 / 58e6 + 0.5 / 0.02);
        let s = a
            .solve(&a.rhs(&voltage), &Limits::new(10.).unwrap())
            .unwrap();
        for (i, x) in s.x.iter().enumerate() {
            let p = (i as f64 + 0.5) / 128.;
            let v = expected * (p.min(0.5) / 58e6 + (p - 0.5).max(0.) / 0.02);
            assert!((x.re - v).abs() < 1e-8);
        }
        let current = a.currents(&s.x, &voltage);
        assert!((current[0].re / expected + 1.).abs() < 1e-8);
        assert!((current[1].re / expected - 1.).abs() < 1e-8);
        assert!((a.energy(&s.x, &voltage).re / expected - 1.).abs() < 1e-8);
        assert!(s.fresh.passed());
    }
    #[test]
    fn manufactured_3d_affine_flux_has_independent_field_and_integral_energy() {
        let dims = [8usize, 6, 4];
        let h = dims.map(|n| 1. / n as f64);
        let n = dims.iter().product();
        let mut a = System::new(n);
        let mut cells = Vec::new();
        let mut v = Vec::new();
        let id = |x, y, z| (z * dims[1] + y) * dims[0] + x;
        let phi = |p: [f64; 3]| p[0] + 2. * p[1] - 0.5 * p[2];
        let gradient = [1., 2., -0.5];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let p = [x, y, z];
                    let i = id(x, y, z);
                    cells.push(Cell { x, y, z, region: 1 });
                    for axis in 0..3 {
                        let area = h[(axis + 1) % 3] * h[(axis + 2) % 3];
                        if p[axis] + 1 < dims[axis] {
                            let mut q = p;
                            q[axis] += 1;
                            a.edge(i, id(q[0], q[1], q[2]), C::new(1.7 * area / h[axis], 0.))
                                .unwrap();
                        }
                        for end in [0, dims[axis] - 1] {
                            if p[axis] == end {
                                let mut q = [
                                    (x as f64 + 0.5) * h[0],
                                    (y as f64 + 0.5) * h[1],
                                    (z as f64 + 0.5) * h[2],
                                ];
                                q[axis] = if end == 0 { 0. } else { 1. };
                                let t = v.len();
                                v.push(C::new(phi(q), 0.));
                                a.boundary(i, t, C::new(3.4 * area / h[axis], 0.)).unwrap();
                            }
                        }
                    }
                }
            }
        }
        a.multigrid = Some(Hierarchy::build(&a, cells.clone(), 16 << 20).unwrap());
        let s = a.solve(&a.rhs(&v), &Limits::new(10.).unwrap()).unwrap();
        for (i, c) in cells.iter().enumerate() {
            assert!(
                (s.x[i].re
                    - phi([
                        (c.x as f64 + 0.5) * h[0],
                        (c.y as f64 + 0.5) * h[1],
                        (c.z as f64 + 0.5) * h[2]
                    ]))
                .abs()
                    < 1e-9
            );
        }
        assert!(
            (a.energy(&s.x, &v).re / (1.7 * gradient.iter().map(|g| g * g).sum::<f64>()) - 1.)
                .abs()
                < 1e-10
        );
        assert!(s.fresh.passed());
    }
    #[test]
    fn independently_assembled_galerkin_and_vcycle_are_symmetric_positive() {
        let (mut a, cells) = bar(128, 3., 0.07);
        a.mass(31, C::new(0.13, 0.)).unwrap();
        let mg = Hierarchy::build(&a, cells.clone(), 16 << 20).unwrap();
        let fine = &mg.levels[0];
        let next = &mg.levels[1];
        let mut assembled = DMatrix::<f64>::zeros(128, 128);
        for i in 0..128 {
            assembled[(i, i)] = a.mass[i].re;
        }
        for e in &a.edges {
            assembled[(e.a, e.a)] += e.g.re;
            assembled[(e.b, e.b)] += e.g.re;
            assembled[(e.a, e.b)] -= e.g.re;
            assembled[(e.b, e.a)] -= e.g.re;
        }
        for e in &a.boundary {
            assembled[(e.cell, e.cell)] += e.g.re;
        }
        let mut independent = DMatrix::<f64>::zeros(next.cells.len(), next.cells.len());
        for i in 0..128 {
            for j in 0..128 {
                independent[(fine.map[i], fine.map[j])] += assembled[(i, j)];
            }
        }
        let coarse = next.graph.dense();
        assert!((&independent - &coarse).norm() < 1e-10);
        let r = (0..128)
            .map(|i| C::new(((i * 17 % 29) as f64 - 14.) / 15., 0.))
            .collect::<Vec<_>>();
        let s = (0..128)
            .map(|i| C::new(((i * 11 % 31) as f64 - 15.) / 17., 0.))
            .collect::<Vec<_>>();
        let mr = mg.apply(&r).unwrap();
        let ms = mg.apply(&s).unwrap();
        let dot = |a: &[C], b: &[C]| a.iter().zip(b).map(|(a, b)| a.re * b.re).sum::<f64>();
        assert!(dot(&r, &mr) > 0. && dot(&s, &ms) > 0.);
        let lhs = dot(&r, &ms);
        let rhs = dot(&s, &mr);
        assert!((lhs - rhs).abs() < 1e-10 * lhs.abs().max(rhs.abs()).max(1.));
        let neg = r.iter().map(|x| -x).collect::<Vec<_>>();
        let mneg = mg.apply(&neg).unwrap();
        assert!(mr.iter().zip(mneg).all(|(a, b)| (*a + b).norm() < 1e-12));
        // Independent edge-energy equality includes the unchanged mass term.
        let x = (0..128).map(|i| (i as f64 / 13.).sin()).collect::<Vec<_>>();
        let dense_energy = (0..128)
            .map(|i| x[i] * (0..128).map(|j| assembled[(i, j)] * x[j]).sum::<f64>())
            .sum::<f64>();
        let energy =
            a.energy(
                &x.iter().map(|x| C::new(*x, 0.)).collect::<Vec<_>>(),
                &[C::default(); 2],
            )
            .re + 0.13 * x[31] * x[31];
        assert!((energy - dense_energy).abs() < 1e-10 * energy);
    }
    #[test]
    fn hierarchy_refuses_complex_gauge_bad_geometry_and_memory() {
        let (a, cells) = bar(128, 1., 1.);
        assert!(Hierarchy::build(&a, cells.clone(), 1).is_err());
        let mut duplicate = cells.clone();
        duplicate[1] = duplicate[0];
        assert!(Hierarchy::build(&a, duplicate, 16 << 20).is_err());
        let mut wrong = cells.clone();
        wrong[1].x = 99;
        assert!(Hierarchy::build(&a, wrong, 16 << 20).is_err());
        let mut wrong = cells.clone();
        wrong[1].region = 0;
        assert!(Hierarchy::build(&a, wrong, 16 << 20).is_err());
        let mut complex = a.clone();
        complex.mass(0, C::new(0., 1.)).unwrap();
        assert!(Hierarchy::build(&complex, cells.clone(), 16 << 20).is_err());
        let mut gauge = a.clone();
        gauge.boundary.clear();
        assert!(Hierarchy::build(&gauge, cells.clone(), 16 << 20).is_err());
        let gauge = a.pin_zero(0).unwrap();
        assert!(Hierarchy::build(&gauge, cells.clone(), 16 << 20).is_err());
        let mg = Hierarchy::build(&a, cells, 16 << 20).unwrap();
        assert!(mg.apply(&[C::default()]).is_err());
        assert!(mg.apply(&vec![C::new(0., 1.); 128]).is_err());
    }
    #[test]
    fn hierarchy_progress_deadline_and_physical_diagonal_guards_fail_closed() {
        let (a, cells) = bar(128, 1., 1.);
        let mut bad = a.clone();
        bad.diagonal[5].re *= 2.;
        assert!(Hierarchy::build(&bad, cells.clone(), 16 << 20).is_err());
        let mut duplicate = a.clone();
        duplicate.edge(0, 1, C::new(1., 0.)).unwrap();
        assert!(Hierarchy::build(&duplicate, cells.clone(), 16 << 20).is_err());
        assert!(
            Hierarchy::build_checked(&a, cells, 16 << 20, || Err(
                "injected source deadline".into()
            ))
            .is_err()
        );
        let mut sparse = System::new(97);
        let cells = (0..97)
            .map(|x| Cell {
                x: 4 * x,
                y: 0,
                z: 0,
                region: 1,
            })
            .collect();
        for i in 0..97 {
            sparse.mass(i, C::new(1., 0.)).unwrap();
        }
        assert!(Hierarchy::build(&sparse, cells, 16 << 20).is_err());
    }
    #[test]
    fn raw_hierarchy_retention_is_required_before_iteration() {
        let (mut a, cells) = bar(128, 1., 0.3);
        a.multigrid = Some(Hierarchy::build(&a, cells, 16 << 20).unwrap());
        let root = std::env::temp_dir().join(format!("pcb-mg-artifact-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("small");
        let limits = Limits::new(10.)
            .unwrap()
            .diagnostics(&path, &json!({"small_operator":true}), 8192)
            .unwrap();
        assert!(
            a.solve(&a.rhs(&[C::default(), C::new(1., 0.)]), &limits)
                .is_err()
        );
        assert!(!path.join("solve0-rhs.c64").exists());
        std::fs::remove_dir_all(root).unwrap();
    }
}
