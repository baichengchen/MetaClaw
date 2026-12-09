//! Exact original box-edge incidence, aperture weights and galvanic admission.
use super::{Metal, Result};
use crate::Layout;
use std::collections::{BTreeMap, BTreeSet};
pub(super) type Edge = [usize; 4];
#[derive(Clone)]
pub(super) struct Incidence {
    pub selected_edges: BTreeSet<Edge>,
    /// Edges of finite-conductivity solids: conducting for galvanic admission,
    /// never PEC states.
    pub finite_edges: BTreeSet<Edge>,
    pub source: Vec<Edge>,
    pub weights: Vec<f64>,
    pub aperture: [f64; 6],
    pub design_edges: usize,
    pub protected: Vec<String>,
    pub line: [[f64; 3]; 2],
    pub terminals: [BTreeMap<String, BTreeSet<Edge>>; 2],
    pub terminal_nodes: [BTreeSet<[usize; 3]>; 2],
    pub galvanic_walls: [Option<usize>; 6],
}
pub(super) fn node(axis: &[f64], x: f64) -> Result<usize> {
    let ids: Vec<_> = axis
        .iter()
        .enumerate()
        .filter(|(_, v)| (**v - x).abs() <= 1e-12)
        .map(|(i, _)| i)
        .collect();
    if ids.len() != 1 {
        return Err("physical boundary must match exactly one grid node".into());
    }
    Ok(ids[0])
}
pub(super) fn edges(axes: &[Vec<f64>; 3], b: [f64; 6]) -> Result<BTreeSet<Edge>> {
    let mut limits = [[0; 2]; 3];
    for a in 0..3 {
        limits[a] = [node(&axes[a], b[2 * a])?, node(&axes[a], b[2 * a + 1])?];
    }
    let mut out = BTreeSet::new();
    for c in 0..3 {
        if limits[c][0] == limits[c][1] {
            continue;
        }
        for x in limits[0][0]..limits[0][1] + usize::from(c != 0) {
            for y in limits[1][0]..limits[1][1] + usize::from(c != 1) {
                for z in limits[2][0]..limits[2][1] + usize::from(c != 2) {
                    out.insert([c, x, y, z]);
                }
            }
        }
    }
    if out.is_empty() {
        return Err("conductor/aperture has no whole Yee edges".into());
    }
    Ok(out)
}
pub(super) fn index(l: &Layout, e: Edge) -> Result<usize> {
    l.electric_index(e[0], [e[1] as i32, e[2] as i32, e[3] as i32])
        .ok_or_else(|| "edge outside native storage".into())
}
pub(super) fn wall_edges(axes: &[Vec<f64>; 3], b: [f64; 6], pmc: [bool; 6]) -> Result<BTreeSet<Edge>> {
    let layout = Layout::new(axes.each_ref().map(|a| a.len() - 1)).map_err(super::mapped)?;
    let walls = crate::boundary::BoundaryWalls { pmc };
    Ok(edges(axes, b)?.into_iter().filter(|e| {
        layout.electric_index(e[0], [e[1] as i32, e[2] as i32, e[3] as i32])
            .is_some_and(|i| !walls.excludes_e(&layout, i))
    }).collect())
}
pub(super) fn ends(e: Edge) -> ([usize; 3], [usize; 3]) {
    let a = [e[1], e[2], e[3]];
    let mut b = a;
    b[e[0]] += 1;
    (a, b)
}

/// Passive geometry has no source aperture or synthetic terminal. Its empty
/// source/terminal collections make that distinction explicit to consumers.
pub(super) fn passive(
    axes: &[Vec<f64>; 3],
    metals: &[Metal],
    chosen: &BTreeSet<String>,
    layers: [[usize; 2]; 3],
    finite: &[(String, [f64; 6])],
) -> Result<Incidence> {
    let mut fixed = BTreeSet::new();
    let mut selected = BTreeSet::new();
    let mut design = BTreeSet::new();
    for metal in metals {
        let edge = edges(axes, metal.bounds)?;
        if metal.fixed {
            fixed.extend(&edge);
            selected.extend(&edge);
        } else {
            design.extend(&edge);
            if chosen.contains(&metal.id) { selected.extend(&edge); }
        }
    }
    let design_edges = design.difference(&fixed).count();
    let mut finite_edges = BTreeSet::new();
    for (_, bounds) in finite { finite_edges.extend(edges(axes, *bounds)?); }
    for edge in fixed.iter().chain(&design).chain(&finite_edges) {
        if (0..3).any(|a| !(layers[a][0] < edge[a+1]
            && edge[a+1] < axes[a].len()-1-layers[a][1]-1)) {
            return Err("Passive conductor enters PML exclusion or outer boundary".into());
        }
    }
    Ok(Incidence {
        selected_edges: selected,
        finite_edges,
        source: Vec::new(),
        weights: Vec::new(),
        // These legacy geometry fields are not interpreted with an empty source.
        aperture: [0.; 6],
        line: [[0.; 3]; 2],
        design_edges,
        protected: Vec::new(),
        terminals: std::array::from_fn(|_| BTreeMap::new()),
        terminal_nodes: std::array::from_fn(|_| BTreeSet::new()),
        galvanic_walls: [None; 6],
    })
}

pub(super) fn check_connections(
    selected: &BTreeSet<Edge>,
    nodes: &[BTreeSet<[usize; 3]>; 2],
) -> Result<()> {
    check_connections_with_walls(selected, nodes, &[None; 6])
}
pub(super) fn check_connections_with_walls(
    selected: &BTreeSet<Edge>,
    nodes: &[BTreeSet<[usize; 3]>; 2],
    walls: &[Option<usize>; 6],
) -> Result<()> {
    let mut graph: BTreeMap<[usize; 3], Vec<[usize; 3]>> = BTreeMap::new();
    for &e in selected {
        let (a, b) = ends(e);
        graph.entry(a).or_default().push(b);
        graph.entry(b).or_default().push(a);
    }
    // All points on a PEC exterior belong to one ideal conductor even though
    // that plane has no stored tangential E unknowns. A topology-only virtual
    // node represents it; it never enters a field array or coefficient.
    for (face, coordinate) in walls.iter().enumerate() {
        if let Some(coordinate) = coordinate {
            let axis = face / 2;
            let mut contacts: BTreeSet<_> = graph.keys().copied().filter(|p| p[0] != usize::MAX && p[axis] == *coordinate).collect();
            contacts.extend(nodes.iter().flatten().copied().filter(|p| p[axis] == *coordinate));
            let wall = [usize::MAX, face, 0];
            for point in contacts {
                graph.entry(point).or_default().push(wall);
                graph.entry(wall).or_default().push(point);
            }
        }
    }
    for first in 0..6 {
        for second in first + 1..6 {
            if walls[first].is_some() && walls[second].is_some() && first / 2 != second / 2 {
                let a = [usize::MAX, first, 0];
                let b = [usize::MAX, second, 0];
                graph.entry(a).or_default().push(b);
                graph.entry(b).or_default().push(a);
            }
        }
    }
    let mut seen = nodes[0].clone();
    let mut pending: Vec<_> = seen.iter().copied().collect();
    while let Some(a) = pending.pop() {
        if let Some(next) = graph.get(&a) {
            for &b in next {
                if seen.insert(b) {
                    pending.push(b);
                }
            }
        }
    }
    if !nodes[1].is_disjoint(&seen) {
        return Err("candidate galvanically shorts port terminals".into());
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
pub(super) fn lower(
    axes: &[Vec<f64>; 3],
    metals: &[Metal],
    chosen: &BTreeSet<String>,
    aperture: [f64; 6],
    line: [[f64; 3]; 2],
    terminals: [Vec<String>; 2],
    layers: [[usize; 2]; 3],
    pmc: [bool; 6],
    pec: [bool; 6],
    finite: &[(String, [f64; 6])],
) -> Result<Incidence> {
    let direction = (0..3)
        .filter(|&a| line[0][a] != line[1][a])
        .collect::<Vec<_>>();
    if direction.len() != 1 {
        return Err("axis-aligned nonzero integration line required".into());
    }
    let d = direction[0];
    if line[0][d].min(line[1][d]) != aperture[2 * d]
        || line[0][d].max(line[1][d]) != aperture[2 * d + 1]
    {
        return Err("integration line must span the complete aperture".into());
    }
    let source: Vec<_> = wall_edges(axes, aperture, pmc)?
        .into_iter()
        .filter(|e| e[0] == d)
        .collect();
    if source.is_empty() {
        return Err("empty port source".into());
    }
    let mut fixed = BTreeSet::new();
    let mut per_metal = BTreeMap::new();
    for m in metals {
        let e = wall_edges(axes, m.bounds, pmc)?;
        if m.fixed {
            fixed.extend(&e);
        }
        per_metal.insert(m.id.clone(), e);
    }
    // Finite-conductivity solids conduct: they short an aperture and bridge
    // terminals like fixed PEC, but are not PEC states.
    let mut finite_edges = BTreeSet::new();
    let mut finite_named = BTreeMap::new();
    for (id, b) in finite {
        let e = wall_edges(axes, *b, pmc)?;
        finite_edges.extend(&e);
        finite_named.insert(id.clone(), e);
    }
    if source
        .iter()
        .any(|e| fixed.contains(e) || finite_edges.contains(e))
    {
        return Err("fixed PEC shorts aperture".into());
    }
    let mut protected = Vec::new();
    let mut selected = fixed.clone();
    let mut design: BTreeSet<_> = source.iter().copied().collect();
    for m in metals.iter().filter(|m| !m.fixed) {
        let e = &per_metal[&m.id];
        if source.iter().any(|s| e.contains(s)) {
            protected.push(m.id.clone());
        }
        design.extend(e.difference(&fixed));
        if chosen.contains(&m.id) {
            selected.extend(e);
        }
    }
    if protected.iter().any(|s| chosen.contains(s)) {
        return Err("candidate overlaps protected aperture".into());
    }
    for e in design.iter().chain(&fixed).chain(&finite_edges) {
        if (0..3).any(|a| {
            (layers[a][0] > 0 && e[a + 1] <= layers[a][0])
                || (layers[a][1] > 0 && e[a + 1] >= axes[a].len() - 1 - layers[a][1] - 1)
        })
        {
            return Err("conductor/source enters PML exclusion or outer boundary".into());
        }
    }
    let mut nodes: [BTreeSet<[usize; 3]>; 2] = core::array::from_fn(|_| BTreeSet::new());
    for side in 0..2 {
        for id in &terminals[side] {
            let bounds = metals.iter().find(|m| m.id == *id).map(|m| m.bounds)
                .or_else(|| finite.iter().find(|(name, _)| name == id).map(|(_, b)| *b))
                .ok_or("terminal conductor has no edges")?;
            for e in edges(axes, bounds)? {
                let (a, b) = ends(e);
                nodes[side].extend([a, b]);
            }
        }
    }
    let galvanic_walls = core::array::from_fn(|face| pec[face].then_some(
        if face % 2 == 0 { 0 } else { axes[face / 2].len() - 1 }
    ));
    check_connections_with_walls(&selected.union(&finite_edges).copied().collect(), &nodes, &galvanic_walls)?;
    let sign = if line[1][d] > line[0][d] { 1. } else { -1. };
    let transverse: Vec<_> = (0..3).filter(|&a| a != d).collect();
    let mut columns = BTreeMap::new();
    for e in &source {
        let key = [e[transverse[0] + 1], e[transverse[1] + 1]];
        let mut area = 1.;
        for &a in &transverse {
            let i = e[a + 1];
            let mut lo = (axes[a][i - 1] + axes[a][i]) / 2.;
            let mut hi = (axes[a][i] + axes[a][i + 1]) / 2.;
            if aperture[2 * a] != aperture[2 * a + 1] {
                lo = lo.max(aperture[2 * a]);
                hi = hi.min(aperture[2 * a + 1]);
            }
            area *= hi - lo;
        }
        columns.insert(key, area);
    }
    let total: f64 = columns.values().sum();
    if !total.is_finite() || total <= 0. {
        return Err("invalid aperture area".into());
    }
    let weights = source
        .iter()
        .map(|e| {
            let key = [e[transverse[0] + 1], e[transverse[1] + 1]];
            sign * (columns[&key] / total) * (axes[d][e[d + 1] + 1] - axes[d][e[d + 1]])
        })
        .collect();
    Ok(Incidence {
        selected_edges: selected,
        finite_edges,
        source,
        weights,
        aperture,
        design_edges: design.len(),
        protected,
        line,
        terminal_nodes: nodes,
        galvanic_walls,
        terminals: terminals.map(|ids| {
            ids.into_iter()
                .map(|id| {
                    let e = per_metal.get(&id).or_else(|| finite_named.get(&id));
                    (id, e.cloned().unwrap_or_default())
                })
                .collect()
        }),
    })
}
