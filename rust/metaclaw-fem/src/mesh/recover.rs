//! Constrained boundary recovery and seeded classification for tetrahedral meshes.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use super::delaunay3d::{Delaunay3, Delaunay3Builder};
use super::plc::{Plc, validate_plc};
use super::predicates::{orient2d, orient3d};
use super::{TET_EDGES, TET_FACES, TRI_EDGES, TetMesh};
use crate::{FemError, NONE, Point2, Point3, Result, par};

type Edge = [u32; 2];
type Face = [u32; 3];
type Cell = [u32; 4];

/// Limits and parallelism for PLC recovery.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecoverOptions {
    /// Maximum number of Steiner points as a multiple of the PLC point count.
    pub max_steiner_factor: f64,
    /// Worker count for PLC validation and seed classification.
    pub threads: usize,
}

impl Default for RecoverOptions {
    fn default() -> Self {
        Self {
            max_steiner_factor: 4.0,
            threads: 1,
        }
    }
}

/// Counts recorded during PLC recovery and region classification.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecoverStats {
    /// Number of PLC input points before recovery.
    pub input_points: usize,
    /// Points inserted to recover PLC segments.
    pub steiner_on_segments: usize,
    /// Points inserted in facets after facet cavity recovery stalls.
    pub steiner_on_facets: usize,
    /// Points inserted in the interior of the PLC.
    pub steiner_interior: usize,
    /// Number of successful bistellar flips.
    pub flips: usize,
    /// Number of tetrahedra retained in the output.
    pub tets: usize,
    /// Number of retained tetrahedra per PLC region ID.
    pub regions: Vec<usize>,
}

fn key<const N: usize>(mut vertices: [u32; N]) -> [u32; N] {
    vertices.sort_unstable();
    vertices
}

fn cell_faces(tet: Cell) -> impl Iterator<Item = Face> {
    TET_FACES.map(|face| key(face.map(|i| tet[i]))).into_iter()
}

fn cell_edges(tet: Cell) -> impl Iterator<Item = Edge> {
    TET_EDGES.map(|edge| key(edge.map(|i| tet[i]))).into_iter()
}

fn triangle_edges(tri: Face) -> impl Iterator<Item = Edge> {
    TRI_EDGES.map(|edge| key(edge.map(|i| tri[i]))).into_iter()
}

fn geometry(message: impl Into<String>) -> FemError {
    FemError::Geometry(message.into())
}

#[derive(Default)]
struct MeshIndex {
    cells: BTreeMap<usize, (Cell, [usize; 4])>,
    edges: BTreeMap<Edge, Vec<usize>>,
    faces: BTreeMap<Face, Vec<usize>>,
}

impl MeshIndex {
    fn new(builder: &Delaunay3Builder) -> Self {
        let mut index = Self::default();
        for (slot, vertices, neighbors) in builder.recovery_cells() {
            index.add_cell(slot, vertices, neighbors);
        }
        index
    }

    fn add_cell(&mut self, slot: usize, tet: Cell, neighbors: [usize; 4]) {
        if tet[3] == NONE {
            return;
        }
        self.cells.insert(slot, (tet, neighbors));
        for edge in cell_edges(tet) {
            add_incidence(&mut self.edges, edge, slot);
        }
        for face in cell_faces(tet) {
            add_incidence(&mut self.faces, face, slot);
        }
    }

    fn apply_insertion(&mut self, builder: &Delaunay3Builder) {
        let (removed, inserted) = builder.recovery_insertion();
        for &slot in removed {
            let Some((tet, _)) = self.cells.remove(&slot) else {
                continue;
            };
            for edge in cell_edges(tet) {
                remove_incidence(&mut self.edges, edge, slot);
            }
            for face in cell_faces(tet) {
                remove_incidence(&mut self.faces, face, slot);
            }
        }
        for &slot in inserted {
            let Some((tet, adjacent)) = builder.recovery_cell(slot) else {
                continue;
            };
            self.add_cell(slot, tet, adjacent);
            for next in adjacent {
                if let Some((_, row)) = self.cells.get_mut(&next)
                    && let Some((_, neighbors)) = builder.recovery_cell(next)
                {
                    *row = neighbors;
                }
            }
        }
    }

    fn preserves_constraints(
        &self,
        removed: &BTreeSet<usize>,
        replacement: &[Cell],
        edges: &BTreeSet<Edge>,
        faces: &BTreeMap<Face, u32>,
    ) -> bool {
        let new_edges: BTreeSet<_> = replacement.iter().copied().flat_map(cell_edges).collect();
        let new_faces: BTreeSet<_> = replacement.iter().copied().flat_map(cell_faces).collect();
        removed.iter().all(|slot| {
            let Some(&(tet, _)) = self.cells.get(slot) else {
                return true;
            };
            cell_edges(tet).all(|edge| {
                !edges.contains(&edge)
                    || new_edges.contains(&edge)
                    || self.edges[&edge].iter().any(|s| !removed.contains(s))
            }) && cell_faces(tet).all(|face| {
                !faces.contains_key(&face)
                    || new_faces.contains(&face)
                    || self.faces[&face].iter().any(|s| !removed.contains(s))
            })
        })
    }
}

fn add_incidence<const N: usize>(
    map: &mut BTreeMap<[u32; N], Vec<usize>>,
    simplex: [u32; N],
    cell: usize,
) {
    let cells = map.entry(simplex).or_default();
    let i = cells.binary_search(&cell).unwrap_or_else(|i| i);
    cells.insert(i, cell);
}

fn remove_incidence<const N: usize>(
    map: &mut BTreeMap<[u32; N], Vec<usize>>,
    simplex: [u32; N],
    cell: usize,
) {
    if let Some(cells) = map.get_mut(&simplex)
        && let Ok(i) = cells.binary_search(&cell)
    {
        cells.remove(i);
        if cells.is_empty() {
            map.remove(&simplex);
        }
    }
}

fn side([a, b, c]: [Point3; 3], p: Point3) -> i8 {
    let sign = orient3d(a, b, c, p);
    i8::from(sign > 0.0) - i8::from(sign < 0.0)
}

fn project(p: Point3, axis: usize) -> Point2 {
    [p[(axis + 1) % 3], p[(axis + 2) % 3]]
}

fn agrees(signs: [f64; 3], strict: bool) -> bool {
    let same = signs.iter().all(|&s| s >= 0.0) || signs.iter().all(|&s| s <= 0.0);
    same && (!strict || !signs.contains(&0.0))
}

fn crosses_triangle(p: Point3, q: Point3, [a, b, c]: [Point3; 3], strict: bool) -> bool {
    if side([a, b, c], p) * side([a, b, c], q) != -1 {
        return false;
    }
    agrees(
        [
            orient3d(p, q, a, b),
            orient3d(p, q, b, c),
            orient3d(p, q, c, a),
        ],
        strict,
    )
}

fn on_line(a: Point3, b: Point3, p: Point3) -> bool {
    (0..3).all(|axis| orient2d(project(a, axis), project(b, axis), project(p, axis)) == 0.0)
}

fn in_box(a: Point3, b: Point3, p: Point3) -> bool {
    (0..3).all(|axis| p[axis] >= a[axis].min(b[axis]) && p[axis] <= a[axis].max(b[axis]))
}

fn within_line_rounding(a: Point3, b: Point3, p: Point3) -> bool {
    // Bound the line test using the box formed by four adjacent floating-point
    // values in each direction. In each projection the extremes of the
    // orientation occur at corners. Use the actual original segment line.
    (0..3).all(|axis| {
        let [a, b, p] = [a, b, p].map(|v| project(v, axis));
        let lo = p.map(|mut x| {
            for _ in 0..4 {
                x = x.next_down().max(-f64::MAX);
            }
            x
        });
        let hi = p.map(|mut x| {
            for _ in 0..4 {
                x = x.next_up().min(f64::MAX);
            }
            x
        });
        let signs = [
            orient2d(a, b, lo),
            orient2d(a, b, hi),
            orient2d(a, b, [lo[0], hi[1]]),
            orient2d(a, b, [hi[0], lo[1]]),
        ];
        signs.iter().any(|&s| s <= 0.0) && signs.iter().any(|&s| s >= 0.0)
    })
}

fn lerp(a: Point3, b: Point3, t: f64) -> Point3 {
    std::array::from_fn(|axis| {
        if a[axis] == b[axis] {
            a[axis]
        } else if (b[axis] - a[axis]).is_finite() {
            (b[axis] - a[axis]).mul_add(t, a[axis])
        } else {
            a[axis] * (1.0 - t) + b[axis] * t
        }
    })
}

fn distance(a: Point3, b: Point3) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
}

fn acute(a: Point3, b: Point3, c: Point3) -> bool {
    // Exact dot-product sign via the established in-sphere predicate is not
    // invariant under a rounded reflection. Compute the dot in exact dyadics.
    let terms = [a, b, c].map(|point| point.map(dyadic));
    let exponent = terms
        .iter()
        .flatten()
        .map(|&(_, exp)| exp)
        .min()
        .unwrap_or(0);
    let [a, b, c] = terms.map(|point| {
        point.map(|(significand, exp)| num_bigint::BigInt::from(significand) << (exp - exponent))
    });
    a.iter()
        .zip(b.iter().zip(&c))
        .map(|(a, (b, c))| (b - a) * (c - a))
        .sum::<num_bigint::BigInt>()
        .sign()
        == num_bigint::Sign::Plus
}

fn dyadic(x: f64) -> (i64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1 << 52) - 1);
    let significand = (fraction | (u64::from(exp != 0) << 52)) as i64;
    let signed = if x.is_sign_negative() {
        -significand
    } else {
        significand
    };
    (signed, exp.max(1) - 1075)
}

struct Segments {
    chains: BTreeMap<Edge, Vec<u32>>,
    incident: Vec<Vec<u32>>,
}

impl Segments {
    fn new(plc: &Plc) -> Self {
        let input_edges: BTreeSet<_> = plc
            .facet_tris
            .iter()
            .copied()
            .flat_map(triangle_edges)
            .collect();
        let mut incident = vec![Vec::new(); plc.points.len()];
        let mut chains = BTreeMap::new();
        for edge @ [a, b] in input_edges {
            incident[a as usize].push(b);
            incident[b as usize].push(a);
            let [p, q] = edge.map(|v| plc.points[v as usize]);
            let axis = (0..3).find(|&i| p[i] != q[i]).unwrap_or(0);
            let mut chain = vec![a, b];
            for (id, &r) in plc.points.iter().enumerate() {
                if id != a as usize && id != b as usize && in_box(p, q, r) && on_line(p, q, r) {
                    chain.push(id as u32);
                }
            }
            chain.sort_unstable_by(|&a, &b| {
                let cmp = plc.points[a as usize][axis].total_cmp(&plc.points[b as usize][axis]);
                if p[axis] < q[axis] {
                    cmp
                } else {
                    cmp.reverse()
                }
            });
            chains.insert(edge, chain);
        }
        Self { chains, incident }
    }

    fn edges(&self) -> BTreeSet<Edge> {
        self.chains
            .values()
            .flat_map(|chain| chain.windows(2).map(|s| key([s[0], s[1]])))
            .collect()
    }

    fn missing(&self, index: &MeshIndex, deferred: &BTreeSet<Edge>) -> Option<(Edge, usize)> {
        self.chains.iter().find_map(|(&edge, chain)| {
            chain
                .windows(2)
                .position(|s| {
                    let edge = key([s[0], s[1]]);
                    !index.edges.contains_key(&edge) && !deferred.contains(&edge)
                })
                .map(|i| (edge, i))
        })
    }

    fn candidate(&self, points: &[Point3], parent: Edge, child: Edge) -> Point3 {
        let [a, b] = child.map(|v| points[v as usize]);
        let mid = std::array::from_fn(|i| a[i].midpoint(b[i]));
        // Prefer the exact midpoint if representable. For an acute input
        // corner, also try the protecting sphere when the midpoint rounds
        // off the parent line.
        let [p, q] = parent.map(|v| points[v as usize]);
        if mid != a && mid != b && on_line(p, q, mid) {
            return mid;
        }
        for (endpoint, other) in [(child[0], child[1]), (child[1], child[0])] {
            let Some(neighbors) = self.incident.get(endpoint as usize) else {
                continue;
            };
            let [v, w] = [endpoint, other].map(|i| points[i as usize]);
            let radius = 0.5
                * neighbors
                    .iter()
                    .map(|&id| distance(v, points[id as usize]))
                    .fold(f64::INFINITY, f64::min);
            let t = radius / distance(v, w);
            if t > 0.0
                && t < 0.5
                && neighbors
                    .iter()
                    .any(|&id| !parent.contains(&id) && acute(v, w, points[id as usize]))
            {
                let candidate = lerp(v, w, t);
                if on_line(p, q, candidate) && candidate != v && candidate != w {
                    return candidate;
                }
            }
        }
        for t in [0.25, 0.75] {
            let candidate = lerp(a, b, t);
            if candidate != a && candidate != b && on_line(p, q, candidate) {
                return candidate;
            }
        }
        exact_segment_split(a, b).unwrap_or(mid)
    }
}

struct Recovery<'a> {
    plc: &'a Plc,
    builder: Delaunay3Builder,
    index: MeshIndex,
    segments: Segments,
    protected_edges: BTreeSet<Edge>,
    constrained: BTreeMap<Face, u32>,
    stats: RecoverStats,
    limit: f64,
}

impl Recovery<'_> {
    fn check_budget(&self) -> Result<()> {
        let attempted = self.builder.num_points() - self.stats.input_points + 1;
        if attempted as f64 > self.limit {
            return Err(FemError::Refused(format!(
                "Steiner limit exceeded: {attempted} requested, {} allowed for {} PLC points ({} segment, {} facet, {} interior inserted)",
                self.limit.floor(),
                self.stats.input_points,
                self.stats.steiner_on_segments,
                self.stats.steiner_on_facets,
                self.stats.steiner_interior
            )));
        }
        Ok(())
    }

    fn recover_segments(&mut self) -> Result<()> {
        if self.try_polygon_diagonals()? {
            return Ok(());
        }
        let mut deferred = BTreeSet::new();
        while let Some((edge, i)) = self.segments.missing(&self.index, &deferred) {
            let chain = &self.segments.chains[&edge];
            let child = [chain[i], chain[i + 1]];
            let points = self.builder.points();
            let [a, b] = child.map(|v| points[v as usize]);
            let [p, q] = edge.map(|v| points[v as usize]);
            let split = self.segments.candidate(points, edge, child);
            if split == a || split == b || !split.iter().all(|c| c.is_finite()) {
                return Err(geometry(format!(
                    "no representable interior split for segment {child:?}"
                )));
            }
            if !within_line_rounding(p, q, split) {
                return Err(geometry(format!(
                    "Steiner point {split:?} leaves segment {edge:?} by more than four ulps"
                )));
            }
            // A rounded point off a segment line cannot partition both exact
            // incident facets. Recover that edge in situ after Delaunay splitting.
            if !on_line(p, q, split) {
                deferred.insert(key(child));
                continue;
            }
            self.check_budget()?;
            let id = self.builder.insert(split)?;
            if !within_line_rounding(p, q, self.builder.points()[id as usize]) {
                return Err(geometry(format!(
                    "inserted point {id} leaves segment {edge:?} by more than four ulps"
                )));
            }
            self.segments
                .chains
                .get_mut(&edge)
                .ok_or_else(|| geometry("missing PLC segment chain"))?
                .insert(i + 1, id);
            self.stats.steiner_on_segments += 1;
            self.index.apply_insertion(&self.builder);
        }
        self.protected_edges = self.segments.edges();
        let remaining = self
            .protected_edges
            .iter()
            .copied()
            .filter(|edge| !self.index.edges.contains_key(edge))
            .collect();
        self.recover_unsplittable_segments(remaining)
    }

    fn try_polygon_diagonals(&mut self) -> Result<bool> {
        let edges = self.segments.edges();
        let missing: BTreeSet<_> = edges
            .iter()
            .copied()
            .filter(|edge| !self.index.edges.contains_key(edge))
            .collect();
        if missing.is_empty() {
            self.protected_edges = edges;
            return Ok(true);
        }

        let mut owners = BTreeMap::new();
        for (&tri, &polygon) in self.plc.facet_tris.iter().zip(&self.plc.facet_polygon) {
            for parent in triangle_edges(tri) {
                for pair in self.segments.chains[&parent].windows(2) {
                    let edge = key([pair[0], pair[1]]);
                    if missing.contains(&edge) {
                        let (group, count) = owners.entry(edge).or_insert((polygon, 0));
                        if *group != polygon || *count == 2 {
                            return Ok(false);
                        }
                        *count += 1;
                    }
                }
            }
        }
        if owners.len() != missing.len() || owners.values().any(|&(_, count)| count != 2) {
            return Ok(false);
        }

        // A planar polygon's triangulation can often be installed as one
        // cavity patch. Try this before splitting its internal diagonals,
        // since splits near closely spaced parallel planes can destroy other
        // diagonals. Roll back a partial trial before resuming Delaunay splits.
        let original = self.builder.recovery_snapshot();
        let flips = self.stats.flips;
        self.protected_edges = edges;
        match self.recover_unsplittable_segments(missing) {
            Ok(()) => Ok(true),
            Err(FemError::Geometry(_)) => {
                self.builder = original;
                self.index = MeshIndex::new(&self.builder);
                self.protected_edges.clear();
                self.stats.flips = flips;
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }
}

/// Recover the PLC boundary and interfaces, fill regions from their seeds,
/// remove holes and unseeded cells, and return a positively oriented mesh.
pub fn recover_plc(plc: &Plc, opts: &RecoverOptions) -> Result<(TetMesh, RecoverStats)> {
    if !opts.max_steiner_factor.is_finite() || opts.max_steiner_factor < 0.0 {
        return Err(FemError::Invalid(
            "Steiner factor must be finite and nonnegative".into(),
        ));
    }
    par::with_threads(opts.threads, || validate_plc(plc))??;
    if plc.points.is_empty()
        && plc.facet_tris.is_empty()
        && plc.region_seeds.is_empty()
        && plc.holes.is_empty()
    {
        return Ok((
            TetMesh {
                region_names: plc.region_names.clone(),
                boundary_names: plc.boundary_names.clone(),
                ..TetMesh::default()
            },
            RecoverStats {
                regions: vec![0; plc.region_names.len()],
                ..RecoverStats::default()
            },
        ));
    }
    let mut builder = Delaunay3Builder::new();
    builder.insert_all(&plc.points)?;
    let mut recovery = Recovery {
        plc,
        index: MeshIndex::new(&builder),
        builder,
        segments: Segments::new(plc),
        protected_edges: BTreeSet::new(),
        constrained: BTreeMap::new(),
        stats: RecoverStats {
            input_points: plc.points.len(),
            regions: vec![0; plc.region_names.len()],
            ..RecoverStats::default()
        },
        limit: opts.max_steiner_factor * plc.points.len() as f64,
    };
    recovery.recover_segments()?;
    recovery.recover_facets()?;
    let mesh = recovery.builder.finish()?;
    let classified =
        par::with_threads(opts.threads, || classify(plc, &mesh, &recovery.constrained))??;
    emit_mesh(
        plc,
        mesh,
        &recovery.constrained,
        &classified,
        recovery.stats,
    )
}

#[derive(Clone, Copy)]
enum Seed {
    Region(u32),
    Hole,
}

fn locate_seed(mesh: &Delaunay3, point: Point3) -> Result<usize> {
    for (i, tet) in mesh.tets.iter().enumerate() {
        let vertices = tet.map(|v| mesh.points[v as usize]);
        let signs: [i8; 4] = std::array::from_fn(|j| {
            let mut v = vertices;
            v[j] = point;
            side([v[0], v[1], v[2]], v[3])
        });
        if signs.iter().all(|&s| s >= 0) {
            // PLC validation has already excluded seeds on constrained faces.
            // Any incident tetrahedron belongs to the same flood component.
            return Ok(i);
        }
    }
    Err(geometry("region seed outside the PLC"))
}

fn classify(plc: &Plc, mesh: &Delaunay3, faces: &BTreeMap<Face, u32>) -> Result<Vec<Option<Seed>>> {
    let seeds: Vec<_> = plc
        .region_seeds
        .iter()
        .map(|&(p, r)| (p, Seed::Region(r)))
        .chain(plc.holes.iter().map(|&p| (p, Seed::Hole)))
        .collect();
    let located = par::map_chunks(seeds.len(), 1, |range| {
        range
            .map(|i| Ok((locate_seed(mesh, seeds[i].0)?, i)))
            .collect::<Result<Vec<_>>>()
    });
    let mut reached = vec![None; mesh.tets.len()];
    let mut stack = Vec::new();
    for batch in located {
        for (start, owner) in batch? {
            stack.push(start);
            while let Some(t) = stack.pop() {
                match reached[t] {
                    Some(other) if other != owner => {
                        return Err(geometry("region seeds leak"));
                    }
                    Some(_) => continue,
                    None => reached[t] = Some(owner),
                }
                for (face, next) in cell_faces(mesh.tets[t]).zip(mesh.neighbors[t]) {
                    if faces.contains_key(&face) {
                        continue;
                    }
                    if next == NONE {
                        return Err(geometry("region seed outside the PLC"));
                    }
                    if reached[next as usize] != Some(owner) {
                        stack.push(next as usize);
                    }
                }
            }
        }
    }
    Ok(reached
        .into_iter()
        .map(|owner| owner.map(|i| seeds[i].1))
        .collect())
}

fn emit_mesh(
    plc: &Plc,
    mesh: Delaunay3,
    faces: &BTreeMap<Face, u32>,
    reached: &[Option<Seed>],
    mut stats: RecoverStats,
) -> Result<(TetMesh, RecoverStats)> {
    let mut out = TetMesh {
        region_names: plc.region_names.clone(),
        boundary_names: plc.boundary_names.clone(),
        ..TetMesh::default()
    };
    let mut used = vec![false; mesh.points.len()];
    let mut labels = BTreeMap::new();
    for (i, tet) in mesh.tets.into_iter().enumerate() {
        let Some(Seed::Region(region)) = reached[i] else {
            continue;
        };
        stats.regions[region as usize] += 1;
        out.tets.push(tet);
        out.tet_region.push(region);
        for v in tet {
            used[v as usize] = true;
        }
        for (face, next) in cell_faces(tet).zip(mesh.neighbors[i]) {
            if let Some(&label) = faces.get(&face) {
                labels.insert(face, label);
            } else if next == NONE || !matches!(reached[next as usize], Some(Seed::Region(_))) {
                return Err(geometry(format!(
                    "unlabelled output boundary face {face:?}"
                )));
            }
        }
    }
    let mut remap = vec![NONE; mesh.points.len()];
    for (i, point) in mesh.points.into_iter().enumerate() {
        if used[i] {
            remap[i] = out.points.len() as u32;
            out.points.push(point);
        }
    }
    for tet in &mut out.tets {
        *tet = tet.map(|v| remap[v as usize]);
    }
    for (face, label) in labels {
        out.boundary_tris.push(face.map(|v| remap[v as usize]));
        out.boundary_label.push(label);
    }
    stats.tets = out.tets.len();
    Ok((out, stats))
}

struct Facet {
    points: [Point3; 3],
    axis: usize,
    plane: [Point2; 3],
    domains: Vec<[Point3; 3]>,
    lo: Point3,
    hi: Point3,
    boundary: BTreeSet<Edge>,
    vertices: BTreeSet<u32>,
    triangles: Vec<Face>,
}

impl Facet {
    fn new(input: Face, chains: &BTreeMap<Edge, Vec<u32>>, points: &[Point3]) -> Result<Self> {
        let tri = input.map(|v| points[v as usize]);
        let axis = (0..3)
            .map(|axis| {
                let [a, b, c] = tri.map(|p| project(p, axis));
                (axis, orient2d(a, b, c).abs())
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(axis, _)| axis);
        let mut facet = Self {
            points: tri,
            axis,
            plane: tri.map(|p| project(p, axis)),
            domains: vec![tri],
            lo: std::array::from_fn(|i| tri[0][i].min(tri[1][i]).min(tri[2][i])),
            hi: std::array::from_fn(|i| tri[0][i].max(tri[1][i]).max(tri[2][i])),
            boundary: BTreeSet::new(),
            vertices: input.into_iter().collect(),
            triangles: vec![key(input)],
        };
        for parent in triangle_edges(input) {
            let chain = &chains[&parent];
            for pair in chain.windows(2) {
                facet.boundary.insert(key([pair[0], pair[1]]));
            }
            for i in 1..chain.len() - 1 {
                let p = chain[i];
                if side(tri, points[p as usize]) != 0 {
                    return Err(geometry(format!(
                        "rounded point {p} on PLC segment {parent:?} does not lie in facet {input:?}"
                    )));
                }
                facet.split_edge(key([chain[i - 1], parent[1]]), p)?;
                facet.vertices.insert(p);
            }
        }

        for (v, &point) in points.iter().enumerate() {
            let v = v as u32;
            if !facet.vertices.contains(&v) && facet.contains(point, true) {
                facet.split_interior(v, points)?;
                facet.vertices.insert(v);
            }
        }
        Ok(facet)
    }

    fn contains(&self, point: Point3, strict: bool) -> bool {
        in_box(self.lo, self.hi, point)
            && side(self.points, point) == 0
            && contains_projected(self.plane, project(point, self.axis), strict)
    }

    fn split_edge(&mut self, edge: Edge, point: u32) -> Result<()> {
        let mut split = false;
        let count = self.triangles.len();
        for i in 0..count {
            let tri = self.triangles[i];
            if let Some(other) =
                opposite_vertex(tri, &edge).filter(|_| edge.iter().all(|v| tri.contains(v)))
            {
                self.triangles[i] = key([edge[0], other, point]);
                self.triangles.push(key([edge[1], other, point]));
                split = true;
            }
        }
        if !split {
            return Err(geometry(format!(
                "no facet triangle contains edge {edge:?}"
            )));
        }
        Ok(())
    }

    fn split_interior(&mut self, v: u32, points: &[Point3]) -> Result<()> {
        let p = project(points[v as usize], self.axis);
        for (i, &tri) in self.triangles.iter().enumerate() {
            let projected = tri.map(|a| project(points[a as usize], self.axis));
            if !contains_projected(projected, p, false) {
                continue;
            }
            if let Some(edge) = triangle_edges(tri).find(|edge| {
                let [a, b] = edge.map(|a| project(points[a as usize], self.axis));
                orient2d(a, b, p) == 0.0
            }) {
                return self.split_edge(edge, v);
            }
            let [a, b, c] = tri;
            self.triangles[i] = key([a, b, v]);
            self.triangles.extend([key([b, c, v]), key([c, a, v])]);
            return Ok(());
        }
        Err(geometry(format!(
            "point {v} could not be placed in its PLC facet"
        )))
    }

    fn subfaces(&self, index: &MeshIndex) -> Vec<Face> {
        if self.triangles.iter().all(|f| index.faces.contains_key(f)) {
            return self.triangles.clone();
        }
        // Visit each face with all its vertices in the input facet once, via
        // the edge formed by its two lowest vertex IDs.
        let mut faces = BTreeSet::new();
        for &a in &self.vertices {
            for (edge, cells) in index.edges.range([a, a]..=[a, u32::MAX]) {
                let b = edge[1];
                if !self.vertices.contains(&b) {
                    continue;
                }
                for slot in cells {
                    for c in index.cells[slot].0 {
                        if c > b && self.vertices.contains(&c) {
                            faces.insert([a, b, c]);
                        }
                    }
                }
            }
        }
        faces.into_iter().collect()
    }

    fn covered(&self, faces: &[Face]) -> bool {
        let mut boundary = BTreeSet::new();
        for edge in faces.iter().copied().flat_map(triangle_edges) {
            if !boundary.insert(edge) {
                boundary.remove(&edge);
            }
        }
        boundary == self.boundary
    }

    fn crosses(&self, edge: Edge, points: &[Point3]) -> bool {
        let [p, q] = edge.map(|v| points[v as usize]);
        if (0..3).any(|i| p[i].min(q[i]) > self.hi[i] || p[i].max(q[i]) < self.lo[i]) {
            return false;
        }
        match [side(self.points, p), side(self.points, q)] {
            [0, 0] if self.domains.len() > 1 => {
                let [p, q] = [p, q].map(|v| project(v, self.axis));
                self.triangles
                    .iter()
                    .copied()
                    .flat_map(triangle_edges)
                    .any(|other| {
                        if edge.iter().any(|v| other.contains(v)) {
                            return false;
                        }
                        let [a, b] = other.map(|v| project(points[v as usize], self.axis));
                        let s = super::predicates::orient2d_sign;
                        s(p, q, a) * s(p, q, b) == -1 && s(a, b, p) * s(a, b, q) == -1
                    })
            }
            [a, b] if a * b == -1 => self
                .domains
                .iter()
                .any(|&tri| crosses_triangle(p, q, tri, false)),
            _ => false,
        }
    }
}

fn contains_projected([a, b, c]: [Point2; 3], p: Point2, strict: bool) -> bool {
    agrees(
        [orient2d(a, b, p), orient2d(b, c, p), orient2d(c, a, p)],
        strict,
    )
}

fn opposite_vertex<const N: usize>(cell: [u32; N], face: &[u32]) -> Option<u32> {
    cell.into_iter().find(|v| !face.contains(v))
}

type SideBoundary = BTreeMap<Face, i8>;

impl Recovery<'_> {
    fn recover_facets(&mut self) -> Result<()> {
        for (i, (&input, &label)) in self
            .plc
            .facet_tris
            .iter()
            .zip(&self.plc.facet_label)
            .enumerate()
        {
            let mut facet = Facet::new(input, &self.segments.chains, self.builder.points())?;
            loop {
                let subfaces = facet.subfaces(&self.index);
                if facet.covered(&subfaces) {
                    for face in subfaces {
                        if let Some(old) = self.constrained.insert(face, label)
                            && old != label
                        {
                            return Err(geometry(format!(
                                "conflicting PLC labels on subface {face:?}"
                            )));
                        }
                    }
                    break;
                }

                let crossing: BTreeSet<_> = self
                    .index
                    .edges
                    .keys()
                    .copied()
                    .filter(|&edge| facet.crosses(edge, self.builder.points()))
                    .collect();
                if self.try_flips(&facet, &crossing)?
                    || self.try_facet_cavity(&facet, &crossing, &subfaces)?
                {
                    continue;
                }
                self.split_facet(i, &mut facet)?;
            }
        }
        Ok(())
    }

    fn try_patch(&mut self, removed: &BTreeSet<usize>, replacement: &[Cell]) -> Result<bool> {
        if !self.index.preserves_constraints(
            removed,
            replacement,
            &self.protected_edges,
            &self.constrained,
        ) {
            return Ok(false);
        }
        let slots: Vec<_> = removed.iter().copied().collect();
        match self.builder.replace_region(&slots, replacement) {
            Ok(()) => {
                self.index = MeshIndex::new(&self.builder);
                Ok(true)
            }
            Err(FemError::Geometry(_)) => Ok(false),
            Err(err) => Err(err),
        }
    }

    fn try_flips(&mut self, facet: &Facet, crossing: &BTreeSet<Edge>) -> Result<bool> {
        for &edge in crossing {
            let slots = self.index.edges[&edge].clone();
            for replacement in edge_flip_candidates(&self.index, edge, &slots) {
                if replacement
                    .iter()
                    .copied()
                    .flat_map(cell_edges)
                    .any(|e| facet.crosses(e, self.builder.points()))
                {
                    continue;
                }
                if self.try_patch(&slots.iter().copied().collect(), &replacement)? {
                    self.stats.flips += 1;
                    return Ok(true);
                }
            }
        }

        let mut faces = BTreeSet::new();
        for edge in crossing {
            for slot in &self.index.edges[edge] {
                faces.extend(
                    cell_faces(self.index.cells[slot].0)
                        .filter(|f| edge.iter().all(|v| f.contains(v))),
                );
            }
        }
        for face @ [a, b, c] in faces {
            let &[left, right] = self.index.faces[&face].as_slice() else {
                continue;
            };
            let Some(p) = opposite_vertex(self.index.cells[&left].0, &face) else {
                continue;
            };
            let Some(q) = opposite_vertex(self.index.cells[&right].0, &face) else {
                continue;
            };
            let new_edge = key([p, q]);
            if self.index.edges.contains_key(&new_edge)
                || facet.crosses(new_edge, self.builder.points())
                || !crosses_triangle(
                    self.builder.points()[p as usize],
                    self.builder.points()[q as usize],
                    face.map(|v| self.builder.points()[v as usize]),
                    true,
                )
            {
                continue;
            }
            let replacement = [[p, q, a, b], [p, q, b, c], [p, q, c, a]];
            let count = |tet: Cell| {
                cell_edges(tet)
                    .filter(|&e| facet.crosses(e, self.builder.points()))
                    .count()
            };
            let old_crossings =
                count(self.index.cells[&left].0) + count(self.index.cells[&right].0);
            if replacement.into_iter().map(count).sum::<usize>() >= old_crossings {
                continue;
            }
            if self.try_patch(&BTreeSet::from([left, right]), &replacement)? {
                self.stats.flips += 1;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn try_facet_cavity(
        &mut self,
        facet: &Facet,
        crossing: &BTreeSet<Edge>,
        subfaces: &[Face],
    ) -> Result<bool> {
        if crossing.is_empty() && subfaces.is_empty() {
            return Ok(false);
        }
        let mut removed: BTreeSet<_> = crossing
            .iter()
            .flat_map(|e| self.index.edges[e].iter().copied())
            .chain(
                subfaces
                    .iter()
                    .flat_map(|face| self.index.faces[face].iter().copied()),
            )
            .collect();
        let subfaces: BTreeSet<_> = subfaces.iter().copied().collect();
        let attempts = if facet.domains.len() > 1 { 3 } else { 1 };
        for attempt in 0..attempts {
            if self.fill_facet_region(facet, &removed, &subfaces)? {
                return Ok(true);
            }
            if attempt + 1 == attempts {
                break;
            }
            // Delaunay restriction may fail when a boundary triangle cannot
            // see an apex on this side. Enlarge across unconstrained side
            // faces without extending the planar separator.
            let additional: BTreeSet<_> = removed
                .iter()
                .flat_map(|slot| {
                    let (tet, neighbors) = self.index.cells[slot];
                    cell_faces(tet).zip(neighbors).filter_map(|(face, next)| {
                        if removed.contains(&next) || self.constrained.contains_key(&face) {
                            return None;
                        }
                        let (adjacent, _) = self.index.cells.get(&next)?;
                        let points = self.builder.points();
                        if face
                            .iter()
                            .all(|&v| side(facet.points, points[v as usize]) == 0)
                        {
                            return None;
                        }
                        let signs = adjacent.map(|v| side(facet.points, points[v as usize]));
                        (!(signs.contains(&1) && signs.contains(&-1))).then_some(next)
                    })
                })
                .collect();
            if additional.is_empty() || removed.len() + additional.len() > 128 {
                break;
            }
            removed.extend(additional);
        }
        Ok(false)
    }

    fn fill_facet_region(
        &mut self,
        facet: &Facet,
        removed: &BTreeSet<usize>,
        subfaces: &BTreeSet<Face>,
    ) -> Result<bool> {
        if self.constrained.keys().any(|f| {
            self.index.faces[f]
                .iter()
                .all(|slot| removed.contains(slot))
        }) {
            return Ok(false);
        }

        let points = self.builder.points();
        let mut boundary = [SideBoundary::new(), SideBoundary::new()];
        let mut vertices = [BTreeSet::new(), BTreeSet::new()];
        let mut hull = BTreeSet::new();
        for slot in removed {
            let (tet, neighbors) = self.index.cells[slot];
            for v in tet {
                let sign = side(facet.points, points[v as usize]);
                if sign <= 0 {
                    vertices[0].insert(v);
                }
                if sign >= 0 {
                    vertices[1].insert(v);
                }
            }
            for (local, (face, next)) in cell_faces(tet).zip(neighbors).enumerate() {
                if removed.contains(&next) {
                    continue;
                }
                let signs = face.map(|v| side(facet.points, points[v as usize]));
                if signs.contains(&1) && signs.contains(&-1) {
                    return Ok(false);
                }
                let sense = side(
                    face.map(|v| points[v as usize]),
                    points[tet[local] as usize],
                );
                let sign = if let Some(sign) = signs.into_iter().find(|&s| s != 0) {
                    sign
                } else if !self.index.cells.contains_key(&next) && subfaces.contains(&face) {
                    hull.insert(next);
                    continue;
                } else {
                    side(facet.points, points[tet[local] as usize])
                };
                boundary[usize::from(sign > 0)].insert(face, sense);
            }
        }

        let active = boundary.each_ref().map(|b| !b.is_empty());
        if !active.into_iter().any(|present| present) || (!hull.is_empty() && active == [true; 2]) {
            return Ok(false);
        }
        for &face in &facet.triangles {
            let plane = face.map(|v| points[v as usize]);
            for i in (0..2).filter(|&i| active[i]) {
                let Some(sign) = vertices[i].iter().find_map(|&v| {
                    let sign = side(plane, points[v as usize]);
                    (sign != 0).then_some(sign)
                }) else {
                    return Ok(false);
                };
                if boundary[i].insert(face, sign).is_some() {
                    return Ok(false);
                }
                vertices[i].extend(face);
            }
        }

        let internal_edges: BTreeSet<_> = removed
            .iter()
            .flat_map(|slot| cell_edges(self.index.cells[slot].0))
            .filter(|edge| {
                self.protected_edges.contains(edge)
                    && self.index.edges[edge]
                        .iter()
                        .all(|slot| removed.contains(slot))
            })
            .collect();
        let mut replacement = Vec::new();
        for i in (0..2).filter(|&i| active[i]) {
            let required: Vec<_> = internal_edges
                .iter()
                .copied()
                .filter(|edge| {
                    edge.iter().all(|v| vertices[i].contains(v))
                        && !boundary[i]
                            .keys()
                            .any(|face| edge.iter().all(|v| face.contains(v)))
                })
                .collect();
            let Some(tets) = fill_cavity_with_edges(points, &boundary[i], &vertices[i], &required)?
            else {
                return Ok(false);
            };
            replacement.extend(tets);
        }
        let mut removed = removed.clone();
        if !hull.is_empty() {
            removed.extend(hull);
            replacement.extend(facet.triangles.iter().map(|&[a, b, c]| [a, b, c, NONE]));
        }
        self.try_patch(&removed, &replacement)
    }

    fn split_facet(&mut self, i: usize, facet: &mut Facet) -> Result<()> {
        self.check_budget()?;
        let protected_faces = self.constrained.keys().copied().collect();
        let mut triangles = facet.triangles.clone();
        triangles.sort_by(|&a, &b| {
            let measure = |f: Face| {
                let [a, b, c] = f.map(|v| project(self.builder.points()[v as usize], facet.axis));
                orient2d(a, b, c).abs()
            };
            measure(b).total_cmp(&measure(a)).then(a.cmp(&b))
        });
        let mut last_error = None;
        for tri in triangles {
            let [a, b, c] = tri.map(|v| self.builder.points()[v as usize]);
            let mids = |p: Point3, q: Point3| std::array::from_fn(|i| p[i].midpoint(q[i]));
            for p in [
                mids(a, mids(b, c)),
                mids(b, mids(a, c)),
                mids(c, mids(a, b)),
            ] {
                if !facet.contains(p, true)
                    || !contains_projected(
                        [a, b, c].map(|q| project(q, facet.axis)),
                        project(p, facet.axis),
                        true,
                    )
                    || self.builder.points().contains(&p)
                {
                    continue;
                }
                match self
                    .builder
                    .insert_protected(p, &protected_faces, &self.protected_edges)
                {
                    Ok(id) => {
                        facet.split_interior(id, self.builder.points())?;
                        facet.vertices.insert(id);
                        self.stats.steiner_on_facets += 1;
                        self.index.apply_insertion(&self.builder);
                        return Ok(());
                    }
                    Err(error @ FemError::Geometry(_)) => last_error = Some(error),
                    Err(error) => return Err(error),
                }
            }
        }
        let reason = last_error.map_or_else(
            || "no representable interior point".into(),
            |err| err.to_string(),
        );
        Err(geometry(format!(
            "facet {i} cavity could not be recovered ({reason})"
        )))
    }
}

fn edge_flip_candidates(index: &MeshIndex, edge @ [p, q]: Edge, slots: &[usize]) -> Vec<Vec<Cell>> {
    if !(3..=4).contains(&slots.len()) {
        return Vec::new();
    }
    let ring: BTreeSet<_> = slots
        .iter()
        .flat_map(|s| index.cells[s].0)
        .filter(|v| !edge.contains(v))
        .collect();
    match slots.len() {
        3 => {
            let ring: Vec<_> = ring.into_iter().collect();
            if let &[a, b, c] = ring.as_slice() {
                return vec![vec![[p, a, b, c], [q, a, b, c]]];
            }
        }
        4 if ring.len() == 4 => {
            let mut alternatives = Vec::new();
            for &a in &ring {
                for &b in ring.range((std::ops::Bound::Excluded(a), std::ops::Bound::Unbounded)) {
                    if index.edges.contains_key(&[a, b]) {
                        continue;
                    }
                    let others: Vec<_> =
                        ring.iter().copied().filter(|&v| v != a && v != b).collect();
                    if let &[c, d] = others.as_slice() {
                        alternatives.push(vec![
                            [a, b, p, c],
                            [a, b, c, q],
                            [a, b, q, d],
                            [a, b, d, p],
                        ]);
                    }
                }
            }
            return alternatives;
        }
        _ => {}
    }
    Vec::new()
}
fn fill_cavity_with_edges(
    points: &[Point3],
    boundary: &BTreeMap<[u32; 3], i8>,
    inside_points: &BTreeSet<u32>,
    required: &[Edge],
) -> Result<Option<Vec<Cell>>> {
    let ids: BTreeSet<_> = boundary
        .keys()
        .flatten()
        .copied()
        .chain(inside_points.iter().copied())
        .collect();
    let vertices: Vec<_> = ids.iter().copied().collect();
    if vertices.len() < 4 || boundary.is_empty() {
        return Ok(None);
    }

    let local: Vec<_> = vertices.iter().map(|&id| points[id as usize]).collect();
    let mesh = match super::delaunay3d::delaunay3d(&local) {
        Ok(mesh) => mesh,
        Err(FemError::Geometry(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let cells: Vec<_> = mesh
        .tets
        .iter()
        .map(|tet| tet.map(|id| vertices[id as usize]))
        .collect();
    if let Some(cells) = restrict_cavity(points, boundary, &ids, &cells, &mesh.neighbors)
        && includes_edges(&cells, required)
    {
        return Ok(Some(cells));
    }

    // A coplanar boundary diagonal can differ from the local Delaunay choice.
    // Try an exact advancing front using the same vertices before requesting
    // Steiner points. Keep the search bounded when the cavity is difficult.
    let mut front = CavityFront {
        points,
        vertices: &vertices,
        boundary,
        required,
        preferred: cells.into_iter().map(cavity_key).collect(),
        exposed: boundary.clone(),
        sealed: BTreeSet::new(),
        candidates: BTreeMap::new(),
        visits_left: 4096,
        geometry_left: 32768,
    };
    let mut result = Vec::new();
    Ok(front.fill(&mut result).then_some(result))
}

fn restrict_cavity(
    points: &[Point3],
    boundary: &BTreeMap<[u32; 3], i8>,
    vertices: &BTreeSet<u32>,
    cells: &[[u32; 4]],
    neighbors: &[[u32; 4]],
) -> Option<Vec<[u32; 4]>> {
    let mut seeds = BTreeMap::new();
    for (t, cell) in cells.iter().enumerate() {
        for (opposite, face) in cavity_faces(*cell).into_iter().enumerate() {
            if let Some(&side) = boundary.get(&face)
                && cavity_side(points, face, cell[opposite]) == side
            {
                seeds.insert(face, t);
            }
        }
    }
    if seeds.len() != boundary.len() {
        return None;
    }

    let mut kept = vec![false; cells.len()];
    let mut queue = Vec::new();
    for &t in seeds.values() {
        if !std::mem::replace(&mut kept[t], true) {
            queue.push(t);
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let t = queue[head];
        head += 1;
        for (opposite, face) in cavity_faces(cells[t]).into_iter().enumerate() {
            if let Some(&seed) = seeds.get(&face) {
                if seed != t {
                    return None;
                }
                continue;
            }
            let n = neighbors[t][opposite];
            if n == crate::NONE {
                return None;
            }
            let n = n as usize;
            if !std::mem::replace(&mut kept[n], true) {
                queue.push(n);
            }
        }
    }

    let result: Vec<_> = queue.into_iter().map(|t| cells[t]).collect();
    let used: BTreeSet<_> = result.iter().flatten().copied().collect();
    (&used == vertices).then_some(result)
}

fn cavity_key<const N: usize>(mut ids: [u32; N]) -> [u32; N] {
    ids.sort_unstable();
    ids
}

fn cavity_faces(cell: [u32; 4]) -> [[u32; 3]; 4] {
    super::TET_FACES.map(|f| cavity_key(f.map(|local| cell[local])))
}

fn cavity_side(points: &[Point3], face: [u32; 3], apex: u32) -> i8 {
    let [a, b, c] = face.map(|id| points[id as usize]);
    super::predicates::orient3d_sign(a, b, c, points[apex as usize])
}

#[derive(Clone, Copy)]
struct CavityCell {
    vertices: [u32; 4],
    faces: [[u32; 3]; 4],
    signs: [i8; 4],
}

struct CavityFront<'a> {
    points: &'a [Point3],
    vertices: &'a [u32],
    boundary: &'a SideBoundary,
    required: &'a [Edge],
    preferred: BTreeSet<[u32; 4]>,
    exposed: BTreeMap<[u32; 3], i8>,
    sealed: BTreeSet<[u32; 3]>,
    candidates: BTreeMap<[u32; 4], Option<CavityCell>>,
    visits_left: usize,
    geometry_left: usize,
}

impl CavityFront<'_> {
    fn fill(&mut self, cells: &mut Vec<[u32; 4]>) -> bool {
        if self.exposed.is_empty() {
            let used: BTreeSet<_> = cells.iter().flatten().copied().collect();
            return used.len() == self.vertices.len() && includes_edges(cells, self.required);
        }
        if self.visits_left == 0 || cells.len() == 384 {
            return false;
        }
        self.visits_left -= 1;

        // Exposed faces describe exactly the boundary still to be filled.
        // Adding a positive tet cancels matching faces and exposes the
        // opposite side of every new face. A closed front certifies coverage:
        // oriented boundary equality forces the volume multiplicity to equal
        // the original cavity's indicator away from faces.
        for (cell, glued) in self.next_cells() {
            for (side, (&face, &sign)) in cell.faces.iter().zip(&cell.signs).enumerate() {
                if glued[side] {
                    self.exposed.remove(&face);
                    self.sealed.insert(face);
                } else {
                    self.exposed.insert(face, -sign);
                }
            }
            cells.push(cell.vertices);
            if self.fill(cells) {
                return true;
            }
            cells.pop();
            for (side, (&face, &sign)) in cell.faces.iter().zip(&cell.signs).enumerate() {
                if glued[side] {
                    self.sealed.remove(&face);
                    self.exposed.insert(face, sign);
                } else {
                    self.exposed.remove(&face);
                }
            }
        }
        false
    }

    fn next_cells(&mut self) -> Vec<(CavityCell, [bool; 4])> {
        let mut best = None::<Vec<_>>;
        let faces: Vec<_> = self
            .exposed
            .iter()
            .map(|(&face, &sign)| (face, sign))
            .collect();
        for (face, sign) in faces {
            let mut options = Vec::new();
            for &apex in self.vertices {
                if face.contains(&apex) || cavity_side(self.points, face, apex) != sign {
                    continue;
                }
                let key = cavity_key([face[0], face[1], face[2], apex]);
                let Some(cell) = self.candidate(key) else {
                    continue;
                };
                if cell.faces.iter().zip(&cell.signs).any(|(f, s)| {
                    self.sealed.contains(f)
                        || self.exposed.get(f).is_some_and(|expected| expected != s)
                }) {
                    continue;
                }
                let glued = cell.faces.map(|f| self.exposed.contains_key(&f));
                options.push((cell, glued));
                if best
                    .as_ref()
                    .is_some_and(|best| options.len() >= best.len())
                {
                    break;
                }
            }
            if options.is_empty() {
                return options;
            }
            if best.as_ref().is_none_or(|best| options.len() < best.len()) {
                best = Some(options);
                if best.as_ref().is_some_and(|best| best.len() == 1) {
                    break;
                }
            }
        }
        let mut best = best.unwrap_or_default();
        best.sort_unstable_by_key(|(cell, glued)| {
            let key = cavity_key(cell.vertices);
            (
                std::cmp::Reverse(glued.iter().filter(|&&g| g).count()),
                !self.preferred.contains(&key),
                key,
            )
        });
        best
    }

    fn candidate(&mut self, key: [u32; 4]) -> Option<CavityCell> {
        if let Some(&entry) = self.candidates.get(&key) {
            return entry;
        }
        if self.geometry_left == 0 {
            return None;
        }
        self.geometry_left -= 1;

        let [a, b, c, d] = key.map(|id| self.points[id as usize]);
        let orientation = super::predicates::orient3d_sign(a, b, c, d);
        let mut vertices = key;
        if orientation < 0 {
            vertices.swap(2, 3);
        }
        let faces = cavity_faces(vertices);
        let signs = std::array::from_fn(|i| cavity_side(self.points, faces[i], vertices[i]));
        let cell = CavityCell {
            vertices,
            faces,
            signs,
        };
        let entry = (orientation != 0 && self.admissible(cell)).then_some(cell);
        self.candidates.insert(key, entry);
        entry
    }

    fn admissible(&self, cell: CavityCell) -> bool {
        for &edge in self.required {
            if !edge.iter().all(|v| cell.vertices.contains(v))
                && segment_hits_cell(self.points, edge, cell.vertices)
            {
                return false;
            }
        }
        let bounds = cell.vertices.map(|id| self.points[id as usize]);
        for &id in self.vertices {
            if cell.vertices.contains(&id)
                || !cavity_overlapping_bounds(&bounds, &[self.points[id as usize]])
            {
                continue;
            }
            if cell.faces.iter().zip(cell.signs).all(|(&face, side)| {
                let sign = cavity_side(self.points, face, id);
                sign == 0 || sign == side
            }) {
                return false;
            }
        }
        for (&face, &side) in self.boundary {
            if let Some(i) = cell.faces.iter().position(|&f| f == face) {
                if cell.signs[i] != side {
                    return false;
                }
            } else if self.crosses_boundary(cell, bounds, face) {
                return false;
            }
        }
        true
    }

    fn crosses_boundary(&self, cell: CavityCell, corners: [Point3; 4], face: [u32; 3]) -> bool {
        let tri = face.map(|id| self.points[id as usize]);
        if !cavity_overlapping_bounds(&corners, &tri) {
            return false;
        }

        // A vertex, edge or face may touch the boundary at its common simplex.
        // A vertex on a boundary triangle with a different ID is a hanging node.
        let sides = cell.vertices.map(|v| cavity_side(self.points, face, v));
        if sides.iter().all(|&s| s > 0) || sides.iter().all(|&s| s < 0) {
            return false;
        }
        for (i, &vertex) in cell.vertices.iter().enumerate() {
            if sides[i] == 0
                && !face.contains(&vertex)
                && cavity_projected_contains(tri, corners[i])
            {
                return true;
            }
        }

        if super::TET_EDGES.iter().any(|&[a, b]| {
            cavity_edge_crosses_face(corners[a], corners[b], tri, [sides[a], sides[b]])
        }) {
            return true;
        }
        cell.faces.iter().any(|f| {
            let other = f.map(|id| self.points[id as usize]);
            let signs = face.map(|v| cavity_side(self.points, *f, v));
            super::TRI_EDGES.iter().any(|&[a, b]| {
                cavity_edge_crosses_face(tri[a], tri[b], other, [signs[a], signs[b]])
            })
        })
    }
}

fn cavity_overlapping_bounds<const A: usize, const B: usize>(
    a: &[[f64; 3]; A],
    b: &[[f64; 3]; B],
) -> bool {
    (0..3).all(|axis| {
        let bounds = |i: usize, j: usize| a[i][axis] <= b[j][axis];
        (0..A).any(|i| (0..B).any(|j| bounds(i, j)))
            && (0..A).any(|i| (0..B).any(|j| a[i][axis] >= b[j][axis]))
    })
}

fn cavity_project(tri: [Point3; 3]) -> Option<(usize, [[f64; 2]; 3])> {
    (0..3).find_map(|axis| {
        let projected = tri.map(|p| cavity_project_point(p, axis));
        let [a, b, c] = projected;
        (super::predicates::orient2d_sign(a, b, c) != 0).then_some((axis, projected))
    })
}

fn cavity_project_point(p: Point3, axis: usize) -> [f64; 2] {
    [p[(axis + 1) % 3], p[(axis + 2) % 3]]
}

fn cavity_projected_contains(tri: [Point3; 3], p: Point3) -> bool {
    let Some((axis, [a, b, c])) = cavity_project(tri) else {
        return false;
    };
    let p = cavity_project_point(p, axis);
    let signs = [[a, b], [b, c], [c, a]].map(|[x, y]| super::predicates::orient2d_sign(x, y, p));
    signs.iter().all(|&s| s >= 0) || signs.iter().all(|&s| s <= 0)
}

fn cavity_edge_crosses_face(p: Point3, q: Point3, tri: [Point3; 3], sides: [i8; 2]) -> bool {
    let [a, b, c] = tri;
    if sides[0] * sides[1] == -1 {
        let signs =
            [[a, b], [b, c], [c, a]].map(|[x, y]| super::predicates::orient3d_sign(p, q, x, y));
        return signs.iter().all(|&s| s >= 0) || signs.iter().all(|&s| s <= 0);
    }
    if sides != [0, 0] {
        return false;
    }
    let Some((axis, [a, b, c])) = cavity_project(tri) else {
        return false;
    };
    let [p, q] = [p, q].map(|r| cavity_project_point(r, axis));
    let sign = super::predicates::orient2d_sign;
    [[a, b], [b, c], [c, a]]
        .iter()
        .any(|&[x, y]| sign(p, q, x) * sign(p, q, y) == -1 && sign(x, y, p) * sign(x, y, q) == -1)
}

impl Recovery<'_> {
    fn recover_unsplittable_segments(&mut self, mut remaining: BTreeSet<Edge>) -> Result<()> {
        if remaining.is_empty() {
            return Ok(());
        }

        let mut owners = BTreeMap::<Edge, Vec<usize>>::new();
        for (id, &face) in self.plc.facet_tris.iter().enumerate() {
            for parent in triangle_edges(face) {
                for pair in self.segments.chains[&parent].windows(2) {
                    let edge = key([pair[0], pair[1]]);
                    if remaining.contains(&edge) {
                        owners.entry(edge).or_default().push(id);
                    }
                }
            }
        }
        let mut incident = BTreeMap::<usize, Vec<Edge>>::new();
        for (&edge, facets) in &owners {
            for &i in facets {
                incident.entry(i).or_default().push(edge);
            }
        }

        while !remaining.is_empty() {
            let mut progress = false;
            let mut tried = BTreeSet::new();
            for edge in remaining.clone() {
                if self.index.edges.contains_key(&edge) {
                    continue;
                }
                if self.try_segment_flip(edge)? || self.try_segment_cavity(edge)? {
                    progress = true;
                    continue;
                }
                let Some(facets) = owners.get(&edge) else {
                    continue;
                };
                let &[a, b] = facets.as_slice() else { continue };
                let polygon = self.plc.facet_polygon[a];
                if self.plc.facet_polygon[b] != polygon || tried.contains(&a) {
                    continue;
                }
                // Use the patch connected by the missing coplanar edges.
                // Its perimeter consists exclusively of already recovered
                // segments, even when a polygon contains many triangles.
                let mut patch = BTreeSet::from([a, b]);
                let mut stack = vec![a, b];
                while let Some(i) = stack.pop() {
                    for link in &incident[&i] {
                        if self.index.edges.contains_key(link) {
                            continue;
                        }
                        for &j in &owners[link] {
                            if self.plc.facet_polygon[j] == polygon && patch.insert(j) {
                                stack.push(j);
                            }
                        }
                    }
                }
                tried.extend(patch.iter().copied());
                let Some(facet) = self.coplanar_patch(&patch)? else {
                    continue;
                };
                let subfaces = facet.subfaces(&self.index);
                let crossing = self
                    .index
                    .edges
                    .keys()
                    .copied()
                    .filter(|&e| facet.crosses(e, self.builder.points()))
                    .collect();
                if self.try_facet_cavity(&facet, &crossing, &subfaces)? {
                    progress = true;
                }
            }
            remaining.retain(|edge| !self.index.edges.contains_key(edge));
            if !progress && let Some(edge) = remaining.first() {
                return Err(geometry(format!(
                    "PLC segment {edge:?} has no exact split and its local cavity could not be recovered"
                )));
            }
        }
        Ok(())
    }

    fn try_segment_flip(&mut self, edge @ [p, q]: Edge) -> Result<bool> {
        let incident: Vec<_> = self
            .index
            .edges
            .range([p, p]..=[p, u32::MAX])
            .map(|(_, slots)| slots)
            .chain(
                self.index
                    .edges
                    .range(..[p, p])
                    .filter_map(|(e, slots)| (e[1] == p).then_some(slots)),
            )
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let points = self.builder.points();
        let candidates: Vec<_> = incident
            .into_iter()
            .filter_map(|slot| {
                let (tet, adjacent) = self.index.cells[&slot];
                let local = tet.iter().position(|&v| v == p)?;
                let next = adjacent[local];
                let (neighbor, _) = self.index.cells.get(&next)?;
                if !neighbor.contains(&q) {
                    return None;
                }
                let [a, b, c] = TET_FACES[local].map(|i| tet[i]);
                crosses_triangle(
                    points[p as usize],
                    points[q as usize],
                    [a, b, c].map(|v| points[v as usize]),
                    true,
                )
                .then_some((
                    slot,
                    next,
                    [[p, q, a, b], [p, q, b, c], [p, q, c, a]],
                ))
            })
            .collect();
        for (slot, next, replacement) in candidates {
            if self.try_patch(&BTreeSet::from([slot, next]), &replacement)? {
                debug_assert!(self.index.edges.contains_key(&edge));
                self.stats.flips += 1;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn try_segment_cavity(&mut self, edge: Edge) -> Result<bool> {
        let points = self.builder.points();
        let mut removed: BTreeSet<_> = self
            .index
            .cells
            .iter()
            .filter_map(|(&slot, &(tet, _))| segment_hits_cell(points, edge, tet).then_some(slot))
            .collect();
        if removed.is_empty() {
            return Ok(false);
        }

        for attempt in 0..3 {
            if self.fill_segment_region(edge, &removed)? {
                return Ok(true);
            }
            if attempt == 2 {
                break;
            }
            let additional: BTreeSet<_> = removed
                .iter()
                .flat_map(|slot| {
                    let (tet, neighbors) = self.index.cells[slot];
                    cell_faces(tet).zip(neighbors).filter_map(|(face, next)| {
                        (self.index.cells.contains_key(&next)
                            && !removed.contains(&next)
                            && !self.constrained.contains_key(&face))
                        .then_some(next)
                    })
                })
                .collect();
            if additional.is_empty() || removed.len() + additional.len() > 32 {
                break;
            }
            removed.extend(additional);
        }
        Ok(false)
    }

    fn fill_segment_region(&mut self, edge: Edge, removed: &BTreeSet<usize>) -> Result<bool> {
        let points = self.builder.points();
        let mut required = BTreeSet::from([edge]);
        let mut boundary = SideBoundary::new();
        let mut vertices = BTreeSet::from(edge);
        for slot in removed {
            let (tet, neighbors) = self.index.cells[slot];
            vertices.extend(tet);
            for (i, (face, next)) in cell_faces(tet).zip(neighbors).enumerate() {
                if !removed.contains(&next) {
                    boundary.insert(face, cavity_side(points, face, tet[i]));
                }
            }
            for e in cell_edges(tet) {
                if self.protected_edges.contains(&e)
                    && self.index.edges[&e].iter().all(|s| removed.contains(s))
                {
                    required.insert(e);
                }
            }
        }
        let fixed: BTreeSet<_> = boundary.keys().copied().flat_map(triangle_edges).collect();
        let required: Vec<_> = required
            .into_iter()
            .filter(|e| !fixed.contains(e))
            .collect();
        let Some(replacement) = fill_cavity_with_edges(points, &boundary, &vertices, &required)?
        else {
            return Ok(false);
        };
        self.try_patch(removed, &replacement)
    }

    fn coplanar_patch(&self, indices: &BTreeSet<usize>) -> Result<Option<Facet>> {
        let points = self.builder.points();
        let mut parts = indices
            .iter()
            .map(|&i| Facet::new(self.plc.facet_tris[i], &self.segments.chains, points));
        let Some(first) = parts.next() else {
            return Ok(None);
        };
        let mut patch = first?;
        for part in parts {
            let part = part?;
            for edge in part.boundary {
                if !patch.boundary.insert(edge) {
                    patch.boundary.remove(&edge);
                }
            }
            patch.vertices.extend(part.vertices);
            patch.triangles.extend(part.triangles);
            patch.domains.extend(part.domains);
            for i in 0..3 {
                patch.lo[i] = patch.lo[i].min(part.lo[i]);
                patch.hi[i] = patch.hi[i].max(part.hi[i]);
            }
        }
        for edge in &patch.boundary {
            if !self.index.edges.contains_key(edge) {
                return Ok(None);
            }
            let [a, b] = edge.map(|v| project(points[v as usize], patch.axis));
            // The patch can gather existing planar faces by vertex membership
            // only when its perimeter is convex.
            let mut signs = patch
                .vertices
                .iter()
                .map(|&v| orient2d(a, b, project(points[v as usize], patch.axis)));
            let mut positive = false;
            let mut negative = false;
            for s in &mut signs {
                positive |= s > 0.0;
                negative |= s < 0.0;
                if positive && negative {
                    return Ok(None);
                }
            }
        }
        Ok(Some(patch))
    }
}

/// Find the binary64 point strictly inside the segment closest to its exact
/// midpoint. A segment between binary64 endpoints can have no such point.
fn exact_segment_split(a: Point3, b: Point3) -> Option<Point3> {
    let midpoint = std::array::from_fn(|i| a[i].midpoint(b[i]));
    if midpoint != a && midpoint != b && on_line(a, b, midpoint) {
        return Some(midpoint);
    }

    // Every finite binary64 is an integer multiple of 2^-1074. The gcd of
    // the three coordinate differences gives the number of primitive steps.
    let lattice = |p: Point3| {
        p.map(|x| {
            let (m, e) = dyadic(x);
            BigInt::from(m) << (e + 1074)
        })
    };
    let [a, b] = [a, b].map(lattice);
    let delta: [BigInt; 3] = std::array::from_fn(|i| &b[i] - &a[i]);
    let mut length = BigInt::from(0);
    for step in &delta {
        let mut divisor = step.abs();
        while !divisor.is_zero() {
            let remainder = &length % &divisor;
            length = divisor;
            divisor = remainder;
        }
    }
    let one = BigInt::from(1);
    if length <= one {
        return None;
    }
    let step = delta.map(|x| x / &length);
    let left = &length >> 1;
    let right = &left + &one;
    let point = |n: &BigInt| std::array::from_fn(|i| &a[i] + n * &step[i]);
    let left_part = nearest_lattice_point(
        point(&left),
        std::array::from_fn(|i| -&step[i]),
        &left - &one,
    );
    let right_part = nearest_lattice_point(point(&right), step, &length - &right - &one);

    let best = match (left_part, right_part) {
        (Some((a, da)), Some((b, db))) => {
            let parity = &length & &one;
            if da + &parity <= db + one { a } else { b }
        }
        (Some((point, _)), None) | (None, Some((point, _))) => point,
        (None, None) => return None,
    };
    let coordinate = |x: &BigInt| {
        let shift = x.bits().saturating_sub(53);
        let mantissa = (x >> shift).to_f64()?;
        let scale = if shift < 52 {
            f64::from_bits(1 << shift)
        } else {
            f64::from_bits((shift - 51) << 52)
        };
        Some(mantissa * scale)
    };
    Some([
        coordinate(&best[0])?,
        coordinate(&best[1])?,
        coordinate(&best[2])?,
    ])
}

fn nearest_lattice_point(
    mut point: [BigInt; 3],
    step: [BigInt; 3],
    mut limit: BigInt,
) -> Option<([BigInt; 3], BigInt)> {
    if limit.is_negative() {
        return None;
    }
    let one = BigInt::from(1);
    let mut traveled = BigInt::from(0);
    loop {
        let mut interval = limit.clone();
        let mut residue = Some((BigInt::from(0), 0));
        for (coordinate, stride) in point.iter().zip(&step) {
            if stride.is_zero() {
                continue;
            }
            let spacing = coordinate.bits().saturating_sub(53);
            let outer = (&one << (spacing + 53)) - &one;
            let inner = &one << (spacing + 52);
            let (lo, hi) = if spacing == 0 {
                (-&outer, outer)
            } else if coordinate.is_negative() {
                (-outer, -inner)
            } else {
                (inner, outer)
            };
            let count = if stride.is_positive() {
                (hi - coordinate) / stride
            } else {
                (lo - coordinate) / stride
            };
            interval = interval.min(count);
            residue =
                residue.and_then(|r| intersect_lattice_residue(r, coordinate, stride, spacing));
        }
        if let Some((offset, _)) = residue
            && offset <= interval
        {
            return Some((
                std::array::from_fn(|i| &point[i] + &step[i] * &offset),
                traveled + offset,
            ));
        }
        if interval == limit {
            return None;
        }
        let skip = interval + &one;
        for (coordinate, stride) in point.iter_mut().zip(&step) {
            *coordinate += stride * &skip;
        }
        limit -= &skip;
        traveled += skip;
    }
}

fn intersect_lattice_residue(
    (previous, previous_bits): (BigInt, u64),
    coordinate: &BigInt,
    stride: &BigInt,
    spacing: u64,
) -> Option<(BigInt, u64)> {
    // Within a binade, exactly representable coordinates are the multiples of
    // its ULP. Solve coordinate + offset * stride == 0 mod 2^spacing,
    // then intersect with the preceding axes' congruences.
    let one = BigInt::from(1);
    let common = stride.trailing_zeros()?.min(spacing);
    let common_mask = (&one << common) - &one;
    if !(coordinate & common_mask).is_zero() {
        return None;
    }
    let bits = spacing - common;
    if bits == 0 {
        return Some((previous, previous_bits));
    }
    let modulus = &one << bits;
    let inverse = (stride >> common).modinv(&modulus)?;
    let residue = (-(coordinate >> common) * inverse) & (&modulus - &one);
    let shared_mask = (&one << bits.min(previous_bits)) - &one;
    if !((&residue - &previous) & shared_mask).is_zero() {
        None
    } else if bits > previous_bits {
        Some((residue, bits))
    } else {
        Some((previous, previous_bits))
    }
}

fn includes_edges(cells: &[Cell], required: &[Edge]) -> bool {
    required.iter().all(|edge| {
        cells
            .iter()
            .any(|cell| edge.iter().all(|v| cell.contains(v)))
    })
}

fn segment_hits_cell(points: &[Point3], edge: Edge, tet: Cell) -> bool {
    let [p, q] = edge.map(|v| points[v as usize]);
    let vertices = tet.map(|v| points[v as usize]);
    if !cavity_overlapping_bounds(&[p, q], &vertices) {
        return false;
    }
    let sign = |[a, b, c, d]: [Point3; 4]| side([a, b, c], d);
    let orientation = sign(vertices);
    let mut enters = [false; 4];
    let mut exits = [false; 4];
    for i in 0..4 {
        let [a, b] = [p, q].map(|point| {
            let mut replaced = vertices;
            replaced[i] = point;
            orientation * sign(replaced)
        });
        if a.min(b) < 0 && a.max(b) <= 0 {
            return false;
        }
        enters[i] = a < 0;
        exits[i] = b < 0;
    }
    // Replacing two vertices computes the sign of the 2x2 minor of the
    // endpoints' barycentric coordinates. Compare each entry parameter to
    // each exit parameter without ever rounding an intersection point.
    // Include a single interior contact so the cavity contains the full
    // star of any crossed mesh edge.
    for (i, &enters) in enters.iter().enumerate() {
        if enters {
            for (j, &exits) in exits.iter().enumerate() {
                if exits {
                    let mut replaced = vertices;
                    replaced[i] = p;
                    replaced[j] = q;
                    if sign(replaced) == orientation {
                        return false;
                    }
                }
            }
        }
    }
    true
}

pub(super) struct RefinementSite {
    point: Point3,
    seed: usize,
    faces: Vec<Face>,
    surface_edge: Option<Edge>,
}

/// Recovered, labelled triangulation with stable cell and vertex IDs.
pub(super) struct Refinement {
    builder: Delaunay3Builder,
    index: MeshIndex,
    regions: BTreeMap<usize, u32>,
    /// Current labelled surface, including interfaces and void walls.
    pub(super) faces: BTreeMap<Face, u32>,
    locked: BTreeSet<Face>,
    polygons: BTreeMap<Face, u32>,
    /// Current pieces of genuine PLC segments.
    pub(super) segments: BTreeSet<Edge>,
    /// Input vertices with acute incident segments and their protection radii.
    pub(super) balls: BTreeMap<u32, f64>,
}

impl Refinement {
    /// Recover the PLC without discarding its live Delaunay state.
    pub(super) fn new(plc: &Plc, max_points: usize, threads: usize) -> Result<Self> {
        par::with_threads(threads, || validate_plc(plc))??;
        if plc.region_seeds.is_empty() {
            return Err(FemError::Invalid("PLC has no solid region seed".into()));
        }
        let mut builder = Delaunay3Builder::new();
        builder.insert_all(&plc.points)?;
        let mut r = Recovery {
            plc,
            index: MeshIndex::new(&builder),
            builder,
            segments: Segments::new(plc),
            constrained: BTreeMap::new(),
            protected_edges: BTreeSet::new(),
            stats: RecoverStats {
                input_points: plc.points.len(),
                ..RecoverStats::default()
            },
            limit: (max_points - plc.points.len()) as f64,
        };
        r.recover_segments()?;
        r.recover_facets()?;

        let mesh = r.builder.recovery_snapshot().finish()?;
        let reached = par::with_threads(threads, || classify(plc, &mesh, &r.constrained))??;
        let slots: BTreeMap<_, _> = r
            .index
            .cells
            .iter()
            .map(|(&slot, &(tet, _))| (key(tet), slot))
            .collect();
        let regions = mesh
            .tets
            .into_iter()
            .zip(reached)
            .filter_map(|(tet, seed)| {
                if let Some(Seed::Region(region)) = seed {
                    Some((slots[&key(tet)], region))
                } else {
                    None
                }
            })
            .collect();

        let input: Vec<_> = plc
            .facet_tris
            .iter()
            .map(|&face| Facet::new(face, &r.segments.chains, r.builder.points()))
            .collect::<Result<_>>()?;
        let mut polygon_of = BTreeMap::new();
        for (&face, &label) in &r.constrained {
            let corners = face.map(|id| r.builder.points()[id as usize]);
            let i = input
                .iter()
                .enumerate()
                .position(|(i, f)| {
                    plc.facet_label[i] == label && corners.iter().all(|&p| f.contains(p, false))
                })
                .ok_or_else(|| geometry(format!("recovered face {face:?} leaves the PLC")))?;
            polygon_of.insert(face, plc.facet_polygon[i]);
        }
        let mut polygons = BTreeMap::<Edge, Vec<u32>>::new();
        for (&tri, &polygon) in plc.facet_tris.iter().zip(&plc.facet_polygon) {
            for e in triangle_edges(tri) {
                polygons.entry(e).or_default().push(polygon);
            }
        }
        let mut segments = BTreeSet::new();
        let mut incident = vec![Vec::new(); plc.points.len()];
        for (edge @ [a, b], polygons) in polygons {
            if let [x, y] = polygons.as_slice()
                && x == y
            {
                continue;
            }
            incident[a as usize].push(b);
            incident[b as usize].push(a);
            if let Some(chain) = r.segments.chains.get(&edge) {
                segments.extend(chain.windows(2).map(|pair| key([pair[0], pair[1]])));
            }
        }
        let mut balls = BTreeMap::new();
        for (i, neighbors) in incident.iter().enumerate() {
            let p = plc.points[i];
            if neighbors.iter().enumerate().any(|(j, &a)| {
                neighbors[..j]
                    .iter()
                    .any(|&b| acute(p, plc.points[a as usize], plc.points[b as usize]))
            }) {
                let radius = 0.25
                    * plc
                        .points
                        .iter()
                        .enumerate()
                        .filter(|&(j, _)| i != j)
                        .map(|(_, &q)| distance(p, q))
                        .fold(f64::INFINITY, f64::min);
                balls.insert(i as u32, radius);
            }
        }
        Ok(Self {
            builder: r.builder,
            index: r.index,
            regions,
            locked: r.constrained.keys().copied().collect(),
            faces: r.constrained,
            polygons: polygon_of,
            segments,
            balls,
        })
    }

    /// Coordinates indexed by stable vertex ID.
    pub(super) fn points(&self) -> &[Point3] {
        self.builder.points()
    }

    /// Cells in deterministic slot order.
    pub(super) fn cells(&self) -> impl Iterator<Item = (usize, Cell, u32)> + '_ {
        self.regions
            .iter()
            .map(|(&slot, &r)| (slot, self.index.cells[&slot].0, r))
    }

    /// Check that a candidate still refers to a live cell.
    pub(super) fn is_live(&self, slot: usize, cell: Cell) -> bool {
        self.index.cells.get(&slot).is_some_and(|&(t, _)| t == cell)
    }

    /// Locate a non-boundary candidate in the intended solid region.
    pub(super) fn locate(&self, p: Point3, region: u32) -> Result<Option<usize>> {
        use super::delaunay3d::Location;
        let slot = match self.builder.locate(p)? {
            Location::Inside(s) | Location::OnBoundaryOf(s) => s as usize,
            Location::Outside => return Ok(None),
        };
        if self.regions.get(&slot) != Some(&region) {
            return Ok(None);
        }
        let tet = self.index.cells[&slot].0.map(|v| self.points()[v as usize]);
        let longest = TET_EDGES
            .into_iter()
            .map(|[a, b]| distance(tet[a], tet[b]))
            .fold(0.0, f64::max);
        let nearest = tet
            .into_iter()
            .map(|q| distance(q, p))
            .fold(f64::INFINITY, f64::min);
        Ok((nearest > 0.015 * longest).then_some(slot))
    }

    /// Insert a candidate inside one region.
    pub(super) fn insert(&mut self, p: Point3, seed: usize) -> Result<()> {
        self.insert_site(p, seed, &BTreeMap::new(), None)
    }

    /// Find a representable split of an edge and its incident subfacets.
    pub(super) fn edge_site(&self, edge: Edge) -> Option<RefinementSite> {
        let &[seed, ..] = self.index.edges.get(&edge)?.as_slice() else {
            return None;
        };
        let [a, b] = edge.map(|v| self.points()[v as usize]);
        let faces: BTreeSet<_> = self.index.edges[&edge]
            .iter()
            .flat_map(|slot| {
                cell_faces(self.index.cells[slot].0)
                    .filter(|f| edge.iter().all(|v| f.contains(v)) && self.faces.contains_key(f))
            })
            .collect();
        if faces.is_empty() {
            return None;
        }
        let mut split = None;
        let protected = edge.map(|v| self.balls.get(&v).copied());
        if let [Some(radius), None] | [None, Some(radius)] = protected {
            let [origin, other] = if protected[0].is_some() {
                [a, b]
            } else {
                [b, a]
            };
            let t = radius / distance(origin, other);
            if (0.25..0.5).contains(&t) {
                let p = lerp(origin, other, t);
                if p != origin && p != other && on_line(a, b, p) {
                    split = Some(p);
                }
            }
        }
        let faces: Vec<_> = faces.into_iter().collect();
        if let Some(point) = split.or_else(|| exact_segment_split(a, b)) {
            return Some(RefinementSite {
                point,
                seed,
                faces,
                surface_edge: None,
            });
        }
        // Binary64 need not contain an interior point on an arbitrary
        // diagonal. Retriangulate its convex planar patch around a rounded
        // midpoint if this edge merely triangulates one PLC polygon.
        let &[f, g] = faces.as_slice() else {
            return None;
        };
        if self.segments.contains(&edge) || self.polygons[&f] != self.polygons[&g] {
            return None;
        }
        let [c, d] = [opposite_vertex(f, &edge)?, opposite_vertex(g, &edge)?]
            .map(|v| self.points()[v as usize]);
        let point = std::array::from_fn(|i| a[i].midpoint(b[i]));
        if side([a, b, c], point) != 0 {
            return None;
        }
        let axis = (0..3).max_by(|&i, &j| {
            let area = |k| orient2d(project(a, k), project(b, k), project(c, k)).abs();
            area(i).total_cmp(&area(j))
        })?;
        let [a, b, c, d, p] = [a, b, c, d, point].map(|p| project(p, axis));
        let opposite = |a, b, c, d| {
            let x = orient2d(a, b, c);
            let y = orient2d(a, b, d);
            x != 0.0 && y != 0.0 && x.is_sign_positive() != y.is_sign_positive()
        };
        if !opposite(a, b, c, d)
            || !opposite(c, d, a, b)
            || !(contains_projected([a, b, c], p, true) || contains_projected([a, b, d], p, true))
        {
            return None;
        }
        Some(RefinementSite {
            point,
            seed,
            faces,
            surface_edge: Some(edge),
        })
    }
    /// Find a strictly interior, exactly coplanar point for a subfacet.
    pub(super) fn face_site(&self, face: Face, preferred: Point3) -> Option<RefinementSite> {
        let seed = *self.index.faces.get(&face)?.first()?;
        let [a, b, c] = face.map(|v| self.points()[v as usize]);
        let axis = (0..3).max_by(|&i, &j| {
            let area = |k| orient2d(project(a, k), project(b, k), project(c, k)).abs();
            area(i).total_cmp(&area(j))
        })?;
        let tri = [a, b, c].map(|p| project(p, axis));
        let mid = |p: Point3, q: Point3| std::array::from_fn(|i| p[i].midpoint(q[i]));
        let p = [
            preferred,
            mid(a, mid(b, c)),
            mid(b, mid(c, a)),
            mid(c, mid(a, b)),
        ]
        .into_iter()
        .find(|&p| {
            p.iter().all(|v| v.is_finite())
                && side([a, b, c], p) == 0
                && contains_projected(tri, project(p, axis), true)
        })?;
        Some(RefinementSite {
            point: p,
            seed,
            faces: vec![face],
            surface_edge: None,
        })
    }

    /// Split a constrained simplex, inheriting the labels of its parent faces.
    pub(super) fn split(&mut self, site: RefinementSite, edge: Option<Edge>) -> Result<()> {
        let RefinementSite {
            point,
            seed,
            faces,
            surface_edge,
        } = site;
        let id = self.points().len() as u32;
        let mut children = BTreeMap::new();
        for face @ [a, b, c] in faces {
            let label = self.faces[&face];
            if let Some([u, v]) = edge {
                let w = opposite_vertex(face, &[u, v])
                    .ok_or_else(|| geometry("split edge leaves its facet"))?;
                children.insert(key([id, u, w]), (face, label));
                children.insert(key([id, v, w]), (face, label));
            } else {
                for tri in [[id, a, b], [id, b, c], [id, c, a]] {
                    children.insert(key(tri), (face, label));
                }
            }
        }
        self.insert_site(point, seed, &children, surface_edge)?;
        if let Some(e @ [a, b]) = edge
            && self.segments.remove(&e)
        {
            self.segments.extend([key([a, id]), key([b, id])]);
        }
        Ok(())
    }

    fn insert_site(
        &mut self,
        p: Point3,
        seed: usize,
        children: &BTreeMap<Face, (Face, u32)>,
        surface_edge: Option<Edge>,
    ) -> Result<()> {
        let split = children.values().map(|&(parent, _)| parent).collect();
        let required = children.keys().copied().collect();
        let owners =
            self.builder
                .refine_insert(p, seed, &self.locked, &split, &required, surface_edge)?;
        let (removed, _) = self.builder.recovery_insertion();
        let new_regions: Vec<_> = owners
            .into_iter()
            .filter_map(|(slot, owner)| {
                let (tet, _) = self.builder.recovery_cell(slot)?;
                (tet[3] != NONE)
                    .then(|| self.regions.get(&owner).map(|&region| (slot, region)))
                    .flatten()
            })
            .collect();
        for slot in removed {
            self.regions.remove(slot);
        }
        self.regions.extend(new_regions);
        self.index.apply_insertion(&self.builder);
        for (&face, &(parent, _)) in children {
            self.polygons.insert(face, self.polygons[&parent]);
        }
        for face in split {
            self.polygons.remove(&face);
            self.faces.remove(&face);
            self.locked.remove(&face);
        }
        for (&face, &(_, label)) in children {
            self.faces.insert(face, label);
            self.locked.insert(face);
        }
        Ok(())
    }

    /// Find any local material wedge that cannot meet the minimum dihedral.
    pub(super) fn check_wedges(&self, floor: f64) -> Result<()> {
        for &edge in &self.segments {
            let Some(slots) = self.index.edges.get(&edge) else {
                return Err(geometry(format!("missing recovered segment {edge:?}")));
            };
            let mut seen = BTreeSet::new();
            for &seed in slots {
                let Some(&region) = self.regions.get(&seed) else {
                    continue;
                };
                let mut stack = vec![seed];
                let mut angle = 0.0;
                while let Some(slot) = stack.pop() {
                    if !seen.insert(slot) {
                        continue;
                    }
                    let (tet, adjacent) = self.index.cells[&slot];
                    let corners = tet.map(|v| self.points()[v as usize]);
                    if let Some(i) = cell_edges(tet).position(|e| e == edge) {
                        angle += super::quality::dihedral_angles(corners)[i].to_degrees();
                    }
                    for (face, next) in cell_faces(tet).zip(adjacent) {
                        if edge.iter().all(|v| face.contains(v))
                            && !self.locked.contains(&face)
                            && self.regions.get(&next) == Some(&region)
                        {
                            stack.push(next);
                        }
                    }
                }
                if angle > 0.0 && angle + 1e-10 < floor {
                    return Err(geometry(format!(
                        "PLC sector at segment {edge:?} is {angle:.6} degrees, below {floor}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Emit the mesh and preserve the IDs of retained acute input vertices.
    pub(super) fn finish(self, plc: &Plc) -> Result<(TetMesh, BTreeSet<u32>)> {
        let by_vertices: BTreeMap<_, _> = self
            .cells()
            .map(|(_, cell, r)| (key(cell), Seed::Region(r)))
            .collect();
        let mesh = self.builder.finish()?;
        let reached: Vec<_> = mesh
            .tets
            .iter()
            .map(|cell| by_vertices.get(&key(*cell)).copied())
            .collect();
        let mut used = vec![false; mesh.points.len()];
        for (cell, region) in mesh.tets.iter().zip(&reached) {
            if region.is_some() {
                for &v in cell {
                    used[v as usize] = true;
                }
            }
        }
        let protected = used
            .into_iter()
            .enumerate()
            .filter(|&(_, used)| used)
            .enumerate()
            .filter_map(|(new, (old, _))| {
                self.balls.contains_key(&(old as u32)).then_some(new as u32)
            })
            .collect();
        let stats = RecoverStats {
            regions: vec![0; plc.region_names.len()],
            ..RecoverStats::default()
        };
        let (out, _) = emit_mesh(plc, mesh, &self.faces, &reached, stats)?;
        Ok((out, protected))
    }
}

pub(super) fn classify_refined(
    plc: &Plc,
    mesh: Delaunay3,
    faces: &BTreeMap<Face, u32>,
    threads: usize,
) -> Result<TetMesh> {
    let reached = par::with_threads(threads, || classify(plc, &mesh, faces))??;
    let stats = RecoverStats {
        regions: vec![0; plc.region_names.len()],
        ..RecoverStats::default()
    };
    emit_mesh(plc, mesh, faces, &reached, stats).map(|(mesh, _)| mesh)
}
