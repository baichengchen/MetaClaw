//! Local tetrahedral flips and vertex relocation for sliver removal.

use std::collections::{BTreeMap, BTreeSet};

use super::predicates::orient3d_sign;
use super::quality::dihedral_angles;
use super::topology::build_topology;
use super::{TET_EDGES, TET_FACES, TetMesh};
use crate::{FemError, Point3, Result, par};

type Edge = [u32; 2];
type Face = [u32; 3];
type Cell = [u32; 4];

pub(super) fn key<const N: usize>(mut ids: [u32; N]) -> [u32; N] {
    ids.sort_unstable();
    ids
}

fn faces(tet: Cell) -> impl Iterator<Item = Face> {
    TET_FACES.map(|f| key(f.map(|i| tet[i]))).into_iter()
}

fn edges(tet: Cell) -> impl Iterator<Item = Edge> {
    TET_EDGES.map(|e| key(e.map(|i| tet[i]))).into_iter()
}

pub(super) fn min_angle(points: [Point3; 4]) -> f64 {
    let angles = dihedral_angles(points);
    if angles.iter().any(|a| !a.is_finite()) {
        return 0.0;
    }
    angles
        .into_iter()
        .fold(f64::INFINITY, f64::min)
        .to_degrees()
}

#[derive(Default)]
struct Incidence {
    faces: BTreeMap<Face, BTreeSet<usize>>,
    edges: BTreeMap<Edge, BTreeSet<usize>>,
    vertices: Vec<BTreeSet<usize>>,
}

fn update<K: Copy + Ord>(map: &mut BTreeMap<K, BTreeSet<usize>>, item: K, slot: usize, add: bool) {
    if add {
        map.entry(item).or_default().insert(slot);
    } else if let Some(slots) = map.get_mut(&item) {
        slots.remove(&slot);
        if slots.is_empty() {
            map.remove(&item);
        }
    }
}

impl Incidence {
    fn update(&mut self, tet: Cell, slot: usize, add: bool) {
        for face in faces(tet) {
            update(&mut self.faces, face, slot, add);
        }
        for edge in edges(tet) {
            update(&mut self.edges, edge, slot, add);
        }
        for v in tet {
            if add {
                self.vertices[v as usize].insert(slot);
            } else {
                self.vertices[v as usize].remove(&slot);
            }
        }
    }
}

type Constraint<'a> = dyn Fn(Cell, [Point3; 4], u32) -> bool + Sync + 'a;

struct Optimizer<'a> {
    mesh: &'a mut TetMesh,
    fixed_faces: BTreeSet<Face>,
    fixed_points: Vec<bool>,
    index: Incidence,
    free: Vec<usize>,
    valid: &'a Constraint<'a>,
}

impl Optimizer<'_> {
    fn coordinates(&self, tet: Cell) -> [Point3; 4] {
        tet.map(|v| self.mesh.points[v as usize])
    }

    fn angle(&self, slot: usize) -> f64 {
        min_angle(self.coordinates(self.mesh.tets[slot]))
    }

    fn cavity_boundary(&self, cells: impl IntoIterator<Item = Cell>) -> Option<BTreeMap<Face, i8>> {
        let mut sides = BTreeMap::new();
        let mut paired = BTreeSet::new();
        for tet in cells {
            for (face, opposite) in faces(tet).zip(tet) {
                if paired.contains(&face) {
                    return None;
                }
                let [a, b, c] = face.map(|v| self.mesh.points[v as usize]);
                let sign = orient3d_sign(a, b, c, self.mesh.points[opposite as usize]);
                if let Some(other) = sides.remove(&face) {
                    if other == sign || self.fixed_faces.contains(&face) {
                        return None;
                    }
                    paired.insert(face);
                } else {
                    sides.insert(face, sign);
                }
            }
        }
        Some(sides)
    }

    fn flip(&mut self, old: &BTreeSet<usize>, mut new: Vec<Cell>) -> bool {
        let Some(&first) = old.first() else {
            return false;
        };
        let region = self.mesh.tet_region[first];
        if old.iter().any(|&s| self.mesh.tet_region[s] != region) {
            return false;
        }
        let before = old
            .iter()
            .map(|&s| self.angle(s))
            .fold(f64::INFINITY, f64::min);
        let mut unique = BTreeSet::new();
        for tet in &mut new {
            if !unique.insert(key(*tet)) {
                return false;
            }
            let mut q = self.coordinates(*tet);
            match orient3d_sign(q[0], q[1], q[2], q[3]) {
                0 => return false,
                -1 => {
                    tet.swap(2, 3);
                    q.swap(2, 3);
                }
                _ => {}
            }
            if min_angle(q) <= before + 1e-8 || !(self.valid)(*tet, q, region) {
                return false;
            }
        }
        let Some(boundary) = self.cavity_boundary(old.iter().map(|&s| self.mesh.tets[s])) else {
            return false;
        };
        if self.cavity_boundary(new.iter().copied()).as_ref() != Some(&boundary) {
            return false;
        }
        // Matching oriented boundary and positive cells certifies the patch.
        // Also reject any new interior edge or face with an outside owner.
        let rim_edges: BTreeSet<_> = boundary
            .keys()
            .flat_map(|&[a, b, c]| [[a, b], [a, c], [b, c]])
            .collect();
        for &tet in &new {
            if edges(tet).any(|e| {
                !rim_edges.contains(&e)
                    && self.index.edges.get(&e).is_some_and(|s| !s.is_subset(old))
            }) || faces(tet).any(|f| {
                !boundary.contains_key(&f)
                    && self.index.faces.get(&f).is_some_and(|s| !s.is_subset(old))
            }) {
                return false;
            }
        }
        for &s in old {
            self.index.update(self.mesh.tets[s], s, false);
            self.mesh.tets[s] = [u32::MAX; 4];
            self.free.push(s);
        }
        for tet in new {
            let slot = if let Some(slot) = self.free.pop() {
                self.mesh.tets[slot] = tet;
                self.mesh.tet_region[slot] = region;
                slot
            } else {
                let slot = self.mesh.tets.len();
                self.mesh.tets.push(tet);
                self.mesh.tet_region.push(region);
                slot
            };
            self.index.update(tet, slot, true);
        }
        true
    }

    fn flip_at(&mut self, tet: Cell) -> bool {
        for face @ [a, b, c] in faces(tet) {
            let owners = &self.index.faces[&face];
            if owners.len() != 2 || self.fixed_faces.contains(&face) {
                continue;
            }
            let mut apex = owners
                .iter()
                .filter_map(|&s| self.mesh.tets[s].into_iter().find(|v| !face.contains(v)));
            if let (Some(p), Some(q)) = (apex.next(), apex.next()) {
                let old = owners.clone();
                if self.flip(&old, vec![[p, q, a, b], [p, q, b, c], [p, q, c, a]]) {
                    return true;
                }
            }
        }
        for edge @ [p, q] in edges(tet) {
            let owners = &self.index.edges[&edge];
            if !(3..=4).contains(&owners.len()) {
                continue;
            }
            let old = owners.clone();
            let ring: Vec<_> = owners
                .iter()
                .flat_map(|&s| self.mesh.tets[s])
                .filter(|v| !edge.contains(v))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            match *ring.as_slice() {
                [a, b, c] if old.len() == 3 => {
                    if self.flip(&old, vec![[p, a, b, c], [q, a, b, c]]) {
                        return true;
                    }
                }
                [a, b, c, d] if old.len() == 4 => {
                    let ring = [a, b, c, d];
                    for [i, j] in TET_EDGES {
                        let [a, b] = [ring[i], ring[j]];
                        if self.index.edges.contains_key(&key([a, b])) {
                            continue;
                        }
                        let mut opposite = ring.into_iter().filter(|v| *v != a && *v != b);
                        if let (Some(c), Some(d)) = (opposite.next(), opposite.next())
                            && self.flip(
                                &old,
                                vec![[a, b, p, c], [a, b, c, q], [a, b, q, d], [a, b, d, p]],
                            )
                        {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn relocate(&mut self, v: u32, perturb: bool) -> bool {
        let id = v as usize;
        let star = &self.index.vertices[id];
        if self.fixed_points[id] || star.is_empty() {
            return false;
        }
        let neighbors: BTreeSet<_> = star
            .iter()
            .flat_map(|&s| self.mesh.tets[s])
            .filter(|&w| v != w)
            .collect();
        let origin = self.mesh.points[id];
        let mut offset = [0.0; 3];
        let mut shortest = f64::INFINITY;
        for w in neighbors.iter().copied() {
            let d = super::refine3d::sub(self.mesh.points[w as usize], origin);
            shortest = shortest.min(super::refine3d::norm(d));
            for i in 0..3 {
                offset[i] += d[i] / neighbors.len() as f64;
            }
        }
        let mut best = origin;
        let mut score = star
            .iter()
            .map(|&s| self.angle(s))
            .fold(f64::INFINITY, f64::min);
        let mut trial = |delta: Point3| {
            let candidate = std::array::from_fn(|i| origin[i] + delta[i]);
            if candidate == origin || candidate.iter().any(|x| !x.is_finite()) {
                return;
            }
            let mut angle = f64::INFINITY;
            for &s in star {
                let tet = self.mesh.tets[s];
                let q = tet.map(|w| {
                    if w == v {
                        candidate
                    } else {
                        self.mesh.points[w as usize]
                    }
                });
                if orient3d_sign(q[0], q[1], q[2], q[3]) <= 0
                    || !(self.valid)(tet, q, self.mesh.tet_region[s])
                {
                    return;
                }
                angle = angle.min(min_angle(q));
                if angle <= score + 1e-8 {
                    return;
                }
            }
            best = candidate;
            score = angle;
        };
        if perturb {
            for factor in [0.2, 0.1, 0.05, 0.025, 0.0125] {
                let step = shortest * factor;
                for x in [-1, 0, 1] {
                    for y in [-1, 0, 1] {
                        for z in [-1, 0, 1] {
                            let direction = [x, y, z].map(f64::from);
                            let length = super::refine3d::norm(direction);
                            if length != 0.0 {
                                trial(direction.map(|d| d * step / length));
                            }
                        }
                    }
                }
            }
        } else {
            for t in [1.0, 0.5, 0.25, 0.125] {
                trial(offset.map(|d| d * t));
            }
        }
        self.mesh.points[id] = best;
        best != origin
    }
}

/// Improve poor dihedrals by certified local flips and interior vertex moves.
/// All labelled faces, supplied protected faces and material interfaces stay
/// fixed. Returns the number of accepted changes.
pub fn improve_slivers(
    mesh: &mut TetMesh,
    protected_faces: &[[u32; 3]],
    target_deg: f64,
    threads: usize,
) -> Result<usize> {
    improve_with_limits(mesh, protected_faces, target_deg, threads, &|_, _, _| true)
}

/// Sliver removal with a per-cell admission constraint for changed cells.
pub(super) fn improve_with_limits(
    mesh: &mut TetMesh,
    protected_faces: &[Face],
    target_deg: f64,
    threads: usize,
    valid: &Constraint<'_>,
) -> Result<usize> {
    if !target_deg.is_finite() || target_deg <= 0.0 || target_deg >= 180.0 {
        return Err(FemError::Invalid("invalid sliver target angle".into()));
    }
    par::with_threads(threads, || {
        let topology = build_topology(mesh)?;
        let mut fixed_faces: BTreeSet<_> = mesh.boundary_tris.iter().copied().map(key).collect();
        for &f in protected_faces {
            let f = key(f);
            if topology.faces.binary_search(&f).is_err() {
                return Err(FemError::Invalid(format!(
                    "protected face {f:?} is not a mesh face"
                )));
            }
            fixed_faces.insert(f);
        }
        for (i, &[a, b]) in topology.face_tets.iter().enumerate() {
            if b == crate::NONE || mesh.tet_region[a as usize] != mesh.tet_region[b as usize] {
                fixed_faces.insert(topology.faces[i]);
            }
        }
        let mut fixed_points = vec![false; mesh.points.len()];
        for &v in fixed_faces.iter().flatten() {
            fixed_points[v as usize] = true;
        }
        let mut index = Incidence {
            vertices: vec![BTreeSet::new(); mesh.points.len()],
            ..Incidence::default()
        };
        let has_slivers = par::map_chunks(mesh.tets.len(), par::DEFAULT_CHUNK, |r| {
            r.into_iter()
                .any(|i| min_angle(mesh.tets[i].map(|v| mesh.points[v as usize])) < target_deg)
        })
        .into_iter()
        .any(|b| b);
        if !has_slivers {
            return Ok(0);
        }
        drop(topology);
        for (slot, &tet) in mesh.tets.iter().enumerate() {
            index.update(tet, slot, true);
        }
        let mut optimizer = Optimizer {
            mesh,
            fixed_faces,
            fixed_points,
            index,
            free: Vec::new(),
            valid,
        };
        let mut changes = 0;
        for _ in 0..12 {
            let before = changes;
            let batches = par::map_chunks(optimizer.mesh.tets.len(), par::DEFAULT_CHUNK, |range| {
                range
                    .filter_map(|slot| {
                        let tet = optimizer.mesh.tets[slot];
                        if tet[0] == u32::MAX {
                            return None;
                        }
                        let angle = optimizer.angle(slot);
                        (angle < target_deg).then_some((angle, slot, tet))
                    })
                    .collect::<Vec<_>>()
            });
            let mut poor: Vec<_> = batches.into_iter().flatten().collect();
            poor.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| key(a.2).cmp(&key(b.2))));
            let mut moved = BTreeSet::new();
            for (_, slot, tet) in poor {
                if optimizer.mesh.tets[slot] != tet || optimizer.angle(slot) >= target_deg {
                    continue;
                }
                if optimizer.flip_at(tet) {
                    changes += 1;
                } else {
                    for v in key(tet) {
                        if moved.insert(v)
                            && (optimizer.relocate(v, false) || optimizer.relocate(v, true))
                        {
                            changes += 1;
                        }
                    }
                }
            }
            if changes == before {
                break;
            }
        }
        let mut regions = optimizer.mesh.tet_region.iter();
        let kept: Vec<_> = optimizer
            .mesh
            .tets
            .iter()
            .copied()
            .zip(&mut regions)
            .filter_map(|(t, &r)| (t[0] != u32::MAX).then_some((t, r)))
            .collect();
        (optimizer.mesh.tets, optimizer.mesh.tet_region) = kept.into_iter().unzip();
        build_topology(optimizer.mesh)?;
        Ok(changes)
    })?
}
