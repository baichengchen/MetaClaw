//! Incremental three-dimensional Delaunay tetrahedralization.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use super::TET_FACES;
use super::predicates::{insphere, orient2d, orient3d};
use crate::{FemError, NONE, Point3, Result};

const NO_TET: usize = usize::MAX;
const WALK_SEED: u64 = 0xDE1A_0003_0000_0001;
const BRIO_SEED: u64 = 0xB510_0003_0000_0001;
const HILBERT_BITS: u32 = 21;

/// A compact, positively oriented Delaunay tetrahedralization.
#[derive(Clone, Debug, PartialEq)]
pub struct Delaunay3 {
    /// Input points in the order in which their IDs were assigned.
    pub points: Vec<Point3>,
    /// Positively oriented tetrahedra, indexed into `points`.
    pub tets: Vec<[u32; 4]>,
    /// Neighbors opposite each local vertex, with [`NONE`] on the hull.
    pub neighbors: Vec<[u32; 4]>,
}

/// The position of a query point relative to the current triangulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    /// Strictly inside the indicated finite tetrahedron.
    Inside(u32),
    /// On a face, edge or vertex of the indicated finite tetrahedron.
    OnBoundaryOf(u32),
    /// Outside the tetrahedralized region, including before a tetrahedron exists.
    Outside,
}

/// A builder that assigns point IDs in call order and maintains a Delaunay mesh.
#[derive(Default)]
pub struct Delaunay3Builder {
    points: Vec<Point3>,
    point_keys: HashSet<[u64; 3]>,
    state: BuilderState,
}

#[derive(Clone, Default)]
struct BuilderState {
    // Before initialization, keep the insertion order and an affine basis of
    // at most three points. After initialization, the topology owns all tets.
    pending: Vec<u32>,
    basis: Vec<u32>,
    mesh: Option<Triangulation>,
}

impl Delaunay3Builder {
    /// Creates an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a finite point and returns its ID. Exact duplicates are invalid.
    pub fn insert(&mut self, p: Point3) -> Result<u32> {
        check_point(p)?;
        let key = point_key(p);
        if self.point_keys.contains(&key) {
            return Err(FemError::Invalid("duplicate point".into()));
        }
        check_count(self.points.len(), 1)?;
        let id = self.points.len() as u32;
        self.points.push(p);
        if let Err(error) = self.state.insert(&self.points, id) {
            self.points.pop();
            return Err(error);
        }
        self.point_keys.insert(key);
        Ok(id)
    }

    /// Inserts a batch in BRIO and Hilbert order, returning IDs in input order.
    pub fn insert_all(&mut self, pts: &[Point3]) -> Result<Vec<u32>> {
        let first = self.points.len();
        check_count(first, pts.len())?;
        let mut keys = HashSet::with_capacity(pts.len());
        for &p in pts {
            check_point(p)?;
            let key = point_key(p);
            if self.point_keys.contains(&key) || !keys.insert(key) {
                return Err(FemError::Invalid("duplicate point".into()));
            }
        }
        if pts.is_empty() {
            return Ok(Vec::new());
        }

        let mut state = self.state.clone();
        self.points.extend_from_slice(pts);
        for offset in brio_order(pts) {
            if let Err(error) = state.insert(&self.points, (first + offset) as u32) {
                self.points.truncate(first);
                return Err(error);
            }
        }
        self.state = state;
        self.point_keys.extend(keys);
        Ok((first as u32..self.points.len() as u32).collect())
    }

    /// Locates a finite query point, using current tetrahedron slot indices.
    pub fn locate(&self, p: Point3) -> Result<Location> {
        check_point(p)?;
        let Some(mesh) = &self.state.mesh else {
            return Ok(Location::Outside);
        };
        let mut random = mesh.walk_random;
        match mesh.walk(&self.points, p, &mut random)? {
            Walk::Finite(slot, boundary) => {
                let id = u32::try_from(slot)
                    .ok()
                    .filter(|&id| id != NONE)
                    .ok_or_else(|| FemError::Refused("tetrahedron index exceeds u32".into()))?;
                Ok(if boundary {
                    Location::OnBoundaryOf(id)
                } else {
                    Location::Inside(id)
                })
            }
            Walk::Ghost(_) => Ok(Location::Outside),
        }
    }

    /// Returns the number of inserted points, including buffered points.
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    /// Drops the ghost tets and compacts finite tets and their neighbors.
    pub fn finish(self) -> Result<Delaunay3> {
        let mesh = self
            .state
            .mesh
            .ok_or_else(|| FemError::Geometry("degenerate point set".into()))?;
        let mut finite: Vec<_> = mesh
            .tets
            .iter()
            .enumerate()
            .filter(|(_, tet)| tet.is_finite())
            .map(|(slot, tet)| {
                let mut key = tet.vertices;
                key.sort_unstable();
                (key, slot)
            })
            .collect();
        check_count(0, finite.len())?;
        finite.sort_unstable();

        let mut compact = vec![NONE; mesh.tets.len()];
        for (id, &(_, slot)) in finite.iter().enumerate() {
            compact[slot] = id as u32;
        }
        let mut tets = Vec::with_capacity(finite.len());
        let mut neighbors = Vec::with_capacity(finite.len());
        for (mut vertices, slot) in finite {
            let tet = &mesh.tets[slot];
            let mut order = vertices.map(|vertex| local_vertex(tet.vertices, vertex));
            if odd_permutation(order) {
                vertices.swap(2, 3);
                order.swap(2, 3);
            }
            tets.push(vertices);
            neighbors.push(order.map(|local| compact[tet.neighbors[local]]));
        }
        Ok(Delaunay3 {
            points: self.points,
            tets,
            neighbors,
        })
    }
}

/// Builds the Delaunay tetrahedralization of a point set using batch insertion.
pub fn delaunay3d(points: &[Point3]) -> Result<Delaunay3> {
    let mut builder = Delaunay3Builder::new();
    builder.insert_all(points)?;
    builder.finish()
}

impl BuilderState {
    fn insert(&mut self, points: &[Point3], id: u32) -> Result<()> {
        if let Some(mesh) = &mut self.mesh {
            return mesh.insert(points, id);
        }

        let p = points[id as usize];
        match self.basis.as_slice() {
            [] | [_] => self.basis.push(id),
            &[a, b] => {
                let (a, b) = (points[a as usize], points[b as usize]);
                if [(0, 1), (1, 2), (2, 0)]
                    .iter()
                    .any(|&(i, j)| orient2d([a[i], a[j]], [b[i], b[j]], [p[i], p[j]]) != 0.0)
                {
                    self.basis.push(id);
                }
            }
            &[a, b, c] => {
                let orientation = orient3d(
                    points[a as usize],
                    points[b as usize],
                    points[c as usize],
                    p,
                );
                if orientation != 0.0 {
                    let mut vertices = [a, b, c, id];
                    if orientation < 0.0 {
                        vertices.swap(0, 1);
                    }
                    let mut mesh = Triangulation::new(vertices);
                    for &buffered in &self.pending {
                        if !vertices.contains(&buffered) {
                            mesh.insert(points, buffered)?;
                        }
                    }
                    self.mesh = Some(mesh);
                    self.pending = Vec::new();
                    self.basis = Vec::new();
                    return Ok(());
                }
            }
            _ => debug_assert!(false, "the pending affine basis has at most three points"),
        }
        self.pending.push(id);
        Ok(())
    }
}

// A live slot has four reciprocal neighbors. Finite tets are positive. For a
// ghost, vertex 3 is NONE and the first three vertices face outward from the
// hull. This gives consistent face orientations throughout the closed complex.
// Vacant slots have all vertices NONE and belong to the free list.
#[derive(Clone, Copy)]
struct Tet {
    vertices: [u32; 4],
    neighbors: [usize; 4],
    visited: u64,
    conflict: bool,
}

impl Tet {
    fn new(vertices: [u32; 4]) -> Self {
        Self {
            vertices,
            neighbors: [NO_TET; 4],
            visited: 0,
            conflict: false,
        }
    }

    fn is_finite(self) -> bool {
        self.vertices[3] != NONE
    }
}

#[derive(Clone)]
struct Triangulation {
    tets: Vec<Tet>,
    free: Vec<usize>,
    hint: usize,
    walk_random: SplitMix64,
    epoch: u64,
    scratch: Cavity,
}

#[derive(Clone, Default)]
struct Cavity {
    removed: Vec<usize>,
    replacement: Vec<Replacement>,
    facets: HashMap<[u32; 3], (usize, usize)>,
    slots: Vec<usize>,
}

#[derive(Clone)]
struct Replacement {
    tet: Tet,
    boundary: usize,
    exterior: (usize, usize),
}

enum Walk {
    Finite(usize, bool),
    Ghost(usize),
}

impl Triangulation {
    fn new(vertices: [u32; 4]) -> Self {
        let mut tets = vec![Tet::new(vertices)];
        let mut facets = HashMap::new();
        for face in 0..4 {
            let [a, b, c] = oriented_face(vertices, face);
            let ghost = tets.len();
            let mut tet = Tet::new([b, a, c, NONE]);
            tet.neighbors[3] = 0;
            tets[0].neighbors[face] = ghost;
            tets.push(tet);
            for local in 0..3 {
                let key = face_key(tet.vertices, local);
                if let Some((other, opposite)) = facets.remove(&key) {
                    tets[ghost].neighbors[local] = other;
                    tets[other].neighbors[opposite] = ghost;
                } else {
                    facets.insert(key, (ghost, local));
                }
            }
        }
        debug_assert!(facets.is_empty());
        Self {
            tets,
            free: Vec::new(),
            hint: 0,
            walk_random: SplitMix64(WALK_SEED),
            epoch: 0,
            scratch: Cavity::default(),
        }
    }

    fn walk(&self, points: &[Point3], p: Point3, random: &mut SplitMix64) -> Result<Walk> {
        let mut slot = self.hint;
        let mut previous = NO_TET;
        for _ in 0..self.tets.len() {
            let tet = self.tets[slot];
            if !tet.is_finite() {
                return Ok(Walk::Ghost(slot));
            }
            let vertices = tet.vertices.map(|id| points[id as usize]);
            let start = (random.next() & 3) as usize;
            let mut on_boundary = false;
            let mut next = NO_TET;
            for offset in 0..4 {
                let face = (start + offset) % 4;
                if tet.neighbors[face] == previous {
                    continue;
                }
                let sign = replacement_sign(vertices, face, p);
                if sign < 0.0 {
                    next = tet.neighbors[face];
                    break;
                }
                on_boundary |= sign == 0.0;
            }
            if next == NO_TET {
                return Ok(Walk::Finite(slot, on_boundary));
            }
            previous = slot;
            slot = next;
        }

        // Bound the visibility walk even if a degenerate configuration cycles.
        for (slot, tet) in self.tets.iter().enumerate() {
            if tet.is_finite() {
                let vertices = tet.vertices.map(|id| points[id as usize]);
                let signs: [f64; 4] =
                    std::array::from_fn(|face| replacement_sign(vertices, face, p));
                if signs.iter().all(|&sign| sign >= 0.0) {
                    return Ok(Walk::Finite(slot, signs.contains(&0.0)));
                }
            } else if tet.vertices[0] != NONE {
                let [a, b, c, _] = tet.vertices;
                if orient3d(
                    points[a as usize],
                    points[b as usize],
                    points[c as usize],
                    p,
                ) > 0.0
                {
                    return Ok(Walk::Ghost(slot));
                }
            }
        }
        Err(FemError::Geometry(
            "point location found no tetrahedron or visible hull face".into(),
        ))
    }

    fn insert(&mut self, points: &[Point3], id: u32) -> Result<()> {
        let p = points[id as usize];
        let mut random = self.walk_random;
        let seed = match self.walk(points, p, &mut random)? {
            Walk::Finite(slot, _) | Walk::Ghost(slot) => slot,
        };
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for tet in &mut self.tets {
                tet.visited = 0;
            }
            self.epoch = 1;
        }

        // A containing finite tet or a strictly visible ghost is in conflict.
        self.scratch.removed.clear();
        self.scratch.removed.push(seed);
        self.tets[seed].visited = self.epoch;
        self.tets[seed].conflict = true;
        let mut head = 0;
        while head < self.scratch.removed.len() {
            let slot = self.scratch.removed[head];
            head += 1;
            for neighbor in self.tets[slot].neighbors {
                if self.tets[neighbor].visited == self.epoch {
                    continue;
                }
                let conflict = self.in_conflict(points, neighbor, p);
                self.tets[neighbor].visited = self.epoch;
                self.tets[neighbor].conflict = conflict;
                if conflict {
                    self.scratch.removed.push(neighbor);
                }
            }
        }

        self.stage_cavity(id)?;
        self.replace_cavity();
        self.walk_random = random;
        Ok(())
    }

    fn in_conflict(&self, points: &[Point3], slot: usize, p: Point3) -> bool {
        let tet = self.tets[slot];
        let [a, b, c, d] = tet.vertices;
        let [a, b, c] = [a, b, c].map(|id| points[id as usize]);
        if tet.is_finite() {
            let d = points[d as usize];
            let sign = insphere(a, b, c, d, p);
            if sign != 0.0 {
                return sign > 0.0;
            }
            return symbolic_conflict([a, b, c, d], [a, b, c, d, p], p);
        }

        let sign = orient3d(a, b, c, p);
        if sign != 0.0 {
            return sign > 0.0;
        }
        let finite = self.tets[tet.neighbors[3]];
        let apex = local_neighbor(finite, slot);
        coplanar_ghost_conflict([b, a, c], points[finite.vertices[apex] as usize], p)
    }

    // Stage all links before changing the live topology. The three faces that
    // contain the new point are paired by unordered vertex IDs, including NONE.
    fn stage_cavity(&mut self, id: u32) -> Result<()> {
        let cavity = &mut self.scratch;
        cavity.replacement.clear();
        cavity.facets.clear();
        for &slot in &cavity.removed {
            let tet = self.tets[slot];
            for (face, neighbor) in tet.neighbors.into_iter().enumerate() {
                let exterior = self.tets[neighbor];
                if exterior.visited == self.epoch && exterior.conflict {
                    continue;
                }
                let [a, b, c] = oriented_face(tet.vertices, face);
                let mut vertices = [a, b, c, id];
                let mut boundary = 3;
                if let Some(ghost) = vertices.iter().position(|&vertex| vertex == NONE) {
                    vertices.swap(ghost, 3);
                    vertices.swap((ghost + 1) % 3, (ghost + 2) % 3);
                    boundary = ghost;
                }
                let index = cavity.replacement.len();
                cavity.replacement.push(Replacement {
                    tet: Tet::new(vertices),
                    boundary,
                    exterior: (neighbor, local_neighbor(exterior, slot)),
                });
                for local in (0..4).filter(|&local| local != boundary) {
                    let key = face_key(vertices, local);
                    if let Some((other, opposite)) = cavity.facets.remove(&key) {
                        cavity.replacement[index].tet.neighbors[local] = other;
                        cavity.replacement[other].tet.neighbors[opposite] = index;
                    } else {
                        cavity.facets.insert(key, (index, local));
                    }
                }
            }
        }
        if cavity.replacement.is_empty() || !cavity.facets.is_empty() {
            return Err(FemError::Geometry(
                "Delaunay cavity boundary did not close".into(),
            ));
        }
        Ok(())
    }

    fn replace_cavity(&mut self) {
        let cavity = &mut self.scratch;
        for &slot in &cavity.removed {
            self.tets[slot] = Tet::new([NONE; 4]);
            self.free.push(slot);
        }
        cavity.slots.clear();
        for _ in &cavity.replacement {
            let slot = self.free.pop().unwrap_or_else(|| {
                self.tets.push(Tet::new([NONE; 4]));
                self.tets.len() - 1
            });
            cavity.slots.push(slot);
        }
        for (&slot, replacement) in cavity.slots.iter().zip(&cavity.replacement) {
            let mut tet = replacement.tet;
            let (outside, opposite) = replacement.exterior;
            for (local, neighbor) in tet.neighbors.iter_mut().enumerate() {
                *neighbor = if local == replacement.boundary {
                    outside
                } else {
                    cavity.slots[*neighbor]
                };
            }
            self.tets[outside].neighbors[opposite] = slot;
            self.tets[slot] = tet;
            if tet.is_finite() {
                self.hint = slot;
            }
        }
    }
}

fn check_point(p: Point3) -> Result<()> {
    if p.into_iter().all(f64::is_finite) {
        Ok(())
    } else {
        Err(FemError::Invalid("nonfinite coordinate".into()))
    }
}

fn check_count(current: usize, added: usize) -> Result<()> {
    if added > NONE as usize - current {
        Err(FemError::Refused("mesh exceeds u32 indexing".into()))
    } else {
        Ok(())
    }
}

fn point_key(p: Point3) -> [u64; 3] {
    p.map(|x| if x == 0.0 { 0 } else { x.to_bits() })
}

fn compare_points(a: Point3, b: Point3) -> Ordering {
    for (a, b) in a.into_iter().zip(b) {
        if a < b {
            return Ordering::Less;
        }
        if a > b {
            return Ordering::Greater;
        }
    }
    Ordering::Equal
}

fn oriented_face(vertices: [u32; 4], face: usize) -> [u32; 3] {
    let mut result = TET_FACES[face].map(|local| vertices[local]);
    if face.is_multiple_of(2) {
        result.swap(0, 1);
    }
    result
}

fn face_key(vertices: [u32; 4], face: usize) -> [u32; 3] {
    let mut key = TET_FACES[face].map(|local| vertices[local]);
    key.sort_unstable();
    key
}

fn local_vertex(vertices: [u32; 4], vertex: u32) -> usize {
    let local = vertices.iter().position(|&id| id == vertex);
    debug_assert!(local.is_some());
    local.unwrap_or(0)
}

fn local_neighbor(tet: Tet, slot: usize) -> usize {
    let local = tet.neighbors.iter().position(|&neighbor| neighbor == slot);
    debug_assert!(local.is_some());
    local.unwrap_or(0)
}

fn odd_permutation(order: [usize; 4]) -> bool {
    let mut odd = false;
    for (i, &vertex) in order.iter().enumerate() {
        for &after in &order[i + 1..] {
            odd ^= vertex > after;
        }
    }
    odd
}

fn replacement_sign(mut vertices: [Point3; 4], local: usize, p: Point3) -> f64 {
    vertices[local] = p;
    let [a, b, c, d] = vertices;
    orient3d(a, b, c, d)
}

/// For a coplanar query, the sphere of the positively oriented tetrahedron
/// formed with the adjacent finite apex meets the facet plane in its exact
/// circumcircle. Coordinate projection can turn an oblique circle into an
/// ellipse. On an exact tie, perturb the four coplanar points in descending
/// lexicographic order and compare replacement orientations through that apex.
fn coplanar_ghost_conflict(tri: [Point3; 3], apex: Point3, p: Point3) -> bool {
    let [a, b, c] = tri;
    let sign = insphere(a, b, c, apex, p);
    if sign != 0.0 {
        return sign > 0.0;
    }
    symbolic_conflict([a, b, c, apex], [a, b, c, p], p)
}

// The two largest points decide a zero determinant under the lexicographic
// lifting perturbation. The last point in the input array is the query.
fn symbolic_conflict<const N: usize>(
    vertices: [Point3; 4],
    points: [Point3; N],
    p: Point3,
) -> bool {
    let mut order: [usize; N] = std::array::from_fn(|i| i);
    order.sort_unstable_by(|&a, &b| compare_points(points[a], points[b]));
    for &local in order.iter().rev().take(2) {
        if local == N - 1 {
            return false;
        }
        let sign = replacement_sign(vertices, local, p);
        if sign != 0.0 {
            return sign > 0.0;
        }
    }
    false
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn brio_order(points: &[Point3]) -> Vec<usize> {
    let mut low = points[0];
    let mut high = points[0];
    for p in &points[1..] {
        for (axis, &coordinate) in p.iter().enumerate() {
            low[axis] = low[axis].min(coordinate);
            high[axis] = high[axis].max(coordinate);
        }
    }
    let mut keys: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(id, p)| {
            let cell = std::array::from_fn(|axis| quantize(p[axis], low[axis], high[axis]));
            (hilbert_key(cell), id)
        })
        .collect();
    let mut random = SplitMix64(BRIO_SEED);
    for i in (1..keys.len()).rev() {
        keys.swap(i, (random.next() % (i as u64 + 1)) as usize);
    }
    let mut start = 0;
    let mut size = 1_000_usize;
    while start < keys.len() {
        let end = start.saturating_add(size).min(keys.len());
        keys[start..end].sort_unstable();
        start = end;
        size = size.saturating_mul(2);
    }
    keys.into_iter().map(|(_, id)| id).collect()
}

fn quantize(value: f64, low: f64, high: f64) -> u32 {
    const CELLS: u32 = 1 << HILBERT_BITS;
    let span = high - low;
    let unit = if span == 0.0 {
        0.0
    } else if span.is_finite() {
        (value - low) / span
    } else {
        (value * 0.5 - low * 0.5) / (high * 0.5 - low * 0.5)
    };
    ((unit * f64::from(CELLS)) as u32).min(CELLS - 1)
}

fn hilbert_key(mut axes: [u32; 3]) -> u64 {
    // Skilling's axes-to-transpose transform, followed by bit interleaving.
    for bit in (1..HILBERT_BITS).rev() {
        let high = 1 << bit;
        let mask = high - 1;
        if axes[0] & high != 0 {
            axes[0] ^= mask;
        }
        for axis in [1, 2] {
            if axes[axis] & high != 0 {
                axes[0] ^= mask;
            } else {
                let exchange = (axes[0] ^ axes[axis]) & mask;
                axes[0] ^= exchange;
                axes[axis] ^= exchange;
            }
        }
    }
    axes[1] ^= axes[0];
    axes[2] ^= axes[1];
    let mut mask = 0;
    for bit in (1..HILBERT_BITS).rev() {
        let high = 1 << bit;
        if axes[2] & high != 0 {
            mask ^= high - 1;
        }
    }
    let axes = axes.map(|axis| axis ^ mask);
    let mut key = 0;
    for bit in (0..HILBERT_BITS).rev() {
        for axis in axes {
            key = (key << 1) | u64::from((axis >> bit) & 1);
        }
    }
    key
}

// ---- W2-19 additions (boundary recovery support) ----

use std::collections::{BTreeSet, hash_map::Entry};

type RecoveryFace = [u32; 3];
type RecoveryEdge = [u32; 2];

impl Delaunay3Builder {
    /// Points indexed by the stable vertex IDs used in the recovery cells.
    pub(crate) fn points(&self) -> &[Point3] {
        &self.points
    }

    /// Save the triangulation before attempting a series of recovery patches.
    pub(crate) fn recovery_snapshot(&self) -> Self {
        Self {
            points: self.points.clone(),
            point_keys: self.point_keys.clone(),
            state: self.state.clone(),
        }
    }

    /// Live cells in slot order, with opposite-face adjacency and hull ghosts.
    /// A ghost has NONE as its fourth vertex. Slots are stable until mutation.
    pub(crate) fn recovery_cells(
        &self,
    ) -> impl Iterator<Item = (usize, [u32; 4], [usize; 4])> + '_ {
        self.state
            .mesh
            .iter()
            .flat_map(|mesh| mesh.tets.iter().enumerate())
            .filter(|(_, tet)| tet.vertices[0] != NONE)
            .map(|(slot, tet)| (slot, tet.vertices, tet.neighbors))
    }

    /// Inspect a live cell's vertices and opposite-face adjacency by slot.
    pub(crate) fn recovery_cell(&self, slot: usize) -> Option<([u32; 4], [usize; 4])> {
        self.state
            .mesh
            .as_ref()?
            .tets
            .get(slot)
            .filter(|tet| tet.vertices[0] != NONE)
            .map(|tet| (tet.vertices, tet.neighbors))
    }

    /// Removed and installed cell slots, read immediately after a successful
    /// single-point insertion into an initialized triangulation.
    pub(crate) fn recovery_insertion(&self) -> (&[usize], &[usize]) {
        self.state.mesh.as_ref().map_or((&[], &[]), |mesh| {
            (&mesh.scratch.removed, &mesh.scratch.slots)
        })
    }

    /// Replace a cavity after checking its oriented boundary and internal links.
    /// Finite tetrahedra are reoriented. Ghosts take their orientation from the
    /// finite tetrahedron across their opposite-NONE face.
    pub(crate) fn replace_region(
        &mut self,
        removed: &[usize],
        replacements: &[[u32; 4]],
    ) -> Result<()> {
        let mesh =
            self.state.mesh.as_mut().ok_or_else(|| {
                FemError::Geometry("no tetrahedra for a cavity replacement".into())
            })?;
        let patch = mesh.stage_region(&self.points, removed, replacements)?;
        mesh.install_region(removed, patch);
        Ok(())
    }

    /// Insert a Steiner point while preserving the listed faces and edges.
    /// Predicate-driven growth is clipped at protected faces. If the cavity in
    /// the flipped mesh cannot be coned, use the exact carrier of the point.
    pub(crate) fn insert_protected(
        &mut self,
        p: Point3,
        protected_faces: &BTreeSet<RecoveryFace>,
        protected_edges: &BTreeSet<RecoveryEdge>,
    ) -> Result<u32> {
        check_point(p)?;
        let key = point_key(p);
        if self.point_keys.contains(&key) {
            return Err(FemError::Invalid("duplicate point".into()));
        }
        check_count(self.points.len(), 1)?;
        let mesh = self.state.mesh.as_mut().ok_or_else(|| {
            FemError::Geometry("no tetrahedra for a constrained insertion".into())
        })?;
        let id = self.points.len() as u32;
        self.points.push(p);
        if let Err(error) =
            mesh.insert_protected(&self.points, id, protected_faces, protected_edges)
        {
            self.points.pop();
            return Err(error);
        }
        self.point_keys.insert(key);
        Ok(id)
    }
}

#[derive(Clone, Copy)]
enum RecoveryLink {
    Pending,
    Patch(usize),
    Outside(usize, usize),
}

struct RecoveryTet {
    tet: Tet,
    links: [RecoveryLink; 4],
}

const BAD_PATCH: &str = "replacement tetrahedra do not fill the oriented cavity";

fn bad_patch() -> FemError {
    FemError::Geometry(BAD_PATCH.into())
}

fn same_face_orientation(a: RecoveryFace, b: RecoveryFace) -> bool {
    (0..3).any(|i| a[0] == b[i] && a[1] == b[(i + 1) % 3])
}

fn recovery_edges([a, b, c, d]: [u32; 4]) -> [RecoveryEdge; 6] {
    [[a, b], [a, c], [a, d], [b, c], [b, d], [c, d]].map(|mut edge| {
        edge.sort_unstable();
        edge
    })
}

impl Triangulation {
    fn stage_region(
        &self,
        points: &[Point3],
        removed: &[usize],
        replacements: &[[u32; 4]],
    ) -> Result<Vec<RecoveryTet>> {
        let removed_set: HashSet<_> = removed.iter().copied().collect();
        if removed.is_empty() || removed_set.len() != removed.len() || replacements.is_empty() {
            return Err(bad_patch());
        }

        let mut outside = HashMap::new();
        let mut finite_faces = HashMap::new();
        let mut unused = HashSet::new();
        for &slot in removed {
            let tet = self
                .tets
                .get(slot)
                .filter(|tet| tet.vertices[0] != NONE)
                .ok_or_else(bad_patch)?;
            unused.extend(tet.vertices);
            for (local, neighbor) in tet.neighbors.into_iter().enumerate() {
                if !removed_set.contains(&neighbor) {
                    let key = face_key(tet.vertices, local);
                    let vertices = oriented_face(tet.vertices, local);
                    let opposite = local_neighbor(self.tets[neighbor], slot);
                    if outside
                        .insert(key, (vertices, neighbor, opposite))
                        .is_some()
                    {
                        return Err(bad_patch());
                    }
                    if local == 3 && !tet.is_finite() && self.tets[neighbor].is_finite() {
                        finite_faces
                            .insert(key, oriented_face(self.tets[neighbor].vertices, opposite));
                    }
                }
            }
        }

        let mut seen = HashSet::new();
        let mut patch = Vec::with_capacity(replacements.len());
        for &vertices in replacements {
            let mut key = vertices;
            key.sort_unstable();
            let finite = vertices[3] != NONE;
            let n = if finite { 4 } else { 3 };
            if key.windows(2).any(|pair| pair[0] == pair[1])
                || vertices[..n].iter().any(|&id| id as usize >= points.len())
                || !seen.insert(key)
            {
                return Err(bad_patch());
            }
            for v in vertices {
                unused.remove(&v);
            }
            let mut tet = Tet::new(vertices);
            if finite {
                let [a, b, c, d] = vertices.map(|v| points[v as usize]);
                let sign = orient3d(a, b, c, d);
                if sign == 0.0 {
                    return Err(bad_patch());
                }
                if sign < 0.0 {
                    tet.vertices.swap(2, 3);
                }
                for local in 0..4 {
                    let key = face_key(tet.vertices, local);
                    finite_faces.insert(key, oriented_face(tet.vertices, local));
                }
            }
            patch.push(RecoveryTet {
                tet,
                links: [RecoveryLink::Pending; 4],
            });
        }

        if unused.iter().any(|&v| v != NONE) {
            return Err(bad_patch());
        }
        for cell in &mut patch {
            if !cell.tet.is_finite() {
                let facet = finite_faces
                    .get(&face_key(cell.tet.vertices, 3))
                    .ok_or_else(bad_patch)?;
                if same_face_orientation(oriented_face(cell.tet.vertices, 3), *facet) {
                    cell.tet.vertices.swap(0, 1);
                }
            }
        }

        let mut internal = HashMap::new();
        for i in 0..patch.len() {
            let tet = patch[i].tet;
            for local in 0..4 {
                let key = face_key(tet.vertices, local);
                let face = oriented_face(tet.vertices, local);
                let link = if let Some((boundary, neighbor, opposite)) = outside.remove(&key) {
                    if !same_face_orientation(face, boundary)
                        || internal.insert(key, None).is_some()
                    {
                        return Err(bad_patch());
                    }
                    RecoveryLink::Outside(neighbor, opposite)
                } else {
                    match internal.entry(key) {
                        Entry::Vacant(entry) => {
                            entry.insert(Some((i, local)));
                            RecoveryLink::Pending
                        }
                        Entry::Occupied(mut entry) => {
                            let (j, other) = entry.get_mut().take().ok_or_else(bad_patch)?;
                            if same_face_orientation(
                                face,
                                oriented_face(patch[j].tet.vertices, other),
                            ) {
                                return Err(bad_patch());
                            }
                            patch[j].links[other] = RecoveryLink::Patch(i);
                            RecoveryLink::Patch(j)
                        }
                    }
                };
                patch[i].links[local] = link;
            }
        }
        if !outside.is_empty() || internal.values().any(Option::is_some) {
            return Err(bad_patch());
        }
        Ok(patch)
    }

    fn install_region(&mut self, removed: &[usize], patch: Vec<RecoveryTet>) {
        for &slot in removed {
            self.tets[slot] = Tet::new([NONE; 4]);
            self.free.push(slot);
        }
        let slots: Vec<_> = patch
            .iter()
            .map(|_| {
                self.free.pop().unwrap_or_else(|| {
                    self.tets.push(Tet::new([NONE; 4]));
                    self.tets.len() - 1
                })
            })
            .collect();
        for (&slot, cell) in slots.iter().zip(patch) {
            let mut tet = cell.tet;
            for (neighbor, link) in tet.neighbors.iter_mut().zip(cell.links) {
                *neighbor = match link {
                    RecoveryLink::Patch(other) => slots[other],
                    RecoveryLink::Outside(other, local) => {
                        self.tets[other].neighbors[local] = slot;
                        other
                    }
                    RecoveryLink::Pending => {
                        debug_assert!(false, "validated cavity has an unmatched face");
                        slot
                    }
                };
            }
            self.tets[slot] = tet;
            if tet.is_finite() {
                self.hint = slot;
            }
        }
    }

    fn begin_protected_cavity(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for tet in &mut self.tets {
                tet.visited = 0;
            }
            self.epoch = 1;
        }
        self.scratch.removed.clear();
    }

    fn mark_conflict(&mut self, slot: usize, conflict: bool) {
        let tet = &mut self.tets[slot];
        tet.visited = self.epoch;
        tet.conflict = conflict;
        if conflict {
            self.scratch.removed.push(slot);
        }
    }

    fn protected_edge_counts(
        &self,
        protected_edges: &BTreeSet<RecoveryEdge>,
    ) -> HashMap<RecoveryEdge, usize> {
        let mut counts = HashMap::new();
        if !protected_edges.is_empty() {
            for tet in self.tets.iter().filter(|tet| tet.vertices[0] != NONE) {
                for edge in recovery_edges(tet.vertices) {
                    if protected_edges.contains(&edge) {
                        *counts.entry(edge).or_default() += 1;
                    }
                }
            }
        }
        counts
    }

    fn mark_protected_conflict(
        &mut self,
        points: &[Point3],
        slot: usize,
        p: Point3,
        protected_faces: &BTreeSet<RecoveryFace>,
        edge_counts: &mut HashMap<RecoveryEdge, usize>,
    ) {
        let tet = self.tets[slot];
        let edges = recovery_edges(tet.vertices);
        // Keep at least one cell of each protected edge star. In the closed
        // finite-and-ghost mesh this leaves every touched edge on the cavity
        // boundary. Also keep a protected face on the boundary if growth
        // reaches its other side by a different path.
        let consumes_edge = edges.iter().any(|edge| edge_counts.get(edge) == Some(&1));
        let consumes_face = tet.neighbors.into_iter().enumerate().any(|(local, next)| {
            let next = self.tets[next];
            next.visited == self.epoch
                && next.conflict
                && protected_faces.contains(&face_key(tet.vertices, local))
        });
        let conflict = !consumes_edge && !consumes_face && self.in_conflict(points, slot, p);
        if conflict {
            for edge in edges {
                if let Some(count) = edge_counts.get_mut(&edge) {
                    *count -= 1;
                }
            }
        }
        self.mark_conflict(slot, conflict);
    }

    fn insert_protected(
        &mut self,
        points: &[Point3],
        id: u32,
        protected_faces: &BTreeSet<RecoveryFace>,
        protected_edges: &BTreeSet<RecoveryEdge>,
    ) -> Result<()> {
        let p = points[id as usize];
        let mut random = self.walk_random;
        let seed = match self.walk(points, p, &mut random)? {
            Walk::Finite(slot, _) | Walk::Ghost(slot) => slot,
        };
        self.begin_protected_cavity();
        let mut edge_counts = self.protected_edge_counts(protected_edges);
        self.mark_protected_conflict(points, seed, p, protected_faces, &mut edge_counts);
        let mut head = 0;
        while let Some(&slot) = self.scratch.removed.get(head) {
            head += 1;
            let tet = self.tets[slot];
            for (local, neighbor) in tet.neighbors.into_iter().enumerate() {
                if self.tets[neighbor].visited != self.epoch
                    && !protected_faces.contains(&face_key(tet.vertices, local))
                {
                    self.mark_protected_conflict(
                        points,
                        neighbor,
                        p,
                        protected_faces,
                        &mut edge_counts,
                    );
                }
            }
        }

        if self
            .stage_protected_cavity(points, id, protected_faces, protected_edges)
            .is_err()
        {
            self.point_carrier(points, p);
            self.stage_protected_cavity(points, id, protected_faces, protected_edges)?;
        }
        self.replace_cavity();
        self.walk_random = random;
        Ok(())
    }

    // In a non-Delaunay triangulation, an in-sphere conflict can extend to a
    // nonvisible face. The closed star of the simplex containing p is always
    // visible away from that simplex, including the hull ghosts incident on it.
    fn point_carrier(&mut self, points: &[Point3], p: Point3) {
        self.begin_protected_cavity();
        for slot in 0..self.tets.len() {
            let tet = self.tets[slot];
            if tet.is_finite() {
                let vertices = tet.vertices.map(|v| points[v as usize]);
                let contains = (0..4).all(|local| replacement_sign(vertices, local, p) >= 0.0);
                if contains && self.in_conflict(points, slot, p) {
                    self.mark_conflict(slot, true);
                }
            }
        }
        let outside = self.scratch.removed.is_empty();
        for slot in 0..self.tets.len() {
            let tet = self.tets[slot];
            if tet.vertices[0] == NONE || tet.is_finite() {
                continue;
            }
            let [a, b, c, _] = tet.vertices;
            let side = orient3d(
                points[a as usize],
                points[b as usize],
                points[c as usize],
                p,
            );
            let finite = self.tets[tet.neighbors[3]];
            if ((outside && side > 0.0)
                || (side == 0.0 && finite.visited == self.epoch && finite.conflict))
                && self.in_conflict(points, slot, p)
            {
                self.mark_conflict(slot, true);
            }
        }
    }

    fn stage_protected_cavity(
        &mut self,
        points: &[Point3],
        id: u32,
        protected_faces: &BTreeSet<RecoveryFace>,
        protected_edges: &BTreeSet<RecoveryEdge>,
    ) -> Result<()> {
        self.stage_cavity(id)?;

        let mut retained_edges = HashSet::new();
        let mut retained_vertices = HashSet::new();
        let mut internal_faces = HashSet::new();
        for (index, cell) in self.scratch.replacement.iter().enumerate() {
            let tet = cell.tet;
            if tet.is_finite() {
                let [a, b, c, d] = tet.vertices.map(|v| points[v as usize]);
                if orient3d(a, b, c, d) <= 0.0 {
                    return Err(FemError::Geometry(
                        "constrained insertion cavity has a nonvisible face".into(),
                    ));
                }
            }
            let [a, b, c] = face_key(tet.vertices, cell.boundary);
            retained_vertices.extend([a, b, c]);
            retained_edges.extend([[a, b], [a, c], [b, c]]);
            for (local, neighbor) in tet.neighbors.into_iter().enumerate() {
                if local == cell.boundary || neighbor <= index {
                    continue;
                }
                let next = &self.scratch.replacement[neighbor];
                let key = face_key(tet.vertices, local);
                let face = oriented_face(tet.vertices, local);
                let paired = (0..4).any(|side| {
                    side != next.boundary
                        && next.tet.neighbors[side] == index
                        && face_key(next.tet.vertices, side) == key
                        && !same_face_orientation(face, oriented_face(next.tet.vertices, side))
                });
                if !paired || !internal_faces.insert(key) {
                    return Err(FemError::Geometry(
                        "constrained insertion cavity has nonmanifold internal faces".into(),
                    ));
                }
            }
        }

        for &slot in &self.scratch.removed {
            let tet = self.tets[slot];
            if tet
                .vertices
                .into_iter()
                .any(|v| !retained_vertices.contains(&v))
            {
                return Err(FemError::Geometry(
                    "constrained insertion would remove a vertex".into(),
                ));
            }
            for (local, neighbor) in tet.neighbors.into_iter().enumerate() {
                let next = self.tets[neighbor];
                if next.visited == self.epoch
                    && next.conflict
                    && protected_faces.contains(&face_key(tet.vertices, local))
                {
                    return Err(FemError::Geometry(
                        "constrained insertion would remove a protected face".into(),
                    ));
                }
            }
            if recovery_edges(tet.vertices)
                .into_iter()
                .any(|edge| protected_edges.contains(&edge) && !retained_edges.contains(&edge))
            {
                return Err(FemError::Geometry(
                    "constrained insertion would remove a protected edge".into(),
                ));
            }
        }
        Ok(())
    }
}

impl Delaunay3Builder {
    /// Insert through the certified conflict cavity, allowing the specified
    /// constrained faces to be replaced by their exact subdivisions.
    pub(super) fn refine_insert(
        &mut self,
        p: Point3,
        seed: usize,
        protected: &BTreeSet<RecoveryFace>,
        split: &BTreeSet<RecoveryFace>,
        children: &BTreeSet<RecoveryFace>,
        surface_edge: Option<RecoveryEdge>,
    ) -> Result<Vec<(usize, usize)>> {
        check_point(p)?;
        let key = point_key(p);
        if self.point_keys.contains(&key) {
            return Err(FemError::Geometry("refinement point already exists".into()));
        }
        check_count(self.points.len(), 1)?;
        let mesh = self.state.mesh.as_mut().ok_or_else(bad_patch)?;
        let id = self.points.len() as u32;
        self.points.push(p);
        match mesh.refine_conflicts(
            &self.points,
            id,
            seed,
            protected,
            split,
            children,
            surface_edge,
        ) {
            Ok(owners) => {
                self.point_keys.insert(key);
                Ok(mesh.scratch.slots.iter().copied().zip(owners).collect())
            }
            Err(error) => {
                self.points.pop();
                Err(error)
            }
        }
    }
}

impl Triangulation {
    #[allow(clippy::too_many_arguments)]
    fn refine_conflicts(
        &mut self,
        points: &[Point3],
        id: u32,
        seed: usize,
        protected: &BTreeSet<RecoveryFace>,
        split: &BTreeSet<RecoveryFace>,
        children: &BTreeSet<RecoveryFace>,
        surface_edge: Option<RecoveryEdge>,
    ) -> Result<Vec<usize>> {
        let p = points[id as usize];
        // The caller has located the point in a finite tetrahedron. Grow its
        // carrier across zero barycentric coordinates before using in-sphere.
        self.begin_protected_cavity();
        if !self.in_conflict(points, seed, p) {
            return Err(bad_patch());
        }
        self.mark_conflict(seed, true);
        let mut head = 0;
        while let Some(&slot) = self.scratch.removed.get(head) {
            head += 1;
            let tet = self.tets[slot];
            if surface_edge.is_none() && !tet.is_finite() {
                continue;
            }
            for (local, next) in tet.neighbors.into_iter().enumerate() {
                if self.tets[next].visited == self.epoch {
                    continue;
                }
                let adjacent = if let Some(edge) = surface_edge {
                    let face = face_key(tet.vertices, local);
                    edge.iter().all(|v| face.contains(v))
                } else {
                    let vertices = tet.vertices.map(|v| points[v as usize]);
                    replacement_sign(vertices, local, p) == 0.0
                };
                if adjacent {
                    if self.in_conflict(points, next, p) {
                        self.mark_conflict(next, true);
                    } else if surface_edge.is_some() {
                        return Err(bad_patch());
                    }
                }
            }
        }
        let carrier = self.scratch.removed.clone();
        let mut head = 0;
        while let Some(&slot) = self.scratch.removed.get(head) {
            head += 1;
            let tet = self.tets[slot];
            for (local, next) in tet.neighbors.into_iter().enumerate() {
                if self.tets[next].visited != self.epoch
                    && !protected.contains(&face_key(tet.vertices, local))
                {
                    let conflict = self.in_conflict(points, next, p);
                    self.mark_conflict(next, conflict);
                }
            }
        }

        if self
            .stage_refine_cavity(points, id, protected, split, children)
            .is_err()
        {
            self.begin_protected_cavity();
            for slot in carrier {
                self.mark_conflict(slot, true);
            }
            self.stage_refine_cavity(points, id, protected, split, children)?;
        }
        // The old interior owner of each retained cavity boundary face
        // supplies the replacement cell's region after the patch commits.
        let owners = self
            .scratch
            .replacement
            .iter()
            .map(|item| {
                let (outside, opposite) = item.exterior;
                self.tets[outside].neighbors[opposite]
            })
            .collect();
        self.replace_cavity();
        Ok(owners)
    }

    fn stage_refine_cavity(
        &mut self,
        points: &[Point3],
        id: u32,
        protected: &BTreeSet<RecoveryFace>,
        split: &BTreeSet<RecoveryFace>,
        children: &BTreeSet<RecoveryFace>,
    ) -> Result<()> {
        // The split faces are unlocked only for certification. During conflict
        // growth they still block traversal beyond the point's exact carrier.
        self.stage_cavity(id)?;
        let mut vertex_ids = HashSet::new();
        let mut new_faces = HashMap::new();
        let mut matched = BTreeSet::new();
        for (i, item) in self.scratch.replacement.iter().enumerate() {
            let tet = item.tet;
            if tet.is_finite() {
                let [a, b, c, d] = tet.vertices.map(|v| points[v as usize]);
                if orient3d(a, b, c, d) <= 0.0 {
                    return Err(bad_patch());
                }
            }
            vertex_ids.extend(tet.vertices);
            for local in 0..4 {
                let face = face_key(tet.vertices, local);
                if children.contains(&face) {
                    matched.insert(face);
                }
                if local == item.boundary {
                    continue;
                }
                let count = new_faces.entry(face).or_insert(0);
                *count += 1;
                let next = tet.neighbors[local];
                let other = &self.scratch.replacement[next];
                if *count > 2
                    || !other.tet.neighbors.into_iter().enumerate().any(|(j, k)| {
                        j != other.boundary
                            && k == i
                            && face_key(other.tet.vertices, j) == face
                            && !same_face_orientation(
                                oriented_face(tet.vertices, local),
                                oriented_face(other.tet.vertices, j),
                            )
                    })
                {
                    return Err(bad_patch());
                }
            }
        }
        if &matched != children {
            return Err(bad_patch());
        }
        for &slot in &self.scratch.removed {
            let tet = self.tets[slot];
            if tet.vertices.iter().any(|v| !vertex_ids.contains(v)) {
                return Err(bad_patch());
            }
            for (local, next) in tet.neighbors.into_iter().enumerate() {
                let other = self.tets[next];
                if other.visited == self.epoch && other.conflict {
                    let face = face_key(tet.vertices, local);
                    if protected.contains(&face) && !split.contains(&face) {
                        return Err(bad_patch());
                    }
                }
            }
        }
        Ok(())
    }
}
