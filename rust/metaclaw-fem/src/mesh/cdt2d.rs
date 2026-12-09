//! Constrained Delaunay triangulation and quality refinement of planar domains.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

use num_bigint::{BigInt, BigUint};
use num_traits::{Float, Signed, ToPrimitive};

use super::TriMesh2;
use super::predicates::{incircle, orient2d};
use crate::{FemError, Point2, Result};

/// A planar straight-line graph with labelled segments and domain seeds.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Pslg {
    /// Distinct input vertices in output order.
    pub points: Vec<Point2>,
    /// Vertex indices of the input segments.
    pub segments: Vec<[u32; 2]>,
    /// Index into the label table for each segment.
    pub segment_label: Vec<u32>,
    /// Names of the segment labels.
    pub label_names: Vec<String>,
    /// Seeds of connected components to remove.
    pub holes: Vec<Point2>,
    /// Seed and material index for each labelled component.
    pub region_seeds: Vec<(Point2, u32)>,
    /// Names of the materials.
    pub region_names: Vec<String>,
}

/// Limits for segment presplitting and triangle quality refinement.
#[derive(Clone, Debug, PartialEq)]
pub struct Cdt2dOptions {
    /// Minimum triangle angle in degrees. Zero disables angle refinement.
    pub min_angle_deg: f64,
    /// Maximum area of any retained triangle.
    pub max_area: Option<f64>,
    /// Additional area limits keyed by material index.
    pub region_max_area: Vec<(u32, f64)>,
    /// Maximum number of vertices inserted during refinement.
    pub max_steiner: usize,
    /// Maximum length of each equal part before rounding the split points.
    pub max_segment_length: Option<f64>,
}

impl Default for Cdt2dOptions {
    fn default() -> Self {
        Self {
            min_angle_deg: 20.7,
            max_area: None,
            region_max_area: Vec::new(),
            max_steiner: 10_000_000,
            max_segment_length: None,
        }
    }
}

/// Work counts and the minimum angle in the retained mesh.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Cdt2dStats {
    /// Vertices inserted during refinement, including refinement splits.
    pub steiner_points: usize,
    /// Vertices inserted by presplitting and by refinement segment splits.
    pub segment_splits: usize,
    /// Successful Lawson edge flips.
    pub flips: usize,
    /// Smallest retained angle in degrees, or zero for an empty domain.
    pub min_angle_deg: f64,
}

/// Triangulate a planar straight-line graph with the given quality limits.
pub fn triangulate(pslg: &Pslg, opts: &Cdt2dOptions) -> Result<TriMesh2> {
    Ok(triangulate_with_stats(pslg, opts)?.0)
}

/// Triangulate a planar straight-line graph and report refinement statistics.
pub fn triangulate_with_stats(pslg: &Pslg, opts: &Cdt2dOptions) -> Result<(TriMesh2, Cdt2dStats)> {
    validate(pslg, opts)?;
    let mut mesh = Mesh::new(pslg.points.clone());
    let mut segments = presplit(pslg, opts.max_segment_length, &mut mesh)?;
    mesh.delaunay()?;
    for (id, segment) in segments.iter().enumerate() {
        mesh.recover(segment.edge, id)?;
    }
    mesh.classify(pslg)?;
    if opts.min_angle_deg > 0.0 || opts.max_area.is_some() || !opts.region_max_area.is_empty() {
        Refinement::new(&mut mesh, &mut segments, pslg, opts).run()?;
    }
    Ok(mesh.finish(pslg, &segments))
}

type Edge = [u32; 2];
type FaceId = usize;
const NO_FACE: FaceId = usize::MAX;
const GHOST: u32 = u32::MAX;

fn edge(a: u32, b: u32) -> Edge {
    [a.min(b), a.max(b)]
}

fn invalid(message: &str) -> FemError {
    FemError::Invalid(message.into())
}

fn geometry(message: &str) -> FemError {
    FemError::Geometry(message.into())
}

fn numerical(message: &str) -> FemError {
    FemError::Numerical(message.into())
}

#[derive(Clone, Copy)]
struct Bounds {
    low: Point2,
    high: Point2,
}

impl Bounds {
    fn between(a: Point2, b: Point2) -> Self {
        Self {
            low: [a[0].min(b[0]), a[1].min(b[1])],
            high: [a[0].max(b[0]), a[1].max(b[1])],
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            low: [self.low[0].min(other.low[0]), self.low[1].min(other.low[1])],
            high: [
                self.high[0].max(other.high[0]),
                self.high[1].max(other.high[1]),
            ],
        }
    }

    fn overlaps(self, other: Self) -> bool {
        self.low[0] <= other.high[0]
            && other.low[0] <= self.high[0]
            && self.low[1] <= other.high[1]
            && other.low[1] <= self.high[1]
    }

    fn diametral(a: Point2, b: Point2) -> Self {
        // Half the L1 distance bounds the radius. Round the broad-phase
        // bounds outwards, including for subnormals and extreme coordinates.
        let mut bounds = Self::between(a, b);
        let dx = (a[0] - b[0]).abs().next_up();
        let dy = (a[1] - b[1]).abs().next_up();
        let radius = ((dx + dy).next_up() * 0.5).next_up();
        for axis in 0..2 {
            let middle = a[axis].midpoint(b[axis]);
            bounds.low[axis] = (middle.next_down() - radius).next_down();
            bounds.high[axis] = (middle.next_up() + radius).next_up();
        }
        bounds
    }
}

#[derive(Clone, Copy)]
enum BoxKind {
    Leaf(usize),
    Branch([usize; 2]),
}

struct BoxNode {
    bounds: Bounds,
    parent: Option<usize>,
    kind: BoxKind,
}

/// A balanced initial bounding-volume tree whose leaves can be split in place.
struct BoxTree {
    nodes: Vec<BoxNode>,
    leaves: Vec<usize>,
}

impl BoxTree {
    fn new(mut boxes: Vec<(Bounds, usize)>) -> Self {
        let mut tree = Self {
            nodes: Vec::new(),
            leaves: vec![0; boxes.len()],
        };
        if !boxes.is_empty() {
            tree.build(&mut boxes, None);
        }
        tree
    }

    fn build(&mut self, boxes: &mut [(Bounds, usize)], parent: Option<usize>) -> usize {
        let id = self.nodes.len();
        let bounds = boxes
            .iter()
            .skip(1)
            .fold(boxes[0].0, |bounds, item| bounds.union(item.0));
        self.nodes.push(BoxNode {
            bounds,
            parent,
            kind: BoxKind::Leaf(boxes[0].1),
        });
        if boxes.len() == 1 {
            self.leaves[boxes[0].1] = id;
        } else {
            let axis = usize::from(bounds.high[1] - bounds.low[1] > bounds.high[0] - bounds.low[0]);
            let middle = boxes.len() / 2;
            boxes.select_nth_unstable_by(middle, |a, b| {
                a.0.low[axis]
                    .midpoint(a.0.high[axis])
                    .total_cmp(&b.0.low[axis].midpoint(b.0.high[axis]))
                    .then(a.1.cmp(&b.1))
            });
            let (left, right) = boxes.split_at_mut(middle);
            let left = self.build(left, Some(id));
            let right = self.build(right, Some(id));
            self.nodes[id].kind = BoxKind::Branch([left, right]);
        }
        id
    }

    fn split(&mut self, old: usize, children: [(Bounds, usize); 2]) {
        let leaf = self.leaves[old];
        let first = self.nodes.len();
        for (bounds, id) in children {
            debug_assert_eq!(id, self.leaves.len());
            self.leaves.push(self.nodes.len());
            self.nodes.push(BoxNode {
                bounds,
                parent: Some(leaf),
                kind: BoxKind::Leaf(id),
            });
        }
        self.nodes[leaf].kind = BoxKind::Branch([first, first + 1]);
        let mut current = Some(leaf);
        while let Some(node) = current {
            if let BoxKind::Branch([a, b]) = self.nodes[node].kind {
                self.nodes[node].bounds = self.nodes[a].bounds.union(self.nodes[b].bounds);
            }
            current = self.nodes[node].parent;
        }
    }

    fn query(&self, bounds: Bounds, hits: &mut Vec<usize>, stack: &mut Vec<usize>) {
        hits.clear();
        stack.clear();
        if !self.nodes.is_empty() {
            stack.push(0);
        }
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            if node.bounds.overlaps(bounds) {
                match node.kind {
                    BoxKind::Leaf(id) => hits.push(id),
                    BoxKind::Branch(children) => stack.extend(children),
                }
            }
        }
    }
}

fn coord_key(x: f64) -> u64 {
    let bits = if x == 0.0 { 0 } else { x.to_bits() };
    if bits >> 63 == 0 {
        bits ^ (1 << 63)
    } else {
        !bits
    }
}

fn proper_intersection(a: Point2, b: Point2, c: Point2, d: Point2) -> bool {
    let ac = orient2d(a, b, c);
    let ad = orient2d(a, b, d);
    if ac == 0.0 || ad == 0.0 || (ac > 0.0) == (ad > 0.0) {
        return false;
    }
    let ca = orient2d(c, d, a);
    let cb = orient2d(c, d, b);
    ca != 0.0 && cb != 0.0 && (ca > 0.0) != (cb > 0.0)
}

fn validate(pslg: &Pslg, opts: &Cdt2dOptions) -> Result<()> {
    if pslg.points.len() >= GHOST as usize {
        return Err(FemError::Refused(
            "too many input vertices for u32 indices".into(),
        ));
    }
    if !pslg
        .points
        .iter()
        .chain(&pslg.holes)
        .chain(pslg.region_seeds.iter().map(|(p, _)| p))
        .flatten()
        .all(|coordinate| coordinate.is_finite())
    {
        return Err(invalid("nonfinite vertex or seed coordinate"));
    }
    if !(0.0..=33.0).contains(&opts.min_angle_deg) {
        return Err(invalid("minimum angle must be in [0, 33] degrees"));
    }
    if opts
        .max_area
        .iter()
        .chain(&opts.max_segment_length)
        .chain(opts.region_max_area.iter().map(|(_, limit)| limit))
        .any(|&limit| !limit.is_finite() || limit <= 0.0)
    {
        return Err(invalid(
            "area and segment length limits must be finite and positive",
        ));
    }
    if pslg.segment_label.len() != pslg.segments.len()
        || pslg
            .segment_label
            .iter()
            .any(|&label| label as usize >= pslg.label_names.len())
    {
        return Err(invalid(
            "segment labels must match segments and index the label table",
        ));
    }
    if pslg
        .region_seeds
        .iter()
        .map(|(_, id)| id)
        .chain(opts.region_max_area.iter().map(|(id, _)| id))
        .any(|&id| id as usize >= pslg.region_names.len())
    {
        return Err(invalid("region index out of range"));
    }

    let mut unique = HashSet::with_capacity(pslg.points.len());
    if pslg.points.iter().any(|p| !unique.insert(p.map(coord_key))) {
        return Err(invalid("duplicate input point"));
    }
    drop(unique);

    let mut unique = HashSet::with_capacity(pslg.segments.len());
    let mut boxes = Vec::with_capacity(pslg.segments.len());
    for (i, &[a, b]) in pslg.segments.iter().enumerate() {
        if a == b || a as usize >= pslg.points.len() || b as usize >= pslg.points.len() {
            return Err(invalid("segment endpoints must be distinct and in range"));
        }
        if !unique.insert(edge(a, b)) {
            return Err(invalid("duplicate input segment"));
        }
        boxes.push((
            Bounds::between(pslg.points[a as usize], pslg.points[b as usize]),
            i,
        ));
    }
    let tree = BoxTree::new(boxes);
    let mut hits = Vec::new();
    let mut stack = Vec::new();
    // Any interior point, including the endpoint of another segment, is forbidden.
    // This also rules out every collinear overlap between distinct segments.
    for (id, &p) in pslg.points.iter().enumerate() {
        tree.query(Bounds::between(p, p), &mut hits, &mut stack);
        for &segment in &hits {
            let [a, b] = pslg.segments[segment].map(|v| v as usize);
            if id != a && id != b && orient2d(pslg.points[a], pslg.points[b], p) == 0.0 {
                return Err(invalid(
                    "an input point lies in the relative interior of a segment",
                ));
            }
        }
    }
    for (id, &[a, b]) in pslg.segments.iter().enumerate() {
        let [pa, pb] = [a, b].map(|v| pslg.points[v as usize]);
        tree.query(Bounds::between(pa, pb), &mut hits, &mut stack);
        for &other in &hits {
            let [c, d] = pslg.segments[other];
            if other < id
                && a != c
                && a != d
                && b != c
                && b != d
                && proper_intersection(pa, pb, pslg.points[c as usize], pslg.points[d as usize])
            {
                return Err(invalid("input segments cross away from a shared endpoint"));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Segment {
    edge: Edge,
    label: u32,
    root: usize,
    active: bool,
}

fn presplit(pslg: &Pslg, limit: Option<f64>, mesh: &mut Mesh) -> Result<Vec<Segment>> {
    let mut segments = Vec::with_capacity(pslg.segments.len());
    let mut positions = HashSet::new();
    let cap = limit.map(Dyadic::square);
    if limit.is_some() {
        if let [a, b, rest @ ..] = mesh.points.as_slice()
            && rest.iter().all(|&p| orient2d(*a, *b, p) == 0.0)
        {
            return Err(geometry("all input points are collinear"));
        }
        positions.extend(mesh.points.iter().map(|p| p.map(coord_key)));
    }
    for (root, (&[a, b], &label)) in pslg.segments.iter().zip(&pslg.segment_label).enumerate() {
        let [pa, pb] = [mesh.point(a), mesh.point(b)];
        let mut count = 1;
        if let (Some(limit), Some(cap)) = (limit, &cap) {
            // Find the smallest integer whose scaled length covers the exact
            // segment. The estimate usually settles the search in two tests.
            let (ab, scale) = exact_vector(pa, pb);
            let length_squared = norm_squared(&ab);
            let fits = |n: u32| {
                power_cmp(
                    &length_squared,
                    2 * scale,
                    &(&cap.value * u64::from(n).pow(2)),
                    cap.exp,
                ) != Ordering::Greater
            };
            let available = GHOST - mesh.points.len() as u32 + 1;
            if !fits(available) {
                return Err(FemError::Refused(
                    "segment presplitting exceeds u32 vertex capacity".into(),
                ));
            }
            let estimate = ((pb[0] - pa[0]).hypot(pb[1] - pa[1]) / limit).ceil() as u32;
            count = estimate.clamp(1, available);
            if !fits(count) || (count > 1 && fits(count - 1)) {
                let (mut lo, mut hi) = (1, available);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if fits(mid) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                count = lo;
            }
        }
        let mut previous = a;
        if count > 1 {
            let ([start, end], scale) = exact_points([pa, pb]);
            let denominator = BigUint::from(count);
            for i in 1..count {
                let point = std::array::from_fn(|axis| {
                    let numerator = &start[axis] * (count - i) + &end[axis] * i;
                    binary_ratio(&numerator, &denominator, scale)
                });
                if !positions.insert(point.map(coord_key)) {
                    return Err(numerical(
                        "segment presplitting produced a coincident vertex",
                    ));
                }
                let next = mesh.push_point(point)?;
                segments.push(Segment {
                    edge: edge(previous, next),
                    label,
                    root,
                    active: true,
                });
                previous = next;
            }
        }
        segments.push(Segment {
            edge: edge(previous, b),
            label,
            root,
            active: true,
        });
    }
    mesh.stats.segment_splits = mesh.points.len() - pslg.points.len();
    Ok(segments)
}

fn interpolate(a: Point2, b: Point2, t: f64) -> Point2 {
    std::array::from_fn(|i| {
        let delta = b[i] - a[i];
        if t == 0.5 {
            a[i].midpoint(b[i])
        } else if !delta.is_finite() {
            (1.0 - t) * a[i] + t * b[i]
        } else if t <= 0.5 {
            delta.mul_add(t, a[i])
        } else {
            (-delta).mul_add(1.0 - t, b[i])
        }
    })
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn hilbert(mut x: u32, mut y: u32) -> u64 {
    let mut index = 0;
    for bit in (0..20).rev() {
        let rx = (x >> bit) & 1;
        let ry = (y >> bit) & 1;
        index = (index << 2) | u64::from((3 * rx) ^ ry);
        if ry == 0 {
            if rx != 0 {
                let mask = (1 << bit) - 1;
                x ^= mask;
                y ^= mask;
            }
            std::mem::swap(&mut x, &mut y);
        }
    }
    index
}

fn insertion_order(points: &[Point2]) -> Vec<u32> {
    let bounds = points
        .iter()
        .fold(Bounds::between(points[0], points[0]), |bounds, &p| {
            bounds.union(Bounds::between(p, p))
        });
    let quantize = |x: f64, axis: usize| {
        let lo = bounds.low[axis];
        let hi = bounds.high[axis];
        let span = hi - lo;
        let fraction = if span == 0.0 {
            0.0
        } else if span.is_finite() {
            (x - lo) / span
        } else {
            (x * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5)
        };
        ((fraction * f64::from(1 << 20)) as u32).min((1 << 20) - 1)
    };
    let mut keys: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(id, p)| (hilbert(quantize(p[0], 0), quantize(p[1], 1)), id as u32))
        .collect();
    let mut rng = 0x5EED_CD72_D000_0001;
    for i in (1..keys.len()).rev() {
        let j = (splitmix64(&mut rng) % (i as u64 + 1)) as usize;
        keys.swap(i, j);
    }
    let (mut start, mut size) = (0, 1);
    while start < keys.len() {
        let end = (start + size).min(keys.len());
        keys[start..end].sort_unstable();
        start = end;
        size *= 2;
    }
    keys.into_iter().map(|(_, id)| id).collect()
}

#[derive(Clone, Copy)]
struct Face {
    vertices: [u32; 3],
    region: Option<u32>,
    creation: usize,
}

impl Face {
    fn sides(self) -> [[u32; 2]; 3] {
        let [a, b, c] = self.vertices;
        [[a, b], [b, c], [c, a]]
    }

    fn opposite(self, [a, b]: Edge) -> u32 {
        self.vertices
            .into_iter()
            .find(|&v| v != a && v != b)
            .unwrap_or(GHOST)
    }
}

enum Location {
    Face(FaceId, Option<Edge>),
    Ghost([u32; 2]),
}

struct Mesh {
    points: Vec<Point2>,
    faces: Vec<Option<Face>>,
    vacant: Vec<FaceId>,
    halfedges: HashMap<Edge, [FaceId; 2]>,
    incident: Vec<FaceId>,
    constrained: HashMap<Edge, usize>,
    flips: Vec<Edge>,
    changes: Vec<(FaceId, usize)>,
    creation: usize,
    stats: Cdt2dStats,
}

impl Mesh {
    fn new(points: Vec<Point2>) -> Self {
        let len = points.len();
        Self {
            points,
            faces: Vec::new(),
            vacant: Vec::new(),
            halfedges: HashMap::new(),
            incident: vec![NO_FACE; len],
            constrained: HashMap::new(),
            flips: Vec::new(),
            changes: Vec::new(),
            creation: 0,
            stats: Cdt2dStats::default(),
        }
    }

    fn point(&self, id: u32) -> Point2 {
        self.points[id as usize]
    }

    fn face(&self, id: FaceId) -> Face {
        self.faces[id].expect("mesh adjacency refers to a live triangle")
    }

    fn push_point(&mut self, p: Point2) -> Result<u32> {
        if !p.iter().all(|x| x.is_finite()) {
            return Err(numerical("a generated vertex is nonfinite"));
        }
        if self.points.len() >= GHOST as usize {
            return Err(FemError::Refused(
                "too many mesh vertices for u32 indices".into(),
            ));
        }
        let id = self.points.len() as u32;
        self.points.push(p);
        self.incident.push(NO_FACE);
        Ok(id)
    }

    fn add(&mut self, vertices: [u32; 3], region: Option<u32>) -> FaceId {
        let face = Face {
            vertices,
            region,
            creation: self.creation,
        };
        self.creation += 1;
        let id = if let Some(id) = self.vacant.pop() {
            self.faces[id] = Some(face);
            id
        } else {
            let id = self.faces.len();
            self.faces.push(Some(face));
            id
        };
        for [a, b] in face.sides() {
            let halves = self.halfedges.entry(edge(a, b)).or_insert([NO_FACE; 2]);
            let slot = usize::from(a > b);
            debug_assert_eq!(halves[slot], NO_FACE);
            halves[slot] = id;
            self.incident[a as usize] = id;
        }
        self.changes.push((id, face.creation));
        id
    }

    fn remove(&mut self, id: FaceId) {
        let face = self.face(id);
        self.faces[id] = None;
        self.vacant.push(id);
        for [a, b] in face.sides() {
            let side = edge(a, b);
            if let Some(halves) = self.halfedges.get_mut(&side) {
                halves[usize::from(a > b)] = NO_FACE;
                if *halves == [NO_FACE; 2] {
                    self.halfedges.remove(&side);
                }
            }
        }
    }

    fn beside(&self, a: u32, b: u32) -> FaceId {
        self.halfedges
            .get(&edge(a, b))
            .map_or(NO_FACE, |halves| halves[usize::from(a > b)])
    }

    fn orient(&self, a: u32, b: u32, c: u32) -> f64 {
        orient2d(self.point(a), self.point(b), self.point(c))
    }

    fn locate(&self, point: Point2, mut current: FaceId, convex: bool) -> Result<Location> {
        for _ in 0..self.faces.len() {
            let face = self.face(current);
            let mut on = None;
            let mut step = None;
            for [a, b] in face.sides() {
                let side = orient2d(self.point(a), self.point(b), point);
                if side < 0.0 {
                    step = Some([a, b]);
                    break;
                }
                if side == 0.0 {
                    on = Some(edge(a, b));
                }
            }
            let Some([a, b]) = step else {
                return Ok(Location::Face(current, on));
            };
            current = self.beside(b, a);
            if current == NO_FACE {
                if convex {
                    // Exterior triangles have the reversed hull edge and the
                    // common ghost vertex. Their other edges join the ghost fan.
                    return Ok(Location::Ghost([b, a]));
                }
                break;
            }
        }
        // Constrained edges can make a deterministic visibility walk cycle.
        // The exact containment scan also handles a rounded split on the hull.
        for (id, face) in self.faces.iter().enumerate() {
            if let Some(face) = face {
                let sides = face.sides();
                let signs = sides.map(|[a, b]| orient2d(self.point(a), self.point(b), point));
                if signs.iter().all(|&sign| sign >= 0.0) {
                    let on = signs
                        .iter()
                        .position(|&sign| sign == 0.0)
                        .map(|i| edge(sides[i][0], sides[i][1]));
                    return Ok(Location::Face(id, on));
                }
            }
        }
        Err(geometry("point lies outside the triangulation"))
    }

    fn delaunay(&mut self) -> Result<()> {
        if self.points.len() < 3 {
            return Err(geometry("at least three noncollinear points are required"));
        }
        let order = insertion_order(&self.points);
        let (a, mut b) = (order[0], order[1]);
        let Some((index, mut c, sign)) =
            order
                .iter()
                .copied()
                .enumerate()
                .skip(2)
                .find_map(|(i, c)| {
                    let sign = self.orient(a, b, c);
                    (sign != 0.0).then_some((i, c, sign))
                })
        else {
            return Err(geometry("all input points are collinear"));
        };
        if sign < 0.0 {
            std::mem::swap(&mut b, &mut c);
        }
        // The two entries at each hull vertex link the incident ghost triangles.
        let mut ghost = vec![[GHOST; 2]; self.points.len()];
        ghost[a as usize] = [c, b];
        ghost[b as usize] = [a, c];
        ghost[c as usize] = [b, a];
        let mut last = self.add([a, b, c], None);
        for &v in order[2..index].iter().chain(&order[index + 1..]) {
            self.changes.clear();
            match self.locate(self.point(v), last, true)? {
                Location::Face(id, None) => self.split_face(id, v),
                Location::Face(_, Some([a, b])) => {
                    if self.beside(b, a) == NO_FACE {
                        insert_ghost_link(&mut ghost, a, v, b);
                    } else if self.beside(a, b) == NO_FACE {
                        insert_ghost_link(&mut ghost, b, v, a);
                    }
                    self.split_edge([a, b], v)?;
                }
                Location::Ghost([b, a]) => {
                    let (mut start, mut end) = (a, b);
                    loop {
                        let previous = ghost[start as usize][0];
                        if self.orient(previous, start, v) >= 0.0 {
                            break;
                        }
                        start = previous;
                    }
                    loop {
                        let next = ghost[end as usize][1];
                        if self.orient(end, next, v) >= 0.0 {
                            break;
                        }
                        end = next;
                    }
                    let mut from = start;
                    while from != end {
                        let to = ghost[from as usize][1];
                        self.add([to, from, v], None);
                        from = to;
                    }
                    insert_ghost_link(&mut ghost, start, v, end);
                }
            }
            self.legalize_insertion(v);
            last = self.incident[v as usize];
        }
        Ok(())
    }

    fn split_face(&mut self, id: FaceId, vertex: u32) {
        let face = self.face(id);
        self.remove(id);
        for [a, b] in face.sides() {
            self.add([a, b, vertex], face.region);
        }
    }

    fn split_edge(&mut self, [a, b]: Edge, vertex: u32) -> Result<()> {
        let adjacent = [(a, b, self.beside(a, b)), (b, a, self.beside(b, a))];
        for (from, to, id) in adjacent {
            if id != NO_FACE {
                let other = self.face(id).opposite([a, b]);
                if self.orient(from, vertex, other) <= 0.0 || self.orient(vertex, to, other) <= 0.0
                {
                    return Err(numerical(
                        "rounded split point cannot subdivide its segment",
                    ));
                }
            }
        }
        for (from, to, id) in adjacent {
            if id != NO_FACE {
                let face = self.face(id);
                let other = face.opposite([a, b]);
                self.remove(id);
                self.add([from, vertex, other], face.region);
                self.add([vertex, to, other], face.region);
            }
        }
        Ok(())
    }

    fn legalize_insertion(&mut self, vertex: u32) {
        for &(id, _) in &self.changes {
            let [a, b, c] = self.faces[id].expect("new triangle is live").vertices;
            self.flips.push(if a == vertex {
                edge(b, c)
            } else if b == vertex {
                edge(c, a)
            } else {
                edge(a, b)
            });
        }
        self.lawson(Some(vertex));
    }

    fn lawson(&mut self, inserted: Option<u32>) {
        while let Some(side @ [a, b]) = self.flips.pop() {
            if self.constrained.contains_key(&side) {
                continue;
            }
            let Some(&[left, right]) = self.halfedges.get(&side) else {
                continue;
            };
            if left == NO_FACE || right == NO_FACE {
                continue;
            }
            let (l, r) = (self.face(left), self.face(right));
            let (c, d) = (l.opposite(side), r.opposite(side));
            if inserted.is_some_and(|v| v != c && v != d) || l.region != r.region {
                continue;
            }
            if incircle(self.point(a), self.point(b), self.point(c), self.point(d)) <= 0.0
                || self.orient(c, d, b) <= 0.0
                || self.orient(d, c, a) <= 0.0
            {
                continue;
            }
            self.remove(left);
            self.remove(right);
            self.add([c, d, b], l.region);
            self.add([d, c, a], l.region);
            self.stats.flips += 1;
            match inserted {
                Some(v) if v == c => self.flips.extend([edge(a, d), edge(d, b)]),
                Some(_) => self.flips.extend([edge(a, c), edge(c, b)]),
                None => self
                    .flips
                    .extend([edge(a, c), edge(c, b), edge(b, d), edge(d, a)]),
            }
        }
    }

    fn recover(&mut self, target @ [a, b]: Edge, segment: usize) -> Result<()> {
        if self.halfedges.contains_key(&target) {
            self.constrained.insert(target, segment);
            return Ok(());
        }
        let (mut current, mut crossing) = self.ray_from_vertex(a, b)?;
        let mut strip = vec![current];
        let mut left = vec![a];
        let mut right = vec![a];
        let pa = self.point(a);
        let pb = self.point(b);
        loop {
            let [x, y] = crossing;
            let (l, r) = if self.orient(a, b, x) > 0.0 {
                (x, y)
            } else {
                (y, x)
            };
            if left.last() != Some(&l) {
                left.push(l);
            }
            if right.last() != Some(&r) {
                right.push(r);
            }
            if self.constrained.contains_key(&edge(x, y)) {
                return Err(geometry(
                    "segment recovery encounters another constrained segment",
                ));
            }
            current = self.beside(y, x);
            if current == NO_FACE || strip.len() >= self.faces.len() {
                return Err(geometry(
                    "segment recovery cannot traverse its triangle cavity",
                ));
            }
            strip.push(current);
            let face = self.face(current);
            if face.vertices.contains(&b) {
                break;
            }
            crossing = face
                .sides()
                .into_iter()
                .find(|&[u, v]| {
                    [u, v] != [y, x] && proper_intersection(pa, pb, self.point(u), self.point(v))
                })
                .ok_or_else(|| {
                    geometry("segment recovery encounters a vertex in the segment interior")
                })?;
        }
        left.push(b);
        right.push(b);
        left.reverse();

        let mut replacement = Vec::with_capacity(strip.len());
        self.triangulate_cavity(&left, &mut replacement);
        self.triangulate_cavity(&right, &mut replacement);
        if !self.same_cavity(&strip, &replacement, target) {
            return Err(geometry("segment cavity could not be retriangulated"));
        }
        self.changes.clear();
        self.constrained.insert(target, segment);
        for id in strip {
            self.remove(id);
        }
        for triangle in replacement {
            let id = self.add(triangle, None);
            self.flips
                .extend(self.face(id).sides().map(|[a, b]| edge(a, b)));
        }
        self.lawson(None);
        Ok(())
    }

    fn ray_from_vertex(&self, a: u32, b: u32) -> Result<(FaceId, [u32; 2])> {
        let start = self.incident[a as usize];
        for forward in [true, false] {
            let mut current = start;
            loop {
                let face = self.face(current);
                let Some([u, v]) = face.sides().into_iter().find(|side| !side.contains(&a)) else {
                    return Err(geometry("segment endpoint has no valid incident triangle"));
                };
                if self.orient(a, u, b) > 0.0 && self.orient(a, v, b) < 0.0 {
                    return Ok((current, [u, v]));
                }
                current = if forward {
                    self.beside(a, v)
                } else {
                    self.beside(u, a)
                };
                if current == NO_FACE {
                    break;
                }
                if current == start {
                    return Err(geometry("segment has no open wedge at its endpoint"));
                }
            }
        }
        Err(geometry("segment has no open wedge at its endpoint"))
    }

    fn triangulate_cavity(&self, chain: &[u32], replacement: &mut Vec<[u32; 3]>) {
        // Each subproblem forces the directed base from the last to the first
        // vertex. Its Delaunay apex has an empty circle on that side of the base.
        let mut pending = vec![(0, chain.len() - 1)];
        while let Some((first, last)) = pending.pop() {
            let (a, b) = (chain[last], chain[first]);
            let mut best = None;
            for i in first + 1..last {
                let c = chain[i];
                if self.orient(a, b, c) > 0.0
                    && best.is_none_or(|j| {
                        incircle(
                            self.point(a),
                            self.point(b),
                            self.point(chain[j]),
                            self.point(c),
                        ) > 0.0
                    })
                {
                    best = Some(i);
                }
            }
            if let Some(i) = best {
                replacement.push([a, b, chain[i]]);
                if i + 1 < last {
                    pending.push((i, last));
                }
                if i > first + 1 {
                    pending.push((first, i));
                }
            }
        }
    }

    fn same_cavity(&self, strip: &[FaceId], replacement: &[[u32; 3]], [a, b]: Edge) -> bool {
        if replacement.len() != strip.len() {
            return false;
        }
        let mut halves = HashSet::new();
        let mut fixed = Vec::new();
        for &id in strip {
            for side @ [a, b] in self.face(id).sides() {
                if !halves.remove(&[b, a]) {
                    halves.insert(side);
                }
                if self.constrained.contains_key(&edge(a, b)) {
                    fixed.push(side);
                }
            }
        }
        let mut stitched = [false; 2];
        let mut directed = HashSet::new();
        for &[x, y, z] in replacement {
            for side in [[x, y], [y, z], [z, x]] {
                if !directed.insert(side) {
                    return false;
                }
                if side == [a, b] {
                    stitched[0] = true;
                }
                if side == [b, a] {
                    stitched[1] = true;
                }
            }
        }
        stitched == [true, true]
            && directed
                .iter()
                .all(|&side @ [x, y]| directed.contains(&[y, x]) || halves.contains(&side))
            && halves
                .iter()
                .chain(&fixed)
                .all(|side| directed.contains(side))
    }

    fn classify(&mut self, pslg: &Pslg) -> Result<()> {
        let mut components = vec![usize::MAX; self.faces.len()];
        let mut exterior = Vec::new();
        let mut stack = Vec::new();
        let mut first = NO_FACE;
        for i in 0..self.faces.len() {
            if self.faces[i].is_none() || components[i] != usize::MAX {
                continue;
            }
            if first == NO_FACE {
                first = i;
            }
            let id = exterior.len();
            let mut outside = false;
            components[i] = id;
            stack.push(i);
            while let Some(current) = stack.pop() {
                for [a, b] in self.face(current).sides() {
                    if self.constrained.contains_key(&edge(a, b)) {
                        continue;
                    }
                    let next = self.beside(b, a);
                    if next == NO_FACE {
                        outside = true;
                    } else if components[next] == usize::MAX {
                        components[next] = id;
                        stack.push(next);
                    }
                }
            }
            exterior.push(outside);
        }

        let mut segment_vertices = vec![false; self.points.len()];
        for &[a, b] in self.constrained.keys() {
            segment_vertices[a as usize] = true;
            segment_vertices[b as usize] = true;
        }
        let component_of = |point: Point2| {
            let Ok(Location::Face(id, on)) = self.locate(point, first, true) else {
                return Err(invalid("seed lies outside the domain"));
            };
            if on.is_some_and(|edge| self.constrained.contains_key(&edge))
                || (on.is_some()
                    && self
                        .face(id)
                        .vertices
                        .into_iter()
                        .any(|v| segment_vertices[v as usize] && self.point(v) == point))
            {
                return Err(invalid("seed lies on a constrained segment"));
            }
            Ok(components[id])
        };
        let mut holes = vec![false; exterior.len()];
        for &point in &pslg.holes {
            let id = component_of(point)?;
            if exterior[id] {
                return Err(invalid("hole seed lies outside the domain"));
            }
            holes[id] = true;
        }
        let default_region =
            (pslg.region_seeds.is_empty() && pslg.region_names.len() == 1).then_some(0);
        let mut regions = vec![default_region; exterior.len()];
        for &(point, region) in &pslg.region_seeds {
            let id = component_of(point)?;
            if exterior[id] || holes[id] {
                return Err(invalid("region seed lies outside the retained domain"));
            }
            if regions[id]
                .replace(region)
                .is_some_and(|previous| previous != region)
            {
                return Err(invalid("different region seeds reach the same component"));
            }
        }
        for (face, id) in self.faces.iter_mut().zip(components) {
            if let Some(face) = face
                && !exterior[id]
                && !holes[id]
            {
                face.region = Some(
                    regions[id].ok_or_else(|| invalid("a domain component has no region seed"))?,
                );
            }
        }
        Ok(())
    }

    fn finish(mut self, pslg: &Pslg, segments: &[Segment]) -> (TriMesh2, Cdt2dStats) {
        let mut triangles = Vec::new();
        let mut min_angle = f64::INFINITY;
        for face in self.faces.iter().flatten() {
            if let Some(region) = face.region {
                let mut triangle = face.vertices;
                let first = usize::from(triangle[1] < triangle[0]);
                let first = if triangle[2] < triangle[first] {
                    2
                } else {
                    first
                };
                triangle.rotate_left(first);
                triangles.push((triangle, region));
                let [a, b, c] = triangle.map(|v| self.point(v));
                min_angle = min_angle.min(reported_angle(a, b, c));
            }
        }
        triangles.sort_unstable();
        let (tris, tri_region) = triangles.into_iter().unzip();
        let mut edges: Vec<_> = segments
            .iter()
            .filter(|segment| segment.active)
            .map(|segment| (segment.edge, segment.label))
            .collect();
        edges.sort_unstable();
        let (boundary_edges, boundary_label) = edges.into_iter().unzip();
        self.stats.min_angle_deg = if min_angle.is_finite() {
            min_angle
        } else {
            0.0
        };
        (
            TriMesh2 {
                points: self.points,
                tris,
                tri_region,
                region_names: pslg.region_names.clone(),
                boundary_edges,
                boundary_label,
                boundary_names: pslg.label_names.clone(),
            },
            self.stats,
        )
    }
}

fn insert_ghost_link(ghost: &mut [[u32; 2]], a: u32, v: u32, b: u32) {
    ghost[a as usize][1] = v;
    ghost[b as usize][0] = v;
    ghost[v as usize] = [a, b];
}

fn exact_points<const N: usize>(points: [Point2; N]) -> ([[BigInt; 2]; N], i32) {
    let parts = points.map(|point| point.map(binary_parts));
    let scale = parts
        .iter()
        .flatten()
        .filter(|&&(mantissa, _)| mantissa != 0)
        .map(|&(_, exp)| exp)
        .min()
        .unwrap_or(0);
    (
        parts.map(|point| {
            point.map(|(m, exp)| {
                if m == 0 {
                    BigInt::ZERO
                } else {
                    BigInt::from(m) << (exp - scale) as usize
                }
            })
        }),
        scale,
    )
}

fn binary_parts(x: f64) -> (i64, i32) {
    let (m, exp, sign) = Float::integer_decode(x);
    let zeros = m.trailing_zeros();
    if m == 0 {
        (0, 0)
    } else {
        (
            (m >> zeros) as i64 * i64::from(sign),
            i32::from(exp) + zeros as i32,
        )
    }
}

fn difference(a: &[BigInt; 2], b: &[BigInt; 2]) -> [BigInt; 2] {
    [&b[0] - &a[0], &b[1] - &a[1]]
}

fn exact_vector(a: Point2, b: Point2) -> ([BigInt; 2], i32) {
    let ([a, b], scale) = exact_points([a, b]);
    (difference(&a, &b), scale)
}

fn cross(a: &[BigInt; 2], b: &[BigInt; 2]) -> BigInt {
    &a[0] * &b[1] - &a[1] * &b[0]
}

fn dot(a: &[BigInt; 2], b: &[BigInt; 2]) -> BigInt {
    &a[0] * &b[0] + &a[1] * &b[1]
}

fn norm_squared(a: &[BigInt; 2]) -> BigUint {
    a[0].magnitude().pow(2) + a[1].magnitude().pow(2)
}

fn encroaches(a: Point2, b: Point2, p: Point2) -> bool {
    let ([a, b, p], _) = exact_points([a, b, p]);
    // Thales' theorem expressed as an exact integer dot-product sign.
    dot(&difference(&p, &a), &difference(&p, &b)).is_negative()
}

fn sharp_corner(p: Point2, a: Point2, b: Point2) -> bool {
    let ([p, a, b], _) = exact_points([p, a, b]);
    let (u, v) = (difference(&p, &a), difference(&p, &b));
    let uv = dot(&u, &v);
    uv.is_positive() && (uv.magnitude().pow(2) << 2) > norm_squared(&u) * norm_squared(&v)
}

fn power_cmp(a: &BigUint, ae: i32, b: &BigUint, be: i32) -> Ordering {
    if a == &BigUint::ZERO || b == &BigUint::ZERO {
        return a.cmp(b);
    }
    (a.bits() as i32 + ae)
        .cmp(&(b.bits() as i32 + be))
        .then_with(|| match ae.cmp(&be) {
            Ordering::Less => a.cmp(&(b << (be - ae) as usize)),
            Ordering::Equal => a.cmp(b),
            Ordering::Greater => (a << (ae - be) as usize).cmp(b),
        })
}

struct Dyadic {
    value: BigUint,
    exp: i32,
}

impl Dyadic {
    fn positive(x: f64) -> Self {
        let (mantissa, exp) = binary_parts(x);
        Self {
            value: BigUint::from(mantissa.unsigned_abs()),
            exp,
        }
    }

    fn square(x: f64) -> Self {
        let d = Self::positive(x);
        Self {
            value: d.value.pow(2),
            exp: 2 * d.exp,
        }
    }

    fn sin_degrees_squared(degrees: f64) -> Self {
        if degrees > 1e-6 {
            return Self::square(degrees.to_radians().sin());
        }
        // At this scale the relative correction to sin(x) = x is below
        // binary64 precision. Keep the exponent separate to avoid underflow.
        let degrees = Self::square(degrees);
        let conversion = Self::square(1.0_f64.to_radians());
        Self {
            value: degrees.value * conversion.value,
            exp: degrees.exp + conversion.exp,
        }
    }

    fn cmp(&self, other: &Self) -> Ordering {
        power_cmp(&self.value, self.exp, &other.value, other.exp)
    }
}

/// Round a rational times a power of two directly to the nearest binary64.
fn scaled_ratio(numerator: &BigUint, denominator: &BigUint, exp: i32) -> f64 {
    if numerator == &BigUint::ZERO {
        return 0.0;
    }
    let mut exponent = numerator.bits() as i32 - denominator.bits() as i32 + exp;
    if power_cmp(numerator, exp, denominator, exponent) == Ordering::Less {
        exponent -= 1;
    }
    if exponent > 1023 {
        return f64::INFINITY;
    }
    if exponent < -1075 {
        return 0.0;
    }
    let quantum = (exponent - 52).max(-1074);
    let shift = exp - quantum;
    let (n, d) = if shift >= 0 {
        (numerator << shift as usize, denominator.clone())
    } else {
        (numerator.clone(), denominator << (-shift) as usize)
    };
    let significand = &n / &d;
    let remainder_doubled = (&n % &d) << 1;
    let round_up = remainder_doubled > d || (remainder_doubled == d && significand.bit(0));
    let significand = significand.to_u64().unwrap_or(0) + u64::from(round_up);
    let unit = if quantum < -1022 {
        f64::from_bits(1 << (quantum + 1074))
    } else {
        f64::from_bits(((quantum + 1023) as u64) << 52)
    };
    significand as f64 * unit
}

fn binary_ratio(numerator: &BigInt, denominator: &BigUint, exp: i32) -> f64 {
    let x = scaled_ratio(numerator.magnitude(), denominator, exp);
    if numerator.is_negative() { -x } else { x }
}

fn circumcenter([a, b, c]: [Point2; 3]) -> Result<Point2> {
    let ([a, b, c], scale) = exact_points([a, b, c]);
    let (u, v) = (difference(&a, &b), difference(&a, &c));
    let base = cross(&u, &v) * 2u32;
    let (uu, vv) = (
        BigInt::from(norm_squared(&u)),
        BigInt::from(norm_squared(&v)),
    );
    let numerator = [
        &base * &a[0] + &uu * &v[1] - &vv * &u[1],
        &base * &a[1] + &vv * &u[0] - &uu * &v[0],
    ];
    let center = numerator.map(|n| binary_ratio(&n, base.magnitude(), scale));
    if center.iter().all(|x| x.is_finite()) {
        Ok(center)
    } else {
        Err(numerical("triangle circumcenter is not representable"))
    }
}

fn shell_fraction(a: Point2, b: Point2) -> f64 {
    let (u, scale) = exact_vector(a, b);
    let length_squared = norm_squared(&u);
    let mut shell = (length_squared.bits() as i32 - 1 + 2 * scale).div_euclid(2) - 1;
    // The midpoint is closer to the larger shell iff length > 3 * 2^shell.
    if power_cmp(&length_squared, 2 * scale, &BigUint::from(9u32), 2 * shell) == Ordering::Greater {
        shell += 1;
    }
    scaled_ratio(&length_squared, &BigUint::from(1u32), 2 * (scale - shell))
        .sqrt()
        .recip()
}

fn reported_angle(a: Point2, b: Point2, c: Point2) -> f64 {
    let unit_scale = |a: Point2, b: Point2| {
        let mut v = [b[0] - a[0], b[1] - a[1]];
        if v.iter().any(|x| !x.is_finite()) {
            v = [b[0] * 0.5 - a[0] * 0.5, b[1] * 0.5 - a[1] * 0.5];
        }
        let scale = v[0].abs().max(v[1].abs());
        [v[0] / scale, v[1] / scale]
    };
    let angle = |a, b, c| {
        let u = unit_scale(a, b);
        let v = unit_scale(a, c);
        u[0].mul_add(v[1], -u[1] * v[0])
            .abs()
            .atan2(u[0].mul_add(v[0], u[1] * v[1]))
    };
    angle(a, b, c)
        .min(angle(b, c, a))
        .min(angle(c, a, b))
        .to_degrees()
}

enum Violation {
    Angle {
        sin_squared: BigUint,
        denominator: BigUint,
    },
    Area(Dyadic),
}

struct BadFace {
    id: FaceId,
    creation: usize,
    violation: Violation,
}

impl Ord for BadFace {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.violation, &other.violation) {
            (
                Violation::Angle {
                    sin_squared: a,
                    denominator: ad,
                },
                Violation::Angle {
                    sin_squared: b,
                    denominator: bd,
                },
            ) => (b * ad).cmp(&(a * bd)),
            (Violation::Area(a), Violation::Area(b)) => a.cmp(b),
            (Violation::Angle { .. }, Violation::Area(_)) => Ordering::Greater,
            (Violation::Area(_), Violation::Angle { .. }) => Ordering::Less,
        }
        .then_with(|| other.creation.cmp(&self.creation))
    }
}
impl PartialOrd for BadFace {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for BadFace {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for BadFace {}

struct Refinement<'a> {
    mesh: &'a mut Mesh,
    segments: &'a mut Vec<Segment>,
    pslg: &'a Pslg,
    limit: usize,
    min_angle: Option<Dyadic>,
    max_area: Vec<Option<Dyadic>>,
    points_by_x: BTreeMap<u64, Vec<u32>>,
    segment_boxes: BoxTree,
    sharp: Vec<[bool; 2]>,
    bad: BinaryHeap<BadFace>,
    encroached: BinaryHeap<std::cmp::Reverse<usize>>,
    queued: Vec<bool>,
    hits: Vec<usize>,
    stack: Vec<usize>,
}

impl<'a> Refinement<'a> {
    fn new(
        mesh: &'a mut Mesh,
        segments: &'a mut Vec<Segment>,
        pslg: &'a Pslg,
        opts: &Cdt2dOptions,
    ) -> Self {
        let mut max_area = vec![opts.max_area; pslg.region_names.len()];
        for &(region, cap) in &opts.region_max_area {
            let previous = &mut max_area[region as usize];
            *previous = Some(previous.map_or(cap, |limit| limit.min(cap)));
        }
        let mut points_by_x: BTreeMap<_, Vec<u32>> = BTreeMap::new();
        for (id, p) in mesh.points.iter().enumerate() {
            points_by_x
                .entry(coord_key(p[0]))
                .or_default()
                .push(id as u32);
        }
        let segment_boxes = BoxTree::new(
            segments
                .iter()
                .enumerate()
                .map(|(id, segment)| {
                    let [a, b] = segment.edge.map(|v| mesh.point(v));
                    (Bounds::diametral(a, b), id)
                })
                .collect(),
        );

        let mut endpoints = vec![Vec::new(); pslg.points.len()];
        for (root, &[a, b]) in pslg.segments.iter().enumerate() {
            endpoints[a as usize].push((root, b));
            endpoints[b as usize].push((root, a));
        }
        let sharp = pslg
            .segments
            .iter()
            .enumerate()
            .map(|(root, &[a, b])| {
                [(a, b), (b, a)].map(|(at, toward)| {
                    endpoints[at as usize].iter().any(|&(other_root, other)| {
                        root != other_root
                            && sharp_corner(mesh.point(at), mesh.point(toward), mesh.point(other))
                    })
                })
            })
            .collect();
        let queued = vec![false; segments.len()];
        Self {
            mesh,
            segments,
            pslg,
            limit: opts.max_steiner,
            min_angle: (opts.min_angle_deg > 0.0)
                .then(|| Dyadic::sin_degrees_squared(opts.min_angle_deg)),
            max_area: max_area
                .into_iter()
                .map(|area| area.map(Dyadic::positive))
                .collect(),
            points_by_x,
            segment_boxes,
            sharp,
            bad: BinaryHeap::new(),
            encroached: BinaryHeap::new(),
            queued,
            hits: Vec::new(),
            stack: Vec::new(),
        }
    }

    fn run(mut self) -> Result<()> {
        for id in 0..self.segments.len() {
            if self.encroached_by_vertex(id) {
                self.queue_split(id);
            }
        }
        for id in 0..self.mesh.faces.len() {
            if let Some(face) = self.mesh.faces[id] {
                self.queue_face(id, face);
            }
        }
        loop {
            if let Some(std::cmp::Reverse(id)) = self.encroached.pop() {
                self.split_segment(id)?;
            } else if let Some(bad) = self.bad.pop() {
                if let Some(face) = self.mesh.faces[bad.id]
                    && face.creation == bad.creation
                {
                    let point = circumcenter(face.vertices.map(|v| self.mesh.point(v)))?;
                    if self.queue_encroachments(point) {
                        self.bad.push(bad);
                        continue;
                    }
                    self.insert_center(bad.id, point)?;
                } else {
                    continue;
                }
            } else {
                return Ok(());
            }
            for i in 0..self.mesh.changes.len() {
                let (id, creation) = self.mesh.changes[i];
                if let Some(face) = self.mesh.faces[id]
                    && face.creation == creation
                {
                    self.queue_face(id, face);
                }
            }
        }
    }

    fn encroached_by_vertex(&self, id: usize) -> bool {
        let [a, b] = self.segments[id].edge.map(|v| self.mesh.point(v));
        let bounds = Bounds::diametral(a, b);
        self.points_by_x
            .range(coord_key(bounds.low[0])..=coord_key(bounds.high[0]))
            .flat_map(|(_, ids)| ids)
            .filter(|&&v| !self.segments[id].edge.contains(&v))
            .any(|&v| {
                let p = self.mesh.point(v);
                p[1] >= bounds.low[1] && p[1] <= bounds.high[1] && encroaches(a, b, p)
            })
    }

    fn queue_split(&mut self, id: usize) {
        if !self.queued[id] {
            self.queued[id] = true;
            self.encroached.push(std::cmp::Reverse(id));
        }
    }

    fn queue_encroachments(&mut self, p: Point2) -> bool {
        self.segment_boxes
            .query(Bounds::between(p, p), &mut self.hits, &mut self.stack);
        let mut any = false;
        for i in 0..self.hits.len() {
            let id = self.hits[i];
            let [a, b] = self.segments[id].edge.map(|v| self.mesh.point(v));
            if encroaches(a, b, p) {
                self.queue_split(id);
                any = true;
            }
        }
        any
    }

    fn queue_face(&mut self, id: FaceId, face: Face) {
        let Some(region) = face.region else { return };
        let max_area = &self.max_area[region as usize];
        let ([a, b, c], scale) = exact_points(face.vertices.map(|v| self.mesh.point(v)));
        let (ab, bc, ca) = (difference(&a, &b), difference(&b, &c), difference(&c, &a));
        let twice_area = cross(&ab, &bc).into_parts().1;
        let mut violation = None;
        if let Some(limit) = &self.min_angle {
            let lengths = [norm_squared(&bc), norm_squared(&ca), norm_squared(&ab)];
            let corner = [0, 1, 2]
                .into_iter()
                .min_by(|&i, &j| lengths[i].cmp(&lengths[j]))
                .unwrap_or(0);
            let denominator = &lengths[(corner + 1) % 3] * &lengths[(corner + 2) % 3];
            let sin_squared = twice_area.pow(2);
            if power_cmp(&sin_squared, 0, &(&denominator * &limit.value), limit.exp)
                == Ordering::Less
                && !(0..3).any(|i| lengths[i] == lengths[corner] && self.exempt(face.vertices, i))
            {
                violation = Some(Violation::Angle {
                    sin_squared,
                    denominator,
                });
            }
        }
        if violation.is_none()
            && let Some(limit) = max_area
        {
            let area = Dyadic {
                value: twice_area,
                exp: 2 * scale - 1,
            };
            if area.cmp(limit) == Ordering::Greater {
                violation = Some(Violation::Area(area));
            }
        }
        if let Some(violation) = violation {
            self.bad.push(BadFace {
                id,
                creation: face.creation,
                violation,
            });
        }
    }

    fn exempt(&self, vertices: [u32; 3], corner: usize) -> bool {
        let at = vertices[corner];
        if at as usize >= self.pslg.points.len() {
            return false;
        }
        let adjacent = [vertices[(corner + 1) % 3], vertices[(corner + 2) % 3]];
        let [Some(a), Some(b)] = adjacent.map(|v| self.mesh.constrained.get(&edge(at, v))) else {
            return false;
        };
        let (a, b) = (self.segments[*a].root, self.segments[*b].root);
        if a == b {
            return false;
        }
        let other = |root: usize| {
            let [u, v] = self.pslg.segments[root];
            self.mesh.point(if u == at { v } else { u })
        };
        sharp_corner(self.mesh.point(at), other(a), other(b))
    }

    fn steiner(&mut self, point: Point2) -> Result<u32> {
        if self.mesh.stats.steiner_points >= self.limit {
            return Err(FemError::Refused(
                "refinement would exceed the Steiner point limit".into(),
            ));
        }
        let key = coord_key(point[0]);
        if self
            .points_by_x
            .get(&key)
            .is_some_and(|ids| ids.iter().any(|&id| self.mesh.point(id) == point))
        {
            return Err(numerical("refinement produced a coincident vertex"));
        }
        let id = self.mesh.push_point(point)?;
        self.points_by_x.entry(key).or_default().push(id);
        self.mesh.stats.steiner_points += 1;
        self.mesh.changes.clear();
        Ok(id)
    }

    fn split_segment(&mut self, id: usize) -> Result<()> {
        let segment = self.segments[id];
        let [a, b] = segment.edge;
        let [pa, pb] = [a, b].map(|v| self.mesh.point(v));
        let [start, end] = self.pslg.segments[segment.root];
        let is_sharp = |v| {
            (v == start && self.sharp[segment.root][0]) || (v == end && self.sharp[segment.root][1])
        };
        let point = match (is_sharp(a), is_sharp(b)) {
            (true, false) => interpolate(pa, pb, shell_fraction(pa, pb)),
            (false, true) => interpolate(pb, pa, shell_fraction(pb, pa)),
            _ => interpolate(pa, pb, 0.5),
        };
        let v = self.steiner(point)?;
        self.mesh.split_edge(segment.edge, v)?;
        self.mesh.constrained.remove(&segment.edge);
        self.segments[id].active = false;
        let mut children = [(Bounds::between(point, point), 0); 2];
        for (child, other) in children.iter_mut().zip([a, b]) {
            let new_id = self.segments.len();
            let side = edge(v, other);
            self.segments.push(Segment {
                edge: side,
                ..segment
            });
            self.queued.push(false);
            self.mesh.constrained.insert(side, new_id);
            *child = (Bounds::diametral(point, self.mesh.point(other)), new_id);
        }
        self.segment_boxes.split(id, children);
        for (_, new_id) in children {
            if self.encroached_by_vertex(new_id) {
                self.queue_split(new_id);
            }
        }
        self.queue_encroachments(point);
        for &(id, _) in &self.mesh.changes {
            self.mesh
                .flips
                .extend(self.mesh.face(id).sides().map(|[a, b]| edge(a, b)));
        }
        self.mesh.lawson(None);
        self.mesh.stats.segment_splits += 1;
        Ok(())
    }

    fn insert_center(&mut self, from: FaceId, p: Point2) -> Result<()> {
        let Location::Face(id, on) = self.mesh.locate(p, from, false)? else {
            return Err(geometry(
                "triangle circumcenter lies outside the triangulation",
            ));
        };
        if self.mesh.face(from).region != self.mesh.face(id).region {
            return Err(geometry(
                "triangle circumcenter crosses into another region",
            ));
        }
        let vertex = self.steiner(p)?;
        if let Some(side) = on {
            self.mesh.split_edge(side, vertex)?;
        } else {
            self.mesh.split_face(id, vertex);
        }
        self.mesh.legalize_insertion(vertex);
        Ok(())
    }
}
