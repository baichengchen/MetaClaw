//! Piecewise-linear complexes, validation, and conforming primitive construction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use zip::result::ZipError;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use super::TriMesh2;
use super::cdt2d::{Cdt2dOptions, Pslg, triangulate};
use super::io::npy;
use super::predicates::{orient2d, orient3d};
use crate::{FemError, NONE, Point2, Point3, Result};

/// Schema identifier stored in PLC archive metadata.
pub const PLC_SCHEMA: &str = "metaclaw-fem-plc/1";

/// A labelled piecewise-linear complex in metres.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Plc {
    /// Vertex coordinates in metres.
    pub points: Vec<Point3>,
    /// Triangle vertices, indexing the point array.
    pub facet_tris: Vec<[u32; 3]>,
    /// Boundary name index for each triangle.
    pub facet_label: Vec<u32>,
    /// Exactly coplanar polygon group for each triangle.
    pub facet_polygon: Vec<u32>,
    /// Interior point and region index for each solid seed.
    pub region_seeds: Vec<(Point3, u32)>,
    /// Interior points of voids.
    pub holes: Vec<Point3>,
    /// Names indexed by region IDs.
    pub region_names: Vec<String>,
    /// Names indexed by facet labels.
    pub boundary_names: Vec<String>,
    /// Optional mesh size limits in metres, one per region.
    pub region_maxh: Option<Vec<f64>>,
    /// Tessellation tolerance in metres, zero for exact primitives.
    pub chordal_tolerance_m: f64,
    /// Description of the source geometry.
    pub source: String,
}

/// Counts and geometric bounds of a validated PLC.
#[derive(Clone, Debug, PartialEq)]
pub struct PlcReport {
    /// Number of points.
    pub points: usize,
    /// Number of facet triangles.
    pub facets: usize,
    /// Number of distinct polygon groups.
    pub polygons: usize,
    /// Number of edge-connected facet components.
    pub shells: usize,
    /// Shortest edge in metres, or positive infinity for an empty PLC.
    pub min_edge: f64,
    /// Longest edge in metres, or zero for an empty PLC.
    pub max_edge: f64,
    /// Coordinate-wise minima and maxima, with infinite extrema for no points.
    pub bbox: [Point3; 2],
}

fn invalid(message: impl Into<String>) -> FemError {
    FemError::Invalid(message.into())
}

fn geometry(message: impl Into<String>) -> FemError {
    FemError::Geometry(message.into())
}

fn finite<const N: usize>(point: [f64; N]) -> bool {
    point.into_iter().all(f64::is_finite)
}

fn point_key<const N: usize>(point: [f64; N]) -> [u64; N] {
    point.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: Point3,
    hi: Point3,
}

impl Bounds {
    const EMPTY: Self = Self {
        lo: [f64::INFINITY; 3],
        hi: [f64::NEG_INFINITY; 3],
    };

    fn point(p: Point3) -> Self {
        Self { lo: p, hi: p }
    }

    fn union(self, other: Self) -> Self {
        Self {
            lo: std::array::from_fn(|i| self.lo[i].min(other.lo[i])),
            hi: std::array::from_fn(|i| self.hi[i].max(other.hi[i])),
        }
    }

    fn overlaps(self, other: Self) -> bool {
        (0..3).all(|i| self.lo[i] <= other.hi[i] && other.lo[i] <= self.hi[i])
    }
}

#[derive(Clone, Copy)]
struct Triangle {
    points: [Point3; 3],
    bounds: Bounds,
    axis: usize,
}

impl Triangle {
    fn new(points: [Point3; 3]) -> Option<Self> {
        // Each projected determinant is a normal component. A nonzero
        // component gives an exact, nonsingular test in the projected plane.
        let axis = (0..3)
            .map(|axis| {
                let [a, b, c] = points.map(|p| project(p, axis));
                (axis, orient2d(a, b, c).abs())
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, magnitude)| *magnitude > 0.0)?
            .0;
        let bounds = points
            .into_iter()
            .map(Bounds::point)
            .fold(Bounds::EMPTY, Bounds::union);
        Some(Self {
            points,
            bounds,
            axis,
        })
    }

    fn side(self, p: Point3) -> f64 {
        let [a, b, c] = self.points;
        orient3d(a, b, c, p)
    }

    fn projected(self) -> [Point2; 3] {
        self.points.map(|p| project(p, self.axis))
    }

    fn contains(self, p: Point3) -> bool {
        self.side(p) == 0.0 && inside_triangle(self.projected(), project(p, self.axis))
    }
}

fn project(p: Point3, axis: usize) -> Point2 {
    [p[(axis + 1) % 3], p[(axis + 2) % 3]]
}

fn sides_agree(sides: [f64; 3]) -> bool {
    sides.iter().all(|&s| s >= 0.0) || sides.iter().all(|&s| s <= 0.0)
}

fn inside_triangle([a, b, c]: [Point2; 3], p: Point2) -> bool {
    sides_agree([orient2d(a, b, p), orient2d(b, c, p), orient2d(c, a, p)])
}

fn on_segment(a: Point2, b: Point2, p: Point2) -> bool {
    (0..2).all(|i| (a[i].min(b[i])..=a[i].max(b[i])).contains(&p[i]))
}

fn opposite(a: f64, b: f64) -> bool {
    (a < 0.0 && b > 0.0) || (b < 0.0 && a > 0.0)
}

fn segments_intersect(a: Point2, b: Point2, c: Point2, d: Point2) -> bool {
    let ac = orient2d(a, b, c);
    let ad = orient2d(a, b, d);
    let ca = orient2d(c, d, a);
    let cb = orient2d(c, d, b);
    (opposite(ac, ad) && opposite(ca, cb))
        || (ac == 0.0 && on_segment(a, b, c))
        || (ad == 0.0 && on_segment(a, b, d))
        || (ca == 0.0 && on_segment(c, d, a))
        || (cb == 0.0 && on_segment(c, d, b))
}

const SIDES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

fn segment_hits_triangle(p: Point3, q: Point3, tri: Triangle, sp: f64, sq: f64) -> bool {
    if opposite(sp, sq) {
        let [a, b, c] = tri.points;
        // The three line/edge orientations are homogeneous barycentric
        // signs for the plane crossing point, including edge and vertex hits.
        return sides_agree([
            orient3d(p, q, a, b),
            orient3d(p, q, b, c),
            orient3d(p, q, c, a),
        ]);
    }
    if sp != 0.0 && sq != 0.0 {
        return false;
    }
    let [p, q] = [p, q].map(|p| project(p, tri.axis));
    let t = tri.projected();
    (sp == 0.0 && inside_triangle(t, p))
        || (sq == 0.0 && inside_triangle(t, q))
        || (sp == 0.0
            && sq == 0.0
            && SIDES
                .into_iter()
                .any(|(a, b)| segments_intersect(p, q, t[a], t[b])))
}

fn triangles_intersect(a: Triangle, b: Triangle, shared: Option<Point3>) -> bool {
    let sa = a.points.map(|p| b.side(p));
    let sb = b.points.map(|p| a.side(p));
    let strictly_one_side = |s: [f64; 3]| s.iter().all(|&v| v > 0.0) || s.iter().all(|&v| v < 0.0);
    // A ray from a shared vertex through any further intersection reaches
    // an opposite edge of at least one triangle while still inside both.
    let hits = |from: Triangle, to: Triangle, sides: [f64; 3], i: usize, j: usize| {
        let [p, q] = [from.points[i], from.points[j]];
        shared.is_none_or(|vertex| p != vertex && q != vertex)
            && segment_hits_triangle(p, q, to, sides[i], sides[j])
    };
    !strictly_one_side(sa)
        && !strictly_one_side(sb)
        && SIDES
            .into_iter()
            .any(|(i, j)| hits(a, b, sa, i, j) || hits(b, a, sb, i, j))
}

fn facet_conflict(a: Triangle, b: Triangle) -> Option<&'static str> {
    let mut shared = a.points.into_iter().filter(|p| b.points.contains(p));
    let first = shared.next();
    if let (Some(p), Some(q)) = (first, shared.next()) {
        if shared.next().is_some() {
            return Some("are duplicates");
        }
        let r = a.points.into_iter().find(|&v| v != p && v != q)?;
        let s = b.points.into_iter().find(|&v| v != p && v != q)?;
        if a.side(s) == 0.0 {
            let [p, q, r, s] = [p, q, r, s].map(|v| project(v, a.axis));
            if !opposite(orient2d(p, q, r), orient2d(p, q, s)) {
                return Some("overlap on the same side of their shared edge");
            }
        }
        return None;
    }
    triangles_intersect(a, b, first).then_some("intersect beyond their shared vertices")
}

struct Bvh {
    bounds: Bounds,
    node: BvhNode,
}

enum BvhNode {
    Leaf(usize),
    Branch(Box<[Bvh; 2]>),
}

impl Bvh {
    fn build(facets: &mut [(usize, Bounds)]) -> Option<Self> {
        let &(first, first_bounds) = facets.first()?;
        let bounds = facets
            .iter()
            .skip(1)
            .fold(first_bounds, |bounds, &(_, other)| bounds.union(other));
        let node = if facets.len() == 1 {
            BvhNode::Leaf(first)
        } else {
            let axis = (0..3)
                .max_by(|&a, &b| {
                    (bounds.hi[a] - bounds.lo[a]).total_cmp(&(bounds.hi[b] - bounds.lo[b]))
                })
                .unwrap_or(0);
            let middle = facets.len() / 2;
            facets.select_nth_unstable_by(middle, |(a, ab), (b, bb)| {
                ab.lo[axis]
                    .midpoint(ab.hi[axis])
                    .total_cmp(&bb.lo[axis].midpoint(bb.hi[axis]))
                    .then(a.cmp(b))
            });
            let (left, right) = facets.split_at_mut(middle);
            BvhNode::Branch(Box::new([Self::build(left)?, Self::build(right)?]))
        };
        Some(Self { bounds, node })
    }

    fn visit(&self, bounds: Bounds, f: &mut impl FnMut(usize)) {
        if self.bounds.overlaps(bounds) {
            match &self.node {
                BvhNode::Leaf(i) => f(*i),
                BvhNode::Branch(children) => {
                    for child in children.iter() {
                        child.visit(bounds, f);
                    }
                }
            }
        }
    }
}

fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

fn validate_seeds(plc: &Plc) -> Result<()> {
    let mut seen = vec![false; plc.region_names.len()];
    for (i, &(point, region)) in plc.region_seeds.iter().enumerate() {
        if !finite(point) {
            return Err(invalid(format!(
                "region seed {i} has a nonfinite coordinate"
            )));
        }
        let Some(present) = seen.get_mut(region as usize) else {
            return Err(invalid(format!(
                "region seed {i} has out-of-range region {region}"
            )));
        };
        *present = true;
    }
    if let Some(i) = seen.iter().position(|&present| !present) {
        return Err(invalid(format!("region {i} has no seed")));
    }
    for (i, &point) in plc.holes.iter().enumerate() {
        if !finite(point) {
            return Err(invalid(format!("hole {i} has a nonfinite coordinate")));
        }
    }
    if let Some(maxh) = &plc.region_maxh {
        check_length("region_maxh", maxh.len(), seen.len())?;
        for (i, &value) in maxh.iter().enumerate() {
            if !value.is_finite() || value <= 0.0 {
                return Err(invalid(format!(
                    "region_maxh[{i}] must be finite and positive"
                )));
            }
        }
    }
    Ok(())
}

fn check_length(name: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(invalid(format!(
            "{name} length {actual} must be {expected} (first mismatched index {})",
            actual.min(expected)
        )));
    }
    Ok(())
}

fn validated_triangles(plc: &Plc) -> Result<Vec<Triangle>> {
    let count = plc.facet_tris.len();
    check_length("facet_label", plc.facet_label.len(), count)?;
    check_length("facet_polygon", plc.facet_polygon.len(), count)?;
    let mut keys = BTreeSet::new();
    for (i, &point) in plc.points.iter().enumerate() {
        if !finite(point) {
            return Err(invalid(format!("point {i} has a nonfinite coordinate")));
        }
        if !keys.insert(point_key(point)) {
            return Err(invalid(format!("point {i} duplicates an earlier point")));
        }
    }
    let mut triangles = Vec::with_capacity(count);
    for (i, &indices) in plc.facet_tris.iter().enumerate() {
        for vertex in indices {
            if vertex as usize >= plc.points.len() {
                return Err(invalid(format!(
                    "facet {i} has out-of-range point index {vertex}"
                )));
            }
        }
        if SIDES.into_iter().any(|(a, b)| indices[a] == indices[b]) {
            return Err(invalid(format!("facet {i} has a repeated vertex")));
        }
        let points = indices.map(|v| plc.points[v as usize]);
        let triangle = Triangle::new(points)
            .ok_or_else(|| invalid(format!("facet {i} is exactly collinear")))?;
        if plc.facet_label[i] as usize >= plc.boundary_names.len() {
            return Err(invalid(format!(
                "facet {i} has out-of-range label {}",
                plc.facet_label[i]
            )));
        }
        triangles.push(triangle);
    }
    Ok(triangles)
}

fn check_intersections(plc: &Plc, triangles: &[Triangle]) -> Result<()> {
    let mut leaves: Vec<_> = triangles
        .iter()
        .enumerate()
        .map(|(i, t)| (i, t.bounds))
        .collect();
    let Some(tree) = Bvh::build(&mut leaves) else {
        return Ok(());
    };
    for (i, &triangle) in triangles.iter().enumerate() {
        let mut first = None;
        tree.visit(triangle.bounds, &mut |j| {
            if i < j
                && first.is_none_or(|(k, _)| j < k)
                && let Some(conflict) = facet_conflict(triangle, triangles[j])
            {
                first = Some((j, conflict));
            }
        });
        if let Some((j, conflict)) = first {
            return Err(geometry(format!("facets {i} and {j} {conflict}")));
        }
    }
    let seeds = plc.region_seeds.iter().map(|&(p, _)| p);
    for (kind, i, p) in seeds.enumerate().map(|(i, p)| ("region seed", i, p)).chain(
        plc.holes
            .iter()
            .copied()
            .enumerate()
            .map(|(i, p)| ("hole", i, p)),
    ) {
        let mut first = usize::MAX;
        tree.visit(Bounds::point(p), &mut |j| {
            if j < first && triangles[j].contains(p) {
                first = j;
            }
        });
        if first != usize::MAX {
            return Err(geometry(format!("{kind} {i} lies on facet {first}")));
        }
    }
    Ok(())
}

/// Validate coordinates, indices, polygon groups, shell edges, intersections and seeds.
/// Each shell edge must belong to at least two facets.
pub fn validate_plc(plc: &Plc) -> Result<PlcReport> {
    let triangles = validated_triangles(plc)?;
    validate_seeds(plc)?;
    if !plc.chordal_tolerance_m.is_finite() || plc.chordal_tolerance_m < 0.0 {
        return Err(invalid(
            "chordal_tolerance_m must be finite and nonnegative",
        ));
    }
    let mut polygons = BTreeMap::new();
    let mut edges = BTreeMap::<_, (usize, usize)>::new();
    let mut parents: Vec<_> = (0..triangles.len()).collect();
    for (i, triangle) in triangles.iter().enumerate() {
        let id = plc.facet_polygon[i];
        let &mut first = polygons.entry(id).or_insert(i);
        if plc.facet_label[i] != plc.facet_label[first] {
            return Err(geometry(format!(
                "facet {i} disagrees with facet {first} on polygon {id} label"
            )));
        }
        if first != i
            && triangle
                .points
                .iter()
                .any(|&p| triangles[first].side(p) != 0.0)
        {
            return Err(geometry(format!(
                "facet {i} is not coplanar with facet {first} in polygon {id}"
            )));
        }
        for (a, b) in SIDES {
            let [a, b] = [plc.facet_tris[i][a], plc.facet_tris[i][b]];
            let (first, count) = edges.entry([a.min(b), a.max(b)]).or_insert((i, 0));
            *count += 1;
            let a = root(&mut parents, *first);
            let b = root(&mut parents, i);
            parents[a.max(b)] = a.min(b);
        }
    }
    let mut min_edge = f64::INFINITY;
    let mut max_edge: f64 = 0.0;
    let mut open = None;
    for (&edge, &(first, count)) in &edges {
        if count == 1 && open.is_none_or(|(i, _)| first < i) {
            open = Some((first, edge));
        }
        let [a, b] = edge.map(|v| plc.points[v as usize]);
        let length = norm(sub(a, b));
        min_edge = min_edge.min(length);
        max_edge = max_edge.max(length);
    }
    if let Some((first, edge)) = open {
        return Err(geometry(format!(
            "open shell: edge {edge:?} of facet {first} belongs to only one facet"
        )));
    }
    check_intersections(plc, &triangles)?;

    let bbox = plc
        .points
        .iter()
        .copied()
        .map(Bounds::point)
        .fold(Bounds::EMPTY, Bounds::union);
    Ok(PlcReport {
        points: plc.points.len(),
        facets: triangles.len(),
        polygons: polygons.len(),
        shells: parents.iter().enumerate().filter(|&(i, &p)| i == p).count(),
        min_edge,
        max_edge,
        bbox: [bbox.lo, bbox.hi],
    })
}

fn sub(a: Point3, b: Point3) -> Point3 {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: Point3, b: Point3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point3, b: Point3) -> Point3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: Point3) -> f64 {
    a[0].hypot(a[1]).hypot(a[2])
}

fn unit(v: Point3) -> Option<Point3> {
    let scale = v.into_iter().map(f64::abs).fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let scaled = v.map(|x| x / scale);
    let length = norm(scaled);
    Some(scaled.map(|x| x / length))
}

fn segment_distance(p: Point3, a: Point3, b: Point3) -> f64 {
    let ap = sub(p, a);
    let ab = sub(b, a);
    let Some(direction) = unit(ab) else {
        return norm(ap).min(norm(sub(p, b)));
    };
    let along = dot(ap, direction);
    if along <= 0.0 {
        norm(ap)
    } else if along >= norm(ab) {
        norm(sub(p, b))
    } else {
        norm(cross(ap, direction))
    }
}

fn triangle_distance(p: Point3, triangle: [Point3; 3]) -> f64 {
    let [a, b, c] = triangle;
    let normal = unit(sub(b, a))
        .zip(unit(sub(c, a)))
        .and_then(|(ab, ac)| unit(cross(ab, ac)));
    if let Some(normal) = normal {
        let inside = SIDES.into_iter().all(|(i, j)| {
            unit(sub(triangle[j], triangle[i]))
                .is_some_and(|edge| dot(cross(normal, edge), sub(p, triangle[i])) >= 0.0)
        });
        if inside {
            return dot(normal, sub(p, a)).abs();
        }
    }
    SIDES
        .into_iter()
        .map(|(i, j)| segment_distance(p, triangle[i], triangle[j]))
        .fold(f64::INFINITY, f64::min)
}

/// Return the minimum Euclidean distance to the PLC's triangles, in metres.
/// An empty surface or a nonfinite query has distance positive infinity.
pub fn surface_distance(plc: &Plc, p: Point3) -> f64 {
    if !finite(p) {
        return f64::INFINITY;
    }
    plc.facet_tris
        .iter()
        .filter_map(|&indices| {
            let [a, b, c] = indices.map(|i| plc.points.get(i as usize).copied());
            let triangle = [a?, b?, c?];
            triangle
                .iter()
                .all(|&v| finite(v))
                .then(|| triangle_distance(p, triangle))
        })
        .fold(f64::INFINITY, f64::min)
}

/// Axis-aligned bounds and region ID for a box. Use NONE for a void.
#[derive(Clone, Copy, Debug)]
pub struct BoxSpec {
    /// Minimum coordinates in metres.
    pub min: Point3,
    /// Maximum coordinates in metres.
    pub max: Point3,
    /// Region ID, or NONE for a void.
    pub region: u32,
}

#[derive(Default)]
struct Primitive {
    plc: Plc,
    vertices: BTreeMap<[u64; 3], u32>,
    interfaces: BTreeMap<String, u32>,
    next_polygon: u32,
}

impl Primitive {
    fn new(regions: &[String], names: &[String], source: &str) -> Self {
        Self {
            plc: Plc {
                region_names: regions.to_vec(),
                boundary_names: names.to_vec(),
                source: source.into(),
                ..Plc::default()
            },
            ..Self::default()
        }
    }

    fn vertex(&mut self, point: Point3) -> Result<u32> {
        let next = index32(self.plc.points.len())?;
        let id = self.vertices.entry(point_key(point)).or_insert(next);
        if *id == next {
            self.plc.points.push(point);
        }
        Ok(*id)
    }

    fn append_label(&mut self, name: String) -> Result<u32> {
        let label = index32(self.plc.boundary_names.len())?;
        self.plc.boundary_names.push(name);
        Ok(label)
    }

    fn interface(&mut self, a: u32, b: u32) -> Result<u32> {
        let name = if a == NONE || b == NONE {
            format!("wall:{}", a.min(b))
        } else {
            format!("iface:{}-{}", a.min(b), a.max(b))
        };
        if let Some(&label) = self.interfaces.get(&name) {
            return Ok(label);
        }
        let label = self.append_label(name.clone())?;
        self.interfaces.insert(name, label);
        Ok(label)
    }

    fn add_face(
        &mut self,
        points: impl IntoIterator<Item = Point3>,
        triangles: &[[u32; 3]],
        label: u32,
    ) -> Result<()> {
        let ids = points
            .into_iter()
            .map(|p| self.vertex(p))
            .collect::<Result<Vec<_>>>()?;
        let polygon = self.next_polygon;
        self.next_polygon = polygon
            .checked_add(1)
            .ok_or_else(|| FemError::Refused("PLC exceeds u32 polygon indexing".into()))?;
        for &triangle in triangles {
            let [a, b, c] = triangle.map(|v| ids.get(v as usize).copied());
            let (Some(a), Some(b), Some(c)) = (a, b, c) else {
                return Err(geometry(
                    "facet triangulation returned an out-of-range point index",
                ));
            };
            self.plc.facet_tris.push([a, b, c]);
            self.plc.facet_label.push(label);
            self.plc.facet_polygon.push(polygon);
        }
        Ok(())
    }

    fn seed(&mut self, point: Point3, region: u32) {
        if region == NONE {
            self.plc.holes.push(point);
        } else {
            self.plc.region_seeds.push((point, region));
        }
    }

    fn finish(self) -> Result<Plc> {
        validate_plc(&self.plc)?;
        Ok(self.plc)
    }
}

fn index32(index: usize) -> Result<u32> {
    u32::try_from(index).map_err(|_| FemError::Refused("PLC exceeds u32 indexing".into()))
}

fn triangulate_face(points: &[Point2], seed: Point2) -> Result<Vec<[u32; 3]>> {
    let count = index32(points.len())?;
    let input = Pslg {
        points: points.to_vec(),
        segments: (0..count).map(|a| [a, (a + 1) % count]).collect(),
        segment_label: vec![0; points.len()],
        label_names: vec![String::new()],
        region_seeds: vec![(seed, 0)],
        region_names: vec![String::new()],
        holes: Vec::new(),
    };
    Ok(triangulate_facet_pslg(&input)?.tris)
}

fn triangulate_facet_pslg(input: &Pslg) -> Result<TriMesh2> {
    let mesh = triangulate(
        input,
        &Cdt2dOptions {
            min_angle_deg: 0.0,
            max_area: None,
            region_max_area: Vec::new(),
            max_segment_length: None,
            ..Default::default()
        },
    )?;
    if mesh.points != input.points {
        return Err(geometry("facet triangulation changed its input points"));
    }
    Ok(mesh)
}

fn strict_midpoint(lo: f64, hi: f64) -> Option<f64> {
    let mid = lo.midpoint(hi);
    (lo < mid && mid < hi).then_some(mid)
}

fn box_corners(lo: Point2, hi: Point2) -> [Point2; 4] {
    [lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]
}

fn add_rectangle(
    primitive: &mut Primitive,
    points: [Point3; 4],
    planar: [Point2; 4],
    label: u32,
) -> Result<()> {
    let lo = planar[0];
    let hi = planar[2];
    let (planar, seed) = match (strict_midpoint(lo[0], hi[0]), strict_midpoint(lo[1], hi[1])) {
        (Some(x), Some(y)) => (planar, [x, y]),
        // The projected rectangle may be only one float wide. Use a
        // unit-square chart to give the CDT a representable seed.
        _ => (box_corners([0.0; 2], [1.0; 2]), [0.5; 2]),
    };
    let triangles = triangulate_face(&planar, seed)?;
    primitive.add_face(points, &triangles, label)
}

fn lift([u, v]: Point2, axis: usize, plane: f64) -> Point3 {
    let mut point = [plane; 3];
    point[(axis + 1) % 3] = u;
    point[(axis + 2) % 3] = v;
    point
}

fn validate_box(spec: &BoxSpec, index: usize, names: &[String]) -> Result<()> {
    if !finite(spec.min) || !finite(spec.max) || (0..3).any(|i| spec.min[i] >= spec.max[i]) {
        return Err(invalid(format!(
            "box {index} must have finite, strictly ordered bounds"
        )));
    }
    if spec.region != NONE && spec.region as usize >= names.len() {
        return Err(invalid(format!(
            "box {index} has out-of-range region {}",
            spec.region
        )));
    }
    Ok(())
}

fn box_center(spec: &BoxSpec) -> Result<Point3> {
    let middle = std::array::from_fn(|i| strict_midpoint(spec.min[i], spec.max[i]));
    match middle {
        [Some(x), Some(y), Some(z)] => Ok([x, y, z]),
        _ => Err(geometry("box has no representable interior seed")),
    }
}

fn inside_box(point: Point3, spec: &BoxSpec) -> bool {
    (0..3).all(|i| (spec.min[i]..=spec.max[i]).contains(&point[i]))
}

fn outer_box_seed(boxes: &[BoxSpec], coordinates: &[Vec<f64>; 3]) -> Result<Point3> {
    let middle = box_center(&boxes[0])?;
    if !boxes[1..].iter().any(|b| inside_box(middle, b)) {
        return Ok(middle);
    }

    // On an open x/y grid cell each intersecting box covers a fixed z interval.
    // Search the complement of those intervals for a seed in the background.
    let mut intervals = Vec::new();
    for x in coordinates[0]
        .windows(2)
        .filter_map(|p| strict_midpoint(p[0], p[1]))
    {
        for y in coordinates[1]
            .windows(2)
            .filter_map(|p| strict_midpoint(p[0], p[1]))
        {
            intervals.clear();
            intervals.extend(
                boxes[1..]
                    .iter()
                    .filter(|b| {
                        (b.min[0]..=b.max[0]).contains(&x) && (b.min[1]..=b.max[1]).contains(&y)
                    })
                    .map(|b| [b.min[2], b.max[2]]),
            );
            intervals.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
            let mut floor = boxes[0].min[2];
            for &[lo, hi] in &intervals {
                if let Some(z) = strict_midpoint(floor, lo) {
                    return Ok([x, y, z]);
                }
                floor = floor.max(hi);
            }
            if let Some(z) = strict_midpoint(floor, boxes[0].max[2]) {
                return Ok([x, y, z]);
            }
        }
    }
    Err(geometry(
        "outer box has no representable seed outside the inner boxes",
    ))
}

fn canonical_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn box_coordinates(boxes: &[BoxSpec]) -> [Vec<f64>; 3] {
    std::array::from_fn(|i| {
        let mut coordinates: Vec<_> = boxes
            .iter()
            .flat_map(|b| [canonical_zero(b.min[i]), canonical_zero(b.max[i])])
            .collect();
        coordinates.sort_unstable_by(f64::total_cmp);
        coordinates.dedup();
        coordinates
    })
}

fn coordinate_index(coordinates: &[f64], value: f64) -> Result<usize> {
    coordinates
        .binary_search_by(|x| x.total_cmp(&canonical_zero(value)))
        .map_err(|_| geometry("box bound missing from arrangement"))
}

fn add_box_faces(
    primitive: &mut Primitive,
    outer: &BoxSpec,
    boxes: &[BoxSpec],
    coordinates: &[Vec<f64>; 3],
    axis: usize,
) -> Result<()> {
    let u = (axis + 1) % 3;
    let v = (axis + 2) % 3;
    // Full coordinate lines across the covered rectangles also propagate
    // subdivisions to perpendicular faces, avoiding hanging vertices on edges.
    let mut cells = BTreeMap::<[usize; 3], [Option<usize>; 2]>::new();
    for (id, b) in boxes.iter().enumerate() {
        let start_u = coordinate_index(&coordinates[u], b.min[u])?;
        let end_u = coordinate_index(&coordinates[u], b.max[u])?;
        let start_v = coordinate_index(&coordinates[v], b.min[v])?;
        let end_v = coordinate_index(&coordinates[v], b.max[v])?;
        for (face, value) in [b.min[axis], b.max[axis]].into_iter().enumerate() {
            let plane = coordinate_index(&coordinates[axis], value)?;
            for i in start_u..end_u {
                for j in start_v..end_v {
                    cells.entry([plane, i, j]).or_default()[1 - face] = Some(id);
                }
            }
        }
    }
    for ([plane, i, j], [minus, plus]) in cells {
        let coordinate = coordinates[axis][plane];
        let label = if coordinate == outer.min[axis] || coordinate == outer.max[axis] {
            index32(2 * axis + usize::from(coordinate == outer.max[axis]))?
        } else {
            let a = minus.map_or(outer.region, |i| boxes[i].region);
            let b = plus.map_or(outer.region, |i| boxes[i].region);
            if a == NONE && b == NONE {
                continue;
            }
            primitive.interface(a, b)?
        };
        let face = box_corners(
            [coordinates[u][i], coordinates[v][j]],
            [coordinates[u][i + 1], coordinates[v][j + 1]],
        );
        add_rectangle(
            primitive,
            face.map(|p| lift(p, axis, coordinate)),
            face,
            label,
        )?;
    }
    Ok(())
}

/// Construct axis-aligned box facets with coincident patches represented once.
/// The first box encloses all others. Exterior names are ordered xmin, xmax,
/// ymin, ymax, zmin, zmax. An insert may share part of an exterior face.
pub fn box_stack_plc(
    boxes: &[BoxSpec],
    region_names: &[String],
    outer_names: &[String; 6],
) -> Result<Plc> {
    let Some(outer) = boxes.first() else {
        return Err(invalid("box stack has no outer box"));
    };
    if outer.region == NONE {
        return Err(invalid("box 0 (outer box) must have a solid region"));
    }
    let mut components: Vec<_> = (0..boxes.len()).collect();
    for (i, b) in boxes.iter().enumerate() {
        validate_box(b, i, region_names)?;
        if !inside_box(b.min, outer) || !inside_box(b.max, outer) {
            return Err(invalid(format!("box {i} lies outside box 0")));
        }
        let mut component = i;
        if (0..3).any(|axis| b.min[axis] == outer.min[axis] || b.max[axis] == outer.max[axis]) {
            component = 0;
        }
        for (j, previous) in boxes.iter().enumerate().take(i).skip(1) {
            if (0..3).all(|k| b.min[k] < previous.max[k] && previous.min[k] < b.max[k]) {
                return Err(invalid(format!("box {i} overlaps the interior of box {j}")));
            }
            if (0..3).all(|k| b.min[k] <= previous.max[k] && previous.min[k] <= b.max[k]) {
                let other = root(&mut components, j);
                components[component.max(other)] = component.min(other);
                component = component.min(other);
            }
        }
        components[i] = component;
    }
    let coordinates = box_coordinates(boxes);
    let mut primitive = Primitive::new(region_names, outer_names, "box_stack");
    primitive.seed(outer_box_seed(boxes, &coordinates)?, outer.region);
    for b in &boxes[1..] {
        primitive.seed(box_center(b)?, b.region);
    }
    validate_seeds(&primitive.plc)?;
    // Only boxes with intersecting boundaries need synchronized subdivisions.
    let mut connected = BTreeMap::<_, Vec<_>>::new();
    for (i, &b) in boxes.iter().enumerate() {
        connected
            .entry(root(&mut components, i))
            .or_default()
            .push(b);
    }
    for component in connected.values() {
        let coordinates = box_coordinates(component);
        for axis in 0..3 {
            add_box_faces(&mut primitive, outer, component, &coordinates, axis)?;
        }
    }
    primitive.finish()
}

fn polygon_seed(points: &[Point2]) -> Result<Point2> {
    if points.len() < 3 {
        return Err(invalid("prism polygon needs at least three vertices"));
    }
    let mut unique = BTreeSet::new();
    for (i, &p) in points.iter().enumerate() {
        if !finite(p) || !unique.insert(point_key(p)) {
            return Err(invalid(format!(
                "prism polygon vertex {i} is nonfinite or duplicated"
            )));
        }
    }
    let n = points.len();
    let ear = |i: usize| [points[(i + n - 1) % n], points[i], points[(i + 1) % n]];
    let first = (0..n)
        .min_by(|&a, &b| {
            canonical_zero(points[a][0])
                .total_cmp(&canonical_zero(points[b][0]))
                .then(canonical_zero(points[a][1]).total_cmp(&canonical_zero(points[b][1])))
        })
        .unwrap_or(0);
    let [a, b, c] = ear(first);
    if orient2d(a, b, c) <= 0.0 {
        return Err(invalid(
            "prism polygon must be simple and counter-clockwise",
        ));
    }

    // An interior point of a convex ear seeds the planar CDT and the prism.
    for i in 0..n {
        let [a, b, c] = ear(i);
        if orient2d(a, b, c) <= 0.0
            || points
                .iter()
                .copied()
                .any(|p| p != a && p != b && p != c && inside_triangle([a, b, c], p))
        {
            continue;
        }
        let p = std::array::from_fn(|j| a[j].midpoint(c[j]).midpoint(b[j]));
        if orient2d(a, b, p) > 0.0 && orient2d(b, c, p) > 0.0 && orient2d(c, a, p) > 0.0 {
            return Ok(p);
        }
    }
    Err(geometry(
        "prism polygon has no representable interior ear seed",
    ))
}

fn seed_outside_prism(outer: &BoxSpec, polygon: &[Point2], z0: f64, z1: f64) -> Result<Point3> {
    let mut seed = box_center(outer)?;
    if let Some(z) = strict_midpoint(outer.min[2], z0).or_else(|| strict_midpoint(z1, outer.max[2]))
    {
        seed[2] = z;
        return Ok(seed);
    }
    let [x, y] = planar_seed_outside_prism(outer, polygon)?;
    Ok([x, y, seed[2]])
}

fn planar_seed_outside_prism(outer: &BoxSpec, polygon: &[Point2]) -> Result<Point2> {
    let mut seed = project(box_center(outer)?, 2);
    for axis in 0..2 {
        let lo = polygon
            .iter()
            .map(|p| p[axis])
            .fold(f64::INFINITY, f64::min);
        let hi = polygon
            .iter()
            .map(|p| p[axis])
            .fold(f64::NEG_INFINITY, f64::max);
        if let Some(mid) =
            strict_midpoint(outer.min[axis], lo).or_else(|| strict_midpoint(hi, outer.max[axis]))
        {
            seed[axis] = mid;
            return Ok(seed);
        }
    }
    Err(geometry(
        "outer box has no representable seed outside the prism",
    ))
}

fn add_split_prism_face(
    primitive: &mut Primitive,
    outer: &BoxSpec,
    polygon: &[Point2],
    inside: Point2,
    z: f64,
    label: u32,
) -> Result<()> {
    let mut points = box_corners(project(outer.min, 2), project(outer.max, 2)).to_vec();
    let outside = planar_seed_outside_prism(outer, polygon)?;
    points.extend_from_slice(polygon);
    let count = index32(points.len())?;
    let segments: Vec<_> = (0..4)
        .map(|i| [i, (i + 1) % 4])
        .chain((4..count).map(|i| [i, if i + 1 == count { 4 } else { i + 1 }]))
        .collect();
    let mesh = triangulate_facet_pslg(&Pslg {
        points,
        segment_label: vec![0; segments.len()],
        segments,
        label_names: vec![String::new()],
        region_seeds: vec![(outside, 0), (inside, 1)],
        region_names: vec!["exterior".into(), "footprint".into()],
        holes: Vec::new(),
    })?;
    let mut parts = [Vec::new(), Vec::new()];
    for (tri, region) in mesh.tris.into_iter().zip(mesh.tri_region) {
        parts[region as usize].push(tri);
    }
    for tris in &parts {
        primitive.add_face(mesh.points.iter().map(|&p| lift(p, 2, z)), tris, label)?;
    }
    Ok(())
}

fn add_prism_sides(
    primitive: &mut Primitive,
    polygon: &[Point2],
    z0: f64,
    z1: f64,
    label: u32,
) -> Result<()> {
    for i in 0..polygon.len() {
        let [mut a, mut b] = [polygon[i], polygon[(i + 1) % polygon.len()]];
        let axis = usize::from(a[0] == b[0]);
        if a[axis] > b[axis] {
            std::mem::swap(&mut a, &mut b);
        }
        add_rectangle(
            primitive,
            [
                [a[0], a[1], z0],
                [b[0], b[1], z0],
                [b[0], b[1], z1],
                [a[0], a[1], z1],
            ],
            box_corners([a[axis], z0], [b[axis], z1]),
            label,
        )?;
    }
    Ok(())
}

/// Extrude a simple CCW polygon between two z planes, optionally inside a box.
/// The side label is supplied by the caller. A cap flush with the box splits
/// the exterior face along the polygon perimeter and uses the exterior label.
pub fn polygon_prism_plc(
    polygon: &[Point2],
    z0: f64,
    z1: f64,
    region: u32,
    outer: Option<(BoxSpec, [String; 6])>,
    region_names: &[String],
    side_name: &str,
) -> Result<Plc> {
    if !z0.is_finite() || !z1.is_finite() || z0 >= z1 {
        return Err(invalid("prism requires finite z0 < z1"));
    }
    if region != NONE && region as usize >= region_names.len() {
        return Err(invalid(format!("prism has out-of-range region {region}")));
    }
    if outer.is_none() && (region != 0 || region_names.len() != 1) {
        return Err(invalid(
            "standalone prism requires one solid region with index 0",
        ));
    }
    let seed = polygon_seed(polygon)?;
    let z = strict_midpoint(z0, z1)
        .ok_or_else(|| geometry("prism has no representable interior z seed"))?;
    let (mut primitive, cap_labels) = if let Some((outer, names)) = outer {
        validate_box(&outer, 0, region_names)?;
        if outer.region == NONE {
            return Err(invalid("outer box must have a solid region"));
        }
        if z0 < outer.min[2]
            || z1 > outer.max[2]
            || polygon
                .iter()
                .any(|p| (0..2).any(|i| p[i] <= outer.min[i] || p[i] >= outer.max[i]))
        {
            return Err(invalid(
                "prism must lie within the outer box and strictly inside its xy extent",
            ));
        }
        let mut primitive = Primitive::new(region_names, &names, "polygon_prism");
        primitive.seed(seed_outside_prism(&outer, polygon, z0, z1)?, outer.region);
        primitive.seed([seed[0], seed[1], z], region);
        validate_seeds(&primitive.plc)?;
        let coordinates = box_coordinates(&[outer]);
        for axis in 0..2 {
            add_box_faces(&mut primitive, &outer, &[outer], &coordinates, axis)?;
        }
        let mut cap_labels = [None; 2];
        let rectangle = box_corners(project(outer.min, 2), project(outer.max, 2));
        for (i, (cap_z, box_z)) in [(z0, outer.min[2]), (z1, outer.max[2])]
            .into_iter()
            .enumerate()
        {
            let label = index32(4 + i)?;
            if cap_z == box_z {
                add_split_prism_face(&mut primitive, &outer, polygon, seed, box_z, label)?;
            } else {
                add_rectangle(
                    &mut primitive,
                    rectangle.map(|p| lift(p, 2, box_z)),
                    rectangle,
                    label,
                )?;
                cap_labels[i] = Some(primitive.interface(outer.region, region)?);
            }
        }
        (primitive, cap_labels)
    } else {
        let mut primitive = Primitive::new(
            region_names,
            &["zmin".into(), "zmax".into()],
            "polygon_prism",
        );
        primitive.seed([seed[0], seed[1], z], region);
        (primitive, [Some(0), Some(1)])
    };
    let side = primitive.append_label(side_name.into())?;
    if cap_labels.iter().any(Option::is_some) {
        let caps = triangulate_face(polygon, seed)?;
        for (z, label) in [z0, z1].into_iter().zip(cap_labels) {
            if let Some(label) = label {
                primitive.add_face(polygon.iter().map(|&p| lift(p, 2, z)), &caps, label)?;
            }
        }
    }
    add_prism_sides(&mut primitive, polygon, z0, z1, side)?;
    primitive.finish()
}

/// Construct a z-axis cylinder using an inscribed regular polygon.
#[allow(clippy::too_many_arguments)]
pub fn cylinder_plc(
    center: Point2,
    radius: f64,
    segments: u32,
    z0: f64,
    z1: f64,
    region: u32,
    outer: Option<(BoxSpec, [String; 6])>,
    region_names: &[String],
    side_name: &str,
) -> Result<Plc> {
    if !finite(center) || !radius.is_finite() || radius <= 0.0 || segments < 6 {
        return Err(invalid(
            "cylinder requires a finite center, positive finite radius and at least six segments",
        ));
    }
    let mut polygon = Vec::new();
    polygon
        .try_reserve(segments as usize)
        .map_err(|_| FemError::Refused("unable to allocate cylinder polygon".into()))?;
    polygon.extend((0..segments).map(|k| {
        let angle = std::f64::consts::TAU * f64::from(k) / f64::from(segments);
        let (sine, cosine) = angle.sin_cos();
        [center[0] + radius * cosine, center[1] + radius * sine]
    }));
    let mut plc = polygon_prism_plc(&polygon, z0, z1, region, outer, region_names, side_name)?;
    plc.source = "cylinder".into();
    Ok(plc)
}

#[derive(Serialize, Deserialize)]
struct PlcMetadata<Text, Names, Maxh> {
    schema: Text,
    kind: Text,
    length_unit: Text,
    region_names: Names,
    boundary_names: Names,
    #[serde(
        deserialize_with = "Deserialize::deserialize",
        bound(deserialize = "Maxh: Deserialize<'de>")
    )]
    region_maxh: Maxh,
    chordal_tolerance_m: f64,
    source: Text,
}

type PlcArchiveWriter = ZipWriter<BufWriter<File>>;
type PlcArchiveReader = ZipArchive<BufReader<File>>;

/// Validate and write a PLC as a stored NPZ archive in the PLC schema.
pub fn write_plc_npz(path: &Path, plc: &Plc) -> Result<()> {
    validate_plc(plc)?;
    let file = File::create(path)
        .map_err(|err| FemError::Io(format!("create PLC NPZ {}: {err}", path.display())))?;
    let mut archive = ZipWriter::new(BufWriter::new(file));
    let (seeds, seed_ids): (Vec<_>, Vec<_>) = plc.region_seeds.iter().copied().unzip();
    for (name, points) in [
        ("points.npy", plc.points.as_slice()),
        ("region_seeds.npy", seeds.as_slice()),
        ("holes.npy", plc.holes.as_slice()),
    ] {
        start_plc_entry(&mut archive, name)?;
        npy::write_f64(&mut archive, &[points.len(), 3], points.as_flattened())?;
    }
    start_plc_entry(&mut archive, "facet_tris.npy")?;
    npy::write_u32(
        &mut archive,
        &[plc.facet_tris.len(), 3],
        plc.facet_tris.as_flattened(),
    )?;
    for (name, ids) in [
        ("facet_label.npy", plc.facet_label.as_slice()),
        ("facet_polygon.npy", plc.facet_polygon.as_slice()),
        ("region_seed_id.npy", seed_ids.as_slice()),
    ] {
        start_plc_entry(&mut archive, name)?;
        npy::write_u32(&mut archive, &[ids.len()], ids)?;
    }
    let metadata = PlcMetadata {
        schema: PLC_SCHEMA,
        kind: "plc",
        length_unit: "m",
        region_names: &plc.region_names,
        boundary_names: &plc.boundary_names,
        region_maxh: &plc.region_maxh,
        chordal_tolerance_m: plc.chordal_tolerance_m,
        source: plc.source.as_str(),
    };
    start_plc_entry(&mut archive, "meta.json")?;
    serde_json::to_writer(&mut archive, &metadata)
        .map_err(|err| FemError::Io(format!("write PLC NPZ meta.json: {err}")))?;
    let mut file = archive
        .finish()
        .map_err(|err| FemError::Io(format!("finish PLC NPZ: {err}")))?;
    file.flush()?;
    Ok(())
}

/// Read a stored or deflated PLC archive and validate the decoded geometry.
pub fn read_plc_npz(path: &Path) -> Result<Plc> {
    let file = File::open(path)
        .map_err(|err| FemError::Io(format!("open PLC NPZ {}: {err}", path.display())))?;
    let mut archive = ZipArchive::new(BufReader::new(file))
        .map_err(|err| FemError::Io(format!("read PLC NPZ {}: {err}", path.display())))?;
    let metadata: PlcMetadata<String, Vec<String>, Option<Vec<f64>>> =
        serde_json::from_slice(&read_plc_entry(&mut archive, "meta.json")?)
            .map_err(|err| FemError::Invalid(format!("invalid PLC NPZ meta.json: {err}")))?;
    for (field, actual, expected) in [
        ("schema", metadata.schema.as_str(), PLC_SCHEMA),
        ("kind", metadata.kind.as_str(), "plc"),
        ("length_unit", metadata.length_unit.as_str(), "m"),
    ] {
        if actual != expected {
            return Err(FemError::Invalid(format!(
                "PLC NPZ metadata {field} must be {expected:?}, got {actual:?}"
            )));
        }
    }
    let points = read_plc_triplets(&mut archive, "points.npy", npy::read_f64)?;
    let facet_tris = read_plc_triplets(&mut archive, "facet_tris.npy", npy::read_u32)?;
    let facet_label = read_plc_ids(&mut archive, "facet_label.npy", facet_tris.len())?;
    let facet_polygon = read_plc_ids(&mut archive, "facet_polygon.npy", facet_tris.len())?;
    let seeds = read_plc_triplets(&mut archive, "region_seeds.npy", npy::read_f64)?;
    let seed_ids = read_plc_ids(&mut archive, "region_seed_id.npy", seeds.len())?;
    let holes = read_plc_triplets(&mut archive, "holes.npy", npy::read_f64)?;
    let plc = Plc {
        points,
        facet_tris,
        facet_label,
        facet_polygon,
        region_seeds: seeds.into_iter().zip(seed_ids).collect(),
        holes,
        region_names: metadata.region_names,
        boundary_names: metadata.boundary_names,
        region_maxh: metadata.region_maxh,
        chordal_tolerance_m: metadata.chordal_tolerance_m,
        source: metadata.source,
    };
    validate_plc(&plc)?;
    Ok(plc)
}

fn start_plc_entry(archive: &mut PlcArchiveWriter, name: &str) -> Result<()> {
    let options = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Stored)
        .last_modified_time(zip::DateTime::default());
    archive
        .start_file(name, options)
        .map_err(|err| FemError::Io(format!("write PLC NPZ entry {name}: {err}")))
}

fn read_plc_entry(archive: &mut PlcArchiveReader, name: &str) -> Result<Vec<u8>> {
    let mut entry = archive.by_name(name).map_err(|err| match err {
        ZipError::FileNotFound => FemError::Invalid(format!("missing PLC NPZ entry {name}")),
        _ => FemError::Io(format!("open PLC NPZ entry {name}: {err}")),
    })?;
    let mut bytes = Vec::new();
    entry
        .read_to_end(&mut bytes)
        .map_err(|err| FemError::Io(format!("read PLC NPZ entry {name}: {err}")))?;
    Ok(bytes)
}

fn read_plc_array<T>(
    archive: &mut PlcArchiveReader,
    name: &str,
    decode: impl FnOnce(&[u8]) -> Result<(Vec<usize>, Vec<T>)>,
) -> Result<(Vec<usize>, Vec<T>)> {
    decode(&read_plc_entry(archive, name)?).map_err(|err| match err {
        FemError::Invalid(message) => FemError::Invalid(format!("PLC NPZ entry {name}: {message}")),
        err => err,
    })
}

fn read_plc_triplets<T: Copy>(
    archive: &mut PlcArchiveReader,
    name: &str,
    decode: impl FnOnce(&[u8]) -> Result<(Vec<usize>, Vec<T>)>,
) -> Result<Vec<[T; 3]>> {
    let (shape, data) = read_plc_array(archive, name, decode)?;
    if !matches!(shape.as_slice(), [_, 3]) {
        return Err(FemError::Invalid(format!(
            "PLC NPZ {name} requires shape (n, 3), got {shape:?}"
        )));
    }
    let (rows, _) = data.as_chunks::<3>();
    Ok(rows.to_vec())
}

fn read_plc_ids(archive: &mut PlcArchiveReader, name: &str, count: usize) -> Result<Vec<u32>> {
    let (shape, ids) = read_plc_array(archive, name, npy::read_u32)?;
    if shape != [count] {
        return Err(FemError::Invalid(format!(
            "PLC NPZ {name} requires shape ({count},), got {shape:?}"
        )));
    }
    Ok(ids)
}
