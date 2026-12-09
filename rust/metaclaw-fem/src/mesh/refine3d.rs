//! Deterministic Delaunay refinement and admission for labelled PLCs.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use super::cdt2d::{Cdt2dOptions, Pslg, triangulate};
use super::delaunay3d::delaunay3d;
use super::optimize::{improve_with_limits, key, min_angle};
use super::plc::Plc;
use super::predicates::{orient2d, orient3d, orient3d_sign};
use super::quality::radius_edge_ratio;
use super::recover::{Refinement, classify_refined};
use super::topology::build_topology;
use super::{TET_EDGES, TET_FACES, TRI_EDGES, TetMesh};
use crate::{FemError, NONE, Point2, Point3, Result, par};

type Edge = [u32; 2];
type Face = [u32; 3];
type Cell = [u32; 4];

const RADIUS_LIMIT: f64 = 2.0;
const ANGLE_FLOOR: f64 = 5.0;
const SIZE_TOLERANCE: f64 = 1.05;
const CHUNK: usize = 256;

/// Local upper bounds for edge length, measured in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct SizeField {
    /// Upper bound in the absence of a finer source.
    pub global_maxh: f64,
    /// Optional upper bounds indexed by region ID.
    pub region_maxh: Vec<Option<f64>>,
    /// Position, size and radius of influence of each local source.
    pub points: Vec<(Point3, f64, f64)>,
    /// Nonnegative rate of size increase away from a source, at most one.
    pub grading: f64,
}

impl SizeField {
    /// Smallest active size bound at a point in the named region.
    pub fn h_at(&self, p: Point3, region: u32) -> f64 {
        let h = self.global_maxh.min(
            self.region_maxh
                .get(region as usize)
                .copied()
                .flatten()
                .unwrap_or(f64::INFINITY),
        );
        self.points.iter().fold(h, |bound, &(center, h0, radius)| {
            let d = norm(sub(p, center));
            if d <= radius {
                bound.min(h0 + self.grading * d)
            } else {
                bound
            }
        })
    }

    fn validate(&self, regions: usize) -> Result<()> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(self.global_maxh)
            || !(0.0..=1.0).contains(&self.grading)
            || self.region_maxh.len() > regions
            || self.region_maxh.iter().flatten().any(|&h| !positive(h))
            || self.points.iter().any(|&(p, h, r)| {
                p.iter().any(|x| !x.is_finite()) || !positive(h) || !r.is_finite() || r < 0.0
            })
        {
            return Err(FemError::Invalid("invalid local mesh size field".into()));
        }
        Ok(())
    }
}

/// Quality targets, point limit and worker count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefineOptions {
    /// Upper radius-to-shortest-edge bound for unprotected cells.
    pub radius_edge: f64,
    /// Optimization target for minimum dihedral angle, in degrees.
    pub min_dihedral_deg: f64,
    /// Refusal angle in degrees. M5 requires at least five degrees everywhere.
    pub refuse_below_deg: f64,
    /// Maximum total number of points during recovery and refinement.
    pub max_points: usize,
    /// Worker count for fixed-chunk evaluation.
    pub threads: usize,
}

impl Default for RefineOptions {
    fn default() -> Self {
        Self {
            radius_edge: RADIUS_LIMIT,
            min_dihedral_deg: 10.0,
            refuse_below_deg: ANGLE_FLOOR,
            max_points: 1_000_000,
            threads: 1,
        }
    }
}

/// Counts, quality extrema and phase timings for a mesh that passed admission.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshReport {
    /// Number of tetrahedra.
    pub tets: usize,
    /// Number of retained points.
    pub points: usize,
    /// Number of retained points added by recovery or refinement.
    pub steiner: usize,
    /// Smallest interior dihedral angle in degrees.
    pub min_dihedral_deg: f64,
    /// Fraction of tetrahedra whose minimum dihedral is below ten degrees.
    pub fraction_below_10_deg: f64,
    /// Largest radius-edge ratio outside the acute input features.
    pub max_radius_edge_unprotected: f64,
    /// Largest ratio of longest edge to the size at the cell centroid.
    pub max_edge_over_h: f64,
    /// Elapsed wall time in seconds for each stage.
    pub seconds_by_stage: Vec<(String, f64)>,
}

pub(super) fn sub(a: Point3, b: Point3) -> Point3 {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot([a, b, c]: Point3, [d, e, f]: Point3) -> f64 {
    (a * d + b * e) + c * f
}

fn cross([a, b, c]: Point3, [d, e, f]: Point3) -> Point3 {
    [b * f - c * e, c * d - a * f, a * e - b * d]
}

pub(super) fn norm([a, b, c]: Point3) -> f64 {
    a.hypot(b).hypot(c)
}

fn center<const N: usize>(p: [Point3; N]) -> Point3 {
    std::array::from_fn(|i| {
        let a = p[0][i];
        a + p.iter().skip(1).map(|q| (q[i] - a) / N as f64).sum::<f64>()
    })
}

fn edge_lengths(p: [Point3; 4]) -> [f64; 6] {
    TET_EDGES.map(|[a, b]| norm(sub(p[a], p[b])))
}

fn diameter(p: [Point3; 4]) -> f64 {
    edge_lengths(p).into_iter().fold(0.0, f64::max)
}

fn finite_point(p: Point3) -> Option<Point3> {
    p.iter().all(|x| x.is_finite()).then_some(p)
}

fn offsets<const N: usize>(p: [Point3; N]) -> ([Point3; N], f64) {
    let d = p.map(|q| sub(q, p[0]));
    let scale = d.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
    (d.map(|v| v.map(|x| x / scale)), scale)
}

fn circumcenter(p: [Point3; 4]) -> Option<Point3> {
    let ([_, u, v, w], scale) = offsets(p);
    let [vw, wu, uv] = [cross(v, w), cross(w, u), cross(u, v)];
    let [s, t, r] = [dot(u, u), dot(v, v), dot(w, w)];
    let det = 2.0 * dot(u, vw);
    finite_point(std::array::from_fn(|i| {
        p[0][i] + scale * ((s * vw[i] + t * wu[i] + r * uv[i]) / det)
    }))
}

fn equator(p: [Point3; 3]) -> Option<(Point3, f64)> {
    let ([_, u, v], scale) = offsets(p);
    let n = cross(u, v);
    let [s, t] = [dot(u, u), dot(v, v)];
    let [vn, nu] = [cross(v, n), cross(n, u)];
    let det = 2.0 * dot(n, n);
    let q = finite_point(std::array::from_fn(|i| {
        p[0][i] + scale * ((s * vn[i] + t * nu[i]) / det)
    }))?;
    let r = p.into_iter().map(|p| norm(sub(p, q))).fold(0.0, f64::max);
    (r.is_finite() && r > 0.0).then_some((q, r))
}

fn midpoint(a: Point3, b: Point3) -> Point3 {
    std::array::from_fn(|i| a[i].midpoint(b[i]))
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Constraint {
    Segment(Edge),
    Facet(Face),
}

impl Constraint {
    fn vertices(&self) -> &[u32] {
        match self {
            Self::Segment(e) => e,
            Self::Facet(f) => f,
        }
    }
}

#[derive(Clone, Copy)]
struct Sphere {
    constraint: Constraint,
    center: Point3,
    radius: f64,
}

struct Branch {
    bounds: [Point3; 2],
    left: usize,
    right: usize,
    leaf: std::ops::Range<usize>,
}

struct Features {
    spheres: Vec<Sphere>,
    nodes: Vec<Branch>,
}

impl Features {
    fn new(r: &Refinement) -> Result<Self> {
        let surface_edges: BTreeSet<_> = r
            .faces
            .keys()
            .flat_map(|&[a, b, c]| [[a, b], [a, c], [b, c]])
            .collect();
        let mut spheres: Vec<_> = r
            .segments
            .intersection(&surface_edges)
            .map(|&edge| {
                let [a, b] = edge.map(|id| r.points()[id as usize]);
                Sphere {
                    constraint: Constraint::Segment(edge),
                    center: midpoint(a, b),
                    radius: 0.5 * norm(sub(a, b)),
                }
            })
            .collect();
        for &face in r.faces.keys() {
            let (center, radius) =
                equator(face.map(|id| r.points()[id as usize])).ok_or_else(|| {
                    FemError::Geometry(format!("undefined equatorial sphere for face {face:?}"))
                })?;
            spheres.push(Sphere {
                constraint: Constraint::Facet(face),
                center,
                radius,
            });
        }
        let mut tree = Self {
            spheres,
            nodes: Vec::new(),
        };
        if !tree.spheres.is_empty() {
            tree.branch(0, tree.spheres.len());
        }
        Ok(tree)
    }

    fn branch(&mut self, lo: usize, hi: usize) -> usize {
        let sites = &mut self.spheres[lo..hi];
        let bounds = [
            std::array::from_fn(|i| {
                sites
                    .iter()
                    .map(|s| s.center[i] - s.radius)
                    .fold(f64::INFINITY, f64::min)
            }),
            std::array::from_fn(|i| {
                sites
                    .iter()
                    .map(|s| s.center[i] + s.radius)
                    .fold(f64::NEG_INFINITY, f64::max)
            }),
        ];
        let slot = self.nodes.len();
        self.nodes.push(Branch {
            bounds,
            left: 0,
            right: 0,
            leaf: lo..hi,
        });
        if hi - lo > 12 {
            let span = sub(bounds[1], bounds[0]);
            let axis = (0..3)
                .max_by(|&a, &b| span[a].total_cmp(&span[b]))
                .unwrap_or(0);
            let mid = (hi - lo) / 2;
            sites.select_nth_unstable_by(mid, |a, b| {
                a.center[axis]
                    .total_cmp(&b.center[axis])
                    .then_with(|| a.constraint.cmp(&b.constraint))
            });
            let left = self.branch(lo, lo + mid);
            let right = self.branch(lo + mid, hi);
            self.nodes[slot] = Branch {
                bounds,
                left,
                right,
                leaf: 0..0,
            };
        }
        slot
    }

    fn hits(&self, p: Point3, mut visit: impl FnMut(Sphere)) {
        if self.nodes.is_empty() {
            return;
        }
        self.query(0, p, &mut visit);
    }

    fn query(&self, slot: usize, p: Point3, visit: &mut impl FnMut(Sphere)) {
        let node = &self.nodes[slot];
        if (0..3).any(|i| p[i] < node.bounds[0][i] || p[i] > node.bounds[1][i]) {
            return;
        }
        if node.leaf.is_empty() {
            self.query(node.left, p, visit);
            self.query(node.right, p, visit);
        } else {
            for &sphere in &self.spheres[node.leaf.clone()] {
                if norm(sub(p, sphere.center)) < (1.0 - 2e-13) * sphere.radius {
                    visit(sphere);
                }
            }
        }
    }
}

fn protected_corner(r: &Refinement, p: Point3, constraint: Constraint) -> bool {
    constraint.vertices().iter().any(|&v| {
        r.balls
            .get(&v)
            .is_some_and(|&radius| norm(sub(p, r.points()[v as usize])) <= radius * (1.0 + 2e-13))
    })
}

fn encroachments(
    r: &Refinement,
    features: &Features,
    threads: usize,
) -> Result<BTreeSet<Constraint>> {
    let batches = par::with_threads(threads, || {
        par::map_chunks(r.points().len(), CHUNK, |range| {
            let mut found = BTreeSet::new();
            for i in range {
                let p = r.points()[i];
                features.hits(p, |s| {
                    if !s.constraint.vertices().contains(&(i as u32))
                        && !protected_corner(r, p, s.constraint)
                    {
                        if let Constraint::Facet(f) = s.constraint {
                            let [a, b, c] = f.map(|v| r.points()[v as usize]);
                            if orient3d_sign(a, b, c, p) == 0 {
                                return;
                            }
                        }
                        found.insert(s.constraint);
                    }
                });
            }
            found
        })
    })?;
    Ok(batches.into_iter().flatten().collect())
}

fn split(r: &mut Refinement, constraint: Constraint) -> Result<bool> {
    match constraint {
        Constraint::Segment(edge) => {
            if let Some(site) = r.edge_site(edge) {
                r.split(site, Some(edge))?;
                return Ok(true);
            }
        }
        Constraint::Facet(face) => {
            if !r.faces.contains_key(&face) {
                return Ok(false);
            }
            let p = face.map(|v| r.points()[v as usize]);
            let mut edges =
                TRI_EDGES.map(|e| (norm(sub(p[e[0]], p[e[1]])), key(e.map(|i| face[i]))));
            edges.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            // Bisection of a subfacet's longest edge is itself a facet
            // split. It preserves shape under repeated planar refinement.
            for (_, e) in edges {
                if let Some(site) = r.edge_site(e) {
                    match r.split(site, Some(e)) {
                        Ok(()) => return Ok(true),
                        Err(FemError::Geometry(_)) => {}
                        Err(error) => return Err(error),
                    }
                }
            }
            let preferred = equator(p).map_or_else(|| center(p), |(p, _)| p);
            if let Some(site) = r.face_site(face, preferred) {
                r.split(site, None)?;
                return Ok(true);
            }
        }
    }
    Ok(false)
}
#[derive(Clone, Copy)]
struct BadCell {
    slot: usize,
    vertices: Cell,
    region: u32,
    priority: f64,
    proposals: [Option<Proposal>; 4],
}

fn bad_cells(
    r: &Refinement,
    size: &SizeField,
    limit: f64,
    threads: usize,
    features: &Features,
    blocked: &BTreeSet<Constraint>,
) -> Result<Vec<BadCell>> {
    let items: Vec<_> = r.cells().collect();
    let batches = par::with_threads(threads, || {
        par::map_chunks(items.len(), CHUNK, |range| {
            range
                .filter_map(|i| {
                    let (slot, vertices, region) = items[i];
                    let p = vertices.map(|v| r.points()[v as usize]);
                    let h = size.h_at(center(p), region);
                    let size_ratio = diameter(p) / h;
                    let radius_edge = if vertices.iter().any(|v| r.balls.contains_key(v)) {
                        0.0
                    } else {
                        ratio(p)
                    };
                    let priority = -size_ratio.max(radius_edge / limit);
                    (size_ratio > 1.0 + 2e-13 || radius_edge > limit).then(|| BadCell {
                        slot,
                        vertices,
                        region,
                        priority,
                        proposals: proposals(
                            r,
                            features,
                            blocked,
                            vertices,
                            p,
                            size_ratio > 1.0 + 2e-13,
                        ),
                    })
                })
                .collect::<Vec<_>>()
        })
    })?;
    let mut bad: Vec<_> = batches.into_iter().flatten().collect();
    // Ascending priority puts the severest violation first. All four
    // sorted vertex IDs break ties between cells with a shared face.
    bad.sort_unstable_by(|a, b| {
        a.priority
            .total_cmp(&b.priority)
            .then_with(|| key(a.vertices).cmp(&key(b.vertices)))
    });
    Ok(bad)
}

fn ratio(p: [Point3; 4]) -> f64 {
    let x = radius_edge_ratio(p);
    if x.is_finite() { x } else { f64::INFINITY }
}

fn check_budget(r: &Refinement, limit: usize) -> Result<()> {
    if r.points().len() >= limit {
        return Err(FemError::Refused(format!(
            "refinement reached the {limit}-point limit"
        )));
    }
    Ok(())
}

fn encroached(
    r: &Refinement,
    features: &Features,
    blocked: &BTreeSet<Constraint>,
    p: Point3,
) -> Option<Constraint> {
    let mut hit: Option<Sphere> = None;
    features.hits(p, |s| {
        if blocked.contains(&s.constraint) || protected_corner(r, p, s.constraint) {
            return;
        }
        if hit.is_none_or(|h| {
            let priority = |c| matches!(c, Constraint::Facet(_));
            priority(s.constraint)
                .cmp(&priority(h.constraint))
                .then_with(|| {
                    (norm(sub(p, s.center)) / s.radius)
                        .total_cmp(&(norm(sub(p, h.center)) / h.radius))
                })
                .then_with(|| s.constraint.cmp(&h.constraint))
                .is_lt()
        }) {
            hit = Some(s);
        }
    });
    hit.map(|s| s.constraint)
}

#[derive(Clone, Copy)]
struct Proposal {
    point: Point3,
    encroaches: Option<Constraint>,
}

fn proposals(
    r: &Refinement,
    features: &Features,
    blocked: &BTreeSet<Constraint>,
    vertices: Cell,
    p: [Point3; 4],
    oversize: bool,
) -> [Option<Proposal>; 4] {
    let lengths = edge_lengths(p);
    let i = (0..6)
        .max_by(|&a, &b| lengths[a].total_cmp(&lengths[b]))
        .unwrap_or(0);
    let [i, j] = TET_EDGES[i];
    let middle = midpoint(p[i], p[j]);
    let centroid = center(p);
    let off_center = std::array::from_fn(|i| middle[i] + (centroid[i] - middle[i]) * 0.25);
    let cc = circumcenter(p)
        .filter(|&point| norm(sub(point, centroid)) <= lengths.into_iter().fold(0.0, f64::max));
    let ordered = if oversize {
        [Some(middle), cc, Some(off_center), Some(centroid)]
    } else {
        [cc, None, None, None]
    };
    ordered.map(|candidate| {
        let point = finite_point(candidate?)?;
        if vertices.iter().any(|v| {
            r.balls
                .get(v)
                .is_some_and(|&rad| norm(sub(point, r.points()[*v as usize])) < rad)
        }) {
            return None;
        }
        // A constrained cavity can be non-Delaunay. Exclude proposed points
        // indistinguishably close to vertices of the generating cell.
        let separation = lengths.into_iter().fold(f64::INFINITY, f64::min) * 1e-6;
        if p.iter().any(|&x| norm(sub(x, point)) <= separation) {
            return None;
        }
        Some(Proposal {
            point,
            encroaches: encroached(r, features, blocked, point),
        })
    })
}

fn insert_bad_cell(
    r: &mut Refinement,
    cell: BadCell,
    max_points: usize,
    features: &Features,
    blocked: &BTreeSet<Constraint>,
) -> Result<bool> {
    for proposal in cell.proposals.into_iter().flatten() {
        if encroached(r, features, blocked, proposal.point).is_some() {
            continue;
        }
        if let Some(seed) = r.locate(proposal.point, cell.region)? {
            check_budget(r, max_points)?;
            match r.insert(proposal.point, seed) {
                Ok(()) => return Ok(true),
                Err(FemError::Geometry(_)) => continue,
                Err(e) => return Err(e),
            }
        }
    }
    Ok(false)
}
fn refine(r: &mut Refinement, size: &SizeField, limit: f64, opts: &RefineOptions) -> Result<()> {
    let mut blocked = BTreeSet::new();
    loop {
        let features = Features::new(r)?;
        let found = encroachments(r, &features, opts.threads)?;
        let mut did_split = false;
        let mut split_segment = false;
        for c in found {
            if blocked.contains(&c) {
                continue;
            }
            match c {
                Constraint::Segment(e) if !r.segments.contains(&e) => continue,
                Constraint::Facet(f) if !r.faces.contains_key(&f) => continue,
                Constraint::Facet(_) if split_segment => break,
                _ => {}
            }
            check_budget(r, opts.max_points)?;
            if split(r, c)? {
                did_split = true;
                split_segment |= matches!(c, Constraint::Segment(_));
            } else {
                blocked.insert(c);
            }
        }
        let features = if did_split {
            Features::new(r)?
        } else {
            features
        };
        let bad = bad_cells(r, size, limit, opts.threads, &features, &blocked)?;
        let mut scheduled = BTreeSet::new();
        let mut requests = Vec::new();
        for cell in &bad {
            if let Some(proposal) = cell.proposals.iter().flatten().next()
                && let Some(c) = proposal.encroaches
                && scheduled.insert(c)
            {
                requests.push((c, *cell));
            }
        }
        // Segment requests precede facet requests. Within each group the
        // order is the candidate order from the fixed-chunk evaluation.
        requests.sort_by_key(|(c, _)| matches!(c, Constraint::Facet(_)));
        let mut split_segment = false;
        for (c, cell) in requests {
            if split_segment && matches!(c, Constraint::Facet(_)) {
                break;
            }
            if !r.is_live(cell.slot, cell.vertices) {
                continue;
            }
            check_budget(r, opts.max_points)?;
            if split(r, c)? {
                did_split = true;
                split_segment |= matches!(c, Constraint::Segment(_));
            } else {
                blocked.insert(c);
            }
        }
        let features = if did_split {
            Features::new(r)?
        } else {
            features
        };
        let mut changed = did_split;
        for cell in bad.iter().copied() {
            if r.is_live(cell.slot, cell.vertices) {
                changed |= insert_bad_cell(r, cell, opts.max_points, &features, &blocked)?;
            }
        }
        if !changed {
            return Ok(());
        }
    }
}

fn project(p: Point3, axis: usize) -> [f64; 2] {
    [p[(axis + 1) % 3], p[(axis + 2) % 3]]
}

fn area([a, b, c]: [[f64; 2]; 3]) -> f64 {
    orient2d(a, b, c).abs()
}

fn contains([a, b, c]: [[f64; 2]; 3], p: [f64; 2], strict: bool) -> bool {
    let signs = [orient2d(a, b, p), orient2d(b, c, p), orient2d(c, a, p)];
    (!strict || !signs.contains(&0.0))
        && (signs.iter().all(|&v| v >= 0.0) || signs.iter().all(|&v| v <= 0.0))
}

fn add_compensated((sum, correction): &mut (f64, f64), part: f64) {
    let part = part - *correction;
    let next = *sum + part;
    *correction = (next - *sum) - part;
    *sum = next;
}

struct InputPolygon {
    label: u32,
    bounds: Bounds,
    plane: [Point3; 3],
    axis: usize,
    triangles: Vec<[[f64; 2]; 3]>,
    segments: Vec<[[f64; 2]; 2]>,
    area: f64,
}

impl InputPolygon {
    fn covers(&self, tri: [Point3; 3]) -> bool {
        if tri
            .iter()
            .any(|q| (0..3).any(|i| q[i] < self.bounds[0][i] || q[i] > self.bounds[1][i]))
        {
            return false;
        }
        let [a, b, c] = self.plane;
        if tri.iter().any(|&p| orient3d_sign(a, b, c, p) != 0) {
            return false;
        }
        let tri = tri.map(|p| project(p, self.axis));
        if !tri
            .iter()
            .all(|&p| self.triangles.iter().any(|&t| contains(t, p, false)))
        {
            return false;
        }
        // The polygon can be concave. Exclude triangles crossing its
        // perimeter or containing one of its perimeter vertices.
        let opposite = |a, b| (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0);
        for &[a, b] in &self.segments {
            if contains(tri, a, true) || contains(tri, b, true) {
                return false;
            }
            for [u, v] in TRI_EDGES {
                let [u, v] = [tri[u], tri[v]];
                if opposite(orient2d(a, b, u), orient2d(a, b, v))
                    && opposite(orient2d(u, v, a), orient2d(u, v, b))
                {
                    return false;
                }
            }
        }
        true
    }
}

fn input_polygons(plc: &Plc) -> Vec<(u32, InputPolygon)> {
    let mut groups = BTreeMap::<u32, Vec<usize>>::new();
    for (i, &id) in plc.facet_polygon.iter().enumerate() {
        groups.entry(id).or_default().push(i);
    }
    groups
        .into_iter()
        .map(|(id, ids)| {
            let plane = plc.facet_tris[ids[0]].map(|v| plc.points[v as usize]);
            let axis = (0..3)
                .max_by(|&a, &b| {
                    area(plane.map(|p| project(p, a)))
                        .total_cmp(&area(plane.map(|p| project(p, b))))
                })
                .unwrap_or(0);
            let label = plc.facet_label[ids[0]];
            let mut bounds = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
            for &index in &ids {
                for coord in plc.facet_tris[index].map(|v| plc.points[v as usize]) {
                    for i in 0..3 {
                        bounds[0][i] = bounds[0][i].min(coord[i]);
                        bounds[1][i] = bounds[1][i].max(coord[i]);
                    }
                }
            }
            let mut perimeter = BTreeSet::new();
            let mut sum = (0.0, 0.0);
            let triangles = ids
                .into_iter()
                .map(|i| {
                    let tri = plc.facet_tris[i];
                    for e in TRI_EDGES {
                        let e = key(e.map(|i| tri[i]));
                        if !perimeter.insert(e) {
                            perimeter.remove(&e);
                        }
                    }
                    let projected = tri.map(|v| project(plc.points[v as usize], axis));
                    add_compensated(&mut sum, area(projected));
                    projected
                })
                .collect();
            let segments = perimeter
                .into_iter()
                .map(|edge| edge.map(|v| project(plc.points[v as usize], axis)))
                .collect();
            (
                id,
                InputPolygon {
                    label,
                    bounds,
                    plane,
                    axis,
                    triangles,
                    segments,
                    area: sum.0,
                },
            )
        })
        .collect()
}

fn check_facets(polygons: &[(u32, InputPolygon)], mesh: &TetMesh) -> Result<()> {
    let mut observed = vec![(0.0, 0.0); polygons.len()];
    for (&f, &label) in mesh.boundary_tris.iter().zip(&mesh.boundary_label) {
        let tri = f.map(|v| mesh.points[v as usize]);
        let (i, (_, polygon)) = polygons
            .iter()
            .enumerate()
            .find(|(_, (_, polygon))| polygon.label == label && polygon.covers(tri))
            .ok_or_else(|| {
                FemError::Geometry(format!("output face {f:?} leaves its PLC polygon or label"))
            })?;
        add_compensated(
            &mut observed[i],
            area(tri.map(|p| project(p, polygon.axis))),
        );
    }
    for ((id, polygon), (sum, _)) in polygons.iter().zip(observed) {
        if !sum.is_finite() || (sum - polygon.area).abs() > 1e-12 * polygon.area {
            return Err(FemError::Geometry(format!(
                "output does not cover PLC facet polygon {id}"
            )));
        }
    }
    Ok(())
}
type Bounds = [Point3; 2];

fn axis_knots(plc: &Plc) -> [Vec<f64>; 3] {
    std::array::from_fn(|axis| {
        let mut coordinates: Vec<_> = plc.points.iter().map(|p| p[axis]).collect();
        coordinates.sort_unstable_by(f64::total_cmp);
        coordinates.dedup();
        coordinates
    })
}

// Orthogonal PLCs admit a Cartesian Delaunay point set. Every empty sphere
// selects at most two consecutive coordinates per axis, so all tetrahedra
// stay inside their lattice boxes and cannot straddle a material plane.
fn orthogonal_seeds(
    plc: &Plc,
    polygons: &[(u32, InputPolygon)],
    state: &Refinement,
    size: &SizeField,
    opts: &RefineOptions,
    limit: f64,
) -> Result<Option<TetMesh>> {
    if !polygons.iter().all(|(_, p)| {
        p.plane.iter().all(|q| q[p.axis] == p.plane[0][p.axis])
            && p.segments.iter().all(|[a, b]| a[0] == b[0] || a[1] == b[1])
    }) {
        return Ok(None);
    }
    let mut domains: Vec<Bounds> =
        vec![[[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]]; plc.region_names.len()];
    for (_, tet, region) in state.cells() {
        let [lo, hi] = &mut domains[region as usize];
        for v in tet {
            let p = state.points()[v as usize];
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
    }
    let knots = axis_knots(plc);
    if knots.iter().any(|v| v.len() < 2) {
        return Ok(None);
    }
    let steps: [Vec<f64>; 3] = std::array::from_fn(|axis| {
        knots[axis]
            .windows(2)
            .map(|ends| {
                let [lo, hi] = [ends[0], ends[1]];
                let mut h = size.global_maxh;
                for (r, bounds) in domains.iter().enumerate() {
                    if bounds[0][axis] < hi
                        && bounds[1][axis] > lo
                        && let Some(hr) = size.region_maxh.get(r).copied().flatten()
                    {
                        h = h.min(hr);
                    }
                }
                for &(p, h0, radius) in &size.points {
                    let x = p[axis];
                    let d = (lo - x).max(x - hi).max(0.0);
                    if d <= radius {
                        h = h.min(h0 + size.grading * d);
                    }
                }
                ((hi - lo).min(h / 3.0_f64.sqrt())).max(0.0)
            })
            .collect()
    });
    let pitch = steps
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !pitch.is_finite() || pitch <= 0.0 {
        return Ok(None);
    }
    // Keep the rectangular cell aspect ratios bounded across region changes.
    let mut counts = [Vec::new(), Vec::new(), Vec::new()];
    let mut dimensions = [1_usize; 3];
    for axis in 0..3 {
        for (ends, &step) in knots[axis].windows(2).zip(&steps[axis]) {
            let n = ((ends[1] - ends[0]) / step.min(1.30 * pitch)).ceil() as usize;
            dimensions[axis] = match dimensions[axis].checked_add(n) {
                Some(points) if points <= opts.max_points => points,
                _ => return Ok(None),
            };
            counts[axis].push(n);
        }
    }
    let Some(count) = dimensions.into_iter().try_fold(1_usize, usize::checked_mul) else {
        return Ok(None);
    };
    if count > opts.max_points {
        return Ok(None);
    }
    let grid: [Vec<f64>; 3] = std::array::from_fn(|axis| {
        let mut lines = Vec::with_capacity(dimensions[axis]);
        for (ends, &n) in knots[axis].windows(2).zip(&counts[axis]) {
            let [a, b] = [ends[0], ends[1]];
            lines.push(a);
            for i in 1..n {
                lines.push((b - a).mul_add(i as f64 / n as f64, a));
            }
        }
        lines.extend(knots[axis].last().copied());
        lines
    });
    let mut shortest = f64::INFINITY;
    let longest = grid.each_ref().map(|lines| {
        let mut max = 0.0_f64;
        for pair in lines.windows(2) {
            let step = pair[1] - pair[0];
            shortest = shortest.min(step);
            max = max.max(step);
        }
        max
    });
    if shortest <= 0.0 || norm(longest) > 2.0 * shortest * limit {
        return Ok(None);
    }
    let mut points = Vec::new();
    points
        .try_reserve_exact(count)
        .map_err(|_| FemError::Refused("orthogonal site allocation failed".into()))?;
    for &z in &grid[2] {
        for &y in &grid[1] {
            points.extend(grid[0].iter().map(|&x| [x, y, z]));
        }
    }
    classify_cloud(plc, polygons, &points, opts.threads).map(Some)
}

fn classify_cloud(
    plc: &Plc,
    polygons: &[(u32, InputPolygon)],
    points: &[Point3],
    threads: usize,
) -> Result<TetMesh> {
    let mesh = delaunay3d(points)?;
    let mut faces = BTreeMap::new();
    for (slot, &tet) in mesh.tets.iter().enumerate() {
        for (local, f) in TET_FACES.into_iter().enumerate() {
            let next = mesh.neighbors[slot][local];
            if next != NONE && (next as usize) < slot {
                continue;
            }
            let f = key(f.map(|i| tet[i]));
            let q = f.map(|v| points[v as usize]);
            if let Some((_, poly)) = polygons.iter().find(|(_, p)| p.covers(q)) {
                faces.insert(f, poly.label);
            }
        }
    }
    classify_refined(plc, mesh, &faces, threads)
}

fn xy(p: Point3) -> Point2 {
    [p[0], p[1]]
}

fn column_graph(plc: &Plc) -> Option<Pslg> {
    let mut points = Vec::new();
    let mut ids = BTreeMap::new();
    let depths = axis_knots(plc);
    if depths[2].len() < 2 {
        return None;
    }
    let mut input_ids = Vec::new();
    for &p in &plc.points {
        let bits = point_identity(p);
        let id = *ids.entry([bits[0], bits[1]]).or_insert_with(|| {
            let id = points.len() as u32;
            points.push(xy(p));
            id
        });
        input_ids.push(id);
    }
    let mut vertical = BTreeMap::<u32, BTreeSet<u32>>::new();
    for (&face, &polygon) in plc.facet_tris.iter().zip(&plc.facet_polygon) {
        let [a, b, c] = face.map(|v| plc.points[v as usize]);
        if a[2] == b[2] && b[2] == c[2] {
            continue;
        }
        if orient2d(xy(a), xy(b), xy(c)) != 0.0 {
            return None;
        }
        vertical
            .entry(polygon)
            .or_default()
            .extend(face.map(|v| input_ids[v as usize]));
    }
    let mut segments = BTreeSet::new();
    for projected in vertical.into_values() {
        let mut projected: Vec<_> = projected.into_iter().collect();
        projected.sort_unstable_by(|&a, &b| {
            let [a, b] = [a, b].map(|v| points[v as usize]);
            a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1]))
        });
        segments.extend(projected.windows(2).map(|p| key([p[0], p[1]])));
    }
    if segments.is_empty() {
        return None;
    }
    Some(Pslg {
        points,
        segment_label: vec![0; segments.len()],
        label_names: vec!["column perimeter".into()],
        segments: segments.into_iter().collect(),
        region_names: vec!["column footprint".into()],
        ..Pslg::default()
    })
}

// The product of a planar Delaunay site set and an increasing z sequence
// chooses two adjacent z levels per empty sphere. Use that geometry to seed
// vertical walls and horizontal caps without rounded splits of wall diagonals.
fn column_seeds(
    plc: &Plc,
    polygons: &[(u32, InputPolygon)],
    size: &SizeField,
    opts: &RefineOptions,
    limit: f64,
) -> Result<Option<TetMesh>> {
    let Some(graph) = column_graph(plc) else {
        return Ok(None);
    };
    let levels = &axis_knots(plc)[2];
    let h = size
        .region_maxh
        .iter()
        .flatten()
        .copied()
        .chain(size.points.iter().map(|p| p.1))
        .fold(size.global_maxh, f64::min);
    let max_radius_edge = limit * 0.98;
    if max_radius_edge <= 0.5 {
        return Ok(None);
    }
    for horizontal in [0.8, 0.67, 0.55, 0.44].map(|f| h * f) {
        let top = Cdt2dOptions {
            max_segment_length: Some(horizontal),
            max_area: Some(0.19 * horizontal * horizontal),
            min_angle_deg: 23.0,
            max_steiner: opts.max_points / levels.len(),
            ..Cdt2dOptions::default()
        };
        let Ok(base) = triangulate(&graph, &top) else {
            continue;
        };
        let mut lower = 0.0_f64;
        let mut upper = h;
        for &tri in &base.tris {
            let q = tri.map(|v| {
                let [x, y] = base.points[v as usize];
                [x, y, 0.0]
            });
            let Some((_, r)) = equator(q) else {
                return Ok(None);
            };
            let edge = TRI_EDGES.map(|[a, b]| norm(sub(q[a], q[b])));
            let longest = edge.into_iter().fold(0.0, f64::max);
            let shortest = edge.into_iter().fold(f64::INFINITY, f64::min);
            lower = lower.max(r / (max_radius_edge.powi(2) - 0.25).sqrt());
            upper = upper.min(
                2.0 * ((max_radius_edge * shortest).powi(2) - r * r)
                    .max(0.0)
                    .sqrt(),
            );
            upper = upper.min((h * h - longest * longest).max(0.0).sqrt());
        }
        if !(upper.is_finite() && upper >= lower && lower > 0.0) {
            continue;
        }
        let counts: Vec<_> = levels
            .windows(2)
            .map(|z| ((z[1] - z[0]) / upper).ceil() as usize)
            .collect();
        let Some(planes) = counts.iter().copied().try_fold(1_usize, usize::checked_add) else {
            continue;
        };
        let Some(count) = planes.checked_mul(base.points.len()) else {
            continue;
        };
        if count > opts.max_points
            || levels
                .windows(2)
                .zip(&counts)
                .any(|(z, &n)| (z[1] - z[0]) / (n as f64) < lower)
        {
            continue;
        }
        let mut points = Vec::new();
        points
            .try_reserve_exact(count)
            .map_err(|_| FemError::Refused("column site allocation failed".into()))?;
        for (z, &n) in levels.windows(2).zip(&counts) {
            for i in 0..n {
                let depth = (z[1] - z[0]).mul_add(i as f64 / n as f64, z[0]);
                points.extend(base.points.iter().map(|&[x, y]| [x, y, depth]));
            }
        }
        if let Some(&depth) = levels.last() {
            points.extend(base.points.iter().map(|&[x, y]| [x, y, depth]));
        }
        match classify_cloud(plc, polygons, &points, opts.threads) {
            Ok(mesh) if check_facets(polygons, &mesh).is_ok() => return Ok(Some(mesh)),
            Ok(_) | Err(FemError::Geometry(_)) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}
fn region_volumes(
    points: &[Point3],
    cells: impl IntoIterator<Item = (Cell, u32)>,
    regions: usize,
) -> Vec<f64> {
    let mut sums = vec![(0.0, 0.0); regions];
    for (tet, region) in cells {
        let [a, b, c, d] = tet.map(|v| points[v as usize]);
        add_compensated(&mut sums[region as usize], orient3d(a, b, c, d) / 6.0);
    }
    sums.into_iter().map(|(volume, _)| volume).collect()
}

fn point_identity(p: Point3) -> [u64; 3] {
    p.map(|x| if x == 0.0 { 0 } else { x.to_bits() })
}
fn measure(
    mesh: &TetMesh,
    protected: &BTreeSet<u32>,
    size: &SizeField,
    threads: usize,
    steiner: usize,
    seconds_by_stage: Vec<(String, f64)>,
) -> Result<MeshReport> {
    let batches = par::with_threads(threads, || {
        par::map_chunks(mesh.tets.len(), CHUNK, |range| {
            let mut m = (f64::INFINITY, 0, 0.0_f64, 0.0_f64);
            for i in range {
                let tet = mesh.tets[i];
                let p = tet.map(|v| mesh.points[v as usize]);
                let angle = min_angle(p);
                m.0 = m.0.min(angle);
                m.1 += usize::from(angle < 10.0);
                if !tet.iter().any(|v| protected.contains(v)) {
                    m.2 = m.2.max(ratio(p));
                }
                m.3 =
                    m.3.max(diameter(p) / size.h_at(center(p), mesh.tet_region[i]));
            }
            m
        })
    })?;
    let (angle, below, rad, edge) = batches
        .into_iter()
        .fold((f64::INFINITY, 0, 0.0_f64, 0.0_f64), |a, b| {
            (a.0.min(b.0), a.1 + b.1, a.2.max(b.2), a.3.max(b.3))
        });
    Ok(MeshReport {
        tets: mesh.tets.len(),
        points: mesh.points.len(),
        steiner,
        min_dihedral_deg: angle,
        fraction_below_10_deg: below as f64 / mesh.tets.len() as f64,
        max_radius_edge_unprotected: rad,
        max_edge_over_h: edge,
        seconds_by_stage,
    })
}

/// Recover, refine and optimize a PLC, then enforce topology, facet coverage
/// and M5 edge-size, radius-edge and minimum-dihedral admission.
pub fn mesh_plc(
    plc: &Plc,
    size: &SizeField,
    opts: &RefineOptions,
) -> Result<(TetMesh, MeshReport)> {
    size.validate(plc.region_names.len())?;
    if !opts.radius_edge.is_finite()
        || opts.radius_edge <= 0.0
        || !opts.min_dihedral_deg.is_finite()
        || !(0.0..180.0).contains(&opts.min_dihedral_deg)
        || !opts.refuse_below_deg.is_finite()
        || !(0.0..180.0).contains(&opts.refuse_below_deg)
        || opts.threads == 0
    {
        return Err(FemError::Invalid("invalid refinement options".into()));
    }
    if opts.max_points < plc.points.len() {
        return Err(FemError::Refused(
            "PLC exceeds the refinement point limit".into(),
        ));
    }
    let floor = ANGLE_FLOOR.max(opts.refuse_below_deg);
    let limit = RADIUS_LIMIT.min(opts.radius_edge);
    let size = if let Some(maxh) = &plc.region_maxh {
        let mut size = size.clone();
        size.region_maxh.resize(plc.region_names.len(), None);
        for (local, &plc_limit) in size.region_maxh.iter_mut().zip(maxh) {
            *local = Some(local.unwrap_or(f64::INFINITY).min(plc_limit));
        }
        size
    } else {
        size.clone()
    };

    let stage = Instant::now();
    let mut state = Refinement::new(plc, opts.max_points, opts.threads)?;
    let polygons = input_polygons(plc);
    state.check_wedges(floor)?;
    // The recovered boundary is the geometric reference for each seeded solid.
    let recovered_volumes = region_volumes(
        state.points(),
        state.cells().map(|(_, tet, region)| (tet, region)),
        plc.region_names.len(),
    );
    let mut times = vec![("recovery".into(), stage.elapsed().as_secs_f64())];

    let stage = Instant::now();
    let seeded = match orthogonal_seeds(plc, &polygons, &state, &size, opts, limit)? {
        Some(mesh) => Some(mesh),
        None => column_seeds(plc, &polygons, &size, opts, limit)?,
    };
    let (mut mesh, protected) = if let Some(mesh) = seeded {
        let corners: BTreeSet<_> = state
            .balls
            .keys()
            .map(|&v| point_identity(state.points()[v as usize]))
            .collect();
        let protected = mesh
            .points
            .iter()
            .enumerate()
            .filter_map(|(i, &q)| corners.contains(&point_identity(q)).then_some(i as u32))
            .collect();
        (mesh, protected)
    } else {
        refine(&mut state, &size, limit, opts)?;
        state.finish(plc)?
    };
    if mesh.tets.is_empty() {
        return Err(FemError::Geometry(
            "refinement produced no solid cells".into(),
        ));
    }
    let input: BTreeSet<_> = plc.points.iter().copied().map(point_identity).collect();
    let steiner = mesh
        .points
        .iter()
        .filter(|&&p| !input.contains(&point_identity(p)))
        .count();
    times.push(("refinement".into(), stage.elapsed().as_secs_f64()));

    let stage = Instant::now();
    improve_with_limits(
        &mut mesh,
        &[],
        opts.min_dihedral_deg.max(floor),
        opts.threads,
        &|tet, p, r| {
            diameter(p) <= SIZE_TOLERANCE * size.h_at(center(p), r)
                && (tet.iter().any(|v| protected.contains(v)) || ratio(p) <= limit)
        },
    )?;
    times.push(("optimization".into(), stage.elapsed().as_secs_f64()));

    let stage = Instant::now();
    let topo = par::with_threads(opts.threads, || build_topology(&mesh))??;
    let labelled: BTreeSet<_> = topo.boundary_tri_face.into_iter().collect();
    for (f, &[a, b]) in topo.face_tets.iter().enumerate() {
        if (b == NONE || mesh.tet_region[a as usize] != mesh.tet_region[b as usize])
            && !labelled.contains(&(f as u32))
        {
            return Err(FemError::Geometry(format!("unlabelled output face {f}")));
        }
    }
    let unique: BTreeSet<_> = mesh.points.iter().copied().map(point_identity).collect();
    if unique.len() != mesh.points.len() {
        return Err(FemError::Geometry("duplicate output mesh point".into()));
    }
    let actual_volumes = region_volumes(
        &mesh.points,
        mesh.tets
            .iter()
            .copied()
            .zip(mesh.tet_region.iter().copied()),
        plc.region_names.len(),
    );
    for (region, (actual, expected)) in actual_volumes
        .into_iter()
        .zip(recovered_volumes)
        .enumerate()
    {
        if !actual.is_finite()
            || !expected.is_finite()
            || (actual - expected).abs() > 1e-12 * expected
        {
            return Err(FemError::Geometry(format!(
                "refinement changed volume of region {region} from {expected} to {actual}"
            )));
        }
    }
    check_facets(&polygons, &mesh)?;
    let mut report = measure(&mesh, &protected, &size, opts.threads, steiner, times)?;
    if report.min_dihedral_deg < floor
        || report.max_radius_edge_unprotected > limit
        || report.max_edge_over_h > SIZE_TOLERANCE
    {
        return Err(FemError::Geometry(format!(
            "M5 admission failed: minimum dihedral {:.6} deg, radius/edge {:.6}, edge/maxh {:.6}",
            report.min_dihedral_deg, report.max_radius_edge_unprotected, report.max_edge_over_h
        )));
    }
    report
        .seconds_by_stage
        .push(("validation".into(), stage.elapsed().as_secs_f64()));
    Ok((mesh, report))
}
