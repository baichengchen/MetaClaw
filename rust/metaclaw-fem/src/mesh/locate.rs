//! Exact tetrahedron containment with a bounding-volume hierarchy.

use super::{TET_FACES, TetMesh, predicates::orient3d};
use crate::{FemError, Point3, Result, fem::TetAffine, par};

const LEAF_SIZE: usize = 8;
const POINT_CHUNK: usize = 1024;

#[derive(Clone, Copy)]
struct Bounds {
    min: Point3,
    max: Point3,
}

impl Bounds {
    fn from_points(vertices: [Point3; 4]) -> Self {
        vertices.into_iter().fold(
            Self {
                min: vertices[0],
                max: vertices[0],
            },
            |bounds, p| bounds.union(Self { min: p, max: p }),
        )
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: std::array::from_fn(|d| self.min[d].min(other.min[d])),
            max: std::array::from_fn(|d| self.max[d].max(other.max[d])),
        }
    }

    fn contains(self, p: Point3) -> bool {
        (0..3).all(|d| self.min[d] <= p[d] && p[d] <= self.max[d])
    }
}

struct Entry {
    bounds: Bounds,
    centroid: Point3,
    tet: u32,
}

enum Children {
    Leaf { start: usize, len: usize },
    Branch([usize; 2]),
}

struct Node {
    bounds: Bounds,
    children: Children,
}

/// Bounding-volume hierarchy over the tetrahedra of a mesh (axis-aligned boxes).
pub struct TetLocator {
    nodes: Vec<Node>,
    tets: Vec<u32>,
}

/// Containment result for one point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointLocation {
    /// Containing tetrahedron and its nonnegative barycentric coordinates.
    Inside {
        /// Lowest index of the containing tetrahedra.
        tet: u32,
        /// Coordinates in the tetrahedron's vertex order.
        lambda: [f64; 4],
    },
    /// No tetrahedron contains the point.
    Outside,
}

impl TetLocator {
    /// Validate the mesh and build a deterministic median-split hierarchy in parallel.
    pub fn new(mesh: &TetMesh) -> Result<Self> {
        mesh.validate_basic()?;
        let chunks = par::map_chunks(mesh.tets.len(), par::DEFAULT_CHUNK, |range| {
            range
                .map(|t| {
                    let [a, b, c, d] = mesh.tets[t].map(|id| mesh.points[id as usize]);
                    if orient3d(a, b, c, d) <= 0.0 {
                        return Err(FemError::Geometry(format!(
                            "tetrahedron {t} is not positively oriented"
                        )));
                    }
                    let vertices = [a, b, c, d];
                    Ok(Entry {
                        bounds: Bounds::from_points(vertices),
                        centroid: std::array::from_fn(|k| {
                            vertices.iter().map(|v| 0.25 * v[k]).sum()
                        }),
                        tet: t as u32,
                    })
                })
                .collect::<Result<Vec<_>>>()
        });
        let mut entries = Vec::with_capacity(mesh.tets.len());
        for chunk in chunks {
            entries.extend(chunk?);
        }
        let nodes = if entries.is_empty() {
            Vec::new()
        } else {
            let mut nodes = Vec::new();
            build(&mut entries, 0, &mut nodes, 2);
            nodes
        };
        Ok(Self {
            nodes,
            tets: entries.into_iter().map(|entry| entry.tet).collect(),
        })
    }

    /// Find the lowest-index containing tet using exact replacement orientations.
    /// Pass the mesh geometry used to construct this locator.
    pub fn locate(&self, mesh: &TetMesh, p: Point3) -> Result<PointLocation> {
        if mesh.tets.len() != self.tets.len() {
            return Err(FemError::Invalid(
                "locator and mesh tetrahedron counts differ".into(),
            ));
        }
        if p.iter().any(|x| !x.is_finite()) {
            return Err(FemError::Invalid(
                "nonfinite point location coordinate".into(),
            ));
        }
        if self.nodes.is_empty() {
            return Ok(PointLocation::Outside);
        }
        let mut best = None;
        self.search(0, mesh, p, &mut best)?;
        let Some((tet, vertices)) = best else {
            return Ok(PointLocation::Outside);
        };
        let invalid_lambda = || {
            FemError::Numerical(format!(
                "invalid barycentric coordinates in tetrahedron {tet}"
            ))
        };
        let raw = TetAffine::new(vertices)?.lambda_at(p);
        if raw.iter().any(|x| !x.is_finite()) {
            return Err(invalid_lambda());
        }
        let mut lambda = raw.map(|x| x.clamp(0.0, 1.0));
        let sum: f64 = lambda.iter().sum();
        if sum == 0.0 {
            return Err(invalid_lambda());
        }
        for value in &mut lambda {
            *value /= sum;
        }
        Ok(PointLocation::Inside { tet, lambda })
    }

    /// Locate points in parallel, returning results in input order.
    pub fn locate_many(
        &self,
        mesh: &TetMesh,
        points: &[Point3],
        threads: usize,
    ) -> Result<Vec<PointLocation>> {
        let chunks = par::with_threads(threads, || {
            par::map_chunks(points.len(), POINT_CHUNK, |range| {
                points[range]
                    .iter()
                    .map(|&p| self.locate(mesh, p))
                    .collect::<Result<Vec<_>>>()
            })
        })?;
        let mut found = Vec::with_capacity(points.len());
        for chunk in chunks {
            found.extend(chunk?);
        }
        Ok(found)
    }

    fn search(
        &self,
        node: usize,
        mesh: &TetMesh,
        p: Point3,
        best: &mut Option<(u32, [Point3; 4])>,
    ) -> Result<()> {
        let node = &self.nodes[node];
        if !node.bounds.contains(p) {
            return Ok(());
        }
        match node.children {
            Children::Branch(children) => {
                for child in children {
                    self.search(child, mesh, p, best)?;
                }
            }
            Children::Leaf { start, len } => {
                for &t in &self.tets[start..start + len] {
                    if best.is_some_and(|(found, _)| found <= t) {
                        continue;
                    }
                    let vertices = tet_vertices(mesh, t).ok_or_else(|| {
                        FemError::Invalid(format!("invalid vertices in locator tetrahedron {t}"))
                    })?;
                    if (0..4).all(|d| {
                        let mut replaced = vertices;
                        replaced[d] = p;
                        let [a, b, c, d] = replaced;
                        orient3d(a, b, c, d) >= 0.0
                    }) {
                        *best = Some((t, vertices));
                    }
                }
            }
        }
        Ok(())
    }
}

fn build(
    entries: &mut [Entry],
    start: usize,
    nodes: &mut Vec<Node>,
    parallel_levels: usize,
) -> usize {
    let bounds = entries.iter().fold(entries[0].bounds, |bounds, entry| {
        bounds.union(entry.bounds)
    });
    let root = nodes.len();
    let len = entries.len();
    nodes.push(Node {
        bounds,
        children: Children::Leaf { start, len },
    });
    if len <= LEAF_SIZE {
        return root;
    }
    let mut widths: Point3 = std::array::from_fn(|d| bounds.max[d] - bounds.min[d]);
    if widths.iter().any(|width| !width.is_finite()) {
        widths = std::array::from_fn(|d| 0.5 * bounds.max[d] - 0.5 * bounds.min[d]);
    }
    let mut axis = 0;
    for d in 1..3 {
        if widths[d] > widths[axis] {
            axis = d;
        }
    }
    let mid = len / 2;
    entries.select_nth_unstable_by(mid, |a, b| {
        (a.centroid[axis] + 0.0)
            .total_cmp(&(b.centroid[axis] + 0.0))
            .then(a.tet.cmp(&b.tet))
    });
    let (left, right) = entries.split_at_mut(mid);
    let children = if parallel_levels > 0 && len > par::DEFAULT_CHUNK {
        let mut halves = [(left, start, Vec::new()), (right, start + mid, Vec::new())];
        par::for_each_mut(&mut halves, 1, |_, half| {
            let (entries, start, nodes) = &mut half[0];
            build(entries, *start, nodes, parallel_levels - 1);
        });
        halves.map(|(_, _, subtree)| {
            let offset = nodes.len();
            nodes.extend(subtree.into_iter().map(|mut node| {
                if let Children::Branch(ref mut children) = node.children {
                    for child in children {
                        *child += offset;
                    }
                }
                node
            }));
            offset
        })
    } else {
        [
            build(left, start, nodes, 0),
            build(right, start + mid, nodes, 0),
        ]
    };
    nodes[root].children = Children::Branch(children);
    root
}

fn tet_vertices(mesh: &TetMesh, t: u32) -> Option<[Point3; 4]> {
    let mut vertices = [[0.0; 3]; 4];
    for (vertex, &id) in vertices.iter_mut().zip(mesh.tets.get(t as usize)?) {
        *vertex = *mesh.points.get(id as usize)?;
        if vertex.iter().any(|x| !x.is_finite()) {
            return None;
        }
    }
    Some(vertices)
}

/// Distance in metres from a point to the nearest face plane of a tetrahedron.
/// Returns NaN for invalid input or an unusable face normal.
pub fn face_clearance(mesh: &TetMesh, t: u32, p: Point3) -> f64 {
    let Some(vertices) = tet_vertices(mesh, t) else {
        return f64::NAN;
    };
    if p.iter().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    let mut nearest = f64::INFINITY;
    for [a, b, c] in TET_FACES.map(|face| face.map(|i| vertices[i])) {
        let u: Point3 = std::array::from_fn(|d| b[d] - a[d]);
        let v: Point3 = std::array::from_fn(|d| c[d] - a[d]);
        let normal = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let norm = normal[0].hypot(normal[1]).hypot(normal[2]);
        if !norm.is_finite() || norm == 0.0 {
            return f64::NAN;
        }
        if orient3d(a, b, c, p) == 0.0 {
            nearest = 0.0;
            continue;
        }
        let distance = (0..3)
            .map(|d| (p[d] - a[d]) * (normal[d] / norm))
            .sum::<f64>()
            .abs();
        if !distance.is_finite() {
            return f64::NAN;
        }
        nearest = nearest.min(distance);
    }
    nearest
}
