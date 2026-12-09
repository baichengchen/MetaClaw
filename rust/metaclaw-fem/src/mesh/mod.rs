//! Mesh data model shared by every mesher and by the finite elements.
//!
//! Coordinates are metres. Tetrahedra are positively oriented:
//! `det[p1 - p0, p2 - p0, p3 - p0] > 0`. Triangles of a `TriMesh2` are
//! counter-clockwise. Every exterior face (edge in 2D) carries a boundary
//! label; labelled interior faces are interfaces.
use crate::{FemError, Point2, Point3, Result};

pub mod cdt2d;
pub mod delaunay3d;
pub mod extrude;
pub mod io;
pub mod locate;
pub mod optimize;
pub mod plc;
pub mod predicates;
pub mod predicates_exact;
pub mod quality;
pub mod recover;
pub mod refine3d;
pub mod structured;
pub mod topology;

/// Local edges of a tetrahedron.
pub const TET_EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
/// Local faces of a tetrahedron; face k is opposite vertex k.
pub const TET_FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
/// Local edges of a triangle; edge k is opposite vertex k.
pub const TRI_EDGES: [[usize; 2]; 3] = [[1, 2], [0, 2], [0, 1]];

#[derive(Clone, Debug, PartialEq, Default)]
pub struct TetMesh {
    pub points: Vec<Point3>,
    pub tets: Vec<[u32; 4]>,
    pub tet_region: Vec<u32>,
    pub region_names: Vec<String>,
    pub boundary_tris: Vec<[u32; 3]>,
    pub boundary_label: Vec<u32>,
    pub boundary_names: Vec<String>,
}

impl TetMesh {
    /// Array lengths, index ranges, label ranges and finite coordinates.
    /// Orientation, conformity and labelling completeness are checked by
    /// `topology::build_topology`.
    pub fn validate_basic(&self) -> Result<()> {
        let np = self.points.len();
        if np > u32::MAX as usize - 1 || self.tets.len() > u32::MAX as usize - 1 {
            return Err(FemError::Refused("mesh exceeds u32 indexing".into()));
        }
        if self.tet_region.len() != self.tets.len()
            || self.boundary_label.len() != self.boundary_tris.len()
        {
            return Err(FemError::Invalid(
                "label arrays do not match element arrays".into(),
            ));
        }
        if self.points.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
            return Err(FemError::Invalid("nonfinite coordinate".into()));
        }
        if self
            .tets
            .iter()
            .flatten()
            .chain(self.boundary_tris.iter().flatten())
            .any(|&v| v as usize >= np)
        {
            return Err(FemError::Invalid("vertex index out of range".into()));
        }
        if self
            .tet_region
            .iter()
            .any(|&r| r as usize >= self.region_names.len())
        {
            return Err(FemError::Invalid("region index out of range".into()));
        }
        if self
            .boundary_label
            .iter()
            .any(|&b| b as usize >= self.boundary_names.len())
        {
            return Err(FemError::Invalid("boundary label out of range".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct TriMesh2 {
    pub points: Vec<Point2>,
    pub tris: Vec<[u32; 3]>,
    pub tri_region: Vec<u32>,
    pub region_names: Vec<String>,
    pub boundary_edges: Vec<[u32; 2]>,
    pub boundary_label: Vec<u32>,
    pub boundary_names: Vec<String>,
}

impl TriMesh2 {
    pub fn validate_basic(&self) -> Result<()> {
        let np = self.points.len();
        if self.tri_region.len() != self.tris.len()
            || self.boundary_label.len() != self.boundary_edges.len()
        {
            return Err(FemError::Invalid(
                "label arrays do not match element arrays".into(),
            ));
        }
        if self.points.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
            return Err(FemError::Invalid("nonfinite coordinate".into()));
        }
        if self
            .tris
            .iter()
            .flatten()
            .chain(self.boundary_edges.iter().flatten())
            .any(|&v| v as usize >= np)
        {
            return Err(FemError::Invalid("vertex index out of range".into()));
        }
        if self
            .tri_region
            .iter()
            .any(|&r| r as usize >= self.region_names.len())
        {
            return Err(FemError::Invalid("region index out of range".into()));
        }
        if self
            .boundary_label
            .iter()
            .any(|&b| b as usize >= self.boundary_names.len())
        {
            return Err(FemError::Invalid("boundary label out of range".into()));
        }
        Ok(())
    }
}

/// Global edges/faces of a `TetMesh`. Edges are `[v0, v1]` with `v0 < v1`,
/// faces `[v0, v1, v2]` ascending; both lists are sorted lexicographically, so
/// numbering is independent of thread count. `face_tets[f] = [t0, t1]` with
/// `t0 < t1`, `t1 = NONE` on exterior faces. `boundary_tri_face[i]` is the face
/// index of `boundary_tris[i]`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Topology {
    pub edges: Vec<[u32; 2]>,
    pub faces: Vec<[u32; 3]>,
    pub tet_edges: Vec<[u32; 6]>,
    pub tet_faces: Vec<[u32; 4]>,
    pub face_tets: Vec<[u32; 2]>,
    pub boundary_tri_face: Vec<u32>,
}

/// Global edges of a `TriMesh2` (same conventions as `Topology`).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Topology2 {
    pub edges: Vec<[u32; 2]>,
    pub tri_edges: Vec<[u32; 3]>,
    pub edge_tris: Vec<[u32; 2]>,
    pub boundary_edge_index: Vec<u32>,
}
