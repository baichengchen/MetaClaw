//! Element families, local DOF descriptors, quadrature rules and affine maps.
//!
//! Order convention follows NGSolve: H(curl) order 0 is Whitney, order k >= 1
//! (`Ned2`) is the full P_k^3 Nedelec second-kind space, `Ned1` is NGSolve's
//! `type1=True`. Orientation of every edge, face and cell function comes from
//! the global vertex ids of the element (ascending), so no sign is stored.
use crate::{C64, FemError, Point2, Point3, Result};

pub mod assemble;
pub mod h1_tet;
pub mod h1_tri;
pub mod hcurl_tet;
pub mod hcurl_tri;
pub mod interpolate;
pub mod materials;
pub mod maxwell;
pub mod quadrature;
pub mod space;
pub mod tables;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HCurlFamily {
    Ned2,
    Ned1,
}

/// Per-entity orders of one tetrahedron (local edge/face numbering of `mesh`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TetOrders {
    pub edge: [u8; 6],
    pub face: [u8; 4],
    pub cell: u8,
}

impl TetOrders {
    pub fn uniform(p: u8) -> Self {
        Self {
            edge: [p; 6],
            face: [p; 4],
            cell: p,
        }
    }
}

/// Per-entity orders of one triangle (local edge k opposite vertex k).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TriOrders {
    pub edge: [u8; 3],
    pub cell: u8,
}

impl TriOrders {
    pub fn uniform(p: u8) -> Self {
        Self {
            edge: [p; 3],
            cell: p,
        }
    }
}

/// Entity a local function belongs to (local indices). Triangle interior = `Cell`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Entity {
    Vertex(u8),
    Edge(u8),
    Face(u8),
    Cell,
}

/// Function family inside its entity (see BRIEF-W1-06 for definitions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DofKind {
    Vertex,
    Whitney,
    Gradient,
    TypeTwo,
    TypeTwoB,
    TypeThree,
    Bubble,
}

/// One local basis function. `index` is its position among the functions of
/// the same entity; `order` is the smallest entity order (NGSolve convention)
/// at which the function is present; `i, j, k` are its family indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LocalDof {
    pub entity: Entity,
    pub kind: DofKind,
    pub index: u16,
    pub order: u8,
    pub i: u8,
    pub j: u8,
    pub k: u8,
}

/// Wave-2 interface (WORK-PACKAGES.md section 3, decided 2026-12-02; added
/// by the lane manager at the wave-2 bootstrap). Input of
/// `space::build_hcurl_space` (W2-11).
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceSpec {
    pub family: HCurlFamily,
    pub base_order: u8,
    /// (boundary label, order on its edges and faces).
    pub boundary_orders: Vec<(u32, u8)>,
    pub dirichlet_labels: Vec<u32>,
}

/// Wave-2 interface: global DOF numbering of a space (built by W2-11, read by
/// W2-12 assembly and W2-14 field evaluation). Element `e` owns
/// `elem_dofs[elem_ptr[e]..elem_ptr[e + 1]]` in its local layout order.
/// `dof_entity[d] = (kind, global entity)` with kind 0 edge, 1 face, 2 cell
/// (3 vertex for H1 spaces). For a triangle space (`space::build_tri_spaces`)
/// `elem_orders[t].edge[0..3]` are the triangle's edge orders, `cell` its
/// interior order, and every other entry is 0 (decision D-11, DECISIONS-W2.md).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct DofMap {
    pub ndof: usize,
    pub elem_ptr: Vec<usize>,
    pub elem_dofs: Vec<u32>,
    pub elem_orders: Vec<TetOrders>,
    pub dof_entity: Vec<(u8, u32)>,
    pub dof_order: Vec<u8>,
    pub free: Vec<bool>,
}

/// Wave-2 interface (decision D-12, DECISIONS-W2.md): element matrix of
/// tetrahedron `element`. `local` is row-major `n x n` with
/// `n = elem_ptr[element + 1] - elem_ptr[element]` of the `DofMap` being
/// assembled, zeroed by the caller; rows and columns follow the element's
/// local layout order. Implemented by W2-12 kernels and W2-13 forms.
pub trait ElementKernel: Sync {
    /// Write the element matrix of `element` into `local`.
    fn compute(&self, element: usize, local: &mut [C64]) -> Result<()>;
}

/// Wave-2 interface (D-12): matrix contribution of boundary triangle
/// `boundary_tri` (index into `TetMesh::boundary_tris`), written over the full
/// local DOF list of the owning tetrahedron `face_tets[f][0]` of its face `f`
/// (row-major `n x n`, zeroed by the caller; entries of functions with zero
/// tangential trace on the face stay zero).
pub trait FaceKernel: Sync {
    /// Write the contribution of `boundary_tri` into `local`.
    fn compute(&self, boundary_tri: usize, local: &mut [C64]) -> Result<()>;
}

/// Wave-2 interface (D-12): element load vector of `element` (length `n`, zeroed by the caller).
pub trait ElementVectorKernel: Sync {
    /// Write the load vector of `element` into `local`.
    fn compute(&self, element: usize, local: &mut [C64]) -> Result<()>;
}

/// Wave-2 interface (D-12): load vector of boundary triangle `boundary_tri` over the
/// local DOF list of its owning tetrahedron `face_tets[f][0]` (zeroed by the caller).
pub trait FaceVectorKernel: Sync {
    /// Write the load vector of `boundary_tri` into `local`.
    fn compute(&self, boundary_tri: usize, local: &mut [C64]) -> Result<()>;
}

/// Segment rule in barycentric coordinates; weights sum to 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule1 {
    pub points: Vec<[f64; 2]>,
    pub weights: Vec<f64>,
}

/// Triangle rule in barycentric coordinates; weights sum to 1/2.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule2 {
    pub points: Vec<[f64; 3]>,
    pub weights: Vec<f64>,
}

/// Tetrahedron rule in barycentric coordinates; weights sum to 1/6.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule3 {
    pub points: Vec<[f64; 4]>,
    pub weights: Vec<f64>,
}

/// Affine tetrahedron: constant barycentric gradients.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TetAffine {
    pub vertices: [Point3; 4],
    pub grad_lambda: [[f64; 3]; 4],
    pub det_j: f64,
    pub volume: f64,
}

fn sub3(a: Point3, b: Point3) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

impl TetAffine {
    /// J = [v1 - v0, v2 - v0, v3 - v0] (columns); det J must be positive.
    pub fn new(v: [Point3; 4]) -> Result<Self> {
        let c = [sub3(v[1], v[0]), sub3(v[2], v[0]), sub3(v[3], v[0])];
        // j[r][col] = c[col][r]
        let j = |r: usize, col: usize| c[col][r];
        let det = j(0, 0) * (j(1, 1) * j(2, 2) - j(1, 2) * j(2, 1))
            - j(0, 1) * (j(1, 0) * j(2, 2) - j(1, 2) * j(2, 0))
            + j(0, 2) * (j(1, 0) * j(2, 1) - j(1, 1) * j(2, 0));
        if !det.is_finite() || det <= 0.0 {
            return Err(FemError::Geometry(format!(
                "tetrahedron with non-positive det J {det}"
            )));
        }
        // inverse: inv[r][col]; row r of J^{-1} is grad lambda_{r+1}
        let mut inv = [[0.0; 3]; 3];
        inv[0][0] = (j(1, 1) * j(2, 2) - j(1, 2) * j(2, 1)) / det;
        inv[0][1] = (j(0, 2) * j(2, 1) - j(0, 1) * j(2, 2)) / det;
        inv[0][2] = (j(0, 1) * j(1, 2) - j(0, 2) * j(1, 1)) / det;
        inv[1][0] = (j(1, 2) * j(2, 0) - j(1, 0) * j(2, 2)) / det;
        inv[1][1] = (j(0, 0) * j(2, 2) - j(0, 2) * j(2, 0)) / det;
        inv[1][2] = (j(0, 2) * j(1, 0) - j(0, 0) * j(1, 2)) / det;
        inv[2][0] = (j(1, 0) * j(2, 1) - j(1, 1) * j(2, 0)) / det;
        inv[2][1] = (j(0, 1) * j(2, 0) - j(0, 0) * j(2, 1)) / det;
        inv[2][2] = (j(0, 0) * j(1, 1) - j(0, 1) * j(1, 0)) / det;
        let mut g = [[0.0; 3]; 4];
        for d in 0..3 {
            g[1][d] = inv[0][d];
            g[2][d] = inv[1][d];
            g[3][d] = inv[2][d];
            g[0][d] = -(inv[0][d] + inv[1][d] + inv[2][d]);
        }
        Ok(Self {
            vertices: v,
            grad_lambda: g,
            det_j: det,
            volume: det / 6.0,
        })
    }

    /// Barycentric coordinates of a physical point (not clipped).
    pub fn lambda_at(&self, x: Point3) -> [f64; 4] {
        let r = sub3(x, self.vertices[0]);
        let mut l = [0.0; 4];
        for (li, g) in l.iter_mut().zip(self.grad_lambda.iter()).skip(1) {
            *li = g[0] * r[0] + g[1] * r[1] + g[2] * r[2];
        }
        l[0] = 1.0 - l[1] - l[2] - l[3];
        l
    }

    /// Physical point of barycentric coordinates.
    pub fn point_at(&self, lam: [f64; 4]) -> Point3 {
        let mut p = [0.0; 3];
        for (i, v) in self.vertices.iter().enumerate() {
            for d in 0..3 {
                p[d] += lam[i] * v[d];
            }
        }
        p
    }
}

/// Affine triangle (counter-clockwise): constant barycentric gradients.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriAffine {
    pub vertices: [Point2; 3],
    pub grad_lambda: [[f64; 2]; 3],
    pub det_j: f64,
    pub area: f64,
}

impl TriAffine {
    pub fn new(v: [Point2; 3]) -> Result<Self> {
        let a = [v[1][0] - v[0][0], v[1][1] - v[0][1]];
        let b = [v[2][0] - v[0][0], v[2][1] - v[0][1]];
        let det = a[0] * b[1] - a[1] * b[0];
        if !det.is_finite() || det <= 0.0 {
            return Err(FemError::Geometry(format!(
                "triangle with non-positive det J {det}"
            )));
        }
        let g1 = [b[1] / det, -b[0] / det];
        let g2 = [-a[1] / det, a[0] / det];
        let g0 = [-(g1[0] + g2[0]), -(g1[1] + g2[1])];
        Ok(Self {
            vertices: v,
            grad_lambda: [g0, g1, g2],
            det_j: det,
            area: det / 2.0,
        })
    }

    pub fn lambda_at(&self, x: Point2) -> [f64; 3] {
        let r = [x[0] - self.vertices[0][0], x[1] - self.vertices[0][1]];
        let l1 = self.grad_lambda[1][0] * r[0] + self.grad_lambda[1][1] * r[1];
        let l2 = self.grad_lambda[2][0] * r[0] + self.grad_lambda[2][1] * r[1];
        [1.0 - l1 - l2, l1, l2]
    }

    pub fn point_at(&self, lam: [f64; 3]) -> Point2 {
        let mut p = [0.0; 2];
        for (i, v) in self.vertices.iter().enumerate() {
            p[0] += lam[i] * v[0];
            p[1] += lam[i] * v[1];
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_tet_gradients_reproduce_barycentrics() {
        let t = TetAffine::new([
            [0.1, 0.0, 0.0],
            [1.0, 0.2, 0.0],
            [0.0, 1.1, 0.3],
            [0.2, 0.1, 0.9],
        ])
        .unwrap();
        for (k, v) in t.vertices.iter().enumerate() {
            let l = t.lambda_at(*v);
            for (i, li) in l.iter().enumerate() {
                let want = if i == k { 1.0 } else { 0.0 };
                assert!((li - want).abs() < 1e-14);
            }
        }
        assert!(
            TetAffine::new([[0.0; 3], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).is_err()
        );
    }

    #[test]
    fn affine_triangle() {
        let t = TriAffine::new([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]).unwrap();
        assert!((t.area - 1.0).abs() < 1e-15);
        let l = t.lambda_at([2.0, 0.0]);
        assert!((l[1] - 1.0).abs() < 1e-15);
    }
}
