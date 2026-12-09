//! Hierarchical scalar basis on an affine tetrahedron.

use super::{DofKind, Entity, LocalDof, TetAffine, TetOrders};
use crate::mesh::{TET_EDGES, TET_FACES};
use crate::polys::{jacobi_d, scaled_integrated_legendre_d};
use crate::{FemError, Result};

/// Largest supported order of an H1 entity.
pub const MAX_H1_ORDER: u8 = 6;

/// Counts the H1 basis functions for the specified entity orders.
pub fn h1_tet_ndof(o: &TetOrders) -> Result<usize> {
    validate_orders(o, MAX_H1_ORDER, "H1")?;
    let edges: usize = o
        .edge
        .iter()
        .map(|&q| usize::from(q.saturating_sub(1)))
        .sum();
    let faces: usize = o.face.iter().map(|&q| face_modes(q, 3)).sum();
    Ok(4 + edges + faces + cell_modes(o.cell, 4))
}

/// Lists the H1 degrees of freedom in evaluation order.
pub fn h1_tet_layout(o: &TetOrders) -> Result<Vec<LocalDof>> {
    let mut layout = Vec::with_capacity(h1_tet_ndof(o)?);
    visit_layout(o, |dof| layout.push(dof));
    Ok(layout)
}

/// Evaluates the H1 basis and its physical gradients at barycentric coordinates `lam`.
pub fn h1_tet_eval(
    o: &TetOrders,
    gids: &[u32; 4],
    aff: &TetAffine,
    lam: [f64; 4],
    values: &mut [f64],
    grads: &mut [[f64; 3]],
) -> Result<()> {
    let count = h1_tet_ndof(o)?;
    validate_outputs(count, values.len(), grads.len(), "H1", "gradient")?;
    let orientation = Orientation::new(gids)?;
    let point = Barycentric {
        lam,
        grad: &aff.grad_lambda,
    };
    let mut offset = 0;
    visit_layout(o, |dof| {
        let mode = match dof.entity {
            Entity::Vertex(vertex) => {
                let vertex = usize::from(vertex);
                Scalar {
                    value: lam[vertex],
                    grad: point.grad[vertex],
                }
            }
            Entity::Edge(edge) => point.u(dof.i, orientation.edges[usize::from(edge)]),
            Entity::Face(face) => {
                let [a, b, c] = orientation.faces[usize::from(face)];
                point.u(dof.i + 2, [a, b]).times(point.v(dof.i, dof.j, c))
            }
            Entity::Cell => {
                let [a, b, c, d] = orientation.cell;
                point
                    .u(dof.i + 2, [a, b])
                    .times(point.v(dof.i, dof.j, c))
                    .times(point.w(dof.i, dof.j, dof.k, d))
            }
        };
        values[offset] = mode.value;
        grads[offset] = mode.grad;
        offset += 1;
    });
    Ok(())
}

fn visit_layout(o: &TetOrders, mut visit: impl FnMut(LocalDof)) {
    for vertex in 0..4 {
        visit(LocalDof {
            entity: Entity::Vertex(vertex),
            kind: DofKind::Vertex,
            index: 0,
            order: 1,
            i: 0,
            j: 0,
            k: 0,
        });
    }
    for (edge, &q) in o.edge.iter().enumerate() {
        for n in 2..=q {
            visit(LocalDof {
                entity: Entity::Edge(edge as u8),
                kind: DofKind::Bubble,
                index: u16::from(n - 2),
                order: n,
                i: n,
                j: 0,
                k: 0,
            });
        }
    }
    for (face, &q) in o.face.iter().enumerate() {
        let mut index = 0;
        for_each_face_mode(q, 3, |order, i, j| {
            visit(LocalDof {
                entity: Entity::Face(face as u8),
                kind: DofKind::Bubble,
                index,
                order,
                i,
                j,
                k: 0,
            });
            index += 1;
        });
    }
    let mut index = 0;
    for_each_cell_mode(o.cell, 4, |order, i, j, k| {
        visit(LocalDof {
            entity: Entity::Cell,
            kind: DofKind::Bubble,
            index,
            order,
            i,
            j,
            k,
        });
        index += 1;
    });
}

/// Rejects any entity order above the supported maximum.
pub(super) fn validate_orders(o: &TetOrders, maximum: u8, space: &str) -> Result<()> {
    for (entity, orders) in [
        ("edge", &o.edge[..]),
        ("face", &o.face[..]),
        ("cell", core::slice::from_ref(&o.cell)),
    ] {
        if let Some((index, order)) = orders
            .iter()
            .enumerate()
            .find(|&(_, &order)| order > maximum)
        {
            return Err(FemError::Refused(format!(
                "{space} tetrahedron {entity} {index} order {order} exceeds maximum {maximum}"
            )));
        }
    }
    Ok(())
}

/// Checks the sizes of the two evaluation outputs.
pub(super) fn validate_outputs(
    count: usize,
    values: usize,
    derivatives: usize,
    space: &str,
    derivative: &str,
) -> Result<()> {
    if values < count || derivatives < count {
        return Err(FemError::Invalid(format!(
            "{space} tetrahedron needs {count} values and {derivative}s, got {values} and {derivatives}"
        )));
    }
    Ok(())
}

/// Counts the pairs whose total degree is at most `order - first`.
pub(super) fn face_modes(order: u8, first: u8) -> usize {
    let levels = usize::from((order + 1).saturating_sub(first));
    levels * (levels + 1) / 2
}

/// Counts the triples whose total degree is at most `order - first`.
pub(super) fn cell_modes(order: u8, first: u8) -> usize {
    let levels = usize::from((order + 1).saturating_sub(first));
    levels * (levels + 1) * (levels + 2) / 6
}

/// Visits pair indices in increasing order of total degree and then first index.
pub(super) fn for_each_face_mode(order: u8, first: u8, mut visit: impl FnMut(u8, u8, u8)) {
    for degree_order in first..=order {
        let degree = degree_order - first;
        for i in 0..=degree {
            visit(degree_order, i, degree - i);
        }
    }
}

/// Visits triple indices in increasing order of total degree, first index, and second index.
pub(super) fn for_each_cell_mode(order: u8, first: u8, mut visit: impl FnMut(u8, u8, u8, u8)) {
    for degree_order in first..=order {
        let degree = degree_order - first;
        for i in 0..=degree {
            for j in 0..=degree - i {
                visit(degree_order, i, j, degree - i - j);
            }
        }
    }
}

/// Local vertices in ascending global-ID order for each entity.
pub(super) struct Orientation {
    /// Sorted vertices of each local edge.
    pub(super) edges: [[usize; 2]; 6],
    /// Sorted vertices of each local face.
    pub(super) faces: [[usize; 3]; 4],
    /// Sorted vertices of the tetrahedron.
    pub(super) cell: [usize; 4],
}

impl Orientation {
    /// Builds the orientation and checks that all global IDs differ.
    pub(super) fn new(gids: &[u32; 4]) -> Result<Self> {
        let mut cell = [0, 1, 2, 3];
        cell.sort_unstable_by_key(|&vertex| gids[vertex]);
        if cell.windows(2).any(|pair| gids[pair[0]] == gids[pair[1]]) {
            return Err(FemError::Invalid(
                "tetrahedron global vertex IDs must be distinct".into(),
            ));
        }
        let mut edges = TET_EDGES;
        for edge in &mut edges {
            edge.sort_unstable_by_key(|&vertex| gids[vertex]);
        }
        let mut faces = TET_FACES;
        for face in &mut faces {
            face.sort_unstable_by_key(|&vertex| gids[vertex]);
        }
        Ok(Self { edges, faces, cell })
    }
}

/// A scalar polynomial and its physical gradient.
#[derive(Clone, Copy)]
pub(super) struct Scalar {
    /// Scalar value.
    pub(super) value: f64,
    /// Physical gradient.
    pub(super) grad: [f64; 3],
}

impl Scalar {
    /// Forms the product using the gradient product rule.
    pub(super) fn times(self, other: Self) -> Self {
        Self {
            value: self.value * other.value,
            grad: core::array::from_fn(|axis| {
                self.grad[axis] * other.value + self.value * other.grad[axis]
            }),
        }
    }
}

/// Barycentric coordinates and their physical gradients.
pub(super) struct Barycentric<'a> {
    /// Barycentric coordinates at the evaluation point.
    pub(super) lam: [f64; 4],
    /// Physical gradients of the barycentric coordinates.
    pub(super) grad: &'a [[f64; 3]; 4],
}

impl Barycentric<'_> {
    /// Evaluates the degree-`n` integrated Legendre factor of the first two vertices.
    pub(super) fn u(&self, n: u8, [a, b]: [usize; 2]) -> Scalar {
        let n = usize::from(n);
        let mut value = [0.0; MAX_H1_ORDER as usize + 1];
        let mut dx = [0.0; MAX_H1_ORDER as usize + 1];
        let mut dt = [0.0; MAX_H1_ORDER as usize + 1];
        scaled_integrated_legendre_d(
            n,
            self.lam[b] - self.lam[a],
            self.lam[a] + self.lam[b],
            &mut value,
            &mut dx,
            &mut dt,
        );
        Scalar {
            value: value[n],
            grad: core::array::from_fn(|axis| {
                let ga = self.grad[a][axis];
                let gb = self.grad[b][axis];
                dx[n] * (gb - ga) + dt[n] * (ga + gb)
            }),
        }
    }

    /// Evaluates the Jacobi factor of the third vertex.
    pub(super) fn v(&self, i: u8, j: u8, c: usize) -> Scalar {
        self.weighted_jacobi(j, f64::from(2 * i + 5), c)
    }

    /// Evaluates the Jacobi factor of the fourth vertex.
    pub(super) fn w(&self, i: u8, j: u8, k: u8, d: usize) -> Scalar {
        self.weighted_jacobi(k, f64::from(2 * i + 2 * j + 7), d)
    }

    fn weighted_jacobi(&self, degree: u8, alpha: f64, vertex: usize) -> Scalar {
        let n = usize::from(degree);
        let lambda = self.lam[vertex];
        let mut value = [0.0; MAX_H1_ORDER as usize + 1];
        let mut dx = [0.0; MAX_H1_ORDER as usize + 1];
        jacobi_d(n, alpha, 2.0 * lambda - 1.0, &mut value, &mut dx);
        Scalar {
            value: lambda * value[n],
            grad: self.grad[vertex].map(|g| (value[n] + 2.0 * lambda * dx[n]) * g),
        }
    }
}
