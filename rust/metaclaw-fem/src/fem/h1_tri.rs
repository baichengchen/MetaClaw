//! Hierarchical scalar H1 basis on an affine triangle.

use super::{DofKind, Entity, LocalDof, TriAffine, TriOrders};
use crate::{FemError, Result, mesh::TRI_EDGES, polys};

const MAX_ORDER: u8 = 6;
type Polynomial = [f64; polys::MAX_DEGREE + 1];

fn cell_indices(order: u8) -> impl Iterator<Item = (u8, u8, u8)> {
    (3..=order).flat_map(|degree| (0..=degree - 3).map(move |i| (degree, i, degree - 3 - i)))
}

/// Return the number of vertex, edge and interior functions for these orders.
pub fn h1_tri_ndof(o: &TriOrders) -> Result<usize> {
    if o.cell > MAX_ORDER || o.edge.iter().any(|&order| order > MAX_ORDER) {
        return Err(FemError::Refused(format!(
            "triangle H1 orders {o:?} exceed {MAX_ORDER}"
        )));
    }
    let edge_count: usize = o
        .edge
        .iter()
        .map(|q| usize::from(q.saturating_sub(1)))
        .sum();
    let cell_levels = usize::from(o.cell.saturating_sub(2));
    Ok(3 + edge_count + cell_levels * (cell_levels + 1) / 2)
}

/// Describe the functions in evaluation order, starting with the three vertices.
pub fn h1_tri_layout(o: &TriOrders) -> Result<Vec<LocalDof>> {
    let mut layout = Vec::with_capacity(h1_tri_ndof(o)?);
    for vertex in 0..3 {
        layout.push(LocalDof {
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
            layout.push(LocalDof {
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
    for (index, (order, i, j)) in cell_indices(o.cell).enumerate() {
        layout.push(LocalDof {
            entity: Entity::Cell,
            kind: DofKind::Bubble,
            index: index as u16,
            order,
            i,
            j,
            k: 0,
        });
    }
    Ok(layout)
}

fn integrated_legendre(n: usize, a: f64, b: f64) -> (Polynomial, Polynomial, Polynomial) {
    let [mut values, mut dx, mut dt] = [[0.0; polys::MAX_DEGREE + 1]; 3];
    polys::scaled_integrated_legendre_d(n, b - a, a + b, &mut values, &mut dx, &mut dt);
    (values, dx, dt)
}

fn legendre_gradient(dx: f64, dt: f64, ga: [f64; 2], gb: [f64; 2]) -> [f64; 2] {
    std::array::from_fn(|d| dx * (gb[d] - ga[d]) + dt * (ga[d] + gb[d]))
}

/// Evaluate the basis and its physical gradients at the supplied barycentric point.
///
/// Global vertex IDs orient edge and interior functions. The outputs follow
/// [`h1_tri_layout`].
pub fn h1_tri_eval(
    o: &TriOrders,
    gids: &[u32; 3],
    aff: &TriAffine,
    lam: [f64; 3],
    values: &mut [f64],
    grads: &mut [[f64; 2]],
) -> Result<()> {
    let ndof = h1_tri_ndof(o)?;
    if values.len() < ndof || grads.len() < ndof {
        return Err(FemError::Invalid(format!(
            "triangle H1 needs {ndof} value and gradient slots"
        )));
    }
    let mut vertices = [0, 1, 2];
    vertices.sort_unstable_by_key(|&vertex| gids[vertex]);
    let [a, b, c] = vertices;
    if gids[a] == gids[b] || gids[b] == gids[c] {
        return Err(FemError::Invalid("duplicate triangle vertex IDs".into()));
    }

    let g = aff.grad_lambda;
    values[..3].copy_from_slice(&lam);
    grads[..3].copy_from_slice(&g);
    let mut index = 3;
    for ([mut a, mut b], &q) in TRI_EDGES.into_iter().zip(&o.edge) {
        if q < 2 {
            continue;
        }
        if gids[a] > gids[b] {
            std::mem::swap(&mut a, &mut b);
        }
        let (edge_values, dx, dt) = integrated_legendre(usize::from(q), lam[a], lam[b]);
        for n in 2..=usize::from(q) {
            values[index] = edge_values[n];
            grads[index] = legendre_gradient(dx[n], dt[n], g[a], g[b]);
            index += 1;
        }
    }
    if o.cell >= 3 {
        let (u, dx, dt) = integrated_legendre(usize::from(o.cell - 1), lam[a], lam[b]);
        let mut jacobi = [0.0; polys::MAX_DEGREE + 1];
        let mut jacobi_dx = [0.0; polys::MAX_DEGREE + 1];
        for (_, i, j) in cell_indices(o.cell) {
            let n = usize::from(i + 2);
            let j = usize::from(j);
            polys::jacobi_d(
                j,
                f64::from(2 * i + 5),
                2.0 * lam[c] - 1.0,
                &mut jacobi,
                &mut jacobi_dx,
            );
            let v = lam[c] * jacobi[j];
            let dv = jacobi[j] + 2.0 * lam[c] * jacobi_dx[j];
            let grad_u = legendre_gradient(dx[n], dt[n], g[a], g[b]);
            values[index] = u[n] * v;
            grads[index] = std::array::from_fn(|d| v * grad_u[d] + u[n] * dv * g[c][d]);
            index += 1;
        }
    }
    debug_assert_eq!(index, ndof);
    Ok(())
}
