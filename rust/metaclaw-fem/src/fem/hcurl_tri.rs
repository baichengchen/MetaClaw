//! Hierarchical Nédélec bases on an affine triangle.

use super::{DofKind, Entity, HCurlFamily, LocalDof, TriAffine, TriOrders};
use crate::mesh::TRI_EDGES;
use crate::polys::{MAX_DEGREE, jacobi_d, scaled_integrated_legendre_d};
use crate::{FemError, Point2, Result};

const MAX_ORDER: u8 = 5;
type Polynomial = [f64; MAX_DEGREE + 1];

fn edge_degree(family: HCurlFamily, order: u8) -> u8 {
    order + u8::from(family == HCurlFamily::Ned2)
}

fn cell_mode_indices(order: u8, minimum: u8) -> impl Iterator<Item = (u8, u8, u8)> {
    (minimum..=order).flat_map(move |degree| {
        let total = degree - minimum;
        (0..=total).map(move |i| (i, total - i, degree))
    })
}

fn cell_modes(family: HCurlFamily, order: u8) -> impl Iterator<Item = (DofKind, u8, u8, u8)> {
    let gradient_minimum = match family {
        HCurlFamily::Ned2 => 2,
        HCurlFamily::Ned1 => 3,
    };
    cell_mode_indices(order, gradient_minimum)
        .map(|(i, j, degree)| (DofKind::Gradient, i, j, degree))
        .chain(cell_mode_indices(order, 2).map(|(i, j, degree)| (DofKind::TypeTwo, i, j, degree)))
        .chain((2..=order).map(|degree| (DofKind::TypeThree, 0, degree - 2, degree)))
}

/// Returns the number of H(curl) basis functions at the given entity orders.
pub fn hcurl_tri_ndof(family: HCurlFamily, o: &TriOrders) -> Result<usize> {
    if o.cell > MAX_ORDER || o.edge.iter().any(|&order| order > MAX_ORDER) {
        return Err(FemError::Refused(format!(
            "triangle H(curl) orders must be at most {MAX_ORDER}"
        )));
    }
    if family == HCurlFamily::Ned1 && o.edge.contains(&0) {
        return Err(FemError::Invalid(
            "Ned1 triangle edge orders must be positive".into(),
        ));
    }
    let edges: usize = o
        .edge
        .iter()
        .map(|&order| usize::from(edge_degree(family, order)))
        .sum();
    let order = usize::from(o.cell);
    let cell = match family {
        HCurlFamily::Ned2 => (order * order).saturating_sub(1),
        HCurlFamily::Ned1 => order * order.saturating_sub(1),
    };
    Ok(edges + cell)
}

/// Describes the basis functions in edge order followed by cell order.
pub fn hcurl_tri_layout(family: HCurlFamily, o: &TriOrders) -> Result<Vec<LocalDof>> {
    let mut layout = Vec::with_capacity(hcurl_tri_ndof(family, o)?);
    for (edge, &order) in o.edge.iter().enumerate() {
        let entity = Entity::Edge(edge as u8);
        layout.push(LocalDof {
            entity,
            kind: DofKind::Whitney,
            index: 0,
            order: 0,
            i: 0,
            j: 0,
            k: 0,
        });
        for n in 2..=edge_degree(family, order) {
            layout.push(LocalDof {
                entity,
                kind: DofKind::Gradient,
                index: u16::from(n - 1),
                order: n - u8::from(family == HCurlFamily::Ned2),
                i: n,
                j: 0,
                k: 0,
            });
        }
    }
    for (index, (kind, i, j, order)) in cell_modes(family, o.cell).enumerate() {
        layout.push(LocalDof {
            entity: Entity::Cell,
            kind,
            index: index as u16,
            order,
            i,
            j,
            k: 0,
        });
    }
    Ok(layout)
}

fn combine(s: f64, a: Point2, t: f64, b: Point2) -> Point2 {
    [s * a[0] + t * b[0], s * a[1] + t * b[1]]
}

fn cross(a: Point2, b: Point2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

struct EdgePoint {
    la: f64,
    lb: f64,
    ga: Point2,
    gb: Point2,
}

impl EdgePoint {
    fn new(a: usize, b: usize, lam: [f64; 3], grads: &[Point2; 3]) -> Self {
        Self {
            la: lam[a],
            lb: lam[b],
            ga: grads[a],
            gb: grads[b],
        }
    }

    fn whitney(&self) -> (Point2, f64) {
        (
            combine(self.la, self.gb, -self.lb, self.ga),
            2.0 * cross(self.ga, self.gb),
        )
    }

    fn integrated_legendre(&self, degree: u8) -> (Polynomial, [Point2; MAX_DEGREE + 1]) {
        let (mut values, mut dx, mut dt) = (
            [0.0; MAX_DEGREE + 1],
            [0.0; MAX_DEGREE + 1],
            [0.0; MAX_DEGREE + 1],
        );
        scaled_integrated_legendre_d(
            usize::from(degree),
            self.lb - self.la,
            self.la + self.lb,
            &mut values,
            &mut dx,
            &mut dt,
        );
        let diff = combine(1.0, self.gb, -1.0, self.ga);
        let sum = combine(1.0, self.ga, 1.0, self.gb);
        let mut grads = [[0.0; 2]; MAX_DEGREE + 1];
        for n in 2..=usize::from(degree) {
            grads[n] = combine(dx[n], diff, dt[n], sum);
        }
        (values, grads)
    }
}

/// Evaluates the oriented basis and its physical scalar curls into the output slices.
pub fn hcurl_tri_eval(
    family: HCurlFamily,
    o: &TriOrders,
    gids: &[u32; 3],
    aff: &TriAffine,
    lam: [f64; 3],
    values: &mut [Point2],
    curls: &mut [f64],
) -> Result<()> {
    let count = hcurl_tri_ndof(family, o)?;
    if values.len() < count || curls.len() < count {
        return Err(FemError::Invalid(format!(
            "triangle H(curl) evaluation requires at least {count} values and curls"
        )));
    }
    let mut vertices = [0, 1, 2];
    vertices.sort_unstable_by_key(|&vertex| gids[vertex]);
    let [a, b, c] = vertices;
    if gids[a] == gids[b] || gids[b] == gids[c] {
        return Err(FemError::Invalid("duplicate triangle vertex ids".into()));
    }

    let grads = &aff.grad_lambda;
    let mut cursor = 0;
    for ([mut a, mut b], &order) in TRI_EDGES.into_iter().zip(&o.edge) {
        if gids[a] > gids[b] {
            std::mem::swap(&mut a, &mut b);
        }
        let edge = EdgePoint::new(a, b, lam, grads);
        (values[cursor], curls[cursor]) = edge.whitney();
        cursor += 1;
        let degree = edge_degree(family, order);
        if degree >= 2 {
            let (_, edge_grads) = edge.integrated_legendre(degree);
            let edge_grads = &edge_grads[2..=usize::from(degree)];
            let end = cursor + edge_grads.len();
            values[cursor..end].copy_from_slice(edge_grads);
            curls[cursor..end].fill(0.0);
            cursor = end;
        }
    }
    if o.cell < 2 {
        return Ok(());
    }

    let cell_edge = EdgePoint::new(a, b, lam, grads);
    let (u, grad_u) = cell_edge.integrated_legendre(o.cell);
    let (whitney, whitney_curl) = cell_edge.whitney();
    let mut jacobi = [([0.0; MAX_DEGREE + 1], [0.0; MAX_DEGREE + 1]); (MAX_ORDER - 1) as usize];
    for (i, (row, derivative)) in jacobi.iter_mut().take(usize::from(o.cell - 1)).enumerate() {
        jacobi_d(
            usize::from(o.cell - 2) - i,
            (2 * i + 5) as f64,
            2.0 * lam[c] - 1.0,
            row,
            derivative,
        );
    }
    for (kind, i, j, _) in cell_modes(family, o.cell) {
        let (i, j) = (usize::from(i), usize::from(j));
        let polynomial = jacobi[i].0[j];
        let slope = polynomial + 2.0 * lam[c] * jacobi[i].1[j];
        let v = lam[c] * polynomial;
        let grad_v = [slope * grads[c][0], slope * grads[c][1]];
        let u = u[i + 2];
        let grad_u = grad_u[i + 2];
        (values[cursor], curls[cursor]) = match kind {
            DofKind::Gradient => (combine(v, grad_u, u, grad_v), 0.0),
            DofKind::TypeTwo => (combine(v, grad_u, -u, grad_v), 2.0 * cross(grad_v, grad_u)),
            DofKind::TypeThree => (
                [v * whitney[0], v * whitney[1]],
                cross(grad_v, whitney) + v * whitney_curl,
            ),
            _ => unreachable!(),
        };
        cursor += 1;
    }
    debug_assert_eq!(cursor, count);
    Ok(())
}
