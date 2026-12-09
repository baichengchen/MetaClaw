//! Hierarchical Nédélec bases on an affine tetrahedron.

use super::h1_tet::{
    Barycentric, Orientation, Scalar, cell_modes, face_modes, for_each_cell_mode,
    for_each_face_mode, validate_orders, validate_outputs,
};
use super::{DofKind, Entity, HCurlFamily, LocalDof, TetAffine, TetOrders};
use crate::{FemError, Result};

/// Largest supported order of an H(curl) entity.
pub const MAX_HCURL_ORDER: u8 = 5;

/// Counts the H(curl) basis functions for the specified family and entity orders.
pub fn hcurl_tet_ndof(family: HCurlFamily, o: &TetOrders) -> Result<usize> {
    validate_orders(o, MAX_HCURL_ORDER, "H(curl)")?;
    if matches!(family, HCurlFamily::Ned1)
        && let Some(edge) = o.edge.iter().position(|&p| p == 0)
    {
        return Err(FemError::Invalid(format!(
            "Ned1 tetrahedron edge {edge} must have order at least 1"
        )));
    }
    let shift = order_shift(family);
    let edges: usize = o.edge.iter().map(|&p| usize::from(p + 1 - shift)).sum();
    let faces: usize = o
        .face
        .iter()
        .map(|&p| face_modes(p, 2 + shift) + face_modes(p, 2) + usize::from(p.saturating_sub(1)))
        .sum();
    let cell = cell_modes(o.cell, 3 + shift) + 2 * cell_modes(o.cell, 3) + face_modes(o.cell, 3);
    Ok(edges + faces + cell)
}

/// Lists the H(curl) degrees of freedom in evaluation order.
pub fn hcurl_tet_layout(family: HCurlFamily, o: &TetOrders) -> Result<Vec<LocalDof>> {
    let mut layout = Vec::with_capacity(hcurl_tet_ndof(family, o)?);
    visit_layout(family, o, |dof| layout.push(dof));
    Ok(layout)
}

/// Evaluates the H(curl) basis and its physical curls at barycentric coordinates `lam`.
pub fn hcurl_tet_eval(
    family: HCurlFamily,
    o: &TetOrders,
    gids: &[u32; 4],
    aff: &TetAffine,
    lam: [f64; 4],
    values: &mut [[f64; 3]],
    curls: &mut [[f64; 3]],
) -> Result<()> {
    let count = hcurl_tet_ndof(family, o)?;
    validate_outputs(count, values.len(), curls.len(), "H(curl)", "curl")?;
    let orientation = Orientation::new(gids)?;
    let point = Barycentric {
        lam,
        grad: &aff.grad_lambda,
    };
    let mut offset = 0;
    visit_layout(family, o, |dof| {
        let (value, curl) = match dof.entity {
            Entity::Edge(edge) => {
                let edge = orientation.edges[usize::from(edge)];
                if matches!(dof.kind, DofKind::Whitney) {
                    whitney(&point, edge)
                } else {
                    (point.u(dof.i, edge).grad, [0.0; 3])
                }
            }
            Entity::Face(face) => face_mode(&point, orientation.faces[usize::from(face)], dof),
            Entity::Cell => cell_mode(&point, orientation.cell, dof),
            Entity::Vertex(_) => {
                debug_assert!(false, "H(curl) layout contains a vertex");
                ([0.0; 3], [0.0; 3])
            }
        };
        values[offset] = value;
        curls[offset] = curl;
        offset += 1;
    });
    Ok(())
}

fn order_shift(family: HCurlFamily) -> u8 {
    u8::from(matches!(family, HCurlFamily::Ned1))
}

fn visit_layout(family: HCurlFamily, o: &TetOrders, mut visit: impl FnMut(LocalDof)) {
    let shift = order_shift(family);
    for (edge, &p) in o.edge.iter().enumerate() {
        let mut emit = entity_visitor(Entity::Edge(edge as u8), &mut visit);
        emit(DofKind::Whitney, 0, 0, 0, 0);
        for n in 2..=p + 1 - shift {
            emit(DofKind::Gradient, n - 1 + shift, n, 0, 0);
        }
    }
    for (face, &p) in o.face.iter().enumerate() {
        let mut emit = entity_visitor(Entity::Face(face as u8), &mut visit);
        for_each_face_mode(p, 2 + shift, |order, i, j| {
            emit(DofKind::Gradient, order, i, j, 0);
        });
        for_each_face_mode(p, 2, |order, i, j| {
            emit(DofKind::TypeTwo, order, i, j, 0);
        });
        for order in 2..=p {
            emit(DofKind::TypeThree, order, 0, order - 2, 0);
        }
    }
    let mut emit = entity_visitor(Entity::Cell, &mut visit);
    for_each_cell_mode(o.cell, 3 + shift, |order, i, j, k| {
        emit(DofKind::Gradient, order, i, j, k);
    });
    for kind in [DofKind::TypeTwo, DofKind::TypeTwoB] {
        for_each_cell_mode(o.cell, 3, |order, i, j, k| {
            emit(kind, order, i, j, k);
        });
    }
    for_each_face_mode(o.cell, 3, |order, j, k| {
        emit(DofKind::TypeThree, order, 0, j, k);
    });
}

fn entity_visitor(
    entity: Entity,
    visit: &mut impl FnMut(LocalDof),
) -> impl FnMut(DofKind, u8, u8, u8, u8) + '_ {
    let mut index = 0;
    move |kind, order, i, j, k| {
        visit(LocalDof {
            entity,
            kind,
            index,
            order,
            i,
            j,
            k,
        });
        index += 1;
    }
}

fn face_mode(
    point: &Barycentric<'_>,
    [a, b, c]: [usize; 3],
    dof: LocalDof,
) -> ([f64; 3], [f64; 3]) {
    let v = point.v(dof.i, dof.j, c);
    if matches!(dof.kind, DofKind::TypeThree) {
        return weighted_whitney(point, [a, b], v);
    }
    let u = point.u(dof.i + 2, [a, b]);
    if matches!(dof.kind, DofKind::Gradient) {
        (u.times(v).grad, [0.0; 3])
    } else {
        debug_assert!(matches!(dof.kind, DofKind::TypeTwo));
        (
            core::array::from_fn(|axis| v.value * u.grad[axis] - u.value * v.grad[axis]),
            cross(v.grad, u.grad).map(|x| 2.0 * x),
        )
    }
}

fn cell_mode(
    point: &Barycentric<'_>,
    [a, b, c, d]: [usize; 4],
    dof: LocalDof,
) -> ([f64; 3], [f64; 3]) {
    let v = point.v(dof.i, dof.j, c);
    let w = point.w(dof.i, dof.j, dof.k, d);
    if matches!(dof.kind, DofKind::TypeThree) {
        return weighted_whitney(point, [a, b], v.times(w));
    }
    let u = point.u(dof.i + 2, [a, b]);
    // These modes change the sign of one term of grad(u v w). Its curl is
    // twice the cross product of the gradients of that factor and the other two.
    let (factor, product) = match dof.kind {
        DofKind::TypeTwo => (v, u.times(w)),
        DofKind::TypeTwoB => (w, u.times(v)),
        _ => {
            debug_assert!(matches!(dof.kind, DofKind::Gradient));
            return (u.times(v).times(w).grad, [0.0; 3]);
        }
    };
    (
        core::array::from_fn(|axis| {
            factor.value * product.grad[axis] - product.value * factor.grad[axis]
        }),
        cross(factor.grad, product.grad).map(|x| 2.0 * x),
    )
}

fn whitney(point: &Barycentric<'_>, [a, b]: [usize; 2]) -> ([f64; 3], [f64; 3]) {
    let ga = point.grad[a];
    let gb = point.grad[b];
    (
        core::array::from_fn(|axis| point.lam[a] * gb[axis] - point.lam[b] * ga[axis]),
        cross(ga, gb).map(|x| 2.0 * x),
    )
}

fn weighted_whitney(
    point: &Barycentric<'_>,
    edge: [usize; 2],
    weight: Scalar,
) -> ([f64; 3], [f64; 3]) {
    let (value, curl) = whitney(point, edge);
    let correction = cross(weight.grad, value);
    (
        value.map(|x| weight.value * x),
        core::array::from_fn(|axis| weight.value * curl[axis] + correction[axis]),
    )
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
