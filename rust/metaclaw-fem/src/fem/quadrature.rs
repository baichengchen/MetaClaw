//! Gaussian quadrature on the reference segment, triangle and tetrahedron.

use nalgebra::{DMatrix, SymmetricEigen};

use super::{Rule1, Rule2, Rule3};
use crate::{FemError, Result, polys};

/// Largest supported polynomial exactness degree for simplex rules.
pub const MAX_RULE_DEGREE: u32 = 40;

/// Return ascending Gauss–Jacobi nodes and weights for the weight
/// `(1 - x)^alpha` on `(-1, 1)`, with `alpha >= 0`.
pub fn gauss_jacobi(n: usize, alpha: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(FemError::Invalid(
            "Gauss–Jacobi needs at least one node".into(),
        ));
    }
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(FemError::Invalid(format!(
            "invalid Gauss–Jacobi alpha {alpha}"
        )));
    }
    if n > polys::MAX_DEGREE {
        return Err(FemError::Refused(format!(
            "Gauss–Jacobi node count {n} exceeds {}",
            polys::MAX_DEGREE
        )));
    }

    // Split the power and divide before multiplying to avoid overflow when
    // the power itself exceeds f64 but the zeroth moment still fits.
    let half_power = 2.0_f64.powf(alpha / 2.0);
    let moment = half_power * (half_power / (alpha + 1.0) * 2.0);
    if !moment.is_finite() {
        return Err(FemError::Numerical(format!(
            "Gauss–Jacobi zeroth moment overflows for alpha {alpha}"
        )));
    }

    let mut jacobi = DMatrix::zeros(n, n);
    jacobi[(0, 0)] = -alpha / (alpha + 2.0);
    for i in 1..n {
        let k = i as f64;
        let s = 2.0 * k + alpha;
        jacobi[(i, i)] = -alpha * alpha / (s * (s + 2.0));
        let off_diagonal = 2.0 * k * (k + alpha) / (s * ((s - 1.0) * (s + 1.0)).sqrt());
        jacobi[(i - 1, i)] = off_diagonal;
        jacobi[(i, i - 1)] = off_diagonal;
    }

    let eigen = SymmetricEigen::try_new(jacobi, f64::EPSILON / 4.0, 1024)
        .ok_or_else(|| FemError::Numerical("Gauss–Jacobi eigensolver did not converge".into()))?;
    let mut pairs = Vec::with_capacity(n);
    let mut values = [0.0; polys::MAX_DEGREE + 1];
    let mut derivatives = [0.0; polys::MAX_DEGREE + 1];
    for (i, &node) in eigen.eigenvalues.iter().enumerate() {
        let mut x = node;
        for _ in 0..2 {
            polys::jacobi_d(n, alpha, x, &mut values, &mut derivatives);
            x -= values[n] / derivatives[n];
        }
        let weight = eigen.eigenvectors[(0, i)].powi(2) * moment;
        if !(-1.0 < x && x < 1.0 && weight.is_finite() && weight > 0.0) {
            return Err(FemError::Numerical(format!(
                "Gauss–Jacobi produced an invalid node or weight at alpha {alpha}"
            )));
        }
        pairs.push((x, weight));
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    Ok(pairs.into_iter().unzip())
}

fn point_count(degree: u32) -> Result<usize> {
    if degree > MAX_RULE_DEGREE {
        return Err(FemError::Refused(format!(
            "quadrature degree {degree} exceeds {MAX_RULE_DEGREE}"
        )));
    }
    Ok((degree / 2 + 1) as usize)
}

/// Return a segment rule in barycentric coordinates with weights summing to one.
pub fn seg_rule(degree: u32) -> Result<Rule1> {
    let (nodes, mut weights) = gauss_jacobi(point_count(degree)?, 0.0)?;
    let points = nodes
        .into_iter()
        .map(|x| {
            let l1 = (1.0 + x) / 2.0;
            [1.0 - l1, l1]
        })
        .collect();
    for weight in &mut weights {
        *weight /= 2.0;
    }
    Ok(Rule1 { points, weights })
}

/// Return a triangle rule in barycentric coordinates with weights summing to one half.
pub fn tri_rule(degree: u32) -> Result<Rule2> {
    let n = point_count(degree)?;
    let (a_nodes, a_weights) = gauss_jacobi(n, 0.0)?;
    let (b_nodes, b_weights) = gauss_jacobi(n, 1.0)?;
    let mut points = Vec::with_capacity(n * n);
    let mut weights = Vec::with_capacity(n * n);
    for (&b, &wb) in b_nodes.iter().zip(&b_weights) {
        let l2 = (1.0 + b) / 2.0;
        for (&a, &wa) in a_nodes.iter().zip(&a_weights) {
            let l1 = (1.0 + a) * (1.0 - b) / 4.0;
            points.push([1.0 - l1 - l2, l1, l2]);
            weights.push(wa * wb / 8.0);
        }
    }
    Ok(Rule2 { points, weights })
}

/// Return a tetrahedron rule in barycentric coordinates with weights summing to one sixth.
pub fn tet_rule(degree: u32) -> Result<Rule3> {
    let n = point_count(degree)?;
    let (a_nodes, a_weights) = gauss_jacobi(n, 0.0)?;
    let (b_nodes, b_weights) = gauss_jacobi(n, 1.0)?;
    let (c_nodes, c_weights) = gauss_jacobi(n, 2.0)?;
    let mut points = Vec::with_capacity(n * n * n);
    let mut weights = Vec::with_capacity(n * n * n);
    for (&c, &wc) in c_nodes.iter().zip(&c_weights) {
        let l3 = (1.0 + c) / 2.0;
        for (&b, &wb) in b_nodes.iter().zip(&b_weights) {
            let l2 = (1.0 + b) * (1.0 - c) / 4.0;
            for (&a, &wa) in a_nodes.iter().zip(&a_weights) {
                let l1 = (1.0 + a) * (1.0 - b) * (1.0 - c) / 8.0;
                points.push([1.0 - l1 - l2 - l3, l1, l2, l3]);
                weights.push(wa * wb * wc / 64.0);
            }
        }
    }
    Ok(Rule3 { points, weights })
}
