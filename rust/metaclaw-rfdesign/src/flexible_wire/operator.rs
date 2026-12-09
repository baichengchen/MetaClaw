use super::{EPSILON_0, Error, MU_0, Result, cancel, mesh::Mesh, numeric::*};
use serde_json::{Value, json};
use std::collections::BTreeMap;
#[derive(Clone, Copy)]
struct Pair {
    vector: [C; 4],
    charge: [C; 4],
}
fn integrate(mesh: &Mesh, i: usize, j: usize, xi: &[f64], weights: &[f64], frequency: f64) -> Pair {
    let omega = 2. * std::f64::consts::PI * frequency;
    let k = omega * (MU_0 * EPSILON_0).sqrt();
    let mut scalar = C::ZERO;
    let mut moments = [C::ZERO; 4];
    for (q, &u) in xi.iter().enumerate() {
        let test = point(mesh.nodes_m[i], mesh.nodes_m[i + 1], u);
        let left = [(1. - u) * weights[q], u * weights[q]];
        for (r, &v) in xi.iter().enumerate() {
            let src = point(mesh.nodes_m[j], mesh.nodes_m[j + 1], v);
            let d = sub(test, src);
            let distance = (dot(d, d) + mesh.radius_m * mesh.radius_m).sqrt();
            let green = C::cis(-k * distance) / (4. * std::f64::consts::PI * distance);
            scalar = scalar + green * (weights[q] * weights[r]);
            let right = [(1. - v) * weights[r], v * weights[r]];
            for a in 0..2 {
                for b in 0..2 {
                    moments[a * 2 + b] = moments[a * 2 + b] + green * (left[a] * right[b]);
                }
            }
        }
    }
    let jac = mesh.lengths_m[i] * mesh.lengths_m[j] * dot(mesh.tangents[i], mesh.tangents[j]);
    Pair {
        vector: moments.map(|v| C::J * (omega * MU_0 * jac) * v),
        charge: [1., -1., -1., 1.].map(|sign| -C::J / (omega * EPSILON_0) * scalar * sign),
    }
}
pub struct Operator {
    pub values: Vec<C>,
    pub quadrature: Value,
}
pub fn assemble(
    mesh: &Mesh,
    frequency: f64,
    rtol: f64,
    atol: f64,
    cancelled: &dyn Fn() -> bool,
) -> Result<Operator> {
    if !rtol.is_finite()
        || rtol <= 0.
        || rtol > 1e-3
        || !atol.is_finite()
        || atol <= 0.
        || atol > 1e-5
        || !frequency.is_finite()
        || frequency <= 0.
    {
        return Err(Error::domain(
            "Wire quadrature tolerances or frequency outside bounded policy",
        ));
    }
    let m = mesh.lengths_m.len();
    if m > 256 {
        return Err(Error::domain(
            "Dense wire backend admits at most 256 segments",
        ));
    }
    let (xi, weights) = gauss(8)?;
    let mut pairs = Vec::with_capacity(m * m);
    for i in 0..m {
        cancel(cancelled)?;
        for j in 0..m {
            pairs.push(integrate(mesh, i, j, &xi, &weights, frequency));
        }
    }
    let mut remaining: Vec<usize> = (0..m * m).collect();
    let mut counts = BTreeMap::new();
    let (mut maximum_difference, mut maximum_ratio) = (0.0_f64, 0.0_f64);
    let mut maximum_order = 8;
    for order in [16, 32, 64, 128, 256] {
        cancel(cancelled)?;
        let (xi, weights) = gauss(order)?;
        let mut next = Vec::new();
        let mut accepted = 0;
        for index in remaining {
            cancel(cancelled)?;
            let current = integrate(mesh, index / m, index % m, &xi, &weights, frequency);
            let previous = pairs[index];
            let mut ratio = 0.0_f64;
            let mut difference = 0.0_f64;
            for (a, b) in current
                .vector
                .iter()
                .chain(&current.charge)
                .zip(previous.vector.iter().chain(&previous.charge))
            {
                let error = (*a - *b).abs();
                ratio = ratio.max(error / (atol + rtol * a.abs().max(b.abs())));
                difference = difference.max(error);
            }
            if ratio <= 1. {
                accepted += 1;
                maximum_ratio = maximum_ratio.max(ratio);
                maximum_difference = maximum_difference.max(difference);
            } else {
                next.push(index);
            }
            pairs[index] = current;
        }
        counts.insert(order.to_string(), accepted);
        remaining = next;
        maximum_order = order;
        if remaining.is_empty() {
            break;
        }
    }
    if !remaining.is_empty() {
        return Err(Error::numerical(format!(
            "{} wire support pairs failed adaptive quadrature through order 256",
            remaining.len()
        )));
    }
    let mut full = vec![C::ZERO; (m + 1) * (m + 1)];
    // Original np.add.at ordering: each of the four local basis blocks first.
    for a in 0..2 {
        for b in 0..2 {
            for (pair, p) in pairs.iter().enumerate() {
                let (i, j) = (pair / m, pair % m);
                let offset = (i + a) * (m + 1) + j + b;
                full[offset] = full[offset] + (p.vector[a * 2 + b] + p.charge[a * 2 + b]);
            }
        }
    }
    let n = m - 1;
    let values: Vec<C> = (1..m)
        .flat_map(|i| (1..m).map(|j| full[i * (m + 1) + j]).collect::<Vec<_>>())
        .collect();
    let mut numerator = 0.;
    let mut denominator = 0.;
    for i in 0..n {
        for j in 0..n {
            numerator += (values[i * n + j] - values[j * n + i]).abs().powi(2);
            denominator += values[i * n + j].abs().powi(2);
        }
    }
    Ok(Operator {
        values,
        quadrature: json!({"policy":"independent_tensor_gauss_8_16_32_64_128_256","quadrature_rtol":rtol,"quadrature_atol_ohm":atol,"pair_count":m*m,"unresolved_pairs":0,"pairs_accepted_at_order":counts,"max_accepted_pair_difference_ohm":maximum_difference,"max_accepted_error_over_tolerance":maximum_ratio,"operator_bytes":n*n*16,"reciprocity_relative_error":(numerator/denominator).sqrt(),"implementation":"bounded_pair_stream","maximum_order":maximum_order,"pair_storage_bytes":pairs.len()*std::mem::size_of::<Pair>()}),
    })
}
