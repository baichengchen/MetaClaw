use super::{Error, RADIUS_M, Result, numeric::*};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Mesh {
    pub(crate) material_u_m: Vec<f64>,
    pub(crate) nodes_m: Vec<[f64; 3]>,
    pub(crate) lengths_m: Vec<f64>,
    pub(crate) tangents: Vec<[f64; 3]>,
    pub(crate) source_segments: Vec<bool>,
    pub(crate) radius_m: f64,
    pub(crate) curvature_m_inv: f64,
}
/// Original ideal_wire_v1 centerline, including the finite 2 mm source interval.
pub fn build(q: f64, step: f64, radius: f64) -> Result<Mesh> {
    if ![q, step, radius].iter().all(|v| v.is_finite())
        || q.abs() > 40.
        || step <= 0.
        || step > 0.001
        || radius != RADIUS_M
    {
        return Err(Error::domain(
            "ideal_wire_v1 requires |q|<=40, 0<step<=1 mm and radius 50 um",
        ));
    }
    if step < 8. * radius {
        return Err(Error::domain(
            "Actual segment length/radius cannot reach 8 at requested step",
        ));
    }
    let landmarks = [-0.029, -0.002, -0.001, 0., 0.001, 0.002, 0.029];
    let mut u = Vec::new();
    for pair in landmarks.windows(2) {
        let n = (((pair[1] - pair[0]) / step - 1e-12).ceil()) as usize;
        let delta = (pair[1] - pair[0]) / n as f64;
        for i in 0..n {
            u.push(pair[0] + i as f64 * delta);
        }
    }
    u.push(0.029);
    let nodes: Vec<[f64; 3]> = u
        .iter()
        .map(|u| {
            let d = (u.abs() - 0.002).max(0.);
            let a = q * d;
            let x = if u.abs() <= 0.002 {
                *u
            } else {
                u.signum() * (0.002 + d * sinc(a))
            };
            [x, 0., q * d * d / 2. * sinc(a / 2.).powi(2)]
        })
        .collect();
    let delta: Vec<_> = nodes.windows(2).map(|p| sub(p[1], p[0])).collect();
    let lengths: Vec<_> = delta.iter().map(|p| norm(*p)).collect();
    if lengths.iter().any(|v| v / radius < 8.) {
        return Err(Error::domain(
            "Actual segment length/radius must be at least 8",
        ));
    }
    let tangents: Vec<[f64; 3]> = delta
        .iter()
        .zip(&lengths)
        .map(|(p, l)| p.map(|v| v / l))
        .collect();
    if q.abs() * radius > 0.01
        || tangents
            .windows(2)
            .any(|p| dot(p[0], p[1]).clamp(-1., 1.).acos() > 0.05)
    {
        return Err(Error::domain(
            "Curvature or polygon turning angle exceeds wire approximation",
        ));
    }
    if nodes.windows(2).any(|p| p[1][0] <= p[0][0]) {
        return Err(Error::domain("Wire centerline is not injective"));
    }
    for i in 0..lengths.len() {
        for j in i + 1..lengths.len() {
            if u[j] - u[i + 1] < 20. * radius - 1e-14 {
                continue;
            }
            let (a, b, c, d) = (nodes[i], nodes[i + 1], nodes[j], nodes[j + 1]);
            if [
                distance_segment(a, c, d),
                distance_segment(b, c, d),
                distance_segment(c, a, b),
                distance_segment(d, a, b),
            ]
            .iter()
            .any(|v| *v < 10. * radius)
            {
                return Err(Error::domain(
                    "Nonlocal centerline clearance is below 10 wire radii",
                ));
            }
        }
    }
    let source = u
        .windows(2)
        .map(|p| p[0] >= -0.001 - 1e-15 && p[1] <= 0.001 + 1e-15)
        .collect();
    Ok(Mesh {
        material_u_m: u,
        nodes_m: nodes,
        lengths_m: lengths,
        tangents,
        source_segments: source,
        radius_m: radius,
        curvature_m_inv: q,
    })
}
fn sinc(x: f64) -> f64 {
    if x == 0. { 1. } else { x.sin() / x }
}
pub fn source_weights(mesh: &Mesh) -> Result<Vec<f64>> {
    let mut w = vec![0.; mesh.nodes_m.len()];
    for (i, source) in mesh.source_segments.iter().enumerate() {
        if *source {
            let n = mesh.lengths_m[i] / 0.002 / 2.;
            w[i] += n;
            w[i + 1] += n;
        }
    }
    if (w.iter().sum::<f64>() - 1.).abs() > 1e-12 {
        return Err(Error::domain("Finite source does not retain 2 mm extent"));
    }
    Ok(w[1..w.len() - 1].to_vec())
}
