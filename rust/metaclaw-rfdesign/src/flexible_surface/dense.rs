//! Original impedance-scaled dense solve and incident-wave normalization.
use super::{
    C, Error, Result,
    compile::Discretization,
    operator::{Coupled, EPS0, MU0},
};
use serde::Serialize;
#[derive(Serialize)]
pub struct Port {
    pub scale: C,
    pub port_voltage_v: C,
    pub port_current_a: C,
    pub s11: C,
    pub accepted_power_w: f64,
}
pub fn normalize(voltage: C, current: C, reference: f64) -> Result<Port> {
    if !voltage.finite() || !current.finite() || !reference.is_finite() || reference <= 0. {
        return Err(Error::domain(
            "Peak port requires finite phasors and positive reference",
        ));
    }
    let denominator = voltage + current * reference;
    if denominator.abs() <= 1e-14 * (voltage.abs() + reference * current.abs()).max(1e-30) {
        return Err(Error::numerical(
            "Surface source has unresolved incident power wave",
        ));
    }
    let norm = 2. * (2. * reference).sqrt();
    let scale = C(norm, 0.) / denominator;
    let v = voltage * scale;
    let i = current * scale;
    Ok(Port {
        scale,
        port_voltage_v: v,
        port_current_a: i,
        s11: (v - i * reference) / norm,
        accepted_power_w: (v * i.conj()).0 * 0.5,
    })
}
fn lu(mut a: Vec<C>, mut b: Vec<C>, cancelled: &dyn Fn() -> bool) -> Result<Vec<C>> {
    let n = b.len();
    for k in 0..n {
        if cancelled() {
            return Err(Error {
                code: "cancelled",
                message: "Surface dense elimination cancelled".into(),
            });
        }
        let pivot = (k..n)
            .max_by(|i, j| {
                let left = a[i * n + k];
                let right = a[j * n + k];
                (left.0.abs() + left.1.abs())
                    .total_cmp(&(right.0.abs() + right.1.abs()))
                    .then_with(|| j.cmp(i))
            })
            .unwrap();
        if !a[pivot * n + k].finite() || a[pivot * n + k].abs() == 0. {
            return Err(Error::numerical("Singular surface operator"));
        }
        if pivot != k {
            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
            }
            b.swap(k, pivot);
        }
        for i in k + 1..n {
            let f = a[i * n + k] / a[k * n + k];
            for j in k + 1..n {
                a[i * n + j] = a[i * n + j] - f * a[k * n + j];
            }
            b[i] = b[i] - f * b[k];
        }
    }
    for i in (0..n).rev() {
        let mut v = b[i];
        for j in i + 1..n {
            v = v - a[i * n + j] * b[j];
        }
        b[i] = v / a[i * n + i];
    }
    if b.iter().any(|v| !v.finite()) {
        return Err(Error::numerical("Nonfinite dense surface solution"));
    }
    Ok(b)
}
#[derive(Serialize)]
pub struct Solution {
    pub coefficients_c_a: Vec<C>,
    pub coefficients_d_a: Vec<C>,
    pub coefficients_m_v: Vec<C>,
    pub port: Port,
    pub input_impedance_ohm: C,
    pub true_scaled_relative_residual: f64,
    pub relative_residual_target: f64,
    pub formulation: String,
    pub scientifically_qualified: bool,
}
pub fn solve(
    d: &Discretization,
    a: &Coupled,
    target: f64,
    maximum_bytes: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<Solution> {
    if !target.is_finite() || target <= 0. || target >= 1. {
        return Err(Error::domain("Surface residual target must be in(0,1)"));
    }
    let nc = d.conductor_basis_indices.len();
    let nd = d.basis.count();
    let n = nc + 2 * nd;
    if a.count != n
        || a.values.len() != n * n
        || d.port_vector.len() != nc
        || a.values.iter().any(|v| !v.finite())
        || d.port_vector.iter().any(|v| !v.is_finite())
    {
        return Err(Error::domain(
            "Dense source and coupled operator ownership/dimensions differ",
        ));
    }
    let planned = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(32))
        .and_then(|v| v.checked_add(n * 96))
        .ok_or_else(|| Error::domain("Dense solve memory dimensions overflow"))?;
    if planned > maximum_bytes || maximum_bytes > 512 * 1024 * 1024 {
        return Err(Error::domain(
            "Dense solve exceeds declared512MiBmaximum matrix allocation",
        ));
    }
    let eta = (MU0 / EPS0).sqrt();
    let scaling: Vec<f64> = (0..n)
        .map(|i| if i >= nc + nd { eta } else { 1. })
        .collect();
    let mut matrix = a.values.clone();
    for i in 0..n {
        for j in 0..n {
            matrix[i * n + j] = matrix[i * n + j] * scaling[i] * scaling[j];
        }
    }
    let mut rhs = vec![C::ZERO; n];
    for (i, w) in d.port_vector.iter().enumerate() {
        rhs[i] = C(*w, 0.) * scaling[i];
    }
    let solution = lu(matrix, rhs, cancelled)?;
    let x: Vec<C> = solution
        .iter()
        .zip(&scaling)
        .map(|(x, s)| *x * *s)
        .collect();
    let mut error = 0.;
    let mut norm = 0.;
    for (i, &scale) in scaling.iter().enumerate() {
        let rhs = if i < nc { d.port_vector[i] } else { 0. };
        let value = a.values[i * n..(i + 1) * n]
            .iter()
            .zip(&x)
            .fold(C::ZERO, |sum, (a, x)| sum + *a * *x);
        error += ((C(rhs, 0.) - value) * scale).abs().powi(2);
        norm += (rhs * scale).powi(2);
    }
    let residual = (error / norm).sqrt();
    if !residual.is_finite() || residual > target {
        return Err(Error::numerical(format!(
            "Surface full-operator residual {residual} exceeds {target}"
        )));
    }
    normalize_coefficients(d, x, residual, target, &a.formulation)
}
/// Shared one-watt port normalization, called only after the exact residual gate.
pub fn normalize_coefficients(
    d: &Discretization,
    mut x: Vec<C>,
    residual: f64,
    target: f64,
    formulation: &str,
) -> Result<Solution> {
    let nc = d.conductor_basis_indices.len();
    let nd = d.basis.count();
    if x.len() != nc + 2 * nd
        || x.iter().any(|v| !v.finite())
        || !residual.is_finite()
        || residual < 0.
        || !target.is_finite()
        || target <= 0.
        || target >= 1.
        || residual > target
        || !["trace", "direct_sheet"].contains(&formulation)
    {
        return Err(Error::numerical(
            "Full surface residual or coefficient/formulation admission failed",
        ));
    }
    let raw = d
        .port_vector
        .iter()
        .zip(&x[..nc])
        .fold(C::ZERO, |sum, (w, x)| sum + *x * *w);
    let port = normalize(C(1., 0.), raw, 50.)?;
    if port.port_current_a.abs() < 1e-20
        || !port.accepted_power_w.is_finite()
        || port.accepted_power_w <= 0.
    {
        return Err(Error::numerical(
            "Surface port current unresolved or passive-source power nonpositive",
        ));
    }
    for v in &mut x {
        *v = *v * port.scale;
    }
    Ok(Solution {
        coefficients_c_a: x[..nc].to_vec(),
        coefficients_d_a: x[nc..nc + nd].to_vec(),
        coefficients_m_v: x[nc + nd..].to_vec(),
        input_impedance_ohm: port.port_voltage_v / port.port_current_a,
        port,
        true_scaled_relative_residual: residual,
        relative_residual_target: target,
        formulation: formulation.into(),
        scientifically_qualified: false,
    })
}
