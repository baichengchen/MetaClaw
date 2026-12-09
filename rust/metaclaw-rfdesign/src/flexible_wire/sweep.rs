//! Original port-only frequency entrypoint. Fixed-frequency field solve stays unchanged.
use super::{C, Error, Result, cancel, mesh, numeric, operator};
use serde_json::{Value, json};
use std::time::Instant;

pub const MIN_HZ: f64 = 1e9;
pub const MAX_HZ: f64 = 4e9;
pub fn policy() -> Value {
    json!({"policy_id":"fixed_geometry_fresh_frequency_ports_v1","backend_id":"flex_wire_mom_v1","geometry_model_id":"ideal_wire_v1","model":"wire","parameters":{"max_step_m":0.0005,"radius_m":0.00005,"quadrature_rtol":1e-6,"quadrature_atol_ohm":1e-8},"true_residual_limit":1e-8,"reference_ohm":50.0,"postprocessing":"port_only","phasor_convention":"peak_exp(+j*omega*t)","incident_power_w":1.0,"scientifically_qualified":false,"qualification_scope":"computed_frequency_samples_no_broadband_qualification","kernel_id":"reduced_radius_axial_v1"})
}
/// Fresh original Galerkin operator at one frequency. No fields or radiation are collected.
pub fn solve_port(
    curvature_m_inv: f64,
    frequency_hz: f64,
    cancelled: &dyn Fn() -> bool,
) -> Result<Value> {
    if !frequency_hz.is_finite() || !(MIN_HZ..=MAX_HZ).contains(&frequency_hz) {
        return Err(Error::domain(
            "wire sweep frequency must be within 1 to 4 GHz",
        ));
    }
    cancel(cancelled)?;
    let started = Instant::now();
    let mesh = mesh::build(curvature_m_inv, 0.0005, 0.00005)?;
    let weights = mesh::source_weights(&mesh)?;
    let prepared = started.elapsed().as_secs_f64();
    let operator = operator::assemble(&mesh, frequency_hz, 1e-6, 1e-8, cancelled)?;
    let assembled = started.elapsed().as_secs_f64();
    let coefficients = numeric::solve(&operator.values, &weights, cancelled)?;
    let n = coefficients.len();
    let residual = (operator
        .values
        .chunks(n)
        .zip(&weights)
        .map(|(row, w)| {
            (row.iter()
                .zip(&coefficients)
                .fold(C::ZERO, |sum, (a, b)| sum + *a * *b)
                - C(*w, 0.))
            .abs()
            .powi(2)
        })
        .sum::<f64>()
        / weights.iter().map(|w| w * w).sum::<f64>())
    .sqrt();
    if coefficients.iter().any(|v| !v.finite()) || !residual.is_finite() || residual > 1e-8 {
        return Err(Error::numerical(
            "wire frequency sample failed its actual-operator residual",
        ));
    }
    let current = weights
        .iter()
        .zip(&coefficients)
        .fold(C::ZERO, |sum, (w, c)| sum + *c * *w);
    let incident = (C(1., 0.) + current * 50.) / 20.;
    if !incident.finite() || incident.abs() <= 1e-12 * (1. + 50. * current.abs()) / 20. {
        return Err(Error::numerical("Unresolved incident-wave normalization"));
    }
    let voltage = C(1., 0.) / incident;
    let current = current * voltage;
    let s11 = (voltage - current * 50.) / (voltage + current * 50.);
    let accepted = 0.5 * (voltage * current.conj()).0;
    if current.abs() < 1e-20
        || !accepted.is_finite()
        || accepted <= 0.
        || !s11.finite()
        || !(voltage / current).finite()
    {
        return Err(Error::numerical(
            "wire frequency sample has an unresolved or nonpassive port",
        ));
    }
    cancel(cancelled)?;
    let ended = started.elapsed().as_secs_f64();
    Ok(
        json!({"voltage_v":voltage,"current_a":current,"z_in_ohm":voltage/current,"s11":s11,"accepted_power_w":accepted,"true_relative_residual":residual,"diagnostics":{"frequency_hz":frequency_hz,"curvature_m_inv":curvature_m_inv,"unknowns":n,"quadrature":operator.quadrature,"postprocessing":"port_only","fields_computed":false,"radiation_computed":false,"maximum_segment_m":mesh.lengths_m.iter().copied().fold(0.,f64::max),"assembly_s":assembled-prepared,"linear_solve_s":ended-assembled,"total_s":ended}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_outside_original_frequency_domain_and_cancel_before_work() {
        for f in [f64::NAN, f64::INFINITY, 0., MIN_HZ - 1., MAX_HZ + 1.] {
            assert!(solve_port(0., f, &|| false).is_err());
        }
        assert_eq!(
            solve_port(0., MIN_HZ, &|| true).unwrap_err().code,
            "cancelled"
        );
        assert!(
            super::super::solve(
                &super::super::Config {
                    frequency_hz: MIN_HZ,
                    ..Default::default()
                },
                &[],
                &|| false
            )
            .is_err()
        );
        assert_eq!(policy()["scientifically_qualified"], false);
    }
}
