//! Original reduced-radius axial-wire EFIE. This is an approximate model;
//! execution does not establish independent qualification or finite-cylinder accuracy.
pub mod fields;
pub mod mesh;
mod numeric;
pub mod operator;
pub mod qualification;
pub mod sweep;
pub use numeric::C;
pub use numeric::gauss as gauss_rule;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Instant;
pub const EPSILON_0: f64 = 8.8541878128e-12;
pub const MU_0: f64 = 1.25663706212e-6;
pub const FREQUENCY_HZ: f64 = 2.4e9;
pub const RADIUS_M: f64 = 5e-5;
#[derive(Clone, Debug, Serialize)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
}
impl Error {
    fn domain(message: impl Into<String>) -> Self {
        Self {
            code: "wire_domain",
            message: message.into(),
        }
    }
    fn numerical(message: impl Into<String>) -> Self {
        Self {
            code: "wire_numerical",
            message: message.into(),
        }
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
fn cancel(cancelled: &dyn Fn() -> bool) -> Result<()> {
    if cancelled() {
        Err(Error {
            code: "cancelled",
            message: "Wire solve cancelled".into(),
        })
    } else {
        Ok(())
    }
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub curvature_m_inv: f64,
    pub max_step_m: f64,
    pub frequency_hz: f64,
    pub radius_m: f64,
    pub field_clearance_radii: f64,
    pub quadrature_rtol: f64,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            curvature_m_inv: 0.,
            max_step_m: 0.0005,
            frequency_hz: FREQUENCY_HZ,
            radius_m: RADIUS_M,
            field_clearance_radii: 5.,
            quadrature_rtol: 1e-6,
        }
    }
}
/// Complete original numerical output. Explicit complex pairs are an adapter
/// format, not the installed frame/job protocol; worker integration is separate.
pub fn solve(config: &Config, points: &[[f64; 3]], cancelled: &dyn Fn() -> bool) -> Result<Value> {
    cancel(cancelled)?;
    if config.frequency_hz != FREQUENCY_HZ {
        return Err(Error::domain("ideal_wire_v1 is fixed at 2.400 GHz"));
    }
    if !config.field_clearance_radii.is_finite()
        || config.field_clearance_radii < 5.
        || points.len() > 200000
        || points.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(Error::domain(
            "Observation points or field clearance exceed bounded policy",
        ));
    }
    let start = Instant::now();
    let mesh = mesh::build(config.curvature_m_inv, config.max_step_m, config.radius_m)?;
    let weights = mesh::source_weights(&mesh)?;
    let geometry = start.elapsed().as_secs_f64();
    let operator = operator::assemble(
        &mesh,
        config.frequency_hz,
        config.quadrature_rtol,
        1e-8,
        cancelled,
    )?;
    let assembly = start.elapsed().as_secs_f64();
    let mut coeff = numeric::solve(&operator.values, &weights, cancelled)?;
    let n = coeff.len();
    let residual = (operator
        .values
        .chunks(n)
        .zip(&weights)
        .map(|(row, w)| {
            let result = row
                .iter()
                .zip(&coeff)
                .fold(C::ZERO, |sum, (a, b)| sum + *a * *b);
            (result - C(*w, 0.)).abs().powi(2)
        })
        .sum::<f64>()
        / weights.iter().map(|w| w * w).sum::<f64>())
    .sqrt();
    if !residual.is_finite() || residual > 1e-8 {
        return Err(Error::numerical(
            "Wire linear solve failed actual-operator residual",
        ));
    }
    let current = weights
        .iter()
        .zip(&coeff)
        .fold(C::ZERO, |sum, (w, c)| sum + *c * *w);
    let incident = (C(1., 0.) + current * 50.) / 20.;
    if !incident.finite() || incident.abs() <= 1e-12 * (1. + 50. * current.abs()) / 20. {
        return Err(Error::numerical("Unresolved incident-wave normalization"));
    }
    let scale = C(1., 0.) / incident;
    for v in &mut coeff {
        *v = *v * scale;
    }
    let voltage = scale;
    let current = current * scale;
    let s11 = (voltage - current * 50.) / (voltage + current * 50.);
    let accepted = (voltage * current.conj()).0 * 0.5;
    let mut nodal = vec![C::ZERO];
    nodal.extend_from_slice(&coeff);
    nodal.push(C::ZERO);
    let charge: Vec<C> = nodal
        .windows(2)
        .zip(&mesh.lengths_m)
        .map(|(p, l)| {
            -(p[1] - p[0]) / (C::J * (2. * std::f64::consts::PI * config.frequency_hz * l))
        })
        .collect();
    let normalized = start.elapsed().as_secs_f64();
    let fields = fields::evaluate(
        &mesh,
        &coeff,
        points,
        config.frequency_hz,
        config.field_clearance_radii,
        24,
        cancelled,
    )?;
    let radiation = fields::radiation(&mesh, &coeff, config.frequency_hz, cancelled)?;
    let total = start.elapsed().as_secs_f64();
    let balance = if accepted != 0. {
        (radiation.data.radiated_power_w - accepted).abs() / accepted.abs()
    } else {
        f64::INFINITY
    };
    if !balance.is_finite() || !s11.finite() || !(voltage / current).finite() {
        return Err(Error::numerical("Nonfinite wire port or power balance"));
    }
    let diagnostics = json!({"actual_operator_relative_residual":residual,"quadrature":operator.quadrature,"unknown_count":n,"segment_count":mesh.lengths_m.len(),"minimum_segment_length_over_radius":mesh.lengths_m.iter().copied().fold(f64::INFINITY,f64::min)/mesh.radius_m,"field_clearance_radii":config.field_clearance_radii,"power_balance_relative_error":balance,"angular_refinement_relative_error":radiation.angular_refinement_relative_error,"passive_port":accepted>=0. && s11.abs()<=1.+1e-10,"independent_qualification":"NOT_ESTABLISHED_BY_THIS_SOLVE","approximation":"axial reduced-radius wire; centerline exterior fields; no dielectric"});
    let mut output = json!({"backend_id":"flex_wire_mom_v1","model_id":"ideal_wire_v1","kernel_id":"reduced_radius_axial_v1","phasor_convention":"exp(+j*omega*t)","normalization":"peak_phasors_incident_wave_positive_real_1_sqrt_W","frequency_hz":config.frequency_hz,"curvature_m_inv":config.curvature_m_inv,"radius_m":mesh.radius_m,"max_step_m":config.max_step_m,"nodes_m":mesh.nodes_m,"material_u_m":mesh.material_u_m,"segments":(0..mesh.lengths_m.len()).map(|i|[i,i+1]).collect::<Vec<_>>(),"source_segments":mesh.source_segments,"segment_lengths_m":mesh.lengths_m});
    let solved = json!({"current_coefficients_a":coeff,"nodal_current_a":nodal,"segment_charge_c_per_m":charge,"source_weights":weights,"voltage_peak_v":voltage,"current_peak_a":current,"impedance_ohm":voltage/current,"s11":s11,"accepted_power_w":accepted,"incident_power_w":1.,"radiated_power_w":radiation.data.radiated_power_w,"far_field_data":radiation.data});
    let observed = json!({"points_m":points,"e_v_per_m":fields.e_v_per_m,"h_a_per_m":fields.h_a_per_m,"valid":fields.valid,"exclusion_code":fields.exclusion_code,"exclusion_meanings":{"0":"valid","1":"within_wire_or_source_clearance"},"diagnostics":diagnostics,"timings_s":{"geometry":geometry,"assembly":assembly-geometry,"solve_normalization":normalized-assembly,"fields_radiation":total-normalized,"total":total}});
    output
        .as_object_mut()
        .unwrap()
        .extend(solved.as_object().unwrap().clone());
    output
        .as_object_mut()
        .unwrap()
        .extend(observed.as_object().unwrap().clone());
    Ok(output)
}
