//! Complete original port/field/power projection from an admitted solution.
//! Power balance is reported separately from mesh/material qualification.
use super::{C, Error, Result, Vec3, compile::Discretization, dense::Solution, fields};
use serde::Serialize;
use serde_json::{Value, json};
#[derive(Serialize)]
pub struct Power {
    pub power_balance_relative: f64,
    pub power_balance_pass: bool,
    pub power_balance_absolute_w: f64,
    pub dielectric_interior_flux_w: Option<f64>,
    pub physical_dielectric_absorption_w: f64,
}
fn admitted(d: &Discretization, s: &Solution) -> Result<()> {
    if !["trace", "direct_sheet"].contains(&s.formulation.as_str())
        || s.coefficients_c_a.len() != d.conductor_basis_indices.len()
        || s.coefficients_d_a.len() != d.basis.count()
        || s.coefficients_m_v.len() != d.basis.count()
        || s.coefficients_c_a
            .iter()
            .chain(&s.coefficients_d_a)
            .chain(&s.coefficients_m_v)
            .any(|v| !v.finite())
        || !s.true_scaled_relative_residual.is_finite()
        || !s.relative_residual_target.is_finite()
        || !(0.0..1.0).contains(&s.relative_residual_target)
        || s.relative_residual_target == 0.
        || s.true_scaled_relative_residual < 0.
        || s.true_scaled_relative_residual > s.relative_residual_target
        || !s.port.port_current_a.finite()
        || !s.port.port_voltage_v.finite()
        || !s.port.scale.finite()
        || !s.port.s11.finite()
        || !s.input_impedance_ohm.finite()
        || s.port.port_current_a.abs() < 1e-20
        || !s.port.accepted_power_w.is_finite()
        || s.port.accepted_power_w <= 0.
    {
        return Err(Error::domain(
            "Surface response is not a finite, residual-admitted passive solution of this RWG space",
        ));
    }
    Ok(())
}
pub fn power(d: &Discretization, s: &Solution, radiated: f64) -> Result<Power> {
    admitted(d, s)?;
    if !radiated.is_finite() || radiated < 0. {
        return Err(Error::numerical(
            "Radiation power must be finite and nonnegative",
        ));
    }
    let flux = if s.formulation == "trace" {
        let mut value = C::ZERO;
        for ((&row, &column), &entry) in d
            .overlap
            .rows
            .iter()
            .zip(&d.overlap.columns)
            .zip(&d.overlap.data)
        {
            value = value + s.coefficients_d_a[row].conj() * s.coefficients_m_v[column] * entry;
        }
        if !value.finite() {
            return Err(Error::numerical("Nonfinite dielectric trace flux"));
        }
        Some(value.0 * 0.5)
    } else {
        None
    };
    let absolute = s.port.accepted_power_w - radiated;
    let defect = absolute.abs() / s.port.accepted_power_w;
    Ok(Power {
        power_balance_relative: defect,
        power_balance_pass: defect <= 0.01,
        power_balance_absolute_w: absolute,
        dielectric_interior_flux_w: flux,
        physical_dielectric_absorption_w: 0.,
    })
}
#[derive(Serialize)]
pub struct Output {
    pub points_m: Vec<Vec3>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fields: Option<fields::Fields>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub classification: Option<fields::Classification>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pattern: Option<fields::Pattern>,
    pub diagnostics: Value,
}
#[derive(Clone, Copy)]
pub struct Config {
    pub frequency_hz: f64,
    pub epsilon_r: f64,
    pub quadrature_order: usize,
    pub angular_order: usize,
    pub port_only: bool,
}
pub fn evaluate(
    d: &Discretization,
    s: &Solution,
    points: Option<&[Vec3]>,
    config: Config,
    cancel: &dyn Fn() -> bool,
) -> Result<Output> {
    admitted(d, s)?;
    if !config.frequency_hz.is_finite()
        || config.frequency_hz <= 0.
        || !config.epsilon_r.is_finite()
        || config.epsilon_r < 1.
        || !(2..=32).contains(&config.quadrature_order)
        || !(2..=64).contains(&config.angular_order)
        || config.port_only && points.is_some()
    {
        return Err(Error::domain(
            "Original lossless surface postprocessing requires valid frequency/orders; port-only forbids observations",
        ));
    }
    let mut diagnostics = json!({"status":"computed_unqualified","scientifically_qualified":false,
        "normalization_real":s.port.scale.0,"normalization_imag":s.port.scale.1,
        "true_scaled_relative_residual":s.true_scaled_relative_residual,
        "relative_residual_target":s.relative_residual_target,"incident_power_w":1.,
        "phasor_time_convention":"exp(+jwt)","phasor_amplitude_convention":"peak",
        "formulation":if s.formulation=="trace" {"contacted_efie_pmchwt_unit_flux_rwg_v1"}else{"contacted_direct_sheet_correction_efie_pmchwt_unit_flux_rwg_v2"},
        "interface_coefficient_semantics":if s.formulation=="trace"{"interior_equivalence_traces"}else{"correction_currents_relative_to_direct_physical_sheet"},
        "exterior_source_ownership":"Jc+Jd, +Md",
        "interior_source_ownership":if s.formulation=="trace"{"-Jd, -Md"}else{"Jc-Jd, -Md"},
        "qualification_limits":["per-state mesh and quadrature refinement must be supplied separately","ideal numerical laminate; no measured-material or hardware claim"]});
    if cancel() {
        return Err(Error {
            code: "cancelled",
            message: "Surface postprocessing cancelled".into(),
        });
    }
    if config.port_only {
        diagnostics["postprocessing"] = json!("port_only");
        diagnostics["fields_computed"] = json!(false);
        diagnostics["radiation_computed"] = json!(false);
        return Ok(Output {
            points_m: vec![],
            fields: None,
            classification: None,
            pattern: None,
            diagnostics,
        });
    }
    let mut electric = s.coefficients_d_a.clone();
    for (&index, &c) in d.conductor_basis_indices.iter().zip(&s.coefficients_c_a) {
        electric[index] = electric[index] + c;
    }
    let pattern = fields::pattern(
        &d.basis,
        &electric,
        &s.coefficients_m_v,
        config.frequency_hz,
        config.angular_order,
        config.quadrature_order,
        cancel,
    )?;
    let power = power(d, s, pattern.radiated_power_w)?;
    diagnostics.as_object_mut().unwrap().extend(
        serde_json::to_value(power)
            .map_err(|e| Error::numerical(e.to_string()))?
            .as_object()
            .unwrap()
            .clone(),
    );
    let points = points.unwrap_or(&[]);
    let classification = fields::classify(&d.basis, points, 1e-9, true, cancel)?;
    let values = fields::evaluate(
        &d.basis,
        &electric,
        &s.coefficients_m_v,
        points,
        config.frequency_hz,
        C(1., 0.),
        config.quadrature_order,
        Some(&classification.valid),
        cancel,
    )?;
    diagnostics["observation_reason"] = json!(classification.reasons);
    diagnostics["valid_observation_count"] =
        json!(classification.valid.iter().filter(|v| **v).count());
    diagnostics["fields_computed"] = json!(true);
    diagnostics["radiation_computed"] = json!(true);
    Ok(Output {
        points_m: points.to_vec(),
        fields: Some(values),
        classification: Some(classification),
        pattern: Some(pattern),
        diagnostics,
    })
}
