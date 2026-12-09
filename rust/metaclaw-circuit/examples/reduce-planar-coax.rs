//! Build from geometry/source law only; independently validate with complex coth.
use metaclaw_circuit::coupling::{
    CouplingResourceLimits,
    coax::{PlanarCoaxControls, UniformCoax, reduce_planar_coax_with_limits},
};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{fs, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    if a.len() != 3 {
        return Err("usage: reduce-planar-coax REFERENCE.json PLAN.json NEW_DIRECTORY".into());
    }
    let source: Value = serde_json::from_slice(&fs::read(&a[0])?)?;
    let geometry: UniformCoax = serde_json::from_value(source["geometry"].clone())?;
    let plan: Value = serde_json::from_slice(&fs::read(&a[1])?)?;
    let controls: PlanarCoaxControls = serde_json::from_value(plan["controls"].clone())?;
    let limits: CouplingResourceLimits = plan
        .get("resource_limits")
        .map(|v| serde_json::from_value(v.clone()))
        .transpose()?
        .unwrap_or_default();
    let reduction = reduce_planar_coax_with_limits(&geometry, &controls, &limits)?;
    let prepared = reduction.model.prepare_admittance_with_limits(&limits)?;
    let mut rows = Vec::new();
    let mut max_y = 0_f64;
    let mut max_dc_y = 0_f64;
    let mut max_skin = 0_f64;
    let mut max_loss = 0_f64;
    let mut max_s = 0_f64;
    let mut max_common = 0_f64;
    let mut max_differential = 0_f64;
    let dim = [
        (
            std::f64::consts::PI * geometry.inner_radius_m.powi(2),
            std::f64::consts::TAU * geometry.inner_radius_m,
        ),
        (
            std::f64::consts::PI
                * (geometry.outer_radius_m.powi(2) - geometry.outer_bore_radius_m.powi(2)),
            std::f64::consts::TAU * geometry.outer_bore_radius_m,
        ),
    ];
    for f in plan["validation_frequencies_hz"]
        .as_array()
        .ok_or("reference frequencies")?
    {
        let f = f.as_f64().ok_or("finite reference frequency")?;
        let reference = geometry.planar_completion_response(f)?;
        let y = prepared.admittance(f)?;
        let modal = if f > 0. {
            let x = C::from(reference.propagation_per_m) * geometry.length_m / 2.;
            let z = C::from(reference.characteristic_impedance_ohm);
            let exact_common = (x.tanh() / z).re;
            let exact_differential = (C::new(1., 0.) / (x.tanh() * z)).re;
            let common = (y[0] + y[1] + y[2] + y[3]).re / 2.;
            let differential = (y[0] - y[1] - y[2] + y[3]).re / 2.;
            if [exact_common, exact_differential, common, differential]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
            {
                return Err("positive finite common/differential conductor losses required".into());
            }
            let ce = (common - exact_common).abs() / exact_common;
            let de = (differential - exact_differential).abs() / exact_differential;
            max_common = max_common.max(ce);
            max_differential = max_differential.max(de);
            json!({"reference_common_s":exact_common,"reference_differential_s":exact_differential,"model_common_s":common,"model_differential_s":differential,"common_relative":ce,"differential_relative":de})
        } else {
            Value::Null
        };
        let y_error = y
            .iter()
            .zip(&reference.admittance_s)
            .map(|(a, b)| (*a - C::from(*b)).norm())
            .fold(0_f64, f64::max);
        if f == 0. {
            max_dc_y = y_error;
        } else {
            max_y = max_y.max(y_error);
        }
        let mut skin = 0_f64;
        for (j, model) in [&reduction.inner, &reduction.outer].iter().enumerate() {
            let exact = metaclaw_circuit::coupling::coax::planar_slab_impedance(
                dim[j].0,
                dim[j].1,
                geometry.conductivity_s_m,
                f,
            )?;
            skin = skin.max((model.value(f) - exact).norm() / exact.norm());
        }
        max_skin = max_skin.max(skin);
        let mut matched = DMatrix::from_row_slice(2, 2, &y);
        for j in 0..2 {
            matched[(j, j)] += 1. / 50.;
        }
        let voltage = matched
            .lu()
            .solve(&DVector::from_vec(vec![
                C::new(2. / 50_f64.sqrt(), 0.),
                C::new(0., 0.),
            ]))
            .ok_or("matched voltage")?;
        let loss = reduction
            .model
            .port_power_with_limits(f, voltage.as_slice(), &limits)?
            .entering_w;
        let expected_loss = 1.
            - C::from(reference.scattering[0]).norm_sqr()
            - C::from(reference.scattering[2]).norm_sqr();
        let loss_error = (loss - expected_loss).abs() / expected_loss;
        max_loss = max_loss.max(loss_error);
        let actual_s = metaclaw_circuit::coupling::coax::sample_scattering(
            &y.iter().copied().map(Into::into).collect::<Vec<_>>(),
        )?;
        let relative_s = (actual_s
            .iter()
            .zip(&reference.scattering)
            .map(|(a, b)| (*a - C::from(*b)).norm_sqr())
            .sum::<f64>()
            / reference
                .scattering
                .iter()
                .map(|v| C::from(*v).norm_sqr())
                .sum::<f64>())
        .sqrt();
        max_s = max_s.max(relative_s);
        rows.push(json!({"frequency_hz":f,"absolute_y_error_s":y_error,"skin_complex_relative":skin,"reference_loss_w":expected_loss,"model_loss_w":loss,"loss_relative":loss_error,"complex_s_relative":relative_s,"modal_loss":modal}));
    }
    let tail = reduction
        .spectral_tail_bound_ohm_m
        .iter()
        .copied()
        .fold(0_f64, f64::max);
    let declared_dc = (reduction.inner.dc_ohm_m + reduction.outer.dc_ohm_m) * geometry.length_m;
    let dc_error = (declared_dc - geometry.dc_series_resistance_ohm()?).abs()
        / geometry.dc_series_resistance_ohm()?;
    let gate = |key: &str| plan["gates"][key].as_f64().expect("frozen numeric gate");
    let accepted = max_y <= gate("model_reference_absolute_y_s")
        && max_dc_y <= gate("model_dc_absolute_y_s")
        && max_skin <= gate("skin_complex_relative")
        && max_loss <= gate("model_reference_copper_loss_relative")
        && max_s <= gate("model_reference_complex_s_relative")
        && tail <= gate("spectral_tail_bound_ohm_per_m")
        && dc_error <= gate("geometric_declared_dc_relative")
        && plan["gates"]["maximum_states"]
            .as_u64()
            .is_some_and(|n| n <= 256 && reduction.model.states as u64 <= n)
        && plan["gates"].get("common_loss_relative").is_none_or(|v| {
            v.as_f64()
                .is_some_and(|g| g > 0. && g <= 0.03 && max_common <= g)
        })
        && plan["gates"]
            .get("differential_loss_relative")
            .is_none_or(|v| {
                v.as_f64()
                    .is_some_and(|g| g > 0. && g <= 0.03 && max_differential <= g)
            });
    let output = Path::new(&a[2]);
    fs::create_dir(output)?;
    fs::write(
        output.join("model.json"),
        serde_json::to_vec_pretty(&reduction)?,
    )?;
    fs::write(
        output.join("comparison.json"),
        serde_json::to_vec_pretty(
            &json!({"schema":"metaclaw.coax-planar-completion-validation/1","accepted":accepted,"physical_qualified":false,"native_coefficients_fitted":false,"states":reduction.model.states,"maximum_y_error_s":max_y,"dc_y_error_s":max_dc_y,"maximum_skin_relative":max_skin,"maximum_loss_relative":max_loss,"maximum_complex_s_relative":max_s,"maximum_tail_bound_ohm_m":tail,"declared_geometric_dc_relative_error":dc_error,"nonzero_lowband_refused":reduction.model.admit_frequencies_with_limits(&[1e6],&limits).is_err(),"explicit_resource_limits":limits,"legacy128_refused":reduction.model.validate().is_err(),"maximum_common_loss_relative":max_common,"maximum_differential_loss_relative":max_differential,"rows":rows}),
        )?,
    )?;
    println!(
        "planar completion accepted {accepted}, states {}, maxY {max_y}, DCY {max_dc_y}, skin {max_skin}, loss {max_loss}, tail {tail}",
        reduction.model.states
    );
    if !accepted {
        return Err("frozen independent planar-completion gates failed; report retained".into());
    }
    Ok(())
}
