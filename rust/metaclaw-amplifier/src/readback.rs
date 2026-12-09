//! Complete original circuit readback. Execution identity is supplied only by
//! the process owner after explicit exit and artifact admission.
use crate::{Result, analysis, deck, raw::Raw, source, transient};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
pub fn calculate(
    project: &Value,
    op: &Raw,
    ac1: &Raw,
    ac2: &Raw,
    refined: bool,
    mut read_transient: impl FnMut(usize) -> Result<Raw>,
) -> Result<Value> {
    source::validate_project(project)?;
    let dc = analysis::dc(op)?;
    let mut signal = analysis::small_signal(ac1, ac2, project)?;
    let mut violations = vec![];
    let nonlinear = if project["analysis"]["kind"] == "nonlinear" {
        let powers = deck::powers(project)?;
        let points = powers
            .iter()
            .enumerate()
            .map(|(i, p)| transient::summarize(&read_transient(i)?, project, *p))
            .collect::<Result<Vec<_>>>()?;
        let gain: Vec<_> = points
            .iter()
            .map(|p| p["transducer_gain_dB"].as_f64())
            .collect();
        let valid = points.iter().all(|p| p["performance_valid"] == true);
        let mut crossing = None;
        if let Some(base) = gain[0].filter(|_| valid) {
            for j in 1..points.len() {
                if let (Some(prior), Some(current)) = (gain[j - 1], gain[j])
                    && prior > base - 1.
                    && base - 1. >= current
                {
                    crossing = Some(
                        powers[j - 1]
                            + (powers[j] - powers[j - 1]) * (prior - base + 1.) / (prior - current),
                    );
                    break;
                }
            }
        }
        let carrier = analysis::series(ac1, "v(rf_out)")?
            .get(50)
            .ok_or("Missing original 101-point carrier")?;
        let expected = carrier * C::new(0., -deck::source_peak(powers[0]) / 2f64.sqrt());
        let first = &points[0]["port_voltages_rms_V"][1];
        let actual = C::new(first["re"].as_f64().unwrap(), first["im"].as_f64().unwrap());
        let enabled = project["source"]["enabled"] == true;
        let low = enabled.then(|| (actual - expected).norm() / expected.norm().max(1e-12));
        for point in &points {
            violations.extend(
                point["model_limit_violations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .cloned(),
            );
        }
        let status = if !valid {
            "Not evaluated: sweep contains model-limit or settling failures"
        } else if crossing.is_some() {
            "crossing_interpolated"
        } else {
            "not reached in the simulated valid range"
        };
        json!({"method":"Native ngspice VBIC nonlinear transient","points":points,"harmonic_orders":[1,2,3,4,5],
            "passive_model_harmonic_coverage":"Native lumped RLC; no finite-band EM extrapolation",
            "carrier_frequency_Hz":project["analysis"]["frequency_Hz"],"cycles":if refined{1024}else{512},
            "maximum_step_s":1./project["analysis"]["frequency_Hz"].as_f64().unwrap()/if refined{128.}else{64.},
            "p1dB_available_dBm":crossing,"p1dB_status":status,"low_drive_ac_relative_complex_error":low,
            "low_drive_ac_comparison_applies":powers[0]==-50. && enabled})
    } else {
        violations.extend(
            dc["devices"][0]["model_limit_violations"]
                .as_array()
                .unwrap()
                .iter()
                .cloned(),
        );
        violations.extend(
            analysis::linearized_limits(&dc, &mut signal)?
                .into_iter()
                .map(Value::String),
        );
        Value::Null
    };
    violations.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    violations.dedup();
    let mut validation = json!({"model_limits_passed":violations.is_empty(),"model_limit_violations":violations,
        "convergence_checked":false,"independent_physical_validation":false});
    if !nonlinear.is_null() {
        validation["settling_passed"] = json!(
            nonlinear["points"]
                .as_array()
                .unwrap()
                .iter()
                .all(|p| p["settling_passed"] == true)
        );
    }
    Ok(
        json!({"dc":dc,"small_signal":signal,"nonlinear":nonlinear,"validation":validation,
        "coverage":{"electrical_basis":"pdk_compact_and_source_ideal_passives","passive_em":"not_extracted",
        "fields":"unavailable","physical_representation":"imported_core_only"}}),
    )
}
