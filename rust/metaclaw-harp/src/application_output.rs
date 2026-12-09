//! RF extraction for the general antenna scene contract. No absolute incident
//! floor is borrowed from the separately qualified copper benchmark.
use crate::observe::Complex64 as C;

#[derive(Debug)]
pub struct Rf {
    pub s11: C,
    pub zin: C,
    pub source_law_relative_residual: f64,
}

fn finite(v: C) -> bool {
    v.re.is_finite() && v.im.is_finite()
}
pub fn divide(a: C, b: C) -> Result<C, &'static str> {
    let scale = b.re.abs().max(b.im.abs());
    if !finite(a) || !finite(b) || scale == 0. {
        return Err("undefined complex ratio");
    }
    let br = b.re / scale;
    let bi = b.im / scale;
    let den = br * br + bi * bi;
    let result = C {
        re: (a.re / scale * br + a.im / scale * bi) / den,
        im: (a.im / scale * br - a.re / scale * bi) / den,
    };
    if finite(result) {
        Ok(result)
    } else {
        Err("complex ratio overflow")
    }
}

/// Ratios are scale invariant. Any finite, nonzero incident/source spectrum is
/// admissible here; requested field-source floors are checked separately.
/// The current shared application JSON requires finite impedance. An exact
/// open circuit is explicitly refused, never replaced with a finite value.
pub fn rf(voltage: C, current: C, source: C, z0: f64) -> Result<Rf, &'static str> {
    if ![voltage, current, source].into_iter().all(finite) || !z0.is_finite() || z0 <= 0. {
        return Err("nonfinite RF input or invalid reference impedance");
    }
    if current.re == 0. && current.im == 0. {
        return Err(
            "open-circuit impedance is not yet representable by the shared application result contract",
        );
    }
    let zi = C {
        re: z0 * current.re,
        im: z0 * current.im,
    };
    let scale = voltage
        .re
        .abs()
        .max(voltage.im.abs())
        .max(zi.re.abs())
        .max(zi.im.abs());
    if !scale.is_finite() || scale == 0. {
        return Err("invalid RF scale");
    }
    let incoming = C {
        re: voltage.re / scale + zi.re / scale,
        im: voltage.im / scale + zi.im / scale,
    };
    let outgoing = C {
        re: voltage.re / scale - zi.re / scale,
        im: voltage.im / scale - zi.im / scale,
    };
    let normalized_source = C {
        re: source.re / scale,
        im: source.im / scale,
    };
    let source_norm = normalized_source.re.hypot(normalized_source.im);
    if source_norm == 0. || !source_norm.is_finite() {
        return Err("zero or unrepresentable source spectrum");
    }
    let residual = (incoming.re - normalized_source.re).hypot(incoming.im - normalized_source.im)
        / source_norm;
    if !residual.is_finite() {
        return Err("nonfinite source-law residual");
    }
    Ok(Rf {
        s11: divide(outgoing, incoming)?,
        zin: divide(voltage, current)?,
        source_law_relative_residual: residual,
    })
}

/// Schema of HARP's per-result check block (HARP-045).
pub const CHECKS_SCHEMA: &str = "metaclaw.harp-antenna-checks/1";

/// HARP's check block for one completed one-port antenna result.
///
/// A pure function of the saved result JSON: the worker attaches it before the
/// single durable write, and the runtime recomputes it from the same saved
/// values on admission and reopening. It reads only values the runtime already
/// binds to the native arrays (S11, impedance, source-law residual, forward
/// roster, automatic-duration reports). It never claims mesh convergence or
/// accuracy; a fixed horizon is reported as unmonitored, not as converged.
pub fn check_block(result: &serde_json::Value, expected_forwards: usize) -> serde_json::Value {
    use serde_json::{Value, json};
    let item = |name: &str, label: &str, value: Value, limit: Value, passed: Option<bool>| {
        json!({"name":name,"label":label,"value":value,"limit":limit,"passed":passed})
    };
    let pairs = |key: &str| -> Option<Vec<(f64, f64)>> {
        result[key]
            .as_array()?
            .iter()
            .map(|p| Some((p.get(0)?.as_f64()?, p.get(1)?.as_f64()?)))
            .collect()
    };
    let frequencies = result["frequencies_hz"].as_array().map_or(0, Vec::len);
    let forwards: &[Value] = result["native_forwards"].as_array().map_or(&[], Vec::as_slice);
    let fresh = forwards
        .iter()
        .filter(|f| {
            f["execution"] == "completed"
                && f["fresh_solve_counter_before"] == 0
                && f["fresh_solve_counter"] == 1
                && f["dynamic_state_reset"] == true
                && f["gpu_fence_verified"] == true
        })
        .count();
    let s11 = pairs("s11").unwrap_or_default();
    let impedance = pairs("impedance_ohm").unwrap_or_default();
    let finite = |v: &[(f64, f64)]| v.iter().filter(|(re, im)| re.is_finite() && im.is_finite()).count();
    let finite_samples = finite(&s11) + finite(&impedance);
    // sqrt(re^2 + im^2) is correctly rounded on every host, unlike libm hypot.
    let max_abs_s11 = (!s11.is_empty() && finite(&s11) == s11.len())
        .then(|| s11.iter().map(|(re, im)| (re * re + im * im).sqrt()).fold(0., f64::max));
    let residuals = result["source_law_relative_residual"]
        .as_array()
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
        .filter(|a| a.len() == frequencies && a.iter().all(|v| v.is_finite()));
    let max_residual = residuals
        .as_ref()
        .and_then(|a| a.iter().copied().reduce(f64::max));
    let mut items = vec![
        item(
            "native_forward_roster",
            "completed native forwards",
            json!(forwards.len()),
            json!(expected_forwards),
            Some(expected_forwards > 0 && forwards.len() == expected_forwards),
        ),
        item(
            "fresh_native_state",
            "forwards from a reset, fenced, fresh native state",
            json!(fresh),
            json!(forwards.len()),
            Some(!forwards.is_empty() && fresh == forwards.len()),
        ),
        item(
            "finite_rf_samples",
            "finite complex S11 and impedance samples",
            json!(finite_samples),
            json!(2 * frequencies),
            Some(
                frequencies > 0
                    && s11.len() == frequencies
                    && impedance.len() == frequencies
                    && finite_samples == 2 * frequencies,
            ),
        ),
        item(
            "passivity_max_abs_s11",
            "passivity: largest |S11| over the sweep",
            json!(max_abs_s11),
            json!(1.0),
            Some(max_abs_s11.is_some_and(|v| v <= 1.0)),
        ),
        item(
            "source_law_relative_residual_max",
            "largest source-law relative residual (reported; no frozen limit)",
            json!(max_residual),
            Value::Null,
            None,
        ),
    ];
    let reports: Option<Vec<&Value>> = result.get("automatic_duration").map(|d| match d.get("per_forward") {
        Some(Value::Array(rows)) => rows.iter().collect(),
        _ => vec![d],
    });
    let duration_convergence = match &reports {
        Some(rows) => {
            let converged = rows
                .iter()
                .filter(|r| r["converged"] == true && r["failed"] != true)
                .count();
            let all = !rows.is_empty() && rows.len() == expected_forwards && converged == rows.len();
            items.push(json!({"name":"automatic_duration","label":"energy-decay and S11-stability monitor converged on every forward",
                "value":converged,"limit":rows.len(),"passed":all,
                "stop_reasons":rows.iter().map(|r| r["stop_reason"].clone()).collect::<Vec<_>>()}));
            if all { "monitored_converged" } else { "monitored_not_converged" }
        }
        None => {
            items.push(item(
                "time_horizon",
                "fixed time horizon; no energy-decay or S11-stability monitor ran",
                result["resolved_settings"]["duration_ns"].clone(),
                Value::Null,
                None,
            ));
            "not_monitored_fixed_horizon"
        }
    };
    let failed: Vec<Value> = items
        .iter()
        .filter(|i| i["passed"] == false)
        .map(|i| i["name"].clone())
        .collect();
    json!({
        "schema": CHECKS_SCHEMA,
        "items": items,
        "failed_checks": failed,
        "all_evaluated_passed": failed.is_empty(),
        "duration_convergence": duration_convergence,
        "mesh_convergence": "not_evaluated",
        "accuracy_qualified": false,
        "scope": "Derived from this native result only. Mesh refinement and comparison with an independent reference are outside this block.",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checked_result() -> serde_json::Value {
        serde_json::json!({
            "frequencies_hz":[1e9,2e9],
            "s11":[[0.6,0.0],[0.0,-0.8]],
            "impedance_ohm":[[200.0,0.0],[10.0,-5.0]],
            "source_law_relative_residual":[1e-16,3e-16],
            "resolved_settings":{"duration_ns":20},
            "native_forwards":[{"execution":"completed","fresh_solve_counter_before":0,
                "fresh_solve_counter":1,"dynamic_state_reset":true,"gpu_fence_verified":true}]
        })
    }
    #[test]
    fn check_block_reports_fixed_horizon_without_claiming_convergence() {
        let block = check_block(&checked_result(), 1);
        assert_eq!(block["schema"], CHECKS_SCHEMA);
        assert_eq!(block["all_evaluated_passed"], true);
        assert_eq!(block["failed_checks"], serde_json::json!([]));
        assert_eq!(block["duration_convergence"], "not_monitored_fixed_horizon");
        assert_eq!(block["mesh_convergence"], "not_evaluated");
        assert_eq!(block["accuracy_qualified"], false);
        let items = block["items"].as_array().unwrap();
        let by = |name: &str| items.iter().find(|i| i["name"] == name).unwrap().clone();
        assert_eq!(by("passivity_max_abs_s11")["value"], 0.8);
        assert_eq!(by("finite_rf_samples")["value"], 4);
        assert_eq!(by("source_law_relative_residual_max")["value"], 3e-16);
        assert!(by("source_law_relative_residual_max")["passed"].is_null());
        assert_eq!(by("time_horizon")["value"], 20);
        assert!(by("time_horizon")["passed"].is_null());
        // Pure and repeatable: the runtime's recomputation equals the worker's.
        assert_eq!(block, check_block(&checked_result(), 1));
    }
    #[test]
    fn check_block_fails_visibly_on_bad_evidence() {
        let mut r = checked_result();
        r["s11"][0] = serde_json::json!([1.2, 0.0]);
        r["native_forwards"][0]["fresh_solve_counter"] = serde_json::json!(2);
        let block = check_block(&r, 2);
        assert_eq!(block["all_evaluated_passed"], false);
        assert_eq!(
            block["failed_checks"],
            serde_json::json!(["native_forward_roster", "fresh_native_state", "passivity_max_abs_s11"])
        );
        r["s11"] = serde_json::json!([[null, 0.0], [0.0, 0.1]]);
        let block = check_block(&r, 1);
        let failed = block["failed_checks"].as_array().unwrap();
        assert!(failed.contains(&serde_json::json!("finite_rf_samples")));
        assert!(failed.contains(&serde_json::json!("passivity_max_abs_s11")));
    }
    #[test]
    fn check_block_reads_automatic_duration_reports() {
        let mut r = checked_result();
        r["automatic_duration"] = serde_json::json!({"converged":true,"failed":false,"stop_reason":"indicators_converged"});
        let block = check_block(&r, 1);
        assert_eq!(block["duration_convergence"], "monitored_converged");
        assert_eq!(block["all_evaluated_passed"], true);
        r["native_forwards"] = serde_json::json!([r["native_forwards"][0], r["native_forwards"][0]]);
        r["automatic_duration"] = serde_json::json!({"per_forward":[
            {"converged":true,"failed":false,"stop_reason":"indicators_converged"},
            {"converged":false,"failed":false,"stop_reason":"maximum_exhausted"}]});
        let block = check_block(&r, 2);
        assert_eq!(block["duration_convergence"], "monitored_not_converged");
        assert_eq!(block["failed_checks"], serde_json::json!(["automatic_duration"]));
        let item = block["items"].as_array().unwrap().last().unwrap();
        assert_eq!(item["stop_reasons"], serde_json::json!(["indicators_converged", "maximum_exhausted"]));
    }
    #[test]
    fn tiny_source_preserves_ratios_without_benchmark_floor() {
        for scale in [1., 1e-30, 1e-200] {
            let r = rf(
                C {
                    re: 75. * scale,
                    im: 25. * scale,
                },
                C { re: scale, im: 0. },
                C {
                    re: 125. * scale,
                    im: 25. * scale,
                },
                50.,
            )
            .unwrap();
            assert!((r.zin.re - 75.).abs() < 1e-13 && (r.zin.im - 25.).abs() < 1e-13);
            assert!((r.s11.re - 3. / 13.).abs() < 1e-15 && (r.s11.im - 2. / 13.).abs() < 1e-15);
            assert!(r.source_law_relative_residual < 1e-15);
        }
    }
    #[test]
    fn open_circuit_and_absent_incident_are_explicit() {
        assert!(
            rf(
                C { re: 1., im: 0. },
                C { re: 0., im: 0. },
                C { re: 1., im: 0. },
                50.
            )
            .unwrap_err()
            .contains("open-circuit")
        );
        assert!(
            rf(
                C { re: 50., im: 0. },
                C { re: -1., im: 0. },
                C { re: 1., im: 0. },
                50.
            )
            .is_err()
        );
    }
}
