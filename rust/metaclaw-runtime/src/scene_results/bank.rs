//! Saved-result admission for PEC toggle-bank evaluations (ANT-070).
//!
//! A bank evaluation is a frequency-domain algebraic answer from a prepared
//! ideal-PEC toggle bank on the same discrete grid; it has no time stepping, no
//! GPU propagation and no fresh solve. It therefore has its own result schema
//! and its own verifier: the time-domain verifier (`verify_arrays`) refuses it
//! by schema, and this verifier refuses every time-domain result.
use super::{Result, read};
use crate::field_view::no_links;
use serde_json::{Value, json};
use std::{fs, path::Path};

/// RESULT.json / DELIVERY.json schema of one bank evaluation.
pub const SCHEMA: &str = "metaclaw.harp-pec-toggle-result/1";
/// The executed mode recorded in `evidence.actual_mode`.
pub const ACTUAL_MODE: &str = "pec_toggle_bank";
/// Fixed scope wording of every bank evaluation (ANT-070 protocol).
pub const SCOPE: &str = "Same discrete grid; FP64 harmonic bank versus FP32 time-domain solve with a 20 ns window. Exact ideal-PEC tile toggles on one prepared harmonic operator per frequency; no fresh solve was performed and accuracy is not qualified. No HFSS, continuum or physical-accuracy claim.";
/// Refusal thresholds of the toggle bank (copied from the library constants).
const MAX_BACKWARD_ERROR: f64 = metaclaw_harp::copper_edit::toggle::MAX_BACKWARD_ERROR;
const MAX_CANCELLATION: f64 = metaclaw_harp::copper_edit::toggle::MAX_CANCELLATION;

/// S11 = 2V - 1 of the legacy midpoint port voltage and Z = 50 (1 + S) / (1 - S),
/// or `None` when either is not finite. The publisher and the verifier use
/// this one function, so a reopened result is recomputed exactly.
pub fn rf_from_voltage(v: [f64; 2]) -> Option<([f64; 2], [f64; 2])> {
    let s = [2. * v[0] - 1., 2. * v[1]];
    let (a, b, c, d) = (1. + s[0], s[1], 1. - s[0], -s[1]);
    let den = c * c + d * d;
    let z = [50. * (a * c + b * d) / den, 50. * (b * c - a * d) / den];
    (s.iter().chain(&z).all(|x| x.is_finite())).then_some((s, z))
}

fn pair(value: &Value) -> Option<[f64; 2]> {
    let a = value.as_array().filter(|a| a.len() == 2)?;
    let re = a[0].as_f64().filter(|x| x.is_finite())?;
    let im = a[1].as_f64().filter(|x| x.is_finite())?;
    Some([re, im])
}

fn hex32(value: &Value) -> bool {
    value.as_str().is_some_and(|v| {
        v.len() == 32
            && v
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// Numeric equality by value (bit-equal f64), independent of whether JSON
/// stored the number as an integer or a float.
fn same_value(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

/// Check a bank evaluation's saved request and result against its job and
/// terminal event (`DELIVERY.json`); returns the result to publish. Refuses
/// any result that is not a completed bank evaluation of exactly this job.
pub fn verify(output: &Path, job: &Value, event: &Value) -> Result<Value> {
    no_links(output)?;
    let root = fs::canonicalize(output)?;
    let id = job["id"]
        .as_str()
        .filter(|s| crate::studio_history::valid_id(s))
        .ok_or("job identity")?;
    let request = json!({"scene":job["scene"],"solver":job["solver"],"candidate":job["requested_candidate"],"settings":job["settings"]});
    if read(&root, "case.json")? != request {
        return Err("saved physical request differs".into());
    }
    let result = read(&root, "RESULT.json")?;
    if result
        .as_object()
        .is_none_or(|m| m.iter().any(|(k, v)| event.get(k) != Some(v)))
    {
        return Err("immutable bank result differs from its delivery record".into());
    }
    verify_result(&result, job, id)?;
    Ok(result)
}

/// The value checks of [`verify`] (no files): schema, ownership, wording and
/// the exact RF recomputation from the stored port voltages.
pub fn verify_result(result: &Value, job: &Value, id: &str) -> Result<()> {
    let frequencies = job["scene"]["frequencies_hz"]
        .as_array()
        .ok_or("scene frequencies")?;
    let n = frequencies.len();
    let evidence = &result["evidence"];
    if result["schema"] != SCHEMA
        || result["status"] != "completed"
        || result["native_run_id"] != id
        || result["fresh_solve_performed"] != false
        || result["candidate"] != job["requested_candidate"]
        || result["numerical_settings"] != job["settings"]
        || result["scene_ref"] != json!({"id":job["scene"]["id"],"revision":job["scene"]["revision"]})
        || result.get("scene").is_some()
        || result["solver"] != "harp_v1"
        || result["solver"] != job["solver"]
        || result["reference_ohm"] != 50.
        || !metaclaw_studio::model::same_data(&result["frequencies_hz"], &job["scene"]["frequencies_hz"])
        || !hex32(&result["copper_edit_bank_id"])
        || !result["resources"].is_object()
        || evidence["execution"] != "completed"
        || evidence["native_run_id"] != id
        || evidence["actual_mode"] != ACTUAL_MODE
        || evidence["fresh_solve_performed"] != false
        || evidence["accuracy_qualified"] != false
        || evidence["radiation_calculated"] != false
        || evidence["copper_edit_bank_id"] != result["copper_edit_bank_id"]
        || evidence["scope"] != SCOPE
        || evidence.get("operation").is_some()
        || result.get("native_forwards").is_some()
        || result.get("field_observations").is_some()
        || result.get("mode_plan").is_some()
    {
        return Err("bank ownership, evidence wording or mode differs".into());
    }
    let s11 = result["s11"].as_array().filter(|v| v.len() == n);
    let z = result["impedance_ohm"].as_array().filter(|v| v.len() == n);
    let v = result["port_voltage"].as_array().filter(|v| v.len() == n);
    let d = result["diagnostics"].as_array().filter(|v| v.len() == n);
    let (Some(s11), Some(z), Some(v), Some(d)) = (s11, z, v, d) else {
        return Err("incomplete bank RF arrays or diagnostics".into());
    };
    let tiles = result["candidate"]["conductor_ids"]
        .as_array()
        .ok_or("candidate tiles")?
        .len();
    for q in 0..n {
        let voltage = pair(&v[q]).ok_or("finite port voltage required")?;
        let (s, impedance) =
            rf_from_voltage(voltage).ok_or("bank RF recomputation is not finite")?;
        if pair(&s11[q]) != Some(s) || pair(&z[q]) != Some(impedance) {
            return Err("bank RF differs from its retained port voltage".into());
        }
        let row = &d[q];
        let backward = row["backward_error"].as_f64().ok_or("backward error")?;
        let cancellation = row["cancellation"].as_f64().ok_or("cancellation")?;
        // By value: the scene may carry 2450000000 (integer) where the
        // diagnostics row carries 2450000000.0 (float).
        if !same_value(&row["frequency_hz"], &frequencies[q])
            || row["constraints"].as_u64().is_none()
            || row["tiles_on"] != tiles
            || !(backward.is_finite() && (0. ..=MAX_BACKWARD_ERROR).contains(&backward))
            || !(cancellation.is_finite() && (0. ..=MAX_CANCELLATION).contains(&cancellation))
        {
            return Err("bank diagnostics are absent or above the refusal thresholds".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rf_from_voltage_matches_the_legacy_port_relation() {
        let (s, z) = rf_from_voltage([0.25, 0.]).unwrap();
        assert_eq!(s, [-0.5, 0.]);
        assert!((z[0] - 50. / 3.).abs() < 1e-12 && z[1] == 0.);
        assert!(rf_from_voltage([1., 0.]).is_none());
        assert!(rf_from_voltage([f64::NAN, 0.]).is_none());
    }

    fn fixture(frequencies: Value) -> (Value, Value, String) {
        let id = "0123456789abcdef0123456789abcdef".to_string();
        let candidate = json!({"id":"edit-a","conductor_ids":["a"]});
        let job = json!({"id":id,"scene":{"id":"s","revision":1,"frequencies_hz":frequencies},
            "solver":"harp_v1","settings":{},"requested_candidate":candidate});
        let (s, z) = rf_from_voltage([0.25, 0.1]).unwrap();
        let bank = "b".repeat(32);
        let result = json!({"schema":SCHEMA,"status":"completed","native_run_id":id,
            "scene_ref":{"id":"s","revision":1},"candidate":candidate,"solver":"harp_v1",
            "frequencies_hz":frequencies,"reference_ohm":50.,"s11":[s,s],"impedance_ohm":[z,z],
            "port_voltage":[[0.25,0.1],[0.25,0.1]],
            "diagnostics":[{"frequency_hz":2.45e9,"constraints":1,"backward_error":1e-14,"cancellation":1.,"tiles_on":1},
                {"frequency_hz":5.5e9,"constraints":1,"backward_error":1e-14,"cancellation":1.,"tiles_on":1}],
            "fresh_solve_performed":false,"numerical_settings":{},"copper_edit_bank_id":bank,
            "resources":{},"evidence":{"execution":"completed","native_run_id":id,"actual_mode":ACTUAL_MODE,
                "fresh_solve_performed":false,"accuracy_qualified":false,"radiation_calculated":false,
                "copper_edit_bank_id":bank,"scope":SCOPE}});
        (job, result, id)
    }

    /// The site's YAML writer sends 2.45e9 as the integer 2450000000; the
    /// float diagnostics row must still verify (and a different value must not).
    #[test]
    fn integer_scene_frequencies_verify_against_float_diagnostics() {
        let (job, result, id) = fixture(json!([2450000000u64, 5500000000u64]));
        verify_result(&result, &job, &id).unwrap();
        let (job, result, id) = fixture(json!([2.45e9, 5.5e9]));
        verify_result(&result, &job, &id).unwrap();
        let (job, result, id) = fixture(json!([2450000000u64, 6500000000u64]));
        assert!(verify_result(&result, &job, &id).is_err());
    }
}
