//! Original measured finite-window selection rule. Costs select among already
//! admitted implementations; they cannot manufacture output qualification.
use serde_json::{Value, json};

const IMPLEMENTATIONS: [&str; 4] = ["direct", "hybrid", "hybrid_response", "whole_device_window"];
pub fn validate_costs(record: &Value) -> Result<(), String> {
    let rows = record["candidates"]
        .as_array()
        .filter(|v| !v.is_empty())
        .ok_or("empty measured candidate roster")?;
    let mut seen = Vec::new();
    for row in rows {
        let name = row["implementation"]
            .as_str()
            .ok_or("candidate implementation required")?;
        if !IMPLEMENTATIONS.contains(&name) || seen.contains(&name) {
            return Err("invalid or duplicate measured candidate".into());
        }
        seen.push(name);
        if !row["eligible"]
            .as_bool()
            .ok_or("boolean candidate admission required")?
        {
            continue;
        }
        if row.get("complete_evaluation_s").is_none() {
            return Err("missing measured complete evaluation cost".into());
        }
        let a = &row["accuracy"];
        if a["maximum_complex_s11_error"]
            .as_f64()
            .is_none_or(|v| !v.is_finite() || !(0. ..=0.0025).contains(&v))
            || a["maximum_complex_s11_limit"].as_f64() != Some(0.0025)
            || [
                "passed",
                "pole_mask_match",
                "all_s11_finite",
                "all_zin_finite_or_flagged_pole",
                "spectral_admission_passed",
            ]
            .iter()
            .any(|k| a[k] != true)
        {
            return Err("candidate lost its strict finite-window accuracy admission".into());
        }
        for key in [
            "complete_evaluation_s",
            "first_factor_s",
            "prepared_activation_estimate_s",
        ] {
            if row
                .get(key)
                .unwrap_or(&json!(0.))
                .as_f64()
                .is_none_or(|v| !v.is_finite() || v < 0.)
            {
                return Err(format!("invalid measured cost {key}"));
            }
        }
    }
    Ok(())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    FreshCalibration,
    Persisted,
}
/// A persisted plan must be byte-value compatible with the caller's complete
/// model/bundle/width/runtime/output identity. No saved output becomes fresh.
pub fn select(
    record: &Value,
    expected_identity: &Value,
    logical: &str,
    reduction: &str,
    evaluations: usize,
    origin: Origin,
) -> Result<Value, String> {
    if evaluations == 0
        || evaluations > 1_000_000
        || record["identity"] != *expected_identity
        || expected_identity.is_null()
    {
        return Err("selection identity/evaluation budget".into());
    }
    if !["hybrid", "reduced", "adaptive"].contains(&logical)
        || !["auto", "local_response", "whole_device_window"].contains(&reduction)
    {
        return Err("selection route".into());
    }
    validate_costs(record)?;
    let mut scores = serde_json::Map::new();
    let mut winner: Option<(&str, f64, f64)> = None;
    for row in record["candidates"].as_array().expect("validated roster") {
        let name = row["implementation"]
            .as_str()
            .expect("validated implementation");
        let allowed = match logical {
            "hybrid" => name == "hybrid",
            "reduced" if reduction == "local_response" => name == "hybrid_response",
            "reduced" => name == "hybrid_response" || name == "whole_device_window",
            _ => true,
        };
        if row["eligible"] != true || !allowed {
            continue;
        }
        let cost = row["complete_evaluation_s"].as_f64().unwrap_or(0.);
        let score = match origin {
            Origin::FreshCalibration => evaluations.saturating_sub(1) as f64 * cost,
            Origin::Persisted => {
                evaluations as f64 * cost
                    + row["first_factor_s"].as_f64().unwrap_or(0.)
                    + row["prepared_activation_estimate_s"].as_f64().unwrap_or(0.)
            }
        };
        if !score.is_finite() {
            return Err("selection cost overflow".into());
        }
        scores.insert(name.into(), json!(score));
        // Strict comparison retains original candidate order for exact ties.
        if winner
            .is_none_or(|(_, best, resident)| score < best || (score == best && cost < resident))
        {
            winner = Some((name, score, cost));
        }
    }
    let selected = winner
        .ok_or("requested logical mode has no accuracy-admitted executable candidate")?
        .0;
    Ok(
        json!({"selected":selected,"estimated_remaining_cost_s":scores,"expected_evaluations":evaluations,
        "source":match origin { Origin::FreshCalibration=>"fresh_candidate_calibration", Origin::Persisted=>"compatible_persisted_cost_and_qualification" },
        "shared_preparation_and_planning_is_sunk":true,"saved_output_is_fresh":false,
        "selection_rule":"minimum estimated remaining complete evaluation cost after actual one-time measured setup; no forced winner"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(name: &str, cost: f64, factor: f64) -> Value {
        json!({"implementation":name,"eligible":true,"accuracy":{"maximum_complex_s11_error":0.001,"maximum_complex_s11_limit":0.0025,"passed":true,"pole_mask_match":true,"all_s11_finite":true,"all_zin_finite_or_flagged_pole":true,"spectral_admission_passed":true},"complete_evaluation_s":cost,"first_factor_s":factor})
    }
    #[test]
    fn fresh_sunk_setup_and_reopen_activation_produce_different_honest_choices() {
        let id = json!({"model":"m","width":10,"runtime":"cpu-f64"});
        let r = json!({"identity":id,"candidates":[row("direct",4.,0.),row("whole_device_window",1.,50.)]});
        assert_eq!(
            select(&r, &id, "adaptive", "auto", 1, Origin::FreshCalibration).unwrap()["selected"],
            "whole_device_window"
        );
        assert_eq!(
            select(&r, &id, "adaptive", "auto", 1, Origin::Persisted).unwrap()["selected"],
            "direct"
        );
        assert_eq!(
            select(&r, &id, "adaptive", "auto", 100, Origin::Persisted).unwrap()["selected"],
            "whole_device_window"
        );
        assert!(
            select(
                &r,
                &json!({"model":"other"}),
                "adaptive",
                "auto",
                1,
                Origin::Persisted
            )
            .is_err()
        );
        assert!(select(&r, &id, "hybrid", "auto", 1, Origin::Persisted).is_err());
    }
    #[test]
    fn missing_false_or_tampered_admission_cannot_buy_a_winner() {
        let id = json!({"i":1});
        let r = json!({"identity":id,"candidates":[row("hybrid_response",1.,0.)]});
        for key in [
            "passed",
            "pole_mask_match",
            "all_s11_finite",
            "all_zin_finite_or_flagged_pole",
            "spectral_admission_passed",
        ] {
            let mut v = r.clone();
            v["candidates"][0]["accuracy"][key] = json!(false);
            assert!(select(&v, &id, "reduced", "local_response", 3, Origin::Persisted).is_err());
        }
        let mut bad = r.clone();
        bad["candidates"][0]["accuracy"]["maximum_complex_s11_error"] = json!(0.0025000001);
        assert!(validate_costs(&bad).is_err());
        let mut bad = r.clone();
        bad["candidates"][0]["complete_evaluation_s"] = json!(-1.);
        assert!(validate_costs(&bad).is_err());
        let mut bad = r.clone();
        bad["candidates"][0]
            .as_object_mut()
            .unwrap()
            .remove("complete_evaluation_s");
        assert!(validate_costs(&bad).is_err());
        let mut bad = r.clone();
        bad["candidates"]
            .as_array_mut()
            .unwrap()
            .push(row("hybrid_response", 0., 0.));
        assert!(validate_costs(&bad).is_err());
        let mut bad = r.clone();
        bad["candidates"][0]["eligible"] = json!(false);
        assert!(select(&bad, &id, "reduced", "local_response", 3, Origin::Persisted).is_err());
    }
}
