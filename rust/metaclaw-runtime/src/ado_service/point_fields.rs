//! Bounded summaries of the exact parent's sampled complex E/H vectors.
//! Point observations are not regional influence, surface currents or an
//! accuracy certificate. Nothing here launches or changes a numerical solve.
use metaclaw_ado::scoring::Objective;
use serde::{Deserialize, Serialize};
use serde_json::Value;

type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Peak {
    pub magnitude: f64,
    pub point_id: String,
    pub position_m: [f64; 3],
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub frequency_hz: u64,
    pub e_peak_v_per_m: Peak,
    pub h_peak_a_per_m: Peak,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    pub native_run_id: String,
    pub candidate_id: String,
    pub point_count: usize,
    pub available_power_w: f64,
    pub observed_targets: Vec<Row>,
    pub missing_target_frequencies_hz: Vec<u64>,
}

/// Accept only complete E/H vectors at exact objective frequencies. Partial
/// observers remain legitimate native outputs, but cannot masquerade as vector
/// feedback. The original full arrays stay owned by the numerical job.
pub fn summarize(
    job: &Value,
    result: &Value,
    candidate_id: &str,
    objective: &Objective,
) -> Result<Option<Summary>> {
    objective.validate()?;
    let observations = &result["field_observations"];
    if observations.is_null() {
        if !job["settings"]["field_observer"].is_null() {
            return Err("Requested discovery point fields are absent".into());
        }
        return Ok(None);
    }
    let native = result["native_run_id"]
        .as_str()
        .ok_or("Field native owner absent")?;
    if job["id"] != native || result["candidate"]["id"] != candidate_id {
        return Err("Point feedback differs from its native candidate owner".into());
    }
    let observer = &job["settings"]["field_observer"];
    metaclaw_studio::antenna_fields::validate_observations(
        observations,
        observer,
        &job["scene"],
        native,
    )?;
    let components = observer["components"].as_array().unwrap();
    let indices: Option<Vec<usize>> = metaclaw_studio::antenna_fields::COMPONENTS
        .iter()
        .map(|c| components.iter().position(|v| v == c))
        .collect();
    let Some(indices) = indices else {
        return Ok(None);
    };
    let points = observer["points"].as_array().unwrap();
    let frequencies = observer["frequencies_hz"].as_array().unwrap();
    let values = observations["values"].as_array().unwrap();
    let mut observed_targets = Vec::new();
    let mut missing_target_frequencies_hz = Vec::new();
    for target in &objective.targets {
        let Some(f) = frequencies
            .iter()
            .position(|v| v.as_f64() == Some(target.frequency_hz as f64))
        else {
            missing_target_frequencies_hz.push(target.frequency_hz);
            continue;
        };
        let peak = |selected: &[usize]| -> Result<Peak> {
            let mut best = (0, -1.0_f64);
            for (p, value) in values.iter().enumerate() {
                let magnitude = selected.iter().fold(0.0_f64, |norm, &c| {
                    let pair = &value[c][f];
                    norm.hypot(pair[0].as_f64().unwrap().hypot(pair[1].as_f64().unwrap()))
                });
                if !magnitude.is_finite() {
                    return Err("Point vector magnitude overflow".into());
                }
                // First point wins an exact tie, preserving observer ordering.
                if magnitude > best.1 {
                    best = (p, magnitude);
                }
            }
            Ok(Peak {
                magnitude: best.1,
                point_id: points[best.0]["id"].as_str().unwrap().into(),
                position_m: serde_json::from_value(points[best.0]["position_m"].clone())
                    .map_err(|e| e.to_string())?,
            })
        };
        observed_targets.push(Row {
            frequency_hz: target.frequency_hz,
            e_peak_v_per_m: peak(&indices[..3])?,
            h_peak_a_per_m: peak(&indices[3..])?,
        });
    }
    Ok(Some(Summary {
        native_run_id: native.into(),
        candidate_id: candidate_id.into(),
        point_count: points.len(),
        available_power_w: observer["available_power_w"].as_f64().unwrap(),
        observed_targets,
        missing_target_frequencies_hz,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn fixture() -> (Value, Value, Objective) {
        let workspace =
            metaclaw_studio::antenna_presets::seed(metaclaw_studio::antenna_presets::METAMATERIAL)
                .unwrap();
        let mut input = workspace.request().unwrap();
        let mut observer = metaclaw_studio::antenna_fields::demo_observer(&input["scene"]).unwrap();
        observer["frequencies_hz"] = json!([2450000000u64]);
        observer["points"] = json!([observer["points"][0].clone(), observer["points"][1].clone()]);
        input["settings"]["field_observer"] = observer.clone();
        input["id"] = json!("native1");
        let objective: Objective = serde_json::from_value(json!({"targets":[{"id":"a","frequency_hz":2450000000u64,"threshold_db":-10.},{"id":"b","frequency_hz":5500000000u64,"threshold_db":-10.}],"sample_tolerance_hz":0,"min_improvement_db":0.1})).unwrap();
        let mut result = json!({"native_run_id":"native1","candidate":{"id":"c1"}});
        result["field_observations"] = json!({"schema":"metaclaw.antenna-field-observations/1","observer":observer,"values":[[[[3.,4.]],[[0.,0.]],[[0.,0.]],[[0.,0.]],[[0.,2.]],[[0.,0.]]],[[[0.,0.]],[[6.,8.]],[[0.,0.]],[[0.,0.]],[[0.,1.]],[[0.,0.]]]],"source_voltage_dft":[[1.,0.]],"source_valid":[true],"sample_count":20,"native_run_id":"native1","metadata":{}});
        (input, result, objective)
    }
    #[test]
    fn exact_complex_vectors_probes_and_missing_frequencies_are_retained() {
        let (job, result, objective) = fixture();
        let summary = summarize(&job, &result, "c1", &objective).unwrap().unwrap();
        assert_eq!(summary.point_count, 2);
        assert_eq!(summary.observed_targets[0].e_peak_v_per_m.magnitude, 10.);
        assert_eq!(summary.observed_targets[0].h_peak_a_per_m.magnitude, 2.);
        assert_eq!(
            summary.observed_targets[0].e_peak_v_per_m.point_id,
            job["settings"]["field_observer"]["points"][1]["id"]
        );
        assert_eq!(summary.missing_target_frequencies_hz, vec![5500000000]);
    }
    #[test]
    fn stale_owner_missing_requested_and_invalid_source_refuse_feedback() {
        let (job, result, objective) = fixture();
        assert!(summarize(&job, &result, "other", &objective).is_err());
        let mut stale = result.clone();
        stale["field_observations"]["native_run_id"] = json!("other");
        assert!(summarize(&job, &stale, "c1", &objective).is_err());
        let mut invalid = result.clone();
        invalid["field_observations"]["source_valid"][0] = json!(false);
        assert!(summarize(&job, &invalid, "c1", &objective).is_err());
        let mut absent = result;
        absent["field_observations"] = Value::Null;
        assert!(summarize(&job, &absent, "c1", &objective).is_err());
    }
}
