//! Bind a completed search to absolute edits of its original physical scene.
//! This reconstructs geometry only; it never evaluates fields when reopening.
use super::{candidate, number, require, variables};
use crate::{planar_candidate, planar_contract};
use metaclaw_contracts::{ApiError, hemisphere::same_json};
use serde_json::Value;
type Result<T> = std::result::Result<T, ApiError>;
pub fn validate_result(result: &Value, requested: Option<&Value>) -> Result<()> {
    let source = planar_contract::validate_scene(&result["source_scene"])?;
    if let Some(s) = requested {
        require(
            same_json(&source, &planar_contract::validate_scene(s)?),
            "Search source differs from accepted scene",
        )?;
    }
    require(
        same_json(&result["scene"], &result["evaluated_scene"]),
        "Search evaluated scene differs",
    )?;
    let search = &result["search"];
    let fidelity = result["fidelity"].as_str().unwrap_or("");
    require(matches!(fidelity, "analytical" | "pngf" | "hybrid"), "Unknown search fidelity")?;
    require(search.get("requested_fidelity").is_none_or(|v| v == fidelity), "Requested search fidelity differs")?;
    require(
        search["mode"] == "ado" && search["seed"] == source["optimization"]["seed"],
        "Search mode/seed differs",
    )?;
    let trace = search["trace"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Search trace missing"))?;
    let final_row = trace
        .last()
        .ok_or_else(|| ApiError::invalid("Search trace empty"))?;
    let count = search["evaluations"]
        .as_u64()
        .ok_or_else(|| ApiError::invalid("Search evaluation count missing"))?;
    require(
        count >= 4 && count <= source["optimization"]["max_evaluations"].as_u64().unwrap(),
        "Search count outside allowance",
    )?;
    let receipt = &search["fresh_final_evaluation"];
    require(
        final_row["kind"] == "fresh_final_evaluation"
            && final_row["evaluation"] == count
            && final_row["candidate_id"] == result["candidate_id"]
            && final_row["fidelity"] == fidelity
            && same_json(&final_row["receipt"], receipt),
        "Fresh final trace binding differs",
    )?;
    require(
        receipt["performed"] == true
            && receipt["candidate_result_cache_used"] == false
            && receipt["fresh_pngf_source_solve"] == (fidelity != "analytical")
            && receipt["candidate_id"] == result["candidate_id"],
        "A new solve of the requested fidelity is required",
    )?;
    for name in ["previous_evaluation_id", "fresh_evaluation_id"] {
        require(
            receipt[name]
                .as_str()
                .is_some_and(|v| !v.is_empty() && v.len() <= 256),
            "Fresh evaluation identities missing",
        )?;
    }
    require(
        receipt["previous_evaluation_id"] != receipt["fresh_evaluation_id"],
        "A saved answer is not a fresh final solve",
    )?;
    let search_fidelity = if fidelity == "hybrid" { "analytical" } else { fidelity };
    for row in trace.iter().filter(|row| matches!(row["kind"].as_str(), Some("no_lens" | "uniform_control" | "analytical_initialization" | "proposal"))) {
        require(row["fidelity"] == search_fidelity, "Candidate trace fidelity differs")?;
    }
    for name in ["no_lens", "uniform_control", "initialization"] {
        require(result["baselines"][name]["fidelity"] == search_fidelity, "Baseline fidelity differs")?;
    }
    if fidelity == "hybrid" {
        let physical: Vec<_> = trace.iter().filter(|r| r["kind"] == "physical_final_validation").collect();
        require(physical.len() == 2 && physical[0]["candidate_id"] != physical[1]["candidate_id"], "Hybrid requires two distinct numerical finalists")?;
        for row in &physical {
            require(row["fidelity"] == "pngf" && row["physical_evaluation_id"].as_str().is_some_and(|s| !s.is_empty()) && row["analytical_evaluation_id"] != row["physical_evaluation_id"], "Hybrid finalist must be a fresh numerical solve")?;
            let analytical = trace.iter().find(|r| r["candidate_id"] == row["candidate_id"] && matches!(r["kind"].as_str(), Some("analytical_initialization" | "proposal"))).ok_or_else(|| ApiError::invalid("Hybrid finalist has no physical search candidate"))?;
            require(same_json(&analytical["metrics"], &row["analytical_metrics"]), "Hybrid finalist analytical metrics differ")?;
        }
        let selected = physical.iter().find(|r| r["candidate_id"] == result["candidate_id"]).ok_or_else(|| ApiError::invalid("Final Hybrid candidate was not numerically validated"))?;
        require(selected["physical_evaluation_id"] == receipt["previous_evaluation_id"] && selected["analytical_evaluation_id"] == result["provenance"]["hybrid_analytical_evaluation_id"] && same_json(&selected["analytical_metrics"], &result["analytical_metrics"]), "Hybrid final numerical/analytical ownership differs")?;
    }
    let delta = number(&receipt["maximum_relative_complex_field_change"])?;
    require(
        (0.0..=1e-10).contains(&delta)
            && number(&receipt["relative_repeatability_tolerance"])? == 1e-10,
        "Fresh field repeatability differs",
    )?;
    let bounds = validate_geometry(&source, result, search)?;
    require(
        same_json(&serde_json::json!(bounds), &search["optimized_variables"]),
        "Physical search bounds differ",
    )?;
    Ok(())
}
/// Checkpoint admission uses the same absolute edit reconstruction as completion.
pub fn validate_geometry(source: &Value, result: &Value, search: &Value) -> Result<Vec<Value>> {
    let source = planar_contract::validate_scene(source)?;
    let trace = search["trace"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Physical search trace missing"))?;
    let id = result["candidate_id"]
        .as_str()
        .ok_or_else(|| ApiError::invalid("Candidate identity required"))?;
    let initial = planar_candidate::compile_candidate(&source, None, id, &mut || Ok(()))?;
    let bounds = variables(&source, &initial)?;
    let selected = trace
        .iter()
        .find(|row| {
            row["candidate_id"] == id
                && matches!(
                    row["kind"].as_str(),
                    Some("analytical_initialization" | "proposal")
                )
        })
        .ok_or_else(|| ApiError::invalid("Final candidate was never physically evaluated"))?;
    let vector = selected["values"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Selected physical vector missing"))?
        .iter()
        .map(number)
        .collect::<Result<Vec<_>>>()?;
    require(
        vector.len() == bounds.len(),
        "Selected vector shape differs",
    )?;
    let (mut scene, expected) = if selected["kind"] == "analytical_initialization" {
        require(
            vector
                .iter()
                .zip(&bounds)
                .all(|(x, b)| b["initial"].as_f64() == Some(*x)),
            "Initialization values differ",
        )?;
        (source.clone(), initial)
    } else {
        for (v, b) in vector.iter().zip(&bounds) {
            let steps = (v - number(&b["lower"])?) / number(&b["step"])?;
            require(
                *v >= number(&b["lower"])?
                    && *v <= number(&b["upper"])?
                    && (steps - steps.round_ties_even()).abs() <= 1e-6,
                "Selected edit violates fabrication bounds",
            )?;
        }
        candidate(
            &source,
            &initial,
            &bounds,
            &vector,
            selected["evaluation"]
                .as_u64()
                .ok_or_else(|| ApiError::invalid("Selected evaluation missing"))?,
            &mut || Ok(()),
        )?
    };
    require(
        same_json(&expected, &result["candidate"]),
        "Final geometry does not correspond to the recorded absolute edit",
    )?;
    for (s, c) in scene["lenses"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .zip(expected["lenses"].as_array().unwrap())
    {
        s["transform"] = c["transform"].clone();
    }
    require(
        same_json(&scene, &result["scene"]),
        "Evaluated source/material/geometry differs from declared edit",
    )?;
    Ok(bounds)
}
