//! Physical variables and scoring for the original bounded planar ADO workflow.
//! Edits preserve the declared scene; scores always come from evaluated outputs.
use crate::{planar_candidate, planar_metrics};
use metaclaw_contracts::ApiError;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
mod controller;
pub use controller::{Hooks, optimize, optimize_with_fidelity};
mod validation;
pub use validation::{validate_geometry, validate_result};
type Result<T> = std::result::Result<T, ApiError>;

fn require(test: bool, message: &str) -> Result<()> {
    if test {
        Ok(())
    } else {
        Err(ApiError::invalid(message))
    }
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| ApiError::invalid("Finite numeric search value required"))
}
fn index(v: &str) -> bool {
    !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) && v.parse::<usize>().is_ok()
}
fn coordinate(v: &str) -> bool {
    matches!(v, "0" | "1" | "2")
}
fn transform(v: &[&str]) -> bool {
    matches!(v, ["transform", "position_m" | "rotation_deg", axis] if coordinate(axis))
}
fn allowed(path: &str) -> bool {
    let p = path.split('.').collect::<Vec<_>>();
    match p.as_slice() {
        [
            "candidate",
            "lenses",
            n,
            "thickness_m" | "phase_rad" | "mask" | "infill_fraction" | "state_index",
            cell,
        ] => index(n) && index(cell),
        ["candidate", "lenses", n, rest @ ..] => index(n) && transform(rest),
        ["lenses", n, rest @ ..] => index(n) && transform(rest),
        ["tx" | "rx", "pitch_m", axis] => matches!(*axis, "0" | "1"),
        ["tx" | "rx", rest @ ..] => transform(rest),
        ["beams", n, "tx" | "rx", "weights", element, part] => {
            index(n) && index(element) && matches!(*part, "0" | "1")
        }
        _ => false,
    }
}
fn pointer(path: &str) -> String {
    format!(
        "/{}",
        path.split('.')
            .map(|p| p
                .parse::<usize>()
                .map(|n| n.to_string())
                .unwrap_or_else(|_| p.into()))
            .collect::<Vec<_>>()
            .join("/")
    )
}
fn get<'a>(root: &'a Value, path: &str) -> Result<&'a Value> {
    root.pointer(&pointer(path))
        .ok_or_else(|| ApiError::invalid(format!("Physical variable absent: {path}")))
}
fn set(root: &mut Value, path: &str, value: Value) -> Result<()> {
    *root
        .pointer_mut(&pointer(path))
        .ok_or_else(|| ApiError::invalid(format!("Physical variable absent: {path}")))? = value;
    Ok(())
}
fn family_variable(family: &str) -> Option<&'static str> {
    match family {
        "dielectric_thickness" => Some("thickness_m"),
        "ideal_phase_sheet" => Some("phase_rad"),
        "metal_zone_plate" => Some("mask"),
        "dielectric_grin" => Some("infill_fraction"),
        "transmitarray" => Some("state_index"),
        _ => None,
    }
}
/// Closed physical paths and explicit fabrication bounds; locked fields remain fixed.
pub fn variables(scene: &Value, initial: &Value) -> Result<Vec<Value>> {
    let entries = scene["optimization"]
        .get("variables")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::invalid("Explicit physical variables required"))?;
    let mut paths = BTreeSet::new();
    let mut result = Vec::new();
    for entry in entries {
        require(
            entry.as_object().is_some_and(|o| {
                o.keys()
                    .all(|k| ["path", "lower", "upper", "step", "locked"].contains(&k.as_str()))
            }),
            "Unknown physical variable fields",
        )?;
        let path = entry["path"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("Variable path required"))?;
        require(
            allowed(path) && paths.insert(path),
            "Only unique supported physical variables may be optimized",
        )?;
        let parts = path.split('.').collect::<Vec<_>>();
        if let ["candidate", "lenses", n, key, _] = parts.as_slice() {
            let lens = initial["lenses"]
                .as_array()
                .and_then(|a| a.get(n.parse::<usize>().unwrap()))
                .ok_or_else(|| ApiError::invalid("Variable refers to an absent lens"))?;
            require(
                family_variable(lens["family"].as_str().unwrap_or("")) == Some(*key),
                "Cell variable does not belong to this physical family",
            )?;
        }
        let (lo, hi, step) = (
            number(&entry["lower"])?,
            number(&entry["upper"])?,
            number(&entry["step"])?,
        );
        require(
            lo < hi && step > 0.,
            "Increasing bounds and positive fabrication step required",
        )?;
        let actual = if let Some(p) = path.strip_prefix("candidate.") {
            get(initial, p)?
        } else {
            get(scene, path)?
        };
        let actual = number(actual)?;
        require(
            actual >= lo && actual <= hi,
            "Initial physical value is outside declared bounds",
        )?;
        if entry.get("locked").is_some_and(|v| !v.is_boolean()) {
            return Err(ApiError::invalid("Variable lock must be boolean"));
        }
        if entry["locked"] != true {
            let mut v = entry.clone();
            v["initial"] = json!(actual);
            result.push(v);
        }
    }
    require(
        result.len() <= 256,
        "At most256 unlocked physical variables are admitted",
    )?;
    Ok(result)
}
pub fn objectives(scene: &Value) -> Result<Vec<Value>> {
    let values = scene["optimization"]["objectives"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| ApiError::invalid("At least one explicit objective required"))?;
    for v in values {
        require(
            v.as_object().is_some_and(|o| {
                o.keys()
                    .all(|k| ["metric", "weight", "target", "sense", "scale"].contains(&k.as_str()))
            }),
            "Unknown objective fields",
        )?;
        let metric = v["metric"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("Metric required"))?;
        require(
            planar_metrics::metric_binding(metric).is_some(),
            "Unsupported objective metric",
        )?;
        for key in ["weight", "scale"] {
            if let Some(n) = v.get(key) {
                require(
                    number(n)? > 0.,
                    "Positive objective weight and scale required",
                )?;
            }
        }
        if let Some(target) = v.get("target") {
            number(target)?;
        }
        if let Some(sense) = v.get("sense") {
            require(
                matches!(sense.as_str(), Some("minimize" | "maximize")),
                "Invalid objective sense",
            )?;
        }
    }
    Ok(values.clone())
}
pub fn metric(result: &Value, name: &str, aggregation: &str, minimize: bool) -> Result<f64> {
    let rows = result["records"]
        .as_array()
        .filter(|r| !r.is_empty())
        .ok_or_else(|| ApiError::invalid("Evaluated records required"))?;
    if result["metrics"].get(name).is_some()
        && !rows.iter().all(|r| r["metrics"].get(name).is_some())
    {
        return number(&result["metrics"][name]);
    }
    let values = rows
        .iter()
        .map(|r| number(&r["metrics"][name]))
        .collect::<Result<Vec<_>>>()?;
    if aggregation == "worst_case" {
        return Ok(values
            .into_iter()
            .reduce(if minimize { f64::max } else { f64::min })
            .unwrap());
    }
    require(aggregation == "weighted", "Unsupported metric aggregation")?;
    let beams = result["scene"]["beams"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Exact evaluated beams required"))?;
    let mut sum = 0.;
    let mut weights = 0.;
    for (row, value) in rows.iter().zip(values) {
        let beam = beams
            .iter()
            .find(|b| b["id"] == row["beam_id"])
            .ok_or_else(|| ApiError::invalid("Metric beam identity absent"))?;
        let weight = number(&beam["weight"])?;
        require(weight >= 0., "Negative beam weight")?;
        sum += weight * value;
        weights += weight;
    }
    require(
        weights > 0. && sum.is_finite(),
        "Invalid metric weights or sum",
    )?;
    Ok(sum / weights)
}
pub fn score(
    result: &Value,
    objectives: &[Value],
    scales: &BTreeMap<String, f64>,
    aggregation: &str,
) -> Result<(f64, bool)> {
    let mut score = 0.;
    let mut targets = Vec::new();
    for objective in objectives {
        let name = objective["metric"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("Objective metric missing"))?;
        let minimize = objective["sense"]
            .as_str()
            .map(|s| s == "minimize")
            .unwrap_or_else(|| planar_metrics::MINIMIZED_METRICS.contains(&name));
        let value = metric(result, name, aggregation, minimize)?;
        let scale = match objective.get("scale") {
            Some(v) => number(v)?,
            None => *scales
                .get(name)
                .ok_or_else(|| ApiError::invalid("Baseline metric scale missing"))?,
        };
        let weight = objective
            .get("weight")
            .map(number)
            .transpose()?
            .unwrap_or(1.);
        require(scale > 0. && weight > 0., "Invalid objective normalization")?;
        score += (if minimize { -1. } else { 1. }) * value / scale * weight;
        if let Some(target) = objective.get("target") {
            let target = number(target)?;
            targets.push(if minimize {
                value <= target
            } else {
                value >= target
            });
        }
    }
    require(score.is_finite(), "Objective score overflow")?;
    Ok((score, !targets.is_empty() && targets.iter().all(|v| *v)))
}
/// Absolute edits of the original candidate. Previous proposals cannot accumulate.
pub fn candidate(
    scene: &Value,
    initial: &Value,
    specs: &[Value],
    vector: &[f64],
    evaluation: u64,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<(Value, Value)> {
    require(
        specs.len() == vector.len() && vector.iter().all(|v| v.is_finite()),
        "Physical vector shape differs",
    )?;
    let mut draft = scene.clone();
    let mut compiled = initial.clone();
    for (spec, value) in specs.iter().zip(vector) {
        let path = spec["path"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("Variable path missing"))?;
        require(allowed(path), "Unadmitted variable path")?;
        if !path.starts_with("candidate.") {
            set(&mut draft, path, json!(value))?;
        }
    }
    if draft["shared_aperture"] == true {
        let changed_rx = specs
            .iter()
            .any(|v| v["path"].as_str().is_some_and(|s| s.starts_with("rx.")));
        let (target, source) = if changed_rx {
            ("tx", "rx")
        } else {
            ("rx", "tx")
        };
        draft[target] = draft[source].clone();
    }
    for (spec, value) in specs.iter().zip(vector) {
        let path = spec["path"].as_str().unwrap();
        if path.starts_with("lenses.") {
            set(&mut compiled, path, json!(value))?;
        }
        if let Some(path) = path.strip_prefix("candidate.") {
            let tokens = path.split('.').collect::<Vec<_>>();
            let v = if matches!(tokens.as_slice(), ["lenses", _, "mask" | "state_index", _]) {
                json!(value.round_ties_even() as i64)
            } else {
                json!(value)
            };
            set(&mut compiled, path, v)?;
        }
    }
    let id = format!(
        "lens-search-{}-{evaluation:06}",
        scene["optimization"]["seed"]
    );
    compiled["id"] = json!(id);
    compiled["optimized_variables"] =
        json!(specs.iter().map(|v| v["path"].clone()).collect::<Vec<_>>());
    compiled["locked_variables"] = json!(
        scene["optimization"]["variables"]
            .as_array()
            .ok_or_else(|| ApiError::invalid("Variables absent"))?
            .iter()
            .filter(|v| v["locked"] == true)
            .map(|v| v["path"].clone())
            .collect::<Vec<_>>()
    );
    let compiled = planar_candidate::compile_candidate(&draft, Some(&compiled), &id, check)?;
    Ok((draft, compiled))
}
