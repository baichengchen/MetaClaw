//! Immutable result admission for the original scalar square-cap model.
//! This verifies recorded values and source geometry; it performs no field solve.
use crate::radome_contract as contract;
use metaclaw_contracts::{ApiError, hemisphere::same_json};
use serde_json::{Value, json};
type Result<T> = std::result::Result<T, ApiError>;
pub const ARTIFACTS: [&str; 6] = [
    "scene.yaml",
    "candidate.yaml",
    "metrics.yaml",
    "fields.npz",
    "fields.csv",
    "result.yaml",
];
pub const FIELDS_SCHEMA: &str = "metahz.lens-procedural-radome-fields/v1";
pub fn artifacts(action: &str) -> Vec<&'static str> {
    let mut names = ARTIFACTS.to_vec();
    if action == "optimize" {
        names.push("trace.yaml");
    }
    names
}
fn require(test: bool, message: &str) -> Result<()> {
    if test {
        Ok(())
    } else {
        Err(ApiError::invalid(message))
    }
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| ApiError::invalid("Finite scalar result value required"))
}
/// Schema-specific identities of the v1 and v2 procedural radome.
struct Ids {
    result: &'static str,
    candidate: &'static str,
    representation: &'static str,
    surface_rule: &'static str,
}
impl Ids {
    fn of(v2: bool) -> Self {
        if v2 {
            Self {
                result: contract::RESULT_SCHEMA_V2,
                candidate: contract::CANDIDATE_SCHEMA_V2,
                representation: crate::radome::REPRESENTATION_V2,
                surface_rule: crate::radome::SURFACE_RULE_V2,
            }
        } else {
            Self {
                result: contract::RESULT_SCHEMA,
                candidate: contract::CANDIDATE_SCHEMA,
                representation: "quantized_spherical_cap_height_function",
                surface_rule: "one_midpoint_per_logical_cell",
            }
        }
    }
}
/// Logical cell count of an admitted scene.
fn cell_count(s: &Value) -> u64 {
    if contract::is_v2(s) {
        crate::radome_design::CELL_COUNT
    } else {
        s["grid_shape"][0].as_u64().unwrap() * s["grid_shape"][1].as_u64().unwrap()
    }
}
/// A v2 result binds the embedded design asset revision and the scene's options.
fn validate_design_binding(r: &Value, s: &Value) -> Result<()> {
    let d = crate::radome_design::design()?;
    let e = &r["evaluation"];
    require(
        e["design_id"] == crate::radome_design::DESIGN_ID
            && e["design_revision_utc"] == d.revision_utc.as_str()
            && e["design_status"] == d.status.as_str()
            && e["design_profile"] == s["design"]["profile"]
            && e["cell_response"] == s["solver"]["cell_response"]
            && e["ring_count"].as_u64() == Some(d.tessellation.rings.len() as u64)
            && r["provenance"]["model"] == crate::radome::MODEL_V2,
        "Procedural result was produced with a different radome design asset or options",
    )
}
pub fn validate_result(r: &Value, run_id: Option<&str>, scene: Option<&Value>) -> Result<()> {
    let s = contract::validate_scene(&r["scene"])?;
    let v2 = contract::is_v2(&s);
    let ids = Ids::of(v2);
    require(
        r["schema"] == ids.result
            && r["fidelity"] == "analytical"
            && r["requested_solver"] == "analytical"
            && matches!(r["action"].as_str(), Some("evaluate" | "optimize"))
            && r["search_mode"] == "ado",
        "Expected an explicit procedural analytical evaluation",
    )?;
    require(
        r["run_id"]
            .as_str()
            .is_some_and(|v| !v.is_empty() && v.len() <= 128)
            && run_id.is_none_or(|v| r["run_id"] == v)
            && scene.is_none_or(|v| same_json(v, &s))
            && same_json(&r["source_scene"], &s),
        "Procedural result differs from its immutable input",
    )?;
    let c = &r["candidate"];
    let keys = [
        "schema",
        "id",
        "representation",
        "control",
        "coefficients_rad",
    ];
    require(
        c.as_object()
            .is_some_and(|o| o.len() == keys.len() && keys.iter().all(|k| o.contains_key(*k)))
            && c["schema"] == ids.candidate
            && c["control"] == "design"
            && c["representation"] == ids.representation
            && c["id"]
                .as_str()
                .is_some_and(|v| !v.is_empty() && v.len() <= 200)
            && r["candidate_id"] == c["id"],
        "Invalid compact procedural candidate identity",
    )?;
    contract::validate_coefficient_values(&s, &c["coefficients_rad"])?;
    let count = cell_count(&s);
    let evidence = &r["evaluation"];
    require(
        evidence["physical_cell_count"].as_u64() == Some(count)
            && evidence["evaluated_cell_count"].as_u64() == Some(count)
            && evidence["full_grid_evaluated"] == true
            && evidence["full_wave"] == false
            && evidence["surface_rule"] == ids.surface_rule
            && evidence["complex_dtype"] == "complex128",
        "Procedural result lacks a complete logical-cell evaluation",
    )?;
    if v2 {
        validate_design_binding(r, &s)?;
    }
    let target = &s["target_m"];
    let points: Vec<[f64; 3]> = s["observation"]["offsets_m"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| std::array::from_fn(|i| target[i].as_f64().unwrap() + v[i].as_f64().unwrap()))
        .collect();
    require(
        same_json(&r["observation"]["points_m"], &json!(points))
            && evidence["probe_count"].as_u64() == Some(points.len() as u64),
        "Procedural observation coordinates differ",
    )?;
    for kind in ["bare", "lens"] {
        for part in ["real", "imag"] {
            let values = r["observation"][kind][part]
                .as_array()
                .ok_or_else(|| ApiError::invalid("Complex field array required"))?;
            require(values.len() == points.len(), "Scalar field count differs")?;
            for value in values {
                number(value)?;
            }
        }
        let re = number(&r["observation"][kind]["real"][0])?;
        let im = number(&r["observation"][kind]["imag"][0])?;
        let intensity = re * re + im * im;
        let metric = number(
            &r["metrics"][if kind == "bare" {
                "bare_target_intensity"
            } else {
                "target_intensity"
            }],
        )?;
        require(
            (metric - intensity).abs() <= metric.abs().max(intensity.abs()) * 1e-12,
            "Target intensity differs from its scalar field",
        )?;
    }
    number(&r["metrics"]["target_enhancement_dB"])?;
    require(
        number(&r["metrics"]["local_slab_transmission_fraction"])? >= 0.,
        "Invalid slab transmission metric",
    )?;
    for key in [
        "elapsed_seconds",
        "geometry_wall_seconds",
        "probe_wall_seconds",
    ] {
        require(
            number(&evidence[key])? >= 0.,
            "Invalid recorded evaluation duration",
        )?;
    }
    require(
        r["provenance"]["scientific_validation"] == false
            && r["provenance"]["calibrated"] == false
            && if v2 {
                same_json(
                    &r["limitations"],
                    &json!(crate::radome::limitations_v2(
                        crate::radome_design::design()?
                    )),
                )
            } else {
                r["limitations"]
                    .as_array()
                    .is_some_and(|a| a.len() == 9 && a.iter().all(Value::is_string))
            },
        "Scalar fidelity limitations missing",
    )?;
    require(
        same_json(
            &r["geometry_preview"],
            &crate::radome::geometry_preview(&s, c)?,
        ),
        "Preview differs from its compact physical candidate",
    )?;
    require(
        r["artifacts"] == json!(artifacts(r["action"].as_str().unwrap())),
        "Required scalar artifact roster differs",
    )?;
    if r["action"] == "optimize" {
        validate_search(r, &s)?;
    }
    Ok(())
}
fn validate_search(r: &Value, s: &Value) -> Result<()> {
    let search = &r["search"];
    let trace = search["trace"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Complete ADO trace required"))?;
    require(
        (5..=s["optimization"]["max_evaluations"].as_u64().unwrap() as usize)
            .contains(&trace.len())
            && search["evaluations"].as_u64() == Some(trace.len() as u64)
            && search["maximum"] == s["optimization"]["max_evaluations"]
            && search["mode"] == "ado"
            && search["final_fresh_evaluation"] == true,
        "Incomplete ADO trace",
    )?;
    require(
        trace[0]["kind"] == "no_lens"
            && trace[1]["kind"] == "uniform_control"
            && trace[2]["kind"] == "initialization",
        "ADO baselines missing",
    )?;
    require(
        trace.last().unwrap()["kind"] == "fresh_final"
            && trace.last().unwrap()["candidate_id"] == r["candidate_id"]
            && same_json(
                &trace.last().unwrap()["coefficients_rad"],
                &r["candidate"]["coefficients_rad"],
            )
            && same_json(&trace.last().unwrap()["metrics"], &r["metrics"])
            && search["best_score"] == r["metrics"]["target_intensity"],
        "Fresh ADO final differs from recorded winner",
    )?;
    let mut candidates = std::collections::BTreeMap::new();
    for (i, row) in trace.iter().enumerate() {
        require(
            row["evaluation"].as_u64() == Some(i as u64 + 1),
            "ADO evaluation sequence differs",
        )?;
        let values = contract::validate_coefficient_values(s, &row["coefficients_rad"])?;
        let id = row["candidate_id"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("Candidate ID missing"))?;
        number(&row["score"])?;
        require(
            row["score"] == row["metrics"]["target_intensity"],
            "ADO score differs from metric",
        )?;
        if i >= 2 && i + 1 < trace.len() {
            require(
                i == 2 || row["kind"] == "ado_proposal",
                "Unexpected search execution",
            )?;
            require(
                row["evaluation_evidence"]["full_grid_evaluated"] == true
                    && row["evaluation_evidence"]["evaluated_cell_count"]
                        == r["evaluation"]["physical_cell_count"]
                    && row["evaluation_evidence"]["probe_count"] == 1,
                "Search candidate lacks complete target-only evaluation",
            )?;
            require(
                candidates.values().all(|v| v != &values) && !candidates.contains_key(id),
                "Duplicate fresh design evaluation",
            )?;
            candidates.insert(id.to_owned(), values);
        }
    }
    require(
        candidates
            .get(r["candidate_id"].as_str().unwrap())
            .is_some_and(|v| same_json(&json!(v), &r["candidate"]["coefficients_rad"])),
        "Final candidate was not evaluated by ADO",
    )?;
    let proposals = search["proposals"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("ADO model receipts missing"))?;
    require(
        !proposals.is_empty()
            && proposals.len()
                <= (s["optimization"]["max_evaluations"].as_u64().unwrap() as usize - 4) * 3,
        "Invalid proposal count",
    )?;
    require(
        proposals
            .iter()
            .filter(|p| p["status"] == "evaluated")
            .count()
            == trace.len() - 4,
        "Proposal/evaluation counts differ",
    )?;
    Ok(())
}
pub fn save(directory: &std::path::Path, result: &mut Value) -> Result<()> {
    let names = artifacts(result["action"].as_str().unwrap_or(""));
    crate::outputs::save_scalar(directory, result, FIELDS_SCHEMA, validate_result, &names)
}

/// A checkpoint is a complete target-only candidate, never a completed search.
pub fn validate_checkpoint(v: &Value, run: &str, scene: &Value) -> Result<()> {
    let s = contract::validate_scene(scene)?;
    let ids = Ids::of(contract::is_v2(&s));
    let r = &v["best_result"];
    require(
        v["schema"] == "metahz.lens-radome-checkpoint/v1"
            && v["complete"] == false
            && v["run_id"] == run
            && r["run_id"] == run
            && same_json(&v["source_scene"], &s)
            && same_json(&r["source_scene"], &s)
            && same_json(&r["scene"], &s)
            && r["schema"] == ids.result
            && v["candidate_id"] == r["candidate_id"]
            && r["candidate"]["id"] == r["candidate_id"]
            && r["candidate"]["control"] == "design"
            && r["candidate"]["schema"] == ids.candidate
            && r["candidate"]["representation"] == ids.representation,
        "Checkpoint source/candidate identity differs",
    )?;
    contract::validate_coefficient_values(&s, &r["candidate"]["coefficients_rad"])?;
    let n = cell_count(&s);
    require(
        r["evaluation"]["physical_cell_count"].as_u64() == Some(n)
            && r["evaluation"]["evaluated_cell_count"].as_u64() == Some(n)
            && r["evaluation"]["full_grid_evaluated"] == true
            && r["evaluation"]["full_wave"] == false
            && r["evaluation"]["probe_count"] == 1
            && same_json(&r["observation"]["points_m"], &json!([s["target_m"]])),
        "Checkpoint lacks complete target-only fields",
    )?;
    if contract::is_v2(&s) {
        validate_design_binding(r, &s)?;
    }
    for (kind, metric) in [
        ("bare", "bare_target_intensity"),
        ("lens", "target_intensity"),
    ] {
        for part in ["real", "imag"] {
            require(
                r["observation"][kind][part]
                    .as_array()
                    .is_some_and(|a| a.len() == 1),
                "Checkpoint field shape differs",
            )?;
        }
        let re = number(&r["observation"][kind]["real"][0])?;
        let im = number(&r["observation"][kind]["imag"][0])?;
        let actual = number(&r["metrics"][metric])?;
        let field = re * re + im * im;
        require(
            (actual - field).abs() <= 1e-20_f64.max(1e-8 * actual.abs().max(field.abs())),
            "Checkpoint metric differs from field",
        )?;
    }
    let trace = v["search"]["trace"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Checkpoint trace missing"))?;
    require(
        v["search"]["mode"] == "ado"
            && v["search"]["complete"] == false
            && (3..=s["optimization"]["max_evaluations"].as_u64().unwrap() as usize)
                .contains(&trace.len())
            && v["search"]["evaluations"].as_u64() == Some(trace.len() as u64)
            && trace.iter().any(|row| {
                row["candidate_id"] == r["candidate_id"]
                    && same_json(
                        &row["coefficients_rad"],
                        &r["candidate"]["coefficients_rad"],
                    )
            }),
        "Checkpoint search trace differs",
    )?;
    Ok(())
}
