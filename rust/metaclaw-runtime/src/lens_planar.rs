//! Managed planar worker. Numerical execution stays in metaclaw-lens;
//! this owner supplies cancellation, wall-time bounds and durable provenance.
use metaclaw_contracts::{ApiError, ErrorCode};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, ApiError>;
mod checkpoint;
pub(crate) use checkpoint::read as read_checkpoint;
pub(crate) const ARTIFACTS: [&str; 17] = [
    "scene.yaml",
    "candidate.yaml",
    "result.yaml",
    "metrics.yaml",
    "fields.npz",
    "fields.csv",
    "weights.csv",
    "geometry.csv",
    "lens.stl",
    "geometry.npz",
    "pattern.yaml",
    "pattern.csv",
    "infill.csv",
    "cell-states.csv",
    "unit-cell-table.yaml",
    "trace.yaml",
    "distant-focus.npz",
];
fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}
fn progress(path: &Path, value: &Value) -> Result<()> {
    let temp = path.with_extension("pending");
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    serde_json::to_writer(&mut f, value).map_err(|e| invalid(e.to_string()))?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    drop(f);
    fs::rename(temp, path)?;
    Ok(())
}
struct SearchOwner<'a> {
    dir: &'a Path,
    input: &'a Value,
    identity: &'a Value,
    started: Instant,
    limit: Duration,
    selection: crate::lens_model::Selection,
}
impl metaclaw_lens::planar_search::Hooks for SearchOwner<'_> {
    fn elapsed_seconds(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }
    fn check(&mut self) -> Result<()> {
        if self.dir.join("cancel.json").exists() {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "Planar ADO cancelled; checkpoint retained",
            ));
        }
        if self.started.elapsed() > self.limit {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "Planar ADO deadline exceeded; checkpoint retained",
            ));
        }
        Ok(())
    }
    fn progress(&mut self, v: &Value) -> Result<()> {
        let mut row = self.identity.clone();
        row["progress"] = v.clone();
        progress(&self.dir.join("progress.json"), &row)
    }
    fn retain(&mut self, v: &Value) -> Result<()> {
        let mut row = self.identity.clone();
        row["search"] = v.clone();
        progress(&self.dir.join("search-progress.json"), &row)
    }
    fn checkpoint(&mut self, r: &Value, s: &Value) -> Result<()> {
        checkpoint::save(self.dir, self.input, r, s)
    }
    fn propose(&mut self, v: &Value) -> Result<(Value, Value)> {
        let s = self.selection.clone();
        crate::lens_model::propose(&s, v, &mut || self.check())
    }
}
pub(crate) fn run(dir: &Path, input: &Value, identity: &Value) -> Result<()> {
    use metaclaw_lens::planar_result::{EvaluationIdentity, evaluate, validate_result};
    let started = Instant::now();
    let seconds = input["scene"]["optimization"]["max_seconds"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0. && *v <= 86400.)
        .ok_or_else(|| invalid("Explicit bounded evaluator time required"))?;
    let deadline = Duration::from_secs_f64(seconds);
    let run_id = input["run_id"]
        .as_str()
        .ok_or_else(|| invalid("Run identity required"))?;
    let progress_failure = RefCell::new(None);
    let mut check = || -> Result<()> {
        if let Some(error) = progress_failure.borrow_mut().take() {
            return Err(error);
        }
        if dir.join("cancel.json").exists() {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "Planar evaluation cancelled",
            ));
        }
        if started.elapsed() > deadline {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "Planar evaluator exceeded declared wall-time budget",
            ));
        }
        Ok(())
    };
    check()?;
    crate::atomic_json_new(&dir.join("worker-started.json"), identity)?;
    let candidate_id = format!("{run_id}-design");
    let created = super::lens_jobs::utc_iso(
        input["accepted_unix_ms"]
            .as_u64()
            .ok_or_else(|| invalid("Acceptance time required"))?,
    )?;
    let mut distant_arrays = None;
    let mut result = if input["action"] == "distant_focus" {
        let complete = metaclaw_lens::distant::run(
            &input["scene"],
            EvaluationIdentity {
                run_id,
                new_candidate_id: &candidate_id,
                created_at: &created,
            },
            input["job_memory_limit_bytes"]
                .as_u64()
                .ok_or_else(|| invalid("Distant memory budget absent"))? as usize,
            &mut check,
            &mut |p| {
                let mut receipt = identity.clone();
                receipt["progress"] = p;
                progress(&dir.join("progress.json"), &receipt)
            },
        )?;
        distant_arrays = Some(complete.arrays);
        complete.result
    } else if input["action"] == "optimize" {
        let selection: crate::lens_model::Selection =
            serde_json::from_value(input["model_selection"].clone())
                .map_err(|_| invalid("Saved planar ADO model is required"))?;
        selection.validate()?;
        let public = selection.public_context();
        let mut owner = SearchOwner {
            dir,
            input,
            identity,
            started,
            limit: deadline,
            selection,
        };
        metaclaw_lens::planar_search::optimize_with_fidelity(
            &input["scene"],
            &public,
            run_id,
            &created,
            input["solver"].as_str().ok_or_else(|| invalid("Requested search solver required"))?,
            &mut owner,
        )?
    } else {
        let solver = input["solver"]
            .as_str()
            .ok_or_else(|| invalid("Solver identity required"))?;
        let evaluate = match solver {
            "analytical" => evaluate,
            "pngf" => metaclaw_lens::pngf_result::evaluate,
            "hybrid" => metaclaw_lens::pngf_result::evaluate_hybrid,
            _ => return Err(invalid("Unsupported planar solver")),
        };
        evaluate(
            &input["scene"],
            None,
            EvaluationIdentity {
                run_id,
                new_candidate_id: &candidate_id,
                created_at: &created,
            },
            &mut check,
            &mut |p| {
                let mut receipt = identity.clone();
                receipt["progress"] = p;
                if let Err(error) = progress(&dir.join("progress.json"), &receipt) {
                    *progress_failure.borrow_mut() = Some(error);
                }
            },
        )?
    };
    result["provenance"]["fresh_evaluation_id"] = result["run_id"].clone();
    result["provenance"]["candidate_result_cache_used"] = json!(false);
    result["run_id"] = json!(run_id);
    result["requested_solver"] = input["solver"].clone();
    result["action"] = input["action"].clone();
    result["search_mode"] = json!("ado");
    result["runtime"] = json!({"dispatch_counter":input["dispatch_counter"],"fresh_solve":true,"source_binding":input["source_binding"],"backend":format!("rust_planar_{}",input["solver"].as_str().unwrap()),"worker_pid":identity["worker_pid"],"worker_executable":identity["worker_executable"]});
    result["runtime"]["fresh_evaluation_count"] = if input["action"] == "optimize" {
        result["search"]["evaluations"].clone()
    } else if input["action"] == "distant_focus" {
        metaclaw_lens::distant::estimate(&input["scene"])?["fresh_configurations"].clone()
    } else if input["solver"] == "hybrid" {
        json!(2)
    } else {
        json!(1)
    };
    validate_result(&result, Some(run_id), Some(&input["scene"]))?;
    check()?;
    if let Some(arrays) = distant_arrays {
        let mut complete = metaclaw_lens::distant_result::Complete { result, arrays };
        metaclaw_lens::distant_outputs::save(&dir.join("outputs"), &mut complete)?;
    } else {
        metaclaw_lens::planar_outputs::save(&dir.join("outputs"), &mut result)?;
    }
    check()?;
    verify_bundle(dir, input)?;
    check()?;
    Ok(())
}

pub(crate) fn verify_bundle(
    job: &Path,
    input: &Value,
) -> Result<(Value, std::collections::BTreeMap<String, Vec<u8>>)> {
    crate::field_view::no_links(job).map_err(|e| invalid(e.to_string()))?;
    let base = job.canonicalize()?;
    let directory = job.join("outputs");
    crate::field_view::no_links(&directory).map_err(|e| invalid(e.to_string()))?;
    if directory.canonicalize()?.parent() != Some(base.as_path()) {
        return Err(invalid("Planar outputs escape owned job"));
    }
    let bundle = metaclaw_lens::planar_outputs::verified_bundle(&directory)?;
    let result = &bundle.result;
    metaclaw_lens::planar_result::validate_result(
        result,
        input["run_id"].as_str(),
        Some(&input["scene"]),
    )?;
    if input["schema"] != "metaclaw.lens-job/1"
        || !matches!(
            input["action"].as_str(),
            Some("evaluate" | "optimize" | "distant_focus")
        )
        || !crate::lens_jobs::valid_solver(
            &input["scene"],
            input["action"].as_str().unwrap_or(""),
            input["solver"].as_str().unwrap_or(""),
        )
        || input["search_mode"] != "ado"
        || result["action"] != input["action"]
        || result["requested_solver"] != input["solver"]
        || result["fidelity"] != input["solver"]
        || result["search_mode"] != "ado"
        || result["runtime"]["fresh_solve"] != true
        || result["runtime"]["backend"]
            != format!("rust_planar_{}", input["solver"].as_str().unwrap_or(""))
        || result["runtime"]["dispatch_counter"] != input["dispatch_counter"]
        || result["runtime"]["source_binding"] != input["source_binding"]
        || input["dispatch_counter"].as_u64().is_none_or(|v| v == 0)
    {
        return Err(invalid(
            "Planar result owner, source or fresh counter differs",
        ));
    }
    let expected = if input["action"] == "optimize" {
        &result["search"]["evaluations"]
    } else if input["action"] == "distant_focus" {
        &metaclaw_lens::distant::estimate(&input["scene"])?["fresh_configurations"]
    } else if input["solver"] == "hybrid" {
        &json!(2)
    } else {
        &json!(1)
    };
    if (input["action"] == "optimize" || result["runtime"].get("fresh_evaluation_count").is_some())
        && result["runtime"]["fresh_evaluation_count"] != *expected
    {
        return Err(invalid("Planar fresh evaluation counter absent"));
    }
    if input["action"] == "optimize"
        && (result["provenance"]["fresh_evaluation_id"]
            .as_str()
            .is_none()
            || result["search"]["model_selection"]["model"] != input["model_selection"]["model"]
            || result["search"]["fresh_final_evaluation"]["fresh_evaluation_id"]
                != result["provenance"]["fresh_evaluation_id"])
    {
        return Err(invalid("Search model or fresh solve identity differs"));
    }
    Ok((
        bundle.result,
        bundle
            .files
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect(),
    ))
}
