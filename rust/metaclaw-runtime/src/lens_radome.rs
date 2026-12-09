//! Managed square-cap scalar evaluation with the shared owned process lifecycle.
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_lens::radome_search::Hooks;
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    fs,
    io::Write,
    path::Path,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, ApiError>;
fn progress(path: &Path, value: &Value) -> Result<()> {
    let temp = path.with_extension("pending");
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temp)?;
    serde_json::to_writer(&mut file, value).map_err(|e| ApiError::invalid(e.to_string()))?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    drop(file);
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
impl Hooks for SearchOwner<'_> {
    fn elapsed_seconds(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }
    fn check(&mut self) -> Result<()> {
        if self.dir.join("cancel.json").exists() {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "ADO cancelled by user; completed checkpoints remain available",
            ));
        }
        if self.started.elapsed() > self.limit {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "ADO wall-time allowance exhausted; completed checkpoints remain available",
            ));
        }
        Ok(())
    }
    fn progress(&mut self, value: &Value) -> Result<()> {
        let mut row = self.identity.clone();
        row["progress"] = value.clone();
        progress(&self.dir.join("progress.json"), &row)
    }
    fn retain(&mut self, value: &Value) -> Result<()> {
        let mut row = self.identity.clone();
        row["search"] = value.clone();
        progress(&self.dir.join("search-progress.json"), &row)
    }
    fn checkpoint(&mut self, result: &Value, search: &Value) -> Result<()> {
        if !metaclaw_contracts::hemisphere::same_json(&result["source_scene"], &self.input["scene"])
            || result["candidate"]["control"] != "design"
            || result["evaluation"]["full_grid_evaluated"] != true
            || result["evaluation"]["probe_count"] != 1
        {
            return Err(ApiError::invalid(
                "Only an exact owned complete target-only design may become a checkpoint",
            ));
        }
        let mut best = result.clone();
        best["run_id"] = self.input["run_id"].clone();
        best["artifacts"] = json!([]);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| ApiError::invalid(e.to_string()))?
            .as_millis() as u64;
        let value = json!({"schema":"metahz.lens-radome-checkpoint/v1","run_id":self.input["run_id"],"candidate_id":best["candidate_id"],"source_scene":self.input["scene"],"best_result":best,"search":search,"created_at":crate::lens_jobs::utc_iso(stamp)?,"complete":false,"status":"Intermediate fully evaluated scalar candidate; no completed ADO result"});
        let data = metaclaw_contracts::yaml_output::encode(&value, 8 * 1024 * 1024)?;
        let temporary = self.dir.join("radome-checkpoint.pending");
        {
            let mut f = fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temporary)?;
            f.write_all(data.as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(temporary, self.dir.join("radome-checkpoint.yaml"))?;
        Ok(())
    }
    fn propose(&mut self, value: &Value) -> Result<(Value, Value)> {
        let selection = self.selection.clone();
        crate::lens_model::propose(&selection, value, &mut || self.check())
    }
}
pub(crate) fn run(dir: &Path, input: &Value, identity: &Value) -> Result<()> {
    let started = Instant::now();
    let scene = metaclaw_lens::radome_contract::validate_scene(&input["scene"])?;
    let limit = Duration::from_secs_f64(scene["optimization"]["max_seconds"].as_f64().unwrap());
    let run = input["run_id"]
        .as_str()
        .ok_or_else(|| ApiError::invalid("Run identity required"))?;
    let failures = RefCell::new(None);
    let mut check = || -> Result<()> {
        if let Some(error) = failures.borrow_mut().take() {
            return Err(error);
        }
        if dir.join("cancel.json").exists() {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "Procedural radome cancelled",
            ));
        }
        if started.elapsed() > limit {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "Procedural radome exceeded its declared wall-time allowance",
            ));
        }
        Ok(())
    };
    check()?;
    crate::atomic_json_new(&dir.join("worker-started.json"), identity)?;
    let mut result = if input["action"] == "optimize" {
        let selection: crate::lens_model::Selection =
            serde_json::from_value(input["model_selection"].clone())
                .map_err(|_| ApiError::invalid("Exact saved model selection required"))?;
        selection.validate()?;
        let model = selection.model.clone();
        let mut owner = SearchOwner {
            dir,
            input,
            identity,
            started,
            limit,
            selection,
        };
        metaclaw_lens::radome_search::optimize(&scene, &model, run, &mut owner)?
    } else {
        metaclaw_lens::radome::evaluate(
            &scene,
            None,
            &format!("{run}-design"),
            true,
            &mut check,
            &mut |value| {
                let mut record = identity.clone();
                record["progress"] = value;
                if let Err(error) = progress(&dir.join("progress.json"), &record) {
                    *failures.borrow_mut() = Some(error);
                }
            },
        )?
    };
    result["run_id"] = json!(run);
    result["requested_solver"] = json!("analytical");
    result["action"] = input["action"].clone();
    result["search_mode"] = json!("ado");
    result["runtime"] = json!({"dispatch_counter":input["dispatch_counter"],"fresh_solve":true,"source_binding":input["source_binding"],"backend":"rust_procedural_radome_analytical","worker_pid":identity["worker_pid"],"worker_executable":identity["worker_executable"]});
    result["runtime"]["fresh_evaluation_count"] = if input["action"] == "optimize" {
        result["search"]["evaluations"].clone()
    } else {
        json!(1)
    };
    check()?;
    metaclaw_lens::radome_result::save(&dir.join("outputs"), &mut result)?;
    check()?;
    Ok(())
}
