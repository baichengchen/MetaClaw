//! Retained family-plan readback only: no propagation, process or CUDA context.
use metaclaw_harp::whole_device::{
    original::{Limits, OriginalFamily},
    window,
    window_dispatcher::{self, Settings},
    window_evidence::WindowEvidence,
    window_plan::SavedPlan,
    window_selection::{self, Origin},
    worker,
};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
fn read(p: &Path) -> Result<Value, String> {
    worker::checked(p)?;
    if p.metadata().map_err(|e| e.to_string())?.len() > 32 << 20 {
        return Err("readback document cap".into());
    }
    serde_json::from_slice(&std::fs::read(p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 5 {
        return Err("CONFIG READY SAVED_PLAN NEW_OUTPUT".into());
    }
    let out = Path::new(&a[4]);
    std::fs::create_dir(out)?;
    let start = Instant::now();
    let work = (|| -> Result<Value, String> {
        let c = read(Path::new(&a[1]))?;
        let ready = read(Path::new(&a[2]))?;
        let identity = &ready["runtime_identity"];
        if c["schema"] != "metaclaw.finite-window-family-worker-config/1"
            || identity["device"] != c["device"]
            || identity["package_identity"] != c["package_identity"]
            || ready["event"] != "ready"
        {
            return Err("retained ready/config binding".into());
        }
        let model = OriginalFamily::load(
            Path::new(c["model_path"].as_str().ok_or("model path")?),
            c["family_id"].as_str().ok_or("family")?,
            Limits::default(),
        )?;
        let evidence = WindowEvidence::load(
            Path::new(c["bundle_path"].as_str().ok_or("bundle path")?),
            &model,
        )?;
        let settings = Settings {
            logical_mode: c["mode"].as_str().ok_or("mode")?,
            reduction_implementation: c["reduction_implementation"].as_str().ok_or("reduction")?,
            runtime_identity: identity,
            maximum_host_bytes: 768 << 20,
            maximum_native_workspace_bytes: 640 << 20,
            window: window::Limits::default(),
        };
        let expected =
            window_dispatcher::saved_identity(&model, &evidence, &c["query"], &settings)?;
        let saved = SavedPlan::load(Path::new(&a[3]), &expected, &model, &evidence, 64 << 20)?;
        let selection = window_selection::select(
            saved.record(),
            &expected,
            settings.logical_mode,
            settings.reduction_implementation,
            c["query"]["expected_evaluations"].as_u64().ok_or("count")? as usize,
            Origin::Persisted,
        )?;
        if selection["selected"] != ready["admission"]["selected_implementation"] {
            return Err("saved selection changed".into());
        }
        let mut wrong = expected.clone();
        wrong["runtime"]["device"] = json!("cpu");
        let wrong_device_refused =
            SavedPlan::load(Path::new(&a[3]), &wrong, &model, &evidence, 64 << 20).is_err();
        if !wrong_device_refused {
            return Err("wrong backend admitted".into());
        }
        Ok(
            json!({"passed":true,"selection":selection,"wrong_device_refused":true,"historical_planning_solve_count":saved.record()["planning_solve_count"],"operational_planning_solve_count":0,"fresh_solve_count":0,"gpu_calls":0,"full_grid_steps":0,"reference_arrays_replayed":true,"scope":"exact retained model/query/runtime binding and original numerical selection; no new worker or installed claim"}),
        )
    })();
    let mut result = work.unwrap_or_else(
        |error| json!({"passed":false,"error":error,"gpu_calls":0,"full_grid_steps":0}),
    );
    result["elapsed_s"] = json!(start.elapsed().as_secs_f64());
    std::fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&result)?)?;
    println!(
        "{}",
        json!({"passed":result["passed"],"error":result.get("error"),"gpu_calls":0})
    );
    if result["passed"] != true {
        return Err("saved plan replay refused".into());
    }
    Ok(())
}
