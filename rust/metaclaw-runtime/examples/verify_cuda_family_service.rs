//! Source Service API for a retained CUDA-qualified family plan.
//! One new selected result and zero-solve restart readback; cancellation is retained in the separate native gate.
use metaclaw_runtime::whole_device_service::{Config, CudaFamilyDeployment, Service};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
fn save(root: &Path, name: &str, v: &Value) -> Result<(), String> {
    metaclaw_runtime::atomic_json_new(&root.join(name), v).map_err(|e| e.to_string())
}
fn run() -> Result<(), String> {
    let args = std::env::args_os().collect::<Vec<_>>();
    if args.len() != 4 {
        return Err("CUDA_DEPLOYMENT CONFIG NEW_OUTPUT".into());
    }
    let deployment: CudaFamilyDeployment =
        serde_json::from_slice(&fs::read(&args[1]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let worker = deployment.worker.clone();
    let cfg = PathBuf::from(&args[2]);
    let root = PathBuf::from(&args[3]);
    fs::create_dir(&root).map_err(|e| e.to_string())?;
    let c = metaclaw_harp::whole_device::worker::read_configuration(&cfg)?;
    if c["schema"] != "metaclaw.finite-window-family-worker-config/1"
        || c["mode"] != "adaptive"
        || c["device"] != "cuda"
        || c["reduction_implementation"] != "auto"
        || c["saved_plan"].is_null()
    {
        return Err("only the exact retained CUDA family selection check is admitted".into());
    }
    let family = c["family_id"].as_str().ok_or("family")?;
    let config = Config {
        root: root.join("service"),
        worker: worker.clone(),
        finite_window_worker: None,
        finite_window_family_worker: None,
        finite_window_family_cuda: Some(deployment),
        families: BTreeMap::from([(family.into(), cfg)]),
        browser_origin: None,
    };
    let start = Instant::now();
    let mut service = Service::open(config.clone())?;
    let operation = (|| -> Result<Value, String> {
        let catalogue = service.capabilities();
        let request = json!({"query":c["query"],"settings":{"harp_mode":"adaptive","reduction_implementation":"auto"}});
        let mut wrong = request.clone();
        wrong["query"]["width_mm"] = json!(10.5);
        if service.dispatch("evaluations", true, wrong).is_ok() {
            return Err("different fixed query admitted".into());
        }
        let mut wrong = request.clone();
        wrong["settings"]["harp_mode"] = json!("direct");
        if service.dispatch("evaluations", true, wrong).is_ok() {
            return Err("different mode admitted".into());
        }
        if fs::read_dir(config.root.join("owners"))
            .map_err(|e| e.to_string())?
            .next()
            .is_some()
        {
            return Err("refused request launched a process".into());
        }
        let job = service.dispatch("evaluations", true, request)?;
        let id = job["id"].as_str().ok_or("id")?;
        let row = loop {
            let row = service.dispatch(&format!("jobs/{id}"), false, json!({}))?;
            if !matches!(
                row["status"].as_str(),
                Some("queued" | "running" | "cancelling")
            ) {
                break row;
            }
            if start.elapsed() > Duration::from_secs(100) {
                return Err("source service check outer deadline".into());
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        save(&root, "JOB.json", &row)?;
        if row["status"] != "succeeded" {
            return Err(format!("family service terminal: {}", row["error"]));
        }
        if row["event"]["result"]["implementation_mode"] != "whole_device_window"
            || row["event"]["result"]["actual_device"] != "cpu"
            || row["event"]["result"]["planning"]["historical_planning_solve_count"] != 5
            || row["event"]["result"]["planning"]["persisted_plan_reuse"] != true
            || row["event"]["result"]["evidence"]["fresh_solve_count"] != 1
            || row["event"]["result"]["evidence"]["full_grid_update_calls_this_evaluation"] != 0
            || row["event"]["result"]["evidence"]["planning_solve_count"] != 0
        {
            return Err("unexpected work or counter".into());
        }
        Ok(
            json!({"catalogue":catalogue,"row":row,"changed_query_refused_before_launch":true,"changed_mode_refused_before_launch":true}),
        )
    })();
    let close = service.close();
    drop(service);
    save(
        &root,
        "CLOSE.json",
        &json!({"close":close,"error":operation.as_ref().err()}),
    )?;
    let mut result = operation?;
    if close.as_ref().is_err() || close.as_ref().unwrap()["cleanup_verified"] != true {
        return Err("source service close not verified".into());
    }
    result["close"] = close?;
    let before = fs::read_dir(config.root.join("owners"))
        .map_err(|e| e.to_string())?
        .count();
    let mut reopened = Service::open(config.clone())?;
    let replay = reopened.dispatch(
        &format!("jobs/{}", result["row"]["id"].as_str().ok_or("id")?),
        false,
        json!({}),
    );
    let second_close = reopened.close();
    drop(reopened);
    result["reopen_close"] = second_close?;
    if replay? != result["row"]
        || fs::read_dir(config.root.join("owners"))
            .map_err(|e| e.to_string())?
            .count()
            != before
        || result["reopen_close"]["cleanup_verified"] != true
        || !result["reopen_close"]["process"].is_null()
    {
        return Err("zero-solve reopen differs".into());
    }
    result["passed"] = json!(true);
    result["elapsed_s"] = json!(start.elapsed().as_secs_f64());
    result["full_grid_steps"] = json!(0);
    result["gpu_readiness_contexts"] = json!(1);
    result["cuda_full_grid_steps"] = json!(0);
    result["additional_reopen_solves"] = json!(0);
    result["scope"] = json!(
        "actual CUDA family Service API using admitted saved selection; one GPU readiness probe, CPU production output, no HTTP or installed claim"
    );
    save(&root, "RESULT.json", &result)?;
    println!(
        "CUDA family Service API passed: saved qualification reused, fresh CPU result, exact restart/reopen without a worker"
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
