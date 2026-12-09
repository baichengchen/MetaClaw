//! Owned source service check, one explicit Reduced result then zero-solve
//! restart/reopen. This does not execute full-grid calibration or use HTTP.
use metaclaw_runtime::whole_device_service::{Config, Service};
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
        return Err("WORKER CONFIG NEW_OUTPUT".into());
    }
    let worker = PathBuf::from(&args[1]);
    let cfg = PathBuf::from(&args[2]);
    let root = PathBuf::from(&args[3]);
    fs::create_dir(&root).map_err(|e| e.to_string())?;
    let c = metaclaw_harp::whole_device::worker::read_configuration(&cfg)?;
    if c["schema"] != "metaclaw.finite-window-family-worker-config/1"
        || c["mode"] != "reduced"
        || c["reduction_implementation"] != "whole_device_window"
        || !c["saved_plan"].is_null()
    {
        return Err("only the explicit Reduced process-boundary check is admitted".into());
    }
    let family = c["family_id"].as_str().ok_or("family")?;
    let config = Config {
        root: root.join("service"),
        worker: worker.clone(),
        finite_window_worker: None,
        finite_window_family_worker: Some(worker),
        finite_window_family_cuda: None,
        families: BTreeMap::from([(family.into(), cfg)]),
        browser_origin: None,
    };
    let start = Instant::now();
    let mut service = Service::open(config.clone())?;
    let operation = (|| -> Result<Value, String> {
        let catalogue = service.capabilities();
        let request = json!({"query":c["query"],"settings":{"harp_mode":"reduced","reduction_implementation":"whole_device_window"}});
        let mut wrong = request.clone();
        wrong["query"]["width_mm"] = json!(10.5);
        if service.dispatch("evaluations", true, wrong).is_ok() {
            return Err("different fixed query admitted".into());
        }
        let mut wrong = request.clone();
        wrong["settings"]["harp_mode"] = json!("adaptive");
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
        if row["event"]["result"]["evidence"]["fresh_solve_count"] != 1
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
    result["gpu_calls"] = json!(0);
    result["additional_reopen_solves"] = json!(0);
    result["scope"] =
        json!("actual source Service API with released family worker; no HTTP or installed claim");
    save(&root, "RESULT.json", &result)?;
    println!(
        "Family Service API passed: one fresh reduced result, explicit close, exact restart/reopen without a worker"
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
