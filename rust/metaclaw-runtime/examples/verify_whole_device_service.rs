//! Explicit CPU service lifecycle replay. Requires a previously admitted local
//! family deployment; never trains a model or creates a CUDA/native FDTD owner.
use metaclaw_runtime::whole_device_service::{Config, Service};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    time::{Duration, Instant},
};
fn wait(s: &mut Service, id: &str) -> Result<Value, String> {
    let begin = Instant::now();
    loop {
        let row = s.dispatch(&format!("jobs/{id}"), false, json!({}))?;
        if !matches!(
            row["status"].as_str(),
            Some("queued" | "running" | "cancelling")
        ) {
            return Ok(row);
        }
        if begin.elapsed() > Duration::from_secs(40) {
            return Err("outer service replay timeout".into());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}
fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 4 {
        return Err("WORKER CONFIG NEW_OUTPUT".into());
    }
    let worker = PathBuf::from(&args[1]);
    let config_path = PathBuf::from(&args[2]);
    let output = PathBuf::from(&args[3]);
    fs::create_dir(&output).map_err(|e| e.to_string())?;
    let deployment = metaclaw_harp::whole_device::worker::read_configuration(&config_path)?;
    let family = deployment["artifact_binding"]["family_id"]
        .as_str()
        .ok_or("family")?;
    let config = Config {
        finite_window_worker: None,
        finite_window_family_worker: None,
        finite_window_family_cuda: None,
        root: output.join("service"),
        worker,
        families: BTreeMap::from([(family.into(), config_path)]),
        browser_origin: None,
    };
    let mut service = Service::open(config.clone())?;
    let operation = (|| -> Result<Value, String> {
        let catalog = service.capabilities();
        let mut rows = vec![];
        for width in [9.5, 9.5, 10.375, 12.5] {
            let query = json!({"schema":"metaclaw.harp-whole-device-query/1","family_id":family,"width_mm":width,"frequencies_hz":deployment["artifact_binding"]["online_contract"]["frequencies_hz"],"accuracy_policy":"diagnostic"});
            let row =
                service.dispatch("evaluations", true, json!({"query":query,"settings":{}}))?;
            let row = wait(&mut service, row["id"].as_str().ok_or("id")?)?;
            if row["status"] != "succeeded" {
                return Err(format!("query failed: {row}"));
            }
            rows.push(row);
        }
        for k in [
            "s11",
            "voltage",
            "current",
            "impedance_ohm",
            "impedance_pole",
        ] {
            if rows[0]["event"]["result"][k] != rows[1]["event"]["result"][k] {
                return Err("same-query replay differs".into());
            }
        }
        if rows[1]["event"]["result"]["evidence"]["same_operator_factors_reused"] != true {
            return Err("resident factors were not reused".into());
        }
        for (i, row) in rows.iter().enumerate() {
            if row["event"]["result"]["evidence"]["fresh_solve_count"] != i + 1 {
                return Err("fresh solve counters".into());
            }
        }
        let mut request = rows[0]["request"].clone();
        request["query"]["accuracy_policy"] = json!("engineering_validated_domain");
        let refused = service.dispatch("evaluations", true, request)?;
        let refused = wait(&mut service, refused["id"].as_str().unwrap())?;
        if refused["status"] != "failed" {
            return Err("unqualified engineering request was accepted".into());
        }
        // Cancellation at the service boundary must never publish completion;
        // the worker may already have completed its tiny algebra internally.
        let queued = service.dispatch("evaluations", true, rows[0]["request"].clone())?;
        let cancelled = service.dispatch(
            &format!("jobs/{}/cancel", queued["id"].as_str().unwrap()),
            true,
            json!({}),
        )?;
        let cancelled = wait(&mut service, cancelled["id"].as_str().unwrap())?;
        if cancelled["status"] != "cancelled" {
            return Err("cancel published success".into());
        }
        let next = service.dispatch("evaluations", true, rows[0]["request"].clone())?;
        let fresh = wait(&mut service, next["id"].as_str().unwrap())?;
        if fresh["status"] != "succeeded"
            || fresh["event"]["result"]["s11"] != rows[0]["event"]["result"]["s11"]
        {
            return Err("fresh recovery differs".into());
        }
        Ok(
            json!({"catalog":catalog,"rows":rows,"refused":refused,"cancelled":cancelled,"fresh":fresh}),
        )
    })();
    let cleanup = service.close()?;
    let mut result = operation?;
    if cleanup["cleanup_verified"] != true {
        return Err(format!("close failed {cleanup}"));
    }
    result["close"] = cleanup;
    drop(service);
    let mut reopened = Service::open(config)?;
    let original = &result["rows"][0];
    let loaded = reopened.dispatch(
        &format!("jobs/{}", original["id"].as_str().unwrap()),
        false,
        json!({}),
    )?;
    if loaded != *original {
        return Err("reopened job differs".into());
    }
    result["reopen_without_process"] = json!(!reopened.busy());
    result["reopen_close"] = reopened.close()?;
    result["status"] = json!("passed");
    result["new_fdtd_steps"] = json!(0);
    result["gpu_contexts"] = json!(0);
    metaclaw_runtime::atomic_json_new(&output.join("RESULT.json"), &result)
        .map_err(|e| e.to_string())?;
    println!("CPU service lifecycle passed; all owners closed");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
