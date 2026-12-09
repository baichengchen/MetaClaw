//! Read-only future-mode evidence replay. Never launches a numerical worker.
use serde_json::{Value, json};
use std::{fs, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() == 3 && args[1] == "binding" {
        let r: Value = serde_json::from_slice(&fs::read(&args[2])?)?;
        let (plan, _) = metaclaw_harp::scene::ScenePlan::from_mode_request(
            &r["scene"],
            r.get("candidate"),
            &r["settings"],
        )?;
        println!(
            "{}",
            metaclaw_harp::scene::modes::qualification_binding(&plan)
        );
        return Ok(());
    }
    if args.len() != 4 || args[1] != "verify" {
        return Err("Expected binding REQUEST_JSON or verify JOB_JSON OUTPUT_DIRECTORY".into());
    }
    let job: Value = serde_json::from_slice(&fs::read(&args[2])?)?;
    let output = Path::new(&args[3]);
    let event: Value = serde_json::from_slice(&fs::read(output.join("DELIVERY.json"))?)?;
    let result = metaclaw_runtime::scene_results::verify_modes(output, &job, &event)?;
    println!(
        "{}",
        json!({"passed":true,"replay_only":true,"new_solves":0,"native_run_id":result["native_run_id"],"actual_mode":result["evidence"]["actual_mode"],"qualification_origin":result["mode_plan"]["qualification_origin"]})
    );
    Ok(())
}
