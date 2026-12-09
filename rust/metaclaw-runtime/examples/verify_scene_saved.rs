//! Read-only diagnosis of completed native artifacts; no worker or GPU launch.
use serde_json::{Value, json};
use std::{fs, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("Expected JOB_JSON NATIVE_OUTPUT_DIRECTORY".into());
    }
    let job: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let output = Path::new(&args[2]);
    let event: Value = serde_json::from_slice(&fs::read(output.join("DELIVERY.json"))?)?;
    let verified = metaclaw_runtime::scene_results::verify(output, &job, &event)?;
    println!(
        "{}",
        json!({"passed":true,"replay_only":true,"new_solves":0,"native_run_id":verified["native_run_id"],"frequencies":verified["frequencies_hz"].as_array().map(Vec::len)})
    );
    Ok(())
}
