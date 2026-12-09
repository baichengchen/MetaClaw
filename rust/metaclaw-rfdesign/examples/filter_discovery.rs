use metaclaw_rfdesign::filter::discovery;
use serde_json::Value;
use std::path::PathBuf;
mod filter_demo_support;
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: filter_discovery CONTRACT FAMILY SEED OUTPUT".into());
    }
    let contract: Value =
        serde_json::from_slice(&std::fs::read(&args[1]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if contract["frozen_at_utc"]
        .as_str()
        .is_none_or(|s| s.is_empty())
    {
        return Err("prospectively frozen contract required".into());
    }
    let seed = args[3].parse::<u64>().map_err(|e| e.to_string())?;
    if contract["seeds"]
        .as_array()
        .is_none_or(|s| !s.contains(&Value::from(seed)))
    {
        return Err("seed not frozen in contract".into());
    }
    let result =
        discovery::run_family(&contract["spec"], &args[2], seed, &PathBuf::from(&args[4]))?;
    let out = PathBuf::from(&args[4]);
    let read = |name: &str| -> Result<Value, String> {
        serde_json::from_slice(&std::fs::read(out.join(name)).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())
    };
    let spec = read("spec.json")?;
    let candidate = read("candidate.json")?;
    std::fs::write(
        out.join("schematic.svg"),
        filter_demo_support::schematic(&spec, &candidate, result["candidate_id"].as_str().unwrap()),
    )
    .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?
    );
    Ok(())
}
