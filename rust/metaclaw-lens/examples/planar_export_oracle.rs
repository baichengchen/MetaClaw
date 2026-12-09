//! Export the supplied immutable result and its exact candidate geometry, without a field solve.
use std::{fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("input result.json and NEW output directory required".into());
    }
    let input = PathBuf::from(&args[1]);
    let output = PathBuf::from(&args[2]);
    if fs::metadata(&input)?.len() > 48 * 1024 * 1024 {
        return Err("Bounded result required".into());
    }
    let mut value = serde_json::from_slice(&fs::read(input)?)?;
    metaclaw_lens::planar_outputs::save(&output, &mut value)?;
    println!(
        "{}",
        serde_json::json!({"saved":true,"artifacts":value["artifacts"],"native_solves":0})
    );
    Ok(())
}
