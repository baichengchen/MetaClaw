//! Strict retained-file diagnosis only. Never launches a native solver.
use metaclaw_circuit::coupling::{
    Binding,
    extraction::{Provenance, diagnose_touchstone_2port},
};
use serde::Deserialize;
use serde_json::json;
use std::{fs, path::PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    binding: Binding,
    provenance: Provenance,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err(
            "usage: diagnose-touchstone BINDING_PROVENANCE.json NETWORK.s2p NEW_OUTPUT_DIRECTORY"
                .into(),
        );
    }
    let output = PathBuf::from(&args[2]);
    fs::create_dir(&output)?;
    let input = fs::read(&args[0])?;
    let network = fs::read_to_string(&args[1])?;
    fs::write(output.join("input.json"), &input)?;
    fs::write(output.join("original.s2p"), &network)?;
    let request: Request = serde_json::from_slice(&input)?;
    match diagnose_touchstone_2port(&network, request.binding, request.provenance) {
        Ok(report) => fs::write(
            output.join("raw-unqualified.json"),
            serde_json::to_vec_pretty(&report)?,
        )?,
        Err(error) => {
            fs::write(
                output.join("failure.json"),
                serde_json::to_vec_pretty(&json!({
                    "status":"raw_unqualified", "stage":"strict raw Touchstone diagnosis", "error":error.to_string()
                }))?,
            )?;
            return Err(Box::new(error));
        }
    }
    Ok(())
}
