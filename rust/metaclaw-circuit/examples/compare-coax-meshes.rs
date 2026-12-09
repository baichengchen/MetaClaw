use metaclaw_circuit::coupling::{
    coax::{
        CoaxValidationControls, NativeCoaxObservation, UniformCoax, compare_native_coax_meshes,
    },
    extraction::ExtractionSamples,
};
use serde::Deserialize;
use serde_json::Value;
use std::{fs, path::PathBuf};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeInput {
    network: ExtractionSamples,
    observations: Vec<NativeCoaxObservation>,
    #[serde(default)]
    native_mesh_level_id: Option<String>,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 5 {
        return Err("usage: compare-coax-meshes REFERENCE.json CONTROLS.json PREVIOUS_NATIVE_INPUT.json CURRENT_NATIVE_INPUT.json NEW_OUTPUT.json".into());
    }
    let reference: Value = serde_json::from_slice(&fs::read(&args[0])?)?;
    let geometry: UniformCoax = serde_json::from_value(reference["geometry"].clone())?;
    let controls: CoaxValidationControls = serde_json::from_slice(&fs::read(&args[1])?)?;
    let previous: NativeInput = serde_json::from_slice(&fs::read(&args[2])?)?;
    let current: NativeInput = serde_json::from_slice(&fs::read(&args[3])?)?;
    let level = |input: &NativeInput| {
        input
            .native_mesh_level_id
            .as_deref()
            .or(input.network.provenance.native_run_id.as_deref())
            .unwrap_or("")
            .to_string()
    };
    let previous_level = level(&previous);
    let current_level = level(&current);
    if previous_level.trim().is_empty()
        || current_level.trim().is_empty()
        || previous_level == current_level
    {
        return Err("distinct physical mesh levels required; a resumed/export owner is not an additional mesh".into());
    }
    let report = compare_native_coax_meshes(
        &geometry,
        (&previous.network, &previous.observations),
        (&current.network, &current.observations),
        &controls,
    )?;
    let output = PathBuf::from(&args[4]);
    if output.exists() {
        return Err("new report path required".into());
    }
    fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    println!(
        "successive native mesh checks {}; physicalqualification remains separate",
        report.numerical_checks_accepted
    );
    if !report.numerical_checks_accepted {
        return Err("frozen successive mesh gates failed; original report retained".into());
    }
    Ok(())
}
