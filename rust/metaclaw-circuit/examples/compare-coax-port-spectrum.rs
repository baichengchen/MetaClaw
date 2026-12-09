//! Independent six-row Gamma assessment; native authority stays separate.
use metaclaw_circuit::coupling::coax::{
    NativePortSpectrum, UniformCoax, compare_native_port_spectrum,
};
use serde_json::Value;
use std::{fs, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err(
            "usage: compare-coax-port-spectrum REFERENCE.json NATIVE_SPECTRUM.json NEW_OUTPUT.json"
                .into(),
        );
    }
    let reference: Value = serde_json::from_slice(&fs::read(&args[0])?)?;
    let geometry: UniformCoax = serde_json::from_value(reference["geometry"].clone())?;
    let spectrum: NativePortSpectrum = serde_json::from_slice(&fs::read(&args[1])?)?;
    let result = compare_native_port_spectrum(&geometry, &spectrum)?;
    let path = Path::new(&args[2]);
    if path.exists() {
        return Err("new output path required".into());
    }
    fs::write(path, serde_json::to_vec_pretty(&result)?)?;
    println!(
        "six-mode numerical checks {}; no numeric cutoff or physical qualification inferred",
        result.numerical_checks_accepted
    );
    if !result.numerical_checks_accepted {
        return Err("native Gamma numerical gate failed; report retained".into());
    }
    Ok(())
}
