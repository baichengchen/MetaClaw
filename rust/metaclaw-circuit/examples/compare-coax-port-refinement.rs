//! Frozen two-profile Gamma indicators; raw observations remain independent.
use metaclaw_circuit::coupling::coax::{
    NativePortSpectrum, UniformCoax, compare_native_port_spectra,
};
use serde_json::Value;
use std::{fs, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    if a.len() != 4 {
        return Err("usage: compare-coax-port-refinement REFERENCE.json COARSE.json FINE.json NEW_OUTPUT.json".into());
    }
    let reference: Value = serde_json::from_slice(&fs::read(&a[0])?)?;
    let geometry: UniformCoax = serde_json::from_value(reference["geometry"].clone())?;
    let coarse: NativePortSpectrum = serde_json::from_slice(&fs::read(&a[1])?)?;
    let fine: NativePortSpectrum = serde_json::from_slice(&fs::read(&a[2])?)?;
    let report = compare_native_port_spectra(&geometry, &coarse, &fine)?;
    let output = Path::new(&a[3]);
    if output.exists() {
        return Err("new output path required".into());
    }
    fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    println!(
        "six-mode refinement indicators {}; floor-dominated results are absolute numerical indicators",
        report.numerical_checks_accepted
    );
    if !report.numerical_checks_accepted {
        return Err("frozen Gamma refinement indicators failed; report retained".into());
    }
    Ok(())
}
