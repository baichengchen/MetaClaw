//! Compare a frozen causal model with untouched native network and loss data.
use metaclaw_circuit::coupling::{
    PassiveStateSpace,
    coax::{CoaxValidationControls, NativeCoaxObservation, compare_model_native_coax_with_limits},
    extraction::ExtractionSamples,
};
use serde_json::Value;
use std::{fs, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 4 && args.len() != 5 {
        return Err("usage: compare-coax-model-native MODEL.json NATIVE_INPUT.json CONTROLS.json NEW_OUTPUT.json".into());
    }
    let limits: metaclaw_circuit::coupling::CouplingResourceLimits = if args.len() == 5 {
        serde_json::from_slice(&fs::read(&args[4])?)?
    } else {
        Default::default()
    };
    let model: Value = serde_json::from_slice(&fs::read(&args[0])?)?;
    let model: PassiveStateSpace = serde_json::from_value(model["model"].clone())?;
    let native: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let network: ExtractionSamples = serde_json::from_value(native["network"].clone())?;
    let observations: Vec<NativeCoaxObservation> =
        serde_json::from_value(native["observations"].clone())?;
    let controls: CoaxValidationControls = serde_json::from_slice(&fs::read(&args[2])?)?;
    let result =
        compare_model_native_coax_with_limits(&model, &network, &observations, &controls, &limits)?;
    let path = Path::new(&args[3]);
    if path.exists() {
        return Err("new output path required".into());
    }
    fs::write(path, serde_json::to_vec_pretty(&result)?)?;
    println!(
        "model/native numerical acceptance {}, maxY {} S, maxS {}, maxCuLoss {}; physical qualification remains separate",
        result.numerical_checks_accepted,
        result.maximum_absolute_admittance_error_s,
        result.maximum_complex_s_relative,
        result.maximum_copper_loss_relative
    );
    if !result.numerical_checks_accepted {
        return Err("frozen model/native gate failed; report retained".into());
    }
    Ok(())
}
