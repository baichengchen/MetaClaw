//! Frozen-protocol passive reduction check; no native output is substituted.
use metaclaw_circuit::coupling::{Binding, extraction::*, fit::*, poles::*};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err(
            "usage: fit-coax-reference REFERENCE.json PLAN.json NEW_OUTPUT_DIRECTORY".into(),
        );
    }
    let reference: Value = serde_json::from_slice(&fs::read(&args[0])?)?;
    let plan: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    if reference["schema"] != "metaclaw.coax-finite-copper-reference/1"
        || reference["numerical_reference_accepted"] != true
        || reference["physical_qualified"] != false
    {
        return Err("independently accepted, explicitly analytical reference required".into());
    }
    let output = PathBuf::from(&args[2]);
    fs::create_dir(&output)?;
    let samples = reference["responses"]
        .as_array()
        .ok_or("reference sample roster")?
        .iter()
        .map(|r| {
            Ok(AdmittanceSample {
                frequency_hz: r["response"]["frequency_hz"].as_f64().ok_or("frequency")?,
                admittance_s: serde_json::from_value(r["response"]["admittance_s"].clone())?,
            })
        })
        .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
    let data=ExtractionSamples {binding:Binding {geometry_id:"declared-uniform-coax-v4".into(),
        extraction_id:"independent-radial-diffusion-reference-v1".into(),
        circuit_id:"coax-fitting-only-no-transistor-qualification".into(),
        port_names:vec!["P1".into(),"P2".into()],reference_planes:vec!["z=0mm".into(),"z=1mm".into()],
        reference_ohms:vec![50.,50.],wave_convention:"power-rms:+jwt".into()},
        provenance:Provenance {source_kind:SourceKind::AnalyticalReference,native_run_id:None,
            geometry_artifact:args[0].to_string_lossy().into_owned(),network_artifact:args[0].to_string_lossy().into_owned(),
            material_ids:vec!["copper58MS/m".into(),"dielectric er2.25 lossless".into()],
            limitations:vec!["Numerical reduction of analytical reference only; native EM, calibrated physical model and transistor connection are separate gates".into()]},samples};
    let training: Vec<_> = (0..data.samples.len()).filter(|i| i % 3 != 1).collect();
    let pole_controls: PoleControls = serde_json::from_value(plan["pole_controls"].clone())?;
    let poles = identify_foster_basis(&data, &training, &pole_controls)?;
    fs::write(
        output.join("poles.json"),
        serde_json::to_vec_pretty(&poles)?,
    )?;
    let mut gate = plan["fit_gates"].clone();
    gate["basis"] = serde_json::to_value(poles.basis)?;
    gate["training_indices"] = serde_json::to_value(training)?;
    gate["withheld_indices"] = serde_json::to_value(
        (0..data.samples.len())
            .filter(|i| i % 3 == 1)
            .collect::<Vec<_>>(),
    )?;
    gate["plan_identity"] = json!("coax-fit-01-unchanged-frozen-gates");
    let controls: FitControls = serde_json::from_value(gate)?;
    fs::write(
        output.join("controls.json"),
        serde_json::to_vec_pretty(&controls)?,
    )?;
    let result = fit_passive(&data, &controls)?;
    fs::write(output.join("fit.json"), serde_json::to_vec_pretty(&result)?)?;
    println!(
        "accepted {} training {:?} withheld {:?}",
        result.accepted, result.training, result.withheld
    );
    if !result.accepted {
        return Err("frozen passive-reduction gate failed; original failure retained".into());
    }
    Ok(())
}
