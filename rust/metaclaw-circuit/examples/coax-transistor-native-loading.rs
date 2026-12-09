//! Audit native passive loading at a retained solved model IHP operating point.
use metaclaw_circuit::{
    coupling::{
        coax::{
            DutLoadingControls, DutPortHarmonic, PlanarCoaxReduction,
            audit_native_dut_loading_with_limits,
        },
        extraction::ExtractionSamples,
    },
    devices::vbic::{AmplifierCircuit, IhpRecipe},
    hb,
};
use num_complex::Complex64 as C;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};
fn number(v: &Value, key: &str) -> Result<f64, Box<dyn std::error::Error>> {
    Ok(v[key]
        .as_f64()
        .ok_or_else(|| format!("declared finite {key}"))?)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 5 && args.len() != 6 {
        return Err("usage: coax-transistor-native-loading PLANAR_MODEL.json DUT_HB_DIRECTORY NATIVE_INPUT.json AUDIT_PLAN.json NEW_OUTPUT.json".into());
    }
    let resource_limits: metaclaw_circuit::coupling::CouplingResourceLimits = if args.len() == 6 {
        serde_json::from_slice(&fs::read(&args[5])?)?
    } else {
        Default::default()
    };
    let model: PlanarCoaxReduction = serde_json::from_slice(&fs::read(&args[0])?)?;
    let dir = PathBuf::from(&args[1]);
    let summary: Value = serde_json::from_slice(&fs::read(dir.join("result.json"))?)?;
    let plan: Value = serde_json::from_slice(&fs::read(&args[3])?)?;
    if plan["identity"] != "native-passive-port-loading-at-solved-model-IHP-02"
        || plan["retained_harmonics"] != serde_json::json!([0, 1, 2, 3, 4, 5, 6, 7])
        || summary["schema"] != "metaclaw.coax-actual-ihp-harmonic-composition/1"
        || summary["numerical_composition_accepted"] != true
        || summary["node_insertion_rebased_by_identity"] != true
        || summary["available_input_dbm"] != -30.
        || summary["network"]["node_count"] != 8
        || summary["producer"]["geometry"] != serde_json::to_value(&model.geometry)?
        || summary["producer"]["controls"] != serde_json::to_value(&model.controls)?
    {
        return Err("exact unchanged solved IHP composition and prospective audit02 source binding required".into());
    }
    let amplifier =
        AmplifierCircuit::ihp_emitter_degenerated(&IhpRecipe::default(), 1.16, 1.4, 100.)?;
    let (_, map) = amplifier.network.with_added_nodes(1)?;
    let scales = map.extend(&amplifier.state_scales, &[1.])?;
    let raw: Value = serde_json::from_slice(&fs::read(dir.join("hb-h7-os8.json"))?)?;
    let spectrum: hb::Spectrum = serde_json::from_value(raw["solution"]["spectrum"].clone())?;
    if spectrum.dimension != scales.len() + model.model.states
        || summary["total_states"] != spectrum.dimension
    {
        return Err("exact full state coordinate binding required".into());
    }
    let mut limits = hb::AcceleratedLimits::default();
    if resource_limits.maximum_passive_states > 128 {
        limits.maximum_states = 256;
    }
    let lattice = hb::Lattice::new_accelerated(vec![2e9], vec![7], 8, &limits)?;
    let harmonics = (0..=7)
        .map(|h| -> metaclaw_circuit::Result<_> {
            let factor = if h == 0 { 1. } else { 2_f64.sqrt() };
            let mut voltages = [hb::Fourier::default(); 2];
            for (p, state) in [5, 7].iter().enumerate() {
                voltages[p] =
                    (C::from(spectrum.get_accelerated(&lattice, &limits, *state, &[h as i32])?)
                        * scales[*state]
                        * factor)
                        .into();
            }
            Ok(DutPortHarmonic {
                harmonic: h,
                frequency_hz: 2e9 * h as f64,
                rms_voltages_v: voltages,
            })
        })
        .collect::<metaclaw_circuit::Result<Vec<_>>>()?;
    let native: Value = serde_json::from_slice(&fs::read(&args[2])?)?;
    let native: ExtractionSamples = serde_json::from_value(native["network"].clone())?;
    let controls = DutLoadingControls {
        plan_identity: plan["identity"].as_str().ok_or("audit identity")?.into(),
        fundamental_hz: number(&plan, "fundamental_hz")?,
        maximum_harmonic: 7,
        current_floor_a: number(&plan, "current_floor_a")?,
        power_floor_w: number(&plan, "power_floor_w")?,
        maximum_entry_y_error_s: number(&plan, "maximum_entry_y_error_s")?,
        maximum_current_normalized_error: number(&plan, "maximum_current_normalized_error")?,
        maximum_power_normalized_error: number(&plan, "maximum_real_power_normalized_error")?,
    };
    let report = audit_native_dut_loading_with_limits(
        &model.geometry,
        &model.model,
        &native,
        &harmonics,
        &controls,
        &resource_limits,
    )?;
    let out = Path::new(&args[4]);
    if out.exists() {
        return Err("new output path required".into());
    }
    fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    println!(
        "Native passive loading at solved IHP: {}; not an independent nonlinear re-solve",
        report.numerical_checks_accepted
    );
    if !report.numerical_checks_accepted {
        return Err("native DUT port loading gate failed; raw report retained".into());
    }
    Ok(())
}
