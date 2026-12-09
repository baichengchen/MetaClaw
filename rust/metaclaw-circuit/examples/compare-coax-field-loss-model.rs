//! Saved-field Norton-source comparison at the unchanged actual IHP transfer.
use metaclaw_circuit::{
    DaeModel, Error,
    coupling::{
        Binding, CoupledModel, CouplingResourceLimits, PassiveStateSpace, TerminalPair,
        coax::{BalancedLossMeasurements, FieldLossControls, compare_field_loss_model},
    },
    devices::vbic::{AmplifierCircuit, IhpRecipe, NOISE_SEMANTICS_ID},
    hb::Fourier,
    linear,
    network::{Element, ScaledModel},
    numerics::NewtonOptions,
};
use metaclaw_contracts::native_quantity::{converted, representation_equal};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
fn required(v: &Value, name: &str) -> Result<f64, Box<dyn std::error::Error>> {
    Ok(v[name]
        .as_f64()
        .ok_or_else(|| format!("finite declared {name}"))?)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 6 {
        return Err("usage: compare-coax-field-loss-model MODEL.json ACTUAL_HB.json MODEL_NOISE_BASELINE.json NATIVE_REFERENCE_PROJECTION.json NEW_OUTPUT.json LIMITS.json".into());
    }
    let reduction: Value = serde_json::from_slice(&fs::read(&args[0])?)?;
    let composition: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let baseline: Value = serde_json::from_slice(&fs::read(&args[2])?)?;
    let native: Value = serde_json::from_slice(&fs::read(&args[3])?)?;
    let limits: CouplingResourceLimits = serde_json::from_slice(&fs::read(&args[5])?)?;
    let model: PassiveStateSpace = serde_json::from_value(reduction["model"].clone())?;
    model.validate_with_limits(&limits)?;
    let frequency_model = model.clone();
    let model_admittance = frequency_model.prepare_admittance_with_limits(&limits)?;
    if reduction["schema"] != "metaclaw.uniform-coax-planar-completion/1"
        || composition["numerical_composition_accepted"] != true
        || composition["producer"]["geometry"] != reduction["geometry"]
        || composition["producer"]["controls"] != reduction["controls"]
        || baseline["numerical_checks_accepted"] != true
        || baseline["all_channels"] != 221
        || baseline["noise_semantics_id"] != NOISE_SEMANTICS_ID
        || baseline["full_covariance_and_port_state_cross_terms_retained"] != true
        || baseline["explicit_resource_limits"] != serde_json::to_value(limits)?
        || native["schema"] != "metaclaw.coax-field-loss-reference-projection/1"
        || native["native_execution_complete"] != true
        || native["source_geometry_readback_accepted"] != true
        || native["source_original_tree_protection_accepted"] != true
        || native["reference"]["all_eight_frequencies_complete"] != true
        || native["reference"]["source_restored_before_save"]["verified"] != true
        || native["reference"]["native_analysis_performed"] != false
    {
        return Err("exact prevalidated model/HB/full221noise and independently closed zero-Analyze native reference required".into());
    }
    let amp = AmplifierCircuit::ihp_emitter_degenerated(&IhpRecipe::default(), 1.16, 1.4, 100.)?;
    let (mut network, map) = amp.network.with_added_nodes(1)?;
    let load = amp.network.node_count;
    for port in [2, load] {
        network.elements.push(Element::Resistor {
            positive: Some(port),
            negative: None,
            ohms: 50.,
        });
    }
    if serde_json::to_value(&network)? != composition["network"] {
        return Err("unchanged actual network differs".into());
    }
    let n = network.dimension() + model.states;
    let mut dc = map.extend(&amp.dc_source, &[0.])?;
    dc.resize(n, 0.);
    let mut state_scales = map.extend(&amp.state_scales, &[1.])?;
    state_scales.resize(n, 1e-8);
    let mut equation_scales = map.extend(&amp.equation_scales, &[0.001])?;
    equation_scales.resize(n, 1e4);
    let coupled = CoupledModel::new_with_limits(
        network,
        model,
        vec![
            TerminalPair {
                positive: 5,
                negative: None,
            },
            TerminalPair {
                positive: load,
                negative: None,
            },
        ],
        serde_json::from_value::<Binding>(composition["binding"].clone())?,
        &[0., 2e9, 14e9],
        limits,
    )?;
    let scaled = ScaledModel {
        model: coupled,
        state_scales: state_scales.clone(),
        equation_scales,
    };
    let previous: linear::OperatingPoint =
        serde_json::from_value(composition["dc_operating_point"].clone())?;
    let options = NewtonOptions {
        absolute_tolerance: 1e-9,
        relative_tolerance: 1e-10,
        max_iterations: 100,
        ..Default::default()
    };
    let point = linear::operating_point(
        &scaled,
        &scaled.scale_source(&dc)?,
        &previous.state,
        &options,
    )?;
    let mut prepared = linear::PreparedLinearSession::with_backend_and_state_limit(
        &scaled,
        &point,
        &options,
        linear::LinearBackend::Dense,
        256,
    )?;
    let frequencies = [1e8, 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14e9];
    let source_rows = native["reference"]["rows"]
        .as_array()
        .ok_or("native row roster")?;
    let baseline_rows = baseline["rows"]
        .as_array()
        .ok_or("model noise row roster")?;
    if source_rows.len() != 8 || baseline_rows.len() != 8 {
        return Err("all eight frozen frequencies required".into());
    }
    let mut rows = Vec::new();
    let mut accepted = true;
    let mut maximum_gate_ratio = 0_f64;
    for (index, frequency) in frequencies.into_iter().enumerate() {
        let row = &source_rows[index];
        let old = &baseline_rows[index];
        if !representation_equal(required(row, "frequency_hz")?, frequency)
            || !representation_equal(required(old, "frequency_hz")?, frequency)
            || old["accepted"] != true
            || row["all_source_calibrations_accepted"] != true
        {
            return Err(
                "complete exact frequency/source calibration/model-noise binding required".into(),
            );
        }
        let measured: BalancedLossMeasurements =
            serde_json::from_value(row["thermal_reference"]["measurements"].clone())?;
        let controls: FieldLossControls =
            serde_json::from_value(row["thermal_reference"]["controls"].clone())?;
        if controls.reference_ohms != [50., 50.]
            || controls.temperature_k != 300.
            || controls.maximum_voltage_basis_condition != 1e8
            || controls.maximum_relative_solve_residual != 1e-10
        {
            return Err("frozen field-loss controls differ".into());
        }
        let mut measured_totals = Vec::new();
        for role in [
            "P1_only",
            "P2_only",
            "common",
            "differential",
            "real_plus",
            "real_minus",
            "imaginary_plus",
            "imaginary_minus",
        ] {
            let pattern = &row["measurements"][role];
            if pattern["raw"]["source"]["verified"] != true
                || pattern["calibration"]["numerical_calibration_accepted"] != true
            {
                return Err("every measured coherent pattern must be calibrated".into());
            }
            let losses = pattern["raw"]["conductor_losses"]
                .as_array()
                .ok_or("two native conductor losses")?;
            if losses.len() != 2 {
                return Err("complete inner/outer loss partition required".into());
            }
            let total = losses
                .iter()
                .map(|v| {
                    converted(
                        v["raw_scalar"]
                            .as_str()
                            .ok_or_else(|| "native power literal".to_string())?,
                        "W",
                        true,
                    )
                })
                .collect::<Result<Vec<_>, String>>()?
                .iter()
                .sum::<f64>();
            if !total.is_finite()
                || total <= 0.
                || !representation_equal(total, required(&pattern["loss"], "total_loss_w")?)
            {
                return Err("native loss literal/producer total differs".into());
            }
            measured_totals.push(total);
        }
        let floor =
            2. * f64::from(f32::EPSILON).powi(2) * measured_totals[0].max(measured_totals[1]);
        if !representation_equal(floor, controls.minimum_resolved_direct_loss_w) {
            return Err("native-derived frozen loss-resolution scale differs".into());
        }
        for (value, expected) in [
            measured.common_w,
            measured.differential_w,
            measured.real_plus_w,
            measured.real_minus_w,
            measured.imaginary_plus_w,
            measured.imaginary_minus_w,
        ]
        .into_iter()
        .zip(&measured_totals[2..])
        {
            if !representation_equal(value, *expected) {
                return Err("measured Gram source total differs".into());
            }
        }
        let common = &row["measurements"]["common"]["calibration"]["voltage_rms_fine_v"];
        let differential =
            &row["measurements"]["differential"]["calibration"]["voltage_rms_fine_v"];
        let basis: Vec<Fourier> = serde_json::from_value(json!([
            common[0],
            differential[0],
            common[1],
            differential[1]
        ]))?;
        if serde_json::to_value(&basis)?
            != row["thermal_reference"]["voltage_basis_rms_v_per_sqrt_w"]
        {
            return Err("actual measured voltage basis differs".into());
        }
        let mut h = Vec::new();
        for port in [5, load] {
            let mut drive = vec![C::default(); n];
            drive[port] = C::new(1. / scaled.equation_scales[port], 0.);
            h.push(Fourier::from(
                prepared.response(frequency, &drive)?[load] * state_scales[load],
            ));
        }
        let y = model_admittance
            .admittance(frequency)?
            .into_iter()
            .map(Fourier::from)
            .collect::<Vec<_>>();
        let comparison = compare_field_loss_model(
            &measured,
            &basis,
            &controls,
            &y,
            &h,
            required(old, "passive_em_output_two_sided_v2_hz")?,
        )?;
        accepted &= comparison.numerical_comparison_accepted;
        for value in [
            comparison.full_matrix_frobenius_relative,
            comparison.full_matrix_whitened_relative,
            comparison.weak_eigenvalue_relative,
            comparison.strong_eigenvalue_relative,
            comparison.complex_q_cross_normalized_error,
            comparison.field_source_output_noise_relative,
        ] {
            maximum_gate_ratio = maximum_gate_ratio.max(value / 0.03);
        }
        maximum_gate_ratio = maximum_gate_ratio
            .max(comparison.model_terminal_noise_self_consistency_relative / 1e-7);
        rows.push(json!({"frequency_hz":frequency,"model_port_injection_to_output_v_per_a":h,"comparison":comparison}));
    }
    let output = PathBuf::from(&args[4]);
    if output.exists() {
        return Err("new output required".into());
    }
    fs::write(
        output,
        serde_json::to_vec_pretty(
            &json!({"schema":"metaclaw.coax-field-loss-model-comparison/1",
        "numerical_checks_accepted":accepted,"physical_qualified":false,"rows":rows,"all_model_noise_channels_retained":221,
        "native_Y_replaces_transfer":false,"native_loss_CSD_replaces_Norton_source_only":true,
        "source_scope":"Independent field-loss source injection at model transfer; no full native-output-transfer/time/periodic-noise admission.",
        "model":args[0].to_string_lossy(),"accepted_actual_HB":args[1].to_string_lossy(),"full221_model_noise_baseline":args[2].to_string_lossy(),
        "native_reference_projection":args[3].to_string_lossy()}),
        )?,
    )?;
    if !accepted {
        return Err(Error::NonConverged {
            stage: "frozen field-loss matrix/weak/output comparison".into(),
            residual: maximum_gate_ratio,
        }
        .into());
    }
    Ok(())
}
