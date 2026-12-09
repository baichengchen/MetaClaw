//! Post-release fixed-Q quadrature/matrix audit; no native solver invocation.
use metaclaw_circuit::{
    Error,
    coupling::{
        Binding, CouplingResourceLimits, PassiveStateSpace,
        coax::{
            BalancedLossMeasurements, FieldLossControls, PortPlaneIntegralSeries,
            TerminalRefinementInput, TerminalRefinementModel, compare_field_loss_model,
            compare_terminal_integral_refinements,
        },
        extraction::{Provenance, diagnose_touchstone_2port},
    },
    devices::vbic::NOISE_SEMANTICS_ID,
    hb::Fourier,
};
use metaclaw_contracts::native_quantity::representation_equal;
use serde_json::{Value, json};
use std::{fs, path::Path};

fn read(path: &str) -> Result<Value, Box<dyn std::error::Error>> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
fn number(v: &Value) -> Result<f64, Box<dyn std::error::Error>> {
    Ok(v.as_f64().ok_or("finite declared scalar")?)
}
fn same_path(declared: &Value, actual: &str) -> bool {
    declared
        .as_str()
        .and_then(|p| fs::canonicalize(p).ok())
        .zip(fs::canonicalize(actual).ok())
        .is_some_and(|(a, b)| a == b)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 7 {
        return Err("usage: MODEL CURRENT221_BASELINE CLOSED03_PROJECTION ORIGINAL_COMPARISON NEW_TERMINAL_PROJECTION NEW_OUTPUT LIMITS".into());
    }
    let model_file = read(&args[0])?;
    let baseline = read(&args[1])?;
    let closed = read(&args[2])?;
    let original = read(&args[3])?;
    let native = read(&args[4])?;
    let limits: CouplingResourceLimits = serde_json::from_value(read(&args[6])?)?;
    let model: PassiveStateSpace = serde_json::from_value(model_file["model"].clone())?;
    let prepared = model.prepare_admittance_with_limits(&limits)?;
    if Path::new(&args[5]).exists() {
        return Err("fresh output required".into());
    }
    if baseline["numerical_checks_accepted"] != true
        || baseline["all_channels"] != 221
        || baseline["noise_semantics_id"] != NOISE_SEMANTICS_ID
        || baseline["full_covariance_and_port_state_cross_terms_retained"] != true
        || baseline["explicit_resource_limits"] != serde_json::to_value(limits)?
        || original["all_model_noise_channels_retained"] != 221
        || original["numerical_checks_accepted"] != false
        || !same_path(&original["native_reference_projection"], &args[2])
        || !same_path(&original["full221_model_noise_baseline"], &args[1])
        || !same_path(&original["model"], &args[0])
        || closed["native_execution_complete"] != true
        || closed["reference"]["all_eight_frequencies_complete"] != true
        || native["schema"] != "metaclaw.coax-terminal-integral-reference-projection/1"
        || native["native_execution_complete"] != true
        || native["source_geometry_readback_accepted"] != true
        || native["source_original_tree_protection_accepted"] != true
        || native["reference"]["all_eight_frequencies_complete"] != true
        || native["reference"]["source_restored_before_save"]["verified"] != true
        || native["reference"]["native_analysis_performed"] != false
        || native["reference"]["new_loss_measurement_performed"] != false
        || native["reference"]["fixed_closed_Q_unchanged"] != true
        || native["reference"]["counts"] != json!([64, 128, 256, 512])
        || native["reference"]["closed_loss_export_run_id"]
            != closed["reference"]["export_owner_run_id"]
        || native["reference"]["original_native_run_id"]
            != closed["reference"]["original_native_run_id"]
    {
        return Err(
            "exact current221/fixed03modeltransfer/closednative terminal provenance required"
                .into(),
        );
    }
    let source = &native["reference"]["closed03_source_basis"];
    let source_path = source["network_path"]
        .as_str()
        .ok_or("bound original source scattering path")?;
    let binding: Binding = serde_json::from_value(source["binding"].clone())?;
    let provenance: Provenance = serde_json::from_value(source["provenance"].clone())?;
    let scattering =
        diagnose_touchstone_2port(&fs::read_to_string(source_path)?, binding, provenance)?;
    // Raw source scattering is a calibration basis only, never passive admission.
    let source_json = serde_json::to_value(scattering)?;
    let source_samples = source_json["samples"]
        .as_array()
        .ok_or("raw native source samples")?;
    for value in [
        &closed["reference"]["rows"],
        &original["rows"],
        &baseline["rows"],
        &native["reference"]["rows"],
    ] {
        if value.as_array().map(Vec::len) != Some(8) {
            return Err("all eight source/model/quadrature rows required".into());
        }
    }
    let mut rows = Vec::new();
    let mut accepted = true;
    for (index, frequency) in [1e8, 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14e9]
        .into_iter()
        .enumerate()
    {
        let old = &closed["reference"]["rows"][index];
        let prior = &original["rows"][index];
        let noise = &baseline["rows"][index];
        let fresh = &native["reference"]["rows"][index];
        if [old, prior, noise, fresh].iter().any(|r| {
            !r["frequency_hz"]
                .as_f64()
                .is_some_and(|v| representation_equal(v, frequency))
        }) {
            return Err("complete exact eight-frequency identity required".into());
        }
        let matches = source_samples
            .iter()
            .filter(|r| {
                r["frequency_hz"]
                    .as_f64()
                    .is_some_and(|v| representation_equal(v, frequency))
            })
            .collect::<Vec<_>>();
        if matches.len() != 1 || fresh["source_scattering"] != matches[0]["scattering"] {
            return Err("fixed original source scattering differs".into());
        }
        let measurements: BalancedLossMeasurements =
            serde_json::from_value(old["thermal_reference"]["measurements"].clone())?;
        let controls: FieldLossControls =
            serde_json::from_value(old["thermal_reference"]["controls"].clone())?;
        let original_basis: Vec<Fourier> = serde_json::from_value(
            old["thermal_reference"]["voltage_basis_rms_v_per_sqrt_w"].clone(),
        )?;
        let h: Vec<Fourier> =
            serde_json::from_value(prior["model_port_injection_to_output_v_per_a"].clone())?;
        let y = prepared
            .admittance(frequency)?
            .into_iter()
            .map(Fourier::from)
            .collect::<Vec<_>>();
        let baseline_noise = number(&noise["passive_em_output_two_sided_v2_hz"])?;
        let historical = compare_field_loss_model(
            &measurements,
            &original_basis,
            &controls,
            &y,
            &h,
            baseline_noise,
        )?;
        if serde_json::to_value(&historical)? != prior["comparison"] {
            return Err("original64point comparison changed; no reinterpretation allowed".into());
        }
        let mut patterns = Vec::new();
        for role in ["P1_only", "P2_only", "common", "differential"] {
            let pattern = &fresh["patterns"][role];
            if pattern["raw"]["source"]["verified"] != true
                || pattern["raw"]["new_loss_measurement_performed"] != false
            {
                return Err("every fresh complete source-bound terminal pattern required".into());
            }
            let series: PortPlaneIntegralSeries =
                serde_json::from_value(pattern["integrals"].clone())?;
            if series.source.role != role {
                return Err("actual pattern/integral source identity differs".into());
            }
            patterns.push(series);
        }
        let input = TerminalRefinementInput {
            scattering: serde_json::from_value(fresh["source_scattering"].clone())?,
            patterns,
            measurements,
            controls,
            model: TerminalRefinementModel {
                admittance_s: y,
                port_transfer_v_per_a: h,
                passive_output_noise_v2_hz: baseline_noise,
            },
        };
        let result = compare_terminal_integral_refinements(&input)?;
        accepted &= result.numerical_reference_accepted;
        rows.push(json!({"frequency_hz":frequency,"refinement":result,"original64point_comparison_unchanged":true,
            "original64point_comparison":prior["comparison"]}));
    }
    fs::write(
        &args[5],
        serde_json::to_vec_pretty(
            &json!({"schema":"metaclaw.coax-terminal-integral-model-comparison/1",
        "numerical_reference_accepted":accepted,"physical_qualified":false,"rows":rows,
        "fixed_reference_count":512,"matrix_refinement_gate":0.01,"model_agreement_gate":0.03,
        "selected_passing_basis":false,"original_eight_row_failure_retained":true,
        "closed03_projection":args[2],"current221_baseline":args[1],"new_native_projection":args[4],
        "scope":"Fixed closed03 loss/Q; every integral level/basis/pair reported. Native mesh/mode/passivity/precision and full physical admission remain separate."}),
        )?,
    )?;
    if !accepted {
        return Err(Error::NonConverged {
            stage: "frozen terminal quadrature/model comparison".into(),
            residual: 1.,
        }
        .into());
    }
    Ok(())
}
