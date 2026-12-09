//! Typed file orchestration for source-only coherent-loss reference operations.
//! Native authority and physical admission remain outside this executable.
use metaclaw_circuit::{
    coupling::{
        Binding,
        coax::{
            BalancedLossMeasurements, CoherentLossDrive, CoherentPortPlaneFields,
            FieldLossControls, PortPlaneRoster, TerminalRefinementInput, UniformCoax,
            balanced_loss_sources, calibrate_coherent_port_planes, coherent_port_plane_roster,
            coherent_port_plane_roster_with_counts, compare_terminal_integral_refinements,
            field_loss_thermal_reference, field_loss_thermal_reference_with_design,
            integrate_coherent_port_planes_with_counts,
        },
        extraction::{Provenance, diagnose_touchstone_2port, parse_native_scalar_points},
    },
    hb::Fourier,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, io::Write, path::PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    operation: Operation,
}
#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum Operation {
    RawNetwork {
        touchstone_path: PathBuf,
        binding: Binding,
        provenance: Provenance,
    },
    LossTotal {
        surface_loss_raw: [String; 2],
        unit_context: String,
    },
    Roster {
        geometry: UniformCoax,
    },
    RosterCounts {
        geometry: UniformCoax,
        counts: Vec<usize>,
    },
    InitialSources,
    ResolutionFloor {
        one_port_loss_w: [f64; 2],
        saved_field_precision: String,
    },
    Plan {
        common_w: f64,
        differential_w: f64,
        minimum_resolved_direct_loss_w: f64,
    },
    CalibrateNative {
        geometry: UniformCoax,
        source: CoherentLossDrive,
        frequency_hz: f64,
        field_convention: String,
        scattering: Vec<Fourier>,
        channels: Vec<Channel>,
    },
    IntegrateNativeCounts {
        geometry: UniformCoax,
        counts: Vec<usize>,
        source: CoherentLossDrive,
        frequency_hz: f64,
        field_convention: String,
        scattering: Vec<Fourier>,
        channels: Vec<Channel>,
    },
    CompareTerminalRefinements {
        input: TerminalRefinementInput,
    },
    ReplayClosedReference {
        reference: Value,
    },
    RequalifyClosedReference {
        reference: Value,
    },
    Reduce {
        measurements: BalancedLossMeasurements,
        voltage_basis_rms_v_per_sqrt_w: Vec<Fourier>,
        controls: FieldLossControls,
    },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Channel {
    vector: String,
    axis: String,
    part: String,
    physical_unit: String,
    path: PathBuf,
}
fn load_native_fields(
    roster: PortPlaneRoster,
    source: CoherentLossDrive,
    frequency_hz: f64,
    field_convention: String,
    channels: Vec<Channel>,
) -> Result<CoherentPortPlaneFields, Box<dyn std::error::Error>> {
    let mut electric = vec![[Fourier::default(); 3]; roster.points_m.len()];
    let mut magnetic = electric.clone();
    let mut seen = [false; 12];
    for channel in channels {
        let vector = match channel.vector.as_str() {
            "E" => 0,
            "H" => 1,
            _ => return Err("known native E/H field vector required".into()),
        };
        let axis = match channel.axis.as_str() {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => return Err("known global Cartesian axis required".into()),
        };
        let part = match channel.part.as_str() {
            "Real" => 0,
            "Imag" => 1,
            _ => return Err("explicit native complex component required".into()),
        };
        if channel.physical_unit != if vector == 0 { "V/m" } else { "A/m" } {
            return Err("native SI field context differs".into());
        }
        let id = vector * 6 + axis * 2 + part;
        if seen[id] {
            return Err("duplicate native field component".into());
        }
        seen[id] = true;
        let size = fs::metadata(&channel.path)?.len();
        if size == 0 || size > 8 * 1024 * 1024 {
            return Err("bounded nonempty native field component required".into());
        }
        let values = parse_native_scalar_points(
            &fs::read_to_string(channel.path)?,
            &roster.points_m,
            1e-12,
        )?;
        let target = if vector == 0 {
            &mut electric
        } else {
            &mut magnetic
        };
        for (row, value) in target.iter_mut().zip(values) {
            if part == 0 {
                row[axis].re = value;
            } else {
                row[axis].im = value;
            }
        }
    }
    if seen.iter().any(|v| !*v) {
        return Err("complete twelve-component native complex vector required".into());
    }
    Ok(CoherentPortPlaneFields {
        frequency_hz,
        source,
        points_m: roster.points_m,
        groups: roster.groups,
        electric_peak: electric,
        magnetic_peak: magnetic,
        field_convention,
    })
}

fn equivalent_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => a
            .as_f64()
            .zip(b.as_f64())
            .is_some_and(|(a, b)| metaclaw_contracts::native_quantity::representation_equal(a, b)),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| equivalent_json(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|b| equivalent_json(v, b)))
        }
        _ => a == b,
    }
}

fn validate_closed_reference(reference: &Value) -> Result<(), Box<dyn std::error::Error>> {
    if reference["schema"] != "metaclaw.coax-native-field-loss-reference/1"
        || reference["all_eight_frequencies_complete"] != true
        || reference["native_analysis_performed"] != false
        || reference["source_restored_before_save"]["verified"] != true
        || reference["forbidden_operation_attempts"] != json!([])
        || reference["rows"].as_array().map(Vec::len) != Some(8)
    {
        return Err("complete closed zero-Analyze eight-row reference required".into());
    }
    Ok(())
}
fn replay_closed_row(
    row: &Value,
    frequency: f64,
    requalify: bool,
) -> Result<Value, Box<dyn std::error::Error>> {
    if !row["frequency_hz"]
        .as_f64()
        .is_some_and(|v| metaclaw_contracts::native_quantity::representation_equal(v, frequency))
        || row["all_source_calibrations_accepted"] != true
        || row["measurements"].as_object().map(serde_json::Map::len) != Some(8)
    {
        return Err("all exact frozen frequencies and eight source patterns required".into());
    }
    let mut totals = Vec::new();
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
        let losses = pattern["raw"]["conductor_losses"]
            .as_array()
            .ok_or("complete original two-conductor loss partition")?;
        if pattern["raw"]["source"]["verified"] != true
            || pattern["calibration"]["numerical_calibration_accepted"] != true
            || losses.len() != 2
            || losses[0]["node"] != "inner_conductor"
            || losses[1]["node"] != "outer_conductor"
        {
            return Err("source-bound original inner/outer conductor observations required".into());
        }
        let values = losses
            .iter()
            .map(|v| {
                metaclaw_contracts::native_quantity::converted(
                    v["raw_scalar"]
                        .as_str()
                        .ok_or_else(|| "original native power literal".to_string())?,
                    "W",
                    true,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let total = values.iter().sum::<f64>();
        if values.iter().any(|v| !v.is_finite() || *v < 0.)
            || !total.is_finite()
            || total <= 0.
            || !pattern["loss"]["total_loss_w"].as_f64().is_some_and(|v| {
                metaclaw_contracts::native_quantity::representation_equal(v, total)
            })
        {
            return Err("original SI watt partition/total differs".into());
        }
        totals.push(total);
    }
    let measurements: BalancedLossMeasurements =
        serde_json::from_value(row["thermal_reference"]["measurements"].clone())?;
    let controls: FieldLossControls =
        serde_json::from_value(row["thermal_reference"]["controls"].clone())?;
    let expected = [
        measurements.common_w,
        measurements.differential_w,
        measurements.real_plus_w,
        measurements.real_minus_w,
        measurements.imaginary_plus_w,
        measurements.imaginary_minus_w,
    ];
    let floor = 2. * f64::from(f32::EPSILON).powi(2) * totals[0].max(totals[1]);
    if controls.reference_ohms != [50., 50.]
        || controls.temperature_k != 300.
        || controls.maximum_voltage_basis_condition != 1e8
        || controls.maximum_relative_solve_residual != 1e-10
        || !metaclaw_contracts::native_quantity::representation_equal(
            controls.minimum_resolved_direct_loss_w,
            floor,
        )
        || expected
            .iter()
            .zip(&totals[2..])
            .any(|(a, b)| !metaclaw_contracts::native_quantity::representation_equal(*a, *b))
    {
        return Err(
            "unchanged closed03 six-loss/Q controls and resolution indicator required".into(),
        );
    }
    let common = &row["measurements"]["common"]["calibration"]["voltage_rms_fine_v"];
    let differential = &row["measurements"]["differential"]["calibration"]["voltage_rms_fine_v"];
    let basis: Vec<Fourier> = serde_json::from_value(json!([
        common[0],
        differential[0],
        common[1],
        differential[1]
    ]))?;
    let fresh = if requalify {
        let mut design = balanced_loss_sources(
            measurements.common_w,
            measurements.differential_w,
            controls.minimum_resolved_direct_loss_w,
        )?;
        design.drives = [
            "common",
            "differential",
            "real_plus",
            "real_minus",
            "imaginary_plus",
            "imaginary_minus",
        ]
        .iter()
        .map(|role| {
            serde_json::from_value(row["measurements"][role]["raw"]["source"]["rust_drive"].clone())
        })
        .collect::<Result<Vec<CoherentLossDrive>, _>>()?;
        field_loss_thermal_reference_with_design(&measurements, &basis, &controls, &design)?
    } else {
        field_loss_thermal_reference(&measurements, &basis, &controls)?
    };
    let replay = serde_json::to_value(fresh)?;
    let proof = replay
        .get("six_power_consistency")
        .cloned()
        .ok_or("mandatory new coherent consistency proof missing")?;
    let mut historical_fields = replay.clone();
    if requalify {
        historical_fields
            .as_object_mut()
            .ok_or("complete reference object")?
            .remove("six_power_consistency");
    }
    if !equivalent_json(&historical_fields, &row["thermal_reference"]) {
        return Err(
            "original fixed Q/G/CSD replay differs; no replacement/correction allowed".into(),
        );
    }
    let mut result = json!({"frequency_hz":frequency,"measurements":measurements,"controls":controls,
        "original_q_common_differential":replay["q_common_differential"],"replayed":true});
    if requalify {
        result["six_power_consistency"] = proof;
        result["all_historical_fields_unchanged"] = json!(true);
        result["new_coherent_gate_accepted"] = json!(true);
    }
    Ok(result)
}
fn replay_closed_reference(reference: Value) -> Result<Value, Box<dyn std::error::Error>> {
    validate_closed_reference(&reference)?;
    let mut rows = Vec::new();
    for (row, frequency) in reference["rows"]
        .as_array()
        .unwrap()
        .iter()
        .zip([1e8, 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14e9])
    {
        rows.push(replay_closed_row(row, frequency, false)?);
    }
    Ok(
        json!({"schema":"metaclaw.closed-coax-loss-reference-replay/1","rows":rows,
        "all_eight_rows_replayed":true,"fixed_closed_Q_unchanged":true,"physical_qualified":false}),
    )
}
fn requalify_closed_reference(reference: Value) -> Result<Value, Box<dyn std::error::Error>> {
    validate_closed_reference(&reference)?;
    let mut rows = Vec::new();
    for (row, frequency) in reference["rows"]
        .as_array()
        .unwrap()
        .iter()
        .zip([1e8, 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14e9])
    {
        rows.push(match replay_closed_row(row, frequency, true) {
            Ok(v) => v,
            Err(e) => json!({"frequency_hz":frequency,"new_coherent_gate_accepted":false,
                "replayed":false,"refusal":e.to_string(),"historical_input_unchanged":true}),
        });
    }
    Ok(
        json!({"schema":"metaclaw.closed-coax-loss-reference-requalification/2",
        "accepted":rows.iter().all(|v|v["new_coherent_gate_accepted"]==true),"rows":rows,
        "all_eight_rows_processed":true,"new_six_power_relative_gate":0.001,
        "added_floor":0,"added_slack":0,"historical_input_unchanged":true,
        "native_analysis_performed":false,"physical_qualified":false}),
    )
}

fn execute(operation: Operation) -> Result<Value, Box<dyn std::error::Error>> {
    Ok(match operation {
        Operation::RawNetwork {
            touchstone_path,
            binding,
            provenance,
        } => serde_json::to_value(diagnose_touchstone_2port(
            &fs::read_to_string(touchstone_path)?,
            binding,
            provenance,
        )?)?,
        Operation::LossTotal {
            surface_loss_raw,
            unit_context,
        } => {
            if unit_context != "native-SurfaceLossDensity-surface-integral-average-SI-W" {
                return Err("explicit native average-power storage context required".into());
            }
            let losses = surface_loss_raw
                .iter()
                .map(|raw| metaclaw_contracts::native_quantity::converted(raw, "W", true))
                .collect::<Result<Vec<_>, _>>()?;
            if losses.iter().any(|p| !p.is_finite() || *p < 0.) {
                return Err("finite nonnegative native conductor loss required".into());
            }
            let total = losses.iter().sum::<f64>();
            if !total.is_finite() || total <= 0. || total > 1. + 64. * f64::EPSILON {
                return Err(
                    "resolved positive passive loss under one watt incidence required".into(),
                );
            }
            json!({"conductor_loss_w":losses,"total_loss_w":total,"raw":surface_loss_raw,"no_additional_factor_half":true})
        }
        Operation::Roster { geometry } => {
            serde_json::to_value(coherent_port_plane_roster(&geometry)?)?
        }
        Operation::RosterCounts { geometry, counts } => {
            serde_json::to_value(coherent_port_plane_roster_with_counts(&geometry, &counts)?)?
        }
        Operation::InitialSources => {
            let mut drives = vec![
                CoherentLossDrive {
                    role: "P1_only".into(),
                    incident_wave_sqrt_w: [Fourier { re: 1., im: 0. }, Fourier::default()],
                    port_powers_w: [1., 0.],
                    port_phases_deg: [0., 0.],
                },
                CoherentLossDrive {
                    role: "P2_only".into(),
                    incident_wave_sqrt_w: [Fourier::default(), Fourier { re: 1., im: 0. }],
                    port_powers_w: [0., 1.],
                    port_phases_deg: [0., 0.],
                },
            ];
            drives.extend(
                balanced_loss_sources(1., 1., 1e-20)?
                    .drives
                    .into_iter()
                    .take(2),
            );
            json!({"drives":drives})
        }
        Operation::ResolutionFloor {
            one_port_loss_w,
            saved_field_precision,
        } => {
            if saved_field_precision != "IEEE-binary32-complex-components"
                || one_port_loss_w
                    .iter()
                    .any(|v| !v.is_finite() || *v <= 0. || *v > 1.)
            {
                return Err("actual binary32 context and positive finite one-watt loss observations required".into());
            }
            let floor =
                2. * f64::from(f32::EPSILON).powi(2) * one_port_loss_w[0].max(one_port_loss_w[1]);
            if !floor.is_finite() || floor <= 0. {
                return Err("loss resolution scale underflow".into());
            }
            json!({"minimum_resolved_direct_loss_w":floor,"one_port_loss_w":one_port_loss_w,"binary32_relative_spacing":f32::EPSILON,"meaning":"Quantization-energy resolution scale only; not total native accuracy, geometry or mesh-error bound."})
        }
        Operation::Plan {
            common_w,
            differential_w,
            minimum_resolved_direct_loss_w,
        } => serde_json::to_value(balanced_loss_sources(
            common_w,
            differential_w,
            minimum_resolved_direct_loss_w,
        )?)?,
        Operation::CalibrateNative {
            geometry,
            source,
            frequency_hz,
            field_convention,
            scattering,
            channels,
        } => {
            let roster = coherent_port_plane_roster(&geometry)?;
            let fields =
                load_native_fields(roster, source, frequency_hz, field_convention, channels)?;
            serde_json::to_value(calibrate_coherent_port_planes(
                &geometry,
                &scattering,
                &fields,
            )?)?
        }
        Operation::IntegrateNativeCounts {
            geometry,
            counts,
            source,
            frequency_hz,
            field_convention,
            scattering,
            channels,
        } => {
            let roster = coherent_port_plane_roster_with_counts(&geometry, &counts)?;
            let fields =
                load_native_fields(roster, source, frequency_hz, field_convention, channels)?;
            serde_json::to_value(integrate_coherent_port_planes_with_counts(
                &geometry,
                &scattering,
                &fields,
                &counts,
            )?)?
        }
        Operation::CompareTerminalRefinements { input } => {
            serde_json::to_value(compare_terminal_integral_refinements(&input)?)?
        }
        Operation::ReplayClosedReference { reference } => replay_closed_reference(reference)?,
        Operation::RequalifyClosedReference { reference } => requalify_closed_reference(reference)?,
        Operation::Reduce {
            measurements,
            voltage_basis_rms_v_per_sqrt_w,
            controls,
        } => serde_json::to_value(field_loss_thermal_reference(
            &measurements,
            &voltage_basis_rms_v_per_sqrt_w,
            &controls,
        )?)?,
    })
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() == 1 && args[0] == "--describe-json" {
        println!(
            "{}",
            json!({"schema":"metaclaw.coax-field-loss-helper-capability/1",
            "implementation":"single-rust-solver","request_schema":"metaclaw.coax-field-loss-reference-request/1",
            "operations":["raw_network","loss_total","roster","initial_sources","resolution_floor","plan","calibrate_native","reduce"],
            "port_plane_voltage_current_gate":0.01,"port_plane_quadrature_gate":0.003,
            "port_plane_incident_power_indicator_gate":0.005,
            "terminal_integral_refinement":{"schema":"metaclaw.coax-terminal-integral-helper/1",
                "operations":["roster_counts","integrate_native_counts","compare_terminal_refinements","replay_closed_reference","requalify_closed_reference"],
                "levels":[64,128,256,512],"maximum_count":512,"maximum_points":3840,
                "matrix_refinement_gate":0.01,"model_agreement_gate":0.03,
                "requires_final_two_pairs":true,"legacy_default_counts":[32,64],"physical_qualified":false},
            "closed_reference_requalification":{"schema":"metaclaw.closed-coax-loss-reference-requalification/2",
                "operation":"requalify_closed_reference","six_power_relative_gate":0.001,"added_floor":0,"added_slack":0},
            "physical_qualified":false})
        );
        return Ok(());
    }
    if args.len() != 2 {
        return Err("usage: coax-field-loss-reference REQUEST.json NEW_OUTPUT.json".into());
    }
    let bytes = fs::read(&args[0])?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err("bounded reference request required".into());
    }
    let request: Request = serde_json::from_slice(&bytes)?;
    if request.schema != "metaclaw.coax-field-loss-reference-request/1" {
        return Err("exact typed reference schema required".into());
    }
    let result = execute(request.operation)?;
    let refused = result["schema"] == "metaclaw.closed-coax-loss-reference-requalification/2"
        && result["accepted"] != true;
    let output = json!({"schema":"metaclaw.coax-field-loss-reference-operation/1","result":result,"physical_qualified":false,"native_authority_verified":false});
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[1])?;
    file.write_all(&serde_json::to_vec_pretty(&output)?)?;
    file.write_all(b"\n")?;
    if refused {
        return Err(
            "new coherent requalification refused; all eight row diagnostics retained".into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refined_field_loader_refuses_non_si_units_before_any_file_read() {
        let input: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/coax-planar-modal/golden-subset.json"
        ))
        .unwrap();
        let geometry: UniformCoax = serde_json::from_value(input["geometry"].clone()).unwrap();
        let roster =
            coherent_port_plane_roster_with_counts(&geometry, &[64, 128, 256, 512]).unwrap();
        let source = CoherentLossDrive {
            role: "P1_only".into(),
            incident_wave_sqrt_w: [Fourier { re: 1., im: 0. }, Fourier::default()],
            port_powers_w: [1., 0.],
            port_phases_deg: [0., 0.],
        };
        let error = load_native_fields(
            roster,
            source,
            2e9,
            "HFSS-FieldsCalculator-peak:+jwt".into(),
            vec![Channel {
                vector: "E".into(),
                axis: "x".into(),
                part: "Real".into(),
                physical_unit: "V/cm".into(),
                path: PathBuf::from("this-path-must-not-be-read"),
            }],
        )
        .unwrap_err();
        assert!(error.to_string().contains("SI field context"));
    }
}

#[cfg(test)]
#[path = "coax_field_loss_reference/requalification_tests.rs"]
mod requalification_tests;
