//! Bounded native-observation codec. No solver/native execution authority.
mod pcb3d_observation;
use metaclaw_circuit::{
    coupling::{
        Binding,
        coax::{
            BalancedLossMeasurements, CoherentLossDrive, FieldLossControls, balanced_loss_sources,
            field_loss_thermal_reference,
        },
        extraction::{Provenance, diagnose_touchstone_2port, parse_native_scalar_points},
    },
    hb::Fourier,
};
use num_complex::Complex64 as C;
use pcb3d_observation::{Geometry, Result};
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
    MatrixRefinement {
        input: Box<pcb3d_observation::matrix_refinement::Input>,
    },
    CompareOperators {
        left_s: [Fourier; 4],
        right_s: [Fourier; 4],
        field_g: [Fourier; 4],
        model_g: [Fourier; 4],
    },
    Roster {
        geometry: Geometry,
        #[serde(default)]
        count: Option<usize>,
    },
    RawNetwork {
        touchstone_path: PathBuf,
        binding: Binding,
        provenance: Provenance,
    },
    NetworkAdmission {
        touchstone_path: PathBuf,
        binding: Binding,
        provenance: Provenance,
    },
    ValidateChannels {
        geometry: Geometry,
        channels: Vec<Channel>,
    },
    InitialSources,
    Plan {
        common_w: f64,
        differential_w: f64,
    },
    LossTotal {
        raw: [String; 3],
    },
    Integrate {
        geometry: Geometry,
        frequency_hz: f64,
        source: CoherentLossDrive,
        scattering: [Fourier; 4],
        channels: Vec<Channel>,
        native_material_w: [f64; 3],
        field_convention: String,
        #[serde(default)]
        count: Option<usize>,
    },
    Reduce {
        measurements: BalancedLossMeasurements,
        voltage_basis_rms_v_per_sqrt_w: Vec<Fourier>,
        temperature_k: f64,
    },
    ReduceBaths {
        material: BalancedLossMeasurements,
        radiation: BalancedLossMeasurements,
        voltage_basis_rms_v_per_sqrt_w: Vec<Fourier>,
        temperature_k: f64,
    },
    Quadrature {
        material_w: [[f64; 3]; 4],
        native_material_w: [f64; 3],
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
fn floor(a: f64, b: f64) -> f64 {
    64. * f64::EPSILON * a.max(b)
}
fn execute(op: Operation) -> Result<Value> {
    Ok(match op {
        Operation::MatrixRefinement { input } => {
            pcb3d_observation::matrix_refinement::compare(&input)?
        }
        Operation::CompareOperators {
            left_s,
            right_s,
            field_g,
            model_g,
        } => pcb3d_observation::compare_operators(left_s, right_s, field_g, model_g)?,
        Operation::Roster { geometry, count } => {
            serde_json::to_value(pcb3d_observation::roster_level(geometry, count)?)?
        }
        Operation::RawNetwork {
            touchstone_path,
            binding,
            provenance,
        } => {
            let raw = diagnose_touchstone_2port(
                &fs::read_to_string(touchstone_path)?,
                binding,
                provenance,
            )?;
            if raw
                .samples
                .iter()
                .map(|r| r.frequency_hz)
                .collect::<Vec<_>>()
                != pcb3d_observation::FREQUENCIES
            {
                return Err("exact ten-point native network required".into());
            }
            serde_json::to_value(raw)?
        }
        Operation::NetworkAdmission {
            touchstone_path,
            binding,
            provenance,
        } => {
            let value = metaclaw_circuit::coupling::extraction::parse_touchstone_2port(
                &fs::read_to_string(touchstone_path)?,
                binding,
                provenance,
            )?;
            if value
                .samples
                .iter()
                .map(|r| r.frequency_hz)
                .collect::<Vec<_>>()
                != pcb3d_observation::FREQUENCIES
            {
                return Err("complete ten-point admitted network".into());
            }
            json!({"production_parser_passed":true,"physical_qualified":false})
        }
        Operation::ValidateChannels { geometry, channels } => {
            let r = pcb3d_observation::roster(geometry)?;
            load_channels(&r.points_m, channels)?;
            json!({"format_validated":true,"points_per_channel":r.points_m.len(),"channels":12,"native_accuracy_verified":false})
        }
        Operation::InitialSources => {
            let mut v = vec![];
            for (role, a) in [("P1_only", [1., 0.]), ("P2_only", [0., 1.])] {
                v.push(CoherentLossDrive {
                    role: role.into(),
                    incident_wave_sqrt_w: a.map(|re| Fourier { re, im: 0. }),
                    port_powers_w: a,
                    port_phases_deg: [0., 0.],
                });
            }
            v.extend(
                balanced_loss_sources(0.5, 0.5, 1e-20)?
                    .drives
                    .into_iter()
                    .take(2),
            );
            json!({"drives":v})
        }
        Operation::Plan {
            common_w,
            differential_w,
        } => {
            json!({"design":balanced_loss_sources(common_w,differential_w,floor(common_w,differential_w))?,"resolution_scope":"f64 arithmetic representability only; not native accuracy bound"})
        }
        Operation::LossTotal { raw } => {
            let v = raw
                .iter()
                .map(|v| metaclaw_contracts::native_quantity::converted(v, "W", true))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let sum = v.iter().sum::<f64>();
            if v.iter().any(|x| !x.is_finite() || *x < 0.)
                || !sum.is_finite()
                || sum <= 0.
                || sum > 1. + 64. * f64::EPSILON
            {
                return Err("positive passive native material loss under 1W required".into());
            }
            json!({"material_w":v,"copper_loss_w":v[0]+v[1],"substrate_loss_w":v[2],"total_loss_w":sum,"no_additional_half":true})
        }
        Operation::Integrate {
            geometry,
            frequency_hz,
            source,
            scattering,
            channels,
            native_material_w,
            field_convention,
            count,
        } => {
            if field_convention != "HFSS-FieldsCalculator-peak:+jwt" || channels.len() != 12 {
                return Err("complete native peak E/H channels required".into());
            }
            let roster = pcb3d_observation::roster(geometry)?;
            let (mut e, mut h) = load_channels(&roster.points_m, channels)?;
            if let Some(n) = count {
                let indices: Vec<_> = roster
                    .groups
                    .iter()
                    .filter(|g| g.count == n)
                    .flat_map(|g| g.start..g.end)
                    .collect();
                e = indices.iter().map(|i| e[*i]).collect();
                h = indices.iter().map(|i| h[*i]).collect();
            }
            pcb3d_observation::integrate(
                geometry,
                frequency_hz,
                &source,
                &scattering,
                (&e, &h),
                native_material_w,
                count,
            )?
        }
        Operation::Reduce {
            measurements,
            voltage_basis_rms_v_per_sqrt_w,
            temperature_k,
        } => {
            if temperature_k != 300.15 {
                return Err("exact passive ambient300.15K required".into());
            }
            serde_json::to_value(field_loss_thermal_reference(
                &measurements,
                &voltage_basis_rms_v_per_sqrt_w,
                &FieldLossControls {
                    reference_ohms: [50., 50.],
                    temperature_k,
                    minimum_resolved_direct_loss_w: floor(
                        measurements.common_w,
                        measurements.differential_w,
                    ),
                    maximum_voltage_basis_condition: 1e8,
                    maximum_relative_solve_residual: 1e-10,
                },
            )?)?
        }
        Operation::ReduceBaths {
            material,
            radiation,
            voltage_basis_rms_v_per_sqrt_w,
            temperature_k,
        } => pcb3d_observation::reduce_baths(
            &material,
            &radiation,
            &voltage_basis_rms_v_per_sqrt_w,
            temperature_k,
        )?,
        Operation::Quadrature {
            material_w,
            native_material_w,
        } => {
            if material_w
                .iter()
                .flatten()
                .chain(native_material_w.iter())
                .any(|x| !x.is_finite() || *x <= 0.)
            {
                return Err("resolved positive material quadrature".into());
            }
            let adjacent: Vec<_> = material_w
                .windows(2)
                .map(|p| std::array::from_fn::<_, 3, _>(|i| (p[0][i] - p[1][i]).abs() / p[1][i]))
                .collect();
            let native: Vec<_> = material_w
                .iter()
                .map(|p| {
                    std::array::from_fn::<_, 3, _>(|i| {
                        (p[i] - native_material_w[i]).abs() / native_material_w[i]
                    })
                })
                .collect();
            if adjacent
                .iter()
                .chain(native.iter())
                .flatten()
                .any(|x| !x.is_finite())
            {
                return Err("unrepresentable quadrature error".into());
            }
            json!({"adjacent_relative":adjacent,"native_relative":native,"accepted":adjacent.iter().skip(1).chain(native.iter().skip(2)).flatten().all(|v|*v<=0.01)})
        }
    })
}
type Fields = Vec<[C; 3]>;
fn load_channels(points: &[[f64; 3]], channels: Vec<Channel>) -> Result<(Fields, Fields)> {
    if channels.len() != 12 {
        return Err("complete12 channels".into());
    }
    let mut e = vec![[C::default(); 3]; points.len()];
    let mut h = e.clone();
    let mut seen = [false; 12];
    for ch in channels {
        let vector = match ch.vector.as_str() {
            "E" => 0,
            "H" => 1,
            _ => return Err("field vector".into()),
        };
        let axis = match ch.axis.as_str() {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => return Err("axis".into()),
        };
        let part = match ch.part.as_str() {
            "Real" => 0,
            "Imag" => 1,
            _ => return Err("complex part".into()),
        };
        let id = vector * 6 + axis * 2 + part;
        if seen[id] || ch.physical_unit != if vector == 0 { "V/m" } else { "A/m" } {
            return Err("duplicate/wrong-unit field channel".into());
        }
        seen[id] = true;
        let size = fs::metadata(&ch.path)?.len();
        if size == 0 || size > 8 * 1024 * 1024 {
            return Err("bounded raw channel".into());
        }
        let values = parse_native_scalar_points(&fs::read_to_string(ch.path)?, points, 1e-12)?;
        let target = if vector == 0 { &mut e } else { &mut h };
        for (row, value) in target.iter_mut().zip(values) {
            if part == 0 {
                row[axis].re = value
            } else {
                row[axis].im = value
            }
        }
    }
    Ok((e, h))
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.get(1).is_some_and(|value| value == "--describe-json") {
        if args.len() != 2 {
            return Err("--describe-json takes no file arguments".into());
        }
        println!(
            "{}",
            serde_json::to_string(&json!({
                "schema":"metaclaw.pcb3d-observation-capabilities/1",
                "implementation":"single-rust-solver",
                "request_schema":"metaclaw.pcb3d-observation-request/2",
                "result_schema":"metaclaw.pcb3d-observation-result/2",
                "operations":["matrix_refinement","compare_operators","roster","raw_network","network_admission","validate_channels","initial_sources","plan","loss_total","integrate","reduce","reduce_baths","quadrature"],
                "maximum_request_bytes":8*1024*1024,"maximum_result_bytes":16*1024*1024,
                "maximum_channel_bytes":8*1024*1024,"field_channels":12,
                "quadrature_counts":pcb3d_observation::COUNTS,
                "frequencies_hz":pcb3d_observation::FREQUENCIES,
                "field_convention":"HFSS-FieldsCalculator-peak:+jwt",
                "native_authority_verified":false,"physical_qualified":false
            }))?
        );
        return Ok(());
    }
    if args.len() != 3 {
        return Err("request.json result.json required".into());
    }
    let bytes = fs::read(&args[1])?;
    if bytes.is_empty() || bytes.len() > 8 * 1024 * 1024 {
        return Err("bounded request".into());
    }
    let request: Request = serde_json::from_slice(&bytes)?;
    if request.schema != "metaclaw.pcb3d-observation-request/2" {
        return Err("request schema".into());
    }
    let value = json!({"schema":"metaclaw.pcb3d-observation-result/2","physical_qualified":false,"native_authority_verified":false,"result":execute(request.operation)?});
    let bytes = serde_json::to_vec_pretty(&value)?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err("bounded result".into());
    }
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    out.write_all(&bytes)?;
    Ok(())
}

#[cfg(test)]
mod codec_tests {
    use super::*;
    #[test]
    fn actual_scalar_table_codec_refuses_missing_duplicate_unit_coordinate_and_nonfinite() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap();
        let folder = base.join(format!("pcb3d-codec-{}", std::process::id()));
        fs::create_dir(&folder).unwrap();
        let points = [[0., 0., 0.], [1., 0., 0.]];
        let channels = || {
            let mut list = vec![];
            for vector in ["E", "H"] {
                for axis in ["x", "y", "z"] {
                    for part in ["Real", "Imag"] {
                        let path = folder.join(format!("{vector}-{axis}-{part}.fld"));
                        fs::write(&path, "X Y Z Value\n0 0 0 1\n1 0 0 2\n").unwrap();
                        list.push(Channel {
                            vector: vector.into(),
                            axis: axis.into(),
                            part: part.into(),
                            physical_unit: if vector == "E" { "V/m" } else { "A/m" }.into(),
                            path,
                        });
                    }
                }
            }
            list
        };
        assert!(load_channels(&points, channels()).is_ok());
        let mut wrong = channels();
        wrong.pop();
        assert!(load_channels(&points, wrong).is_err());
        let mut wrong = channels();
        wrong[1].part = "Real".into();
        assert!(load_channels(&points, wrong).is_err());
        let mut wrong = channels();
        wrong[0].physical_unit = "mV/m".into();
        assert!(load_channels(&points, wrong).is_err());
        let wrong = channels();
        fs::write(&wrong[0].path, "0 0 0 1\n2 0 0 2\n").unwrap();
        assert!(load_channels(&points, wrong).is_err());
        let wrong = channels();
        fs::write(&wrong[0].path, "0 0 0 nan\n1 0 0 2\n").unwrap();
        assert!(load_channels(&points, wrong).is_err());
        assert_eq!(folder.parent().unwrap(), base);
        fs::remove_dir_all(folder).unwrap();
    }
}
