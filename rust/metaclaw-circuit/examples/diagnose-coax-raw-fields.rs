//! Source-bound retained-file indicators only; never creates admitted native input.
use metaclaw_circuit::{
    coupling::{
        Binding,
        coax::{
            CoaxValidationControls, NativeCoaxObservation, NativeQuadratureGroup,
            RawCoaxIncidentScattering, UniformCoax, diagnose_native_coax_fields,
        },
        extraction::{Provenance, diagnose_touchstone_2port, parse_native_scalar_points},
    },
    hb::Fourier,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    geometry: UniformCoax,
    binding: Binding,
    provenance: Provenance,
    controls: CoaxValidationControls,
}

fn observations(
    projection: &Value,
) -> Result<Vec<NativeCoaxObservation>, Box<dyn std::error::Error>> {
    let raw = &projection["native_observations"];
    if raw["schema"] != "metaclaw.hfss-coax-observations/1"
        || raw["accepted"] != true
        || projection["field_convention"] != "HFSS-FieldsCalculator-peak:+jwt"
        || projection["incident_powers_w"] != json!([1., 0.])
    {
        return Err("complete original peak-field/source export roster required".into());
    }
    let points: Vec<[f64; 3]> = serde_json::from_value(raw["points_m"].clone())?;
    let groups: Vec<NativeQuadratureGroup> = raw["quadrature_groups"]
        .as_array()
        .ok_or("quadrature roster")?
        .iter()
        .map(|v| {
            Ok(NativeQuadratureGroup {
                kind: v["kind"].as_str().ok_or("quadrature kind")?.into(),
                count: v["count"].as_u64().ok_or("quadrature count")? as usize,
                start: v["start"].as_u64().ok_or("quadrature start")? as usize,
                z_m: v["z_m"].as_f64().ok_or("quadrature plane")?,
            })
        })
        .collect::<Result<_, Box<dyn std::error::Error>>>()?;
    let mut result = Vec::new();
    for row in raw["observations"].as_array().ok_or("observation roster")? {
        let mut electric = vec![[Fourier::default(); 3]; points.len()];
        let mut magnetic = electric.clone();
        let mut seen = [false; 12];
        for channel in row["channels"].as_array().ok_or("field channels")? {
            let vector = match channel["vector"].as_str() {
                Some("E") => 0,
                Some("H") => 1,
                _ => return Err("known field vector".into()),
            };
            let axis = match channel["axis"].as_str() {
                Some("x") => 0,
                Some("y") => 1,
                Some("z") => 2,
                _ => return Err("known field axis".into()),
            };
            let part = match channel["part"].as_str() {
                Some("Real") => 0,
                Some("Imag") => 1,
                _ => return Err("explicit complex component".into()),
            };
            if channel["physical_unit"] != if vector == 0 { "V/m" } else { "A/m" } {
                return Err("original SI field units required".into());
            }
            let id = vector * 6 + axis * 2 + part;
            if seen[id] {
                return Err("duplicate field component".into());
            }
            seen[id] = true;
            let values = parse_native_scalar_points(
                &fs::read_to_string(channel["path"].as_str().ok_or("field path")?)?,
                &points,
                1e-12,
            )?;
            let target = if vector == 0 {
                &mut electric
            } else {
                &mut magnetic
            };
            for (point, value) in target.iter_mut().zip(values) {
                if part == 0 {
                    point[axis].re = value;
                } else {
                    point[axis].im = value;
                }
            }
        }
        if seen.iter().any(|v| !*v) {
            return Err("missing original field component".into());
        }
        let losses = row["copper_loss_integrals"]
            .as_array()
            .ok_or("loss roster")?;
        if losses.len() != 2 {
            return Err("both original conductor losses required".into());
        }
        let mut powers = [0.; 2];
        for (index, node) in ["inner_conductor", "outer_conductor"].iter().enumerate() {
            let loss = &losses[index];
            if loss["node"] != *node
                || loss["unit_context"]
                    != "SurfaceLossDensity integrated over native conductor surface, SI watts"
            {
                return Err(
                    "source-bound original conductor/quantity/SI watt context required".into(),
                );
            }
            let text = fs::read_to_string(loss["path"].as_str().ok_or("original loss file")?)?;
            let lines: Vec<_> = text
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if lines.len() != 2
                || lines[0]
                    != format!("Scalar data \"Integrate(Surface({node}), SurfaceLossDensity)\"")
            {
                return Err("exact native conductor loss header/one scalar required".into());
            }
            let value = metaclaw_contracts::native_quantity::scalar(lines[1])?;
            let declared = loss["power_w"].as_f64().ok_or("declared loss power")?;
            let literal = metaclaw_contracts::native_quantity::scalar(
                loss["raw_scalar"].as_str().ok_or("declared loss scalar")?,
            )?;
            if !metaclaw_contracts::native_quantity::representation_equal(value, declared)
                || !metaclaw_contracts::native_quantity::representation_equal(value, literal)
            {
                return Err("original loss file differs from bound projection".into());
            }
            powers[index] = value;
        }
        result.push(NativeCoaxObservation {
            frequency_hz: row["frequency_hz"]
                .as_f64()
                .ok_or("observation frequency")?,
            points_m: points.clone(),
            electric_peak: electric,
            magnetic_peak: magnetic,
            quadrature_groups: groups.clone(),
            copper_loss_w: powers,
            field_convention: "HFSS-FieldsCalculator-peak:+jwt".into(),
            incident_powers_w: [1., 0.],
        });
    }
    Ok(result)
}

fn run(args: &[std::ffi::OsString], output: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let input = fs::read(&args[0])?;
    let projection_input = fs::read(&args[1])?;
    let network_input = fs::read_to_string(&args[2])?;
    fs::write(output.join("raw-request.json"), &input)?;
    fs::write(output.join("original-projection.json"), &projection_input)?;
    fs::write(output.join("original.s2p"), &network_input)?;
    let request: Request = serde_json::from_slice(&input)?;
    let projection: Value = serde_json::from_slice(&projection_input)?;
    if projection["schema"] != "metaclaw.coax-native-data-projection/1"
        || projection["native_execution_complete"] != true
        || projection["source_geometry_readback_accepted"] != true
        || projection["native_run_id"] != request.binding.extraction_id
        || projection["native_project_path"] != request.binding.geometry_id
        || projection["native_material_ids"]
            != serde_json::to_value(&request.provenance.material_ids)?
    {
        return Err(
            "exact original projection source/project/material identity required for raw diagnosis"
                .into(),
        );
    }
    let roles = &projection["native_network_exports"];
    if roles["accepted"] != true
        || !["network", "direct_field_network"].iter().any(|role| {
            roles["roles"][role]
                .as_str()
                .is_some_and(|p| Path::new(p) == Path::new(&args[2]))
        })
        || Path::new(&request.provenance.network_artifact) != Path::new(&args[2])
    {
        return Err("exact original bound network role required".into());
    }
    let raw = diagnose_touchstone_2port(
        &network_input,
        request.binding.clone(),
        request.provenance.clone(),
    )?;
    let incident: Vec<_> = raw
        .samples
        .iter()
        .map(|s| RawCoaxIncidentScattering {
            frequency_hz: s.frequency_hz,
            scattering: s.scattering,
        })
        .collect();
    let fields = observations(&projection)?;
    let report = diagnose_native_coax_fields(
        &request.geometry,
        &request.binding,
        &request.provenance,
        &incident,
        &fields,
        &request.controls,
    )?;
    fs::write(
        output.join("raw-scattering-unqualified.json"),
        serde_json::to_vec_pretty(&raw)?,
    )?;
    fs::write(
        output.join("raw-fields-unqualified.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 4 {
        return Err("usage: diagnose-coax-raw-fields RAW_REQUEST.json ORIGINAL_PROJECTION.json ORIGINAL_NETWORK.s2p NEW_OUTPUT_DIRECTORY".into());
    }
    let output = PathBuf::from(&args[3]);
    fs::create_dir(&output)?;
    if let Err(error) = run(&args, &output) {
        fs::write(
            output.join("failure.json"),
            serde_json::to_vec_pretty(
                &json!({"status":"raw_unqualified","stage":"strict retained raw field diagnosis","error":error.to_string()}),
            )?,
        )?;
        return Err(error);
    }
    Ok(())
}
