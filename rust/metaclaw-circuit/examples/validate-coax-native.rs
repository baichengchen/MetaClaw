//! Consume retained native files; native launch/authority remains external.
use metaclaw_circuit::{
    coupling::{
        Binding,
        coax::{
            CoaxValidationControls, NativeCoaxObservation, NativeQuadratureGroup, UniformCoax,
            compare_native_coax, compare_native_sweeps,
        },
        extraction::{Provenance, SourceKind, parse_native_scalar_points, parse_touchstone_2port},
    },
    hb::Fourier,
};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 5 {
        return Err("usage: validate-coax-native REFERENCE.json NATIVE_PROJECTION.json CONTROLS.json NATIVE.s2p NEW_OUTPUT_DIRECTORY".into());
    }
    let reference: Value = serde_json::from_slice(&fs::read(&args[0])?)?;
    let geometry: UniformCoax = serde_json::from_value(reference["geometry"].clone())?;
    let projection: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    if projection["schema"] != "metaclaw.coax-native-data-projection/1"
        || projection["native_execution_complete"] != true
        || projection["source_geometry_readback_accepted"] != true
    {
        return Err("authoritative completed native run/source/geometry readback required; projection alone cannot supply it".into());
    }
    let run = projection["native_run_id"]
        .as_str()
        .ok_or("native run identity")?;
    let controls: CoaxValidationControls = serde_json::from_slice(&fs::read(&args[2])?)?;
    let provenance=Provenance{source_kind:SourceKind::NativeOutput,native_run_id:Some(run.into()),
        geometry_artifact:projection["native_project_path"].as_str().ok_or("native project")?.into(),
        network_artifact:PathBuf::from(&args[3]).to_string_lossy().into_owned(),material_ids:serde_json::from_value(projection["native_material_ids"].clone())?,
        limitations:vec!["Only the frozen51RFsamples; separate geometry-bound DC/analyticreference; not a continuous native-band proof".into(),"Two successive mesh comparisons and actual transistor connection remain separate".into()]};
    let binding = Binding {
        geometry_id: provenance.geometry_artifact.clone(),
        extraction_id: run.into(),
        circuit_id: "unchanged-IHP-coax-candidate".into(),
        port_names: vec!["P1".into(), "P2".into()],
        reference_planes: vec![
            "actual-annular-face:z=0m".into(),
            format!("actual-annular-face:z={}m", geometry.length_m),
        ],
        reference_ohms: vec![50., 50.],
        wave_convention: "power-rms:+jwt".into(),
    };
    let network = parse_touchstone_2port(&fs::read_to_string(&args[3])?, binding, provenance)?;
    let roles = &projection["native_network_exports"];
    if roles["accepted"] != true
        || roles["network_method"] != "Interpolating"
        || std::path::Path::new(roles["roles"]["network"].as_str().ok_or("network role")?)
            != std::path::Path::new(&args[3])
    {
        return Err("explicit original native dual-sweep roles required".into());
    }
    let direct_path = roles["roles"]["direct_field_network"]
        .as_str()
        .ok_or("native direct sweep role")?;
    let mut direct_provenance = network.provenance.clone();
    direct_provenance.network_artifact = direct_path.into();
    let direct = parse_touchstone_2port(
        &fs::read_to_string(direct_path)?,
        network.binding.clone(),
        direct_provenance,
    )?;
    let sweep_comparison = compare_native_sweeps(
        &network,
        &direct,
        &controls.required_observation_frequencies_hz,
        0.001,
    )?;
    let raw = &projection["native_observations"];
    if raw["schema"] != "metaclaw.hfss-coax-observations/1" || raw["accepted"] != true {
        return Err("complete original native export roster required".into());
    }
    let points: Vec<[f64; 3]> = serde_json::from_value(raw["points_m"].clone())?;
    let groups: Vec<NativeQuadratureGroup> = raw["quadrature_groups"]
        .as_array()
        .ok_or("quadrature groups")?
        .iter()
        .map(|v| {
            Ok(NativeQuadratureGroup {
                kind: v["kind"].as_str().ok_or("group kind")?.into(),
                count: v["count"].as_u64().ok_or("group count")? as usize,
                start: v["start"].as_u64().ok_or("group start")? as usize,
                z_m: v["z_m"].as_f64().ok_or("group plane")?,
            })
        })
        .collect::<Result<_, Box<dyn std::error::Error>>>()?;
    let mut observations = Vec::new();
    for row in raw["observations"]
        .as_array()
        .ok_or("native observations")?
    {
        let mut electric = vec![[Fourier::default(); 3]; points.len()];
        let mut magnetic = electric.clone();
        let mut seen = [false; 12];
        for channel in row["channels"].as_array().ok_or("native channels")? {
            let vector = match channel["vector"].as_str() {
                Some("E") => 0,
                Some("H") => 1,
                _ => return Err("known field vector required".into()),
            };
            let axis = match channel["axis"].as_str() {
                Some("x") => 0,
                Some("y") => 1,
                Some("z") => 2,
                _ => return Err("known global axis required".into()),
            };
            let part = match channel["part"].as_str() {
                Some("Real") => 0,
                Some("Imag") => 1,
                _ => return Err("explicit complex component required".into()),
            };
            if channel["physical_unit"] != if vector == 0 { "V/m" } else { "A/m" } {
                return Err("native SI field context differs".into());
            }
            let id = vector * 6 + axis * 2 + part;
            if seen[id] {
                return Err("duplicate native component".into());
            }
            seen[id] = true;
            let path = channel["path"].as_str().ok_or("native field path")?;
            let values = parse_native_scalar_points(&fs::read_to_string(path)?, &points, 1e-12)?;
            let target = if vector == 0 {
                &mut electric
            } else {
                &mut magnetic
            };
            for (row, value) in target.iter_mut().zip(values) {
                if part == 0 {
                    row[axis].re = value
                } else {
                    row[axis].im = value
                }
            }
        }
        if seen.iter().any(|v| !v) {
            return Err("missing native field component".into());
        }
        let losses = row["copper_loss_integrals"]
            .as_array()
            .ok_or("native loss integrals")?;
        if losses.len() != 2
            || losses[0]["node"] != "inner_conductor"
            || losses[1]["node"] != "outer_conductor"
        {
            return Err("both actual native conductor losses required".into());
        }
        let copper_loss_w = [
            losses[0]["power_w"]
                .as_f64()
                .ok_or("parsed native SI loss")?,
            losses[1]["power_w"]
                .as_f64()
                .ok_or("parsed native SI loss")?,
        ];
        observations.push(NativeCoaxObservation {
            frequency_hz: row["frequency_hz"].as_f64().ok_or("frequency")?,
            points_m: points.clone(),
            electric_peak: electric,
            magnetic_peak: magnetic,
            quadrature_groups: groups.clone(),
            copper_loss_w,
            field_convention: "HFSS-FieldsCalculator-peak:+jwt".into(),
            incident_powers_w: [1., 0.],
        });
    }
    let output = PathBuf::from(&args[4]);
    fs::create_dir(&output)?;
    fs::write(
        output.join("native-input.json"),
        serde_json::to_vec_pretty(&json!({"network":network,"observations":observations,
            "native_mesh_level_id":projection["native_mesh_level_id"].as_str().unwrap_or(run)}))?,
    )?;
    let result = compare_native_coax(&geometry, &network, &observations, &controls)?;
    fs::write(
        output.join("comparison.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    fs::write(
        output.join("direct-sweep-comparison.json"),
        serde_json::to_vec_pretty(&sweep_comparison)?,
    )?;
    fs::write(
        output.join("direct-native-input.json"),
        serde_json::to_vec_pretty(&json!({"network":direct,"observations":observations,
            "diagnostic_role":"actual-source-bound-eight-direct-saved-field-frequencies"}))?,
    )?;
    println!(
        "native independent numerical checks {}, maximumcomplexS {}, maximum32/64quadrature {}; physicalqualification remains separate",
        result.numerical_checks_accepted,
        result.maximum_complex_s_relative,
        result.maximum_quadrature_relative
    );
    if !result.numerical_checks_accepted || !sweep_comparison.numerical_checks_accepted {
        return Err("frozen native/reference gates failed; original result retained".into());
    }
    Ok(())
}
