//! Bounded retained-source comparison setup. This is not solver admission.
use super::*;

const SOURCE: &str = "metaclaw.retained-triband-project-source/1";
const JOB: &str = "f0dfb168e75e4a2bbe705659abf9db53";
const CANDIDATE: &str = "c000109";
const EPS0: f64 = 8.8541878128e-12;

fn require(ok: bool, message: &str) -> Result<(), ApiError> {
    if ok {
        Ok(())
    } else {
        Err(super::super::bad(message))
    }
}

fn closed(value: &Value, keys: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|v| v.len() == keys.len() && keys.iter().all(|k| v.contains_key(*k)))
}

fn number(value: &Value) -> Result<f64, ApiError> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| super::super::bad("Tri-band finite source scalar absent"))
}

fn vector(value: &Value) -> Result<[f64; 3], ApiError> {
    require(
        valid_points(&json!([value]), 1),
        "Tri-band source point absent",
    )?;
    Ok([number(&value[0])?, number(&value[1])?, number(&value[2])?])
}

fn rows(value: &Value, count: usize) -> Result<&Vec<Value>, ApiError> {
    value
        .as_array()
        .filter(|v| v.len() == count)
        .ok_or_else(|| super::super::bad("Tri-band source roster count differs"))
}

// A source-only serialization/arithmetic allowance, never a CAD tolerance:
// each coordinate is three products and their sum plus one translation.
// 32 epsilon times the sum of absolute operands covers the two language
// evaluations, including cancellation, before observing any native project.
fn arithmetic_equal(actual: f64, expected: f64, operand_magnitude: f64) -> bool {
    actual.is_finite()
        && expected.is_finite()
        && operand_magnitude.is_finite()
        && (actual == expected
            || (actual - expected).abs() <= 32. * f64::EPSILON * operand_magnitude)
}

fn transformed(local: [f64; 3], origin: [f64; 3], axes: [[f64; 3]; 3]) -> [f64; 3] {
    std::array::from_fn(|i| origin[i] + (0..3).fold(0., |sum, j| sum + local[j] * axes[j][i]))
}

fn world_point_matches(
    value: &Value,
    local: [f64; 3],
    origin: [f64; 3],
    axes: [[f64; 3]; 3],
) -> Result<bool, ApiError> {
    let actual = vector(value)?;
    let expected = transformed(local, origin, axes);
    Ok((0..3).all(|i| {
        arithmetic_equal(
            actual[i],
            expected[i],
            origin[i].abs() + (0..3).map(|j| (local[j] * axes[j][i]).abs()).sum::<f64>(),
        )
    }))
}

fn identity_frame(frame: &Value, parent: Value, translation: &Value) -> bool {
    frame["parent"] == parent
        && copied_equal(&frame["transform"]["translation"], translation)
        && frame["transform"]["rotation"]["kind"] == "euler_xyz"
        && copied_equal(&frame["transform"]["rotation"]["value"], &json!([0, 0, 0]))
        && copied_equal(&frame["transform"]["scale"], &json!([1, 1, 1]))
}

fn export_translation(origin: [f64; 3], axes: [[f64; 3]; 3]) -> [f64; 3] {
    std::array::from_fn(|i| -(0..3).fold(0., |sum, j| sum + axes[i][j] * origin[j]))
}

fn transpose(axes: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| axes[j][i]))
}

#[derive(Clone, Copy)]
struct ExportMapping {
    forward_rotation: [[f64; 3]; 3],
    forward_translation: [f64; 3],
    inverse_rotation: [[f64; 3]; 3],
    inverse_translation: [f64; 3],
}

fn validate_export_frame(
    package: &Value,
    source_frame: &Value,
    origin: [f64; 3],
    axes: [[f64; 3]; 3],
) -> Result<ExportMapping, ApiError> {
    let descriptor = &package["adapter_options"]["export_frame"];
    let source = &descriptor["source_frame"];
    let destination = &descriptor["destination_frame"];
    let forward = &descriptor["source_to_export"];
    let inverse = &descriptor["export_to_source"];
    let translation = export_translation(origin, axes);
    require(
        closed(
            descriptor,
            &[
                "schema",
                "policy",
                "point_convention",
                "axis_roles",
                "source_frame",
                "destination_frame",
                "source_to_export",
                "export_to_source",
                "substrate_bottom_z_mm",
                "radiation_padding",
                "roundtrip",
            ],
        ) && descriptor["schema"] == "metaclaw.retained-triband-export-frame/1"
            && descriptor["policy"] == "standalone_board_xy"
            && descriptor["point_convention"] == "column_vector_rotation_then_translation"
            && descriptor["axis_roles"]
                == json!({"x":"board_length","y":"board_width","z":"layer_stack"})
            && copied_equal(descriptor, &package["facts"]["export_frame"])
            && copied_equal(
                descriptor,
                &package["simir"]["metadata"]["retained_triband"]["export_frame"],
            )
            && closed(source, &["origin_mm", "x_axis", "y_axis", "z_axis"])
            && source
                == &json!({"origin_mm":source_frame["origin_mm"],"x_axis":source_frame["x_axis"],
                "y_axis":source_frame["y_axis"],"z_axis":source_frame["z_axis"]})
            && copied_equal(
                destination,
                &json!({"origin_mm":[0,0,0],"x_axis":[1,0,0],"y_axis":[0,1,0],"z_axis":[0,0,1]}),
            )
            && closed(forward, &["rotation", "translation_mm"])
            && closed(inverse, &["rotation", "translation_mm"])
            && copied_equal(&forward["rotation"], &json!(axes))
            && copied_equal(&inverse["rotation"], &json!(transpose(axes)))
            && copied_equal(&inverse["translation_mm"], &source_frame["origin_mm"])
            && descriptor["substrate_bottom_z_mm"].as_f64() == Some(0.)
            && copied_equal(
                &descriptor["radiation_padding"],
                &json!({"value":15,"unit":"mm","axes":"export"}),
            )
            && closed(
                &descriptor["roundtrip"],
                &["verified", "maximum_error_mm", "tolerance_mm"],
            )
            && descriptor["roundtrip"]["verified"] == true
            && descriptor["roundtrip"]["tolerance_mm"].as_f64() == Some(1e-9),
        "Tri-band standalone board-XY rigid export contract differs",
    )?;
    let actual_translation = vector(&forward["translation_mm"])?;
    require(
        (0..3).all(|i| {
            arithmetic_equal(
                actual_translation[i],
                translation[i],
                (0..3).map(|j| (axes[i][j] * origin[j]).abs()).sum(),
            )
        }),
        "Tri-band source-to-export origin differs",
    )?;
    let reported_error = number(&descriptor["roundtrip"]["maximum_error_mm"])?;
    require(
        (0. ..=1e-9).contains(&reported_error),
        "Tri-band rigid roundtrip error differs",
    )?;
    rows(&forward["rotation"], 3)?;
    rows(&inverse["rotation"], 3)?;
    Ok(ExportMapping {
        forward_rotation: [
            vector(&forward["rotation"][0])?,
            vector(&forward["rotation"][1])?,
            vector(&forward["rotation"][2])?,
        ],
        forward_translation: actual_translation,
        inverse_rotation: [
            vector(&inverse["rotation"][0])?,
            vector(&inverse["rotation"][1])?,
            vector(&inverse["rotation"][2])?,
        ],
        inverse_translation: vector(&inverse["translation_mm"])?,
    })
}

fn export_point_matches(
    source_value: &Value,
    export_value: &Value,
    local: [f64; 3],
    origin: [f64; 3],
    axes: [[f64; 3]; 3],
    mapping: ExportMapping,
) -> Result<f64, ApiError> {
    let source = vector(source_value)?;
    let exported = vector(export_value)?;
    require(
        world_point_matches(source_value, local, origin, axes)?
            && copied_equal(export_value, &json!(local))
            && world_point_matches(
                export_value,
                source,
                mapping.forward_translation,
                transpose(mapping.forward_rotation),
            )?
            && world_point_matches(
                source_value,
                exported,
                mapping.inverse_translation,
                transpose(mapping.inverse_rotation),
            )?,
        "Tri-band source/export true corner or rigid inverse mapping differs",
    )?;
    let mapped = transformed(
        source,
        mapping.forward_translation,
        transpose(mapping.forward_rotation),
    );
    let inverse = transformed(
        exported,
        mapping.inverse_translation,
        transpose(mapping.inverse_rotation),
    );
    let restored = transformed(
        mapped,
        mapping.inverse_translation,
        transpose(mapping.inverse_rotation),
    );
    let restored_export = transformed(
        inverse,
        mapping.forward_translation,
        transpose(mapping.forward_rotation),
    );
    let error = (0..3)
        .flat_map(|i| {
            [
                (mapped[i] - exported[i]).abs(),
                (inverse[i] - source[i]).abs(),
                (restored[i] - source[i]).abs(),
                (restored_export[i] - exported[i]).abs(),
            ]
        })
        .fold(0., f64::max);
    require(
        error <= 1e-9 && world_point_matches(source_value, exported, origin, axes)?,
        "Tri-band rigid source/export roundtrip differs",
    )?;
    Ok(error)
}

pub(super) fn validate_triband_package(
    package: &Value,
    parameters: &TriBandParameters,
) -> Result<(), ApiError> {
    parameters.validate()?;
    check_package_size(
        Domain::TriBand,
        serde_json::to_vec(package)
            .map_err(super::super::io_error)?
            .len(),
    )?;
    let canonical = &package["canonical"];
    let facts = &package["facts"];
    let simir = &package["simir"];
    let binding = &simir["metadata"]["retained_triband"];
    let source = &facts["source"];
    let geometry = &facts["geometry"];
    let options = &package["adapter_options"];
    let band_index = usize::from(parameters.band_index);
    let copied =
        serde_json::from_value::<TriBandParameters>(package["generation"]["parameters"].clone());
    require(
        closed(
            package,
            &[
                "canonical",
                "adapter_options",
                "simir",
                "assessment",
                "facts",
                "limitations",
                "generation",
                "native_launches",
                "analyze_calls",
            ],
        ) && closed(
            canonical,
            &[
                "schema",
                "job_id",
                "candidate_id",
                "input",
                "geometry",
                "rf",
                "result",
                "source_binding",
            ],
        ) && copied.as_ref().is_ok_and(|v| v == parameters)
            && package["generation"]["kind"] == "canonical"
            && package["generation"]["tool"] == TRIBAND_TOOL
            && package["generation"]["canonical_schema"] == SOURCE
            && package["generation"]["geometry_nodes"] == 33
            && package["generation"]["preview_derived_from_canonical"] == true
            && package["native_launches"] == 0
            && package["analyze_calls"] == 0
            && canonical["schema"] == SOURCE
            && canonical["job_id"] == JOB
            && canonical["candidate_id"] == CANDIDATE
            && copied_equal(canonical, &binding["canonical_source"])
            && copied_equal(&canonical["geometry"], &binding["source_geometry"])
            && copied_equal(&canonical["input"]["design"], &binding["original_design"])
            && binding["source_schema"] == SOURCE
            && binding["job_id"] == JOB
            && binding["candidate_id"] == CANDIDATE
            && binding["band_index"].as_u64() == Some(band_index as u64)
            && source["source_schema"] == SOURCE
            && source["job_id"] == JOB
            && source["candidate_id"] == CANDIDATE
            && source["band_index"].as_u64() == Some(band_index as u64)
            && source["design_id"] == canonical["input"]["design"]["id"]
            && source["revision"] == canonical["input"]["design"]["revision"]
            && source["original_native_status"] == "succeeded/time_limit"
            && source["original_outer_status"] == "failed"
            && canonical["source_binding"]["job_id"] == JOB
            && canonical["source_binding"]["candidate_id"] == CANDIDATE
            && canonical["source_binding"]["candidate_manifest"]["jobId"] == JOB
            && canonical["source_binding"]["candidate_manifest"]["candidateId"] == CANDIDATE
            && canonical["source_binding"]["candidate_manifest"]["schema"]
                == "metaclaw.antenna-studio-candidate/1"
            && canonical["source_binding"]["original_outer_status"] == "failed"
            && canonical["source_binding"]["original_native_status"] == "succeeded/time_limit"
            && canonical["input"]["design"]["schema"] == "metaclaw.antenna-studio/1"
            && canonical["geometry"]["schema"] == "metaclaw.antenna-studio-geometry/1"
            && facts["setup_state"] == "unsolved_retained_comparison_input"
            && facts["requested_modes_per_port"] == 1
            && geometry["kind"] == "retained_triband"
            && geometry["units"] == "mm"
            && simir["units"]["length"] == "mm"
            && simir["metadata"]["project_file_only"]
                == json!({"schema":"metaclaw.hfss-project-file-only/1","scope":"retained_triband_setup_only","solve_authorized":false}),
        "Tri-band source, complete candidate binding or file-only scope differs",
    )?;
    require(
        closed(&canonical["input"], &["design", "mode"])
            && closed(
                options,
                &[
                    "schema",
                    "band_index",
                    "setup_name",
                    "sweep_name",
                    "radiation_padding_mm",
                    "scope",
                    "export_frame",
                ],
            )
            && options["schema"] == "metaclaw.retained-triband-hfss-options/2"
            && options["band_index"].as_u64() == Some(band_index as u64)
            && options["setup_name"] == "Setup1"
            && options["sweep_name"] == "RetainedBand"
            && options["radiation_padding_mm"].as_f64() == Some(15.)
            && options["scope"] == "setup_export_only",
        "Tri-band setup options differ",
    )?;
    let design = &canonical["input"]["design"];
    let bands = rows(&design["bands"], 3)?;
    let band = &bands[band_index];
    let frequency = (number(&band["start_ghz"])? + number(&band["stop_ghz"])?) / 2.;
    require(
        [2.45, 5.5, 6.525][band_index] == frequency
            && band["samples"] == 21
            && source["band_id"] == band["id"]
            && source["loss_reference_ghz"].as_f64() == Some(frequency)
            && binding["loss_reference_ghz"].as_f64() == Some(frequency),
        "Tri-band selected frequency/loss group differs",
    )?;
    let frequencies = rows(
        &canonical["source_binding"]["original_band_frequencies_hz"][band_index],
        21,
    )?;
    let mut previous = 0.;
    for (i, f) in frequencies.iter().enumerate() {
        let f = number(f)?;
        require(
            f > previous,
            "Tri-band source frequencies are not increasing",
        )?;
        let expected = number(&band["start_ghz"])? * 1e9
            + i as f64 * ((number(&band["stop_ghz"])? - number(&band["start_ghz"])?) * 1e9 / 20.);
        require(
            metaclaw_contracts::native_quantity::representation_equal(f, expected),
            "Tri-band original21frequency grid differs",
        )?;
        previous = f;
    }
    let study_facts = &facts["study"];
    let studies = rows(&simir["studies"], 1)?;
    let study = &studies[0];
    let sweeps = rows(&study["sweeps"], 1)?;
    require(
        study["id"] == "Setup1"
            && study["kind"] == "fem_frequency_domain"
            && study["frequency"] == json!({"value":frequency,"unit":"GHz"})
            && study["solver_hints"]["hfss_solution_type"] == "Modal"
            && study["solver_hints"]["evidence_policy"]
                == json!({"max_delta_s":0.02,"minimum_passes":2,"minimum_converged_passes":2,"maximum_passes":12,"percent_refinement":30,"basis_order":1,"current_adapter_applies_setup_policy":true})
            && sweeps[0]["name"] == "RetainedBand"
            && sweeps[0]["sweep_type"] == "Discrete"
            && sweeps[0]["save_fields"] == false
            && sweeps[0]["save_rad_fields"] == false
            && study["outputs"]
                == json!([{"kind":"custom","format":"native","target":"native_project","properties":{"schema":"metaclaw.native-project-artifact/1","project_file_only":true}}])
            && study_facts["solution_type"] == "DrivenModal"
            && study_facts["adaptive_frequency_ghz"].as_f64() == Some(frequency)
            && study_facts["sweep_kind"] == "Discrete"
            && study_facts["sweep_points"] == 21
            && study_facts["sweep_start_ghz"] == band["start_ghz"]
            && study_facts["sweep_stop_ghz"] == band["stop_ghz"]
            && study_facts["boundary"] == "radiation"
            && study_facts["port_type"] == "single_lumped_port"
            && study_facts["reference_impedance_ohm"].as_f64() == Some(50.),
        "Tri-band unsolved study or sweep differs",
    )?;
    let sweep_frequencies = rows(&sweeps[0]["frequencies"], 21)?;
    let fact_frequencies = rows(&study_facts["frequencies_ghz"], 21)?;
    for (i, f) in frequencies.iter().enumerate() {
        require(
            sweep_frequencies[i] == json!({"value":number(f)?,"unit":"Hz"})
                && fact_frequencies[i].as_f64() == Some(number(f)? / 1e9),
            "Tri-band copied source frequency differs",
        )?;
    }
    let scene = &canonical["geometry"]["scene"];
    let frame = &scene["world_frame"];
    let origin = vector(&frame["origin_mm"])?;
    let axes = [
        vector(&frame["x_axis"])?,
        vector(&frame["y_axis"])?,
        vector(&frame["z_axis"])?,
    ];
    for i in 0..3 {
        for j in 0..3 {
            let dot = (0..3).map(|k| axes[i][k] * axes[j][k]).sum::<f64>();
            require(
                arithmetic_equal(dot, if i == j { 1. } else { 0. }, 1.),
                "Tri-band source world axes are not orthonormal",
            )?;
        }
    }
    let cross = [
        axes[0][1] * axes[1][2] - axes[0][2] * axes[1][1],
        axes[0][2] * axes[1][0] - axes[0][0] * axes[1][2],
        axes[0][0] * axes[1][1] - axes[0][1] * axes[1][0],
    ];
    require(
        (0..3).all(|i| arithmetic_equal(cross[i], axes[2][i], 1.)),
        "Tri-band original source frame is reflected or improper",
    )?;
    require(
        number(&scene["substrate_bounds_mm"][2][0])? == 0.,
        "Tri-band exported substrate bottom must be normalized to zero",
    )?;
    let mapping = validate_export_frame(package, frame, origin, axes)?;
    let frames = rows(&simir["frames"], 36)?;
    let frame_by_id: std::collections::BTreeMap<_, _> = frames
        .iter()
        .filter_map(|f| f["id"].as_str().map(|id| (id, f)))
        .collect();
    require(
        frame_by_id.len() == 36,
        "Tri-band frame identities duplicate",
    )?;
    let world = frame_by_id
        .get("world")
        .ok_or_else(|| super::super::bad("Tri-band world frame absent"))?;
    require(
        identity_frame(world, Value::Null, &json!([0, 0, 0])),
        "Tri-band global world frame changed",
    )?;
    let board_frame = frame_by_id
        .get("board_xy_export")
        .ok_or_else(|| super::super::bad("Tri-band standalone board-XY frame absent"))?;
    require(
        identity_frame(board_frame, json!("world"), &json!([0, 0, 0])),
        "Tri-band standalone native board-XY frame is not identity",
    )?;
    let solids = rows(&geometry["solids"], 33)?;
    let nodes = rows(&simir["nodes"], 34)?;
    require(
        copied_equal(
            &study["target_nodes"],
            &Value::Array(nodes.iter().map(|n| n["id"].clone()).collect()),
        ),
        "Tri-band study must retain the complete source node roster",
    )?;
    let node_by_id: std::collections::BTreeMap<_, _> = nodes
        .iter()
        .filter_map(|n| n["id"].as_str().map(|id| (id, n)))
        .collect();
    require(node_by_id.len() == 34, "Tri-band node identities duplicate")?;
    let rectangles = rows(&canonical["geometry"]["rectangles"], 31)?;
    let housing = &rows(&scene["housing"], 1)?[0];
    require(
        copied_equal(
            &housing["axes"],
            &json!([frame["x_axis"], frame["y_axis"], frame["z_axis"]]),
        ),
        "Tri-band oriented housing axes differ from source board frame",
    )?;
    let mut world_min = [f64::INFINITY; 3];
    let mut world_max = [f64::NEG_INFINITY; 3];
    let mut names = BTreeSet::new();
    let mut maximum_roundtrip_error: f64 = 0.;
    for (index, body) in solids.iter().enumerate() {
        let (name, role, material, shape_id, bounds, net) = if index < 31 {
            let rect = &rectangles[index];
            let x = number(&rect["x_mm"])?;
            let y = number(&rect["y_mm"])?;
            (
                format!("Copper_{index:04}"),
                "conductor",
                "PecInterior",
                format!("geometry.rectangles[{index}]"),
                [
                    x,
                    y,
                    number(&scene["copper_z_mm"][0])?,
                    x + number(&rect["length_mm"])?,
                    y + number(&rect["width_mm"])?,
                    number(&scene["copper_z_mm"][1])?,
                ],
                rect["net"].clone(),
            )
        } else if index == 31 {
            let b = &scene["substrate_bounds_mm"];
            (
                "SubstrateBody".into(),
                "substrate",
                "Substrate",
                "geometry.scene.substrate_bounds_mm".into(),
                [
                    number(&b[0][0])?,
                    number(&b[1][0])?,
                    number(&b[2][0])?,
                    number(&b[0][1])?,
                    number(&b[1][1])?,
                    number(&b[2][1])?,
                ],
                Value::Null,
            )
        } else {
            let center = vector(&housing["center_mm"])?;
            let size = vector(&housing["size_mm"])?;
            let local: [f64; 3] = std::array::from_fn(|i| {
                (0..3).fold(0., |sum, j| sum + axes[i][j] * (center[j] - origin[j]))
            });
            (
                "HousingBody".into(),
                "housing",
                "Housing",
                "geometry.scene.housing[0]".into(),
                [
                    local[0] - size[0] / 2.,
                    local[1] - size[1] / 2.,
                    local[2] - size[2] / 2.,
                    local[0] + size[0] / 2.,
                    local[1] + size[1] / 2.,
                    local[2] + size[2] / 2.,
                ],
                Value::Null,
            )
        };
        require(
            names.insert(name.clone())
                && valid_bounds(&body["bounds_mm"])
                && body["name"] == name
                && body["role"] == role
                && body["material"] == material
                && body["source_shape_id"] == shape_id
                && body["net"] == net
                && body["constitutive_model"]
                    == if index < 31 {
                        "closed_pec"
                    } else {
                        "dielectric"
                    }
                && copied_equal(&body["bounds_mm"], &json!(bounds)),
            "Tri-band local body geometry/source identity differs",
        )?;
        let node = node_by_id
            .get(name.as_str())
            .ok_or_else(|| super::super::bad("Tri-band source box node absent"))?;
        let center: [f64; 3] = std::array::from_fn(|i| (bounds[i] + bounds[i + 3]) / 2.);
        let size: [f64; 3] = std::array::from_fn(|i| bounds[i + 3] - bounds[i]);
        let fr = frame_by_id
            .get(format!("frame_{name}").as_str())
            .ok_or_else(|| super::super::bad("Tri-band source body frame absent"))?;
        require(
            node["label"] == name
                && node["frame"] == format!("frame_{name}")
                && node["geometry"]["kind"] == "box"
                && copied_equal(&node["geometry"]["parameters"]["size"], &json!(size))
                && node["material_slots"] == json!([{"slot":"body","material_id":material}])
                && identity_frame(fr, json!("board_xy_export"), &json!(center))
                && metaclaw_contracts::native_quantity::representation_equal(
                    number(&body["volume_mm3"])?,
                    size.iter().product(),
                ),
            "Tri-band native box/material/frame or volume differs",
        )?;
        let corners = rows(&body["world_vertices_mm"], 8)?;
        let source_corners = rows(&body["source_world_vertices_mm"], 8)?;
        for (corner, value) in corners.iter().enumerate() {
            let local = std::array::from_fn(|axis| {
                bounds[axis
                    + if corner & (1 << (2 - axis)) != 0 {
                        3
                    } else {
                        0
                    }]
            });
            maximum_roundtrip_error = maximum_roundtrip_error.max(export_point_matches(
                &source_corners[corner],
                value,
                local,
                origin,
                axes,
                mapping,
            )?);
            let point = vector(value)?;
            for i in 0..3 {
                world_min[i] = world_min[i].min(point[i]);
                world_max[i] = world_max[i].max(point[i]);
            }
        }
    }
    require(
        valid_bounds(&geometry["bounds_mm"])
            && copied_equal(
                &geometry["bounds_mm"],
                &json!([
                    world_min[0],
                    world_min[1],
                    world_min[2],
                    world_max[0],
                    world_max[1],
                    world_max[2]
                ]),
            ),
        "Tri-band complete source world envelope differs",
    )?;
    let air = &geometry["air_region"];
    require(
        air["name"] == "AirDomain"
            && air["material"] == "Air"
            && valid_bounds(&air["bounds_mm"])
            && (0..3).all(|i| {
                air["bounds_mm"][i].as_f64() == Some(world_min[i] - 15.)
                    && air["bounds_mm"][i + 3].as_f64() == Some(world_max[i] + 15.)
            }),
        "Tri-band radiation padding differs",
    )?;
    let materials = rows(&facts["materials"], 4)?;
    let native_materials = rows(&simir["materials"], 4)?;
    let material_names: BTreeSet<_> = materials.iter().filter_map(|v| v["id"].as_str()).collect();
    require(
        material_names == BTreeSet::from(["Substrate", "Housing", "PecInterior", "Air"]),
        "Tri-band material identity roster differs",
    )?;
    for fact in materials {
        let id = fact["id"]
            .as_str()
            .ok_or_else(|| super::super::bad("Tri-band material ID absent"))?;
        let native = native_materials
            .iter()
            .find(|m| m["id"] == id)
            .ok_or_else(|| super::super::bad("Tri-band material definition absent"))?;
        let (er, loss) = match id {
            "Substrate" => (
                number(&design["board"]["epsilon_r"])?,
                number(&design["board"]["loss_tangent"])?,
            ),
            "Housing" => (
                number(&housing["material"]["epsilon_r"])?,
                number(&housing["material"]["loss_tangent"])?,
            ),
            _ => (1., 0.),
        };
        let sigma = 2. * std::f64::consts::PI * frequency * 1e9 * EPS0 * er * loss;
        require(
            er > 0.
                && loss >= 0.
                && fact["mu_r"].as_f64() == Some(1.)
                && fact["eps_r_real"].as_f64() == Some(er)
                && fact["additional_loss_tangent"].as_f64() == Some(0.)
                && fact["loss_reference_ghz"].as_f64() == Some(frequency)
                && metaclaw_contracts::native_quantity::representation_equal(
                    number(&fact["conductivity_s_m"])?,
                    sigma,
                ),
            "Tri-band per-band static conductivity or added dielectric loss differs",
        )?;
        for (property, expected) in [
            ("relative_permittivity", er),
            ("relative_permeability", 1.),
            ("conductivity", sigma),
            ("loss_tangent", 0.),
        ] {
            let value = &native["domains"]["em"][property];
            require(
                value["kind"] == "constant"
                    && metaclaw_contracts::native_quantity::representation_equal(
                        number(&value["value"])?,
                        expected,
                    )
                    && (property != "conductivity" || value["unit"] == "S/m"),
                "Tri-band source material law differs",
            )?;
        }
        require(
            id != "Air" || native["backend_names"]["hfss"] == "air",
            "Tri-band native air identity differs",
        )?;
    }
    let boundaries = rows(&simir["boundaries"], 187)?;
    let mut boundary_ids = BTreeSet::new();
    for boundary in boundaries {
        require(
            boundary["id"]
                .as_str()
                .is_some_and(|v| boundary_ids.insert(v)),
            "Tri-band boundary identity duplicates",
        )?;
    }
    for index in 0..31 {
        for side in ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"] {
            let target = format!("Copper_{index:04}");
            let id = format!("pec_{target}_{side}");
            require(
                boundaries.iter().any(|v| {
                    copied_equal(
                        v,
                        &json!({"id":id,"kind":"pec","target":target,"properties":{"side":side}}),
                    )
                }),
                "Tri-band finite PEC volume is not closed on every source face",
            )?;
        }
    }
    require(boundaries.iter().any(|v|copied_equal(v,&json!({"id":"ExteriorRadiation","kind":"radiation","target":"domain","properties":{"all_sides":true,"padding":{"value":15.,"unit":"mm"}}}))), "Tri-band explicit radiation region differs")?;
    maximum_roundtrip_error = maximum_roundtrip_error.max(validate_port(
        geometry,
        simir,
        scene,
        design,
        origin,
        axes,
        mapping,
        &node_by_id,
        &frame_by_id,
        frequency,
    )?);
    require(
        metaclaw_contracts::native_quantity::representation_equal(
            maximum_roundtrip_error,
            number(&options["export_frame"]["roundtrip"]["maximum_error_mm"])?,
        ),
        "Tri-band rigid roundtrip maximum does not describe every body and port point",
    )?;
    let retained = &facts["retained_results"];
    require(
        retained["job_id"] == JOB
            && retained["candidate_id"] == CANDIDATE
            && retained["sampled_targets_met"] == false
            && retained["native_completed"] == true
            && retained["fresh_solve_performed"] == false
            && retained["original_outer_status"] == "failed"
            && copied_equal(
                &retained["frequencies_hz"],
                &canonical["rf"]["frequencies_hz"],
            )
            && copied_equal(&retained["s11_complex"], &canonical["rf"]["s11"])
            && rows(&retained["frequencies_hz"], 63).is_ok()
            && rows(&retained["s11_complex"], 63).is_ok()
            && copied_equal(
                &retained["bands"],
                &canonical["result"]["matching"]["bands"],
            )
            && rows(&retained["bands"], 3)?
                .iter()
                .all(|b| b["sampled_target_met"] == false)
            && canonical["result"]["candidateId"] == CANDIDATE
            && canonical["result"]["solver"] == "witwin_maxwell"
            && canonical["result"]["mode"] == canonical["input"]["mode"]
            && copied_equal(&package["limitations"], &binding["hfss_assumptions"]),
        "Tri-band retained results or historical limitations changed",
    )?;
    let limitations = package["limitations"]
        .as_array()
        .ok_or_else(|| super::super::bad("Tri-band explicit approximation scope absent"))?;
    require(
        limitations.iter().any(|v| {
            v.as_str().is_some_and(|s| {
                s.contains("source and reference-plane equivalence is unqualified")
            })
        }) && limitations.iter().any(|v| {
            v.as_str()
                .is_some_and(|s| s.contains("open-boundary equivalence are unqualified"))
        }),
        "Tri-band HFSS source/PML equivalence must remain unqualified",
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_port(
    geometry: &Value,
    simir: &Value,
    scene: &Value,
    design: &Value,
    origin: [f64; 3],
    axes: [[f64; 3]; 3],
    mapping: ExportMapping,
    nodes: &std::collections::BTreeMap<&str, &Value>,
    frames: &std::collections::BTreeMap<&str, &Value>,
    frequency: f64,
) -> Result<f64, ApiError> {
    let port = &geometry["port"];
    let excitations = rows(&simir["excitations"], 1)?;
    let excitation = &excitations[0];
    let length = number(&design["feed"]["pad_length_mm"])?;
    let gap = number(&design["feed"]["gap_mm"])?;
    let z = number(&scene["copper_z_mm"][1])?;
    let local = [[0., 0., z], [length, 0., z], [length, gap, z], [0., gap, z]];
    let mut maximum_roundtrip_error: f64 = 0.;
    require(
        port["name"] == "P1"
            && port["kind"] == "lumped_face"
            && port["plane"] == "XY"
            && copied_equal(&port["vertices_mm"], &json!(local))
            && valid_points(&port["world_vertices_mm"], 4)
            && valid_points(&port["source_world_vertices_mm"], 4)
            && port["positive_conductor"] == "Copper_0001"
            && port["negative_conductor"] == "Copper_0000"
            && port["reference_impedance_ohm"].as_f64() == Some(50.)
            && port["power_w"].as_f64() == Some(1.)
            && port["phase_deg"].as_f64() == Some(0.)
            && port["renormalize"] == true
            && port["deembed"] == false
            && port["source_equivalence_qualified"] == false,
        "Tri-band physical source-port contract differs",
    )?;
    for (i, p) in local.into_iter().enumerate() {
        maximum_roundtrip_error = maximum_roundtrip_error.max(export_point_matches(
            &port["source_world_vertices_mm"][i],
            &port["world_vertices_mm"][i],
            p,
            origin,
            axes,
            mapping,
        )?);
    }
    let line = [
        vector(&scene["feed"]["positive_mm"])?,
        vector(&scene["feed"]["negative_mm"])?,
    ];
    require(
        copied_equal(&port["integration_line_mm"], &json!(line))
            && valid_points(&port["world_integration_line_mm"], 2),
        "Tri-band original positive-to-negative line differs",
    )?;
    for (i, p) in line.into_iter().enumerate() {
        maximum_roundtrip_error = maximum_roundtrip_error.max(export_point_matches(
            &port["source_world_integration_line_mm"][i],
            &port["world_integration_line_mm"][i],
            p,
            origin,
            axes,
            mapping,
        )?);
    }
    let waveform = &excitation["waveform"];
    require(
        excitation["id"] == "P1"
            && excitation["kind"] == "lumped_port"
            && excitation["frame"] == "board_xy_export"
            && excitation["target_node"] == "PortSheet"
            && excitation["frequency"] == json!({"value":frequency,"unit":"GHz"})
            && excitation["power"] == json!({"value":1.,"unit":"W"})
            && excitation["modal_contract"]["phase"] == json!({"value":0.,"unit":"deg"})
            && waveform["signal_node"] == "Copper_0001"
            && waveform["reference_node"] == "Copper_0000"
            && waveform["impedance"] == json!({"value":50.,"unit":"ohm"})
            && waveform["renormalize"] == true
            && waveform["deembed"] == false
            && copied_equal(
                &waveform["integration_line"]["start"],
                &port["world_integration_line_mm"][0],
            )
            && copied_equal(
                &waveform["integration_line"]["end"],
                &port["world_integration_line_mm"][1],
            ),
        "Tri-band native source/normalization differs",
    )?;
    let node = nodes
        .get("PortSheet")
        .ok_or_else(|| super::super::bad("Tri-band native port sheet absent"))?;
    let frame = frames
        .get("frame_PortSheet")
        .ok_or_else(|| super::super::bad("Tri-band native port frame absent"))?;
    require(
        node["label"] == "PortSheet"
            && node["frame"] == "frame_PortSheet"
            && node["geometry"]["kind"] == "plane"
            && node["geometry"]["parameters"] == json!({"orientation":"XY","size":[length,gap]})
            && node["material_slots"] == json!([])
            && identity_frame(
                frame,
                json!("board_xy_export"),
                &json!([length / 2., gap / 2., z]),
            ),
        "Tri-band local native port-sheet realization differs",
    )?;
    Ok(maximum_roundtrip_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(band: u8) -> Value {
        json!({"schema":CALL_SCHEMA,"tool":TRIBAND_TOOL,"arguments":{"band_index":band},"message":"Prepare the original retained tri-band comparison input."})
    }

    #[test]
    fn triband_decode_domain_named_intent_and_closed_parameters() {
        for band in 0..=2 {
            let c = call(band);
            let arguments = decode_for(Domain::TriBand, &c.to_string(), false)
                .unwrap()
                .arguments
                .unwrap();
            assert_eq!(
                arguments.filename(),
                ["TriBand_Low.aedt", "TriBand_Mid.aedt", "TriBand_High.aedt"][band as usize]
            );
            validate_named_intent(&arguments, &format!("band_index={band}. Preview only."))
                .unwrap();
            assert!(
                validate_named_intent(&arguments, &format!("band_index={}.", (band + 1) % 3))
                    .is_err()
            );
            for domain in [
                Domain::Antenna,
                Domain::RficAmplifier,
                Domain::RficArrayPatch,
            ] {
                assert!(decode_for(domain, &c.to_string(), false).is_err());
            }
        }
        for value in [json!(-1), json!(3), json!(0.5), json!(true), json!("1")] {
            let mut c = call(0);
            c["arguments"]["band_index"] = value;
            assert!(decode_for(Domain::TriBand, &c.to_string(), false).is_err());
        }
        let mut c = call(0);
        c["arguments"]["path"] = json!("untrusted.aedt");
        assert!(decode_for(Domain::TriBand, &c.to_string(), false).is_err());
        assert!(
            decode_for(
                Domain::TriBand,
                &call(1)
                    .to_string()
                    .replace("\"band_index\":1", "\"band_index\":1e-999"),
                false
            )
            .is_err()
        );
        let a = Arguments::TriBand(TriBandParameters { band_index: 0 });
        assert!(validate_named_intent(&a, "aperture_mm=3.7").is_err());
        assert_eq!(
            pipeline_module(Domain::TriBand),
            "simulation.retained_triband_project"
        );
    }

    #[test]
    fn triband_actual_source_packages_and_geometry_scope_tampering() {
        let Some(dir) = std::env::var_os("METACLAW_TRIBAND_TEST_PACKAGE_DIR") else {
            return;
        };
        for band in 0..=2 {
            let p: Value = serde_json::from_slice(
                &fs::read(Path::new(&dir).join(format!("tri-band{band}-preview-package-v3.json")))
                    .unwrap(),
            )
            .unwrap();
            let args = Arguments::TriBand(TriBandParameters { band_index: band });
            validate_package(&p, &args).unwrap();
            for pointer in [
                "/facts/geometry/solids/0/bounds_mm/0",
                "/facts/geometry/solids/32/world_vertices_mm/0/0",
                "/facts/geometry/solids/32/source_world_vertices_mm/0/0",
                "/facts/geometry/port/world_vertices_mm/2/2",
                "/facts/geometry/port/source_world_vertices_mm/2/2",
                "/facts/geometry/port/source_world_integration_line_mm/0/1",
                "/facts/materials/0/conductivity_s_m",
                "/facts/geometry/port/power_w",
                "/facts/study/frequencies_ghz/0",
            ] {
                let mut bad = p.clone();
                let value = bad.pointer(pointer).unwrap().as_f64().unwrap();
                *bad.pointer_mut(pointer).unwrap() = json!(value + 0.001);
                assert!(validate_package(&bad, &args).is_err(), "{pointer}");
            }
            for pointer in [
                "/facts/geometry/port/source_equivalence_qualified",
                "/facts/retained_results/fresh_solve_performed",
                "/simir/metadata/project_file_only/solve_authorized",
            ] {
                let mut bad = p.clone();
                *bad.pointer_mut(pointer).unwrap() = json!(true);
                assert!(validate_package(&bad, &args).is_err(), "{pointer}");
            }
            let mut bad = p.clone();
            bad["simir"]["boundaries"][0]["properties"]["side"] = json!("x_max");
            assert!(validate_package(&bad, &args).is_err());
            let mut bad = p.clone();
            bad["simir"]["materials"][0]["domains"]["em"]["loss_tangent"]["value"] = json!(0.0056);
            assert!(validate_package(&bad, &args).is_err());
            let mut bad = p.clone();
            bad["simir"]["metadata"]["retained_triband"]["canonical_source"]["job_id"] =
                json!("another");
            assert!(validate_package(&bad, &args).is_err());
            let mut bad = p.clone();
            bad["facts"]["geometry"]["port"]["renormalize"] = json!(false);
            assert!(validate_package(&bad, &args).is_err());
            // The preserved source-world proxy is still oriented: its AABB
            // cannot substitute for its eight true provenance corners.
            let mut bad = p.clone();
            let points = bad["facts"]["geometry"]["solids"][32]["source_world_vertices_mm"]
                .as_array()
                .unwrap();
            let min: [f64; 3] = std::array::from_fn(|i| {
                points
                    .iter()
                    .map(|p| p[i].as_f64().unwrap())
                    .fold(f64::INFINITY, f64::min)
            });
            let max: [f64; 3] = std::array::from_fn(|i| {
                points
                    .iter()
                    .map(|p| p[i].as_f64().unwrap())
                    .fold(f64::NEG_INFINITY, f64::max)
            });
            bad["facts"]["geometry"]["solids"][32]["source_world_vertices_mm"] = json!(
                (0..8)
                    .map(|k| (0..3)
                        .map(|i| if k & (1 << (2 - i)) != 0 {
                            max[i]
                        } else {
                            min[i]
                        })
                        .collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            );
            assert!(validate_package(&bad, &args).is_err());
            let mut bad = p.clone();
            bad["simir"]["frames"][1]["transform"]["rotation"]["value"][0] = json!(1.);
            assert!(validate_package(&bad, &args).is_err());
            let mut bad = p;
            bad["simir"]["studies"][0]["outputs"][0]["kind"] = json!("s_parameters");
            assert!(validate_package(&bad, &args).is_err());
        }
    }

    #[test]
    fn triband_board_xy_transform_contract_rejects_coordinated_frame_tampering() {
        let Some(dir) = std::env::var_os("METACLAW_TRIBAND_TEST_PACKAGE_DIR") else {
            return;
        };
        let package: Value = serde_json::from_slice(
            &fs::read(Path::new(&dir).join("tri-band0-preview-package-v3.json")).unwrap(),
        )
        .unwrap();
        let args = Arguments::TriBand(TriBandParameters { band_index: 0 });
        validate_package(&package, &args).unwrap();
        for (pointer, value) in [
            ("/policy", json!("original_world")),
            ("/point_convention", json!("row_vector")),
            ("/source_to_export/rotation/0/0", json!(-1.)),
            ("/export_to_source/rotation/0/0", json!(-1.)),
            ("/source_to_export/translation_mm/0", json!(1.)),
            ("/export_to_source/translation_mm/0", json!(0.)),
            ("/source_frame/origin_mm/0", json!(0.)),
            ("/destination_frame/origin_mm/0", json!(1.)),
            ("/destination_frame/z_axis/2", json!(-1.)),
            ("/substrate_bottom_z_mm", json!(0.001)),
            ("/radiation_padding/axes", json!("source_world")),
            ("/roundtrip/tolerance_mm", json!(1e-6)),
            ("/roundtrip/maximum_error_mm", json!(0.)),
            ("/roundtrip/verified", json!(false)),
        ] {
            let mut bad = package.clone();
            let mut descriptor = bad["adapter_options"]["export_frame"].clone();
            *descriptor.pointer_mut(pointer).unwrap() = value;
            for target in [
                "/adapter_options/export_frame",
                "/facts/export_frame",
                "/simir/metadata/retained_triband/export_frame",
            ] {
                *bad.pointer_mut(target).unwrap() = descriptor.clone();
            }
            assert!(
                validate_package(&bad, &args).is_err(),
                "coordinated {pointer}"
            );
        }
        for pointer in [
            "/simir/frames/0/transform/rotation/value/1",
            "/simir/frames/1/transform/translation/2",
            "/simir/frames/2/transform/scale/2",
        ] {
            let mut bad = package.clone();
            *bad.pointer_mut(pointer).unwrap() = json!(2.);
            assert!(
                validate_package(&bad, &args).is_err(),
                "export hierarchy {pointer}"
            );
        }
        let mut bad = package.clone();
        bad["simir"]["excitations"][0]["frame"] = json!("world");
        assert!(validate_package(&bad, &args).is_err());
        let mut bad = package.clone();
        bad["simir"]["excitations"][0]["waveform"]["integration_line"]["start"] =
            bad["facts"]["geometry"]["port"]["source_world_integration_line_mm"][0].clone();
        assert!(validate_package(&bad, &args).is_err());
        // A reflected source cannot become valid by copying its changed source
        // into every metadata location and presenting a flat destination.
        let mut bad = package;
        let x = vector(&bad["canonical"]["geometry"]["scene"]["world_frame"]["x_axis"]).unwrap();
        bad["canonical"]["geometry"]["scene"]["world_frame"]["x_axis"] = json!(x.map(|v| -v));
        bad["simir"]["metadata"]["retained_triband"]["canonical_source"] = bad["canonical"].clone();
        bad["simir"]["metadata"]["retained_triband"]["source_geometry"] =
            bad["canonical"]["geometry"].clone();
        assert!(validate_package(&bad, &args).is_err());
    }

    #[test]
    fn triband_prior_rotated_export_packages_are_not_current_standalone_defaults() {
        let Some(dir) = std::env::var_os("METACLAW_TRIBAND_LEGACY_TEST_PACKAGE_DIR") else {
            return;
        };
        for band in 0..=2 {
            let old: Value = serde_json::from_slice(
                &fs::read(Path::new(&dir).join(format!("tri-band{band}-preview-package-v2.json")))
                    .unwrap(),
            )
            .unwrap();
            assert!(
                validate_package(
                    &old,
                    &Arguments::TriBand(TriBandParameters { band_index: band })
                )
                .is_err()
            );
        }
    }
}
