//! Admission of the existing RFdesign patch partition, not a new sizing model.
use super::*;

pub(super) fn validate_array_patch_package(
    package: &Value,
    parameters: &ArrayPatchParameters,
) -> Result<(), ApiError> {
    let facts = &package["facts"];
    let geometry = &facts["geometry"];
    let simir = &package["simir"];
    let source = &facts["source"];
    let options = &package["adapter_options"];
    let copied =
        serde_json::from_value::<ArrayPatchParameters>(package["generation"]["parameters"].clone());
    let fact_params = serde_json::from_value::<ArrayPatchParameters>(facts["parameters"].clone());
    if !copied.as_ref().is_ok_and(|v| v == parameters)
        || !fact_params.as_ref().is_ok_and(|v| v == parameters)
        || package["generation"]["kind"] != "canonical"
        || package["generation"]["tool"] != ARRAY_PATCH_TOOL
        || package["generation"]["canonical_schema"] != "metahz.rfdesign-project/v1"
        || package["generation"]["geometry_nodes"] != 6
        || package["generation"]["preview_derived_from_canonical"] != true
        || package["canonical"]["schema"] != "metahz.rfdesign-project/v1"
        || !copied_equal(
            &package["canonical"],
            &simir["metadata"]["array_patch"]["source_project"],
        )
        || source["schema"] != "metahz.rfdesign-project/v1"
        || source["design_id"] != package["canonical"]["design_id"]
        || source["project_id"] != package["canonical"]["project_id"]
        || source["revision_id"] != package["canonical"]["revision"]["design_revision_id"]
        || source["channel_index"] != 0
        || source["full_array_channel_count"] != 16
        || source["scope"] != "single_array_element_reduced_pilot"
        || source["reduced_pilot"] != true
        || source["reference_planes_unchanged"] != true
        || facts["setup_state"] != "unsolved_setup_only"
        || facts["requested_modes_per_port"] != 1
        || geometry["kind"] != "rfic_array_patch"
        || geometry["units"] != "mm"
        || !valid_bounds(&geometry["bounds_mm"])
        || simir["units"]["length"] != "mm"
        || options["schema"] != "metaclaw.array-patch-project-options/1"
        || options["channel_index"] != 0
        || options["scope"] != "rfic_array_patch_element_setup_only"
        || options["frequency_ghz"].as_f64() != Some(60.)
        || !copied_equal(
            options,
            &simir["metadata"]["array_patch"]["adapter_options"],
        )
        || simir["metadata"]["project_file_only"]
            != json!({"schema":"metaclaw.hfss-project-file-only/1","scope":"rfic_array_patch_element_setup_only","solve_authorized":false})
    {
        return Err(super::super::bad(
            "Array patch source, revision, parameters or project-only scope differs",
        ));
    }
    let solids = geometry["solids"]
        .as_array()
        .ok_or_else(|| super::super::bad("Array patch physical solids absent"))?;
    let nodes = simir["nodes"]
        .as_array()
        .ok_or_else(|| super::super::bad("Array patch canonical nodes absent"))?;
    let materials = facts["materials"]
        .as_array()
        .ok_or_else(|| super::super::bad("Array patch physical materials absent"))?;
    let roles: BTreeSet<_> = solids.iter().filter_map(|v| v["role"].as_str()).collect();
    if solids.len() != 5
        || nodes.len() != 6
        || materials.len() != 3
        || simir["materials"].as_array().is_none_or(|v| v.len() != 4)
        || roles != BTreeSet::from(["substrate", "ground", "ild", "patch", "feed"])
    {
        return Err(super::super::bad(
            "Array patch physical partition or material roster differs",
        ));
    }
    let mut names = BTreeSet::new();
    let frames = simir["frames"]
        .as_array()
        .ok_or_else(|| super::super::bad("Array patch frames absent"))?;
    if frames.iter().find(|f| f["id"] == "world").is_none_or(|f| {
        !copied_equal(&f["transform"]["translation"], &json!([0, 0, 0]))
            || !copied_equal(&f["transform"]["rotation"]["value"], &json!([0, 0, 0]))
            || !copied_equal(&f["transform"]["scale"], &json!([1, 1, 1]))
    }) {
        return Err(super::super::bad("Array patch world frame changed"));
    }
    for body in solids {
        let name = body["name"]
            .as_str()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| super::super::bad("Array patch body name absent"))?;
        let node = nodes
            .iter()
            .find(|n| n["id"] == body["node_id"])
            .ok_or_else(|| super::super::bad("Array patch native node missing"))?;
        let shape = body["source_shape_id"]
            .as_str()
            .ok_or_else(|| super::super::bad("Array patch source shape missing"))?;
        if !names.insert(name)
            || !valid_bounds(&body["bounds_mm"])
            || body["volume_mm3"]
                .as_f64()
                .is_none_or(|v| !v.is_finite() || v <= 0.)
            || node["label"] != shape
            || node["geometry"]["kind"] != "box"
            || simir["metadata"]["array_patch"]["physical_shape_map"][shape] != body["node_id"]
            || node["material_slots"][0]["material_id"] != body["material"]
            || !materials.iter().any(|m| m["id"] == body["material"])
        {
            return Err(super::super::bad(
                "Array patch body preview/source/material binding differs",
            ));
        }
        let frame = frames
            .iter()
            .find(|f| f["id"] == node["frame"])
            .ok_or_else(|| super::super::bad("Array patch body frame missing"))?;
        let vector = |v: &Value| -> Option<Vec<f64>> {
            let v = v.as_array().filter(|v| v.len() == 3)?;
            v.iter()
                .map(|v| v.as_f64().filter(|v| v.is_finite()))
                .collect()
        };
        let size = vector(&node["geometry"]["parameters"]["size"])
            .ok_or_else(|| super::super::bad("Array patch size invalid"))?;
        let center = vector(&frame["transform"]["translation"])
            .ok_or_else(|| super::super::bad("Array patch center invalid"))?;
        if frame["parent"] != "world"
            || !copied_equal(&frame["transform"]["rotation"]["value"], &json!([0, 0, 0]))
            || !copied_equal(&frame["transform"]["scale"], &json!([1, 1, 1]))
            || size.iter().any(|v| *v <= 0.)
            || !metaclaw_contracts::native_quantity::representation_equal(
                body["volume_mm3"].as_f64().unwrap(),
                (0..3)
                    .map(|i| {
                        body["bounds_mm"][i + 3].as_f64().unwrap()
                            - body["bounds_mm"][i].as_f64().unwrap()
                    })
                    .product(),
            )
            || (0..3).any(|i| {
                !metaclaw_contracts::native_quantity::representation_equal(
                    body["bounds_mm"][i].as_f64().unwrap(),
                    center[i] - size[i] / 2.,
                ) || !metaclaw_contracts::native_quantity::representation_equal(
                    body["bounds_mm"][i + 3].as_f64().unwrap(),
                    center[i] + size[i] / 2.,
                )
            })
        {
            return Err(super::super::bad(
                "Array patch preview bounds/volume changed its actual source frame/box",
            ));
        }
    }
    if names
        != BTreeSet::from([
            "shape_die_substrate",
            "shape_die_ground",
            "shape_die_ild",
            "shape_ant_ch_00_patch",
            "shape_feed_ch_00_trace_antenna_side",
        ])
    {
        return Err(super::super::bad("Array patch native body roster differs"));
    }
    for material in materials {
        let native = simir["materials"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == material["id"])
            .ok_or_else(|| super::super::bad("Array patch material identity missing"))?;
        for (fact, property, default) in [
            ("eps_r_real", "relative_permittivity", 1.),
            ("mu_r", "relative_permeability", 1.),
            ("conductivity_s_m", "conductivity", 0.),
            ("additional_loss_tangent", "loss_tangent", 0.),
        ] {
            let physical = material[fact]
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    super::super::bad("Array patch material scalar missing/nonfinite")
                })?;
            let property = &native["domains"]["em"][property];
            let expected = if property.is_null() {
                default
            } else {
                property["value"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        super::super::bad("Array patch native material scalar invalid")
                    })?
            };
            if physical != expected
                || physical < 0.
                || matches!(fact, "eps_r_real" | "mu_r") && physical == 0.
            {
                return Err(super::super::bad(
                    "Array patch preview material changed its declared source value/default",
                ));
            }
        }
    }
    let port = &geometry["port"];
    let excitations = simir["excitations"]
        .as_array()
        .ok_or_else(|| super::super::bad("Array patch source roster absent"))?;
    let studies = simir["studies"]
        .as_array()
        .ok_or_else(|| super::super::bad("Array patch study absent"))?;
    if excitations.len() != 1
        || studies.len() != 1
        || excitations[0]["id"] != port["name"]
        || excitations[0]["kind"] != "lumped_port"
        || !valid_points(&port["vertices_mm"], 4)
        || !valid_points(&port["integration_line_mm"], 2)
        || !copied_equal(
            &port["integration_line_mm"][0],
            &excitations[0]["waveform"]["integration_line"]["start"],
        )
        || !copied_equal(
            &port["integration_line_mm"][1],
            &excitations[0]["waveform"]["integration_line"]["end"],
        )
        || port["reference_impedance_ohm"].as_f64() != Some(50.)
        || excitations[0]["waveform"]["impedance"]["value"].as_f64() != Some(50.)
        || excitations[0]["waveform"]["impedance"]["unit"] != "ohm"
        || port["renormalize"] != false
        || port["deembed"] != false
        || excitations[0]["waveform"]["renormalize"] != false
        || excitations[0]["waveform"]["deembed"] != false
        || studies[0]["id"] != options["setup_name"]
        || studies[0]["frequency"]["value"].as_f64() != Some(60.)
        || studies[0]["frequency"]["unit"] != "GHz"
        || studies[0]
            .get("sweeps")
            .is_some_and(|s| s.as_array().is_none_or(|v| !v.is_empty()))
        || studies[0]["outputs"]
            != json!([{"kind":"custom","format":"native","target":"native_project","properties":{"schema":"metaclaw.native-project-artifact/1","project_file_only":true}}])
        || facts["study"]["adaptive_frequency_ghz"].as_f64() != Some(60.)
        || facts["study"]["sweep_kind"] != "none"
        || simir["boundaries"]
            .as_array()
            .is_none_or(|v| v.len() != 1 || v[0]["kind"] != "radiation")
        || !valid_bounds(&geometry["radiation_region"]["required_bounds_mm"])
        || !copied_equal(&facts["environment"], &options["environment"])
    {
        return Err(super::super::bad(
            "Array patch physical port or unsolved setup differs",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call() -> Value {
        json!({"schema":CALL_SCHEMA,"tool":ARRAY_PATCH_TOOL,"arguments":{"patch_length_delta_percent":0.5},"message":"Create a changed source patch element."})
    }

    #[test]
    fn array_patch_tool_domain_and_explicit_intent_are_closed() {
        let call = call();
        let args = decode_for(Domain::RficArrayPatch, &call.to_string(), false)
            .unwrap()
            .arguments
            .unwrap();
        assert_eq!(args.filename(), "RFIC_Array_Patch_Element.aedt");
        assert!(decode_for(Domain::Antenna, &call.to_string(), false).is_err());
        assert!(decode_for(Domain::RficAmplifier, &call.to_string(), false).is_err());
        for prompt in [
            "patch_length_delta_percent=0.5.",
            "patch_length_delta_percent=0.5000000000000000. Preview only.",
        ] {
            validate_named_intent(&args, prompt).unwrap();
        }
        assert!(validate_named_intent(&args, "patch_length_delta_percent=0.50001.").is_err());
        assert!(validate_named_intent(&args, "input_line_width_um=2.").is_err());
        assert!(
            decode_for(
                Domain::RficArrayPatch,
                &call.to_string().replace("0.5", "1e-999"),
                false
            )
            .is_err()
        );
        for value in [-1.01, 1.01] {
            let mut bad = call.clone();
            bad["arguments"]["patch_length_delta_percent"] = json!(value);
            assert!(decode_for(Domain::RficArrayPatch, &bad.to_string(), false).is_err());
        }
        let mut bad = call;
        bad["arguments"]["path"] = json!("untrusted");
        assert!(decode_for(Domain::RficArrayPatch, &bad.to_string(), false).is_err());
        assert_eq!(
            pipeline_module(Domain::RficArrayPatch),
            "metaclaw_solvers.rfic_array_em.project_pipeline"
        );
    }

    #[test]
    fn array_patch_actual_source_packages_and_tamper_refusal() {
        let Some(dir) = std::env::var_os("METACLAW_ARRAY_PATCH_TEST_PACKAGE_DIR") else {
            return;
        };
        for name in [
            "array-patch-default-preview-package-v2.json",
            "array-patch-varied-preview-package-v2.json",
        ] {
            let package: Value =
                serde_json::from_slice(&fs::read(Path::new(&dir).join(name)).unwrap()).unwrap();
            let args: Arguments =
                serde_json::from_value(package["generation"]["parameters"].clone()).unwrap();
            validate_package(&package, &args).unwrap();
            for pointer in [
                "/facts/geometry/solids/3/bounds_mm/0",
                "/facts/geometry/solids/4/volume_mm3",
                "/facts/materials/0/conductivity_s_m",
                "/facts/geometry/port/integration_line_mm/0/0",
                "/facts/source/channel_index",
            ] {
                let mut bad = package.clone();
                let original = bad.pointer(pointer).unwrap().as_f64().unwrap();
                *bad.pointer_mut(pointer).unwrap() = json!(original + 0.001);
                assert!(validate_package(&bad, &args).is_err(), "{pointer}");
            }
            let mut bad = package.clone();
            bad["simir"]["metadata"]["array_patch"]["source_project"]["design_id"] =
                json!("another");
            assert!(validate_package(&bad, &args).is_err());
            let mut bad = package;
            bad["simir"]["studies"][0]["outputs"][0]["kind"] = json!("s_parameters");
            assert!(validate_package(&bad, &args).is_err());
        }
    }
}
