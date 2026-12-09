use metaclaw_hfss::native::{
    Request,
    rfic_native::{self, Preparation, SCHEMA},
};
use serde_json::{Value, json};
fn input(index: usize) -> Preparation {
    let f: Value =
        serde_json::from_str(include_str!("fixtures/rfic_geometry_original.json")).unwrap();
    Preparation {
        schema: SCHEMA.into(),
        run_root: "C:/MetaClaw/tmp/rfic-test".into(),
        project_name: "Device".into(),
        design_name: "Design1".into(),
        simir: f["cases"][index]["simir"].clone(),
    }
}
fn props(v: &Value) -> Value {
    let mut map = serde_json::Map::new();
    let a = v.as_array().unwrap();
    let mut i = 1;
    while i < a.len() {
        if let Some(nested) = a[i].as_array() {
            let name = nested[0].as_str().unwrap().trim_start_matches("NAME:");
            if name == "SweepRanges" {
                map.insert(
                    name.into(),
                    json!({"Subrange":nested[1..].iter().map(props).collect::<Vec<_>>()}),
                );
            } else {
                panic!("Unexpected {name}");
            }
            i += 1;
        } else {
            let key = a[i].as_str().unwrap().trim_end_matches(":=");
            let mut value = a[i + 1].clone();
            if let Some(n) = value
                .as_str()
                .and_then(|s| s.strip_suffix("Hz"))
                .and_then(|s| s.parse::<f64>().ok())
            {
                value = json!(format!("{n:.1}Hz"));
            }
            map.insert(key.into(), value);
            i += 2;
        }
    }
    Value::Object(map)
}
#[test]
fn native_rfic_schema_admits_original_finite_volume_inputs_and_refuses_other_profiles() {
    for i in 0..3 {
        let p = input(i);
        p.validate().unwrap();
        let v: Request = serde_json::from_value(json!(p)).unwrap();
        assert!(matches!(v, Request::Rfic(_)));
        let plan = p.plan().unwrap();
        assert!(plan.native_construction_admitted && !plan.native_execution_verified);
        assert_eq!(plan.geometry.study, p.simir["studies"][0]);
        assert!(
            plan.geometry
                .objects
                .iter()
                .filter(|o| o["kind"] == "box")
                .all(|o| o["solve_inside"] == true)
        );
    }
    for i in 3..7 {
        assert!(input(i).validate().is_err());
    }
}
#[test]
fn original_pyaedt_explicit_frequency_sweeps_are_preserved_without_linear_approximation() {
    let f: Value =
        serde_json::from_str(include_str!("fixtures/rfic_sweeps_original.json")).unwrap();
    for row in f["cases"].as_array().unwrap() {
        let mut p = input(0);
        p.simir["studies"][0]["sweeps"][0]["frequencies"] = json!(
            row["frequencies_hz"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| json!({"value":n,"unit":"Hz"}))
                .collect::<Vec<_>>()
        );
        let args = rfic_native::sweep_arguments(&p.plan().unwrap(), 0).unwrap();
        let actual = props(&args);
        for (key, value) in row["properties"].as_object().unwrap() {
            assert_eq!(&actual[key], value, "{key}");
        }
    }
}
#[test]
fn setup_and_source_changes_are_validated_before_native_dispatch() {
    let original = input(0);
    for field in [
        "max_delta_s",
        "minimum_passes",
        "maximum_passes",
        "percent_refinement",
    ] {
        let mut p = original.clone();
        p.simir["studies"][0]["solver_hints"]["evidence_policy"][field] = json!(0);
        assert!(p.validate().is_err(), "{field}");
    }
    let mut p = original.clone();
    p.simir["studies"][0]["sweeps"][0]["frequencies"][1]["value"] = json!(58e9);
    assert!(p.validate().is_err());
    let mut p = original.clone();
    p.simir["excitations"][0]["frequency"]["value"] = json!(59e9);
    assert!(p.validate().is_err());
    let mut p = original;
    p.run_root = "C:/MetaClaw/../foreign".into();
    assert!(p.validate().is_err());
}
#[test]
fn source_readback_refuses_wrong_amplitude_phase_missing_or_duplicate_mode() {
    let p = input(2);
    let good = json!({"sources":["P1","P2"],"modes":["1","1"],"magnitudes":["1W","1W"],"phases":["0deg","0deg"],"port_post_processing":true});
    rfic_native::verify_source(&p, &good).unwrap();
    for (path, v) in [
        ("magnitudes", json!(["0W", "1W"])),
        ("phases", json!(["0deg", "180deg"])),
        ("sources", json!(["P1", "P1"])),
        ("modes", json!(["1", "2"])),
    ] {
        let mut bad = good.clone();
        bad[path] = v;
        assert!(rfic_native::verify_source(&p, &bad).is_err());
    }
    let mut bad = good;
    bad["port_post_processing"] = json!(false);
    assert!(rfic_native::verify_source(&p, &bad).is_err());
}
#[test]
fn geometry_commands_keep_explicit_domain_radiation_sheets_and_original_body_dimensions() {
    let p = input(1);
    let plan = p.plan().unwrap();
    let cmds = rfic_native::geometry_commands(&p).unwrap();
    let boxes = cmds
        .iter()
        .filter(|(m, _)| m == "CreateBox")
        .collect::<Vec<_>>();
    assert_eq!(boxes.len(), 7);
    let planes = cmds.iter().filter(|(m, _)| m == "CreateRectangle").count();
    assert_eq!(planes, 7);
    for (_, args) in boxes {
        let id = args[1][2].as_str().unwrap();
        let expected = plan
            .geometry
            .objects
            .iter()
            .find(|o| o["id"] == id)
            .unwrap();
        let d = expected["bounds"].as_array().unwrap();
        for (position, key) in [(2, 0), (4, 1), (6, 2)] {
            let n = args[0][position]
                .as_str()
                .unwrap()
                .strip_suffix("um")
                .unwrap()
                .parse::<f64>()
                .unwrap();
            assert_eq!(n, d[key].as_f64().unwrap());
        }
        assert_eq!(args[1][8], true);
    }
    assert!(
        cmds.iter()
            .all(|(m, _)| !matches!(m.as_str(), "Analyze" | "Unite"))
    );
}

// Explicit synthetic saved-project parser fixture. It is deliberately labeled
// separately from the owned native readback gate; mutations must fail closed.
fn saved_fixture(p: &Preparation) -> Vec<u8> {
    let plan = p.plan().unwrap();
    let mut x = String::from(
        "$begin 'AnsoftProject'\n$begin 'HFSSModel'\nSolutionType='HFSS Modal Network'\n$begin 'BoundarySetup'\n$begin 'Boundaries'\n",
    );
    for port in &plan.geometry.ports {
        let id = port["id"].as_str().unwrap();
        x += &format!(
            "$begin '{id}'\nBoundType='Lumped Port'\nDoDeembed=false\nImpedance='50ohm'\n$begin 'Modes'\n$begin 'Mode1'\nUseIntLine=true\n$begin 'IntLine'\n"
        );
        for pt in port["line"].as_array().unwrap() {
            x += "$begin 'GeometryPosition'\n";
            for (i, k) in ["XPosition", "YPosition", "ZPosition"].iter().enumerate() {
                x += &format!("{k}='{}'\n", pt[i]);
            }
            x += "$end 'GeometryPosition'\n";
        }
        x += "$end 'IntLine'\n$end 'Mode1'\n$end 'Modes'\n";
        x += &format!("$end '{id}'\n");
    }
    for b in plan.geometry.boundaries.as_array().unwrap() {
        let id = b["id"].as_str().unwrap();
        x += &format!("$begin '{id}'\nBoundType='Radiation'\n$end '{id}'\n");
    }
    x += "$end 'Boundaries'\n$end 'BoundarySetup'\n$begin 'AnalysisSetup'\n$begin 'SolveSetups'\n$begin 'physical60'\nFrequency='60GHz'\nMaxDeltaS=.01\nMaximumPasses=12\nMinimumPasses=3\nMinimumConvergedPasses=2\nPercentRefinement=30\nBasisOrder=1\nDoLambdaRefine=true\nDoMaterialLambda=true\nDrivenSolverType='Direct Solver'\n$begin 'Sweeps'\n$begin 'Physical60'\nType='Discrete'\nRangeType='SinglePoints'\nRangeStart='58GHz'\nRangeEnd='58GHz'\nSaveFields=true\nSaveRadFields=true\nSaveSingleField=false\n$begin 'SweepRanges'\n";
    for f in [59, 60, 61, 62] {
        x += &format!(
            "$begin 'Subrange'\nRangeType='SinglePoints'\nRangeStart='{f}GHz'\nRangeEnd='{f}GHz'\nSaveSingleField=false\n$end 'Subrange'\n"
        );
    }
    x += "$end 'SweepRanges'\n$end 'Physical60'\n$end 'Sweeps'\n$end 'physical60'\n$end 'SolveSetups'\n$end 'AnalysisSetup'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n";
    x.into_bytes()
}
#[test]
fn saved_native_parser_binds_port_direction_solution_family_and_complete_frequency_roster() {
    let p = input(2);
    let plan = p.plan().unwrap();
    let bytes = saved_fixture(&p);
    rfic_native::saved::verify(&bytes, &plan).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    for (from, to) in [
        ("HFSS Modal Network", "HFSS Hybrid Modal Network"),
        ("XPosition='0.0'", "XPosition='0.5'"),
        ("MaximumPasses=12", "MaximumPasses=2"),
        ("60GHz", "60.1GHz"),
        ("SaveFields=true", "SaveFields=false"),
        ("RangeStart='59GHz'", "RangeStart='58GHz'"),
        ("UseIntLine=true", "UseIntLine=false"),
        ("DoDeembed=false", "DoDeembed=true"),
    ] {
        let bad = text.replacen(from, to, 1);
        assert_ne!(bad, text, "{from}");
        assert!(
            rfic_native::saved::verify(bad.as_bytes(), &plan).is_err(),
            "{from}"
        );
    }
    let mut trailer = text.into_bytes();
    trailer.extend([0xff, 0x00, 0x81]);
    rfic_native::saved::verify(&trailer, &plan).unwrap();
}

#[test]
fn actual_v242_rfics_saved_settings_pass_and_wrong_literal_is_retained_as_regression() {
    let p = input(2);
    let saved = include_bytes!("fixtures/rfic_v242_native02_settings.aedt");
    rfic_native::saved::verify(saved, &p.plan().unwrap()).unwrap();
    let bad = String::from_utf8(saved.to_vec())
        .unwrap()
        .replace("Lumped Port", "LumpedPort");
    assert!(rfic_native::saved::verify(bad.as_bytes(), &p.plan().unwrap()).is_err());
}
#[test]
fn actual_v242_rfics_excitation_registry_uses_mode_names_with_exact_order_and_type() {
    use metaclaw_hfss::native::scripting::{NativeValue, decode};
    // Actual GetExcitations raw_variant from h15n03. No synthetic normalization.
    let raw = "27:4\n8:4,P1:1\n8:11,Lumped Port\n8:4,P2:1\n8:11,Lumped Port";
    let NativeValue::Value(actual) = decode(raw).unwrap() else {
        panic!("Expected array")
    };
    let p = input(2);
    rfic_native::verify_excitation_registry(&p, &actual).unwrap();
    for bad in [
        json!(["P1", "Lumped Port", "P2", "Lumped Port"]),
        json!(["P1:2", "Lumped Port", "P2:1", "Lumped Port"]),
        json!(["P2:1", "Lumped Port", "P1:1", "Lumped Port"]),
        json!(["P1:1", "Wave Port", "P2:1", "Lumped Port"]),
        json!(["P1:1", "Lumped Port", "P1:1", "Lumped Port"]),
    ] {
        assert!(rfic_native::verify_excitation_registry(&p, &bad).is_err());
    }
}
#[test]
fn canonical_rfic_inspection_keeps_original_source_and_refuses_wrong_units_or_exports() {
    use metaclaw_hfss::native::retained;
    let p = input(2);
    let mut v = retained::Inspection {
        schema: retained::SCHEMA.into(),
        run_root: "C:/MetaClaw/tmp/rfic-inspect-test".into(),
        source_project: "C:/MetaClaw/tmp/source.aedt".into(),
        design_name: p.design_name,
        expected_solution_type: "HFSS Modal Network".into(),
        expected_units: "um".into(),
        detailed_readback: true,
        saved_outputs: None,
        network_outputs: None,
        expected_scene: Some(p.simir.clone()),
        grid_outputs: None,
        far_field_outputs: None,
        power_outputs: None,
        canonical_outputs: None,
    };
    v.validate().unwrap();
    assert_eq!(v.rfic_preparation().unwrap().simir, p.simir);
    assert!(v.scene_preparation().is_none());
    v.expected_units = "mm".into();
    assert!(v.validate().is_err());
    v.expected_units = "um".into();
    v.detailed_readback = false;
    assert!(v.validate().is_err());
}
