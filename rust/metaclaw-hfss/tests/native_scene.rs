use metaclaw_hfss::native::scene::{Preparation, SCHEMA, validate_source, verify_saved_setup};
use serde_json::{Value, json};
fn fixture() -> Preparation {
    Preparation {
        schema: SCHEMA.into(),
        run_root: std::env::temp_dir().join("NativeMicrostrip"),
        project_name: "Microstrip".into(),
        design_name: "Design1".into(),
        simir: serde_json::from_str(include_str!("fixtures/microstrip_scene.json")).unwrap(),
    }
}

fn connected_fixture(family: &str) -> (Preparation, Value) {
    let (scene, expected) = match family {
        "stepped_impedance_line" => (
            include_str!("fixtures/stepped_impedance_line_scene.json"),
            include_str!("fixtures/stepped_impedance_line_python_plan.json"),
        ),
        "open_stub_line" => (
            include_str!("fixtures/open_stub_line_scene.json"),
            include_str!("fixtures/open_stub_line_python_plan.json"),
        ),
        _ => panic!("Unknown test family"),
    };
    let mut p = fixture();
    p.simir = serde_json::from_str(scene).unwrap();
    (p, serde_json::from_str(expected).unwrap())
}

#[test]
fn original_connected_families_match_geometry_ports_materials_mesh_setup_and_outputs() {
    for (family, count, contacts) in [("stepped_impedance_line", 5, 2), ("open_stub_line", 4, 1)] {
        let (p, expected) = connected_fixture(family);
        let plan = p.plan().unwrap();
        assert_eq!(plan.family, family);
        assert_eq!(plan.solids.len(), count);
        assert_eq!(plan.ports.len(), 2);
        assert_eq!(plan.conductor_contacts.len(), contacts);
        assert_eq!(
            expected["source_construction"],
            "independent boxes; no Boolean union requested"
        );
        for b in &plan.solids {
            let e = expected["geometry"]["objects"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["name"] == b.id)
                .unwrap();
            assert_eq!(json!(b.bounds_mm), e["bounds"]);
            assert_eq!(b.solve_inside, b.id == "substrate");
            if b.id != "substrate" {
                assert_eq!(b.material, "mc_copper_nominal");
                assert!((b.bounds_mm[5] - b.bounds_mm[2] - 0.035).abs() < 1e-14);
            }
        }
        for (port, e) in plan.ports.iter().zip(expected["ports"].as_array().unwrap()) {
            assert_eq!(port.sheet, e["assignment"]);
            assert_eq!(port.signal, e["signal_node"]);
            assert_eq!(port.reference, e["reference_node"]);
            assert_eq!(json!(port.line_mm), e["integration_line"]);
            assert_eq!(json!(port.impedance_ohm), e["impedance"]);
        }
        assert_eq!(
            plan.ports.iter().map(|p| p.power_w).collect::<Vec<_>>(),
            vec![1., 0.]
        );
        assert!(
            plan.ports
                .iter()
                .all(|p| p.phase_deg == 0. && p.reference == "ground")
        );
        assert_eq!(plan.materials[0].conductivity_s_m, 58e6);
        assert_eq!(plan.materials[1].relative_permittivity, 2.57);
        assert_eq!(plan.materials[1].dielectric_loss_tangent, 0.015);
        for (m, e) in plan.mesh.iter().zip(expected["mesh"].as_array().unwrap()) {
            assert_eq!(m.target, e["assignment_name"]);
            assert_eq!(json!(m.max_length_mm), e["maximum_length"]);
            assert_eq!(json!(m.inside), e["inside_selection"]);
        }
        let e = &expected["setup_policy"]["props"];
        let s = &plan.setup;
        assert_eq!(
            json!({"MaxDeltaS":s.max_delta_s,"MinimumPasses":s.minimum_passes,"MinimumConvergedPasses":s.minimum_converged_passes,"MaximumPasses":s.maximum_passes,"PercentRefinement":s.percent_refinement,"BasisOrder":s.basis_order}),
            *e
        );
        assert_eq!(s.sweeps[0].points, 31);
        assert_eq!(
            json!(plan.exterior_mm),
            expected["boundaries"]["boundaries"][0]["required_bounds"]
        );
        assert_eq!(plan.requested_outputs, p.simir["studies"][0]["outputs"]);
    }
}

#[test]
fn stepped_and_stub_contacts_are_face_contacts_without_union_or_port_remapping() {
    let (p, _) = connected_fixture("stepped_impedance_line");
    let plan = p.plan().unwrap();
    assert_eq!(
        plan.conductor_contacts
            .iter()
            .map(|c| c.objects.clone())
            .collect::<Vec<_>>(),
        vec![
            ["center_trace".to_owned(), "input_trace".to_owned()],
            ["center_trace".into(), "output_trace".into()]
        ]
    );
    assert!(
        plan.conductor_contacts
            .iter()
            .all(|c| c.axis == 0 && c.area_mm2 > 0.)
    );
    assert_eq!(plan.ports[0].signal, "input_trace");
    assert_eq!(plan.ports[1].signal, "output_trace");
    let (p, _) = connected_fixture("open_stub_line");
    let plan = p.plan().unwrap();
    assert_eq!(plan.conductor_contacts[0].objects, ["open_stub", "trace"]);
    assert_eq!(plan.conductor_contacts[0].axis, 1);
    assert!(plan.conductor_contacts[0].area_mm2 > 0.);
    assert!(plan.ports.iter().all(|p| p.signal == "trace"));
}

#[test]
fn disconnected_shortened_or_wrong_material_branches_fail_before_dispatch() {
    for family in ["stepped_impedance_line", "open_stub_line"] {
        let (p, _) = connected_fixture(family);
        let target = if family == "stepped_impedance_line" {
            "center_trace"
        } else {
            "open_stub"
        };
        let mut gap = p.clone();
        let node = gap.simir["nodes"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|n| n["id"] == target)
            .unwrap();
        let axis = if family == "stepped_impedance_line" {
            0
        } else {
            1
        };
        let size = &mut node["geometry"]["parameters"]["size"][axis];
        *size = json!(size.as_f64().unwrap() - 1e-8);
        assert!(gap.plan().unwrap_err().contains("contact topology"));
        let mut material = p.clone();
        let dielectric = material.simir["materials"][1]["id"].clone();
        let node = material.simir["nodes"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|n| n["id"] == target)
            .unwrap();
        node["material_slots"][0]["material_id"] = dielectric;
        assert!(material.plan().unwrap_err().contains("conductor roster"));
        let mut wrong_port = p;
        wrong_port.simir["excitations"][0]["waveform"]["signal_node"] = json!(target);
        assert!(wrong_port.plan().is_err());
    }
}

#[test]
fn source_connected_topology_rejects_edge_only_and_short_circuit_contacts() {
    let (mut p, _) = connected_fixture("open_stub_line");
    let plan = p.plan().unwrap();
    let trace = plan.solids.iter().find(|s| s.id == "trace").unwrap();
    let stub = plan.solids.iter().find(|s| s.id == "open_stub").unwrap();
    let x = trace.bounds_mm[3] + (stub.bounds_mm[3] - stub.bounds_mm[0]) / 2.;
    let frame = p.simir["frames"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|f| f["id"] == "frame_open_stub")
        .unwrap();
    frame["transform"]["translation"][0] = json!(x);
    assert!(p.plan().unwrap_err().contains("edge/point-only"));
    let (mut p, _) = connected_fixture("stepped_impedance_line");
    let node = p.simir["nodes"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["id"] == "center_trace")
        .unwrap();
    node["geometry"]["parameters"]["size"][2] = json!(1.);
    assert!(p.plan().is_err());
}

#[test]
fn connected_conductor_native_readback_is_bound_to_names_materials_and_actual_bounds() {
    use metaclaw_hfss::native::scene::verify_conductor_contacts;
    for family in ["stepped_impedance_line", "open_stub_line"] {
        let (p, _) = connected_fixture(family);
        let plan = p.plan().unwrap();
        let records: Vec<Value> = plan.solids.iter().map(|s| json!({"name":s.id,"material":format!("\"{}\"",s.material),"solve_inside":s.solve_inside.to_string(),"native_bounds":s.bounds_mm.map(|v|v.to_string())})).collect();
        let result = verify_conductor_contacts(&plan, &records).unwrap();
        assert_eq!(result["required"], true);
        assert_eq!(result["mesh_interface_verified"], false);
        let mut bad = records.clone();
        bad[0]["material"] = json!("pec");
        assert!(verify_conductor_contacts(&plan, &bad).is_err());
        let mut bad = records.clone();
        bad[2]["native_bounds"][3] = json!(999.);
        assert!(verify_conductor_contacts(&plan, &bad).is_err());
        let mut bad = records.clone();
        bad.push(records[0].clone());
        assert!(verify_conductor_contacts(&plan, &bad).is_err());
        let mut bad = records.clone();
        bad.pop();
        assert!(verify_conductor_contacts(&plan, &bad).is_err());
    }
}
#[test]
fn original_four_port_coupled_line_matches_python_without_new_native_claim() {
    let mut p = fixture();
    p.simir = serde_json::from_str(include_str!("fixtures/coupled_line_scene.json")).unwrap();
    let expected: Value =
        serde_json::from_str(include_str!("fixtures/coupled_line_python_plan.json")).unwrap();
    let plan = p.plan().unwrap();
    assert_eq!(plan.family, "edge_coupled_lines");
    assert_eq!(plan.solids.len(), 4);
    assert_eq!(plan.ports.len(), 4);
    assert_eq!(plan.mesh.len(), 4);
    for b in &plan.solids {
        let e = expected["geometry"]["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["name"] == b.id)
            .unwrap();
        assert_eq!(json!(b.bounds_mm), e["bounds"]);
    }
    for (port, e) in plan.ports.iter().zip(expected["ports"].as_array().unwrap()) {
        assert_eq!(port.sheet, e["assignment"]);
        assert_eq!(port.signal, e["signal_node"]);
        assert_eq!(port.reference, e["reference_node"]);
        assert_eq!(json!(port.line_mm), e["integration_line"]);
        assert_eq!(json!(port.impedance_ohm), e["impedance"]);
    }
    for (m, e) in plan.mesh.iter().zip(expected["mesh"].as_array().unwrap()) {
        assert_eq!(m.target, e["assignment_name"]);
        assert_eq!(json!(m.max_length_mm), e["maximum_length"]);
        assert_eq!(json!(m.inside), e["inside_selection"]);
    }
    assert_eq!(
        json!(plan.exterior_mm),
        expected["boundaries"]["boundaries"][0]["required_bounds"]
    );
    assert_eq!(plan.requested_outputs, p.simir["studies"][0]["outputs"]);
    let source = json!({"sources":["port4","port1","port3","port2"],"modes":["1","1","1","1"],"magnitudes":["0W","1W","0W","0W"],"phases":["0deg","0deg","0deg","0deg"],"port_post_processing":false});
    validate_source(&plan, &source).unwrap();
    let mut wrong = p.clone();
    wrong.simir["excitations"].as_array_mut().unwrap().pop();
    assert!(wrong.validate().is_err());
    wrong = p.clone();
    wrong.simir["excitations"][3]["waveform"]["signal_node"] = json!("trace_lower");
    assert!(wrong.validate().is_err());
    wrong = p;
    wrong.simir["metadata"]["procedural_generation"]["family"] = json!("microstrip_line");
    assert!(wrong.validate().is_err());
}

#[test]
fn production_python_and_rust_lower_the_same_geometry_ports_padding_mesh_setup() {
    let p = fixture();
    let plan = p.plan().unwrap();
    let expected: Value =
        serde_json::from_str(include_str!("fixtures/microstrip_python_plan.json")).unwrap();
    for b in &plan.solids {
        let src = expected["geometry"]["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == b.id)
            .unwrap();
        assert_eq!(json!(b.bounds_mm), src["bounds"]);
    }
    for (p, e) in plan.ports.iter().zip(expected["ports"].as_array().unwrap()) {
        assert_eq!(p.sheet, e["target_node"]);
        assert_eq!(json!(p.line_mm), e["integration_line"]);
        assert_eq!(p.signal, e["signal_node"]);
        assert_eq!(p.reference, e["reference_node"]);
        assert_eq!(json!(p.impedance_ohm), e["impedance"]);
    }
    assert_eq!(
        json!(plan.exterior_mm),
        expected["boundaries"]["boundaries"][0]["required_bounds"]
    );
    for (m, e) in plan.mesh.iter().zip(expected["mesh"].as_array().unwrap()) {
        assert_eq!(m.id, e["name"]);
        assert_eq!(m.target, e["target_node"]);
        assert_eq!(json!(m.max_length_mm), e["maximum_length"]);
        assert_eq!(json!(m.inside), e["inside_selection"]);
    }
    let e = &expected["setup_policy"]["props"];
    let s = &plan.setup;
    assert_eq!(
        json!({"MaxDeltaS":s.max_delta_s,"MinimumPasses":s.minimum_passes,"MinimumConvergedPasses":s.minimum_converged_passes,"MaximumPasses":s.maximum_passes,"PercentRefinement":s.percent_refinement,"BasisOrder":s.basis_order}),
        *e
    );
    assert_eq!(plan.requested_outputs, p.simir["studies"][0]["outputs"]);
    assert_eq!(plan.materials[0].name, "mc_copper_nominal");
    assert_eq!(plan.materials[0].conductivity_s_m, 58e6);
    assert_eq!(plan.materials[1].relative_permittivity, 2.57);
    assert_eq!(plan.materials[1].dielectric_loss_tangent, 0.015);
    assert_eq!(
        plan.solids
            .iter()
            .map(|s| s.solve_inside)
            .collect::<Vec<_>>(),
        vec![false, true, false]
    );
    assert_eq!(
        plan.ports.iter().map(|s| s.power_w).collect::<Vec<_>>(),
        vec![1., 0.]
    );
    assert_eq!(plan.setup.sweeps[0].points, 31);
}
#[test]
fn unimplemented_physics_is_rejected_before_native_dispatch() {
    for (path, value) in [
        ("/nodes/0/geometry/kind", json!("cylinder")),
        ("/frames/1/transform/rotation/value/0", json!(90.)),
        (
            "/materials/0/domains/em/conductivity/kind",
            json!("expression"),
        ),
        ("/materials/0/domains/em/conductivity/unit", json!("S/mm")),
        ("/excitations/0/kind", json!("wave_port")),
        ("/excitations/0/waveform/deembed", json!(true)),
        ("/boundaries/0/kind", json!("pml")),
        ("/studies/0/sweeps/0/sweep_type", json!("Interpolating")),
        (
            "/studies/0/solver_hints/evidence_policy/basis_order",
            json!(2),
        ),
        (
            "/metadata/procedural_generation/family",
            json!("printed_patch"),
        ),
    ] {
        let mut p = fixture();
        *p.simir.pointer_mut(path).unwrap() = value;
        assert!(p.validate().is_err(), "{path}");
    }
    let mut p = fixture();
    p.simir["excitations"][0]["waveform"]["unknown_physics"] = json!(1);
    assert!(p.validate().is_err());
}
#[test]
fn collisions_contacts_and_unbound_scopes_are_rejected() {
    for (path, value) in [
        ("/excitations/1/target_node", json!("port1_sheet")),
        ("/excitations/0/waveform/signal_node", json!("substrate")),
        (
            "/excitations/0/waveform/integration_line/end/2",
            json!(100.),
        ),
        (
            "/materials/1/backend_names/hfss",
            json!("mc_copper_nominal"),
        ),
        ("/studies/0/target_nodes/0", json!("absent")),
        ("/nodes/0/id", json!("port1_sheet")),
        (
            "/studies/0/mesh/local_refinements/0/target",
            json!("absent"),
        ),
    ] {
        let mut p = fixture();
        *p.simir.pointer_mut(path).unwrap() = value;
        assert!(p.validate().is_err(), "{path}");
    }
    let mut p = fixture();
    p.simir["metadata"]["antenna_finite_volume"] = json!({"solve_inside":true});
    assert!(p.validate().is_err());
}
#[test]
fn reordered_native_sources_preserve_power_and_phase_by_identity() {
    let plan = fixture().plan().unwrap();
    let source = json!({"sources":["port2","port1"],"modes":["1","1"],"magnitudes":["0W","1W"],"phases":["0deg","0deg"],"port_post_processing":0});
    validate_source(&plan, &source).unwrap();
    let mut wrong = source.clone();
    wrong["magnitudes"][0] = json!("1W");
    assert!(validate_source(&plan, &wrong).is_err());
    wrong = source.clone();
    wrong["sources"][0] = json!("port1");
    assert!(validate_source(&plan, &wrong).is_err());
    wrong = source.clone();
    wrong["phases"][1] = json!("30deg");
    assert!(validate_source(&plan, &wrong).is_err());
}
#[test]
fn saved_setup_requires_source_pass_counts_and_all_sweep_samples() {
    let setup = fixture().plan().unwrap().setup;
    let saved = "$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$begin 'AnalysisSetup'\n$begin 'SolveSetups'\n$begin 'Setup1'\nMinimumPasses=2\nMinimumConvergedPasses=2\nMaximumPasses=12\n$begin 'Sweeps'\n$begin 'Sweep1'\nRangeCount=31\nSaveFields=true\nSaveRadFields=false\n$end 'Sweep1'\n$end 'Sweeps'\n$end 'Setup1'\n$end 'SolveSetups'\n$end 'AnalysisSetup'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n";
    verify_saved_setup(saved, &setup).unwrap();
    assert!(verify_saved_setup(&saved.replace("RangeCount=31", "RangeCount=2"), &setup).is_err());
    assert!(
        verify_saved_setup(&saved.replace("MinimumPasses=2", "MinimumPasses=1"), &setup).is_err()
    );
}
#[test]
fn request_contract_round_trips_complete_simir() {
    let p = fixture();
    let input = serde_json::to_value(&p).unwrap();
    let r: metaclaw_hfss::native::Request = serde_json::from_value(input.clone()).unwrap();
    r.validate().unwrap();
    assert_eq!(serde_json::to_value(r).unwrap(), input);
}
