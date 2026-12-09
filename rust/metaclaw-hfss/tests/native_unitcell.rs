use metaclaw_hfss::native::{
    scene::{Preparation, SCHEMA},
    unitcell::select_faces,
};
use serde_json::{Value, json};
fn fixture(i: usize) -> (Preparation, Value) {
    let (scene, plan) = [
        (
            include_str!("fixtures/ceramic_post_scene.json"),
            include_str!("fixtures/ceramic_post_python_plan.json"),
        ),
        (
            include_str!("fixtures/ceramic_dimer_scene.json"),
            include_str!("fixtures/ceramic_dimer_python_plan.json"),
        ),
        (
            include_str!("fixtures/printed_split_ring_scene.json"),
            include_str!("fixtures/printed_split_ring_python_plan.json"),
        ),
        (
            include_str!("fixtures/printed_cut_wire_scene.json"),
            include_str!("fixtures/printed_cut_wire_python_plan.json"),
        ),
    ][i];
    (
        Preparation {
            schema: SCHEMA.into(),
            run_root: std::env::temp_dir().join("NativeUnitCell"),
            project_name: "Cell".into(),
            design_name: "Design1".into(),
            simir: serde_json::from_str(scene).unwrap(),
        },
        serde_json::from_str(plan).unwrap(),
    )
}
fn normalized(v: Value) -> Value {
    match v {
        Value::Array(v) => Value::Array(v.into_iter().map(normalized).collect()),
        Value::String(ref s) if s.ends_with("mm") => {
            json!({"mm":s.trim_end_matches("mm").parse::<f64>().unwrap()})
        }
        v => v,
    }
}
#[test]
fn four_original_families_preserve_geometry_materials_region_mesh_and_outputs() {
    for i in 0..4 {
        let (p, e) = fixture(i);
        let plan = p.plan().unwrap();
        let cell = plan.unit_cell.as_ref().unwrap();
        assert_eq!(plan.solids.len(), e["geometry"].as_array().unwrap().len());
        assert_eq!(json!(plan.exterior_mm), e["exterior_mm"]);
        assert_eq!(cell.exterior_mm, plan.exterior_mm);
        assert!(plan.ports.is_empty() && plan.far_field_spheres.is_empty());
        for (s, e) in plan.solids.iter().zip(e["geometry"].as_array().unwrap()) {
            assert_eq!(s.id, e["name"]);
            assert_eq!(json!(s.bounds_mm), e["bounds"]);
            if s.material == "mc_copper_nominal" {
                assert!(!s.solve_inside);
                assert!((s.bounds_mm[5] - s.bounds_mm[2] - 0.035).abs() < 1e-14);
            } else {
                assert!(s.solve_inside);
            }
        }
        let cu = plan
            .materials
            .iter()
            .find(|m| m.name == "mc_copper_nominal");
        assert_eq!(cu.is_some(), i >= 2);
        if let Some(cu) = cu {
            assert_eq!(cu.conductivity_s_m, 58e6);
        }
        let pla = plan
            .materials
            .iter()
            .find(|m| m.name == "mat_bench_pla")
            .unwrap();
        assert_eq!(pla.relative_permittivity, 2.57);
        assert_eq!(pla.dielectric_loss_tangent, 0.015);
        for (m, e) in plan.mesh.iter().zip(e["mesh"].as_array().unwrap()) {
            assert_eq!(m.target, e["assignment_name"]);
            assert_eq!(json!(m.max_length_mm), e["maximum_length"]);
            assert_eq!(json!(m.inside), e["inside_selection"]);
        }
        assert!(plan.mesh.iter().all(|m| !m.target.starts_with("air_")));
        assert_eq!(plan.requested_outputs, p.simir["studies"][0]["outputs"]);
        assert_eq!(
            cell.required_export_source_basis,
            p.simir["metadata"]["label_generation_plan"]["required_unit_incident_mode_basis"]
        );
        assert_eq!(plan.setup.sweeps[0].points, 31);
    }
}
#[test]
fn installed_pyaedt_lattice_and_floquet_arguments_match_without_python_at_runtime() {
    for i in 0..4 {
        let (p, e) = fixture(i);
        let cell = p.plan().unwrap().unit_cell.unwrap();
        for axis in 0..2 {
            assert_eq!(
                cell.pair_arguments(axis, [100 + axis as i64, 200 + axis as i64])
                    .unwrap(),
                e["pair_native_calls"][axis]["arguments"]
            );
            assert_eq!(
                normalized(cell.ports[axis].arguments(300 + axis as i64).unwrap()),
                normalized(e["port_native_calls"][axis]["arguments"].clone())
            );
            assert_eq!(
                json!(cell.ports[axis].lattice_origin_mm),
                e["floquet_specs"][axis]["lattice_origin"]
            );
            assert_eq!(
                json!(cell.ports[axis].lattice_a_end_mm),
                e["floquet_specs"][axis]["lattice_a_end"]
            );
            assert_eq!(
                json!(cell.ports[axis].lattice_b_end_mm),
                e["floquet_specs"][axis]["lattice_b_end"]
            );
        }
        assert!(cell.pair_arguments(2, [100, 200]).is_err());
        assert!(cell.pair_arguments(0, [1, 1]).is_err());
        assert!(cell.ports[0].arguments(0).is_err());
    }
}
#[test]
fn source_refuses_changed_phase_modes_material_law_or_omitted_export_basis() {
    for pointer in [
        "/boundaries/0/properties/reverse_v",
        "/boundaries/0/properties/phase_delay_param1",
        "/excitations/0/waveform/modes",
        "/excitations/0/waveform/renormalize",
        "/excitations/0/waveform/port_offset/unit",
        "/metadata/label_generation_plan/required_unit_incident_mode_basis",
    ] {
        let (mut p, _) = fixture(3);
        *p.simir.pointer_mut(pointer).unwrap() = Value::Null;
        assert!(p.plan().is_err(), "{pointer}");
    }
    let (mut p, _) = fixture(3);
    p.simir["materials"][0]["domains"]["em"]["conductivity"] =
        json!({"kind":"constant","value":1.,"unit":"S/m"});
    assert!(p.plan().is_err());
}
#[test]
fn native_face_selection_uses_location_area_and_unique_ids_instead_of_number_order() {
    let b = [-1., -2., -3., 1., 2., 3.];
    let f = [
        (19, [0., 0., 3.], 8.),
        (2, [-1., 0., 0.], 24.),
        (91, [0., 2., 0.], 12.),
        (34, [0., 0., -3.], 8.),
        (5, [1., 0., 0.], 24.),
        (73, [0., -2., 0.], 12.),
    ];
    assert_eq!(select_faces(b, &f).unwrap(), [2, 73, 34, 5, 91, 19]);
    let mut bad = f;
    bad[0].2 = 9.;
    assert!(select_faces(b, &bad).is_err());
    let mut bad = f;
    bad[0].0 = 2;
    assert!(select_faces(b, &bad).is_err());
    let mut bad = f;
    bad[0].1[2] = 0.;
    assert!(select_faces(b, &bad).is_err());
    assert!(select_faces(b, &f[..5]).is_err());
}
#[test]
fn actual_floquet_source_roster_groups_ports_with_four_flattened_modes() {
    let (p, _) = fixture(0);
    let plan = p.plan().unwrap();
    let mut source: Value =
        serde_json::from_str(include_str!("fixtures/unitcell_v242_source.json")).unwrap();
    metaclaw_hfss::native::scene::validate_source(&plan, &source).unwrap();
    for (key, value) in [
        ("sources", json!(["Floquet_top", "Floquet_top"])),
        ("magnitudes", json!(["1W"])),
        ("port_post_processing", json!(true)),
    ] {
        let mut bad = source.clone();
        bad[key] = value;
        assert!(metaclaw_hfss::native::scene::validate_source(&plan, &bad).is_err());
    }
    source["modes"][0] = json!("1");
    assert!(metaclaw_hfss::native::scene::validate_source(&plan, &source).is_err());
}

#[test]
fn actual_v242_saved_boundaries_bind_faces_ordered_lattice_vectors_phase_and_modes() {
    use metaclaw_hfss::native::unitcell::verify_saved;
    let (p, _) = fixture(3);
    let cell = p.plan().unwrap().unit_cell.unwrap();
    let saved = include_str!("fixtures/unitcell_v242_boundaries.aedt");
    let faces = [122, 123, 120, 124, 121, 119];
    let evidence = verify_saved(&cell, saved, faces).unwrap();
    assert_eq!(evidence["verified"], true);
    assert_eq!(evidence["rows"].as_array().unwrap().len(), 4);
    for (original, replacement) in [
        ("ReverseV=false", "ReverseV=true"),
        ("Phi='0deg'", "Phi='1deg'"),
        ("NumModes=2", "NumModes=1"),
        ("PolarizationState='TE'", "PolarizationState='TM'"),
        ("XPosition='-0.788403747985888'", "XPosition='-0.7'"),
        ("Faces(122, 124)", "Faces(122, 123)"),
    ] {
        assert!(
            saved.contains(original),
            "Native fixture missing {original}"
        );
        assert!(
            verify_saved(&cell, &saved.replacen(original, replacement, 1), faces).is_err(),
            "{original}"
        );
    }
    assert!(verify_saved(&cell, &saved[..saved.len() / 2], faces).is_err());
    assert!(verify_saved(&cell, &format!("{saved}{saved}"), faces).is_err());
    assert!(verify_saved(&cell, saved, [122, 123, 120, 124, 121, 118]).is_err());
}

#[test]
fn recorded_v242_face_center_numeric_strings_are_decoded_without_changing_tolerance() {
    use metaclaw_hfss::native::{
        scripting::{NativeValue, decode},
        unitcell::native_point,
    };
    let NativeValue::Value(v) = decode("27:3\n8:1,0\n8:1,0\n8:16,1.70044505923206").unwrap() else {
        panic!("Recorded scalar array required")
    };
    assert_eq!(native_point(&v).unwrap(), [0., 0., 1.70044505923206]);
    for bad in [
        json!([0., 0., "NaN"]),
        json!([0., 0., "1mm"]),
        json!([0., 0.]),
        json!([0., false, 0.]),
    ] {
        assert!(native_point(&bad).is_err());
    }
}
