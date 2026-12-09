use metaclaw_harp::{layout_em, two_port};
use serde_json::{Value, json};
#[allow(dead_code)]
#[path = "fixtures/layout_em_h2.rs"]
mod h2;
fn input() -> Value {
    json!({"schema":"metahz.layout-em-input/1","project_id":"layout_fixture","project_revision":0,"conductor_model":"pec","polygons":[{"id":"line","points_mm":[[0.,-0.5],[4.,-0.5],[4.,0.5],[0.,0.5]]}],"substrate":{"epsilon_r":2.2,"loss_tangent":0.,"thickness_mm":0.5,"bounds_mm":[-0.5,4.5,-1.5,1.5]},"ports":[{"id":"P1","polygon_id":"line","at_mm":[0.,0.],"width_mm":1.,"axis":"x","reference_ohms":50.},{"id":"P2","polygon_id":"line","at_mm":[4.,0.],"width_mm":1.,"axis":"x","reference_ohms":50.}],"frequencies_hz":[8e9,10e9,12e9],"settings":{"max_cell_mm":0.25,"duration_ns":3.,"air_padding_mm":2.,"pml_cells":6,"cpu_threads":4,"max_wall_s":120.,"memory_limit_mb":1024}})
}

#[test]
fn board_three_ports_keep_per_port_references_and_unported_copper() {
    let mut source = h2::tee(1.);
    source["ports"][0]
        .as_object_mut()
        .unwrap()
        .remove("reference_ohms");
    source["ports"][1]["reference_ohms"] = json!(25.);
    source["ports"][2]["reference_ohms"] = json!(75.);
    source["polygons"].as_array_mut().unwrap().push(json!({
        "id":"floating","layer":"signal","holes_mm":[],
        "points_mm":[[-2.5,1.],[-1.5,1.],[-1.5,2.],[-2.5,2.]]
    }));
    let compiled = layout_em::compile(&source, 1., &h2::frequencies(&source)).unwrap();
    let cases = compiled.native["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    // The compiler leaves excitation_ports to its default: every ordered port.
    assert!(
        compiled.native["settings"]
            .get("excitation_ports")
            .is_none()
    );
    for (i, reference) in [50., 25., 75.].into_iter().enumerate() {
        assert_eq!(cases[i]["scene"]["ports"][0]["id"], format!("P{}", i + 1));
        assert_eq!(cases[i]["scene"]["ports"][0]["reference_ohm"], reference);
    }
    let admitted = two_port::admit(&compiled.native).unwrap();
    assert_eq!(admitted.settings.excitation_ports, ["P1", "P2", "P3"]);
    assert_eq!(admitted.reference_ohms, [50., 25., 75.]);
    let problem = two_port::construct(&admitted).unwrap();
    assert_eq!(problem.ports.len(), 3);
    assert_eq!(problem.reference_ohms, [50., 25., 75.]);
    for i in 0..3 {
        assert!(!problem.ports[i].indices.is_empty());
        for j in 0..i {
            assert!(
                problem.ports[i]
                    .indices
                    .iter()
                    .all(|p| !problem.ports[j].indices.contains(p))
            );
        }
    }
    // Omitting the third terminal leaves its entire physical arm in the scene.
    source["ports"].as_array_mut().unwrap().pop();
    let open = layout_em::compile(&source, 1., &h2::frequencies(&source)).unwrap();
    assert_eq!(open.native["cases"].as_array().unwrap().len(), 2);
    assert_eq!(
        open.native["cases"][0]["scene"]["conductors"],
        cases[0]["scene"]["conductors"]
    );
}

#[test]
fn board_port_count_has_no_eight_or_sixteen_port_ceiling() {
    let mut source = board_input();
    source["polygons"][0]["points_mm"] = json!([[0., -0.5], [36., -0.5], [36., 0.5], [0., 0.5]]);
    source["polygons"][1]["points_mm"] =
        json!([[-0.25, -1.], [36.25, -1.], [36.25, 1.], [-0.25, 1.]]);
    source["substrate"]["bounds_mm"] = json!([-0.5, 36.5, -1.5, 1.5]);
    source["ports"] = json!(
        (0..17)
            .map(|i| json!({
                "id":format!("P{}",i+1),"kind":"pad","polygon_id":"line",
                "at_mm":[1.+2.*i as f64,0.],"width_mm":1.,"axis":"x"
            }))
            .collect::<Vec<_>>()
    );
    let compiled = board_compile(&source);
    assert_eq!(compiled.native["cases"].as_array().unwrap().len(), 17);
    let admitted = two_port::admit(&compiled.native).unwrap();
    assert_eq!(admitted.settings.excitation_ports.len(), 17);
}

#[test]
fn board_nport_rejects_invalid_references_order_and_nonadjacent_overlap() {
    for case in 0..8 {
        let mut source = h2::tee(1.);
        match case {
            0 => source["ports"] = json!([source["ports"][0].clone()]),
            1 => source["ports"][2]["id"] = json!("P4"),
            2 => source["ports"][2]["reference_ohms"] = json!(0.),
            3 => source["ports"][2]["reference_ohms"] = json!(-50.),
            4 => source["ports"][2]["reference_ohms"] = json!("75"),
            5 => source["ports"][2]["reference_ohms"] = Value::Null,
            6 => source["ports"][2] = source["ports"][0].clone(),
            _ => {
                source["ports"][2] = source["ports"][0].clone();
                source["ports"][2]["id"] = json!("P3");
            }
        }
        assert!(
            layout_em::compile(&source, 1., &h2::frequencies(&source)).is_err(),
            "case {case}"
        );
    }
}

#[test]
fn board_three_port_dataset_and_scheduler_preserve_every_column() {
    let mut source = h2::tee(20.);
    source["ports"][0]["reference_ohms"] = json!(25.);
    source["ports"][2]["reference_ohms"] = json!(75.);
    let dataset = layout_em::run(&source, &|| false, &mut |_, _| {}).unwrap();
    assert_eq!(dataset["schema"], "metahz.layout-em-dataset/3");
    assert_eq!(dataset["port_names"], json!(["P1", "P2", "P3"]));
    assert_eq!(dataset["reference_ohms"], json!([25., 50., 75.]));
    assert_eq!(
        dataset["reference_layer_ids"],
        json!(["ground", "ground", "ground"])
    );
    assert_eq!(dataset["wave_convention"], "power-rms:+jwt");
    let matrices = dataset["s"].as_array().unwrap();
    assert_eq!(matrices.len(), 3);
    for matrix in matrices {
        assert_eq!(matrix.as_array().unwrap().len(), 3);
        for row in matrix.as_array().unwrap() {
            assert_eq!(row.as_array().unwrap().len(), 3);
            for z in row.as_array().unwrap() {
                assert!(z["re"].as_f64().unwrap().is_finite());
                assert!(z["im"].as_f64().unwrap().is_finite());
            }
        }
    }
    assert_eq!(dataset["native_records"].as_array().unwrap().len(), 3);
    for record in dataset["native_records"].as_array().unwrap() {
        assert_eq!(record["excitation_ports"], json!(["P1", "P2", "P3"]));
    }
    assert_eq!(dataset["passivity"]["limit"], 1.001);
    assert_eq!(
        dataset["reciprocity"]["max_complex_s_delta"],
        dataset["convergence"]["reciprocity_max_complex_s_delta"]
    );
    assert_eq!(
        dataset["resources"]["native_run_wall_seconds"]
            .as_array()
            .unwrap()
            .len(),
        9
    );
    // Two ports retain the exact /2 shape, with the unported arm still present.
    source["ports"].as_array_mut().unwrap().pop();
    let open = layout_em::run(&source, &|| false, &mut |_, _| {}).unwrap();
    assert_eq!(open["schema"], "metahz.layout-em-dataset/2");
    assert!(open.get("port_names").is_none());
    assert!(open.get("reference_layer_ids").is_none());
    assert_eq!(open["s"][0].as_array().unwrap().len(), 2);
}

#[test]
fn nport_reevaluation_requires_complete_source_bound_square_data() {
    let mut valid = stored_result(layout_em::BOARD_INPUT_SCHEMA, 0.);
    let dataset = &mut valid["dataset"];
    dataset["schema"] = json!("metahz.layout-em-dataset/3");
    dataset["source_input"] = h2::tee(1.);
    dataset["frequencies_hz"] = dataset["source_input"]["frequencies_hz"].clone();
    dataset["port_names"] = json!(["P1", "P2", "P3"]);
    dataset["reference_ohms"] = json!([50., 50., 50.]);
    dataset["reference_layer_ids"] = json!(["ground", "ground", "ground"]);
    dataset["s"] = json!(vec![vec![vec![json!({"re":0.,"im":0.}); 3]; 3]; 3]);
    layout_em::reevaluate_result(&valid).unwrap();
    for case in 0..8 {
        let mut bad = valid.clone();
        let d = &mut bad["dataset"];
        match case {
            0 => {
                d["s"].as_array_mut().unwrap().pop();
            }
            1 => {
                d["s"][0].as_array_mut().unwrap().pop();
            }
            2 => {
                d["s"][0][0].as_array_mut().unwrap().pop();
            }
            3 => d["s"][0][0][0]["re"] = Value::Null,
            4 => d["port_names"][2] = json!("P4"),
            5 => d["reference_ohms"][2] = json!(75.),
            6 => d["reference_layer_ids"][2] = json!("another_plane"),
            _ => d["schema"] = json!("metahz.layout-em-dataset/2"),
        }
        assert!(layout_em::reevaluate_result(&bad).is_err(), "case {case}");
    }
}

fn legacy_lowering_cases() -> Vec<Value> {
    let mut decimal = input();
    decimal["polygons"][0]["points_mm"] =
        json!([[0.13, -0.5], [4.13, -0.5], [4.13, 0.5], [0.13, 0.5]]);
    decimal["ports"][0]["at_mm"] = json!([0.13, 0.]);
    decimal["ports"][1]["at_mm"] = json!([4.13, 0.]);
    decimal["substrate"]["bounds_mm"] = json!([-0.37, 4.63, -1.5, 1.5]);
    let mut lossy = input();
    lossy["substrate"]["loss_tangent"] = json!(0.01);
    [
        (input(), 1., vec![8e9, 10e9, 12e9]),
        (input(), 1., vec![10e9]),
        (input(), 0.5, vec![10e9]),
        (decimal, 0.5, vec![10e9]),
        (lossy, 1., vec![10e9]),
    ]
    .iter()
    .map(|(source, factor, frequencies)| {
        let compiled = layout_em::compile(source, *factor, frequencies).unwrap();
        json!({"native": compiled.native, "mesh": compiled.mesh})
    })
    .collect()
}

#[test]
fn legacy_complete_native_and_mesh_are_unchanged() {
    // Captured from the unmodified /1 compiler before the board route was added.
    let expected: Value = serde_json::from_str(include_str!("layout_em_v1_lowering.json")).unwrap();
    assert_eq!(json!(legacy_lowering_cases()), expected);
}
#[test]
fn layout_compiles_exact_source_and_two_real_ports() {
    let source = input();
    let compiled = layout_em::compile(&source, 1., &[8e9, 10e9, 12e9]).unwrap();
    assert_eq!(compiled.input, source);
    let admitted = two_port::admit(&compiled.native).unwrap();
    let problem = two_port::construct(&admitted).unwrap();
    assert_eq!(problem.ports[0].id, "P1");
    assert_eq!(problem.ports[1].id, "P2");
    assert!(!problem.ports[0].indices.is_empty());
    assert!(!problem.ports[1].indices.is_empty());
    assert!(
        problem.ports[0]
            .indices
            .iter()
            .all(|i| !problem.ports[1].indices.contains(i))
    );
    assert!(problem.dt > 0.);
    assert!(problem.steps > 1000);
}
#[test]
fn refinement_keeps_authored_faces_and_port_planes() {
    let source = input();
    let a = layout_em::compile(&source, 1., &[10e9]).unwrap();
    let b = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    assert_eq!(a.input, b.input);
    for key in ["sheet_bounds_m", "integration_line_m", "reference_ohm"] {
        assert_eq!(
            a.native["cases"][0]["scene"]["ports"][0][key],
            b.native["cases"][0]["scene"]["ports"][0][key]
        );
    }
    assert_eq!(
        a.native["cases"][0]["scene"]["dielectrics"],
        b.native["cases"][0]["scene"]["dielectrics"]
    );
    assert!(b.mesh["cells"].as_u64().unwrap() > a.mesh["cells"].as_u64().unwrap());
}
#[test]
fn refuses_unsupported_and_unbound_physical_inputs() {
    for edit in 0..6 {
        let mut source = input();
        match edit {
            0 => source["conductor_model"] = json!("copper"),
            1 => source["ports"][0]["polygon_id"] = json!("missing"),
            2 => source["ports"][0]["at_mm"] = json!([0.2, 0.]),
            3 => source["ports"][1]["reference_ohms"] = json!(75.),
            4 => source["polygons"][0]["points_mm"][1] = json!([4., 0.2]),
            _ => source["settings"]["ignored_option"] = json!(true),
        };
        assert!(
            layout_em::compile(&source, 1., &[10e9]).is_err(),
            "case {edit}"
        );
    }
}
#[test]
fn tangent_uses_one_target_and_exact_harmonic_conductivity() {
    let mut source = input();
    source["substrate"]["loss_tangent"] = json!(0.01);
    assert!(layout_em::compile(&source, 1., &[8e9, 10e9]).is_err());
    let c = layout_em::compile(&source, 1., &[10e9]).unwrap();
    let sigma = c.mesh["material_conductivity_s_m"].as_f64().unwrap();
    assert!(
        (sigma - 2. * std::f64::consts::PI * 10e9 * 8.8541878128e-12 * 2.2 * 0.01).abs() < 1e-12
    );
}

#[test]
fn doubles_feature_cells_caps_exterior_and_binds_the_whole_port() {
    let source = input();
    let a = layout_em::compile(&source, 1., &[10e9]).unwrap();
    let b = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    let coarse = &a.native["cases"][0]["scene"];
    let fine = &b.native["cases"][0]["scene"];
    let between = |scene: &Value, axis: &str, lo: f64, hi: f64| {
        scene["mesh"]["axes_m"][axis]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| {
                let x = v.as_f64().unwrap();
                x >= lo && x <= hi
            })
            .count()
            - 1
    };
    assert_eq!(
        between(fine, "z", 0., 0.0005),
        2 * between(coarse, "z", 0., 0.0005)
    );
    assert_eq!(
        between(fine, "y", -0.0005, 0.0005),
        2 * between(coarse, "y", -0.0005, 0.0005)
    );
    assert!(
        fine["ports"][0]["positive_conductor_ids"]
            .as_array()
            .unwrap()
            .len()
            >= 12
    );
    assert!(
        b.mesh["maximum_cell_mm"].as_f64().unwrap()
            <= 299792458e3 / 12e9 / 20. * 0.5 * (1. + 1e-12)
    );
}

#[test]
fn decimal_authored_faces_remain_exact_mesh_lines() {
    let mut source = input();
    source["polygons"][0]["points_mm"] =
        json!([[0.13, -0.5], [4.13, -0.5], [4.13, 0.5], [0.13, 0.5]]);
    source["ports"][0]["at_mm"] = json!([0.13, 0.]);
    source["ports"][1]["at_mm"] = json!([4.13, 0.]);
    source["substrate"]["bounds_mm"] = json!([-0.37, 4.63, -1.5, 1.5]);
    let c = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    let scene = &c.native["cases"][0]["scene"];
    let xs = scene["mesh"]["axes_m"]["x"].as_array().unwrap();
    for x in [-0.37, 0.13, 4.13, 4.63] {
        assert!(xs.iter().any(|v| v.as_f64() == Some(x * 1e-3)));
    }
}

fn board_input() -> Value {
    let mut source = input();
    source["schema"] = json!("metahz.layout-em-input/2");
    source["polygons"][0]["layer"] = json!("signal");
    source["polygons"][0]["holes_mm"] = json!([]);
    source["polygons"].as_array_mut().unwrap().push(json!({
        "id":"ground", "layer":"ground", "holes_mm":[],
        "points_mm":[[-0.25,-1.],[4.25,-1.],[4.25,1.],[-0.25,1.]]
    }));
    source["vias"] = json!([]);
    source["ports"][0]["kind"] = json!("pad");
    source["ports"][0]["at_mm"] = json!([0.5, 0.]);
    source["ports"][1]["kind"] = json!("pad");
    source["ports"][1]["at_mm"] = json!([3.5, 0.]);
    source
}

fn board_compile(source: &Value) -> layout_em::Compiled {
    layout_em::compile(source, 1., &[10e9]).unwrap()
}

fn board_error(source: &Value) -> String {
    match layout_em::compile(source, 1., &[10e9]) {
        Ok(_) => panic!("invalid board artwork was accepted"),
        Err(error) => error,
    }
}

fn covers_sheet(scene: &Value, at_mm: [f64; 3]) -> bool {
    scene["conductors"].as_array().unwrap().iter().any(|c| {
        c["kind"] == "sheet"
            && (0..3).all(|axis| {
                let p = at_mm[axis] * 1e-3;
                c["bounds_m"][2 * axis].as_f64().unwrap() <= p
                    && p <= c["bounds_m"][2 * axis + 1].as_f64().unwrap()
            })
    })
}

#[test]
fn board_pad_ports_and_explicit_smaller_ground_construct() {
    let source = board_input();
    let compiled = board_compile(&source);
    assert_eq!(compiled.input, source);
    let scene = &compiled.native["cases"][0]["scene"];
    assert_eq!(scene["provenance"]["source_schema"], source["schema"]);
    assert!(!covers_sheet(scene, [-0.4, 0., 0.]));
    assert!(covers_sheet(scene, [0., 0., 0.]));
    assert!(!covers_sheet(scene, [4.4, 0., 0.]));
    assert_eq!(
        scene["dielectrics"][0]["bounds_m"],
        json!([-0.5, 4.5, -1.5, 1.5, 0., 0.5].map(|v| v * 1e-3))
    );
    let admitted = two_port::admit(&compiled.native).unwrap();
    let problem = two_port::construct(&admitted).unwrap();
    assert!(problem.ports.iter().all(|p| !p.indices.is_empty()));
}

#[test]
fn board_holes_remove_only_authored_metal_and_keep_exact_lines() {
    let mut source = board_input();
    source["polygons"][0]["holes_mm"] = json!([[[1.5, -0.2], [2.5, -0.2], [2.5, 0.2], [1.5, 0.2]]]);
    // Reverse winding deliberately: containment is independent of orientation.
    source["polygons"][1]["holes_mm"] = json!([[[1.5, 0.6], [1.5, 0.9], [2.5, 0.9], [2.5, 0.6]]]);
    let compiled = board_compile(&source);
    let scene = &compiled.native["cases"][0]["scene"];
    assert!(!covers_sheet(scene, [2., 0., 0.5]));
    assert!(covers_sheet(scene, [2., 0.35, 0.5]));
    assert!(!covers_sheet(scene, [2., 0.75, 0.]));
    assert!(covers_sheet(scene, [2., 0., 0.]));
    for (axis, values) in [("x", vec![1.5, 2.5]), ("y", vec![-0.2, 0.2, 0.6, 0.9])] {
        let mesh = scene["mesh"]["axes_m"][axis].as_array().unwrap();
        for value in values {
            assert!(mesh.iter().any(|v| v.as_f64() == Some(value * 1e-3)));
        }
    }
}

#[test]
fn board_refuses_invalid_holes_and_non_simple_rings() {
    for holes in [
        json!([[[1., -0.5], [2., -0.5], [2., 0.2], [1., 0.2]]]),
        json!([[[1., 0.2], [2., 0.2], [2., 0.8], [1., 0.8]]]),
        json!([
            [[1., -0.2], [2., -0.2], [2., 0.2], [1., 0.2]],
            [[2., -0.2], [3., -0.2], [3., 0.2], [2., 0.2]]
        ]),
        json!([
            [[1., -0.3], [3., -0.3], [3., 0.3], [1., 0.3]],
            [[1.5, -0.2], [2.5, -0.2], [2.5, 0.2], [1.5, 0.2]]
        ]),
    ] {
        let mut source = board_input();
        source["polygons"][0]["holes_mm"] = holes;
        board_error(&source);
    }
    let mut source = board_input();
    source["polygons"][0]["points_mm"] = json!([
        [0., 0.],
        [3., 0.],
        [3., 1.],
        [1., 1.],
        [1., -1.],
        [2., -1.],
        [2., 0.8],
        [0., 0.8]
    ]);
    board_error(&source);
}

#[test]
fn board_pad_requires_full_owner_and_ground_coverage() {
    for edit in 0..5 {
        let mut source = board_input();
        match edit {
            0 => source["ports"][0]["at_mm"] = json!([-0.1, 0.]),
            1 => {
                source["ports"][0]["at_mm"] = json!([0.5, 0.45]);
                source["ports"][0]["width_mm"] = json!(0.2);
            }
            2 => {
                source["polygons"][1]["points_mm"] =
                    json!([[1., -1.], [4.25, -1.], [4.25, 1.], [1., 1.]])
            }
            3 => {
                source["polygons"][1]["points_mm"] =
                    json!([[-0.25, -0.4], [4.25, -0.4], [4.25, 1.], [-0.25, 1.]])
            }
            _ => {
                source["polygons"][1]["holes_mm"] =
                    json!([[[0.4, 0.2], [0.6, 0.2], [0.6, 0.3], [0.4, 0.3]]])
            }
        }
        board_error(&source);
    }
}

#[test]
fn board_ground_union_can_support_one_pad_aperture() {
    let mut source = board_input();
    source["polygons"][1]["points_mm"] =
        json!([[-0.25, -1.], [4.25, -1.], [4.25, 0.], [-0.25, 0.]]);
    source["polygons"].as_array_mut().unwrap().push(json!({
        "id":"ground_upper", "layer":"ground", "holes_mm":[],
        "points_mm":[[-0.25,0.],[4.25,0.],[4.25,1.],[-0.25,1.]]
    }));
    let compiled = board_compile(&source);
    let scene = &compiled.native["cases"][0]["scene"];
    let negative = scene["ports"][0]["negative_conductor_ids"]
        .as_array()
        .unwrap();
    assert!(negative.len() >= 2);
    two_port::construct(&two_port::admit(&compiled.native).unwrap()).unwrap();
}

fn via_input() -> Value {
    let mut source = board_input();
    source["settings"]["air_padding_mm"] = json!(0.5);
    source["settings"]["memory_limit_mb"] = json!(2048);
    source["polygons"][1]["points_mm"] =
        json!([[-0.25, -1.], [4.25, -1.], [4.25, 1.25], [-0.25, 1.25]]);
    source["polygons"].as_array_mut().unwrap().push(json!({
        "id":"coplanar_ground", "layer":"signal", "holes_mm":[],
        "points_mm":[[1.,0.75],[3.,0.75],[3.,1.25],[1.,1.25]]
    }));
    source["vias"] = json!([{"id":"stitch","at_mm":[2.,1.],"size_mm":0.2}]);
    source
}

#[test]
fn board_via_lowers_to_native_fixed_pec_solid_with_exact_mesh_faces() {
    let source = via_input();
    let compiled = board_compile(&source);
    let scene = &compiled.native["cases"][0]["scene"];
    let solids: Vec<_> = scene["conductors"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == "solid")
        .collect();
    assert_eq!(solids.len(), 1);
    assert_eq!(solids[0]["role"], "fixed");
    assert_eq!(
        solids[0]["bounds_m"],
        json!([2. - 0.1, 2. + 0.1, 1. - 0.1, 1. + 0.1, 0., 0.5].map(|v| v * 1e-3))
    );
    for (axis, values) in [("x", vec![1.9, 2.1]), ("y", vec![0.9, 1.1])] {
        for value in values {
            assert!(
                scene["mesh"]["axes_m"][axis]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_f64() == Some(value * 1e-3))
            );
        }
    }
    two_port::construct(&two_port::admit(&compiled.native).unwrap()).unwrap();
}

#[test]
fn board_vias_require_whole_end_landings_and_no_aperture_touch() {
    for edit in 0..5 {
        let mut source = via_input();
        match edit {
            0 => source["vias"][0]["at_mm"] = json!([0.8, 1.]),
            1 => source["vias"][0]["at_mm"] = json!([2., 1.2]),
            2 => {
                source["polygons"][1]["holes_mm"] =
                    json!([[[1.95, 0.95], [2.05, 0.95], [2.05, 1.05], [1.95, 1.05]]])
            }
            3 => {
                source["polygons"][2]["holes_mm"] =
                    json!([[[1.95, 0.95], [2.05, 0.95], [2.05, 1.05], [1.95, 1.05]]])
            }
            _ => {
                // This via lands on the line but intersects the P1 vertical sheet.
                source["vias"][0]["at_mm"] = json!([0.5, 0.]);
            }
        }
        board_error(&source);
    }
}

#[test]
fn board_edge_gap_retains_authored_edge_rule() {
    let mut source = board_input();
    for i in 0..2 {
        source["ports"][i]["kind"] = json!("edge_gap");
        source["ports"][i]["at_mm"] = json!([4. * i as f64, 0.]);
    }
    board_compile(&source);
    source["ports"][0]["at_mm"] = json!([0.5, 0.]);
    board_error(&source);
}

#[test]
fn board_and_legacy_schemas_refuse_unknown_or_missing_fields() {
    for edit in 0..9 {
        let mut source = board_input();
        match edit {
            0 => source["extra"] = json!(true),
            1 => {
                source.as_object_mut().unwrap().remove("vias");
            }
            2 => source["polygons"][0]["extra"] = json!(true),
            3 => {
                source["polygons"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("holes_mm");
            }
            4 => source["ports"][0]["extra"] = json!(true),
            5 => {
                source["ports"][0].as_object_mut().unwrap().remove("kind");
            }
            6 => source["polygons"][1]["layer"] = json!("inner"),
            7 => source["polygons"][1]["layer"] = json!("signal"),
            _ => source["ports"][0]["polygon_id"] = json!("ground"),
        }
        board_error(&source);
    }
    for edit in 0..4 {
        let mut source = input();
        match edit {
            0 => source["vias"] = json!([]),
            1 => source["polygons"][0]["layer"] = json!("signal"),
            2 => source["polygons"][0]["holes_mm"] = json!([]),
            _ => source["ports"][0]["kind"] = json!("edge_gap"),
        }
        board_error(&source);
    }
}

#[test]
fn board_enforces_ring_polygon_hole_and_via_limits() {
    let mut source = board_input();
    source["polygons"][0]["points_mm"] = json!([[0., 0.], [1., 0.], [1., 1.]]);
    board_error(&source);
    source = board_input();
    source["polygons"][0]["points_mm"] = json!(vec![[0., 0.]; 1025]);
    assert!(board_error(&source).contains("1024"));
    source = board_input();
    let template = source["polygons"][0].clone();
    source["polygons"] = json!(
        (0..257)
            .map(|i| {
                let mut polygon = template.clone();
                polygon["id"] = json!(format!("p{i}"));
                polygon
            })
            .collect::<Vec<_>>()
    );
    assert!(board_error(&source).contains("256"));
    source = board_input();
    source["polygons"][0]["holes_mm"] =
        json!(vec![
            json!([[1., -0.2], [2., -0.2], [2., 0.2], [1., 0.2]]);
            65
        ]);
    assert!(board_error(&source).contains("64"));
    source = via_input();
    source["vias"] = json!(
        (0..257)
            .map(|i| json!({"id":format!("v{i}"),"at_mm":[2.,1.],"size_mm":0.2}))
            .collect::<Vec<_>>()
    );
    assert!(board_error(&source).contains("256"));
}

#[test]
fn board_admits_realistic_staircase_and_extended_cell_budget() {
    let mut source = board_input();
    let mut points = vec![[0., -0.5]];
    for tooth in 0..16 {
        let left = tooth as f64 * 0.125;
        points.extend([
            [left + 0.0625, -0.5],
            [left + 0.0625, -0.375],
            [left + 0.125, -0.375],
            [left + 0.125, -0.5],
        ]);
    }
    points.extend([[4., -0.5], [4., 0.5]]);
    for tooth in 0..31 {
        // Dyadic steps keep authored coordinates exact and share mesh lines.
        let right = 4. - tooth as f64 * 0.125;
        points.extend([
            [right - 0.0625, 0.5],
            [right - 0.0625, 0.375],
            [right - 0.125, 0.375],
            [right - 0.125, 0.5],
        ]);
    }
    points.push([0., 0.5]);
    assert_eq!(points.len(), 192);
    source["polygons"][0]["points_mm"] = json!(points);
    source["ports"][0]["width_mm"] = json!(0.5);
    source["ports"][1]["width_mm"] = json!(0.5);
    source["settings"]["memory_limit_mb"] = json!(8192);
    source["settings"]["air_padding_mm"] = json!(0.5);
    source["substrate"]["thickness_mm"] = json!(0.25);
    source["substrate"]["bounds_mm"] = json!([-0.25, 4.25, -1., 1.]);
    let compiled = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    // The old global feature/3 rule exceeded 1,500,000 cells here.
    assert!(compiled.mesh["cells"].as_u64().unwrap() < 1_500_000);
    assert!(compiled.mesh["cells"].as_u64().unwrap() <= 8_000_000);
    assert!(
        compiled.mesh["cells_xyz"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v.as_u64().unwrap() <= 512)
    );
    source["settings"]["memory_limit_mb"] = json!(64);
    assert!(layout_em::compile(&source, 0.5, &[10e9]).is_err());
}

#[test]
fn board_admits_256_polygons_but_keeps_axis_cap() {
    let mut source = board_input();
    let template = source["polygons"][0].clone();
    for i in 0..254 {
        let mut polygon = template.clone();
        polygon["id"] = json!(format!("fixed_{i}"));
        source["polygons"].as_array_mut().unwrap().push(polygon);
    }
    assert_eq!(source["polygons"].as_array().unwrap().len(), 256);
    board_compile(&source);
    source = board_input();
    source["settings"]["max_cell_mm"] = json!(0.025);
    source["substrate"]["bounds_mm"] = json!([-0.5, 500., -1.5, 1.5]);
    assert!(board_error(&source).contains("mesh budget"));
}

#[test]
fn board_signed_zero_is_one_mesh_line_and_hole_edges_accept_gap_ports() {
    let mut source = board_input();
    source["polygons"][0]["points_mm"] = json!([[-0.0, -0.5], [4., -0.5], [4., 0.5], [0., 0.5]]);
    board_compile(&source);
    source["polygons"][0]["holes_mm"] = json!([[[1., -0.25], [2., -0.25], [2., 0.25], [1., 0.25]]]);
    source["ports"][0]["kind"] = json!("edge_gap");
    source["ports"][0]["at_mm"] = json!([1., 0.]);
    source["ports"][0]["width_mm"] = json!(0.5);
    let compiled = board_compile(&source);
    two_port::construct(&two_port::admit(&compiled.native).unwrap()).unwrap();
}

fn axis_budget_input(length: f64, board: bool) -> Value {
    let mut source = if board { board_input() } else { input() };
    source["polygons"][0]["points_mm"] =
        json!([[0., -0.5], [length, -0.5], [length, 0.5], [0., 0.5]]);
    source["ports"][0]["at_mm"] = json!([0., 0.]);
    source["ports"][1]["at_mm"] = json!([length, 0.]);
    source["substrate"]["bounds_mm"] = json!([-0.5, length + 0.5, -1.5, 1.5]);
    source["settings"]["max_cell_mm"] = json!(0.05);
    source["settings"]["air_padding_mm"] = json!(0.5);
    source["settings"]["pml_cells"] = json!(4);
    source["settings"]["duration_ns"] = json!(0.1);
    source["settings"]["memory_limit_mb"] = json!(8192);
    if board {
        source["polygons"][1]["points_mm"] = json!([
            [-0.5, -1.5],
            [length + 0.5, -1.5],
            [length + 0.5, 1.5],
            [-0.5, 1.5]
        ]);
        for port in source["ports"].as_array_mut().unwrap() {
            port["kind"] = json!("edge_gap");
        }
    }
    source
}

#[test]
fn board_axis_budget_admits_above_512_at_both_refinements() {
    for (length, factor) in [(13., 0.5), (30., 1.)] {
        let source = axis_budget_input(length, true);
        let compiled = layout_em::compile(&source, factor, &[10e9]).unwrap();
        let cells = compiled.mesh["cells_xyz"][0].as_u64().unwrap();
        assert!((513..=1024).contains(&cells), "{cells}");
        // Native request admission checks axes and memory without propagation.
        two_port::admit(&compiled.native).unwrap();
        let legacy = axis_budget_input(length, false);
        assert!(
            layout_em::compile(&legacy, factor, &[10e9])
                .err()
                .unwrap()
                .contains("feature span exceeds the mesh budget")
        );
    }
}

#[test]
fn board_axis_budget_refuses_over_16384_in_span_and_whole_axis() {
    let span = axis_budget_input(410., true);
    assert!(
        layout_em::compile(&span, 0.5, &[10e9])
            .err()
            .unwrap()
            .contains("feature span exceeds the mesh budget")
    );
    let whole = axis_budget_input(409., true);
    assert!(
        layout_em::compile(&whole, 0.5, &[10e9])
            .err()
            .unwrap()
            .contains("axis exceeds 16384 cells")
    );
}

#[test]
fn wall_budget_is_schema_specific_in_compiler_and_driver() {
    for (mut source, wall) in [(board_input(), 604800.), (input(), 3600.)] {
        source["settings"]["max_wall_s"] = json!(wall);
        source["settings"]["memory_limit_mb"] = json!(2048);
        let compiled = board_compile(&source);
        assert_eq!(compiled.native["settings"]["max_wall_s"], json!(wall));
        two_port::admit(&compiled.native).unwrap();
        // Reach the driver's cancellation gate after preflight, without a solve.
        let error = layout_em::run(&source, &|| true, &mut |_, _| {}).unwrap_err();
        assert_eq!(error, "Layout EM cancelled before native propagation");
        source["settings"]["max_wall_s"] = json!(wall + 0.001);
        assert!(board_error(&source).contains("Finite number"));
        assert!(
            layout_em::run(&source, &|| true, &mut |_, _| {})
                .unwrap_err()
                .contains("Finite number")
        );
    }
    let mut legacy = input();
    legacy["settings"]["max_wall_s"] = json!(28800.);
    assert!(board_error(&legacy).contains("3600"));
}

fn decimal_port_input(lo: f64, hi: f64, at: f64, width: f64, kind: &str) -> Value {
    let mut source = board_input();
    source["substrate"]["bounds_mm"] = json!([-0.5, 4.5, 0., 4.]);
    source["polygons"][0]["points_mm"] = json!([[0., lo], [4., lo], [4., hi], [0., hi]]);
    source["polygons"][1]["points_mm"] = json!([[-0.5, 0.], [4.5, 0.], [4.5, 4.], [-0.5, 4.]]);
    for (i, port) in source["ports"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        let x = if kind == "edge_gap" {
            4. * i as f64
        } else {
            0.5 + 3. * i as f64
        };
        port["at_mm"] = json!([x, at]);
        port["width_mm"] = json!(width);
        port["kind"] = json!(kind);
    }
    source["settings"]["air_padding_mm"] = json!(0.5);
    source["settings"]["duration_ns"] = json!(0.1);
    source["settings"]["memory_limit_mb"] = json!(2048);
    source
}

fn assert_snapped_port(source: &Value, lo: f64, hi: f64) {
    for factor in [1., 0.5] {
        let compiled = layout_em::compile(source, factor, &[10e9]).unwrap();
        assert_eq!(&compiled.input, source);
        assert!(compiled.mesh["minimum_cell_mm"].as_f64().unwrap() > 1e-4);
        for case in compiled.native["cases"].as_array().unwrap() {
            let scene = &case["scene"];
            let bounds = &scene["ports"][0]["sheet_bounds_m"];
            assert_eq!(bounds[2], json!(lo * 1e-3));
            assert_eq!(bounds[3], json!(hi * 1e-3));
            let mesh = scene["mesh"]["axes_m"]["y"].as_array().unwrap();
            assert!(mesh.contains(&bounds[2]) && mesh.contains(&bounds[3]));
        }
        two_port::admit(&compiled.native).unwrap();
    }
}

#[test]
fn board_decimal_edge_gap_upper_bound_snaps_to_authored_metal() {
    let source = decimal_port_input(0.8, 1.4, 1.1, 0.6, "edge_gap");
    assert_snapped_port(&source, 0.8, 1.4);
}

#[test]
fn board_decimal_pad_lower_bound_snaps_to_authored_metal() {
    let source = decimal_port_input(1., 1.55, 1.275, 0.55, "pad");
    assert_snapped_port(&source, 1., 1.55);
}

#[test]
fn board_decimal_edge_gap_lower_bound_snaps_to_authored_metal() {
    let source = decimal_port_input(1., 1.55, 1.275, 0.55, "edge_gap");
    assert_snapped_port(&source, 1., 1.55);
}

#[test]
fn board_decimal_mesh_lines_deduplicate_with_legacy_tolerance() {
    let source = decimal_port_input(2.3, 2.9, 2.6, 0.6, "pad");
    assert_snapped_port(&source, 2.3, 2.9);
}

fn decimal_via_input() -> Value {
    let mut source = via_input();
    source["polygons"][1]["points_mm"] =
        json!([[-0.25, -1.], [4.25, -1.], [4.25, 1.5], [-0.25, 1.5]]);
    source["polygons"][2]["points_mm"] = json!([[0.8, 0.8], [1.4, 0.8], [1.4, 1.4], [0.8, 1.4]]);
    source["vias"] = json!([{"id":"flush","at_mm":[1.1,1.1],"size_mm":0.6}]);
    source
}

#[test]
fn board_decimal_via_bounds_snap_to_authored_pad() {
    let source = decimal_via_input();
    let compiled = board_compile(&source);
    let scene = &compiled.native["cases"][0]["scene"];
    let via = scene["conductors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["kind"] == "solid")
        .unwrap();
    assert_eq!(
        via["bounds_m"],
        json!([0.8, 1.4, 0.8, 1.4, 0., 0.5].map(|v| v * 1e-3))
    );
    assert!(compiled.mesh["minimum_cell_mm"].as_f64().unwrap() > 1e-4);
    two_port::construct(&two_port::admit(&compiled.native).unwrap()).unwrap();
}

#[test]
fn board_bounds_refuse_one_millionth_mm_overhangs() {
    let source = decimal_port_input(0.8, 1.4, 1.100001, 0.6, "pad");
    assert!(board_error(&source).contains("signal polygon metal"));
    let mut source = decimal_via_input();
    source["vias"][0]["at_mm"] = json!([1.100001, 1.1]);
    assert!(board_error(&source).contains("Both via ends"));
}

#[test]
fn board_subnanometre_bounds_snap_before_meshing() {
    let source = decimal_port_input(0.8, 1.4, 1.1 + 5e-10, 0.6, "pad");
    assert_snapped_port(&source, 0.8, 1.4);
    let mut source = decimal_via_input();
    source["vias"][0]["at_mm"] = json!([1.1 + 5e-10, 1.1 - 5e-10]);
    let compiled = board_compile(&source);
    assert!(compiled.mesh["minimum_cell_mm"].as_f64().unwrap() > 1e-4);
    two_port::admit(&compiled.native).unwrap();
}

#[test]
fn board_snapping_does_not_accumulate_coverage_tolerance() {
    let mut source = decimal_port_input(0.8, 1.4, 1.1 + 0.9e-9, 0.6 + 1.2e-9, "pad");
    source["polygons"][1]["points_mm"] =
        json!([[-0.5, 0.], [4.5, 0.], [4.5, 1.1], [4.5, 4.], [-0.5, 4.]]);
    assert!(board_error(&source).contains("signal polygon metal"));

    let mut source = decimal_port_input(0.8, 1.4, 1.1, 0.6 + 3e-9, "pad");
    source["polygons"][1]["points_mm"] = json!([
        [-0.5, 0.],
        [4.5, 0.],
        [4.5, 0.8 - 0.8e-9],
        [4.5, 1.4 + 0.8e-9],
        [4.5, 4.],
        [-0.5, 4.]
    ]);
    assert!(board_error(&source).contains("signal polygon metal"));

    let mut source = decimal_via_input();
    source["polygons"][1]["points_mm"] = json!([
        [-0.25, -1.],
        [1.4 + 0.8e-9, -1.],
        [4.25, -1.],
        [4.25, 1.5],
        [-0.25, 1.5]
    ]);
    source["vias"][0]["at_mm"] = json!([1.1 + 0.75e-9, 1.1]);
    source["vias"][0]["size_mm"] = json!(0.6 + 1.5e-9);
    assert!(board_error(&source).contains("Both via ends"));
}

#[test]
fn board_via_short_names_the_via_and_port_at_admission() {
    let mut source = board_input();
    source["vias"] = json!([{"id":"shorting_via","at_mm":[2.,0.],"size_mm":0.2}]);
    let error = board_error(&source);
    assert!(
        error.contains("shorting_via") && error.contains("P1"),
        "{error}"
    );
    assert!(error.contains("ground"), "{error}");
    // A via on a signal-layer polygon without a port stays allowed.
    board_compile(&via_input());
}

fn mesh_lines(compiled: &layout_em::Compiled, axis: &str) -> Vec<f64> {
    compiled.native["cases"][0]["scene"]["mesh"]["axes_m"][axis]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn interior_lines(source: &Value, compiled: &layout_em::Compiled, axis: usize) -> Vec<f64> {
    let bounds = if axis == 2 {
        [0., source["substrate"]["thickness_mm"].as_f64().unwrap()]
    } else {
        [
            source["substrate"]["bounds_mm"][2 * axis].as_f64().unwrap(),
            source["substrate"]["bounds_mm"][2 * axis + 1]
                .as_f64()
                .unwrap(),
        ]
    };
    mesh_lines(compiled, ["x", "y", "z"][axis])
        .into_iter()
        .filter(|x| *x >= bounds[0] * 1e-3 && *x <= bounds[1] * 1e-3)
        .collect()
}

fn sliver_input(sliver: bool) -> Value {
    let mut source = board_input();
    source["settings"]["duration_ns"] = json!(0.1);
    source["settings"]["air_padding_mm"] = json!(0.5);
    source["substrate"]["bounds_mm"] = json!([-0.3, 4.3, -0.9, 0.9]);
    source["polygons"][0]["points_mm"] = json!([[0., -0.3], [4., -0.3], [4., 0.3], [0., 0.3]]);
    let mut ground = vec![[-0.3, -0.9], [4.3, -0.9], [4.3, 0.9], [0.612, 0.9]];
    if sliver {
        ground.push([0.312, 0.9]);
    }
    ground.extend([[0.3, 0.9], [0., 0.9], [-0.3, 0.9]]);
    source["polygons"][1]["points_mm"] = json!(ground);
    for (i, port) in source["ports"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        port["width_mm"] = json!(0.6);
        port["at_mm"] = json!([1. + 2. * i as f64, 0.]);
    }
    source
}

#[test]
fn board_sliver_is_local_graded_and_preserves_every_authored_line() {
    let source = sliver_input(true);
    let base = board_compile(&source);
    let plain = board_compile(&sliver_input(false));
    assert!(base.mesh["cells"].as_u64().unwrap() <= 4 * plain.mesh["cells"].as_u64().unwrap());
    assert_eq!(base.mesh["mesh_rule"], "per-interval-graded/1");
    assert_eq!(base.mesh["minimum_cells_per_feature"], 1);
    assert_eq!(base.mesh["interior_target_cell_mm"], json!(0.5 / 3.));
    let xs = mesh_lines(&base, "x");
    let lo = xs.iter().position(|x| *x == 0.3 * 1e-3).unwrap();
    let hi = xs.iter().position(|x| *x == 0.312 * 1e-3).unwrap();
    assert_eq!(hi - lo, 1, "the 0.012 mm interval is one base cell");
    for factor in [1., 0.5] {
        let compiled = layout_em::compile(&source, factor, &[10e9]).unwrap();
        let mut largest: f64 = 1.;
        let mut smallest = f64::INFINITY;
        let mut biggest: f64 = 0.;
        for axis in 0..3 {
            let lines = interior_lines(&source, &compiled, axis);
            let widths: Vec<_> = lines.windows(2).map(|p| p[1] - p[0]).collect();
            for w in &widths {
                smallest = smallest.min(*w * 1e3);
                biggest = biggest.max(*w * 1e3);
            }
            for pair in widths.windows(2) {
                largest = largest.max(pair[0].max(pair[1]) / pair[0].min(pair[1]));
            }
            assert!(largest <= 1.5 + 1e-12, "{largest}");
            if axis < 2 {
                for poly in source["polygons"].as_array().unwrap() {
                    for point in poly["points_mm"].as_array().unwrap() {
                        assert!(lines.contains(&(point[axis].as_f64().unwrap() * 1e-3)));
                    }
                }
            }
        }
        assert_eq!(
            compiled.mesh["largest_interior_neighbor_ratio"],
            json!(largest)
        );
        assert_eq!(compiled.mesh["minimum_interior_cell_mm"], json!(smallest));
        assert_eq!(compiled.mesh["maximum_interior_cell_mm"], json!(biggest));
        assert_eq!(
            compiled.mesh["minimum_cells_per_feature"],
            if factor == 1. { 1 } else { 2 }
        );
    }
    let mut too_small = source;
    too_small["polygons"][1]["points_mm"][4][0] = json!(0.309);
    assert!(board_error(&too_small).contains("0.01 mm"));
}

#[test]
fn board_half_step_exactly_halves_graded_interior_cells() {
    // Decimal positions exercise preservation beyond dyadic floating-point inputs.
    let source = sliver_input(true);
    let base = board_compile(&source);
    let half = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    for axis in 0..3 {
        let a = interior_lines(&source, &base, axis);
        let b = interior_lines(&source, &half, axis);
        assert_eq!(b.len(), 2 * a.len() - 1);
        for (i, line) in a.iter().enumerate() {
            assert_eq!(*line, b[2 * i]);
        }
        for (i, pair) in a.windows(2).enumerate() {
            assert_eq!(b[2 * i + 1], pair[0] + (pair[1] - pair[0]) / 2.);
        }
    }
}

#[test]
fn board_exterior_starts_from_each_sides_own_end_cell() {
    let source = sliver_input(true);
    for factor in [1., 0.5] {
        let compiled = layout_em::compile(&source, factor, &[10e9]).unwrap();
        let all = mesh_lines(&compiled, "x");
        let interior = interior_lines(&source, &compiled, 0);
        let start = all.iter().position(|x| *x == interior[0]).unwrap();
        let end = start + interior.len() - 1;
        let left = all[start + 1] - all[start];
        let right = all[end] - all[end - 1];
        assert!((left - right).abs() > 1e-6, "exercise unequal end cells");
        let cap = 299792458. / 12e9 / 20. * factor;
        assert!((all[start] - all[start - 1] - (left * 1.3).min(cap)).abs() < 1e-15);
        assert!((all[end + 1] - all[end] - (right * 1.3).min(cap)).abs() < 1e-15);
        assert!(all[start] - all[start - 1] >= left);
        assert!(all[end + 1] - all[end] >= right);
        assert!(compiled.mesh["maximum_cell_mm"].as_f64().unwrap() <= cap * 1e3 * (1. + 1e-12));
    }
}

#[test]
fn board_graded_mesh_is_winding_and_mirror_invariant() {
    let source = sliver_input(true);
    let mut reversed = source.clone();
    for polygon in reversed["polygons"].as_array_mut().unwrap() {
        polygon["points_mm"].as_array_mut().unwrap().reverse();
    }
    let mut mirrored = source.clone();
    for polygon in mirrored["polygons"].as_array_mut().unwrap() {
        for point in polygon["points_mm"].as_array_mut().unwrap() {
            point[0] = json!(-point[0].as_f64().unwrap());
        }
    }
    for port in mirrored["ports"].as_array_mut().unwrap() {
        port["at_mm"][0] = json!(-port["at_mm"][0].as_f64().unwrap());
    }
    mirrored["substrate"]["bounds_mm"][0] = json!(-4.3);
    mirrored["substrate"]["bounds_mm"][1] = json!(0.3);
    for factor in [1., 0.5] {
        let a = layout_em::compile(&source, factor, &[10e9]).unwrap();
        let b = layout_em::compile(&reversed, factor, &[10e9]).unwrap();
        let c = layout_em::compile(&mirrored, factor, &[10e9]).unwrap();
        assert_eq!(a.mesh, b.mesh);
        assert_eq!(a.mesh["cells_xyz"], c.mesh["cells_xyz"]);
        for axis in ["x", "y", "z"] {
            assert_eq!(mesh_lines(&a, axis), mesh_lines(&b, axis));
            let mut reflected = mesh_lines(&a, axis);
            if axis == "x" {
                reflected.reverse();
                reflected.iter_mut().for_each(|x| *x = -*x);
            }
            let actual = mesh_lines(&c, axis);
            assert_eq!(reflected.len(), actual.len());
            assert!(
                reflected
                    .iter()
                    .zip(actual)
                    .all(|(a, b)| (a - b).abs() < 1e-15)
            );
        }
    }
}

#[test]
fn board_resource_caps_are_additive_and_native_admitted() {
    let mut source = board_input();
    source["settings"]["cpu_threads"] = json!(56);
    source["settings"]["memory_limit_mb"] = json!(0);
    let host = board_compile(&source);
    let budget_mb = (host.mesh["resource_resolution"]["host_physical_memory_bytes"]
        .as_u64()
        .unwrap()
        / (1024 * 1024))
        .min(131072);
    source["settings"]["memory_limit_mb"] = json!(budget_mb);
    let compiled = board_compile(&source);
    assert_eq!(compiled.native["settings"]["cpu_threads"], 56);
    assert_eq!(
        compiled.native["settings"]["memory_limit_bytes"],
        budget_mb * 1024 * 1024
    );
    two_port::admit(&compiled.native).unwrap();
    // Both compiler and native admission now accept the host's full CPU count.
    source["settings"]["cpu_threads"] = json!(112);
    source["settings"]["memory_limit_mb"] = json!(0);
    let expanded = board_compile(&source);
    assert_eq!(expanded.native["settings"]["cpu_threads"], 112);
    assert_eq!(
        two_port::admit(&expanded.native)
            .unwrap()
            .settings
            .cpu_threads,
        112
    );
    for (key, allowed, refused) in [("cpu_threads", 16, 56), ("memory_limit_mb", 8192, 65536)] {
        let mut legacy = input();
        legacy["settings"][key] = json!(allowed);
        board_compile(&legacy);
        legacy["settings"][key] = json!(refused);
        assert!(board_error(&legacy).contains("Integer"));
    }
}

#[test]
fn board_has_no_fixed_cell_cap_and_keeps_native_memory_admission() {
    let mut source = axis_budget_input(20., true);
    source["substrate"]["bounds_mm"] = json!([-0.5, 20.5, -5., 5.]);
    source["substrate"]["thickness_mm"] = json!(1.);
    source["polygons"][1]["points_mm"] = json!([[-0.5, -5.], [20.5, -5.], [20.5, 5.], [-0.5, 5.]]);
    source["settings"]["memory_limit_mb"] = json!(0);
    let host = board_compile(&board_input());
    // Large compiler/native admissions require real host memory now. On small
    // CI hosts the deterministic resource tests cover these budget magnitudes.
    if host.mesh["resource_resolution"]["host_physical_memory_bytes"]
        .as_u64()
        .unwrap()
        < 256 * 1024 * 1024 * 1024
    {
        source["settings"]["memory_limit_mb"] = json!(64);
        assert!(
            layout_em::compile(&source, 0.5, &[10e9])
                .err()
                .unwrap()
                .contains("Mesh needs")
        );
        return;
    }
    let admitted = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    assert!(admitted.mesh["cells"].as_u64().unwrap() > 8_000_000);
    assert!(admitted.mesh["cells"].as_u64().unwrap() <= 32_000_000);
    two_port::admit(&admitted.native).unwrap();
    // Compiler's 800 bytes/cell admits this budget, native's 2048 does not.
    let budget_mb = (admitted.mesh["cells"].as_u64().unwrap() * 1000).div_ceil(1024 * 1024);
    source["settings"]["memory_limit_mb"] = json!(budget_mb);
    let compiled = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    assert!(two_port::admit(&compiled.native).is_err());
    source["settings"]["memory_limit_mb"] = json!(0);
    source["substrate"]["thickness_mm"] = json!(2.);
    // This mesh was refused by the former 32M compiler ceiling.
    let large = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    assert!(large.mesh["cells"].as_u64().unwrap() > 32_000_000);
    two_port::admit(&large.native).unwrap();
    source["substrate"]["thickness_mm"] = json!(5.);
    let over_native = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    assert!(over_native.mesh["cells"].as_u64().unwrap() > 64_000_000);
    // The native scene now reaches memory admission above the old 64M ceiling.
    // Deliberately refuse its allocation, so this regression never allocates it.
    two_port::admit(&over_native.native).unwrap();
    let error = metaclaw_harp::scene::ScenePlan::from_request(
        &over_native.native["cases"][0]["scene"],
        None,
        &json!({"host_memory_bytes":34359738368u64,"device_memory_bytes":1}),
    )
    .err()
    .unwrap();
    assert!(
        error.contains("allocation estimate exceeds budget"),
        "{error}"
    );
    source["settings"]["memory_limit_mb"] = json!(64);
    let error = layout_em::compile(&source, 0.5, &[10e9]).err().unwrap();
    assert!(error.contains("Mesh needs"), "{error}");

    let mut legacy = axis_budget_input(20., false);
    legacy["substrate"] = source["substrate"].clone();
    // Each axis fits /1's 512-cell limit, but the product still exceeds 1.5M.
    assert!(board_error(&legacy).contains("Mesh needs"));
}

#[test]
fn board_zero_resources_resolve_and_legacy_zero_stays_refused() {
    let mut source = board_input();
    source["settings"]["memory_limit_mb"] = json!(0);
    source["settings"]["cpu_threads"] = json!(0);
    let compiled = board_compile(&source);
    assert_eq!(compiled.input, source);
    let r = &compiled.mesh["resource_resolution"];
    let physical = r["host_physical_memory_bytes"].as_u64().unwrap();
    let resolved = (physical - physical.div_ceil(10)) / (1024 * 1024);
    assert_eq!(r["memory_limit_mb_resolved"], resolved);
    assert_eq!(
        compiled.native["settings"]["memory_limit_bytes"],
        resolved * 1024 * 1024
    );
    assert_eq!(
        compiled.native["settings"]["cpu_threads"],
        r["host_logical_cpus"]
    );
    assert!(r["host_logical_cpus"].as_u64().unwrap() > 0);
    source["settings"]["memory_limit_mb"] = json!(physical / (1024 * 1024) + 1);
    assert!(board_error(&source).contains("exceeds host physical memory"));
    source["settings"]["memory_limit_mb"] = json!(u64::MAX);
    assert!(board_error(&source).contains("exceeds host physical memory"));
    for key in ["memory_limit_mb", "cpu_threads"] {
        let mut legacy = input();
        legacy["settings"][key] = json!(0);
        assert!(board_error(&legacy).contains("Integer"));
    }
}

// A geometrically similar, low-frequency board keeps the actual native test
// short at the admitted minimum 0.1 ns without changing any numerical gate.
fn small_native_board() -> Value {
    let mut source = board_input();
    for polygon in source["polygons"].as_array_mut().unwrap() {
        for point in polygon["points_mm"].as_array_mut().unwrap() {
            for coordinate in point.as_array_mut().unwrap() {
                *coordinate = json!(coordinate.as_f64().unwrap() * 20.);
            }
        }
    }
    for coordinate in source["substrate"]["bounds_mm"].as_array_mut().unwrap() {
        *coordinate = json!(coordinate.as_f64().unwrap() * 20.);
    }
    source["substrate"]["thickness_mm"] = json!(10.);
    for port in source["ports"].as_array_mut().unwrap() {
        for coordinate in port["at_mm"].as_array_mut().unwrap() {
            *coordinate = json!(coordinate.as_f64().unwrap() * 20.);
        }
        port["width_mm"] = json!(20.);
    }
    source["frequencies_hz"] = json!([0.5e9]);
    source["settings"]["max_cell_mm"] = json!(5.);
    source["settings"]["duration_ns"] = json!(0.1);
    source["settings"]["air_padding_mm"] = json!(10.);
    source["settings"]["pml_cells"] = json!(4);
    source["settings"]["cpu_threads"] = json!(1);
    source
}

#[test]
fn board_small_native_s_is_bit_identical_across_thread_counts() {
    let mut source = small_native_board();
    let one = two_port::run(
        &layout_em::compile(&source, 1., &[0.5e9]).unwrap().native,
        two_port::Control::default(),
    )
    .unwrap();
    source["settings"]["cpu_threads"] = json!(112);
    let many = two_port::run(
        &layout_em::compile(&source, 1., &[0.5e9]).unwrap().native,
        two_port::Control::default(),
    )
    .unwrap();
    assert_eq!(one.threads_used, 1);
    assert!(many.threads_used > 1);
    for (a, b) in one
        .scattering
        .unwrap()
        .s
        .iter()
        .zip(many.scattering.unwrap().s)
    {
        for row in 0..2 {
            for col in 0..2 {
                assert_eq!(a[row][col].re.to_bits(), b[row][col].re.to_bits());
                assert_eq!(a[row][col].im.to_bits(), b[row][col].im.to_bits());
            }
        }
    }
}

#[test]
fn board_parallel_runs_are_optional_host_resolved_and_strictly_typed() {
    let mut source = board_input();
    let automatic = board_compile(&source);
    let resources = &automatic.mesh["resource_resolution"];
    let cpus = resources["host_logical_cpus"].as_u64().unwrap();
    let threads = resources["cpu_threads_resolved"].as_u64().unwrap();
    assert_eq!(resources["parallel_runs_requested"], 0);
    assert_eq!(resources["parallel_runs_resolved"], (cpus / threads).max(1));
    assert_eq!(resources["threads_per_run"], threads);
    for parallel in [0, 1, 4, 100_000] {
        source["settings"]["parallel_runs"] = json!(parallel);
        let compiled = board_compile(&source);
        assert_eq!(compiled.input, source);
        assert_eq!(
            compiled.mesh["resource_resolution"]["parallel_runs_requested"],
            parallel
        );
        assert_eq!(
            compiled.mesh["resource_resolution"]["parallel_runs_resolved"],
            if parallel == 0 {
                (cpus / threads).max(1)
            } else {
                parallel
            },
        );
        two_port::admit(&compiled.native).unwrap();
    }
    for invalid in [json!(-1), json!(1.5), json!(null), json!(true), json!("4")] {
        source["settings"]["parallel_runs"] = invalid;
        assert!(layout_em::compile(&source, 1., &[10e9]).is_err());
    }
    for parallel in [0, 1, 4] {
        let mut legacy = input();
        legacy["settings"]["parallel_runs"] = json!(parallel);
        assert!(board_error(&legacy).contains("Unknown or missing"));
    }
}

#[test]
fn board_empty_lossy_frequency_roster_is_refused_before_dispatch() {
    let mut source = board_input();
    source["substrate"]["loss_tangent"] = json!(0.01);
    source["frequencies_hz"] = json!([]);
    let mut updates = Vec::new();
    let error = layout_em::run(&source, &|| false, &mut |_, f| updates.push(f)).unwrap_err();
    assert!(error.contains("frequenc"), "{error}");
    assert!(updates.is_empty());
}

fn without_native_timing(mut value: Value) -> Value {
    assert!(value.as_object_mut().unwrap().remove("runtime_s").is_some());
    let throughput = value["throughput"].as_object_mut().unwrap();
    assert!(throughput.remove("solve_wall_s").is_some());
    assert!(throughput.remove("cell_updates_per_s").is_some());
    value
}

// The requested input and measured scheduling metadata intentionally differ.
// Assert them separately; retain every scientific field and all other metadata.
fn without_layout_timing_and_scheduling(mut value: Value) -> Value {
    assert!(
        value
            .as_object_mut()
            .unwrap()
            .remove("elapsed_seconds")
            .is_some()
    );
    assert!(
        value["source_input"]["settings"]
            .as_object_mut()
            .unwrap()
            .remove("parallel_runs")
            .is_some()
    );
    for mesh in value["mesh_levels"].as_array_mut().unwrap() {
        let resources = mesh["resource_resolution"].as_object_mut().unwrap();
        for key in ["parallel_runs_requested", "parallel_runs_resolved"] {
            assert!(resources.remove(key).is_some());
        }
    }
    let resources = value["resources"].as_object_mut().unwrap();
    for key in [
        "parallel_runs_requested",
        "parallel_runs_resolved",
        "peak_concurrent_runs",
        "peak_estimated_bytes_in_flight",
    ] {
        assert!(resources.remove(key).is_some());
    }
    for run in resources["native_run_wall_seconds"].as_array_mut().unwrap() {
        assert!(
            run.as_object_mut()
                .unwrap()
                .remove("wall_seconds")
                .is_some()
        );
    }
    for native in value["native_records"].as_array_mut().unwrap() {
        *native = without_native_timing(native.take());
    }
    value
}

fn assert_json_float_bits_equal(a: &Value, b: &Value) {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            assert_eq!(a.as_f64().unwrap().to_bits(), b.as_f64().unwrap().to_bits());
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                assert_json_float_bits_equal(a, b);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len());
            for (key, a) in a {
                assert_json_float_bits_equal(a, &b[key]);
            }
        }
        _ => assert_eq!(a, b),
    }
}

#[test]
fn board_parallel_job_preserves_complete_dataset_and_native_column_results() {
    // Two lossy groups exercise frequency, mesh and excitation concurrency together.
    let mut source = small_native_board();
    // The complete two-group unoptimized run needs a loaded-host allowance,
    // separate from the dedicated one-second deadline test.
    source["settings"]["max_wall_s"] = json!(600.);
    source["substrate"]["loss_tangent"] = json!(0.01);
    source["frequencies_hz"] = json!([0.5e9, 0.6e9]);
    source["settings"]["parallel_runs"] = json!(1);
    let sequential = layout_em::run(&source, &|| false, &mut |_, _| {}).unwrap();
    assert_eq!(sequential["resources"]["parallel_runs_resolved"], 1);
    assert_eq!(sequential["resources"]["peak_concurrent_runs"], 1);
    source["settings"]["parallel_runs"] = json!(4);
    let mut progress = Vec::new();
    let concurrent = layout_em::run(&source, &|| false, &mut |_, f| progress.push(f)).unwrap();
    assert_eq!(concurrent["resources"]["parallel_runs_resolved"], 4);
    let peak = concurrent["resources"]["peak_concurrent_runs"]
        .as_u64()
        .unwrap();
    assert!(
        (2..=4).contains(&peak),
        "expected real overlap, observed {peak}"
    );
    assert_eq!(concurrent["resources"]["threads_per_run"], 1);
    assert!(
        progress
            .iter()
            .all(|f| f.is_finite() && (0.0..=1.0).contains(f))
    );
    assert!(progress.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(progress.last(), Some(&1.));
    assert_eq!(sequential["convergence"], concurrent["convergence"]);
    assert_json_float_bits_equal(&sequential["s"], &concurrent["s"]);
    for dataset in [&sequential, &concurrent] {
        // A new board result is judged by, and names, board limit set /2.
        assert_eq!(dataset["limit_set"], layout_em::BOARD_LIMITS);
        assert!(
            dataset["limit_set"]
                .as_str()
                .unwrap()
                .starts_with("layout-em-board-limits/2:")
        );
        assert_eq!(dataset["convergence"]["mesh_limit"], 0.05);
        assert_eq!(dataset["passivity"]["limit"], 1.001);
        assert_eq!(dataset["mesh_levels"].as_array().unwrap().len(), 6);
        assert_eq!(dataset["native_records"].as_array().unwrap().len(), 6);
        assert!(
            dataset["resources"]["peak_estimated_bytes_in_flight"]
                .as_u64()
                .unwrap()
                <= dataset["resources"]["memory_limit_bytes_resolved"]
                    .as_u64()
                    .unwrap()
        );
        let runs = dataset["resources"]["native_run_wall_seconds"]
            .as_array()
            .unwrap();
        assert_eq!(runs.len(), 12);
        for (i, run) in runs.iter().enumerate() {
            assert_eq!(run["frequency_group_index"], i / 6);
            assert_eq!(
                run["discretization"],
                ["base", "half_step", "boundary"][(i / 2) % 3]
            );
            assert_eq!(run["excitation"], ["P1", "P2"][i % 2]);
            let seconds = run["wall_seconds"].as_f64().unwrap();
            assert!(seconds.is_finite() && seconds > 0.);
        }
        for (i, native) in dataset["native_records"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            assert_eq!(
                native["frequencies_hz"],
                json!([if i < 3 { 0.5e9 } else { 0.6e9 }])
            );
            assert_eq!(native["excitation_ports"], json!(["P1", "P2"]));
        }
    }
    let normalized_sequential = without_layout_timing_and_scheduling(sequential.clone());
    let normalized_concurrent = without_layout_timing_and_scheduling(concurrent.clone());
    assert_eq!(normalized_sequential, normalized_concurrent);
    assert_json_float_bits_equal(&normalized_sequential, &normalized_concurrent);

    // The opt-in excitation split must also reproduce the existing unsplit native API.
    let compiled = layout_em::compile(&source, 1., &[0.5e9]).unwrap();
    let ordinary = two_port::run(&compiled.native, two_port::Control::default())
        .unwrap()
        .to_json();
    assert_eq!(
        without_native_timing(ordinary),
        without_native_timing(sequential["native_records"][0].clone()),
    );
}

#[test]
fn board_parallel_native_cancellation_keeps_callbacks_on_the_caller() {
    use std::cell::Cell;
    let mut source = small_native_board();
    source["settings"]["parallel_runs"] = json!(4);
    source["settings"]["duration_ns"] = json!(10.);
    let cancel = Cell::new(false);
    let mut progress = Vec::new();
    let error = layout_em::run(&source, &|| cancel.get(), &mut |_, f| {
        progress.push(f);
        if f > 0. && f < 1. {
            cancel.set(true);
        }
    })
    .unwrap_err();
    assert!(error.contains("cancelled"), "{error}");
    assert!(cancel.get(), "test must cancel after native progress");
    assert!(progress.windows(2).all(|w| w[0] <= w[1]));
    assert!(progress.last().is_some_and(|f| *f < 1.));
}

#[test]
fn board_parallel_native_deadline_applies_to_the_whole_job() {
    let mut source = small_native_board();
    source["settings"]["parallel_runs"] = json!(4);
    source["settings"]["duration_ns"] = json!(100.);
    source["settings"]["max_wall_s"] = json!(1.);
    let error = layout_em::run(&source, &|| false, &mut |_, _| {}).unwrap_err();
    assert!(error.contains("deadline"), "{error}");
}

#[test]
fn board_device_defaults_to_cpu_and_accepts_only_explicit_cuda_ordinals() {
    let mut source = board_input();
    let original = board_compile(&source);
    assert_eq!(original.native["settings"]["device"], "cpu");
    source["settings"]["device"] = json!("cpu");
    let explicit_cpu = board_compile(&source);
    assert_eq!(original.native, explicit_cpu.native);
    assert_eq!(original.mesh, explicit_cpu.mesh);
    for device in ["cuda", "cuda:0", "cuda:2"] {
        source["settings"]["device"] = json!(device);
        let compiled = board_compile(&source);
        assert_eq!(compiled.native["settings"]["device"], device);
        assert_eq!(compiled.native["settings"]["precision"], "float64");
        assert_eq!(
            compiled.native["settings"]["device_memory_limit_bytes"],
            compiled.native["settings"]["memory_limit_bytes"]
                .as_u64()
                .unwrap()
                .max(4 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            compiled.mesh["resource_resolution"]["parallel_runs_resolved"],
            6
        );
    }
    source["substrate"]["loss_tangent"] = json!(0.01);
    let compiled = board_compile(&source);
    assert_eq!(
        compiled.mesh["resource_resolution"]["parallel_runs_resolved"],
        18
    );
    source["settings"]["parallel_runs"] = json!(2);
    assert_eq!(
        board_compile(&source).mesh["resource_resolution"]["parallel_runs_resolved"],
        2
    );
    for invalid in [
        json!("auto"),
        json!("cuda:"),
        json!("cuda:-1"),
        json!("cuda:1.0"),
        json!("cuda:2147483648"),
        json!(1),
        json!(null),
        json!(true),
    ] {
        source["settings"]["device"] = invalid;
        assert!(board_error(&source).contains("device"));
    }
    for device in ["cpu", "cuda", "cuda:0"] {
        let mut legacy = input();
        legacy["settings"]["device"] = json!(device);
        assert!(board_error(&legacy).contains("Unknown or missing"));
    }
}

#[cfg(not(feature = "canonical-cuda"))]
#[test]
fn board_cuda_request_fails_without_feature_and_never_falls_back() {
    let mut source = small_native_board();
    source["settings"]["device"] = json!("cuda");
    let error = layout_em::run(&source, &|| false, &mut |_, _| {}).unwrap_err();
    assert!(error.contains("canonical-cuda"), "{error}");
}

#[test]
fn board_axis_over_1024_is_admitted_without_propagation() {
    for factor in [1., 0.5] {
        let mut source = axis_budget_input(55., true);
        source["settings"]["memory_limit_mb"] = json!(0);
        source["settings"]["cpu_threads"] = json!(112);
        let compiled = layout_em::compile(&source, factor, &[10e9]).unwrap();
        let cells = compiled.mesh["cells_xyz"][0].as_u64().unwrap();
        assert!((1025..=16384).contains(&cells), "{cells}");
        let admitted = two_port::admit(&compiled.native).unwrap();
        assert_eq!(admitted.cells[0], cells as usize);
        // This error follows axis admission and precedes geometry/allocation.
        let error = metaclaw_harp::scene::ScenePlan::from_request(
            &compiled.native["cases"][0]["scene"],
            None,
            &json!({"host_memory_bytes":34359738368u64,"device_memory_bytes":1}),
        )
        .err()
        .unwrap();
        assert!(
            error.contains("allocation estimate exceeds budget"),
            "{error}"
        );
    }
}

#[test]
fn board_transport_budget_and_extended_horizon_keep_legacy_limits() {
    let mut source = board_input();
    source["settings"]["memory_limit_mb"] = json!(64);
    layout_em::admit_input_bytes(&source, 5 * 1024 * 1024).unwrap();
    assert!(layout_em::admit_input_bytes(&source, 65 * 1024 * 1024).is_err());
    assert!(layout_em::admit_input_bytes(&input(), 5 * 1024 * 1024).is_err());
    source["settings"]["memory_limit_mb"] = json!(0);
    source["settings"]["duration_ns"] = json!(100.);
    source["settings"]["max_cell_mm"] = json!(0.05);
    let compiled = board_compile(&source);
    let admitted = two_port::admit(&compiled.native).unwrap();
    assert!(admitted.steps > 200_000 && admitted.steps <= 2_000_000);
}

#[test]
fn board_scene_rosters_and_transport_pass_the_former_caps() {
    let compiled = board_compile(&board_input());
    let mut scene = compiled.native["cases"][0]["scene"].clone();
    scene["provenance"]["transport_test"] = json!("x".repeat(1024 * 1024));
    let repeated = scene["conductors"][0].clone();
    scene["conductors"] = json!(vec![repeated; 4097]);
    // Reach the identity gate beyond the former transport and conductor caps,
    // without constructing or allocating a large physical problem.
    let error = metaclaw_harp::scene::ScenePlan::from_request(&scene, None, &json!({}))
        .err()
        .unwrap();
    assert!(error.contains("duplicate geometry id"), "{error}");
    scene = compiled.native["cases"][0]["scene"].clone();
    let id = scene["ports"][0]["positive_conductor_ids"][0].clone();
    scene["ports"][0]["positive_conductor_ids"] = json!(vec![id; 65]);
    let error = metaclaw_harp::scene::ScenePlan::from_request(&scene, None, &json!({}))
        .err()
        .unwrap();
    assert!(error.contains("duplicate"), "{error}");
}

fn stored_result(schema: &str, singular_value: f64) -> Value {
    json!({"schema":"metaclaw.layout-em-result/1", "status":"completed",
        "physical_qualified":false, "installed_runtime_admitted":false,
        "dataset":{
            "schema":"metahz.layout-em-dataset/2",
            "source_input":{"schema":schema,"authored_value":1.23456789012345},
            "s":[[[{"re":1.0005,"im":0.125}]]],
            "native_records":[{"retained":"unchanged"}],
            "physical_qualified":false,
            "convergence":{"schema":"metahz.layout-em-convergence/2","passed":false,
                "mesh_max_complex_s_delta":0.02,"mesh_limit":0.,
                "time_window_max_complex_s_delta":0.005,"time_window_limit":0.,
                "boundary_max_complex_s_delta":0.01,"boundary_limit":0.,
                "field_energy_tail_ratio":1e-6,"field_energy_tail_limit":0.,
                "reciprocity_max_complex_s_delta":1e-15,"reciprocity_limit":0.,
                "incident_condition_max":2.,"incident_condition_limit":0.,
                "refinement_factor":0.5,"window_fraction":0.75},
            "passivity":{"passed":false,"max_singular_value":singular_value,"limit":0.},
            "circuit_export_ready":false}})
}

#[test]
fn schema_specific_passivity_verdicts_and_limit_sets() {
    for (schema, value, expected, limit, limit_set) in [
        (
            layout_em::BOARD_INPUT_SCHEMA,
            1.0005,
            true,
            1.001,
            layout_em::BOARD_LIMITS,
        ),
        (
            layout_em::BOARD_INPUT_SCHEMA,
            1.001,
            true,
            1.001,
            layout_em::BOARD_LIMITS,
        ),
        (
            layout_em::BOARD_INPUT_SCHEMA,
            1.002,
            false,
            1.001,
            layout_em::BOARD_LIMITS,
        ),
        (
            layout_em::INPUT_SCHEMA,
            1.0000001,
            false,
            1.0000000001,
            layout_em::LIMITS,
        ),
        (
            layout_em::INPUT_SCHEMA,
            1.,
            true,
            1.0000000001,
            layout_em::LIMITS,
        ),
    ] {
        let original = stored_result(schema, value);
        let updated = layout_em::reevaluate_result(&original).unwrap();
        let d = &updated["dataset"];
        assert_eq!(d["passivity"]["passed"], expected);
        assert_eq!(d["passivity"]["limit"], limit);
        assert_eq!(d["convergence"]["passed"], true);
        assert_eq!(d["circuit_export_ready"], expected);
        assert_eq!(d["limit_set"], limit_set);
        assert_eq!(d["passivity"]["max_singular_value"], value);
        // Only verdict/limit fields may change; preserve all measurements and metadata.
        let mut restored = updated.clone();
        restored["dataset"]
            .as_object_mut()
            .unwrap()
            .remove("limit_set");
        for key in [
            "passed",
            "mesh_limit",
            "time_window_limit",
            "boundary_limit",
            "field_energy_tail_limit",
            "reciprocity_limit",
            "incident_condition_limit",
        ] {
            restored["dataset"]["convergence"][key] =
                original["dataset"]["convergence"][key].clone();
        }
        for key in ["passed", "limit"] {
            restored["dataset"]["passivity"][key] = original["dataset"]["passivity"][key].clone();
        }
        restored["dataset"]["circuit_export_ready"] =
            original["dataset"]["circuit_export_ready"].clone();
        assert_eq!(restored, original);
        assert_eq!(layout_em::reevaluate_result(&updated).unwrap(), updated);
    }
}

#[test]
fn reevaluation_preserves_every_other_gate_for_both_schemas() {
    // Complex-S mesh is the only limit that differs: RFIC /1 inputs keep 0.03,
    // board /2 and /4 inputs use 0.05 (owner, 2026-11-14).
    for (schema, mesh_limit) in [
        (layout_em::INPUT_SCHEMA, 0.03),
        (layout_em::BOARD_INPUT_SCHEMA, 0.05),
        (layout_em::STACK_INPUT_SCHEMA, 0.05),
    ] {
        for (measurement, limit_name, limit) in [
            ("mesh_max_complex_s_delta", "mesh_limit", mesh_limit),
            ("time_window_max_complex_s_delta", "time_window_limit", 0.01),
            ("boundary_max_complex_s_delta", "boundary_limit", 0.02),
            ("field_energy_tail_ratio", "field_energy_tail_limit", 1e-5),
            ("reciprocity_max_complex_s_delta", "reciprocity_limit", 0.01),
            ("incident_condition_max", "incident_condition_limit", 1e8),
        ] {
            let mut original = stored_result(schema, 1.);
            original["dataset"]["convergence"][measurement] = json!(limit);
            let at_limit = layout_em::reevaluate_result(&original).unwrap();
            assert_eq!(at_limit["dataset"]["convergence"][limit_name], limit);
            assert_eq!(at_limit["dataset"]["circuit_export_ready"], true);
            original["dataset"]["convergence"][measurement] = json!(limit * 1.01);
            let above = layout_em::reevaluate_result(&original).unwrap();
            assert_eq!(above["dataset"]["convergence"]["passed"], false);
            assert_eq!(above["dataset"]["passivity"]["passed"], true);
            assert_eq!(above["dataset"]["circuit_export_ready"], false);
        }
    }
}

fn with_mesh(schema: &str, mesh: f64) -> Value {
    let mut result = stored_result(schema, 1.0005);
    result["dataset"]["convergence"]["mesh_max_complex_s_delta"] = json!(mesh);
    result
}

#[test]
fn board_limits_v2_admit_mesh_up_to_0_05_with_every_other_check_passing() {
    for schema in [layout_em::BOARD_INPUT_SCHEMA, layout_em::STACK_INPUT_SCHEMA] {
        // 0.0445 and 0.0376 are the LMX2820 board-line values the owner accepted.
        for (mesh, passed) in [
            (0.0445, true),
            (0.0376, true),
            (0.05, true),
            (0.0501, false),
        ] {
            let original = with_mesh(schema, mesh);
            let updated = layout_em::reevaluate_result(&original).unwrap();
            let d = &updated["dataset"];
            assert_eq!(d["limit_set"], layout_em::BOARD_LIMITS, "{schema} {mesh}");
            assert_eq!(d["convergence"]["mesh_limit"], 0.05);
            assert_eq!(d["convergence"]["mesh_max_complex_s_delta"], mesh);
            assert_eq!(d["convergence"]["passed"], passed, "{schema} {mesh}");
            assert_eq!(d["passivity"]["passed"], true);
            assert_eq!(d["circuit_export_ready"], passed, "{schema} {mesh}");
            assert_eq!(d["s"], original["dataset"]["s"]);
            assert_eq!(d["native_records"], original["dataset"]["native_records"]);
        }
    }
}

#[test]
fn rfic_mesh_limit_stays_0_03() {
    for (mesh, passed) in [(0.03, true), (0.0376, false), (0.0445, false)] {
        let mut original = with_mesh(layout_em::INPUT_SCHEMA, mesh);
        original["dataset"]["passivity"]["max_singular_value"] = json!(1.);
        let updated = layout_em::reevaluate_result(&original).unwrap();
        let d = &updated["dataset"];
        assert_eq!(d["limit_set"], layout_em::LIMITS);
        assert_eq!(d["convergence"]["mesh_limit"], 0.03);
        assert_eq!(d["convergence"]["passed"], passed, "{mesh}");
        assert_eq!(d["circuit_export_ready"], passed, "{mesh}");
    }
}

#[test]
fn board_limits_v2_still_fail_every_other_check() {
    for schema in [layout_em::BOARD_INPUT_SCHEMA, layout_em::STACK_INPUT_SCHEMA] {
        for (measurement, value) in [
            ("time_window_max_complex_s_delta", 0.0101),
            ("boundary_max_complex_s_delta", 0.0201),
            ("field_energy_tail_ratio", 1.01e-5),
            ("reciprocity_max_complex_s_delta", 0.0101),
            ("incident_condition_max", 1.01e8),
        ] {
            let mut original = with_mesh(schema, 0.0445);
            original["dataset"]["convergence"][measurement] = json!(value);
            let updated = layout_em::reevaluate_result(&original).unwrap();
            assert_eq!(
                updated["dataset"]["convergence"]["passed"], false,
                "{measurement}"
            );
            assert_eq!(
                updated["dataset"]["circuit_export_ready"], false,
                "{measurement}"
            );
        }
        let mut active = with_mesh(schema, 0.0445);
        active["dataset"]["passivity"]["max_singular_value"] = json!(1.0011);
        let updated = layout_em::reevaluate_result(&active).unwrap();
        assert_eq!(updated["dataset"]["convergence"]["passed"], true);
        assert_eq!(updated["dataset"]["passivity"]["passed"], false);
        assert_eq!(updated["dataset"]["passivity"]["limit"], 1.001);
        assert_eq!(updated["dataset"]["circuit_export_ready"], false);
    }
}

#[test]
fn board_limit_sets_differ_from_v1_only_in_version_and_mesh() {
    assert!(layout_em::BOARD_LIMITS.starts_with("layout-em-board-limits/2: "));
    assert!(layout_em::BOARD_LIMITS_V1.starts_with("layout-em-board-limits/1: "));
    assert_eq!(
        layout_em::BOARD_LIMITS
            .replacen("layout-em-board-limits/2:", "layout-em-board-limits/1:", 1)
            .replacen("complex-S mesh <=0.05,", "complex-S mesh <=0.03,", 1),
        layout_em::BOARD_LIMITS_V1
    );
    assert!(layout_em::LIMITS.starts_with("layout-em-convergence/2: "));
    assert!(layout_em::LIMITS.contains("complex-S mesh <=0.03,"));
}

#[test]
fn stored_board_v1_record_is_rejudged_under_v2_only_on_explicit_reevaluation() {
    // A record written under /1 keeps its /1 verdict until --reevaluate writes
    // a new result; the new result names /2 and keeps every measurement.
    let mut stored = with_mesh(layout_em::BOARD_INPUT_SCHEMA, 0.0445);
    stored["dataset"]["limit_set"] = json!(layout_em::BOARD_LIMITS_V1);
    for (name, limit) in [
        ("mesh_limit", 0.03),
        ("time_window_limit", 0.01),
        ("boundary_limit", 0.02),
        ("field_energy_tail_limit", 1e-5),
        ("reciprocity_limit", 0.01),
        ("incident_condition_limit", 1e8),
    ] {
        stored["dataset"]["convergence"][name] = json!(limit);
    }
    stored["dataset"]["convergence"]["passed"] = json!(false);
    stored["dataset"]["passivity"]["limit"] = json!(1.001);
    stored["dataset"]["passivity"]["passed"] = json!(true);
    stored["dataset"]["circuit_export_ready"] = json!(false);
    let before = stored.clone();
    let updated = layout_em::reevaluate_result(&stored).unwrap();
    assert_eq!(stored, before);
    let d = &updated["dataset"];
    assert_eq!(d["limit_set"], layout_em::BOARD_LIMITS);
    assert_eq!(d["convergence"]["mesh_limit"], 0.05);
    assert_eq!(d["convergence"]["passed"], true);
    assert_eq!(d["circuit_export_ready"], true);
    let mut restored = updated.clone();
    restored["dataset"]["limit_set"] = before["dataset"]["limit_set"].clone();
    restored["dataset"]["convergence"]["mesh_limit"] = json!(0.03);
    restored["dataset"]["convergence"]["passed"] = json!(false);
    restored["dataset"]["circuit_export_ready"] = json!(false);
    assert_eq!(restored, before);
}

#[test]
fn reevaluation_refuses_incomplete_or_invalid_results() {
    let valid = stored_result(layout_em::BOARD_INPUT_SCHEMA, 1.0005);
    for pointer in [
        "/status",
        "/schema",
        "/dataset/schema",
        "/dataset/source_input/schema",
        "/dataset/convergence/schema",
        "/dataset/convergence/mesh_max_complex_s_delta",
        "/dataset/convergence/time_window_max_complex_s_delta",
        "/dataset/convergence/boundary_max_complex_s_delta",
        "/dataset/convergence/field_energy_tail_ratio",
        "/dataset/convergence/reciprocity_max_complex_s_delta",
        "/dataset/convergence/incident_condition_max",
        "/dataset/passivity/max_singular_value",
        "/dataset/s",
    ] {
        let mut invalid = valid.clone();
        *invalid.pointer_mut(pointer).unwrap() = Value::Null;
        assert!(layout_em::reevaluate_result(&invalid).is_err(), "{pointer}");
    }
    let mut failed = valid.clone();
    failed["status"] = json!("failed");
    assert!(layout_em::reevaluate_result(&failed).is_err());
    assert!(layout_em::reevaluate_result(&valid["dataset"]).is_err());
}

#[test]
fn worker_reevaluates_without_overwriting_inputs_or_existing_outputs() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/board-kit-harp/brief8")
        .join(format!("reevaluate-test-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("stored.json");
    let output = root.join("updated.json");
    let bytes = serde_json::to_vec(&stored_result(layout_em::BOARD_INPUT_SCHEMA, 1.0005)).unwrap();
    std::fs::write(&source, &bytes).unwrap();
    let invoke = |input: &std::path::Path, target: &std::path::Path| {
        std::process::Command::new(env!("CARGO_BIN_EXE_metaclaw-layout-em-worker"))
            .arg("--reevaluate")
            .arg(input)
            .arg(target)
            .output()
            .unwrap()
    };
    assert!(invoke(&source, &output).status.success());
    let updated: Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
    assert_eq!(updated["dataset"]["circuit_export_ready"], true);
    assert_eq!(std::fs::read(&source).unwrap(), bytes);
    let saved = std::fs::read(&output).unwrap();
    assert!(!invoke(&source, &output).status.success());
    assert_eq!(std::fs::read(&output).unwrap(), saved);
    assert!(!invoke(&source, &source).status.success());
    assert_eq!(std::fs::read(&source).unwrap(), bytes);
    std::fs::write(&source, br#"{"status":"failed"}"#).unwrap();
    let refused = root.join("refused.json");
    assert!(!invoke(&source, &refused).status.success());
    assert!(!refused.exists());
    std::fs::remove_dir_all(&root).unwrap();
}

fn field_capture_request() -> Value {
    json!({
        "frames": 8,
        "excitation": {
            "port": "P1", "waveform": "cw", "frequency_hz": 0.5e9,
            "ramp_periods": 0.01, "amplitude": 1., "duration_ns": 0.1
        }
    })
}

#[test]
fn field_capture_is_board_only_and_does_not_change_native_lowering() {
    let mut source = small_native_board();
    let original = layout_em::compile(&source, 1., &[0.5e9]).unwrap();
    source["field_capture"] = field_capture_request();
    let captured = layout_em::compile(&source, 1., &[0.5e9]).unwrap();
    assert_eq!(original.native, captured.native);
    assert_eq!(original.mesh, captured.mesh);
    let mut legacy = input();
    legacy["field_capture"] = field_capture_request();
    assert!(layout_em::compile(&legacy, 1., &[10e9]).is_err());
    assert!(
        layout_em::Compiled::run_with_capture(&legacy, &|| false, &mut |_, _| {})
            .unwrap_err()
            .contains("input/2")
    );
    // The JSON-only API refuses to pretend that it delivered frame files.
    assert!(
        layout_em::run(&source, &|| false, &mut |_, _| {})
            .unwrap_err()
            .contains("run_with_capture")
    );
}

#[test]
fn field_capture_refuses_oversize_before_any_propagation() {
    let mut source = small_native_board();
    source["field_capture"] = field_capture_request();
    source["field_capture"]["max_capture_bytes"] = json!(4);
    let mut calls = 0;
    let error = layout_em::Compiled::run_with_capture(&source, &|| false, &mut |_, _| calls += 1)
        .unwrap_err();
    assert!(error.contains("max_capture_bytes"), "{error}");
    assert_eq!(calls, 0);
}

#[test]
fn field_capture_rejects_invalid_options_during_compile() {
    for edit in 0..7 {
        let mut source = small_native_board();
        source["field_capture"] = field_capture_request();
        match edit {
            0 => source["field_capture"]["component"] = json!("hz"),
            1 => source["field_capture"]["every_steps"] = json!(1),
            2 => source["field_capture"]["plane"] = json!({"axis":"x","height_mm":0.}),
            3 => source["field_capture"]["excitation"]["port"] = json!("P3"),
            4 => source["field_capture"]["excitation"]["waveform"] = json!("gaussian"),
            5 => source["field_capture"]["mesh_level"] = json!("finest"),
            _ => source["field_capture"]["unknown"] = json!(true),
        }
        assert!(
            layout_em::compile(&source, 1., &[0.5e9]).is_err(),
            "edit {edit}"
        );
    }
}

#[test]
fn separate_field_capture_preserves_scattering_convergence_and_passivity_bits() {
    let mut source = small_native_board();
    source["settings"]["parallel_runs"] = json!(1);
    let plain = layout_em::run(&source, &|| false, &mut |_, _| {}).unwrap();
    source["field_capture"] = field_capture_request();
    let mut progress = Vec::new();
    let (captured, frames) =
        layout_em::Compiled::run_with_capture(&source, &|| false, &mut |_, fraction| {
            progress.push(fraction)
        })
        .unwrap();
    for field in ["s", "convergence", "passivity"] {
        assert_json_float_bits_equal(&plain[field], &captured[field]);
    }
    assert_eq!(captured["source_input"], source);
    assert!(captured.get("field_capture").is_none());
    let frames = frames.unwrap();
    assert!(!frames.frames.is_empty());
    assert!(frames.frames.iter().all(|v| v.is_finite()));
    assert!(frames.frames.iter().any(|v| *v != 0.));
    assert!(progress.windows(2).all(|p| p[0] <= p[1]));
    assert_eq!(progress.last(), Some(&1.));
}

#[test]
fn line_mode_is_additive_and_compiles_three_exact_planes_without_a_solve() {
    let mut source = board_input();
    let legacy = board_compile(&source);
    assert!(legacy.native.get("line_mode_probes").is_none());
    source["settings"]["device"] = json!("cuda");
    source["ports"][0]["line_mode"] = json!({"plane_offset_mm":2.,"probe_spacing_mm":0.25});
    let compiled = board_compile(&source);
    let plan = &compiled.native["line_mode_probes"][0];
    assert_eq!(plan["port"], "P1");
    assert_eq!(plan["sign"], 1.);
    assert_eq!(plan["plane_position_mm"], json!([2.5, 0., 0.5]));
    let axes = &compiled.native["cases"][0]["scene"]["mesh"]["axes_m"];
    for position in [0.00225, 0.0025, 0.00275] {
        assert!(
            axes["x"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| (v.as_f64().unwrap() - position).abs() < 1e-12)
        );
    }
    // The probe channels depend on the mesh only. Without canonical-cuda the
    // build refuses a `cuda` request at admission, so this solve-free check
    // names the CPU reference device explicitly (HARP-044) to reach the mesh.
    let mut native = compiled.native.clone();
    if !cfg!(feature = "canonical-cuda") {
        native["settings"]["device"] = json!("cpu");
    }
    let admitted = two_port::admit(&native).unwrap();
    let problem = two_port::construct(&admitted).unwrap();
    let channels = layout_em::mode::channels(&native, &problem.mesh).unwrap();
    assert_eq!(channels.len(), 9);
    assert!(
        channels[..3]
            .iter()
            .all(|row| row.iter().all(|(e, _, w)| *e && *w < 0.))
    );
    assert!(
        channels[3..]
            .iter()
            .all(|row| row.iter().all(|(e, _, _)| !*e))
    );
    assert_eq!(
        compiled.native["cases"][0]["scene"]["ports"],
        legacy.native["cases"][0]["scene"]["ports"]
    );
}

#[test]
fn line_mode_refuses_bad_shape_ambiguous_direction_and_cpu_without_a_solve() {
    for case in 0..6 {
        let mut source = board_input();
        source["settings"]["device"] = json!("cuda");
        source["ports"][0]["line_mode"] = json!({"plane_offset_mm":2.,"probe_spacing_mm":0.25});
        match case {
            0 => source["ports"][0]["line_mode"]["extra"] = json!(true),
            1 => source["ports"][0]["line_mode"]["plane_offset_mm"] = json!(0.2),
            2 => source["ports"][0]["line_mode"]["probe_spacing_mm"] = json!(0.),
            3 => source["ports"][0]["line_mode"]["plane_offset_mm"] = json!(8.),
            4 => source["settings"]["device"] = json!("cpu"),
            _ => source["ports"][0]["at_mm"] = json!([2., 0.]),
        }
        assert!(
            layout_em::compile(&source, 1., &[8e9, 10e9, 12e9]).is_err(),
            "case {case}"
        );
    }
}

#[test]
fn line_mode_dataset_cannot_be_export_ready_after_reassessment() {
    let mut result = stored_result(layout_em::BOARD_INPUT_SCHEMA, 1.);
    result["dataset"]["source_input"]["ports"] =
        json!([{ "line_mode":{"plane_offset_mm":2.,"probe_spacing_mm":0.25}}]);
    let updated = layout_em::reevaluate_result(&result).unwrap();
    assert_eq!(updated["dataset"]["circuit_export_ready"], false);
}

#[test]
fn line_mode_refuses_vias_and_barrels_in_its_uniform_corridor_without_a_solve() {
    let mut source = board_input();
    source["settings"]["device"] = json!("cuda");
    source["ports"][0]["line_mode"] = json!({"plane_offset_mm":2.,"probe_spacing_mm":0.25});
    source["vias"] = json!([{ "id":"tap", "at_mm":[1.5,0.], "size_mm":0.1 }]);
    let error = board_error(&source);
    assert!(
        error.contains("shorts port") || error.contains("Line-mode"),
        "{error}"
    );

    source["schema"] = json!("metahz.layout-em-input/4");
    source["bounds_mm"] = source["substrate"]["bounds_mm"].clone();
    source["stackup"] = json!([
        {"kind":"copper","id":"G"},
        {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"S"},
        {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"T"}
    ]);
    source.as_object_mut().unwrap().remove("substrate");
    source.as_object_mut().unwrap().remove("vias");
    for (i, layer) in ["S", "G"].iter().enumerate() {
        source["polygons"][i]
            .as_object_mut()
            .unwrap()
            .remove("layer");
        source["polygons"][i]["layer_id"] = json!(layer);
    }
    let mut top = source["polygons"][0].clone();
    top["id"] = json!("upper");
    top["layer_id"] = json!("T");
    source["polygons"].as_array_mut().unwrap().push(top);
    for port in source["ports"].as_array_mut().unwrap() {
        port["layer_id"] = json!("S");
        port["reference_layer_id"] = json!("G");
    }
    source["barrels"] =
        json!([{ "id":"tap", "at_mm":[1.5,0.], "size_mm":0.1,"from_layer":"S","to_layer":"T" }]);
    let error = board_error(&source);
    assert!(
        error.contains("Line-mode uniform trace must not contain a barrel"),
        "{error}"
    );
    // A barrel extending above the signal only touches the launch plane; it
    // does not intrude into the lumped gap below, but still breaks the mode.
    source["barrels"][0]["at_mm"] = json!([0.45, 0.]);
    assert!(board_error(&source).contains("Line-mode uniform trace must not contain a barrel"));
}

#[test]
fn line_mode_rejects_a_separate_touching_signal_branch_without_a_solve() {
    let mut source = board_input();
    source["settings"]["device"] = json!("cuda");
    source["ports"][0]["line_mode"] = json!({"plane_offset_mm":2.,"probe_spacing_mm":0.25});
    board_compile(&source);
    source["polygons"].as_array_mut().unwrap().push(json!({
        "id":"branch","layer":"signal","holes_mm":[],
        "points_mm":[[1.,0.5],[2.,0.5],[2.,1.],[1.,1.]]
    }));
    let error = board_error(&source);
    assert!(
        error.contains("Line-mode port needs exactly one straight constant-width"),
        "{error}"
    );
}
