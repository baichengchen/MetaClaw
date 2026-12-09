use metaclaw_harp::{layout_em, two_port};
use serde_json::{Value, json};
#[allow(dead_code)]
#[path = "fixtures/layout_em_h2.rs"]
mod h2;

#[test]
fn stack_three_ports_keep_layer_references_and_positive_unequal_impedances() {
    let mut source = h2::stack(1.);
    for (i, r) in [25., 50., 75.].into_iter().enumerate() {
        source["ports"][i]["reference_ohms"] = json!(r);
    }
    let compiled = layout_em::compile(&source, 1., &h2::frequencies(&source)).unwrap();
    assert_eq!(compiled.native["cases"].as_array().unwrap().len(), 3);
    for (i, r) in [25., 50., 75.].into_iter().enumerate() {
        assert_eq!(
            compiled.native["cases"][i]["scene"]["ports"][0]["reference_ohm"],
            r
        );
        assert_eq!(compiled.input["ports"][i]["reference_layer_id"], "G");
    }
    assert_eq!(
        two_port::construct(&two_port::admit(&compiled.native).unwrap())
            .unwrap()
            .ports
            .len(),
        3
    );
    source["ports"].as_array_mut().unwrap().pop();
    let open = layout_em::compile(&source, 1., &h2::frequencies(&source)).unwrap();
    assert_eq!(open.native["cases"].as_array().unwrap().len(), 2);
    assert_eq!(
        open.native["cases"][0]["scene"]["conductors"],
        compiled.native["cases"][0]["scene"]["conductors"]
    );
}

fn polygon(id: &str, layer: &str, bounds: [f64; 4]) -> Value {
    json!({"id":id,"layer_id":layer,"points_mm":[
        [bounds[0],bounds[2]],[bounds[1],bounds[2]],
        [bounds[1],bounds[3]],[bounds[0],bounds[3]]],"holes_mm":[]})
}

fn settings() -> Value {
    json!({"max_cell_mm":0.25,"duration_ns":3.,"air_padding_mm":0.5,
        "pml_cells":6,"cpu_threads":2,"max_wall_s":120.,"memory_limit_mb":1024})
}

/// The two signal islands meet only through Vsignal; the middle reference
/// plane is explicitly cleared around it. Both terminal polarities are used.
fn transition() -> Value {
    let mut plane = polygon("reference", "G", [-0.5, 4.5, -1.5, 1.5]);
    plane["holes_mm"] = json!([[[1.5, -0.5], [2.5, -0.5], [2.5, 0.5], [1.5, 0.5]]]);
    json!({"schema":"metahz.layout-em-input/4","project_id":"stack_fixture",
        "project_revision":0,"conductor_model":"pec","bounds_mm":[-0.5,4.5,-1.5,1.5],
        "stackup":[{"kind":"copper","id":"B"},
            {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
            {"kind":"copper","id":"G"},
            {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":4.2,"loss_tangent":0.},
            {"kind":"copper","id":"T"}],
        "polygons":[polygon("top","T",[0.,2.3,-0.2,0.2]),plane,
            polygon("bottom","B",[1.7,4.,-0.2,0.2])],
        "barrels":[{"id":"Vsignal","at_mm":[2.,0.],"size_mm":0.2,
            "from_layer":"T","to_layer":"B"}],
        "ports":[{"id":"P1","polygon_id":"top","layer_id":"T","reference_layer_id":"G",
            "at_mm":[0.25,0.],"width_mm":0.4,"axis":"x","reference_ohms":50.,"kind":"pad"},
            {"id":"P2","polygon_id":"bottom","layer_id":"B","reference_layer_id":"G",
            "at_mm":[3.75,0.],"width_mm":0.4,"axis":"x","reference_ohms":50.,"kind":"pad"}],
        "frequencies_hz":[8e9,10e9,12e9],"settings":settings()})
}

fn compile(source: &Value) -> layout_em::Compiled {
    layout_em::compile(source, 1., &[10e9]).unwrap()
}

fn error(source: &Value) -> String {
    match layout_em::compile(source, 1., &[10e9]) {
        Ok(_) => panic!("invalid stack was admitted"),
        Err(message) => message,
    }
}

#[test]
fn base_mesh_only_returns_base_scattering_without_convergence() {
    let mut input = h2::stack(20.);
    input["ports"].as_array_mut().unwrap().pop();
    input["settings"]["base_mesh_only"] = json!(true);
    let result = layout_em::run(&input, &|| false, &mut |_, _| {}).unwrap();
    assert_eq!(result["discretization"], "base_only");
    assert_eq!(result["mesh_levels"].as_array().unwrap().len(), 1);
    assert_eq!(result["native_records"].as_array().unwrap().len(), 1);
    for (s, native) in result["s"][0].as_array().unwrap().iter()
        .zip(result["native_records"][0]["S"][0].as_array().unwrap())
    {
        for (value, pair) in s.as_array().unwrap().iter().zip(native.as_array().unwrap()) {
            assert_eq!(value["re"], pair[0]);
            assert_eq!(value["im"], pair[1]);
        }
    }
    assert_eq!(result["resources"]["native_run_wall_seconds"].as_array().unwrap().len(), 2);
    assert_eq!(result["circuit_export_ready"], false);
    assert!(result.get("convergence").is_none());
    assert!(result["field_energy_tail_ratio"].as_f64().unwrap() >= 0.);
}

#[test]
fn base_mesh_only_refuses_invalid_type_schema_factor_and_interactions() {
    let mut input = planar();
    input["settings"]["base_mesh_only"] = json!("true");
    assert_eq!(error(&input), "base_mesh_only must be a boolean.");
    input["settings"]["base_mesh_only"] = json!(true);
    assert_eq!(error(&as_board(&input)), "Base-only mesh execution requires board layout input /4.");
    assert_eq!(layout_em::compile(&input, 0.5, &[10e9]).err().unwrap(),
               "Base-only mesh execution requires the base mesh factor.");
    input["field_capture"] = json!({});
    assert_eq!(error(&input), "Base-only mesh execution does not support field capture.");
    input.as_object_mut().unwrap().remove("field_capture");
    input["ports"][0]["line_mode"] = json!({});
    assert_eq!(error(&input), "Base-only mesh execution does not support line-mode ports.");
}

#[test]
fn base_mesh_only_absent_keeps_legacy_native_bytes() {
    let original = transition();
    let mut disabled = original.clone();
    disabled["settings"]["base_mesh_only"] = json!(false);
    for factor in [1., 0.5] {
        let old = layout_em::compile(&original, factor, &[10e9]).unwrap();
        let explicit = layout_em::compile(&disabled, factor, &[10e9]).unwrap();
        assert_eq!(serde_json::to_vec(&old.native).unwrap(),
                   serde_json::to_vec(&explicit.native).unwrap());
        assert_eq!(serde_json::to_vec(&old.mesh).unwrap(),
                   serde_json::to_vec(&explicit.mesh).unwrap());
    }
}

#[test]
fn base_mesh_p1_column_matches_full_matrix_first_column() {
    let mut input = h2::stack(20.);
    input["ports"].as_array_mut().unwrap().pop();
    input["settings"]["base_mesh_only"] = json!(true);
    let full = layout_em::run(&input, &|| false, &mut |_, _| {}).unwrap();
    input["settings"]["excitation_ports"] = json!(["P1"]);
    let partial = layout_em::run(&input, &|| false, &mut |_, _| {}).unwrap();
    assert_eq!(partial["schema"], "metahz.layout-em-column/1");
    assert!(partial.get("s").is_none() && partial.get("convergence").is_none());
    assert_eq!(partial["native_records"][0]["excitation_ports"], json!(["P1"]));
    assert_eq!(partial["native_records"][0]["phases"].as_array().unwrap().len(), 1);
    for (column, matrix) in partial["s_column"].as_array().unwrap().iter()
        .zip(full["s"].as_array().unwrap()) {
        for (pair, row) in column.as_array().unwrap().iter().zip(matrix.as_array().unwrap()) {
            let error = (pair[0].as_f64().unwrap() - row[0]["re"].as_f64().unwrap())
                .hypot(pair[1].as_f64().unwrap() - row[0]["im"].as_f64().unwrap());
            assert!(error < 1e-10, "P1 column error {error:e}");
        }
    }
}

#[test]
fn p1_column_refuses_incompatible_excitations_and_terminations() {
    let mut input = planar();
    input["settings"]["excitation_ports"] = json!(["P1"]);
    assert!(error(&input).contains("the base mesh only"));
    input["settings"]["base_mesh_only"] = json!(true);
    input["settings"]["excitation_ports"] = json!(["P2"]);
    assert_eq!(error(&input), "Board excitation_ports must be [\"P1\"].");
    input["settings"]["excitation_ports"] = json!(["P1"]);
    input["ports"][1]["reference_ohms"] = json!(49.);
    assert!(error(&input).contains("two 50-ohm ports"));
}

fn planar() -> Value {
    let mut source = transition();
    source["stackup"] = json!([{"kind":"copper","id":"G"},
        {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"T"}]);
    source["polygons"] = json!([
        polygon("line", "T", [0., 4., -0.5, 0.5]),
        polygon("ground", "G", [-0.25, 4.25, -1., 1.])
    ]);
    source["barrels"] = json!([]);
    for i in 0..2 {
        source["ports"][i]["polygon_id"] = json!("line");
        source["ports"][i]["layer_id"] = json!("T");
        source["ports"][i]["at_mm"] = json!([0.5 + 3. * i as f64, 0.]);
        source["ports"][i]["width_mm"] = json!(1.);
    }
    source
}

fn as_board(source: &Value) -> Value {
    let mut board = source.clone();
    board["schema"] = json!("metahz.layout-em-input/2");
    board["substrate"] = json!({"bounds_mm":board["bounds_mm"],"epsilon_r":2.2,
        "loss_tangent":0.,"thickness_mm":0.5});
    board["vias"] = json!([]);
    let map = board.as_object_mut().unwrap();
    map.remove("bounds_mm");
    map.remove("stackup");
    map.remove("barrels");
    for p in board["polygons"].as_array_mut().unwrap() {
        p["layer"] = json!(if p["layer_id"] == "G" {
            "ground"
        } else {
            "signal"
        });
        p.as_object_mut().unwrap().remove("layer_id");
    }
    for p in board["ports"].as_array_mut().unwrap() {
        p.as_object_mut().unwrap().remove("layer_id");
        p.as_object_mut().unwrap().remove("reference_layer_id");
    }
    board
}

#[test]
fn stack_transition_constructs_two_polarities_and_native_barrel() {
    let source = transition();
    let compiled = compile(&source);
    assert_eq!(compiled.input, source);
    let scene = &compiled.native["cases"][0]["scene"];
    assert_eq!(scene["provenance"]["layout_input_schema"], source["schema"]);
    let solids: Vec<_> = scene["conductors"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == "solid")
        .collect();
    assert_eq!(solids.len(), 1);
    assert_eq!(
        solids[0]["bounds_m"],
        json!([2. - 0.1, 2. + 0.1, -0.1, 0.1, 0., 1.].map(|v| v * 1e-3))
    );
    let upper = &compiled.native["cases"][0]["scene"]["ports"][0];
    let lower = &compiled.native["cases"][1]["scene"]["ports"][0];
    assert_eq!(upper["integration_line_m"][0][2], json!(1e-3));
    assert_eq!(upper["integration_line_m"][1][2], json!(0.5e-3));
    assert_eq!(lower["integration_line_m"][0][2], json!(0.));
    assert_eq!(lower["integration_line_m"][1][2], json!(0.5e-3));
    let admitted = two_port::admit(&compiled.native).unwrap();
    let problem = two_port::construct(&admitted).unwrap();
    assert!(problem.ports.iter().all(|p| !p.indices.is_empty()));
    assert_eq!(compiled.mesh["minimum_antipad_clearance_cells"], json!(1));
    assert_eq!(
        compiled.mesh["barrel_connections"],
        json!([{"id":"Vsignal","connected_layers":["B","T"]}])
    );
}

#[test]
fn stack_single_dielectric_preserves_board_numerical_lowering() {
    for factor in [1., 0.5] {
        let stack = planar();
        let board = as_board(&stack);
        let stack = layout_em::compile(&stack, factor, &[10e9]).unwrap();
        let board = layout_em::compile(&board, factor, &[10e9]).unwrap();
        for i in 0..2 {
            let a = &stack.native["cases"][i];
            let b = &board.native["cases"][i];
            for field in ["conductors", "ports", "mesh", "frequencies_hz", "boundary"] {
                assert_eq!(a["scene"][field], b["scene"][field], "{field}");
            }
            assert_eq!(a["settings"], b["settings"]);
            assert_eq!(a["resource"], b["resource"]);
            let da = &a["scene"]["dielectrics"][0];
            let db = &b["scene"]["dielectrics"][0];
            assert_eq!(da["bounds_m"], db["bounds_m"]);
            assert_eq!(
                a["scene"]["materials"][0]["epsilon_r"],
                b["scene"]["materials"][0]["epsilon_r"]
            );
            assert_eq!(
                a["scene"]["materials"][0]["loss"],
                b["scene"]["materials"][0]["loss"]
            );
        }
        for field in [
            "cells_xyz",
            "cells",
            "minimum_cell_mm",
            "maximum_cell_mm",
            "interior_target_cell_mm",
            "largest_interior_neighbor_ratio",
            "dt_seconds",
            "time_steps",
        ] {
            assert_eq!(stack.mesh[field], board.mesh[field], "{field}");
        }
    }
}

#[test]
fn stack_materials_keep_each_layer_loss_and_exact_interfaces() {
    let mut source = transition();
    source["stackup"][1]["loss_tangent"] = json!(0.01);
    source["stackup"][3]["loss_tangent"] = json!(0.02);
    assert!(layout_em::compile(&source, 1., &[8e9, 10e9]).is_err());
    let compiled = compile(&source);
    let scene = &compiled.native["cases"][0]["scene"];
    let materials = scene["materials"].as_array().unwrap();
    let boxes = scene["dielectrics"].as_array().unwrap();
    assert_eq!(materials.len(), 2);
    assert_eq!(boxes.len(), 2);
    for (i, (er, tangent)) in [(2.2, 0.01), (4.2, 0.02)].into_iter().enumerate() {
        assert_eq!(materials[i]["epsilon_r"], json!(er));
        let expected = 2. * std::f64::consts::PI * 10e9 * 8.8541878128e-12 * er * tangent;
        assert!((materials[i]["loss"]["sigma_s_m"].as_f64().unwrap() - expected).abs() < 1e-12);
        assert_eq!(boxes[i]["bounds_m"][4], json!(i as f64 * 0.5e-3));
        assert_eq!(boxes[i]["bounds_m"][5], json!((i + 1) as f64 * 0.5e-3));
    }
    let z = scene["mesh"]["axes_m"]["z"].as_array().unwrap();
    for interface in [0., 0.5e-3, 1e-3] {
        assert!(z.iter().any(|v| v.as_f64() == Some(interface)));
    }
    let reports = compiled.mesh["layer_cells"].as_array().unwrap();
    assert_eq!(reports.len(), 2);
    for (i, pair) in [("B", "G"), ("G", "T")].into_iter().enumerate() {
        let lo = i as f64 * 0.5e-3;
        let hi = (i + 1) as f64 * 0.5e-3;
        let expected = z
            .iter()
            .filter(|v| (lo..=hi).contains(&v.as_f64().unwrap()))
            .count()
            - 1;
        assert_eq!(reports[i]["from_layer"], json!(pair.0));
        assert_eq!(reports[i]["to_layer"], json!(pair.1));
        assert_eq!(reports[i]["cells_z"], json!(expected));
    }
}

#[test]
fn stack_refinement_preserves_all_interface_and_aperture_coordinates() {
    let source = transition();
    let coarse = compile(&source);
    let fine = layout_em::compile(&source, 0.5, &[10e9]).unwrap();
    for i in 0..2 {
        assert_eq!(
            coarse.native["cases"][i]["scene"]["ports"],
            fine.native["cases"][i]["scene"]["ports"]
        );
    }
    for axis in ["x", "y", "z"] {
        let a = coarse.native["cases"][0]["scene"]["mesh"]["axes_m"][axis]
            .as_array()
            .unwrap();
        let b = fine.native["cases"][0]["scene"]["mesh"]["axes_m"][axis]
            .as_array()
            .unwrap();
        // Use the compiler's authored-mm-to-m arithmetic, rather than decimal
        // metre literals that can differ by one bit and exclude the endpoint.
        let (lo_mm, hi_mm) = match axis {
            "x" => (-0.5, 4.5),
            "y" => (-1.5, 1.5),
            _ => (0., 1.),
        };
        let lo = lo_mm * 1e-3;
        let hi = hi_mm * 1e-3;
        let a_lo = a.iter().position(|v| v.as_f64() == Some(lo)).unwrap();
        let a_hi = a.iter().position(|v| v.as_f64() == Some(hi)).unwrap();
        let b_lo = b.iter().position(|v| v.as_f64() == Some(lo)).unwrap();
        let b_hi = b.iter().position(|v| v.as_f64() == Some(hi)).unwrap();
        let a = &a[a_lo..=a_hi];
        let b = &b[b_lo..=b_hi];
        assert_eq!(b.len() - 1, 2 * (a.len() - 1), "{axis}");
        assert!(a.iter().all(|v| b.contains(v)), "{axis}");
    }
}

#[test]
fn stack_closed_antipad_names_barrel_and_port_short() {
    let mut source = transition();
    source["polygons"][1]["holes_mm"] = json!([]);
    let message = error(&source);
    assert!(message.contains("Vsignal"), "{message}");
    assert!(
        message.contains("P1") || message.contains("P2"),
        "{message}"
    );
    assert!(message.to_lowercase().contains("short"), "{message}");
}

#[test]
fn stack_partial_antipad_touch_names_crossed_layer() {
    let mut source = transition();
    source["polygons"][1]["holes_mm"] = json!([[[2., -0.5], [2.5, -0.5], [2.5, 0.5], [2., 0.5]]]);
    let message = error(&source);
    assert!(
        message.contains("Vsignal") && message.contains("G"),
        "{message}"
    );
}

#[test]
fn stack_zero_clearance_hole_refuses() {
    let mut source = transition();
    source["polygons"][1]["holes_mm"] = json!([[[1.9, -0.1], [2.1, -0.1], [2.1, 0.1], [1.9, 0.1]]]);
    let message = error(&source);
    assert!(
        message.contains("Vsignal") && message.contains("G"),
        "{message}"
    );
}

#[test]
fn stack_indirect_reference_short_is_not_limited_to_port_owner_polygon() {
    let mut source = transition();
    source["barrels"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id":"Vshort",
        "at_mm":[3.,0.],"size_mm":0.2,"from_layer":"B","to_layer":"G"}));
    let message = error(&source);
    assert!(message.to_lowercase().contains("short"), "{message}");
    assert!(
        message.contains("P1") || message.contains("P2"),
        "{message}"
    );
    assert!(
        message.contains("Vsignal") || message.contains("Vshort"),
        "{message}"
    );
}

#[test]
fn stack_full_intermediate_landing_is_a_real_connection() {
    let mut source = transition();
    source["stackup"] = json!([{"kind":"copper","id":"G"},
        {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"B"},
        {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"M"},
        {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"T"}]);
    source["polygons"][1]["holes_mm"] = json!([]);
    source["polygons"].as_array_mut().unwrap().push(polygon(
        "middle_land",
        "M",
        [1.8, 2.2, -0.2, 0.2],
    ));
    let compiled = compile(&source);
    assert_eq!(
        compiled.mesh["barrel_connections"],
        json!([{"id":"Vsignal","connected_layers":["B","M","T"]}])
    );
    two_port::construct(&two_port::admit(&compiled.native).unwrap()).unwrap();
}

#[test]
fn stack_empty_crossed_layer_still_requires_an_authored_antipad() {
    let mut source = transition();
    source["stackup"] = json!([{"kind":"copper","id":"B"},
        {"kind":"dielectric","thickness_mm":0.25,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"M"},
        {"kind":"dielectric","thickness_mm":0.25,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"G"},
        {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":4.2,"loss_tangent":0.},
        {"kind":"copper","id":"T"}]);
    let message = error(&source);
    assert!(
        message.contains("Vsignal") && message.contains("M") && message.contains("antipad"),
        "{message}"
    );
}

#[test]
fn stack_barrel_ends_require_entire_metal_footprint() {
    for at in [[2.25, 0.], [2., 0.15], [0.5, 0.]] {
        let mut source = transition();
        source["barrels"][0]["at_mm"] = json!(at);
        let message = error(&source);
        assert!(message.contains("Vsignal"), "{message}");
    }
}

#[test]
fn stack_ports_can_cross_empty_interfaces_but_never_intervening_metal() {
    let mut source = planar();
    source["stackup"] = json!([{"kind":"copper","id":"G"},
        {"kind":"dielectric","thickness_mm":0.25,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"M"},
        {"kind":"dielectric","thickness_mm":0.25,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"T"}]);
    let compiled = compile(&source);
    two_port::construct(&two_port::admit(&compiled.native).unwrap()).unwrap();
    source["polygons"].as_array_mut().unwrap().push(polygon(
        "obstruction",
        "M",
        [0.25, 0.75, -0.5, 0.5],
    ));
    let message = error(&source);
    assert!(message.contains("P1") && message.contains("M"), "{message}");
}

#[test]
fn stack_reversing_barrel_layer_order_preserves_native_geometry() {
    let source = transition();
    let a = compile(&source);
    let mut reversed = source;
    reversed["barrels"][0]["from_layer"] = json!("B");
    reversed["barrels"][0]["to_layer"] = json!("T");
    let b = compile(&reversed);
    assert_eq!(a.native, b.native);
    assert_eq!(a.mesh, b.mesh);
}

#[test]
fn stack_rejects_invalid_structure_unknown_layers_and_ambiguous_fields() {
    for case in 0..15 {
        let mut source = transition();
        match case {
            0 => source["unknown"] = json!(true),
            1 => {
                source.as_object_mut().unwrap().remove("barrels");
            }
            2 => source["stackup"][2]["id"] = json!("B"),
            3 => source["stackup"][0]["kind"] = json!("dielectric"),
            4 => source["stackup"][1]["thickness_mm"] = json!(0.),
            5 => source["stackup"][1]["epsilon_r"] = json!(0.5),
            6 => source["stackup"][3]["loss_tangent"] = json!(-0.01),
            7 => source["polygons"][0]["layer_id"] = json!("missing"),
            8 => source["ports"][0]["layer_id"] = json!("B"),
            9 => source["ports"][0]["reference_layer_id"] = json!("T"),
            10 => source["barrels"][0]["from_layer"] = json!("missing"),
            11 => source["barrels"][0]["to_layer"] = json!("T"),
            12 => source["barrels"][0]["size_mm"] = json!(0.),
            13 => source["polygons"][0]["layer"] = json!("signal"),
            _ => {
                source["ports"].as_array_mut().unwrap().pop();
            }
        }
        assert!(!error(&source).is_empty(), "case {case}");
    }
}

#[test]
fn stack_thinnest_port_dielectric_controls_target_step() {
    let mut source = transition();
    source["stackup"][1]["thickness_mm"] = json!(0.15);
    source["settings"]["max_cell_mm"] = json!(1.);
    let compiled = compile(&source);
    assert!((compiled.mesh["interior_target_cell_mm"].as_f64().unwrap() - 0.05).abs() < 1e-14);
}

fn capture_request() -> Value {
    json!({"frames":3,"excitation":{"port":"P1","waveform":"cw",
        "frequency_hz":10e9,"ramp_periods":0.01,"amplitude":1.,"duration_ns":0.1}})
}

#[test]
fn stack_capture_compiles_and_preflights_without_changing_scattering() {
    let mut source = transition();
    let original = compile(&source);
    source["field_capture"] = capture_request();
    let captured = compile(&source);
    assert_eq!(original.native, captured.native);
    assert_eq!(original.mesh, captured.mesh);
    let spec = two_port::capture::CaptureSpec::from_json(&source["field_capture"], 0.5).unwrap();
    let plan = two_port::capture::preflight(&captured.native, &spec).unwrap();
    assert_eq!(plan.header()["requested_z_mm"], json!(0.5));
    assert_eq!(plan.header()["excitation"]["port"], json!("P1"));
    let mut calls = 0;
    let message = layout_em::Compiled::run_with_capture(&source, &|| true, &mut |_, _| calls += 1)
        .unwrap_err();
    assert!(
        message.contains("cancelled before native propagation"),
        "{message}"
    );
    assert_eq!(calls, 0);
    source["field_capture"]["max_capture_bytes"] = json!(4);
    let message = layout_em::Compiled::run_with_capture(&source, &|| false, &mut |_, _| calls += 1)
        .unwrap_err();
    assert!(message.contains("max_capture_bytes"), "{message}");
    assert_eq!(calls, 0);
}

#[test]
fn stack_capture_and_scattering_detect_loss_in_later_dielectric() {
    let mut source = transition();
    source["stackup"][3]["loss_tangent"] = json!(0.01);
    // A multi-frequency compiler request must fail, while run prepares separate
    // harmonic groups and reaches cancellation without dispatching a solver.
    assert!(layout_em::compile(&source, 1., &[8e9, 10e9, 12e9]).is_err());
    let mut calls = 0;
    let message = layout_em::run(&source, &|| true, &mut |_, _| calls += 1).unwrap_err();
    assert!(
        message.contains("cancelled before native propagation"),
        "{message}"
    );
    assert_eq!(calls, 0);
    source["field_capture"] = capture_request();
    source["field_capture"]["excitation"]["frequency_hz"] = json!(9e9);
    let message = layout_em::Compiled::run_with_capture(&source, &|| false, &mut |_, _| calls += 1)
        .unwrap_err();
    assert!(
        message.contains("Lossy field capture frequency must be in frequencies_hz"),
        "{message}"
    );
    assert_eq!(calls, 0);
    source["field_capture"]["excitation"]["frequency_hz"] = json!(10e9);
    let message = layout_em::Compiled::run_with_capture(&source, &|| true, &mut |_, _| calls += 1)
        .unwrap_err();
    assert!(
        message.contains("cancelled before native propagation"),
        "{message}"
    );
}

#[test]
fn stack_capture_rejects_invalid_options_during_compile() {
    for case in 0..6 {
        let mut source = transition();
        source["field_capture"] = capture_request();
        match case {
            0 => source["field_capture"]["component"] = json!("hz"),
            1 => source["field_capture"]["every_steps"] = json!(1),
            2 => source["field_capture"]["plane"] = json!({"axis":"x","height_mm":0.}),
            3 => source["field_capture"]["excitation"]["port"] = json!("P3"),
            4 => source["field_capture"]["mesh_level"] = json!("finest"),
            _ => source["field_capture"]["unknown"] = json!(true),
        }
        assert!(!error(&source).is_empty(), "case {case}");
    }
}

#[test]
fn stack_reevaluation_uses_board_limits_without_changing_measurements() {
    for (sigma, passive) in [(1.0005, true), (1.001, true), (1.00101, false)] {
        let original = json!({"schema":"metaclaw.layout-em-result/1","status":"completed",
            "physical_qualified":false,"installed_runtime_admitted":false,
            "dataset":{"schema":"metahz.layout-em-dataset/2","source_input":transition(),
                "s":[[[{"re":0.1,"im":0.2},{"re":0.8,"im":-0.1}],
                       [{"re":0.8,"im":-0.1},{"re":0.05,"im":0.1}]]],
                "native_records":[{"retained":"unchanged"}],"physical_qualified":false,
                "convergence":{"schema":"metahz.layout-em-convergence/2","passed":false,
                    "mesh_max_complex_s_delta":0.02,"mesh_limit":0.,
                    "time_window_max_complex_s_delta":0.005,"time_window_limit":0.,
                    "boundary_max_complex_s_delta":0.01,"boundary_limit":0.,
                    "field_energy_tail_ratio":1e-6,"field_energy_tail_limit":0.,
                    "reciprocity_max_complex_s_delta":1e-15,"reciprocity_limit":0.,
                    "incident_condition_max":2.,"incident_condition_limit":0.,
                    "refinement_factor":0.5,"window_fraction":0.75},
                "passivity":{"passed":false,"max_singular_value":sigma,"limit":0.},
                "circuit_export_ready":false}});
        let updated = layout_em::reevaluate_result(&original).unwrap();
        assert_eq!(
            updated["dataset"]["limit_set"],
            json!(layout_em::BOARD_LIMITS)
        );
        assert_eq!(updated["dataset"]["passivity"]["limit"], json!(1.001));
        assert_eq!(updated["dataset"]["convergence"]["mesh_limit"], json!(0.05));
        assert_eq!(updated["dataset"]["passivity"]["passed"], json!(passive));
        assert_eq!(updated["dataset"]["convergence"]["passed"], json!(true));
        assert_eq!(updated["dataset"]["circuit_export_ready"], json!(passive));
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
        restored["dataset"]["circuit_export_ready"] = json!(false);
        assert_eq!(restored, original);
        assert_eq!(layout_em::reevaluate_result(&updated).unwrap(), updated);
    }
}

#[test]
fn stack_distinct_material_limit_does_not_impose_a_copper_layer_limit() {
    let mut source = planar();
    source["bounds_mm"] = json!([-0.1, 0.4, -0.1, 0.4]);
    source["polygons"] = json!([
        polygon("line", "T", [0., 0.3, 0., 0.1]),
        polygon("ground", "G", [0., 0.3, 0., 0.3])
    ]);
    for i in 0..2 {
        source["ports"][i]["at_mm"] = json!([0.05 + i as f64 * 0.2, 0.05]);
        source["ports"][i]["width_mm"] = json!(0.1);
    }
    source["settings"]["memory_limit_mb"] = json!(4096);
    source["settings"]["duration_ns"] = json!(0.1);
    let mut rows = vec![json!({"kind":"copper","id":"G"})];
    for i in 0..65 {
        rows.push(
            json!({"kind":"dielectric","thickness_mm":0.05,"epsilon_r":2.2,"loss_tangent":0.}),
        );
        rows.push(
            json!({"kind":"copper","id":if i == 64 {"T".to_string()} else {format!("M{i}")}}),
        );
    }
    source["stackup"] = json!(rows);
    let compiled = compile(&source);
    assert_eq!(compiled.mesh["layer_cells"].as_array().unwrap().len(), 65);
    assert_eq!(
        compiled.native["cases"][0]["scene"]["materials"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        compiled.native["cases"][0]["scene"]["dielectrics"]
            .as_array()
            .unwrap()
            .len(),
        65
    );
    for i in 0..65 {
        source["stackup"][2 * i + 1]["epsilon_r"] = json!(2. + i as f64 * 0.01);
    }
    assert_eq!(
        error(&source),
        "Native stack supports at most 64 distinct dielectric materials"
    );
}

#[test]
fn stack_short_graph_respects_native_coordinate_merge_tolerance() {
    let mut source = planar();
    source["polygons"][0] = polygon("line", "T", [0., 2., -0.5, 0.5]);
    source["polygons"].as_array_mut().unwrap().push(polygon(
        "continuation",
        "T",
        [2. + 0.5e-9, 4., -0.5, 0.5],
    ));
    source["ports"][1]["polygon_id"] = json!("continuation");
    source["barrels"] = json!([{"id":"Vmerged","at_mm":[3.,0.],"size_mm":0.2,
        "from_layer":"T","to_layer":"G"}]);
    let message = error(&source);
    assert!(
        message.contains("Vmerged") && message.contains("P1") && message.contains("short"),
        "{message}"
    );
}

#[test]
fn stack_barrel_may_leave_port_metal_away_from_port_dielectric() {
    let mut source = planar();
    source["stackup"] = json!([{"kind":"copper","id":"G"},
        {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"M"},
        {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"T"}]);
    source["polygons"][0]["layer_id"] = json!("M");
    source["polygons"].as_array_mut().unwrap().push(polygon(
        "upper_floating_pad",
        "T",
        [0.3, 0.7, -0.3, 0.3],
    ));
    for i in 0..2 {
        source["ports"][i]["layer_id"] = json!("M");
    }
    source["barrels"] = json!([{"id":"Voutward","at_mm":[0.5,0.],"size_mm":0.2,
        "from_layer":"M","to_layer":"T"}]);
    let compiled = compile(&source);
    assert_eq!(
        compiled.mesh["barrel_connections"],
        json!([{"id":"Voutward","connected_layers":["M","T"]}])
    );
    let scene = &compiled.native["cases"][0]["scene"];
    assert_eq!(scene["ports"][0]["sheet_bounds_m"][5], json!(0.5e-3));
    let barrel = scene["conductors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|conductor| conductor["kind"] == "solid")
        .unwrap();
    assert_eq!(barrel["bounds_m"][4], json!(0.5e-3));
    assert_eq!(barrel["bounds_m"][5], json!(1e-3));
    two_port::construct(&two_port::admit(&compiled.native).unwrap()).unwrap();

    // Moving the far end through the aperture to the reference is still a
    // refused intrusion/short, even though the outward endpoint was legal.
    source["barrels"][0]["to_layer"] = json!("G");
    let message = error(&source);
    assert!(
        message.contains("Voutward") && message.contains("P1"),
        "{message}"
    );
    assert!(
        message.contains("short") || message.contains("aperture"),
        "{message}"
    );
}
