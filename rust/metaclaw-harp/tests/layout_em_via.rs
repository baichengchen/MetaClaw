//! Admission and lowering only; these tests do not execute a field solve.
use metaclaw_harp::layout_em;
use serde_json::{Value, json};

fn a3_candidate() -> Value {
    serde_json::from_str::<Value>(include_str!("fixtures/via_gate_repair/a3-candidate-24ns.json"))
        .unwrap()["input"]
        .clone()
}

#[test]
fn face_clock_key_absent_is_byte_identical() {
    // Existing frozen /4 request from before the certified clock.
    reference_native_unchanged_by_a5();

    let mut input = a3_candidate();
    input["settings"]["base_mesh_only"] = json!(true);
    let legacy = compile(&input, 1.);
    input["settings"]["face_clock"] = json!("certified");
    let mut certified = compile(&input, 1.);
    for (case, original) in certified.native["cases"].as_array_mut().unwrap().iter_mut()
        .zip(legacy.native["cases"].as_array().unwrap())
    {
        case["scene"]["edge_overrides"].as_object_mut().unwrap().remove("face_clock");
        case["resource"] = original["resource"].clone();
    }
    assert_eq!(
        serde_json::to_vec(&certified.native).unwrap(),
        serde_json::to_vec(&legacy.native).unwrap(),
    );
    assert!(legacy.mesh.get("omega_cert_dt").is_none());
    for key in ["dt_seconds", "time_steps", "face_override_dt_scale"] {
        certified.mesh[key] = legacy.mesh[key].clone();
    }
    certified.mesh.as_object_mut().unwrap().remove("omega_cert_dt");
    assert_eq!(
        serde_json::to_vec(&certified.mesh).unwrap(),
        serde_json::to_vec(&legacy.mesh).unwrap(),
    );
}

#[test]
fn face_clock_certified_dt_is_at_least_legacy_on_round_barrel() {
    use metaclaw_harp::two_port;

    let mut input = a3_candidate();
    input["settings"]["base_mesh_only"] = json!(true);
    let legacy = compile(&input, 1.);
    input["settings"]["face_clock"] = json!("certified");
    let mut certified = compile(&input, 1.);
    let dt = certified.mesh["dt_seconds"].as_f64().unwrap();
    assert!(dt >= legacy.mesh["dt_seconds"].as_f64().unwrap());
    let admitted = two_port::admit(&certified.native).unwrap();
    let problem = two_port::construct(&admitted).unwrap();
    let bound = metaclaw_harp::edge_hodge::omega_max(&problem.mesh).unwrap();
    assert_eq!(problem.dt, dt);
    assert_eq!(certified.mesh["omega_cert_dt"], json!(bound * dt));
    assert!(bound * dt <= 1.8);

    // Below Cartesian CFL but above the certificate. The scene planner's
    // capped dt must never stand in for the actual native resource clock.
    let unsafe_dt = problem.mesh.cfl_limit() * 0.99;
    assert!(bound * unsafe_dt > 1.8);
    for case in certified.native["cases"].as_array_mut().unwrap() {
        case["resource"]["dt_seconds"] = json!(unsafe_dt);
    }
    let tampered = two_port::admit(&certified.native).unwrap();
    assert_eq!(
        two_port::construct(&tampered).err().unwrap().message(),
        "edge_overrides: requested clock exceeds the certified curl bound"
    );
}

#[test]
fn face_clock_refuses_unknown_values_and_other_board_schemas() {
    for value in [json!("legacy"), Value::Null, json!(true)] {
        let mut input = a3_candidate();
        input["settings"]["face_clock"] = value;
        assert_eq!(error(&input), "settings.face_clock must be certified");
    }
    let mut input = board();
    input["settings"]["face_clock"] = json!("certified");
    assert!(error(&input).contains("Unknown or missing"));
}

fn a5_candidate_mesh(factor: f64) -> &'static layout_em::Compiled {
    use std::sync::OnceLock;
    static BASE: OnceLock<layout_em::Compiled> = OnceLock::new();
    static HALF: OnceLock<layout_em::Compiled> = OnceLock::new();
    match factor {
        1. => BASE.get_or_init(|| compile(&a3_candidate(), 1.)),
        0.5 => HALF.get_or_init(|| compile(&a3_candidate(), 0.5)),
        _ => unreachable!(),
    }
}

#[test]
fn a5_candidate_axes_have_band_lattice() {
    let input = a3_candidate();
    let local = 0.0375;
    let band_half = 0.15 / (2. * 0.590_170_299_508_048_1) - 0.1 * local;
    let off_band_half = 0.9 * 0.15 / (2. * 0.590_170_299_508_048_1);
    let compiled = a5_candidate_mesh(1.);
    let axes = &compiled.native["cases"][0]["scene"]["mesh"]["axes_m"];
    for (index, key) in ["x", "y"].into_iter().enumerate() {
        let axis: Vec<_> = axes[key].as_array().unwrap().iter()
            .map(|node| node.as_f64().unwrap() * 1000.).collect();
        let has_line = |line: f64| axis.iter().any(|node| (node - line).abs() <= 1e-9);
        for line in [-0.6, -0.375, -band_half, 0., band_half, 0.375, 0.6] {
            assert!(has_line(line), "{key} missing {line}");
        }
        for barrel in input["barrels"].as_array().unwrap() {
            let center = barrel["at_mm"][index].as_f64().unwrap();
            let half = if center.abs() <= 0.6 { band_half } else { off_band_half };
            assert!(has_line(center - half) && has_line(center + half), "{}", barrel["id"]);
        }
        for pair in axis.windows(2) {
            if pair[0] >= -0.6 - 1e-12 && pair[1] <= 0.6 + 1e-12 {
                assert!(pair[1] - pair[0] <= local + 1e-12, "{key} {pair:?}");
            }
        }
    }
    assert!(compiled.mesh["largest_interior_neighbor_ratio"].as_f64().unwrap() <= 1.5 + 1e-12);
}
#[test]
fn centred_rectangle_on_band_lines() {
    let input = a3_candidate();
    // Frozen independent discrete weights from diag_a5/beta.py.
    for (factor, expected, shell) in [
        (1., [1.066523854020549, 1.115476140962553, 1.3130597617555093, 1.1165953299034892], 1.),
        (0.5, [1.2584643366749384, 1.4536089075324508, 1.5, 1.4521514450410027], 1.3527830984801192),
    ] {
        let compiled = a5_candidate_mesh(factor);
        let barrels = input["barrels"].as_array().unwrap();
        let models = compiled.mesh["via_models"].as_array().unwrap();
        assert_eq!(models.len(), 9);
        for (barrel, row) in barrels.iter().zip(models) {
            for axis in 0..2 {
                let rect = &row["node_rectangle_mm"];
                let center = (rect[2 * axis].as_f64().unwrap() + rect[2 * axis + 1].as_f64().unwrap()) / 2.;
                assert!((center - barrel["at_mm"][axis].as_f64().unwrap()).abs() <= 1e-9);
            }
            assert_eq!(row["shrink_grow_steps"], 0);
            let id = barrel["id"].as_str().unwrap();
            let class = match id {
                "signal" => 0,
                "g_ring_0" | "g_ring_4" => 1,
                "g1" | "g0" => 3,
                _ => 2,
            };
            let actual = row["ring_weight"].as_f64().unwrap();
            assert!((actual / expected[class] - 1.).abs() <= 1e-6, "{id}: {actual} vs {}", expected[class]);
            if class == 2 && factor == 0.5 {
                let actual_shell = row["second_shell_weight"].as_f64().unwrap();
                assert!((actual_shell / shell - 1.).abs() <= 1e-6, "{id} shell {actual_shell}");
            } else {
                assert!(row.get("second_shell_weight").is_none(), "{id}");
            }
        }
    }
}
#[test]
fn a5_candidate_overrides_are_point_symmetric() {
    use std::collections::BTreeMap;

    for factor in [1., 0.5] {
        let compiled = a5_candidate_mesh(factor);
        let scene = &compiled.native["cases"][0]["scene"];
        let axes = &scene["mesh"]["axes_m"];
        let axes = ["x", "y", "z"].map(|key| {
            axes[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() * 1000.).collect::<Vec<_>>()
        });
        for (axis, total) in [(0, 0.), (2, 2.)] {
            assert!(axes[axis].iter().zip(axes[axis].iter().rev()).all(|(lo, hi)| {
                (lo + hi - total).abs() <= 1e-12
            }), "axis {axis}, factor {factor}");
        }
        let overrides = &scene["edge_overrides"];
        for (indices, scales, magnetic) in [
            ("pec_edges", None, false),
            ("mass_scale_edges", Some("mass_scales"), false),
            ("sh_scale_faces", Some("sh_scales"), true),
        ] {
            let entries: BTreeMap<[usize; 4], f64> = overrides[indices].as_array().unwrap()
                .iter().enumerate().map(|(i, value)| {
                    (std::array::from_fn(|j| value[j].as_u64().unwrap() as usize),
                     scales.map_or(1., |key| overrides[key][i].as_f64().unwrap()))
                }).collect();
            assert!(!entries.is_empty(), "{indices}");
            for (index, &weight) in &entries {
                let mut mirror = *index;
                for axis in [0, 2] {
                    let spans_cell = (index[0] == axis) != magnetic;
                    mirror[axis + 1] = axes[axis].len() - 1 - usize::from(spans_cell) - index[axis + 1];
                }
                let mirrored = entries.get(&mirror).unwrap_or_else(|| {
                    panic!("{indices} {index:?} lacks {mirror:?} at factor {factor}")
                });
                assert!((mirrored - weight).abs() <= 1e-12,
                    "{indices} {index:?} and {mirror:?}: {weight} vs {mirrored}");
            }
        }
    }
}

#[test]
fn rim_faces_scaled_within_two() {
    use std::collections::BTreeMap;
    let compiled = a5_candidate_mesh(1.);
    let scene = &compiled.native["cases"][0]["scene"];
    let axes = &scene["mesh"]["axes_m"];
    let z = axes["z"].as_array().unwrap().iter()
        .position(|v| (v.as_f64().unwrap() - 0.001).abs() <= 1e-15)
        .unwrap() as u64;
    let overrides = &scene["edge_overrides"];
    let faces: BTreeMap<(u64, u64), f64> = overrides["sh_scale_faces"].as_array().unwrap().iter()
        .zip(overrides["sh_scales"].as_array().unwrap())
        .filter(|(face, _)| face[0] == 2 && face[3] == z)
        .map(|(face, weight)| ((face[1].as_u64().unwrap(), face[2].as_u64().unwrap()), weight.as_f64().unwrap()))
        .collect();
    assert!(!faces.is_empty(), "0.6 mm L2 antipad must emit rim faces");
    let end = ["x", "y"].map(|a| axes[a].as_array().unwrap().len() as u64 - 2);
    for (&(i,j), &weight) in &faces {
        assert!(weight > 1. && weight <= 2.);
        for image in [(end[0] - i, j), (i, end[1] - j)] {
            assert!((faces[&image] - weight).abs() <= 1e-12, "{i}, {j}, {image:?}");
        }
    }
}

#[test]
#[cfg(feature = "canonical-cuda")]
fn a3_candidate_prepares_under_cfl() {
    use metaclaw_harp::{edge_hodge::omega_max, two_port};
    for factor in [1., 0.5] {
        let compiled = a5_candidate_mesh(factor);
        let scale = compiled.mesh["face_override_dt_scale"].as_f64().unwrap();
        assert!(scale < 1. && scale >= 1.2247 / 2.);
        let admitted = two_port::admit(&compiled.native).unwrap();
        let problem = two_port::construct(&admitted).unwrap();
        let omega_dt = omega_max(&problem.mesh).unwrap() * compiled.mesh["dt_seconds"].as_f64().unwrap();
        assert!(omega_dt.is_finite() && omega_dt < 2.);
    }
}

#[test]
#[cfg(feature = "canonical-cuda")]
fn a5_planner_admits_all_levels() {
    use metaclaw_harp::two_port;
    let screen: Value = serde_json::from_slice(include_bytes!(
        "fixtures/via_gate_repair/a3-screen-request.json"
    )).unwrap();
    let mut plans = json!({});
    for (variant, input) in [("candidate", a3_candidate()), ("reference", screen["input"].clone())] {
        let mut boundary = input.clone();
        boundary["settings"]["air_padding_mm"] = json!(input["settings"]["air_padding_mm"].as_f64().unwrap() * 1.5);
        boundary["settings"]["pml_cells"] = json!(input["settings"]["pml_cells"].as_u64().unwrap() + 2);
        let mut rows = Vec::new();
        for (name, source, factor) in [("base", &input, 1.), ("half_step", &input, 0.5), ("boundary", &boundary, 0.5)] {
            let owned;
            let compiled = if variant == "candidate" && name != "boundary" {
                a5_candidate_mesh(factor)
            } else {
                owned = layout_em::compile(source, factor, &h2::frequencies(source))
                    .unwrap_or_else(|err| panic!("{variant} {name}: {err}"));
                &owned
            };
            let admitted = two_port::admit(&compiled.native)
                .unwrap_or_else(|err| panic!("{variant} {name}: {err}"));
            assert!(admitted.steps < 2_000_000, "{variant} {name}");
            let connections = compiled.mesh["barrel_connections"].as_array().unwrap();
            assert_eq!(connections.len(), 9);
            assert_eq!(connections[0]["connected_layers"], json!(["L0", "L4"]));
            assert!(connections[1..].iter().all(|c| c["connected_layers"] == json!(["L1", "L2", "L3"])));
            if variant == "candidate" {
                assert_eq!(compiled.mesh["face_override_dt_scale"], json!(0.61235));
                let models = compiled.mesh["via_models"].as_array().unwrap();
                assert_eq!(models.len(), 9);
                for (model, barrel) in models.iter().zip(input["barrels"].as_array().unwrap()) {
                    assert!(model["ring_weight"].as_f64().unwrap() >= 1.);
                    for axis in 0..2 {
                        let rect = &model["node_rectangle_mm"];
                        let center = (rect[2 * axis].as_f64().unwrap() + rect[2 * axis + 1].as_f64().unwrap()) / 2.;
                        assert!((center - barrel["at_mm"][axis].as_f64().unwrap()).abs() <= 1e-9);
                    }
                }
            }
            let row = json!({
                "mesh_level":name,"cells":compiled.mesh["cells"],"cells_xyz":admitted.cells,
                "steps":admitted.steps,"face_override_dt_scale":compiled.mesh.get("face_override_dt_scale"),
                "host_estimated_bytes":admitted.estimated_bytes,"device_estimated_bytes":two_port::estimated_device_bytes(&admitted).unwrap(),
            });
            println!("{variant} {row}");
            rows.push(row);
        }
        plans[variant] = json!(rows);
    }
    let ratio = plans["candidate"][0]["cells"].as_f64().unwrap() / plans["reference"][0]["cells"].as_f64().unwrap();
    assert!(ratio <= 0.25, "{ratio}");
    plans["base_cell_ratio"] = json!(ratio);
    println!("A5_PLANNER {plans}");
}

#[test]
fn reference_native_unchanged_by_a5() {
    let envelope: Value = serde_json::from_slice(include_bytes!(
        "fixtures/via_gate_repair/a3-screen-request.json"
    )).unwrap();
    let native = serde_json::to_vec(&compile(&envelope["input"], 1.).native).unwrap();
    let baseline = include_bytes!("fixtures/via_gate_repair/a3-screen-original.native.json");
    assert!(native == baseline, "A5 changed the A3 screen's native request bytes");
}

fn repaired_fixture(name: &str) -> Value {
    let text = match name {
        "a" => include_str!("fixtures/via_gate_repair/a-candidate.json"),
        _ => unreachable!(),
    };
    serde_json::from_str::<Value>(text).unwrap()["input"].clone()
}

fn assert_a_connections(compiled: &layout_em::Compiled, g0: &[&str]) {
    let rows = &compiled.mesh["barrel_connections"];
    assert_eq!(rows[0]["connected_layers"], json!(["L0", "L4"]));
    assert_eq!(rows[1]["connected_layers"], json!(g0));
    assert_eq!(rows[2]["connected_layers"], json!(["L1", "L2", "L3"]));
}

#[test]
fn r13_t1_uncleared_planes_connect_round_stitching_vias() {
    let a = repaired_fixture("a");
    for factor in [1., 0.5] {
        assert_a_connections(&compile(&a, factor), &["L1", "L2", "L3"]);
    }
}

#[test]
fn r13_t2_declared_stitch_pads_connect_the_same_layers() {
    let mut a = repaired_fixture("a");
    for barrel in a["barrels"].as_array_mut().unwrap().iter_mut().skip(1) {
        barrel["via_model"]["pads"] = json!([{"layer_id":"L2","diameter_mm":0.375}]);
    }
    for factor in [1., 0.5] {
        assert_a_connections(&compile(&a, factor), &["L1", "L2", "L3"]);
    }
}
#[test]
fn r13_t3_plane_edge_through_barrel_is_refused() {
    let mut a = repaired_fixture("a");
    a["polygons"][3]["points_mm"] = json!([[-2.5, -1.2], [2.5, -1.2], [2.5, 2.], [-2.5, 2.]]);
    let refusal = layout_em::compile(&a, 0.5, &h2::frequencies(&a))
        .err()
        .expect("partially covered barrel");
    assert_eq!(
        refusal,
        "Barrel g0 touches copper of layer L2 inside its antipad clearance"
    );
}

#[test]
fn r13_t4_antipad_disables_auto_connection() {
    let mut a = repaired_fixture("a");
    a["barrels"][1]["via_model"]["antipads"] = json!([{"layer_id":"L2","diameter_mm":0.6}]);
    assert_a_connections(&compile(&a, 0.5), &["L1", "L3"]);
}

#[test]
fn r13_t5_reference_columns_also_connect_uncleared_planes() {
    let mut a = repaired_fixture("a");
    for barrel in a["barrels"].as_array_mut().unwrap() {
        let m = barrel["via_model"].as_object_mut().unwrap();
        m.remove("core");
        m.remove("plating_thickness_mm");
        m.insert("kind".into(), json!("staircase_reference_v1"));
        m.insert("cells_per_diameter".into(), json!(16));
    }
    let c = compile(&a, 1.);
    assert_a_connections(&c, &["L1", "L2", "L3"]);
    assert_eq!(c.mesh["cells"], 1740096);
}

#[test]
fn a1_round_candidate_calibrates_on_band_mesh() {
    let input = repaired_fixture("a");
    let compiled = compile(&input, 1.);
    assert_a_connections(&compiled, &["L1", "L2", "L3"]);
    let signal = &compiled.mesh["via_models"][0];
    let rect = signal["node_rectangle_mm"].as_array().unwrap();
    for axis in rect.as_chunks::<2>().0 {
        assert!((axis[0].as_f64().unwrap() + axis[1].as_f64().unwrap()).abs() <= 2e-9);
    }
    assert!(signal["ring_weight"].as_f64().unwrap() >= 1.);
}
#[allow(dead_code)]
#[path = "fixtures/layout_em_h2.rs"]
mod h2;

fn polygon(id: &str, layer: &str, bounds: [f64; 4]) -> Value {
    json!({"id":id,"layer_id":layer,"points_mm":[
        [bounds[0],bounds[2]],[bounds[1],bounds[2]],
        [bounds[1],bounds[3]],[bounds[0],bounds[3]]],"holes_mm":[]})
}

fn round_model() -> Value {
    json!({"kind":"external_inductance_square_pec","outer_diameter_mm":0.2})
}

fn board() -> Value {
    let mut input = h2::tee(1.);
    input["polygons"].as_array_mut().unwrap().push(json!({
        "id":"stitch_pad","layer":"signal","holes_mm":[],
        "points_mm":[[1.4,1.4],[2.4,1.4],[2.4,2.4],[1.4,2.4]]
    }));
    input["vias"] = json!([{"id":"round_stitch","at_mm":[2.,2.],
        "via_model":round_model()}]);
    input
}

fn stack() -> Value {
    let mut plane = polygon("reference", "G", [-0.5, 4.5, -1.5, 1.5]);
    plane["holes_mm"] = json!([[[1.5, -0.5], [2.5, -0.5], [2.5, 0.5], [1.5, 0.5]]]);
    json!({"schema":"metahz.layout-em-input/4","project_id":"round_via_fixture",
        "project_revision":0,"conductor_model":"pec","bounds_mm":[-0.5,4.5,-1.5,1.5],
        "stackup":[{"kind":"copper","id":"B"},
            {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
            {"kind":"copper","id":"G"},
            {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":4.2,"loss_tangent":0.},
            {"kind":"copper","id":"T"}],
        "polygons":[polygon("top","T",[0.,2.3,-0.2,0.2]),plane,
            polygon("bottom","B",[1.7,4.,-0.2,0.2])],
        "barrels":[{"id":"round_transition","at_mm":[2.,0.],
            "via_model":round_model(),"from_layer":"T","to_layer":"B"}],
        "ports":[{"id":"P1","polygon_id":"top","layer_id":"T","reference_layer_id":"G",
            "at_mm":[0.25,0.],"width_mm":0.4,"axis":"x","reference_ohms":50.,"kind":"pad"},
            {"id":"P2","polygon_id":"bottom","layer_id":"B","reference_layer_id":"G",
            "at_mm":[3.75,0.],"width_mm":0.4,"axis":"x","reference_ohms":50.,"kind":"pad"}],
        "frequencies_hz":[8e9,10e9,12e9],
        "settings":{"max_cell_mm":0.25,"duration_ns":0.1,"air_padding_mm":0.5,
            "pml_cells":4,"cpu_threads":1,"max_wall_s":120.,"memory_limit_mb":1024}})
}

fn compile(input: &Value, factor: f64) -> layout_em::Compiled {
    let frequencies = h2::frequencies(input);
    layout_em::compile(input, factor, &frequencies).unwrap()
}

fn error(input: &Value) -> String {
    match layout_em::compile(input, 1., &h2::frequencies(input)) {
        Ok(_) => panic!("invalid via request was admitted"),
        Err(message) => message,
    }
}

fn first_solid(compiled: &layout_em::Compiled) -> &Value {
    compiled.native["cases"][0]["scene"]["conductors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["kind"] == "solid")
        .unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-13, "{a} differs from {b}");
}

#[test]
fn round_model_uses_external_radius_and_reports_unqualified_approximation() {
    for input in [board(), stack()] {
        let compiled = compile(&input, 1.);
        assert_eq!(compiled.input, input);
        let report = &compiled.mesh["via_models"][0];
        let model = &report["model"];
        let side = 0.1 / 0.590_170_299_508_048_1;
        close(model["equivalent_square_side_mm"].as_f64().unwrap(), side);
        close(model["log_capacity_radius_mm"].as_f64().unwrap(), 0.1);
        assert_eq!(model["kind"], "external_inductance_square_pec");
        assert_eq!(model["physical_qualified"], false);
        assert_eq!(report["physical_qualified"], false);
        let raw = report["raw_bounds_mm"].as_array().unwrap();
        close(raw[1].as_f64().unwrap() - raw[0].as_f64().unwrap(), side);
        close(raw[3].as_f64().unwrap() - raw[2].as_f64().unwrap(), side);
        for i in 0..6 {
            close(
                first_solid(&compiled)["bounds_m"][i].as_f64().unwrap() * 1e3,
                report["actual_bounds_mm"][i].as_f64().unwrap(),
            );
        }
    }
}

#[test]
fn equivalent_legacy_size_keeps_the_same_native_lowering_without_opt_in_report() {
    let modern = board();
    let mut legacy = modern.clone();
    legacy["vias"][0]
        .as_object_mut()
        .unwrap()
        .remove("via_model");
    legacy["vias"][0]["size_mm"] = json!(0.1 / 0.590_170_299_508_048_1);
    let modern = compile(&modern, 1.);
    let legacy = compile(&legacy, 1.);
    assert_eq!(modern.native, legacy.native);
    assert!(legacy.mesh.get("via_models").is_none());
    let mut mesh = modern.mesh;
    mesh.as_object_mut().unwrap().remove("via_models");
    assert_eq!(mesh, legacy.mesh);
}

#[test]
fn unsupported_physics_and_ambiguous_sizes_fail_closed() {
    for (mut input, key) in [(board(), "vias"), (stack(), "barrels")] {
        input[key][0]["via_model"]["kind"] = json!("round_plated_conformal");
        let message = error(&input);
        assert!(message.contains("Via model kind round_plated_conformal is not supported"));
        input[key][0]["via_model"] = round_model();
        input[key][0]["size_mm"] = json!(0.2);
        assert!(!error(&input).is_empty());
    }
}

#[test]
fn snapping_is_bounded_and_same_geometry_is_used_at_both_mesh_levels() {
    let mut input = board();
    // Put the upper bounds 0.01 mm beyond authored grid lines at x=y=2.
    // The original center at 2.0 has no bound within the allowed tolerance.
    let center = 2.01 - 0.05 / 0.590_170_299_508_048_1;
    input["vias"][0]["at_mm"] = json!([center, center]);
    input["vias"][0]["via_model"]["snap_tolerance_mm"] = json!(0.025);
    let base = compile(&input, 1.);
    let half = compile(&input, 0.5);
    assert_eq!(first_solid(&base), first_solid(&half));
    assert_eq!(base.mesh["via_models"], half.mesh["via_models"]);
    let report = &base.mesh["via_models"][0];
    let displacement = report["maximum_bound_displacement_mm"].as_f64().unwrap();
    assert!(displacement > 0. && displacement <= 0.025);
    let actual = report["actual_bounds_mm"].as_array().unwrap();
    assert!(actual[1].as_f64().unwrap() - actual[0].as_f64().unwrap() >= 0.01);
    assert!(actual[3].as_f64().unwrap() - actual[2].as_f64().unwrap() >= 0.01);
    input["vias"][0]["via_model"]["snap_tolerance_mm"] = json!(0.02500001);
    assert!(!error(&input).is_empty());
    input["vias"][0]["via_model"]["snap_tolerance_mm"] = json!(-0.01);
    assert!(!error(&input).is_empty());
}

#[test]
fn zero_snap_tolerance_retains_raw_equivalent_bounds() {
    let mut input = board();
    let default = compile(&input, 1.);
    input["vias"][0]["via_model"]["snap_tolerance_mm"] = json!(0.);
    let explicit = compile(&input, 1.);
    assert_eq!(first_solid(&default), first_solid(&explicit));
    let report = &explicit.mesh["via_models"][0];
    assert_eq!(report["maximum_bound_displacement_mm"], 0.);
}

#[test]
fn through_blind_and_buried_spans_use_authored_layer_positions() {
    let through = compile(&stack(), 1.);
    assert_eq!(first_solid(&through)["bounds_m"][4], 0.);
    assert_eq!(first_solid(&through)["bounds_m"][5], 1e-3);

    let mut blind = stack();
    blind["polygons"].as_array_mut().unwrap().push(polygon(
        "isolated_middle_pad",
        "G",
        [1.8, 2.2, -0.2, 0.2],
    ));
    blind["barrels"][0]["to_layer"] = json!("G");
    let blind = compile(&blind, 1.);
    assert_eq!(first_solid(&blind)["bounds_m"][4], 0.5e-3);
    assert_eq!(first_solid(&blind)["bounds_m"][5], 1e-3);

    let mut buried = stack();
    buried["stackup"].as_array_mut().unwrap().extend([
        json!({"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.}),
        json!({"kind":"copper","id":"U"}),
        json!({"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.}),
        json!({"kind":"copper","id":"TOP"}),
    ]);
    buried["polygons"].as_array_mut().unwrap().push(polygon(
        "buried_pad",
        "U",
        [1.8, 2.2, -0.2, 0.2],
    ));
    buried["barrels"][0]["to_layer"] = json!("U");
    let buried = compile(&buried, 1.);
    assert_eq!(first_solid(&buried)["bounds_m"][4], 1e-3);
    assert_eq!(first_solid(&buried)["bounds_m"][5], 1.5e-3);
}

#[test]
fn backdrill_retains_a_connected_stub_with_explicit_new_mesh_end() {
    let mut input = stack();
    input["barrels"][0]["backdrill_mm"] = json!([0., 0.2]);
    let base = compile(&input, 1.);
    let half = compile(&input, 0.5);
    assert_eq!(first_solid(&base), first_solid(&half));
    assert_eq!(first_solid(&base)["bounds_m"][4], 0.);
    close(first_solid(&base)["bounds_m"][5].as_f64().unwrap(), 0.8e-3);
    assert_eq!(base.mesh["via_models"][0]["backdrill_mm"], json!([0., 0.2]));
    assert_eq!(
        base.mesh["barrel_connections"][0]["connected_layers"],
        json!(["B"])
    );
    let z = base.native["cases"][0]["scene"]["mesh"]["axes_m"]["z"]
        .as_array()
        .unwrap();
    assert!(z.iter().any(|value| value.as_f64() == Some(0.8e-3)));
}

#[test]
fn backdrill_rejects_disconnected_barrels_and_invalid_lengths() {
    let mut input = stack();
    input["barrels"][0]["backdrill_mm"] = json!([0.2, 0.2]);
    assert!(error(&input).contains("at least one complete layer connection"));
    for depths in [
        json!([-0.1, 0.]),
        json!([0., 1.]),
        json!([0.5, 0.5]),
        json!([0.]),
    ] {
        input["barrels"][0]["backdrill_mm"] = depths;
        assert!(!error(&input).is_empty());
    }
    let mut input = board();
    input["vias"][0]["backdrill_mm"] = json!([0., 0.1]);
    assert!(error(&input).contains("Back-drill requires the multilayer /4 board route"));
}

fn plated() -> Value {
    json!({"kind":"round_plated_v1","drill_diameter_mm":0.3,
        "plating_thickness_mm":0.025,"core":"air"})
}

#[test]
fn plated_schema_refuses_thin_wall_duplicate_and_drilled_pads() {
    let mut input = stack();
    input["barrels"][0]["via_model"] = plated();
    input["barrels"][0]["via_model"]["plating_thickness_mm"] = json!(0.005);
    input["frequencies_hz"] = json!([100e6]);
    assert!(error(&input).contains("thinner than three skin depths"));
    input["frequencies_hz"] = json!([10e9]);
    input["barrels"][0]["via_model"] = plated();
    input["barrels"][0]["via_model"]["pads"] = json!([
        {"layer_id":"T","diameter_mm":0.6},{"layer_id":"T","diameter_mm":0.7}]);
    assert!(error(&input).contains("declares two pads"));
    input["barrels"][0]["via_model"]["pads"] = json!([{"layer_id":"T","diameter_mm":0.6}]);
    input["barrels"][0]["backdrill_mm"] = json!([0., 0.2]);
    assert!(error(&input).contains("Back-drilled layer T cannot carry a pad"));
    input["barrels"][0]["via_model"]["pads"] = json!([{"layer_id":"B","diameter_mm":0.31}]);
    assert!(error(&input).contains("must be at least 1.2 times the drill diameter"));
}

#[test]
fn reference_noninteger_circle_diameter_is_refused() {
    let mut input = stack();
    input["barrels"][0]["via_model"] = json!({"kind":"staircase_reference_v1",
        "drill_diameter_mm":0.3,"cells_per_diameter":16,
        "pads":[{"layer_id":"T","diameter_mm":0.8}]});
    assert!(error(&input).contains("integer multiples of the lattice pitch"));
}

const RUNS: &str = "D:/MetaClaw/tmp/hx/VIA/runs";
fn read_json(path: &std::path::Path) -> Value {
    serde_json::from_str(
        std::fs::read_to_string(path)
            .unwrap()
            .trim_start_matches('\u{feff}'),
    )
    .unwrap()
}

fn fixture_levels(input: &Value) -> Value {
    let frequencies = h2::frequencies(input);
    let mut boundary = input.clone();
    let padding = input["settings"]["air_padding_mm"].as_f64().unwrap();
    let pml = input["settings"]["pml_cells"].as_u64().unwrap();
    boundary["settings"]["air_padding_mm"] = json!(padding * 1.5);
    boundary["settings"]["pml_cells"] = json!(pml + 2);
    let rows:Vec<_>=[(input,1.),(input,0.5),(&boundary,0.5)].into_iter().map(|(source,factor)| {
        let begin=std::time::Instant::now();
        match layout_em::compile(source,factor,&frequencies) {
            Ok(c)=>{
                let maximum=c.mesh["via_models"].as_array().into_iter().flatten()
                    .filter_map(|row|row["maximum_bound_displacement_mm"].as_f64()).fold(0.,f64::max);
                json!({"cells":c.mesh["cells"],"cells_xyz":c.mesh["cells_xyz"],"via_models":c.mesh["via_models"],
                    "maximum_bound_displacement_mm":maximum,"compile_wall_seconds":begin.elapsed().as_secs_f64()})
            },
            Err(e)=>json!({"refusal":e,"compile_wall_seconds":begin.elapsed().as_secs_f64()}),
        }
    }).collect();
    json!(rows)
}

#[test]
#[ignore = "Requires retained LMX2820 requests in the VIA lane inventory"]
fn via_census() {
    use std::path::Path;
    let runs = Path::new(RUNS);
    let inventory = read_json(&runs.join("census-input-inventory.json"));
    let mut rows = Vec::new();
    for row in inventory
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["vias"].as_u64().unwrap_or(0) > 0)
    {
        let path = row["path"].as_str().unwrap();
        let source = read_json(Path::new(path));
        let input = source.get("input").unwrap_or(&source);
        let mut candidate = input.clone();
        for via in candidate["vias"].as_array_mut().unwrap() {
            let drill = via.as_object_mut().unwrap().remove("size_mm").unwrap();
            let mut model = plated();
            model["drill_diameter_mm"] = drill;
            via["via_model"] = model;
        }
        let base = fixture_levels(input);
        let round = fixture_levels(&candidate);
        let savings: Vec<_> = (0..3)
            .map(|i| {
                base[i]["cells"]
                    .as_f64()
                    .zip(round[i]["cells"].as_f64())
                    .map(|(a, b)| json!({"saved_cells":a-b,"saved_fraction":(a-b)/a}))
            })
            .collect();
        rows.push(json!({"path":path,"via_count":row["vias"],"baseline":base,"opt_in":round,"savings":savings}));
    }
    assert!(!rows.is_empty());
    std::fs::write(runs.join("via-census-v3.json"), serde_json::to_vec_pretty(&json!({
        "schema":"metaclaw.via-census/3","assumption":"Legacy size_mm interpreted as drill diameter",
        "planner_only":true,"rows":rows})).unwrap()).unwrap();
}

#[test]
#[ignore = "Requires the frozen design gate inputs in the VIA runs directory"]
fn via_gate_planner() {
    let dir = std::path::Path::new(RUNS).join("gates").join("repair");
    let mut rows = Vec::new();
    for name in [
        "b-thru-h1",
        "b-thru-h2",
        "a-candidate",
        "a-reference",
        "c-candidate",
        "c-reference",
    ] {
        let request = read_json(&dir.join(format!("{name}.json")));
        let result = fixture_levels(&request["input"]);
        eprintln!("{name}: {result}");
        rows.push(json!({"name":name,"levels":result}));
    }
    std::fs::write(
        dir.join("planner.json"),
        serde_json::to_vec_pretty(&rows).unwrap(),
    )
    .unwrap();
}

#[test]
fn calibrated_board_refuses_off_centre_rectangles() {
    let mut input = board();
    input["settings"]["max_cell_mm"] = json!(0.08);
    input["vias"][0]["via_model"] = plated();
    input["vias"][0]["at_mm"] = json!([1.9, 1.9]);
    input["vias"][0]["via_model"]["pads"] = json!([{"layer_id":"signal","diameter_mm":1.1}]);
    let refusal = layout_em::compile(&input, 1., &h2::frequencies(&input)).err().unwrap();
    assert_eq!(refusal, "Via round_stitch: no centred barrel node rectangle");
}
#[test]
fn decimal_backdrill_end_keeps_the_layer_that_the_mesh_welds() {
    let mut input = stack();
    input["stackup"][1]["thickness_mm"] = json!(0.05);
    input["stackup"][3]["thickness_mm"] = json!(0.25);
    input["settings"]["memory_limit_mb"] = json!(8192);
    input["polygons"].as_array_mut().unwrap().push(polygon(
        "isolated_middle_pad",
        "G",
        [1.8, 2.2, -0.2, 0.2],
    ));
    // In binary64, (0.05 + 0.25) - 0.25 is below 0.05. The endpoint
    // must snap to the same layer as the mesh rather than skipping it.
    input["barrels"][0]["backdrill_mm"] = json!([0., 0.25]);
    let compiled = compile(&input, 1.);
    assert_eq!(compiled.mesh["via_models"][0]["actual_bounds_mm"][5], 0.05);
    assert_eq!(first_solid(&compiled)["bounds_m"][5], json!(0.05 * 1e-3));
    assert_eq!(
        compiled.mesh["barrel_connections"][0]["connected_layers"],
        json!(["B", "G"])
    );
}
