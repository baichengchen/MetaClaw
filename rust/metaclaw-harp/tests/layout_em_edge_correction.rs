//! Board /4 lowering and native preparation without field propagation.
use metaclaw_harp::{
    edge_hodge::{self, EdgeGrid},
    layout_em::{self, Compiled},
    two_port,
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, time::Instant};

#[path = "layout_em_edge_correction/phase2.rs"]
mod phase2;

fn request(raw: &str) -> Value {
    serde_json::from_str::<Value>(raw).unwrap()["input"].take()
}

fn line05() -> Value {
    request(include_str!("fixtures/viahfss/line05.json"))
}

fn compile(input: &Value, refinement: f64) -> Compiled {
    let frequencies = input["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect::<Vec<_>>();
    let start = Instant::now();
    let compiled = layout_em::compile(input, refinement, &frequencies).unwrap();
    println!(
        "compile refinement={refinement} wall={:.3}s audit={}",
        start.elapsed().as_secs_f64(),
        compiled.mesh["conductor_edges"]
    );
    compiled
}

fn construct(compiled: &Compiled) -> two_port::Problem {
    let start = Instant::now();
    let problem = two_port::construct(&two_port::admit(&compiled.native).unwrap()).unwrap();
    println!(
        "native preparation wall={:.3}s",
        start.elapsed().as_secs_f64()
    );
    problem
}

fn enable(input: &mut Value) {
    input["settings"]["edge_correction"] = json!(edge_hodge::METHOD);
}

#[test]
fn analytic_knife_edge_footprints_are_scale_invariant() {
    for h in [1e-4, 1.] {
        for factor in [edge_hodge::normal_factor, edge_hodge::tangent_factor] {
            assert!((factor(0., h, 0., -h / 2., h / 2.) - 0.643_594_252_905_582_6).abs() <= 1e-15);
        }
    }
}

#[test]
fn none_matches_absence_and_unknown_setting_is_refused() {
    let mut input = line05();
    let legacy = compile(&input, 1.);
    input["settings"]["edge_correction"] = json!("none");
    let off = compile(&input, 1.);
    for (actual, expected) in [(&off.native, &legacy.native), (&off.mesh, &legacy.mesh)] {
        assert_eq!(
            serde_json::to_vec(actual).unwrap(),
            serde_json::to_vec(expected).unwrap()
        );
    }
    input["settings"]["edge_correction"] = json!("unrecognized");
    assert_eq!(
        layout_em::compile(&input, 1., &[20e9]).err().unwrap(),
        "settings.edge_correction must be singular_hodge_v1, singular_hodge_v2 or none"
    );
}

#[test]
fn line05_factors_and_corrected_clock() {
    let mut input = line05();
    let legacy = compile(&input, 1.);
    let reference = construct(&legacy);
    let mesh = &reference.mesh;
    let port_edges = reference
        .ports
        .iter()
        .flat_map(|port| port.indices.iter().copied())
        .collect::<Vec<_>>();
    assert_eq!(
        edge_hodge::correction(mesh, 0.0005, &port_edges, edge_hodge::PLANAR_TOLERANCE).unwrap(),
        edge_hodge::correction_excluding(
            mesh,
            0.0005,
            &port_edges,
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
        )
        .unwrap(),
    );
    let axes = mesh.axes.each_ref().map(Vec::as_slice);
    let grid = EdgeGrid::new(axes, mesh.layout).unwrap();
    let node = |axis: usize, mm: f64| {
        axes[axis]
            .iter()
            .position(|&v| (v - mm * 1e-3).abs() < 1e-12)
            .unwrap() as i64
    };
    let x = node(0, 0.);

    enable(&mut input);
    let corrected = compile(&input, 1.);
    let fine = compile(&input, 0.5);
    assert_eq!(
        corrected.native["compiler_version"],
        "metaclaw-layout-em-planar-pec/3"
    );
    let edges = &corrected.native["cases"][0]["scene"]["conductor_edges"];
    assert_eq!(edges["radius_m"], json!(0.0005));
    assert_eq!(edges, &fine.native["cases"][0]["scene"]["conductor_edges"]);
    assert_eq!(corrected.mesh["mesh_rule"], legacy.mesh["mesh_rule"]);
    assert_eq!(corrected.mesh["metric_rule"], "singular-hodge-board/1");
    for level in [&corrected, &fine] {
        let report = &level.mesh["conductor_edges"];
        assert_eq!(report["dt_scale"], json!(1.));
        assert!(report["omega_dt"].as_f64().unwrap() < 1.8);
        assert_eq!(report["excluded_segments"], 0);
        assert_eq!(report["excluded_entities"], 0);
    }
    let fixed = construct(&corrected);
    let omega = edge_hodge::omega_max(&fixed.mesh).unwrap();
    assert_eq!(
        corrected.mesh["conductor_edges"]["omega_dt"],
        json!(omega * fixed.dt)
    );
    assert_eq!(fixed.mesh.axes, mesh.axes);
    for port in &reference.ports {
        for &i in &port.indices {
            assert_eq!(fixed.mesh.mass[i].to_bits(), mesh.mass[i].to_bits());
        }
    }

    let (upper, lower) = (node(2, 0.), node(2, -0.1625));
    let inner = node(1, 0.325);
    let outer = node(1, 0.375);
    for (e_axis, h_axis, y, z, expected) in [
        (1, 2, inner, upper, 0.495_705_189_235_987_8_f64),
        (2, 1, inner, upper, 0.708_000_948_671_798_6),
        (2, 1, inner, lower, 0.711_268_600_822_233_1),
        (2, 1, outer, upper, 1.173_327_920_531_438),
    ] {
        let e = grid.e_index(e_axis, [x, y, z]).unwrap();
        let h = grid.h_index(h_axis, [x, y, z]).unwrap();
        let measured_e = fixed.mesh.mass[e] / mesh.mass[e];
        let measured_h = fixed.mesh.sh[h] / mesh.sh[h];
        println!(
            "E{e_axis}/H{h_axis} y={} z={} expected={expected:.16} E={measured_e:.16} H={measured_h:.16}",
            axes[1][y as usize], axes[2][z as usize]
        );
        assert!((measured_e / expected - 1.).abs() <= 1e-12);
        assert!((measured_h / expected.sqrt() - 1.).abs() <= 1e-12);
    }

    let mut unsafe_clock = corrected.native;
    let dt = fixed.mesh.cfl_limit() * 0.99;
    assert!(omega * dt > 1.8);
    for case in unsafe_clock["cases"].as_array_mut().unwrap() {
        case["resource"]["dt_seconds"] = json!(dt);
    }
    assert_eq!(
        two_port::construct(&two_port::admit(&unsafe_clock).unwrap())
            .err()
            .unwrap()
            .message(),
        "edge_overrides: requested clock exceeds the certified curl bound"
    );
}

#[test]
fn candidate05_preserves_via_windows_and_override_supports() {
    let mut input = request(include_str!("fixtures/viahfss/candidate05.json"));
    let legacy = compile(&input, 1.);
    let reference = construct(&legacy);
    enable(&mut input);
    let corrected = compile(&input, 1.);
    let fixed = construct(&corrected);
    let scene = &corrected.native["cases"][0]["scene"];
    let report = &corrected.mesh["conductor_edges"];
    let boxes = scene["conductor_edges"]["exclude_boxes_m"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| serde_json::from_value::<[f64; 6]>(row.clone()).unwrap())
        .collect::<Vec<_>>();
    // The other 20 barrels in this request use the square model.
    assert_eq!(boxes.len(), 2);
    assert!(report["excluded_segments"].as_u64().unwrap() > 0);
    assert!(report["excluded_entities"].as_u64().unwrap() > 0);
    assert!(report["omega_dt"].as_f64().unwrap() <= 1.8);
    assert_eq!(fixed.mesh.pec, reference.mesh.pec);
    let layout = reference.mesh.layout;
    let midpoint_in_box = |i: usize, electric: bool| {
        let (component, position) = layout.decode(i, electric);
        boxes.iter().any(|b| {
            (0..3).all(|axis| {
                let coordinates = &reference.mesh.axes[axis];
                let p = position[axis];
                let midpoint = if (component == axis) == electric {
                    (coordinates[p] + coordinates[p + 1]) / 2.
                } else {
                    coordinates[p + usize::from(electric)]
                };
                (b[2 * axis] - 1e-12..=b[2 * axis + 1] + 1e-12).contains(&midpoint)
            })
        })
    };
    let overrides = &scene["edge_overrides"];
    let overridden = |key: &str, electric: bool| {
        overrides[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let [c, x, y, z] = serde_json::from_value::<[i32; 4]>(row.clone()).unwrap();
                if electric {
                    layout.electric_index(c as usize, [x, y, z]).unwrap()
                } else {
                    layout.magnetic_index(c as usize, [x, y, z]).unwrap()
                }
            })
            .collect::<BTreeSet<_>>()
    };
    let mut electric = overridden("pec_edges", true);
    electric.extend(overridden("mass_scale_edges", true));
    let magnetic = overridden("sh_scale_faces", false);
    for (uncorrected, corrected, active, protected) in [
        (&reference.mesh.mass, &fixed.mesh.mass, true, electric),
        (&reference.mesh.sh, &fixed.mesh.sh, false, magnetic),
    ] {
        let mut changed = 0;
        for (i, (a, b)) in uncorrected.iter().zip(corrected).enumerate() {
            if a.to_bits() != b.to_bits() {
                assert!(!protected.contains(&i));
                assert!(!midpoint_in_box(i, active));
                changed += 1;
            }
        }
        assert!(changed > 0);
    }
}
