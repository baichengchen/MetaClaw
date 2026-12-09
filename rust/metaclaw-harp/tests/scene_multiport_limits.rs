//! Boundary admission checks; no propagation or physical qualification.
use metaclaw_harp::scene::ScenePlan;
use serde_json::{json, Value};

fn scene(port_count: usize) -> Value {
    let axes: Vec<_> = (0..=56).map(|i| i as f64 * 0.001).collect();
    let mut conductors = vec![json!({
        "id":"ground", "kind":"sheet", "role":"fixed",
        "bounds_m":[0.003,0.052,0.002,0.003,0.004,0.004]
    })];
    let mut ports = Vec::new();
    for index in 0..port_count {
        let x = (3 + 3 * index) as f64 * 0.001;
        let id = format!("patch{index}");
        conductors.push(json!({
            "id":id, "kind":"sheet", "role":"fixed",
            "bounds_m":[x,x+0.001,0.004,0.006,0.004,0.004]
        }));
        ports.push(json!({
            "id":format!("P{index}"), "type":"lumped", "reference_ohm":50.+index as f64,
            "positive_conductor_ids":[id], "negative_conductor_ids":["ground"],
            "sheet_bounds_m":[x,x+0.001,0.003,0.004,0.004,0.004],
            "integration_line_m":[[x+0.0005,0.004,0.004],[x+0.0005,0.003,0.004]],
            "deembed_m":0.
        }));
    }
    json!({
        "schema":"metaclaw.antenna-scene/1", "id":"multiport-limit", "revision":0,
        "name":"Disjoint sixteen-port admission fixture", "units":"m", "provenance":{},
        "materials":[], "dielectrics":[], "conductors":conductors,
        "initial_conductor_ids":[], "ports":ports, "frequencies_hz":[1e9,2e9,3e9],
        "targets":[{"id":"band","start_hz":1e9,"stop_hz":3e9,"max_s11_db":-10.,"weight":1.}],
        "mesh":{"axes_m":{"x":axes,"y":axes,"z":axes},"pml_cells":1},
        "boundary":{"type":"open","padding_m":0.001}
    })
}

#[test]
fn sixteen_ports_and_reversed_full_selection_are_admitted() {
    let scene = scene(16);
    let ids: Vec<_> = (0..16).rev().map(|i| format!("P{i}")).collect();
    let plan = ScenePlan::from_request(
        &scene,
        None,
        &json!({"duration_ns":0.02,"excitation_port_ids":ids}),
    )
    .unwrap();
    assert_eq!(plan.port_count(), 16);
    assert_eq!(plan.forward_count(), 16);
    assert_eq!(plan.excitation_columns(), (0..16).rev().collect::<Vec<_>>());
    assert_eq!(
        plan.reference_ohms(),
        (50..66).map(f64::from).collect::<Vec<_>>()
    );
}

#[test]
fn seventeenth_port_is_refused_before_preparation() {
    assert!(ScenePlan::from_request(&scene(17), None, &json!({"duration_ns":0.02})).is_err());
}
