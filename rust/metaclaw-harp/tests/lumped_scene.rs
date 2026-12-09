//! Scene admission tests. These are structural/arithmetic checks, not a
//! physical qualification of an antenna or transmission line.
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};

fn scene() -> Value {
    let a: Vec<_> = (0..=12).map(|i| i as f64 * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"lumped-test","revision":0,
        "name":"Lumped scene admission","units":"m","provenance":{"scope":"unit fixture"},
        "materials":[],"dielectrics":[],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.002,0.003,0.004,0.004]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.004,0.005,0.004,0.004]}],
        "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,
            "positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],
            "sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],
            "integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0}],
        "frequencies_hz":[1e9,2e9,3e9],
        "targets":[{"id":"band","start_hz":1e9,"stop_hz":3e9,"max_s11_db":-10,"weight":1}],
        "mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},
        "boundary":{"type":"open","padding_m":0.001}})
}
fn element() -> Value {
    json!({"id":"C1","kind":"c","c_f":1e-12,
        "from":[0.003,0.004,0.004],"to":[0.003,0.003,0.004]})
}
fn plan(s: &Value) -> Result<ScenePlan, String> {
    ScenePlan::from_request(s, None, &json!({"duration_ns":0.02}))
}

#[test]
fn endpoints_lower_to_one_edge_and_capacitance_adds() {
    let mut s = scene();
    s["lumped_elements"] = json!([element()]);
    let p = plan(&s).unwrap();
    let a = p.prepare_forward(0).unwrap();
    let b = p.prepare_forward_f64(0).unwrap();
    let compact = p.prepare_device_forward(0).unwrap().unwrap();
    let e = &a.lumped_elements[0];
    assert_eq!(e.indices.len(), 1);
    assert!(!a.indices.contains(&e.indices[0]));
    assert!(e.cell_capacitance_f > 0.);
    assert_eq!(
        e.metadata()["capacitance_convention"],
        "added_to_grid_gap_capacitance"
    );
    assert_eq!(e.weights, b.lumped_elements[0].weights);
    assert_eq!(e.weights, compact.lumped_elements[0].weights);
    assert_eq!(e.response, compact.lumped_elements[0].response);
    assert_eq!(e.beta, compact.lumped_elements[0].beta);
    assert_eq!(
        e.inverse_denominator,
        compact.lumped_elements[0].inverse_denominator
    );
    assert!(e.response.iter().all(|r| r.is_finite()));
}

#[test]
fn port_style_uniform_profile_and_all_kinds_are_admitted() {
    for (kind, values) in [
        ("r", json!({"r_ohm":50.})),
        ("l", json!({"l_h":1e-9})),
        ("c", json!({"c_f":1e-12})),
        ("series_rlc", json!({"r_ohm":1.,"l_h":1e-9,"c_f":1e-12})),
        ("parallel_rlc", json!({"r_ohm":1.,"l_h":1e-9,"c_f":1e-12})),
    ] {
        let mut e = json!({"id":"load","kind":kind,
            "sheet_bounds_m":[0.002,0.003,0.003,0.004,0.004,0.004],
            "integration_line_m":[[0.0025,0.004,0.004],[0.0025,0.003,0.004]],
            "positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"]});
        e.as_object_mut()
            .unwrap()
            .extend(values.as_object().unwrap().clone());
        let mut s = scene();
        s["lumped_elements"] = json!([e]);
        let p = plan(&s).unwrap().prepare_forward(0).unwrap();
        assert_eq!(p.lumped_elements[0].indices.len(), 2);
        assert_eq!(
            p.lumped_elements[0].weights[0],
            p.lumped_elements[0].weights[1]
        );
    }
}

#[test]
fn empty_elements_preserve_existing_preparation() {
    let s = scene();
    let baseline = plan(&s).unwrap();
    let mut empty = s.clone();
    empty["lumped_elements"] = json!([]);
    let explicit = plan(&empty).unwrap();
    // The retained raw JSON is larger with an explicit empty key. This is
    // existing storage accounting, not a circuit allocation or field change.
    let mut expected = baseline.resource().clone();
    let json_bytes = serde_json::to_vec(&empty).unwrap().len()
        - serde_json::to_vec(&s).unwrap().len();
    expected["estimated_storage_bytes"] = json!(
        expected["estimated_storage_bytes"].as_u64().unwrap() + 8 * json_bytes as u64
    );
    assert_eq!(&expected, explicit.resource());
    let a = baseline.prepare_forward(0).unwrap();
    let b = explicit.prepare_forward(0).unwrap();
    assert!(a.lumped_elements.is_empty() && b.lumped_elements.is_empty());
    assert_eq!(a.ca, b.ca);
    assert_eq!(a.cb, b.cb);
    assert_eq!(a.mesh.mass, b.mesh.mass);
    assert_eq!(a.mesh.pec, b.mesh.pec);
    assert_eq!(a.g, b.g);
    assert_eq!(a.profiles, b.profiles);
}

#[test]
fn overlap_bad_values_and_cpml_are_refused() {
    let mut cases = Vec::new();
    let mut overlap = element();
    overlap["from"][0] = json!(0.004);
    overlap["to"][0] = json!(0.004);
    cases.push(json!([overlap]));
    let mut duplicate = element();
    duplicate["id"] = json!("C2");
    cases.push(json!([element(), duplicate]));
    let mut invalid = element();
    invalid["c_f"] = json!(-1.);
    cases.push(json!([invalid]));
    let mut missing = element();
    missing.as_object_mut().unwrap().remove("c_f");
    cases.push(json!([missing]));
    let mut mismatch = element();
    mismatch["kind"] = json!("r");
    cases.push(json!([mismatch]));
    let mut detached = element();
    detached["from"][2] = json!(0.006);
    detached["to"][2] = json!(0.006);
    cases.push(json!([detached]));
    let mut pml = element();
    pml["sheet_bounds_m"] = json!([0.001, 0.003, 0.003, 0.004, 0.004, 0.004]);
    cases.push(json!([pml]));
    for elements in cases {
        let mut s = scene();
        s["lumped_elements"] = elements.clone();
        assert!(plan(&s).is_err(), "unexpected admission: {elements}");
    }
}

#[test]
fn local_modes_cannot_drop_lumped_elements() {
    let mut s = scene();
    s["lumped_elements"] = json!([element()]);
    for mode in ["hybrid", "hybrid_response", "adaptive"] {
        let result =
            ScenePlan::from_mode_request(&s, None, &json!({"duration_ns":0.02,"harp_mode":mode}));
        assert!(
            matches!(result,Err(ref e) if e=="Lumped elements require explicit Direct propagation.")
        );
    }
    let p = plan(&s).unwrap().prepare_forward_f64(0).unwrap();
    assert!(p.has_extended_physics());
    assert!(p.rank_one_config().is_err());
    assert_eq!(p.direct_binding().1.lumped_elements.len(), 1);
}

#[test]
fn load_terminal_can_bind_a_selected_design_conductor() {
    let mut s = scene();
    s["conductors"].as_array_mut().unwrap().push(json!({
        "id":"design_terminal","kind":"sheet","role":"design",
        "bounds_m":[0.002,0.003,0.006,0.007,0.004,0.004]}));
    s["initial_conductor_ids"] = json!(["design_terminal"]);
    s["lumped_elements"] = json!([{"id":"load","kind":"r","r_ohm":50.,
        "from":[0.003,0.006,0.004],"to":[0.003,0.005,0.004],
        "positive_conductor_ids":["design_terminal"],"negative_conductor_ids":["positive"]}]);
    assert_eq!(
        plan(&s)
            .unwrap()
            .prepare_forward(0)
            .unwrap()
            .lumped_elements
            .len(),
        1
    );
    s["initial_conductor_ids"] = json!([]);
    assert!(plan(&s).is_err());
}

#[test]
fn resource_estimate_accounts_for_elements_and_enforces_caps() {
    let baseline = plan(&scene()).unwrap();
    let mut s = scene();
    s["lumped_elements"] = json!([element()]);
    let p = plan(&s).unwrap();
    let r = p.resource();
    let count = |v: &Value, key: &str| v[key].as_u64().unwrap();
    assert_eq!(count(r, "lumped_edge_count"), 1);
    assert_eq!(count(r, "estimated_lumped_host_bytes"), 384 + 64 + 64 * 3);
    assert_eq!(
        count(r, "estimated_lumped_device_bytes"),
        240 + 112 + 24 + 64 * 3
    );
    assert_eq!(count(r, "estimated_lumped_storage_bytes"), 1024 * 3 + 512);
    for (total, increment) in [
        ("estimated_host_bytes", "estimated_lumped_host_bytes"),
        ("estimated_device_bytes", "estimated_lumped_device_bytes"),
    ] {
        assert_eq!(
            count(r, total) - count(baseline.resource(), total),
            count(r, increment)
        );
    }
    for (setting, total) in [
        ("host_memory_bytes", "estimated_host_bytes"),
        ("device_memory_bytes", "estimated_device_bytes"),
        ("storage_bytes", "estimated_storage_bytes"),
    ] {
        let mut settings = json!({"duration_ns":0.02});
        settings[setting] = json!(count(r, total) - 1);
        assert!(ScenePlan::from_request(&s, None, &settings).is_err());
    }
    s["materials"] = json!([{"id":"sampled","epsilon_r":1.,"mu_r":1.,
        "loss":{"kind":"loss_tangent","tan_delta":0.01}}]);
    let sampled = plan(&s).unwrap();
    assert_eq!(sampled.forward_count(), 3);
    assert_eq!(
        count(sampled.resource(), "estimated_lumped_storage_bytes"),
        (1024 + 512) * 3
    );
}
