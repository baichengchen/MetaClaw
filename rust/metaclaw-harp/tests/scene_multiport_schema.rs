//! Scene admission checks only; no electromagnetic qualification is implied.
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};

fn scene() -> Value {
    let a: Vec<_> = (0..=24).map(|i| i as f64 * 0.001).collect();
    json!({
        "schema":"metaclaw.antenna-scene/1", "id":"multiport-schema", "revision":0,
        "name":"Two isolated loaded terminals", "units":"m", "provenance":{},
        "materials":[], "dielectrics":[],
        "conductors":[
            {"id":"ground","kind":"sheet","role":"fixed","bounds_m":[0.003,0.016,0.002,0.003,0.004,0.004]},
            {"id":"patch1","kind":"sheet","role":"fixed","bounds_m":[0.003,0.006,0.004,0.006,0.004,0.004]},
            {"id":"patch2","kind":"sheet","role":"fixed","bounds_m":[0.013,0.016,0.004,0.006,0.004,0.004]}
        ],
        "initial_conductor_ids":[],
        "ports":[
            {"id":"P1","type":"lumped","reference_ohm":50.,"positive_conductor_ids":["patch1"],"negative_conductor_ids":["ground"],"sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],"integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0.},
            {"id":"P2","type":"lumped","reference_ohm":75.,"positive_conductor_ids":["patch2"],"negative_conductor_ids":["ground"],"sheet_bounds_m":[0.014,0.015,0.003,0.004,0.004,0.004],"integration_line_m":[[0.0145,0.004,0.004],[0.0145,0.003,0.004]],"deembed_m":0.}
        ],
        "frequencies_hz":[1e9,2e9,3e9],
        "targets":[{"id":"band","start_hz":1e9,"stop_hz":3e9,"max_s11_db":-10.,"weight":1.}],
        "mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},
        "boundary":{"type":"open","padding_m":0.001}
    })
}

fn settings() -> Value {
    json!({"duration_ns":0.02})
}

#[test]
fn independent_references_and_selected_columns_are_planned() {
    let s = scene();
    let p = ScenePlan::from_request(&s, None, &settings()).unwrap();
    assert_eq!(p.port_ids(), ["P1", "P2"]);
    assert_eq!(p.reference_ohms(), [50., 75.]);
    assert_eq!(p.excitation_columns(), [0, 1]);
    assert_eq!(p.forward_count(), 2);
    assert_eq!(p.material_forward_count(), 1);
    assert!(p.requires_multiport());
    assert!(p.prepare_forward(0).is_err());
    assert!(p.prepare_forward_f64(0).is_err());
    assert!(p.prepare_device_forward(0).is_err());
    assert!(p.catalogue_support().is_err());
    let p = ScenePlan::from_request(
        &s,
        None,
        &json!({"duration_ns":0.02,"excitation_port_ids":["P2"]}),
    )
    .unwrap();
    assert_eq!(p.excitation_columns(), [1]);
    assert_eq!(p.forward_count(), 1);
    assert_eq!(p.resource()["port_count"], 2);
    assert_eq!(p.resource()["excitation_port_ids"], json!(["P2"]));
}

#[test]
fn material_frequency_count_multiplies_selected_columns() {
    let mut s = scene();
    s["materials"] = json!([{"id":"board","epsilon_r":2.,"mu_r":1.,"loss":{"kind":"loss_tangent","tan_delta":0.01,"model":"per_frequency"}}]);
    let p = ScenePlan::from_request(&s, None, &settings()).unwrap();
    assert_eq!(p.material_forward_count(), 3);
    assert_eq!(p.forward_count(), 6);
    assert_eq!(p.resource()["forward_count"], 6);
    assert_eq!(
        p.resource()["required_time_steps_total"].as_u64().unwrap(),
        6 * p.steps_per_forward() as u64
    );
    let low_storage = json!({"duration_ns":0.02,"storage_bytes":1000});
    assert!(ScenePlan::from_request(&s, None, &low_storage).is_err());
    let low_steps = json!({"duration_ns":0.02,"time_steps":1});
    assert!(ScenePlan::from_request(&s, None, &low_steps).is_err());
    let low_memory = json!({"duration_ns":0.02,"host_memory_bytes":536870912});
    assert!(ScenePlan::from_request(&s, None, &low_memory).is_err());
}

#[test]
fn invalid_port_rosters_references_and_selection_fail_closed() {
    for resistance in [0., -1.] {
        let mut s = scene();
        s["ports"][1]["reference_ohm"] = json!(resistance);
        assert!(ScenePlan::from_request(&s, None, &settings()).is_err());
    }
    let mut s = scene();
    let ports = s["ports"].as_array_mut().unwrap();
    while ports.len() < 17 {
        ports.push(ports[0].clone());
    }
    assert!(ScenePlan::from_request(&s, None, &settings()).is_err());
    let mut s = scene();
    s["ports"][1]["reference_ohm"] = json!(1e308);
    s["excitations"] = json!([{"id":"overflow","kind":"lumped_current","port_id":"P2","amplitude_a":1e6,"phase_rad":0.}]);
    assert!(ScenePlan::from_request(&s, None, &settings()).is_err());
    let mut s = scene();
    s["ports"][1]["id"] = json!("P1");
    assert!(ScenePlan::from_request(&s, None, &settings()).is_err());
    let mut s = scene();
    s["ports"][1] = s["ports"][0].clone();
    s["ports"][1]["id"] = json!("P2");
    assert!(ScenePlan::from_request(&s, None, &settings()).is_err());
    let mut s = scene();
    s["ports"] = json!([]);
    assert!(ScenePlan::from_request(&s, None, &settings()).is_err());
    for ids in [json!([]), json!(["P3"]), json!(["P1", "P1"])] {
        let mut options = settings();
        options["excitation_port_ids"] = ids;
        assert!(ScenePlan::from_request(&scene(), None, &options).is_err());
    }
    for option in [
        json!({"duration_ns":0.02,"power_outputs":true}),
        json!({"duration_ns":0.02,"thin_conductor_edges":{"method":"singular_hodge_v1","radius_m":1e-6}}),
    ] {
        assert!(ScenePlan::from_request(&scene(), None, &option).is_err());
    }
    let mut s = scene();
    s["ports"][1]["representation"] = json!("distributed_edges");
    assert!(ScenePlan::from_request(&s, None, &settings()).is_err());
    assert!(
        ScenePlan::from_mode_request(
            &scene(),
            None,
            &json!({"duration_ns":0.02,"harp_mode":"hybrid"})
        )
        .is_err()
    );
}

#[test]
fn legacy_single_port_keeps_original_resource_shape_and_preparation() {
    let mut s = scene();
    s["ports"].as_array_mut().unwrap().truncate(1);
    let p = ScenePlan::from_request(&s, None, &settings()).unwrap();
    assert!(!p.requires_multiport());
    assert_eq!(p.forward_count(), 1);
    for key in [
        "port_count",
        "port_ids",
        "reference_ohms",
        "excitation_port_ids",
        "material_preparation_count",
        "preparation_reused_across_excitations",
    ] {
        assert!(p.resource().get(key).is_none(), "{key}");
    }
    let f = p.prepare_forward(0).unwrap();
    let again = p.prepare_forward(0).unwrap();
    assert_eq!(f.pulse, again.pulse);
    assert_eq!(f.mesh.pec, again.mesh.pec);
    assert_eq!(f.g, again.g);
    assert_eq!(f.ca, again.ca);
    assert_eq!(f.cb, again.cb);
}

#[test]
fn a_single_non50_reference_uses_loaded_multiport_route() {
    let mut s = scene();
    s["ports"].as_array_mut().unwrap().truncate(1);
    s["ports"][0]["reference_ohm"] = json!(75.);
    s["excitations"] = json!([{"id":"drive","kind":"lumped_current","port_id":"P1","amplitude_a":0.02,"phase_rad":0.}]);
    let p = ScenePlan::from_request(&s, None, &settings()).unwrap();
    assert!(p.requires_multiport());
    assert_eq!(p.reference_ohms(), [75.]);
    assert_eq!(p.source().amplitude, 1.5);
}

#[test]
fn two_ports_refuse_recording_and_selected_causal_loss() {
    let mut scene: Value =
        serde_json::from_str(include_str!("fixtures/scene_multiport/two_monopoles.json")).unwrap();
    let mut settings = settings();
    settings["port_record"] = json!(true);
    assert_eq!(ScenePlan::from_request(&scene, None, &settings).err().unwrap(),
        "Multiport excitation with retained port recording is not supported.");
    settings.as_object_mut().unwrap().remove("port_record");
    let mut loss = json!({"kind":"loss_tangent","tan_delta":0.02});
    scene["materials"][0]["loss"] = loss.clone();
    assert_eq!(ScenePlan::from_request(&scene, None, &settings).err().unwrap(),
        "Multiport excitation with dispersive materials is not supported.");
    loss["model"] = json!("per_frequency");
    scene["materials"][0]["loss"] = loss;
    let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
    assert_eq!(plan.forward_count(), 6);
    assert!(plan.prepare_multiport().is_ok());
}

#[test]
fn reused_material_coefficients_match_fresh_preparation_without_reallocation() {
    let mut s = scene();
    s["materials"] = json!([
        {"id":"sampled","epsilon_r":2.3,"mu_r":1.,"loss":{"kind":"loss_tangent","tan_delta":0.03,"model":"per_frequency"}},
        {"id":"constant","epsilon_r":3.2,"mu_r":1.4,"loss":{"kind":"conductivity","sigma_s_m":0.01}}
    ]);
    s["dielectrics"] = json!([
        {"id":"board1","material_id":"sampled","bounds_m":[0.003,0.006,0.002,0.007,0.002,0.004]},
        {"id":"board2","material_id":"constant","bounds_m":[0.013,0.016,0.002,0.007,0.002,0.004]}
    ]);
    let p = ScenePlan::from_request(&s, None, &settings()).unwrap();
    let mut prepared = p.prepare_multiport().unwrap();
    let ca = prepared.base.ca.as_ptr();
    let cb = prepared.base.cb.as_ptr();
    let mass = prepared.base.mesh.mass.as_ptr();
    let profiles = prepared.base.profiles.as_ptr();
    let mut single = s.clone();
    single["ports"].as_array_mut().unwrap().truncate(1);
    let single = ScenePlan::from_request(&single, None, &settings()).unwrap();
    for material in 0..p.material_forward_count() {
        prepared.select_material(material).unwrap();
        let fresh = single.prepare_forward_f64(material).unwrap();
        assert_eq!(prepared.base.ca, fresh.ca);
        assert_eq!(prepared.base.cb, fresh.cb);
        assert_eq!(prepared.base.mesh.mass, fresh.mesh.mass);
        assert_eq!(prepared.base.mesh.loss, fresh.mesh.loss);
        assert_eq!(prepared.base.mesh.copper_loss, fresh.mesh.copper_loss);
        assert_eq!(
            prepared.base.mesh.dielectric_loss,
            fresh.mesh.dielectric_loss
        );
        assert_eq!(prepared.base.mesh.sh, fresh.mesh.sh);
        assert_eq!(prepared.base.profiles, fresh.profiles);
        assert_eq!(prepared.base.frequencies, fresh.frequencies);
        assert_eq!(
            prepared.base.material_conductivities,
            fresh.material_conductivities
        );
        assert_eq!(prepared.base.forward_index, material);
        assert_eq!(prepared.base.ca.as_ptr(), ca);
        assert_eq!(prepared.base.cb.as_ptr(), cb);
        assert_eq!(prepared.base.mesh.mass.as_ptr(), mass);
        assert_eq!(prepared.base.profiles.as_ptr(), profiles);
    }
}
