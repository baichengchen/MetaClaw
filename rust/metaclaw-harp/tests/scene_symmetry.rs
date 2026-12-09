//! Structural admission and half-domain terminal normalization. These are
//! small arithmetic fixtures, not physical antenna qualification.
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};

fn magnetic() -> Value {
    let x: Vec<_> = (-1..=15).map(|i| (f64::from(i) + 0.5) * 0.001).collect();
    let yz: Vec<_> = (-10..=10).map(|i| f64::from(i) * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"pmc-half","revision":0,"name":"Magnetic half-domain arithmetic fixture","units":"m","provenance":{},
        "materials":[],"dielectrics":[],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.,0.0025,-0.006,-0.001,0.,0.]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.,0.0025,0.001,0.006,0.,0.]}],
        "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.,0.0025,-0.001,0.001,0.,0.],"integration_line_m":[[0.,0.001,0.],[0.,-0.001,0.]],"deembed_m":0}],
        "frequencies_hz":[1e9,2e9],"targets":[{"id":"band","start_hz":1e9,"stop_hz":2e9,"max_s11_db":-10,"weight":1}],
        "mesh":{"axes_m":{"x":x,"y":yz,"z":yz},"pml_cells":1},
        "boundary":{"type":"faces","padding_m":0.001,"faces":{"x_low":"pmc","x_high":"pec","y_low":"pec","y_high":"pec","z_low":"pec","z_high":"pec"}},
        "symmetry":{"plane":"x_low","kind":"magnetic"}})
}

fn plan(scene: &Value) -> ScenePlan {
    ScenePlan::from_request(scene, None, &json!({"duration_ns":0.001})).unwrap()
}

fn refused(scene: &Value) -> String {
    match ScenePlan::from_request(scene, None, &json!({"duration_ns":0.001})) {
        Ok(_) => panic!("invalid symmetry was admitted"),
        Err(message) => message,
    }
}

#[test]
fn magnetic_half_domain_port_has_twice_the_full_reference_impedance() {
    let scene = magnetic();
    let plan = plan(&scene);
    assert_eq!(plan.port_resistance_ohm(), 100.);
    assert_eq!(plan.impedance_scale(), 0.5);
    assert_eq!(plan.symmetry().unwrap().position_m, 0.);
    assert_eq!(plan.resource()["symmetry"]["full_structure_factor"], 2.);
    let prepared = plan.prepare_forward(0).unwrap();
    assert_eq!(prepared.config().resistance, 100.);
    assert_eq!(prepared.source.amplitude, 1.);
    let prepared64 = plan.prepare_forward_f64(0).unwrap();
    assert_eq!(prepared64.config().resistance, 100.);
    assert_eq!(prepared64.source.amplitude, 1.);
    let device = plan.prepare_device_forward(0).unwrap().unwrap();
    assert_eq!(device.resistance, 100.);
    // The input remains in physical coordinates, not the extended guard box.
    assert_eq!(plan.scene["conductors"][0]["bounds_m"][0], 0.);
    let catalogue = plan.catalogue_support().unwrap();
    assert!(!catalogue.source_edges().is_empty());
    assert!(catalogue.candidate_mask(&[]).unwrap().iter().all(|&v| !v));
}

#[test]
fn electric_half_gap_has_half_the_full_reference_impedance() {
    let mut scene = magnetic();
    let xyz: Vec<_> = (-8..=8).map(|i| f64::from(i) * 0.001).collect();
    let y: Vec<_> = (0..=8).map(|i| f64::from(i) * 0.001).collect();
    scene["mesh"]["axes_m"] = json!({"x":xyz,"y":y,"z":xyz});
    scene["boundary"]["faces"]["x_low"] = json!("pec");
    scene["symmetry"] = json!({"plane":"y_low","kind":"electric"});
    scene["conductors"][0]["bounds_m"] = json!([-0.002, 0.002, 0., 0., -0.001, 0.001]);
    scene["conductors"][1]["bounds_m"] = json!([-0.002, 0.002, 0.001, 0.006, 0., 0.]);
    scene["ports"][0]["sheet_bounds_m"] = json!([-0.002, 0.002, 0., 0.001, 0., 0.]);
    scene["ports"][0]["integration_line_m"] = json!([[0., 0.001, 0.], [0., 0., 0.]]);
    let plan = plan(&scene);
    assert_eq!(plan.port_resistance_ohm(), 25.);
    assert_eq!(plan.impedance_scale(), 2.);
    assert_eq!(plan.source().amplitude, 0.5);
    assert_eq!(plan.prepare_forward(0).unwrap().config().resistance, 25.);
    assert_eq!(
        plan.prepare_forward_f64(0).unwrap().config().resistance,
        25.
    );
    assert!(!plan.catalogue_support().unwrap().source_edges().is_empty());
}

#[test]
fn unsupported_pmc_physics_fails_before_execution() {
    let scene = magnetic();
    let error = ScenePlan::from_request(
        &scene,
        None,
        &json!({"duration_ns":0.001,
        "thin_conductor_edges":{"method":"singular_hodge_v1","radius_m":0.0001}}),
    );
    assert!(error.err().unwrap().contains("thin-conductor"));
    let error = ScenePlan::from_mode_request(
        &scene,
        None,
        &json!({"duration_ns":0.001,"harp_mode":"hybrid"}),
    );
    assert!(error.err().unwrap().contains("require Direct"));
    let mut scene = scene;
    scene["ports"][0]["representation"] = json!("distributed_edges");
    assert!(refused(&scene).contains("distributed-edge"));
    let fixture: Value = serde_json::from_str(include_str!(
        "../../metaclaw-cuda/tests/fixtures/automatic_duration/small-cpu-early.json"
    ))
    .unwrap();
    let error = ScenePlan::from_request(
        &magnetic(),
        None,
        &json!({
            "duration_ns":0.001,
            "automatic_duration":fixture["model"]["settings"]["automatic_duration"]
        }),
    );
    assert!(
        error
            .err()
            .unwrap()
            .contains("full-structure monitor normalization")
    );
}

#[test]
fn explicit_sources_are_referred_to_the_full_structure() {
    let mut scene = magnetic();
    scene["excitations"] = json!([{"id":"drive","kind":"lumped_current","port_id":"P1","amplitude_a":2.,"phase_rad":0.}]);
    assert_eq!(plan(&scene).source().amplitude, 100.);
    scene["excitations"] = json!([{"id":"drive","kind":"lumped_voltage","port_id":"P1","amplitude_v":2.,"phase_rad":0.}]);
    assert_eq!(plan(&scene).source().amplitude, 2.);
}

#[test]
fn boundary_and_source_intent_cannot_disagree() {
    let mut scene = magnetic();
    scene["symmetry"]["kind"] = json!("electric");
    assert!(refused(&scene).contains("must match"));
    let mut scene = magnetic();
    scene["ports"][0]["integration_line_m"][0][0] = json!(0.0005);
    scene["ports"][0]["integration_line_m"][1][0] = json!(0.0005);
    assert!(refused(&scene).contains("tangential current"));
    let mut scene = magnetic();
    scene["mesh"]["axes_m"]["x"][0] = json!(-0.0007);
    assert!(refused(&scene).contains("equal guard"));
}

#[test]
fn reflected_collector_is_admitted_and_multiple_planes_are_refused() {
    let scene = magnetic();
    let result = ScenePlan::from_request(
        &scene,
        None,
        &json!({"duration_ns":0.001,"power_outputs":true}),
    );
    assert!(result.is_ok());
    let mut scene = magnetic();
    scene["symmetry"] = json!([{"plane":"x_low","kind":"magnetic"}]);
    assert!(refused(&scene).contains("one exterior plane"));
}

#[test]
fn reflected_power_preparation_is_shared_by_cpu_float64_and_compact_gpu() {
    let mut scene = magnetic();
    let wide: Vec<_> = (-12..=12).map(|i| f64::from(i) * 0.001).collect();
    scene["mesh"]["axes_m"]["y"] = json!(wide);
    scene["mesh"]["axes_m"]["z"] = json!(wide);
    let plan = ScenePlan::from_request(&scene, None,
        &json!({"duration_ns":0.001,"power_outputs":true})).unwrap();
    let host = plan.prepare_forward(0).unwrap();
    let high = plan.prepare_forward_f64(0).unwrap();
    let device = plan.prepare_device_forward(0).unwrap().unwrap();
    let a = host.radiation.unwrap();
    let b = high.radiation.unwrap();
    let c = device.radiation.unwrap();
    assert!(!a.indices.is_empty());
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.indices, c.indices);
    assert_eq!(a.magnetic, c.magnetic);
    assert_eq!(a.primary().selection.bounds_m[0][0], 0.);
    assert_eq!(a.primary().terms.len(), c.primary().terms.len());
    scene.as_object_mut().unwrap().remove("symmetry");
    assert!(ScenePlan::from_request(&scene, None,
        &json!({"duration_ns":0.001,"power_outputs":true})).err().unwrap()
        .contains("exactly one declared image plane"));
}

#[test]
fn outside_geometry_is_not_silently_clipped_to_pmc() {
    let mut scene = magnetic();
    scene["conductors"][0]["bounds_m"][0] = json!(-0.0005);
    assert!(refused(&scene).contains("inside the exterior walls"));
}

#[test]
fn connected_pec_walls_cannot_short_the_port_unnoticed() {
    let mut scene = magnetic();
    scene["conductors"][0]["bounds_m"][2] = json!(-0.010);
    scene["conductors"][1]["bounds_m"][3] = json!(0.010);
    assert!(refused(&scene).contains("galvanically shorts"));
}

#[test]
fn pmc_observers_require_an_interior_cell_collar() {
    let error = ScenePlan::from_request(
        &magnetic(),
        None,
        &json!({
            "duration_ns":0.001,
            "field_observer":{
                "schema":"metaclaw.harp-field-observer/1",
                "points":[{"id":"wall-neighbor","position_m":[0.0005,0.,0.]}],
                "components":["Ex","Hx"],"frequencies_hz":[1e9,2e9],
                "source_floor_abs_v_s":1e-30,"source_floor_relative":1e-6,
                "available_power_w":1.,"max_accumulator_bytes":1048576
            }
        }),
    );
    assert!(error.err().unwrap().contains("full interior-cell collar"));
}
