//! Static numerical assembly checks, not CPU or GPU propagation evidence.
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};

fn fixture() -> (Value, Value) {
    let scene =
        serde_json::from_str(include_str!("fixtures/scene_multiport/two_monopoles.json")).unwrap();
    (scene, json!({"duration_ns":0.02}))
}

#[test]
fn every_terminal_is_the_existing_single_port_geometry_on_one_mesh() {
    let (scene, settings) = fixture();
    let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
    let prepared = plan.prepare_multiport().unwrap();
    for p in 0..2 {
        let mut single = scene.clone();
        single["ports"] = json!([scene["ports"][p]]);
        let single = ScenePlan::from_request(&single, None, &settings).unwrap();
        let reference = single.prepare_forward_f64(0).unwrap();
        assert_eq!(prepared.ports[p].indices, reference.indices);
        assert_eq!(prepared.ports[p].g, reference.g);
        assert_eq!(prepared.base.ca, reference.ca);
        assert_eq!(prepared.base.cb, reference.cb);
        assert_eq!(prepared.base.mesh.pec, reference.mesh.pec);
        assert_eq!(prepared.base.profiles, reference.profiles);
        assert_eq!(prepared.base.pulse, reference.pulse);
    }
}

#[test]
fn material_updates_reuse_static_arrays_and_match_full_reassembly() {
    let (mut scene, settings) = fixture();
    scene["materials"][0]["loss"] =
        json!({"kind":"loss_tangent","tan_delta":0.02,"model":"per_frequency"});
    let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
    assert_eq!(plan.forward_count(), 6);
    let mut prepared = plan.prepare_multiport().unwrap();
    let static_pointers = [
        prepared.base.mesh.mass.as_ptr(),
        prepared.base.mesh.sh.as_ptr(),
        prepared.base.profiles.as_ptr(),
        prepared.base.ca.as_ptr(),
        prepared.base.cb.as_ptr(),
    ];
    let mut single = scene.clone();
    single["ports"] = json!([scene["ports"][0]]);
    let reference_plan = ScenePlan::from_request(&single, None, &settings).unwrap();
    for m in 0..plan.material_forward_count() {
        prepared.select_material(m).unwrap();
        let reference = reference_plan.prepare_forward_f64(m).unwrap();
        assert_eq!(prepared.base.ca, reference.ca);
        assert_eq!(prepared.base.cb, reference.cb);
        assert_eq!(prepared.base.frequencies, reference.frequencies);
        assert_eq!(
            static_pointers,
            [
                prepared.base.mesh.mass.as_ptr(),
                prepared.base.mesh.sh.as_ptr(),
                prepared.base.profiles.as_ptr(),
                prepared.base.ca.as_ptr(),
                prepared.base.cb.as_ptr()
            ]
        );
    }
}
