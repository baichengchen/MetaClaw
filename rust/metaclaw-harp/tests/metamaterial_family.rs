use metaclaw_harp::scene::{
    ScenePlan,
    metamaterial_family::{Family, SCHEMA, manifest_for_preset, nodes_at},
};
use serde_json::{Value, json};

#[test]
fn target_subset_preserves_original_physical_source_and_twenty_ns_clock() {
    let scene: Value = serde_json::from_str(include_str!(
        "../../metaclaw-studio/src/antenna_presets/metamaterial.json"
    ))
    .unwrap();
    let original = ScenePlan::from_request(&scene, None, &json!({"duration_ns":20.})).unwrap();
    let manifest = manifest_for_preset(&scene).unwrap();
    let family = Family::from_manifest(&manifest).unwrap();
    let plan = family.plan(&candidate(&[])).unwrap();
    assert_eq!(plan.source().frequency_hz, original.source().frequency_hz);
    assert_eq!(plan.source().width_hz, original.source().width_hz);
    assert_eq!(plan.source().amplitude, original.source().amplitude);
    assert_eq!(plan.source().phase, original.source().phase);
    assert_eq!(plan.steps_per_forward(), original.steps_per_forward());
    assert_eq!(plan.dt(), original.dt());
    assert_eq!(plan.forward_count(), 3);
    assert_eq!(plan.frequencies(), &[2.45e9, 5.5e9, 6.5e9]);
    assert_eq!(
        manifest["settings"]["field_observer"]["points"]
            .as_array()
            .unwrap()
            .len(),
        9
    );
    let mut original_physics = scene;
    original_physics["frequencies_hz"] = manifest["scene"]["frequencies_hz"].clone();
    assert_eq!(
        manifest["scene"], original_physics,
        "no geometry/material/feed/mesh rewrite"
    );
}

fn manifest() -> Value {
    let mut scene: Value = serde_json::from_str(include_str!(
        "../../metaclaw-studio/src/antenna_presets/metamaterial.json"
    ))
    .unwrap();
    scene["frequencies_hz"] = json!([2.45e9, 5.5e9, 6.5e9]);
    let nodes = nodes_at(&scene, &[[0., -0.0005, 0.002]]).unwrap();
    json!({"schema":SCHEMA,"family_id":"metamaterial-test","baseline_conductor_ids":scene["initial_conductor_ids"],"scene":scene,
        "settings":{"harp_mode":"direct","duration_ns":20.},"interior_nodes":nodes,"max_changed_tiles":2})
}
fn candidate(ids: &[&str]) -> Value {
    json!({"id":"edit","conductor_ids":ids})
}

#[test]
fn physical_antenna_edits_reuse_a_genuinely_smaller_local_operator() {
    let mut family = Family::from_manifest(&manifest()).unwrap();
    let a = family.plan(&candidate(&[])).unwrap();
    let p = a.prepare_forward(0).unwrap();
    let local = family.prepare_local(&a, &p).unwrap();
    assert!(local.is_reduction());
    let factors = local.reusable();
    let original_mask = p.mesh.pec.clone();
    drop(local);
    let b = family.plan(&candidate(&["front:4:2"])).unwrap();
    let p = b.prepare_forward(0).unwrap();
    assert_ne!(
        original_mask, p.mesh.pec,
        "edit must actually change physical conductor incidence"
    );
    let local = family.prepare_local(&b, &p).unwrap();
    assert!(factors.shares_factor_storage(&local.reusable()));
    assert_eq!(family.description()["full_grid_propagation_retained"], true);
    assert_eq!(family.description()["native_trajectory_qualified"], false);
    assert_eq!(b.steps_per_forward(), a.steps_per_forward());
    assert_eq!(b.frequencies(), a.frequencies());
}

#[test]
fn family_refuses_changed_physics_and_outside_edit_domain() {
    let mut family = Family::from_manifest(&manifest()).unwrap();
    for c in [
        candidate(&["unknown"]),
        candidate(&["bottom-ground"]),
        candidate(&["front:4:2", "front:5:2", "front:4:3"]),
        candidate(&["front:4:2", "front:4:2"]),
    ] {
        assert!(family.request(&c).is_err());
    }
    let plan = family.plan(&candidate(&[])).unwrap();
    let mut changed = family.request(&candidate(&[])).unwrap();
    changed["scene"]["materials"][0]["epsilon_r"] = json!(4.31);
    let (foreign, _) = ScenePlan::from_mode_request(
        &changed["scene"],
        Some(&changed["candidate"]),
        &changed["settings"],
    )
    .unwrap();
    let physical = foreign.prepare_forward(0).unwrap();
    assert!(family.prepare_local(&foreign, &physical).is_err());
    let physical = plan.prepare_forward(0).unwrap();
    assert!(
        family.prepare_local(&plan, &physical).is_ok(),
        "failed replacement must not poison admitted preparation"
    );
}

#[test]
fn family_partition_cannot_be_a_cavity_or_unrelated_air_cell() {
    let original = manifest();
    let mut changed = original.clone();
    changed["scene"]["id"] = json!("cavity");
    assert!(Family::from_manifest(&changed).is_err());
    let mut changed = original.clone();
    changed["interior_nodes"] = json!([[15, 15, 15]]);
    assert!(Family::from_manifest(&changed).is_err());
    let mut changed = original.clone();
    changed["interior_nodes"] = json!([[25, 20, 22]]);
    assert!(
        Family::from_manifest(&changed).is_err(),
        "editable surface intersection must fail before simulation"
    );
    let mut changed = original.clone();
    changed["max_changed_tiles"] = json!(0);
    assert!(Family::from_manifest(&changed).is_err());
    let mut changed = original;
    changed["settings"]["harp_mode"] = json!("reduced");
    assert!(Family::from_manifest(&changed).is_err());
}
