//! Cross-feature refusals are structural admission checks, not physics solves.
use metaclaw_harp::{
    Error,
    direct::{Direct, Threads},
    dispersive_scene::PreparedDispersion,
    float64::executor::{Direct as Direct64, Physics},
    scene::ScenePlan,
};
use serde_json::{Value, json};

const WALL_REFUSAL: &str = "Lumped elements with PMC or symmetry boundaries are not supported.";
const DISPERSION_REFUSAL: &str = "Lumped elements with dispersive materials are not supported.";

fn settings() -> Value {
    json!({"duration_ns":0.02})
}

fn plan(scene: &Value) -> Result<ScenePlan, String> {
    ScenePlan::from_request(scene, None, &settings())
}

#[test]
fn recording_rejects_unqualified_wall_element_and_dispersion_combinations() {
    let mut wall = ordinary();
    wall["boundary"] = json!({"type":"faces","padding_m":0.001,"faces":{
        "x_low":"pmc","x_high":"pml","y_low":"pml","y_high":"pml","z_low":"pml","z_high":"pml"}});
    let mut elements = ordinary();
    elements["lumped_elements"] = json!([load()]);
    let mut dielectric = ordinary();
    add_dielectric(&mut dielectric);
    let record = json!({"duration_ns":0.02,"port_record":true});
    ScenePlan::from_request(&ordinary(), None, &record).unwrap();
    for (scene, reason) in [
        (wall, "Port recording with PMC or symmetry boundaries is not supported."),
        (electric(), "Port recording with PMC or symmetry boundaries is not supported."),
        (elements, "Port recording with lumped elements is not supported."),
        (dielectric, "Port recording with dispersive materials is not supported."),
    ] {
        plan(&scene).unwrap();
        assert_eq!(ScenePlan::from_request(&scene, None, &record).err().unwrap(), reason);
    }
}

#[test]
fn spectral_products_refuse_wall_symmetry_and_element_combinations() {
    let mut wall = ordinary();
    wall["boundary"] = json!({"type":"faces","padding_m":0.001,"faces":{
        "x_low":"pmc","x_high":"pml","y_low":"pml","y_high":"pml","z_low":"pml","z_high":"pml"}});
    let mut elements = ordinary();
    elements["lumped_elements"] = json!([load()]);
    let radiation = json!({"duration_ns":0.02,"radiation":{}});
    ScenePlan::from_request(&ordinary(), None, &radiation).unwrap();
    for (scene, reason) in [
        (wall, "Radiation and spectral exports with PMC or symmetry boundaries are not supported."),
        (electric(), "Radiation and spectral exports with PMC or symmetry boundaries are not supported."),
        (elements, "Radiation and spectral exports with lumped elements are not supported."),
    ] {
        plan(&scene).unwrap();
        assert_eq!(ScenePlan::from_request(&scene, None, &radiation).err().unwrap(), reason);
    }
}

#[test]
fn multiport_only_physics_is_enforced_for_automatic_and_explicit_execution() {
    let mut wall = ordinary();
    wall["boundary"] = json!({"type":"faces","padding_m":0.001,"faces":{
        "x_low":"pmc","x_high":"pml","y_low":"pml","y_high":"pml","z_low":"pml","z_high":"pml"}});
    let mut elements = ordinary();
    elements["lumped_elements"] = json!([load()]);
    let mut dielectric = ordinary();
    add_dielectric(&mut dielectric);
    dielectric["materials"][0]["loss"] = json!({"kind":"loss_tangent","tan_delta":0.02});
    for (mut scene, settings, reason) in [
        (wall, settings(), "Multiport excitation with PMC or symmetry boundaries is not supported."),
        (electric(), settings(), "Multiport excitation with PMC or symmetry boundaries is not supported."),
        (elements, settings(), "Multiport excitation with lumped elements is not supported."),
        (dielectric, settings(), "Multiport excitation with dispersive materials is not supported."),
        (ordinary(), json!({"duration_ns":0.02,"port_record":true}),
            "Multiport excitation with retained port recording is not supported."),
        (ordinary(), json!({"duration_ns":0.02,"radiation":{}}),
            "Multiport excitation with radiation or spectral exports is not supported."),
    ] {
        let legacy = ScenePlan::from_request(&scene, None, &settings).unwrap();
        assert!(!legacy.requires_multiport());
        assert_eq!(legacy.prepare_multiport().err().unwrap(), reason);
        scene["ports"][0]["reference_ohm"] = json!(75.);
        assert_eq!(ScenePlan::from_request(&scene, None, &settings).err().unwrap(), reason);
    }
}

fn ordinary() -> Value {
    let a: Vec<_> = (0..=12).map(|i| f64::from(i) * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"feature-interactions","revision":0,
        "name":"Cross-feature admission fixture","units":"m","provenance":{"scope":"synthetic admission only"},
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

fn load() -> Value {
    json!({"id":"C1","kind":"c","c_f":1e-12,
        "from":[0.003,0.004,0.004],"to":[0.003,0.003,0.004]})
}

fn add_dielectric(scene: &mut Value) {
    scene["materials"] = json!([{"id":"substrate","epsilon_r":3.2,"mu_r":1.,
        "loss":{"kind":"debye","poles":[{"delta_epsilon":0.5,"tau_seconds":1e-10}]}}]);
    // This solid overlaps the capacitor's electric control volume.
    scene["dielectrics"] = json!([{"id":"board","material_id":"substrate",
        "bounds_m":[0.002,0.005,0.002,0.005,0.002,0.004]}]);
}

#[test]
fn ordinary_elements_and_causal_material_each_prepare_independently() {
    let mut scene = ordinary();
    scene["lumped_elements"] = json!([load()]);
    let p = plan(&scene).unwrap();
    assert_eq!(p.prepare_forward(0).unwrap().lumped_elements.len(), 1);
    assert_eq!(p.prepare_forward_f64(0).unwrap().lumped_elements.len(), 1);
    scene.as_object_mut().unwrap().remove("lumped_elements");
    add_dielectric(&mut scene);
    let p = plan(&scene).unwrap();
    assert!(!p.prepare_forward(0).unwrap().dispersive.unwrap().indices.is_empty());
    assert!(!p.prepare_forward_f64(0).unwrap().dispersive.unwrap().indices.is_empty());
}

#[test]
fn scene_refuses_elements_with_overlapping_causal_dielectric() {
    let mut scene = ordinary();
    add_dielectric(&mut scene);
    plan(&scene).unwrap().prepare_forward(0).unwrap();
    scene["lumped_elements"] = json!([load()]);
    assert_eq!(plan(&scene).err().unwrap(), DISPERSION_REFUSAL);
}

#[test]
fn scene_refuses_lumped_elements_with_implicit_dispersive_default() {
    let mut scene = ordinary();
    add_dielectric(&mut scene);
    scene["materials"][0]["loss"] = json!({"kind":"loss_tangent","tan_delta":0.02});
    assert_eq!(plan(&scene).unwrap().resource()["material_models"][0]["used_model"],
        "djordjevic_sarkar");
    scene["lumped_elements"] = json!([load()]);
    assert_eq!(plan(&scene).err().unwrap(), DISPERSION_REFUSAL);
    scene["materials"][0]["loss"]["model"] = json!("per_frequency");
    let plan = plan(&scene).unwrap();
    assert_eq!(plan.forward_count(), plan.frequencies().len());
    assert_eq!(plan.prepare_forward(0).unwrap().lumped_elements.len(), 1);
}

#[test]
fn scene_refuses_elements_with_undeclared_physical_pmc() {
    let mut scene = ordinary();
    scene["boundary"] = json!({"type":"faces","padding_m":0.001,"faces":{
        "x_low":"pmc","x_high":"pml","y_low":"pml","y_high":"pml","z_low":"pml","z_high":"pml"}});
    // Wall-only preparation proves that this is not an invalid PMC fixture.
    plan(&scene).unwrap().prepare_forward(0).unwrap();
    scene["lumped_elements"] = json!([load()]);
    assert_eq!(plan(&scene).err().unwrap(), WALL_REFUSAL);
}

fn magnetic() -> Value {
    let x: Vec<_> = (-1..=15).map(|i| (f64::from(i) + 0.5) * 0.001).collect();
    let yz: Vec<_> = (-10..=10).map(|i| f64::from(i) * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"interaction-symmetry","revision":0,
        "name":"Symmetry interaction fixture","units":"m","provenance":{"scope":"synthetic admission only"},
        "materials":[],"dielectrics":[],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.,0.0025,-0.006,-0.001,0.,0.]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.,0.0025,0.001,0.006,0.,0.]}],
        "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,
            "positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],
            "sheet_bounds_m":[0.,0.0025,-0.001,0.001,0.,0.],
            "integration_line_m":[[0.,0.001,0.],[0.,-0.001,0.]],"deembed_m":0}],
        "frequencies_hz":[1e9,2e9],"targets":[{"id":"band","start_hz":1e9,"stop_hz":2e9,"max_s11_db":-10,"weight":1}],
        "mesh":{"axes_m":{"x":x,"y":yz,"z":yz},"pml_cells":1},
        "boundary":{"type":"faces","padding_m":0.001,"faces":{
            "x_low":"pmc","x_high":"pec","y_low":"pec","y_high":"pec","z_low":"pec","z_high":"pec"}},
        "symmetry":{"plane":"x_low","kind":"magnetic"}})
}

fn electric() -> Value {
    let mut scene = magnetic();
    let xyz: Vec<_> = (-8..=8).map(|i| f64::from(i) * 0.001).collect();
    let y: Vec<_> = (0..=8).map(|i| f64::from(i) * 0.001).collect();
    scene["mesh"]["axes_m"] = json!({"x":xyz,"y":y,"z":xyz});
    scene["boundary"]["faces"]["x_low"] = json!("pec");
    scene["symmetry"] = json!({"plane":"y_low","kind":"electric"});
    scene["conductors"][0]["bounds_m"] = json!([-0.002,0.002,0.,0.,-0.001,0.001]);
    scene["conductors"][1]["bounds_m"] = json!([-0.002,0.002,0.001,0.006,0.,0.]);
    scene["ports"][0]["sheet_bounds_m"] = json!([-0.002,0.002,0.,0.001,0.,0.]);
    scene["ports"][0]["integration_line_m"] = json!([[0.,0.001,0.],[0.,0.,0.]]);
    scene
}

fn add_isolated_terminals(scene: &mut Value) -> Value {
    let magnetic = scene["symmetry"]["kind"] == "magnetic";
    let (x0, x1, x) = if magnetic {
        (0.0045, 0.0065, 0.0055)
    } else {
        (0.004, 0.006, 0.005)
    };
    for (id, z) in [("load_bottom", 0.002), ("load_top", 0.004)] {
        scene["conductors"].as_array_mut().unwrap().push(json!({
            "id":id,"kind":"sheet","role":"fixed",
            "bounds_m":[x0,x1,0.002,0.004,z,z]}));
    }
    json!({"id":"isolated_capacitor","kind":"c","c_f":1e-12,
        "positive_conductor_ids":["load_top"],"negative_conductor_ids":["load_bottom"],
        "from":[x,0.003,0.004],"to":[x,0.003,0.002]})
}

#[test]
fn scene_refuses_elements_with_both_declared_symmetry_kinds() {
    for mut scene in [magnetic(), electric()] {
        let element = add_isolated_terminals(&mut scene);
        let p = plan(&scene).unwrap();
        p.prepare_forward(0).unwrap();
        p.prepare_forward_f64(0).unwrap();
        // Added terminals are interior, isolated, and disjoint from P1.
        scene["lumped_elements"] = json!([element]);
        assert_eq!(plan(&scene).err().unwrap(), WALL_REFUSAL);
    }
}

#[test]
fn raw_directs_refuse_dispersion_with_elements_even_on_disjoint_support() {
    let mut scene = ordinary();
    scene["lumped_elements"] = json!([load()]);
    let p = plan(&scene).unwrap();
    let low = p.prepare_forward(0).unwrap();
    let high = p.prepare_forward_f64(0).unwrap();
    // These constructors admit each legacy/element binding before adding ADE.
    assert!(Direct::new(low.config()).is_ok());
    let (config64, physics64) = high.direct_binding();
    assert!(Direct64::with_physics(config64, physics64, usize::MAX).is_ok());
    let element_edge = low.lumped_elements[0].indices[0];
    let disjoint_edge = low.indices[0];
    assert!(!low.lumped_elements[0].indices.contains(&disjoint_edge));
    for edge in [element_edge, disjoint_edge] {
        // Synthetic constructor-only ADE descriptor; no time step is executed.
        let d = PreparedDispersion {
            indices: vec![edge], offsets: vec![0, 1], a: vec![0.5], b: vec![0.1],
            inverse_denominator: vec![1. / 1.1],
        };
        let mut empty32 = low.config();
        empty32.lumped_elements = &[];
        assert!(Direct::with_dispersion(empty32, &d, Threads::exact(1).unwrap()).is_ok());
        assert!(matches!(
            Direct::with_dispersion(low.config(), &d, Threads::exact(1).unwrap()),
            Err(Error::UnsupportedCombination)
        ));
        let (config64, physics64) = high.direct_binding();
        let empty64 = Physics { lumped_elements: &[], ..physics64 };
        assert!(Direct64::with_physics_and_dispersion(config64, empty64, Some(&d), usize::MAX).is_ok());
        assert!(matches!(
            Direct64::with_physics_and_dispersion(config64, physics64, Some(&d), usize::MAX),
            Err(Error::UnsupportedCombination)
        ));
    }
}


#[test]
fn incremental_reuse_refuses_unkeyed_physics_before_staging() {
    use metaclaw_harp::scene::incremental::PreparedSession64;
    let mut wall = ordinary();
    wall["boundary"] = json!({"type":"faces","padding_m":0.001,"faces":{
        "x_low":"pmc","x_high":"pml","y_low":"pml","y_high":"pml","z_low":"pml","z_high":"pml"}});
    let mut elements = ordinary();
    elements["lumped_elements"] = json!([load()]);
    let mut ports = ordinary();
    ports["ports"][0]["reference_ohm"] = json!(75.);
    let mut implicit = ordinary();
    add_dielectric(&mut implicit);
    implicit["materials"][0]["loss"] = json!({"kind":"loss_tangent","tan_delta":0.02});
    let base = PreparedSession64::new(plan(&ordinary()).unwrap()).unwrap();
    for (scene, reason) in [
        (wall, "Incremental reuse does not support magnetic walls or symmetry planes."),
        (electric(), "Incremental reuse does not support magnetic walls or symmetry planes."),
        (elements, "Incremental reuse does not support lumped elements."),
        (ports, "Incremental reuse does not support plane-wave or multiport excitation."),
        (implicit, "Incremental reuse does not support dispersive material poles."),
    ] {
        assert_eq!(PreparedSession64::new(plan(&scene).unwrap()).err().unwrap(), reason);
        assert_eq!(base.stage(base.revision(), plan(&scene).unwrap(), false).err().unwrap(), reason);
    }
    let record = json!({"duration_ns":0.02,"port_record":true});
    let plan = ScenePlan::from_request(&ordinary(), None, &record).unwrap();
    assert_eq!(base.stage(base.revision(), plan, true).err().unwrap(),
        "Incremental reuse does not support retained port recording or spectral exports.");
    assert_eq!(base.revision(), 0);
}


#[test]
fn multi_device_refuses_unqualified_physics_at_host_admission() {
    use metaclaw_harp::{multi_gpu::scene_slab::{PHYSICS_REFUSAL, PORT_REFUSAL}, scene::multi_device};
    let settings = json!({"duration_ns":0.02,"multi_device":{
        "schema":"metaclaw.harp-multi-device/1","devices":[0,1]
    }});
    let slab = ScenePlan::from_request(&ordinary(), None, &settings).unwrap();
    assert_eq!(slab.prepare_multiport().err().unwrap(),
        "Driven multiport execution does not support multi-device propagation.");
    for scene in [
        json!({"ports":[{"type":"wave"}]}),
        json!({"excitation":{"type":"plane_wave"}}),
    ] {
        assert_eq!(multi_device::parse(&settings, &scene).unwrap_err(),
            multi_device::EXCITATION_REFUSAL);
    }
    let wave = json!({"ports":[{"type":"wave"}]});
    assert_eq!(metaclaw_harp::wave_port::scene::WaveScenePlan::from_request(&wave, None, &settings)
        .err().unwrap(), multi_device::EXCITATION_REFUSAL);
    let mut wall = ordinary();
    wall["boundary"] = json!({"type":"faces","padding_m":0.001,"faces":{
        "x_low":"pmc","x_high":"pml","y_low":"pml","y_high":"pml","z_low":"pml","z_high":"pml"}});
    let mut elements = ordinary();
    elements["lumped_elements"] = json!([load()]);
    let mut ports = ordinary();
    ports["ports"][0]["reference_ohm"] = json!(75.);
    let mut explicit = ordinary();
    add_dielectric(&mut explicit);
    let mut implicit = explicit.clone();
    implicit["materials"][0]["loss"] = json!({"kind":"loss_tangent","tan_delta":0.02});
    assert_eq!(plan(&implicit).unwrap().resource()["material_models"][0]["used_model"],
        "djordjevic_sarkar");
    for (scene, reason) in [
        (wall, multi_device::WALL_REFUSAL), (electric(), multi_device::WALL_REFUSAL),
        (elements, multi_device::LUMPED_REFUSAL), (ports, PORT_REFUSAL),
        (explicit, PHYSICS_REFUSAL), (implicit, PHYSICS_REFUSAL),
    ] {
        assert_eq!(ScenePlan::from_request(&scene, None, &settings).err().unwrap(), reason);
    }
    let mut settings = settings;
    settings["radiation"] = json!({});
    assert_eq!(ScenePlan::from_request(&ordinary(), None, &settings).err().unwrap(),
        multi_device::EXPORT_REFUSAL);
}
