//! Synthetic contract/clock tests only; physical slab/patch gates run on CUDA.
use metaclaw_harp::{
    direct::{Direct, State, Threads},
    dispersive::{DebyeMaterial, DebyePole},
    dispersive_scene::PreparedDispersion,
    physical::{Material, PhysicalMesh, Solid},
    scene::ScenePlan,
};
use serde_json::{Value, json};

fn input() -> Value {
    let a: Vec<_> = (0..=12).map(|i| i as f64 * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"dispersion-test","revision":0,"name":"Synthetic ADE contract fixture","units":"m","provenance":{"scope":"small arithmetic fixture; no physical qualification"},
        "materials":[{"id":"substrate","epsilon_r":3.2,"mu_r":1.,"loss":{"kind":"loss_tangent","tan_delta":0.02}}],
        "dielectrics":[{"id":"board","material_id":"substrate","bounds_m":[0.002,0.005,0.002,0.005,0.002,0.004]}],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.002,0.003,0.004,0.004]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.004,0.005,0.004,0.004]}],
        "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],"integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0}],
        "frequencies_hz":[1e9,2e9,3e9],"targets":[{"id":"band","start_hz":1e9,"stop_hz":3e9,"max_s11_db":-10,"weight":1}],"mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}})
}
fn settings() -> Value {
    json!({"duration_ns":0.02})
}
fn debye() -> Value {
    json!({"kind":"debye","poles":[{"delta_epsilon":0.5,"tau_seconds":1e-10},{"delta_epsilon":0.2,"tau_seconds":1e-9}]})
}
fn ds() -> Value {
    json!({"kind":"djordjevic_sarkar","eps_r":3.2,"tan_delta":0.02,"at_hz":2e9,"f_low_hz":1e9,"f_high_hz":3e9})
}
fn error(scene: &Value, settings: &Value) -> String {
    match ScenePlan::from_request(scene, None, settings) {
        Err(e) => e,
        Ok(plan) => match plan.prepare_forward(0) {
            Err(e) => e,
            Ok(_) => panic!("expected refusal"),
        },
    }
}
fn bits(state: &State) -> Vec<u64> {
    let mut out = Vec::new();
    for values in [&state.e, &state.h, &state.he, &state.hh] {
        out.extend(values.iter().map(|v| v.to_bits() as u64));
    }
    out.extend(state.port.iter().map(|v| v.to_bits()));
    out.extend(state.history.iter().flatten().map(|v| v.to_bits()));
    out.extend(state.copper.iter().map(|v| v.to_bits()));
    for values in [&state.port_dft, &state.observer_dft, &state.surface_dft] {
        out.extend(values.iter().flat_map(|v| [v.re.to_bits(), v.im.to_bits()]));
    }
    out.extend(&state.observer_samples);
    out.push(state.completed_steps as u64);
    out
}

#[test]
fn legacy_loss_remains_frequency_specific_and_empty_ade_is_bit_identical() {
    let mut scene = input();
    scene["materials"][0]["loss"]["model"] = json!("per_frequency");
    let plan = ScenePlan::from_request(&scene, None, &settings()).unwrap();
    assert_eq!(plan.forward_count(), 3);
    assert!(plan.is_frequency_specific_loss());
    let prepared = plan.prepare_forward(0).unwrap();
    assert!(prepared.dispersive.is_none());
    let empty = PreparedDispersion {
        indices: vec![],
        offsets: vec![0],
        a: vec![],
        b: vec![],
        inverse_denominator: vec![],
    };
    let mut legacy = Direct::new(prepared.config()).unwrap();
    let mut wrapped =
        Direct::with_dispersion(prepared.config(), &empty, Threads::exact(1).unwrap()).unwrap();
    let mut e = vec![0.; prepared.mesh.layout.count(true)];
    for (i, v) in e.iter_mut().enumerate() {
        if prepared.mesh.pec[i] == 0 {
            *v = (i % 17) as f32 * 1e-5;
        }
    }
    let h = vec![1e-6; prepared.mesh.layout.count(false)];
    let he = vec![0.; 2 * e.len()];
    let hh = vec![0.; 2 * h.len()];
    for engine in [&mut legacy, &mut wrapped] {
        engine.initialize_fields(&e, &h, &he, &hh, &[]).unwrap();
        engine.advance(8).unwrap();
    }
    assert_eq!(bits(legacy.state()), bits(wrapped.state()));
}

#[test]
fn ds_explicit_and_loss_tangent_opt_in_are_the_same_one_forward_material() {
    let mut explicit = input();
    explicit["materials"][0]["loss"] = ds();
    let p = ScenePlan::from_request(&explicit, None, &settings()).unwrap();
    assert_eq!(p.forward_count(), 1);
    assert!(!p.is_frequency_specific_loss());
    assert_eq!(p.resource()["forward_count"], 1);
    let a = p.prepare_forward(0).unwrap();
    assert_eq!(a.frequencies, vec![1e9, 2e9, 3e9]);
    let mut opt = input();
    opt["materials"][0]["loss"] = json!({"kind":"loss_tangent","tan_delta":0.02,"model":"djordjevic_sarkar","at_hz":2e9,"f_low_hz":1e9,"f_high_hz":3e9});
    let q = ScenePlan::from_request(&opt, None, &settings()).unwrap();
    assert_eq!(q.forward_count(), 1);
    let b = q.prepare_forward(0).unwrap();
    assert_eq!(a.mesh.mass, b.mesh.mass);
    assert_eq!(a.ca, b.ca);
    assert_eq!(a.cb, b.cb);
    assert_eq!(a.dispersive, b.dispersive);
    assert!(a.dispersive.as_ref().unwrap().indices.len() < a.mesh.layout.count(true));
}

#[test]
fn default_loss_is_one_forward_with_frozen_parameters_and_visible_decision() {
    let scene = input();
    let plan = ScenePlan::from_request(&scene, None, &settings()).unwrap();
    assert_eq!(plan.forward_count(), 1);
    assert_eq!(plan.resource()["forward_count"], 1);
    assert_eq!(plan.resource()["seconds"], 600.);
    let model = &plan.resource()["material_models"][0];
    assert_eq!(model["requested_model"], "default");
    assert_eq!(model["used_model"], "djordjevic_sarkar");
    assert_eq!(model["at_hz"].as_f64().unwrap(), 1e9_f64.sqrt() * 3e9_f64.sqrt());
    assert_eq!(model["f_low_hz"], 1e9);
    assert_eq!(model["f_high_hz"], 3e9);
    assert!(model["reason"].as_str().unwrap().contains("defaults"));
    let prepared = plan.prepare_forward(0).unwrap();
    assert_eq!(prepared.frequencies, vec![1e9, 2e9, 3e9]);
    assert!(prepared.dispersive.is_some());
    let mut anchored = scene.clone();
    anchored["materials"][0]["loss"]["at_hz"] = json!(2.2e9);
    let anchored = ScenePlan::from_request(&anchored, None, &settings()).unwrap();
    assert_eq!(anchored.resource()["material_models"][0]["at_hz"], 2.2e9);
}

#[test]
fn default_sparse_observer_is_one_complete_broadband_forward() {
    let mut settings = settings();
    settings["field_observer"] = json!({"schema":"metaclaw.harp-field-observer/1",
        "points":[{"id":"p","position_m":[0.009,0.009,0.009]}],"components":["Hz","Ex"],
        "frequencies_hz":[2e9],"source_floor_abs_v_s":1e-30,"source_floor_relative":1e-6,
        "available_power_w":1.,"max_accumulator_bytes":1048576});
    let plan = ScenePlan::from_request(&input(), None, &settings).unwrap();
    assert_eq!(plan.forward_count(), 1);
    let prepared = plan.prepare_forward(0).unwrap();
    assert_eq!(prepared.frequencies, vec![1e9, 2e9, 3e9]);
    assert_eq!(prepared.observer_frequencies, vec![2e9]);
    assert_eq!(plan.prepare_forward_f64(0).unwrap().observer_frequencies, vec![2e9]);
}

#[test]
fn fallbacks_name_the_blocker_and_preserve_frequency_specific_loss() {
    for (key, value, reason) in [
        ("power_outputs", json!(true), "power outputs"),
        ("finite_conductor", json!({"method":"surface_admittance"}), "surface copper"),
    ] {
        let mut settings = settings();
        settings[key] = value;
        let plan = ScenePlan::from_request(&input(), None, &settings).unwrap();
        assert_eq!(plan.forward_count(), 3);
        assert_eq!(plan.resource()["material_models"][0]["used_model"], "per_frequency");
        assert!(plan.resource()["material_models"][0]["reason"].as_str().unwrap().contains(reason));
    }
    for mode in ["hybrid", "hybrid_response", "adaptive"] {
        let mut settings = settings();
        settings["harp_mode"] = json!(mode);
        let (plan, _) = ScenePlan::from_mode_request(&input(), None, &settings).unwrap();
        assert_eq!(plan.forward_count(), 3);
        assert_eq!(plan.resource()["material_models"][0]["used_model"], "per_frequency");
        assert!(plan.resource()["material_models"][0]["reason"].as_str().unwrap().contains("local"));
    }
}

#[test]
fn default_passive_fit_refusal_is_an_explicit_legacy_fallback() {
    let mut scene = input();
    scene["materials"][0]["loss"]["tan_delta"] = json!(10.);
    let plan = ScenePlan::from_request(&scene, None, &settings()).unwrap();
    assert_eq!(plan.forward_count(), 3);
    let model = &plan.resource()["material_models"][0];
    assert_eq!(model["used_model"], "per_frequency");
    assert!(model["reason"].as_str().unwrap().contains("passive Djordjevic-Sarkar fit was refused"));
    let prepared = plan.prepare_forward(0).unwrap();
    assert!(prepared.dispersive.is_none());
    assert!(prepared.mesh.loss.iter().any(|&v| v > 0.));
}

#[test]
fn board_provenance_retains_legacy_grouping_and_coefficients() {
    let mut board = input();
    board["provenance"]["source_schema"] = json!(metaclaw_harp::layout_em::BOARD_INPUT_SCHEMA);
    let plan = ScenePlan::from_request(&board, None, &settings()).unwrap();
    assert_eq!(plan.forward_count(), 3);
    assert!(plan.resource().get("material_models").is_none());
    let a = plan.prepare_forward(1).unwrap();
    let mut legacy = input();
    legacy["materials"][0]["loss"]["model"] = json!("per_frequency");
    let legacy = ScenePlan::from_request(&legacy, None, &settings()).unwrap();
    let b = legacy.prepare_forward(1).unwrap();
    assert_eq!(a.ca, b.ca);
    assert_eq!(a.cb, b.cb);
    assert_eq!(a.mesh.mass, b.mesh.mass);
    assert_eq!(a.mesh.loss, b.mesh.loss);
    assert_eq!(a.pulse, b.pulse);
}

#[test]
fn malformed_loss_contracts_remain_refused() {
    for loss in [
        json!({"kind":"loss_tangent","tan_delta":-1.}),
        json!({"kind":"loss_tangent","tan_delta":"0.02"}),
        json!({"kind":"loss_tangent","tan_delta":0.02,"model":false}),
        json!({"kind":"loss_tangent","tan_delta":0.02,"model":"djordjevic_sarkar"}),
        json!({"kind":"loss_tangent","tan_delta":0.02,"at_hz":null}),
        json!({"kind":"loss_tangent","tan_delta":0.02,"f_low_hz":2e9}),
        json!({"kind":"loss_tangent","tan_delta":0.02,"f_high_hz":1e308}),
        json!({"kind":"loss_tangent","tan_delta":0.02,"f_low_hz":5e-324}),
        json!({"kind":"loss_tangent","tan_delta":0.02,"model":"per_frequency","at_hz":2e9}),
        json!({"kind":"loss_tangent","tan_delta":0.02,"extra":0}),
    ] {
        let mut scene = input();
        scene["materials"][0]["loss"] = loss;
        assert!(ScenePlan::from_request(&scene, None, &settings()).is_err());
    }
}

#[test]
fn blocked_explicit_model_still_refuses_unrepresentable_frequency_metadata() {
    for (key, value) in [("f_high_hz", 1e308), ("f_low_hz", 5e-324)] {
        let mut scene = input();
        scene["materials"][0]["loss"] = json!({"kind":"loss_tangent","tan_delta":0.02,
            "model":"djordjevic_sarkar","at_hz":2e9,"f_low_hz":1e9,"f_high_hz":3e9});
        scene["materials"][0]["loss"][key] = json!(value);
        let mut settings = settings();
        settings["power_outputs"] = json!(true);
        assert!(ScenePlan::from_request(&scene, None, &settings).is_err());
    }
}


#[test]
fn debye_fresh_reset_replays_all_observed_state_bits() {
    let mut scene = input();
    scene["materials"][0]["loss"] = debye();
    let plan = ScenePlan::from_request(&scene, None, &settings()).unwrap();
    let prepared = plan.prepare_forward(0).unwrap();
    let d = prepared.dispersive.as_ref().unwrap();
    assert!(d.indices.iter().all(|&i| prepared.mesh.pec[i] == 0));
    let mut engine =
        Direct::with_dispersion(prepared.config(), d, Threads::exact(1).unwrap()).unwrap();
    engine.advance(8).unwrap();
    let first = bits(engine.state());
    engine.reset();
    engine.advance(8).unwrap();
    assert_eq!(first, bits(engine.state()));
    assert!(engine.is_finite());
    assert!(first.iter().any(|&v| v != 0));
}

#[test]
fn dispersed_control_volumes_are_sparse_and_overlap_weighted() {
    let model = DebyeMaterial {
        epsilon_inf: 2.,
        poles: vec![DebyePole {
            delta_epsilon: 4.,
            tau_seconds: 1e-9,
        }],
        fit: None,
    };
    let axis = vec![0., 1., 2., 3., 4.];
    let solids = vec![Solid {
        id: "box".into(),
        material: 0,
        bounds: [1., 3., 1., 3., 1., 3.],
    }];
    let mesh = PhysicalMesh::compile(
        [axis.clone(), axis.clone(), axis],
        &[Material {
            id: "box".into(),
            epsilon_r: [2.; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.,
        }],
        &solids,
        &[],
    )
    .unwrap();
    let dt = 1e-10;
    let d =
        PreparedDispersion::from_materials(&mesh, &[Some(model.clone())], &solids, dt, [[0, 0]; 3])
            .unwrap();
    d.validate(mesh.layout.count(true)).unwrap();
    assert!(d.indices.len() < mesh.layout.count(true));
    assert_eq!(d.a.len(), d.indices.len());
    let half = mesh.layout.electric_index(0, [1, 1, 2]).unwrap();
    let full = mesh.layout.electric_index(0, [1, 2, 2]).unwrap();
    let half_slot = d.indices.binary_search(&half).unwrap();
    let full_slot = d.indices.binary_search(&full).unwrap();
    let raw = model.poles[0].coefficients(dt).unwrap();
    assert!((d.b[half_slot] - raw.b * 0.5 / 1.5).abs() < 1e-15);
    assert!((d.b[full_slot] - raw.b / 2.).abs() < 1e-15);
    let mut ca = vec![1.; mesh.layout.count(true)];
    let mut cb = vec![dt; mesh.layout.count(true)];
    d.install_f64(&mut ca, &mut cb, dt, &mesh.loss);
    let beta = d.b[half_slot];
    assert!((ca[half] - (1. - beta) / (1. + beta)).abs() < 1e-15);
    assert!((cb[half] - dt / (1. + beta)).abs() < 1e-25);
}

#[test]
fn unsupported_combinations_and_unknown_material_fields_fail_closed() {
    let mut scene = input();
    scene["materials"][0]["loss"] = debye();
    for (key, value, part) in [
        ("power_outputs", json!(true), "power"),
        (
            "finite_conductor",
            json!({"method":"surface_admittance"}),
            "surface copper",
        ),
    ] {
        let mut s = settings();
        s[key] = value;
        assert!(error(&scene, &s).to_lowercase().contains(part), "{key}");
    }
    for mode in ["hybrid", "hybrid_response", "adaptive"] {
        let mut s = settings();
        s["harp_mode"] = json!(mode);
        assert!(ScenePlan::from_mode_request(&scene, None, &s).is_err());
    }
    let mut cpml = scene.clone();
    cpml["dielectrics"][0]["bounds_m"][0] = json!(0.);
    let plan = ScenePlan::from_request(&cpml, None, &settings()).unwrap();
    assert_eq!(plan.cpml_effective()["dispersive_overlap"]["supported"], true);
    assert!(plan.prepare_forward(0).is_ok());
    let mut unknown = scene.clone();
    unknown["materials"][0]["loss"]["hidden"] = json!(1);
    assert!(ScenePlan::from_request(&unknown, None, &settings()).is_err());
    let mut metadata = input();
    metadata["materials"][0]["loss"]["model"] = json!("unknown");
    assert!(error(&metadata, &settings()).contains("unsupported"));
    let mut outside = input();
    outside["materials"][0]["loss"] = ds();
    outside["materials"][0]["loss"]["f_high_hz"] = json!(2.5e9);
    assert!(ScenePlan::from_request(&outside, None, &settings()).is_err());
}

// The retained BND fixture has a uniform guard/adjacent interval at its PMC
// plane and a tangential feed with the admitted magnetic image convention.
fn boundary_magnetic_input() -> Value {
    let x: Vec<_> = (-1..=15).map(|i| (f64::from(i) + 0.5) * 0.001).collect();
    let yz: Vec<_> = (-10..=10).map(|i| f64::from(i) * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"dispersion-boundary-test","revision":0,"name":"Boundary combination admission fixture","units":"m","provenance":{"scope":"synthetic admission only"},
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

#[test]
fn causal_dielectric_with_pmc_has_an_explicit_preparation_refusal() {
    let mut scene = input();
    scene["boundary"] = json!({"type":"faces","padding_m":0.001,"faces":{
        "x_low":"pmc","x_high":"pml","y_low":"pml","y_high":"pml","z_low":"pml","z_high":"pml"}});
    let reason = "Dispersive materials with PMC or symmetry boundaries are not supported.";
    assert_eq!(ScenePlan::from_request(&scene, None, &settings()).err().unwrap(), reason);
    // Select the pre-DSDEF conductivity model for the admitted control.
    scene["materials"][0]["loss"]["model"] = json!("per_frequency");
    ScenePlan::from_request(&scene, None, &settings()).unwrap();
    scene["materials"][0]["loss"] = debye();
    assert_eq!(
        ScenePlan::from_request(&scene, None, &settings()).err().unwrap(),
        reason
    );
}

#[test]
fn causal_dielectric_with_electric_pec_symmetry_has_an_explicit_refusal() {
    let mut scene = boundary_magnetic_input();
    let xyz: Vec<_> = (-8..=8).map(|i| f64::from(i) * 0.001).collect();
    let y: Vec<_> = (0..=8).map(|i| f64::from(i) * 0.001).collect();
    scene["mesh"]["axes_m"] = json!({"x":xyz,"y":y,"z":xyz});
    scene["boundary"]["faces"]["x_low"] = json!("pec");
    scene["symmetry"] = json!({"plane":"y_low","kind":"electric"});
    scene["conductors"][0]["bounds_m"] = json!([-0.002,0.002,0.,0.,-0.001,0.001]);
    scene["conductors"][1]["bounds_m"] = json!([-0.002,0.002,0.001,0.006,0.,0.]);
    scene["ports"][0]["sheet_bounds_m"] = json!([-0.002,0.002,0.,0.001,0.,0.]);
    scene["ports"][0]["integration_line_m"] = json!([[0.,0.001,0.],[0.,0.,0.]]);
    scene["materials"] = json!([{"id":"substrate","epsilon_r":3.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.}}]);
    scene["dielectrics"] = json!([{"id":"board","material_id":"substrate","bounds_m":[-0.002,0.002,0.002,0.003,-0.001,0.001]}]);
    let admitted = ScenePlan::from_request(&scene, None, &settings()).unwrap();
    assert_eq!(admitted.port_resistance_ohm(), 25.);
    scene["materials"][0]["loss"] = debye();
    assert_eq!(
        ScenePlan::from_request(&scene, None, &settings()).err().unwrap(),
        "Dispersive materials with PMC or symmetry boundaries are not supported."
    );
}

#[test]
fn nondispersive_magnetic_boundary_still_prepares() {
    let scene = boundary_magnetic_input();
    let plan = ScenePlan::from_request(&scene, None, &settings()).unwrap();
    assert_eq!(plan.port_resistance_ohm(), 100.);
    let prepared = plan.prepare_forward(0).unwrap();
    assert!(prepared.dispersive.is_none());
    assert_eq!(prepared.config().resistance, 100.);
}
