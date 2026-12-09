use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};
fn input() -> Value {
    let a: Vec<_> = (0..=12).map(|i| i as f64 * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"physical-test","revision":0,"name":"PEC compiler regression","units":"m","provenance":{"scope":"unqualified small algebra fixture"},
        "materials":[{"id":"substrate","epsilon_r":3.2,"mu_r":1.,"loss":{"kind":"loss_tangent","tan_delta":0.02}}],
        "dielectrics":[{"id":"board","material_id":"substrate","bounds_m":[0.002,0.005,0.002,0.005,0.002,0.004]}],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.002,0.003,0.004,0.004]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.004,0.005,0.004,0.004]},
            {"id":"safe","kind":"sheet","role":"design","bounds_m":[0.005,0.006,0.004,0.005,0.004,0.004]},
            {"id":"short","kind":"sheet","role":"design","bounds_m":[0.002,0.003,0.003,0.004,0.004,0.004]}],
        "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],"integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0}],
        "frequencies_hz":[1e9,2e9,3e9],"targets":[{"id":"band","start_hz":1e9,"stop_hz":3e9,"max_s11_db":-10,"weight":1}],"mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}})
}
fn settings() -> Value {
    json!({"duration_ns":0.02})
}

#[test]
fn future_modes_preserve_direct_preparation_and_bind_reusable_factors() {
    use metaclaw_harp::scene::{float64::modes::PreparedModes, modes::Request};
    let scene = input();
    let mut settings = settings();
    settings["harp_mode"] = json!("hybrid_response");
    settings["native_response"] = json!({"schema":"metaclaw.harp-native-response/1",
        "interior_nodes":[[8,8,8]],"trajectory_complex_s_limit":0.03});
    assert!(ScenePlan::from_request(&scene, None, &settings).is_err());
    let (plan, policy) = ScenePlan::from_mode_request(&scene, None, &settings).unwrap();
    assert_eq!(policy.request(), Request::HybridResponse);
    let prepared = plan.prepare_forward_f64(0).unwrap();
    let local = PreparedModes::prepare(&prepared, &policy, None).unwrap();
    assert_eq!(
        local.config().coefficients.ie,
        prepared.config().coefficients.ie
    );
    assert_eq!(
        local.config().coefficients.pec,
        prepared.config().coefficients.pec
    );
    assert_ne!(local.config().pulse, prepared.config().pulse);
    assert!(local.rank() <= local.plan().unwrap().electric_indices().len());
    let cached = local.reusable();
    let fresh = plan.prepare_forward_f64(0).unwrap();
    let second = PreparedModes::prepare(&fresh, &policy, Some(&cached)).unwrap();
    assert!(local.factors().shares_factor_storage(second.factors()));
    assert_eq!(local.basis(), second.basis());
    assert_eq!(local.receipt()["factor_cache_hit"], false);
    assert_eq!(second.receipt()["factor_cache_hit"], true);
    assert_eq!(second.receipt()["trajectory_qualified"], false);
    let mut changed = plan.prepare_forward_f64(0).unwrap();
    changed.g[0] *= 1.01;
    assert!(PreparedModes::prepare(&changed, &policy, Some(&cached)).is_err());
    let cpml_settings = json!({"harp_mode":"hybrid","native_response":{
        "schema":"metaclaw.harp-native-response/1","interior_nodes":[[2,2,2]],
        "trajectory_complex_s_limit":0.03},"duration_ns":0.02});
    let (_, policy) = ScenePlan::from_mode_request(&scene, None, &cpml_settings).unwrap();
    // A changed policy cannot reuse a previously bound basis, even before its
    // physical support is checked.
    assert!(PreparedModes::prepare(&fresh, &policy, Some(&cached)).is_err());
}

#[test]
fn original_native_case_compiler_checks_clock_and_exact_pec_witness() {
    use metaclaw_harp::whole_device::window_native::compile_case;
    let scene = input();
    let mut scene = scene;
    scene["materials"][0]["loss"] = json!({"kind":"conductivity","sigma_s_m":0.});
    let plan = ScenePlan::from_request(&scene, None, &settings()).unwrap();
    let support = plan.catalogue_support().unwrap();
    let mut case = json!({"precision":"float64","scene":scene,"candidate":plan.candidate,"settings":settings(),"resource":plan.resource(),
        "native_mask":{"schema":"metaclaw.antenna-native-mask/1","design_edges":support.design_edges(),"fixed_pec_edges":support.fixed_pec_edges(),"selected":support.candidate_mask(&[]).unwrap()}});
    compile_case(&case, 1 << 30).unwrap();
    let mut compiled = case.clone();
    compiled["scene"]["excitations"] = json!([{"id":"drive","kind":"lumped_voltage","port_id":"P1","amplitude_v":1.,"phase_rad":0.}]);
    compiled["settings"]["source_amplitude"] = json!(1.);
    compiled["settings"]["source_phase_rad"] = json!(0.);
    compile_case(&compiled, 1 << 30).unwrap();
    compiled["settings"]["source_amplitude"] = json!(1.0000000000000002);
    assert!(compile_case(&compiled, 1 << 30).is_err());
    assert!(compile_case(&case, 1).is_err());
    let mut bad = case.clone();
    bad["native_mask"]["selected"][0] = json!(true);
    assert!(compile_case(&bad, 1 << 30).is_err());
    let mut bad = case.clone();
    bad["resource"]["required_time_steps_per_forward"] = json!(999);
    assert!(compile_case(&bad, 1 << 30).is_err());
    let mut bad = case.clone();
    bad["settings"]["device"] = json!("unknown");
    assert!(compile_case(&bad, 1 << 30).is_err());
    case["precision"] = json!("float32");
    assert!(compile_case(&case, 1 << 30).is_err());
}

#[test]
fn physical_cpu_candidates_measure_durable_outputs_and_keep_fresh_states_separate() {
    use metaclaw_harp::{scene::float64::candidates::Candidates, whole_device::window_payload};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let mut settings = settings();
    settings["harp_mode"] = json!("hybrid");
    let (plan, policy) = ScenePlan::from_mode_request(&input(), None, &settings).unwrap();
    let physical = plan.prepare_forward_f64(0).unwrap();
    let pool = Candidates::prepare(&physical, &policy, None, 8 << 20).unwrap();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .join(format!(
            "harp-fp64-candidate-test-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir(&dir).unwrap();
    let dir = dir.canonicalize().unwrap();
    let mut paths = vec![];
    let mut remaining = 1 << 20;
    let mut qualified = pool
        .qualify(
            |mode, output| {
                let path = dir.join(format!("{mode}.npz"));
                let bytes = window_payload::save_arrays(&path, output, &mut remaining)?;
                paths.push(path);
                Ok(json!({"bytes":bytes,"readback":true}))
            },
            || false,
        )
        .unwrap();
    assert_eq!(qualified.receipt()["planning_solve_count"], 2);
    assert_eq!(
        qualified.receipt()["reference_physical_steps"],
        2 * physical.pulse.len()
    );
    let fresh = qualified.take_fresh("direct").unwrap();
    assert!(qualified.take_fresh("direct").is_none());
    qualified
        .with_native("direct", |session| {
            let first = session.evaluate(|| false)?;
            let second = session.evaluate(|| false)?;
            assert_eq!(first["s11"], fresh["s11"]);
            assert_eq!(first["s11"], second["s11"]);
            assert_eq!(second["native"]["fresh_solve_count"], 2);
            Ok(())
        })
        .unwrap();
    assert!(
        qualified
            .with_native("whole_device_window", |_| Ok(()))
            .is_err()
    );
    for p in paths {
        std::fs::remove_file(p).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn original_no_executable_response_skips_speculative_full_trajectory_trials() {
    use metaclaw_harp::scene::float64::candidates::Candidates;
    let mut settings = settings();
    settings["harp_mode"] = json!("hybrid_response");
    let (plan, policy) = ScenePlan::from_mode_request(&input(), None, &settings).unwrap();
    let physical = plan.prepare_forward_f64(0).unwrap();
    let pool = Candidates::prepare(&physical, &policy, None, 8 << 20).unwrap();
    let mut qualified = pool
        .qualify(|_, _| panic!("no output expected"), || false)
        .unwrap();
    assert_eq!(qualified.receipt()["planning_solve_count"], 0);
    assert_eq!(qualified.receipt()["reference_physical_steps"], 0);
    assert!(qualified.take_fresh("direct").is_none());
    assert!(
        qualified
            .with_native("hybrid_response", |_| Ok(()))
            .is_err()
    );
}
