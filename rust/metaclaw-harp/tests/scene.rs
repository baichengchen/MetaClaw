use metaclaw_harp::{direct::Direct, scene::ScenePlan};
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
    use metaclaw_harp::scene::modes::{PreparedModes, Request};
    let scene = input();
    let mut settings = settings();
    settings["harp_mode"] = json!("hybrid_response");
    settings["native_response"] = json!({"schema":"metaclaw.harp-native-response/1",
        "interior_nodes":[[8,8,8]],"trajectory_complex_s_limit":0.03});
    assert!(ScenePlan::from_request(&scene, None, &settings).is_err());
    let (plan, policy) = ScenePlan::from_mode_request(&scene, None, &settings).unwrap();
    assert_eq!(policy.request(), Request::HybridResponse);
    let prepared = plan.prepare_forward(0).unwrap();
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
    let fresh = plan.prepare_forward(0).unwrap();
    let second = PreparedModes::prepare(&fresh, &policy, Some(&cached)).unwrap();
    assert!(
        local
            .local_preparation()
            .shares_factor_storage(second.local_preparation())
    );
    assert_eq!(local.basis(), second.basis());
    assert_eq!(local.receipt(), second.receipt());
    let mut changed = plan.prepare_forward(0).unwrap();
    changed.g_geometry[0] *= 1.01;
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
fn scene_mode_policy_keeps_family_routes_and_implicit_fields_closed() {
    use metaclaw_harp::scene::modes::Policy;
    for settings in [
        json!({"harp_mode":"reduced"}),
        json!({"harp_mode":"whole_device_rom"}),
        json!({"harp_mode":"hybrid","field_observer":{}}),
        json!({"harp_mode":17}),
        json!({"harp_mode":"adaptive","native_response":{"schema":"metaclaw.harp-native-response/1",
            "interior_nodes":[[3,3,3],[3,3,3]],"trajectory_complex_s_limit":0.03}}),
        json!({"harp_mode":"adaptive","native_response":{"schema":"metaclaw.harp-native-response/1",
            "interior_nodes":[[3,3,3]],"trajectory_complex_s_limit":0.04}}),
    ] {
        assert!(Policy::parse(&settings).is_err(), "{settings}");
    }
}
fn plan(s: &Value, c: Option<&Value>, v: &Value) -> ScenePlan {
    ScenePlan::from_request(s, c, v).unwrap()
}

#[test]
fn sampled_loss_preserves_source_geometry_roster_and_fresh_state() {
    let mut s = input();
    s["materials"][0]["loss"]["model"] = json!("per_frequency");
    let p = plan(&s, None, &settings());
    assert_eq!(p.scene, s);
    assert_eq!(p.forward_count(), 3);
    let a = p.prepare_forward(0).unwrap();
    let b = p.prepare_forward(2).unwrap();
    assert_eq!(a.mesh.pec, b.mesh.pec);
    assert_eq!(a.mesh.mass, b.mesh.mass);
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.g, b.g);
    assert_eq!(a.pulse, b.pulse);
    assert!(a.g.iter().all(|g| *g < 0.));
    assert!(
        a.mesh
            .loss
            .iter()
            .zip(&b.mesh.loss)
            .all(|(&x, &y)| (y - 3. * x).abs() <= 1e-14 * y.abs().max(1.))
    );
    assert_eq!(a.frequencies, vec![1e9]);
    assert_eq!(b.frequencies, vec![3e9]);
    assert!(p.prepare_forward(3).is_err());
    let mut d = Direct::new(a.config()).unwrap();
    d.advance(4).unwrap();
    let old = d.state().e.clone();
    d = Direct::new(a.config()).unwrap();
    assert!(d.state().e.iter().all(|v| *v == 0.));
    d.advance(4).unwrap();
    assert_eq!(d.state().e, old);
}
#[test]
fn nondispersive_scene_is_one_broadband_forward() {
    let mut s = input();
    s["materials"][0]["loss"] = json!({"kind":"conductivity","sigma_s_m":0.02});
    let p = plan(&s, None, &settings());
    assert_eq!(p.forward_count(), 1);
    assert_eq!(
        p.prepare_forward(0).unwrap().frequencies,
        vec![1e9, 2e9, 3e9]
    );
}
#[test]
fn fresh_candidate_mask_and_galvanic_short_refusal() {
    let s = input();
    let p = plan(&s, None, &settings());
    let a = p.prepare_forward(0).unwrap();
    let p = plan(
        &s,
        Some(&json!({"id":"edit","conductor_ids":["safe"]})),
        &settings(),
    );
    let b = p.prepare_forward(0).unwrap();
    assert!(
        b.mesh.pec.iter().map(|&v| usize::from(v)).sum::<usize>()
            > a.mesh.pec.iter().map(|&v| usize::from(v)).sum::<usize>()
    );
    assert!(
        ScenePlan::from_request(
            &s,
            Some(&json!({"id":"short","conductor_ids":["short"]})),
            &settings()
        )
        .unwrap_err_string()
        .contains("short")
    );
}

#[test]
fn catalogue_incidence_and_candidate_mask_match_actual_compiler() {
    let scene = input();
    let base = plan(&scene, None, &settings());
    let support = base.catalogue_support().unwrap();
    assert!(support.design_edges().windows(2).all(|w| w[0] < w[1]));
    assert!(support.fixed_pec_edges().windows(2).all(|w| w[0] < w[1]));
    assert!(support.terminal_edges()[0].contains_key("positive"));
    assert!(support.terminal_edges()[1].contains_key("negative"));
    assert!(support.terminal_nodes().iter().all(|n| !n.is_empty()));
    for ids in [vec![], vec!["safe".to_string()]] {
        let mask = support.candidate_mask(&ids).unwrap();
        let selected = plan(
            &scene,
            Some(&json!({"id":"edit","conductor_ids":ids})),
            &settings(),
        );
        let prepared = selected.prepare_forward(0).unwrap();
        let mut expected = vec![0u8; prepared.mesh.pec.len()];
        for edge in support.fixed_pec_edges().iter().chain(
            support
                .design_edges()
                .iter()
                .zip(mask)
                .filter_map(|(e, on)| on.then_some(e)),
        ) {
            let i = prepared
                .mesh
                .layout
                .electric_index(edge[0], [edge[1] as i32, edge[2] as i32, edge[3] as i32])
                .unwrap();
            expected[i] = 1;
        }
        assert_eq!(expected, prepared.mesh.pec);
    }
    for ids in [
        vec!["short"],
        vec!["positive"],
        vec!["unknown"],
        vec!["safe", "safe"],
    ] {
        assert!(
            support
                .candidate_mask(&ids.into_iter().map(str::to_owned).collect::<Vec<_>>())
                .is_err()
        );
    }
    assert_eq!(
        support.elements()["safe"],
        support.conductor_edges()["safe"]
            .iter()
            .filter(|e| !support.fixed_pec_edges().contains(e))
            .map(|e| support.design_edges().binary_search(e).unwrap())
            .collect::<Vec<_>>()
    );
    assert!(
        support
            .source_edges()
            .iter()
            .all(|&i| !support.candidate_mask(&[]).unwrap()[i])
    );
}
trait ErrorText {
    fn unwrap_err_string(self) -> String;
}
impl ErrorText for Result<ScenePlan, String> {
    fn unwrap_err_string(self) -> String {
        match self {
            Ok(_) => panic!("expected refusal"),
            Err(e) => e,
        }
    }
}
#[test]
fn closed_contract_rejects_hidden_replacements_and_budgets() {
    let s = input();
    for c in [
        json!({"id":"bad","conductor_ids":["positive"]}),
        json!({"id":"bad","conductor_ids":["safe","safe"]}),
        json!({"id":"bad","conductor_ids":["missing"]}),
    ] {
        assert!(ScenePlan::from_request(&s, Some(&c), &settings()).is_err());
    }
    for v in [
        json!({"harp_mode":"reduced"}),
        json!({"duration_ns":20,"time_steps":1}),
        json!({"host_memory_bytes":1024}),
        json!({"dt_scale":1.1}),
        json!({"source_amplitude":0}),
        json!({"source_phase_rad":4}),
        json!({"use_graph":false}),
        json!({"finite_conductor":{}}),
    ] {
        assert!(ScenePlan::from_request(&s, None, &v).is_err(), "{v}");
    }
    let mut x = s.clone();
    x["ports"][0]["representation"] = json!("uniform_tangential_electric_mode_v1");
    assert!(ScenePlan::from_request(&x, None, &settings()).is_err());
    let mut x = s.clone();
    x["conductors"][0]["constitutive_model"] = json!("finite_conductivity");
    assert!(ScenePlan::from_request(&x, None, &settings()).is_err());
    let mut x = s.clone();
    x["materials"][0]
        .as_object_mut()
        .unwrap()
        .remove("epsilon_r");
    x["materials"][0]["epsilon_r_diagonal"] = json!([3., 3., 3.]);
    assert!(ScenePlan::from_request(&x, None, &settings()).is_err());
}
#[test]
fn observer_roster_order_and_full_support_are_bound() {
    let mut s = input();
    s["materials"][0]["loss"]["model"] = json!("per_frequency");
    let mut v = settings();
    v["field_observer"] = json!({"schema":"metaclaw.harp-field-observer/1","points":[{"id":"p","position_m":[0.009,0.009,0.009]}],"components":["Hz","Ex"],"frequencies_hz":[2e9],"source_floor_abs_v_s":1e-30,"source_floor_relative":1e-6,"available_power_w":1.,"max_accumulator_bytes":1048576});
    let p = plan(&s, None, &v);
    assert!(p.prepare_forward(0).unwrap().observer.is_none());
    let b = p.prepare_forward(1).unwrap();
    assert_eq!(b.observer.as_ref().unwrap().magnetic, vec![true, false]);
    assert_eq!(b.observer_frequencies, vec![2e9]);
    Direct::new(b.config()).unwrap();
    v["field_observer"]["points"][0]["position_m"] = json!([0.0035, 0.0035, 0.004]);
    // The first RF frequency is unobserved, but must reject invalid support
    // before any forward can be dispatched.
    assert!(plan(&s, None, &v).prepare_forward(0).is_err());
    assert!(plan(&s, None, &v).prepare_forward(1).is_err());
    v["field_observer"]["frequencies_hz"] = json!([2.5e9]);
    assert!(ScenePlan::from_request(&s, None, &v).is_err());
}

#[test]
fn sparse_observer_roster_counts_only_requested_values_and_reuses_stencil() {
    let mut s = input();
    s["materials"][0]["loss"]["model"] = json!("per_frequency");
    s["frequencies_hz"] = json!(
        (0..121)
            .map(|i| 1e9 + i as f64 * 0.05e9)
            .collect::<Vec<_>>()
    );
    s["targets"][0]["stop_hz"] = json!(7e9);
    let mut v = settings();
    v["field_observer"] = json!({"schema":"metaclaw.harp-field-observer/1",
        "points":(0..49).map(|i|json!({"id":format!("p{i}"),"position_m":[0.009,0.009,0.009]})).collect::<Vec<_>>(),
        "components":["Ex","Ey","Ez","Hx","Hy","Hz"],"frequencies_hz":[1e9,4e9,7e9],
        "source_floor_abs_v_s":1e-30,"source_floor_relative":1e-6,"available_power_w":1.,"max_accumulator_bytes":14112});
    let p = plan(&s, None, &v);
    let a = p.prepare_forward(0).unwrap();
    let b = p.prepare_forward(120).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        a.observer.as_ref().unwrap(),
        b.observer.as_ref().unwrap()
    ));
    assert!(p.prepare_forward(1).unwrap().observer.is_none());
    assert_eq!(p.resource()["field_scalar_count"], 294);
    assert_eq!(p.source().frequency_hz, 4e9);
    assert_eq!(p.source().width_hz, 6e9);
    assert_eq!(p.effective_settings()["source_frequency_hz"], 4e9);
}
