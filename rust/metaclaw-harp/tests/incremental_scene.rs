use metaclaw_harp::scene::{ScenePlan, float64::PreparedScene64, incremental::PreparedSession64};
use serde_json::{Value, json};

fn request() -> Value {
    let mut r: Value = serde_json::from_str(include_str!(
        "../../metaclaw-cuda/examples/support/scene_mode_fixture.json"
    ))
    .unwrap();
    r["scene"]["materials"][0]["loss"] = json!({"kind":"conductivity","sigma_s_m":0.02});
    r["settings"]
        .as_object_mut()
        .unwrap()
        .remove("native_response");
    r["settings"]["harp_mode"] = json!("direct");
    r["settings"]["field_observer"]["frequencies_hz"] = r["scene"]["frequencies_hz"].clone();
    r
}
fn plan(r: &Value) -> ScenePlan {
    ScenePlan::from_request(&r["scene"], Some(&r["candidate"]), &r["settings"]).unwrap()
}
fn same(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
}
fn exact(a: &PreparedScene64, b: &PreparedScene64) {
    assert_eq!(a.mesh.layout, b.mesh.layout);
    for (a, b) in [
        (&a.mesh.widths, &b.mesh.widths),
        (&a.mesh.ie, &b.mesh.ie),
        (&a.mesh.sh, &b.mesh.sh),
        (&a.mesh.mass, &b.mesh.mass),
        (&a.mesh.loss, &b.mesh.loss),
        (&a.mesh.copper_loss, &b.mesh.copper_loss),
        (&a.mesh.dielectric_loss, &b.mesh.dielectric_loss),
        (&a.ca, &b.ca),
        (&a.cb, &b.cb),
        (&a.profiles, &b.profiles),
        (&a.g, &b.g),
        (&a.pulse, &b.pulse),
        (&a.frequencies, &b.frequencies),
    ] {
        same(a, b);
    }
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.mesh.pec, b.mesh.pec);
    assert_eq!(a.mesh.h_excluded, b.mesh.h_excluded);
    assert_eq!(
        a.mesh.minimum_epsilon.to_bits(),
        b.mesh.minimum_epsilon.to_bits()
    );
    assert_eq!(a.mesh.minimum_mu.to_bits(), b.mesh.minimum_mu.to_bits());
    assert_eq!(a.dt.to_bits(), b.dt.to_bits());
    let (a, b) = (a.observer.as_ref().unwrap(), b.observer.as_ref().unwrap());
    assert_eq!(a.offsets, b.offsets);
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.magnetic, b.magnetic);
    same(&a.coefficients, &b.coefficients);
}

#[test]
fn no_op_source_material_geometry_and_mask_match_independent_fresh() {
    let r = request();
    let mut session = PreparedSession64::new(plan(&r)).unwrap();
    for edit in 0..5 {
        let mut next = r.clone();
        match edit {
            1 => next["settings"]["source_amplitude"] = json!(0.5),
            2 => {
                next["scene"]["materials"][0]["epsilon_r"] = json!(2.7);
                next["scene"]["materials"][0]["mu_r"] = json!(1.2);
            }
            3 => next["scene"]["dielectrics"][0]["bounds_m"][1] = json!(0.006),
            4 => next["candidate"]["conductor_ids"] = json!(["safe"]),
            _ => (),
        }
        let stage = session
            .stage(session.revision(), plan(&next), false)
            .unwrap();
        assert!(
            stage.record.fallback_reason.is_none(),
            "{:?}",
            stage.record.fallback_reason
        );
        let fresh = plan(&next).prepare_forward_f64(0).unwrap();
        exact(stage.prepared(), &fresh);
        let changed = &stage.record.electric_coefficients;
        for i in 0..fresh.mesh.mass.len() {
            if !changed.contains(&i) {
                assert_eq!(
                    session.prepared().mesh.mass[i].to_bits(),
                    fresh.mesh.mass[i].to_bits()
                );
            }
        }
        assert!(stage.record.to_json()["execution_evidence"]["field_state_reused"] == false);
        session.commit(stage).unwrap();
    }
}

#[test]
fn fresh_fallback_and_stale_transactions_preserve_accepted_snapshot() {
    let r = request();
    let mut session = PreparedSession64::new(plan(&r)).unwrap();
    for key in ["dt_scale", "pml_profile", "port_polarity"] {
        let mut changed = r.clone();
        if key == "dt_scale" {
            changed["settings"][key] = json!(0.75);
        } else if key == "pml_profile" {
            changed["settings"][key] =
                json!({"reflection":1e-7,"kappa_max":5.,"grading_order":3.,"alpha_max":0.});
        } else {
            changed["scene"]["ports"][0]["integration_line_m"] =
                json!([[0.0045, 0.003, 0.004], [0.0045, 0.004, 0.004]]);
            changed["scene"]["ports"][0]["positive_conductor_ids"] = json!(["negative"]);
            changed["scene"]["ports"][0]["negative_conductor_ids"] = json!(["positive"]);
        }
        let stage = session.stage(0, plan(&changed), false).unwrap();
        assert!(stage.record.fallback_reason.is_some());
        exact(
            stage.prepared(),
            &plan(&changed).prepare_forward_f64(0).unwrap(),
        );
    }
    let a = session.stage(0, plan(&r), false).unwrap();
    let b = session.stage(0, plan(&r), false).unwrap();
    session.commit(a).unwrap();
    assert!(session.commit(b).is_err());
    assert_eq!(session.revision(), 1);
    assert!(session.stage(0, plan(&r), false).is_err());
    let other = PreparedSession64::new(plan(&r)).unwrap();
    assert!(
        session
            .commit(other.stage(0, plan(&r), false).unwrap())
            .is_err()
    );
    exact(
        session.prepared(),
        &plan(&r).prepare_forward_f64(0).unwrap(),
    );
}

#[test]
fn forced_fresh_and_rejected_candidate_do_not_mutate_baseline() {
    let r = request();
    let session = PreparedSession64::new(plan(&r)).unwrap();
    let stage = session.stage(0, plan(&r), true).unwrap();
    assert_eq!(
        stage.record.fallback_reason.as_deref(),
        Some("forced fresh reference")
    );
    let mut short = r.clone();
    short["candidate"]["conductor_ids"] = json!(["short"]);
    assert!(
        ScenePlan::from_request(
            &short["scene"],
            Some(&short["candidate"]),
            &short["settings"]
        )
        .is_err()
    );
    exact(
        session.prepared(),
        &plan(&r).prepare_forward_f64(0).unwrap(),
    );
}

#[test]
fn one_changed_port_weight_includes_the_complete_rank_one_interface() {
    let mut r = request();
    r["scene"]["dielectrics"][0]["bounds_m"][1] = json!(0.004);
    let session = PreparedSession64::new(plan(&r)).unwrap();
    r["scene"]["materials"][0]["epsilon_r"] = json!(3.8);
    let stage = session.stage(0, plan(&r), false).unwrap();
    assert!(!stage.record.port_weights.is_empty());
    assert!(
        stage
            .prepared()
            .indices
            .iter()
            .all(|i| stage.record.electric_action_rows.contains(i))
    );
    exact(stage.prepared(), &plan(&r).prepare_forward_f64(0).unwrap());
}

#[test]
fn public_json_cannot_hide_a_changed_typed_observer_binding() {
    let r = request();
    let session = PreparedSession64::new(plan(&r)).unwrap();
    let mut changed = r.clone();
    changed["settings"]["field_observer"]["points"][0]["position_m"][0] = json!(0.0094);
    let mut candidate = plan(&changed);
    candidate.settings = r["settings"].clone();
    let expected = candidate.prepare_forward_f64(0).unwrap();
    let staged = session.stage(0, candidate, false).unwrap();
    assert_eq!(
        staged.record.fallback_reason.as_deref(),
        Some("typed clock or observation context changed")
    );
    exact(staged.prepared(), &expected);
}

#[test]
fn failed_staged_observer_validation_preserves_the_accepted_arrays() {
    let r = request();
    let session = PreparedSession64::new(plan(&r)).unwrap();
    let mut changed = r.clone();
    changed["scene"]["dielectrics"][0]["bounds_m"] =
        json!([0.002, 0.009, 0.002, 0.010, 0.002, 0.010]);
    assert!(plan(&changed).prepare_forward_f64(0).is_err());
    assert!(session.stage(0, plan(&changed), false).is_err());
    assert_eq!(session.revision(), 0);
    exact(
        session.prepared(),
        &plan(&r).prepare_forward_f64(0).unwrap(),
    );
}
