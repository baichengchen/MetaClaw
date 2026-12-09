use metaclaw_rfdesign::{beam, project};
use serde_json::json;
#[test]
fn exhaustive_broadside_preserves_complement_tie_and_does_not_apply() {
    let p = project::create_project("monolithic_on_die", None).unwrap();
    let before = p.clone();
    let r=beam::search_binary_word_analytical(&p,&json!({"target":{"theta_rad":0,"phi_rad":0},"grid":{"theta_count":3,"phi_count":4},"include_cuts":false})).unwrap();
    assert_eq!(r["selected"]["register_word"], 0);
    assert_eq!(r["tie_count"], 2);
    assert_eq!(r["candidates_evaluated"], 65536);
    assert_eq!(r["selected"]["objective_response"], 1.0);
    assert_eq!(r["applies_to_project"], false);
    assert_eq!(p, before);
    assert_eq!(r["evaluation"]["physical_rf_evidence"], false);
}
#[test]
fn requested_sector_without_grid_samples_is_unavailable() {
    let p = project::create_project("single_die_aip", None).unwrap();
    let r=beam::evaluate_beam_analytical(&p,&json!({"target":{"theta_rad":0.071,"phi_rad":0.13},"sector_half_angle_rad":1e-8,"grid":{"theta_count":3,"phi_count":4}})).unwrap();
    assert_eq!(
        r["metrics"]["requested_sector_peak"]["response"]["validity"],
        "unavailable"
    );
    assert_eq!(
        r["metrics"]["requested_sector_peak"]["response"]["value"],
        serde_json::Value::Null
    );
    assert_eq!(r["cuts"].as_array().unwrap().len(), 3);
    assert_eq!(
        r["metrics"]["mirrored_direction"]["response"]["validity"],
        "valid"
    );
}
#[test]
fn cancellation_is_observed_inside_search_and_grid_loops() {
    let p = project::create_project("monolithic_on_die", None).unwrap();
    let request = json!({"target":{"theta_rad":0.4,"phi_rad":0.5},"grid":{"theta_count":721,"phi_count":1440}});
    let calls = std::cell::Cell::new(0);
    let cancel = || {
        calls.set(calls.get() + 1);
        calls.get() >= 5
    };
    let e = beam::search_binary_word_analytical_with_cancel(&p, &request, &cancel).unwrap_err();
    assert_eq!(e.code, "CANCELLED");
    assert_eq!(calls.get(), 5);
    calls.set(0);
    let e = beam::evaluate_beam_analytical_with_cancel(&p, &request, &cancel).unwrap_err();
    assert_eq!(e.code, "CANCELLED");
    assert_eq!(calls.get(), 5);
}
