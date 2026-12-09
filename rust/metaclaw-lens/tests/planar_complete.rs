//! Full result ownership, refusal and cancellation independent of field formula tests.
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_lens::{
    planar_contract::{presets, validate_scene},
    planar_result::{EvaluationIdentity, evaluate, validate_result},
};
use serde_json::{Value, json};
fn scene() -> Value {
    let mut v = presets().unwrap()["default"].clone();
    v["frequencies_Hz"] = json!([v["reference_frequency_Hz"]]);
    v["observation"]["points_m"] = json!([[0.002, 0.001, 0.23]]);
    v
}
fn run(scene: &Value) -> Value {
    evaluate(
        scene,
        None,
        EvaluationIdentity {
            run_id: "run",
            new_candidate_id: "candidate",
            created_at: "2026-10-13T00:00:00.000Z",
        },
        &mut || Ok(()),
        &mut |_| {},
    )
    .unwrap()
}
#[test]
fn original_presets_and_result_bindings_remain_exact() {
    let spec = scene();
    let result = run(&spec);
    validate_result(&result, Some("run"), Some(&spec)).unwrap();
    assert!(validate_result(&result, Some("other"), Some(&spec)).is_err());
    let mut other = spec.clone();
    other["tx"]["transform"]["position_m"][0] = json!(0.004);
    assert!(validate_result(&result, Some("run"), Some(&other)).is_err());
    for pointer in [
        "/records/0/fields/tx_lens/real",
        "/records/0/target_channel/tx_basis/real",
        "/surfaces",
    ] {
        let mut bad = result.clone();
        *bad.pointer_mut(pointer).unwrap() = json!([]);
        assert!(
            validate_result(&bad, Some("run"), Some(&spec)).is_err(),
            "{pointer}"
        );
    }
    let mut stale = result;
    stale["records"][0]["candidate_id"] = json!("different");
    assert!(validate_result(&stale, Some("run"), Some(&spec)).is_err());
}
#[test]
fn browser_integer_hz_remains_exact_without_frequency_tolerance() {
    let mut spec = scene();
    spec["frequencies_Hz"] = json!([63_000_000_000u64]);
    spec["reference_frequency_Hz"] = json!(63_000_000_000u64);
    let result = run(&spec);
    validate_result(&result, Some("run"), Some(&spec)).unwrap();
    let mut wrong = result;
    wrong["records"][0]["frequency_Hz"] = json!(63_000_000_001u64);
    assert!(validate_result(&wrong, Some("run"), Some(&spec)).is_err());
}
#[test]
fn invalid_physics_and_resource_requests_are_refused() {
    let spec = scene();
    for (pointer, value) in [
        ("/environment/epsilon_r", json!(2.)),
        ("/frequencies_Hz", json!([60e9, 60e9])),
        ("/tx/counts", json!([64, 64])),
        ("/lenses/0/grid_shape", json!([65, 4])),
        ("/lenses/0/material/epsilon_r", json!(0.5)),
        ("/observation/grid_shape", json!([401, 401])),
        ("/optimization/tolerances", json!([{"epsilon":0.1}])),
        ("/beams/0/goal/weights", json!([0])),
    ] {
        let mut bad = spec.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(validate_scene(&bad).is_err(), "{pointer}");
    }
    let mut bad = spec;
    bad["optimization"]["max_memory_mb"] = json!(16.);
    bad["lenses"][0]["grid_shape"] = json!([64, 64]);
    bad["lenses"][0]["min_feature_m"] = json!(0.0004);
    bad["solver"]["quadrature_order"] = json!(8);
    assert!(
        evaluate(
            &bad,
            None,
            EvaluationIdentity {
                run_id: "r",
                new_candidate_id: "c",
                created_at: "t"
            },
            &mut || Ok(()),
            &mut |_| {}
        )
        .is_err()
    );
}
#[test]
fn cancellation_occurs_inside_field_work_without_publishing_result() {
    let spec = scene();
    let (mut calls, mut progress) = (0, 0);
    let outcome = evaluate(
        &spec,
        None,
        EvaluationIdentity {
            run_id: "run",
            new_candidate_id: "c",
            created_at: "t",
        },
        &mut || {
            calls += 1;
            if calls >= 10 {
                Err(ApiError::new(ErrorCode::Cancelled, "cancel test"))
            } else {
                Ok(())
            }
        },
        &mut |_| progress += 1,
    );
    assert_eq!(outcome.unwrap_err().code, ErrorCode::Cancelled);
    assert_eq!(calls, 10);
    assert_eq!(progress, 0);
}
