use metaclaw_harp::whole_device::{
    preparation::{AffineCoefficients, CoefficientsInput, Limits as ModelLimits, PreparationError},
    window::{Limits, NativeWindowSession, WindowError, staggered_map},
};
use serde_json::Value;
#[path = "../tools/window_replay.rs"]
mod replay;
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/whole-device-window-original-01.json"
    ))
    .unwrap()
}
#[test]
fn original_compiled_endpoint_and_independent_midpoint_recurrence() {
    let receipt = replay::replay(&fixture()).unwrap();
    let rows = receipt["records"].as_array().unwrap();
    assert_eq!(rows.len(), 12);
    assert_eq!(
        rows.iter()
            .filter(|v| v["source_transform"] == "UniformCzt")
            .count(),
        6
    );
}
#[test]
fn cancelled_fresh_evaluation_recovers_with_immutable_source_and_factors() {
    let data = fixture();
    let case = &data["cases"][1];
    let model = replay::model(case);
    let mut source = replay::values(&case["source"]);
    let mut session =
        NativeWindowSession::prepare(&model, 5, 2e-12, &source, Limits::default()).unwrap();
    source.fill(f64::NAN); // caller mutations cannot change the admitted copy.
    let frequencies = [4.1e9, 5.9e9, 7.2e9];
    assert_eq!(
        session
            .evaluate(0.37, &frequencies, model.family_id(), || true)
            .err(),
        Some(WindowError::Cancelled)
    );
    assert_eq!(session.fresh_solve_count(), 0);
    let first = session
        .evaluate(0.37, &frequencies, model.family_id(), || false)
        .unwrap();
    assert!(!first.factor_cache_hit);
    let mut polls = 0;
    assert_eq!(
        session
            .evaluate(0.37, &frequencies, model.family_id(), || {
                polls += 1;
                polls == 3
            })
            .err(),
        Some(WindowError::Cancelled)
    );
    assert_eq!(polls, 3);
    assert_eq!(session.fresh_solve_count(), 1);
    let restored = session
        .evaluate(0.37, &frequencies, model.family_id(), || false)
        .unwrap();
    assert_eq!(restored.s11, first.s11);
    assert!(restored.factor_cache_hit);
    assert_eq!(restored.active_source_samples, 1600);
    assert_eq!(restored.samples, 2157);
    let changed = session
        .evaluate(0.8, &frequencies, model.family_id(), || false)
        .unwrap();
    assert!(!changed.factor_cache_hit);
    assert_ne!(changed.s11, first.s11);
    let back = session
        .evaluate(0.37, &frequencies, model.family_id(), || false)
        .unwrap();
    assert_eq!(back.s11, first.s11);
    assert!(!back.factor_cache_hit);
    session.close();
    session.close();
    assert_eq!(
        session
            .evaluate(0.37, &frequencies, model.family_id(), || false)
            .err(),
        Some(WindowError::Closed)
    );
}
#[test]
fn zero_source_and_exact_fourier_zero_refuse_without_fresh_result() {
    let data = fixture();
    let model = replay::model(&data["cases"][1]);
    for source in [vec![0.; 20], vec![1.; 1000]] {
        let mut session =
            NativeWindowSession::prepare(&model, 5, 2e-12, &source, Limits::default()).unwrap();
        assert_eq!(
            session
                .evaluate(0.3, &[5e9, 6e9], model.family_id(), || false)
                .err(),
            Some(WindowError::SourceCoverage)
        );
        assert_eq!(session.fresh_solve_count(), 0);
    }
}
#[test]
fn budgets_invalid_queries_and_bounded_eigensolver_fail_closed() {
    let data = fixture();
    let case = &data["cases"][1];
    let model = replay::model(case);
    let source = replay::values(&case["source"]);
    for limits in [
        Limits {
            maximum_workspace_bytes: 1,
            ..Limits::default()
        },
        Limits {
            maximum_samples: 10,
            ..Limits::default()
        },
        Limits {
            decomposition_iterations: 0,
            ..Limits::default()
        },
    ] {
        assert_eq!(
            NativeWindowSession::prepare(&model, 5, 2e-12, &source, limits).err(),
            Some(WindowError::Budget)
        );
    }
    assert_eq!(
        NativeWindowSession::prepare(&model, 5, 2e-12, &[f64::NAN], Limits::default()).err(),
        Some(WindowError::NonFinite)
    );
    let mut limited = NativeWindowSession::prepare(
        &model,
        5,
        2e-12,
        &source,
        Limits {
            maximum_workspace_bytes: 110_000,
            ..Limits::default()
        },
    )
    .unwrap();
    assert_eq!(
        limited
            .evaluate(0.37, &[4e9, 5e9, 6e9], model.family_id(), || false)
            .err(),
        Some(WindowError::Budget)
    );
    assert_eq!(limited.fresh_solve_count(), 0);
    let mut session = NativeWindowSession::prepare(
        &model,
        5,
        2e-12,
        &source,
        Limits {
            decomposition_iterations: 1,
            ..Limits::default()
        },
    )
    .unwrap();
    assert_eq!(
        session
            .evaluate(0.37, &[5e9], model.family_id(), || false)
            .err(),
        Some(WindowError::Nonconvergence)
    );
    assert_eq!(session.fresh_solve_count(), 0);
    assert_eq!(
        session.evaluate(0.37, &[5e9], "other", || false).err(),
        Some(WindowError::Preparation(PreparationError::Family))
    );
    assert_eq!(
        session
            .evaluate(0.37, &[5e9, 5e9], model.family_id(), || false)
            .err(),
        Some(WindowError::Shape)
    );
    assert!(
        session
            .evaluate(2., &[5e9], model.family_id(), || false)
            .is_err()
    );
}
#[test]
fn magnetic_loss_source_cross_mass_and_same_field_curl_are_never_dropped() {
    let data = fixture();
    for which in 0..4 {
        let mut case = data["cases"][0].clone();
        match which {
            0 => {
                for k in 0..2 {
                    case["intrinsic_losses"][k * 16 + 10] = serde_json::json!(0.1);
                }
            }
            1 => case["terminal"][2] = serde_json::json!(0.1),
            2 => {
                for k in 0..2 {
                    case["masses"][k * 16 + 2] = serde_json::json!(0.1);
                    case["masses"][k * 16 + 8] = serde_json::json!(0.1);
                }
            }
            _ => {
                case["skew"][1] = serde_json::json!(0.1);
                case["skew"][4] = serde_json::json!(-0.1);
            }
        }
        let model = replay::model(&case);
        assert_eq!(
            staggered_map(&model, 0.5, 0.05, 2).err(),
            Some(WindowError::Unsupported)
        );
    }
}
fn oscillator(curl: f64) -> AffineCoefficients {
    AffineCoefficients::prepare_exact_piecewise_affine(
        CoefficientsInput {
            knots: &[0., 1.],
            masses: &[1., 0., 0., 1., 1., 0., 0., 1.],
            intrinsic_losses: &[0.; 8],
            skew: &[0., curl, -curl, 0.],
            terminal: &[0., 0.],
            z0: 50.,
            family_id: "undriven-oscillator",
            frequency_band_hz: [0.001, 1.],
            full_dimension: 2,
            accuracy_scope: "numerical guard fixture",
        },
        ModelLimits::default(),
    )
    .unwrap()
}
#[test]
fn defective_critical_step_and_unstable_recurrence_are_refused() {
    let model = oscillator(1.);
    let mut unstable =
        NativeWindowSession::prepare(&model, 1, 2.1, &[1.; 20], Limits::default()).unwrap();
    assert_eq!(
        unstable
            .evaluate(0.5, &[0.01], model.family_id(), || false)
            .err(),
        Some(WindowError::Unstable)
    );
    let mut defective =
        NativeWindowSession::prepare(&model, 1, 2., &[1.; 20], Limits::default()).unwrap();
    assert_eq!(
        defective
            .evaluate(0.5, &[0.01], model.family_id(), || false)
            .err(),
        Some(WindowError::Decomposition)
    );
    assert_eq!(defective.fresh_solve_count(), 0);
}
