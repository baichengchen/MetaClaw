use metaclaw_harp::whole_device::{
    accuracy::{AccuracyError, EmpiricalInput, FrozenEvidence, ResidualInput},
    preparation::{AffineCoefficients, CoefficientsInput, Limits as PreparationLimits},
    response::{AccuracyPolicy, Complex64, Limits, OnlineSession, ResponseError},
};
use serde_json::Value;
fn values(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}
fn fixture() -> (Value, AffineCoefficients) {
    let v: Value = serde_json::from_str(include_str!(
        "fixtures/whole-device-accuracy-original-01.json"
    ))
    .unwrap();
    let p = &v["preparation"];
    let c = &p["coefficients"];
    let model = AffineCoefficients::prepare_exact_piecewise_affine(
        CoefficientsInput {
            knots: &values(&c["knots"]),
            masses: &values(&c["masses"]),
            intrinsic_losses: &values(&c["losses"]),
            skew: &values(&c["J"]),
            terminal: &values(&c["b"]),
            z0: p["z0"].as_f64().unwrap(),
            family_id: p["family_id"].as_str().unwrap(),
            frequency_band_hz: [0.01, 5.],
            full_dimension: 6,
            accuracy_scope: "unqualified synthetic algebra",
        },
        PreparationLimits::default(),
    )
    .unwrap();
    (v, model)
}
fn evidence<'a>(v: &Value, model: &'a AffineCoefficients, limit: f64) -> FrozenEvidence<'a> {
    let arrays: Vec<_> = v["residual_factors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| values(&f["values"]))
        .collect();
    let inputs: Vec<_> = v["residual_factors"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, f)| ResidualInput {
            interval: [
                f["interval"][0].as_f64().unwrap(),
                f["interval"][1].as_f64().unwrap(),
            ],
            rows: f["rows"].as_u64().unwrap() as usize,
            values: &arrays[i],
        })
        .collect();
    FrozenEvidence::bind_offline_evidence(
        model,
        &inputs,
        Some(EmpiricalInput {
            parameter_domain: [0.2, 1.8],
            frequencies_hz: &values(&v["empirical"]["frequencies_hz"]),
            residual_norm_limit: limit,
            evidence_reference: "synthetic oracle policy fixture; no physical qualification",
        }),
        512 * 1024 * 1024,
    )
    .unwrap()
}
#[test]
fn original_qr_full_equation_norms_and_domain_policy_match_without_field_reconstruction() {
    let (v, model) = fixture();
    let proof = evidence(&v, &model, 10.);
    let mut session = OnlineSession::with_evidence(&model, &proof, Limits::default()).unwrap();
    let mut worst = 0f64;
    let mut count = 0;
    for case in v["cases"].as_array().unwrap() {
        let width = case["width"].as_f64().unwrap();
        let f = values(&case["frequencies_hz"]);
        let result = session
            .evaluate_with_residual(
                model.family_id(),
                width,
                &f,
                AccuracyPolicy::Diagnostic,
                false,
                true,
                || false,
            )
            .unwrap();
        count += 1;
        assert_eq!(result.fresh_solve_count, count);
        assert!(result.reduced_states.is_none());
        let covered = case["original_empirical_domain_admitted"]
            .as_bool()
            .unwrap();
        assert_eq!(result.frozen_empirical_domain_covered, covered);
        assert!(!result.empirical_residual_guard_passed);
        for (actual, expected) in result
            .residual_norm
            .unwrap()
            .iter()
            .zip(values(&case["residual_norm"]))
        {
            let delta = (actual - expected).abs();
            worst = worst.max(delta);
            assert!(delta <= 2e-13, "{width}: {actual} vs {expected}");
        }
        let guarded = session.evaluate(
            model.family_id(),
            width,
            &f,
            AccuracyPolicy::EngineeringValidatedDomain,
            false,
            || false,
        );
        if covered {
            count += 1;
            let guarded = guarded.unwrap();
            assert_eq!(guarded.fresh_solve_count, count);
            assert!(guarded.empirical_residual_guard_passed);
            assert!(guarded.residual_norm.is_some());
            assert!(guarded.same_operator_factors_reused);
            assert!(guarded.reduced_states.is_none());
        } else {
            assert!(matches!(
                guarded,
                Err(ResponseError::Accuracy(AccuracyError::Domain))
            ));
        }
    }
    println!(
        "36 original QR residual comparisons maximum absolute error={worst:e}; synthetic policy only"
    );
}
#[test]
fn exact_roster_guard_and_pointwise_refusals_never_advance_fresh_counter() {
    let (v, model) = fixture();
    let proof = evidence(&v, &model, 0.);
    let f = values(&v["empirical"]["frequencies_hz"]);
    let mut session = OnlineSession::with_evidence(&model, &proof, Limits::default()).unwrap();
    assert!(matches!(
        session.evaluate(
            model.family_id(),
            0.7,
            &f,
            AccuracyPolicy::EngineeringValidatedDomain,
            false,
            || false
        ),
        Err(ResponseError::Accuracy(AccuracyError::ResidualGuard))
    ));
    let mut wrong = f.clone();
    wrong.reverse();
    assert!(matches!(
        session.evaluate(
            model.family_id(),
            0.7,
            &wrong,
            AccuracyPolicy::EngineeringValidatedDomain,
            false,
            || false
        ),
        Err(ResponseError::Accuracy(AccuracyError::FrequencyRoster))
    ));
    wrong = f.clone();
    wrong[1] += 1e-14;
    assert!(matches!(
        session.evaluate(
            model.family_id(),
            0.7,
            &wrong,
            AccuracyPolicy::EngineeringValidatedDomain,
            false,
            || false
        ),
        Err(ResponseError::Accuracy(AccuracyError::FrequencyRoster))
    ));
    assert!(matches!(
        session.evaluate(
            model.family_id(),
            0.7,
            &f,
            AccuracyPolicy::CertifiedPointwise,
            false,
            || false
        ),
        Err(ResponseError::UnsupportedAccuracy)
    ));
    assert_eq!(session.fresh_solve_count(), 0);
    let result = session
        .evaluate_with_residual(
            model.family_id(),
            0.7,
            &f,
            AccuracyPolicy::Diagnostic,
            false,
            true,
            || false,
        )
        .unwrap();
    assert_eq!(result.fresh_solve_count, 1);
    assert!(result.same_operator_factors_reused);
    assert!(result.frozen_empirical_domain_covered);
    assert!(!result.empirical_residual_guard_passed);
    assert!(result.residual_norm.unwrap().iter().all(|&n| n > 0.));
}
#[test]
fn factor_owner_interval_uniqueness_and_missing_right_knot_factor_refuse() {
    let (v, model) = fixture();
    let (_, other) = fixture();
    let proof = evidence(&v, &model, 10.);
    assert!(matches!(
        OnlineSession::with_evidence(&other, &proof, Limits::default()),
        Err(ResponseError::Accuracy(AccuracyError::Owner))
    ));
    let factor = values(&v["residual_factors"][0]["values"]);
    let input = || ResidualInput {
        interval: [0., 1.],
        rows: 6,
        values: &factor,
    };
    assert!(matches!(
        FrozenEvidence::bind_offline_evidence(&model, &[input(), input()], None, 512 * 1024 * 1024),
        Err(AccuracyError::Interval)
    ));
    assert!(matches!(
        FrozenEvidence::bind_offline_evidence(
            &model,
            &[ResidualInput {
                interval: [0., 2.],
                rows: 6,
                values: &factor
            }],
            None,
            512 * 1024 * 1024
        ),
        Err(AccuracyError::Interval)
    ));
    assert!(matches!(
        FrozenEvidence::bind_offline_evidence(&model, &[input()], None, model.coefficient_bytes()),
        Err(AccuracyError::Budget)
    ));
    let partial =
        FrozenEvidence::bind_offline_evidence(&model, &[input()], None, 512 * 1024 * 1024).unwrap();
    assert_eq!(partial.factor_bytes(), factor.len() * 8);
    let mut session = OnlineSession::with_evidence(&model, &partial, Limits::default()).unwrap();
    assert!(matches!(
        session.evaluate_with_residual(
            model.family_id(),
            1.,
            &[0.1],
            AccuracyPolicy::Diagnostic,
            false,
            true,
            || false
        ),
        Err(ResponseError::Accuracy(AccuracyError::MissingFactor))
    ));
    assert_eq!(session.fresh_solve_count(), 0);
    assert!(
        session
            .evaluate_with_residual(
                model.family_id(),
                0.999,
                &[0.1],
                AccuracyPolicy::Diagnostic,
                false,
                true,
                || false
            )
            .is_ok()
    );
}
#[test]
fn scaled_norm_preserves_zero_and_extreme_finite_values_and_rejects_nonfinite_states() {
    let (_, model) = fixture();
    let columns = 1 + 5 * model.rank();
    let mut features = vec![Complex64::default(); columns];
    let mut products = features.clone();
    for magnitude in [0., 1e-300, 1e300] {
        let mut factor = vec![0.; columns];
        factor[0] = magnitude;
        let proof = FrozenEvidence::bind_offline_evidence(
            &model,
            &[ResidualInput {
                interval: [0., 1.],
                rows: 1,
                values: &factor,
            }],
            None,
            512 * 1024 * 1024,
        )
        .unwrap();
        let mut q = vec![Complex64::new(0.1, 0.2); model.rank()];
        assert_eq!(
            proof
                .residual_norm(0.3, 0.1, &q, &mut features, &mut products)
                .unwrap(),
            magnitude
        );
        q[1].im = f64::NAN;
        assert_eq!(
            proof.residual_norm(0.3, 0.1, &q, &mut features, &mut products),
            Err(AccuracyError::NonFinite)
        );
        assert!(
            proof
                .residual_norm(1., 0.1, &q, &mut features, &mut products)
                .is_err()
        );
    }
    let mut nonfinite = vec![0.; columns];
    nonfinite[2] = f64::INFINITY;
    assert!(matches!(
        FrozenEvidence::bind_offline_evidence(
            &model,
            &[ResidualInput {
                interval: [0., 1.],
                rows: 1,
                values: &nonfinite
            }],
            None,
            512 * 1024 * 1024
        ),
        Err(AccuracyError::NonFinite)
    ));
}
