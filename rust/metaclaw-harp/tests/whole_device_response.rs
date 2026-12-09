use metaclaw_harp::whole_device::{
    preparation::{AffineCoefficients, CoefficientsInput, Limits as PreparationLimits},
    response::{AccuracyPolicy, Complex64, Limits, OnlineSession, ResponseError},
};
use serde_json::Value;
fn values(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn complex(v: &Value) -> Vec<Complex64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| Complex64::new(x[0].as_f64().unwrap(), x[1].as_f64().unwrap()))
        .collect()
}
fn fixture() -> (Value, AffineCoefficients) {
    let original: Value = serde_json::from_str(include_str!(
        "fixtures/whole-device-response-original-01.json"
    ))
    .unwrap();
    let p = &original["preparation"];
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
            full_dimension: 11,
            accuracy_scope: "unqualified",
        },
        PreparationLimits::default(),
    )
    .unwrap();
    (original, model)
}
#[test]
fn bounded_complex_schur_matches_original_nonnormal_dense_responses_and_reuses_only_same_operator()
{
    let (original, model) = fixture();
    let mut session = OnlineSession::new(
        &model,
        Limits {
            batch_size: 2,
            ..Limits::default()
        },
    )
    .unwrap();
    let mut worst = 0f64;
    for (index, case) in original["cases"].as_array().unwrap().iter().enumerate() {
        let output = session
            .evaluate(
                model.family_id(),
                case["width"].as_f64().unwrap(),
                &values(&case["frequencies_hz"]),
                AccuracyPolicy::Diagnostic,
                true,
                || false,
            )
            .unwrap();
        for (name, actual) in [
            ("voltage", &output.voltage),
            ("current", &output.current),
            ("s11", &output.s11),
            ("state", output.reduced_states.as_ref().unwrap()),
            (
                "impedance",
                &output.impedance.iter().map(|x| x.unwrap()).collect(),
            ),
        ] {
            let expected = complex(&case[name]);
            assert_eq!(actual.len(), expected.len());
            for (&a, b) in actual.iter().zip(expected) {
                let delta = (a - b).norm();
                worst = worst.max(delta);
                assert!(delta <= 2e-13, "{index} {name}: {a} vs {b}, error {delta}");
            }
        }
        assert_eq!(output.fresh_solve_count, index as u64 + 1);
        assert_eq!(
            output.same_operator_factors_reused,
            [false, true, false, false, true][index]
        );
        assert_eq!(
            output.schur_decompositions_this_query,
            usize::from(!output.same_operator_factors_reused)
        );
        assert_eq!(
            output.shifted_triangular_solves,
            output.frequencies_hz.len()
        );
        assert!(
            output.timings.total_s
                >= output.timings.preparation_s
                    + output.timings.shifted_solves_s
                    + output.timings.residual_s
                    + output.timings.output_s
        );
    }
    println!(
        "32 actual original dense complex responses/state comparisons maximum absolute error={worst:e}"
    );
    session.close();
    session.close();
    assert!(matches!(
        session.evaluate(
            model.family_id(),
            0.3,
            &[1.],
            AccuracyPolicy::Diagnostic,
            false,
            || false
        ),
        Err(ResponseError::Closed)
    ));
}
#[test]
fn cancellation_policy_domain_and_memory_refusals_publish_no_response_or_counter() {
    let (_, model) = fixture();
    let mut session = OnlineSession::new(
        &model,
        Limits {
            batch_size: 2,
            ..Limits::default()
        },
    )
    .unwrap();
    for policy in [
        AccuracyPolicy::EngineeringValidatedDomain,
        AccuracyPolicy::CertifiedPointwise,
    ] {
        assert!(matches!(
            session.evaluate(model.family_id(), 0.3, &[1.], policy, false, || false),
            Err(ResponseError::UnsupportedAccuracy)
        ));
    }
    assert!(matches!(
        session.evaluate(
            model.family_id(),
            0.3,
            &[1.],
            AccuracyPolicy::Diagnostic,
            false,
            || true
        ),
        Err(ResponseError::Cancelled)
    ));
    let mut boundaries = 0;
    assert!(matches!(
        session.evaluate(
            model.family_id(),
            0.3,
            &[0.01, 0.1, 0.5, 1., 3.],
            AccuracyPolicy::Diagnostic,
            false,
            || {
                boundaries += 1;
                boundaries == 3
            }
        ),
        Err(ResponseError::Cancelled)
    ));
    assert_eq!(session.fresh_solve_count(), 0);
    for (id, width, freq) in [
        ("wrong", 0.3, 1.),
        (model.family_id(), 2.1, 1.),
        (model.family_id(), 0.3, 0.),
    ] {
        assert!(
            session
                .evaluate(
                    id,
                    width,
                    &[freq],
                    AccuracyPolicy::Diagnostic,
                    false,
                    || false
                )
                .is_err()
        );
    }
    let fresh = session
        .evaluate(
            model.family_id(),
            0.3,
            &[0.01, 0.1, 0.5, 1., 3.],
            AccuracyPolicy::Diagnostic,
            false,
            || false,
        )
        .unwrap();
    assert_eq!(fresh.fresh_solve_count, 1);
    assert!(fresh.same_operator_factors_reused);
    assert!(fresh.reduced_states.is_none());
    let mut bounded = OnlineSession::new(
        &model,
        Limits {
            maximum_workspace_bytes: 1024,
            ..Limits::default()
        },
    )
    .unwrap();
    assert!(matches!(
        bounded.evaluate(
            model.family_id(),
            0.3,
            &[1.],
            AccuracyPolicy::Diagnostic,
            false,
            || false
        ),
        Err(ResponseError::Budget)
    ));
    assert_eq!(bounded.fresh_solve_count(), 0);
}
#[test]
fn scalar_rc_has_one_resistor_and_explicit_impedance_pole() {
    let scalar = |mass, loss| {
        AffineCoefficients::prepare_exact_piecewise_affine(
            CoefficientsInput {
                knots: &[0., 1.],
                masses: &[mass, mass],
                intrinsic_losses: &[loss, loss],
                skew: &[0.],
                terminal: &[1.],
                z0: 50.,
                family_id: "scalar",
                frequency_band_hz: [0.001, 10.],
                full_dimension: 1,
                accuracy_scope: "unqualified",
            },
            PreparationLimits::default(),
        )
        .unwrap()
    };
    let model = scalar(0.7, 0.2);
    let mut session = OnlineSession::new(&model, Limits::default()).unwrap();
    let frequencies: Vec<_> = (0..31)
        .map(|i| 0.001 * 10f64.powf(i as f64 * 4. / 30.))
        .collect();
    let result = session
        .evaluate(
            "scalar",
            0.3,
            &frequencies,
            AccuracyPolicy::Diagnostic,
            false,
            || false,
        )
        .unwrap();
    for (i, &frequency) in frequencies.iter().enumerate() {
        let z =
            Complex64::new(1., 0.) / Complex64::new(0.2, core::f64::consts::TAU * frequency * 0.7);
        assert!((result.impedance[i].unwrap() - z).norm() <= 1e-13 + 2e-13 * z.norm());
        assert!((result.s11[i] - (z - 50.) / (z + 50.)).norm() <= 2e-13);
        assert!((result.voltage[i] + 50. * result.current[i] - 1.).norm() <= 1e-15);
    }
    let pole = scalar(1e-30, 0.);
    let mut session = OnlineSession::new(&pole, Limits::default()).unwrap();
    let result = session
        .evaluate(
            "scalar",
            0.3,
            &[0.01],
            AccuracyPolicy::Diagnostic,
            false,
            || false,
        )
        .unwrap();
    assert!(result.impedance[0].is_none());
}
#[test]
fn exact_lossless_resonance_is_refused_without_a_fitted_shift() {
    let model = AffineCoefficients::prepare_exact_piecewise_affine(
        CoefficientsInput {
            knots: &[0., 1.],
            masses: &[1., 0., 0., 1., 1., 0., 0., 1.],
            intrinsic_losses: &[0.; 8],
            skew: &[0., 1., -1., 0.],
            terminal: &[0., 0.],
            z0: 50.,
            family_id: "resonance",
            frequency_band_hz: [0.01, 1.],
            full_dimension: 2,
            accuracy_scope: "unqualified",
        },
        PreparationLimits::default(),
    )
    .unwrap();
    let mut session = OnlineSession::new(&model, Limits::default()).unwrap();
    assert!(matches!(
        session.evaluate(
            "resonance",
            0.5,
            &[1. / core::f64::consts::TAU],
            AccuracyPolicy::Diagnostic,
            false,
            || false
        ),
        Err(ResponseError::Singular)
    ));
    assert_eq!(session.fresh_solve_count(), 0);
}
