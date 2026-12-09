use metaclaw_harp::whole_device::{
    electric::{ElectricError, ElectricPlan},
    preparation::{AffineCoefficients, CoefficientsInput, Limits},
    response::{AccuracyPolicy, Complex64, Limits as ResponseLimits, OnlineSession},
};
use serde_json::Value;
fn values(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/whole-device-electric-original-01.json"
    ))
    .unwrap()
}
fn model(
    v: &Value,
    edit: impl FnOnce(&mut Vec<f64>, &mut Vec<f64>, &mut Vec<f64>, &mut Vec<f64>),
) -> AffineCoefficients {
    let mut mass = values(&v["masses"]);
    let mut loss = values(&v["losses"]);
    let mut skew = values(&v["J"]);
    let mut terminal = values(&v["b"]);
    edit(&mut mass, &mut loss, &mut skew, &mut terminal);
    AffineCoefficients::prepare_exact_piecewise_affine(
        CoefficientsInput {
            knots: &values(&v["knots"]),
            masses: &mass,
            intrinsic_losses: &loss,
            skew: &skew,
            terminal: &terminal,
            z0: 50.,
            family_id: v["family_id"].as_str().unwrap(),
            frequency_band_hz: [0.01, 5.],
            full_dimension: 17,
            accuracy_scope: "synthetic unqualified",
        },
        Limits::default(),
    )
    .unwrap()
}
#[test]
fn exact_elimination_matches_original_quadratic_dense_and_general_rust_schur() {
    let v = fixture();
    let model = model(&v, |_, _, _, _| {});
    let plan = ElectricPlan::prepare(&model, 2, 1024 * 1024).unwrap();
    for (name, actual) in [
        ("magnetic_mass", plan.magnetic_mass()),
        ("curl", plan.curl()),
        ("transfer", plan.transfer()),
        ("stiffness", plan.stiffness()),
    ] {
        for (&a, b) in actual.iter().zip(values(&v[name])) {
            assert!((a - b).abs() <= 1e-14);
        }
    }
    let mut general = OnlineSession::new(&model, ResponseLimits::default()).unwrap();
    let mut worst = 0f64;
    for case in v["cases"].as_array().unwrap() {
        let width = case["width"].as_f64().unwrap();
        let frequencies = values(&case["frequencies_hz"]);
        let actual = plan
            .quadratic_harmonic(model.family_id(), width, &frequencies, || false)
            .unwrap();
        let reference = general
            .evaluate(
                model.family_id(),
                width,
                &frequencies,
                AccuracyPolicy::Diagnostic,
                true,
                || false,
            )
            .unwrap();
        assert_eq!(actual.frequency_count, frequencies.len());
        assert_eq!(actual.dense_electric_solves, frequencies.len());
        for name in ["state", "dense_state"] {
            for (&a, b) in actual.states.iter().zip(case[name].as_array().unwrap()) {
                let b = Complex64::new(b[0].as_f64().unwrap(), b[1].as_f64().unwrap());
                let delta = (a - b).norm();
                worst = worst.max(delta);
                assert!(delta <= 2e-13);
            }
        }
        for (&a, &b) in actual
            .states
            .iter()
            .zip(reference.reduced_states.as_ref().unwrap())
        {
            assert!((a - b).norm() <= 2e-13);
        }
    }
    println!("30 original quadratic/dense responses maximum absolute coordinate error={worst:e}");
    assert!(core::ptr::eq(plan.model(), &model));
    assert_eq!(plan.electric_rank(), 2);
    assert_eq!(plan.magnetic_rank(), 2);
}
#[test]
fn exact_zero_and_static_magnetic_contract_never_drops_small_terms() {
    let v = fixture();
    for variant in 0..6 {
        let model = model(&v, |mass, loss, skew, source| match variant {
            0 => {
                mass[2] = 1e-30;
                mass[8] = 1e-30;
            }
            1 => {
                loss[10] = 1e-30;
            }
            2 => {
                source[2] = 1e-30;
            }
            3 => {
                mass[16 + 10] += 1e-12;
            }
            4 => {
                skew[1] = 1e-30;
                skew[4] = -1e-30;
            }
            5 => {
                skew[11] = 1e-30;
                skew[14] = -1e-30;
            }
            _ => unreachable!(),
        });
        assert!(
            matches!(
                ElectricPlan::prepare(&model, 2, 1024 * 1024),
                Err(ElectricError::NotAdmitted)
            ),
            "variant {variant}"
        );
    }
}
#[test]
fn rank_query_memory_cancellation_and_buffer_shape_refuse() {
    let v = fixture();
    let model = model(&v, |_, _, _, _| {});
    for rank in [0, 4, 5] {
        assert!(matches!(
            ElectricPlan::prepare(&model, rank, 1024 * 1024),
            Err(ElectricError::NotAdmitted)
        ));
    }
    assert!(matches!(
        ElectricPlan::prepare(&model, 2, 512),
        Err(ElectricError::Budget)
    ));
    let plan = ElectricPlan::prepare(&model, 2, 1024 * 1024).unwrap();
    assert!(matches!(
        plan.quadratic_harmonic(model.family_id(), 0.3, &[0.1], || true),
        Err(ElectricError::Cancelled)
    ));
    let mut checks = 0;
    assert!(matches!(
        plan.quadratic_harmonic(model.family_id(), 0.3, &[0.1, 0.2, 0.3], || {
            checks += 1;
            checks == 3
        }),
        Err(ElectricError::Cancelled)
    ));
    for (id, width, f) in [
        ("wrong", 0.3, 0.1),
        (model.family_id(), 2.1, 0.1),
        (model.family_id(), 0.3, 0.),
    ] {
        assert!(plan.quadratic_harmonic(id, width, &[f], || false).is_err());
    }
    assert_eq!(
        plan.assemble_into(0.3, &mut [0.; 3], &mut [0.; 4]),
        Err(ElectricError::Shape)
    );
    let mut mass = [0.; 4];
    let mut damping = [0.; 4];
    plan.assemble_into(0.3, &mut mass, &mut damping).unwrap();
    assert!((damping[0] - (0.05 + 0.003 + 0.4 * 0.4 / 50.)).abs() < 1e-16);
    assert!(model.endpoint_mass(3).is_none());
    assert!(model.endpoint_intrinsic_loss(usize::MAX).is_none());
}
