use metaclaw_harp::whole_device::preparation::{
    AffineCoefficients, CoefficientsInput, Limits, PreparationError, QueryPreparation,
};
use serde_json::Value;
fn values(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
struct Fixture {
    original: Value,
    knots: Vec<f64>,
    mass: Vec<f64>,
    loss: Vec<f64>,
    j: Vec<f64>,
    b: Vec<f64>,
}
impl Fixture {
    fn new() -> Self {
        let original: Value = serde_json::from_str(include_str!(
            "fixtures/whole-device-preparation-original-01.json"
        ))
        .unwrap();
        let c = &original["coefficients"];
        Self {
            knots: values(&c["knots"]),
            mass: values(&c["masses"]),
            loss: values(&c["losses"]),
            j: values(&c["J"]),
            b: values(&c["b"]),
            original,
        }
    }
    fn input(&self) -> CoefficientsInput<'_> {
        CoefficientsInput {
            knots: &self.knots,
            masses: &self.mass,
            intrinsic_losses: &self.loss,
            skew: &self.j,
            terminal: &self.b,
            z0: 1.,
            family_id: "synthetic-nonnormal-preparation",
            frequency_band_hz: [0.01, 5.],
            full_dimension: 11,
            accuracy_scope: "unqualified",
        }
    }
    fn model(&self) -> AffineCoefficients {
        AffineCoefficients::prepare_exact_piecewise_affine(self.input(), Limits::default()).unwrap()
    }
}
#[test]
fn original_affine_assembly_whitening_and_exact_owner_reuse() {
    let f = Fixture::new();
    let model = f.model();
    let mut session = QueryPreparation::new(&model);
    assert_eq!(model.accuracy_scope(), "unqualified");
    assert_eq!((model.rank(), model.full_dimension()), (3, 11));
    let mut count = 0;
    let mut last_address = core::ptr::null();
    let mut worst = 0f64;
    for c in f.original["cases"].as_array().unwrap() {
        let width = c["width"].as_f64().unwrap();
        let (interval, t) = model.interval(width).unwrap();
        assert_eq!(interval, c["interval"][0].as_u64().unwrap() as usize);
        assert_eq!(t, c["interval"][1].as_f64().unwrap());
        let query = session
            .prepare(model.family_id(), width, &[0.01, 0.5, 5.])
            .unwrap();
        assert_eq!(query.reused, c["reused"].as_bool().unwrap());
        if query.reused {
            assert_eq!(query.operator.white_generator().as_ptr(), last_address);
        } else {
            count += 1;
        }
        assert_eq!(query.preparation_count, count);
        let op = query.operator;
        for (key, actual) in [
            ("mass", op.mass()),
            ("intrinsic_loss", op.intrinsic_loss()),
            ("terminated_loss", op.terminated_loss()),
            ("terminated_generator", op.generator()),
            ("mass_cholesky", op.lower()),
            ("white_generator", op.white_generator()),
            ("white_port", op.white_port()),
        ] {
            if c.get(key).is_none() {
                continue;
            }
            let expected = values(&c[key]);
            assert_eq!(actual.len(), expected.len());
            for (&a, b) in actual.iter().zip(expected) {
                let error = (a - b).abs() / b.abs().max(1.);
                worst = worst.max(error);
                assert!(error <= 8e-14, "{width} {key}: {a} vs {b}");
            }
        }
        last_address = query.operator.white_generator().as_ptr();
    }
    println!("original assembly/whitening maximum scaled difference={worst:e}");
    let pointer = session
        .prepare(model.family_id(), 2., &[5.])
        .unwrap()
        .operator
        .white_generator()
        .as_ptr();
    for (family, width, frequencies) in [
        ("wrong", 2., vec![1.]),
        (model.family_id(), 2.1, vec![1.]),
        (model.family_id(), 2., vec![0.]),
        (model.family_id(), 2., vec![6.]),
        (model.family_id(), 2., vec![]),
    ] {
        assert!(session.prepare(family, width, &frequencies).is_err());
    }
    let after = session
        .prepare(model.family_id(), 2., &[5., 0.01, 5.])
        .unwrap();
    assert!(after.reused);
    assert_eq!(after.preparation_count, count);
    assert_eq!(after.operator.white_generator().as_ptr(), pointer);
    session.close();
    session.close();
    assert!(matches!(
        session.prepare(model.family_id(), 2., &[1.]),
        Err(PreparationError::Closed)
    ));
}
#[test]
fn endpoint_structure_and_budgets_fail_before_immutable_admission() {
    let mut f = Fixture::new();
    f.mass[0] = -1.;
    assert!(matches!(
        AffineCoefficients::prepare_exact_piecewise_affine(f.input(), Limits::default()),
        Err(PreparationError::Structure)
    ));
    let mut f = Fixture::new();
    f.loss[0] = -1.;
    assert!(matches!(
        AffineCoefficients::prepare_exact_piecewise_affine(f.input(), Limits::default()),
        Err(PreparationError::Structure)
    ));
    let mut f = Fixture::new();
    f.j[0] = 1.;
    assert!(matches!(
        AffineCoefficients::prepare_exact_piecewise_affine(f.input(), Limits::default()),
        Err(PreparationError::Structure)
    ));
    let mut f = Fixture::new();
    f.b[0] = f64::NAN;
    assert!(matches!(
        AffineCoefficients::prepare_exact_piecewise_affine(f.input(), Limits::default()),
        Err(PreparationError::NonFinite)
    ));
    let f = Fixture::new();
    for limits in [
        Limits {
            maximum_owned_bytes: 1,
            decomposition_iterations: 100,
        },
        Limits {
            maximum_owned_bytes: 512 * 1024 * 1024,
            decomposition_iterations: 0,
        },
    ] {
        assert!(matches!(
            AffineCoefficients::prepare_exact_piecewise_affine(f.input(), limits),
            Err(PreparationError::Budget)
        ));
    }
    let mut input = f.input();
    input.full_dimension = 2;
    assert!(matches!(
        AffineCoefficients::prepare_exact_piecewise_affine(input, Limits::default()),
        Err(PreparationError::Shape)
    ));
    let mut input = f.input();
    input.knots = &[0., 0., 2.];
    assert!(matches!(
        AffineCoefficients::prepare_exact_piecewise_affine(input, Limits::default()),
        Err(PreparationError::Parameter)
    ));
    let mut input = f.input();
    input.masses = &f.mass[..f.mass.len() - 1];
    assert!(matches!(
        AffineCoefficients::prepare_exact_piecewise_affine(input, Limits::default()),
        Err(PreparationError::Shape)
    ));
}
#[test]
fn separate_same_named_models_cannot_share_factors_and_resistor_is_added_once() {
    let f = Fixture::new();
    let a = f.model();
    let mut f2 = Fixture::new();
    f2.b[0] = 2.;
    let b = f2.model();
    let mut one = QueryPreparation::new(&a);
    let mut two = QueryPreparation::new(&b);
    let q1 = one.prepare(a.family_id(), 0.3, &[1.]).unwrap();
    let q2 = two.prepare(b.family_id(), 0.3, &[1.]).unwrap();
    assert!(!q1.reused && !q2.reused);
    assert_ne!(
        q1.operator.white_generator().as_ptr(),
        q2.operator.white_generator().as_ptr()
    );
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(
                q1.operator.terminated_loss()[i * 3 + j],
                q1.operator.intrinsic_loss()[i * 3 + j]
                    + a.terminal()[i] * a.terminal()[j] / a.z0()
            );
        }
    }
    assert_ne!(q1.operator.terminated_loss(), q2.operator.terminated_loss());
}

#[test]
fn lossless_scalar_endpoint_remains_admitted_without_artificial_damping() {
    let model = AffineCoefficients::prepare_exact_piecewise_affine(
        CoefficientsInput {
            knots: &[0., 1.],
            masses: &[0.7, 0.7],
            intrinsic_losses: &[0., 0.],
            skew: &[0.],
            terminal: &[1.],
            z0: 50.,
            family_id: "lossless-scalar",
            frequency_band_hz: [0.01, 5.],
            full_dimension: 1,
            accuracy_scope: "unqualified",
        },
        Limits::default(),
    )
    .unwrap();
    let mut session = QueryPreparation::new(&model);
    let query = session.prepare(model.family_id(), 0.3, &[0.01]).unwrap();
    assert_eq!(query.operator.intrinsic_loss(), &[0.]);
    assert_eq!(query.operator.terminated_loss(), &[0.02]);
}
