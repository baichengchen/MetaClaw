use metaclaw_rfdesign::flexible_surface::{C, compile, fields};
use std::cell::Cell;
#[test]
fn field_masks_and_passive_domain_do_not_turn_invalid_samples_into_zero() {
    let d = compile::compile(&compile::Config {
        max_step_m: 0.02,
        ..Default::default()
    })
    .unwrap();
    let zeros = vec![C::ZERO; d.basis.count()];
    let points = [[0., 0., 0.01], [0., 0., -0.0001]];
    let class = fields::classify(&d.basis, &points, 1e-9, true, &|| false).unwrap();
    assert_eq!(class.valid, vec![true, false]);
    assert_eq!(class.reasons[1], "inside_material");
    let v = fields::evaluate(
        &d.basis,
        &zeros,
        &zeros,
        &points,
        2.4e9,
        C(1., 0.),
        2,
        Some(&class.valid),
        &|| false,
    )
    .unwrap();
    assert_eq!(v.electric_v_m[0], [C::ZERO; 3]);
    assert!(
        v.electric_v_m[1]
            .iter()
            .all(|v| v.0.is_nan() && v.1.is_nan())
    );
    assert!(
        fields::evaluate(
            &d.basis,
            &zeros,
            &zeros,
            &points,
            2.4e9,
            C(1., 0.),
            2,
            Some(&[true]),
            &|| false
        )
        .is_err()
    );
    assert!(
        fields::evaluate(
            &d.basis,
            &zeros,
            &zeros,
            &points,
            2.4e9,
            C(1., 0.01),
            2,
            None,
            &|| false
        )
        .is_err()
    );
    assert!(
        fields::far(&d.basis, &zeros, &zeros, &[[2., 0., 0.]], 2.4e9, 2, &|| {
            false
        })
        .is_err()
    );
}
#[test]
fn cancellation_is_checked_during_classification_field_and_radiation_work() {
    let d = compile::compile(&compile::Config {
        max_step_m: 0.02,
        ..Default::default()
    })
    .unwrap();
    let zeros = vec![C::ZERO; d.basis.count()];
    let points = vec![[0., 0., 0.01]; 26];
    for kind in 0..3 {
        let calls = Cell::new(0);
        let cancel = || {
            calls.set(calls.get() + 1);
            calls.get() == 3
        };
        let error = match kind {
            0 => fields::classify(&d.basis, &points, 1e-9, true, &cancel).map(|_| ()),
            1 => fields::evaluate(
                &d.basis,
                &zeros,
                &zeros,
                &points,
                2.4e9,
                C(1., 0.),
                2,
                None,
                &cancel,
            )
            .map(|_| ()),
            _ => fields::pattern(&d.basis, &zeros, &zeros, 2.4e9, 16, 2, &cancel).map(|_| ()),
        }
        .unwrap_err();
        assert_eq!(error.code, "cancelled");
        assert_eq!(calls.get(), 3);
    }
}
