//! A strong channel must never conceal a biased weak thermal-loss channel.
use metaclaw_circuit::{
    coupling::coax::{
        BalancedLossMeasurements, FieldLossControls, compare_field_loss_model,
        real_reference_voltage_basis,
    },
    hb::Fourier,
};
use num_complex::Complex64 as C;
use serde_json::Value;
fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}
fn matrix(v: &Value) -> Vec<Fourier> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap())
        .map(|z| Fourier {
            re: number(&z["re"]),
            im: number(&z["im"]),
        })
        .collect()
}
fn data() -> (
    BalancedLossMeasurements,
    Vec<Fourier>,
    Vec<Fourier>,
    FieldLossControls,
) {
    let f: Value =
        serde_json::from_str(include_str!("fixtures/balanced-field-loss/reference.json")).unwrap();
    let loss = |name: &str| {
        number(
            &f["coherent_sources"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["id"] == name)
                .unwrap()["surface_loss_W"],
        )
    };
    (
        BalancedLossMeasurements {
            common_w: loss("common_direct"),
            differential_w: loss("differential_direct"),
            real_plus_w: loss("balanced_plus"),
            real_minus_w: loss("balanced_minus"),
            imaginary_plus_w: loss("balanced_plus_j"),
            imaginary_minus_w: loss("balanced_minus_j"),
        },
        real_reference_voltage_basis(&matrix(&f["S_at_real_50ohm_references"]), [50., 50.])
            .unwrap(),
        matrix(&f["known_Y_Siemens"]),
        FieldLossControls {
            reference_ohms: [50., 50.],
            temperature_k: 300.,
            minimum_resolved_direct_loss_w: 1e-20,
            maximum_voltage_basis_condition: 1e8,
            maximum_relative_solve_residual: 1e-10,
        },
    )
}
const FACTOR: f64 = 2. * 1.380649e-23 * 300.;
#[test]
fn independent_rc_golden_checks_full_complex_and_weak_output_at_model_transfer() {
    let (m, v, y, c) = data();
    let h = vec![Fourier { re: 10., im: 0. }; 2];
    // Two100Gohm ground resistors; the branch R/C sees zero common voltage.
    let known = FACTOR * 2. * 1e-11 * 100.;
    let result = compare_field_loss_model(&m, &v, &c, &y, &h, known).unwrap();
    assert!(result.numerical_comparison_accepted && !result.physical_qualified);
    assert!(result.full_matrix_whitened_relative < 1e-6);
    assert!(result.weak_eigenvalue_relative < 1e-6);
    assert!(result.strong_eigenvalue_relative < 1e-10);
    assert!(result.field_source_output_noise_relative < 1e-6);
    assert!(!result.floor_dominated && !result.output_noise_floor_dominated);
    assert!(result.native_loss_condition > 1e7);
}
#[test]
fn twenty_five_percent_weak_loss_bias_is_not_hidden_by_strong_matrix_norm() {
    let (m, v, mut y, c) = data();
    let h = vec![Fourier { re: 10., im: 0. }; 2];
    // Subtract25% of the common projector; the model remains passive and the
    // strong eigenchannel stays unchanged, reproducing the spatial-loss defect.
    for item in &mut y {
        item.re -= 0.25 * 1e-11 / 2.;
    }
    let result =
        compare_field_loss_model(&m, &v, &c, &y, &h, FACTOR * 2. * 0.75e-11 * 100.).unwrap();
    assert!(!result.numerical_comparison_accepted);
    assert!(result.full_matrix_frobenius_relative < 1e-7);
    assert!(result.strong_eigenvalue_relative < 1e-7);
    assert!(result.full_matrix_whitened_relative > 0.249);
    assert!(result.weak_eigenvalue_relative > 0.249);
    assert!(result.field_source_output_noise_relative > 0.249);
}
#[test]
fn imaginary_cross_sign_wrong_baseline_and_nonfinite_transfer_cannot_qualify() {
    let (mut m, v, y, c) = data();
    let h = vec![Fourier { re: 10., im: 0. }; 2];
    let known = FACTOR * 2. * 1e-11 * 100.;
    std::mem::swap(&mut m.imaginary_plus_w, &mut m.imaginary_minus_w);
    if let Ok(result) = compare_field_loss_model(&m, &v, &c, &y, &h, known) {
        assert!(!result.numerical_comparison_accepted);
    }
    let (m, v, y, c) = data();
    assert!(
        !compare_field_loss_model(&m, &v, &c, &y, &h, known * 2.)
            .unwrap()
            .numerical_comparison_accepted
    );
    let mut bad = h;
    bad[0] = C::new(f64::NAN, 0.).into();
    assert!(compare_field_loss_model(&m, &v, &c, &y, &bad, known).is_err());
}

#[test]
fn stricter_requested_congruence_limit_is_not_overridden_by_good_model_agreement() {
    let (m, v, y, mut c) = data();
    c.maximum_relative_solve_residual = 1e-30;
    let reference =
        metaclaw_circuit::coupling::coax::field_loss_thermal_reference(&m, &v, &c).unwrap();
    assert!(reference.relative_congruence_residual > c.maximum_relative_solve_residual);
    assert!(!reference.numerical_checks_accepted);
    let h = vec![Fourier { re: 10., im: 0. }; 2];
    let result = compare_field_loss_model(&m, &v, &c, &y, &h, FACTOR * 2. * 1e-11 * 100.).unwrap();
    assert!(result.full_matrix_whitened_relative < 1e-6);
    assert!(result.weak_eigenvalue_relative < 1e-6);
    assert!(!result.numerical_comparison_accepted);
}
