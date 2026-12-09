//! Independent80-digit passive-RC oracle, complex cross terms and weak loss.
use metaclaw_circuit::coupling::coax::{
    BalancedLossMeasurements, FieldLossControls, balanced_loss_sources,
    field_loss_thermal_reference, real_reference_voltage_basis, terminal_thermal_csd,
};
use metaclaw_circuit::hb::Fourier;
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use serde_json::Value;
fn number(v: &Value) -> f64 {
    v.as_f64()
        .unwrap_or_else(|| v.as_str().unwrap().parse().unwrap())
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
fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/balanced-field-loss/reference.json")).unwrap()
}
fn controls() -> FieldLossControls {
    FieldLossControls {
        reference_ohms: [50., 50.],
        temperature_k: 300.,
        minimum_resolved_direct_loss_w: 1e-20,
        maximum_voltage_basis_condition: 1e8,
        maximum_relative_solve_residual: 1e-10,
    }
}
fn data(v: &Value) -> (BalancedLossMeasurements, Vec<Fourier>) {
    let loss = |id: &str| {
        number(
            &v["coherent_sources"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["id"] == id)
                .unwrap()["surface_loss_W"],
        )
    };
    let m = BalancedLossMeasurements {
        common_w: loss("common_direct"),
        differential_w: loss("differential_direct"),
        real_plus_w: loss("balanced_plus"),
        real_minus_w: loss("balanced_minus"),
        imaginary_plus_w: loss("balanced_plus_j"),
        imaginary_minus_w: loss("balanced_minus_j"),
    };
    let basis = real_reference_voltage_basis(&matrix(&v["S_at_real_50ohm_references"]), [50., 50.])
        .unwrap();
    (m, basis)
}
#[test]
fn balanced_weak_loss_recovers_full_complex_fdt_from_independent_passive_rc() {
    let v = fixture();
    let (m, basis) = data(&v);
    let result = field_loss_thermal_reference(&m, &basis, &controls()).unwrap();
    assert!(result.numerical_checks_accepted && !result.physical_qualified);
    assert!((result.design.beta / number(&v["beta"]) - 1.).abs() < 1e-13);
    let expected = matrix(&v["Q_common_differential_wave_basis"]);
    for (a, b) in result.q_common_differential.iter().zip(&expected) {
        assert!((C::from(*a) - C::from(*b)).norm() < 1e-15);
    }
    let known = matrix(&v["known_G_Hermitian_Y_Siemens"]);
    let error = result
        .terminal_loss_admittance_s
        .iter()
        .zip(&known)
        .map(|(a, b)| (C::from(*a) - C::from(*b)).norm())
        .fold(0_f64, f64::max);
    assert!(error < 1e-15);
    let g = DMatrix::from_row_slice(
        2,
        2,
        &result
            .terminal_loss_admittance_s
            .iter()
            .copied()
            .map(C::from)
            .collect::<Vec<_>>(),
    );
    let weak = (g[(0, 0)] + g[(0, 1)] + g[(1, 0)] + g[(1, 1)]).re / 2.;
    assert!((weak / 1e-11 - 1.).abs() < 1e-6);
    let csd = matrix(&v["expected_thermal_current_CSD_A2_per_Hz"]);
    for (a, b) in result
        .terminal_thermal_csd
        .covariance_a2_hz
        .iter()
        .flatten()
        .zip(csd)
    {
        assert!((C::from(*a) - C::from(b)).norm() < 1e-35);
    }
    assert!(result.relative_congruence_residual < 1e-12);
    for drive in &result.design.drives {
        let id = match drive.role.as_str() {
            "common" => "common_direct",
            "differential" => "differential_direct",
            "real_plus" => "balanced_plus",
            "real_minus" => "balanced_minus",
            "imaginary_plus" => "balanced_plus_j",
            "imaginary_minus" => "balanced_minus_j",
            _ => panic!("unknown coherent role"),
        };
        let expected = v["coherent_sources"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == id)
            .unwrap();
        for i in 0..2 {
            let e = &expected["wave_vector_sqrt_W"][i];
            assert!(
                (C::from(drive.incident_wave_sqrt_w[i])
                    - C::new(number(&e["re"]), number(&e["im"])))
                .norm()
                    < 1e-14
            );
            assert!(
                (drive.port_powers_w[i] - number(&expected["source_powers_W"][i])).abs() < 1e-14
            );
            assert!(
                (drive.port_phases_deg[i] - number(&expected["source_phases_deg"][i])).abs()
                    < 1e-12
            );
        }
    }
    let mut reversed = m.clone();
    std::mem::swap(
        &mut reversed.imaginary_plus_w,
        &mut reversed.imaginary_minus_w,
    );
    let wrong = field_loss_thermal_reference(&reversed, &basis, &controls()).unwrap();
    let u = DMatrix::from_row_slice(
        2,
        2,
        &[
            C::new(1., 0.),
            C::new(1., 0.),
            C::new(1., 0.),
            C::new(-1., 0.),
        ],
    ) / C::new(2_f64.sqrt(), 0.);
    let wrong_g = DMatrix::from_row_slice(
        2,
        2,
        &wrong
            .terminal_loss_admittance_s
            .iter()
            .copied()
            .map(C::from)
            .collect::<Vec<_>>(),
    );
    let wrong_modal = u.adjoint() * wrong_g * u;
    let expected_modal = matrix(&v["known_G_common_differential_Siemens"]);
    let scaled_error = (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| {
            (wrong_modal[(i, j)] - C::from(expected_modal[i * 2 + j])).norm()
                / (expected_modal[i * 2 + i].re * expected_modal[j * 2 + j].re).sqrt()
        })
        .fold(0_f64, f64::max);
    assert!(
        scaled_error > 0.05,
        "imaginary sign reversal must not match the physical RC oracle"
    );
}
#[test]
fn rank_one_psd_does_not_grant_resolution_for_an_unrepresentable_measured_null() {
    let v = fixture();
    let a = v["rank_one_positive_diagonal_case"]["six_losses_W"]
        .as_array()
        .unwrap()
        .iter()
        .map(number)
        .collect::<Vec<_>>();
    let m = BalancedLossMeasurements {
        common_w: a[0],
        differential_w: a[1],
        real_plus_w: a[2],
        real_minus_w: a[3],
        imaginary_plus_w: a[4],
        imaginary_minus_w: a[5],
    };
    let identity = [
        Fourier { re: 1., im: 0. },
        Fourier::default(),
        Fourier::default(),
        Fourier { re: 1., im: 0. },
    ];
    // The unchanged high-precision fixture has a ~1e-89W balanced null.
    // Binary64 reconstruction predicts ~1e-24W; the NEW no-floor consistency
    // rule must refuse it. PSD/congruence alone never supplied null authority.
    assert!(field_loss_thermal_reference(&m, &identity, &controls()).is_err());
    assert!(balanced_loss_sources(0., 1., 1e-20).is_err());
    let zero = terminal_thermal_csd(&[C::default(); 4], 300.).unwrap();
    assert!(zero.positive_semidefinite);
    assert_eq!(zero.covariance_scale_a2_hz, 0.);
}
#[test]
fn field_loss_refuses_nonfinite_inconsistent_unresolved_and_singular_inputs_without_clipping() {
    let v = fixture();
    let (m, basis) = data(&v);
    for invalid in [f64::NAN, -1., 0., 1e-30] {
        assert!(balanced_loss_sources(invalid, m.differential_w, 1e-20).is_err());
    }
    assert!(balanced_loss_sources(1e-300, 1., 1e-310).is_err());
    let mut changed = m.clone();
    changed.real_plus_w = 1.;
    changed.real_minus_w = 0.;
    assert!(field_loss_thermal_reference(&changed, &basis, &controls()).is_err());
    changed = m.clone();
    changed.imaginary_plus_w = f64::NAN;
    assert!(field_loss_thermal_reference(&changed, &basis, &controls()).is_err());
    assert!(field_loss_thermal_reference(&m, &[Fourier::default(); 4], &controls()).is_err());
    let mut bad = controls();
    bad.reference_ohms = [50., 51.];
    assert!(field_loss_thermal_reference(&m, &basis, &bad).is_err());
    bad = controls();
    bad.temperature_k = 1e-300;
    assert!(field_loss_thermal_reference(&m, &basis, &bad).is_err());
    bad = controls();
    bad.maximum_relative_solve_residual = 1e-8;
    assert!(field_loss_thermal_reference(&m, &basis, &bad).is_err());
    let near_singular = [
        Fourier { re: 1., im: 0. },
        Fourier::default(),
        Fourier::default(),
        Fourier { re: 1e-12, im: 0. },
    ];
    assert!(field_loss_thermal_reference(&m, &near_singular, &controls()).is_err());
}
