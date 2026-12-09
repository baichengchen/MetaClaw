//! Prospective .001 six-power gate; PSD/congruence alone cannot validate data.
use metaclaw_circuit::{
    coupling::coax::{BalancedLossMeasurements, FieldLossControls, field_loss_thermal_reference},
    hb::Fourier,
};
fn controls() -> FieldLossControls {
    FieldLossControls {
        reference_ohms: [50., 50.],
        temperature_k: 300.15,
        minimum_resolved_direct_loss_w: 1e-20,
        maximum_voltage_basis_condition: 1e8,
        maximum_relative_solve_residual: 1e-10,
    }
}
fn basis() -> [Fourier; 4] {
    [
        Fourier { re: 1., im: 0. },
        Fourier::default(),
        Fourier::default(),
        Fourier { re: 1., im: 0. },
    ]
}
#[test]
fn positive_psd_diagonal_and_zero_congruence_do_not_admit_inconsistent_six_powers() {
    let data = BalancedLossMeasurements {
        common_w: 0.25,
        differential_w: 0.5,
        real_plus_w: 0.,
        real_minus_w: 0.,
        imaginary_plus_w: 0.,
        imaginary_minus_w: 0.,
    };
    assert!(field_loss_thermal_reference(&data, &basis(), &controls()).is_err());
}
#[test]
fn valid_nonzero_imaginary_cross_has_the_declared_sign_and_unchanged_operator() {
    let b = 0.5_f64.sqrt();
    let n = 1. + b * b;
    let data = BalancedLossMeasurements {
        common_w: 0.25,
        differential_w: 0.5,
        real_plus_w: 0.5 / n,
        real_minus_w: 0.5 / n,
        imaginary_plus_w: (0.5 - 2. * b * 0.05) / n,
        imaginary_minus_w: (0.5 + 2. * b * 0.05) / n,
    };
    let result = field_loss_thermal_reference(&data, &basis(), &controls()).unwrap();
    assert!(result.numerical_checks_accepted);
    assert!((result.q_common_differential[1].im - 0.05).abs() < 1e-15);
    assert_eq!(
        result.terminal_loss_admittance_s[1],
        result.q_common_differential[1]
    );
}

#[test]
fn gate_has_no_added_floor_slack_or_zero_null_authority_and_checks_actual_phases() {
    use metaclaw_circuit::coupling::coax::{
        balanced_loss_sources, coherent_power_consistency, field_loss_thermal_reference_with_design,
    };
    let design = balanced_loss_sources(0.25, 0.5, 1e-20).unwrap();
    let b = design.beta;
    let n = 1. + b * b;
    let m = BalancedLossMeasurements {
        common_w: 0.25,
        differential_w: 0.5,
        real_plus_w: 0.5 / n,
        real_minus_w: 0.5 / n,
        imaginary_plus_w: 0.5 / n,
        imaginary_minus_w: 0.5 / n,
    };
    let mut near = m.clone();
    near.real_plus_w *= 1.0009;
    near.real_minus_w *= 1.0009;
    assert!(field_loss_thermal_reference(&near, &basis(), &controls()).is_ok());
    near.real_plus_w = m.real_plus_w * 1.0011;
    near.real_minus_w = m.real_minus_w * 1.0011;
    assert!(field_loss_thermal_reference(&near, &basis(), &controls()).is_err());
    let zero = BalancedLossMeasurements {
        common_w: 0.,
        differential_w: 0.,
        real_plus_w: 0.,
        real_minus_w: 0.,
        imaginary_plus_w: 0.,
        imaginary_minus_w: 0.,
    };
    let check =
        coherent_power_consistency(&[Fourier::default(); 4], &zero, &design.drives).unwrap();
    assert!(check.exact_zero_consistency_only.iter().all(|v| *v));
    assert!(!check.native_null_authority);
    assert!(
        field_loss_thermal_reference_with_design(&zero, &basis(), &controls(), &design).is_err()
    );
    let mut wrong = design.clone();
    wrong.drives[2].port_phases_deg[0] += 1.;
    assert!(field_loss_thermal_reference_with_design(&m, &basis(), &controls(), &wrong).is_err());
    let mut bad = m.clone();
    bad.real_plus_w = f64::NAN;
    assert!(field_loss_thermal_reference(&bad, &basis(), &controls()).is_err());
    bad.real_plus_w = -1e-30;
    assert!(field_loss_thermal_reference(&bad, &basis(), &controls()).is_err());
}

#[test]
fn a_partition_uses_actual_shared_design_instead_of_regenerating_its_own_beta() {
    use metaclaw_circuit::coupling::coax::{
        balanced_loss_sources, field_loss_thermal_reference_with_design,
    };
    let design = balanced_loss_sources(0.25, 0.5, 1e-20).unwrap();
    let b = design.beta;
    let n = 1. + b * b;
    let m = BalancedLossMeasurements {
        common_w: 0.1,
        differential_w: 0.4,
        real_plus_w: 0.3 / n,
        real_minus_w: 0.3 / n,
        imaginary_plus_w: (0.3 - 2. * b * 0.01) / n,
        imaginary_minus_w: (0.3 + 2. * b * 0.01) / n,
    };
    let v = field_loss_thermal_reference_with_design(&m, &basis(), &controls(), &design).unwrap();
    assert!(v.numerical_checks_accepted);
    assert!((v.q_common_differential[1].im - 0.01).abs() < 1e-15);
    assert!(field_loss_thermal_reference(&m, &basis(), &controls()).is_err());
    let mut wrong = design.clone();
    wrong.drives[2].incident_wave_sqrt_w[0].re *= 0.99;
    assert!(field_loss_thermal_reference_with_design(&m, &basis(), &controls(), &wrong).is_err());
}
