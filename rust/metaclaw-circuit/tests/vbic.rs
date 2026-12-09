use metaclaw_circuit::{devices::vbic::*, numerics::NewtonOptions};
use nalgebra::linalg::SymmetricEigen;
use num_complex::Complex64;

fn state(p: &VbicParameters) -> [f64; 15] {
    let pins = [1.2, 0.85, 0., 0.];
    let mut out = [0.; 15];
    out[..4].copy_from_slice(&pins);
    out[4..].copy_from_slice(&p.initial_internal(pins));
    out[11] = 0.002;
    out[12] = 0.002;
    out[13] = 8.;
    out
}
#[test]
fn all_electrical_currents_charges_and_derivatives_conserve_with_exposed_states() {
    let p = IhpRecipe::default().resolve().unwrap();
    assert_eq!(p.xrbi, 0.9);
    assert_eq!(p.xrbx, 0.9);
    assert_eq!(p.xrci, 0.245);
    assert_eq!(p.xrcx, 0.245);
    assert_eq!(p.xrbp, 0.245);
    let e = p.evaluate(&state(&p), 300.15).unwrap();
    let electrical = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14];
    for values in [&e.current, &e.charge] {
        let sum: f64 = electrical.iter().map(|&i| values[i]).sum();
        let scale = electrical
            .iter()
            .map(|&i| values[i].abs())
            .sum::<f64>()
            .max(1e-30);
        assert!(sum.abs() / scale < 1e-12);
    }
    for matrix in [&e.current_jacobian, &e.charge_jacobian] {
        for (col, _) in matrix[0].iter().enumerate() {
            let sum: f64 = electrical.iter().map(|&row| matrix[row][col]).sum();
            let scale = electrical
                .iter()
                .map(|&row| matrix[row][col].abs())
                .sum::<f64>()
                .max(1e-30);
            assert!(sum.abs() / scale < 1e-12, "column{col}: {sum}/{scale}");
        }
    }
}
#[test]
fn forward_ad_includes_every_thermal_delay_and_internal_derivative() {
    let p = IhpRecipe::default().resolve().unwrap();
    let x = state(&p);
    let e = p.evaluate(&x, 300.15).unwrap();
    for col in 0..15 {
        let h = if col == 13 {
            1e-3
        } else if col == 11 || col == 12 {
            1e-7
        } else {
            1e-6
        };
        let mut a = x;
        let mut b = x;
        a[col] += h;
        b[col] -= h;
        let upper = p.evaluate(&a, 300.15).unwrap();
        let lower = p.evaluate(&b, 300.15).unwrap();
        for (matrix, u, l) in [
            (&e.current_jacobian, &upper.current, &lower.current),
            (&e.charge_jacobian, &upper.charge, &lower.charge),
        ] {
            let column_scale = (0..15)
                .map(|r| matrix[r][col].abs())
                .fold(0_f64, f64::max)
                .max(1e-30);
            for row in 0..15 {
                let numeric = (u[row] - l[row]) / (2. * h);
                let error = (matrix[row][col] - numeric).abs() / column_scale;
                assert!(
                    error < 2e-5,
                    "({row},{col}) analytic={} numeric={numeric} scaled_error={error}",
                    matrix[row][col]
                );
            }
        }
    }
    assert!(e.current_jacobian[13][7].abs() > 1e-6);
    assert!(e.charge_jacobian[11][11] > 0.);
    assert!(e.charge_jacobian[12][12] > 0.);
    assert!(e.charge_jacobian[13][13] > 0.);
}
#[test]
fn actual_device_dc_ac_and_intrinsic_noise_keep_full_internal_states() {
    let p = IhpRecipe::default().resolve().unwrap();
    let device = ClampedDevice {
        parameters: &p,
        terminal_voltages: [1.2, 0.85, 0., 0.],
        ambient_temperature_k: 300.15,
    };
    let options = NewtonOptions {
        absolute_tolerance: 1e-14,
        relative_tolerance: 1e-10,
        max_iterations: 100,
        ..Default::default()
    };
    let point = device.operating_point(&options, None).unwrap();
    assert_eq!(point.full_state.len(), 15);
    assert!(point.internal_residual_norm < 1e-12);
    assert!(point.terminal_currents_a[0] > 0.001 && point.terminal_currents_a[0] < 0.012);
    assert!(point.junction_temperature_k > 300.15 && point.junction_temperature_k < 398.15);
    for f in [1e6, 1e9, 10e9, 60e9] {
        let y = device.terminal_admittance(&point, f).unwrap();
        assert!(y[(0, 1)].norm() > 1e-3);
        for col in 0..4 {
            assert!((0..4).map(|r| y[(r, col)]).sum::<Complex64>().norm() < 1e-10 * y.norm());
        }
        let n = device.terminal_noise(&point, f).unwrap();
        let scale = n.norm();
        assert!(scale > 0.);
        assert!((&n - n.adjoint()).norm() < 1e-12 * scale);
        let eig = SymmetricEigen::new(n / Complex64::new(scale, 0.));
        assert!(eig.eigenvalues.iter().all(|v| *v >= -1e-10));
    }
}
#[test]
fn geometry_corners_and_common_voltage_shift_do_not_hide_or_replace_the_model() {
    for nx in [1, 4, 8] {
        for corner in [IhpCorner::Typical, IhpCorner::Fast, IhpCorner::Slow] {
            let p = IhpRecipe {
                nx,
                corner,
                ..Default::default()
            }
            .resolve()
            .unwrap();
            let mut x = state(&p);
            let e = p.evaluate(&x, 300.15).unwrap();
            for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14] {
                x[i] += 0.2;
            }
            let shifted = p.evaluate(&x, 300.15).unwrap();
            for (a, b) in e
                .current
                .iter()
                .zip(&shifted.current)
                .chain(e.charge.iter().zip(&shifted.charge))
            {
                assert!((a - b).abs() < 1e-11 * a.abs().max(b.abs()).max(1e-20));
            }
        }
    }
    assert!(
        IhpRecipe {
            nx: 0,
            ..Default::default()
        }
        .resolve()
        .is_err()
    );
    let p = IhpRecipe::default().resolve().unwrap();
    let mut x = state(&p);
    x[13] = 1000.;
    assert!(p.evaluate(&x, 300.15).is_err());
    let mut p = p;
    p.nf = f64::NAN;
    assert!(
        p.evaluate(&state(&IhpRecipe::default().resolve().unwrap()), 300.15)
            .is_err()
    );
}

#[test]
fn periodic_noise_has_fixed_physical_channels_and_conservative_signed_frequency_injection() {
    use metaclaw_circuit::periodic::NoiseModel;
    let p = IhpRecipe::default().resolve().unwrap();
    let noise = VbicNoise {
        parameters: &p,
        ambient_temperature_k: 300.15,
    };
    let x = state(&p);
    let evaluated = p.evaluate(&x, 300.15).unwrap();
    assert_eq!(noise.channel_names().len(), 16);
    for frequency in [1e3, 2e9, 60e9] {
        let positive = noise.coupling(0., &x, frequency).unwrap();
        let negative = noise.coupling(0., &x, -frequency).unwrap();
        let covariance = noise.stationary_covariance(frequency).unwrap();
        for channel in 0..15 {
            assert_eq!(covariance[channel][channel], Complex64::new(1., 0.));
            let sum: Complex64 = positive.iter().map(|row| row[channel]).sum();
            assert_eq!(sum, Complex64::default());
            for row in 0..15 {
                assert_eq!(positive[row][channel], negative[row][channel].conj());
            }
        }
        // Splitting independent shot/flicker processes preserves every
        // same-state stationary covariance, including terminal correlations.
        for (i, row) in positive.iter().enumerate() {
            for (j, other) in positive.iter().enumerate() {
                let actual: Complex64 = row.iter().zip(other).map(|(a, b)| a * b.conj()).sum();
                let mut expected = 0.;
                let mut scale = 0.;
                for primitive in &evaluated.noise {
                    let incidence = |at| {
                        f64::from(at == primitive.positive) - f64::from(at == primitive.negative)
                    };
                    let contribution = primitive.one_sided_psd(frequency).unwrap() / 2.
                        * incidence(i)
                        * incidence(j);
                    expected += contribution;
                    scale += contribution.abs();
                }
                assert!(
                    (actual - Complex64::new(expected, 0.)).norm()
                        <= 1e-14 * scale.max(f64::MIN_POSITIVE)
                );
            }
        }
        assert!(positive[13].iter().all(|v| *v == Complex64::default()));
    }
    assert!(noise.injection(&x, 0.).is_err());
    assert!(noise.coupling(f64::NAN, &x, 1e9).is_err());
    let mut zero_flicker = p;
    zero_flicker.kfn = 0.;
    let noise = VbicNoise {
        parameters: &zero_flicker,
        ambient_temperature_k: 300.15,
    };
    assert_eq!(noise.channel_names(), NOISE_CHANNELS);
    assert_eq!(
        noise.injection(&state(&zero_flicker), 1e9).unwrap()[0].len(),
        16
    );
    for row in noise.injection(&state(&zero_flicker), 1e9).unwrap() {
        for column in [1, 3, 6] {
            assert_eq!(row[column], Complex64::default());
        }
    }
}

#[test]
fn independent_shot_and_flicker_preserve_distinct_bias_modulation_covariance() {
    let p = IhpRecipe::default().resolve().unwrap();
    assert_eq!(p.afn, 1.8);
    let x = state(&p);
    let mut y = x;
    y[7] += 0.04; // BI: changes IBEI while retaining the same model and temperature.
    let a = p.evaluate(&x, 300.15).unwrap().noise[0].clone();
    let b = p.evaluate(&y, 300.15).unwrap().noise[0].clone();
    let frequency = (a.flicker_coefficient / a.white_a2_per_hz).powf(1. / a.flicker_exponent);
    let flicker = |s: &NoisePrimitive| s.flicker_coefficient / frequency.powf(s.flicker_exponent);
    let noise = VbicNoise {
        parameters: &p,
        ambient_temperature_k: 300.15,
    };
    let ax = noise.injection(&x, frequency).unwrap();
    let by = noise.injection(&y, frequency).unwrap();
    let actual =
        ax[a.positive][0] * by[b.positive][0].conj() + ax[a.positive][1] * by[b.positive][1].conj();
    let independent = (a.white_a2_per_hz * b.white_a2_per_hz).sqrt() / 2.
        + (flicker(&a) * flicker(&b)).sqrt() / 2.;
    let fused =
        (a.one_sided_psd(frequency).unwrap() * b.one_sided_psd(frequency).unwrap()).sqrt() / 2.;
    assert!((actual.re - independent).abs() <= 1e-14 * independent);
    assert!((fused - independent) / independent > 1e-4);
    assert_eq!(
        NOISE_SEMANTICS_ID,
        "metaclaw.vbic-independent-shot-flicker/3"
    );
}

#[test]
fn waveform_stress_uses_explicit_total_current_and_circuit_mapping_follows_actual_mna() {
    use metaclaw_circuit::DaeModel;
    let p = IhpRecipe::default().resolve().unwrap();
    let x = state(&p);
    let report = p.stress(&x, 300.15, Some(0.004)).unwrap();
    assert!(report.within_model_card_stress);
    assert!(report.supplied_total_collector_current);
    assert!(!report.physical_qualified);
    assert!(
        !p.stress(&x, 300.15, Some(0.012))
            .unwrap()
            .within_model_card_stress
    );
    assert!(
        !p.stress(&x, 300.15, None)
            .unwrap()
            .supplied_total_collector_current
    );
    assert!(p.stress(&x, 300.15, Some(f64::NAN)).is_err());
    let circuit = AmplifierCircuit::ihp(&IhpRecipe::default(), 0.85, 1.2).unwrap();
    assert_eq!(circuit.network.dimension(), 21);
    assert_eq!(
        circuit
            .network
            .internal_state_range(circuit.device_element)
            .unwrap(),
        6..17
    );
    assert_eq!(
        circuit.supplies[0].branch_current_state,
        circuit.network.branch_equation(5).unwrap()
    );
    assert_eq!(
        circuit.supplies[1].branch_current_state,
        circuit.network.branch_equation(6).unwrap()
    );
    assert_eq!(
        circuit.dc_source[circuit.supplies[0].branch_current_state],
        1.2
    );
    assert_eq!(
        circuit.dc_source[circuit.supplies[1].branch_current_state],
        0.85
    );
    assert!(AmplifierCircuit::ihp(&IhpRecipe::default(), f64::NAN, 1.2).is_err());
}

#[test]
fn charge_change_preserves_small_linear_storage_changes_without_altering_nonlinear_charge() {
    let p = IhpRecipe::default().resolve().unwrap();
    let from = state(&p);
    let mut to = from;
    to[11] += 1e-12;
    to[12] -= 1e-12;
    to[13] += 2_f64.powi(-38);
    let delta = p.charge_increment(&from, &to, 300.15).unwrap();
    assert_eq!(delta[11], p.td * (to[11] - from[11]));
    assert_eq!(delta[12], (p.td / 3.) * (to[12] - from[12]));
    assert_eq!(delta[13], p.cth * (to[13] - from[13]));
    let a = p.evaluate(&from, 300.15).unwrap();
    let b = p.evaluate(&to, 300.15).unwrap();
    for row in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14] {
        assert_eq!(delta[row], b.charge[row] - a.charge[row]);
    }
    let reverse = p.charge_increment(&to, &from, 300.15).unwrap();
    assert!(delta.iter().zip(reverse).all(|(a, b)| *a == -b));
    assert!(p.charge_increment(&from[..14], &to, 300.15).is_err());
}
