use metaclaw_circuit::{
    DaeModel, Result,
    numerics::{NewtonOptions, solve_newton},
    rf::*,
    thermal::*,
};
use num_complex::Complex64;
fn point(input_dbm: f64, gain_db: f64) -> PowerPoint {
    let p = 1e-3 * 10f64.powf(input_dbm / 10.);
    PowerPoint {
        input_dbm,
        net_input_w: p,
        output_fundamental_w: p * 10f64.powf(gain_db / 10.),
        dc_supply_w: 1.,
        settled: true,
        model_limits_passed: true,
        numerical_refinement_passed: true,
    }
}
#[test]
fn compression_requires_real_bracket_and_admitted_powers() {
    assert!(
        compression(&[point(-30., 10.), point(-20., 9.8)], 1.)
            .unwrap()
            .is_none()
    );
    let points = [point(-30., 10.), point(-20., 9.5), point(-10., 8.5)];
    let crossing = compression(&points, 1.).unwrap().unwrap();
    assert!((crossing.input_dbm + 15.).abs() < 1e-12);
    let mut bad = point(-10., 8.);
    bad.settled = false;
    assert!(compression(&[point(-30., 10.), bad], 1.).is_err());
}
#[test]
fn two_tone_intercept_checks_cubic_slopes() {
    let points: Vec<_> = [-40., -35., -30.]
        .iter()
        .map(|&p| IntermodPoint {
            input_per_tone_dbm: p,
            fundamental_dbm: p + 10.,
            im3_dbm: 3. * p + 30.,
        })
        .collect();
    let result = third_order_intercept(&points, 0.05).unwrap();
    assert!((result.input_dbm + 10.).abs() < 1e-10);
    assert!((result.output_dbm).abs() < 1e-10);
    assert!(result.extrapolated);
    let bad: Vec<_> = points
        .iter()
        .map(|p| IntermodPoint {
            im3_dbm: p.input_per_tone_dbm + 5.,
            ..p.clone()
        })
        .collect();
    assert!(third_order_intercept(&bad, 0.05).is_err());
}
#[test]
fn iq_evm_alignment_and_coherent_acpr_have_explicit_normalization() {
    let reference = vec![
        Complex64::new(1., 1.),
        Complex64::new(-1., 1.),
        Complex64::new(-1., -1.),
        Complex64::new(1., -1.),
    ];
    let g = Complex64::new(0.8, 0.3);
    let actual: Vec<_> = reference.iter().map(|r| r * g).collect();
    assert!(
        evm(&reference, &actual, Alignment::ComplexGain)
            .unwrap()
            .rms_fraction
            < 1e-14
    );
    assert!(
        evm(&reference, &actual, Alignment::None)
            .unwrap()
            .rms_fraction
            > 0.1
    );
    let samples: Vec<_> = (0..256)
        .map(|t| {
            Complex64::new(1., 0.)
                + 0.1 * Complex64::from_polar(1., std::f64::consts::TAU * 32. * t as f64 / 256.)
        })
        .collect();
    let result = channel_power(
        &samples,
        256.,
        &[
            Band {
                lower_hz: -8.,
                upper_hz: 8.,
            },
            Band {
                lower_hz: 24.,
                upper_hz: 40.,
            },
        ],
    )
    .unwrap();
    assert!((result[0].power_w - 1.).abs() < 1e-12);
    assert!(
        (adjacent_channel_ratio_db(&result[0], &result[1])
            .unwrap()
            .unwrap()
            + 20.)
            .abs()
            < 1e-10
    );
}
struct Resistor;
impl ThermalDevice for Resistor {
    fn electrical_dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], _: f64, o: &mut [f64]) -> Result<()> {
        o.fill(0.);
        Ok(())
    }
    fn current(&self, x: &[f64], t: f64, o: &mut [f64]) -> Result<()> {
        o[0] = x[0] / (100. * (1. + 0.003 * (t - 300.)));
        Ok(())
    }
    fn dissipated_power_w(&self, x: &[f64], t: f64) -> Result<f64> {
        Ok(x[0] * x[0] / (100. * (1. + 0.003 * (t - 300.))))
    }
}
#[test]
fn electrothermal_state_matches_independent_joule_equilibrium() {
    let m = Electrothermal {
        device: Resistor,
        ambient_k: 300.,
        resistance_k_w: 50.,
        capacitance_j_k: 0.1,
        admitted_temperature_k: [250., 450.],
    };
    let result = solve_newton(&[1., 300.], &NewtonOptions::default(), |x| {
        let mut r = vec![0.; 2];
        m.current(x, &mut r)?;
        r[0] -= 0.01;
        Ok(r)
    })
    .unwrap();
    let rise = 0.01f64.powi(2) * 100. * 50. / (1. - 0.01f64.powi(2) * 100. * 50. * 0.003);
    assert!((result.state[1] - 300. - rise).abs() < 1e-7);
    assert!(m.current(&[1., 500.], &mut [0.; 2]).is_err());
}
