use metaclaw_circuit::{DaeModel, Result, periodic::*};
use num_complex::Complex64;
use std::f64::consts::TAU;
struct Rc;
impl DaeModel for Rc {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q.copy_from_slice(&[x[0], 0.]);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f.copy_from_slice(&[x[0], x[1] - x[0]]);
        Ok(())
    }
}
fn options() -> TimeOptions {
    TimeOptions {
        method: IntegrationMethod::ConstrainedTrapezoidal,
        charge_rank: Some(1),
        ..Default::default()
    }
}
fn zero(_: f64, s: &mut [f64]) -> Result<()> {
    s.fill(0.);
    Ok(())
}
#[test]
fn initial_charge_preserving_projection_removes_algebraic_alias_and_retains_order() {
    let options = options();
    let mut errors = Vec::new();
    for count in [16, 32, 64] {
        let result = transient(&Rc, &zero, &[1., 10.], 0., 1., count, &options).unwrap();
        let projection = result.initial_projection.as_ref().unwrap();
        assert!(projection.scaled_charge_change < 1e-10);
        assert!((projection.scaled_state_change - 9.).abs() < 1e-8);
        for x in &result.states {
            assert!((x[0] - x[1]).abs() < 1e-9);
        }
        errors.push((result.states.last().unwrap()[0] - (-1f64).exp()).abs());
    }
    assert!(
        errors[0] / errors[1] > 3.8 && errors[1] / errors[2] > 3.8,
        "{errors:?}"
    );
    assert!(transient(&Rc, &zero, &[1., 1.], 0., 1., 16, &TimeOptions::default()).is_err());
}
struct NonlinearCharge;
impl DaeModel for NonlinearCharge {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = 0.1 * x[0] + 0.02 * x[0].powi(3);
        q[1] = 0.;
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0] + x[0].powi(3);
        f[1] = x[1] - x[0] * x[0];
        Ok(())
    }
}
#[test]
fn nonlinear_charge_matches_independent_implicit_equation_and_ode_refinement() {
    let count = 256;
    let h = 0.2 / count as f64;
    let result = transient(
        &NonlinearCharge,
        &zero,
        &[0.8, 0.],
        0.,
        0.2,
        count,
        &options(),
    )
    .unwrap();
    let q = |x: f64| 0.1 * x + 0.02 * x.powi(3);
    let f = |x: f64| x + x.powi(3);
    let mut reference = 0.8;
    for state in result.states.iter().skip(1) {
        let old = reference;
        let mut x = old;
        for _ in 0..12 {
            x -= ((q(x) - q(old)) / h + 0.5 * (f(old) + f(x)))
                / ((0.1 + 0.06 * x * x) / h + 0.5 * (1. + 3. * x * x));
        }
        reference = x;
        assert!((state[0] - reference).abs() < 1e-9);
        assert!((state[1] - state[0] * state[0]).abs() < 1e-9);
    }
    let derivative = |x: f64| -(x + x * x * x) / (0.1 + 0.06 * x * x);
    let mut independent = 0.8;
    let fine_h = 0.2 / 20_000.;
    for _ in 0..20_000 {
        let a = derivative(independent);
        let b = derivative(independent + 0.5 * fine_h * a);
        let c = derivative(independent + 0.5 * fine_h * b);
        let d = derivative(independent + fine_h * c);
        independent += fine_h * (a + 2. * b + 2. * c + d) / 6.;
    }
    assert!((reference - independent).abs() < 1e-4);
}
struct Moving;
impl DaeModel for Moving {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = x[0].cos();
        q[1] = x[0].sin();
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0];
        f[1] = x[1] - x[0];
        Ok(())
    }
}
#[test]
fn moving_charge_subspace_and_wrong_rank_refuse() {
    assert!(transient(&Moving, &zero, &[0.5, 0.5], 0., 0.1, 16, &options()).is_err());
    let mut wrong = options();
    wrong.charge_rank = Some(0);
    assert!(transient(&Rc, &zero, &[1., 1.], 0., 0.1, 16, &wrong).is_err());
    wrong.charge_rank = None;
    assert!(transient(&Rc, &zero, &[1., 1.], 0., 0.1, 16, &wrong).is_err());
}
struct DisparateCharge;
impl DaeModel for DisparateCharge {
    fn dimension(&self) -> usize {
        3
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q.copy_from_slice(&[x[0] + 1e-35 * x[1], -x[0] + 1e-35 * x[1], 0.]);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f.copy_from_slice(&[x[0] + x[1], -x[0] + x[1], x[2] - x[0]]);
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<metaclaw_circuit::JacobianEntries>> {
        Ok(Some(metaclaw_circuit::JacobianEntries {
            dimension: 3,
            charge: vec![(0, 0, 1.), (0, 1, 1e-35), (1, 0, -1.), (1, 1, 1e-35)],
            current: vec![
                (0, 0, 1.),
                (0, 1, 1.),
                (1, 0, -1.),
                (1, 1, 1.),
                (2, 0, -1.),
                (2, 2, 1.),
            ],
        }))
    }
}
#[test]
fn explicit_charge_incidence_preserves_tiny_storage_without_numeric_rank_guess() {
    let mut options = options();
    options.charge_rank = Some(2);
    options.charge_row_basis = vec![vec![1., -1., 0.], vec![1., 1., 0.]];
    let result = transient(
        &DisparateCharge,
        &zero,
        &[0., 1., 4.],
        0.,
        0.1,
        16,
        &options,
    )
    .unwrap();
    for (index, state) in result.states.iter().enumerate() {
        assert!(state[0].abs() < 1e-10 && state[2].abs() < 1e-10);
        assert!((state[1] - if index % 2 == 0 { 1. } else { -1. }).abs() < 1e-10);
    }
    options.charge_row_basis[1] = options.charge_row_basis[0].clone();
    assert!(
        transient(
            &DisparateCharge,
            &zero,
            &[0., 1., 0.],
            0.,
            0.1,
            16,
            &options
        )
        .is_err()
    );
    options.charge_row_basis = vec![vec![1., 0., 0.], vec![0., 0., 1.]];
    assert!(
        transient(
            &DisparateCharge,
            &zero,
            &[0., 1., 0.],
            0.,
            0.1,
            16,
            &options
        )
        .is_err()
    );
}
#[test]
fn constrained_shooting_floquet_and_pac_have_no_algebraic_minus_one_mode() {
    let mut shooting = ShootingOptions::with_scales(vec![1.; 2]);
    shooting.time = options();
    let forcing = |t: f64, s: &mut [f64]| {
        s.copy_from_slice(&[(TAU * t).cos(), 0.]);
        Ok(())
    };
    let orbit = driven_pss(&Rc, &forcing, &[0., 7.], 1., 512, &shooting).unwrap();
    let response = periodic_small_signal(
        &Rc,
        &orbit,
        &[Complex64::new(1., 0.), Complex64::default()],
        0.3,
        &[0],
        &shooting.time,
    )
    .unwrap();
    let expected = Complex64::new(1., 0.) / Complex64::new(1., TAU * 0.3);
    assert!((response.sideband_states[0][0] - expected).norm() / expected.norm() < 5e-5);
    assert!((response.sideband_states[0][1] - expected).norm() / expected.norm() < 5e-5);
    let modes = floquet(&Rc, &orbit, &shooting.time).unwrap().multipliers;
    assert!(modes.iter().any(|m| m.norm() < 1e-9));
    assert!(
        modes
            .iter()
            .any(|m| (*m - Complex64::new((-1f64).exp(), 0.)).norm() < 1e-5)
    );
    assert!(
        modes
            .iter()
            .all(|m| (*m + Complex64::new(1., 0.)).norm() > 0.5)
    );
}
struct Hopf;
impl DaeModel for Hopf {
    fn dimension(&self) -> usize {
        3
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q.copy_from_slice(&[x[0], x[1], 0.]);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        let a = 2. * (1. - x[0] * x[0] - x[1] * x[1]);
        f[0] = -TAU * x[1] - a * x[0];
        f[1] = TAU * x[0] - a * x[1];
        f[2] = x[2] - 2. * x[0] + x[1];
        Ok(())
    }
}
struct Noise;
impl NoiseModel for Noise {
    fn channel_names(&self) -> Vec<String> {
        vec!["x".into(), "y".into()]
    }
    fn stationary_covariance(&self, f: f64) -> Result<Vec<Vec<Complex64>>> {
        let c = Complex64::new(1e-12 * (1. + 0.1 / f.abs()), 0.);
        Ok(vec![
            vec![c, Complex64::default()],
            vec![Complex64::default(), c],
        ])
    }
    fn coupling(&self, _: f64, state: &[f64], _: f64) -> Result<Vec<Vec<Complex64>>> {
        let a = Complex64::new(1. + 0.4 * state[0] / state[0].hypot(state[1]), 0.);
        Ok(vec![
            vec![a, Complex64::default()],
            vec![Complex64::default(), a],
            vec![Complex64::default(); 2],
        ])
    }
}
#[test]
fn second_order_index1_unknown_period_and_colored_phase_noise_refine() {
    check_phase(IntegrationMethod::ConstrainedTrapezoidal);
}
#[test]
fn lstable_index1_unknown_period_and_colored_phase_noise_refine() {
    check_phase(IntegrationMethod::ConstrainedTrBdf2);
}
fn check_phase(method: IntegrationMethod) {
    let mut shooting = ShootingOptions::with_scales(vec![1.; 3]);
    shooting.time.method = method;
    shooting.time.charge_rank = Some(2);
    let orbit = autonomous_pss(
        &Hopf,
        &[0.99, 0.01, 0.],
        1.,
        [0.9, 1.1],
        &[1., 0., 2.],
        &[0., 1., 0.],
        512,
        &shooting,
    )
    .unwrap();
    assert!((orbit.period_s - 1.).abs() < 2e-5);
    let offsets = [0.01, 0.05];
    let orders = [-2, -1, 0, 1, 2];
    let result =
        autonomous_phase_noise(&Hopf, &orbit, &Noise, &offsets, &orders, &shooting.time).unwrap();
    for (i, &offset) in offsets.iter().enumerate() {
        let expected_rate = orders
            .iter()
            .zip([0.02, 0.5, 0.04, 0.5, 0.02])
            .map(|(&k, w)| w * 1e-12 * (1. + 0.1 / (offset + k as f64 / orbit.period_s).abs()))
            .sum::<f64>();
        let error =
            (result.phase_two_sided_psd[i] / (expected_rate / (TAU * offset).powi(2)) - 1.).abs();
        assert!(error < 0.002, "{error}");
    }
}
