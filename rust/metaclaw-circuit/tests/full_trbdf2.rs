use metaclaw_circuit::{DaeModel, JacobianEntries, Result, periodic::*};
use num_complex::Complex64;
use std::f64::consts::TAU;
fn zero(_: f64, out: &mut [f64]) -> Result<()> {
    out.fill(0.);
    Ok(())
}
fn controls() -> TimeOptions {
    TimeOptions {
        method: IntegrationMethod::TrBdf2,
        ..Default::default()
    }
}
struct Tiny;
impl DaeModel for Tiny {
    fn dimension(&self) -> usize {
        3
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q.copy_from_slice(&[x[0], 1e-35 * x[1], 0.]);
        Ok(())
    }
    fn charge_increment(&self, a: &[f64], b: &[f64], q: &mut [f64]) -> Result<()> {
        q.copy_from_slice(&[b[0] - a[0], 1e-35 * (b[1] - a[1]), 0.]);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f.copy_from_slice(&[x[0], x[1] - x[0], x[2] - x[0] - x[1]]);
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 3,
            charge: vec![(0, 0, 1.), (1, 1, 1e-35)],
            current: vec![
                (0, 0, 1.),
                (1, 1, 1.),
                (1, 0, -1.),
                (2, 2, 1.),
                (2, 0, -1.),
                (2, 1, -1.),
            ],
        }))
    }
}
#[test]
fn full_dae_policy_is_second_order_lstable_and_never_inverts_tiny_storage() {
    assert_eq!(
        TimeOptions::default().method,
        IntegrationMethod::Trapezoidal
    );
    assert_eq!(
        serde_json::to_value(IntegrationMethod::TrBdf2).unwrap(),
        "tr_bdf2"
    );
    let mut errors = vec![];
    for count in [32, 64, 128] {
        let flow = transient(&Tiny, &zero, &[1., 1., 2.], 0., 1., count, &controls()).unwrap();
        assert!(flow.initial_projection.is_none());
        assert_eq!(flow.states[0], [1., 1., 2.]);
        for x in flow.states.iter().chain(&flow.stage_states) {
            assert!((x[2] - x[0] - x[1]).abs() < 1e-10);
            assert!((x[1] - x[0]).abs() < 1e-10);
        }
        errors.push((flow.states.last().unwrap()[0] - (-1f64).exp()).abs());
    }
    assert!(
        errors[0] / errors[1] > 3.7 && errors[1] / errors[2] > 3.7,
        "{errors:?}"
    );
    let stiff_layer = transient(&Tiny, &zero, &[1., 0., 1.], 0., 1., 8, &controls()).unwrap();
    assert_eq!(stiff_layer.states[0], [1., 0., 1.]);
    assert!((stiff_layer.states[1][1] - stiff_layer.states[1][0]).abs() < 1e-10);
    // This is an off-manifold shooting extension, not a consistency projection:
    // the supplied state is retained; the full TR stage reflects its initial
    // algebraic residual, and the full BDF endpoint imposes that equation.
    let flow = transient(&Tiny, &zero, &[1., 1., 7.], 0., 0.1, 1, &controls()).unwrap();
    assert_eq!(flow.states[0][2], 7.);
    let z = &flow.stage_states[0];
    assert!((z[2] - z[0] - z[1] + 5.).abs() < 1e-10);
    let end = &flow.states[1];
    assert!((end[2] - end[0] - end[1]).abs() < 1e-10);
}
struct Nonlinear;
impl DaeModel for Nonlinear {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q.copy_from_slice(&[0.1 * x[0] + 0.02 * x[0].powi(3), 0.]);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f.copy_from_slice(&[x[0] + x[0].powi(3), x[1] - x[0] * x[0]]);
        Ok(())
    }
}
#[test]
fn full_nonlinear_charge_agrees_with_independent_rk4_and_backward_euler_refinement() {
    let rhs = |x: f64| -(x + x * x * x) / (0.1 + 0.06 * x * x);
    let mut reference = 0.8;
    let h = 0.2 / 20000.;
    for _ in 0..20000 {
        let a = rhs(reference);
        let b = rhs(reference + h * a / 2.);
        let c = rhs(reference + h * b / 2.);
        let d = rhs(reference + h * c);
        reference += h * (a + 2. * b + 2. * c + d) / 6.;
    }
    let mut errors = vec![];
    for count in [32, 64, 128] {
        let flow = transient(&Nonlinear, &zero, &[0.8, 0.64], 0., 0.2, count, &controls()).unwrap();
        for x in flow.states.iter().chain(&flow.stage_states) {
            assert!((x[1] - x[0] * x[0]).abs() < 1e-9);
        }
        errors.push((flow.states.last().unwrap()[0] - reference).abs());
    }
    assert!(
        errors[0] / errors[1] > 3.7 && errors[1] / errors[2] > 3.7,
        "{errors:?}"
    );
    assert!(errors[2] < 1e-5);
    let be = TimeOptions {
        method: IntegrationMethod::BackwardEuler,
        ..Default::default()
    };
    let coarse = transient(&Nonlinear, &zero, &[0.8, 0.64], 0., 0.2, 4096, &be).unwrap();
    let fine = transient(&Nonlinear, &zero, &[0.8, 0.64], 0., 0.2, 8192, &be).unwrap();
    let a = (coarse.states.last().unwrap()[0] - reference).abs();
    let b = (fine.states.last().unwrap()[0] - reference).abs();
    assert!(a / b > 1.9 && b < 5e-5);
}
struct Floating;
impl DaeModel for Floating {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        let v = 0.1 * (x[0] - x[1]);
        q.copy_from_slice(&[v, -v]);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f.copy_from_slice(x);
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 2,
            charge: vec![(0, 0, 0.1), (0, 1, -0.1), (1, 0, -0.1), (1, 1, 0.1)],
            current: vec![(0, 0, 1.), (1, 1, 1.)],
        }))
    }
    fn operating_limits(
        &self,
        x: &[f64],
        dx: &[f64],
    ) -> Result<Vec<metaclaw_circuit::OperatingLimit>> {
        Ok(vec![metaclaw_circuit::OperatingLimit {
            device_id: "bounded-linear-RC-fixture".into(),
            within_model_domain: x.iter().all(|v| v.is_finite() && v.abs() < 2.)
                && dx.iter().all(|v| v.is_finite() && v.abs() < 20.),
            observations: serde_json::json!({"node0_v":x[0],"node0_rate_v_per_s":dx[0]}),
        }])
    }
}
struct White;
impl NoiseModel for White {
    fn channel_names(&self) -> Vec<String> {
        vec!["independent-current".into()]
    }
    fn stationary_covariance(&self, _: f64) -> Result<Vec<Vec<Complex64>>> {
        Ok(vec![vec![Complex64::new(1., 0.)]])
    }
    fn coupling(&self, _: f64, _: &[f64], _: f64) -> Result<Vec<Vec<Complex64>>> {
        Ok(vec![
            vec![Complex64::new(1., 0.)],
            vec![Complex64::default()],
        ])
    }
}
#[test]
fn full_source_stages_combined_algebraic_constraints_pac_floquet_and_noise_are_bound() {
    let drive = |t: f64, s: &mut [f64]| {
        s.copy_from_slice(&[(TAU * t).cos(), 0.]);
        Ok(())
    };
    let mut opts = ShootingOptions::with_scales(vec![1.; 2]);
    opts.time = controls();
    let orbit = driven_pss(&Floating, &drive, &[1., 0.], 1., 1024, &opts).unwrap();
    validate_periodic_orbit(&Floating, &orbit, &opts.time).unwrap();
    let domain = sampled_operating_domain(&Floating, &orbit, &opts.time).unwrap();
    assert_eq!(domain.checked_state_samples, 2049);
    assert_eq!(domain.checked_device_samples, 2049);
    assert!(!domain.continuous_time_bound);
    let gamma = 2. - 2f64.sqrt();
    for (i, x) in orbit.trajectory.states.iter().enumerate() {
        assert!((x[0] + x[1] - (TAU * i as f64 / 1024.).cos()).abs() < 1e-10);
    }
    for (i, x) in orbit.trajectory.stage_states.iter().enumerate() {
        assert!((x[0] + x[1] - (TAU * (i as f64 + gamma) / 1024.).cos()).abs() < 1e-10);
    }
    for altered in 0..4 {
        let mut bad = orbit.clone();
        match altered {
            0 => bad.stage_source_samples.clear(),
            1 => bad.trajectory.stage_states[13][0] += 0.01,
            2 => bad.stage_source_samples[13][0] += 0.01,
            _ => bad.source_samples[0][0] += 0.01,
        };
        assert!(PreparedPeriodicLinearization::new(&Floating, &bad, &opts.time).is_err());
    }
    let response = periodic_small_signal(
        &Floating,
        &orbit,
        &[Complex64::new(1., 0.), Complex64::default()],
        0.3,
        &[0],
        &opts.time,
    )
    .unwrap();
    let v = Complex64::new(1., 0.) / Complex64::new(1., TAU * 0.3 * 0.2);
    let expected = [
        (Complex64::new(1., 0.) + v) * 0.5,
        (Complex64::new(1., 0.) - v) * 0.5,
    ];
    for (actual, expected) in response.sideband_states[0].iter().zip(expected) {
        assert!((*actual - expected).norm() < 1e-5);
    }
    let noise =
        cyclostationary_noise(&Floating, &orbit, &White, 0.3, &[0], &[0], &opts.time).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!((noise.covariance[i][j] - expected[i] * expected[j].conj()).norm() < 1e-5);
        }
    }
    let stable = floquet(&Floating, &orbit, &opts.time).unwrap();
    assert!((stable.maximum_multiplier_magnitude - (-5f64).exp()).abs() < 1e-6);
    let mut prepared = PreparedPeriodicLinearization::new(&Floating, &orbit, &opts.time).unwrap();
    let profile = (0..=1024)
        .map(|i| {
            vec![
                Complex64::new((TAU * i as f64 / 1024.).cos(), 0.),
                Complex64::default(),
            ]
        })
        .collect::<Vec<_>>();
    let stage = (0..1024)
        .map(|i| {
            vec![
                Complex64::new((TAU * (i as f64 + gamma) / 1024.).cos(), 0.),
                Complex64::default(),
            ]
        })
        .collect::<Vec<_>>();
    assert!(
        prepared
            .modulated_response(&profile, 0.3, &[-1, 1])
            .is_err()
    );
    let response = prepared
        .modulated_response_staged(&profile, &stage, 0.3, &[-1, 1])
        .unwrap();
    for (i, f) in [-0.7, 1.3].iter().enumerate() {
        let v = Complex64::new(1., 0.) / Complex64::new(1., TAU * f * 0.2);
        assert!(
            (response.sideband_states[i][0] - (Complex64::new(1., 0.) + v) * 0.25).norm() < 1e-5
        );
    }
}
