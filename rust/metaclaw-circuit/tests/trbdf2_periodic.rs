use metaclaw_circuit::{DaeModel, JacobianEntries, Result, periodic::*};
use num_complex::Complex64;
use std::f64::consts::TAU;
struct Rc {
    c: f64,
    n: usize,
    algebraic: bool,
}
impl DaeModel for Rc {
    fn dimension(&self) -> usize {
        self.n
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        for i in 0..self.n {
            q[i] = if self.algebraic && i == self.n - 1 {
                0.
            } else {
                self.c * x[i]
            };
        }
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f.copy_from_slice(x);
        if self.algebraic {
            f[self.n - 1] -= x[0];
        }
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        let mut current = (0..self.n).map(|i| (i, i, 1.)).collect::<Vec<_>>();
        if self.algebraic {
            current.push((self.n - 1, 0, -1.));
        }
        Ok(Some(JacobianEntries {
            dimension: self.n,
            charge: (0..self.n - usize::from(self.algebraic))
                .map(|i| (i, i, self.c))
                .collect(),
            current,
        }))
    }
}
fn zero(_: f64, s: &mut [f64]) -> Result<()> {
    s.fill(0.);
    Ok(())
}
fn drive(t: f64, s: &mut [f64]) -> Result<()> {
    s.fill(0.);
    s[0] = (TAU * t).cos();
    Ok(())
}
fn options(rank: usize) -> TimeOptions {
    TimeOptions {
        method: IntegrationMethod::ConstrainedTrBdf2,
        charge_rank: Some(rank),
        ..Default::default()
    }
}
#[test]
fn second_order_and_lstable_stiff_decay_keep_endpoint_constraints() {
    let model = Rc {
        c: 1.,
        n: 2,
        algebraic: true,
    };
    let mut errors = Vec::new();
    for count in [32, 64, 128] {
        let tr = transient(&model, &zero, &[1., 7.], 0., 1., count, &options(1)).unwrap();
        assert_eq!(tr.stage_states.len(), count);
        for x in tr.states.iter().chain(&tr.stage_states) {
            assert!((x[0] - x[1]).abs() < 1e-10);
        }
        errors.push((tr.states.last().unwrap()[0] - (-1f64).exp()).abs());
    }
    assert!(
        errors[0] / errors[1] > 3.7 && errors[1] / errors[2] > 3.7,
        "{errors:?}"
    );
    let stiff = Rc {
        c: 1e-12,
        n: 2,
        algebraic: true,
    };
    let tr = transient(&stiff, &zero, &[1., 1.], 0., 1., 16, &options(1)).unwrap();
    assert!(tr.states[1][0].abs() < 1e-7 && tr.states.last().unwrap()[0].abs() < 1e-9);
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
fn nonlinear_charge_agrees_with_independent_rk4_and_refines_second_order() {
    let rhs = |x: f64| -(x + x * x * x) / (0.1 + 0.06 * x * x);
    let h = 0.2 / 20000.;
    let mut reference = 0.8;
    for _ in 0..20000 {
        let a = rhs(reference);
        let b = rhs(reference + h * a / 2.);
        let c = rhs(reference + h * b / 2.);
        let d = rhs(reference + h * c);
        reference += h * (a + 2. * b + 2. * c + d) / 6.;
    }
    let mut errors = Vec::new();
    for count in [32, 64, 128] {
        let tr = transient(&Nonlinear, &zero, &[0.8, 0.], 0., 0.2, count, &options(1)).unwrap();
        for x in tr.states.iter().chain(&tr.stage_states) {
            assert!((x[1] - x[0] * x[0]).abs() < 1e-9);
        }
        errors.push((tr.states.last().unwrap()[0] - reference).abs());
    }
    assert!(
        errors[0] / errors[1] > 3.7 && errors[1] / errors[2] > 3.7,
        "{errors:?}"
    );
    assert!(errors[2] < 1e-5);
}
#[test]
fn actual_stages_bind_sources_and_propagate_modulated_pac_without_interpolation() {
    let model = Rc {
        c: 0.1,
        n: 2,
        algebraic: true,
    };
    let mut controls = ShootingOptions::with_scales(vec![1.; 2]);
    controls.time = options(1);
    let orbit = driven_pss(&model, &drive, &[0., 3.], 1., 1024, &controls).unwrap();
    assert_eq!(orbit.stage_source_samples.len(), 1024);
    for change in 0..3 {
        let mut forged = orbit.clone();
        match change {
            0 => forged.stage_source_samples.clear(),
            1 => forged.trajectory.stage_states[17][0] += 0.01,
            _ => forged.stage_source_samples[17][0] += 0.01,
        };
        assert!(PreparedPeriodicLinearization::new(&model, &forged, &controls.time).is_err());
    }
    let mut prepared = PreparedPeriodicLinearization::new(&model, &orbit, &controls.time).unwrap();
    let profile = (0..=1024)
        .map(|i| {
            vec![
                Complex64::new((TAU * i as f64 / 1024.).cos(), 0.),
                Complex64::default(),
            ]
        })
        .collect::<Vec<_>>();
    let gamma = 2. - 2f64.sqrt();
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
    assert_eq!(response.linearized_stage_states.len(), 1024);
    for (i, f) in [-0.7, 1.3].iter().enumerate() {
        let expected = Complex64::new(0.5, 0.) / Complex64::new(1., TAU * f * 0.1);
        assert!((response.sideband_states[i][0] - expected).norm() / expected.norm() < 1e-5);
    }
    let stable = floquet(&model, &orbit, &controls.time).unwrap();
    assert!(stable.maximum_multiplier_magnitude < 0.001);
}
#[test]
fn streamed_long_grid_shooting_and_floquet_respect_separate_prepared_memory_budget() {
    let model = Rc {
        c: 0.1,
        n: 22,
        algebraic: false,
    };
    let mut controls = ShootingOptions::with_scales(vec![1.; 22]);
    controls.time.maximum_linear_workspace_bytes = 65536;
    let orbit = driven_pss(&model, &drive, &[0.; 22], 1., 4096, &controls).unwrap();
    let modes = floquet(&model, &orbit, &controls.time).unwrap();
    assert!((modes.maximum_multiplier_magnitude / (-10f64).exp() - 1.).abs() < 1e-5);
    assert!(PreparedPeriodicLinearization::new(&model, &orbit, &controls.time).is_err());
    controls.time.maximum_linear_workspace_bytes = 128 * 1024 * 1024;
    let mut prepared = PreparedPeriodicLinearization::new(&model, &orbit, &controls.time).unwrap();
    let mut input = vec![Complex64::default(); 22];
    input[0] = Complex64::new(1., 0.);
    let response = prepared.response(&input, 0.3, &[0]).unwrap();
    let expected = Complex64::new(1., 0.) / Complex64::new(1., TAU * 0.3 * 0.1);
    assert!((response.sideband_states[0][0] - expected).norm() / expected.norm() < 1e-5);
    controls.time.maximum_linear_workspace_bytes = 1_073_741_825;
    assert!(transient(&model, &zero, &[0.; 22], 0., 1., 1, &controls.time).is_err());
}
