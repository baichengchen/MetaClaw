use metaclaw_circuit::{
    DaeModel, Result,
    envelope::{self, Options, SourcePoint},
    hb::{self, Fourier, HarmonicSource, Lattice, Spectrum},
};
use num_complex::Complex64;

struct Rc;
impl DaeModel for Rc {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = 0.3 * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0];
        Ok(())
    }
}
fn source(lattice: &Lattice, coefficient: f64) -> HarmonicSource {
    let mut value = Spectrum::zeros(1, lattice).unwrap();
    value
        .set(
            lattice,
            0,
            &[1],
            Fourier {
                re: coefficient,
                im: 0.,
            },
        )
        .unwrap();
    value
}

#[test]
fn complex_rc_envelope_step_converges_to_analytic_solution_with_slowstep_refinement() {
    let lattice = Lattice::new(vec![2.], vec![1], 2).unwrap();
    let initial = source(&lattice, 0.);
    let drive = source(&lattice, 0.5);
    let omega = core::f64::consts::TAU * 2.;
    let a = Complex64::new(1., omega * 0.3);
    let exact = Complex64::new(0.5, 0.) / a * (Complex64::new(1., 0.) - (-a * (0.1 / 0.3)).exp());
    let mut errors = Vec::new();
    for steps in [10, 20] {
        // An explicit turn-on jump is admitted for this mathematical test.
        let options = Options {
            maximum_relative_source_step: 1.,
            maximum_slow_step_s: 0.02,
            ..Options::default()
        };
        let sequence: Vec<_> = (1..=steps)
            .map(|k| SourcePoint {
                time_s: 0.1 * k as f64 / steps as f64,
                source: drive.clone(),
            })
            .collect();
        let solution = envelope::solve(&Rc, &lattice, &initial, &sequence, &options).unwrap();
        let result = Complex64::from(
            solution
                .points
                .last()
                .unwrap()
                .spectrum
                .get(&lattice, 0, &[1])
                .unwrap(),
        );
        errors.push((result - exact).norm());
        assert!(solution.points.iter().all(|p| p.residual_norm < 1e-10));
        assert_eq!(solution.slow_derivative_order, 1);
        assert_eq!(solution.stationary_carrier_frequencies_hz, vec![2.]);
    }
    assert!(errors[1] < 0.7 * errors[0], "{errors:?}");
    assert!(errors[1] < 0.01);
}

struct Nonlinear;
impl DaeModel for Nonlinear {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = 0.2 * x[0] + 0.4 * x[0].powi(3);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0] + 0.5 * x[0].powi(3);
        Ok(())
    }
}
#[test]
fn stationary_nonlinear_envelope_preserves_the_converged_hb_state() {
    let lattice = Lattice::new(vec![1.], vec![3], 3).unwrap();
    let input = source(&lattice, 0.1);
    let sequence: Vec<_> = (1..=5)
        .map(|k| SourcePoint {
            time_s: 0.1 * k as f64,
            source: input.clone(),
        })
        .collect();
    let result =
        envelope::solve(&Nonlinear, &lattice, &input, &sequence, &Options::default()).unwrap();
    for point in &result.points {
        assert!(
            hb::refinement_error(
                &lattice,
                &result.initial_hb.spectrum,
                &lattice,
                &point.spectrum
            )
            .unwrap()
                < 1e-11
        );
    }
    let restored: envelope::Solution =
        serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();
    assert_eq!(restored.points.len(), 5);
}

#[test]
fn implicit_envelope_uses_nonlinear_charge_change_at_all_retained_harmonics() {
    struct Charge;
    impl DaeModel for Charge {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            q[0] = 0.2 * x[0] + 0.4 * x[0].powi(3);
            Ok(())
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            f[0] = 0.8 * x[0];
            Ok(())
        }
    }
    let lattice = Lattice::new(vec![1.], vec![3], 3).unwrap();
    let a = 0.1f64;
    let b = 0.12f64;
    let dt = 0.1;
    let omega = core::f64::consts::TAU;
    let q1 = |v: f64| 0.2 * v / 2. + 0.4 * 3. * v.powi(3) / 8.;
    let q3 = |v: f64| 0.4 * v.powi(3) / 8.;
    let mut initial = Spectrum::zeros(1, &lattice).unwrap();
    initial
        .set(
            &lattice,
            0,
            &[1],
            Fourier {
                re: 0.8 * a / 2.,
                im: omega * q1(a),
            },
        )
        .unwrap();
    initial
        .set(
            &lattice,
            0,
            &[3],
            Fourier {
                re: 0.,
                im: 3. * omega * q3(a),
            },
        )
        .unwrap();
    let mut next = Spectrum::zeros(1, &lattice).unwrap();
    next.set(
        &lattice,
        0,
        &[1],
        Fourier {
            re: 0.8 * b / 2. + (q1(b) - q1(a)) / dt,
            im: omega * q1(b),
        },
    )
    .unwrap();
    next.set(
        &lattice,
        0,
        &[3],
        Fourier {
            re: (q3(b) - q3(a)) / dt,
            im: 3. * omega * q3(b),
        },
    )
    .unwrap();
    let options = Options {
        maximum_relative_source_step: 1.,
        ..Options::default()
    };
    let result = envelope::solve(
        &Charge,
        &lattice,
        &initial,
        &[SourcePoint {
            time_s: dt,
            source: next,
        }],
        &options,
    )
    .unwrap();
    let final_state = &result.points[0].spectrum;
    let first = Complex64::from(final_state.get(&lattice, 0, &[1]).unwrap());
    assert!((first - Complex64::new(b / 2., 0.)).norm() < 1e-9);
    assert!(Complex64::from(final_state.get(&lattice, 0, &[3]).unwrap()).norm() < 1e-9);
}

#[test]
fn invalid_future_times_source_changes_and_nonfinite_spectra_refuse_before_solving() {
    use std::cell::Cell;
    struct Counter(Cell<usize>);
    impl DaeModel for Counter {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            self.0.set(self.0.get() + 1);
            q[0] = x[0];
            Ok(())
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            self.0.set(self.0.get() + 1);
            f[0] = x[0];
            Ok(())
        }
    }
    let model = Counter(Cell::new(0));
    let lattice = Lattice::new(vec![1.], vec![1], 2).unwrap();
    let initial = source(&lattice, 0.);
    let next = source(&lattice, 0.5);
    let options = Options::default();
    assert!(
        envelope::solve(
            &model,
            &lattice,
            &initial,
            &[SourcePoint {
                time_s: 0.1,
                source: next
            }],
            &options
        )
        .is_err()
    );
    let sequence = vec![
        SourcePoint {
            time_s: 0.1,
            source: initial.clone(),
        },
        SourcePoint {
            time_s: 0.,
            source: initial.clone(),
        },
    ];
    assert!(envelope::solve(&model, &lattice, &initial, &sequence, &options).is_err());
    let mut bad = initial.clone();
    bad.coefficients[0].re = f64::NAN;
    assert!(
        envelope::solve(
            &model,
            &lattice,
            &initial,
            &[SourcePoint {
                time_s: 0.1,
                source: bad
            }],
            &options
        )
        .is_err()
    );
    assert!(envelope::solve(&model, &lattice, &initial, &[], &options).is_err());
    assert_eq!(model.0.get(), 0);
}

struct AnalyticNonlinear;
impl DaeModel for AnalyticNonlinear {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        Nonlinear.charge(x, q)
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        Nonlinear.current(x, f)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<metaclaw_circuit::JacobianEntries>> {
        Ok(Some(metaclaw_circuit::JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, 0.2 + 1.2 * x[0] * x[0])],
            current: vec![(0, 0, 1. + 1.5 * x[0] * x[0])],
        }))
    }
}
#[test]
fn accelerated_envelope_matches_dense_nonlinear_charge_and_keeps_stationary_state() {
    let lattice = Lattice::new(vec![1.], vec![3], 3).unwrap();
    let initial = source(&lattice, 0.02);
    let sequence: Vec<_> = (1..=8)
        .map(|k| SourcePoint {
            time_s: 0.01 * k as f64,
            source: source(&lattice, 0.02 + 0.005 * k as f64),
        })
        .collect();
    let dense_options = Options {
        maximum_slow_step_s: 0.02,
        maximum_relative_source_step: 1.,
        ..Default::default()
    };
    let accelerated_options = envelope::AcceleratedOptions {
        maximum_slow_step_s: 0.02,
        maximum_relative_source_step: 1.,
        ..Default::default()
    };
    let dense = envelope::solve(
        &AnalyticNonlinear,
        &lattice,
        &initial,
        &sequence,
        &dense_options,
    )
    .unwrap();
    let fast = envelope::solve_accelerated(
        &AnalyticNonlinear,
        &lattice,
        &initial,
        &sequence,
        &accelerated_options,
    )
    .unwrap();
    assert!(fast.completed, "{:?}", fast.failure);
    assert_eq!(fast.points.len(), 8);
    for (a, b) in dense.points.iter().zip(&fast.points) {
        assert!(
            a.spectrum
                .coefficients
                .iter()
                .zip(&b.spectrum.coefficients)
                .all(|(a, b)| (Complex64::from(*a) - Complex64::from(*b)).norm() < 2e-8)
        );
        assert!(b.residual_norm < 1e-9);
    }
    let scaled_model = metaclaw_circuit::network::ScaledModel {
        model: AnalyticNonlinear,
        state_scales: vec![0.1],
        equation_scales: vec![0.7],
    };
    let scale_source = |s: &Spectrum| Spectrum {
        dimension: s.dimension,
        coefficients: s
            .coefficients
            .iter()
            .map(|z| Fourier {
                re: z.re / 0.7,
                im: z.im / 0.7,
            })
            .collect(),
    };
    let scaled_sequence: Vec<_> = sequence
        .iter()
        .map(|p| SourcePoint {
            time_s: p.time_s,
            source: scale_source(&p.source),
        })
        .collect();
    let scaled = envelope::solve_accelerated(
        &scaled_model,
        &lattice,
        &scale_source(&initial),
        &scaled_sequence,
        &accelerated_options,
    )
    .unwrap();
    assert!(scaled.completed, "{:?}", scaled.failure);
    for (a, b) in fast.points.iter().zip(&scaled.points) {
        assert!(
            a.spectrum
                .coefficients
                .iter()
                .zip(&b.spectrum.coefficients)
                .all(|(a, b)| (Complex64::from(*a) - 0.1 * Complex64::from(*b)).norm() < 2e-8)
        );
    }
    assert!(fast.statistics.analytic_linearizations > 0);
    assert_eq!(
        fast.statistics.finite_difference_jacobian_vector_products,
        0
    );
    let steady = vec![
        SourcePoint {
            time_s: 0.01,
            source: initial.clone(),
        },
        SourcePoint {
            time_s: 0.02,
            source: initial.clone(),
        },
    ];
    let result = envelope::solve_accelerated(
        &AnalyticNonlinear,
        &lattice,
        &initial,
        &steady,
        &accelerated_options,
    )
    .unwrap();
    assert!(result.completed);
    let start = &result.initial_hb.solution.as_ref().unwrap().spectrum;
    for point in &result.points {
        assert!(
            start
                .coefficients
                .iter()
                .zip(&point.spectrum.coefficients)
                .all(|(a, b)| (Complex64::from(*a) - Complex64::from(*b)).norm() < 2e-8)
        );
    }
    let restored: envelope::AcceleratedReport =
        serde_json::from_str(&serde_json::to_string(&fast).unwrap()).unwrap();
    assert!(restored.completed);
}
#[test]
fn accelerated_envelope_preserves_completed_steps_and_refuses_future_invalid_input() {
    use std::cell::Cell;
    struct Bounded(Cell<usize>);
    impl DaeModel for Bounded {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            self.0.set(self.0.get() + 1);
            if x[0].abs() > 0.2 {
                return Err(metaclaw_circuit::Error::Unsupported(
                    "test model domain".into(),
                ));
            }
            q[0] = 0.2 * x[0] + 0.4 * x[0].powi(3);
            Ok(())
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            self.0.set(self.0.get() + 1);
            if x[0].abs() > 0.2 {
                return Err(metaclaw_circuit::Error::Unsupported(
                    "test model domain".into(),
                ));
            }
            f[0] = x[0] + 0.5 * x[0].powi(3);
            Ok(())
        }
        fn analytic_jacobian(
            &self,
            x: &[f64],
        ) -> Result<Option<metaclaw_circuit::JacobianEntries>> {
            AnalyticNonlinear.analytic_jacobian(x)
        }
    }
    let model = Bounded(Cell::new(0));
    let lattice = Lattice::new(vec![1.], vec![3], 3).unwrap();
    let initial = source(&lattice, 0.);
    let options = envelope::AcceleratedOptions {
        maximum_relative_source_step: 1.,
        maximum_slow_step_s: 0.02,
        ..Default::default()
    };
    let invalid = vec![
        SourcePoint {
            time_s: 0.01,
            source: initial.clone(),
        },
        SourcePoint {
            time_s: 0.0,
            source: initial.clone(),
        },
    ];
    assert!(envelope::solve_accelerated(&model, &lattice, &initial, &invalid, &options).is_err());
    assert_eq!(model.0.get(), 0);
    let sequence = vec![
        SourcePoint {
            time_s: 0.01,
            source: source(&lattice, 0.03),
        },
        SourcePoint {
            time_s: 0.02,
            source: source(&lattice, 20.),
        },
    ];
    let result =
        envelope::solve_accelerated(&model, &lattice, &initial, &sequence, &options).unwrap();
    assert!(!result.completed);
    assert_eq!(result.points.len(), 1);
    assert_eq!(result.failed_time_s, Some(0.02));
    assert!(result.failure.is_some());
    assert!(result.statistics.charge_evaluations > 0);
    assert!(result.statistics.rejected_backtracks > 0);
    assert!(result.points[0].residual_norm < 1e-9);
}
