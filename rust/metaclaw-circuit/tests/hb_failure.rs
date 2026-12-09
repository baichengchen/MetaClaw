//! Failure observations are not convergence or circuit qualification evidence.
use metaclaw_circuit::{DaeModel, JacobianEntries, Result, hb, numerics::NewtonOptions};

struct Cubic;
impl DaeModel for Cubic {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 0.;
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = x[0].powi(3);
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![],
            current: vec![(0, 0, 3. * x[0] * x[0])],
        }))
    }
}
fn cubic_failure() -> hb::AcceleratedReport {
    let options = hb::AcceleratedOptions {
        newton: NewtonOptions {
            max_backtracks: 1,
            relative_tolerance: 0.,
            ..Default::default()
        },
        ..Default::default()
    };
    let lattice = hb::Lattice::new(vec![1e6], vec![1], 2).unwrap();
    let mut source = hb::Spectrum::zeros(1, &lattice).unwrap();
    source
        .set(&lattice, 0, &[0], hb::Fourier { re: 1., im: 0. })
        .unwrap();
    let mut initial = hb::Spectrum::zeros(1, &lattice).unwrap();
    initial
        .set(&lattice, 0, &[0], hb::Fourier { re: 0.1, im: 0. })
        .unwrap();
    hb::solve_accelerated(&Cubic, &lattice, &source, &options, Some(&initial)).unwrap()
}
#[test]
fn exact_failed_iterate_residual_and_merit_trials_are_retained_without_qualification() {
    let report = cubic_failure();
    assert!(report.solution.is_none());
    assert!(
        report
            .failure
            .as_ref()
            .unwrap()
            .contains("accelerated HB line search")
    );
    let Some(hb::LineSearchFailureDiagnostic::Captured { snapshot }) = &report.line_search_failure
    else {
        panic!("expected exact failure snapshot")
    };
    assert!(!snapshot.qualification_claim);
    assert_eq!(snapshot.newton_iteration, 0);
    assert_eq!(snapshot.lattice.orders, [1]);
    let dc = snapshot
        .state_spectrum
        .get(&snapshot.lattice, 0, &[0])
        .unwrap();
    assert_eq!(dc.re, 0.1);
    assert_eq!(dc.im, 0.);
    let independently_evaluated = (dc.re.powi(3) - 1.).abs();
    assert!((snapshot.true_residual_norm - independently_evaluated).abs() < 1e-14);
    assert!(
        (metaclaw_circuit::numerics::norm(&snapshot.packed_equation_residual)
            - independently_evaluated)
            .abs()
            < 1e-14
    );
    assert_eq!(snapshot.required_residual_norm, 1e-11);
    assert_eq!(snapshot.trials.len(), 1);
    assert_eq!(snapshot.trials[0].damping, 1.);
    assert!(snapshot.trials[0].residual_norm.unwrap() > snapshot.trials[0].armijo_bound.unwrap());
    assert!(snapshot.last_linear_true_residual_norm <= 1e-7 * independently_evaluated);
    assert!(snapshot.undamped_step_norm > 1.);
    let value = serde_json::to_value(&report).unwrap();
    let copied: hb::AcceleratedReport = serde_json::from_value(value).unwrap();
    assert!(copied.solution.is_none());
    assert!(copied.line_search_failure.is_some());
    assert_eq!(report.statistics.failed_linear_solves, 0);
    // One initial residual and one rejected full step; capture adds no q/f/FFT
    // evaluations or Newton acceptance to that deliberately bounded solve.
    assert_eq!(report.statistics.residual_evaluations, 2);
    assert_eq!(report.statistics.newton_updates, 0);
    assert_eq!(report.statistics.rejected_backtracks, 1);
}

struct NoRoot;
impl DaeModel for NoRoot {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 0.;
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = x[0] * x[0] + 1.1e-11;
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![],
            current: vec![(0, 0, 2. * x[0])],
        }))
    }
}
#[test]
fn a_residual_floor_above_frozen_tolerance_never_becomes_a_solution() {
    let options = hb::AcceleratedOptions {
        newton: NewtonOptions {
            relative_tolerance: 0.,
            max_iterations: 100,
            ..Default::default()
        },
        ..Default::default()
    };
    let lattice = hb::Lattice::new(vec![1e6], vec![1], 2).unwrap();
    let source = hb::Spectrum::zeros(1, &lattice).unwrap();
    let mut initial = source.clone();
    initial
        .set(&lattice, 0, &[0], hb::Fourier { re: 1e-3, im: 0. })
        .unwrap();
    let report =
        hb::solve_accelerated(&NoRoot, &lattice, &source, &options, Some(&initial)).unwrap();
    assert!(report.solution.is_none());
    assert!(report.failure.is_some());
    assert_eq!(options.newton.absolute_tolerance, 1e-11);
    assert!(report.statistics.true_residual_norm.unwrap() >= 1.1e-11);
}

struct Rc;
impl DaeModel for Rc {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 1e-12 * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 0.02 * x[0];
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, 1e-12)],
            current: vec![(0, 0, 0.02)],
        }))
    }
}
#[test]
fn success_and_legacy_report_json_have_no_new_failure_field() {
    let lattice = hb::Lattice::new(vec![1e6], vec![1], 2).unwrap();
    let mut source = hb::Spectrum::zeros(1, &lattice).unwrap();
    for k in [-1, 1] {
        source
            .set(&lattice, 0, &[k], hb::Fourier { re: 1e-4, im: 0. })
            .unwrap();
    }
    let report = hb::solve_accelerated(&Rc, &lattice, &source, &Default::default(), None).unwrap();
    assert!(report.failure.is_none());
    let solution = report.solution.as_ref().unwrap();
    let expected = num_complex::Complex64::new(1e-4, 0.)
        / num_complex::Complex64::new(0.02, std::f64::consts::TAU * 1e6 * 1e-12);
    let actual = num_complex::Complex64::from(solution.spectrum.get(&lattice, 0, &[1]).unwrap());
    assert!((actual - expected).norm() / expected.norm() < 1e-10);
    assert!(report.line_search_failure.is_none());
    let value = serde_json::to_value(&report).unwrap();
    assert!(value.get("line_search_failure").is_none());
    let old: hb::AcceleratedReport = serde_json::from_value(value.clone()).unwrap();
    assert!(old.line_search_failure.is_none());
    assert_eq!(serde_json::to_value(old).unwrap(), value);
    assert_eq!(report.statistics.newton_updates, 1);
    assert_eq!(report.statistics.residual_evaluations, 5);
}
