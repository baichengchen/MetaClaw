use metaclaw_circuit::{
    DaeModel, Error, Result,
    continuation::{self, HarmonicOptions, Options, Problem, Seed, SourcePolicy},
    hb,
};
use std::cell::Cell;
struct PositiveRoot {
    evaluations: Cell<usize>,
}
impl Problem for PositiveRoot {
    fn dimension(&self) -> usize {
        1
    }
    fn family_identity(&self) -> &str {
        "positive-square-root/v1"
    }
    fn point_identity(&self, p: f64) -> Result<String> {
        Ok(format!("positive-square-root/v1:p={p:.17e}"))
    }
    fn admit(&self, p: f64) -> Result<()> {
        if !p.is_finite() || p <= 0. || p > 100. {
            Err(Error::Unsupported("root parameter domain".into()))
        } else {
            Ok(())
        }
    }
    fn residual(&self, p: f64, x: &[f64]) -> Result<Vec<f64>> {
        self.evaluations.set(self.evaluations.get() + 1);
        if x.len() != 1 {
            return Err(Error::Dimension);
        }
        if x[0] <= 0. {
            return Err(Error::Unsupported("positive branch only".into()));
        }
        Ok(vec![x[0] * x[0] - p])
    }
    fn residual_reference(&self, p: f64) -> Result<Vec<f64>> {
        Ok(vec![p])
    }
}
fn seed() -> Seed {
    Seed {
        family_identity: "positive-square-root/v1".into(),
        branch_identity: "positive-root".into(),
        origin: "explicit-root-at-one".into(),
        parameter: 1.,
        state: vec![1.],
    }
}
fn options() -> Options {
    Options {
        maximum_parameter_step: 100.,
        ..Options::default()
    }
}
#[test]
fn parameter_continuation_uses_warm_states_and_fresh_point_gates() {
    let p = PositiveRoot {
        evaluations: Cell::new(0),
    };
    let points = [1., 4., 9., 16., 25., 36., 49., 64., 81., 100.];
    let result = continuation::follow(&p, &seed(), &points, &options()).unwrap();
    assert!(result.completed);
    assert_eq!(result.residual_evaluations, p.evaluations.get());
    assert_eq!(
        result
            .points
            .iter()
            .filter(|p| p.requested_index.is_some())
            .count(),
        points.len()
    );
    for (i, point) in result.points.iter().enumerate() {
        assert!((point.state[0] - point.parameter.sqrt()).abs() < 1e-7);
        assert!(point.scaled_residual_norm <= 1e-11_f64.max(1e-9 * point.parameter));
        assert_eq!(point.branch_identity, "positive-root");
        if i > 0 {
            assert_eq!(point.seed_identity, result.points[i - 1].input_identity);
        }
    }
}
#[test]
#[ignore = "serialized complete-work comparison; parent schedules performance lane"]
fn complete_work_warm_vs_cold_continuation() {
    use metaclaw_circuit::numerics::{norm, solve_newton};
    let points = [1., 4., 9., 16., 25., 36., 49., 64., 81., 100.];
    let options = options();
    let p = PositiveRoot {
        evaluations: Cell::new(0),
    };
    let warm = continuation::follow(&p, &seed(), &points, &options).unwrap();
    let cold = PositiveRoot {
        evaluations: Cell::new(0),
    };
    let start = std::time::Instant::now();
    let mut iterations = 0;
    for parameter in points {
        cold.admit(parameter).unwrap();
        let id = cold.point_identity(parameter).unwrap();
        let solved = solve_newton(&[1.], &options.newton, |x| cold.residual(parameter, x)).unwrap();
        let residual = cold.residual(parameter, &solved.state).unwrap();
        assert!(
            norm(&residual)
                <= options
                    .newton
                    .absolute_tolerance
                    .max(options.newton.relative_tolerance * parameter)
        );
        assert_eq!(cold.point_identity(parameter).unwrap(), id);
        iterations += solved.iterations;
    }
    let wall = start.elapsed().as_secs_f64();
    let ratio = warm.residual_evaluations as f64 / cold.evaluations.get() as f64;
    eprintln!(
        "COMPLETE_WORK {}",
        serde_json::json!({"fixture":"positive-root-parameter-ladder",
        "warm_residual_evaluations":warm.residual_evaluations,"cold_residual_evaluations":cold.evaluations.get(),
        "ratio":ratio,"warm_newton_iterations":warm.successful_newton_iterations,"cold_newton_iterations":iterations,
        "warm_complete_wall_s":warm.complete_wall_s,"cold_complete_wall_s":wall})
    );
    assert!(ratio < 0.85, "warm/cold complete residual ratio {ratio}");
}
#[test]
fn domain_and_identity_failures_preserve_only_previous_accepted_seeds() {
    let p = PositiveRoot {
        evaluations: Cell::new(0),
    };
    let failure = continuation::follow(&p, &seed(), &[4., 9., 121.], &options()).unwrap_err();
    assert!(!failure.partial.completed);
    assert!(matches!(failure.error, Error::Unsupported(_)));
    assert_eq!(failure.partial.points.last().unwrap().parameter, 9.);
    let mut bad = seed();
    bad.family_identity = "different-model".into();
    let count = p.evaluations.get();
    assert!(continuation::follow(&p, &bad, &[4.], &options()).is_err());
    assert_eq!(p.evaluations.get(), count);
    let mut capped = options();
    capped.maximum_accepted_points = 1;
    capped.maximum_attempts = 1;
    let failure = continuation::follow(&p, &seed(), &[4.], &capped).unwrap_err();
    assert!(matches!(failure.error, Error::Budget));
    assert_eq!(failure.partial.points.len(), 1);
}
#[test]
fn numerical_step_rejection_rolls_back_branch_seed_and_bridges_parameter() {
    let p = PositiveRoot {
        evaluations: Cell::new(0),
    };
    let mut bounded = options();
    bounded.maximum_scaled_state_change = 0.4;
    bounded.minimum_parameter_step = 1e-6;
    let result = continuation::follow(&p, &seed(), &[4.], &bounded).unwrap();
    assert!(result.attempts.iter().any(|a| !a.accepted));
    assert!(result.points.len() > 2);
    assert_eq!(result.points.last().unwrap().parameter, 4.);
    for pair in result.points.windows(2) {
        assert!((pair[1].state[0] - pair[0].state[0]).abs() <= 0.4);
    }
}

struct Resistor;
impl DaeModel for Resistor {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 0.;
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 2. * x[0];
        Ok(())
    }
}
#[test]
fn dc_source_problem_uses_actual_source_recipe() {
    let p = continuation::DcSourceProblem {
        model: &Resistor,
        family_identity: "two-siemens/v1",
        source_offset: &[1.],
        source_direction: &[2.],
    };
    let seed = Seed {
        family_identity: "two-siemens/v1".into(),
        branch_identity: "linear".into(),
        origin: "DCseed".into(),
        parameter: 0.,
        state: vec![0.],
    };
    let result = continuation::follow(&p, &seed, &[0., 1., 2.], &options()).unwrap();
    assert!((result.points.last().unwrap().state[0] - 2.5).abs() < 1e-10);
    assert!(
        result
            .points
            .last()
            .unwrap()
            .input_identity
            .contains("dc_source")
    );
}
#[test]
fn harmonic_continuation_preserves_fixed_dc_and_refuses_conflicting_policy() {
    let lattice = hb::Lattice::new(vec![1.], vec![2], 2).unwrap();
    let mut dc = hb::Spectrum::zeros(1, &lattice).unwrap();
    dc.set(&lattice, 0, &[0], hb::Fourier { re: 0.3, im: 0. })
        .unwrap();
    let mut rf = hb::Spectrum::zeros(1, &lattice).unwrap();
    rf.set(&lattice, 0, &[1], hb::Fourier { re: 0.1, im: 0.02 })
        .unwrap();
    let controls = HarmonicOptions {
        solver: hb::Options::default(),
        source_policy: SourcePolicy::FixedDcRfAmplitude,
        family_identity: "resistor-harmonic/v1".into(),
        branch_identity: "same-bias".into(),
        maximum_points: 16,
    };
    let result = continuation::harmonic_sweep(
        &Resistor,
        &lattice,
        &dc,
        &rf,
        &[0., 0.5, 1., 2.],
        None,
        &controls,
    )
    .unwrap();
    for point in &result.points {
        assert_eq!(point.source.get(&lattice, 0, &[0]).unwrap().re, 0.3);
        assert!((point.spectrum.get(&lattice, 0, &[0]).unwrap().re - 0.15).abs() < 1e-9);
        let tone = point.spectrum.get(&lattice, 0, &[1]).unwrap();
        assert!((tone.re - 0.05 * point.parameter).abs() < 1e-9);
    }
    let source =
        continuation::harmonic_source(&lattice, &dc, &rf, 2., SourcePolicy::FixedRfDcBias).unwrap();
    assert_eq!(source.get(&lattice, 0, &[0]).unwrap().re, 0.6);
    assert_eq!(source.get(&lattice, 0, &[1]).unwrap().re, 0.1);
    let mut invalid = controls;
    invalid.solver.continuation_steps = 2;
    assert!(
        continuation::harmonic_sweep(&Resistor, &lattice, &dc, &rf, &[1.], None, &invalid).is_err()
    );
    assert!(
        continuation::harmonic_source(&lattice, &rf, &dc, 1., SourcePolicy::AllSourceAmplitude)
            .is_err()
    );
}
