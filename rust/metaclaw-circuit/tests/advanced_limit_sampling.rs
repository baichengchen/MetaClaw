use metaclaw_circuit::{
    DaeModel, Error, OperatingLimit, Result, characterization, hb, network::ScaledModel, periodic,
};
use std::cell::Cell;
fn trajectory(method: periodic::IntegrationMethod) -> periodic::Trajectory {
    let f = |t: f64| {
        if method == periodic::IntegrationMethod::BackwardEuler {
            1. + 2. * t
        } else {
            1. + 2. * t + 3. * t * t
        }
    };
    let states = (0..=2).map(|i| vec![f(i as f64 * 0.1)]).collect();
    let stage_states = method
        .stage_fraction()
        .map(|g| (0..2).map(|i| vec![f((i as f64 + g) * 0.1)]).collect())
        .unwrap_or_default();
    periodic::Trajectory {
        periodic_reference: None,
        method,
        start_time_s: 0.,
        step_s: 0.1,
        states,
        stage_states,
        maximum_step_equation_residual: 0.,
        nonlinear_iterations: 0,
        initial_projection: None,
        roundoff: None,
    }
}
#[test]
fn all_method_visitors_match_analytic_polynomial_derivatives_and_actual_sample_order() {
    for method in [
        periodic::IntegrationMethod::BackwardEuler,
        periodic::IntegrationMethod::Trapezoidal,
        periodic::IntegrationMethod::ConstrainedTrapezoidal,
        periodic::IntegrationMethod::TrBdf2,
        periodic::IntegrationMethod::ConstrainedTrBdf2,
    ] {
        let t = trajectory(method);
        let times = if let Some(g) = method.stage_fraction() {
            vec![0., g * 0.1, 0.1, (1. + g) * 0.1, 0.2]
        } else {
            vec![0., 0.1, 0.2]
        };
        let mut count = 0;
        periodic::visit_trajectory_samples(&t, &mut |_, dx| {
            let expected = if method == periodic::IntegrationMethod::BackwardEuler {
                2.
            } else {
                2. + 6. * times[count]
            };
            assert!(
                (dx[0] - expected).abs() <= 64. * f64::EPSILON * (1. + expected.abs()),
                "{method:?} sample{count}:{} vs{expected}",
                dx[0]
            );
            count += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(count, times.len());
    }
}
#[test]
fn nonuniform_midpoints_and_endpoints_use_their_actual_times() {
    let times = [0., 0.1, 0.3, 0.7];
    let states = times
        .iter()
        .map(|t| vec![1. + 2. * t + 3. * t * t])
        .collect::<Vec<_>>();
    let mut count = 0;
    periodic::visit_nonuniform_samples(&times, &states, &mut |i, _, dx| {
        let expected = 2. + 6. * times[i];
        assert!((dx[0] - expected).abs() <= 64. * f64::EPSILON * (1. + expected.abs()));
        count += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(count, 4);
    assert!(
        periodic::visit_nonuniform_samples(&[0., 0., 0.3, 0.7], &states, &mut |_, _, _| Ok(()))
            .is_err()
    );
}
struct Limits {
    calls: Cell<usize>,
    change_id: bool,
    duplicates: bool,
    maximum_derivative: f64,
}
impl DaeModel for Limits {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        panic!("sample reader must not evaluate charge")
    }
    fn current(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        panic!("sample reader must not evaluate current")
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
        let i = self.calls.get();
        self.calls.set(i + 1);
        let limit = OperatingLimit {
            device_id: if self.change_id && i > 0 {
                "changed"
            } else {
                "device"
            }
            .into(),
            within_model_domain: dx[0] <= self.maximum_derivative,
            observations: serde_json::json!({"v":x[0],"dx":dx[0]}),
        };
        Ok(if self.duplicates {
            vec![limit.clone(), limit]
        } else {
            vec![limit]
        })
    }
}
#[test]
fn derivative_sensitive_limit_refuses_the_actual_first_stage_with_truthful_prefix_and_scaling() {
    let inner = Limits {
        calls: Cell::new(0),
        change_id: false,
        duplicates: false,
        maximum_derivative: 4.1,
    };
    let model = ScaledModel {
        model: inner,
        state_scales: vec![2.],
        equation_scales: vec![0.5],
    };
    let t = trajectory(periodic::IntegrationMethod::TrBdf2);
    let o = periodic::TimeOptions {
        method: t.method,
        ..Default::default()
    };
    let e = periodic::sampled_trajectory_operating_domain(&model, &t, &o).unwrap_err();
    let Error::AnalysisFailure { receipt, .. } = e else {
        panic!("wrong failure")
    };
    assert_eq!(receipt["partial"]["checked_state_samples"], 2);
    assert_eq!(model.model.calls.get(), 2);
    // The actual initial sample passes; the first intermediate derivative refuses.
}
#[test]
fn changed_and_duplicate_provider_rosters_refuse_without_extra_equation_calls() {
    for (change, duplicate, expected) in [(true, false, 2), (false, true, 1)] {
        let model = Limits {
            calls: Cell::new(0),
            change_id: change,
            duplicates: duplicate,
            maximum_derivative: 100.,
        };
        let t = trajectory(periodic::IntegrationMethod::TrBdf2);
        let o = periodic::TimeOptions {
            method: t.method,
            ..Default::default()
        };
        assert!(periodic::sampled_trajectory_operating_domain(&model, &t, &o).is_err());
        assert_eq!(model.calls.get(), expected);
    }
}
#[test]
fn absent_stages_empty_nonfinite_and_wrong_dimensions_are_not_empty_successes() {
    let mut t = trajectory(periodic::IntegrationMethod::TrBdf2);
    t.stage_states.clear();
    assert!(periodic::visit_trajectory_samples(&t, &mut |_, _| Ok(())).is_err());
    t = trajectory(periodic::IntegrationMethod::Trapezoidal);
    t.states[1].clear();
    assert!(periodic::visit_trajectory_samples(&t, &mut |_, _| Ok(())).is_err());
    t = trajectory(periodic::IntegrationMethod::Trapezoidal);
    t.step_s = f64::NAN;
    assert!(periodic::visit_trajectory_samples(&t, &mut |_, _| Ok(())).is_err());
    assert!(periodic::visit_nonuniform_samples(&[], &[], &mut |_, _, _| Ok(())).is_err());
}
#[test]
fn explicit_slow_derivative_is_added_to_the_carrier_derivative_before_limits() {
    let model = Limits {
        calls: Cell::new(0),
        change_id: false,
        duplicates: false,
        maximum_derivative: 1.,
    };
    let l = hb::Lattice::new(vec![1.], vec![1], 2).unwrap();
    let limits = hb::AcceleratedLimits::default();
    let state = hb::Spectrum::zeros(1, &l).unwrap();
    let mut slow = state.clone();
    slow.set(&l, 0, &[0], hb::Fourier { re: 2., im: 0. })
        .unwrap();
    let view = characterization::refinement::RefinedSolution {
        continuation_history: vec![],
        base_lattice: None,
        lattice: l,
        spectrum: state,
        low_order_aft_indicator: 0.,
        high_order_aft_indicator: 0.,
        harmonic_indicator: 0.,
        reports: vec![],
    };
    characterization::check_operating_domain(&model, &view, &limits, true).unwrap();
    let Error::AnalysisFailure { receipt, .. } =
        characterization::check_operating_domain_with_slow(
            &model,
            &view,
            &limits,
            true,
            Some(&slow),
        )
        .unwrap_err()
    else {
        panic!("slow current was ignored")
    };
    assert_eq!(receipt["checked_samples"], 1);
}

#[test]
fn derivative_limit_also_retains_separate_initial_refusal_case() {
    let model = ScaledModel {
        model: Limits {
            calls: Cell::new(0),
            change_id: false,
            duplicates: false,
            maximum_derivative: 2.1,
        },
        state_scales: vec![2.],
        equation_scales: vec![0.5],
    };
    let t = trajectory(periodic::IntegrationMethod::TrBdf2);
    let o = periodic::TimeOptions {
        method: t.method,
        ..Default::default()
    };
    let Error::AnalysisFailure { receipt, .. } =
        periodic::sampled_trajectory_operating_domain(&model, &t, &o).unwrap_err()
    else {
        panic!("initial limit")
    };
    assert_eq!(receipt["partial"]["checked_state_samples"], 1);
    assert_eq!(model.model.calls.get(), 1);
}

#[test]
fn stale_method_is_refused_before_any_operating_limit_callback() {
    let model = Limits {
        calls: Cell::new(0),
        change_id: false,
        duplicates: false,
        maximum_derivative: 100.,
    };
    let t = trajectory(periodic::IntegrationMethod::TrBdf2);
    let options = periodic::TimeOptions {
        method: periodic::IntegrationMethod::Trapezoidal,
        ..Default::default()
    };
    assert!(periodic::sampled_trajectory_operating_domain(&model, &t, &options).is_err());
    assert_eq!(model.calls.get(), 0);
}

#[test]
fn adaptive_observer_retains_only_accepted_halfsteps_and_preserves_all_numerical_work() {
    use metaclaw_circuit::adaptive;
    struct Rc(Cell<usize>);
    impl DaeModel for Rc {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            self.0.set(self.0.get() + 1);
            out.copy_from_slice(x);
            Ok(())
        }
        fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            self.0.set(self.0.get() + 1);
            out.copy_from_slice(x);
            Ok(())
        }
    }
    let options = adaptive::Options {
        time: periodic::TimeOptions {
            method: periodic::IntegrationMethod::TrBdf2,
            ..Default::default()
        },
        absolute_state_tolerances: vec![1e-6],
        relative_tolerance: 1e-6,
        initial_step_s: 0.4,
        maximum_step_s: 0.4,
        ..adaptive::Options::for_dimension(1)
    };
    let source = |_: f64, out: &mut [f64]| {
        out.fill(0.);
        Ok(())
    };
    let plain_model = Rc(Cell::new(0));
    let plain = adaptive::integrate(&plain_model, &source, &[1.], 0., 1., &options).unwrap();
    let observed_model = Rc(Cell::new(0));
    let mut retained = Vec::new();
    let observed = adaptive::integrate_with_observer(
        &observed_model,
        &source,
        &[1.],
        0.,
        1.,
        &options,
        Some(&mut |t| {
            let mut samples = 0;
            periodic::visit_trajectory_samples(t, &mut |_, _| {
                samples += 1;
                Ok(())
            })?;
            assert_eq!(samples, 3);
            assert_eq!(t.stage_states.len(), 1);
            retained.push(t.clone());
            Ok(())
        }),
    )
    .unwrap();
    assert!(plain.rejected_steps > 0);
    assert_eq!(plain_model.0.get(), observed_model.0.get());
    assert_eq!(retained.len(), 2 * observed.accepted_steps);
    assert!(observed.trials.len() > observed.accepted_steps);
    for (index, t) in retained.iter().enumerate() {
        assert_eq!(t.states.len(), 2);
        assert_eq!(t.states[0], observed.points[index].state);
        assert_eq!(t.states[1], observed.points[index + 1].state);
        assert_eq!(t.start_time_s, observed.points[index].time_s);
        assert_eq!(
            t.start_time_s + t.duration_s(),
            observed.points[index + 1].time_s
        );
    }
    let mut a = serde_json::to_value(plain).unwrap();
    let mut b = serde_json::to_value(observed).unwrap();
    a["cost"]["complete_wall_s"] = serde_json::json!(0.);
    b["cost"]["complete_wall_s"] = serde_json::json!(0.);
    assert_eq!(a, b);
    let failing_model = Rc(Cell::new(0));
    let mut prefix = 0usize;
    let failed = adaptive::integrate_with_observer(
        &failing_model,
        &source,
        &[1.],
        0.,
        1.,
        &options,
        Some(&mut |t| {
            periodic::visit_trajectory_samples(t, &mut |_, _| {
                prefix += 1;
                if prefix == 2 {
                    return Err(Error::AnalysisFailure {
                        stage: "manufactured first accepted stage limit".into(),
                        receipt: serde_json::json!({"checked_samples":prefix}),
                    });
                }
                Ok(())
            })
        }),
    )
    .unwrap_err();
    assert_eq!(prefix, 2);
    assert_eq!(failed.partial.accepted_steps, 1);
    assert_eq!(failed.partial.points.len(), 3);
    assert!(!failed.partial.completed);
    assert!(
        matches!(failed.error,Error::AnalysisFailure{receipt,..} if receipt["checked_samples"]==2)
    );
}
