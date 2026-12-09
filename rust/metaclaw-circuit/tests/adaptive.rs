use metaclaw_circuit::{DaeModel, Error, Result};
use metaclaw_circuit::{
    adaptive,
    periodic::{self, IntegrationMethod, TimeOptions},
};
use std::{cell::Cell, time::Instant};

struct Rc {
    c: f64,
    calls: Cell<usize>,
}
impl DaeModel for Rc {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        out[0] = self.c * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        out[0] = x[0];
        Ok(())
    }
}
fn zero(_: f64, out: &mut [f64]) -> Result<()> {
    out.fill(0.);
    Ok(())
}
fn options(n: usize) -> adaptive::Options {
    adaptive::Options {
        absolute_state_tolerances: vec![1e-6; n],
        relative_tolerance: 1e-6,
        initial_step_s: 5.,
        minimum_step_s: 1e-9,
        maximum_step_s: 5.,
        ..adaptive::Options::for_dimension(n)
    }
}

#[test]
fn adaptive_rc_controls_error_rolls_back_rejections_and_finishes_exactly() {
    let model = Rc {
        c: 1.,
        calls: Cell::new(0),
    };
    let solution = adaptive::integrate(&model, &zero, &[1.], 0., 100., &options(1)).unwrap();
    assert!(solution.completed);
    assert!(solution.rejected_steps > 0);
    assert_eq!(solution.points.first().unwrap().time_s, 0.);
    assert_eq!(solution.points.last().unwrap().time_s, 100.);
    assert_eq!(solution.points.len(), 2 * solution.accepted_steps + 1);
    assert!(solution.maximum_accepted_error_norm <= 1.);
    assert!(
        solution
            .points
            .windows(2)
            .all(|p| p[0].time_s < p[1].time_s)
    );
    let error = solution
        .points
        .iter()
        .map(|p| (p.state[0] - (-p.time_s).exp()).abs())
        .fold(0_f64, f64::max);
    assert!(error < 1e-4, "RC adaptive maximum error {error}");
    assert_eq!(
        solution.cost.charge_evaluations
            + solution.cost.current_evaluations
            + 2 * solution.cost.charge_increment_queries,
        model.calls.get()
    );
    for point in solution.points.iter().skip(1) {
        let trial = solution
            .trials
            .iter()
            .filter(|t| t.accepted)
            .nth(point.accepted_macro_step - 1)
            .unwrap();
        assert!(point.time_s > trial.start_time_s && point.time_s <= trial.target_time_s);
    }
    eprintln!(
        "Adaptive RC error={error:.12e}; accepted={} rejected={} implicit_attempts={}",
        solution.accepted_steps, solution.rejected_steps, solution.cost.implicit_step_attempts
    );
}

#[test]
#[ignore = "serialized complete-work comparison; parent schedules performance lane"]
fn complete_work_long_tail_rc_comparison() {
    let fixed = Rc {
        c: 1.,
        calls: Cell::new(0),
    };
    let started = Instant::now();
    let control = periodic::transient(
        &fixed,
        &zero,
        &[1.],
        0.,
        100.,
        2000,
        &TimeOptions::default(),
    )
    .unwrap();
    let fixed_wall = started.elapsed().as_secs_f64();
    let fixed_error = control
        .states
        .iter()
        .enumerate()
        .map(|(i, x)| (x[0] - (-(i as f64 * control.step_s)).exp()).abs())
        .fold(0_f64, f64::max);
    let model = Rc {
        c: 1.,
        calls: Cell::new(0),
    };
    let result = adaptive::integrate(&model, &zero, &[1.], 0., 100., &options(1)).unwrap();
    let adaptive_error = result
        .points
        .iter()
        .map(|p| (p.state[0] - (-p.time_s).exp()).abs())
        .fold(0_f64, f64::max);
    let ratio = model.calls.get() as f64 / fixed.calls.get() as f64;
    assert!(fixed_error < 1e-4 && adaptive_error < 1e-4);
    assert!(
        ratio < 0.65,
        "adaptive/fixed complete model evaluation ratio {ratio}"
    );
    eprintln!(
        "COMPLETE_WORK {}",
        serde_json::json!({"fixture":"long-settled-tail-unit-RC",
        "fixed_error":fixed_error,"adaptive_error":adaptive_error,"fixed_model_calls":fixed.calls.get(),
        "adaptive_model_calls":model.calls.get(),"model_call_ratio":ratio,
        "fixed_complete_wall_s":fixed_wall,"adaptive_complete_wall_s":result.cost.complete_wall_s,
        "adaptive_rejected_steps":result.rejected_steps,"adaptive_implicit_attempts":result.cost.implicit_step_attempts})
    );
}

struct NonlinearCharge;
impl DaeModel for NonlinearCharge {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = x[0] + 0.5 * x[0].powi(3);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0];
        Ok(())
    }
}
#[test]
fn adaptive_full_nonlinear_charge_state_matches_independent_implicit_solution() {
    let result = adaptive::integrate(&NonlinearCharge, &zero, &[1.], 0., 1., &options(1)).unwrap();
    let mut error = 0_f64;
    for point in &result.points {
        let mut a = 0.;
        let mut b = 1.;
        for _ in 0..80 {
            let middle = 0.5_f64 * (a + b);
            let value = middle.ln() + 0.75 * middle * middle + point.time_s - 0.75;
            if value > 0. {
                b = middle;
            } else {
                a = middle;
            }
        }
        error = error.max((point.state[0] - 0.5 * (a + b)).abs());
    }
    assert!(error < 1e-4, "nonlinear charge error {error}");
}
struct TwoScale;
impl DaeModel for TwoScale {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = x[0];
        q[1] = 1e-6 * x[1];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f.copy_from_slice(x);
        Ok(())
    }
}
#[test]
fn stiff_two_scale_charge_and_index1_dae_keep_method_explicit() {
    let mut controls = options(2);
    controls.initial_step_s = 1e-3;
    controls.maximum_step_s = 1e-3;
    controls.minimum_step_s = 1e-14;
    controls.absolute_state_tolerances = vec![1e-7; 2];
    // Original unit equation scaling cannot represent the demanded slow-row
    // KCL residual on tiny fast-mode steps. Preserve its refusal explicitly.
    let original =
        adaptive::integrate(&TwoScale, &zero, &[1., 1.], 0., 1e-3, &controls).unwrap_err();
    assert!(!original.partial.completed);
    assert!(matches!(original.error, Error::NonConverged { .. }));
    // Prospective version2 caller controls; physical error gate is unchanged.
    controls.time.equation_scales = vec![1000., 1.];
    controls.time.state_scales = vec![1., 1.];
    let stiff = adaptive::integrate(&TwoScale, &zero, &[1., 1.], 0., 1e-3, &controls).unwrap();
    let error = stiff
        .points
        .iter()
        .map(|p| {
            (p.state[0] - (-p.time_s).exp())
                .abs()
                .max((p.state[1] - (-1e6 * p.time_s).exp()).abs())
        })
        .fold(0_f64, f64::max);
    assert!(error < 2e-4, "stiff maximum error {error}");
    struct IndexOne;
    impl DaeModel for IndexOne {
        fn dimension(&self) -> usize {
            2
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            q[0] = x[0];
            q[1] = 0.;
            Ok(())
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            f[0] = x[0];
            f[1] = x[1] - x[0];
            Ok(())
        }
    }
    let mut be = options(2);
    be.time.method = IntegrationMethod::BackwardEuler;
    be.absolute_state_tolerances = vec![1e-6; 2];
    let orbit = adaptive::integrate(&IndexOne, &zero, &[1., 1.], 0., 1., &be).unwrap();
    assert_eq!(orbit.method, IntegrationMethod::BackwardEuler);
    let mut error = 0_f64;
    for p in &orbit.points {
        assert!((p.state[0] - p.state[1]).abs() < 1e-8);
        error = error.max((p.state[0] - (-p.time_s).exp()).abs());
    }
    assert!(error < 0.002, "index1BE error {error}");
}

#[test]
fn exact_pwl_breakpoints_and_horizon_never_overshoot_source_clock() {
    let model = Rc {
        c: 0.01,
        calls: Cell::new(0),
    };
    let forcing = |t: f64, out: &mut [f64]| {
        if !(0. ..=1.).contains(&t) {
            return Err(Error::InvalidInput("source clock outside horizon".into()));
        }
        out[0] = if t < 0.2 {
            0.
        } else if t < 0.4 {
            (t - 0.2) / 0.2
        } else {
            1.
        };
        Ok(())
    };
    let mut controls = options(1);
    controls.initial_step_s = 0.1;
    controls.maximum_step_s = 0.2;
    controls.breakpoints_s = vec![0.2, 0.4];
    controls.absolute_state_tolerances = vec![1e-7];
    let result = adaptive::integrate(&model, &forcing, &[0.], 0., 1., &controls).unwrap();
    assert!(result.points.iter().any(|p| p.time_s == 0.2));
    assert!(result.points.iter().any(|p| p.time_s == 0.4));
    assert_eq!(result.points.last().unwrap().time_s, 1.);
    let ramp = |u: f64| 5. * (u - 0.01 * (1. - (-u / 0.01).exp()));
    let exact = |t: f64| {
        if t <= 0.2 {
            0.
        } else if t <= 0.4 {
            ramp(t - 0.2)
        } else {
            1. + (ramp(0.2) - 1.) * (-(t - 0.4) / 0.01).exp()
        }
    };
    let error = result
        .points
        .iter()
        .map(|p| (p.state[0] - exact(p.time_s)).abs())
        .fold(0_f64, f64::max);
    assert!(error < 1e-4, "PWL error {error}");
}

#[test]
fn caps_invalid_and_nonfinite_fail_with_unadvanced_partial_trajectory() {
    let model = Rc {
        c: 1.,
        calls: Cell::new(0),
    };
    let mut controls = options(1);
    controls.maximum_attempts = 1;
    controls.maximum_accepted_steps = 1;
    let failure = adaptive::integrate(&model, &zero, &[1.], 0., 10., &controls).unwrap_err();
    assert!(matches!(failure.error, Error::Budget));
    assert!(!failure.partial.completed);
    assert_eq!(failure.partial.points.len(), 1);
    assert_eq!(failure.partial.points[0].state, vec![1.]);
    assert_eq!(failure.partial.rejected_steps, 1);
    controls.minimum_step_s = 5.;
    let failure = adaptive::integrate(&model, &zero, &[1.], 0., 10., &controls).unwrap_err();
    assert!(matches!(failure.error, Error::NonConverged { .. }));
    assert!(adaptive::integrate(&model, &zero, &[f64::NAN], 0., 1., &options(1)).is_err());
    let mut bad = options(1);
    bad.breakpoints_s = vec![0.8, 0.7];
    assert!(adaptive::integrate(&model, &zero, &[1.], 0., 1., &bad).is_err());
}
