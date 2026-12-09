use metaclaw_circuit::{
    DaeModel, OperatingLimit, Result,
    periodic::{self, IntegrationMethod, ShootingOptions},
};
use serde_json::json;
struct Rc {
    forbidden: Option<(f64, f64)>,
    provider: bool,
}
impl DaeModel for Rc {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 0.2 * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = x[0];
        Ok(())
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
        Ok(if self.provider {
            vec![OperatingLimit {
                device_id: "bounded-rc".into(),
                within_model_domain: self.forbidden.is_none_or(|(a, b)| x[0] < a || x[0] > b),
                observations: json!({"voltage_v":x[0],"velocity_v_per_s":dx[0]}),
            }]
        } else {
            vec![]
        })
    }
}
fn source(t: f64, out: &mut [f64]) -> Result<()> {
    out[0] = (std::f64::consts::TAU * t).cos();
    Ok(())
}
fn options() -> ShootingOptions {
    let mut value = ShootingOptions::with_scales(vec![1.]);
    value.time.method = IntegrationMethod::ConstrainedTrBdf2;
    value.time.charge_rank = Some(1);
    value
}
#[test]
fn full_sampled_domain_keeps_derivative_units_and_rejects_missing_or_changed_state_evidence() {
    let model = Rc {
        forbidden: None,
        provider: true,
    };
    let options = options();
    let orbit = periodic::driven_pss(&model, &source, &[0.], 1., 512, &options).unwrap();
    let report = periodic::sampled_operating_domain(&model, &orbit, &options.time).unwrap();
    assert_eq!(report.checked_state_samples, 1025);
    assert_eq!(report.checked_device_samples, 1025);
    assert!(!report.continuous_time_bound);
    let expected = std::f64::consts::TAU / (1. + (0.2 * std::f64::consts::TAU).powi(2)).sqrt();
    let observed = report.device_extrema["bounded-rc"]["velocity_v_per_s"];
    assert!((observed[1] / expected - 1.).abs() < 1e-4);
    assert!((observed[0] / expected + 1.).abs() < 1e-4);
    assert!(
        periodic::sampled_operating_domain(
            &Rc {
                forbidden: None,
                provider: false
            },
            &orbit,
            &options.time
        )
        .unwrap_err()
        .to_string()
        .contains("absent")
    );
    let mut forged = orbit;
    forged.trajectory.stage_states[50][0] += 0.001;
    assert!(periodic::sampled_operating_domain(&model, &forged, &options.time).is_err());
}

#[test]
fn a_model_limit_violated_only_at_stored_initial_state_is_checked() {
    struct Nonlinear {
        forbidden: Option<(f64, f64)>,
    }
    impl DaeModel for Nonlinear {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            q[0] = 0.2 * x[0];
            Ok(())
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            f[0] = x[0] + 0.3 * x[0].powi(3);
            Ok(())
        }
        fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
            Ok(vec![OperatingLimit {
                device_id: "initial-only-fixture".into(),
                within_model_domain: self.forbidden.is_none_or(|(a, b)| x[0] < a || x[0] > b),
                observations: json!({"voltage_v":x[0],"rate_v_per_s":dx[0]}),
            }])
        }
    }
    let mut options = options();
    options.time.method = IntegrationMethod::TrBdf2;
    options.newton.absolute_tolerance = 1e-6;
    options.newton.relative_tolerance = 0.;
    options.closure_tolerance = 1e-5;
    options.continuation_tolerance = 1e-5;
    let model = Nonlinear { forbidden: None };
    let orbit = periodic::driven_pss(&model, &source, &[0.05], 1., 32, &options).unwrap();
    let initial = orbit.trajectory.states[0][0];
    let distance = orbit
        .trajectory
        .states
        .iter()
        .skip(1)
        .chain(&orbit.trajectory.stage_states)
        .map(|x| (x[0] - initial).abs())
        .fold(f64::INFINITY, f64::min);
    assert!(
        distance > 1e-12,
        "fixture requires an initial sample distinct from every other stored sample"
    );
    let forbidden = (initial - distance / 4., initial + distance / 4.);
    assert!(
        orbit
            .trajectory
            .states
            .iter()
            .skip(1)
            .chain(&orbit.trajectory.stage_states)
            .all(|x| x[0] < forbidden.0 || x[0] > forbidden.1)
    );
    let error = periodic::sampled_operating_domain(
        &Nonlinear {
            forbidden: Some(forbidden),
        },
        &orbit,
        &options.time,
    )
    .unwrap_err();
    let metaclaw_circuit::Error::AnalysisFailure { receipt, .. } = error else {
        panic!("missing initial-only refusal");
    };
    assert_eq!(receipt["observations"]["voltage_v"], initial);
}
#[test]
fn a_device_limit_crossed_only_at_an_actual_intermediate_stage_is_not_hidden() {
    let model = Rc {
        forbidden: None,
        provider: true,
    };
    let options = options();
    let orbit = periodic::driven_pss(&model, &source, &[0.], 1., 16, &options).unwrap();
    // Freeze a narrow forbidden interval separated from every accepted endpoint.
    // The constitutive equations remain identical in the second model.
    let (value, distance) = orbit
        .trajectory
        .stage_states
        .iter()
        .map(|x| {
            (
                x[0],
                orbit
                    .trajectory
                    .states
                    .iter()
                    .map(|y| (x[0] - y[0]).abs())
                    .fold(f64::INFINITY, f64::min),
            )
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!(distance > 0.001);
    let forbidden = (value - distance / 4., value + distance / 4.);
    assert!(
        orbit
            .trajectory
            .states
            .iter()
            .all(|x| x[0] < forbidden.0 || x[0] > forbidden.1)
    );
    let error = periodic::sampled_operating_domain(
        &Rc {
            forbidden: Some(forbidden),
            provider: true,
        },
        &orbit,
        &options.time,
    )
    .unwrap_err();
    let metaclaw_circuit::Error::AnalysisFailure { receipt, .. } = error else {
        panic!("missing device refusal receipt")
    };
    assert_eq!(receipt["device"], "bounded-rc");
    assert!(receipt["observations"]["voltage_v"].as_f64().unwrap() >= forbidden.0);
}

#[test]
fn a_provider_cannot_hide_one_device_by_changing_its_identity_during_the_orbit() {
    struct Changing;
    impl DaeModel for Changing {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            Rc {
                forbidden: None,
                provider: true,
            }
            .charge(x, out)
        }
        fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            Rc {
                forbidden: None,
                provider: true,
            }
            .current(x, out)
        }
        fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
            let mut limits = Rc {
                forbidden: None,
                provider: true,
            }
            .operating_limits(x, dx)?;
            if x[0] > 0. {
                limits[0].device_id = "replacement-device".into();
            }
            Ok(limits)
        }
    }
    let options = options();
    let orbit = periodic::driven_pss(&Changing, &source, &[0.], 1., 32, &options).unwrap();
    let error = periodic::sampled_operating_domain(&Changing, &orbit, &options.time).unwrap_err();
    assert!(error.to_string().contains("roster changed"));
}
