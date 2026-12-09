use metaclaw_circuit::{
    DaeModel, JacobianEntries, OperatingLimit, Result,
    characterization::{self, *},
    hb, periodic,
};

struct AlgebraicSine {
    derivative_limit: f64,
}
impl DaeModel for AlgebraicSine {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, _: &[f64], q: &mut [f64]) -> Result<()> {
        q.fill(0.);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = 0.02 * x[0];
        f[1] = 0.02 * (x[1] - x[0]);
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 2,
            charge: vec![],
            current: vec![(0, 0, 0.02), (1, 1, 0.02), (1, 0, -0.02)],
        }))
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
        Ok(vec![OperatingLimit {
            device_id: "physical-sine".into(),
            within_model_domain: dx[0].abs() <= self.derivative_limit,
            observations: serde_json::json!({"voltage_v":x[0],"derivative_v_per_s":dx[0]}),
        }])
    }
}
fn request() -> Request {
    let termination = Termination {
        port: Port {
            positive: 0,
            negative: None,
        },
        branches: vec![Branch::Resistor { ohms: 50. }],
    };
    Request {
        lattice: hb::Lattice::new(vec![1.], vec![1], 2).unwrap(),
        dc_source: vec![0.; 2],
        initial_state: vec![0.; 2],
        state_scales: vec![3.7, 2.2],
        equation_scales: vec![0.01; 2],
        termination_current_scale_a: 0.001,
        termination_voltage_scale_v: 1.,
        supplies: vec![],
        tones: vec![Tone {
            mode: vec![1],
            phase_rad: -std::f64::consts::FRAC_PI_2,
        }],
        input_per_tone_dbm: vec![-20.],
        terminations: vec![TerminationCase {
            id: "sine".into(),
            source: termination.clone(),
            load: Termination {
                port: Port {
                    positive: 1,
                    negative: None,
                },
                ..termination
            },
        }],
        controls: Controls {
            refinement_ladder: None,
            harmonic_balance: hb::AcceleratedOptions::default(),
            aft_tolerance: 1e-3,
            harmonic_tolerance: 1e-3,
            orbit: OrbitControls {
                finite_spectral_reference: None,
                period_s: 1.,
                base_steps: 128,
                time: periodic::TimeOptions {
                    method: periodic::IntegrationMethod::TrBdf2,
                    maximum_steps: 1024,
                    ..Default::default()
                },
                closure_tolerance: 1e-8,
                full_state_refinement_tolerance: 1e-3,
                output_waveform_tolerance: 1e-3,
                stability_margin: 0.,
                shooting_newton: None,
            },
            maximum_points: 1,
            compression_drop_db: 1.,
            require_compression_crossing: false,
            ip3_low_drive_points: 3,
            ip3_slope_tolerance: 0.1,
            require_ip3: false,
            gain_convention: GainConvention::Transducer,
            require_model_limits: true,
            saturation: None,
        },
    }
}
fn derivative_amplitude() -> f64 {
    (8. * 1e-5_f64 * 0.02).sqrt() / 0.04 * std::f64::consts::TAU
}

#[test]
fn hb_safe_but_actual_trbdf2_sample_domain_refuses_public_power_job() {
    let r = request();
    let model = AlgebraicSine {
        derivative_limit: derivative_amplitude() * (1. + 1e-5),
    };
    // HB represents the exact sine derivative. Its limit is inside this bound;
    // the actual quadratic TR-BDF2 initial derivative estimate exceeds it.
    let error = characterization::execute(&model, &r).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("sampled periodic device operating-domain refusal"),
        "{error}"
    );
    let metaclaw_circuit::Error::AnalysisFailure { receipt, .. } = error else {
        panic!("expected domain refusal receipt")
    };
    assert!(receipt.to_string().contains("physical-sine"));
}

#[test]
fn qualified_power_reports_all_actual_endpoints_and_stages_on_three_grids() {
    let r = request();
    let model = AlgebraicSine {
        derivative_limit: 2. * derivative_amplitude(),
    };
    let report = characterization::execute(&model, &r).unwrap();
    let point = &report.cases[0].points[0];
    assert!(point.model_domain.samples > 0);
    let reports = point.orbit.sampled_operating_domain.as_ref().unwrap();
    for (domain, n) in reports.iter().zip([128, 256, 512]) {
        assert_eq!(domain.checked_state_samples, 2 * n + 1);
        assert_eq!(domain.checked_device_samples, 2 * n + 1);
        assert!(!domain.continuous_time_bound);
        let range = domain.device_extrema["physical-sine"]["derivative_v_per_s"];
        assert!(range[0] < -0.999 * derivative_amplitude());
        assert!(range[1] > 0.999 * derivative_amplitude());
    }
    let mut unqualified = r.clone();
    unqualified.controls.require_model_limits = false;
    let legacy = characterization::execute(&model, &unqualified).unwrap();
    let value = serde_json::to_value(&legacy.cases[0].points[0].orbit).unwrap();
    assert!(value.get("sampled_operating_domain").is_none());
}

#[test]
fn requested_domain_refuses_methods_without_actual_trbdf2_stage_derivatives() {
    let mut r = request();
    r.controls.orbit.time.method = periodic::IntegrationMethod::Trapezoidal;
    let error = characterization::execute(
        &AlgebraicSine {
            derivative_limit: 1.,
        },
        &r,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("actual TR-BDF2 domain samples"),
        "{error}"
    );
}
