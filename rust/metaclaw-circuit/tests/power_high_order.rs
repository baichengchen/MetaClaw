//! Actual public characterization through higher-order HB and three PSS grids.
use metaclaw_circuit::{
    DaeModel, JacobianEntries, OperatingLimit, Result,
    characterization::{self, *},
    hb, periodic,
};
use std::cell::Cell;

struct FloatingAlgebraic {
    domain_samples: Cell<usize>,
}
impl FloatingAlgebraic {
    fn new() -> Self {
        Self {
            domain_samples: Cell::new(0),
        }
    }
}
impl DaeModel for FloatingAlgebraic {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, _: &[f64], q: &mut [f64]) -> Result<()> {
        q.fill(0.);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = 0.02 * x[0];
        f[1] = 0.02 * (x[1] - 2. * x[0]);
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 2,
            charge: vec![],
            current: vec![(0, 0, 0.02), (1, 1, 0.02), (1, 0, -0.04)],
        }))
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
        self.domain_samples.set(self.domain_samples.get() + 1);
        Ok(vec![OperatingLimit {
            device_id: "generic-physical-floating".into(),
            within_model_domain: x.iter().chain(dx).all(|v| v.is_finite() && v.abs() < 10.),
            observations: serde_json::json!({"input_v":x[0],"floating_v":x[1]-x[0],"derivative_v_per_s":dx[0]}),
        }])
    }
}
fn request() -> Request {
    let options = hb::AcceleratedOptions {
        limits: hb::AcceleratedLimits::default()
            .with_maximum_order_per_axis(255)
            .unwrap(),
        ..Default::default()
    };
    Request {
        lattice: hb::Lattice::new_accelerated(vec![1.], vec![79], 2, &options.limits).unwrap(),
        dc_source: vec![0.; 2],
        initial_state: vec![0.; 2],
        state_scales: vec![3.7, 2.2],
        equation_scales: vec![0.01, 0.03],
        termination_current_scale_a: 0.001,
        termination_voltage_scale_v: 1.,
        supplies: vec![],
        tones: vec![Tone {
            mode: vec![1],
            phase_rad: 0.,
        }],
        input_per_tone_dbm: vec![-20.],
        terminations: vec![TerminationCase {
            id: "floating-high-order".into(),
            source: Termination {
                port: Port {
                    positive: 0,
                    negative: None,
                },
                branches: vec![Branch::Resistor { ohms: 50. }],
            },
            load: Termination {
                port: Port {
                    positive: 1,
                    negative: Some(0),
                },
                branches: vec![Branch::Resistor { ohms: 50. }],
            },
        }],
        controls: Controls {
            refinement_ladder: None,
            harmonic_balance: options,
            aft_tolerance: 0.001,
            harmonic_tolerance: 0.001,
            orbit: OrbitControls {
                finite_spectral_reference: None,
                period_s: 1.,
                base_steps: 512,
                time: periodic::TimeOptions {
                    method: periodic::IntegrationMethod::TrBdf2,
                    maximum_steps: 4096,
                    ..Default::default()
                },
                closure_tolerance: 1e-8,
                full_state_refinement_tolerance: 0.001,
                output_waveform_tolerance: 0.001,
                stability_margin: 0.,
                shooting_newton: None,
            },
            maximum_points: 4,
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

#[test]
fn public_79_to_159_nonunit_scaled_floating_power_passes_all_existing_gates() {
    let r = request();
    let model = FloatingAlgebraic::new();
    let report = characterization::execute(&model, &r).unwrap();
    let point = &report.cases[0].points[0];
    let expected = (4. / 9.) * 1e-5;
    assert_eq!(point.refined.lattice.orders, vec![159]);
    assert_eq!(point.refined.reports.len(), 4);
    assert!((point.output_fundamental_w / expected - 1.).abs() < 1e-10);
    assert_eq!(point.orbit.steps, [512, 1024, 2048]);
    assert!(point.saturation_refinement.is_none());
    assert!(point.orbit.saturation_output.is_none());
    assert!(point.model_domain.samples > 0);
    assert!(model.domain_samples.get() > 0);
    let domains = point.orbit.sampled_operating_domain.as_ref().unwrap();
    for (domain, n) in domains.iter().zip([512, 1024, 2048]) {
        assert_eq!(domain.checked_state_samples, 2 * n + 1);
        assert_eq!(domain.checked_device_samples, 2 * n + 1);
    }
    assert!(
        point
            .output_spectral_refinement
            .compared_modes
            .iter()
            .all(|n| *n > 0)
    );
    assert!(!report.physical_qualified);
    let json = serde_json::to_value(&report).unwrap();
    let _: Report = serde_json::from_value(json).unwrap();
    let request_json = serde_json::to_value(&r).unwrap();
    let replay: Request = serde_json::from_value(request_json).unwrap();
    assert_eq!(
        replay
            .controls
            .harmonic_balance
            .limits
            .maximum_order_per_axis,
        255
    );
}

#[test]
fn requested_four_hb_and_three_pss_powers_are_actual_high_order_observations() {
    let mut r = request();
    // Request empirical observations without declaring an absent linear plateau.
    r.controls.saturation = Some(SaturationControls {
        maximum_absolute_slope_db_per_db: 0.1,
        minimum_consecutive_intervals: 2,
        require_plateau: false,
    });
    let report = characterization::execute(&FloatingAlgebraic::new(), &r).unwrap();
    let point = &report.cases[0].points[0];
    assert!(report.cases[0].saturation.is_none());
    let expected = (4. / 9.) * 1e-5;
    for power in point
        .saturation_refinement
        .as_ref()
        .unwrap()
        .output_fundamental_powers_w
    {
        assert!((power / expected - 1.).abs() < 1e-10);
    }
    let observed = point.orbit.saturation_output.as_ref().unwrap();
    assert!(!observed.total_accuracy_bound);
    assert_eq!(observed.load.port.negative, Some(0));
    assert_eq!(observed.physical_state_scales, vec![3.7, 2.2]);
    for (grid, n) in observed.grids.iter().zip([512, 1024, 2048]) {
        assert_eq!(grid.steps, n);
        assert_eq!(grid.tones[0].mode, vec![1]);
        assert!((grid.output_fundamental_w / expected - 1.).abs() < 0.001);
    }
    serde_json::to_string(&report).unwrap();
}

#[test]
fn public_default_policy_nyquist_and_unsupported_refinement_refuse_before_pss() {
    for kind in ["default", "nyquist", "higher511", "bad_period"] {
        let mut r = request();
        let model = FloatingAlgebraic::new();
        match kind {
            "default" => r.controls.harmonic_balance.limits = hb::AcceleratedLimits::default(),
            "nyquist" => r.controls.orbit.base_steps = 256,
            "higher511" => {
                r.lattice = hb::Lattice::new_accelerated(
                    vec![1.],
                    vec![255],
                    2,
                    &r.controls.harmonic_balance.limits,
                )
                .unwrap()
            }
            _ => r.controls.orbit.period_s = 1.001,
        }
        let error = characterization::execute(&model, &r).unwrap_err();
        assert_eq!(model.domain_samples.get(), 0, "{kind}: {error}");
        if kind == "nyquist" {
            assert!(
                error
                    .to_string()
                    .contains("does not resolve every retained HB harmonic"),
                "{error}"
            );
        }
        if kind == "bad_period" {
            assert!(error.to_string().contains("common period"), "{error}");
        }
    }
}
struct FiniteFloating(FloatingAlgebraic);
impl DaeModel for FiniteFloating {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        self.0.charge(x, q)
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        self.0.current(x, f)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        self.0.analytic_jacobian(x)
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
        self.0.operating_limits(x, dx)
    }
    fn admit_periodic_reference(
        &self,
        c: &metaclaw_circuit::PeriodicReferenceContext,
    ) -> Result<Option<metaclaw_circuit::PeriodicReferenceAdmission>> {
        c.validate()?;
        let max = if let Some(b) = &c.physical_spectral {
            b.maximum_physical_frequency_hz()
        } else {
            c.maximum_represented_frequency_hz()?
        };
        if max > 512. {
            return Err(metaclaw_circuit::Error::Unsupported(
                "manufactured finite-band reference".into(),
            ));
        }
        Ok(Some(metaclaw_circuit::PeriodicReferenceAdmission::finite(
            c,
            vec![metaclaw_circuit::PeriodicModelContract {
                model_identity: "manufactured algebraic floating transformer".into(),
                thermal_profile: "isothermal source-unit".into(),
                numerical_region: serde_json::json!({"source_unit":true}),
                maximum_admitted_frequency_hz: 512.,
                parameter_binding: c
                    .physical_spectral
                    .as_ref()
                    .map(|_| serde_json::json!({"G":0.02,"ratio":2.})),
            }],
        )?))
    }
}
#[test]
fn optin_public255_to511_three_grids_pass_actual_finite_spectral_and_original_power_gates() {
    let mut r = request();
    r.controls.harmonic_balance.limits.maximum_order_per_axis = 1023;
    r.controls.harmonic_balance.limits.maximum_modes = 2047;
    r.lattice =
        hb::Lattice::new_accelerated(vec![1.], vec![255], 2, &r.controls.harmonic_balance.limits)
            .unwrap();
    r.controls.orbit.finite_spectral_reference = Some(Box::new(
        metaclaw_circuit::periodic_spectral::FiniteSpectralControls {
            reported_modes: (1..=19).map(|h| vec![h]).collect(),
            maximum_audit_samples: 65536,
            maximum_audit_workspace_bytes: 512 * 1024 * 1024,
        },
    ));
    let model = FiniteFloating(FloatingAlgebraic::new());
    let report = characterization::execute(&model, &r).unwrap();
    assert!(report.completed);
    let p = &report.cases[0].points[0];
    assert_eq!(p.refined.lattice.orders, [511]);
    assert_eq!(p.orbit.steps, [512, 1024, 2048]);
    let e = p.orbit.finite_spectral_reference.as_ref().unwrap();
    assert!(e.all_finite_checks_passed);
    assert_eq!(e.actual_grids[0].above_band_status, "UNOBSERVED");
    assert!(
        e.actual_grids[0]
            .endpoint_rows
            .iter()
            .all(|r| r.out_of_band_norms.is_none())
    );
    assert!(!e.total_physical_error_bound_established);
    assert!(
        p.output_spectral_refinement
            .compared_modes
            .iter()
            .all(|n| *n > 0)
    );
}
