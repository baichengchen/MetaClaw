use metaclaw_circuit::{
    DaeModel, JacobianEntries, Result,
    characterization::{self, terminations::TerminatedModel, *},
    hb, linear,
    numerics::NewtonOptions,
    periodic,
};
use num_complex::Complex64;

struct TwoNode {
    nonlinear: bool,
}
impl DaeModel for TwoNode {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 0.001 * x[0];
        out[1] = 0.001 * x[1];
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if self.nonlinear {
            out[0] = 0.02 * x[0];
            out[1] = 0.02 * x[1] - 0.02 * (x[0] / 0.1).tanh();
        } else {
            out[0] = 0.03 * x[0] - 0.01 * x[1];
            out[1] = 0.03 * x[1] - 0.01 * x[0];
        }
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        let current = if self.nonlinear {
            vec![
                (0, 0, 0.02),
                (1, 1, 0.02),
                (1, 0, -0.2 / (x[0] / 0.1).cosh().powi(2)),
            ]
        } else {
            vec![(0, 0, 0.03), (0, 1, -0.01), (1, 0, -0.01), (1, 1, 0.03)]
        };
        Ok(Some(JacobianEntries {
            dimension: 2,
            charge: vec![(0, 0, 0.001), (1, 1, 0.001)],
            current,
        }))
    }
}
fn resistor(port: usize, ohms: f64) -> Termination {
    Termination {
        port: Port {
            positive: port,
            negative: None,
        },
        branches: vec![Branch::Resistor { ohms }],
    }
}
fn request() -> Request {
    Request {
        lattice: hb::Lattice::new(vec![1.], vec![3], 2).unwrap(),
        dc_source: vec![0.; 2],
        initial_state: vec![0.; 2],
        state_scales: vec![1.; 2],
        equation_scales: vec![0.01; 2],
        termination_current_scale_a: 0.001,
        termination_voltage_scale_v: 1.,
        supplies: vec![],
        tones: vec![Tone {
            mode: vec![1],
            phase_rad: 0.,
        }],
        input_per_tone_dbm: vec![-30., -20., -10.],
        terminations: vec![TerminationCase {
            id: "matched".into(),
            source: resistor(0, 50.),
            load: resistor(1, 50.),
        }],
        controls: Controls {
            refinement_ladder: None,
            harmonic_balance: hb::AcceleratedOptions {
                newton: NewtonOptions {
                    absolute_tolerance: 1e-12,
                    relative_tolerance: 1e-10,
                    ..Default::default()
                },
                ..Default::default()
            },
            aft_tolerance: 1e-3,
            harmonic_tolerance: 1e-3,
            orbit: OrbitControls {
                finite_spectral_reference: None,
                period_s: 1.,
                base_steps: 128,
                time: periodic::TimeOptions {
                    maximum_steps: 4096,
                    ..Default::default()
                },
                closure_tolerance: 1e-8,
                full_state_refinement_tolerance: 1e-3,
                output_waveform_tolerance: 1e-3,
                stability_margin: 0.,
                shooting_newton: None,
            },
            maximum_points: 32,
            compression_drop_db: 1.,
            require_compression_crossing: false,
            ip3_low_drive_points: 3,
            ip3_slope_tolerance: 0.1,
            require_ip3: false,
            gain_convention: GainConvention::Transducer,
            require_model_limits: false,
            saturation: None,
        },
    }
}
#[test]
fn two_tone_ip3_comes_from_actual_mixing_orbits_and_rejects_unresolved_intercepts() {
    let mut r = request();
    r.lattice = hb::Lattice::new(vec![1., 15. / 14.], vec![3, 3], 2).unwrap();
    r.tones = vec![
        Tone {
            mode: vec![1, 0],
            phase_rad: 0.,
        },
        Tone {
            mode: vec![0, 1],
            phase_rad: 0.2,
        },
    ];
    r.input_per_tone_dbm = vec![-40., -35., -30.];
    r.controls.orbit.period_s = 14.;
    r.controls.orbit.base_steps = 512;
    r.controls.require_ip3 = true;
    let report = characterization::execute(&TwoNode { nonlinear: true }, &r).unwrap();
    let case = &report.cases[0];
    assert!(case.ip3_lower.is_some() && case.ip3_upper.is_some());
    assert_eq!(case.points.len(), 3);
    assert!(!report.physical_qualified);
    // A linear circuit has no third-order products and cannot supply an IP3.
    let failure = characterization::execute(&TwoNode { nonlinear: false }, &r).unwrap_err();
    let metaclaw_circuit::Error::AnalysisFailure { receipt, .. } = failure else {
        panic!("missing executed refusal")
    };
    assert!(
        !receipt["accepted"]["cases"][0]["points"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}
#[test]
fn measured_saturation_plateau_matches_independent_nonlinear_fourier_integral() {
    let mut r = request();
    r.lattice = hb::Lattice::new(vec![1.], vec![31], 2).unwrap();
    r.input_per_tone_dbm = vec![-3., 0., 3.];
    r.controls.saturation = Some(SaturationControls {
        maximum_absolute_slope_db_per_db: 0.2,
        minimum_consecutive_intervals: 2,
        require_plateau: true,
    });
    let report = characterization::execute(&TwoNode { nonlinear: true }, &r).unwrap();
    assert!(report.cases[0].saturation.is_some());
    let conductance = Complex64::new(0.04, std::f64::consts::TAU * 0.001).norm();
    for point in &report.cases[0].points {
        let power = 10f64.powf(point.input_per_tone_dbm / 10.) / 1000.;
        let amplitude = (8. * power * 0.02).sqrt() / conductance;
        let samples = 65536;
        let fundamental = (0..samples)
            .map(|i| {
                let phase = std::f64::consts::TAU * i as f64 / samples as f64;
                2. * (amplitude * phase.cos() / 0.1).tanh() * phase.cos() / samples as f64
            })
            .sum::<f64>();
        let output = 0.5 * 0.02 * (0.02 * fundamental / conductance).powi(2);
        assert!((point.output_fundamental_w / output - 1.).abs() < 1e-5);
        let observed = point.orbit.saturation_output.as_ref().unwrap();
        assert!(!observed.total_accuracy_bound);
        for (grid, expected_steps) in observed.grids.iter().zip(point.orbit.steps) {
            assert_eq!(grid.steps, expected_steps);
            assert_eq!(grid.tones[0].mode, vec![1]);
            assert!((grid.output_fundamental_w / output - 1.).abs() < 1e-3);
        }
    }
    assert!(
        report.cases[0]
            .saturation
            .as_ref()
            .unwrap()
            .empirical_periodic_refinement
            .is_some()
    );
}

#[test]
fn ambiguous_common_period_power_refuses_without_saturation_before_periodic_solves() {
    let mut r = request();
    r.lattice = hb::Lattice::new_accelerated(
        vec![1., 1. + 1e-12],
        vec![1, 1],
        2,
        &r.controls.harmonic_balance.limits,
    )
    .unwrap();
    r.tones = vec![
        Tone {
            mode: vec![1, 0],
            phase_rad: 0.,
        },
        Tone {
            mode: vec![0, 1],
            phase_rad: 0.,
        },
    ];
    r.input_per_tone_dbm = vec![-30.];
    r.controls.orbit.time.maximum_steps = 0; // Reaching PSS would produce a different refusal.
    assert!(r.controls.saturation.is_none());
    let error = characterization::execute(&TwoNode { nonlinear: false }, &r).unwrap_err();
    let metaclaw_circuit::Error::AnalysisFailure { stage, receipt } = error else {
        panic!("missing actual public-job refusal")
    };
    assert!(stage.contains("ambiguous common-period physical-power lattice"));
    assert_eq!(receipt["failure"]["kind"], "duplicate_driven_harmonic");
    assert!(
        receipt["accepted"]["cases"][0]["points"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}
#[test]
fn actual_passive_branch_states_match_complex_admittance_and_reuse_analytic_stamps() {
    let circuit = TwoNode { nonlinear: false };
    let source = resistor(0, 50.);
    for branch in [
        Branch::Resistor { ohms: 75. },
        Branch::Capacitor { farads: 0.002 },
        Branch::SeriesRl {
            ohms: 75.,
            henries: 0.2,
        },
        Branch::SeriesRlc {
            ohms: 75.,
            henries: 0.2,
            farads: 0.003,
        },
    ] {
        let load = Termination {
            port: Port {
                positive: 1,
                negative: None,
            },
            branches: vec![branch.clone()],
        };
        let model = TerminatedModel {
            circuit: &circuit,
            source: &source,
            load: &load,
        };
        let n = model.dimension();
        let point = linear::operating_point(
            &model,
            &vec![0.; n],
            &vec![0.; n],
            &NewtonOptions::default(),
        )
        .unwrap();
        let mut session =
            linear::PreparedLinearSession::new(&model, &point, &NewtonOptions::default()).unwrap();
        for f in [1., 10., 100.] {
            let mut drive = vec![Complex64::default(); n];
            drive[0] = Complex64::new(0.001, 0.);
            let v = session.response(f, &drive).unwrap();
            let a = Complex64::new(0.05, std::f64::consts::TAU * f * 0.001);
            let b = Complex64::new(0.03, std::f64::consts::TAU * f * 0.001)
                + load.admittance(f).unwrap();
            let exact = Complex64::new(0.00001, 0.) / (a * b - 0.0001);
            assert!((v[1] - exact).norm() / exact.norm() < 1e-10);
        }
    }
}
#[test]
fn executed_linear_power_sweep_refines_orbits_and_matches_independent_phasors() {
    let r = request();
    let report = characterization::execute(&TwoNode { nonlinear: false }, &r).unwrap();
    assert!(report.completed);
    assert!(!report.physical_qualified);
    let w = std::f64::consts::TAU;
    let a = Complex64::new(0.05, w * 0.001);
    let determinant = a * a - 0.0001;
    for point in &report.cases[0].points {
        let serialized = serde_json::to_value(&point.orbit).unwrap();
        assert!(serialized.get("sampled_operating_domain").is_none());
        let drive = (2. * point.available_input_w * 0.02).sqrt();
        let output = Complex64::new(0.01 * drive, 0.) / determinant;
        let expected = 2. * output.norm_sqr() * 0.02;
        assert!((point.output_fundamental_w / expected - 1.).abs() < 1e-3);
        assert!(point.orbit.maximum_floquet_magnitude < 1.);
        assert_eq!(point.refined.reports.len(), 4);
        assert!(point.pae.is_none());
    }
    assert!(report.cases[0].compression.is_none());
}
#[test]
fn missing_compression_and_unresolved_periodic_grid_refuse_with_receipts() {
    let mut r = request();
    r.controls.require_compression_crossing = true;
    assert!(characterization::execute(&TwoNode { nonlinear: false }, &r).is_err());
    r.controls.require_compression_crossing = false;
    r.controls.orbit.base_steps = 16;
    let failure = characterization::execute(&TwoNode { nonlinear: false }, &r).unwrap_err();
    assert!(failure.to_string().contains("resolve") || failure.to_string().contains("refinement"));
}

#[test]
fn nonlinear_compression_and_physical_load_source_grid_are_executed() {
    let mut r = request();
    r.lattice = hb::Lattice::new(vec![1.], vec![15], 2).unwrap();
    r.input_per_tone_dbm = vec![-30., -20., -10., -5., 0.];
    r.controls.require_compression_crossing = true;
    r.terminations.push(TerminationCase {
        id: "reactive-source-and-load".into(),
        source: Termination {
            port: Port {
                positive: 0,
                negative: None,
            },
            branches: vec![
                Branch::Resistor { ohms: 75. },
                Branch::Capacitor { farads: 0.0001 },
            ],
        },
        load: Termination {
            port: Port {
                positive: 1,
                negative: None,
            },
            branches: vec![Branch::SeriesRl {
                ohms: 75.,
                henries: 0.01,
            }],
        },
    });
    let report = characterization::execute(&TwoNode { nonlinear: true }, &r).unwrap();
    assert_eq!(report.cases.len(), 2);
    for result in &report.cases {
        let crossing = result
            .compression
            .as_ref()
            .expect("actual compression bracket");
        assert!(crossing.lower_index < crossing.upper_index);
        assert!(result.points[0].gain_db - result.points.last().unwrap().gain_db > 1.);
        for point in &result.points {
            assert!(point.orbit.hb_output_waveform_error < 1e-3);
            assert!(point.orbit.maximum_floquet_magnitude < 1.);
        }
    }
    assert!(
        (report.cases[0].points.last().unwrap().output_fundamental_w
            - report.cases[1].points.last().unwrap().output_fundamental_w)
            .abs()
            > 1e-8
    );
}
