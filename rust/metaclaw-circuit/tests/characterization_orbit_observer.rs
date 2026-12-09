use metaclaw_circuit::{
    DaeModel, JacobianEntries, Result,
    characterization::{self, *},
    hb,
    numerics::NewtonOptions,
    periodic,
};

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
fn opt_in_retains_actual_three_grids_without_changing_default_payload() {
    let model = TwoNode { nonlinear: false };
    let mut r = request();
    r.input_per_tone_dbm = vec![-30.];
    let plain = characterization::execute(&model, &r).unwrap();
    assert!(plain.completed);
    let mut records = Vec::new();
    let observed = characterization::execute_with_orbit_observer(&model, &r, &mut |v| {
        assert_eq!(v.scaled_orbits.len(), 3);
        assert_eq!(v.physical_state_scales, &[1., 1.]);
        for (i, o) in v.scaled_orbits.iter().enumerate() {
            assert_eq!(o.trajectory.states.len(), (128 << i) + 1);
            assert_eq!(o.trajectory.start_time_s, 0.);
            assert!(o.trajectory.states.iter().all(|x| x.len() == 2));
            assert!(o.trajectory.states.iter().any(|x| x[0] != 0.));
        }
        records.push(serde_json::to_value(v).unwrap());
        Ok(())
    })
    .unwrap();
    assert!(observed.completed);
    assert_eq!(records.len(), 1);
    assert_eq!(
        plain.cases[0].points[0].orbit.steps,
        observed.cases[0].points[0].orbit.steps
    );
    assert_eq!(
        plain.cases[0].points[0].orbit.closure_norm,
        observed.cases[0].points[0].orbit.closure_norm
    );
    let a = serde_json::to_value(&plain).unwrap();
    let b = serde_json::to_value(&observed).unwrap();
    assert!(
        a.as_object()
            .unwrap()
            .keys()
            .eq(b.as_object().unwrap().keys())
    );
    assert!(a.get("scaled_orbits").is_none());
}
#[test]
fn callback_failure_cannot_admit_a_point() {
    let mut r = request();
    r.input_per_tone_dbm = vec![-30.];
    let mut calls = 0;
    let x = characterization::execute_with_orbit_observer(
        &TwoNode { nonlinear: false },
        &r,
        &mut |_| {
            calls += 1;
            Err(metaclaw_circuit::Error::InvalidInput(
                "owned readback refusal".into(),
            ))
        },
    )
    .unwrap_err();
    assert_eq!(calls, 1);
    let metaclaw_circuit::Error::AnalysisFailure { receipt, .. } = x else {
        panic!("typed callback refusal")
    };
    assert_eq!(receipt["accepted"]["completed"], false);
    assert_eq!(
        receipt["accepted"]["cases"][0]["points"],
        serde_json::json!([])
    );
}
