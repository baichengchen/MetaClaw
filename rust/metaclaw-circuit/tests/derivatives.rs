use metaclaw_circuit::{
    DaeModel, JacobianEntries, Result, coupling::*, derivatives::*, devices::bjt::*, network::*,
    numerics::*,
};
struct Reference<'a>(&'a dyn DaeModel);
impl DaeModel for Reference<'_> {
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn charge(&self, x: &[f64], o: &mut [f64]) -> Result<()> {
        self.0.charge(x, o)
    }
    fn current(&self, x: &[f64], o: &mut [f64]) -> Result<()> {
        self.0.current(x, o)
    }
}
fn compare(model: &impl DaeModel, x: &[f64]) {
    let analytic = dense_jacobians(model, x, 1e-6).unwrap();
    let reference = dense_jacobians(&Reference(model), x, 1e-6).unwrap();
    assert_eq!(analytic.source, DerivativeSource::Analytic);
    assert!(
        (&analytic.current - &reference.current).norm() <= 2e-6 * reference.current.norm() + 1e-10
    );
    assert!(
        (&analytic.charge - &reference.charge).norm() <= 2e-6 * reference.charge.norm() + 1e-24
    );
    let d = (0..x.len())
        .map(|i| if i % 2 == 0 { 0.7 } else { -0.3 })
        .collect::<Vec<_>>();
    let a = jacobian_vector(model, x, &d, 1e-6).unwrap();
    let b = jacobian_vector(&Reference(model), x, &d, 1e-6).unwrap();
    assert_eq!(b.source, DerivativeSource::FiniteDifference);
    let error = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let norm = |a: &[f64]| a.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(error(&a.current, &b.current) <= 2e-6 * norm(&b.current) + 1e-10);
    assert!(error(&a.charge, &b.charge) <= 2e-6 * norm(&b.charge) + 1e-24);
}
#[test]
fn rlc_voltage_source_cubic_and_diode_all_have_exact_stamps() {
    let model = Network {
        node_count: 2,
        elements: vec![
            Element::Resistor {
                positive: Some(0),
                negative: Some(1),
                ohms: 50.,
            },
            Element::Capacitor {
                positive: Some(1),
                negative: None,
                farads: 1e-9,
            },
            Element::Inductor {
                positive: Some(0),
                negative: None,
                henries: 1e-6,
                series_ohms: 2.,
            },
            Element::VoltageSource {
                positive: Some(1),
                negative: None,
            },
            Element::CubicResistor {
                positive: Some(0),
                negative: None,
                linear_s: 0.01,
                cubic_a_v3: 0.03,
            },
            Element::Diode {
                positive: Some(1),
                negative: None,
                saturation_a: 1e-12,
                ideality: 1.2,
                temperature_k: 300.,
                junction_farads: 2e-12,
                transit_s: 1e-9,
                admitted_voltage_v: [-2., 0.8],
            },
        ],
    };
    compare(&model, &[0.2, 0.35, 0.001, -0.002]);
    let scaled = ScaledModel {
        model,
        state_scales: vec![0.2, 0.5, 0.01, 0.01],
        equation_scales: vec![0.01, 0.02, 1., 1.],
    };
    compare(&scaled, &[1., 0.7, 0.1, -0.2]);
    assert!(scaled.analytic_jacobian(&[1., 3., 0., 0.]).is_err());
}
#[test]
fn bjt_forward_reverse_pnp_and_coincident_nodes_preserve_charge_current_derivatives() {
    for polarity in [BjtPolarity::Npn, BjtPolarity::Pnp] {
        let mut p = BjtParameters {
            polarity,
            ..BjtParameters::default()
        };
        p.base_emitter.zero_bias_capacitance_f = 1e-12;
        p.base_emitter.transit_time_s = 1e-10;
        p.base_collector.zero_bias_capacitance_f = 2e-13;
        p.base_collector.transit_time_s = 3e-10;
        let sign = if polarity == BjtPolarity::Npn {
            1.
        } else {
            -1.
        };
        let model = Network {
            node_count: 3,
            elements: vec![Element::Bjt {
                terminals: [Some(0), Some(1), Some(2)],
                parameters: Box::new(p.clone()),
                temperature_k: 300.15,
            }],
        };
        for voltages in [[1., 0.65, 0.], [0., 0.45, 0.1], [0.2, 0.375, 0.]] {
            compare(&model, &voltages.map(|v| v * sign));
        }
        let tied = Network {
            node_count: 2,
            elements: vec![Element::Bjt {
                terminals: [Some(0), Some(0), Some(1)],
                parameters: Box::new(p),
                temperature_k: 300.15,
            }],
        };
        compare(&tied, &[0.6 * sign, 0.]);
    }
}
#[test]
fn passive_full_state_duplicate_terminal_maps_match_finite_difference() {
    let core = Network {
        node_count: 2,
        elements: vec![Element::Resistor {
            positive: Some(0),
            negative: Some(1),
            ohms: 2.,
        }],
    };
    let block = PassiveStateSpace {
        ports: 2,
        states: 1,
        a: vec![-2.],
        b: vec![1., 1.],
        c: vec![1., 1.],
        d: vec![1., 0., 0., 1.],
        e: vec![0.1, 0., 0., 0.2],
        storage: vec![1.],
        state_units: vec!["normalized".into()],
        minimum_hz: 0.,
        maximum_hz: 1e9,
        dc_valid: true,
    };
    let binding = Binding {
        geometry_id: "g".into(),
        extraction_id: "e".into(),
        circuit_id: "c".into(),
        port_names: vec!["a".into(), "b".into()],
        reference_planes: vec!["p".into(), "p".into()],
        reference_ohms: vec![50., 50.],
        wave_convention: "power-rms:+jwt".into(),
    };
    let model = CoupledModel::new(
        core,
        block,
        vec![
            TerminalPair {
                positive: 0,
                negative: Some(1),
            },
            TerminalPair {
                positive: 0,
                negative: Some(1),
            },
        ],
        binding,
        &[0., 1e6],
    )
    .unwrap();
    compare(&model, &[0.3, -0.1, 0.02]);
}
#[test]
fn malformed_stamps_nonfinite_and_wrong_shapes_refuse() {
    assert!(
        validate_entries(&JacobianEntries {
            dimension: 1,
            charge: vec![(1, 0, 1.)],
            current: vec![]
        })
        .is_err()
    );
    assert!(
        validate_entries(&JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, f64::NAN)],
            current: vec![]
        })
        .is_err()
    );
    let repeated = JacobianEntries {
        dimension: 1,
        charge: vec![(0, 0, 1.), (0, 0, 2.)],
        current: vec![(0, 0, 4.)],
    };
    assert_eq!(apply_entries(&repeated, &[2.]).unwrap().charge, vec![6.]);
    assert!(apply_entries(&repeated, &[]).is_err());
}
#[test]
fn supplied_newton_jacobian_keeps_true_residual_gate() {
    let result = solve_newton_with_jacobian(
        &[0.5],
        &NewtonOptions::default(),
        |x| Ok(vec![x[0] * x[0] - 2.]),
        |x| Ok(nalgebra::DMatrix::from_element(1, 1, 2. * x[0])),
    )
    .unwrap();
    assert!((result.state[0] - 2f64.sqrt()).abs() < 1e-9);
    assert!(
        solve_newton_with_jacobian(
            &[1.],
            &NewtonOptions::default(),
            |_| Ok(vec![1.]),
            |_| Ok(nalgebra::DMatrix::zeros(2, 2))
        )
        .is_err()
    );
}
#[test]
fn fallback_directional_step_ignores_large_inactive_coordinates() {
    struct Mixed;
    impl DaeModel for Mixed {
        fn dimension(&self) -> usize {
            2
        }
        fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            out.copy_from_slice(x);
            Ok(())
        }
        fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            if x[1].abs() > 1. {
                return Err(metaclaw_circuit::Error::Unsupported(
                    "small active state domain".into(),
                ));
            }
            out[0] = x[0];
            out[1] = x[1] * x[1];
            Ok(())
        }
    }
    let result = jacobian_vector(&Mixed, &[1e12, 0.001], &[0., 1.], 1e-6).unwrap();
    assert!((result.current[1] - 0.002).abs() < 1e-10);
    assert_eq!(result.current[0], 0.);
    assert!((result.charge[1] - 1.).abs() < 1e-10);
}
#[test]
fn current_only_fallback_never_evaluates_charge() {
    struct CurrentOnly;
    impl DaeModel for CurrentOnly {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
            Err(metaclaw_circuit::Error::Unsupported(
                "charge intentionally unavailable".into(),
            ))
        }
        fn current(&self, x: &[f64], o: &mut [f64]) -> Result<()> {
            o[0] = 3. * x[0];
            Ok(())
        }
    }
    assert!((current_jacobian(&CurrentOnly, &[2.], 1e-6).unwrap()[(0, 0)] - 3.).abs() < 1e-8);
}
#[test]
fn implicit_analytic_step_preserves_explicit_state_equation_scales() {
    use metaclaw_circuit::periodic::*;
    let model = Network {
        node_count: 1,
        elements: vec![
            Element::Resistor {
                positive: Some(0),
                negative: None,
                ohms: 10.,
            },
            Element::Capacitor {
                positive: Some(0),
                negative: None,
                farads: 0.01,
            },
        ],
    };
    let options = TimeOptions {
        method: IntegrationMethod::BackwardEuler,
        state_scales: vec![0.5],
        equation_scales: vec![0.1],
        ..TimeOptions::default()
    };
    let source = |_: f64, out: &mut [f64]| {
        out[0] = 0.1;
        Ok(())
    };
    let analytic = transient(&model, &source, &[0.], 0., 0.1, 32, &options).unwrap();
    let fallback = transient(&Reference(&model), &source, &[0.], 0., 0.1, 32, &options).unwrap();
    let reference = 1. - (1. + (0.1 / 32.) / 0.1_f64).powi(-32);
    assert!((analytic.states.last().unwrap()[0] - reference).abs() < 1e-10);
    assert!(
        analytic
            .states
            .iter()
            .zip(fallback.states)
            .all(|(a, b)| (a[0] - b[0]).abs() < 1e-8)
    );
}
