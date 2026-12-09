use metaclaw_circuit::{
    DaeModel, Error,
    characterization::{self, *},
    devices::vbic::IhpRecipe,
    hb, job,
    network::{Element, Network},
    numerics::NewtonOptions,
    periodic,
};
use num_complex::Complex64 as C;

fn resistor(positive: usize, negative: Option<usize>, ohms: f64) -> Element {
    Element::Resistor {
        positive: Some(positive),
        negative,
        ohms,
    }
}
fn network(voltage_supply: bool) -> Network {
    let mut elements = vec![
        resistor(0, Some(1), 1000.),
        resistor(0, None, 1000.),
        resistor(1, None, 1000.),
    ];
    let nodes = if voltage_supply { 3 } else { 2 };
    if voltage_supply {
        elements.extend([resistor(2, Some(1), 1000.), resistor(2, None, 1000.)]);
    }
    for node in 0..nodes {
        elements.push(Element::Capacitor {
            positive: Some(node),
            negative: None,
            farads: 0.001,
        });
    }
    if voltage_supply {
        elements.push(Element::VoltageSource {
            positive: Some(2),
            negative: None,
        });
    }
    Network {
        node_count: nodes,
        elements,
    }
}
fn request(network: &Network, nodal_currents: [f64; 2], voltage_supply: bool) -> Request {
    let n = network.dimension();
    let mut dc_source = vec![0.; n];
    dc_source[..2].copy_from_slice(&nodal_currents);
    let supplies = if voltage_supply {
        dc_source[n - 1] = 1.;
        vec![Supply {
            voltage: Port {
                positive: 2,
                negative: None,
            },
            branch_current_state: n - 1,
            current_into_positive_factor: 1.,
        }]
    } else {
        vec![]
    };
    let termination = |node| Termination {
        port: Port {
            positive: node,
            negative: None,
        },
        branches: vec![Branch::Resistor { ohms: 50. }],
    };
    Request {
        lattice: hb::Lattice::new(vec![1.], vec![3], 2).unwrap(),
        dc_source,
        initial_state: vec![0.; n],
        state_scales: vec![1.; n],
        equation_scales: vec![1.; n],
        termination_current_scale_a: 0.01,
        termination_voltage_scale_v: 1.,
        supplies,
        tones: vec![Tone {
            mode: vec![1],
            phase_rad: 0.,
        }],
        input_per_tone_dbm: vec![-30.],
        terminations: vec![TerminationCase {
            id: "analytical-RC-power".into(),
            source: termination(0),
            load: termination(1),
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
                    method: periodic::IntegrationMethod::TrBdf2,
                    maximum_steps: 4096,
                    ..Default::default()
                },
                closure_tolerance: 1e-8,
                full_state_refinement_tolerance: 1e-3,
                output_waveform_tolerance: 1e-3,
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
            require_model_limits: false,
            saturation: None,
        },
    }
}
fn typed(network: Network, request: Request) -> job::Request {
    job::Request {
        schema: "metaclaw.circuit-request/1".into(),
        require_operating_limits: false,
        network,
        state_scales: request.state_scales.clone(),
        equation_scales: request.equation_scales.clone(),
        em: None,
        analysis: job::Analysis::PowerCharacterization { request },
    }
}
fn point(network: Network, request: Request) -> Point {
    // Preserve the actual public JSON input path, rather than calling only the
    // new bookkeeping API on synthetic solved coefficients.
    let encoded = serde_json::to_vec(&typed(network, request)).unwrap();
    let result = job::execute(serde_json::from_slice(&encoded).unwrap()).unwrap();
    assert_eq!(result["status"], "numerical_converged");
    serde_json::from_value(result["result"]["numerical"]["cases"][0]["points"][0].clone()).unwrap()
}
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-9 * expected.abs().max(1e-15),
        "{actual} vs {expected}"
    );
}
fn analytic_ac(voltage_supply: bool) -> (f64, f64) {
    let g0 = C::new(0.022, std::f64::consts::TAU * 0.001);
    let g1 = C::new(if voltage_supply { 0.023 } else { 0.022 }, g0.im);
    let source = (2. * 1e-6_f64 * 0.02).sqrt();
    let det = g0 * g1 - 1e-6;
    let vin = source * g1 / det;
    let vout = source * 0.001 / det;
    (
        2. * vout.norm_sqr() * 0.02,
        2. * (vin * (source - 0.02 * vin).conj()).re,
    )
}

#[test]
fn actual_typed_mixed_current_voltage_bias_matches_independent_dc_and_rf_power() {
    let net = network(true);
    let p = point(net.clone(), request(&net, [0.01, 0.], true));
    // Independent two-node conductance solve: .022V0-.001V1=.01;
    // -.001V0+.023V1=.001, with the third node held at exactly1V.
    let determinant = 0.022 * 0.023 - 0.001 * 0.001;
    let v0 = (0.01 * 0.023 + 0.001 * 0.001) / determinant;
    let v1 = (0.022 * 0.001 + 0.001 * 0.01) / determinant;
    let voltage_power = 0.001 + (1. - v1) * 0.001;
    let current_power = v0 * 0.01;
    let total = voltage_power + current_power;
    close(p.dc_supply_w.unwrap(), 0.006510891089108912);
    close(p.dc_supply_w.unwrap(), total);
    let breakdown = p.dc_power_breakdown.as_ref().unwrap();
    close(breakdown.voltage_source_powers_w[0], voltage_power);
    close(breakdown.current_source_powers_w[0], current_power);
    let (output, input) = analytic_ac(true);
    close(p.output_fundamental_w, output);
    close(p.net_input_w, input);
    close(p.efficiency.unwrap(), output / total);
    close(p.pae.unwrap(), (output - input) / total);
    // Additive output metadata must not break old saved numerical points.
    let mut old = serde_json::to_value(&p).unwrap();
    old.as_object_mut().unwrap().remove("dc_power_breakdown");
    assert!(
        serde_json::from_value::<Point>(old)
            .unwrap()
            .dc_power_breakdown
            .is_none()
    );
}

#[test]
fn current_only_floating_and_absorbing_bias_preserve_signed_net_energy() {
    for currents in [[0.01, 0.], [0.01, -0.01], [0.01, -0.0001]] {
        let net = network(false);
        let p = point(net.clone(), request(&net, currents, false));
        let determinant = 0.022 * 0.022 - 0.001 * 0.001;
        let v0 = (0.022 * currents[0] + 0.001 * currents[1]) / determinant;
        let v1 = (0.001 * currents[0] + 0.022 * currents[1]) / determinant;
        let total = v0 * currents[0] + v1 * currents[1];
        close(p.dc_supply_w.unwrap(), total);
        let breakdown = p.dc_power_breakdown.unwrap();
        assert!(breakdown.voltage_source_powers_w.is_empty());
        if currents[1] == -0.01 {
            close(total, (v0 - v1) * 0.01);
        }
        if currents[1] == -0.0001 {
            assert!(breakdown.current_source_powers_w[1] < 0.);
        }
        let (output, input) = analytic_ac(false);
        close(p.efficiency.unwrap(), output / total);
        close(p.pae.unwrap(), (output - input) / total);
    }
}

#[test]
fn explicit_generic_floating_port_and_voltage_only_compatibility_are_preserved() {
    let net = network(false);
    let req = request(&net, [0.01, -0.01], false);
    let report = characterization::execute_with_current_supplies(
        &net,
        &req,
        &[CurrentSupply {
            voltage: Port {
                positive: 0,
                negative: Some(1),
            },
            current_into_positive_a: 0.01,
        }],
    )
    .unwrap();
    let expected = 2. * 0.01_f64.powi(2) / (0.022 + 0.001);
    close(report.cases[0].points[0].dc_supply_w.unwrap(), expected);
    let net = network(true);
    let req = request(&net, [0., 0.], true);
    let old = characterization::execute(&net, &req).unwrap();
    let new = point(net, req);
    let old = &old.cases[0].points[0];
    close(new.dc_supply_w.unwrap(), 0.0019564356435643566);
    assert_eq!(new.dc_supply_w, old.dc_supply_w);
    assert_eq!(new.efficiency, old.efficiency);
    assert_eq!(new.pae, old.pae);
    assert!(new.dc_power_breakdown.unwrap().current_supplies.is_empty());
}

#[test]
fn unbound_inductor_compact_state_and_invalid_supply_contracts_refuse_before_solving() {
    for extra in [
        Element::Inductor {
            positive: Some(0),
            negative: Some(1),
            henries: 1.,
            series_ohms: 1.,
        },
        Element::Vbic {
            terminals: [Some(0), Some(1), None, None],
            parameters: Box::new(IhpRecipe::default().resolve().unwrap()),
            ambient_temperature_k: 300.15,
        },
    ] {
        let mut net = network(false);
        net.elements.push(extra);
        let mut req = request(&net, [0., 0.], false);
        req.dc_source[2] = 0.001;
        let error = job::execute(typed(net, req)).unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)));
        assert!(
            error
                .to_string()
                .contains("row 2 has no admitted external power binding")
        );
    }
    let net = network(true);
    for mutation in 0..4 {
        let mut req = request(&net, [0., 0.], true);
        match mutation {
            0 => req.supplies.clear(),
            1 => req.supplies.push(req.supplies[0].clone()),
            2 => req.supplies[0].current_into_positive_factor = -1.,
            _ => req.dc_source.pop().map(|_| ()).unwrap(),
        }
        assert!(job::execute(typed(net.clone(), req)).is_err());
    }
    let req = request(&net, [0., 0.], true);
    let mut nonfinite = req.clone();
    nonfinite.dc_source[0] = f64::INFINITY;
    assert!(job::execute(typed(net.clone(), nonfinite)).is_err());
    for supply in [
        CurrentSupply {
            voltage: Port {
                positive: net.dimension(),
                negative: None,
            },
            current_into_positive_a: 0.1,
        },
        CurrentSupply {
            voltage: Port {
                positive: 0,
                negative: Some(0),
            },
            current_into_positive_a: 0.1,
        },
        CurrentSupply {
            voltage: Port {
                positive: 0,
                negative: None,
            },
            current_into_positive_a: f64::NAN,
        },
    ] {
        assert!(characterization::execute_with_current_supplies(&net, &req, &[supply]).is_err());
    }
}
