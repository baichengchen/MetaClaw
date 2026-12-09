use metaclaw_circuit::{
    DaeModel,
    devices::mosfet::{MODEL, Parameters, Polarity},
    network::{Element, Network},
};

fn card(polarity: Polarity) -> Parameters {
    Parameters {
        model: MODEL.into(),
        polarity,
        width_m: 20e-6,
        length_m: 4e-6,
        threshold_magnitude_v: 0.65,
        transconductance_a_per_v2: 80e-6,
        body_coefficient_sqrt_v: 0.45,
        surface_potential_v: 0.65,
        channel_modulation_per_v: 0.04,
        junction_saturation_a: 2e-14,
        capacitances_f: [8e-15, 3e-15, 2e-15, 4e-15, 5e-15],
    }
}

const BIASES: [[f64; 4]; 6] = [
    [1., 0.45, 0., -0.2],
    [0.15, 1.5, 0.1, -0.3],
    [1.4, 1.3, 0.2, -0.4],
    [1.4, 1.4, 0.1, 0.1],
    [0.05, 1.2, 1., -0.15],
    [0.2, 1.5, 0.2, -0.1],
];
const CAP_FEMTO: [[f64; 4]; 4] = [
    [8., -3., 0., -5.],
    [-3., 13., -8., -2.],
    [0., -8., 12., -4.],
    [-5., -2., -4., 11.],
];

fn near(actual: f64, expected: f64, floor: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= floor + relative * expected.abs(),
        "{actual} != {expected}"
    );
}

#[test]
fn terminal_charge_and_polarity_mirrors_are_conservative() {
    let n = card(Polarity::Nmos);
    let p = card(Polarity::Pmos);
    for voltages in BIASES {
        let mirrored = voltages.map(|v| 1.8 - v);
        for (device, v) in [(&n, voltages), (&p, mirrored)] {
            let q = device.charges(v).unwrap();
            let cap = device.charge_matrix().unwrap();
            for i in 0..4 {
                let expected = (0..4).map(|j| CAP_FEMTO[i][j] * v[j]).sum::<f64>();
                near(q[i], expected * 1e-15, 2e-27, 1e-10);
                for (j, value) in cap[i].iter().enumerate() {
                    near(*value, CAP_FEMTO[i][j] * 1e-15, 2e-27, 1e-10);
                }
                near(cap[i].iter().sum(), 0., 2e-27, 0.);
            }
            near(q.iter().sum(), 0., 2e-27, 0.);
        }
        let a = n.evaluate(voltages).unwrap();
        let b = p.evaluate(mirrored).unwrap();
        for i in 0..4 {
            near(a.currents_a[i], -b.currents_a[i], 1e-17, 2e-12);
            near(a.conductance_s[i].iter().sum(), 0., 2e-16, 0.);
            for j in 0..4 {
                near(a.conductance_s[i][j], b.conductance_s[i][j], 2e-16, 2e-12);
            }
        }
        for j in 0..4 {
            near(
                a.conductance_s.iter().map(|row| row[j]).sum(),
                0.,
                2e-16,
                0.,
            );
        }
        near(a.currents_a.iter().sum(), 0., 2e-17, 0.);
        assert_eq!(a.currents_a[1], 0.);
    }
}

#[test]
fn analytic_derivative_tracks_terminal_currents_away_from_body_domain_edges() {
    let delta = 1e-6;
    for polarity in [Polarity::Nmos, Polarity::Pmos] {
        let model = card(polarity);
        for (case, mut v) in BIASES.into_iter().enumerate() {
            if matches!(polarity, Polarity::Pmos) {
                v = v.map(|voltage| 1.8 - voltage);
            }
            let analytic = model.evaluate(v).unwrap().conductance_s;
            for j in 0..4 {
                if case == 3 && (j == 2 || j == 3) {
                    continue;
                }
                let mut up = v;
                let mut down = v;
                up[j] += delta;
                down[j] -= delta;
                let a = model.evaluate(up).unwrap();
                let b = model.evaluate(down).unwrap();
                for (row, derivative) in analytic.iter().enumerate() {
                    let derivative_fd = (a.currents_a[row] - b.currents_a[row]) / (2. * delta);
                    near(derivative[j], derivative_fd, 2e-12, 3e-6);
                }
            }
        }
    }
}

#[test]
fn reverse_channel_and_body_effect_are_observable_and_forward_body_refuses() {
    let n = card(Polarity::Nmos);
    let special = n.evaluate(BIASES[3]).unwrap();
    let overdrive = 1.4 - 0.1 - 0.65;
    let textbook = 0.5 * 400e-6 * overdrive * overdrive * (1. + 0.04 * (1.4 - 0.1));
    near(special.currents_a[0], textbook, 1e-11, 1e-9);
    let reverse_body = n.evaluate([1.4, 1.4, 0.1, -0.4]).unwrap();
    assert!(special.currents_a[0] > reverse_body.currents_a[0]);
    assert!(n.evaluate(BIASES[4]).unwrap().currents_a[0] < 0.);
    assert!(
        n.evaluate([1., 1.4, 0., 0.1])
            .unwrap_err()
            .to_string()
            .contains("reverse or zero")
    );
    assert!(
        card(Polarity::Pmos)
            .evaluate([0.2, 0.6, 1.4, 1.3])
            .unwrap_err()
            .to_string()
            .contains("reverse or zero")
    );
    let mut invalid = n;
    invalid.model = "unknown".into();
    assert!(invalid.validate().is_err());
    invalid.model = MODEL.into();
    invalid.width_m = 0.;
    assert!(invalid.validate().is_err());
}

#[test]
fn network_stamp_preserves_named_bulk_ties_and_charge_increments() {
    let model = card(Polarity::Nmos);
    let network = Network {
        node_count: 2,
        elements: vec![Element::Mosfet {
            terminals: [Some(0), Some(1), None, None],
            parameters: Box::new(model.clone()),
        }],
    };
    assert_eq!(network.dimension(), 2);
    let voltages = [0.8, 1.3];
    let full = [voltages[0], voltages[1], 0., 0.];
    let target = model.evaluate(full).unwrap();
    let mut current = [0.; 2];
    network.current(&voltages, &mut current).unwrap();
    assert_eq!(current, target.currents_a[..2]);
    let mut q = [0.; 2];
    network.charge(&voltages, &mut q).unwrap();
    assert_eq!(q, model.charges(full).unwrap()[..2]);
    let mut increment = [0.; 2];
    network
        .charge_increment(&[0., 0.], &voltages, &mut increment)
        .unwrap();
    assert_eq!(q, increment);
    assert!(network.admit_harmonic_balance().is_err());
}
