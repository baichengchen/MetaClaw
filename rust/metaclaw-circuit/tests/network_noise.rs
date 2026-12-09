use metaclaw_circuit::{
    DaeModel,
    characterization::{Branch, Port, Termination, terminations::TerminatedModel},
    network::{Element, Network, ScaledModel},
    periodic::*,
};
use std::f64::consts::TAU;
#[test]
fn retained_series_branch_and_port_noise_recover_equilibrium_impedance() {
    let network = Network {
        node_count: 1,
        elements: vec![
            Element::Resistor {
                positive: Some(0),
                negative: None,
                ohms: 1.,
            },
            Element::Capacitor {
                positive: Some(0),
                negative: None,
                farads: 0.1,
            },
        ],
    };
    let source = Termination {
        port: Port {
            positive: 0,
            negative: None,
        },
        branches: vec![Branch::SeriesRlc {
            ohms: 3.,
            henries: 0.2,
            farads: 0.3,
        }],
    };
    let load = Termination {
        port: Port {
            positive: 0,
            negative: None,
        },
        branches: vec![Branch::SeriesRl {
            ohms: 2.,
            henries: 0.1,
        }],
    };
    let terminated = TerminatedModel {
        circuit: &network,
        source: &source,
        load: &load,
    };
    let source_noise = NetworkNoise::new(&network, 300.).unwrap();
    let noise = TerminatedNoise::new(
        &source_noise,
        network.dimension(),
        &source,
        &load,
        300.,
        300.,
    )
    .unwrap();
    assert_eq!(noise.channel_names().len(), 3);
    let scales = vec![0.5, 0.2, 0.7, 0.3];
    let eqscales = vec![0.1, 0.4, 0.8, 0.9];
    let model = ScaledModel {
        model: terminated,
        state_scales: scales.clone(),
        equation_scales: eqscales.clone(),
    };
    let scaled_noise = ScaledNoise {
        noise: &noise,
        state_scales: &scales,
        equation_scales: &eqscales,
    };
    let zero = |_: f64, s: &mut [f64]| {
        s.fill(0.);
        Ok(())
    };
    let options = ShootingOptions::with_scales(vec![1.; 4]);
    let orbit = driven_pss(&model, &zero, &[0.; 4], 1., 16384, &options).unwrap();
    let frequency = 0.3;
    let result = cyclostationary_noise(
        &model,
        &orbit,
        &scaled_noise,
        frequency,
        &[0],
        &[0],
        &options.time,
    )
    .unwrap();
    let y = num_complex::Complex64::new(1., TAU * frequency * 0.1)
        + source.admittance(frequency).unwrap()
        + load.admittance(frequency).unwrap();
    let expected = 2. * 1.380649e-23 * 300. * (1. / y).re;
    let actual = result.covariance[0][0].re * scales[0] * scales[0];
    assert!(
        (actual / expected - 1.).abs() < 1e-8,
        "actual={actual} expected={expected}"
    );
}
#[test]
fn unknown_intrinsic_model_and_unphysical_passive_noise_temperature_refuse() {
    let unsupported = Network {
        node_count: 1,
        elements: vec![Element::CubicResistor {
            positive: Some(0),
            negative: None,
            linear_s: 1.,
            cubic_a_v3: 1.,
        }],
    };
    assert!(NetworkNoise::new(&unsupported, 300.).is_err());
    let resistor = Network {
        node_count: 1,
        elements: vec![Element::Resistor {
            positive: Some(0),
            negative: None,
            ohms: 1.,
        }],
    };
    assert!(NetworkNoise::new(&resistor, 0.).is_err());
    let noise = NetworkNoise::new(&resistor, 300.).unwrap();
    assert!(noise.stationary_covariance(1e15).is_err());
}
