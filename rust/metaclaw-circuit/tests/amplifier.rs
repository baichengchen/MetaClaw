use metaclaw_circuit::{
    DaeModel,
    devices::bjt::BjtParameters,
    linear::{operating_point, small_signal},
    network::{Element, Network, ScaledModel},
    numerics::NewtonOptions,
};
use num_complex::Complex64;
#[test]
fn independently_written_bjt_is_composed_with_mna_and_linearized() {
    let params = BjtParameters::default();
    let t = params.reference_temperature_k;
    let expected = params.evaluate([1.2, 0.7, 0.], t).unwrap();
    let model = Network {
        node_count: 3,
        elements: vec![
            Element::Resistor {
                positive: Some(2),
                negative: Some(0),
                ohms: 1000.,
            },
            Element::Bjt {
                terminals: [Some(0), Some(1), None],
                parameters: Box::new(params.clone()),
                temperature_k: t,
            },
            Element::VoltageSource {
                positive: Some(1),
                negative: None,
            },
            Element::VoltageSource {
                positive: Some(2),
                negative: None,
            },
        ],
    };
    assert_eq!(model.dimension(), 5);
    let model = ScaledModel {
        model,
        state_scales: vec![1., 1., 1., 1e-3, 1e-3],
        equation_scales: vec![1e-3, 1e-3, 1e-3, 1., 1.],
    };
    let source = model.scale_source(&[0., 0., 0., 0.7, 1.2]).unwrap();
    let initial = vec![1., 0.7, 1.2, 0., 0.];
    let op = operating_point(&model, &source, &initial, &NewtonOptions::default()).unwrap();
    let physical = model.physical_state(&op.state).unwrap();
    assert!((physical[0] - (1.2 - 1000. * expected.currents_a[0])).abs() < 1e-8);
    let ac = small_signal(
        &model,
        &op,
        1e6,
        &[
            Complex64::default(),
            Complex64::default(),
            Complex64::default(),
            Complex64::new(1., 0.),
            Complex64::default(),
        ],
        &NewtonOptions::default(),
    )
    .unwrap();
    let actual = params.evaluate([physical[0], 0.7, 0.], t).unwrap();
    let gm = actual.forward_transport_conductance_s
        - actual.reverse_transport_conductance_s * (1. + 1. / params.reverse_beta);
    assert!((ac[0].re + 1000. * gm).abs() < 1e-6);
    assert!(ac[0].re < 0.);
}
