use metaclaw_circuit::{linear::*, network::*, numerics::NewtonOptions};
use num_complex::Complex64;
#[test]
fn dc_rc_ac_and_classical_noise_match_closed_form() {
    let model = Network {
        node_count: 1,
        elements: vec![
            Element::Resistor {
                positive: Some(0),
                negative: None,
                ohms: 1000.,
            },
            Element::Capacitor {
                positive: Some(0),
                negative: None,
                farads: 1e-9,
            },
        ],
    };
    let options = NewtonOptions::default();
    let point = operating_point(&model, &[0.001], &[0.], &options).unwrap();
    assert!((point.state[0] - 1.).abs() < 1e-9);
    let f = 100000.;
    let response = small_signal(&model, &point, f, &[Complex64::new(1e-3, 0.)], &options).unwrap();
    let reference = Complex64::new(1., 0.) / Complex64::new(1., std::f64::consts::TAU * f * 1e-6);
    assert!((response[0] - reference).norm() < 1e-9);
    let si = johnson_current_psd(300., 1000., f).unwrap();
    let sources = [CurrentNoise {
        origin: "R1 thermal".into(),
        equation_vector: vec![1.],
        one_sided_psd: si,
    }];
    let noise = stationary_noise(&model, &point, f, &[1.], &sources, &options).unwrap();
    let expected =
        4. * 1.380649e-23 * 300. * 1000. / (1. + (std::f64::consts::TAU * f * 1e-6).powi(2));
    assert!((noise[0].output_psd / expected - 1.).abs() < 1e-8);
    assert_eq!(noise_factor(2., 6.).unwrap(), 4.);
    assert!(johnson_current_psd(0.001, 1000., 1e12).is_err());
}
#[test]
fn changed_bias_and_negative_noise_refuse() {
    let model = Network {
        node_count: 1,
        elements: vec![Element::Resistor {
            positive: Some(0),
            negative: None,
            ohms: 1.,
        }],
    };
    let options = NewtonOptions::default();
    let mut point = operating_point(&model, &[1.], &[0.], &options).unwrap();
    point.state[0] = 2.;
    assert!(small_signal(&model, &point, 1., &[Complex64::new(1., 0.)], &options).is_err());
    assert!(noise_factor(1., -1.).is_err());
}
