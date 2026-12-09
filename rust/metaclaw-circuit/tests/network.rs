use metaclaw_circuit::{
    DaeModel,
    hb::{self, Fourier, Lattice, Options, Spectrum},
    network::*,
};
#[test]
fn physical_rc_matches_complex_transfer_under_hb() {
    let n = Network {
        node_count: 1,
        elements: vec![
            Element::Resistor {
                positive: Some(0),
                negative: None,
                ohms: 50.,
            },
            Element::Capacitor {
                positive: Some(0),
                negative: None,
                farads: 1e-12,
            },
        ],
    };
    n.validate().unwrap();
    let m = ScaledModel {
        model: n,
        state_scales: vec![1.],
        equation_scales: vec![0.02],
    };
    let l = Lattice::new(vec![1e9], vec![3], 2).unwrap();
    let mut source = Spectrum::zeros(1, &l).unwrap();
    source
        .set(&l, 0, &[1], Fourier { re: 0.5, im: 0. })
        .unwrap();
    let result = hb::solve(&m, &l, &source, &Options::default(), None).unwrap();
    let c = result.spectrum.get(&l, 0, &[1]).unwrap();
    let z = num_complex::Complex64::new(c.re, c.im);
    let reference = num_complex::Complex64::new(0.5, 0.)
        / num_complex::Complex64::new(1., std::f64::consts::TAU * 1e9 * 50. * 1e-12);
    assert!((z - reference).norm() < 1e-9);
}
#[test]
fn mna_inductor_and_voltage_source_polarities_and_state_scaling() {
    let n = Network {
        node_count: 1,
        elements: vec![
            Element::Inductor {
                positive: Some(0),
                negative: None,
                henries: 2.,
                series_ohms: 3.,
            },
            Element::VoltageSource {
                positive: Some(0),
                negative: None,
            },
        ],
    };
    assert_eq!(n.branch_equation(0).unwrap(), 1);
    assert_eq!(n.branch_equation(1).unwrap(), 2);
    let mut q = vec![0.; 3];
    let mut f = q.clone();
    n.charge(&[6., 2., -2.], &mut q).unwrap();
    n.current(&[6., 2., -2.], &mut f).unwrap();
    assert_eq!(q, vec![0., 4., 0.]);
    assert_eq!(f, vec![0., 0., 6.]);
}
#[test]
fn diode_diffusion_charge_and_domain_refusal() {
    let n = Network {
        node_count: 1,
        elements: vec![Element::Diode {
            positive: Some(0),
            negative: None,
            saturation_a: 1e-12,
            ideality: 1.,
            temperature_k: 300.,
            junction_farads: 1e-12,
            transit_s: 1e-9,
            admitted_voltage_v: [-1., 0.8],
        }],
    };
    let mut q = [0.];
    let mut f = [0.];
    n.charge(&[0.2], &mut q).unwrap();
    n.current(&[0.2], &mut f).unwrap();
    assert!((q[0] - 1e-12 * 0.2 - 1e-9 * f[0]).abs() < 1e-25);
    assert!(n.current(&[1.], &mut f).is_err());
    let s = ScaledModel {
        model: n,
        state_scales: vec![0.1],
        equation_scales: vec![1e-3],
    };
    assert_eq!(s.scale_source(&[0.002]).unwrap(), vec![2.]);
    assert_eq!(s.physical_state(&[2.]).unwrap(), vec![0.2]);
}
