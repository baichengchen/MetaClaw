//! Constitutive/coordinate-stretch composition only; GPU reflection is separate.
use metaclaw_harp::{
    Layout, YeeCoefficients,
    direct::{Config, Direct, Port, Threads},
    dispersive::DebyePole,
    dispersive_scene::PreparedDispersion,
};

#[test]
fn cpml_curl_and_debye_advance_the_simultaneous_ampere_equation() {
    let layout = Layout::new([2, 2, 2]).unwrap();
    let (ne, nh) = (layout.count(true), layout.count(false));
    let dt = 0.02;
    let pole = DebyePole {
        delta_epsilon: 0.7,
        tau_seconds: 0.13,
    }
    .coefficients(dt)
    .unwrap();
    let target = layout.electric_index(0, [0, 1, 1]).unwrap();
    let source = layout.electric_index(1, [1, 0, 1]).unwrap();
    let inverse = 1. / (1. + pole.b);
    let dispersion = PreparedDispersion {
        indices: vec![target],
        offsets: vec![0, 1],
        a: vec![pole.a],
        b: vec![pole.b],
        inverse_denominator: vec![inverse],
    };
    let widths = vec![1.; 6];
    let sh = vec![1.; nh];
    let ie = vec![1.; ne];
    let mut ca = vec![1.; ne];
    let mut cb = vec![dt as f32; ne];
    ca[target] = ((1. - pole.b) * inverse) as f32;
    cb[target] = (dt * inverse) as f32;
    let profiles = [0.8f32, -0.1, 0.9].repeat(layout.profile_rows());
    let pec = vec![0; ne];
    let pulse = vec![0.; 12];
    let frequencies = [1.];
    let config = Config {
        layout,
        coefficients: YeeCoefficients {
            widths: &widths,
            sh: &sh,
            ie: &ie,
            ca: &ca,
            cb: &cb,
            profiles: &profiles,
            pec: &pec,
        },
        dt,
        pulse: &pulse,
        frequencies: &frequencies,
        resistance: 1.,
        port: Port::RankOne {
            indices: &[source],
            g: &[1.],
        },
        copper: None,
        observer: None,
        surface: None,
        packed_cpml: false,
        lumped_elements: &[],
    };
    let mut solver =
        Direct::with_dispersion(config, &dispersion, Threads::exact(1).unwrap()).unwrap();
    let e = vec![0.; ne];
    let h = (0..nh).map(|i| (i as f32 - 7.) * 0.001).collect::<Vec<_>>();
    solver
        .initialize_fields(&e, &h, &vec![0.; 2 * ne], &vec![0.; 2 * nh], &[])
        .unwrap();
    let (mut expected_e, mut polarization) = (0., 0.);
    let mut histories = [0.; 2];
    for _ in 0..pulse.len() {
        solver.advance(1).unwrap();
        let h = &solver.state().h;
        let hy = |q| f64::from(h[layout.magnetic_index(1, q).unwrap()]);
        let hz = |q| f64::from(h[layout.magnetic_index(2, q).unwrap()]);
        let derivative = [hy([0, 1, 0]) - hy([0, 1, 1]), hz([0, 1, 1]) - hz([0, 0, 1])];
        let mut curl = 0.;
        for k in 0..2 {
            histories[k] = 0.9 * histories[k] - 0.1 * derivative[k];
            curl += 0.8 * derivative[k] + histories[k];
        }
        // Eliminate Pnew from Ampere and trapezoidal Debye directly.
        let next =
            ((1. - pole.b) * expected_e + dt * curl + (1. - pole.a) * polarization) / (1. + pole.b);
        polarization = pole.a * polarization + pole.b * (next + expected_e);
        expected_e = next;
        assert!((f64::from(solver.state().e[target]) - expected_e).abs() < 2e-8);
    }
    assert!(solver.is_finite());
}
