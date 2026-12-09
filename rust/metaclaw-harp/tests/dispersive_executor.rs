//! Scalar arithmetic fixtures for coupled ADE/resistor update order and reset.
//! Zero magnetic coupling deliberately isolates the constitutive step; these
//! are not electromagnetic simulation or physical-qualification gates.
use metaclaw_harp::{
    Error, Layout, YeeCoefficients,
    direct::{self, Threads},
    dispersive::DebyePole,
    dispersive_scene::PreparedDispersion,
    float64::{Coefficients, executor},
};

#[test]
fn coupled_resistor_ade_matches_simultaneous_equations_and_replays() {
    let layout = Layout::new([2, 2, 2]).unwrap();
    let (ne, nh) = (layout.count(true), layout.count(false));
    let dt = 0.02;
    let resistance = 1.5;
    let pole = DebyePole {
        delta_epsilon: 0.7,
        tau_seconds: 0.13,
    }
    .coefficients(dt)
    .unwrap();
    let inverse = 1. / (1. + pole.b);
    let dispersion = PreparedDispersion {
        indices: vec![0],
        offsets: vec![0, 1],
        a: vec![pole.a],
        b: vec![pole.b],
        inverse_denominator: vec![inverse],
    };
    let widths = vec![1.; 6];
    let sh = vec![0.; nh];
    let ie = vec![1.; ne];
    let mut ca = vec![1.; ne];
    let mut cb = vec![dt; ne];
    ca[0] = (1. - pole.b) * inverse;
    cb[0] = dt * inverse;
    let profiles: Vec<f64> = (0..layout.profile_rows())
        .flat_map(|_| [1., 0., 1.])
        .collect();
    let pec = vec![0; ne];
    let pulse = [0.3, 0.7, -0.2, 0.0, 0.1, 0.0, 0.0, 0.0];
    let frequencies = [1.];
    let config = executor::Config {
        layout,
        coefficients: Coefficients {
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
        resistance,
        indices: &[0],
        g: &[1.],
        observer: None,
    };
    let mut expected = Vec::new();
    let (mut e, mut p) = (0., 0.);
    for source in pulse {
        // Simultaneously eliminate Pnew and midpoint resistor current from
        // Ampere and Debye; independent of the executor's staged algorithm.
        let next = ((1. - pole.b - dt / (2. * resistance)) * e
            + (1. - pole.a) * p
            + dt * source / resistance)
            / (1. + pole.b + dt / (2. * resistance));
        p = pole.a * p + pole.b * (next + e);
        e = next;
        expected.push(e);
    }
    let mut solver = executor::Direct::with_physics_and_dispersion(
        config,
        executor::Physics::default(),
        Some(&dispersion),
        usize::MAX,
    )
    .unwrap();
    for &value in &expected {
        solver.advance(1, || false).unwrap();
        assert!((solver.state().e[0] - value).abs() < 1e-14);
    }
    let final64 = solver.state().e.clone();
    solver.reset();
    solver.advance(pulse.len(), || false).unwrap();
    assert_eq!(final64, solver.state().e);

    let widths32: Vec<f32> = widths.iter().map(|&v| v as f32).collect();
    let sh32: Vec<f32> = sh.iter().map(|&v| v as f32).collect();
    let ie32: Vec<f32> = ie.iter().map(|&v| v as f32).collect();
    let ca32: Vec<f32> = ca.iter().map(|&v| v as f32).collect();
    let cb32: Vec<f32> = cb.iter().map(|&v| v as f32).collect();
    let profiles32: Vec<f32> = profiles.iter().map(|&v| v as f32).collect();
    let config32 = direct::Config {
        layout,
        coefficients: YeeCoefficients {
            widths: &widths32,
            sh: &sh32,
            ie: &ie32,
            ca: &ca32,
            cb: &cb32,
            profiles: &profiles32,
            pec: &pec,
        },
        dt,
        pulse: &pulse,
        frequencies: &frequencies,
        resistance,
        port: direct::Port::RankOne {
            indices: &[0],
            g: &[1.],
        },
        copper: None,
        observer: None,
        surface: None,
        lumped_elements: &[],
        packed_cpml: false,
    };
    let mut solver32 =
        direct::OwnedDirect::new_with_dispersion(config32, &dispersion, Threads::exact(1).unwrap())
            .unwrap();
    assert_eq!(
        solver32.owned_bytes(),
        direct::OwnedDirect::estimate_bytes_with_dispersion(&config32, &dispersion).unwrap()
    );
    for &value in &expected {
        solver32.advance(1).unwrap();
        assert!((f64::from(solver32.state().e[0]) - value).abs() < 1e-7);
    }
    assert!(solver32.is_finite());
    let final32 = solver32.state().e.clone();
    solver32
        .update_with_dispersion(config32, Some(&dispersion))
        .unwrap();
    solver32.advance(pulse.len()).unwrap();
    assert_eq!(final32, solver32.state().e);
    assert!(solver32.update(config32).is_err());

    let mut invalid = dispersion.clone();
    invalid.indices[0] = ne;
    assert!(direct::Direct::with_dispersion(config32, &invalid, Threads::Auto).is_err());
    assert!(
        executor::Direct::with_physics_and_dispersion(
            config,
            executor::Physics::default(),
            Some(&invalid),
            usize::MAX
        )
        .is_err()
    );
    let mut absorber = profiles32.clone();
    absorber[3 * layout.profile_row(0, 0, true)] = 0.9;
    let mut absorber_config = config32;
    absorber_config.coefficients.profiles = &absorber;
    assert!(direct::Direct::with_dispersion(absorber_config, &dispersion, Threads::Auto).is_ok());

    // A separately admitted interior element is still not qualified together
    // with ADE, even when their edge supports do not intersect. Allocation
    // estimates and resident updates must enforce the same refusal.
    let coefficient = metaclaw_harp::lumped::Coefficients::new(
        metaclaw_harp::lumped::Topology::Series, Some(2.), None, None, dt,
    ).unwrap();
    let elements32 = [metaclaw_harp::lumped_scene::PreparedElement::from_pattern(
        "load", vec![1], vec![1.], coefficient, &[f64::from(cb32[1])],
    ).unwrap()];
    let mut with_element32 = config32;
    with_element32.lumped_elements = &elements32;
    assert!(direct::Direct::new(with_element32).is_ok());
    let empty = PreparedDispersion {
        indices: vec![], offsets: vec![0], a: vec![], b: vec![], inverse_denominator: vec![],
    };
    assert!(direct::Direct::with_dispersion(with_element32, &empty, Threads::Auto).is_ok());
    assert!(matches!(
        direct::Direct::with_dispersion(with_element32, &dispersion, Threads::Auto),
        Err(Error::UnsupportedCombination)
    ));
    assert!(matches!(
        direct::OwnedDirect::new_with_dispersion(with_element32, &dispersion, Threads::Auto),
        Err(Error::UnsupportedCombination)
    ));
    assert_eq!(
        direct::OwnedDirect::estimate_bytes_with_dispersion(&with_element32, &dispersion),
        Err(Error::UnsupportedCombination)
    );
    assert_eq!(
        solver32.update_with_dispersion(with_element32, Some(&dispersion)),
        Err(Error::UnsupportedCombination)
    );
    assert_eq!(solver32.update(with_element32), Err(Error::UnsupportedCombination));
    let mut element_solver = direct::OwnedDirect::new(with_element32, Threads::Auto).unwrap();
    assert_eq!(
        element_solver.update_with_dispersion(with_element32, Some(&dispersion)),
        Err(Error::UnsupportedCombination)
    );
    let elements64 = [metaclaw_harp::lumped_scene::PreparedElement::from_pattern(
        "load", vec![1], vec![1.], coefficient, &[cb[1]],
    ).unwrap()];
    let physics64 = executor::Physics {
        lumped_elements: &elements64,
        ..executor::Physics::default()
    };
    assert!(executor::Direct::with_physics(config, physics64, usize::MAX).is_ok());
    assert!(executor::Direct::with_physics_and_dispersion(config, physics64, Some(&empty), usize::MAX).is_ok());
    assert!(matches!(
        executor::Direct::with_physics_and_dispersion(config, physics64, Some(&dispersion), usize::MAX),
        Err(Error::UnsupportedCombination)
    ));
}
