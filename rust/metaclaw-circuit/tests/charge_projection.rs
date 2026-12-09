//! Independent identities for charge centering and analytic linear separation.
use metaclaw_circuit::{
    hb::{self, *},
    network::{Element, Network},
};
use num_complex::Complex64;
#[test]
fn adding_a_large_linear_storage_preserves_tiny_nonlinear_harmonics() {
    let diode = Element::Diode {
        positive: Some(0),
        negative: None,
        saturation_a: 1e-12,
        ideality: 1.,
        temperature_k: 300.,
        junction_farads: 1e-12,
        transit_s: 1e-9,
        admitted_voltage_v: [-1., 1.],
    };
    let alone = Network {
        node_count: 1,
        elements: vec![diode.clone()],
    };
    let combined = Network {
        node_count: 1,
        elements: vec![
            diode,
            Element::Capacitor {
                positive: Some(0),
                negative: None,
                farads: 0.001,
            },
        ],
    };
    let limits = AcceleratedLimits::default();
    let lattice = Lattice::new_accelerated(vec![2e9], vec![7], 4, &limits).unwrap();
    let mut state = Spectrum::zeros_accelerated(1, &lattice, &limits).unwrap();
    state
        .set_accelerated(&lattice, &limits, 0, &[0], Fourier { re: 0.6, im: 0. })
        .unwrap();
    state
        .set_accelerated(
            &lattice,
            &limits,
            0,
            &[1],
            Fourier {
                re: 0.01,
                im: 0.002,
            },
        )
        .unwrap();
    for transform in [TransformBackend::Fft, TransformBackend::DirectDft] {
        let (small, _) =
            hb::project_accelerated(&alone, &lattice, &state, transform, &limits).unwrap();
        let (large, _) =
            hb::project_accelerated(&combined, &lattice, &state, transform, &limits).unwrap();
        for k in 2..=7 {
            let a = Complex64::from(small.get_accelerated(&lattice, &limits, 0, &[k]).unwrap());
            let b = Complex64::from(large.get_accelerated(&lattice, &limits, 0, &[k]).unwrap());
            assert!(a.norm() > 1e-19);
            assert!((a - b).norm() < 1e-25, "harmonic{k}: {a} vs {b}");
        }
    }
}
#[test]
fn microscopic_rf_charge_on_large_bias_matches_exact_linear_fourier_without_spurious_harmonics() {
    let network = Network {
        node_count: 2,
        elements: vec![
            Element::Capacitor {
                positive: Some(0),
                negative: Some(1),
                farads: 1e-3,
            },
            Element::Capacitor {
                positive: Some(1),
                negative: None,
                farads: 2e-3,
            },
        ],
    };
    let limits = AcceleratedLimits::default();
    let lattice = Lattice::new_accelerated(vec![2e9], vec![19], 4, &limits).unwrap();
    let mut state = Spectrum::zeros_accelerated(2, &lattice, &limits).unwrap();
    state
        .set_accelerated(&lattice, &limits, 0, &[0], Fourier { re: 1.4, im: 0. })
        .unwrap();
    state
        .set_accelerated(&lattice, &limits, 1, &[0], Fourier { re: 1.16, im: 0. })
        .unwrap();
    state
        .set_accelerated(
            &lattice,
            &limits,
            0,
            &[1],
            Fourier {
                re: 1e-11,
                im: 2e-12,
            },
        )
        .unwrap();
    state
        .set_accelerated(
            &lattice,
            &limits,
            1,
            &[1],
            Fourier {
                re: -2e-12,
                im: 1e-12,
            },
        )
        .unwrap();
    state
        .set_accelerated(
            &lattice,
            &limits,
            0,
            &[7],
            Fourier {
                re: 3e-14,
                im: -4e-14,
            },
        )
        .unwrap();
    for transform in [TransformBackend::Fft, TransformBackend::DirectDft] {
        let (charge, _) =
            hb::project_accelerated(&network, &lattice, &state, transform, &limits).unwrap();
        for k in 0..=19 {
            let x = Complex64::from(state.get_accelerated(&lattice, &limits, 0, &[k]).unwrap());
            let y = Complex64::from(state.get_accelerated(&lattice, &limits, 1, &[k]).unwrap());
            for (row, expected) in [(0, 1e-3 * (x - y)), (1, 1e-3 * (y - x) + 2e-3 * y)] {
                let actual = Complex64::from(
                    charge
                        .get_accelerated(&lattice, &limits, row, &[k])
                        .unwrap(),
                );
                let bound = if k == 0 { 1e-17 } else { 1e-28 };
                assert!(
                    (actual - expected).norm() < bound,
                    "{transform:?} row{row} harmonic{k}: {actual} != {expected}"
                );
            }
        }
    }
}
#[test]
fn nonlinear_charge_keeps_dc_and_cubic_mixing_when_linear_part_is_separated() {
    struct Charge;
    impl metaclaw_circuit::DaeModel for Charge {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> metaclaw_circuit::Result<()> {
            q[0] = 2. * x[0] + 3. * x[0].powi(3);
            Ok(())
        }
        fn current(&self, _: &[f64], f: &mut [f64]) -> metaclaw_circuit::Result<()> {
            f[0] = 0.;
            Ok(())
        }
        fn analytic_jacobian(
            &self,
            x: &[f64],
        ) -> metaclaw_circuit::Result<Option<metaclaw_circuit::JacobianEntries>> {
            Ok(Some(metaclaw_circuit::JacobianEntries {
                dimension: 1,
                charge: vec![(0, 0, 2. + 9. * x[0] * x[0])],
                current: vec![],
            }))
        }
    }
    let lattice = Lattice::new(vec![1.], vec![3], 3).unwrap();
    let mut state = Spectrum::zeros(1, &lattice).unwrap();
    state
        .set(&lattice, 0, &[0], Fourier { re: 0.7, im: 0. })
        .unwrap();
    state
        .set(&lattice, 0, &[1], Fourier { re: 0.1, im: 0. })
        .unwrap();
    let a = 0.7;
    let b = 0.2;
    // (a+b cos)^3: DC a^3+3ab^2/2; cosine coefficients
    // 3a^2b+3b^3/4, 3ab^2/2, b^3/4. Fourier pairs halve cos.
    let expected = [
        2. * a + 3. * (a * a * a + 1.5 * a * b * b),
        (2. * b + 3. * (3. * a * a * b + 0.75 * b * b * b)) / 2.,
        3. * 1.5 * a * b * b / 2.,
        3. * b * b * b / 8.,
    ];
    for transform in [TransformBackend::Fft, TransformBackend::DirectDft] {
        let (charge, _) = hb::project_accelerated(
            &Charge,
            &lattice,
            &state,
            transform,
            &AcceleratedLimits::default(),
        )
        .unwrap();
        for (k, expected) in expected.into_iter().enumerate() {
            let actual = charge.get(&lattice, 0, &[k as i32]).unwrap();
            assert!((actual.re - expected).abs() < 1e-14 && actual.im.abs() < 1e-14);
        }
    }
    // The bounded dense reference must project the same original equations.
    let source = Spectrum::zeros(1, &lattice).unwrap();
    let residual = hb::residual(&Charge, &lattice, &source, &state).unwrap();
    assert!(residual.iter().all(|x| x.is_finite()));
}
