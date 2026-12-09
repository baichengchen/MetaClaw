use metaclaw_circuit::{
    DaeModel, Result, hb,
    job::{
        self, Analysis, Coefficient, FourierGuessOrigin, FourierGuessProvenance,
        FourierGuessTarget, PhysicalFourierGuess,
    },
    network::{Element, Network},
};
use num_complex::Complex64 as Z;
use std::cell::Cell;
fn network() -> Network {
    Network {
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
    }
}
fn lattice(order: usize) -> hb::Lattice {
    hb::Lattice::new_accelerated(vec![1e6], vec![order], 4, &hb::AcceleratedLimits::default())
        .unwrap()
}
fn guess() -> PhysicalFourierGuess {
    let l = lattice(5);
    let mut s = hb::Spectrum::zeros_accelerated(1, &l, &hb::AcceleratedLimits::default()).unwrap();
    s.set_accelerated(
        &l,
        &hb::AcceleratedLimits::default(),
        0,
        &[0],
        hb::Fourier { re: 1., im: 0. },
    )
    .unwrap();
    let c = Z::new(0.00005, 0.) / Z::new(0.001, std::f64::consts::TAU * 1e6 * 1e-9);
    s.set_accelerated(
        &l,
        &hb::AcceleratedLimits::default(),
        0,
        &[1],
        hb::Fourier { re: c.re, im: c.im },
    )
    .unwrap();
    s.set_accelerated(
        &l,
        &hb::AcceleratedLimits::default(),
        0,
        &[5],
        hb::Fourier { re: 1e-5, im: 0. },
    )
    .unwrap();
    PhysicalFourierGuess {
        network: network(),
        state_scales: vec![2.],
        equation_scales: vec![0.01],
        dc_source: vec![0.001],
        lattice: l,
        physical_spectrum: s,
        provenance: FourierGuessProvenance {
            input_reference: "frozen-original-request".into(),
            output_reference: "frozen-unqualified-approximation".into(),
            report_index: 3,
            origin: FourierGuessOrigin::RefusedRefinementApproximation,
        },
    }
}
fn request(seed: Option<PhysicalFourierGuess>) -> job::Request {
    let options = hb::AcceleratedOptions {
        newton: metaclaw_circuit::numerics::NewtonOptions {
            absolute_tolerance: 1e-11,
            relative_tolerance: 0.,
            ..Default::default()
        },
        ..Default::default()
    };
    job::Request {
        schema: "metaclaw.circuit-request/1".into(),
        require_operating_limits: false,
        network: network(),
        state_scales: vec![2.],
        equation_scales: vec![0.01],
        em: None,
        analysis: Analysis::HbRefined {
            lattice: lattice(3),
            source: vec![
                Coefficient {
                    equation: 0,
                    mode: vec![0],
                    re: 0.001,
                    im: 0.,
                },
                Coefficient {
                    equation: 0,
                    mode: vec![1],
                    re: 0.00005,
                    im: 0.,
                },
            ],
            initial_physical_state: vec![0.],
            initial_fourier_guess: seed.map(Box::new),
            options,
            aft_tolerance: 1e-6,
            harmonic_tolerance: 1e-6,
            refinement_ladder: None,
            higher_orders: Some(vec![7]),
            require_model_limits: false,
            observations: vec![],
        },
    }
}
#[test]
fn analytic_rc_warm_cold_true_residual_and_default_json_compatibility() {
    let cold_request = request(None);
    let value = serde_json::to_value(&cold_request).unwrap();
    assert!(value["analysis"].get("initial_fourier_guess").is_none());
    let restored: job::Request = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(restored).unwrap(), value);
    let cold = job::execute(cold_request).unwrap();
    let warm = job::execute(request(Some(guess()))).unwrap();
    assert!(cold["result"].get("initial_fourier_guess").is_none());
    let e = &warm["result"]["initial_fourier_guess"];
    assert_eq!(e["initial_guess_only"], true);
    assert_eq!(e["qualification_claim"], false);
    assert!(e["discarded_scaled_norm"].as_f64().unwrap() > 0.);
    let a: hb::Spectrum =
        serde_json::from_value(cold["result"]["physical_state_spectrum"].clone()).unwrap();
    let b: hb::Spectrum =
        serde_json::from_value(warm["result"]["physical_state_spectrum"].clone()).unwrap();
    for (a, b) in a.coefficients.iter().zip(&b.coefficients) {
        let a = Z::from(*a);
        let b = Z::from(*b);
        assert!((a - b).norm() <= 1e-13 + 1e-10 * a.norm().max(b.norm()));
    }
    for report in warm["result"]["numerical"]["reports"].as_array().unwrap() {
        assert!(report["statistics"]["true_residual_norm"].as_f64().unwrap() <= 1e-11);
    }
    let l: hb::Lattice =
        serde_json::from_value(warm["result"]["numerical"]["lattice"].clone()).unwrap();
    let c = Z::from(
        b.get_accelerated(&l, &hb::AcceleratedLimits::default(), 0, &[1])
            .unwrap(),
    );
    let expected = Z::new(0.00005, 0.) / Z::new(0.001, std::f64::consts::TAU * 1e6 * 1e-9);
    assert!((c - expected).norm() < 1e-13);
}
struct Count {
    calls: Cell<usize>,
}
impl DaeModel for Count {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        Ok(())
    }
    fn current(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        Ok(())
    }
}
#[test]
fn bound_guess_rejects_bad_model_scales_carrier_conjugacy_and_provenance_before_qf() {
    let m = Count {
        calls: Cell::new(0),
    };
    let original = guess();
    let target = lattice(3);
    let limits = hb::AcceleratedLimits::default();
    for which in 0..8 {
        let mut g = original.clone();
        match which {
            0 => g.network.node_count = 2,
            1 => g.state_scales[0] = 3.,
            2 => g.equation_scales[0] = 0.02,
            3 => g.dc_source[0] = 0.002,
            4 => g.lattice.fundamentals_hz[0] = 2e6,
            5 => g.physical_spectrum.coefficients[0].im = 1.,
            6 => g.provenance.output_reference.clear(),
            7 => g.physical_spectrum.dimension = 2,
            _ => unreachable!(),
        };
        assert!(
            g.prepare(
                &m,
                FourierGuessTarget {
                    network: &network(),
                    state_scales: &[2.],
                    equation_scales: &[0.01],
                    dc_source: &[0.001]
                },
                &target,
                &limits
            )
            .is_err(),
            "badbinding{which}"
        );
        assert_eq!(m.calls.get(), 0);
    }
    let (s, e) = original
        .prepare(
            &m,
            FourierGuessTarget {
                network: &network(),
                state_scales: &[2.],
                equation_scales: &[0.01],
                dc_source: &[0.001],
            },
            &target,
            &limits,
        )
        .unwrap();
    assert_eq!(s.dimension, 1);
    assert!(e.discarded_scaled_norm > 0.);
    assert_eq!(m.calls.get(), 0);
}
#[test]
fn nonlinear_cubic_and_diffusion_charge_warm_cold_keep_all_cross_harmonics() {
    let mut cold_request = request(None);
    cold_request.network = Network {
        node_count: 1,
        elements: vec![
            Element::CubicResistor {
                positive: Some(0),
                negative: None,
                linear_s: 0.001,
                cubic_a_v3: 0.01,
            },
            Element::Diode {
                positive: Some(0),
                negative: None,
                saturation_a: 1e-9,
                ideality: 1.,
                temperature_k: 300.,
                junction_farads: 1e-10,
                transit_s: 1e-5,
                admitted_voltage_v: [-1., 0.5],
            },
        ],
    };
    if let Analysis::HbRefined {
        lattice,
        source,
        higher_orders,
        ..
    } = &mut cold_request.analysis
    {
        *lattice = super_lattice(7);
        source[0].re = 0.0001;
        source[1].re = 0.00001;
        *higher_orders = Some(vec![15]);
    }
    let cold = job::execute(cold_request.clone()).unwrap();
    let l: hb::Lattice =
        serde_json::from_value(cold["result"]["numerical"]["lattice"].clone()).unwrap();
    let scaled: hb::Spectrum =
        serde_json::from_value(cold["result"]["numerical"]["spectrum"].clone()).unwrap();
    let seed = PhysicalFourierGuess::from_scaled_report(
        FourierGuessTarget {
            network: &cold_request.network,
            state_scales: &cold_request.state_scales,
            equation_scales: &cold_request.equation_scales,
            dc_source: &[0.0001],
        },
        &l,
        &scaled,
        FourierGuessProvenance {
            input_reference: "manufactured-cold-request".into(),
            output_reference: "actual-cold-output".into(),
            report_index: 3,
            origin: FourierGuessOrigin::ConvergedSpectrum,
        },
        &hb::AcceleratedLimits::default(),
    )
    .unwrap();
    if let Analysis::HbRefined {
        initial_fourier_guess,
        ..
    } = &mut cold_request.analysis
    {
        *initial_fourier_guess = Some(Box::new(seed));
    }
    let warm = job::execute(cold_request).unwrap();
    let a: hb::Spectrum =
        serde_json::from_value(cold["result"]["physical_state_spectrum"].clone()).unwrap();
    let b: hb::Spectrum =
        serde_json::from_value(warm["result"]["physical_state_spectrum"].clone()).unwrap();
    for (a, b) in a.coefficients.iter().zip(&b.coefficients) {
        let a = Z::from(*a);
        let b = Z::from(*b);
        assert!((a - b).norm() <= 1e-11 + 1e-8 * a.norm().max(b.norm()));
    }
    assert!(
        Z::from(
            b.get_accelerated(&l, &hb::AcceleratedLimits::default(), 0, &[2])
                .unwrap()
        )
        .norm()
            > 1e-9
    );
    for report in warm["result"]["numerical"]["reports"].as_array().unwrap() {
        assert!(report["statistics"]["true_residual_norm"].as_f64().unwrap() <= 1e-11);
    }
}
fn super_lattice(order: usize) -> hb::Lattice {
    hb::Lattice::new_accelerated(vec![1e6], vec![order], 4, &hb::AcceleratedLimits::default())
        .unwrap()
}
