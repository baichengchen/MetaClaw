use metaclaw_circuit::coupling::poles::*;
use metaclaw_circuit::{
    DaeModel,
    coupling::{CoupledModel, TerminalPair},
    network::{Element, Network},
};
use metaclaw_circuit::{
    Error,
    coupling::{Binding, extraction::*, fit::*, foster::*},
    hb::Fourier,
};
use num_complex::Complex64;
fn coverage() -> Coverage {
    Coverage {
        minimum_hz: 0.,
        maximum_hz: 1e10,
        dc_valid: true,
    }
}
fn binding() -> Binding {
    Binding {
        geometry_id: "coupling-physical-algebra-fixture-v1".into(),
        extraction_id: "independent-closed-form-v1".into(),
        circuit_id: "coupling-test-v1".into(),
        port_names: vec!["P1".into(), "P2".into()],
        reference_planes: vec!["ends1".into(), "ends2".into()],
        reference_ohms: vec![50., 50.],
        wave_convention: "power-rms:+jwt".into(),
    }
}
fn provenance() -> Provenance {
    Provenance {
        source_kind: SourceKind::AnalyticalReference,
        native_run_id: None,
        geometry_artifact: "explicit-analytic-fixture".into(),
        network_artifact: "independent-formulas".into(),
        material_ids: vec!["ideal-constant-RLC".into()],
        limitations: vec!["No physical-layout or foundry qualification".into()],
    }
}
#[test]
fn exact_series_rl_and_rlc_are_causal_passive_full_harmonic_models() {
    let rl = series_rl(50., 1e-9, &coverage()).unwrap();
    let rlc = series_rlc(50., 1e-9, 1e-12, &coverage()).unwrap();
    assert_eq!(rlc.admittance(0.).unwrap()[0], Complex64::default());
    for f in [0., 1e6, 1e8, 1e9, 2e9, 7e9] {
        let s = Complex64::new(0., std::f64::consts::TAU * f);
        let exact = 1. / (50. + s * 1e-9);
        assert!((rl.admittance(f).unwrap()[0] - exact).norm() / exact.norm() < 1e-12);
        if f > 0. {
            let exact = 1. / (50. + s * 1e-9 + 1. / (s * 1e-12));
            assert!((rlc.admittance(f).unwrap()[0] - exact).norm() / exact.norm() < 1e-12);
        }
    }
    assert!(series_rlc(-1., 1., 1., &coverage()).is_err());
    assert!(series_rl(1., 0., &coverage()).is_err());
}
#[test]
fn mutual_psd_modes_preserve_every_port_and_have_storage_proof() {
    let h = vec![0.02, -0.01, -0.01, 0.03];
    let term = FosterTerm {
        basis: FosterBasis::Resonance {
            frequency_rad_s: std::f64::consts::TAU * 1e6,
            damping_rad_s: std::f64::consts::TAU * 2e4,
        },
        coefficient_s: h.clone(),
    };
    let m = synthesize_foster(2, std::slice::from_ref(&term), &coverage()).unwrap();
    m.validate().unwrap();
    for f in [1., 1e4, 9.99e5, 1e6, 2e6] {
        let actual = m.admittance(f).unwrap();
        let b = term.basis.value(f).unwrap();
        for (a, &h) in actual.iter().zip(&h) {
            assert!((*a - b * h).norm() < 1e-11 * (b * h).norm().max(1e-20));
        }
    }
    let mut wrong = term.clone();
    wrong.coefficient_s[0] = -0.01;
    assert!(synthesize_foster(2, &[wrong], &coverage()).is_err());
    let mut wrong = term;
    wrong.coefficient_s[1] = 0.;
    assert!(synthesize_foster(2, &[wrong], &coverage()).is_err());
}
fn independent_data() -> ExtractionSamples {
    let tau = std::f64::consts::TAU;
    let mut frequencies = vec![0.];
    frequencies.extend((0..63).map(|i| 10f64.powf(1. + 3. * i as f64 / 62.)));
    let g = [0.01, -0.002, -0.002, 0.015];
    let cap = [0.004, -0.001, -0.001, 0.006];
    let rl = [0.02, 0.003, 0.003, 0.01];
    let rlc = [0.01, -0.006, -0.006, 0.02];
    let samples = frequencies
        .iter()
        .map(|&f| {
            let s = Complex64::new(0., tau * f);
            let y = (0..4)
                .map(|i| {
                    Fourier::from(
                        g[i] + (s / (tau * 1000.)) * cap[i]
                            + (tau * 500.) / (s + tau * 500.) * rl[i]
                            + (2. * tau * 100. * s)
                                / (s * s + 2. * tau * 100. * s + (tau * 2000.).powi(2))
                                * rlc[i],
                    )
                })
                .collect();
            AdmittanceSample {
                frequency_hz: f,
                admittance_s: y,
            }
        })
        .collect();
    ExtractionSamples {
        binding: binding(),
        provenance: provenance(),
        samples,
    }
}
fn controls(data: &ExtractionSamples) -> FitControls {
    let t = std::f64::consts::TAU;
    FitControls {
        basis: vec![
            FosterBasis::Conductance,
            FosterBasis::Capacitance {
                reference_rad_s: t * 1000.,
            },
            FosterBasis::Relaxation {
                pole_rad_s: t * 500.,
            },
            FosterBasis::Resonance {
                frequency_rad_s: t * 2000.,
                damping_rad_s: t * 100.,
            },
        ],
        training_indices: (0..data.samples.len()).filter(|i| i % 3 != 1).collect(),
        withheld_indices: (0..data.samples.len()).filter(|i| i % 3 == 1).collect(),
        maximum_iterations: 16384,
        coefficient_relative_tolerance: 1e-11,
        maximum_training_relative_error: 1e-6,
        maximum_withheld_relative_error: 1e-6,
        maximum_absolute_error_s: 1e-6,
        reciprocal_absolute_tolerance_s: 1e-12,
        plan_identity: "coupling-closure-plan-20261105-v1".into(),
    }
}
#[test]
fn constrained_fit_matches_independent_mutual_network_and_unseen_frequencies() {
    let data = independent_data();
    let report = fit_passive(&data, &controls(&data)).unwrap();
    assert!(
        report.accepted,
        "train={:?} holdout={:?}",
        report.training, report.withheld
    );
    assert!(!report.physical_qualified);
    assert!(report.model.dc_valid);
    report.model.validate().unwrap();
    let mut no_dc = data.clone();
    no_dc.samples.remove(0);
    let report = fit_passive(&no_dc, &controls(&no_dc)).unwrap();
    assert!(!report.model.dc_valid);
    assert!(report.model.admit_frequencies(&[0.]).is_err());
    assert!(report.model.admit_frequencies(&[10001.]).is_err());
}
#[test]
fn fit_refuses_leaked_holdout_nonreciprocity_and_retains_failed_gate() {
    let data = independent_data();
    let mut c = controls(&data);
    c.withheld_indices[0] = c.training_indices[0];
    assert!(fit_passive(&data, &c).is_err());
    let mut wrong = data.clone();
    wrong.samples[0].admittance_s[1].re += 0.01;
    assert!(matches!(
        fit_passive(&wrong, &controls(&wrong)),
        Err(Error::Unsupported(_))
    ));
    let mut c = controls(&data);
    c.basis = vec![FosterBasis::Conductance];
    let report = fit_passive(&data, &c).unwrap();
    assert!(!report.accepted);
    assert!(report.failure.is_some());
    assert!(!report.physical_qualified);
}
#[test]
fn touchstone_order_references_and_formats_are_explicit() {
    let text = "# Hz S RI R 50\n1 0.1 0. 0.2 0. 0.3 0. 0.1 0.\n2 0.1 0. 0.2 0. 0.3 0. 0.1 0.\n3 0.1 0. 0.2 0. 0.3 0. 0.1 0.\n";
    let parsed = parse_touchstone_2port(text, binding(), provenance()).unwrap();
    let expected = metaclaw_circuit::coupling::scattering_to_admittance(
        &[
            Complex64::new(0.1, 0.),
            Complex64::new(0.3, 0.),
            Complex64::new(0.2, 0.),
            Complex64::new(0.1, 0.),
        ],
        &[50., 50.],
    )
    .unwrap();
    for (a, b) in parsed.samples[0].admittance_s.iter().zip(expected) {
        assert!((Complex64::from(*a) - b).norm() < 1e-14);
    }
    for format in ["MA", "DB"] {
        let magnitude = if format == "MA" { "0.1" } else { "-20" };
        let off = if format == "MA" { "0" } else { "-400" };
        let text = format!(
            "# GHz S {format} R 50\n1 {magnitude} 0 {off} 0 {off} 0 {magnitude} 0\n2 {magnitude} 0 {off} 0 {off} 0 {magnitude} 0\n3 {magnitude} 0 {off} 0 {off} 0 {magnitude} 0\n"
        );
        assert!(parse_touchstone_2port(&text, binding(), provenance()).is_ok());
    }
    assert!(
        parse_touchstone_2port(&text.replace("R 50", "R 75"), binding(), provenance()).is_err()
    );
    assert!(
        parse_touchstone_2port(
            &text.replace("# Hz S RI R 50", "[Version] 2.0"),
            binding(),
            provenance()
        )
        .is_err()
    );
    assert!(
        parse_touchstone_2port(&text.replace("0.1", "1e-999"), binding(), provenance()).is_err()
    );
}

#[test]
fn rms_power_and_all_envelope_sidebands_are_not_guessed_from_carriers() {
    let block = series_rl(50., 1e-9, &coverage()).unwrap();
    let voltage = Complex64::new(1., 0.5);
    let result = block.port_power(1e9, &[voltage]).unwrap();
    let omega = std::f64::consts::TAU * 1e9;
    let expected = voltage.norm_sqr() * 50. / (50f64.powi(2) + (omega * 1e-9).powi(2));
    assert!((result.entering_w - expected).abs() < 1e-12);
    let network = Network {
        node_count: 1,
        elements: vec![Element::Resistor {
            positive: Some(0),
            negative: None,
            ohms: 50.,
        }],
    };
    let mut bound = binding();
    bound.port_names.truncate(1);
    bound.reference_planes.truncate(1);
    bound.reference_ohms.truncate(1);
    let narrow = series_rl(
        50.,
        1e-9,
        &Coverage {
            minimum_hz: 1e6,
            maximum_hz: 2e6,
            dc_valid: true,
        },
    )
    .unwrap();
    let coupled = CoupledModel::new(
        network,
        narrow,
        vec![TerminalPair {
            positive: 0,
            negative: None,
        }],
        bound,
        &[0., 1.5e6],
    )
    .unwrap();
    assert!(coupled.admit_envelope().is_err());
    assert!(coupled.admit_time_domain().is_err());
    assert!(coupled.admit_envelope_band(&[1.5e6], &[0., 1e5]).is_ok());
    // Lower sideband is missing although the carrier and upper sideband fit.
    assert!(coupled.admit_envelope_band(&[1.1e6], &[2e5]).is_err());
    // DC exists, but modulation around DC is not covered by an RF-only band.
    assert!(coupled.admit_envelope_band(&[0., 1.5e6], &[1e5]).is_err());
}

#[test]
fn training_only_pole_identification_recovers_independent_resonant_network() {
    let tau = std::f64::consts::TAU;
    let mut bind = binding();
    bind.port_names.truncate(1);
    bind.reference_planes.truncate(1);
    bind.reference_ohms.truncate(1);
    let samples = (0..121)
        .map(|i| {
            let f = if i == 0 {
                0.
            } else {
                10f64.powf(1. + 3. * (i - 1) as f64 / 119.)
            };
            let s = Complex64::new(0., tau * f);
            let y = 0.01
                + s * 1e-7
                + (2. * tau * 50. * s) / (s * s + 2. * tau * 50. * s + (tau * 1000.).powi(2))
                    * 0.04
                + (2. * tau * 200. * s) / (s * s + 2. * tau * 200. * s + (tau * 4000.).powi(2))
                    * 0.02;
            AdmittanceSample {
                frequency_hz: f,
                admittance_s: vec![Fourier::from(y)],
            }
        })
        .collect();
    let data = ExtractionSamples {
        binding: bind,
        provenance: provenance(),
        samples,
    };
    let training = (0..data.samples.len())
        .filter(|i| i % 3 != 1)
        .collect::<Vec<_>>();
    let options = PoleControls {
        complex_pairs: 2,
        iterations: 6,
        initial_minimum_hz: 200.,
        initial_maximum_hz: 6000.,
        initial_damping_ratio: 0.02,
        frequency_scale_hz: 2000.,
        minimum_decay_rad_s: 1e-6,
        svd_relative_tolerance: 1e-12,
        plan_identity: "coupling-pole-plan-02-analytic".into(),
    };
    let poles = identify_foster_basis(&data, &training, &options).unwrap();
    let mut frequencies = poles
        .basis
        .iter()
        .filter_map(|b| {
            if let FosterBasis::Resonance {
                frequency_rad_s, ..
            } = b
            {
                Some(frequency_rad_s / tau)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    frequencies.sort_by(f64::total_cmp);
    assert_eq!(frequencies.len(), 2);
    assert!((frequencies[0] / 1000. - 1.).abs() < 1e-6);
    assert!((frequencies[1] / 4000. - 1.).abs() < 1e-6);
    let mut fit = controls(&data);
    fit.basis = poles.basis.clone();
    let result = fit_passive(&data, &fit).unwrap();
    assert!(
        result.accepted,
        "{:?}/{:?}",
        result.training, result.withheld
    );
    // Changing only held-out amplitudes cannot affect identified poles.
    let mut altered = data.clone();
    for (i, p) in altered.samples.iter_mut().enumerate() {
        if i % 3 == 1 {
            p.admittance_s[0].re += 10.;
        }
    }
    let independent = identify_foster_basis(&altered, &training, &options).unwrap();
    assert_eq!(
        serde_json::to_string(&poles.basis).unwrap(),
        serde_json::to_string(&independent.basis).unwrap()
    );
}

#[test]
fn passive_equilibrium_noise_retains_cross_terms_and_exact_two_sided_fdt() {
    use metaclaw_circuit::coupling::PassiveStateSpace;
    let m = PassiveStateSpace {
        ports: 1,
        states: 1,
        a: vec![-3.],
        b: vec![0.5],
        c: vec![1.5],
        d: vec![2.],
        e: vec![0.],
        storage: vec![2.],
        state_units: vec!["explicit_fixture_state".into()],
        minimum_hz: 0.,
        maximum_hz: 1e4,
        dc_valid: true,
    };
    m.validate().unwrap();
    let network = Network {
        node_count: 1,
        elements: vec![Element::Resistor {
            positive: Some(0),
            negative: None,
            ohms: 50.,
        }],
    };
    let mut bind = binding();
    bind.port_names.truncate(1);
    bind.reference_planes.truncate(1);
    bind.reference_ohms.truncate(1);
    let coupled = CoupledModel::new(
        network,
        m.clone(),
        vec![TerminalPair {
            positive: 0,
            negative: None,
        }],
        bind,
        &[0., 100.],
    )
    .unwrap();
    let temperature = 300.;
    let kt = 1.380649e-23 * temperature;
    let q = coupled
        .equilibrium_noise_covariance_rhs_two_sided(temperature)
        .unwrap();
    assert!((q[0] / kt - 4.).abs() < 1e-12);
    assert!((q[3] / kt - 3.).abs() < 1e-12);
    assert!((q[1] / kt - 0.25).abs() < 1e-12);
    assert_eq!(q[1], q[2]);
    struct DeviceNoise;
    impl metaclaw_circuit::periodic::NoiseModel for DeviceNoise {
        fn channel_names(&self) -> Vec<String> {
            vec!["explicit_thermal_current_A".into()]
        }
        fn stationary_covariance(&self, _: f64) -> metaclaw_circuit::Result<Vec<Vec<Complex64>>> {
            Ok(vec![vec![Complex64::new(1e-24, 0.)]])
        }
        fn coupling(
            &self,
            _: f64,
            state: &[f64],
            frequency: f64,
        ) -> metaclaw_circuit::Result<Vec<Vec<Complex64>>> {
            assert_eq!(state.len(), 1);
            Ok(vec![vec![Complex64::new(2., frequency * 0.01)]])
        }
    }
    use metaclaw_circuit::periodic::NoiseModel;
    let inner_noise = DeviceNoise;
    let noise = coupled.noise(&inner_noise, temperature).unwrap();
    let covariance = noise.stationary_covariance(100.).unwrap();
    assert_eq!(covariance.len(), 3);
    assert_eq!(covariance[0][0], Complex64::new(1e-24, 0.));
    assert_eq!(covariance[1][2], Complex64::new(q[1], 0.));
    let positive = noise.coupling(0., &[0., 0.], 100.).unwrap();
    let negative = noise.coupling(0., &[0., 0.], -100.).unwrap();
    assert_eq!(positive[0][0].conj(), negative[0][0]);
    assert_eq!(positive[0][1], Complex64::new(1., 0.));
    assert_eq!(positive[1][2], Complex64::new(1., 0.));
    assert!(noise.stationary_covariance(1e5).is_err());
    for f in [0., 1., 10., 100.] {
        let h = -Complex64::new(1.5, 0.) / Complex64::new(3., std::f64::consts::TAU * f);
        let reduced = q[0] + h.norm_sqr() * q[3] + 2. * h.re * q[1];
        let expected = 2. * kt * m.admittance(f).unwrap()[0].re;
        assert!((reduced / expected - 1.).abs() < 1e-11);
    }
    assert!(
        coupled
            .equilibrium_noise_covariance_rhs_two_sided(0.)
            .is_err()
    );
    assert!(
        coupled
            .equilibrium_noise_covariance_rhs_two_sided(f64::NAN)
            .is_err()
    );
}

#[test]
fn charging_branch_is_exact_series_rc_with_correlated_thermal_cancellation() {
    use metaclaw_circuit::coupling::foster::series_rc;
    let block = series_rc(
        50.,
        1e-9,
        &Coverage {
            minimum_hz: 0.,
            maximum_hz: 1e10,
            dc_valid: true,
        },
    )
    .unwrap();
    let core = Network {
        node_count: 1,
        elements: vec![Element::Resistor {
            positive: Some(0),
            negative: None,
            ohms: 50.,
        }],
    };
    let mut bind = binding();
    bind.port_names.truncate(1);
    bind.reference_planes.truncate(1);
    bind.reference_ohms.truncate(1);
    let model = CoupledModel::new(
        core,
        block.clone(),
        vec![TerminalPair {
            positive: 0,
            negative: None,
        }],
        bind,
        &[0., 1e9],
    )
    .unwrap();
    let q = model
        .equilibrium_noise_covariance_rhs_two_sided(300.)
        .unwrap();
    assert!(q[1] < 0. && q[1] == q[2]);
    let kt = 1.380649e-23 * 300.;
    let p = 1. / (50. * 1e-9);
    let gain = (p / 50_f64).sqrt();
    for f in [0., 1e6, 1e8, 1e9] {
        let s = Complex64::new(0., std::f64::consts::TAU * f);
        let expected = if f == 0. {
            Complex64::new(0., 0.)
        } else {
            1. / (50. + 1. / (s * 1e-9))
        };
        let actual = block.admittance(f).unwrap()[0];
        assert!((actual - expected).norm() <= 1e-12);
        let state_gain = gain / (s + p);
        let reduced = q[0] + state_gain.norm_sqr() * q[3] + 2. * state_gain.re * q[1];
        assert!((reduced - 2. * kt * expected.re).abs() <= kt * 1e-12);
    }
}

#[test]
fn explicit_noise_channel_budget_keeps_every_positive_loss_mode() {
    use metaclaw_circuit::periodic::{NetworkNoise, NoiseModel};
    let network = Network {
        node_count: 1,
        elements: vec![Element::Resistor {
            positive: Some(0),
            negative: None,
            ohms: 50.,
        }],
    };
    let original = NetworkNoise::new(&network, 300.).unwrap();
    let terms: Vec<_> = (0..64)
        .map(|i| FosterTerm {
            basis: FosterBasis::Relaxation {
                pole_rad_s: 1e6 * (i + 1) as f64,
            },
            coefficient_s: vec![0.001],
        })
        .collect();
    let block = synthesize_foster(1, &terms, &coverage()).unwrap();
    let mut binding = binding();
    binding.port_names.truncate(1);
    binding.reference_planes.truncate(1);
    binding.reference_ohms.truncate(1);
    let coupled = CoupledModel::new(
        network.clone(),
        block,
        vec![TerminalPair {
            positive: 0,
            negative: None,
        }],
        binding,
        &[0., 1e9],
    )
    .unwrap();
    assert!(matches!(coupled.noise(&original, 300.), Err(Error::Budget)));
    assert!(
        coupled
            .noise_with_channel_limit(&original, 300., 0)
            .is_err()
    );
    assert!(
        coupled
            .noise_with_channel_limit(&original, 300., 129)
            .is_err()
    );
    let noise = coupled
        .noise_with_channel_limit(&original, 300., 128)
        .unwrap();
    assert_eq!(noise.channel_names().len(), 65);
    let covariance = noise.stationary_covariance(1e9).unwrap();
    assert!(
        covariance
            .iter()
            .enumerate()
            .all(|(i, row)| row.len() == 65 && row[i].re > 0.)
    );
    assert_eq!(noise.stationary_covariance(-1e9).unwrap(), covariance);
    assert!(noise.stationary_covariance(11e9).is_err());
    assert!(coupled.admit_time_domain().is_err());
}
