//! Primitive equation checks; these synthetic states are not device qualification.
use metaclaw_circuit::{
    devices::vbic::{
        AmplifierCircuit, BOLTZMANN, CHARGE, IhpRecipe, NOISE_CHANNELS, NOISE_SEMANTICS_ID,
        VbicNoise, VbicParameters,
    },
    network::Element,
    periodic::{NetworkNoise, NoiseModel},
};
use num_complex::Complex64 as C;

const LEGACY_NAMES: [&str; 15] = [
    "ibei-shot",
    "ibei-flicker",
    "ibex-shot",
    "ibex-flicker",
    "forward-transport-shot",
    "ibep-shot",
    "ibep-flicker",
    "rcx-thermal",
    "rci-thermal",
    "rbx-thermal",
    "rbi-thermal",
    "re-thermal",
    "rbp-thermal",
    "rs-thermal",
    "wrapper-substrate-thermal",
];
const PARASITIC: &str = "parasitic-transport-shot";

fn diagnostic(bx: f64, si: f64) -> (VbicParameters, [f64; 15], f64) {
    let mut p = IhpRecipe {
        self_heating: false,
        ..Default::default()
    }
    .resolve()
    .unwrap();
    p.isp = 1e-8;
    assert_eq!(p.wsp, 1.);
    let pins = [1.2, 0.85, 0., 0.];
    let mut x = [0.; 15];
    x[..4].copy_from_slice(&pins);
    x[4..].copy_from_slice(&p.initial_internal(pins));
    x[6] = bx;
    x[9] = 0.70;
    x[10] = si;
    x[13] = 0.;
    // Published parasitic transport law at nominal temperature, WSP=1.
    // These modest exponents do not reach either diode continuation.
    let vt = BOLTZMANN * 300.15 / CHARGE;
    let forward = p.isp * ((bx - x[9]) / (p.nfp * vt)).exp_m1();
    let reverse = p.isp * ((si - x[9]) / (p.nfp * vt)).exp_m1();
    let inverse_ikp = if p.ikp > 0. { 1. / p.ikp } else { 0. };
    let base_charge = (1. + (1. + 4. * forward * inverse_ikp).sqrt()) / 2.;
    let current = (forward - reverse) / base_charge;
    assert!(current.is_finite() && current.abs() > 1e-10);
    (p, x, current)
}

#[test]
fn parasitic_shot_psd_matches_original_law_for_both_current_signs() {
    for (bx, si, sign) in [(0.80, 0.66, 1.), (0.66, 0.80, -1.)] {
        let (p, x, current) = diagnostic(bx, si);
        assert!(current * sign > 0.);
        let evaluated = p.evaluate(&x, 300.15).unwrap();
        let primitive = evaluated.noise.iter().find(|p| p.name == PARASITIC).expect(
            "nonzero ISP requires an independent BX-to-SI parasitic transport shot process",
        );
        assert_eq!((primitive.positive, primitive.negative), (6, 10));
        assert_eq!(primitive.flicker_coefficient, 0.);
        let expected = 2. * CHARGE * current.abs();
        for frequency in [1e6, 2e9, 14e9] {
            let actual = primitive.one_sided_psd(frequency).unwrap();
            assert!((actual - expected).abs() <= 1e-13 * expected);
        }
    }
}

#[test]
fn append_only_independent_column_matches_stationary_psd_and_full_gram() {
    let (p, x, current) = diagnostic(0.80, 0.66);
    assert_eq!(&NOISE_CHANNELS[..15], &LEGACY_NAMES);
    assert_eq!(NOISE_CHANNELS.len(), 16);
    assert_eq!(NOISE_CHANNELS.last().copied(), Some(PARASITIC));
    assert_eq!(
        NOISE_SEMANTICS_ID,
        "metaclaw.vbic-independent-shot-flicker/3"
    );
    let noise = VbicNoise {
        parameters: &p,
        ambient_temperature_k: 300.15,
    };
    for frequency in [1e6, 2e9, 14e9] {
        let b = noise.injection(&x, frequency).unwrap();
        assert_eq!(b, noise.injection(&x, -frequency).unwrap());
        assert_eq!(noise.channel_names().len(), 16);
        let covariance = noise.stationary_covariance(frequency).unwrap();
        assert_eq!(covariance.len(), 16);
        for (i, row) in covariance.iter().enumerate() {
            assert_eq!(row.len(), 16);
            for (j, value) in row.iter().enumerate() {
                assert_eq!(*value, C::new(f64::from(i == j), 0.));
            }
        }
        let amplitude = (CHARGE * current.abs()).sqrt();
        for (i, row) in b.iter().enumerate() {
            let expected = if i == 6 {
                amplitude
            } else if i == 10 {
                -amplitude
            } else {
                0.
            };
            assert!((row[15].re - expected).abs() <= 1e-13 * amplitude);
            assert_eq!(row[15].im, 0.);
        }
        let evaluated = p.evaluate(&x, 300.15).unwrap();
        for (i, row) in b.iter().enumerate() {
            for (j, other) in b.iter().enumerate() {
                let actual: C = row.iter().zip(other).map(|(a, b)| a * b.conj()).sum();
                let expected = evaluated
                    .noise
                    .iter()
                    .map(|s| {
                        let incidence =
                            |at| f64::from(at == s.positive) - f64::from(at == s.negative);
                        incidence(i) * incidence(j) * s.one_sided_psd(frequency).unwrap() / 2.
                    })
                    .sum::<f64>();
                let scale = expected.abs().max(actual.norm()).max(f64::MIN_POSITIVE);
                assert!((actual - C::new(expected, 0.)).norm() <= 1e-13 * scale);
            }
        }
        assert!(b[13].iter().all(|v| *v == C::default()));
    }
}

#[test]
fn zero_isp_keeps_the_zero_primitive_and_channel_and_actual_network_roster_is_measured() {
    let (mut p, x, _) = diagnostic(0.80, 0.66);
    p.isp = 0.;
    let evaluated = p.evaluate(&x, 300.15).unwrap();
    let primitive = evaluated
        .noise
        .iter()
        .find(|p| p.name == PARASITIC)
        .unwrap();
    assert_eq!(primitive.one_sided_psd(2e9).unwrap(), 0.);
    let noise = VbicNoise {
        parameters: &p,
        ambient_temperature_k: 300.15,
    };
    assert_eq!(noise.channel_names(), NOISE_CHANNELS);
    assert!(
        noise
            .injection(&x, 2e9)
            .unwrap()
            .iter()
            .all(|row| row[15] == C::default())
    );
    let amp =
        AmplifierCircuit::ihp_emitter_degenerated(&IhpRecipe::default(), 1.16, 1.4, 100.).unwrap();
    let (mut network, _) = amp.network.with_added_nodes(1).unwrap();
    for node in [2, amp.network.node_count] {
        network.elements.push(Element::Resistor {
            positive: Some(node),
            negative: None,
            ohms: 50.,
        });
    }
    let passive_count = network
        .elements
        .iter()
        .filter(|e| match e {
            Element::Resistor { .. } => true,
            Element::Inductor { series_ohms, .. } => *series_ohms > 0.,
            _ => false,
        })
        .count();
    let actual = NetworkNoise::new(&network, 300.).unwrap().channel_names();
    assert_eq!(actual.len(), NOISE_CHANNELS.len() + passive_count);
    println!(
        "actual_device_process_channels={} actual_loaded_network_channels={} actual_passive_channels={}",
        noise.channel_names().len(),
        actual.len(),
        passive_count
    );
}
