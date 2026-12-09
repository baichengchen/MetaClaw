//! Analytic source-clock checks for the opt-in WBF1 capture waveform.
use metaclaw_harp::{Error, prepare::ramped_cw_source};

#[test]
fn ramped_carrier_matches_analytic_half_step_values() {
    // t = 1/4, 3/4, 5/4, 7/4 periods. The first two samples are within
    // the one-period raised-cosine turn-on; the last two are full amplitude.
    let actual = ramped_cw_source(4, 0.5, 2., 1., 1.).unwrap();
    let expected = [1. - 0.5_f64.sqrt(), -1. - 0.5_f64.sqrt(), 2., -2.];
    for (sample, analytic) in actual.iter().zip(expected) {
        assert!((sample - analytic).abs() <= 2e-15);
    }
    assert_ne!(actual[0], 0., "the source is sampled at a half step");
}

#[test]
fn physical_frequency_and_fractional_ramp_match_the_analytic_carrier() {
    let (frequency, dt, amplitude, periods) = (20e9, 1.1e-12, 0.25, 3.5);
    let samples = ramped_cw_source(251, dt, amplitude, frequency, periods).unwrap();
    for (step, sample) in samples.iter().enumerate() {
        let cycles = (step as f64 + 0.5) * dt * frequency;
        let envelope = if cycles < periods {
            (core::f64::consts::FRAC_PI_2 * (cycles / periods))
                .sin()
                .powi(2)
        } else {
            1.
        };
        let expected = amplitude * envelope * (core::f64::consts::TAU * cycles).sin();
        assert!((sample - expected).abs() <= 4e-15);
        assert!(sample.abs() <= amplitude);
    }
}

#[test]
fn source_rejects_invalid_or_unrepresentable_parameters() {
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for args in [
            [invalid, 1., 1., 1.],
            [1., invalid, 1., 1.],
            [1., 1., invalid, 1.],
            [1., 1., 1., invalid],
        ] {
            assert_eq!(
                ramped_cw_source(1, args[0], args[1], args[2], args[3]),
                Err(Error::NonFinite)
            );
        }
    }
    for args in [
        [0., 1., 1., 1.],
        [-1., 1., 1., 1.],
        [1., -1., 1., 1.],
        [1., 1., 0., 1.],
        [1., 1., -1., 1.],
        [1., 1., 1., 0.],
        [1., 1., 1., -1.],
        [1., 1., f64::MAX, f64::MIN_POSITIVE],
        [1., 1., f64::MIN_POSITIVE, f64::MAX],
    ] {
        assert_eq!(
            ramped_cw_source(1, args[0], args[1], args[2], args[3]),
            Err(Error::InvalidCoefficient)
        );
    }
    assert_eq!(
        ramped_cw_source(4, f64::MAX, 1., 1., 1.),
        Err(Error::NonFinite)
    );
    assert_eq!(ramped_cw_source(2, 0.5, 0., 1., 1.).unwrap(), [0.; 2]);
    assert!(ramped_cw_source(0, 0.5, 1., 1., 1.).unwrap().is_empty());
}
