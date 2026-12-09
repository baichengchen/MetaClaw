//! Full terminal FDT, scale-aware positivity and finite-range refusal.
use metaclaw_circuit::coupling::coax::terminal_thermal_csd;
use num_complex::Complex64 as C;
#[test]
fn terminal_fdt_keeps_complex_cross_terms_and_never_clips_negative_loss() {
    let y = [
        C::new(2., 3.),
        C::new(1., 0.7),
        C::new(1., -0.7),
        C::new(2., -3.),
    ];
    let r = terminal_thermal_csd(&y, 300.).unwrap();
    let c = r.matrix();
    assert!(r.positive_semidefinite && r.normalized_minimum_eigenvalue > 0.);
    let kt = 1.380649e-23 * 300.;
    assert!((c[(0, 0)].re / (4. * kt) - 1.).abs() < 1e-14);
    assert!((c[(0, 1)].im / (1.4 * kt) - 1.).abs() < 1e-14);
    assert_eq!(c[(0, 1)], c[(1, 0)].conj());
    for magnitude in [1e-280, 1e280] {
        let positive = [
            C::new(magnitude, 0.),
            C::default(),
            C::default(),
            C::new(magnitude, 0.),
        ];
        assert!(
            terminal_thermal_csd(&positive, 300.)
                .unwrap()
                .positive_semidefinite
        );
        let mut negative = positive;
        negative[0] = -negative[0];
        let result = terminal_thermal_csd(&negative, 300.).unwrap();
        assert!(!result.positive_semidefinite && result.normalized_minimum_eigenvalue < 0.);
        assert!(result.matrix()[(0, 0)].re < 0. && result.positivity_error.is_some());
    }
    let lossless = [
        C::new(0., 3.),
        C::new(1., 0.),
        C::new(-1., 0.),
        C::new(0., 4.),
    ];
    let lossless = terminal_thermal_csd(&lossless, 300.).unwrap();
    assert!(lossless.positive_semidefinite && lossless.covariance_scale_a2_hz == 0.);
    let underflow = [C::new(1e-310, 0.); 4];
    assert!(terminal_thermal_csd(&underflow, 300.).is_err());
    assert!(terminal_thermal_csd(&y, 0.).is_err());
    assert!(terminal_thermal_csd(&y, f64::NAN).is_err());
    assert!(terminal_thermal_csd(&y[..3], 300.).is_err());
}
