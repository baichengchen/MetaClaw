use metaclaw_circuit::{
    DaeModel, Error, Result,
    hb::{self, Fourier, HarmonicSource, Lattice, Options, Spectrum},
};
use num_complex::Complex64;

struct Rc {
    c: f64,
    g: f64,
}
impl DaeModel for Rc {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = self.c * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = self.g * x[0];
        Ok(())
    }
}
struct Cubic;
impl DaeModel for Cubic {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 0.;
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = x[0] + 0.5 * x[0].powi(3);
        Ok(())
    }
}

#[test]
fn linear_rc_matches_analytic_complex_transfer_at_every_requested_tone() {
    let lattice = Lattice::new(vec![3., 3. * 2f64.sqrt()], vec![1, 1], 2).unwrap();
    let mut source = HarmonicSource::zeros(1, &lattice).unwrap();
    source
        .set(&lattice, 0, &[0, 0], Fourier { re: 0.2, im: 0. })
        .unwrap();
    source
        .set(&lattice, 0, &[1, 0], Fourier { re: 0.35, im: 0. })
        .unwrap();
    source
        .set(&lattice, 0, &[0, 1], Fourier { re: 0., im: -0.15 })
        .unwrap();
    let model = Rc { c: 0.07, g: 1.25 };
    let result = hb::solve(&model, &lattice, &source, &Options::default(), None).unwrap();
    for (mode, f) in lattice
        .modes()
        .unwrap()
        .iter()
        .zip(lattice.frequencies_hz().unwrap())
    {
        let rhs = Complex64::from(source.get(&lattice, 0, mode).unwrap());
        let expected = rhs / Complex64::new(model.g, core::f64::consts::TAU * f * model.c);
        let actual = Complex64::from(result.spectrum.get(&lattice, 0, mode).unwrap());
        assert!(
            (actual - expected).norm() < 1e-10,
            "{mode:?}: {actual:?} vs {expected:?}"
        );
    }
    assert!(result.residual_norm < 1e-10);
    assert_eq!(result.nonlinear_samples, 36);
    assert_eq!(result.retained_modes, 9);
}

#[test]
fn nonlinear_two_tone_solve_generates_im3_and_preserves_incommensurate_frequencies() {
    let lattice = Lattice::new(vec![1000., 1000. * 2f64.sqrt()], vec![3, 3], 2).unwrap();
    let mut source = HarmonicSource::zeros(1, &lattice).unwrap();
    source
        .set(&lattice, 0, &[1, 0], Fourier { re: 0.01, im: 0. })
        .unwrap();
    source
        .set(&lattice, 0, &[0, 1], Fourier { re: 0.0085, im: 0. })
        .unwrap();
    let mut options = Options::default();
    options.newton.absolute_tolerance = 1e-13;
    options.newton.relative_tolerance = 1e-11;
    options.continuation_steps = 3;
    let result = hb::solve(&Cubic, &lattice, &source, &options, None).unwrap();
    // Inverse of y=x+alpha*x^3: x=y-alpha*y^3+O(y^5).
    // Complex coefficient at 2*f1-f2 is -3*alpha*a^2*b/8.
    let expected = -3. * 0.5 * 0.02f64.powi(2) * 0.017 / 8.;
    let im3 = result.spectrum.get(&lattice, 0, &[2, -1]).unwrap();
    assert!((im3.re / expected - 1.).abs() < 0.003);
    assert!(im3.im.abs() < 1e-12);
    assert!(result.residual_norm < 1e-12);
    let frequencies = lattice.frequencies_hz().unwrap();
    let index = lattice.index(&[2, -1]).unwrap();
    assert_eq!(frequencies[index], 2000. - 1000. * 2f64.sqrt());
}

#[test]
fn actual_nonlinear_oversampling_removes_cubic_folding_without_changing_order() {
    let coarse = Lattice::new(vec![1.], vec![1], 1).unwrap();
    let fine = Lattice::new(vec![1.], vec![1], 3).unwrap();
    let mut state = Spectrum::zeros(1, &coarse).unwrap();
    state
        .set(&coarse, 0, &[1], Fourier { re: 0.5, im: 0. })
        .unwrap();
    let source = HarmonicSource::zeros(1, &coarse).unwrap();
    let r1 = hb::residual(&Cubic, &coarse, &source, &state).unwrap();
    let r3 = hb::residual(&Cubic, &fine, &source, &state).unwrap();
    // x=cos(t); x+0.5*x^3 has fundamental coefficient 0.5+3/16.
    assert!((r3[1] - 0.6875).abs() < 1e-14);
    // Three samples fold the third harmonic into DC; nine do not.
    assert!(r1[0].abs() > 0.1);
    assert!(r3[0].abs() < 1e-14);
    assert_eq!(coarse.mode_count().unwrap(), fine.mode_count().unwrap());
    assert_eq!(fine.nonlinear_sample_count().unwrap(), 9);
}

#[test]
fn nonlinear_charge_derivative_is_balanced_at_fundamental_and_third_harmonic() {
    struct NonlinearCharge;
    impl DaeModel for NonlinearCharge {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            q[0] = 0.01 * x[0] + 0.03 * x[0].powi(3);
            Ok(())
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            f[0] = 0.8 * x[0];
            Ok(())
        }
    }
    let lattice = Lattice::new(vec![2.], vec![3], 3).unwrap();
    let mut source = Spectrum::zeros(1, &lattice).unwrap();
    let a = 0.2f64;
    let omega = core::f64::consts::TAU * 2.;
    source
        .set(
            &lattice,
            0,
            &[1],
            Fourier {
                re: 0.8 * a / 2.,
                im: omega * (0.01 * a / 2. + 0.03 * 3. * a.powi(3) / 8.),
            },
        )
        .unwrap();
    source
        .set(
            &lattice,
            0,
            &[3],
            Fourier {
                re: 0.,
                im: 3. * omega * 0.03 * a.powi(3) / 8.,
            },
        )
        .unwrap();
    let result = hb::solve(
        &NonlinearCharge,
        &lattice,
        &source,
        &Options::default(),
        None,
    )
    .unwrap();
    let c = result.spectrum.get(&lattice, 0, &[1]).unwrap();
    assert!((c.re - a / 2.).abs() < 1e-10 && c.im.abs() < 1e-10);
    let third = Complex64::from(result.spectrum.get(&lattice, 0, &[3]).unwrap());
    assert!(third.norm() < 1e-10);
}

#[test]
fn refinement_includes_new_harmonics_and_does_not_compare_only_shared_bins() {
    let a = Lattice::new(vec![1.], vec![1], 2).unwrap();
    let b = Lattice::new(vec![1.], vec![3], 2).unwrap();
    let mut x = Spectrum::zeros(1, &a).unwrap();
    let mut y = Spectrum::zeros(1, &b).unwrap();
    x.set(&a, 0, &[1], Fourier { re: 1., im: 0. }).unwrap();
    y.set(&b, 0, &[1], Fourier { re: 1., im: 0. }).unwrap();
    y.set(&b, 0, &[3], Fourier { re: 0.1, im: 0. }).unwrap();
    let expected = (0.02f64 / 2.02).sqrt();
    assert!((hb::refinement_error(&a, &x, &b, &y).unwrap() - expected).abs() < 1e-14);
}

#[test]
fn waveform_uses_fourier_coefficient_convention_and_round_trips_json() {
    let lattice = Lattice::new(vec![5.], vec![2], 2).unwrap();
    let mut state = Spectrum::zeros(1, &lattice).unwrap();
    state
        .set(&lattice, 0, &[0], Fourier { re: 0.3, im: 0. })
        .unwrap();
    state
        .set(&lattice, 0, &[1], Fourier { re: 0.2, im: -0.4 })
        .unwrap();
    let actual = hb::reconstruct(&lattice, &state, &[core::f64::consts::FRAC_PI_2]).unwrap();
    assert!((actual[0] - 1.1).abs() < 1e-14);
    let restored: Spectrum = serde_json::from_str(&serde_json::to_string(&state).unwrap()).unwrap();
    assert_eq!(restored.coefficients, state.coefficients);
}

#[test]
fn degenerate_unbounded_nonfinite_and_nonreal_inputs_refuse() {
    assert!(Lattice::new(vec![1., 2.], vec![2, 2], 1).is_err());
    assert!(Lattice::new(vec![f64::NAN], vec![1], 1).is_err());
    assert!(Lattice::new(vec![1.], vec![0], 1).is_err());
    assert!(Lattice::new(vec![1.], vec![127], 16).is_err());
    assert!(Lattice::new(vec![1.], vec![1], 0).is_err());
    let lattice = Lattice::new(vec![1.], vec![1], 2).unwrap();
    assert!(Spectrum::zeros(256, &lattice).is_err());
    let mut source = Spectrum::zeros(1, &lattice).unwrap();
    source.coefficients[0].im = 0.1;
    assert!(hb::solve(&Cubic, &lattice, &source, &Options::default(), None).is_err());
    source = Spectrum::zeros(1, &lattice).unwrap();
    let options = Options {
        continuation_steps: 0,
        ..Options::default()
    };
    assert!(hb::solve(&Cubic, &lattice, &source, &options, None).is_err());
    struct Bad;
    impl DaeModel for Bad {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
            out[0] = f64::NAN;
            Ok(())
        }
        fn current(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
            out[0] = 0.;
            Ok(())
        }
    }
    assert_eq!(
        hb::solve(&Bad, &lattice, &source, &Options::default(), None).unwrap_err(),
        Error::NonFinite
    );
}
