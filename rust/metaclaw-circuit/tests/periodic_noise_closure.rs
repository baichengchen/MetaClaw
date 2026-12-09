use metaclaw_circuit::{DaeModel, Error, Result, periodic::*};
use num_complex::Complex64;
use std::f64::consts::TAU;

struct Rc {
    c: f64,
    g: f64,
}
impl DaeModel for Rc {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = self.c * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = self.g * x[0];
        Ok(())
    }
}
fn zero(_: f64, out: &mut [f64]) -> Result<()> {
    out.fill(0.);
    Ok(())
}
fn cosine(t: f64, out: &mut [f64]) -> Result<()> {
    out[0] = (TAU * t).cos();
    Ok(())
}
fn relative(a: Complex64, b: Complex64) -> f64 {
    (a - b).norm() / b.norm().max(1e-30)
}
#[test]
fn modulated_forcing_uses_one_variational_build_and_exact_frequency_translation() {
    let model = Rc { c: 0.1, g: 1. };
    let options = ShootingOptions::with_scales(vec![1.]);
    let orbit = driven_pss(&model, &zero, &[0.], 1., 1024, &options).unwrap();
    let profile = orbit
        .trajectory
        .states
        .iter()
        .enumerate()
        .map(|(i, _)| {
            vec![Complex64::new(
                1. + 0.4 * (TAU * i as f64 / 1024.).cos(),
                0.,
            )]
        })
        .collect::<Vec<_>>();
    let mut prepared = PreparedPeriodicLinearization::new(&model, &orbit, &options.time).unwrap();
    let response = prepared
        .modulated_response(&profile, 0.3, &[-1, 0, 1])
        .unwrap();
    for (index, order) in [-1, 0, 1].iter().enumerate() {
        let frequency = 0.3 + *order as f64;
        let amplitude = if *order == 0 { 1. } else { 0.2 };
        let expected = Complex64::new(amplitude, 0.) / Complex64::new(1., TAU * frequency * 0.1);
        assert!(relative(response.sideband_states[index][0], expected) < 5e-5);
    }
    prepared
        .response(&[Complex64::new(0.5, 0.)], 0.3, &[0])
        .unwrap();
    assert_eq!(prepared.statistics().variational_builds, 1);
    assert_eq!(prepared.statistics().boundary_factorizations, 1);
    assert_eq!(prepared.statistics().right_hand_sides, 2);
    assert!(response.maximum_equation_relative_residual < 1e-9);
}

struct Correlated {
    modulation: f64,
    colored: bool,
    bad: u8,
}
impl NoiseModel for Correlated {
    fn channel_names(&self) -> Vec<String> {
        vec!["physical-current-a".into(), "physical-current-b".into()]
    }
    fn stationary_covariance(&self, f: f64) -> Result<Vec<Vec<Complex64>>> {
        let scale = if self.colored { 1. / (1. + f * f) } else { 1. };
        let correlation = if self.bad == 1 { 3. } else { 0.5 };
        let cross = Complex64::new(correlation * 1e-12, 0.2e-12 * f.signum());
        Ok(vec![
            vec![Complex64::new(2e-12 * scale, 0.), cross * scale],
            vec![
                if self.bad == 2 {
                    cross * scale
                } else {
                    cross.conj() * scale
                },
                Complex64::new(1e-12 * scale, 0.),
            ],
        ])
    }
    fn coupling(&self, t: f64, _: &[f64], f: f64) -> Result<Vec<Vec<Complex64>>> {
        let amplitude = if self.bad == 3 {
            1. + t
        } else {
            1. + self.modulation * (TAU * t).cos()
        };
        Ok(vec![vec![
            Complex64::new(amplitude, 0.),
            Complex64::from_polar(0.6 * amplitude, -TAU * f * 0.03),
        ]])
    }
}
fn source_psd(noise: &Correlated, f: f64) -> Complex64 {
    let c = noise.stationary_covariance(f).unwrap();
    let b = [
        Complex64::new(1., 0.),
        Complex64::from_polar(0.6, -TAU * f * 0.03),
    ];
    (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| b[i] * c[i][j] * b[j].conj())
        .sum()
}
#[test]
fn correlated_cyclostationary_noise_matches_independent_harmonic_covariance() {
    let model = Rc { c: 0.1, g: 1. };
    let options = ShootingOptions::with_scales(vec![1.]);
    let orbit = driven_pss(&model, &zero, &[0.], 1., 1024, &options).unwrap();
    for colored in [false, true] {
        let noise = Correlated {
            modulation: 0.4,
            colored,
            bad: 0,
        };
        let inputs = [-2, -1, 0, 1, 2];
        let outputs = [-1, 0, 1];
        let result = cyclostationary_noise(
            &model,
            &orbit,
            &noise,
            0.3,
            &inputs,
            &outputs,
            &options.time,
        )
        .unwrap();
        for (i, &out_i) in outputs.iter().enumerate() {
            for (j, &out_j) in outputs.iter().enumerate() {
                let h = |k: i32| {
                    Complex64::new(1., 0.) / Complex64::new(1., TAU * (0.3 + k as f64) * 0.1)
                };
                let amplitude = |k: i32| match k {
                    0 => 1.,
                    -1 | 1 => 0.2,
                    _ => 0.,
                };
                let folded = inputs
                    .iter()
                    .map(|&input| {
                        source_psd(&noise, 0.3 + input as f64)
                            * amplitude(out_i - input)
                            * amplitude(out_j - input)
                    })
                    .sum::<Complex64>();
                let expected = h(out_i) * h(out_j).conj() * folded;
                assert!(
                    relative(result.covariance[i][j], expected) < 1e-4,
                    "colored={colored} i={i} j={j} got={} expected={expected}",
                    result.covariance[i][j]
                );
            }
        }
        assert_eq!(result.statistics.variational_builds, 1);
        assert_eq!(result.statistics.boundary_factorizations, 5);
        assert_eq!(result.statistics.right_hand_sides, 10);
        assert!(!result.omitted_sideband_error_bounded);
    }
}
#[test]
fn invalid_noise_and_changed_or_unbound_orbit_refuse() {
    let model = Rc { c: 0.1, g: 1. };
    let options = ShootingOptions::with_scales(vec![1.]);
    let orbit = driven_pss(&model, &cosine, &[0.], 1., 128, &options).unwrap();
    assert!(
        PreparedPeriodicLinearization::new(&Rc { c: 0.1, g: 2. }, &orbit, &options.time).is_err()
    );
    let mut forged = orbit.clone();
    forged.source_samples.clear();
    assert!(PreparedPeriodicLinearization::new(&model, &forged, &options.time).is_err());
    let mut forged = orbit.clone();
    forged.trajectory.states[42][0] += 0.01;
    assert!(PreparedPeriodicLinearization::new(&model, &forged, &options.time).is_err());
    for bad in [1, 2, 3] {
        assert!(
            cyclostationary_noise(
                &model,
                &orbit,
                &Correlated {
                    modulation: 0.4,
                    colored: false,
                    bad
                },
                0.3,
                &[-1, 0, 1],
                &[0],
                &options.time
            )
            .is_err()
        );
    }
}
struct SeventyChannels;
impl NoiseModel for SeventyChannels {
    fn channel_names(&self) -> Vec<String> {
        (0..70).map(|i| format!("independent-{i}")).collect()
    }
    fn stationary_covariance(&self, _: f64) -> Result<Vec<Vec<Complex64>>> {
        Ok((0..70)
            .map(|i| {
                (0..70)
                    .map(|j| Complex64::new(f64::from(i == j), 0.))
                    .collect()
            })
            .collect())
    }
    fn coupling(&self, _: f64, _: &[f64], _: f64) -> Result<Vec<Vec<Complex64>>> {
        Ok(vec![vec![Complex64::new(1. / 70f64.sqrt(), 0.); 70]])
    }
}
#[test]
fn larger_noise_roster_requires_explicit_budget_and_keeps_aggregate_rhs_gate() {
    let model = Rc { c: 0.1, g: 1. };
    let controls = ShootingOptions::with_scales(vec![1.]);
    let orbit = driven_pss(&model, &cosine, &[0.], 1., 128, &controls).unwrap();
    let orders = [-3, -2, -1, 0, 1, 2, 3];
    assert!(
        cyclostationary_noise(
            &model,
            &orbit,
            &SeventyChannels,
            0.3,
            &orders,
            &[0],
            &controls.time
        )
        .is_err()
    );
    let mut time = controls.time.clone();
    time.maximum_noise_channels = 128;
    let result =
        cyclostationary_noise(&model, &orbit, &SeventyChannels, 0.3, &orders, &[0], &time).unwrap();
    let expected = 1. / (1. + (TAU * 0.3 * 0.1).powi(2));
    assert!((result.covariance[0][0].re / expected - 1.).abs() < 0.001);
    assert_eq!(result.channel_names.len(), 70);
    assert_eq!(result.statistics.right_hand_sides, 490);
    assert!(
        cyclostationary_noise(
            &model,
            &orbit,
            &SeventyChannels,
            0.3,
            &[-4, -3, -2, -1, 0, 1, 2, 3, 4],
            &[0],
            &time
        )
        .is_err()
    );
    time.maximum_noise_channels = 129;
    assert!(
        cyclostationary_noise(&model, &orbit, &SeventyChannels, 0.3, &orders, &[0], &time).is_err()
    );
}

struct Internal {
    algebraic: bool,
}
impl DaeModel for Internal {
    fn dimension(&self) -> usize {
        if self.algebraic { 3 } else { 2 }
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = 0.1 * x[0];
        q[1] = 0.05 * x[1];
        if self.algebraic {
            q[2] = 0.;
        }
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0] + 0.2 * x[1] + 0.1 * x[0].powi(3);
        f[1] = x[1] - x[0].tanh();
        if self.algebraic {
            f[2] = x[2] - x[0] + x[1];
        }
        Ok(())
    }
}
#[test]
fn internal_storage_and_algebraic_coordinates_survive_periodic_linearization() {
    let full = Internal { algebraic: true };
    let reduced = Internal { algebraic: false };
    let mut full_options = ShootingOptions::with_scales(vec![1.; 3]);
    full_options.time.method = IntegrationMethod::BackwardEuler;
    let mut reduced_options = ShootingOptions::with_scales(vec![1.; 2]);
    reduced_options.time.method = IntegrationMethod::BackwardEuler;
    let drive = |t: f64, s: &mut [f64]| {
        s.fill(0.);
        s[0] = 0.5 * (TAU * t).cos();
        Ok(())
    };
    let a = driven_pss(&full, &drive, &[0.; 3], 1., 1024, &full_options).unwrap();
    let b = driven_pss(&reduced, &drive, &[0.; 2], 1., 1024, &reduced_options).unwrap();
    let source = [
        Complex64::new(1., 0.),
        Complex64::default(),
        Complex64::default(),
    ];
    let response =
        periodic_small_signal(&full, &a, &source, 0.3, &[-1, 0, 1], &full_options.time).unwrap();
    let reference = periodic_small_signal(
        &reduced,
        &b,
        &source[..2],
        0.3,
        &[-1, 0, 1],
        &reduced_options.time,
    )
    .unwrap();
    for (a, b) in response
        .sideband_states
        .iter()
        .zip(&reference.sideband_states)
    {
        for i in 0..2 {
            assert!(relative(a[i], b[i]) < 0.002);
        }
        assert!((a[2] - a[0] + a[1]).norm() < 1e-8);
    }
}

struct AlgebraicHopf;
impl DaeModel for AlgebraicHopf {
    fn dimension(&self) -> usize {
        3
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q.copy_from_slice(&[x[0], x[1], 0.]);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        let radial = 2. * (1. - x[0] * x[0] - x[1] * x[1]);
        f[0] = -TAU * x[1] - radial * x[0];
        f[1] = TAU * x[0] - radial * x[1];
        f[2] = x[2] - 2. * x[0] + x[1];
        Ok(())
    }
}
struct Isotropic {
    modulation: f64,
    knee: f64,
}
impl NoiseModel for Isotropic {
    fn channel_names(&self) -> Vec<String> {
        vec!["x-current".into(), "y-current".into()]
    }
    fn stationary_covariance(&self, f: f64) -> Result<Vec<Vec<Complex64>>> {
        if f == 0. && self.knee > 0. {
            return Err(Error::Unsupported("flicker pole".into()));
        }
        let value = 1e-12
            * (1.
                + if self.knee > 0. {
                    self.knee / f.abs()
                } else {
                    0.
                });
        Ok(vec![
            vec![Complex64::new(value, 0.), Complex64::default()],
            vec![Complex64::default(), Complex64::new(value, 0.)],
        ])
    }
    fn coupling(&self, _: f64, state: &[f64], _: f64) -> Result<Vec<Vec<Complex64>>> {
        let a = Complex64::new(
            1. + self.modulation * state[0] / state[0].hypot(state[1]),
            0.,
        );
        Ok(vec![
            vec![a, Complex64::default()],
            vec![Complex64::default(), a],
            vec![Complex64::default(); 2],
        ])
    }
}
#[test]
fn autonomous_index1_phase_noise_includes_cyclostationary_and_flicker_folding() {
    for (method, steps) in [
        (IntegrationMethod::BackwardEuler, 2048),
        (IntegrationMethod::TrBdf2, 512),
    ] {
        let mut options = ShootingOptions::with_scales(vec![1.; 3]);
        options.time.method = method;
        let orbit = autonomous_pss(
            &AlgebraicHopf,
            &[0.99, 0.01, 1.97],
            1.,
            [0.9, 1.1],
            &[1., 0., 2.],
            &[0., 1., 0.],
            steps,
            &options,
        )
        .unwrap();
        assert!((orbit.period_s - 1.).abs() < 0.002);
        for (modulation, knee) in [(0., 0.), (0.4, 0.), (0.4, 0.1)] {
            let noise = Isotropic { modulation, knee };
            let orders = [-2, -1, 0, 1, 2];
            let offsets = [0.01, 0.05];
            let result = autonomous_phase_noise(
                &AlgebraicHopf,
                &orbit,
                &noise,
                &offsets,
                &orders,
                &options.time,
            )
            .unwrap();
            for (i, &offset) in offsets.iter().enumerate() {
                let weights = if modulation == 0. {
                    [0., 0.5, 0., 0.5, 0.]
                } else {
                    [0.02, 0.5, 0.04, 0.5, 0.02]
                };
                let rate = orders
                    .iter()
                    .zip(weights)
                    .map(|(&order, w)| {
                        w * 1e-12 * (1. + knee / (offset + order as f64 / orbit.period_s).abs())
                    })
                    .sum::<f64>();
                let expected = rate / (TAU * offset).powi(2);
                let error = (result.phase_two_sided_psd[i] / expected - 1.).abs();
                let tolerance = if method == IntegrationMethod::TrBdf2 {
                    0.005
                } else {
                    0.01
                };
                assert!(
                    error < tolerance,
                    "mod={modulation} knee={knee} offset={offset} relative={error}"
                );
            }
            assert!(result.maximum_adjoint_normalization_error < 0.005);
            assert!(!result.omitted_sideband_error_bounded);
        }
    }
}
