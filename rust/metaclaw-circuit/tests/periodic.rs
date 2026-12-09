use metaclaw_circuit::periodic::{
    NoiseSource, ShootingOptions, TimeOptions, autonomous_pss, driven_pss, floquet, periodic_noise,
    periodic_small_signal, transient,
};
use metaclaw_circuit::{DaeModel, Error, Result};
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
fn zero(_: f64, s: &mut [f64]) -> Result<()> {
    s.fill(0.);
    Ok(())
}
fn cosine(t: f64, s: &mut [f64]) -> Result<()> {
    s[0] = (TAU * t).cos();
    Ok(())
}

#[test]
fn transient_matches_independent_rc_decay_and_second_order_refinement() {
    let model = Rc { c: 1., g: 1. };
    let options = TimeOptions::default();
    let coarse = transient(&model, &zero, &[1.], 0., 1., 20, &options).unwrap();
    let fine = transient(&model, &zero, &[1.], 0., 1., 40, &options).unwrap();
    let a = (coarse.states.last().unwrap()[0] - (-1f64).exp()).abs();
    let b = (fine.states.last().unwrap()[0] - (-1f64).exp()).abs();
    eprintln!(
        "RC decay fine absolute error={b:.12e}; second-order ratio={:.9}",
        a / b
    );
    assert!(b < 2e-5, "fine error {b}");
    assert!(a / b > 3.5, "refinement ratio {}", a / b);
    assert!(fine.maximum_step_equation_residual < 1e-9);
}

#[test]
fn driven_pss_closes_full_state_and_matches_rc_sinusoid() {
    let model = Rc { c: 1., g: 1. };
    let options = ShootingOptions::with_scales(vec![1.]);
    let orbit = driven_pss(&model, &cosine, &[0.], 1., 512, &options).unwrap();
    assert!(orbit.closure_norm < 1e-8);
    assert!(orbit.continuation_norm < 1e-7);
    let error = orbit
        .trajectory
        .states
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let theta = TAU * i as f64 / 512.;
            let exact = (theta.cos() + TAU * theta.sin()) / (1. + TAU * TAU);
            (x[0] - exact).abs()
        })
        .fold(0f64, f64::max);
    assert!(error < 2e-5, "waveform error {error}");
    eprintln!(
        "Driven RC maximum waveform error={error:.12e}; closure={:.12e}; continuous-period drift={:.12e}",
        orbit.closure_norm, orbit.continuation_norm
    );
    let stability = floquet(&model, &orbit, &options.time).unwrap();
    assert!((stability.multipliers[0].re - (-1f64).exp()).abs() < 2e-6);
}

struct RadialOscillator;
impl DaeModel for RadialOscillator {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q.copy_from_slice(x);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        let growth = 1. - x[0] * x[0] - x[1] * x[1];
        f[0] = -growth * x[0] + TAU * x[1];
        f[1] = -growth * x[1] - TAU * x[0];
        Ok(())
    }
}
#[test]
fn autonomous_unknown_period_and_floquet_recover_independent_limit_cycle() {
    let options = ShootingOptions::with_scales(vec![1., 1.]);
    let orbit = autonomous_pss(
        &RadialOscillator,
        &[0.9, 0.02],
        1.01,
        [0.8, 1.2],
        &[1., 0.],
        &[0., 1.],
        512,
        &options,
    )
    .unwrap();
    assert!(orbit.autonomous);
    assert!(
        (orbit.period_s - 1.).abs() < 5e-5,
        "period {}",
        orbit.period_s
    );
    let radial_error = orbit
        .trajectory
        .states
        .iter()
        .map(|x| (x[0].hypot(x[1]) - 1.).abs())
        .fold(0f64, f64::max);
    assert!(radial_error < 2e-5, "radius {radial_error}");
    eprintln!(
        "Autonomous oscillator period error={:.12e}; maximum radius error={radial_error:.12e}",
        (orbit.period_s - 1.).abs()
    );
    let stability = floquet(&RadialOscillator, &orbit, &options.time).unwrap();
    let neutral = stability
        .multipliers
        .iter()
        .min_by(|a, b| (a.re - 1.).abs().total_cmp(&(b.re - 1.).abs()))
        .unwrap();
    let stable = stability
        .multipliers
        .iter()
        .min_by(|a, b| a.norm().total_cmp(&b.norm()))
        .unwrap();
    assert!((neutral.re - 1.).abs() < 1e-4, "neutral {neutral}");
    assert!((stable.re - (-2f64).exp()).abs() < 2e-5, "stable {stable}");
    eprintln!("Floquet neutral={neutral}; radial stable={stable}");
}

#[test]
fn pac_uses_bloch_boundary_and_recovers_complex_rc_transfer() {
    let model = Rc { c: 1., g: 1. };
    let options = ShootingOptions::with_scales(vec![1.]);
    let orbit = driven_pss(&model, &cosine, &[0.], 1., 512, &options).unwrap();
    let response = periodic_small_signal(
        &model,
        &orbit,
        &[Complex64::new(1., 0.)],
        0.3,
        &[-1, 0, 1],
        &options.time,
    )
    .unwrap();
    let exact = Complex64::new(1., 0.) / Complex64::new(1., TAU * 0.3);
    eprintln!(
        "RC PAC complex transfer error={:.12e}; Bloch closure={:.12e}",
        (response.sideband_states[1][0] - exact).norm(),
        response.bloch_closure_norm
    );
    assert!((response.sideband_states[1][0] - exact).norm() < 2e-5);
    assert!(response.sideband_states[0][0].norm() < 1e-9);
    assert!(response.sideband_states[2][0].norm() < 1e-9);
    assert!(response.bloch_closure_norm < 1e-8);
}

struct CubicRc;
impl DaeModel for CubicRc {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = 0.1 * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0] + x[0].powi(3);
        Ok(())
    }
}
#[test]
fn pac_resolves_nonlinear_periodic_conversion_and_refines() {
    let options = ShootingOptions::with_scales(vec![1.]);
    let mut converted = Vec::new();
    for steps in [256, 512] {
        let orbit = driven_pss(&CubicRc, &cosine, &[0.], 1., steps, &options).unwrap();
        let response = periodic_small_signal(
            &CubicRc,
            &orbit,
            &[Complex64::new(1., 0.)],
            0.3,
            &[0, 2],
            &options.time,
        )
        .unwrap();
        converted.push(response.sideband_states[1][0]);
    }
    assert!(converted[1].norm() > 1e-4, "conversion {}", converted[1]);
    eprintln!(
        "Nonlinear conversion magnitude={:.12e}; refinement relative error={:.12e}",
        converted[1].norm(),
        (converted[1] - converted[0]).norm() / converted[1].norm()
    );
    assert!((converted[1] - converted[0]).norm() / converted[1].norm() < 0.002);
}

#[test]
fn stationary_noise_matches_rc_filter_and_exposes_truncation() {
    let model = Rc { c: 1., g: 1. };
    let options = ShootingOptions::with_scales(vec![1.]);
    let orbit = driven_pss(&model, &cosine, &[0.], 1., 512, &options).unwrap();
    let source = NoiseSource {
        direction: vec![1.],
        two_sided_psd: vec![2e-18, 2e-18, 2e-18],
    };
    let noise = periodic_noise(
        &model,
        &orbit,
        0.3,
        &[-1, 0, 1],
        0,
        &[source],
        &options.time,
    )
    .unwrap();
    let expected = 2e-18 / (1. + (TAU * 0.3).powi(2));
    eprintln!(
        "Stationary RC noise PSD relative error={:.12e}",
        (noise.covariance[0][0].re / expected - 1.).abs()
    );
    assert!((noise.covariance[0][0].re / expected - 1.).abs() < 5e-5);
    assert!(noise.covariance[0][0].im.abs() < 1e-30);
    assert!(!noise.omitted_sideband_error_bounded);
}

#[test]
fn nonperiodic_source_nonfinite_singular_and_budget_refuse() {
    let model = Rc { c: 1., g: 1. };
    let options = ShootingOptions::with_scales(vec![1.]);
    let ramp = |t: f64, s: &mut [f64]| {
        s[0] = t;
        Ok(())
    };
    assert!(driven_pss(&model, &ramp, &[0.], 1., 32, &options).is_err());
    assert!(transient(&model, &zero, &[f64::NAN], 0., 1., 32, &options.time).is_err());
    assert!(transient(&model, &zero, &[0.], 0., 1., usize::MAX, &options.time).is_err());
    let singular = Rc { c: 0., g: 0. };
    assert!(matches!(
        transient(&singular, &cosine, &[0.], 0., 1., 32, &options.time),
        Err(Error::Singular | Error::Unsupported(_))
    ));
    assert!(
        autonomous_pss(
            &RadialOscillator,
            &[0., 0.],
            1.,
            [0.8, 1.2],
            &[0., 0.],
            &[0., 1.],
            32,
            &ShootingOptions::with_scales(vec![1., 1.])
        )
        .is_err()
    );
}

#[test]
fn autonomous_white_phase_diffusion_matches_radial_oscillator_adjoint() {
    use metaclaw_circuit::periodic::{AdditiveWhiteNoise, autonomous_phase_diffusion};
    let options = ShootingOptions::with_scales(vec![1., 1.]);
    let orbit = autonomous_pss(
        &RadialOscillator,
        &[0.9, 0.02],
        1.01,
        [0.8, 1.2],
        &[1., 0.],
        &[0., 1.],
        512,
        &options,
    )
    .unwrap();
    let sources = [
        AdditiveWhiteNoise {
            direction: vec![1., 0.],
            two_sided_psd: 1e-12,
        },
        AdditiveWhiteNoise {
            direction: vec![0., 1.],
            two_sided_psd: 1e-12,
        },
    ];
    let result = autonomous_phase_diffusion(
        &RadialOscillator,
        &orbit,
        &sources,
        &[0.01, 0.05],
        &options.time,
    )
    .unwrap();
    eprintln!(
        "Autonomous white phase-rate PSD={:.12e}; analytic relative error={:.12e}; adjoint normalization error={:.12e}",
        result.phase_rate_two_sided_psd,
        (result.phase_rate_two_sided_psd / 1e-12 - 1.).abs(),
        result.maximum_adjoint_normalization_error
    );
    // Independent analytic phase sensitivity is [-sin(theta), cos(theta)];
    // independent equal Cartesian noise gives constant summed sensitivity 1.
    assert!((result.phase_rate_two_sided_psd / 1e-12 - 1.).abs() < 0.002);
    assert!(result.maximum_adjoint_normalization_error < 0.002);
    let ratio = result.ssb_linear_per_hz[0] / result.ssb_linear_per_hz[1];
    assert!((ratio - 25.).abs() < 1e-10);
    assert!(
        autonomous_phase_diffusion(&RadialOscillator, &orbit, &sources, &[0.2], &options.time)
            .is_err()
    );
    assert!(
        periodic_small_signal(
            &RadialOscillator,
            &orbit,
            &[Complex64::new(1., 0.), Complex64::new(0., 0.)],
            0.,
            &[0],
            &options.time
        )
        .is_err()
    );
}

struct ChargeScale;
impl DaeModel for ChargeScale {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0] + x[0].powi(3) / 1e-24;
        Ok(())
    }
}
#[test]
fn explicit_mixed_unit_scales_resolve_tiny_nonlinear_charge_coordinate() {
    let options = TimeOptions {
        state_scales: vec![1e-12],
        equation_scales: vec![1e-12],
        ..TimeOptions::default()
    };
    let trajectory = transient(&ChargeScale, &zero, &[1e-12], 0., 1., 256, &options).unwrap();
    let exact = 1. / (2. * 2f64.exp() - 1.).sqrt();
    let measured = trajectory.states.last().unwrap()[0] / 1e-12;
    eprintln!(
        "Mixed-unit tiny-charge normalized state error={:.12e}",
        (measured - exact).abs()
    );
    assert!(
        (measured - exact).abs() < 2e-5,
        "tiny charge relative state error {}",
        (measured - exact).abs()
    );
}

struct NonlinearCharge;
impl DaeModel for NonlinearCharge {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = 0.1 * x[0] + 0.02 * x[0].powi(3);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0] + x[0].powi(3);
        Ok(())
    }
}
#[test]
fn nonlinear_charge_pac_matches_actual_small_perturbation_of_periodic_circuit() {
    let options = ShootingOptions::with_scales(vec![1.]);
    let base = driven_pss(&NonlinearCharge, &cosine, &[0.], 1., 512, &options).unwrap();
    let pac = periodic_small_signal(
        &NonlinearCharge,
        &base,
        &[Complex64::new(1., 0.)],
        0.25,
        &[2],
        &options.time,
    )
    .unwrap();
    let amplitude = 1e-4;
    let mut results = Vec::new();
    for sign in [-1., 1.] {
        let perturb = |t: f64, s: &mut [f64]| {
            s[0] = (TAU * t).cos() + sign * amplitude * (TAU * 0.25 * t).cos();
            Ok(())
        };
        let orbit = driven_pss(
            &NonlinearCharge,
            &perturb,
            &[base.trajectory.states[0][0]],
            4.,
            2048,
            &options,
        )
        .unwrap();
        let spectrum = orbit
            .trajectory
            .states
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let weight = if i == 0 || i == 2048 { 0.5 } else { 1. };
                Complex64::from_polar(2. * weight * x[0] / 2048., -TAU * 2.25 * i as f64 / 512.)
            })
            .sum::<Complex64>();
        results.push(spectrum);
    }
    let measured = (results[1] - results[0]) / (2. * amplitude);
    let predicted = pac.sideband_states[0][0];
    eprintln!(
        "Nonlinear-charge PAC vs actual perturbed circuit relative error={:.12e}",
        (measured - predicted).norm() / predicted.norm()
    );
    assert!(
        (measured - predicted).norm() / predicted.norm() < 2e-4,
        "actual nonlinear perturbation {measured}, periodic linearization {predicted}"
    );
}

struct IndexOneRc;
impl DaeModel for IndexOneRc {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = x[0];
        q[1] = 0.;
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0];
        f[1] = x[1] - x[0];
        Ok(())
    }
}
#[test]
fn index_one_dae_uses_backward_euler_and_cannot_alias_algebraic_closure() {
    use metaclaw_circuit::periodic::IntegrationMethod;
    let mut options = ShootingOptions::with_scales(vec![1., 1.]);
    assert!(matches!(
        driven_pss(&IndexOneRc, &cosine, &[0., 1.], 1., 32, &options),
        Err(Error::Unsupported(_))
    ));
    options.time.method = IntegrationMethod::BackwardEuler;
    let orbit = driven_pss(&IndexOneRc, &cosine, &[0., 1.], 1., 1024, &options).unwrap();
    let error = orbit
        .trajectory
        .states
        .iter()
        .enumerate()
        .map(|(i, x)| {
            assert!((x[0] - x[1]).abs() < 1e-8, "algebraic voltage constraint");
            let theta = TAU * i as f64 / 1024.;
            let exact = (theta.cos() + TAU * theta.sin()) / (1. + TAU * TAU);
            (x[0] - exact).abs()
        })
        .fold(0_f64, f64::max);
    assert!(error < 1e-3, "index-1 DAE waveform error {error}");
    let pac = periodic_small_signal(
        &IndexOneRc,
        &orbit,
        &[Complex64::new(1., 0.), Complex64::new(0., 0.)],
        0.3,
        &[0],
        &options.time,
    )
    .unwrap();
    let exact = Complex64::new(1., 0.) / Complex64::new(1., TAU * 0.3);
    assert!((pac.sideband_states[0][0] - exact).norm() < 1e-3);
    assert!((pac.sideband_states[0][1] - pac.sideband_states[0][0]).norm() < 1e-8);
    eprintln!(
        "Index-1 backward-Euler RC waveform error={error:.12e}; PAC transfer error={:.12e}",
        (pac.sideband_states[0][0] - exact).norm()
    );
}
