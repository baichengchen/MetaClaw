use metaclaw_circuit::{DaeModel, JacobianEntries, Result, adaptive, periodic::*};
struct OffsetCharge {
    wrong: bool,
}
impl DaeModel for OffsetCharge {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = if self.wrong { x[0] } else { 1e12 + x[0] };
        Ok(())
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = (to[0] - from[0]) * if self.wrong { 2. } else { 1. };
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = x[0];
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, 1.)],
            current: vec![(0, 0, 1.)],
        }))
    }
}
fn zero(_: f64, out: &mut [f64]) -> Result<()> {
    out.fill(0.);
    Ok(())
}
#[test]
fn exact_increment_avoids_irrelevant_dc_charge_cancellation() {
    let model = OffsetCharge { wrong: false };
    let result = transient(&model, &zero, &[1.], 0., 1., 128, &TimeOptions::default()).unwrap();
    let factor = (1. - 0.5 / 128.) / (1. + 0.5 / 128.);
    assert!((result.states.last().unwrap()[0] - f64::powi(factor, 128)).abs() < 1e-10);
    assert!(result.maximum_step_equation_residual < 1e-10);
    let mut controls = ShootingOptions::with_scales(vec![1.]);
    controls.time = TimeOptions::default();
    let drive = |t: f64, out: &mut [f64]| {
        out[0] = (std::f64::consts::TAU * t).cos();
        Ok(())
    };
    let orbit = driven_pss(&model, &drive, &[0.], 1., 128, &controls).unwrap();
    let response = periodic_small_signal(
        &model,
        &orbit,
        &[num_complex::Complex64::new(1., 0.)],
        0.3,
        &[0],
        &controls.time,
    )
    .unwrap();
    assert!(response.maximum_equation_relative_residual < 1e-9);
}
#[test]
fn false_increment_cannot_replace_original_charge_equations() {
    assert!(
        transient(
            &OffsetCharge { wrong: true },
            &zero,
            &[1.],
            0.,
            1.,
            128,
            &TimeOptions::default()
        )
        .is_err()
    );
}
#[test]
fn adaptive_wrapper_preserves_exact_increment_hook() {
    let mut options = adaptive::Options::for_dimension(1);
    options.maximum_step_s = 0.1;
    options.initial_step_s = 0.01;
    options.absolute_state_tolerances = vec![1e-10];
    options.relative_tolerance = 1e-7;
    let result = adaptive::integrate(
        &OffsetCharge { wrong: false },
        &zero,
        &[1.],
        0.,
        1.,
        &options,
    )
    .unwrap();
    assert!(result.completed);
    assert!((result.points.last().unwrap().state[0] - (-1f64).exp()).abs() < 1e-5);
}
struct Quantized;
impl DaeModel for Quantized {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 1e12 * x[0];
        Ok(())
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 1e12 * (to[0] - from[0]);
        Ok(())
    }
    fn current(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out[0] = 1.;
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, 1e12)],
            current: vec![],
        }))
    }
}
#[test]
fn quantization_requires_explicit_cap_and_joint_full_newton_correction_bound() {
    let mut options = TimeOptions {
        method: IntegrationMethod::ConstrainedTrapezoidal,
        charge_rank: Some(1),
        ..Default::default()
    };
    assert!(transient(&Quantized, &zero, &[1.], 0., 0.001, 1, &options).is_err());
    options.maximum_certified_roundoff = Some(0.5);
    let result = transient(&Quantized, &zero, &[1.], 0., 0.001, 1, &options).unwrap();
    let cert = result.roundoff.as_ref().unwrap();
    assert_eq!(cert.quantization_limited_steps, 1);
    assert!(cert.maximum_raw_scaled_residual > options.newton.absolute_tolerance);
    assert!(
        cert.maximum_coordinate_residual_bound <= 0.5 && cert.maximum_correction_to_ulp_ratio <= 1.
    );
    assert!((result.states.last().unwrap()[0] - (1. - 1e-15)).abs() <= f64::EPSILON);
    options.maximum_certified_roundoff = Some(0.1);
    assert!(transient(&Quantized, &zero, &[1.], 0., 0.001, 1, &options).is_err());
}
