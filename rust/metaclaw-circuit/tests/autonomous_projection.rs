use metaclaw_circuit::{DaeModel, Error, JacobianEntries, Result, periodic::*};

struct Equilibrium;
impl DaeModel for Equilibrium {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out.copy_from_slice(&[x[0], 0.]);
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out.copy_from_slice(x);
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 2,
            charge: vec![(0, 0, 1.)],
            current: vec![(0, 0, 1.), (1, 1, 1.)],
        }))
    }
}

#[test]
fn projected_equilibrium_cannot_supply_autonomous_excursion_or_phase_tangent() {
    let mut options = ShootingOptions::with_scales(vec![1.; 2]);
    options.time.charge_rank = Some(1);
    options.time.newton.absolute_tolerance = 1e-15;
    options.time.newton.relative_tolerance = 0.;
    options.newton.absolute_tolerance = 1e-11;
    options.newton.relative_tolerance = 0.;
    options.minimum_autonomous_excursion = 1e-13;
    let initial = [0., 5e-12];
    for method in [
        IntegrationMethod::ConstrainedTrapezoidal,
        IntegrationMethod::ConstrainedTrBdf2,
    ] {
        options.time.method = method;
        let result = autonomous_pss(
            &Equilibrium,
            &initial,
            1.,
            [0.8, 1.2],
            &initial,
            &[0., 1.],
            32,
            &options,
        );
        assert!(
            matches!(&result, Err(Error::Unsupported(message))
            if message == "stationary state is not an autonomous limit cycle"),
            "projected stationary trajectory did not reach its excursion refusal: {result:#?}"
        );
    }
}

struct ProjectedHopf;
impl DaeModel for ProjectedHopf {
    fn dimension(&self) -> usize {
        3
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out.copy_from_slice(&[x[0], x[1], 0.]);
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let radial = 2. * (1. - x[0] * x[0] - x[1] * x[1]);
        out.copy_from_slice(&[
            -std::f64::consts::TAU * x[1] - radial * x[0],
            std::f64::consts::TAU * x[0] - radial * x[1],
            x[2],
        ]);
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        let radial = 2. * (1. - x[0] * x[0] - x[1] * x[1]);
        Ok(Some(JacobianEntries {
            dimension: 3,
            charge: vec![(0, 0, 1.), (1, 1, 1.)],
            current: vec![
                (0, 0, 4. * x[0] * x[0] - radial),
                (0, 1, 4. * x[0] * x[1] - std::f64::consts::TAU),
                (1, 0, 4. * x[0] * x[1] + std::f64::consts::TAU),
                (1, 1, 4. * x[1] * x[1] - radial),
                (2, 2, 1.),
            ],
        }))
    }
}

#[test]
fn projected_true_limit_cycle_retains_actual_motion_and_transverse_phase_plane() {
    let mut options = ShootingOptions::with_scales(vec![1.; 3]);
    options.time.method = IntegrationMethod::ConstrainedTrapezoidal;
    options.time.charge_rank = Some(2);
    options.time.newton.absolute_tolerance = 1e-13;
    options.time.newton.relative_tolerance = 0.;
    options.newton.absolute_tolerance = 1e-11;
    options.newton.relative_tolerance = 0.;
    let n = 128;
    // Independent implicit-trapezoidal circle identity: each step rotates by
    // 2atan(omega*h/2). The exact discrete period closes the unit circle.
    let period = n as f64 / std::f64::consts::PI * (std::f64::consts::PI / n as f64).tan();
    let orbit = autonomous_pss(
        &ProjectedHopf,
        &[1., 0., 5e-12],
        period,
        [0.8, 1.2],
        &[1., 0., 0.],
        &[0., 1., 0.],
        n,
        &options,
    )
    .unwrap();
    assert_eq!(orbit.shooting_iterations, 0);
    let projection = orbit.trajectory.initial_projection.as_ref().unwrap();
    assert!(projection.scaled_state_change > 1e-12);
    for (i, x) in orbit.trajectory.states.iter().enumerate() {
        let angle = std::f64::consts::TAU * i as f64 / n as f64;
        assert!((x[0] - angle.cos()).abs() < 1e-11);
        assert!((x[1] + angle.sin()).abs() < 1e-11);
        assert_eq!(x[2], 0.);
    }
    assert!(orbit.trajectory.states[n / 2][0] < -0.99);
    validate_periodic_orbit(&ProjectedHopf, &orbit, &options.time).unwrap();
}
