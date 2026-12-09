//! Prospective manufactured checks; no retained transistor maps run here.
use super::*;
#[derive(Clone)]
struct Rotated {
    coupling: f64,
    epsilon: f64,
}
impl DaeModel for Rotated {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let u = std::f64::consts::FRAC_1_SQRT_2;
        out[0] = u * x[0];
        out[1] = u * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let u = std::f64::consts::FRAC_1_SQRT_2;
        let dynamic = x[0] + self.coupling * x[1];
        let algebraic = self.epsilon * x[1];
        out[0] = u * (dynamic + algebraic);
        out[1] = u * (dynamic - algebraic);
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        let u = std::f64::consts::FRAC_1_SQRT_2;
        Ok(Some(crate::JacobianEntries {
            dimension: 2,
            charge: vec![(0, 0, u), (1, 0, u)],
            current: vec![
                (0, 0, u),
                (1, 0, u),
                (0, 1, u * (self.coupling + self.epsilon)),
                (1, 1, u * (self.coupling - self.epsilon)),
            ],
        }))
    }
}
fn options(tolerance: f64, method: IntegrationMethod) -> TimeOptions {
    TimeOptions {
        method,
        charge_rank: Some(1),
        charge_row_basis: vec![vec![1., 1.]],
        state_scales: vec![0.25, 8.],
        equation_scales: vec![0.5, 2.],
        newton: NewtonOptions {
            absolute_tolerance: tolerance,
            relative_tolerance: 0.,
            ..NewtonOptions::default()
        },
        ..TimeOptions::default()
    }
}
fn flow(model: &impl DaeModel, x: &[f64], options: &TimeOptions) -> Trajectory {
    let source = |_: f64, out: &mut [f64]| {
        out.fill(0.);
        Ok(())
    };
    transient(model, &source, x, 0., 0.1, 8, options).unwrap()
}
#[test]
fn zero_update_rotated_scaled_flow_matches_fd_and_exposes_old_mismatch() {
    let model = Rotated {
        coupling: 1000.,
        epsilon: 1.,
    };
    let opts = options(1e-6, IntegrationMethod::ConstrainedTrBdf2);
    let initial = [1., 0.];
    let p = DVector::from_column_slice(&[0., 1e-7]);
    let trajectory = flow(&model, &initial, &opts);
    let derivative = initial_map(&model, &trajectory, &initial, &opts).unwrap();
    assert_eq!(
        derivative.receipt.branch,
        "executed_zero_update_strict_interior_identity"
    );
    assert_eq!(derivative.matrix, DMatrix::identity(2, 2));
    let (transition, _) =
        shooting::flow_derivatives(&model, &trajectory, &initial, &opts, false).unwrap();
    let old = constrained::legacy_projection_jacobian(
        &model,
        &initial,
        &trajectory.states[0],
        trajectory.step_s,
        &opts,
    )
    .unwrap();
    let mut differences = Vec::new();
    for lambda in [1., 0.5] {
        let plus = flow(
            &model,
            &[initial[0] + lambda * p[0], initial[1] + lambda * p[1]],
            &opts,
        );
        let minus = flow(
            &model,
            &[initial[0] - lambda * p[0], initial[1] - lambda * p[1]],
            &opts,
        );
        assert_eq!(
            plus.initial_projection
                .as_ref()
                .unwrap()
                .execution
                .as_ref()
                .unwrap()
                .iterations,
            0
        );
        let fd = (DVector::from_column_slice(plus.states.last().unwrap())
            - DVector::from_column_slice(minus.states.last().unwrap()))
            / (2. * lambda);
        assert!((&transition * &p - &fd).norm() <= 1e-10);
        assert!((&transition * &old * &p - &fd).norm() > 1e-8);
        differences.push(fd);
    }
    assert!((&differences[0] - &differences[1]).norm() < 1e-10);
}
#[test]
fn changed_wellposed_rotated_projection_is_certified_in_normalized_rows() {
    let model = Rotated {
        coupling: 2.,
        epsilon: 1.,
    };
    for method in [
        IntegrationMethod::ConstrainedTrapezoidal,
        IntegrationMethod::ConstrainedTrBdf2,
    ] {
        let opts = options(1e-12, method);
        let x = [1., 0.05];
        let trajectory = flow(&model, &x, &opts);
        let witness = trajectory
            .initial_projection
            .as_ref()
            .unwrap()
            .execution
            .as_ref()
            .unwrap();
        assert!(witness.iterations > 0);
        let derivative = initial_map(&model, &trajectory, &x, &opts).unwrap();
        assert!(derivative.receipt.condition_2.unwrap() <= 1e12);
        assert!(derivative.receipt.relative_backward_residual.unwrap() <= 1e-12);
        let expected = DMatrix::from_row_slice(2, 2, &[1., 0., 0., 0.]);
        assert!((&derivative.matrix - expected).norm() < 1e-10);
        let actual_h = if method == IntegrationMethod::ConstrainedTrBdf2 {
            trbdf2::GAMMA * trajectory.step_s
        } else {
            trajectory.step_s
        };
        assert_eq!(derivative.receipt.interval_s.to_bits(), actual_h.to_bits());
        let epsilon = 1e-5;
        let p = DVector::from_column_slice(&[0.4, 0.7]);
        let plus = flow(
            &model,
            &[x[0] + epsilon * p[0], x[1] + epsilon * p[1]],
            &opts,
        );
        let minus = flow(
            &model,
            &[x[0] - epsilon * p[0], x[1] - epsilon * p[1]],
            &opts,
        );
        let fd = (DVector::from_column_slice(&plus.states[0])
            - DVector::from_column_slice(&minus.states[0]))
            / (2. * epsilon);
        assert!((&derivative.matrix * p - fd).norm() < 1e-9);
    }
}
struct NearlyDependent;
impl DaeModel for NearlyDependent {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], o: &mut [f64]) -> Result<()> {
        o[0] = x[0];
        o[1] = 0.;
        Ok(())
    }
    fn current(&self, x: &[f64], o: &mut [f64]) -> Result<()> {
        o[0] = 0.;
        o[1] = x[0] + 1e-14 * x[1];
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        Ok(Some(crate::JacobianEntries {
            dimension: 2,
            charge: vec![(0, 0, 1.)],
            current: vec![(1, 0, 1.), (1, 1, 1e-14)],
        }))
    }
}
#[test]
fn unresolved_changed_projection_refuses_without_floor_or_pseudoinverse() {
    let opts = TimeOptions {
        method: IntegrationMethod::ConstrainedTrapezoidal,
        charge_rank: Some(1),
        charge_row_basis: vec![vec![1., 0.]],
        ..TimeOptions::default()
    };
    assert!(matches!(
        changed(&NearlyDependent, &[1., 0.], &[1., -1e14], 0.01, &opts),
        Err(Error::Unsupported(_))
    ));
}
#[test]
fn boundary_missing_stale_state_scale_method_and_context_refuse() {
    let model = Rotated {
        coupling: 2.,
        epsilon: 1.,
    };
    let opts = options(1e-6, IntegrationMethod::ConstrainedTrBdf2);
    let initial = [1., 0.];
    let trajectory = flow(&model, &initial, &opts);
    let mut bad = trajectory.clone();
    bad.initial_projection
        .as_mut()
        .unwrap()
        .execution
        .as_mut()
        .unwrap()
        .residual_norm = opts.newton.absolute_tolerance;
    assert!(initial_map(&model, &bad, &initial, &opts).is_err());
    let mut bad = trajectory.clone();
    bad.initial_projection.as_mut().unwrap().execution = None;
    assert!(initial_map(&model, &bad, &initial, &opts).is_err());
    assert!(initial_map(&model, &trajectory, &[1., 1e-9], &opts).is_err());
    let mut wrong = opts.clone();
    wrong.state_scales[0] *= 2.;
    assert!(initial_map(&model, &trajectory, &initial, &wrong).is_err());
    let mut bad = trajectory.clone();
    bad.method = IntegrationMethod::ConstrainedTrapezoidal;
    assert!(initial_map(&model, &bad, &initial, &opts).is_err());
    let mut bad = trajectory.clone();
    bad.initial_projection
        .as_mut()
        .unwrap()
        .execution
        .as_mut()
        .unwrap()
        .interval_s *= 2.;
    assert!(initial_map(&model, &bad, &initial, &opts).is_err());
    let mut bad = trajectory.clone();
    bad.initial_projection
        .as_mut()
        .unwrap()
        .execution
        .as_mut()
        .unwrap()
        .owner_context = Some(crate::PeriodicReferenceContext {
        start_time_s: 0.,
        period_s: 0.1,
        steps: 8,
        method: opts.method,
        purpose: crate::PeriodicPurpose::DrivenShooting,
        physical_spectral: None,
    });
    assert!(initial_map(&model, &bad, &initial, &opts).is_err());
}
#[test]
fn clone_retains_witness_but_legacy_json_does_not_assert_a_branch() {
    let model = Rotated {
        coupling: 2.,
        epsilon: 1.,
    };
    let opts = options(1e-6, IntegrationMethod::ConstrainedTrBdf2);
    let initial = [1., 0.];
    let trajectory = flow(&model, &initial, &opts);
    assert!(initial_map(&model, &trajectory.clone(), &initial, &opts).is_ok());
    let value = serde_json::to_value(&trajectory).unwrap();
    let projection = value["initial_projection"].as_object().unwrap();
    assert_eq!(projection.len(), 5);
    assert!(!projection.contains_key("execution"));
    let saved: Trajectory = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(&saved).unwrap(), value);
    assert!(initial_map(&model, &saved, &initial, &opts).is_err());
}
