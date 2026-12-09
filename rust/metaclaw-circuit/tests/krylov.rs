use metaclaw_circuit::{Error, krylov};
use std::cell::Cell;
#[test]
fn right_preconditioned_restart_solves_nonnormal_system_with_true_residual() {
    let n = 12;
    let apply_calls = Cell::new(0);
    let pre_calls = Cell::new(0);
    let apply = |x: &[f64]| {
        apply_calls.set(apply_calls.get() + 1);
        Ok((0..n)
            .map(|i| (2. + i as f64 / 10.) * x[i] + if i + 1 < n { 0.7 * x[i + 1] } else { 0. })
            .collect())
    };
    let exact: Vec<_> = (0..n).map(|i| (i as f64 + 1.).sin()).collect();
    let rhs = apply(&exact).unwrap();
    apply_calls.set(0);
    let options = krylov::Options {
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-13,
        restart: 4,
        ..krylov::Options::default()
    };
    let result = krylov::solve(
        apply,
        |x| {
            pre_calls.set(pre_calls.get() + 1);
            Ok(x.iter()
                .enumerate()
                .map(|(i, v)| v / (2. + i as f64 / 10.))
                .collect())
        },
        &rhs,
        None,
        &options,
    )
    .unwrap();
    assert!(result.true_residual_norm < 1e-10);
    assert!(
        result
            .state
            .iter()
            .zip(exact)
            .all(|(a, b)| (a - b).abs() < 1e-9)
    );
    assert_eq!(result.operator_applications, apply_calls.get());
    assert_eq!(result.preconditioner_applications, pre_calls.get());
    assert!(result.restarts > 1);
}
#[test]
fn small_preconditioned_norm_never_substitutes_for_true_residual() {
    let options = krylov::Options {
        maximum_iterations: 1,
        restart: 1,
        relative_tolerance: 1e-12,
        ..krylov::Options::default()
    };
    let result = krylov::solve(
        |x| Ok(vec![x[0] + 2. * x[1], 4. * x[1]]),
        |x| Ok(x.iter().map(|v| v * 1e-25).collect()),
        &[1., 1.],
        None,
        &options,
    );
    assert!(matches!(result, Err(Error::NonConverged { .. })));
    assert!(
        krylov::solve(
            |x| Ok(x.to_vec()),
            |x| Ok(vec![0.; x.len()]),
            &[1., 2.],
            None,
            &options
        )
        .is_err()
    );
}
#[test]
fn bounded_allocation_and_nonfinite_callbacks_refuse() {
    let called = Cell::new(false);
    let options = krylov::Options {
        maximum_workspace_bytes: 1,
        ..krylov::Options::default()
    };
    assert_eq!(
        krylov::solve(
            |x| {
                called.set(true);
                Ok(x.to_vec())
            },
            |x| Ok(x.to_vec()),
            &[1., 2.],
            None,
            &options
        )
        .unwrap_err(),
        Error::Budget
    );
    assert!(!called.get());
    assert!(krylov::workspace_bytes(2, usize::MAX).is_err());
    assert_eq!(
        krylov::solve(
            |_| Ok(vec![f64::NAN]),
            |x| Ok(x.to_vec()),
            &[1.],
            None,
            &krylov::Options::default()
        )
        .unwrap_err(),
        Error::NonFinite
    );
    let zero = krylov::solve(
        |x| Ok(x.to_vec()),
        |x| Ok(x.to_vec()),
        &[0., 0.],
        None,
        &krylov::Options::default(),
    )
    .unwrap();
    assert_eq!(zero.iterations, 0);
}
