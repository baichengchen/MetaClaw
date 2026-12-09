use metaclaw_rfdesign::flexible_surface::{C, Error, Result, Vec3};
#[allow(dead_code)]
#[path = "../src/flexible_surface/iterative.rs"]
mod iterative;
#[allow(dead_code)]
#[path = "../src/flexible_surface/preconditioner.rs"]
mod preconditioner;
use std::cell::Cell;
fn config() -> iterative::Config {
    iterative::Config {
        restart: 2,
        max_iterations: 9,
        relative_tolerance: 1e-10,
        max_bytes: 1 << 20,
    }
}
#[test]
fn legacy_inner_budget_and_true_residual_remain_distinct() {
    let mut action = |x: &[C]| {
        Ok(vec![
            x[0] * 2. + x[1],
            x[1] * 3. + x[2],
            x[2] * 5. + x[0] * 0.5,
        ])
    };
    let mut c = config();
    c.max_iterations = 3;
    c.restart = 1;
    let rhs = vec![C(1., 1.); 3];
    let mut seen = vec![];
    let result = iterative::solve(&rhs, c, &mut action, None, &|| false, &mut |i, r| {
        seen.push((i, r));
        Ok(())
    })
    .unwrap();
    assert_eq!(result.iterations, 3);
    assert_eq!(result.exit_code, 3);
    assert_eq!(seen.len(), 3);
    assert!(result.true_relative_residual > c.relative_tolerance);
    assert!(
        (result.true_relative_residual
            - iterative::relative_residual(&rhs, &result.solution, &mut action, &|| false)
                .unwrap())
        .abs()
            < 1e-15
    );
}
#[test]
fn gmres_admission_and_zero_rhs_never_call_action() {
    let mut forbidden = |_: &[C]| -> Result<Vec<C>> { panic!("Action before admission") };
    let mut c = config();
    c.max_bytes = 1;
    assert!(
        iterative::solve(
            &[C(1., 0.)],
            c,
            &mut forbidden,
            None,
            &|| false,
            &mut |_, _| Ok(())
        )
        .is_err()
    );
    assert_eq!(
        iterative::solve(
            &[C::ZERO],
            config(),
            &mut forbidden,
            None,
            &|| false,
            &mut |_, _| Ok(())
        )
        .unwrap()
        .iterations,
        0
    );
    c = config();
    c.relative_tolerance = f64::NAN;
    assert!(
        iterative::solve(
            &[C(1., 0.)],
            c,
            &mut forbidden,
            None,
            &|| false,
            &mut |_, _| Ok(())
        )
        .is_err()
    );
}
#[test]
fn gmres_cancels_after_progress_and_rejects_bad_actions() {
    let flag = Cell::new(false);
    let mut identity = |x: &[C]| Ok(x.to_vec());
    let error = iterative::solve(
        &[C(1., 2.), C(3., 0.)],
        config(),
        &mut identity,
        None,
        &|| flag.get(),
        &mut |_, _| {
            flag.set(true);
            Ok(())
        },
    )
    .unwrap_err();
    assert_eq!(error.code, "cancelled");
    let mut bad = |_: &[C]| Ok(vec![C(f64::NAN, 0.)]);
    assert!(
        iterative::solve(
            &[C(1., 0.)],
            config(),
            &mut bad,
            None,
            &|| false,
            &mut |_, _| Ok(())
        )
        .is_err()
    );
    let mut zero = |x: &[C]| Ok(vec![C::ZERO; x.len()]);
    assert!(
        iterative::solve(
            &[C(1., 0.)],
            config(),
            &mut identity,
            Some(&mut zero),
            &|| false,
            &mut |_, _| Ok(())
        )
        .is_err()
    );
}
#[test]
fn exact_band_pivots_and_singular_refusal() {
    let entries = [
        (1, 0, C(2., 1.)),
        (0, 1, C(1., 0.)),
        (1, 1, C(3., 0.)),
        (2, 1, C(1., 0.)),
        (1, 2, C(1., 0.)),
        (2, 2, C(4., 0.)),
    ];
    let factor = preconditioner::BandedNearFactor::from_entries(
        3,
        &entries,
        &[0, 1, 2],
        1,
        1,
        1 << 20,
        &|| false,
    )
    .unwrap();
    let rhs = [C(2., 0.), C(11., 1.), C(14., 0.)];
    let result = factor.solve(&rhs, &|| false).unwrap();
    for (a, b) in result.iter().zip([C(1., 0.), C(2., 0.), C(3., 0.)]) {
        assert!((*a - b).abs() < 1e-13);
    }
    assert!(!factor.diagnostics.full_matrix_allocated);
    assert!(
        preconditioner::BandedNearFactor::from_entries(2, &[], &[0, 1], 1, 1, 1 << 20, &|| false)
            .is_err()
    );
    assert_eq!(factor.solve(&rhs, &|| true).unwrap_err().code, "cancelled");
}
#[test]
fn block_partition_refuses_duplicate_incomplete_and_budget() {
    use preconditioner::{BandedNearFactor as F, BlockView};
    let row = [0];
    let col = [0];
    let value = [C(1., 0.)];
    let block = BlockView {
        rows: &row,
        columns: &col,
        left: &value,
        right: None,
        rank: 0,
    };
    assert!(F::from_blocks(&[block, block], &[0], 0, 0, 1 << 20, &|| false).is_err());
    assert!(F::from_blocks(&[block], &[0, 1], 1, 1, 1 << 20, &|| false).is_err());
    assert!(F::from_blocks(&[block], &[0], 0, 0, 1, &|| false).is_err());
    assert!(F::from_blocks(&[block], &[1], 0, 0, 1 << 20, &|| false).is_err());
}
#[test]
fn block_equilibration_cancel_is_observed_inside_work() {
    let values = vec![C(1., 0.); 16];
    let ids = vec![0, 1, 2, 3];
    let block = preconditioner::BlockView {
        rows: &ids,
        columns: &ids,
        left: &values,
        right: None,
        rank: 0,
    };
    let calls = Cell::new(0);
    let result =
        preconditioner::BandedNearFactor::from_blocks(&[block], &ids, 3, 3, 1 << 20, &|| {
            calls.set(calls.get() + 1);
            calls.get() >= 4
        });
    assert_eq!(result.err().unwrap().code, "cancelled");
}
#[test]
fn plan_retains_geometric_floor_and_refuses_impossible_budget() {
    let groups = [2, 2];
    let bounds = [([0.; 3], [1.; 3]), ([0.; 3], [1.; 3])];
    let mut input = preconditioner::PlanInput {
        group_sizes: &groups,
        bounds: &bounds,
        n: 4,
        budget: 128 * 1024 * 1024,
        operator_upper: 256,
        persistent: 0,
        restart: 40,
        thickness: 0.25,
        operation_workspace: 0,
        direct_blocks: true,
    };
    let plan = preconditioner::plan(&input).unwrap();
    assert!(plan.mask.iter().all(|v| *v));
    assert_eq!(plan.nnz, 16);
    assert_eq!(plan.lower_bandwidth, 3);
    input.budget = 100;
    assert!(preconditioner::plan(&input).is_err());
}
