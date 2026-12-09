#![cfg(feature = "flexible-superlu")]
use metaclaw_rfdesign::flexible_surface::{C, ilu, preconditioner};
use std::cell::Cell;
fn matrix() -> ilu::CscMatrix {
    ilu::CscMatrix {
        n: 3,
        column_offsets: vec![0, 2, 5, 7],
        rows: vec![0, 1, 0, 1, 2, 1, 2],
        values: vec![
            C(4., 1.),
            C(1., 0.),
            C(1., 0.),
            C(3., -1.),
            C(1., 0.),
            C(1., 0.),
            C(2., 1.),
        ],
    }
}
#[test]
fn original_policy_scope_and_sparse_inventory_are_strict() {
    assert!(ilu::Policy::parse(preconditioner::POLICY).is_err());
    let mut a = matrix();
    a.rows[1] = 0;
    assert!(a.validate().is_err());
    let mut a = matrix();
    a.values[1] = C(f64::NAN, 0.);
    assert!(a.validate().is_err());
    let mut a = ilu::CscMatrix {
        n: 2,
        column_offsets: vec![0, 1, 2],
        rows: vec![1, 0],
        values: vec![C(1., 0.); 2],
    };
    let original = a.values.clone();
    assert!(a.add_existing_diagonal(0.01).is_err());
    assert_eq!(a.values, original);
    assert_eq!(
        ilu::native_allocation_estimate(20, 8, 3, 1).unwrap(),
        ilu::native_allocation_estimate(20, 8, 3, 159).unwrap()
    );
    assert!(
        ilu::native_allocation_estimate(20, 8, 3, 161).unwrap()
            > ilu::native_allocation_estimate(20, 8, 3, 1).unwrap()
    );
}
#[test]
fn native_factor_reuse_and_explicit_idempotent_close() {
    let mut factor = ilu::Factor::build(
        matrix(),
        ilu::Policy::parse(ilu::EQUILIBRATED).unwrap(),
        8,
        128 << 20,
        None,
        &|| false,
    )
    .unwrap();
    let b = vec![C(1., 2.), C(2., 1.), C(3., -1.)];
    let a = factor.solve(&b, &|| false).unwrap();
    let again = factor.solve(&b, &|| false).unwrap();
    assert_eq!(a, again);
    assert_eq!(factor.inverse_probes.len(), 3);
    assert!(
        factor
            .inverse_probes
            .iter()
            .all(|p| p.shifted_preconditioner_inverse_relative_defect < 1e-12)
    );
    let perms = factor.permutations().unwrap();
    assert_eq!(perms.0.len(), 3);
    let report = factor.allocation_report();
    assert!(report.allocated_bytes > 0);
    assert!(report.peak_allocated_bytes >= report.allocated_bytes);
    let closed = factor.close().unwrap();
    assert!(closed.closed);
    assert_eq!(closed.allocations.remaining_allocations, 0);
    assert!(closed.allocations.released_bytes > 0);
    assert!(factor.close().unwrap().already_closed);
    assert!(factor.solve(&b, &|| false).is_err());
}
#[test]
fn cancellation_after_factor_and_during_probes_releases_native_owner() {
    let initial = ilu::live_native_owners();
    let calls = Cell::new(0);
    let result = ilu::Factor::build(
        matrix(),
        ilu::Policy::parse(ilu::BASE).unwrap(),
        8,
        128 << 20,
        None,
        &|| {
            calls.set(calls.get() + 1);
            calls.get() >= 3
        },
    );
    assert_eq!(result.err().unwrap().code, "cancelled");
    assert_eq!(ilu::live_native_owners(), initial);
    let result = ilu::Factor::build(
        matrix(),
        ilu::Policy::parse(ilu::BASE).unwrap(),
        8,
        128 << 20,
        Some(&[C::ZERO; 3]),
        &|| false,
    );
    assert!(result.is_err());
    assert_eq!(ilu::live_native_owners(), initial);
}
#[test]
fn preflight_denies_without_native_allocation_and_no_policy_fallback() {
    let initial = ilu::live_native_owners();
    assert!(
        ilu::Factor::build(
            matrix(),
            ilu::Policy::parse(ilu::BASE).unwrap(),
            8,
            1024,
            None,
            &|| false
        )
        .is_err()
    );
    let mut p = ilu::Policy::parse(ilu::BASE).unwrap();
    p.pivot_threshold = 0.7;
    assert!(ilu::Factor::build(matrix(), p, 8, 128 << 20, None, &|| false).is_err());
    assert_eq!(ilu::live_native_owners(), initial);
}
#[test]
fn sparse_block_assembly_rejects_overlap_and_compressed_selected_block() {
    let ids = [0, 1];
    let values = [C(1., 0.), C(2., 0.), C(3., 0.), C(4., 0.)];
    let dense = preconditioner::BlockView {
        rows: &ids,
        columns: &ids,
        left: &values,
        right: None,
        rank: 0,
    };
    let a = ilu::CscMatrix::from_blocks(2, &[dense], &[true], 1 << 20, &|| false).unwrap();
    assert_eq!(a.rows, vec![0, 1, 0, 1]);
    assert_eq!(a.values, vec![values[0], values[2], values[1], values[3]]);
    assert!(
        ilu::CscMatrix::from_blocks(2, &[dense, dense], &[true, true], 1 << 20, &|| false).is_err()
    );
    let compressed = preconditioner::BlockView {
        right: Some(&values),
        ..dense
    };
    assert!(ilu::CscMatrix::from_blocks(2, &[compressed], &[true], 1 << 20, &|| false).is_err());
}
#[test]
fn sparse_equilibration_and_cancel_keep_shape_contract() {
    let mut a = matrix();
    let (r, c) = a.equilibrate(&|| false).unwrap();
    assert_eq!(r.len(), 3);
    assert_eq!(c.len(), 3);
    let mut zero = ilu::CscMatrix {
        n: 2,
        column_offsets: vec![0, 1, 2],
        rows: vec![0, 1],
        values: vec![C::ZERO, C(1., 0.)],
    };
    assert!(zero.equilibrate(&|| false).is_err());
    assert_eq!(a.equilibrate(&|| true).unwrap_err().code, "cancelled");
}
