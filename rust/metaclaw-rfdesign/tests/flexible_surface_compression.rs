#![cfg(feature = "flexible-numerics")]
use metaclaw_rfdesign::flexible_surface::{C, compile, compressed, operator, rows};
#[test]
fn compression_preserves_near_blocks_and_refuses_corrupt_storage_or_budget() {
    let dense = vec![C(1., 0.); 24 * 24];
    let near = compressed::store(
        (0..24).collect(),
        (0..24).collect(),
        dense.clone(),
        true,
        false,
        1e-8,
        100000,
        &|| false,
    )
    .unwrap();
    assert!(near.right.is_none());
    assert_eq!(near.left, dense);
    assert!(
        compressed::store(
            (0..24).collect(),
            (0..24).collect(),
            dense.clone(),
            true,
            false,
            1e-8,
            1,
            &|| false
        )
        .is_err()
    );
    let mut far = compressed::store(
        (0..24).collect(),
        (0..24).collect(),
        dense,
        false,
        false,
        1e-8,
        100000,
        &|| false,
    )
    .unwrap();
    assert_eq!(far.rank, 1);
    assert!(far.right.is_some());
    far.left.pop();
    assert!(compressed::action(&[far], 24, &vec![C(1., 0.); 24], &|| false).is_err());
}
#[test]
fn row_and_compression_refusals_do_not_start_local_integration() {
    let d = compile::compile(&compile::Config {
        max_step_m: 0.02,
        ..Default::default()
    })
    .unwrap();
    let rows = [0];
    assert!(
        rows::assemble(
            &d,
            &rows,
            2.4e9,
            C(2.2, 0.),
            2,
            192,
            "trace",
            1,
            &mut operator::local,
            &|| false
        )
        .is_err()
    );
    let e = rows::assemble(
        &d,
        &rows,
        2.4e9,
        C(2.2, 0.),
        2,
        192,
        "trace",
        1000000,
        &mut operator::local,
        &|| true,
    )
    .unwrap_err();
    assert_eq!(e.code, "cancelled");
    let e = compressed::store(
        vec![0],
        vec![0],
        vec![C(1., 0.)],
        false,
        false,
        1e-8,
        100000,
        &|| true,
    )
    .unwrap_err();
    assert_eq!(e.code, "cancelled");
}
