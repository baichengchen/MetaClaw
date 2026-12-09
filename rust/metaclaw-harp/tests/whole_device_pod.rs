use metaclaw_harp::whole_device::pod::{Limits, PodError, StreamingPod};
#[path = "../tools/pod_replay.rs"]
mod replay;
#[test]
fn original_incremental_svd_rank_energy_and_separated_subspaces() {
    let fixture =
        serde_json::from_str(include_str!("fixtures/whole-device-pod-original-01.json")).unwrap();
    let result = replay::replay(&fixture).unwrap();
    let records = result["records"].as_array().unwrap();
    assert_eq!(records.len(), 17);
    let tied: Vec<_> = records
        .iter()
        .filter(|r| r["subspace_unique_at_cutoff"] == false)
        .collect();
    assert_eq!(tied.len(), 1);
    assert_eq!(tied[0]["cutoff_gap_relative"], 0.);
}
#[test]
fn dependent_early_qr_column_does_not_erase_later_direction() {
    let mut p = StreamingPod::prepare(8, 4, &[], 0, 1e-12, Limits::default(), || false).unwrap();
    let mut x = vec![0.; 16];
    x[5 * 2 + 1] = 3.;
    let r = p.add(&x, 2, || false).unwrap();
    assert_eq!(r.rank, 1);
    let q = p.basis(None, || false).unwrap();
    assert!((q[5].abs() - 1.).abs() < 1e-14);
    assert!((p.singular_values()[0] - 3.).abs() < 1e-14);
}
#[test]
fn zero_snapshots_and_protected_vectors_keep_original_rank_contract() {
    let mut p =
        StreamingPod::prepare(8, 4, &[0.; 16], 2, 1e-12, Limits::default(), || false).unwrap();
    assert_eq!(p.protected_rank(), 0);
    assert_eq!(p.add(&[0.; 16], 2, || false).unwrap().rank, 0);
    assert!(p.basis(None, || false).unwrap().is_empty());
    let mut seed = vec![0.; 16];
    seed[0] = 1.;
    seed[3] = 1.;
    assert!(matches!(
        StreamingPod::prepare(8, 2, &seed, 2, 1e-12, Limits::default(), || false),
        Err(PodError::ProtectedRank)
    ));
    let mut p = StreamingPod::prepare(8, 4, &seed, 2, 1e-12, Limits::default(), || false).unwrap();
    let x: Vec<_> = (0..32).map(|i| (i as f64 * 0.17).sin()).collect();
    p.add(&x, 4, || false).unwrap();
    assert_eq!(
        p.basis(Some(1), || false).err(),
        Some(PodError::ProtectedRank)
    );
    let q = p.basis(None, || false).unwrap();
    let rank = p.record().rank;
    for row in 0..2 {
        let energy = (0..rank).map(|j| q[row * rank + j].powi(2)).sum::<f64>();
        assert!((energy - 1.).abs() < 1e-13);
    }
}
#[test]
fn rejected_cancelled_and_nonconverged_blocks_leave_committed_state_unchanged() {
    let mut p = StreamingPod::prepare(24, 6, &[], 0, 1e-12, Limits::default(), || false).unwrap();
    let x: Vec<_> = (0..192).map(|i| ((i + 1) as f64 * 0.071).sin()).collect();
    p.add(&x, 8, || false).unwrap();
    let before = p.record();
    let basis = p.basis(None, || false).unwrap();
    let values = p.singular_values().to_vec();
    let mut polls = 0;
    assert_eq!(
        p.add(&x, 8, || {
            polls += 1;
            polls == 4
        })
        .err(),
        Some(PodError::Cancelled)
    );
    assert_eq!(p.record(), before);
    assert_eq!(p.basis(None, || false).unwrap(), basis);
    assert_eq!(p.singular_values(), values);
    let mut invalid = x.clone();
    invalid[0] = f64::NAN;
    assert_eq!(
        p.add(&invalid, 8, || false).err(),
        Some(PodError::NonFinite)
    );
    assert_eq!(p.add(&x, 9, || false).err(), Some(PodError::Shape));
    assert_eq!(p.record(), before);
    let mut bounded = StreamingPod::prepare(
        24,
        6,
        &[],
        0,
        1e-12,
        Limits {
            decomposition_iterations: 1,
            ..Limits::default()
        },
        || false,
    )
    .unwrap();
    assert_eq!(
        bounded.add(&x, 8, || false).err(),
        Some(PodError::Nonconvergence)
    );
    assert_eq!(bounded.record().snapshots, 0);
}
#[test]
fn capacity_update_uses_later_snapshots_and_budget_refuses_before_allocation() {
    let mut p = StreamingPod::prepare(8, 2, &[], 0, 1e-12, Limits::default(), || false).unwrap();
    let mut first = vec![0.; 16];
    first[0] = 1.;
    first[3] = 2.;
    p.add(&first, 2, || false).unwrap();
    let mut next = vec![0.; 16];
    next[10] = 10.;
    next[13] = 20.;
    p.add(&next, 2, || false).unwrap();
    let q = p.basis(None, || false).unwrap();
    assert!(q[10].powi(2) + q[11].powi(2) > 0.999999);
    assert!(q[12].powi(2) + q[13].powi(2) > 0.999999);
    assert!(matches!(
        StreamingPod::prepare(
            8,
            2,
            &[],
            0,
            1e-12,
            Limits {
                maximum_workspace_bytes: 1,
                ..Limits::default()
            },
            || false
        ),
        Err(PodError::Budget)
    ));
    assert!(matches!(
        StreamingPod::prepare(usize::MAX, 2, &[], 0, 1e-12, Limits::default(), || false),
        Err(PodError::Budget)
    ));
    assert!(matches!(
        StreamingPod::prepare(8, 2, &[], 0, f64::NAN, Limits::default(), || false),
        Err(PodError::NonFinite)
    ));
}
