use metaclaw_harp::whole_device::training_run::{Error, Limits, TrainingRun};
use serde_json::Value;
#[path = "../tools/reconstruction_replay.rs"]
#[allow(dead_code)]
mod helper;
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/whole-device-training-original-01.json"
    ))
    .unwrap()
}
fn limits() -> Limits<'static> {
    Limits {
        rank_budgets: &[8],
        maximum_workspace_bytes: 256 << 20,
        maximum_basis_bytes: 1 << 20,
        block_columns: 3,
        ..Limits::default()
    }
}
#[test]
fn policy_rejects_heldout_duplicate_budget_and_wrong_owner_without_propagation() {
    let v = fixture();
    let p = helper::prepared::prepared(&v["request"], None);
    let d = helper::prepared::descriptor(&p);
    let w = helper::width(&d, &p);
    let b = helper::prepared::bounds(&v);
    for widths in [&[10.5][..], &[12.][..], &[9.5, 9.5][..], &[][..]] {
        assert_eq!(
            TrainingRun::prepare(&w, &p, &b, widths, 8, limits(), || false).err(),
            Some(Error::Policy)
        );
    }
    assert_eq!(
        TrainingRun::prepare(&w, &p, &b, &[9.5], 16, limits(), || false).err(),
        Some(Error::Policy)
    );
    assert_eq!(
        TrainingRun::prepare(
            &w,
            &p,
            &b,
            &[9.5],
            8,
            Limits {
                maximum_workspace_bytes: 1,
                ..limits()
            },
            || false
        )
        .err(),
        Some(Error::Budget)
    );
    let another = helper::prepared::prepared(&v["request"], None);
    assert_eq!(
        TrainingRun::prepare(&w, &another, &b, &[9.5], 8, limits(), || false).err(),
        Some(Error::Owner)
    );
}
#[test]
fn altered_source_operator_and_out_of_order_width_fail_before_any_steps() {
    let v = fixture();
    let p = helper::prepared::prepared(&v["request"], None);
    let d = helper::prepared::descriptor(&p);
    let w = helper::width(&d, &p);
    let b = helper::prepared::bounds(&v);
    for mutation in 0..4 {
        let mut run = TrainingRun::prepare(&w, &p, &b, &[9.5], 8, limits(), || false).unwrap();
        let mut current = helper::prepared::prepared(&v["request"], Some(9.5));
        match mutation {
            0 => current.pulse[0] += 0.1,
            1 => current.ca[0] *= 0.5,
            2 => current.dt *= 0.9,
            _ => (),
        }
        let mut calls = 0;
        assert!(
            run.run_cpu(
                if mutation == 3 { 10. } else { 9.5 },
                &current,
                |_| {
                    calls += 1;
                    Ok(())
                },
                || false
            )
            .is_err()
        );
        assert_eq!(calls, 0);
        assert_eq!(run.failure().unwrap().1.completed_steps, 0);
        assert!(!run.complete());
        assert_eq!(
            run.run_cpu(9.5, &current, |_| Ok(()), || false).err(),
            Some(Error::Poisoned)
        );
        assert_eq!(run.finish(|| false).err(), Some(Error::Poisoned));
    }
}
#[test]
fn sink_failure_poison_prevents_reusing_partial_pods_and_retains_cost() {
    let v = fixture();
    let mut p = helper::prepared::prepared(&v["request"], None);
    p.pulse.truncate(3);
    let d = helper::prepared::descriptor(&p);
    let w = helper::width(&d, &p);
    let b = helper::prepared::bounds(&v);
    let mut current = helper::prepared::prepared(&v["request"], Some(9.5));
    current.pulse.truncate(3);
    let mut run = TrainingRun::prepare(&w, &p, &b, &[9.5], 8, limits(), || false).unwrap();
    assert_eq!(
        run.run_cpu(9.5, &current, |_| Err("disk refused".into()), || false)
            .err(),
        Some(Error::Output("disk refused".into()))
    );
    let failed = run.failure().unwrap();
    assert_eq!(failed.1.completed_steps, 3);
    assert_eq!(failed.1.snapshots, 1);
    assert!(failed.1.complete_s >= failed.1.propagation_s);
    assert!(run.records().is_empty());
    assert_eq!(run.finish(|| false).err(), Some(Error::Poisoned));
}
#[test]
fn fresh_cpu_state_counters_and_repeated_training_are_exact() {
    let v = fixture();
    let mut p = helper::prepared::prepared(&v["request"], None);
    p.pulse.truncate(3);
    let d = helper::prepared::descriptor(&p);
    let w = helper::width(&d, &p);
    let b = helper::prepared::bounds(&v);
    let mut current = helper::prepared::prepared(&v["request"], Some(9.5));
    current.pulse.truncate(3);
    let one = || {
        let mut run = TrainingRun::prepare(&w, &p, &b, &[9.5], 8, limits(), || false).unwrap();
        assert!(!run.complete());
        let mut calls = 0;
        let output = run
            .run_cpu(
                9.5,
                &current,
                |s| {
                    calls += 1;
                    assert_eq!(s.clock.completed_steps, 3);
                    Ok(())
                },
                || false,
            )
            .unwrap();
        assert_eq!(calls, 1);
        assert!(run.complete());
        assert_eq!(output.port[4], 3.);
        assert_eq!(output.record.clocks[0].magnetic_s, 2.5 * p.dt);
        assert_eq!(
            run.run_cpu(9.5, &current, |_| Ok(()), || false).err(),
            Some(Error::Complete)
        );
        (output, run.finish(|| false).unwrap())
    };
    let (a, at) = one();
    let (b, bt) = one();
    assert_eq!(a.port, b.port);
    assert_eq!(a.port_dft, b.port_dft);
    assert_eq!(a.history, b.history);
    assert_eq!(at.electric, bt.electric);
    assert_eq!(at.magnetic, bt.magnetic);
    assert_eq!(at.electric_record.snapshots, 1);
    assert_eq!(at.magnetic_record.snapshots, 1);
}
#[test]
fn cancellation_and_deadline_publish_no_completed_basis() {
    let v = fixture();
    let p = helper::prepared::prepared(&v["request"], None);
    let d = helper::prepared::descriptor(&p);
    let w = helper::width(&d, &p);
    let b = helper::prepared::bounds(&v);
    assert_eq!(
        TrainingRun::prepare(&w, &p, &b, &[9.5], 8, limits(), || true).err(),
        Some(Error::Cancelled)
    );
    assert_eq!(
        TrainingRun::prepare(
            &w,
            &p,
            &b,
            &[9.5],
            8,
            Limits {
                seconds: f64::MIN_POSITIVE,
                ..limits()
            },
            || false
        )
        .err(),
        Some(Error::Deadline)
    );
    let mut run = TrainingRun::prepare(&w, &p, &b, &[10.], 8, limits(), || false).unwrap();
    assert_eq!(
        run.run_cpu(10., &p, |_| Ok(()), || true).err(),
        Some(Error::Cancelled)
    );
    assert_eq!(run.failure().unwrap().1.completed_steps, 0);
    assert_eq!(run.finish(|| false).err(), Some(Error::Poisoned));
}
