use metaclaw_harp::whole_device::{
    pod::{Limits as PodLimits, StreamingPod},
    training::{Limits, SnapshotBatch, TrainingError, port_gradient},
};
use serde_json::Value;
#[path = "../tools/training_replay.rs"]
#[allow(dead_code)]
mod replay;
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/whole-device-training-original-01.json"
    ))
    .unwrap()
}
#[test]
fn original_protected_capacitive_direction_is_exact_and_visible_to_port() {
    let v = fixture();
    let p = replay::prepared(&v["request"], None);
    let d = replay::descriptor(&p);
    let gradient = port_gradient(&d, &replay::bounds(&v), 1 << 20, || false).unwrap();
    let mut original = vec![0.; d.dimension()];
    for (i, x) in v["gradient_indices"]
        .as_array()
        .unwrap()
        .iter()
        .zip(replay::values(&v["gradient_values"]))
    {
        original[i.as_u64().unwrap() as usize] = x;
    }
    assert_eq!(gradient, original);
    let voltage = d
        .terminal()
        .iter()
        .zip(&gradient)
        .map(|(b, z)| b * z)
        .sum::<f64>();
    assert!((voltage - 1.).abs() < 1e-12);
    assert_eq!(
        port_gradient(&d, &[], 1 << 20, || false).err(),
        Some(TrainingError::Shape)
    );
    assert_eq!(
        port_gradient(&d, &replay::bounds(&v), 1, || false).err(),
        Some(TrainingError::Budget)
    );
    assert_eq!(
        port_gradient(&d, &replay::bounds(&v), 1 << 20, || true).err(),
        Some(TrainingError::Cancelled)
    );
    let whole = core::array::from_fn(|i| {
        if i % 2 == 0 {
            p.mesh.axes[i / 2][0]
        } else {
            *p.mesh.axes[i / 2].last().unwrap()
        }
    });
    assert_eq!(
        port_gradient(&d, &[whole], 1 << 20, || false).err(),
        Some(TrainingError::Terminal)
    );
    let mut invalid = replay::bounds(&v);
    invalid[0][0] = f64::NAN;
    assert_eq!(
        port_gradient(&d, &invalid, 1 << 20, || false).err(),
        Some(TrainingError::Shape)
    );
}
#[test]
fn cancelled_or_nonfinite_snapshot_has_no_visible_partial_column() {
    let v = fixture();
    let p = replay::prepared(&v["request"], None);
    let d = replay::descriptor(&p);
    let dt = v["dt"].as_f64().unwrap();
    let steps = v["steps"].as_u64().unwrap() as usize;
    let mut batch = SnapshotBatch::prepare(
        &d,
        &p.mesh,
        &p.indices,
        &p.g_geometry,
        dt,
        steps,
        8e9,
        Limits::default(),
    )
    .unwrap();
    let mut e = replay::fields(p.mesh.mass.len(), 0, false);
    let h = replay::fields(p.mesh.sh.len(), 0, true);
    let step = batch.next_step().unwrap();
    assert_eq!(
        batch
            .append(&e, &h, step + 1, (step + 1) as f64, || false)
            .err(),
        Some(TrainingError::Clock)
    );
    assert_eq!(
        batch.append(&e, &h, step, step as f64 + 1., || false).err(),
        Some(TrainingError::Clock)
    );
    let mut polls = 0;
    assert_eq!(
        batch
            .append(&e, &h, step, step as f64, || {
                polls += 1;
                polls == 5
            })
            .err(),
        Some(TrainingError::Cancelled)
    );
    assert_eq!(batch.columns(), 0);
    assert_eq!(batch.snapshots(), 0);
    let index = d.electric_indices()[0];
    let original = e[index];
    e[index] = f32::NAN;
    assert_eq!(
        batch.append(&e, &h, step, step as f64, || false).err(),
        Some(TrainingError::NonFinite)
    );
    assert_eq!(batch.snapshots(), 0);
    e[index] = original;
    let clock = batch.append(&e, &h, step, step as f64, || false).unwrap();
    assert_eq!(clock.electric_s, step as f64 * dt);
    assert_eq!(clock.magnetic_s, (step as f64 - 0.5) * dt);
    let mut ef = vec![0.; d.electric_indices().len()];
    let mut hf = vec![0.; d.magnetic_indices().len()];
    batch.copy_column(0, &mut ef, &mut hf).unwrap();
    for (a, &i) in ef.iter().zip(d.electric_indices()) {
        assert_eq!(*a, e[i] as f64);
    }
    for (a, &i) in hf.iter().zip(d.magnetic_indices()) {
        assert_eq!(*a, h[i] as f64);
    }
    assert_eq!(
        batch.copy_column(1, &mut ef, &mut hf).err(),
        Some(TrainingError::Shape)
    );
}
#[test]
fn partial_tail_flush_commits_actual_clocks_to_separate_pod_owners() {
    let v = fixture();
    let p = replay::prepared(&v["request"], None);
    let d = replay::descriptor(&p);
    let dt = v["dt"].as_f64().unwrap();
    let steps = v["steps"].as_u64().unwrap() as usize;
    let ne = d.electric_indices().len();
    let nh = d.magnetic_indices().len();
    let mut electric =
        StreamingPod::prepare(ne, 8, &[], 0, 1e-12, PodLimits::default(), || false).unwrap();
    let mut magnetic =
        StreamingPod::prepare(nh, 8, &[], 0, 1e-12, PodLimits::default(), || false).unwrap();
    let mut batch = SnapshotBatch::prepare(
        &d,
        &p.mesh,
        &p.indices,
        &p.g_geometry,
        dt,
        steps,
        8e9,
        Limits {
            block_columns: 3,
            ..Limits::default()
        },
    )
    .unwrap();
    let mut sample = 0;
    while let Some(step) = batch.next_step() {
        let e = replay::fields(p.mesh.mass.len(), sample, false);
        let h = replay::fields(p.mesh.sh.len(), sample, true);
        batch.append(&e, &h, step, step as f64, || false).unwrap();
        sample += 1;
        assert!(!batch.complete());
        if batch.columns() == 3 || step == steps {
            batch
                .flush_to(&mut electric, &mut magnetic, || false)
                .unwrap();
        }
    }
    assert!(batch.complete());
    assert_eq!(batch.snapshots(), 8);
    assert_eq!(electric.record().snapshots, 8);
    assert_eq!(magnetic.record().snapshots, 8);
}
#[test]
fn partially_failed_pod_pair_poisoned_and_changed_operator_refused() {
    let v = fixture();
    let p = replay::prepared(&v["request"], None);
    let d = replay::descriptor(&p);
    let mut batch = SnapshotBatch::prepare(
        &d,
        &p.mesh,
        &p.indices,
        &p.g_geometry,
        p.dt,
        10,
        8e9,
        Limits::default(),
    )
    .unwrap();
    let e = replay::fields(p.mesh.mass.len(), 0, false);
    let h = replay::fields(p.mesh.sh.len(), 0, true);
    batch.append(&e, &h, 10, 10., || false).unwrap();
    let mut electric = StreamingPod::prepare(
        d.electric_indices().len(),
        8,
        &[],
        0,
        1e-12,
        PodLimits::default(),
        || false,
    )
    .unwrap();
    let mut wrong =
        StreamingPod::prepare(10, 8, &[], 0, 1e-12, PodLimits::default(), || false).unwrap();
    assert!(batch.flush_to(&mut electric, &mut wrong, || false).is_err());
    assert_eq!(electric.record().snapshots, 1);
    assert_eq!(wrong.record().snapshots, 0);
    assert!(batch.is_poisoned());
    assert!(!batch.complete());
    assert_eq!(
        batch.flush_to(&mut electric, &mut wrong, || false).err(),
        Some(TrainingError::Poisoned)
    );
    assert_eq!(
        batch.append(&e, &h, 10, 10., || false).err(),
        Some(TrainingError::Poisoned)
    );
    let mut g = p.g_geometry.clone();
    g[0] *= 2.;
    assert!(
        SnapshotBatch::prepare(
            &d,
            &p.mesh,
            &p.indices,
            &g,
            p.dt,
            10,
            8e9,
            Limits::default()
        )
        .is_err()
    );
    assert_eq!(
        SnapshotBatch::prepare(
            &d,
            &p.mesh,
            &p.indices,
            &p.g_geometry,
            p.dt,
            10,
            8e9,
            Limits {
                maximum_workspace_bytes: 1,
                ..Limits::default()
            }
        )
        .err(),
        Some(TrainingError::Budget)
    );
}

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
struct Counted;
thread_local! {static TRACK:Cell<bool>=const{Cell::new(false)};static ALLOCATIONS:Cell<usize>=const{Cell::new(0)};}
fn count() {
    if TRACK.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|v| v.set(v.get() + 1));
    }
}
// SAFETY: All operations forward unchanged pointers/layouts to System.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count(); /* SAFETY: GlobalAlloc caller provides valid layout. */
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        /* SAFETY: Original allocated pointer/layout are forwarded. */
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        count(); /* SAFETY: Original owned pointer/layout/size are forwarded. */
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        count(); /* SAFETY: Valid requested layout is forwarded. */
        unsafe { System.alloc_zeroed(l) }
    }
}
#[global_allocator]
static ALLOCATOR: Counted = Counted;
#[test]
fn native_snapshot_gather_and_readback_reuse_all_storage() {
    let v = fixture();
    let p = replay::prepared(&v["request"], None);
    let d = replay::descriptor(&p);
    let mut batch = SnapshotBatch::prepare(
        &d,
        &p.mesh,
        &p.indices,
        &p.g_geometry,
        p.dt,
        8 * 49,
        8e9,
        Limits::default(),
    )
    .unwrap();
    let e = replay::fields(p.mesh.mass.len(), 0, false);
    let h = replay::fields(p.mesh.sh.len(), 0, true);
    let mut ef = vec![0.; d.electric_indices().len()];
    let mut hf = vec![0.; d.magnetic_indices().len()];
    ALLOCATIONS.with(|v| v.set(0));
    TRACK.with(|v| v.set(true));
    while let Some(step) = batch.next_step() {
        batch.append(&e, &h, step, step as f64, || false).unwrap();
        batch
            .copy_column(batch.columns() - 1, &mut ef, &mut hf)
            .unwrap();
    }
    assert!(batch.append(&e, &h, 1, 1., || false).is_err());
    TRACK.with(|v| v.set(false));
    assert_eq!(ALLOCATIONS.with(Cell::get), 0);
}
