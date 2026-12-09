//! Count real allocator calls only while the reusable evaluator is stepping.
use metaclaw_harp::local_coupling::{LocalEvaluator, LocalOperator};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counted;
thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}
fn count() {
    if TRACK.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|v| v.set(v.get() + 1));
    }
}
// SAFETY: Every operation delegates unchanged pointers/layouts to System.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: GlobalAlloc caller supplies the required valid layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Pointer/layout are forwarded unchanged to their allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        // SAFETY: GlobalAlloc caller owns this live allocation and valid size.
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: Valid layout is forwarded to System.
        unsafe { System.alloc_zeroed(layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Counted = Counted;

#[test]
fn full_and_reduced_steps_reset_and_refusal_allocate_nothing() {
    let op = LocalOperator::prepare(
        2,
        2,
        0.0125,
        &[1., -0.5, 0.25, 1.],
        &[0.13, -0.2],
        &[0.01, 0.02],
    )
    .unwrap();
    let maps = op.project(&[0.6, 0.8], 1).unwrap();
    for reduced in [false, true] {
        let mut evaluator = if reduced {
            LocalEvaluator::reduced(&maps)
        } else {
            LocalEvaluator::full(&op)
        };
        let mut e = [0.1, -0.2];
        let mut h = [0.03, 0.09];
        let z: &[f64] = if reduced { &[0.17] } else { &[] };
        ALLOCATIONS.with(|v| v.set(0));
        TRACK.with(|v| v.set(true));
        evaluator.reset(z).unwrap();
        for _ in 0..100 {
            let out = evaluator.step(&e, &h, &h, 0.3).unwrap();
            e.copy_from_slice(out.electric);
            h.copy_from_slice(out.magnetic);
        }
        assert!(evaluator.step(&e, &h, &h, f64::NAN).is_err());
        TRACK.with(|v| v.set(false));
        assert_eq!(ALLOCATIONS.with(Cell::get), 0);
    }
}
