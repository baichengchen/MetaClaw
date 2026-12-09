//! Count real allocator calls only while the reusable evaluator is stepping.
use metaclaw_harp::float64::{
    executor::Direct,
    hybrid::{Hybrid, Plan},
};
#[path = "support/float64_fixture.rs"]
mod support;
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
fn all_three_fp64_modes_advance_reset_cancel_without_allocation() {
    let f = support::Fixture::parse(include_str!("fixtures/hybrid-cpu-oracle-01.json"));
    let plan = Plan::prepare(f.config(true), &f.local, &f.loss).unwrap();
    let maps = plan
        .project(&f.basis, f.raw["rank"].as_u64().unwrap() as usize)
        .unwrap();
    let mut direct = Direct::new(f.config(false), 1 << 20).unwrap();
    let mut full = Hybrid::new(&plan, None, 1 << 20).unwrap();
    let mut reduced = Hybrid::new(&plan, Some(&maps), 1 << 20).unwrap();
    ALLOCATIONS.with(|v| v.set(0));
    TRACK.with(|v| v.set(true));
    direct.advance(12, || false).unwrap();
    direct.reset();
    direct.advance(12, || false).unwrap();
    full.advance(12, || false).unwrap();
    full.reset();
    full.advance(12, || false).unwrap();
    reduced.advance(12, || false).unwrap();
    reduced.reset();
    reduced.advance(12, || false).unwrap();
    direct.reset();
    assert_eq!(direct.advance(12, || true).unwrap(), 0);
    full.reset();
    assert_eq!(full.advance(12, || true).unwrap(), 0);
    reduced.reset();
    assert_eq!(reduced.advance(12, || true).unwrap(), 0);
    TRACK.with(|v| v.set(false));
    assert_eq!(ALLOCATIONS.with(Cell::get), 0);
}
