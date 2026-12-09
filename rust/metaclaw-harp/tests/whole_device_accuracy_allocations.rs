//! Allocation count only inside residual calls, including a refusal.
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

use metaclaw_harp::whole_device::{
    accuracy::{FrozenEvidence, ResidualInput},
    preparation::{AffineCoefficients, CoefficientsInput, Limits},
    response::Complex64,
};
#[test]
fn qr_residual_calls_reuse_caller_storage_and_allocate_nothing() {
    let model = AffineCoefficients::prepare_exact_piecewise_affine(
        CoefficientsInput {
            knots: &[0., 1.],
            masses: &[1., 2.],
            intrinsic_losses: &[0.1, 0.2],
            skew: &[0.],
            terminal: &[1.],
            z0: 50.,
            family_id: "allocation-fixture",
            frequency_band_hz: [0.01, 10.],
            full_dimension: 3,
            accuracy_scope: "unqualified",
        },
        Limits::default(),
    )
    .unwrap();
    let proof = FrozenEvidence::bind_offline_evidence(
        &model,
        &[ResidualInput {
            interval: [0., 1.],
            rows: 2,
            values: &[1., 0.2, 0.3, 0.4, 0.5, 0.6, 0., 0.1, 0.3, 0.7, 0.2, 0.5],
        }],
        None,
        4096,
    )
    .unwrap();
    let mut features = [Complex64::default(); 6];
    let mut products = [Complex64::default(); 6];
    let state = [Complex64::new(0.3, -0.1)];
    ALLOCATIONS.with(|v| v.set(0));
    TRACK.with(|v| v.set(true));
    for i in 0..128 {
        assert!(
            proof
                .residual_norm(
                    0.3,
                    0.01 + i as f64 * 0.01,
                    &state,
                    &mut features,
                    &mut products
                )
                .unwrap()
                .is_finite()
        );
    }
    assert!(
        proof
            .residual_norm(2., 0.1, &state, &mut features, &mut products)
            .is_err()
    );
    TRACK.with(|v| v.set(false));
    assert_eq!(ALLOCATIONS.with(Cell::get), 0);
}
