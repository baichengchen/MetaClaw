//! Suite scene worker for the Direct and local-mode kernel argument lists.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

struct CountedSystem;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn added(bytes: usize) {
    let previous = LIVE.fetch_add(bytes, Relaxed);
    PEAK.fetch_max(previous + bytes, Relaxed);
}

// SAFETY: All pointers and layouts pass directly to System. Accounting uses
// only atomics and changes live bytes only when the allocation operation succeeds.
unsafe impl GlobalAlloc for CountedSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller supplies a valid allocation layout.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            added(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller supplies a valid allocation layout.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            added(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        // SAFETY: The caller supplies a live System allocation and its layout.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: The caller supplies a live System allocation, its layout, and a valid size.
        let ptr = unsafe { System.realloc(ptr, layout, size) };
        if !ptr.is_null() {
            if size >= layout.size() {
                added(size - layout.size());
            } else {
                LIVE.fetch_sub(layout.size() - size, Relaxed);
            }
        }
        ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountedSystem = CountedSystem;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // The suite binds both general profiles to this executable. The first
    // argument after the device selects the CLI that requires both mode PTXs.
    let mode_kernels_supplied = std::env::args_os().nth(4).is_some();
    metaclaw_cuda::scene_worker::run_with_delivery_heap_sample(
        mode_kernels_supplied,
        Some(|| {
            let live = LIVE.load(Relaxed);
            (live, PEAK.load(Relaxed).max(live))
        }),
    )
}
