//! FP32 packed Yee sweeps with a pair of independent FP64 rank-one terminations.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)
)]

#[cfg(target_arch = "nvptx64")]
#[allow(dead_code)]
#[path = "stage.rs"]
mod stage;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: a device contract violation cannot produce a usable result.
    unsafe { core::arch::nvptx::trap() }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use crate::stage::{YeeParams, electric_cell, magnetic_cell};
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

    #[inline(always)]
    fn lane() -> usize {
        // SAFETY: Read-only device registers.
        unsafe { (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize }
    }

    /// # Safety
    /// The admitted packed Yee descriptor covers all magnetic cells.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_mixed_h(p: YeeParams) {
        let i = lane();
        if i < p.layout.count(false) {
            unsafe { magnetic_cell::<true>(&p, i) }
        }
    }

    /// # Safety
    /// The ordered H sweep is complete. Each E has one writer. On terminal
    /// edges Ca=0 and Cb=1 emit the raw curl for the sparse FP64 update.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_mixed_e(p: YeeParams) {
        let i = lane();
        if i < p.layout.count(true) {
            unsafe { electric_cell::<true>(&p, i) }
        }
    }

    #[repr(C)]
    pub struct Terminal {
        e: *mut f32,
        indices: *const usize,
        weights: *const f64,
        ca_cb: *const [f64; 2],
        edges: *mut f64,
        pulse: *const f64,
        state: *mut [f64; 5],
        history: *mut [f64; 3],
        count: usize,
        steps: usize,
        resistance: f64,
    }

    /// # Safety
    /// Exactly two descriptors, non-overlapping live edge sets, allocations
    /// of the declared sizes, and a completed packed E sweep on this stream.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_mixed_terminals(ports: *const Terminal) {
        let port = lane();
        if port >= 2 {
            return;
        }
        unsafe {
            let p = &*ports.add(port);
            let state = &mut *p.state;
            let step = state[4] as usize;
            if step >= p.steps {
                core::arch::nvptx::trap();
            }
            let source = *p.pulse.add(step);
            let previous = state[0];
            let (mut free, mut beta) = (0., 0.);
            for k in 0..p.count {
                let edge = &mut *p.edges.add(k);
                let curl = *p.e.add(*p.indices.add(k));
                let [ca, cb] = *p.ca_cb.add(k);
                *edge = ca * *edge + cb * f64::from(curl);
                let g = *p.weights.add(k);
                free += g * *edge;
                beta += cb * g * g;
            }
            let current = (source - 0.5 * (previous + free)) / (p.resistance + 0.5 * beta);
            let mut voltage = 0.;
            for k in 0..p.count {
                let edge = &mut *p.edges.add(k);
                let g = *p.weights.add(k);
                *edge += (*p.ca_cb.add(k))[1] * g * current;
                voltage += g * *edge;
                *p.e.add(*p.indices.add(k)) = *edge as f32;
            }
            let midpoint = 0.5 * (previous + voltage);
            *state = [voltage, midpoint, current, source, (step + 1) as f64];
            *p.history.add(step) = [midpoint, current, source];
        }
    }
}
