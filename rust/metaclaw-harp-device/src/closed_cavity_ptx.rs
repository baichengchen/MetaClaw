//! Closed-cavity FP64 Yee stages. The host establishes identity CPML over
//! every axis and replaces widths with their finite reciprocals at admission.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, stdarch_nvptx))]

#[cfg(target_arch = "nvptx64")]
#[path = "float64/yee_view.rs"]
mod yee_view;

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::yee_view::YeeView;
    use core::{arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x}, slice};
    use metaclaw_harp::{Layout, float64};

    #[inline(always)]
    fn index() -> usize {
        // SAFETY: Read-only kernel special registers.
        unsafe { (_block_idx_x() as usize) * (_block_dim_x() as usize) + _thread_idx_x() as usize }
    }

    #[inline(always)]
    unsafe fn coefficients<'a>(v: &YeeView, l: &Layout) -> float64::Coefficients<'a> {
        let ne = l.count(true);
        // SAFETY: The scene owner validates all extents and lifetimes. The
        // closed stages do not inspect profiles or history buffers.
        unsafe {
            float64::Coefficients {
                widths: slice::from_raw_parts(v.widths, (l.v[0] + l.v[1] + l.v[2]) as usize),
                sh: slice::from_raw_parts(v.sh, l.count(false)),
                ie: slice::from_raw_parts(v.ie, ne),
                ca: slice::from_raw_parts(v.ca, ne + 1),
                cb: slice::from_raw_parts(v.cb, ne + 1),
                profiles: &[],
                pec: slice::from_raw_parts(v.pec, ne),
            }
        }
    }

    /// # Safety
    /// Identity CPML from zero state. One writer per H value, with E immutable.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_h_closed(v: *const YeeView) {
        // SAFETY: All arrays belong to the scene graph; the launch is ordered.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = index();
            if t >= l.count(false) {
                return;
            }
            let c = coefficients(v, l);
            let (axis, q) = l.decode32(t, false);
            *v.h.add(t) = float64::update_h_decoded(
                axis, q, t, l, v.dt, &c, slice::from_raw_parts(v.e, l.count(true)),
                *v.h.add(t), [0.; 2], Some(c.widths), true,
            ).value;
        }
    }

    /// # Safety
    /// One writer per E edge. The final entry in each loss array stores the
    /// bulk coefficient; the byte mask distinguishes bulk, PEC and exceptions.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_e_closed(v: *const YeeView) {
        // SAFETY: All arrays belong to the scene graph; H has completed.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = index();
            let n = l.count(true);
            if t >= n {
                return;
            }
            let c = coefficients(v, l);
            let loss_index = match c.pec[t] {
                0 => n,
                1 => { *v.e.add(t) = 0.; return; }
                _ => t,
            };
            let (axis, q) = l.decode32(t, true);
            *v.e.add(t) = float64::update_e_with_loss(
                axis, q, t, l, &c, slice::from_raw_parts(v.h, l.count(false)),
                *v.e.add(t), [0.; 2], Some(c.widths), true,
                Some([c.ca[loss_index], c.cb[loss_index]]),
            ).value;
        }
    }
}

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: An invalid device contract must abort the launch.
    unsafe { core::arch::nvptx::trap() }
}
