//! Shared full-grid Hybrid stages, compiled as standalone PTX.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, stdarch_nvptx))]
#[cfg(target_arch = "nvptx64")]
#[path = "../src/observe.rs"]
pub mod observe;
#[cfg(not(target_arch = "nvptx64"))]
use metaclaw_harp::observe::Complex64;
#[cfg(target_arch = "nvptx64")]
use observe::Complex64;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HybridView {
    pub n: usize,
    pub nh: usize,
    pub rank: usize,
    pub dt: f64,
    pub e_indices: *const u64,
    pub h_indices: *const u64,
    pub e: *mut f32,
    pub h: *mut f32,
    pub curl: *const f64,
    pub old_e: *mut f64,
    pub h_sum: *mut f64,
    pub new_e: *const f64,
    pub new_z: *const f64,
    pub z: *mut f64,
    pub pulse: *const f64,
    pub source: *mut f64,
    pub port: *const f64,
    pub nf: usize,
    pub no: usize,
    pub phase_port: *const Complex64,
    pub phase_e: *const Complex64,
    pub phase_h: *const Complex64,
    pub offsets: *const u64,
    pub indices: *const u64,
    pub coefficients: *const f64,
    pub magnetic: *const u8,
    pub port_dft: *mut Complex64,
    pub history: *mut f64,
    pub obs_dft: *mut Complex64,
    pub obs_samples: *mut u64,
    pub surfaces: usize,
    pub surface_indices: *const u64,
    pub surface_magnetic: *const u8,
    pub surface_scales: *const f64,
    pub surface_dft: *mut Complex64,
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::{
        HybridView,
        observe::{self, Complex64},
    };
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    unsafe fn index() -> usize {
        unsafe { (_block_idx_x() as usize) * (_block_dim_x() as usize) + _thread_idx_x() as usize }
    }
    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn hybrid_begin_body(v: &HybridView) {
        unsafe {
            let i = index();
            if i < v.n {
                *v.old_e.add(i) = *v.e.add(*v.e_indices.add(i) as usize) as f64;
            }
            if i < v.nh {
                *v.h_sum.add(i) = *v.h.add(*v.h_indices.add(i) as usize) as f64;
            }
            if i == 0 {
                *v.source = *v.pulse.add(*v.port.add(4) as usize);
            }
        }
    }

    /// # Safety
    /// Validated resident descriptor; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_begin(view: *const HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_begin_body(&*view) }
    }
    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn hybrid_sum_body(v: &HybridView) {
        unsafe {
            let i = index();
            if i < v.nh {
                *v.h_sum.add(i) += *v.h.add(*v.h_indices.add(i) as usize) as f64;
            }
        }
    }

    /// # Safety
    /// Validated resident descriptor; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_sum(view: *const HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_sum_body(&*view) }
    }
    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn hybrid_correct_h_body(v: &HybridView) {
        unsafe {
            let i = index();
            if i >= v.nh {
                return;
            }
            let mut correction = 0.;
            for j in 0..v.n {
                correction += *v.curl.add(i * v.n + j) * (*v.old_e.add(j) - *v.new_e.add(j));
            }
            *v.h.add(*v.h_indices.add(i) as usize) += (0.5 * v.dt * correction) as f32;
        }
    }

    /// # Safety
    /// Validated resident descriptor; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_correct_h(view: *const HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_correct_h_body(&*view) }
    }
    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn hybrid_commit_e_body(v: &HybridView) {
        unsafe {
            let i = index();
            if i < v.n {
                *v.e.add(*v.e_indices.add(i) as usize) = *v.new_e.add(i) as f32;
            }
            if i < v.rank {
                *v.z.add(i) = *v.new_z.add(i);
            }
        }
    }

    /// # Safety
    /// Validated resident descriptor; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_commit_e(view: *const HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_commit_e_body(&*view) }
    }
    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn hybrid_observe_body(v: &HybridView) {
        unsafe {
            let t = index();
            let step = *v.port.add(4) as usize - 1;
            if t < v.nf {
                let p = *v.phase_port.add(step * v.nf + t);
                let phase = Complex64 {
                    re: p.re * v.dt,
                    im: p.im * v.dt,
                };
                for a in 0..3 {
                    observe::accumulate(&mut *v.port_dft.add(3 * t + a), *v.port.add(a + 1), phase);
                }
                if t == 0 {
                    for a in 0..3 {
                        *v.history.add(3 * step + a) = *v.port.add(a + 1);
                    }
                }
            }
            if t < v.surfaces * v.nf {
                let m = t / v.nf;
                let f = t % v.nf;
                let magnetic = *v.surface_magnetic.add(m) != 0;
                let field = if magnetic { v.h } else { v.e };
                let value = *v.surface_scales.add(m)
                    * (*field.add(*v.surface_indices.add(m) as usize) as f64);
                let phase = *(if magnetic { v.phase_h } else { v.phase_e }).add(step * v.nf + f);
                observe::accumulate_surface(&mut *v.surface_dft.add(t), value, phase, v.dt);
            }
            if t < v.no * v.nf {
                let m = t / v.nf;
                let f = t % v.nf;
                let magnetic = *v.magnetic.add(m) != 0;
                let field = if magnetic { v.h } else { v.e };
                let start = *v.offsets.add(m) as usize;
                let end = *v.offsets.add(m + 1) as usize;
                let mut value = 0.;
                for q in start..end {
                    value +=
                        *v.coefficients.add(q) * (*field.add(*v.indices.add(q) as usize) as f64);
                }
                let p = *(if magnetic { v.phase_h } else { v.phase_e }).add(step * v.nf + f);
                observe::accumulate(
                    &mut *v.obs_dft.add(t),
                    value,
                    Complex64 {
                        re: p.re * v.dt,
                        im: p.im * v.dt,
                    },
                );
                if f == 0 {
                    *v.obs_samples.add(m) += 1;
                }
            }
        }
    }

    /// # Safety
    /// Validated resident descriptor; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_observe(view: *const HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_observe_body(&*view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_begin_byval(view: HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_begin_body(&view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_sum_byval(view: HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_sum_body(&view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_correct_h_byval(view: HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_correct_h_body(&view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_commit_e_byval(view: HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_commit_e_body(&view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn hybrid_observe_byval(view: HybridView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { hybrid_observe_body(&view) }
    }
}
#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    unsafe { core::arch::nvptx::trap() }
}
