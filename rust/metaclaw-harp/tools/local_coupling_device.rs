//! Shared local FP64 map and terminal stages, compiled as standalone PTX.
//! Host validates dimensions, indices, nonaliasing outputs and exact ownership.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, stdarch_nvptx))]

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LocalView {
    pub n: usize,
    pub nh: usize,
    pub rank: usize,
    pub compact: usize,
    pub dt: f64,
    pub e_indices: *const u64,
    pub h_indices: *const u64,
    pub e: *mut f32,
    pub h: *mut f32,
    pub explicit_h: *const f32,
    pub curl: *const f64,
    pub old_map: *const f64,
    pub h_map: *const f64,
    pub source_map: *const f64,
    pub basis: *const f64,
    pub source_g: *const f32,
    pub source: *const f64,
    pub old_e: *mut f64,
    pub h_sum: *mut f64,
    pub new_z: *mut f64,
    pub new_e: *mut f64,
    pub z: *mut f64,
    pub port: *mut f64,
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::LocalView;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

    unsafe fn index() -> usize {
        unsafe { (_block_idx_x() as usize) * (_block_dim_x() as usize) + _thread_idx_x() as usize }
    }

    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn local_gather_body(v: &LocalView) {
        unsafe {
            let i = index();
            if i < v.n {
                *v.old_e.add(i) = *v.e.add(*v.e_indices.add(i) as usize) as f64;
            }
            if i < v.nh {
                let q = *v.h_indices.add(i) as usize;
                *v.h_sum.add(i) = *v.h.add(q) as f64 + *v.explicit_h.add(q) as f64;
            }
        }
    }

    /// # Safety
    /// Validated resident descriptor; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn local_gather(view: *const LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_gather_body(&*view) }
    }

    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn local_apply_maps_body(v: &LocalView) {
        unsafe {
            let r = index();
            if r >= v.rank {
                return;
            }
            let mut value = 0.;
            if v.compact != 0 {
                for j in 0..v.rank {
                    value += *v.old_map.add(r * v.rank + j) * *v.z.add(j);
                }
            } else {
                for j in 0..v.n {
                    value += *v.old_map.add(r * v.n + j) * *v.old_e.add(j);
                }
            }
            for q in 0..v.nh {
                value += *v.h_map.add(r * v.nh + q) * *v.h_sum.add(q);
            }
            value += *v.source_map.add(r) * *v.source;
            *v.new_z.add(r) = value;
        }
    }

    /// # Safety
    /// Validated resident descriptor; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn local_apply_maps(view: *const LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_apply_maps_body(&*view) }
    }

    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn local_reconstruct_body(v: &LocalView) {
        unsafe {
            let j = index();
            if j >= v.n {
                return;
            }
            let mut value = 0.;
            for r in 0..v.rank {
                value += *v.basis.add(j * v.rank + r) * *v.new_z.add(r);
            }
            *v.new_e.add(j) = value;
        }
    }

    /// # Safety
    /// Validated resident descriptor; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn local_reconstruct(view: *const LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_reconstruct_body(&*view) }
    }

    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn local_correct_commit_body(v: &LocalView) {
        unsafe {
            let i = index();
            if i < v.nh {
                let mut correction = 0.;
                for j in 0..v.n {
                    correction += *v.curl.add(i * v.n + j) * (*v.old_e.add(j) - *v.new_e.add(j));
                }
                let q = *v.h_indices.add(i) as usize;
                *v.h.add(q) = *v.explicit_h.add(q) + (0.5 * v.dt * correction) as f32;
            }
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
    pub unsafe extern "ptx-kernel" fn local_correct_commit(view: *const LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_correct_commit_body(&*view) }
    }

    /// Ordered arithmetic shared by descriptor and by-value entrypoints.
    ///
    /// # Safety
    /// The host validates all extents, unique output ownership and stage order.
    #[inline(always)]
    unsafe fn local_port_body(v: &LocalView) {
        unsafe {
            if index() != 0 {
                return;
            }
            let mut voltage = 0.;
            let mut old_voltage = 0.;
            for j in 0..v.n {
                // Original CUDA explicitly promotes both FP32 operands before
                // multiplication; CPU terminal deliberately multiplies in FP32.
                voltage += (*v.source_g.add(j) as f64) * (*v.new_e.add(j) as f32 as f64);
                old_voltage += (*v.source_g.add(j) as f64) * *v.old_e.add(j);
            }
            let mid = 0.5 * (voltage + old_voltage);
            *v.port = voltage;
            *v.port.add(1) = mid;
            *v.port.add(2) = (*v.source - mid) / 50.;
            *v.port.add(3) = *v.source;
            *v.port.add(4) += 1.;
        }
    }

    /// # Safety
    /// Validated resident descriptor; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn local_port(view: *const LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_port_body(&*view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn local_gather_byval(view: LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_gather_body(&view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn local_apply_maps_byval(view: LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_apply_maps_body(&view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn local_reconstruct_byval(view: LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_reconstruct_body(&view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn local_correct_commit_byval(view: LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_correct_commit_body(&view) }
    }

    /// # Safety
    /// Validated by-value image; all allocations outlive kernel completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn local_port_byval(view: LocalView) {
        // SAFETY: Forwarded descriptor and allocation ownership contract.
        unsafe { local_port_body(&view) }
    }
}

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    unsafe { core::arch::nvptx::trap() }
}
