//! Fused PEC local steps. One H block owns the complete local support and its
//! ordered FP64 algebra; other blocks own the remaining H cells. The following
//! E launch keeps every ordinary CPML operation before committing local values.
//! No reduction changes its summation order.

use crate::stage::MagneticParams;
use metaclaw_harp::observe::Complex64;

/// Fixed block width of the fused H graph entries. E uses the field block width.
pub const LOCAL_BLOCK: usize = 128;

/// Local data appended to the by-value field image. Every member occupies one
/// eight-byte ABI word. Support maps are unique, complete and immutable; scratch
/// and output arrays belong to the same resident allocation owner as the fields.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LocalParams {
    pub n: usize,
    pub nh: usize,
    pub rank: usize,
    pub compact: usize,
    pub dt: f64,
    pub e_indices: *const u64,
    pub h_indices: *const u64,
    /// Transposed curl: `n` input rows by `nh` magnetic output columns.
    pub curl: *const f64,
    /// Transposed old-state map: input rows by `rank` output columns.
    pub old_map: *const f64,
    /// Transposed magnetic map: `nh` input rows by `rank` output columns.
    pub h_map: *const f64,
    pub source_map: *const f64,
    /// Transposed basis: `rank` input rows by `n` electric output columns.
    pub basis: *const f64,
    pub g: *const f32,
    pub pulse: *const f64,
    pub source: *mut f64,
    pub old_e: *mut f64,
    pub h_sum: *mut f64,
    pub new_z: *mut f64,
    pub new_e: *mut f64,
    pub z: *mut f64,
    pub port: *mut f64,
    pub phase_port: *const Complex64,
    pub port_dft: *mut Complex64,
    pub history: *mut f64,
    pub nf: usize,
    /// One byte per full-grid H cell: nonzero exactly on `h_indices`.
    pub owned_h: *const u8,
    /// One signed word per E cell: -1, or its position in `e_indices`.
    pub owned_e: *const i32,
}

/// Complete by-value fused descriptor. Host admission excludes copper and
/// field/surface observers; those cases retain the general ordered stage graph.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FusedParams {
    pub fields: MagneticParams,
    pub local: LocalParams,
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::{FusedParams, LOCAL_BLOCK};
    use crate::stage::{electric_cell, magnetic_cell, snapshot_item, stencil};
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _syncthreads, _thread_idx_x};
    use metaclaw_harp::observe::{self, Complex64};

    /// # Safety
    /// The aligned address names initialized block scratch. `shared` is true
    /// exactly when the address was derived from this block's shared allocation.
    #[inline(always)]
    unsafe fn work_read(address: *const f64, shared: bool) -> f64 {
        if shared {
            let bits: u64;
            // SAFETY: Caller establishes the shared allocation and visibility;
            // only address-space conversion and a bit-preserving load occur.
            unsafe {
                core::arch::asm!(
                    "{{ .reg .u64 shared_address;",
                    "cvta.to.shared.u64 shared_address, {address};",
                    "ld.shared.b64 {bits}, [shared_address]; }}",
                    address = in(reg64) address as u64,
                    bits = out(reg64) bits,
                    options(readonly, nostack),
                );
            }
            f64::from_bits(bits)
        } else {
            // SAFETY: Caller establishes the initialized global allocation.
            unsafe { *address }
        }
    }

    /// # Safety
    /// As `work_read`, with unique output ownership for this item until the
    /// next block barrier. The global path names the original resident scratch.
    #[inline(always)]
    unsafe fn work_write(address: *mut f64, value: f64, shared: bool) {
        if shared {
            // SAFETY: Caller establishes a unique shared output item; the store
            // copies the exact f64 bits without floating-point operations.
            unsafe {
                core::arch::asm!(
                    "{{ .reg .u64 shared_address;",
                    "cvta.to.shared.u64 shared_address, {address};",
                    "st.shared.b64 [shared_address], {bits}; }}",
                    address = in(reg64) address as u64,
                    bits = in(reg64) value.to_bits(),
                    options(nostack),
                );
            }
        } else {
            // SAFETY: Caller establishes the unique resident output item.
            unsafe { *address = value }
        }
    }

    /// # Safety
    /// Host admission supplies exact support ownership maps and scratch extents.
    /// The grid has `ceil(max(nh, snapshot counts)/LOCAL_BLOCK)+1` blocks; all
    /// ordinary blocks precede the final local block. E is read-only throughout.
    #[inline(always)]
    unsafe fn magnetic<const PACKED: bool>(p: &FusedParams) {
        // SAFETY: The kernel launch and its complete parameter image satisfy
        // the contract above. No block reads H cells owned by another block.
        unsafe {
            let y = &p.fields.yee;
            let v = &p.local;
            let lane = _thread_idx_x() as usize;
            let width = LOCAL_BLOCK;
            let block = _block_idx_x() as usize;
            let nh = stencil::cells(&y.layout, false);
            let s = &p.fields.snapshot;
            let ordinary = nh
                .max(s.copper_count)
                .max(s.port_count)
                .max(s.zero_count)
                .div_ceil(width);
            if block < ordinary {
                let t = block * width + lane;
                snapshot_item(s, t);
                if t < nh && *v.owned_h.add(t) == 0 {
                    magnetic_cell::<PACKED>(y, t);
                }
                return;
            }

            // The common small support uses a block-owned copy of each
            // intermediate. Global copies remain exact for checkpoints and
            // diagnostic readback; larger supports keep the general path.
            let shared = v.n <= 64 && v.rank <= 64 && v.nh <= 256;
            let scratch: *mut f64;
            core::arch::asm!(
                "{{ .shared .align 8 .b8 harp_local_scratch[3616];",
                "cvta.shared.u64 {scratch}, harp_local_scratch; }}",
                scratch = out(reg64) scratch,
                options(nostack),
            );
            let old_e = if shared { scratch } else { v.old_e };
            let h_sum = if shared { scratch.add(64) } else { v.h_sum };
            let new_z = if shared { scratch.add(320) } else { v.new_z };
            let new_e = if shared { scratch.add(384) } else { v.new_e };
            let source = if shared { scratch.add(448) } else { v.source };
            let samples = if shared {
                scratch.add(449)
            } else {
                v.port.add(1)
            };

            let step = *v.port.add(4) as usize;
            let mut j = lane;
            while j < v.n {
                let value = *y.e.add(*v.e_indices.add(j) as usize) as f64;
                work_write(old_e.add(j), value, shared);
                if shared {
                    *v.old_e.add(j) = value;
                }
                j += width;
            }
            let mut q = lane;
            while q < v.nh {
                let t = *v.h_indices.add(q) as usize;
                let old = *y.h.add(t) as f64;
                magnetic_cell::<PACKED>(y, t);
                let value = old + *y.h.add(t) as f64;
                work_write(h_sum.add(q), value, shared);
                if shared {
                    *v.h_sum.add(q) = value;
                }
                q += width;
            }
            if lane == 0 {
                let value = *v.pulse.add(step);
                work_write(source, value, shared);
                if shared {
                    *v.source = value;
                }
            }
            _syncthreads();

            let work = Work {
                old_e,
                h_sum,
                new_z,
                new_e,
                source,
                samples,
                shared,
            };
            if v.n == 16 && v.rank == 16 {
                finish::<16, 16>(p, work, step);
            } else if v.n == 16 && v.rank == 15 {
                finish::<16, 15>(p, work, step);
            } else {
                finish::<0, 0>(p, work, step);
            }
        }
    }

    struct Work {
        old_e: *mut f64,
        h_sum: *mut f64,
        new_z: *mut f64,
        new_e: *mut f64,
        source: *mut f64,
        samples: *mut f64,
        shared: bool,
    }

    /// Complete local algebra after the gathered inputs are block-visible.
    /// Constant dimensions expose the unchanged serial loops to unrolling.
    ///
    /// # Safety
    /// Called by every lane of the one local block on a uniform dimension
    /// branch, with the same validated descriptor and block scratch ownership.
    #[inline(always)]
    unsafe fn finish<const N: usize, const RANK: usize>(p: &FusedParams, work: Work, step: usize) {
        // SAFETY: Forwarded local-block ownership and barrier contract.
        unsafe {
            let y = &p.fields.yee;
            let v = &p.local;
            let lane = _thread_idx_x() as usize;
            let width = LOCAL_BLOCK;
            let n = if N == 0 { v.n } else { N };
            let rank = if RANK == 0 { v.rank } else { RANK };
            let Work {
                old_e,
                h_sum,
                new_z,
                new_e,
                source,
                samples,
                shared,
            } = work;
            let mut r = lane;
            while r < rank {
                let mut value = 0.;
                if v.compact != 0 {
                    for j in 0..rank {
                        value += *v.old_map.add(j * rank + r) * *v.z.add(j);
                    }
                } else {
                    for j in 0..n {
                        value += *v.old_map.add(j * rank + r) * work_read(old_e.add(j), shared);
                    }
                }
                for q in 0..v.nh {
                    value += *v.h_map.add(q * rank + r) * work_read(h_sum.add(q), shared);
                }
                value += *v.source_map.add(r) * work_read(source, shared);
                work_write(new_z.add(r), value, shared);
                if shared {
                    *v.new_z.add(r) = value;
                }
                r += width;
            }
            _syncthreads();

            let mut j = lane;
            while j < n {
                let mut value = 0.;
                for r in 0..rank {
                    value += *v.basis.add(r * n + j) * work_read(new_z.add(r), shared);
                }
                work_write(new_e.add(j), value, shared);
                if shared {
                    *v.new_e.add(j) = value;
                }
                j += width;
            }
            _syncthreads();

            // Every map has finished reading old z, and reconstruction has
            // finished reading new_z. The E stencil does not read this state.
            r = lane;
            while r < rank {
                *v.z.add(r) = work_read(new_z.add(r), shared);
                r += width;
            }
            let mut q = lane;
            while q < v.nh {
                let mut correction = 0.;
                for j in 0..n {
                    correction += *v.curl.add(j * v.nh + q)
                        * (work_read(old_e.add(j), shared) - work_read(new_e.add(j), shared));
                }
                *y.h.add(*v.h_indices.add(q) as usize) += (0.5 * v.dt * correction) as f32;
                q += width;
            }
            if lane == 0 {
                let mut voltage = 0.;
                let mut old_voltage = 0.;
                for j in 0..n {
                    voltage +=
                        (*v.g.add(j) as f64) * (work_read(new_e.add(j), shared) as f32 as f64);
                    old_voltage += (*v.g.add(j) as f64) * work_read(old_e.add(j), shared);
                }
                let mid = 0.5 * (voltage + old_voltage);
                *v.port = voltage;
                *v.port.add(1) = mid;
                *v.port.add(2) = (work_read(source, shared) - mid) / 50.;
                *v.port.add(3) = work_read(source, shared);
                *v.port.add(4) += 1.;
                for a in 0..3 {
                    *v.history.add(3 * step + a) = *v.port.add(a + 1);
                    if shared {
                        work_write(samples.add(a), *v.port.add(a + 1), true);
                    }
                }
            }
            _syncthreads();

            let mut f = lane;
            while f < v.nf {
                let phase = *v.phase_port.add(step * v.nf + f);
                let phase = Complex64 {
                    re: phase.re * v.dt,
                    im: phase.im * v.dt,
                };
                for a in 0..3 {
                    observe::accumulate(
                        &mut *v.port_dft.add(3 * f + a),
                        work_read(samples.add(a), shared),
                        phase,
                    );
                }
                f += width;
            }
        }
    }

    /// # Safety
    /// Ordered after the fused H launch. Exact immutable local-index map, one
    /// writer per E cell/history slot, and no H writes occur during this launch.
    #[inline(always)]
    unsafe fn electric<const PACKED: bool>(p: &FusedParams) {
        // SAFETY: Forwarded complete descriptor and launch ownership contract.
        unsafe {
            let t =
                (_block_idx_x() as usize) * (_block_dim_x() as usize) + _thread_idx_x() as usize;
            let y = &p.fields.yee;
            if t < stencil::cells(&y.layout, true) {
                electric_cell::<PACKED>(y, t);
                let j = *p.local.owned_e.add(t);
                if j >= 0 {
                    *y.e.add(t) = *p.local.new_e.add(j as usize) as f32;
                }
            }
        }
    }

    /// # Safety
    /// Admitted PEC local plan, no field/surface observers; the final block
    /// exclusively owns the complete local magnetic support and local algebra.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_h_local_packed_byval(p: FusedParams) {
        // SAFETY: Forwarded kernel launch contract.
        unsafe { magnetic::<true>(&p) }
    }

    /// # Safety
    /// As `harp_rust_h_local_packed_byval`, with dense term-major CPML histories.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_h_local_dense_byval(p: FusedParams) {
        // SAFETY: Forwarded kernel launch contract.
        unsafe { magnetic::<false>(&p) }
    }

    /// # Safety
    /// Ordered after the corresponding fused H launch, covering every E cell.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_e_local_packed_byval(p: FusedParams) {
        // SAFETY: Forwarded kernel launch contract.
        unsafe { electric::<true>(&p) }
    }

    /// # Safety
    /// As `harp_rust_e_local_packed_byval`, with dense term-major CPML histories.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_e_local_dense_byval(p: FusedParams) {
        // SAFETY: Forwarded kernel launch contract.
        unsafe { electric::<false>(&p) }
    }
}

#[cfg(test)]
mod tests {
    use super::{FusedParams, LocalParams};
    use crate::stage::MagneticParams;

    #[test]
    fn fused_image_is_contiguous_eight_byte_words() {
        assert_eq!(core::mem::size_of::<LocalParams>(), 27 * 8);
        assert_eq!(core::mem::align_of::<LocalParams>(), 8);
        assert_eq!(core::mem::offset_of!(FusedParams, fields), 0);
        assert_eq!(
            core::mem::offset_of!(FusedParams, local),
            core::mem::size_of::<MagneticParams>()
        );
        assert_eq!(
            core::mem::size_of::<FusedParams>(),
            core::mem::size_of::<MagneticParams>() + core::mem::size_of::<LocalParams>()
        );
    }
}
