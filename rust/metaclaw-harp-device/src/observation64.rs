//! Resident observation arithmetic shared by host tests and the isolated PTX entry.
//! This module provides no source, observer, or physical admission authority.

/// Exactly nine 64-bit words on the supported host and NVPTX targets.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Observation64 {
    pub e: *const f64,
    pub h: *const f64,
    pub indices: *const u64,
    pub divisors: *const f64,
    pub sums: *mut f64,
    pub basis: *const f64,
    pub ne: u64,
    pub nh: u64,
    pub traces: u64,
}

/// Separate IEEE division, multiplication and addition; never use mul_add.
#[inline(always)]
pub fn accumulate(value: f64, divisor: f64, basis: [f64; 3], sums: [f64; 3]) -> [f64; 3] {
    let value = value / divisor;
    [
        sums[0] + value * basis[0],
        sums[1] + value * basis[1],
        sums[2] + value * basis[2],
    ]
}

/// # Safety
/// Descriptor and all buffers must be live, aligned and validated by the host.
/// Indices/divisors have traces entries, basis has six doubles, sums has 3*traces.
/// Sums must not alias inputs; each trace has exactly one writer per launch.
/// The host supplies zero sums initially and orders eight sample launches.
#[inline(always)]
pub unsafe fn observe_trace(view: &Observation64, trace: u64) {
    if trace >= view.traces {
        return;
    }
    // SAFETY: Caller guarantees complete descriptor extents and disjoint writes.
    unsafe {
        let index = *view.indices.add(trace as usize);
        let (field, index, basis_offset) = if index < view.ne {
            (view.e, index, 0)
        } else {
            let index = index - view.ne;
            if index >= view.nh {
                return;
            }
            (view.h, index, 3)
        };
        let basis = view.basis.add(basis_offset);
        let sums = view.sums.add(trace as usize * 3);
        let result = accumulate(
            *field.add(index as usize),
            *view.divisors.add(trace as usize),
            [*basis, *basis.add(1), *basis.add(2)],
            [*sums, *sums.add(1), *sums.add(2)],
        );
        *sums = result[0];
        *sums.add(1) = result[1];
        *sums.add(2) = result[2];
    }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
/// # Safety
/// Same descriptor and chronological ownership contract as observe_trace.
pub unsafe extern "ptx-kernel" fn harp_resident_f64_observe(view: *const Observation64) {
    // SAFETY: These special registers are available inside an NVPTX kernel.
    let trace = unsafe {
        u64::from(core::arch::nvptx::_block_idx_x()) * u64::from(core::arch::nvptx::_block_dim_x())
            + u64::from(core::arch::nvptx::_thread_idx_x())
    };
    // SAFETY: Host owns the validated descriptor and one thread per trace.
    unsafe { observe_trace(&*view, trace) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_is_nine_u64_words() {
        assert_eq!(core::mem::size_of::<Observation64>(), 72);
        assert_eq!(core::mem::align_of::<Observation64>(), 8);
        assert_eq!(core::mem::offset_of!(Observation64, e), 0);
        assert_eq!(core::mem::offset_of!(Observation64, h), 8);
        assert_eq!(core::mem::offset_of!(Observation64, indices), 16);
        assert_eq!(core::mem::offset_of!(Observation64, divisors), 24);
        assert_eq!(core::mem::offset_of!(Observation64, sums), 32);
        assert_eq!(core::mem::offset_of!(Observation64, basis), 40);
        assert_eq!(core::mem::offset_of!(Observation64, ne), 48);
        assert_eq!(core::mem::offset_of!(Observation64, nh), 56);
        assert_eq!(core::mem::offset_of!(Observation64, traces), 64);
    }

    #[test]
    fn exact_arithmetic_retains_separate_rounding_and_eight_sample_order() {
        let value = f64::from_bits(0x3ff0_0000_0000_0001);
        let factor = f64::from_bits(0x3fef_ffff_ffff_fffe);
        assert_eq!(accumulate(value, 1.0, [factor; 3], [-1.0; 3]), [0.0; 3]);
        let mut sums = [0.0; 3];
        for i in 0..8 {
            sums = accumulate(f64::from(i + 1), 3.0, [1.0, 0.5, -0.25], sums);
        }
        assert_eq!(sums, [12.0, 6.0, -3.0]);
        assert_eq!(
            accumulate(1.0, 10.0, [1.0; 3], [0.0; 3])[0].to_bits(),
            (1.0_f64 / 10.0).to_bits()
        );
    }

    #[test]
    fn duplicate_traces_are_independent_and_select_e_h_basis() {
        let e = [8.0];
        let h = [12.0];
        let indices = [0, 0, 1, 2];
        let divisors = [2.0, 4.0, 3.0, 1.0];
        let basis = [1.0, 2.0, 3.0, 1.0, -2.0, -3.0];
        let mut sums = [0.0; 12];
        let view = Observation64 {
            e: e.as_ptr(),
            h: h.as_ptr(),
            indices: indices.as_ptr(),
            divisors: divisors.as_ptr(),
            sums: sums.as_mut_ptr(),
            basis: basis.as_ptr(),
            ne: 1,
            nh: 1,
            traces: 4,
        };
        for trace in 0..5 {
            // SAFETY: Test buffers meet the documented extents and ownership.
            unsafe { observe_trace(&view, trace) }
        }
        assert_eq!(
            sums,
            [
                4.0, 8.0, 12.0, 2.0, 4.0, 6.0, 4.0, -8.0, -12.0, 0.0, 0.0, 0.0
            ]
        );
    }
}
