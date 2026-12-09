//! Read-only sampled field energies for automatic duration. These kernels are
//! outside every propagation graph and cannot alter its fields or clock.

/// A fixed reduction footprint, independent of field size. The host combines
/// these ordered FP64 lane sums after both launches have completed.
pub const LANES: usize = 256;

/// All pointers name one owned context. `values` contains `count` aligned
/// elements of exactly `width` (4 or 8) bytes; `partials` holds 256 f64 values
/// and does not alias `values` or any other kernel's mutable output.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EnergyDeviceView {
    pub values: *const u8,
    pub count: usize,
    pub width: usize,
    pub partials: *mut f64,
}

/// Sampled Debye storage: normalized polarization squared divided by its
/// dimensionless susceptibility. The host applies the common one-half.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PoleEnergyDeviceView {
    pub values: *const f32,
    pub weights: *const f64,
    pub count: usize,
    pub partials: *mut f64,
}

/// # Safety
/// Every pointer has the declared extent, partials contains LANES distinct
/// writable values, and lane is smaller than LANES.
#[inline(always)]
pub unsafe fn pole_energy_lane(v: &PoleEnergyDeviceView, lane: usize) {
    // SAFETY: Fixed-stride reads stay inside the admitted pole allocation.
    unsafe {
        let mut sum = 0.;
        let mut index = lane;
        while index < v.count {
            let value = f64::from(*v.values.add(index));
            sum += value * value * *v.weights.add(index);
            index += LANES;
        }
        *v.partials.add(lane) = sum;
    }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
/// # Safety
/// The host binds one live read-only pole state and 256 writable lane sums.
pub unsafe extern "ptx-kernel" fn harp_rust_pole_energy(v: *const PoleEnergyDeviceView) {
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    // SAFETY: Hardware lane registers and host-admitted descriptor.
    unsafe {
        let lane = _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize;
        if lane < LANES { pole_energy_lane(&*v, lane); }
    }
}

/// One reduction lane, shared with host tests. No fast math, atomics, or
/// changes to the stepping expressions are involved.
///
/// # Safety
/// The descriptor satisfies [`EnergyDeviceView`]'s pointer/extent contract;
/// only one invocation writes each lane and all `lane` values are < 256.
#[inline(always)]
pub unsafe fn energy_lane(v: &EnergyDeviceView, lane: usize) {
    // SAFETY: The caller validates both read extents and the distinct writable
    // partial slot. Fixed-stride indices remain below the admitted count.
    unsafe {
        let mut sum = 0.;
        let mut index = lane;
        while index < v.count {
            let value = if v.width == 4 {
                f64::from(*v.values.cast::<f32>().add(index))
            } else {
                *v.values.cast::<f64>().add(index)
            };
            sum += value * value;
            index += LANES;
        }
        *v.partials.add(lane) = sum;
    }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
/// # Safety
/// `v` is a live device descriptor satisfying [`EnergyDeviceView`]'s contract;
/// the host launches 256 lanes on the owning context's ordered stream.
pub unsafe extern "ptx-kernel" fn harp_rust_energy(v: *const EnergyDeviceView) {
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    // SAFETY: Read-only hardware special registers are valid in a PTX kernel.
    let lane =
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize };
    if lane < LANES {
        // SAFETY: The host validates the descriptor and launches exactly 256
        // lanes. Each lane owns a distinct output slot.
        unsafe { energy_lane(&*v, lane) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pole_storage_matches_the_analytic_passive_energy() {
        let values: Vec<f32> = (0..521).map(|i| (i as f32 - 260.) / 8192.).collect();
        let weights: Vec<f64> = (0..521).map(|i| 1. / (0.25 + (i % 7) as f64)).collect();
        let expected: f64 = values.iter().zip(&weights).map(|(&p, &w)| f64::from(p).powi(2) * w).sum();
        let mut partials = [0.; LANES];
        let view = PoleEnergyDeviceView { values: values.as_ptr(), weights: weights.as_ptr(), count: values.len(), partials: partials.as_mut_ptr() };
        for lane in 0..LANES {
            // SAFETY: Live same-length arrays and one distinct output per lane.
            unsafe { pole_energy_lane(&view, lane); }
        }
        assert!((partials.iter().sum::<f64>() - expected).abs() <= 2e-15 * expected);
    }

    #[test]
    fn fp32_and_fp64_lane_energies_match_the_same_field_norm() {
        let values32: Vec<_> = (0..1237).map(|i| ((i % 37) as f32 - 18.) / 128.).collect();
        let values64: Vec<_> = values32.iter().copied().map(f64::from).collect();
        let expected: f64 = values64.iter().map(|v| v * v).sum();
        for (values, width) in [(values32.as_ptr().cast(), 4), (values64.as_ptr().cast(), 8)] {
            let mut partials = [f64::NAN; LANES];
            let v = EnergyDeviceView {
                values,
                count: values32.len(),
                width,
                partials: partials.as_mut_ptr(),
            };
            for lane in 0..LANES {
                // SAFETY: Live aligned field arrays with the descriptor's
                // exact extents, and distinct stack-owned partials.
                unsafe { energy_lane(&v, lane) };
            }
            assert_eq!(partials.iter().sum::<f64>(), expected);
        }
    }

    #[test]
    fn short_fields_overwrite_unused_lanes_and_preserve_nonfinite_values() {
        let values = [2.0f32, f32::INFINITY];
        let mut partials = [f64::NAN; LANES];
        let v = EnergyDeviceView {
            values: values.as_ptr().cast(),
            count: values.len(),
            width: 4,
            partials: partials.as_mut_ptr(),
        };
        for lane in 0..LANES {
            // SAFETY: Two live f32 values, 256 distinct writable f64 slots.
            unsafe { energy_lane(&v, lane) };
        }
        assert_eq!(partials[0], 4.);
        assert_eq!(partials[1], f64::INFINITY);
        assert!(partials[2..].iter().all(|&v| v == 0.));
    }
}
