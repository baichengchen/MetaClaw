//! Sparse broadband TFSF source shared by CPU tests and the opt-in GPU owner.
//! Phases are prepared once on the host; every edge has exactly one writer.

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ModalView {
    pub field: *mut f64,
    pub indices: *const u64,
    pub real: *const f64,
    pub imag: *const f64,
    /// Row-major `(step, mode, [cos, sin])`, including half-clock shift.
    pub phase: *const f64,
    pub clock: *mut u64,
    pub modes: usize,
    pub count: usize,
    pub steps: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LeakageView {
    pub field: *const f64,
    pub scale: *const f64,
    pub peak: *mut f64,
    pub count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SurfaceView {
    pub electric: *const f64,
    pub magnetic: *const f64,
    pub indices: *const u64,
    pub is_magnetic: *const u8,
    pub scales: *const f64,
    pub phase_e: *const metaclaw_harp::observe::Complex64,
    pub phase_h: *const metaclaw_harp::observe::Complex64,
    pub clock: *const u64,
    pub dft: *mut metaclaw_harp::observe::Complex64,
    pub count: usize,
    pub frequencies: usize,
    pub steps: usize,
}

/// Real part of sum(A * exp(-i omega t)); operation order matches the kernel.
#[inline(always)]
pub fn contribution(real: &[f64], imag: &[f64], phase: &[f64], rows: usize, row: usize) -> f64 {
    let mut sum = 0.;
    for m in 0..phase.len() / 2 {
        let i = m * rows + row;
        sum += real[i] * phase[2 * m] + imag[i] * phase[2 * m + 1];
    }
    sum
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

    /// # Safety
    /// Host binds valid arrays, unique target indices, and an in-range clock.
    /// The preceding opposite-field update is complete on the same stream.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_plane_modal(v: *const ModalView) {
        unsafe {
            let v = &*v;
            let row = _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize;
            let step = *v.clock as usize;
            if row >= v.count || step >= v.steps {
                return;
            }
            let phase = core::slice::from_raw_parts(v.phase.add(2 * step * v.modes), 2 * v.modes);
            let real = core::slice::from_raw_parts(v.real, v.modes * v.count);
            let imag = core::slice::from_raw_parts(v.imag, v.modes * v.count);
            let field = v.field.add(*v.indices.add(row) as usize);
            *field += contribution(real, imag, phase, v.count, row);
        }
    }

    /// # Safety
    /// One thread owns the resident clock after both source half-steps.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_plane_clock(v: *const ModalView) {
        unsafe {
            if _block_idx_x() == 0 && _thread_idx_x() == 0 {
                let v = &*v;
                *v.clock += 1;
            }
        }
    }

    /// # Safety
    /// One thread owns each peak and reads the completed electric field.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_plane_leakage(v: *const LeakageView) {
        unsafe {
            let v = &*v;
            let i = _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize;
            if i >= v.count || *v.scale.add(i) == 0. {
                return;
            }
            let value = (*v.field.add(i) * *v.scale.add(i)).abs();
            if value > *v.peak.add(i) {
                *v.peak.add(i) = value;
            }
        }
    }

    /// # Safety
    /// One thread owns each monitor-frequency DFT. The monitor selects a live
    /// electric or magnetic state and all phase clocks are host-admitted.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_plane_surface(v: *const SurfaceView) {
        unsafe {
            let v = &*v;
            let i = _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize;
            let step = *v.clock as usize;
            if i >= v.count * v.frequencies || step >= v.steps {
                return;
            }
            let row = i / v.frequencies;
            let frequency = i % v.frequencies;
            let magnetic = *v.is_magnetic.add(row) != 0;
            let field = if magnetic { v.magnetic } else { v.electric };
            let phase = if magnetic { v.phase_h } else { v.phase_e };
            let value = *field.add(*v.indices.add(row) as usize) * *v.scales.add(row);
            metaclaw_harp::observe::accumulate(
                &mut *v.dft.add(i),
                value,
                *phase.add(step * v.frequencies + frequency),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complex_modes_use_negative_time_convention() {
        let real = [2., -1.];
        let imag = [3., 0.5];
        assert_eq!(contribution(&real, &imag, &[1., 0., 1., 0.], 1, 0), 1.);
        assert_eq!(contribution(&real, &imag, &[0., 1., 0., 1.], 1, 0), 3.5);
    }

    #[test]
    fn mode_major_contribution_matches_row_major() {
        let phase = [0.6, 0.8, -0.4, 0.916515138991168];
        let real = [1., 2., 3., 4.];
        let imag = [-1., -2., -3., -4.];
        for row in 0..2 {
            let expected = (0..2).fold(0., |sum, m| {
                sum + (real[2 * m + row] * phase[2 * m] + imag[2 * m + row] * phase[2 * m + 1])
            });
            assert_eq!(
                contribution(&real, &imag, &phase, 2, row).to_bits(),
                expected.to_bits()
            );
        }
    }
}
