//! A subset observer shares the RF phase table and the original observation
//! launch. The full-roster monomorphization preserves the existing arithmetic.
use crate::StepDeviceView;
use metaclaw_harp::observe::{self, Complex64};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SparseObserveView {
    pub step: *const StepDeviceView,
    pub frequency_indices: *const usize,
    pub frequencies: usize,
}

/// Accumulate one original observation lane, with an optional field-only map.
/// # Safety
/// All pointers and extents obey StepDeviceView. For SPARSE, the map has
/// observer_frequencies entries, each below v.frequencies; each output lane
/// has one writer. The current port clock is positive and at most v.steps.
#[inline(always)]
pub unsafe fn observe_item<const SPARSE: bool>(
    v: &StepDeviceView,
    frequency_indices: *const usize,
    observer_frequencies: usize,
    t: usize,
) {
    // SAFETY: The host validates the descriptor and unique lane ownership.
    unsafe {
        let y = &*v.yee;
        let step = *v.port_state.add(4) as usize - 1;
        if t < v.frequencies {
            let p = *v.phase_h.add(step * v.frequencies + t);
            let scaled = Complex64 {
                re: p.re * v.dt,
                im: p.im * v.dt,
            };
            let distributed = v.port_kind == super::PORT_DISTRIBUTED;
            if distributed {
                // Voltage on the integer E clock: (v*cos(ep))*dt order.
                observe::accumulate_surface(
                    &mut *v.port_dft.add(3 * t),
                    *v.port_state.add(1),
                    *v.phase_v.add(step * v.frequencies + t),
                    v.dt,
                );
            }
            for a in usize::from(distributed)..3 {
                observe::accumulate(
                    &mut *v.port_dft.add(3 * t + a),
                    *v.port_state.add(a + 1),
                    scaled,
                );
            }
            if t == 0 {
                for a in 0..3 {
                    *v.history.add(step * 3 + a) = *v.port_state.add(a + 1);
                }
            }
        }
        if t < v.observers * observer_frequencies {
            let m = t / observer_frequencies;
            let f = t % observer_frequencies;
            let magnetic = *v.observer_magnetic.add(m) != 0;
            let field = if magnetic { y.h } else { y.e };
            let start = *v.observer_offsets.add(m);
            let end = *v.observer_offsets.add(m + 1);
            let mut value = 0.;
            for j in start..end {
                value += *v.observer_coefficients.add(j)
                    * f64::from(*field.add(*v.observer_indices.add(j)));
            }
            let phase = if magnetic { v.phase_h } else { v.phase_e };
            let phase_index = if SPARSE { *frequency_indices.add(f) } else { f };
            let p = *phase.add(step * v.frequencies + phase_index);
            observe::accumulate(
                &mut *v.observer_dft.add(t),
                value,
                Complex64 {
                    re: p.re * v.dt,
                    im: p.im * v.dt,
                },
            );
            if f == 0 {
                *v.observer_samples.add(m) += 1;
            }
        }
        if t < v.surfaces * v.frequencies {
            let m = t / v.frequencies;
            let f = t % v.frequencies;
            let magnetic = *v.surface_magnetic.add(m) != 0;
            let field = if magnetic { y.h } else { y.e };
            let value = *v.surface_scales.add(m) * f64::from(*field.add(*v.surface_indices.add(m)));
            let phase = if magnetic { v.phase_h } else { v.phase_e };
            observe::accumulate_surface(
                &mut *v.surface_dft.add(t),
                value,
                *phase.add(step * v.frequencies + f),
                v.dt,
            );
        }
    }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
/// # Safety
/// The descriptor and mapped output extents remain valid for the whole graph.
pub unsafe extern "ptx-kernel" fn harp_rust_observe_sparse(p: *const SparseObserveView) {
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    // SAFETY: A single graph lane owns each observer/RF/surface output.
    unsafe {
        let v = &*p;
        let t = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize;
        observe_item::<true>(&*v.step, v.frequency_indices, v.frequencies, t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::YeeDeviceView;

    fn run(sparse: bool) -> (Vec<Complex64>, Vec<Complex64>, Vec<f64>, Vec<u64>) {
        let e = [0.25f32, -0.5];
        let h = [0.125f32, 0.75];
        // All unused pointer fields remain null; their associated counts are
        // zero, so observe_item cannot dereference them.
        let mut yee: YeeDeviceView = unsafe { core::mem::zeroed() };
        yee.e = e.as_ptr() as *mut f32;
        yee.h = h.as_ptr() as *mut f32;
        let mut port = [0., 0.7, -0.2, 0.9, 0.];
        let mut port_dft = vec![Complex64::default(); 9];
        let mut history = vec![0.; 12];
        let mut samples = vec![0; 2];
        let frequencies = if sparse { 2 } else { 3 };
        let mut field_dft = vec![Complex64::default(); 2 * frequencies];
        let offsets = [0, 2, 3];
        let indices = [0, 1, 1];
        let coefficients = [0.2, -0.4, 0.7];
        let magnetic = [0, 1];
        let phases = (0..12)
            .map(|i| Complex64 {
                re: 0.3 + i as f64 * 0.02,
                im: -0.8 + i as f64 * 0.01,
            })
            .collect::<Vec<_>>();
        let mut view: StepDeviceView = unsafe { core::mem::zeroed() };
        view.yee = &yee;
        view.port_state = port.as_mut_ptr();
        view.frequencies = 3;
        view.observers = 2;
        view.port_dft = port_dft.as_mut_ptr();
        view.history = history.as_mut_ptr();
        view.dt = 0.01;
        view.phase_e = phases.as_ptr();
        view.phase_h = phases.as_ptr();
        view.observer_offsets = offsets.as_ptr();
        view.observer_indices = indices.as_ptr();
        view.observer_coefficients = coefficients.as_ptr();
        view.observer_magnetic = magnetic.as_ptr();
        view.observer_dft = field_dft.as_mut_ptr();
        view.observer_samples = samples.as_mut_ptr();
        let map = [0, 2];
        for step in 0..4 {
            port[4] = (step + 1) as f64;
            for t in 0..(2 * frequencies).max(3) {
                // SAFETY: All nonzero-count arrays above cover every lane.
                unsafe {
                    if sparse {
                        observe_item::<true>(&view, map.as_ptr(), frequencies, t);
                    } else {
                        observe_item::<false>(&view, core::ptr::null(), frequencies, t);
                    }
                }
            }
        }
        (field_dft, port_dft, history, samples)
    }

    #[test]
    fn mapped_observers_preserve_selected_bins_and_all_rf_history_bits() {
        let full = run(false);
        let subset = run(true);
        let bits = |v: &Complex64| [v.re.to_bits(), v.im.to_bits()];
        for (a, &b) in [0, 2, 3, 5].iter().enumerate() {
            assert_eq!(bits(&subset.0[a]), bits(&full.0[b]));
        }
        assert_eq!(
            full.1.iter().map(bits).collect::<Vec<_>>(),
            subset.1.iter().map(bits).collect::<Vec<_>>()
        );
        assert_eq!(full.2, subset.2);
        assert_eq!(full.3, subset.3);
        assert_eq!(full.3, vec![4, 4]);
    }
}
