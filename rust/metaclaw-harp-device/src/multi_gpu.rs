//! Exact sparse transfers and owner-local rank-one ports for slab execution.
//!
//! Field updates stay in the existing canonical Yee kernels. Host admission
//! validates every allocation extent and unique write index before dispatch.
use metaclaw_harp::observe::Complex64;

/// One scalar per index; field and packed allocations must not alias.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TransferView {
    pub field: *mut u8,
    pub indices: *const usize,
    pub packed: *mut u8,
    pub count: usize,
    /// Exactly 4 (FP32) or 8 (FP64); copies preserve every stored bit.
    pub width: usize,
}

/// An entire rank-one port is owned by one slab, in original global order.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SourceView {
    pub field: *mut u8,
    pub cb: *const u8,
    pub g: *const u8,
    pub indices: *const usize,
    pub field_count: usize,
    pub count: usize,
    pub pulse: *const f64,
    pub steps: usize,
    /// [endpoint voltage, midpoint voltage, current, source, completed steps].
    pub state: *mut f64,
    pub frequencies: usize,
    /// Exact host phase table, already multiplied by dt, step-major.
    pub phases: *const Complex64,
    /// Frequency-major [V, I, source], matching canonical port DFT storage.
    pub dft: *mut Complex64,
    pub resistance: f64,
    pub width: usize,
    /// Step-major [V, I, source], matching the canonical port-time record.
    pub history: *mut f64,
}

pub use metaclaw_harp::port::rank_one as rank_one32;

#[inline(always)]
#[cfg(any(test, target_arch = "nvptx64"))]
fn increment_clock(clock: &mut f64) {
    *clock += 1.0;
}

/// The original `harp_f64_port` reduction and write order, kept scalar so host
/// arithmetic tests exercise the same helper that the CUDA owner invokes.
pub fn rank_one64(
    indices: &[usize],
    g: &[f64],
    cb: &[f64],
    e: &mut [f64],
    resistance: f64,
    source: f64,
    state: &mut [f64; 5],
) {
    let (mut freev, mut beta) = (0., 0.);
    for j in 0..indices.len() {
        let i = indices[j];
        freev += g[j] * e[i];
        beta += cb[i] * g[j] * g[j];
    }
    let current = (source - 0.5 * (state[0] + freev)) / (resistance + 0.5 * beta);
    let mut voltage = 0.;
    for j in 0..indices.len() {
        let i = indices[j];
        e[i] += cb[i] * g[j] * current;
        voltage += g[j] * e[i];
    }
    state[1] = 0.5 * (voltage + state[0]);
    state[2] = current;
    state[0] = voltage;
    state[3] = source;
    state[4] += 1.;
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    use metaclaw_harp::observe;

    #[inline(always)]
    fn thread() -> usize {
        // SAFETY: These are read-only CUDA launch registers.
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize }
    }

    /// # Safety
    /// Descriptor owns a valid five-element port state; this stage has one writer.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_mgpu_clock32(view: *const crate::StepDeviceView) {
        if thread() == 0 {
            // SAFETY: Host validation binds the state and the clock slot.
            unsafe {
                increment_clock(&mut *(*view).port_state.add(4));
            }
        }
    }

    /// # Safety
    /// Descriptor owns a valid five-element port state; this stage has one writer.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_mgpu_clock64(view: *const crate::float64::StepView) {
        if thread() == 0 {
            // SAFETY: Host validation binds the state and the clock slot.
            unsafe {
                increment_clock(&mut *(*view).port.add(4));
            }
        }
    }

    /// # Safety
    /// Host validates widths, alignment, count, all indices and disjoint output.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_mgpu_pack(view: *const TransferView) {
        // SAFETY: One writer per packed slot; field is immutable until completion.
        unsafe {
            let v = &*view;
            let j = thread();
            if j >= v.count {
                return;
            }
            let i = *v.indices.add(j);
            if v.width == 4 {
                *v.packed.cast::<u32>().add(j) = *v.field.cast::<u32>().add(i);
            } else if v.width == 8 {
                *v.packed.cast::<u64>().add(j) = *v.field.cast::<u64>().add(i);
            } else {
                core::arch::nvptx::trap();
            }
        }
    }

    /// # Safety
    /// Host validates widths, alignment, count, unique indices and disjoint input.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_mgpu_unpack(view: *const TransferView) {
        // SAFETY: Unique field destinations; packed input is immutable and fenced.
        unsafe {
            let v = &*view;
            let j = thread();
            if j >= v.count {
                return;
            }
            let i = *v.indices.add(j);
            if v.width == 4 {
                *v.field.cast::<u32>().add(i) = *v.packed.cast::<u32>().add(j);
            } else if v.width == 8 {
                *v.field.cast::<u64>().add(i) = *v.packed.cast::<u64>().add(j);
            } else {
                core::arch::nvptx::trap();
            }
        }
    }

    #[inline(always)]
    unsafe fn record(v: &SourceView, step: usize) {
        // SAFETY: Exactly one owner invokes record, with validated horizon arrays.
        unsafe {
            for f in 0..v.frequencies {
                let phase = *v.phases.add(step * v.frequencies + f);
                for a in 0..3 {
                    observe::accumulate(&mut *v.dft.add(3 * f + a), *v.state.add(a + 1), phase);
                }
            }
            for a in 0..3 {
                *v.history.add(3 * step + a) = *v.state.add(a + 1);
            }
        }
    }

    /// # Safety
    /// Full unique rank-one port and coefficient arrays fit this slab; width=4.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_mgpu_port32(view: *const SourceView) {
        // SAFETY: Thread zero exclusively owns field port indices, state and DFT.
        unsafe {
            if thread() != 0 {
                return;
            }
            let v = &*view;
            if v.width != 4 {
                core::arch::nvptx::trap();
            }
            let step = *v.state.add(4) as usize;
            if step >= v.steps {
                core::arch::nvptx::trap();
            }
            rank_one32(
                core::slice::from_raw_parts(v.indices, v.count),
                core::slice::from_raw_parts(v.g.cast::<f32>(), v.count),
                core::slice::from_raw_parts(v.cb.cast::<f32>(), v.field_count),
                core::slice::from_raw_parts_mut(v.field.cast::<f32>(), v.field_count),
                v.resistance,
                *v.pulse.add(step),
                &mut *v.state.cast::<[f64; 5]>(),
            );
            record(v, step);
        }
    }

    /// # Safety
    /// Full unique rank-one port and coefficient arrays fit this slab; width=8.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_mgpu_port64(view: *const SourceView) {
        // SAFETY: Thread zero exclusively owns field port indices, state and DFT.
        unsafe {
            if thread() != 0 {
                return;
            }
            let v = &*view;
            if v.width != 8 {
                core::arch::nvptx::trap();
            }
            let step = *v.state.add(4) as usize;
            if step >= v.steps {
                core::arch::nvptx::trap();
            }
            rank_one64(
                core::slice::from_raw_parts(v.indices, v.count),
                core::slice::from_raw_parts(v.g.cast::<f64>(), v.count),
                core::slice::from_raw_parts(v.cb.cast::<f64>(), v.field_count),
                core::slice::from_raw_parts_mut(v.field.cast::<f64>(), v.field_count),
                v.resistance,
                *v.pulse.add(step),
                &mut *v.state.cast::<[f64; 5]>(),
            );
            record(v, step);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn clock_increments_once() {
        let mut clock = 298.0;
        super::increment_clock(&mut clock);
        assert_eq!(clock.to_bits(), 299.0f64.to_bits());
    }
    use super::*;
    #[test]
    fn stable_transfer_and_source_abi() {
        assert_eq!(core::mem::size_of::<TransferView>(), 40);
        assert_eq!(core::mem::size_of::<SourceView>(), 120);
    }
    #[test]
    fn rank_one32_is_the_canonical_function() {
        let mut e = [0.25f32, -0.5, 0.375];
        let mut expected = e;
        let cb = [0.125f32, 0.75, 0.625];
        let g = [0.5f32, -0.25];
        let indices = [2, 0];
        let mut state = [0.125, 0., 0., 0., 0.];
        let mut reference = state;
        for source in [1., -0.75, 0.375] {
            rank_one32(&indices, &g, &cb, &mut e, 2., source, &mut state);
            metaclaw_harp::port::rank_one(
                &indices,
                &g,
                &cb,
                &mut expected,
                2.,
                source,
                &mut reference,
            );
            assert_eq!(e.map(f32::to_bits), expected.map(f32::to_bits));
            assert_eq!(state.map(f64::to_bits), reference.map(f64::to_bits));
        }
    }
    #[test]
    fn rank_one64_single_edge_closed_form() {
        let mut e = [0.25f64];
        let mut state = [0.125, 0., 0., 0., 0.];
        rank_one64(&[0], &[0.5], &[0.125], &mut e, 2., 1., &mut state);
        let current: f64 = (1. - 0.5 * (0.125 + 0.5 * 0.25)) / (2. + 0.5 * (0.125 * 0.5 * 0.5));
        let updated = 0.25 + 0.125 * 0.5 * current;
        let voltage = 0.5 * updated;
        assert_eq!(e[0].to_bits(), updated.to_bits());
        assert_eq!(
            state.map(f64::to_bits),
            [voltage, 0.5 * (voltage + 0.125), current, 1., 1.].map(f64::to_bits)
        );
    }
    #[test]
    fn rank_one64_matches_direct_on_five_edges() {
        use metaclaw_harp::{
            Layout,
            float64::{
                Coefficients,
                executor::{Config, Direct},
            },
        };
        let layout = Layout::new([4; 3]).unwrap();
        let (ne, nh) = (layout.count(true), layout.count(false));
        let cb = vec![0.125; ne];
        let widths = [1.; 12];
        let sh = vec![1.; nh];
        let ie = vec![1.; ne];
        let ca = vec![1.; ne];
        let profiles = (0..layout.profile_rows())
            .flat_map(|_| [1., 0., 1.])
            .collect::<Vec<_>>();
        let pec = vec![0; ne];
        let indices = [5, 1, 11, 3, 7];
        let g = [0.5, -0.25, 0.0625, 0.375, 0.125];
        let pulse = [1., -0.75, 0.375];
        // The clock makes every homogeneous Yee correction smaller than the
        // ULP of the seeded E values. Direct then isolates the port update.
        let config = Config {
            layout,
            coefficients: Coefficients {
                widths: &widths,
                sh: &sh,
                ie: &ie,
                ca: &ca,
                cb: &cb,
                profiles: &profiles,
                pec: &pec,
            },
            dt: 2f64.powi(-600),
            pulse: &pulse,
            frequencies: &[1.],
            resistance: 2.,
            indices: &indices,
            g: &g,
            observer: None,
        };
        let mut reference = Direct::new(config, usize::MAX).unwrap();
        let mut e = vec![0.25; ne];
        reference
            .initialize(&e, &vec![0.; nh], &vec![0.; 2 * ne], &vec![0.; 2 * nh])
            .unwrap();
        let mut state = reference.state().port;
        for source in pulse {
            rank_one64(&indices, &g, &cb, &mut e, 2., source, &mut state);
            reference.advance(1, || false).unwrap();
            assert_eq!(
                state.map(f64::to_bits),
                reference.state().port.map(f64::to_bits)
            );
            for i in indices {
                assert_eq!(e[i].to_bits(), reference.state().e[i].to_bits());
            }
        }
    }
}
