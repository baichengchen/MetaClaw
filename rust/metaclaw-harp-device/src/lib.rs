//! Rust-authored HARP kernels, compiled with the pinned NVPTX toolchain.
//! The host validates every length, index and ownership relation before launch.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)
)]

pub mod aperture_tile;
pub mod coordinate;
pub mod dispersive;
pub mod energy;
pub mod frequency_sweep;
pub mod float64;
pub mod floquet;
pub mod floquet_blocked_dft;
pub mod floquet_correct_div;
pub mod floquet32;
pub mod floquet_fast;
pub mod floquet_indexed;
pub mod floquet_spectral_indexed;
pub mod floquet_uniform_loss;
pub mod local;
pub mod lumped;
pub mod observation64;
pub mod plane_wave;
pub mod multi_gpu;
pub mod setup;
pub mod stage;
#[cfg(target_arch = "nvptx64")]
mod stage_kernels;
pub mod sparse_observe;
pub mod unit_cell;
pub mod wave_port;

/// Device ABI shared by Rust host and kernels. All pointers refer to one context.
/// Coefficients and layout are immutable for the entire graph lifetime. Every
/// field/history output cell has one writer; E and H stages run sequentially.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct YeeDeviceView {
    pub layout: *const metaclaw_harp::Layout,
    pub widths: *const f32,
    pub sh: *const f32,
    pub ie: *const f32,
    pub ca: *const f32,
    pub cb: *const f32,
    pub profiles: *const f32,
    pub pec: *const u8,
    pub e: *mut f32,
    pub h: *mut f32,
    pub e_map: *const i32,
    pub h_map: *const i32,
    pub e_history: *mut f32,
    pub h_history: *mut f32,
    pub dt: f32,
}

/// Compact CPML addressing for the packed-only entrypoints. The ordinary Yee
/// descriptor remains shared with copper/source/observation, but its full-map
/// pointers are not consumed by these kernels. Host validates all slot extents.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedYeeDeviceView {
    pub yee: *const YeeDeviceView,
    pub rank: *const i32,
    pub descriptors: *const i32,
}

/// Scalar form of `PackedCpml::slot`, with compile-time field/component/term.
/// Callers validate the canonical rank table, descriptor extents and Layout.
#[inline(always)]
pub fn packed_slot<const C: usize, const T: usize, const E: bool>(
    l: &metaclaw_harp::Layout,
    t: usize,
    rank: &[i32],
    descriptors: &[i32],
) -> i32 {
    let q = if E {
        stage::stencil::e_coordinates::<C>(t, l)
    } else {
        stage::stencil::h_coordinates::<C>(t, l)
    };
    stage::stencil::packed_slot_at::<C, T, E>(l, q, |row| rank[row], |k| descriptors[k])
}

/// Complete Direct time-step descriptor. Clock and workspaces are resident and
/// reset by the host before each fresh solve. All indices are 64-bit on NVPTX.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StepDeviceView {
    pub yee: *const YeeDeviceView,
    pub copper_indices: *const usize,
    pub alpha: *const f64,
    pub beta: *const f64,
    pub coupling: *const f64,
    pub copper_state: *mut f64,
    pub old_copper: *mut f64,
    pub copper_count: usize,
    pub poles: usize,
    pub port_indices: *const usize,
    pub port_u: *const f64,
    pub port_g: *const f32,
    pub zero_indices: *const usize,
    pub old_port: *mut f64,
    pub old_zero: *mut f64,
    pub partial: *mut f64,
    pub port_state: *mut f64,
    pub pulse: *const f64,
    pub port_dft: *mut metaclaw_harp::observe::Complex64,
    pub history: *mut f64,
    pub port_count: usize,
    pub zero_count: usize,
    pub steps: usize,
    pub frequencies: usize,
    pub port_kind: usize,
    pub resistance: f64,
    pub metric: f64,
    pub dt: f64,
    pub phase_e: *const metaclaw_harp::observe::Complex64,
    pub phase_h: *const metaclaw_harp::observe::Complex64,
    pub observer_offsets: *const usize,
    pub observer_indices: *const usize,
    pub observer_coefficients: *const f64,
    pub observer_magnetic: *const u8,
    pub observer_dft: *mut metaclaw_harp::observe::Complex64,
    pub observer_samples: *mut u64,
    pub observers: usize,
    pub surface_indices: *const usize,
    pub surface_magnetic: *const u8,
    pub surface_scales: *const f64,
    pub surface_dft: *mut metaclaw_harp::observe::Complex64,
    pub surfaces: usize,
    /// `port_kind == 2` (distributed edges) only; empty sentinels otherwise.
    /// Rate/drive/voltage align with `port_indices` (`port_count` entries).
    pub port_rate: *const f64,
    pub port_drive: *const f64,
    pub port_voltage: *const f64,
    pub loop_indices: *const usize,
    pub loop_weights: *const f64,
    /// Unscaled `(cos, sin)` of the integer-clock voltage angle
    /// `phase_angle(f, n, dt, true) - pi*f*dt`, `steps * frequencies` rows.
    pub phase_v: *const metaclaw_harp::observe::Complex64,
    pub loop_count: usize,
}

/// Port kinds of [`StepDeviceView::port_kind`].
pub const PORT_RANK_ONE: usize = 0;
pub const PORT_UNIFORM: usize = 1;
pub const PORT_DISTRIBUTED: usize = 2;

/// Distributed-edge port arithmetic shared by the kernels and host tests, in
/// the operation order of `port_models::distributed` (`antenna_yee.hpp`).
pub mod distributed {
    /// `antenna_port_edge_one`: one local Crank-Nicolson resistor with the
    /// Norton target `drive*source`; `old` is E before the H update.
    #[inline(always)]
    pub fn edge(e: f32, cb: f32, rate: f64, drive: f64, old: f64, source: f64) -> f32 {
        let step = f64::from(cb);
        ((f64::from(e) + step * (drive * source - 0.5 * rate * old)) / (1. + 0.5 * step * rate))
            as f32
    }

    /// `antenna_port_edge_observe`: centre-line voltage and dual H-loop
    /// current; state becomes `[v, v, current, source, count+1]`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn observe(
        indices: &[usize],
        voltage: &[f64],
        e: &[f32],
        loop_indices: &[usize],
        loop_weights: &[f64],
        h: &[f32],
        source: f64,
        state: &mut [f64; 5],
    ) {
        let mut v = 0.;
        for j in 0..indices.len() {
            v += voltage[j] * f64::from(e[indices[j]]);
        }
        let mut current = 0.;
        for j in 0..loop_indices.len() {
            current += loop_weights[j] * f64::from(h[loop_indices[j]]);
        }
        state[0] = v;
        state[1] = v;
        state[2] = current;
        state[3] = source;
        state[4] += 1.;
    }
}

/// Read-only validation after production propagation. `failed` is one owned
/// atomic flag; width is exactly four or eight bytes, validated by the host.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FiniteDeviceView {
    pub values: *const u8,
    pub count: usize,
    pub width: usize,
    pub failed: *mut u32,
}

/// Scalar-coordinate specialization of the shared Yee arithmetic, over
/// bounds-checked slices; the arithmetic is [`stage::stencil`]. The generic
/// entrypoints below remain the differential oracle. No fast math or changed
/// CPML recurrence is used, including zero-drive histories.
#[cfg(any(target_arch = "nvptx64", test))]
mod specialized {
    use crate::stage::{Checked, stencil};
    use metaclaw_harp::{CellUpdate, Layout, YeeCoefficients};

    #[inline(always)]
    pub fn h<const A: usize>(
        t: usize,
        l: &Layout,
        dt: f32,
        c: &YeeCoefficients<'_>,
        e: &[f32],
        old: f32,
        history: [f32; 2],
    ) -> CellUpdate {
        stencil::h::<A, _>(t, l, dt, &Checked { c, field: e }, old, history)
    }

    #[inline(always)]
    pub fn e<const C: usize>(
        t: usize,
        l: &Layout,
        c: &YeeCoefficients<'_>,
        h: &[f32],
        old: f32,
        history: [f32; 2],
    ) -> CellUpdate {
        stencil::e::<C, _>(t, l, &Checked { c, field: h }, old, history)
    }
}

#[cfg(test)]
mod specialization_tests {
    use super::specialized;
    use metaclaw_harp::{Layout, YeeCoefficients, update_e_cell, update_h_cell};

    #[test]
    fn all_components_boundaries_pec_and_histories_match_shared_arithmetic_bits() {
        for cells in [[2, 3, 4], [5, 4, 3], [7, 6, 5]] {
            let l = Layout::new(cells).unwrap();
            let ne = l.count(true);
            let nh = l.count(false);
            let values = |n, scale: f32| {
                (0..n)
                    .map(|i| ((i * 37 % 101) as f32 - 50.) * scale)
                    .collect::<Vec<_>>()
            };
            let widths = (0..cells.iter().sum())
                .map(|i| 0.2 + (i % 7) as f32 * 0.031)
                .collect::<Vec<_>>();
            let sh = (0..nh)
                .map(|i| 0.3 + (i % 11) as f32 * 0.02)
                .collect::<Vec<_>>();
            let ie = (0..ne)
                .map(|i| 0.5 + (i % 9) as f32 * 0.04)
                .collect::<Vec<_>>();
            let ca = vec![0.97; ne];
            let cb = vec![0.013; ne];
            let pec = (0..ne).map(|i| u8::from(i % 7 == 0)).collect::<Vec<_>>();
            let profiles = (0..l.profile_rows())
                .flat_map(|i| [0.7, if i % 3 == 0 { 0. } else { -0.02 }, 0.93])
                .collect::<Vec<_>>();
            let c = YeeCoefficients {
                widths: &widths,
                sh: &sh,
                ie: &ie,
                ca: &ca,
                cb: &cb,
                profiles: &profiles,
                pec: &pec,
            };
            c.validate(&l).unwrap();
            let e = values(ne, 0.03);
            let h = values(nh, 0.04);
            for history in [[0., 0.], [0.13, -0.21], [-0.37, 0.19]] {
                for (t, &old_h) in h.iter().enumerate() {
                    let expected = update_h_cell(t, &l, 0.017, &c, &e, old_h, history);
                    let actual = if t >= l.v[27] as usize {
                        specialized::h::<2>(t, &l, 0.017, &c, &e, old_h, history)
                    } else if t >= l.v[26] as usize {
                        specialized::h::<1>(t, &l, 0.017, &c, &e, old_h, history)
                    } else {
                        specialized::h::<0>(t, &l, 0.017, &c, &e, old_h, history)
                    };
                    assert_eq!(
                        actual.value.to_bits(),
                        expected.value.to_bits(),
                        "H {cells:?} {t}"
                    );
                    assert_eq!(
                        actual.history.map(f32::to_bits),
                        expected.history.map(f32::to_bits)
                    );
                }
                for (t, &old_e) in e.iter().enumerate() {
                    let expected = update_e_cell(t, &l, &c, &h, old_e, history);
                    let actual = if t >= l.v[15] as usize {
                        specialized::e::<2>(t, &l, &c, &h, old_e, history)
                    } else if t >= l.v[14] as usize {
                        specialized::e::<1>(t, &l, &c, &h, old_e, history)
                    } else {
                        specialized::e::<0>(t, &l, &c, &h, old_e, history)
                    };
                    assert_eq!(
                        actual.value.to_bits(),
                        expected.value.to_bits(),
                        "E {cells:?} {t}"
                    );
                    assert_eq!(
                        actual.history.map(f32::to_bits),
                        expected.history.map(f32::to_bits)
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::{StepDeviceView, YeeDeviceView};
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _syncthreads, _thread_idx_x};
    use metaclaw_harp::{Layout, YeeCoefficients, update_e_cell, update_h_cell};
    use metaclaw_harp::{
        copper,
        port,
    };

    #[inline(always)]
    fn thread() -> usize {
        // SAFETY: Read-only special registers, valid inside every PTX kernel.
        unsafe { (_block_idx_x() as usize) * (_block_dim_x() as usize) + _thread_idx_x() as usize }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_finite(v: *const super::FiniteDeviceView) {
        // SAFETY: Host owns and validates descriptor, extents, width and aligned
        // flag. Fields are read only after all production kernels have fenced.
        unsafe {
            let v = &*v;
            let i = thread();
            if i >= v.count {
                return;
            }
            let bad = if v.width == 4 {
                *v.values.cast::<u32>().add(i) & 0x7f80_0000 == 0x7f80_0000
            } else {
                *v.values.cast::<u64>().add(i) & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000
            };
            if bad {
                let flag = &*v.failed.cast::<core::sync::atomic::AtomicU32>();
                flag.fetch_or(1, core::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    #[inline(always)]
    unsafe fn coefficients<'a>(v: &YeeDeviceView, l: &Layout) -> YeeCoefficients<'a> {
        // SAFETY: Host validates immutable allocation extents before dispatch.
        // These slices never cover the mutable E/H/history allocations.
        unsafe {
            YeeCoefficients {
                widths: core::slice::from_raw_parts(v.widths, (l.v[0] + l.v[1] + l.v[2]) as usize),
                sh: core::slice::from_raw_parts(v.sh, l.count(false)),
                ie: core::slice::from_raw_parts(v.ie, l.count(true)),
                ca: core::slice::from_raw_parts(v.ca, l.count(true)),
                cb: core::slice::from_raw_parts(v.cb, l.count(true)),
                profiles: core::slice::from_raw_parts(v.profiles, l.profile_rows() * 3),
                pec: core::slice::from_raw_parts(v.pec, l.count(true)),
            }
        }
    }

    #[inline(always)]
    unsafe fn history(map: *const i32, values: *const f32, t: usize) -> ([i32; 2], [f32; 2]) {
        // SAFETY: map contains two indices per cell; host validates each as -1
        // (omitted zero history) or a unique in-range packed-history index.
        unsafe {
            let indices = [*map.add(t * 2), *map.add(t * 2 + 1)];
            let mut out = [0.; 2];
            for a in 0..2 {
                if indices[a] >= 0 {
                    out[a] = *values.add(indices[a] as usize);
                }
            }
            (indices, out)
        }
    }

    #[inline(always)]
    unsafe fn store(values: *mut f32, indices: [i32; 2], next: [f32; 2]) {
        // SAFETY: Packed mapping is unique among all participating cells. No
        // whole mutable slice is created, avoiding cross-thread aliasing.
        unsafe {
            for a in 0..2 {
                if indices[a] >= 0 {
                    *values.add(indices[a] as usize) = next[a];
                }
            }
        }
    }

    /// # Safety
    /// Host-owned validated descriptor and allocation set must outlive completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_h(v: *const YeeDeviceView) {
        // SAFETY: The host owns a live descriptor and disjoint valid arrays.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = thread();
            if t >= l.count(false) {
                return;
            }
            let c = coefficients(v, l);
            let e = core::slice::from_raw_parts(v.e, l.count(true));
            let (indices, old) = history(v.h_map, v.h_history, t);
            let next = update_h_cell(t, l, v.dt, &c, e, *v.h.add(t), old);
            *v.h.add(t) = next.value;
            store(v.h_history, indices, next.history);
        }
    }

    /// # Safety
    /// Host-owned validated descriptor and allocation set must outlive completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_e(v: *const YeeDeviceView) {
        // SAFETY: H stage completed in the same ordered stream; each E cell is
        // written by exactly one thread and no thread reads another E cell.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = thread();
            if t >= l.count(true) {
                return;
            }
            let c = coefficients(v, l);
            let h = core::slice::from_raw_parts(v.h, l.count(false));
            let (indices, old) = history(v.e_map, v.e_history, t);
            let next = update_e_cell(t, l, &c, h, *v.e.add(t), old);
            *v.e.add(t) = next.value;
            store(v.e_history, indices, next.history);
        }
    }

    /// # Safety
    /// Identical validated allocation/ownership contract to `harp_rust_h`.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_h_specialized(v: *const YeeDeviceView) {
        // SAFETY: Same immutable descriptor, unique output cell and history slots.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = thread();
            if t >= l.count(false) {
                return;
            }
            let c = coefficients(v, l);
            let e = core::slice::from_raw_parts(v.e, l.count(true));
            let (indices, old) = history(v.h_map, v.h_history, t);
            let next = if t >= l.v[27] as usize {
                super::specialized::h::<2>(t, l, v.dt, &c, e, *v.h.add(t), old)
            } else if t >= l.v[26] as usize {
                super::specialized::h::<1>(t, l, v.dt, &c, e, *v.h.add(t), old)
            } else {
                super::specialized::h::<0>(t, l, v.dt, &c, e, *v.h.add(t), old)
            };
            *v.h.add(t) = next.value;
            store(v.h_history, indices, next.history);
        }
    }

    /// # Safety
    /// Identical validated allocation/ownership contract to `harp_rust_e`.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_e_specialized(v: *const YeeDeviceView) {
        // SAFETY: Ordered H completion; unique output cell and history slots.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = thread();
            if t >= l.count(true) {
                return;
            }
            let c = coefficients(v, l);
            let h = core::slice::from_raw_parts(v.h, l.count(false));
            let (indices, old) = history(v.e_map, v.e_history, t);
            let next = if t >= l.v[15] as usize {
                super::specialized::e::<2>(t, l, &c, h, *v.e.add(t), old)
            } else if t >= l.v[14] as usize {
                super::specialized::e::<1>(t, l, &c, h, *v.e.add(t), old)
            } else {
                super::specialized::e::<0>(t, l, &c, h, *v.e.add(t), old)
            };
            *v.e.add(t) = next.value;
            store(v.e_history, indices, next.history);
        }
    }

    #[inline(always)]
    unsafe fn packed_history<const C: usize, const E: bool>(
        packed: &super::PackedYeeDeviceView,
        l: &Layout,
        t: usize,
        values: *const f32,
    ) -> ([i32; 2], [f32; 2]) {
        // SAFETY: Canonical rank table and 24 checked descriptor words outlive
        // capture. Each nonnegative slot is in the matching history allocation.
        unsafe {
            let rank = core::slice::from_raw_parts(packed.rank, l.profile_rows());
            let descriptors = core::slice::from_raw_parts(packed.descriptors, 24);
            let i0 = super::packed_slot::<C, 0, E>(l, t, rank, descriptors);
            let i1 = super::packed_slot::<C, 1, E>(l, t, rank, descriptors);
            let h0 = if i0 < 0 { 0. } else { *values.add(i0 as usize) };
            let h1 = if i1 < 0 { 0. } else { *values.add(i1 as usize) };
            ([i0, i1], [h0, h1])
        }
    }

    #[inline(always)]
    unsafe fn packed_h<const C: usize>(
        p: &super::PackedYeeDeviceView,
        v: &YeeDeviceView,
        l: &Layout,
        t: usize,
    ) {
        // SAFETY: Single admitted H cell; slots have disjoint canonical ownership.
        unsafe {
            let c = coefficients(v, l);
            let e = core::slice::from_raw_parts(v.e, l.count(true));
            let (indices, old) = packed_history::<C, false>(p, l, t, v.h_history);
            let next = super::specialized::h::<C>(t, l, v.dt, &c, e, *v.h.add(t), old);
            *v.h.add(t) = next.value;
            store(v.h_history, indices, next.history);
        }
    }

    #[inline(always)]
    unsafe fn packed_e<const C: usize>(
        p: &super::PackedYeeDeviceView,
        v: &YeeDeviceView,
        l: &Layout,
        t: usize,
    ) {
        // SAFETY: Ordered H stage; single admitted E cell and disjoint history slots.
        unsafe {
            let c = coefficients(v, l);
            let h = core::slice::from_raw_parts(v.h, l.count(false));
            let (indices, old) = packed_history::<C, true>(p, l, t, v.e_history);
            let next = super::specialized::e::<C>(t, l, &c, h, *v.e.add(t), old);
            *v.e.add(t) = next.value;
            store(v.e_history, indices, next.history);
        }
    }

    /// # Safety
    /// Canonical checked compact descriptor and uniquely owned field/history buffers.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_h_packed(p: *const super::PackedYeeDeviceView) {
        // SAFETY: Host checks ABI, packed extents, source ownership and stream order.
        unsafe {
            let p = &*p;
            let v = &*p.yee;
            let l = &*v.layout;
            let t = thread();
            if t >= l.count(false) {
                return;
            }
            if t >= l.v[27] as usize {
                packed_h::<2>(p, v, l, t);
            } else if t >= l.v[26] as usize {
                packed_h::<1>(p, v, l, t);
            } else {
                packed_h::<0>(p, v, l, t);
            }
        }
    }

    /// # Safety
    /// Same checked compact descriptor contract, after ordered H completion.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_e_packed(p: *const super::PackedYeeDeviceView) {
        // SAFETY: Host checks ABI, packed extents, source ownership and stream order.
        unsafe {
            let p = &*p;
            let v = &*p.yee;
            let l = &*v.layout;
            let t = thread();
            if t >= l.count(true) {
                return;
            }
            if t >= l.v[15] as usize {
                packed_e::<2>(p, v, l, t);
            } else if t >= l.v[14] as usize {
                packed_e::<1>(p, v, l, t);
            } else {
                packed_e::<0>(p, v, l, t);
            }
        }
    }

    /// # Safety
    /// Unique snapshot arrays match the validated port/copper/zero index lengths.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_snapshot(v: *const StepDeviceView) {
        // SAFETY: Every snapshot item has one writer; all source fields are read-only.
        unsafe {
            let v = &*v;
            let y = &*v.yee;
            let t = thread();
            if t < v.copper_count {
                *v.old_copper.add(t) = f64::from(*y.e.add(*v.copper_indices.add(t)));
            }
            if t < v.port_count {
                *v.old_port.add(t) = f64::from(*y.e.add(*v.port_indices.add(t)));
            }
            if t < v.zero_count {
                *v.old_zero.add(t) = f64::from(*y.e.add(*v.zero_indices.add(t)));
            }
        }
    }

    /// # Safety
    /// Each copper index is unique and disjoint from driven/zero/PEC edges.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_copper_correct(v: *const StepDeviceView) {
        // SAFETY: Read old copper state and write only the current thread's E edge.
        unsafe {
            let v = &*v;
            let y = &*v.yee;
            let t = thread();
            if t >= v.copper_count {
                return;
            }
            let i = *v.copper_indices.add(t);
            let start = t * v.poles;
            *y.e.add(i) = copper::correct_e(
                *y.e.add(i),
                *y.cb.add(i),
                core::slice::from_raw_parts(v.alpha, v.poles),
                core::slice::from_raw_parts(v.coupling.add(start), v.poles),
                core::slice::from_raw_parts(v.copper_state.add(start), v.poles),
            );
        }
    }

    /// # Safety
    /// Launch exactly one block of 256 threads. Global reduction scratch has 256
    /// elements; block barriers cover all scratch/state writes before consumption.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_port(v: *const StepDeviceView) {
        // SAFETY: One block, unique port indices and one writer for scalar state.
        unsafe {
            let v = &*v;
            let y = &*v.yee;
            let lane = _thread_idx_x() as usize;
            let step = *v.port_state.add(4) as usize;
            if step >= v.steps {
                core::arch::nvptx::trap();
            }
            let source = *v.pulse.add(step);
            if v.port_kind == super::PORT_DISTRIBUTED {
                // Distributed ports use the two dedicated stages below.
                core::arch::nvptx::trap();
            }
            if v.port_kind == super::PORT_RANK_ONE {
                if lane == 0 {
                    port::rank_one(
                        core::slice::from_raw_parts(v.port_indices, v.port_count),
                        core::slice::from_raw_parts(v.port_g, v.port_count),
                        core::slice::from_raw_parts(y.cb, (*y.layout).count(true)),
                        core::slice::from_raw_parts_mut(y.e, (*y.layout).count(true)),
                        v.resistance,
                        source,
                        &mut *v.port_state.cast::<[f64; 5]>(),
                    );
                }
                return;
            }
            let mut sum = 0.;
            let mut j = lane;
            while j < v.port_count {
                let i = *v.port_indices.add(j);
                sum += port::uniform_term(
                    *v.port_u.add(j),
                    *v.old_port.add(j),
                    *y.e.add(i),
                    *y.cb.add(i),
                );
                j += 256;
            }
            *v.partial.add(lane) = sum;
            _syncthreads();
            let mut stride = 128;
            while stride > 0 {
                if lane < stride {
                    *v.partial.add(lane) += *v.partial.add(lane + stride);
                }
                _syncthreads();
                stride /= 2;
            }
            if lane == 0 {
                let voltage = port::uniform_voltage(source, v.resistance, *v.partial, v.metric);
                port::uniform_state(
                    &mut *v.port_state.cast::<[f64; 5]>(),
                    voltage,
                    v.resistance,
                    source,
                );
            }
            _syncthreads();
            let voltage = *v.port_state.add(1);
            j = lane;
            while j < v.port_count {
                *y.e.add(*v.port_indices.add(j)) =
                    port::uniform_e(*v.port_u.add(j), voltage, *v.old_port.add(j));
                j += 256;
            }
            j = lane;
            while j < v.zero_count {
                *y.e.add(*v.zero_indices.add(j)) = (-*v.old_zero.add(j)) as f32;
                j += 256;
            }
        }
    }

    /// `antenna_port_edges`: one thread per distributed source edge, after the
    /// E update and copper correction. Old E was captured by the snapshot.
    ///
    /// # Safety
    /// Unique validated port indices; rate/drive/old arrays have `port_count`.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_port_edges(v: *const StepDeviceView) {
        // SAFETY: Each thread reads and writes only its own unique E edge.
        unsafe {
            let v = &*v;
            let y = &*v.yee;
            let j = thread();
            if j >= v.port_count {
                return;
            }
            let step = *v.port_state.add(4) as usize;
            if v.port_kind != super::PORT_DISTRIBUTED || step >= v.steps {
                core::arch::nvptx::trap();
            }
            let i = *v.port_indices.add(j);
            *y.e.add(i) = super::distributed::edge(
                *y.e.add(i),
                *y.cb.add(i),
                *v.port_rate.add(j),
                *v.port_drive.add(j),
                *v.old_port.add(j),
                *v.pulse.add(step),
            );
        }
    }

    /// `antenna_port_edges_observe`: a separate launch, so every resistor has
    /// committed before the single-thread probe and clock increment.
    ///
    /// # Safety
    /// Validated port/loop index arrays; one thread writes the scalar state.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_port_edges_observe(v: *const StepDeviceView) {
        // SAFETY: Fields are read-only here; thread 0 owns the port state.
        unsafe {
            let v = &*v;
            let y = &*v.yee;
            if thread() != 0 {
                return;
            }
            let step = *v.port_state.add(4) as usize;
            if v.port_kind != super::PORT_DISTRIBUTED || step >= v.steps {
                core::arch::nvptx::trap();
            }
            let l = &*y.layout;
            super::distributed::observe(
                core::slice::from_raw_parts(v.port_indices, v.port_count),
                core::slice::from_raw_parts(v.port_voltage, v.port_count),
                core::slice::from_raw_parts(y.e, l.count(true)),
                core::slice::from_raw_parts(v.loop_indices, v.loop_count),
                core::slice::from_raw_parts(v.loop_weights, v.loop_count),
                core::slice::from_raw_parts(y.h, l.count(false)),
                *v.pulse.add(step),
                &mut *v.port_state.cast::<[f64; 5]>(),
            );
        }
    }

    /// # Safety
    /// Each copper-state slot has a unique thread; port/E correction precedes it.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_copper_update(v: *const StepDeviceView) {
        // SAFETY: Validated pole count/lengths; one state writer per surface/pole.
        unsafe {
            let v = &*v;
            let y = &*v.yee;
            let t = thread();
            if t >= v.copper_count * v.poles {
                return;
            }
            let q = t % v.poles;
            let m = t / v.poles;
            let i = *v.copper_indices.add(m);
            *v.copper_state.add(t) = copper::update_pole(
                *v.alpha.add(q),
                *v.beta.add(q),
                *v.coupling.add(t),
                *v.copper_state.add(t),
                *v.old_copper.add(m),
                *y.e.add(i),
            );
        }
    }

    /// # Safety
    /// Unique observer/frequency outputs, validated CSR arrays and precomputed
    /// unscaled phases. Port increments the resident clock exactly once per step.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_rust_observe(v: *const StepDeviceView) {
        // SAFETY: The unchanged full-roster descriptor owns every output lane.
        unsafe {
            let v = &*v;
            super::sparse_observe::observe_item::<false>(v, core::ptr::null(), v.frequencies, thread());
        }
    }

    /// # Safety
    /// The step and element descriptors are validated and the source/correction
    /// launch has completed. Each thread owns a distinct element-frequency pair.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_lumped_observe_byval(p: crate::lumped::LumpedObserveParams) {
        // SAFETY: Both sets of outputs are disjoint and sized by the host.
        unsafe {
            let t = thread();
            if t < p.base {
                let v = &*p.step;
                super::sparse_observe::observe_item::<false>(v, core::ptr::null(), v.frequencies, t);
            } else {
                let u = t - p.base;
                let l = &p.lumped;
                if u < l.elements * l.frequencies {
                    crate::lumped::accumulate(l, u / l.frequencies, u % l.frequencies);
                }
            }
        }
    }
}

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: A violated device bound aborts the kernel, never returns a result.
    unsafe { core::arch::nvptx::trap() }
}

pub mod temporal64;
