//! Separate original REAL=double device ABI. The accepted FP32 entrypoints are
//! unchanged. Host admission binds every allocation and ordered stage.
use metaclaw_harp::observe::Complex64;

mod yee_view;
pub use yee_view::YeeView;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StepView {
    pub yee: *const YeeView,
    pub indices: *const usize,
    pub g: *const f64,
    pub count: usize,
    pub pulse: *const f64,
    pub steps: usize,
    pub resistance: f64,
    pub port: *mut f64,
    pub frequencies: usize,
    /// Host computes original negative-DFT phase * dt, with exact mode clock.
    pub phase_port: *const Complex64,
    pub phase_e: *const Complex64,
    pub phase_h: *const Complex64,
    pub dft: *mut Complex64,
    pub history: *mut f64,
    pub observer_count: usize,
    pub observer_offsets: *const usize,
    pub observer_indices: *const usize,
    pub observer_coefficients: *const f64,
    pub observer_magnetic: *const u8,
    pub observer_dft: *mut Complex64,
    pub observer_samples: *mut u64,
}

/// Packed snapshot roster shared by all uniform sheets in one graph step.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TerminalSnapshotView {
    pub electric: *const f64,
    pub indices: *const usize,
    pub old: *mut f64,
    pub count: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LocalView {
    pub step: *const StepView,
    pub n: usize,
    pub nh: usize,
    pub rank: usize,
    pub compact: usize,
    pub electric: *const usize,
    pub magnetic: *const usize,
    pub curl: *const f64,
    pub source_geometry: *const f64,
    pub old_map: *const f64,
    pub magnetic_map: *const f64,
    pub source_map: *const f64,
    pub basis: *const f64,
    pub old_e: *mut f64,
    pub old_h: *mut f64,
    pub z: *mut f64,
    pub next_z: *mut f64,
    pub next_e: *mut f64,
}

/// FP64 Direct physics beside the original rank-one `StepView`: surface
/// copper (`antenna_skin_*`), the uniform-current mode (`antenna_port_mode`)
/// with its zero constraints, and the closed-surface power monitor
/// (`antenna_surface`). Indices are 64-bit; every extent is host-validated.
/// `port_kind` uses [`crate::PORT_RANK_ONE`] or [`crate::PORT_UNIFORM`]; the
/// uniform mode uses `StepView::indices/count`, its `g` is never read.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicsView {
    pub step: *const StepView,
    pub copper_indices: *const usize,
    pub alpha: *const f64,
    pub beta: *const f64,
    pub coupling: *const f64,
    pub copper_state: *mut f64,
    pub old_copper: *mut f64,
    pub copper_count: usize,
    pub poles: usize,
    pub port_kind: usize,
    pub port_u: *const f64,
    pub metric: f64,
    pub zero_indices: *const usize,
    pub zero_count: usize,
    pub old_port: *mut f64,
    pub old_zero: *mut f64,
    /// Exactly 256 FP64 reduction lanes for the uniform mode.
    pub partial: *mut f64,
    pub surface_indices: *const usize,
    pub surface_magnetic: *const u8,
    pub surface_scales: *const f64,
    /// Unscaled original CUDA `mon_phase`, `steps * frequencies` rows each.
    pub surface_phase_e: *const Complex64,
    pub surface_phase_h: *const Complex64,
    pub surface_dft: *mut Complex64,
    pub surfaces: usize,
}

/// REAL=double arithmetic shared by the FP64 kernels and host tests, in the
/// `antenna_cuda.cu` operation order.
pub mod physics {
    /// `antenna_skin_correct` for one copper edge.
    #[inline(always)]
    pub fn copper_correct(e: f64, cb: f64, alpha: &[f64], coupling: &[f64], state: &[f64]) -> f64 {
        let mut memory = 0.;
        for q in 0..alpha.len() {
            memory += 0.5 * coupling[q] * (1. + alpha[q]) * state[q];
        }
        e - cb * memory
    }
    /// `antenna_skin_update` for one surface/pole state.
    #[inline(always)]
    pub fn copper_update(
        alpha: f64,
        beta: f64,
        coupling: f64,
        state: f64,
        old: f64,
        e: f64,
    ) -> f64 {
        alpha * state + beta * coupling * (old + e)
    }
    /// One `antenna_port_mode` reduction term.
    #[inline(always)]
    pub fn uniform_term(u: f64, old: f64, e: f64, cb: f64) -> f64 {
        metaclaw_harp::port::uniform_term_f64(u, old, e, cb)
    }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _grid_dim_x, _syncthreads, _thread_idx_x};
    use metaclaw_harp::{Layout, float64, observe, port};
    #[inline(always)]
    fn index() -> usize {
        // SAFETY: Read-only per-kernel registers.
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize }
    }
    unsafe fn coefficients<'a>(v: &YeeView, l: &Layout) -> float64::Coefficients<'a> {
        // SAFETY: The host validates every immutable array's exact length.
        unsafe {
            float64::Coefficients {
                widths: core::slice::from_raw_parts(v.widths, (l.v[0] + l.v[1] + l.v[2]) as usize),
                sh: core::slice::from_raw_parts(v.sh, l.count(false)),
                ie: core::slice::from_raw_parts(v.ie, l.count(true)),
                ca: core::slice::from_raw_parts(v.ca, l.count(true)),
                cb: core::slice::from_raw_parts(v.cb, l.count(true)),
                profiles: core::slice::from_raw_parts(v.profiles, 3 * l.profile_rows()),
                pec: core::slice::from_raw_parts(v.pec, l.count(true)),
            }
        }
    }
    /// # Safety
    /// Validated dense FP64 state. Each thread owns one H and two histories.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_h(v: *const YeeView) {
        // SAFETY: Stage order provides immutable E and disjoint H/history cells.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = index();
            let n = l.count(false);
            if t >= n {
                return;
            }
            let next = float64::update_h_cell(
                t,
                l,
                v.dt,
                &coefficients(v, l),
                core::slice::from_raw_parts(v.e, l.count(true)),
                *v.h.add(t),
                [*v.hh.add(t), *v.hh.add(n + t)],
            );
            *v.h.add(t) = next.value;
            *v.hh.add(t) = next.history[0];
            *v.hh.add(n + t) = next.history[1];
        }
    }
    /// # Safety
    /// Completed H stage, validated dense FP64 state and unique E writers.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_e(v: *const YeeView) {
        // SAFETY: All referenced arrays are host-bound and H is immutable here.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = index();
            let n = l.count(true);
            if t >= n {
                return;
            }
            let next = float64::update_e_cell(
                t,
                l,
                &coefficients(v, l),
                core::slice::from_raw_parts(v.h, l.count(false)),
                *v.e.add(t),
                [*v.he.add(t), *v.he.add(n + t)],
            );
            *v.e.add(t) = next.value;
            *v.he.add(t) = next.history[0];
            *v.he.add(n + t) = next.history[1];
        }
    }
    /// Reciprocal cell widths of the lean stages: the host binds `widths` to
    /// `2 * (nx + ny + nz)` values, the widths and then `1 / width` of each.
    #[inline(always)]
    unsafe fn inverse_widths<'a>(v: &YeeView, l: &Layout) -> &'a [f64] {
        let n = (l.v[0] + l.v[1] + l.v[2]) as usize;
        // SAFETY: Only the lean stages call this; the host admits them only
        // after it has bound the doubled table.
        unsafe { core::slice::from_raw_parts(v.widths.add(n), n) }
    }
    /// # Safety
    /// Same contract as `harp_f64_h`, and `widths` is the doubled table of
    /// [`inverse_widths`]. A cell with two identity CPML rows keeps its two
    /// zero histories untouched. Divisions by a cell width are multiplications
    /// by its reciprocal.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_h_lean(v: *const YeeView) {
        // SAFETY: Stage order provides immutable E and disjoint H/history cells.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = index();
            let n = l.count(false);
            if t >= n {
                return;
            }
            let c = coefficients(v, l);
            let (a, q) = l.decode32(t, false);
            let interior = float64::h_interior(a, q, l, &c);
            let history = if interior {
                [0.; 2]
            } else {
                [*v.hh.add(t), *v.hh.add(n + t)]
            };
            let next = float64::update_h_decoded(
                a,
                q,
                t,
                l,
                v.dt,
                &c,
                core::slice::from_raw_parts(v.e, l.count(true)),
                *v.h.add(t),
                history,
                Some(inverse_widths(v, l)),
                interior,
            );
            *v.h.add(t) = next.value;
            if !interior {
                *v.hh.add(t) = next.history[0];
                *v.hh.add(n + t) = next.history[1];
            }
        }
    }
    /// # Safety
    /// Same contract as `harp_f64_e`; see `harp_f64_h_lean`.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_e_lean(v: *const YeeView) {
        // SAFETY: All referenced arrays are host-bound and H is immutable here.
        unsafe {
            let v = &*v;
            let l = &*v.layout;
            let t = index();
            let n = l.count(true);
            if t >= n {
                return;
            }
            let c = coefficients(v, l);
            let (component, q) = l.decode32(t, true);
            let interior = float64::e_interior(component, q, l, &c);
            let history = if interior {
                [0.; 2]
            } else {
                [*v.he.add(t), *v.he.add(n + t)]
            };
            let next = float64::update_e_decoded(
                component,
                q,
                t,
                l,
                &c,
                core::slice::from_raw_parts(v.h, l.count(false)),
                *v.e.add(t),
                history,
                Some(inverse_widths(v, l)),
                interior,
            );
            *v.e.add(t) = next.value;
            if !interior {
                *v.he.add(t) = next.history[0];
                *v.he.add(n + t) = next.history[1];
            }
        }
    }
    /// # Safety
    /// Rank-one source indices are unique/in range; exactly one port writer.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_port(v: *const StepView) {
        // SAFETY: Single thread runs original antenna_port_one in FP64 order.
        unsafe {
            if index() != 0 {
                return;
            }
            let v = &*v;
            let y = &*v.yee;
            let step = *v.port.add(4) as usize;
            if step >= v.steps {
                return;
            }
            let source = *v.pulse.add(step);
            let (mut freev, mut beta) = (0., 0.);
            for j in 0..v.count {
                let i = *v.indices.add(j);
                let g = *v.g.add(j);
                freev += g * *y.e.add(i);
                beta += *y.cb.add(i) * g * g;
            }
            let current = (source - 0.5 * (*v.port + freev)) / (v.resistance + 0.5 * beta);
            let mut voltage = 0.;
            for j in 0..v.count {
                let i = *v.indices.add(j);
                let g = *v.g.add(j);
                *y.e.add(i) += *y.cb.add(i) * g * current;
                voltage += g * *y.e.add(i);
            }
            *v.port.add(1) = 0.5 * (voltage + *v.port);
            *v.port.add(2) = current;
            *v.port = voltage;
            *v.port.add(3) = source;
            *v.port.add(4) += 1.;
        }
    }
    /// # Safety
    /// Disjoint DFT outputs, CSR bounds and clock-bound phase arrays validated.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_observe(v: *const StepView) {
        // SAFETY: Port is committed; one writer per frequency/output cell.
        unsafe {
            let v = &*v;
            let y = &*v.yee;
            let t = index();
            let step = *v.port.add(4) as usize - 1;
            if t < v.frequencies {
                let phase = *v.phase_port.add(step * v.frequencies + t);
                for a in 0..3 {
                    observe::accumulate(&mut *v.dft.add(3 * t + a), *v.port.add(a + 1), phase);
                }
            }
            if t < 3 {
                *v.history.add(step * 3 + t) = *v.port.add(t + 1);
            }
            if t < v.observer_count * v.frequencies {
                let m = t / v.frequencies;
                let f = t % v.frequencies;
                let h = *v.observer_magnetic.add(m) != 0;
                let field = if h { y.h } else { y.e };
                let mut value = 0.;
                for q in *v.observer_offsets.add(m)..*v.observer_offsets.add(m + 1) {
                    value +=
                        *v.observer_coefficients.add(q) * *field.add(*v.observer_indices.add(q));
                }
                let phase = if h { v.phase_h } else { v.phase_e };
                observe::accumulate(
                    &mut *v.observer_dft.add(t),
                    value,
                    *phase.add(step * v.frequencies + f),
                );
                if f == 0 {
                    *v.observer_samples.add(m) += 1;
                }
            }
        }
    }
    /// # Safety
    /// Unique admitted local indices; snapshot before the exterior H stage.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_local_snapshot(v: *const LocalView) {
        // SAFETY: Read-only fields and disjoint local snapshot arrays.
        unsafe {
            let v = &*v;
            let y = &*(*v.step).yee;
            let i = index();
            if i < v.n {
                *v.old_e.add(i) = *y.e.add(*v.electric.add(i));
            }
            if i < v.nh {
                *v.old_h.add(i) = *y.h.add(*v.magnetic.add(i));
            }
        }
    }
    /// # Safety
    /// Original GPU projected/full maps are bound to this exact local operator.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_local_apply(v: *const LocalView) {
        // SAFETY: Immutable maps/old state; one writer per next reduced entry.
        unsafe {
            let v = &*v;
            let s = &*v.step;
            let y = &*s.yee;
            let r = index();
            if r >= v.rank {
                return;
            }
            let mut value = 0.;
            let old = if v.compact != 0 { v.z } else { v.old_e };
            let count = if v.compact != 0 { v.rank } else { v.n };
            for j in 0..count {
                value += *v.old_map.add(r * count + j) * *old.add(j);
            }
            for q in 0..v.nh {
                value += *v.magnetic_map.add(r * v.nh + q)
                    * (*v.old_h.add(q) + *y.h.add(*v.magnetic.add(q)));
            }
            value += *v.source_map.add(r) * *s.pulse.add(*s.port.add(4) as usize);
            *v.next_z.add(r) = value;
        }
    }
    /// # Safety
    /// Basis has n*rank entries and reconstruction follows complete map stage.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_local_reconstruct(v: *const LocalView) {
        // SAFETY: One writer per next E entry; next_z read-only after map stage.
        unsafe {
            let v = &*v;
            let j = index();
            if j >= v.n {
                return;
            }
            let mut value = 0.;
            for r in 0..v.rank {
                value += *v.basis.add(j * v.rank + r) * *v.next_z.add(r);
            }
            *v.next_e.add(j) = value;
        }
    }
    /// # Safety
    /// Local H has no CPML/copper and unique indices; correction precedes E.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_local_h(v: *const LocalView) {
        // SAFETY: Disjoint H writes; all old/new local E values are immutable.
        unsafe {
            let v = &*v;
            let y = &*(*v.step).yee;
            let q = index();
            if q >= v.nh {
                return;
            }
            let mut correction = 0.;
            for j in 0..v.n {
                correction += *v.curl.add(q * v.n + j) * (*v.old_e.add(j) - *v.next_e.add(j));
            }
            *y.h.add(*v.magnetic.add(q)) += 0.5 * y.dt * correction;
        }
    }
    /// # Safety
    /// Completed E stage; unique local E and reduced-state commit slots.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_local_commit(v: *const LocalView) {
        // SAFETY: Each thread owns disjoint E/z cells; source reads them later.
        unsafe {
            let v = &*v;
            let y = &*(*v.step).yee;
            let i = index();
            if i < v.n {
                *y.e.add(*v.electric.add(i)) = *v.next_e.add(i);
            }
            if i < v.rank {
                *v.z.add(i) = *v.next_z.add(i);
            }
        }
    }
    /// # Safety
    /// Complete local commit; sole port writer uses original integer clock.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_local_port(v: *const LocalView) {
        // SAFETY: Single thread, validated local/source arrays and pulse clock.
        unsafe {
            if index() != 0 {
                return;
            }
            let v = &*v;
            let s = &*v.step;
            let source = *s.pulse.add(*s.port.add(4) as usize);
            let (mut voltage, mut old_voltage) = (0., 0.);
            for j in 0..v.n {
                voltage += *v.source_geometry.add(j) * *v.next_e.add(j);
                old_voltage += *v.source_geometry.add(j) * *v.old_e.add(j);
            }
            let mid = 0.5 * (voltage + old_voltage);
            *s.port = voltage;
            *s.port.add(1) = mid;
            *s.port.add(2) = (source - mid) / s.resistance;
            *s.port.add(3) = source;
            *s.port.add(4) += 1.;
        }
    }
    /// Previous copper, uniform-mode and zero-constraint E before the H stage
    /// (`antenna_skin_prepare` and the `antenna_h_mode` gathers).
    ///
    /// # Safety
    /// Unique validated index rosters; snapshot arrays match their lengths.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_snapshot(v: *const PhysicsView) {
        // SAFETY: One writer per snapshot slot; E is read-only in this stage.
        unsafe {
            let v = &*v;
            let s = &*v.step;
            let y = &*s.yee;
            let t = index();
            if t < v.copper_count {
                *v.old_copper.add(t) = *y.e.add(*v.copper_indices.add(t));
            }
            if v.port_kind == crate::PORT_UNIFORM && t < s.count {
                *v.old_port.add(t) = *y.e.add(*s.indices.add(t));
            }
            if t < v.zero_count {
                *v.old_zero.add(t) = *y.e.add(*v.zero_indices.add(t));
            }
        }
    }

    /// # Safety
    /// The descriptor binds a validated flat electric roster and equally sized old buffer.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_terminal_snapshot(v: *const TerminalSnapshotView) {
        unsafe {
            let v = &*v;
            let j = index();
            if j < v.count {
                *v.old.add(j) = *v.electric.add(*v.indices.add(j));
            }
        }
    }
    /// # Safety
    /// Copper edges are unique and disjoint from source, zero and PEC edges.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_copper_correct(v: *const PhysicsView) {
        // SAFETY: Each thread reads old copper memory and writes its own edge.
        unsafe {
            let v = &*v;
            let y = &*(*v.step).yee;
            let t = index();
            if t >= v.copper_count {
                return;
            }
            let i = *v.copper_indices.add(t);
            let start = t * v.poles;
            *y.e.add(i) = physics::copper_correct(
                *y.e.add(i),
                *y.cb.add(i),
                core::slice::from_raw_parts(v.alpha, v.poles),
                core::slice::from_raw_parts(v.coupling.add(start), v.poles),
                core::slice::from_raw_parts(v.copper_state.add(start), v.poles),
            );
        }
    }
    /// `antenna_port_mode`: one deterministic 256-lane reduction, then the
    /// parallel mode write and the dedicated zero constraints.
    ///
    /// # Safety
    /// Exactly one block of 256 threads; `partial` has 256 lanes; unique
    /// source/zero indices. Barriers order every scratch/state write.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_port_mode(v: *const PhysicsView) {
        unsafe { uniform_port(v) }
    }

    /// # Safety
    /// Exactly one 256-lane block and the same descriptor contract as the one-port mode.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_terminal_uniform(v: *const PhysicsView) {
        unsafe { uniform_port(v) }
    }

    #[inline(always)]
    unsafe fn uniform_port(v: *const PhysicsView) {
        // SAFETY: One block, unique indices and one writer of the port state.
        unsafe {
            if _grid_dim_x() != 1 || _block_dim_x() != 256 || v.is_null() {
                core::arch::nvptx::trap();
            }
            let v = &*v;
            let s = &*v.step;
            let y = &*s.yee;
            if v.port_kind != crate::PORT_UNIFORM {
                core::arch::nvptx::trap();
            }
            let lane = _thread_idx_x() as usize;
            let step = *s.port.add(4) as usize;
            if step >= s.steps {
                core::arch::nvptx::trap();
            }
            let mut sum = 0.;
            let mut j = lane;
            while j < s.count {
                let i = *s.indices.add(j);
                sum += physics::uniform_term(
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
                let source = *s.pulse.add(step);
                let voltage = port::uniform_voltage(source, s.resistance, *v.partial, v.metric);
                port::uniform_state(
                    &mut *s.port.cast::<[f64; 5]>(),
                    voltage,
                    s.resistance,
                    source,
                );
            }
            _syncthreads();
            let voltage = *s.port.add(1);
            j = lane;
            while j < s.count {
                *y.e.add(*s.indices.add(j)) =
                    port::uniform_e_f64(*v.port_u.add(j), voltage, *v.old_port.add(j));
                j += 256;
            }
            j = lane;
            while j < v.zero_count {
                *y.e.add(*v.zero_indices.add(j)) = -*v.old_zero.add(j);
                j += 256;
            }
        }
    }
    /// # Safety
    /// One thread per surface/pole state; the port stage has committed E.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_copper_update(v: *const PhysicsView) {
        // SAFETY: Validated pole count/lengths; one state writer per slot.
        unsafe {
            let v = &*v;
            let y = &*(*v.step).yee;
            let t = index();
            if t >= v.copper_count * v.poles {
                return;
            }
            let q = t % v.poles;
            let m = t / v.poles;
            *v.copper_state.add(t) = physics::copper_update(
                *v.alpha.add(q),
                *v.beta.add(q),
                *v.coupling.add(t),
                *v.copper_state.add(t),
                *v.old_copper.add(m),
                *y.e.add(*v.copper_indices.add(m)),
            );
        }
    }
    /// `antenna_surface` with the original unscaled `mon_phase`, accumulated
    /// as `(value * phase) * dt`. Launched after the port clock increment.
    ///
    /// # Safety
    /// One writer per monitor/frequency cell; validated phase-table extents.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_f64_surface(v: *const PhysicsView) {
        // SAFETY: Fields are read-only; each thread owns one DFT accumulator.
        unsafe {
            let v = &*v;
            let s = &*v.step;
            let y = &*s.yee;
            let t = index();
            let nf = s.frequencies;
            if t >= v.surfaces * nf {
                return;
            }
            let step = *s.port.add(4) as usize - 1;
            let m = t / nf;
            let f = t % nf;
            let magnetic = *v.surface_magnetic.add(m) != 0;
            let field = if magnetic { y.h } else { y.e };
            let value = *v.surface_scales.add(m) * *field.add(*v.surface_indices.add(m));
            let phase = if magnetic {
                v.surface_phase_h
            } else {
                v.surface_phase_e
            };
            observe::accumulate_surface(
                &mut *v.surface_dft.add(t),
                value,
                *phase.add(step * nf + f),
                y.dt,
            );
        }
    }
}
