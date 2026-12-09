//! Kernel entry points for the general Direct stage image.
use crate::stage::{
    MagneticParams, PORT_BLOCK, PortParams, SnapshotParams, YeeParams, electric_cell,
    magnetic_cell, rank_one, snapshot_item, stencil,
};
use crate::{PORT_RANK_ONE, PORT_UNIFORM};
use core::arch::nvptx::{_block_dim_x, _block_idx_x, _syncthreads, _thread_idx_x, trap};
use metaclaw_harp::port;

#[inline(always)]
fn thread() -> usize {
    // SAFETY: Read-only special registers, valid inside every PTX kernel.
    unsafe { (_block_idx_x() as usize) * (_block_dim_x() as usize) + _thread_idx_x() as usize }
}

#[inline(always)]
unsafe fn magnetic_stage<const PACKED: bool>(p: &MagneticParams) {
    let t = thread();
    // SAFETY: Host-validated descriptor; the gather and the H update read
    // E only, and every output item/cell/history slot has one writer.
    unsafe {
        snapshot_item(&p.snapshot, t);
        if t < stencil::cells(&p.yee.layout, false) {
            magnetic_cell::<PACKED>(&p.yee, t);
        }
    }
}

#[inline(always)]
unsafe fn electric_stage<const PACKED: bool>(p: &YeeParams) {
    let t = thread();
    // SAFETY: Ordered after the H stage; unique E cell and history slots.
    unsafe {
        if t < stencil::cells(&p.layout, true) {
            electric_cell::<PACKED>(p, t);
        }
    }
}

/// # Safety
/// Host-validated by-value descriptor; launch covers `max(nh, gather)`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn harp_rust_h_packed_byval(p: MagneticParams) {
    // SAFETY: Forwarded launch contract.
    unsafe { magnetic_stage::<true>(&p) }
}

/// # Safety
/// As `harp_rust_h_packed_byval`, with dense term-major histories.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn harp_rust_h_dense_byval(p: MagneticParams) {
    // SAFETY: Forwarded launch contract.
    unsafe { magnetic_stage::<false>(&p) }
}

/// # Safety
/// Host-validated by-value descriptor, after ordered H completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn harp_rust_e_packed_byval(p: YeeParams) {
    // SAFETY: Forwarded launch contract.
    unsafe { electric_stage::<true>(&p) }
}

/// # Safety
/// As `harp_rust_e_packed_byval`, with dense term-major histories.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn harp_rust_e_dense_byval(p: YeeParams) {
    // SAFETY: Forwarded launch contract.
    unsafe { electric_stage::<false>(&p) }
}

/// # Safety
/// Validated index arrays; launch covers the largest gather count.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn harp_rust_snapshot_byval(s: SnapshotParams) {
    // SAFETY: Forwarded launch contract.
    unsafe { snapshot_item(&s, thread()) }
}

/// Exactly one block of `PORT_BLOCK` threads. Unique port indices; one
/// writer for the scalar state; block barriers order all scratch writes.
///
/// # Safety
/// Host-validated descriptor; `partial` holds `max(256, 2*count)` f64.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn harp_rust_port_byval(p: PortParams) {
    // SAFETY: Forwarded launch contract.
    unsafe {
        let lane = _thread_idx_x() as usize;
        let step = *p.state.add(4) as usize;
        if step >= p.steps {
            trap();
        }
        let source = *p.pulse.add(step);
        if p.kind == PORT_RANK_ONE {
            rank_one_stage(&p, lane, source);
        } else if p.kind == PORT_UNIFORM {
            uniform_stage(&p, lane, source);
        } else {
            trap();
        }
    }
}

/// # Safety
/// The port and all element supports are host-validated and disjoint.
/// Block zero owns the port and later blocks own distinct elements.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn harp_lumped_port_byval(p: crate::lumped::LumpedPortParams) {
    // SAFETY: Port scratch and clock belong to block zero. Other blocks
    // update only their disjoint elements and never read the clock.
    unsafe {
        if _block_dim_x() as usize != PORT_BLOCK || p.port.kind != PORT_RANK_ONE {
            trap();
        }
        let lane = _thread_idx_x() as usize;
        let block = _block_idx_x() as usize;
        if block == 0 {
            let step = *p.port.state.add(4) as usize;
            if step >= p.port.steps {
                trap();
            }
            let source = *p.port.pulse.add(step);
            rank_one_stage(&p.port, lane, source);
        } else {
            crate::lumped::correct::<f32, true>(&p.lumped, (block - 1) * PORT_BLOCK + lane);
        }
    }
}

/// `port::rank_one`: products in parallel, sums sequentially on lane 0 in
/// edge order, then parallel commits and one ordered voltage sum.
#[inline(always)]
unsafe fn rank_one_stage(p: &PortParams, lane: usize, source: f64) {
    // SAFETY: `harp_rust_port_byval` contract. Edge j is owned by lane
    // j mod PORT_BLOCK; barriers separate every scratch/state hand-off.
    unsafe {
        let n = p.count;
        let mut j = lane;
        while j < n {
            let i = *p.indices.add(j);
            let (free, beta) = rank_one::terms(*p.g.add(j), *p.e.add(i), *p.cb.add(i));
            *p.partial.add(j) = free;
            *p.partial.add(n + j) = beta;
            j += PORT_BLOCK;
        }
        _syncthreads();
        if lane == 0 {
            let (mut free, mut beta) = (0., 0.);
            for j in 0..n {
                free += *p.partial.add(j);
                beta += *p.partial.add(n + j);
            }
            *p.state.add(2) = rank_one::current(source, p.resistance, *p.state, free, beta);
        }
        _syncthreads();
        let current = *p.state.add(2);
        j = lane;
        while j < n {
            let i = *p.indices.add(j);
            let (next, voltage) = rank_one::commit(*p.g.add(j), *p.e.add(i), *p.cb.add(i), current);
            *p.e.add(i) = next;
            *p.partial.add(j) = voltage;
            j += PORT_BLOCK;
        }
        _syncthreads();
        if lane == 0 {
            let mut voltage = 0.;
            for j in 0..n {
                voltage += *p.partial.add(j);
            }
            rank_one::finish(&mut *p.state.cast::<[f64; 5]>(), voltage, current, source);
        }
    }
}

/// The modal uniform source with CUDA's fixed 256-lane reduction tree.
#[inline(always)]
unsafe fn uniform_stage(p: &PortParams, lane: usize, source: f64) {
    // SAFETY: `harp_rust_port_byval` contract; identical ownership to the
    // descriptor-ABI `harp_rust_port`. The one block owns a fixed 256-lane
    // shared reduction workspace (scoped PTX declaration, entered by all
    // lanes on the same uniform path); every lane writes its slot first.
    unsafe {
        let partial: *mut f64;
        core::arch::asm!(
            "{{ .shared .align 8 .b8 harp_port_partial[2048];",
            "cvta.shared.u64 {partial}, harp_port_partial; }}",
            partial = out(reg64) partial,
            options(nostack),
        );
        let mut sum = 0.;
        let mut j = lane;
        while j < p.count {
            let i = *p.indices.add(j);
            sum += port::uniform_term(*p.u.add(j), *p.old_port.add(j), *p.e.add(i), *p.cb.add(i));
            j += PORT_BLOCK;
        }
        *partial.add(lane) = sum;
        _syncthreads();
        let mut stride = PORT_BLOCK / 2;
        while stride > 0 {
            if lane < stride {
                *partial.add(lane) += *partial.add(lane + stride);
            }
            _syncthreads();
            stride /= 2;
        }
        if lane == 0 {
            let voltage = port::uniform_voltage(source, p.resistance, *partial, p.metric);
            port::uniform_state(
                &mut *p.state.cast::<[f64; 5]>(),
                voltage,
                p.resistance,
                source,
            );
        }
        _syncthreads();
        let voltage = *p.state.add(1);
        j = lane;
        while j < p.count {
            *p.e.add(*p.indices.add(j)) = port::uniform_e(*p.u.add(j), voltage, *p.old_port.add(j));
            j += PORT_BLOCK;
        }
        j = lane;
        while j < p.zero_count {
            *p.e.add(*p.zero_indices.add(j)) = (-*p.old_zero.add(j)) as f32;
            j += PORT_BLOCK;
        }
    }
}
