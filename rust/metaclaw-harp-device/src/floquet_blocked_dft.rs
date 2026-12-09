//! Exact eight-sample temporal blocking of the original complex128 observers.
//!
//! COPY runs at the original field/observation clock. FLUSH runs after the
//! original clock increment; each output repeats the same chronological rounded
//! multiply/add operations. COMMIT is a separate ordered single-writer stage.
//! Host admission/reset/cleanup and physical qualification remain mandatory.
use crate::coordinate::Divider;
use crate::floquet::FloquetView;
use crate::floquet_spectral_indexed::{LossDftIndexedView, PlaneDftIndexedView};

pub const BLOCK_SAMPLES: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockPlaneView {
    pub base: PlaneDftIndexedView,
    /// [step modulo8][12*Nxy], raw binary64 field values, not phasors.
    pub history: *mut f64,
    pub flushed_steps: *const u64,
    pub by_samples: Divider,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockLossView {
    pub base: LossDftIndexedView,
    /// [step modulo8][original actual sparse support count].
    pub history: *mut f64,
    pub flushed_steps: *const u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CommitView {
    pub yee: *const FloquetView,
    pub flushed_steps: *mut u64,
    /// Sticky; only this one-thread commit stage writes it.
    pub invalid: *mut u32,
}
/// Resident24-byte descriptor, passed to the kernel as one device pointer.
pub type CommitKernelArgument = *const CommitView;
pub const COMMIT_KERNEL_ARGUMENT_BYTES: usize = core::mem::size_of::<CommitKernelArgument>();

fn pack(value: u32) -> u64 {
    let reciprocal = if value == 1 {
        0
    } else {
        ((1_u64 << 32) / u64::from(value)) as u32
    };
    u64::from(value) | (u64::from(reciprocal) << 32)
}
pub fn plane_parameter_words(
    base: &[u64],
    nxy: usize,
    history: u64,
    flushed: u64,
) -> Result<[u64; 13], &'static str> {
    let indexed = crate::floquet_spectral_indexed::plane_parameter_words(base, nxy)?;
    let samples = nxy
        .checked_mul(12)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or("block8 plane sample count exceeds u32")?;
    let mut result = [0; 13];
    result[..10].copy_from_slice(&indexed);
    result[10] = history;
    result[11] = flushed;
    result[12] = pack(samples);
    Ok(result)
}
pub fn loss_parameter_words(
    base: &[u64],
    history: u64,
    flushed: u64,
) -> Result<[u64; 9], &'static str> {
    let indexed = crate::floquet_spectral_indexed::loss_parameter_words(base)?;
    let mut result = [0; 9];
    result[..7].copy_from_slice(&indexed);
    result[7] = history;
    result[8] = flushed;
    Ok(result)
}

macro_rules! binary{
    ($name:ident,$instruction:literal,$op:tt)=>{
        #[inline(always)]
        fn $name(a:f64,b:f64)->f64{
            #[cfg(target_arch="nvptx64")]{
                let bits:u64;
                // SAFETY: Register-only separately rounded IEEE operation.
                unsafe{core::arch::asm!(concat!("{{ .reg .f64 x,y,r; mov.b64 x,{a}; mov.b64 y,{b}; ",$instruction," r,x,y; mov.b64 {out},r; }}"),
                    a=in(reg64)a.to_bits(),b=in(reg64)b.to_bits(),out=out(reg64)bits,options(pure,nomem,nostack));}
                f64::from_bits(bits)
            }
            #[cfg(not(target_arch="nvptx64"))]{a $op b}
        }
    }
}
binary!(add,"add.rn.f64",+);
binary!(mul,"mul.rn.f64",*);

#[inline(always)]
fn pending(end: u64, begin: u64, steps: usize) -> Option<(usize, usize)> {
    if end > steps as u64 || begin > end || end - begin > BLOCK_SAMPLES as u64 {
        return None;
    }
    Some((begin as usize, end as usize))
}

/// # Safety
/// Complete old plane descriptor, eight admitted history slots and one writer
/// per sample; call before the old step increment, after the old field stages.
#[inline(always)]
pub unsafe fn plane_copy_item(p: &BlockPlaneView, sample: usize) {
    // SAFETY: All pointers/extents and staged immutable fields are host-owned.
    unsafe {
        let b = &p.base.base;
        let v = &*b.yee;
        let nxy = v.nx * v.ny;
        let count = 12 * nxy;
        let step = *v.clock as usize;
        if sample >= count || step >= v.steps {
            return;
        }
        let (slot, xy) = p.base.by_nxy.quotient_remainder(sample as u32);
        let slot = slot as usize;
        let xy = xy as usize;
        let channel = slot % 6;
        let port = slot / 6;
        let k = if port == 0 {
            b.monitor_k[0]
        } else {
            b.monitor_k[1]
        };
        let value = match channel {
            0 => *v.e[0].add(k * nxy + xy),
            1 => *v.e[1].add(k * nxy + xy),
            2 => *v.h[0].add(k * nxy + xy),
            3 => *v.h[1].add(k * nxy + xy),
            4 => *v.h[0].add((k - 1) * nxy + xy),
            _ => *v.h[1].add((k - 1) * nxy + xy),
        };
        *p.history.add((step % BLOCK_SAMPLES) * count + sample) = value;
    }
}
/// # Safety
/// The original complete sparse support map and raw8*K history are admitted.
#[inline(always)]
pub unsafe fn loss_copy_item(p: &BlockLossView, sample: usize) {
    // SAFETY: One unique history writer and immutable original E/support map.
    unsafe {
        let b = &p.base.base;
        let v = &*b.yee;
        let step = *v.clock as usize;
        if sample >= b.count || step >= v.steps {
            return;
        }
        let cells = v.nx * v.ny * v.nz;
        let index = *b.indices.add(sample);
        let (c, q) = if index >= 2 * cells {
            (2, index - 2 * cells)
        } else if index >= cells {
            (1, index - cells)
        } else {
            (0, index)
        };
        *p.history.add((step % BLOCK_SAMPLES) * b.count + sample) = *v.e[c].add(q);
    }
}
/// # Safety
/// All raw samples in (flushed_steps,clock] were copied, with at most8 pending;
/// clock is after the old increment. Host orders COMMIT only after both flushes.
#[inline(always)]
pub unsafe fn plane_flush_item(p: &BlockPlaneView, index: usize) {
    // SAFETY: One original complex output per thread; no reassociation/FMA.
    unsafe {
        let b = &p.base.base;
        let v = &*b.yee;
        let count = 12 * v.nx * v.ny;
        if index >= count * b.frequencies {
            return;
        }
        let Some((begin, end)) = pending(*v.clock, *p.flushed_steps, v.steps) else {
            return;
        };
        if begin == end {
            return;
        }
        let (frequency, sample) = p.by_samples.quotient_remainder(index as u32);
        let frequency = frequency as usize;
        let sample = sample as usize;
        let slot = p.base.by_nxy.quotient(sample as u32) as usize;
        let channel = slot % 6;
        let phases = if channel < 2 { b.phase_e } else { b.phase_h };
        let output = &mut *b.output.add(index);
        let mut re = output.re;
        let mut im = output.im;
        for step in begin..end {
            if step < b.start_step || step >= b.end_step {
                continue;
            }
            let value = *p.history.add((step % BLOCK_SAMPLES) * count + sample);
            let phase = *phases.add(step * b.frequencies + frequency);
            re = add(re, mul(value, phase.re));
            im = add(im, mul(value, phase.im));
        }
        output.re = re;
        output.im = im;
    }
}
/// # Safety
/// Same actual loss support/phase/output order as the original observer; all
/// steps are included. The plane's optional DFT window never clips loss terms.
#[inline(always)]
pub unsafe fn loss_flush_item(p: &BlockLossView, index: usize) {
    // SAFETY: Unique original complex128 output and ordered valid ring slots.
    unsafe {
        let b = &p.base.base;
        let v = &*b.yee;
        if index >= b.count * b.frequencies {
            return;
        }
        let Some((begin, end)) = pending(*v.clock, *p.flushed_steps, v.steps) else {
            return;
        };
        if begin == end {
            return;
        }
        let (frequency, sample) = p.base.by_count.quotient_remainder(index as u32);
        let frequency = frequency as usize;
        let sample = sample as usize;
        let output = &mut *b.output.add(index);
        let mut re = output.re;
        let mut im = output.im;
        for step in begin..end {
            let value = *p.history.add((step % BLOCK_SAMPLES) * b.count + sample);
            let phase = *b.phase_e.add(step * b.frequencies + frequency);
            re = add(re, mul(value, phase.re));
            im = add(im, mul(value, phase.im));
        }
        output.re = re;
        output.im = im;
    }
}
/// # Safety
/// Launch exactly one thread, ordered after both observers. Invalid state is
/// sticky and cannot be converted into accepted output or a silent fallback.
#[inline(always)]
pub unsafe fn commit_item(p: &CommitView) {
    // SAFETY: Only this stage mutates the shared marker/flag; no field clock write.
    unsafe {
        let v = &*p.yee;
        let end = *v.clock;
        let begin = *p.flushed_steps;
        if *p.invalid != 0 {
            return;
        }
        if pending(end, begin, v.steps).is_none() {
            *p.invalid = 1;
            return;
        }
        *p.flushed_steps = end;
    }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    fn index() -> usize {
        // SAFETY: Read-only launch registers; admitted u32 work extent.
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize }
    }
    /// # Safety
    /// Admitted immutable by-value descriptor and uniquely owned history slots.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_plane_copy8(p: BlockPlaneView) {
        // SAFETY: The host admitted the complete plane and unique history slot.
        unsafe {
            plane_copy_item(&p, index());
        }
    }
    /// # Safety
    /// Admitted sparse map, fields and uniquely owned history slots.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_loss_copy8(p: BlockLossView) {
        // SAFETY: The host admitted sparse indices and unique history slots.
        unsafe {
            loss_copy_item(&p, index());
        }
    }
    /// # Safety
    /// Ordered after copies/oldclock increment and before common commit.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_plane_flush8(p: BlockPlaneView) {
        // SAFETY: Ordered copies/clock and one original output per writer.
        unsafe {
            plane_flush_item(&p, index());
        }
    }
    /// # Safety
    /// Original support/phase/output order, all≤8pending real samples resident.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_loss_flush8(p: BlockLossView) {
        // SAFETY: Original sparse outputs and at most8 ordered pending samples.
        unsafe {
            loss_flush_item(&p, index());
        }
    }
    /// # Safety
    /// Ordered after both flushes; only thread0 writes the marker/invalid flag.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_dft_commit8(p: CommitKernelArgument) {
        if index() == 0 {
            // SAFETY: Exactly one ordered writer follows both flush kernels.
            unsafe {
                commit_item(&*p);
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
#[path = "floquet_blocked_dft_tests.rs"]
mod tests;
