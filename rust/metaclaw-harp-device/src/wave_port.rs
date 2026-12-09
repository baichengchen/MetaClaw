//! Sparse broadband source and modal time-record stages.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SourceDescriptor {
    pub field: u64,
    pub indices: u64,
    pub coefficients: u64,
    pub waveform: u64,
    pub step: u64,
    pub count: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RecordDescriptor {
    pub electric: u64,
    pub magnetic: u64,
    pub e_offsets: u64,
    pub e_indices: u64,
    pub e_weights: u64,
    pub h_offsets: u64,
    pub h_indices: u64,
    pub h_weights: u64,
    pub record: u64,
    pub step: u64,
    pub channels: u64,
}

#[cfg(target_arch = "nvptx64")]
trait Field: Copy {
    fn wide(self) -> f64;
    fn narrow(v: f64) -> Self;
}
#[cfg(target_arch = "nvptx64")]
impl Field for f64 {
    fn wide(self) -> f64 {
        self
    }
    fn narrow(v: f64) -> Self {
        v
    }
}
#[cfg(target_arch = "nvptx64")]
impl Field for f32 {
    fn wide(self) -> f64 {
        self as f64
    }
    fn narrow(v: f64) -> Self {
        v as f32
    }
}

#[inline(always)]
#[cfg(target_arch = "nvptx64")]
unsafe fn inject<F: Field>(d: &SourceDescriptor, j: usize) {
    // SAFETY: Descriptor validation ensures the clock, bounded read-only
    // arrays and one distinct writable field cell per lane.
    unsafe {
        let step = *(d.step as *const u64) as usize;
        let i = *(d.indices as *const u64).add(j) as usize;
        let a = *(d.coefficients as *const f64).add(j);
        let sample = *(d.waveform as *const f64).add(step);
        let cell = (d.field as *mut F).add(i);
        *cell = F::narrow((*cell).wide() + a * sample);
    }
}
#[inline(always)]
#[cfg(target_arch = "nvptx64")]
unsafe fn dot<F: Field>(row: usize, field: u64, offsets: u64, indices: u64, weights: u64) -> f64 {
    // SAFETY: Checked CSR offsets and field indices, with read-only inputs.
    unsafe {
        let offsets = offsets as *const u64;
        let start = *offsets.add(row) as usize;
        let end = *offsets.add(row + 1) as usize;
        let mut sum = 0.;
        for j in start..end {
            let i = *(indices as *const u64).add(j) as usize;
            sum += *(weights as *const f64).add(j) * (*(field as *const F).add(i)).wide();
        }
        sum
    }
}
#[inline(always)]
#[cfg(target_arch = "nvptx64")]
unsafe fn record<F: Field>(d: &RecordDescriptor, c: usize) {
    // SAFETY: Validated descriptor and ordered stage. Each lane writes two
    // words to its own channel in the current row.
    unsafe {
        let step = *(d.step as *const u64) as usize;
        let out = (d.record as *mut f64).add(2 * (step * d.channels as usize + c));
        *out = dot::<F>(c, d.electric, d.e_offsets, d.e_indices, d.e_weights);
        *out.add(1) = dot::<F>(c, d.magnetic, d.h_offsets, d.h_indices, d.h_weights);
    }
}

#[cfg(target_arch = "nvptx64")]
mod ptx {
    use super::*;
    #[inline(always)]
    fn index() -> usize {
        // SAFETY: An executing PTX lane always has these launch registers.
        unsafe {
            (core::arch::nvptx::_block_idx_x() * core::arch::nvptx::_block_dim_x()
                + core::arch::nvptx::_thread_idx_x()) as usize
        }
    }
    macro_rules! entry {
        ($name:ident,$descriptor:ty,$count:ident,$body:ident,$float:ty) => {
            /// # Safety
            /// Host binds the validated stage descriptor and ordered ownership.
            #[unsafe(no_mangle)]
            pub unsafe extern "ptx-kernel" fn $name(p: *const $descriptor) {
                // SAFETY: Live descriptor and extents established by the owner.
                unsafe {
                    let d = &*p;
                    let j = index();
                    if j < d.$count as usize {
                        $body::<$float>(d, j);
                    }
                }
            }
        };
    }
    entry!(harp_wave_inject64, SourceDescriptor, count, inject, f64);
    entry!(harp_wave_inject32, SourceDescriptor, count, inject, f32);
    entry!(harp_wave_record64, RecordDescriptor, channels, record, f64);
    entry!(harp_wave_record32, RecordDescriptor, channels, record, f32);
    /// # Safety
    /// Exactly one live u64, ordered after all source and record stages.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_wave_clock(p: u64) {
        // SAFETY: Exactly one device lane advances this request-owned word.
        unsafe {
            if index() == 0 {
                *(p as *mut u64) += 1;
            }
        }
    }
}
