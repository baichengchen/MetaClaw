//! Sparse real FP64 source correction for raw temporal endpoint controls.
//! This is not a terminal/port model or a production observer/source certificate.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SparseAdd64 {
    pub field: *mut f64,
    pub indices: *const u64,
    pub values: *const f64,
    pub count: u64,
    pub offset: u64,
    pub field_len: u64,
}
#[inline(always)]
pub fn add_value(old: f64, correction: f64) -> f64 {
    old + correction
}
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
/// # Safety
/// Host checks exact field length, sorted unique indices, two correction slices,
/// finite input values and ordered H/E completion before this sparse addition.
pub unsafe extern "ptx-kernel" fn harp_temporal_f64_add(view: *const SparseAdd64) {
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    // SAFETY: Register reads and the complete checked descriptor/allocation extents
    // belong to one live context; every unique target has one writer in this stage.
    unsafe {
        let v = &*view;
        let i = _block_idx_x() as u64 * _block_dim_x() as u64 + _thread_idx_x() as u64;
        if i >= v.count {
            return;
        }
        let index = *v.indices.add(i as usize);
        if index >= v.field_len {
            return;
        }
        let target = v.field.add(index as usize);
        *target = add_value(*target, *v.values.add((v.offset + i) as usize));
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn sparse_add_retains_native_fp64_addition_and_signed_zero() {
        for (a, b) in [
            (0., -0.),
            (-0., 0.),
            (-0., -0.),
            (1., f64::EPSILON),
            (1e-300, -1e-300),
            (1e12, -0.25),
        ] {
            assert_eq!(super::add_value(a, b).to_bits(), (a + b).to_bits());
        }
        assert_eq!(core::mem::size_of::<super::SparseAdd64>(), 48);
        assert_eq!(
            [
                core::mem::offset_of!(super::SparseAdd64, field),
                core::mem::offset_of!(super::SparseAdd64, indices),
                core::mem::offset_of!(super::SparseAdd64, values),
                core::mem::offset_of!(super::SparseAdd64, count),
                core::mem::offset_of!(super::SparseAdd64, offset),
                core::mem::offset_of!(super::SparseAdd64, field_len),
            ],
            [0, 8, 16, 24, 32, 40]
        );
    }
}
