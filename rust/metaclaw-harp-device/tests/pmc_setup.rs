//! Host arithmetic checks of the sparse setup item used by the PMC kernel.
//! These exercise its pointer contract, not a CUDA launch or antenna solve.
use metaclaw_harp_device::setup::{MagneticWallParams, magnetic_wall_item};

#[test]
fn magnetic_wall_parameter_image_matches_the_64_bit_device_abi() {
    assert_eq!(core::mem::size_of::<usize>(), 8);
    assert_eq!(core::mem::size_of::<MagneticWallParams>(), 32);
    assert_eq!(core::mem::align_of::<MagneticWallParams>(), 8);
    assert_eq!(core::mem::offset_of!(MagneticWallParams, count), 0);
    assert_eq!(core::mem::offset_of!(MagneticWallParams, indices), 8);
    assert_eq!(core::mem::offset_of!(MagneticWallParams, sh), 16);
    assert_eq!(core::mem::offset_of!(MagneticWallParams, sh32), 24);
}

#[test]
fn magnetic_wall_item_zeros_only_the_designated_f64_and_f32_slots() {
    let indices = [1, 4, 7];
    let mut wide: Vec<f64> = (0..10).map(|i| 0.125 + i as f64 * 1.25).collect();
    let mut narrow: Vec<f32> = (0..10).map(|i| 0.25 + i as f32 * 2.5).collect();
    let old_wide = wide.clone();
    let old_narrow = narrow.clone();
    let p = MagneticWallParams {
        count: indices.len(),
        indices: indices.as_ptr(),
        sh: wide.as_mut_ptr(),
        sh32: narrow.as_mut_ptr(),
    };
    for t in 0..p.count {
        // SAFETY: All sparse indices are unique and in bounds of the live,
        // disjoint output arrays; t is in the live index array.
        unsafe { magnetic_wall_item(&p, t) };
    }
    for i in 0..wide.len() {
        if indices.contains(&i) {
            assert_eq!(wide[i].to_bits(), 0f64.to_bits());
            assert_eq!(narrow[i].to_bits(), 0f32.to_bits());
        } else {
            assert_eq!(wide[i].to_bits(), old_wide[i].to_bits());
            assert_eq!(narrow[i].to_bits(), old_narrow[i].to_bits());
        }
    }
}

#[test]
fn magnetic_wall_item_accepts_each_optional_output_and_both_null() {
    let indices = [2, 6];
    let mut wide = [3.5f64; 8];
    let mut narrow = [7.25f32; 8];
    let wide_only = MagneticWallParams {
        count: indices.len(),
        indices: indices.as_ptr(),
        sh: wide.as_mut_ptr(),
        sh32: core::ptr::null_mut(),
    };
    let narrow_only = MagneticWallParams {
        count: indices.len(),
        indices: indices.as_ptr(),
        sh: core::ptr::null_mut(),
        sh32: narrow.as_mut_ptr(),
    };
    let neither = MagneticWallParams {
        count: indices.len(),
        indices: indices.as_ptr(),
        sh: core::ptr::null_mut(),
        sh32: core::ptr::null_mut(),
    };
    for t in 0..indices.len() {
        // SAFETY: The index array is live and in bounds; each nonnull
        // output has the admitted extent and no concurrent writer.
        unsafe {
            magnetic_wall_item(&wide_only, t);
            magnetic_wall_item(&narrow_only, t);
            magnetic_wall_item(&neither, t);
        }
    }
    for i in 0..wide.len() {
        assert_eq!(wide[i], if indices.contains(&i) { 0. } else { 3.5 });
        assert_eq!(narrow[i], if indices.contains(&i) { 0. } else { 7.25 });
    }
}
