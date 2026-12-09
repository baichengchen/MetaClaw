use metaclaw_harp_device::float64::YeeView;
#[test]
fn fixed_leaf_descriptor_matches_canonical_device_offsets() {
    assert_eq!(core::mem::size_of::<YeeView>(), 104);
    assert_eq!(core::mem::align_of::<YeeView>(), 8);
    let offsets = [
        core::mem::offset_of!(YeeView, layout),
        core::mem::offset_of!(YeeView, widths),
        core::mem::offset_of!(YeeView, sh),
        core::mem::offset_of!(YeeView, ie),
        core::mem::offset_of!(YeeView, ca),
        core::mem::offset_of!(YeeView, cb),
        core::mem::offset_of!(YeeView, profiles),
        core::mem::offset_of!(YeeView, pec),
        core::mem::offset_of!(YeeView, e),
        core::mem::offset_of!(YeeView, h),
        core::mem::offset_of!(YeeView, he),
        core::mem::offset_of!(YeeView, hh),
        core::mem::offset_of!(YeeView, dt),
    ];
    assert_eq!(offsets, [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96]);
}
