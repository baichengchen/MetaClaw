//! Isolated Rust-authored aperture-tile PTX compilation unit.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, stdarch_nvptx))]
#[allow(dead_code)]
#[path = "aperture_tile.rs"]
mod aperture_tile;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: a contract violation aborts rather than producing a result.
    unsafe { core::arch::nvptx::trap() }
}
