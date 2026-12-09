//! Isolated Rust-authored resident observation PTX compilation unit.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, stdarch_nvptx))]
#[allow(dead_code)]
#[path = "observation64.rs"]
mod observation64;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Contract violation aborts rather than producing a result.
    unsafe { core::arch::nvptx::trap() }
}
