//! Standalone scene setup PTX: propagation is deliberately not referenced.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)
)]

#[allow(dead_code)]
#[path = "setup.rs"]
mod setup;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: A violated device contract must abort rather than return data.
    unsafe { core::arch::nvptx::trap() }
}
