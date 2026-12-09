//! Separately qualified folded-source FP32 candidate; old images retained.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)
)]

#[allow(dead_code)]
#[path = "floquet.rs"]
mod floquet;
#[allow(dead_code)]
#[path = "floquet32.rs"]
mod floquet32;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: A violated admitted device contract must abort without a result.
    unsafe { core::arch::nvptx::trap() }
}
