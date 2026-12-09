//! Separate FP64 reciprocal/u32 candidate; canonical images remain retained.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)
)]

#[allow(dead_code)]
#[path = "floquet.rs"]
mod floquet;
#[allow(dead_code)]
#[path = "floquet_fast.rs"]
mod floquet_fast;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: A violated admitted contract aborts rather than returns a result.
    unsafe { core::arch::nvptx::trap() }
}
