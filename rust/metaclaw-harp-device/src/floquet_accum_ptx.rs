//! FP64 image with a separate accumulating checker; old image stays retained.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)
)]

#[allow(dead_code)]
#[path = "floquet.rs"]
mod floquet;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: A violated admitted contract aborts without returning a result.
    unsafe { core::arch::nvptx::trap() }
}
