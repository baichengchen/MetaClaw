//! Separate correctly-rounded division candidate; all earlier images frozen.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)
)]

#[allow(dead_code)]
#[path = "coordinate.rs"]
mod coordinate;
#[allow(dead_code)]
#[path = "floquet.rs"]
mod floquet;
#[allow(dead_code)]
#[path = "floquet_correct_div.rs"]
mod floquet_correct_div;
#[allow(dead_code)]
#[path = "floquet_indexed.rs"]
mod floquet_indexed;
#[allow(dead_code)]
#[path = "floquet_spectral_indexed.rs"]
mod floquet_spectral_indexed;
#[allow(dead_code)]
#[path = "floquet_uniform_loss.rs"]
mod floquet_uniform_loss;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: A violated admitted contract aborts without returning a result.
    unsafe { core::arch::nvptx::trap() }
}
