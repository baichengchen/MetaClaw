//! Explicit admitted CUDA backend for the native two-sided HARP Floquet route.
fn main() {
    if let Err(reason) = metaclaw_cuda::floquet::main_entry(std::env::args().skip(1).collect()) {
        eprintln!("{reason}");
        std::process::exit(1);
    }
}
