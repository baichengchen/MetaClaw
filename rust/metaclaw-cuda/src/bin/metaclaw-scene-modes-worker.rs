//! Standalone scene worker requiring both local-mode kernels.
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    metaclaw_cuda::scene_worker::run(true)
}
