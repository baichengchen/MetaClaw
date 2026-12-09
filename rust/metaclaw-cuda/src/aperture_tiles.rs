//! Executors of the HARP aperture-tile kernels: host threads and CUDA.
//!
//! Both run the cell functions of `metaclaw_harp_device::aperture_tile` on
//! the buffers and descriptor prepared by `metaclaw_harp::aperture_tiles`.
//! The worker (`metaclaw-aperture-tiles-worker`) binds a request file to an
//! output directory.
pub mod cuda;
pub mod host;
pub mod worker;

pub use cuda::CudaTileExecutor;
pub use host::HostTileExecutor;
