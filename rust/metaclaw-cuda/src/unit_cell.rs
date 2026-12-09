//! Executors of the HARP unit-cell kernels (CUDA and host threads) and the
//! file-bound worker `metaclaw-unit-cell-worker`.
//!
//! Both executors run the cell functions of `metaclaw_harp_device::unit_cell`
//! on the buffers and descriptor prepared by `metaclaw_harp::unit_cell`.
pub mod cuda;
pub mod host;
pub mod worker;

pub use cuda::CudaCellExecutor;
pub use host::HostCellExecutor;
