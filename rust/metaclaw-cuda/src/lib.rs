//! Completion ownership for asynchronous device resources.
//!
//! Owns native HARP CUDA execution, explicit fences, graphs and durable outputs.
//! The frozen six-design Direct patch route uses Rust-authored PTX and Rust
//! preparation/extraction. Other production HARP modes retain their existing
//! implementations. Language migration alone does not establish a speedup.

pub use metaclaw_cuda_driver::{
    Completed, CompletionFailure, CompletionFence, InFlight, quarantined_operation_count,
};

pub mod aperture_tiles;
pub mod artifact;
pub mod driver;
pub mod float64;
pub mod floquet;
pub mod frequency_sweep;
pub mod frequency_sweep_time;
pub mod harp;
pub mod multi_gpu;
pub mod patch;
pub mod plane_wave;
pub mod plane_wave_scene;
pub mod scene_output;
mod scene_spectral_output;
mod scene_multiport;
pub mod scene_worker;
pub mod unit_cell;
pub mod whole_device;
pub mod wave_port;
pub mod wave_port_device;

pub mod streamed_tile64;

pub(crate) use metaclaw_cuda_driver::QUARANTINED;
