//! Exact decomposition contracts; native execution lives in metaclaw-cuda.
pub mod plan;
#[cfg(test)]
mod reference;
pub mod scene_slab;
pub mod scheduler;
pub mod staging;
