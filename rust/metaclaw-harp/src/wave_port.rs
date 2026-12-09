//! Discrete wave-port preparation, source and modal observation arithmetic.
//!
//! This opt-in module does not change the legacy lumped-port execution path.
//! Native execution and physical qualification are separate from preparation.
pub mod full_wave;
pub mod quasi_tem;
pub mod observe;
pub mod cuda;
pub mod scene;
pub mod source;
pub mod native;
pub mod aux_line;
pub mod broadband;
pub mod cpu;
pub mod post;
