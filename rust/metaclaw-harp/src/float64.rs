//! Explicit original FP64 field route; independent of the accepted FP32 path.
//! Cell kernels retain the original dense CPML arithmetic. CPU ownership,
//! physical admission and actual native parity are separate gates.
mod yee;
pub use yee::{
    CellUpdate, Coefficients, e_interior, h_interior, update_e_cell, update_e_decoded, update_e_with_loss,
    update_h_cell, update_h_decoded,
};
#[cfg(feature = "std")]
pub mod backend;
#[cfg(feature = "std")]
pub mod executor;
#[cfg(feature = "std")]
pub mod hybrid;
#[cfg(feature = "std")]
pub mod session;
