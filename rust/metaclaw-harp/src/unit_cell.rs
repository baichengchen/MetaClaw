//! HARP unit-cell solver: one laterally periodic cell of general geometry
//! (boxes, cylinders, split rings of dielectric, conductor, PEC and vacuum)
//! at normal incidence, x/y periodic, CPML on z with an optional PEC bottom,
//! solved on one GPU in binary64; complex S11 and S21 of the fundamental
//! Floquet order, co- and cross-polarised, for up to 64 frequencies from one
//! time-domain run per polarisation.
//!
//! [`abi`] is the kernel contract (no `std`); the kernels are in
//! `metaclaw-harp-device::unit_cell`, the CUDA and CPU executors and the
//! worker `metaclaw-unit-cell-worker` in `metaclaw-cuda`. See
//! `unit_cell/README.md` for the method, the rules, the evidence and the
//! limits. A completed solve is discrete-model evidence, not a validated
//! unit cell.
pub mod abi;

#[cfg(feature = "std")]
pub mod exact;
#[cfg(feature = "std")]
pub mod mesh;
#[cfg(feature = "std")]
pub mod request;
#[cfg(feature = "std")]
pub mod run;
#[cfg(feature = "std")]
pub mod solve;
