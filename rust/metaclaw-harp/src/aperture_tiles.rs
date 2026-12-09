//! HARP aperture tiles: full-wave forward and adjoint solves of a large
//! dielectric height field as overlapping three-dimensional tiles.
//!
//! Each tile is a binary64 Yee grid with CPML on z and, per lateral axis,
//! either periodic wrap or CPML behind a margin. A tile is lit by the field
//! of the real source (oblique plane wave or point source) through an
//! electric sheet whose window cross-fades with the neighbouring tiles'
//! windows; the windows add up to one, so the tiles' exit fields add up to
//! the aperture's. Outputs per tile are each unit cell's contribution to the
//! on-axis far field (the overlap definition of the LENS-008 strip study)
//! and, with one extra solve, the derivative of the coherent sum with
//! respect to every cell height in the tile.
//!
//! [`abi`] is the kernel contract (no `std`); the kernels are in
//! `metaclaw-harp-device` and the CUDA executor in `metaclaw-cuda`. See
//! `aperture_tiles/README.md` for the method, the evidence and the limits.
//! A completed pass is discrete-model evidence, not a validated lens.
pub mod abi;

#[cfg(feature = "std")]
pub mod exec;
#[cfg(feature = "std")]
pub mod field;
#[cfg(feature = "std")]
pub mod grid;
#[cfg(feature = "std")]
pub mod material;
#[cfg(feature = "std")]
pub mod plan;
#[cfg(feature = "std")]
pub mod request;
#[cfg(feature = "std")]
pub mod signal;
#[cfg(feature = "std")]
pub mod tile;

#[cfg(feature = "std")]
pub use rustfft::num_complex::Complex64;
