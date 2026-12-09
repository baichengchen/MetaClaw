//! Rust H(curl) finite elements, meshing and solvers (HARP-033, owner decision 68).
//!
//! NGSolve and Netgen are comparison oracles only; nothing here links to them.
//! Module list is owned by the lane manager (see WORK-PACKAGES.md section 2);
//! work packages never edit this file or any `mod.rs`.
#![forbid(unsafe_code)]

pub mod error;
pub mod fem;
pub mod mesh;
pub mod oracle;
pub mod par;
pub mod polys;
pub mod port;
pub mod solve;
pub mod sparse;
pub mod types;

pub use error::{FemError, Result};
pub use types::{C0, C64, EPS0, MU0, NONE, Point2, Point3, Scalar};
