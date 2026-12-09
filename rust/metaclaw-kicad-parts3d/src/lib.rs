//! Closest-match 3D component models for KiCad boards (RFIC Studio's 3D view).
//!
//! Every footprint is classified into a package **family** (chip, SOT, QFN, QFP, BGA, header, connector, ...)
//! from its library id, its model file name and its pads, sized from the footprint itself (fab outline,
//! courtyard, pads) and a height table derived from KiCad's STEP library, and drawn as a handful of instances
//! of twelve unit meshes. Nothing of KiCad's model files is shipped or converted. Unrecognised parts keep
//! today's box. See README.md, and the frozen contract INTERFACE.md (version `PARTS3D_VERSION`).
//!
//! Pure Rust, no I/O: the caller passes a board (feature `pcb`) or the input arrays; the `wasm` feature adds
//! the browser module.
#![forbid(unsafe_code)]

pub mod classify;
pub mod dims;
pub mod dump;
pub mod height;
pub mod input;
pub mod material;
pub mod mesh;
pub mod place;
pub mod recipes;
pub mod scene;
#[cfg(feature = "wasm")]
pub mod wasm;

/// The record layout version of scenes, deltas and dumps (INTERFACE.md 1).
pub const PARTS3D_VERSION: u32 = 1;

pub use classify::{ALL_FAMILIES, Classified, FAMILY_NAMES, Family, classify};
pub use height::{Height, height_key, height_of};
#[cfg(feature = "pcb")]
pub use input::input_from_board;
pub use input::{InputArrays, PadIn, PadKind3, PadShape3, PartIn, PartsInput};
pub use mesh::{UnitMesh, catalogue};
pub use recipes::{Inst, PartGeom, build_part, flag as instance_flag};
pub use scene::{
    BuildOptions, Parts3dDeltaMeta, Parts3dMeta, PartsArrays, PartsDelta, PartsScene, part_flag,
};
