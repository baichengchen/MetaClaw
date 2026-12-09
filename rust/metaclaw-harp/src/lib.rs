//! Rust Direct HARP arithmetic, translated from the retained owned Yee kernels.
//!
//! Field operations use binary32; port, conductor and observer operations use
//! binary64. Core cell routines allocate nothing and work without `std`.
//! Callers must validate dimensions and establish unique output ownership before
//! dispatching cells. A completed update is not scientific qualification.
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub mod aperture_tiles;
pub mod boundary;
pub mod copper;
pub mod dispersive;
#[cfg(feature = "std")]
pub mod dispersive_scene;
pub mod float64;
pub mod grid;
pub mod lumped;
pub mod tiled_grid;
#[cfg(feature = "std")]
pub mod multi_gpu;
pub mod observe;
pub mod port;
pub mod packed_yee;
pub mod yee;

#[cfg(feature = "std")]
// Ported numerical modules keep the Python operation order: index loops,
// NaN-catching `!(a < b)` comparisons and wide tuple types are deliberate.
#[allow(
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::type_complexity,
    clippy::manual_is_multiple_of,
    clippy::collapsible_if,
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_range_contains,
    clippy::assign_op_pattern,
    clippy::large_enum_variant,
    clippy::while_let_loop,
    clippy::unnecessary_sort_by
)]
pub mod local_coupling;

#[cfg(feature = "std")]
pub mod application_output;
#[cfg(feature = "std")]
pub mod automatic_duration;
#[cfg(feature = "std")]
pub mod case_compile;
#[cfg(feature = "std")]
pub mod frequency_sweep;
#[cfg(feature = "std")]
pub mod eigenmode;
#[cfg(feature = "std")]
pub mod compiled;
#[cfg(feature = "std")]
pub mod cpml_admission;
#[cfg(feature = "std")]
pub mod direct;
#[cfg(feature = "std")]
pub mod floquet;
#[cfg(feature = "std")]
pub mod edge_hodge;
#[cfg(feature = "std")]
pub mod model;
#[cfg(feature = "std")]
pub mod near_to_far;
#[cfg(feature = "std")]
pub mod network;
#[cfg(feature = "std")]
pub mod vna;
#[cfg(feature = "std")]
pub mod output;
#[cfg(feature = "std")]
pub mod physical;
#[cfg(feature = "std")]
pub mod plane_wave;
#[cfg(feature = "std")]
pub mod plane_wave_tfsf;
#[cfg(feature = "std")]
pub mod plane_wave_reference;
#[cfg(feature = "std")]
pub mod port_models;
#[cfg(feature = "std")]
pub mod port_record;
#[cfg(feature = "std")]
pub mod wave_port;
#[cfg(feature = "std")]
pub mod power;
#[cfg(feature = "std")]
pub mod prepare;
#[cfg(feature = "std")]
pub mod scene;
#[cfg(feature = "std")]
pub use scene::lumped as lumped_scene;
#[cfg(feature = "std")]
pub mod lumped_runtime;
#[cfg(feature = "std")]
pub mod lumped_output;
#[cfg(feature = "std")]
pub mod scene_radiation;
#[cfg(feature = "std")]
pub mod scene_exports;
#[cfg(feature = "std")]
pub mod scene_observations;
#[cfg(feature = "std")]
pub mod surface_copper;
#[cfg(feature = "std")]
pub mod two_port;
#[cfg(feature = "std")]
pub mod layout_em;
#[cfg(feature = "std")]
// Ported numerical modules keep the Python operation order: index loops,
// NaN-catching `!(a < b)` comparisons and wide tuple types are deliberate.
#[allow(
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::type_complexity,
    clippy::manual_is_multiple_of,
    clippy::collapsible_if,
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_range_contains,
    clippy::assign_op_pattern,
    clippy::large_enum_variant,
    clippy::while_let_loop,
    clippy::unnecessary_sort_by,
    clippy::too_many_arguments,
    clippy::wrong_self_convention
)]
pub mod copper_edit;
#[cfg(feature = "std")]
pub mod adaptive_mesh;
#[cfg(feature = "std")]
// Ported numerical modules keep the Python operation order: index loops,
// NaN-catching `!(a < b)` comparisons and wide tuple types are deliberate.
#[allow(
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::type_complexity,
    clippy::manual_is_multiple_of,
    clippy::collapsible_if,
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_range_contains,
    clippy::assign_op_pattern,
    clippy::large_enum_variant,
    clippy::while_let_loop,
    clippy::unnecessary_sort_by
)]
pub mod filter_observers;
#[cfg(feature = "std")]
pub mod analysis;
#[cfg(feature = "std")]
pub mod metamaterial;
#[cfg(feature = "std")]
// Ported numerical modules keep the Python operation order: index loops,
// NaN-catching `!(a < b)` comparisons and wide tuple types are deliberate.
#[allow(
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::type_complexity,
    clippy::manual_is_multiple_of,
    clippy::collapsible_if,
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_range_contains,
    clippy::assign_op_pattern,
    clippy::large_enum_variant,
    clippy::while_let_loop,
    clippy::unnecessary_sort_by
)]
pub mod generic;
#[cfg(feature = "std")]
// Ported numerical modules keep the Python operation order: index loops,
// NaN-catching `!(a < b)` comparisons and wide tuple types are deliberate.
#[allow(
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::type_complexity,
    clippy::manual_is_multiple_of,
    clippy::collapsible_if,
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_range_contains,
    clippy::assign_op_pattern,
    clippy::large_enum_variant,
    clippy::while_let_loop,
    clippy::unnecessary_sort_by
)]
pub mod whole_device;
#[cfg(feature = "std")]
pub mod periodic_cell;
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub mod unit_cell;

pub use grid::Layout;
pub use yee::{CellUpdate, YeeCoefficients, update_e_cell, update_h_cell};

/// Structural admission failure. Numerical/physical qualification is separate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidGrid,
    Overflow,
    Shape,
    NonFinite,
    InvalidCoefficient,
    InvalidIndex,
    DuplicateIndex,
    Overlap,
    InvalidClock,
    NonzeroOmittedHistory,
    DecompositionDidNotConverge,
    /// The requested features need a coupled update that is not admitted.
    UnsupportedCombination,
}

#[cfg(feature = "std")]
pub mod incident_field;

#[cfg(feature = "std")]
pub mod tiled_sweep;

#[cfg(feature = "std")]
pub mod incident_direct;

#[cfg(feature = "std")]
pub mod field_storage64;

#[cfg(feature = "std")]
pub mod yee_transport64;

#[cfg(feature = "std")]
pub mod cpml_storage64;

#[cfg(feature = "std")]
pub mod source_transport64;

#[cfg(feature = "std")]
pub mod target_stream64;

#[cfg(feature = "std")]
pub mod surface_capture64;

#[cfg(feature = "std")]
pub mod surface_capture_exec64;

#[cfg(feature = "std")]
pub mod streamed_tile64;

#[cfg(feature = "std")]
pub mod temporal_endpoint64;

#[cfg(feature = "std")]
pub mod symmetry_storage64;

#[cfg(feature = "std")]
pub mod symmetry_recurrence;

#[cfg(feature = "std")]
mod symmetry_point_stencil;

#[cfg(feature = "std")]
pub mod symmetry_sampled;

#[cfg(feature = "std")]
mod symmetry_tiled;

#[cfg(feature = "std")]
pub mod symmetry_surface64;

#[cfg(feature = "std")]
pub mod symmetry_harmonic64;

#[cfg(feature="std")]
mod symmetry_templates;

#[cfg(feature="std")]
mod symmetry_streamed;

#[cfg(feature = "std")]
pub mod symmetry_temporal64;

#[cfg(feature="std")]
mod symmetry_bulk;

#[cfg(feature = "std")]
pub mod symmetry_vacuum64;

#[cfg(feature = "std")]
pub mod symmetry_vacuum48;

#[cfg(all(feature = "std", feature = "canonical-cuda"))]
pub mod resident_warmup64;

#[cfg(feature = "std")]
pub mod resident_harmonic_contract64;

#[cfg(all(feature="std",feature="canonical-cuda"))]
pub mod resident_observation64;

#[cfg(all(feature="std",feature="resident-observation"))]
pub mod persistent_window64;

#[cfg(all(feature="std",feature="resident-persistent"))]
pub mod persistent_resident64;
