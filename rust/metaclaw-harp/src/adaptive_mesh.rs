//! Goal-oriented adaptive tensor-mesh refinement, ported from the Python solver
//! (`python/metaclaw_solvers/harp/adaptive_mesh.py`, HARP-028 prototype).
//!
//! One pass solves the forward and adjoint (bilinear transpose) problems on the
//! current rectilinear mesh. For each axis a companion mesh refines only that
//! axis; a cubic prolongation along that axis, bounded by the geometry anchors,
//! carries both solutions to it, so one fine mat-vec gives a residual at the
//! truncation-error level. Local contributions `(P z) * r` are summed over the
//! slabs between neighbouring planes of the current axis. Cost-aware Dorfler
//! marking weighs each slab against the cell-times-step cost of refining it.
//! Axes are then regenerated from fixed geometry anchors and a target-size
//! field with a neighbour-ratio limit (1.3 by default); regeneration is not
//! nested between passes, since strictly inserting lines cannot grade a refined
//! interval into unrefined neighbours of equal size with a ratio below the
//! golden ratio. Only the geometry anchors persist.
//!
//! This is a prototype. The estimate with a prolonged adjoint has no qualified
//! positive control on antenna geometry: it is a refinement driver and a
//! diagnostic, not an error bar. Final acceptance needs a uniform refinement of
//! the adapted mesh ([`verify_by_uniform_refinement`]). No HARP gate is claimed.
//!
//! Parity with the Python original (tests/adaptive_mesh_parity.rs): axis
//! generation, companions, marking, layouts, edge positions, aggregation,
//! prolongation entries and the positive-control operator are bitwise equal;
//! indicator values agree to a relative 1e-12 (BLAS dot-product order
//! differs). The driver run end to end on [`LayeredGuideControl`] reproduces
//! every pass's marks and the final axes exactly, with S values and estimates
//! limited by the independent direct solver ([`BandedLu`] versus SuperLU).
//!
//! External seams, documented where they are declared:
//! - sparse direct solves: [`Factorizer`] / [`Factorization`] for
//!   [`direct_solutions`], or any [`Solutions`] closure for [`adapt`];
//!   [`BandedLu`] is a small-mesh reference only, like the original's `splu`;
//! - the HARP harmonic operator and distributed_edges port functionals:
//!   [`HarmonicOperatorAssembler`] (to be implemented on the harmonic executor
//!   in `crate::copper_edit` with port plans from `crate::port_models`).
//!
//! Differences from the original: masses whose square root is NaN are refused
//! by [`nested_prolongation`] (Python only refused non-positive square roots);
//! geometry coordinates given as strings are refused by [`harp_axis_specs`];
//! a frequency missing from the previous pass is "not converged" in
//! [`pass_converged`] instead of a `KeyError`. Systems carry no opaque
//! `source` object.
#![forbid(unsafe_code)]

mod axis;
mod control;
mod driver;
mod harp;
mod indicator;
mod marking;
mod numeric;
mod prolongation;
mod solve;
mod sparse;

pub use axis::{
    AxisRule, AxisSpec, GROWTH_FRACTION, GradedAxisReport, Grading, RATIO_LIMIT, Unrepairable,
    axis_spec, companion_axis, graded_axis, neighbour_ratios, refine_spec, with_targets,
};
pub use control::{Layer, LayeredGuideControl, PecYeeMesh, build_pec_mesh};
pub use driver::{
    AdaptOptions, AdaptiveProblem, AdaptiveRun, AdaptiveStatus, AxisEstimate, CORRECTION_LIMIT,
    EFFECTIVITY_BAND, FrequencyRecord, MarkingSummary, PassRecord, Solutions, Verification,
    VerificationRecord, adapt, pass_converged, verify_by_uniform_refinement,
};
pub use harp::{
    DtPolicy, HarmonicOperator, HarmonicOperatorAssembler, HarmonicPort, HarpHarmonicProblem,
    SOURCE_RESISTANCE_OHM, geometry_coordinates, harp_axis_specs,
};
pub use indicator::{
    DirectionalIndicator, Factorization, Factorizer, LinearizationPoint, System, aggregate_complex,
    aggregate_to_intervals, direct_solutions, directional_indicator, lift_weights, transfer,
};
pub use marking::{MarkOptions, Marking, MeshWork, WorkModel, mark, mesh_work, mesh_work_with};
pub use numeric::C64;
pub use prolongation::{
    MeshFacts, anchor_breaks, component_grid, edge_positions, lagrange, native_layout,
    nested_prolongation,
};
pub use solve::{BandedFactor, BandedLu, reverse_cuthill_mckee};
pub use sparse::{Csr, Scalar};

/// Admission or shape failure of the adaptive mesh code (the original raises
/// `ValueError` with the same message).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptiveMeshError(pub String);

impl core::fmt::Display for AdaptiveMeshError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AdaptiveMeshError {}

pub type Result<T> = core::result::Result<T, AdaptiveMeshError>;

pub(crate) fn error(message: impl Into<String>) -> AdaptiveMeshError {
    AdaptiveMeshError(message.into())
}
