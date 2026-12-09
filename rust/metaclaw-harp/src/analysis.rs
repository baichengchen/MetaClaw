//! Solver analysis helpers ported from the Python HARP solver.
//!
//! - [`discretization_error`]: three-grid GCI, parabolic resonance location,
//!   native nested-grid prolongation and goal-oriented port-voltage residual
//!   estimates (`harp/discretization_error.py`).
//! - [`geometry_admissibility`]: deterministic geometry admissibility gates,
//!   coefficient provenance and reverse checks (`harp/geometry_admissibility.py`).
//! - [`native_mask`]: attestation of the installed native PEC mask against the
//!   declared lowering (`harp/antenna_native_mask.py`).
//! - [`memory_admission`]: conservative phase-live memory admission before a
//!   Yee mesh is built (`harp/memory_admission.py`).
//!
//! Refusals carry the reference exception class ([`ErrorKind`]) and message.
//! Every result here is a structural or discretization diagnostic; none is
//! solver convergence or scientific qualification.

use core::fmt;

use serde_json::Value;

pub mod discretization_error;
pub mod geometry_admissibility;
pub mod memory_admission;
pub mod native_mask;
mod pyfmt;

/// Complex binary64 scalar used by the discretization estimates.
pub type C64 = nalgebra::Complex<f64>;

/// The Python exception class a reference refusal raises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Value,
    Runtime,
    Key,
    Index,
    Type,
    Memory,
    SelfIntersection,
    DisconnectedFeed,
    ZeroWidthCopper,
    ShortCircuit,
    BelowMinimumWidthSpacing,
}

impl ErrorKind {
    /// Python class name of the reference exception.
    pub fn python_class(self) -> &'static str {
        match self {
            Self::Value => "ValueError",
            Self::Runtime => "RuntimeError",
            Self::Key => "KeyError",
            Self::Index => "IndexError",
            Self::Type => "TypeError",
            Self::Memory => "MemoryError",
            Self::SelfIntersection => "SelfIntersectionError",
            Self::DisconnectedFeed => "DisconnectedFeedError",
            Self::ZeroWidthCopper => "ZeroWidthCopperError",
            Self::ShortCircuit => "ShortCircuitError",
            Self::BelowMinimumWidthSpacing => "BelowMinimumWidthSpacingError",
        }
    }

    /// `GeometryAdmissibilityError` subclasses (all are `ValueError`s).
    pub fn is_geometry_admissibility(self) -> bool {
        matches!(
            self,
            Self::SelfIntersection
                | Self::DisconnectedFeed
                | Self::ZeroWidthCopper
                | Self::ShortCircuit
                | Self::BelowMinimumWidthSpacing
        )
    }
}

/// A refused analysis input. A memory-admission rejection carries its plan.
#[derive(Clone, Debug, PartialEq)]
pub struct AnalysisError {
    pub kind: ErrorKind,
    pub message: String,
    pub memory_plan: Option<Box<Value>>,
}

impl AnalysisError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            memory_plan: None,
        }
    }
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.python_class(), self.message)
    }
}

impl std::error::Error for AnalysisError {}
