//! Observations of an unconverged iterate; never a solution or admission proof.
use super::{Lattice, Spectrum};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LineSearchTrialOutcome {
    FiniteResidual,
    NonFiniteResidualNorm,
    NonFiniteModel,
    UnsupportedModel,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LineSearchTrial {
    pub damping: f64,
    pub residual_norm: Option<f64>,
    pub armijo_bound: Option<f64>,
    pub outcome: LineSearchTrialOutcome,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LineSearchFailureSnapshot {
    pub lattice: Lattice,
    /// Exact last accepted Newton iterate in the caller's solver coordinates.
    /// A scaled model requires the original request's physical state scales.
    pub state_spectrum: Spectrum,
    /// State-major real packing: DC then Re/Im of canonical positive modes.
    /// These are equation coordinates, requiring the caller's equation scales.
    pub packed_equation_residual: Vec<f64>,
    pub true_residual_norm: f64,
    pub required_residual_norm: f64,
    pub newton_iteration: usize,
    pub source_amplitude: f64,
    pub last_linear_true_residual_norm: f64,
    pub last_linear_relative_residual: f64,
    pub last_linear_iterations: usize,
    pub last_linear_absolute_tolerance: f64,
    pub last_linear_relative_tolerance: f64,
    pub undamped_step_norm: f64,
    pub trials: Vec<LineSearchTrial>,
    pub qualification_claim: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "availability", rename_all = "snake_case")]
pub enum LineSearchFailureDiagnostic {
    Captured {
        snapshot: Box<LineSearchFailureSnapshot>,
    },
    WorkspaceUnavailable {
        required_workspace_bytes: usize,
        maximum_workspace_bytes: usize,
    },
    NonFiniteObservation {
        quantity: String,
    },
}
