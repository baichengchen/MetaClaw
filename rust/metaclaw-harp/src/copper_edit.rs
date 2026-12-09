//! Prepared finite-material edit bank, edit operator, factor ownership, CPML
//! symmetry, PEC toggle bank and harmonic executor, ported from the Python
//! solver (`metaclaw_solvers.harp.copper_edit_*`, `pec_toggle_bank`,
//! `harmonic_executor`; HARP-020 ADO+HARP edit bank).
//!
//! * [`harmonic`]: native metric curl, stretched CPML curls at one frequency
//!   and the matrix-free harmonic executor with SciPy-equivalent GMRES.
//! * [`operator`]: exact discrete harmonic operator assembly on compiled
//!   arrays, compiled-design comparison, the copper edit family, native output
//!   maps, physical derivation/policy and the fresh direct fallback.
//! * [`bank`]: the selected-response edit bank (build, evaluate, commit,
//!   reject, materialize, reverify) with linear and quadratic output maps.
//! * [`reference`]: the opt-in rebased copper-free reference route and its
//!   compact reconstruction maintenance.
//! * [`toggle`]: the exact ideal-PEC tile toggle constraint bank.
//! * [`scene_context`]: operator contexts from scene requests through the
//!   Rust scene route (`context_from_case`, the prepared-forward seam of
//!   `context_from_evaluator`); [`toggle`] adds the metamaterial helpers.
//! * [`persist`]: cold save/load of both banks in the shared NumPy `.npz`
//!   plus manifest format (either language loads the other's bank).
//! * [`symmetry`]: the CPML diagonal equation scaling and its scaled factor.
//! * [`factor`], [`dense`], [`sparse`]: pure-Rust factor ownership and the
//!   sparse/dense complex algebra underneath (no oneMKL, no SuperLU).
//!
//! Residuals here measure algebraic consistency with the retained data; they
//! are not continuum accuracy, convergence or scientific qualification.
pub mod bank;
pub mod dense;
pub mod factor;
pub mod harmonic;
pub mod operator;
pub mod persist;
pub mod reference;
pub mod scene_context;
pub mod sparse;
pub mod symmetry;
pub mod toggle;

/// Complex128 scalar shared by the edit family.
pub type C64 = nalgebra::Complex<f64>;

/// Which Python exception class a failure corresponds to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EditErrorKind {
    /// `ValueError` (argument/shape/admission contract).
    Value,
    /// `ArithmeticError` (singular factor, failed residual).
    Arithmetic,
    /// `copper_edit_operator.FamilyError`.
    Family,
    /// `copper_edit_bank.BankError`.
    Bank,
    /// `copper_edit_bank.BankAdmissionError`.
    BankAdmission,
    /// `copper_edit_bank.BankLoadError`.
    BankLoad,
    /// `copper_edit_bank.WeightsRejected`.
    WeightsRejected,
    /// `copper_edit_reference.ReferencePreparationError`.
    ReferencePreparation,
    /// `copper_edit_reference.ReferenceAdmissionError`.
    ReferenceAdmission,
    /// `pec_toggle_bank.PecBankError`.
    PecBank,
}

/// Typed reason of a PEC toggle bank refusal, so a service never parses the
/// message text. Attached to [`EditError::refusal`] by the toggle paths; the
/// kind and message (and so the `Display` text) are unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ToggleRefusal {
    /// The request uses something the ideal-PEC bank cannot represent. The
    /// code is one of `thin_conductor_edges`, `finite_conductor`,
    /// `power_outputs`, `field_observer`, `port_representation`,
    /// `zero_design_conductors`, `zero_free_design_edges` (every design edge
    /// is already fixed PEC or refused) and `frequency_not_declared` (the bank
    /// frequency is not a sample of the scene's sampled loss model).
    Unsupported(&'static str),
    /// The Rust scene route refused the request.
    SceneRejected,
    /// A tile id is not a design tile of this bank or lowering.
    UnknownTile,
    /// The candidate's lowering admission refused it (port short, protected aperture).
    CandidateRejected,
    /// Exactly singular constraint system.
    Singular,
    /// Non-finite candidate voltage.
    NonFinite,
    /// Constraint backward error above [`toggle::MAX_BACKWARD_ERROR`].
    BackwardError,
    /// Voltage cancellation above [`toggle::MAX_CANCELLATION`].
    Cancellation,
    /// A prepared response column failed its residual check.
    Residual,
    /// The sparse factorization or a factor solve failed (singular operator,
    /// refused multifrontal pivot, closed factor). A failed operator assembly
    /// on the scene route is `SceneRejected`.
    Factorization,
    /// A response-solve worker thread panicked.
    WorkerPanic,
    /// Preparation was cancelled through its cancel flag.
    Cancelled,
    /// A bank argument was invalid (zero workers, zero batch, no tiles).
    InvalidArgument,
    /// No saved bank file exists at the path (the normal cache miss).
    BankMissing,
    /// The saved bank file exists but cannot be read or is malformed
    /// (truncated, wrong shapes or types).
    BankUnreadable,
    /// A saved bank has no identity record.
    IdentityMissing,
    /// A saved bank's identity differs from the expected one (field named).
    IdentityMismatch(&'static str),
}

impl ToggleRefusal {
    /// Fixed machine-readable code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Unsupported(code) => code,
            Self::SceneRejected => "scene_rejected",
            Self::UnknownTile => "unknown_tile",
            Self::CandidateRejected => "candidate_rejected",
            Self::Singular => "singular",
            Self::NonFinite => "non_finite",
            Self::BackwardError => "backward_error",
            Self::Cancellation => "cancellation",
            Self::Residual => "residual",
            Self::Factorization => "factorization",
            Self::WorkerPanic => "worker_panic",
            Self::BankMissing => "bank_missing",
            Self::BankUnreadable => "bank_unreadable",
            Self::Cancelled => "cancelled",
            Self::InvalidArgument => "invalid_argument",
            Self::IdentityMissing => "identity_missing",
            Self::IdentityMismatch(_) => "identity_mismatch",
        }
    }
}

/// Contract or numerical refusal with the Python message text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditError {
    pub kind: EditErrorKind,
    pub message: String,
    /// Typed toggle-bank reason, when the refusal came from a toggle path.
    pub refusal: Option<ToggleRefusal>,
}

impl EditError {
    pub fn new(kind: EditErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            refusal: None,
        }
    }
    /// The same error carrying a typed toggle refusal.
    pub fn with_refusal(mut self, refusal: ToggleRefusal) -> Self {
        self.refusal = Some(refusal);
        self
    }
    pub fn value(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::Value, message)
    }
    pub fn arithmetic(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::Arithmetic, message)
    }
    pub fn family(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::Family, message)
    }
    pub fn bank(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::Bank, message)
    }
    pub fn bank_admission(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::BankAdmission, message)
    }
    pub fn bank_load(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::BankLoad, message)
    }
    pub fn weights_rejected(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::WeightsRejected, message)
    }
    pub fn reference_preparation(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::ReferencePreparation, message)
    }
    pub fn reference_admission(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::ReferenceAdmission, message)
    }
    pub fn pec_bank(message: impl Into<String>) -> Self {
        Self::new(EditErrorKind::PecBank, message)
    }
    /// True for the bank error family (BankError and its subclasses in Python).
    pub fn is_bank_error(&self) -> bool {
        matches!(
            self.kind,
            EditErrorKind::Bank
                | EditErrorKind::BankAdmission
                | EditErrorKind::BankLoad
                | EditErrorKind::WeightsRejected
                | EditErrorKind::ReferencePreparation
                | EditErrorKind::ReferenceAdmission
        )
    }
}

impl core::fmt::Display for EditError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for EditError {}
