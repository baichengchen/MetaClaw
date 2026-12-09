//! Reduced-only whole-device frequency-response migration, separate from local
//! Hybrid/Reduced time stepping. Online preparation stores no full-grid arrays
//! or reconstruction basis. It does not import a prepared Python artifact.
//!
//! Immutable affine endpoints, Cholesky whitening, bounded complex Schur and
//! complete triangular shifted solves execute on the CPU. Response/state oracle
//! parity does not establish physical accuracy. QR residuals and frozen
//! empirical-domain gates bind to the exact coefficient owner; a residual is
//! not an output-error certificate. Archive binding, reconstruction and GPU
//! callers remain separate work.
//!
//! Offline-only ports of the remaining Python whole-device modules, verified
//! against the Python owners by tests/whole_device_gap_parity.rs: curl-complete
//! projection, material-action enrichment, electric rank exchange, native
//! constraint diagnostics, the standalone shifted/modal-endpoint ABI kernel,
//! dense/midpoint references, the finite-window bundle builder and the
//! original archive writer. None of them is a physical accuracy certificate.
pub mod accuracy;
pub mod artifact;
pub mod constraints;
pub mod curl_complete;
pub mod deployment;
pub mod dynamic_repair;
pub mod dynamic_training;
pub mod electric;
pub mod enrichment;
pub mod evaluator;
pub mod family_law;
pub mod native;
pub mod offline;
pub mod original;
pub mod original_writer;
pub mod pod;
pub mod preparation;
pub mod protocol;
pub mod reconstruction;
pub mod reference;
pub mod residual;
pub mod response;
pub mod shifted;
pub mod training;
pub mod training_run;
pub mod width;
pub mod window;
pub mod window_arrays;
pub mod window_bundle;
pub mod window_dispatcher;
pub mod window_evaluator;
pub mod window_evidence;
pub mod window_family_worker;
pub mod window_native;
pub mod window_native_worker;
pub mod window_payload;
pub mod window_plan;
pub mod window_selection;
pub mod window_worker;
pub mod worker;
