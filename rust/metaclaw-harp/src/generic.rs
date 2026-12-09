//! Generic closed-box and periodic HARP experiment solver (legacy Python route L), ported from the Python solver.
//!
//! Python owner: `python/metaclaw_solvers/harp/` (`mesh.py`, `yee_reference.py`,
//! `yee_native.py` + `native/yee_cpu.cpp`, `observations.py`, `compiler.py`,
//! `executor.py`, `worker.py`, `interface.py`, `hybrid_support.py`,
//! `reduction_embedding.py`, `memory_admission.py`, `planner.py`,
//! `workload_qualification.py`, `qualification_store.py`) and
//! `metaclaw_core/harp_contract.py`. Local descriptors, midpoint steps, sparse
//! local factors and the bounded Schur cache are shared with
//! [`crate::local_coupling`]. GPU steppers (`yee_cuda.py`, `yee_stencil.py`)
//! are not ported here. A completed run is discrete-fixture evidence only; it
//! is not physical mesh, port or RFIC qualification.
pub mod compiler;
pub mod contract;
pub mod csr;
pub mod embedding;
pub mod error;
pub mod executor;
pub mod interface;
pub mod kernel;
pub mod memory;
pub mod mesh;
pub mod native;
pub mod npz;
pub mod observations;
pub mod planner;
pub mod qualification;
pub mod state;
pub mod stepper;
pub mod store;
pub mod support;
pub mod worker;

pub use error::{GenericError, GenericResult};
