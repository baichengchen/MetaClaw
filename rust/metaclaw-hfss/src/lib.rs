//! Private typed HFSS client: closed command roster, local worker protocol,
//! idempotent operation ledger and owned worker execution.
//!
//! Rust owns operation policy. The legacy pinned Python 3.11.7 / PyAEDT 1.0.1 worker
//! (`metaclaw_solvers.hfss.worker`) reports facts. Designated production-export
//! selection, session/endpoint ownership and the tested vendor close have one
//! maintained implementation there; this crate validates their replies and
//! never re-derives them. The explicit native backend and
//! `metaclaw-hfss-native` binary now implement explicitly admitted owned v242
//! preparation, live readback and retained-solution export in Rust. The older
//! client keeps its Python boundary until each operation is migrated.
//! `HfssClient::open_native` selects the durable native saved-output session;
//! `HfssClient::open` preserves legacy compatibility. Neither backend falls
//! back to the other. Each binds its own session and recovery evidence.
#![forbid(unsafe_code)]

pub mod backend;
pub mod client;
pub mod ledger;
pub mod native;
pub mod protocol;
mod session;

pub use backend::HfssClient;
pub use client::{InFlight, NativeRequest, PlanIdentity, SessionClose, Started, WorkerConfig};
pub use ledger::{LedgerState, OperationLedger};
pub use protocol::{
    ArtifactRecord, COMMAND_SCHEMA, Command, MAX_MESSAGE_BYTES, NativeStatus, Operation,
    REPLY_SCHEMA, Reply, decode_command, decode_reply, encode,
};

/// Semantic version of this private API; also reported by the Python worker.
pub const API_VERSION: &str = "0.1.0";
