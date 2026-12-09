//! Opt-in time-domain eigenmode analysis; no change to driven scene execution.
//! A result describes observable resonances of the supplied discrete mesh.
mod capture;
#[cfg(test)]
mod cpu_reference;
pub mod cuda;
pub mod energy;
pub mod fdm;
pub mod inversion;
mod pulse;
pub mod reference;
mod request;
mod solve;

pub use request::{Analysis, Prepared, prepare};
pub use solve::{run, run_with_traces};
pub const REQUEST_SCHEMA: &str = "metaclaw.harp-eigenmode-request/1";
pub const RESULT_SCHEMA: &str = "metaclaw.harp-eigenmode-result/1";
