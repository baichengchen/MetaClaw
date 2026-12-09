//! Independent compact-circuit T1 owner; application routes remain unavailable
//! until the controller, worker and lifecycle acceptance are complete.
pub mod domain;
pub mod application;
mod comparison;
mod study_artifacts;
mod verification_stage;
mod pairs;
mod operations;
pub mod pilot;
pub mod qualification;
pub mod guard;
pub mod journal;
pub mod ledger;
pub mod native;
pub mod prompt_yaml;
pub mod provider;
pub mod recovery;
pub mod runtime_boundary;
pub mod store;
pub type Result<T> = std::result::Result<T, String>;
