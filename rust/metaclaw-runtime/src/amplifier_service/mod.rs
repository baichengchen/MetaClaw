//! Original IHP amplifier source, owned external ngspice and durable job API.
//! Native allocation and model qualification are independent admission gates.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
pub type Result<T> = std::result::Result<T, String>;
mod policy;
mod service;
pub(crate) mod storage;
mod worker;
pub use service::Service;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    #[serde(default)]
    pub archive_root: Option<PathBuf>,
    pub worker_executable: PathBuf,
    pub ngspice_executable: PathBuf,
    pub model_root: PathBuf,
    pub qualification_root: PathBuf,
    pub allocation_plan: PathBuf,
    pub allocation_ledger: PathBuf,
}
pub enum Reply {
    Json(Value),
    Artifact {
        name: String,
        content_type: &'static str,
        bytes: Vec<u8>,
    },
}
pub fn worker_run(path: &std::path::Path) -> Result<()> {
    worker::run(path)
}
/// Read-only setup admission; never opens a worker or probes ngspice.
pub(crate) fn validate_configuration(config: &Config) -> Result<()> {
    worker::validate_paths(config)
}
