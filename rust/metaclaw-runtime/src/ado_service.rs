//! Durable discovery service composition. Numerical dispatch is supplied by the
//! existing workspace owner; model inference remains its configured external worker.
pub mod bridge;
pub mod catalogue;
pub mod config;
pub mod journal;
mod point_fields;
mod recovery_receipt;
mod provider_reconciliation;
mod provider_cancellation;
mod native_failure;
mod search_context;
mod parent_policy;
pub mod provider;
pub mod service;
pub use config::Config;
pub use service::Service;

fn check_before_create(path: &std::path::Path) -> Result<(), String> {
    for ancestor in path.ancestors() {
        match std::fs::symlink_metadata(ancestor) {
            Ok(_) => return crate::field_view::no_links(ancestor).map_err(|e| e.to_string()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    Err("No existing owner directory for discovery path".into())
}
