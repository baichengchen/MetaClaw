//! Safe facade; Win32 FFI stays in the existing runtime ownership boundary.
pub use metaclaw_runtime::hfss_resource_owner::HostLease;
#[cfg(test)]
pub(super) use metaclaw_runtime::hfss_resource_owner::is_vendor;
pub(super) use metaclaw_runtime::hfss_resource_owner::{identity, replace};
