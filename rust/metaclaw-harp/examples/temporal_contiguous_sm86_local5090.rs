//! Explicit sm86 artifact numerical control on RTX5090, not A6000 hardware validation.
//! Requires the separate 30s/512MiB external process supervisor and launch approval.
use metaclaw_cuda_driver::{
    driver::resource_probe, fixed_image::CanonicalArchitecture, temporal::TemporalTileKernel64,
};

// Reuse the exact original chain/source/observer assertions. Its original main
// remains unchanged and is intentionally not invoked by this separate example.
#[allow(dead_code)]
#[path = "temporal_contiguous64.rs"]
mod original;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if !cfg!(windows)
        || std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
            .ok()
            .as_deref()
            != Some("1")
    {
        return Err("explicit local5090 opt-in required".into());
    }
    let resource = resource_probe(0)?;
    if resource.device_name != "NVIDIA GeForce RTX 5090" {
        return Err("device mismatch".into());
    }
    resource.admit_allocation(128 * 1024 * 1024, 128 * 1024 * 1024, 1024 * 1024 * 1024)?;
    println!(
        "{}",
        serde_json::json!({
            "kind":"sm86_local5090_admission", "device":resource,
            "artifact_target":"sm_86", "device_cap_bytes":128*1024*1024,
            "device_reserve_bytes":1024*1024*1024, "launch_limit":192,
            "internal_deadline_seconds":25, "required_external_wall_seconds":30,
            "required_external_process_bytes":512*1024*1024,
            "a6000_hardware_validated":false, "physical_convergence_claim":false
        })
    );
    let mut kernel = TemporalTileKernel64::new_for_architecture(
        0,
        128 * 1024 * 1024,
        1024 * 1024 * 1024,
        192,
        25.,
        CanonicalArchitecture::Sm86,
    )?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        original::control(&mut kernel)
    }));
    let stats = serde_json::json!({"gpu":kernel.stats(),"backend_error":kernel.last_error()});
    let close = kernel.close();
    println!(
        "{}",
        serde_json::json!({
            "kind":"sm86_local5090_summary", "operation_ok":result.is_ok(),
            "explicit_close":format!("{close:?}"), "stats":stats,
            "a6000_hardware_validated":false, "full_array_admitted":false,
            "physical_convergence_claim":false
        })
    );
    if result.is_err() || close.is_err() {
        return Err("sm86 local5090 contiguous control failed".into());
    }
    Ok(())
}
