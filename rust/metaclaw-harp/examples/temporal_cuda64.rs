//! Explicitly bounded raw K=2 endpoint parity, not a production trajectory.
include!("../tests/temporal_endpoint64.rs");
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use metaclaw_cuda_driver::{driver::resource_probe, temporal::TemporalTileKernel64};
    if !cfg!(windows)
        || std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
            .ok()
            .as_deref()
            != Some("1")
    {
        return Err("explicit local5090 opt-in required".into());
    }
    let resources = resource_probe(0)?;
    if resources.device_name != "NVIDIA GeForce RTX 5090" {
        return Err("device identity mismatch".into());
    }
    resources.admit_allocation(128 * 1024 * 1024, 128 * 1024 * 1024, 1024 * 1024 * 1024)?;
    let mut kernel = TemporalTileKernel64::new(0, 128 * 1024 * 1024, 1024 * 1024 * 1024, 256, 25.)?;
    let started = std::time::Instant::now();
    let operation = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut evaluate = |run: &DielectricYee64<'_>,
                            source: Option<&DipoleTfsf64<'_>>,
                            extent,
                            budget: TemporalBudget64| {
            let mut b = budget;
            b.tile_bytes = 64 * 1024 * 1024;
            metaclaw_harp::temporal_endpoint64::evaluate_two_steps_cuda(
                run,
                source,
                extent,
                b,
                &mut kernel,
            )
        };
        partial_case(&mut evaluate);
        source_case(&mut evaluate);
    }));
    let s = kernel.stats();
    let stats = serde_json::json!({"launches":s.launches,"uploaded_bytes":s.uploaded_bytes,"downloaded_bytes":s.downloaded_bytes,"peak_payload_bytes":s.peak_payload_bytes,"peak_host_staging_bytes":s.peak_host_staging_bytes,"context_module_seconds":s.context_module_seconds,"upload_seconds":s.upload_seconds,"kernel_seconds":s.kernel_seconds,"readback_seconds":s.readback_scatter_pack_seconds,"device_allocate_seconds":s.staging_io.device_allocate_seconds,"device_free_seconds":s.staging_io.device_free_seconds,"host_to_device_seconds":s.staging_io.host_to_device_seconds,"device_to_host_seconds":s.staging_io.device_to_host_seconds});
    let failure = kernel.last_error().map(str::to_owned);
    let close = kernel.close();
    println!(
        "{}",
        serde_json::json!({"kind":"raw_k2_gpu_summary","operation_ok":operation.is_ok(),"operation_error":failure,"explicit_close":format!("{close:?}"),"seconds":started.elapsed().as_secs_f64(),"stats":stats,"production_certified":false})
    );
    if operation.is_err() || close.is_err() {
        return Err("raw endpoint control failed; see retained operation/close receipt".into());
    }
    Ok(())
}
