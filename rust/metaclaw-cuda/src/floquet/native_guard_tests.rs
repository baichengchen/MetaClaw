//! Explicit, opt-in CUDA guard rejection. No physical results are produced.
use super::*;

#[test]
#[ignore = "requires admitted CUDA image/input and fresh GUARD_OUTPUT; diagnostic only"]
fn actual_cuda_uniform_loss_guard_rejects_nonrepresentative_transients() -> Result<(), String> {
    let input =
        PathBuf::from(std::env::var_os("METACLAW_FLOQUET_PARITY_REQUEST").ok_or("PARITY_REQUEST")?);
    let image = PathBuf::from(std::env::var_os("METACLAW_FLOQUET_CUDA_IMAGE").ok_or("CUDA_IMAGE")?);
    let output =
        PathBuf::from(std::env::var_os("METACLAW_FLOQUET_GUARD_OUTPUT").ok_or("GUARD_OUTPUT")?);
    if output.exists() {
        return Err("preserve prior native guard evidence".into());
    }
    fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let mut value: Value = serde_json::from_slice(&fs::read(&input).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    value["control_id"] = json!("CTRL_SOLID_LOSSY_SLAB");
    let plan = Plan::new(metaclaw_harp::floquet::contract::Request::from_json(
        &value,
    )?)?;
    if plan.request.grid.cells() > 2_000_000 {
        return Err("native guard diagnostic grid exceeds bounded fixture size".into());
    }
    let start = Instant::now();
    let mut gpu = CudaFloquet::new(&plan, &image, 0, 1usize << 30, start, &output)?;
    let run = (|| -> Result<Vec<Value>, String> {
        let arena = gpu.arena.as_ref().ok_or("missing owned arena")?;
        let uniform = gpu
            .uniform_loss
            .as_ref()
            .ok_or("enable UNIFORM_SLAB_LOSS=1")?;
        let guard = gpu
            .uniform_guard
            .as_ref()
            .ok_or("missing every-sample guard")?;
        let cells = plan.request.grid.cells();
        let changed_cell = *uniform
            .original_indices
            .get(1)
            .ok_or("need nonrepresentative support")? as usize;
        if changed_cell >= cells
            || uniform.support_group[1] != 0
            || changed_cell == uniform.representative_indices[0] as usize
        {
            return Err("fixture must select a nonrepresentative Ex support".into());
        }
        let uniform_values = vec![1.0; cells];
        let mut altered = uniform_values.clone();
        altered[changed_cell] = f64::from_bits(1.0_f64.to_bits() + 1);
        let launch = || -> Result<(), String> {
            // SAFETY: The constructor admitted this immutable map, live E
            // pointers and uniquely written guard outputs in the same arena.
            unsafe {
                arena
                    .launch_value(
                        gpu.module,
                        "harp_floquet_uniform_loss_guard",
                        &guard.parameters,
                        guard.groups,
                        256,
                    )
                    .map_err(error)?;
            }
            arena.synchronize().map_err(error)
        };
        let mut records = Vec::new();
        for step in [0, plan.request.steps / 2, plan.request.steps - 1] {
            arena.synchronize().map_err(error)?;
            arena.zero(guard.invalid).map_err(error)?;
            arena.zero(guard.first_bad).map_err(error)?;
            arena
                .write(gpu.clock, &(step as u64).to_ne_bytes())
                .map_err(error)?;
            arena
                .write(gpu.fields[0], &doubles(&altered))
                .map_err(error)?;
            launch()?;
            if gpu.check_uniform_guard(arena).is_ok() {
                return Err("native guard accepted one-ULP nonrepresentative mismatch".into());
            }
            let first = arena.read(guard.first_bad).map_err(error)?;
            if !first
                .as_chunks::<8>()
                .0
                .iter()
                .any(|v| u64::from_ne_bytes(*v) == step as u64 + 1)
            {
                return Err("native guard did not retain exact first bad E sample".into());
            }
            arena
                .write(gpu.fields[0], &doubles(&uniform_values))
                .map_err(error)?;
            launch()?;
            if gpu.check_uniform_guard(arena).is_ok() {
                return Err("later uniform sample erased native sticky failure".into());
            }
            arena.zero(guard.invalid).map_err(error)?;
            arena.zero(guard.first_bad).map_err(error)?;
            launch()?;
            gpu.check_uniform_guard(arena)?;
            records.push(json!({"zero_based_step":step,"bad_e_sample":step+1,"one_ulp_mismatch_rejected":true,"later_uniform_did_not_erase_failure":true,"explicit_reset_restored_clean_guard":true}));
        }
        Ok(records)
    })();
    let close = gpu.close();
    let receipt = json!({"schema":"metaclaw.harp-floquet-native-loss-guard/1","passed":run.is_ok()&&close.is_ok(),"accepted":false,"physical_results":null,"backend":BACKEND,"scope":"native CUDA guard-only diagnostic; no Maxwell transient result", "records":run.as_ref().ok(),"failure":run.as_ref().err(),"cleanup":close.as_ref().ok(),"identity":gpu.identity()});
    metaclaw_harp::floquet::worker::atomic_json(&output.join("RESULT.json"), &receipt)?;
    run?;
    close?;
    Ok(())
}
