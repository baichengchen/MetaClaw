//! Bounded fixed-image GPU trajectory; independent CPU comparison, no per-tile recomputation.
use metaclaw_cuda_driver::{canonical::CanonicalTileKernel, driver::resource_probe};
use metaclaw_harp::{
    incident_field::Dipole,
    physical::{
        CpmlSettings, HeightField, Material, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    },
    source_transport64::{DipoleTfsf64, SourceBudget64},
    target_stream64::TargetStream64,
    tiled_grid::Field,
    yee_transport64::DielectricYee64,
};
use std::{error::Error, fs, io::Write, time::Instant};
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("usage: canonical_scaling64 GRID48_72_OR96 NEW_OUTPUT_JSON".into());
    }
    if !cfg!(windows)
        || std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
            .ok()
            .as_deref()
            != Some("1")
    {
        return Err("explicit Windows5090 opt-in required".into());
    }
    let resources = resource_probe(0)?;
    if resources.device_name != "NVIDIA GeForce RTX 5090" {
        return Err("device identity mismatch".into());
    }
    if std::path::Path::new(&args[2]).exists() {
        return Err("output already exists".into());
    }
    if cfg!(debug_assertions) {
        return Err("release build required".into());
    }
    let grid: usize = args[1].parse()?;
    if ![48, 72, 96].contains(&grid) {
        return Err("only bounded48/72/96 grids allowed".into());
    }
    let scale = grid / 24;
    let extent = [24u64; 3];
    let workers = grid / 24;
    let tile_count = (grid / 24).pow(3);
    let maximum_launches = (tile_count * 2 * 6) as u64;
    let err = |e: metaclaw_harp::Error| format!("{e:?}");
    let wall = Instant::now();
    let base = 0.00025;
    let dx = base / scale as f64;
    let dt = 0.25e-12 / scale as f64;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=grid).map(|i| i as f64 * dx).collect());
    let materials = vec![Material {
        id: "bounded PLA fixture".into(),
        epsilon_r: [2.75; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.10097,
    }];
    let heights = vec![HeightField {
        id: "steps".into(),
        material: 0,
        origin_m: [11. * base; 3],
        pitch_m: [base; 2],
        shape: [2, 2],
        heights_m: vec![base, 2. * base, 2. * base, base],
    }];
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[2 * scale, 2 * scale]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .map_err(err)?;
    let a = PhysicalSampler64::new(&axes, &materials, &[], &heights, false).map_err(err)?;
    let b = PhysicalSampler64::new(&axes, &materials, &[], &heights, false).map_err(err)?;
    let dipole = Dipole::new(
        [0.003, 0.003, -5.],
        60e9,
        [1e-12.into(), 0.0.into(), 0.0.into()],
        "arbitrary test moment; not measured radar",
    )
    .map_err(|e| format!("{e:?}"))?;
    let budget = SourceBudget64 {
        max_candidates: 1_000_000,
        max_bytes: 100_000_000,
        max_steps: 6,
    };
    let mut sa = DipoleTfsf64::prepare(
        &axes,
        &a,
        &profiles,
        dt,
        dipole.clone(),
        [[5. * base, 19. * base]; 3],
        budget,
    )
    .map_err(err)?;
    let mut sb = DipoleTfsf64::prepare(
        &axes,
        &b,
        &profiles,
        dt,
        dipole,
        [[5. * base, 19. * base]; 3],
        budget,
    )
    .map_err(err)?;
    let mut cpu = DielectricYee64::new(
        a,
        &axes,
        &profiles,
        dt,
        extent,
        65536,
        256 * 1024 * 1024,
        16 * 1024 * 1024,
    )
    .map_err(err)?;
    let mut gpu = DielectricYee64::new(
        b,
        &axes,
        &profiles,
        dt,
        extent,
        65536,
        256 * 1024 * 1024,
        16 * 1024 * 1024,
    )
    .map_err(err)?;
    cpu.set_parallel_workers(workers, 64 * 1024 * 1024)
        .map_err(err)?;
    sa.initialize(&mut cpu).map_err(err)?;
    sb.initialize(&mut gpu).map_err(err)?;
    let mut oa = TargetStream64::new(
        &axes,
        &cpu,
        &sa,
        [[8. * base, 16. * base]; 3],
        [0.003, 0.003, 3000.],
        0,
        10000,
        16,
    )
    .map_err(err)?;
    let mut ob = TargetStream64::new(
        &axes,
        &gpu,
        &sb,
        [[8. * base, 16. * base]; 3],
        [0.003, 0.003, 3000.],
        0,
        10000,
        16,
    )
    .map_err(err)?;
    let preparation_s = wall.elapsed().as_secs_f64();
    let mut executor = CanonicalTileKernel::new(
        0,
        128 * 1024 * 1024,
        1024 * 1024 * 1024,
        maximum_launches,
        25.,
    )?;
    let reuse = std::env::var("METACLAW_CANONICAL_REUSE").ok().as_deref() == Some("1");
    if reuse {
        executor.enable_buffer_reuse()?;
    }
    let operation = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<serde_json::Value, Box<dyn Error>> {
            let budget_refused_before_mutation = sb
                .advance_canonical_cuda(&mut gpu, extent, 0, &mut executor)
                .is_err()
                && !gpu.transport.is_poisoned()
                && gpu.transport.completed_steps() == 0
                && executor.stats().launches == 0;
            if !budget_refused_before_mutation {
                return Err("pre-mutation host-budget refusal failed".into());
            }
            let mut cpu_s = 0.;
            let mut gpu_s = 0.;
            let mut observation_s = 0.;
            let mut compared = 0u64;
            let mut bitwise = true;
            let mut step_records = Vec::new();
            for step in 0..6 {
                let old_timing = gpu.streamed_timing();
                let old_cpu = cpu_s;
                let old_gpu = gpu_s;
                let old_obs = observation_s;
                let old_upload = executor.stats().upload_seconds;
                let old_kernel = executor.stats().kernel_seconds;
                let old_read = executor.stats().readback_scatter_pack_seconds;
                let t = Instant::now();
                sa.advance(&mut cpu).map_err(err)?;
                cpu_s += t.elapsed().as_secs_f64();
                let t = Instant::now();
                if let Err(e) =
                    sb.advance_canonical_cuda(&mut gpu, extent, 128 * 1024 * 1024, &mut executor)
                {
                    return Err(format!("streamed {e:?}: {:?}", executor.last_error()).into());
                }
                gpu_s += t.elapsed().as_secs_f64();
                let parity_start = Instant::now();
                for f in [Field::Electric, Field::Magnetic] {
                    let n = cpu.sampler().layout().count(f);
                    for i in 0..n {
                        bitwise &= cpu.transport.field(f).get(i).map_err(err)?.to_bits()
                            == gpu.transport.field(f).get(i).map_err(err)?.to_bits();
                        compared += 1;
                    }
                    for i in 0..2 * n {
                        bitwise &= cpu.history(f).get(i).map_err(err)?.to_bits()
                            == gpu.history(f).get(i).map_err(err)?.to_bits();
                        compared += 1;
                    }
                }
                let parity_seconds = parity_start.elapsed().as_secs_f64();
                let t = Instant::now();
                oa.push(&cpu).map_err(err)?;
                ob.push(&gpu).map_err(err)?;
                observation_s += t.elapsed().as_secs_f64();
                step_records.push(serde_json::json!({"gather_seconds":gpu.streamed_timing().gather_seconds-old_timing.gather_seconds,"backend_seconds":gpu.streamed_timing().backend_seconds-old_timing.backend_seconds,"scatter_seconds":gpu.streamed_timing().scatter_seconds-old_timing.scatter_seconds,"step":step,"warmup":step==0,"cpu_seconds":cpu_s-old_cpu,"gpu_pipeline_seconds":gpu_s-old_gpu,"both_observers_seconds":observation_s-old_obs,"parity_seconds":parity_seconds,"upload_seconds":executor.stats().upload_seconds-old_upload,"kernel_seconds":executor.stats().kernel_seconds-old_kernel,"readback_pack_seconds":executor.stats().readback_scatter_pack_seconds-old_read}));
            }
            let a = oa.reading().map_err(err)?;
            let b = ob.reading().map_err(err)?;
            let target_bitwise = a.total_e.re.to_bits() == b.total_e.re.to_bits()
                && a.total_e.im.to_bits() == b.total_e.im.to_bits();
            let foreign_rejected = TargetStream64::new(
                &axes,
                &gpu,
                &sa,
                [[8. * base, 16. * base]; 3],
                [0.003, 0.003, 3000.],
                0,
                10000,
                16,
            )
            .is_err();
            let result = serde_json::json!({"reusable_tile_buffers":reuse,"build_profile":if cfg!(debug_assertions){"debug"}else{"release"},"device":resources,"grid":[grid,grid,grid],"dx_m":dx,"dt_s":dt,"tile_extent":extent,"tiles_per_halfstep":tile_count,"cpu_workers":workers,"cpu_x_tiles_per_worker":vec![1;workers],"warmup_steps":1,"timed_steps":5,"per_step":step_records,"resident_budget_per_run_bytes":256*1024*1024,"cpu_parallel_transient_budget_bytes":64*1024*1024,"halo_budget_per_run_bytes":16*1024*1024,"source_budget_per_instance_bytes":100_000_000,"steps":6,"source_distance_m":5,"target_distance_m":3000,"source_note":"arbitrary ideal dipole test moment; not user radar calibration","bitwise_global_fields_histories":bitwise,"compared_global_values":compared,"target_bitwise":target_bitwise,"foreign_source_rejected":foreign_rejected,"target_samples":[a.samples,b.samples],"cpu_tile_verification_enabled":false,"budget_refused_before_mutation":budget_refused_before_mutation,"gpu_output_committed_to_global_state":true,"staging_budget_bytes":128*1024*1024,"device_payload_cap_bytes":128*1024*1024,"device_headroom_bytes":1024*1024*1024,"maximum_launches":maximum_launches,"cpu_reference_advance_seconds":cpu_s,"gpu_gather_scatter_source_seconds":gpu_s,"observation_seconds":observation_s,"preparation_seconds":preparation_s,"gpu_stats":executor.stats(),"total_seconds":wall.elapsed().as_secs_f64(),"scope":"fixed embedded-image coupled GPU trajectory with independent complete CPU parity; not a focal-performance result, full-array solve or physical convergence"});
            Ok(result)
        },
    ));
    let stats = serde_json::to_value(executor.stats()).unwrap_or(serde_json::Value::Null);
    let operation = match operation {
        Ok(v) => v.map_err(|e| e.to_string()),
        Err(_) => Err("trajectory panicked; run remains unqualified".into()),
    };
    let close_clock = Instant::now();
    let close = executor.close().map_err(|e| format!("{e:?}"));
    let mut result = match &operation {
        Ok(v) => v.clone(),
        Err(e) => serde_json::json!({"operation_error":e,"gpu_stats":stats}),
    };
    result["explicit_close_succeeded"] = serde_json::json!(close.is_ok());
    result["explicit_close_seconds"] = serde_json::json!(close_clock.elapsed().as_secs_f64());
    result["total_through_close_seconds"] = serde_json::json!(wall.elapsed().as_secs_f64());
    result["close_error"] = serde_json::json!(close.as_ref().err());
    let gate_ok = operation.is_ok()
        && close.is_ok()
        && result["bitwise_global_fields_histories"] == true
        && result["target_bitwise"] == true
        && result["foreign_source_rejected"] == true;
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    writeln!(output, "{}", serde_json::to_string_pretty(&result)?)?;
    println!("{result}");
    if !gate_ok {
        return Err(format!(
            "operation: {:?}; close: {:?}; parity gate: {gate_ok}",
            operation.err(),
            close.err()
        )
        .into());
    }
    Ok(())
}
