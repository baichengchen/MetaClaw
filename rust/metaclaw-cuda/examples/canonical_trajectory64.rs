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
    if args.len() != 2 {
        return Err("usage: canonical_trajectory64 NEW_OUTPUT_JSON".into());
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
    if std::path::Path::new(&args[1]).exists() {
        return Err("output already exists".into());
    }
    let err = |e: metaclaw_harp::Error| format!("{e:?}");
    let wall = Instant::now();
    let dx = 0.00025;
    let dt = 0.25e-12;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=24).map(|i| i as f64 * dx).collect());
    let materials = vec![Material {
        id: "bounded PLA fixture".into(),
        epsilon_r: [2.75; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.10097,
    }];
    let heights = vec![HeightField {
        id: "steps".into(),
        material: 0,
        origin_m: [11. * dx; 3],
        pitch_m: [dx; 2],
        shape: [2, 2],
        heights_m: vec![dx, 2. * dx, 2. * dx, dx],
    }];
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[2, 2]; 3],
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
        [[5. * dx, 19. * dx]; 3],
        budget,
    )
    .map_err(err)?;
    let mut sb = DipoleTfsf64::prepare(
        &axes,
        &b,
        &profiles,
        dt,
        dipole,
        [[5. * dx, 19. * dx]; 3],
        budget,
    )
    .map_err(err)?;
    let mut cpu = DielectricYee64::new(
        a,
        &axes,
        &profiles,
        dt,
        [12; 3],
        101,
        64 * 1024 * 1024,
        4 * 1024 * 1024,
    )
    .map_err(err)?;
    let mut gpu = DielectricYee64::new(
        b,
        &axes,
        &profiles,
        dt,
        [12; 3],
        101,
        64 * 1024 * 1024,
        4 * 1024 * 1024,
    )
    .map_err(err)?;
    sa.initialize(&mut cpu).map_err(err)?;
    sb.initialize(&mut gpu).map_err(err)?;
    let mut oa = TargetStream64::new(
        &axes,
        &cpu,
        &sa,
        [[8. * dx, 16. * dx]; 3],
        [0.003, 0.003, 3000.],
        0,
        1000,
        16,
    )
    .map_err(err)?;
    let mut ob = TargetStream64::new(
        &axes,
        &gpu,
        &sb,
        [[8. * dx, 16. * dx]; 3],
        [0.003, 0.003, 3000.],
        0,
        1000,
        16,
    )
    .map_err(err)?;
    let preparation_s = wall.elapsed().as_secs_f64();
    let mut executor = CanonicalTileKernel::new(0, 128 * 1024 * 1024, 1024 * 1024 * 1024, 96, 25.)?;
    let operation = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<serde_json::Value, Box<dyn Error>> {
            let budget_refused_before_mutation = sb
                .advance_canonical_cuda(&mut gpu, [12; 3], 0, &mut executor)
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
            for _ in 0..6 {
                let t = Instant::now();
                sa.advance(&mut cpu).map_err(err)?;
                cpu_s += t.elapsed().as_secs_f64();
                let t = Instant::now();
                if let Err(e) =
                    sb.advance_canonical_cuda(&mut gpu, [12; 3], 128 * 1024 * 1024, &mut executor)
                {
                    return Err(format!("streamed {e:?}: {:?}", executor.last_error()).into());
                }
                gpu_s += t.elapsed().as_secs_f64();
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
                let t = Instant::now();
                oa.push(&cpu).map_err(err)?;
                ob.push(&gpu).map_err(err)?;
                observation_s += t.elapsed().as_secs_f64();
            }
            let a = oa.reading().map_err(err)?;
            let b = ob.reading().map_err(err)?;
            let target_bitwise = a.total_e.re.to_bits() == b.total_e.re.to_bits()
                && a.total_e.im.to_bits() == b.total_e.im.to_bits();
            let foreign_rejected = TargetStream64::new(
                &axes,
                &gpu,
                &sa,
                [[8. * dx, 16. * dx]; 3],
                [0.003, 0.003, 3000.],
                0,
                1000,
                16,
            )
            .is_err();
            let result = serde_json::json!({"build_profile":if cfg!(debug_assertions){"debug"}else{"release"},"device":resources,"grid":[24,24,24],"steps":6,"source_distance_m":5,"target_distance_m":3000,"source_note":"arbitrary ideal dipole test moment; not user radar calibration","bitwise_global_fields_histories":bitwise,"compared_global_values":compared,"target_bitwise":target_bitwise,"foreign_source_rejected":foreign_rejected,"target_samples":[a.samples,b.samples],"cpu_tile_verification_enabled":false,"budget_refused_before_mutation":budget_refused_before_mutation,"gpu_output_committed_to_global_state":true,"staging_budget_bytes":128*1024*1024,"device_payload_cap_bytes":128*1024*1024,"device_headroom_bytes":1024*1024*1024,"maximum_launches":96,"cpu_reference_advance_seconds":cpu_s,"gpu_gather_scatter_source_seconds":gpu_s,"observation_seconds":observation_s,"preparation_seconds":preparation_s,"gpu_stats":executor.stats(),"total_seconds":wall.elapsed().as_secs_f64(),"scope":"fixed embedded-image coupled GPU trajectory with independent complete CPU parity; not a focal-performance result, full-array solve or physical convergence"});
            Ok(result)
        },
    ));
    let stats = serde_json::to_value(executor.stats()).unwrap_or(serde_json::Value::Null);
    let operation = match operation {
        Ok(v) => v.map_err(|e| e.to_string()),
        Err(_) => Err("trajectory panicked; run remains unqualified".into()),
    };
    let close = executor.close().map_err(|e| format!("{e:?}"));
    let mut result = match &operation {
        Ok(v) => v.clone(),
        Err(e) => serde_json::json!({"operation_error":e,"gpu_stats":stats}),
    };
    result["explicit_close_succeeded"] = serde_json::json!(close.is_ok());
    result["close_error"] = serde_json::json!(close.as_ref().err());
    let gate_ok = operation.is_ok()
        && close.is_ok()
        && result["bitwise_global_fields_histories"] == true
        && result["target_bitwise"] == true
        && result["foreign_source_rejected"] == true;
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[1])?;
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
