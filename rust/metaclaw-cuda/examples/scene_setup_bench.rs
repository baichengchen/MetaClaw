//! Setup-only wall timings: compact planning, resident assembly, full constructor.
use metaclaw_cuda::{
    driver::KernelArena,
    harp::{CudaDirect, setup},
};
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};
use std::{error::Error, fs, time::Instant};
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 7 {
        return Err("usage: scene_setup_bench SETUP_PTX FIELDS_PTX REQUEST OUTPUT_JSON REPEATS raw|raw-warm-context|constructor".into());
    }
    let setup_ptx = fs::read(&args[1])?;
    let fields_ptx = fs::read_to_string(&args[2])?;
    let request: Value = serde_json::from_slice(&fs::read(&args[3])?)?;
    let repeats: usize = args[5].parse()?;
    if repeats == 0 {
        return Err("positive repeats required".into());
    }
    let constructor = match args[6].as_str() {
        "raw" | "raw-warm-context" => false,
        "constructor" => true,
        _ => return Err("raw, raw-warm-context or constructor mode required".into()),
    };
    let warm_context = args[6] == "raw-warm-context";
    let mut arena = None;
    let work = (|| -> Result<Vec<Value>, Box<dyn Error>> {
        let mut runs = Vec::new();
        for attempt in 0..=repeats {
            let started = Instant::now();
            let plan = ScenePlan::from_request(
                &request["scene"],
                request.get("candidate"),
                &request["settings"],
            )?;
            let admitted = started.elapsed().as_secs_f64();
            let compact = plan.prepare_device_forward(0)?.ok_or("host-only scene")?;
            let compact_s = started.elapsed().as_secs_f64() - admitted;
            if constructor {
                let constructor_start = Instant::now();
                let gpu =
                    CudaDirect::from_device_forward(&compact, &fields_ptx, &setup_ptx, 0, None)?;
                let constructor_s = constructor_start.elapsed().as_secs_f64();
                let constructor_setup = gpu.setup_timings().cloned();
                let constructor_stages = gpu.preparation_timings().clone();
                let allocated_bytes = gpu.allocated_bytes();
                gpu.close()?;
                runs.push(json!({"attempt":attempt,"admission_s":admitted,"compact_s":compact_s,"constructor_s":constructor_s,"complete_constructor_s":admitted+compact_s+constructor_s,"setup":constructor_setup,"constructor_stages":constructor_stages,"allocated_bytes":allocated_bytes}));
                println!("{}", runs.last().expect("run"));
                continue;
            }
            let context_s = if arena.is_none() {
                let context_start = Instant::now();
                arena = Some(KernelArena::create(0)?);
                context_start.elapsed().as_secs_f64()
            } else {
                0.
            };
            let setup_start = Instant::now();
            let work = setup::prepare_in_arena(
                arena.as_mut().ok_or("missing arena")?,
                &compact,
                &setup_ptx,
                None,
            );
            let gpu_setup_s = setup_start.elapsed().as_secs_f64();
            let complete_setup_s = started.elapsed().as_secs_f64();
            if !warm_context {
                arena.take().ok_or("missing arena")?.close()?;
            }
            let result = work?;
            runs.push(json!({"attempt":attempt,"admission_s":admitted,"compact_s":compact_s,"context_s":context_s,"gpu_setup_s":gpu_setup_s,"resident_setup_without_context_s":compact_s+gpu_setup_s,"complete_setup_s":complete_setup_s,"setup":result.timings}));
            println!("{}", runs.last().expect("run"));
        }
        Ok(runs)
    })();
    if let Some(arena) = arena {
        arena.close()?;
    }
    let runs = work?;
    fs::write(
        &args[4],
        serde_json::to_vec_pretty(
            &json!({"scope":"setup and allocation only; no propagation","warm_context":warm_context,"warm_context_inventory":"each call assembles fresh coefficient allocations; prior allocations retained until explicit final close","runs":runs}),
        )?,
    )?;
    Ok(())
}
