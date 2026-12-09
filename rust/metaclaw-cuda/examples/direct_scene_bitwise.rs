//! HARP-034: the complete Rust GPU Direct graph (by-value stages) versus the
//! CPU Direct executor on one prepared scene request, bit for bit, for both
//! the compact and the dense CPML history layouts.
//!
//! Usage: direct_scene_bitwise PTX REQUEST.json OUTPUT.json STEPS [DEVICE]
//!
//! REQUEST.json holds `scene`, `settings` and an optional `candidate` (the
//! scene worker's model). Forward 0 is prepared exactly as the worker does;
//! the GPU advances in uneven blocks so multi-step and single-step graph
//! replays are both exercised. Arithmetic parity only; no physical claim.
use metaclaw_cuda::harp::CudaDirect;
use metaclaw_harp::{
    direct::{Config, Direct, Port, State, Threads},
    observe::Complex64,
    scene::ScenePlan,
};
use serde_json::{Value, json};
use std::{error::Error, fs, io::Write, path::Path, time::Instant};

fn flat_complex(v: &[Complex64]) -> Vec<f64> {
    v.iter().flat_map(|z| [z.re, z.im]).collect()
}

fn fields(s: &State) -> Vec<(&'static str, Vec<f64>)> {
    let wide = |v: &[f32]| v.iter().map(|x| f64::from(*x)).collect();
    vec![
        ("e", wide(&s.e)),
        ("h", wide(&s.h)),
        ("he", wide(&s.he)),
        ("hh", wide(&s.hh)),
        ("copper", s.copper.clone()),
        ("port", s.port.to_vec()),
        ("port_dft", flat_complex(&s.port_dft)),
        ("history", s.history.iter().flatten().copied().collect()),
        ("observer_dft", flat_complex(&s.observer_dft)),
        (
            "observer_samples",
            s.observer_samples.iter().map(|x| *x as f64).collect(),
        ),
        ("surface_dft", flat_complex(&s.surface_dft)),
    ]
}

/// Exact comparison: bitwise flag (f32 values compared through exact widening).
fn diff(a: &[f64], b: &[f64]) -> Value {
    if a.len() != b.len() {
        return json!({"passed": false, "length": [a.len(), b.len()]});
    }
    let max = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max);
    let bitwise = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    json!({"count": a.len(), "max_absolute": max, "bitwise": bitwise, "passed": bitwise})
}

fn run(config: Config<'_>, ptx: &str, device: i32, steps: usize) -> Result<Value, Box<dyn Error>> {
    let started = Instant::now();
    let mut gpu = CudaDirect::new(config, ptx, device)?;
    let prepare_s = started.elapsed().as_secs_f64();
    let mut done = 0;
    for block in [1, 37, 256, 300].iter().cycle() {
        if done == steps {
            break;
        }
        let n = (*block).min(steps - done);
        gpu.advance(n)?;
        done += n;
    }
    let state = gpu.diagnostic_state()?;
    let out = gpu.outputs()?;
    let kernel_load_route = gpu.kernel_load_route()?;
    gpu.verify_finite()?;
    gpu.close()?;
    let cpu_start = Instant::now();
    let mut cpu = Direct::with_threads(config, Threads::Auto)
        .map_err(|e| format!("CPU Direct admission: {e:?}"))?;
    cpu.advance(steps)
        .map_err(|e| format!("CPU Direct advance: {e:?}"))?;
    let cpu_s = cpu_start.elapsed().as_secs_f64();
    let cpu = cpu.into_state();
    let comparison: serde_json::Map<String, Value> = fields(&state)
        .into_iter()
        .zip(fields(&cpu))
        .map(|((name, a), (_, b))| (name.to_string(), diff(&a, &b)))
        .collect();
    let passed = comparison.values().all(|v| v["passed"] == true)
        && state.completed_steps == steps
        && cpu.completed_steps == steps;
    let max = comparison
        .values()
        .filter_map(|v| v["max_absolute"].as_f64())
        .fold(0., f64::max);
    println!(
        "packed_cpml={}: {steps} steps, GPU vs CPU Direct max {max:e}, bitwise {passed}, GPU {:.2} us/step",
        config.packed_cpml,
        out.propagation_gpu_s / steps as f64 * 1e6
    );
    Ok(
        json!({"packed_cpml": config.packed_cpml, "passed": passed, "steps": steps,
        "max_absolute": max, "gpu_vs_cpu_direct": comparison,
        "kernel_load_route": kernel_load_route,
        "gpu_preparation_s": prepare_s, "gpu_propagation_s": out.propagation_gpu_s,
        "gpu_propagation_wall_s": out.propagation_wall_s, "cpu_s": cpu_s}),
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if !(5..=6).contains(&args.len()) {
        return Err(
            "usage: direct_scene_bitwise PTX REQUEST.json OUTPUT.json STEPS [DEVICE]".into(),
        );
    }
    let output = Path::new(&args[3]);
    if output.exists() {
        return Err("output exists".into());
    }
    let ptx = fs::read_to_string(&args[1])?;
    let request: Value = serde_json::from_str(&fs::read_to_string(&args[2])?)?;
    let device: i32 = args.get(5).map_or(Ok(0), |s| s.parse())?;
    let scene = &request["scene"];
    let candidate = request
        .get("candidate")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(
            || json!({"id": "initial", "conductor_ids": scene["initial_conductor_ids"]}),
        );
    let plan = ScenePlan::from_request(scene, Some(&candidate), &request["settings"])?;
    let prepared = plan.prepare_forward(0)?;
    if prepared.dispersive.is_some() {
        return Err("this legacy parity diagnostic does not support dispersive materials".into());
    }
    let config = prepared.config();
    let steps = args[4].parse::<usize>()?.min(config.pulse.len());
    let l = &config.layout;
    let (kind, edges, zero) = match config.port {
        Port::RankOne { indices, .. } => ("rank_one", indices.len(), 0),
        Port::Uniform {
            indices,
            zero_indices,
            ..
        } => ("uniform", indices.len(), zero_indices.len()),
        Port::Distributed { indices, .. } => ("distributed", indices.len(), 0),
    };
    let summary = json!({"electric_unknowns": l.count(true), "magnetic_unknowns": l.count(false),
        "port_kind": kind, "port_edges": edges, "zero_edges": zero,
        "copper_edges": config.copper.map_or(0, |c| c.indices.len()),
        "observers": config.observer.map_or(0, |o| o.magnetic.len()),
        "surface_samples": config.surface.map_or(0, |s| s.indices.len()),
        "frequencies": config.frequencies.len(), "prepared_packed_cpml": config.packed_cpml});
    println!("{summary}");
    let mut cases = Vec::new();
    for packed in [config.packed_cpml, !config.packed_cpml] {
        let mut variant = config;
        variant.packed_cpml = packed;
        cases.push(run(variant, &ptx, device, steps)?);
    }
    let passed = cases.iter().all(|c| c["passed"] == true);
    let result = json!({"schema": "metaclaw.harp-direct-scene-bitwise/1", "passed": passed,
        "request": args[2], "ptx": args[1], "native_device_index": device, "case": summary,
        "cases": cases, "scope": "GPU Direct versus CPU Direct arithmetic parity on one prepared forward; not physical qualification"});
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    f.write_all(&serde_json::to_vec_pretty(&result)?)?;
    f.sync_all()?;
    if !passed {
        return Err("GPU Direct differs from CPU Direct".into());
    }
    Ok(())
}
