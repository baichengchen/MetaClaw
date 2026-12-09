//! HARP-034 timing aid: GPU Direct propagation time per step on one prepared
//! scene request, for the compact and dense CPML history layouts, alternated
//! over several rounds so clock ramp and other GPU load affect both alike.
//!
//! Usage: direct_scene_bench PTX REQUEST.json STEPS ROUNDS [DEVICE [LAYOUT]]
//! LAYOUT is `both` (default), `packed` or `dense`.
//!
//! Timing only; parity is `direct_scene_bitwise`. No physical claim.
use metaclaw_cuda::harp::CudaDirect;
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};
use std::{error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if !(5..=7).contains(&args.len()) {
        return Err(
            "usage: direct_scene_bench PTX REQUEST.json STEPS ROUNDS [DEVICE [LAYOUT]]".into(),
        );
    }
    let ptx = fs::read_to_string(&args[1])?;
    let request: Value = serde_json::from_str(&fs::read_to_string(&args[2])?)?;
    let rounds: usize = args[4].parse()?;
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
        return Err("this legacy timing diagnostic does not support dispersive materials".into());
    }
    let config = prepared.config();
    let steps = args[3].parse::<usize>()?.min(config.pulse.len());
    let mut engines = Vec::new();
    let layouts: &[bool] = match args.get(6).map_or("both", String::as_str) {
        "both" => &[true, false],
        "packed" => &[true],
        "dense" => &[false],
        _ => return Err("LAYOUT must be both, packed or dense".into()),
    };
    for &packed in layouts {
        let mut variant = config;
        variant.packed_cpml = packed;
        engines.push((packed, CudaDirect::new(variant, &ptx, device)?));
    }
    let mut samples = vec![Vec::new(); engines.len()];
    for _ in 0..rounds {
        for (k, (_, engine)) in engines.iter_mut().enumerate() {
            engine.reset()?;
            let mut done = 0;
            while done < steps {
                let n = (steps - done).min(256);
                engine.advance(n)?;
                done += n;
            }
            let out = engine.outputs()?;
            samples[k].push(out.propagation_gpu_s / steps as f64 * 1e6);
        }
    }
    for ((packed, engine), mut s) in engines.into_iter().zip(samples) {
        engine.verify_finite()?;
        engine.close()?;
        s.sort_by(f64::total_cmp);
        println!(
            "packed_cpml={packed}: {steps} steps x {rounds}, GPU us/step median {:.3} min {:.3} max {:.3}",
            s[s.len() / 2],
            s[0],
            s[s.len() - 1]
        );
    }
    Ok(())
}
