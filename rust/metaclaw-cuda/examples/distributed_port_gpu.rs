//! Distributed-edge port (port kind 2) on the Rust GPU Direct graph versus the
//! owned CPU Direct executor and the native transcription fixture.
//!
//! Usage: distributed_port_gpu PTX OUTPUT [DEVICE]
//!
//! Cases (each with packed and dense CPML histories):
//! - `native`: `distributed_native_float32.json` embedded in a complete
//!   configuration with `sh = 0`; per-step port E/state against the fixture
//!   generated from the Python native CPU DLL, and the full state against CPU.
//! - `physical`: prepared Cu/CPML/observer/power-monitor scene with a
//!   2x3-edge distributed port; full state against CPU, fresh reset, exact
//!   repeat, a resident loss-coefficient update and a refused port change.
//! - `regression`: the same scene with its rank-one (kind 0) and modal
//!   uniform (kind 1) ports, confirming the extended descriptor ABI keeps
//!   those graphs bitwise equal to CPU Direct.
//!
//! Small arithmetic fixtures only; no physical antenna qualification or timing.
#[path = "../../metaclaw-harp/tests/support/distributed_scene.rs"]
mod scene;

use metaclaw_cuda::harp::CudaDirect;
use metaclaw_harp::{
    direct::{Config, Direct, ModalReduction, Port, State},
    observe::Complex64,
};
use serde_json::{Value, json};
use std::{error::Error, fs, io::Write, path::PathBuf};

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
        ("observer_dft", flat_complex(&s.observer_dft)),
        ("surface_dft", flat_complex(&s.surface_dft)),
        ("history", s.history.iter().flatten().copied().collect()),
    ]
}

/// Exact comparison record: maximum absolute difference and bitwise flag.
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

fn compare_states(gpu: &State, cpu: &State) -> serde_json::Map<String, Value> {
    fields(gpu)
        .into_iter()
        .zip(fields(cpu))
        .map(|((name, a), (_, b))| (name.to_string(), diff(&a, &b)))
        .collect()
}

fn all_passed(map: &serde_json::Map<String, Value>) -> bool {
    map.values().all(|v| v["passed"] == true)
}

fn max_of(map: &serde_json::Map<String, Value>) -> f64 {
    map.values()
        .filter_map(|v| v["max_absolute"].as_f64())
        .fold(0., f64::max)
}

fn cpu_run(config: Config<'_>, init: Option<(&[f32], &[f32])>, steps: usize) -> State {
    let mut cpu = Direct::new(config).expect("CPU Direct admission");
    if let Some((e, h)) = init {
        let (ne, nh) = (e.len(), h.len());
        cpu.initialize_fields(e, h, &vec![0.; 2 * ne], &vec![0.; 2 * nh], &[])
            .expect("CPU initial state");
    }
    cpu.advance(steps).expect("CPU advance");
    cpu.into_state()
}

fn native_case(ptx: &str, device: i32, packed: bool) -> Result<Value, Box<dyn Error>> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../metaclaw-harp/tests/fixtures/port_models");
    let case = scene::NativeCase::load(&dir, "distributed_native_float32.json");
    let c = case.f32_coefficients();
    let config = case.config(&c, packed);
    let (ne, nh) = (case.layout.count(true), case.layout.count(false));
    let e0: Vec<f32> = case.e0.iter().map(|&x| x as f32).collect();
    let h0: Vec<f32> = case.h0.iter().map(|&x| x as f32).collect();
    let cpu = cpu_run(config, Some((&e0, &h0)), case.steps);
    let mut gpu = CudaDirect::new(config, ptx, device)?;
    gpu.initialize_fields(&e0, &h0, &vec![0.; 2 * ne], &vec![0.; 2 * nh], &[])?;
    let mut fixture_max = 0f64;
    let mut fixture_bitwise = true;
    for k in 0..case.steps {
        gpu.advance(1)?;
        let s = gpu.diagnostic_state()?;
        let (e, port) = case.trajectory(k);
        let actual: Vec<f64> = case
            .port
            .indices
            .iter()
            .map(|&i| f64::from(s.e[i]))
            .collect();
        for d in [diff(&actual, &e), diff(&s.port, &port)] {
            fixture_max = fixture_max.max(d["max_absolute"].as_f64().unwrap_or(f64::INFINITY));
            fixture_bitwise &= d["bitwise"] == true;
        }
    }
    let state = gpu.diagnostic_state()?;
    let mut fixture = serde_json::Map::new();
    fixture.insert(
        "port_edge_e_and_state_per_step".into(),
        json!({"steps": case.steps, "max_absolute": fixture_max, "bitwise": fixture_bitwise, "passed": fixture_bitwise}),
    );
    fixture.insert(
        "port_dft".into(),
        diff(
            &flat_complex(&state.port_dft),
            &scene::f64s(&case.raw["dft"]),
        ),
    );
    fixture.insert(
        "history".into(),
        diff(
            &state.history.iter().flatten().copied().collect::<Vec<_>>(),
            &scene::f64s(&case.raw["history"]),
        ),
    );
    let against_cpu = compare_states(&state, &cpu);
    gpu.verify_finite()?;
    gpu.close()?;
    let passed = all_passed(&fixture) && all_passed(&against_cpu);
    println!(
        "native packed_cpml={packed}: GPU vs native fixture max {:e}, GPU vs CPU Direct max {:e}, passed {passed}",
        max_of(&fixture),
        max_of(&against_cpu)
    );
    Ok(
        json!({"case": "native", "packed_cpml": packed, "passed": passed,
        "steps": case.steps, "edges": case.port.indices.len(), "frequencies": case.frequencies.len(),
        "gpu_vs_native_fixture": fixture, "gpu_vs_cpu_direct": against_cpu}),
    )
}

fn physical_case(ptx: &str, device: i32, packed: bool) -> Result<Value, Box<dyn Error>> {
    let steps = 160;
    let (prepared, port) = scene::physical(0.5e-12, steps);
    let config = scene::physical_config(&prepared, &port, packed);
    let cpu = cpu_run(config, None, steps);
    let mut gpu = CudaDirect::new(config, ptx, device)?;
    gpu.advance(37)?;
    gpu.advance(steps - 37)?;
    let first = gpu.diagnostic_state()?;
    let against_cpu = compare_states(&first, &cpu);
    let out = gpu.outputs()?;
    let first_counter = out.solve_counter;
    let samples = first.observer_samples.iter().all(|s| *s == steps as u64);
    // Fresh reset and exact repeat.
    gpu.reset()?;
    let zeroed = gpu.diagnostic_state()?;
    let zero_pass = fields(&zeroed)
        .iter()
        .all(|(_, x)| x.iter().all(|v| *v == 0.))
        && zeroed.completed_steps == 0;
    gpu.advance(steps)?;
    let second = gpu.diagnostic_state()?;
    let repeat = fields(&first)
        .iter()
        .zip(fields(&second))
        .all(|((_, a), (_, b))| a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    let second_counter = gpu.outputs()?.solve_counter;
    // Resident update: a new loss candidate keeps the captured graph.
    let ca: Vec<f32> = prepared.ca.iter().map(|x| x * 0.999_5).collect();
    let mut updated = config;
    updated.coefficients.ca = &ca;
    gpu.update(updated)?;
    gpu.advance(steps)?;
    let rebound = compare_states(&gpu.diagnostic_state()?, &cpu_run(updated, None, steps));
    // A changed port array is a structural difference and must refuse.
    let mut rate = port.rate.clone();
    rate[0] *= 2.;
    let mut changed = config;
    changed.port = Port::Distributed {
        indices: &port.indices,
        rate: &rate,
        drive: &port.drive,
        voltage: &port.voltage,
        loop_indices: &port.loop_indices,
        loop_weights: &port.loop_weights,
    };
    let refused = gpu.update(changed).is_err();
    gpu.verify_finite()?;
    gpu.close()?;
    let passed = all_passed(&against_cpu)
        && all_passed(&rebound)
        && samples
        && zero_pass
        && repeat
        && refused
        && first_counter == 1
        && second_counter == 2;
    println!(
        "physical packed_cpml={packed}: GPU vs CPU Direct max {:e} (rebound max {:e}), |V|={:e}, |I|={:e}, passed {passed}",
        max_of(&against_cpu),
        max_of(&rebound),
        cpu.port[1].abs(),
        cpu.port[2].abs()
    );
    Ok(
        json!({"case": "physical", "packed_cpml": packed, "passed": passed, "steps": steps,
        "edges": port.indices.len(), "loop_h": port.loop_indices.len(),
        "series_edges": port.series_edges, "parallel_lines": port.parallel_lines,
        "copper_states": cpu.copper.len(), "frequencies": prepared.frequencies.len(),
        "gpu_vs_cpu_direct": against_cpu, "resident_update_vs_cpu_direct": rebound,
        "port_change_update_refused": refused, "fresh_state_reset": zero_pass,
        "repeat_exact": repeat, "samples_exact": samples,
        "solve_counters": [first_counter, second_counter],
        "first_propagation_wall_s": out.propagation_wall_s,
        "first_cuda_event_s": out.propagation_gpu_s}),
    )
}

fn regression_case(ptx: &str, device: i32, packed: bool) -> Result<Value, Box<dyn Error>> {
    let steps = 160;
    let (prepared, _) = scene::physical(0.5e-12, steps);
    let mut out = Vec::new();
    for kind in ["rank_one", "uniform"] {
        let mut config = prepared.config_with(packed, ModalReduction::Cuda256);
        if kind == "rank_one" {
            config.port = Port::RankOne {
                indices: &prepared.port.indices,
                g: &prepared.port.g,
            };
        }
        let cpu = cpu_run(config, None, steps);
        let mut gpu = CudaDirect::new(config, ptx, device)?;
        gpu.advance(steps)?;
        let against_cpu = compare_states(&gpu.diagnostic_state()?, &cpu);
        gpu.verify_finite()?;
        gpu.close()?;
        let passed = all_passed(&against_cpu);
        println!(
            "regression {kind} packed_cpml={packed}: GPU vs CPU Direct max {:e}, passed {passed}",
            max_of(&against_cpu)
        );
        out.push(json!({"port": kind, "passed": passed, "gpu_vs_cpu_direct": against_cpu}));
    }
    let passed = out.iter().all(|c| c["passed"] == true);
    Ok(
        json!({"case": "regression", "packed_cpml": packed, "passed": passed, "steps": steps, "ports": out}),
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 && args.len() != 4 {
        return Err("usage: distributed_port_gpu PTX OUTPUT [DEVICE]".into());
    }
    if std::path::Path::new(&args[2]).exists() {
        return Err("output exists".into());
    }
    let ptx = fs::read_to_string(&args[1])?;
    let device = args.get(3).map_or(Ok(0), |d| d.parse())?;
    let mut cases = Vec::new();
    for packed in [false, true] {
        cases.push(native_case(&ptx, device, packed)?);
        cases.push(physical_case(&ptx, device, packed)?);
        cases.push(regression_case(&ptx, device, packed)?);
    }
    let passed = cases.iter().all(|c| c["passed"] == true);
    let result = json!({"schema": "metaclaw.rust-gpu-distributed-port/1", "passed": passed,
        "device": device, "cases": cases,
        "scope": "Distributed-edge port arithmetic on small fixtures; no physical antenna qualification or ranked timing"});
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args[2])?;
    f.write_all(&serde_json::to_vec_pretty(&result)?)?;
    f.sync_all()?;
    println!(
        "{}",
        json!({"passed": passed, "cases": cases.len(), "output": args[2]})
    );
    if !passed {
        return Err("GPU distributed-port mismatch".into());
    }
    Ok(())
}
