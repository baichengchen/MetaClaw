//! Actual resident GPU setup/Direct graph against CPU preparation and Direct.
//! Usage: scene_setup_worker_check PTX SETUP_PTX REQUEST OUTPUT STEPS [DEVICE]
//!
//! Deterministic nonzero initial fields exercise the coefficients and CPML even
//! before a Gaussian pulse arrives. Checks full state, compact outputs, fresh
//! reset/repeat and a resident material-loss update. Arithmetic parity only.
use metaclaw_cuda::harp::{CudaDirect, Outputs};
use metaclaw_harp::{
    direct::{Config, Direct, Endpoints, State, Threads},
    observe::Complex64,
    scene::{PreparedScene, SceneDeviceForward, ScenePlan},
};
use serde_json::{Map, Value, json};
use std::{error::Error, fs, io::Write, path::Path, time::Instant};

fn diff<T>(a: &[T], b: &[T], bits: impl Fn(&T) -> u64, wide: impl Fn(&T) -> f64) -> Value {
    let mut mismatches = 0usize;
    let mut first = None;
    let mut max_absolute = 0f64;
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        if bits(a) != bits(b) {
            mismatches += 1;
            first.get_or_insert(i);
        }
        max_absolute = max_absolute.max((wide(a) - wide(b)).abs());
    }
    let passed = a.len() == b.len() && mismatches == 0;
    json!({"passed":passed,"bitwise":passed,"count":a.len(),"candidate_count":b.len(),
        "mismatches":mismatches,"first_mismatch":first,"max_absolute":max_absolute})
}
fn diff32(a: &[f32], b: &[f32]) -> Value {
    diff(a, b, |v| u64::from(v.to_bits()), |v| f64::from(*v))
}
fn diff64(a: &[f64], b: &[f64]) -> Value {
    diff(a, b, |v| v.to_bits(), |v| *v)
}
fn diff_samples(a: &[u64], b: &[u64]) -> Value {
    // Integer sample counts compare as integers; no f64 widening can hide bits.
    json!({"passed":a==b,"bitwise":a==b,"count":a.len(),"candidate_count":b.len()})
}
fn flat_complex(v: &[Complex64]) -> Vec<f64> {
    v.iter().flat_map(|z| [z.re, z.im]).collect()
}
fn flat_history(v: &[[f64; 3]]) -> Vec<f64> {
    v.iter().flatten().copied().collect()
}
fn clock(a: usize, b: usize) -> Value {
    json!({"passed":a==b,"actual":a,"expected":b})
}
fn states(a: &State, b: &State) -> Map<String, Value> {
    let mut out = Map::new();
    for (name, x, y) in [
        ("e", &a.e, &b.e),
        ("h", &a.h, &b.h),
        ("he", &a.he, &b.he),
        ("hh", &a.hh, &b.hh),
    ] {
        out.insert(name.into(), diff32(x, y));
    }
    out.insert("copper".into(), diff64(&a.copper, &b.copper));
    out.insert("port".into(), diff64(&a.port, &b.port));
    for (name, x, y) in [
        ("port_dft", &a.port_dft, &b.port_dft),
        ("observer_dft", &a.observer_dft, &b.observer_dft),
        ("surface_dft", &a.surface_dft, &b.surface_dft),
    ] {
        out.insert(name.into(), diff64(&flat_complex(x), &flat_complex(y)));
    }
    out.insert(
        "observer_samples".into(),
        diff_samples(&a.observer_samples, &b.observer_samples),
    );
    out.insert(
        "history".into(),
        diff64(&flat_history(&a.history), &flat_history(&b.history)),
    );
    out.insert(
        "completed_steps".into(),
        clock(a.completed_steps, b.completed_steps),
    );
    out
}
fn outputs(a: &Outputs, b: &State, endpoints: &Endpoints) -> Map<String, Value> {
    let mut out = Map::new();
    out.insert("port".into(), diff64(&a.port, &b.port));
    out.insert("copper_state".into(), diff64(&a.copper_state, &b.copper));
    for (name, x, y) in [
        ("port_dft", &a.port_dft, &b.port_dft),
        ("observer_dft", &a.observer_dft, &b.observer_dft),
        ("surface_dft", &a.surface_dft, &b.surface_dft),
    ] {
        out.insert(name.into(), diff64(&flat_complex(x), &flat_complex(y)));
    }
    out.insert(
        "observer_samples".into(),
        diff_samples(&a.observer_samples, &b.observer_samples),
    );
    out.insert(
        "history".into(),
        diff64(&flat_history(&a.history), &flat_history(&b.history)),
    );
    out.insert(
        "copper_electric_endpoint".into(),
        diff64(&a.copper_electric_endpoint, &endpoints.copper),
    );
    out.insert(
        "port_electric_endpoint".into(),
        diff64(&a.port_electric_endpoint, &endpoints.port),
    );
    out.insert(
        "zero_electric_endpoint".into(),
        diff64(&a.zero_electric_endpoint, &endpoints.zero),
    );
    out.insert(
        "completed_steps".into(),
        clock(a.completed_steps, b.completed_steps),
    );
    out
}
fn passed(checks: &Map<String, Value>) -> bool {
    checks.values().all(|v| v["passed"] == true)
}
fn zero(s: &State) -> bool {
    [&s.e, &s.h, &s.he, &s.hh]
        .into_iter()
        .all(|v| v.iter().all(|x| x.to_bits() == 0))
        && [&s.copper[..], &s.port[..]]
            .into_iter()
            .all(|v| v.iter().all(|x| x.to_bits() == 0))
        && [&s.port_dft, &s.observer_dft, &s.surface_dft]
            .into_iter()
            .all(|v| v.iter().all(|z| z.re.to_bits() == 0 && z.im.to_bits() == 0))
        && s.history.iter().flatten().all(|x| x.to_bits() == 0)
        && s.observer_samples.iter().all(|&n| n == 0)
        && s.completed_steps == 0
}

struct Seed {
    e: Vec<f32>,
    h: Vec<f32>,
    he: Vec<f32>,
    hh: Vec<f32>,
}
impl Seed {
    fn new(p: &PreparedScene) -> Self {
        let ne = p.mesh.layout.count(true);
        let nh = p.mesh.layout.count(false);
        Self {
            e: (0..ne)
                .map(|i| {
                    if p.mesh.pec[i] != 0 {
                        0.
                    } else {
                        ((i % 31) as f32 - 15.) * 1e-4
                    }
                })
                .collect(),
            h: (0..nh).map(|i| ((i % 29) as f32 - 14.) * 8e-5).collect(),
            he: vec![0.; 2 * ne],
            hh: vec![0.; 2 * nh],
        }
    }
    fn gpu(&self, gpu: &mut CudaDirect) -> Result<(), Box<dyn Error>> {
        gpu.initialize_fields(&self.e, &self.h, &self.he, &self.hh, &[])?;
        Ok(())
    }
}
fn cpu(
    config: Config<'_>,
    seed: &Seed,
    steps: usize,
) -> Result<(State, Endpoints), Box<dyn Error>> {
    let mut cpu =
        Direct::with_threads(config, Threads::Auto).map_err(|e| format!("CPU admission {e:?}"))?;
    cpu.initialize_fields(&seed.e, &seed.h, &seed.he, &seed.hh, &[])
        .map_err(|e| format!("CPU seed {e:?}"))?;
    cpu.advance(steps)
        .map_err(|e| format!("CPU advance {e:?}"))?;
    let endpoints = cpu.endpoints();
    Ok((cpu.into_state(), endpoints))
}
fn advance(gpu: &mut CudaDirect, steps: usize) -> Result<(), Box<dyn Error>> {
    let mut done = 0;
    for block in [1usize, 37, 256, 300].into_iter().cycle() {
        if done == steps {
            break;
        }
        let count = block.min(steps - done);
        gpu.advance(count)?;
        done += count;
    }
    Ok(())
}

fn next_forward(
    plan: &ScenePlan,
    request: &Value,
) -> Result<(PreparedScene, SceneDeviceForward, &'static str), Box<dyn Error>> {
    if plan.forward_count() > 1 {
        return Ok((
            plan.prepare_forward(1)?,
            plan.prepare_device_forward(1)?
                .ok_or("loss forward needs host preparation")?,
            "frequency_loss_forward_1",
        ));
    }
    // A nondispersive case still exercises a genuine resident material change.
    let mut changed = request.clone();
    let id = changed["scene"]["dielectrics"][0]["material_id"]
        .as_str()
        .ok_or("resident loss test needs a dielectric")?
        .to_owned();
    let material = changed["scene"]["materials"]
        .as_array_mut()
        .ok_or("materials")?
        .iter_mut()
        .find(|m| m["id"] == id)
        .ok_or("dielectric material")?;
    let old = material["loss"]["sigma_s_m"].as_f64().unwrap_or(0.);
    let sigma = if old < 1e8 - 0.125 {
        old + 0.125
    } else {
        old / 2.
    };
    material["loss"] = json!({"kind":"conductivity","sigma_s_m":sigma});
    let changed = ScenePlan::from_request(
        &changed["scene"],
        changed.get("candidate"),
        &changed["settings"],
    )?;
    Ok((
        changed.prepare_forward(0)?,
        changed
            .prepare_device_forward(0)?
            .ok_or("changed loss needs host preparation")?,
        "explicit_dielectric_sigma_change",
    ))
}

fn check(
    gpu: &mut CudaDirect,
    prepared: &PreparedScene,
    plan: &ScenePlan,
    request: &Value,
    steps: usize,
) -> Result<Value, Box<dyn Error>> {
    let seed = Seed::new(prepared);
    let t = Instant::now();
    let (reference, endpoints) = cpu(prepared.config(), &seed, steps)?;
    let cpu_s = t.elapsed().as_secs_f64();
    seed.gpu(gpu)?;
    advance(gpu, steps)?;
    gpu.verify_finite()?;
    let first = gpu.diagnostic_state()?;
    let first_outputs = gpu.outputs()?;
    let first_states = states(&first, &reference);
    let first_compact = outputs(&first_outputs, &reference, &endpoints);
    drop(reference);
    drop(endpoints);
    let first_counter = first_outputs.solve_counter;
    let first_timing = json!({"propagation_gpu_s":first_outputs.propagation_gpu_s,"propagation_wall_s":first_outputs.propagation_wall_s});
    drop(first_outputs);

    gpu.reset()?;
    let zeroed = gpu.diagnostic_state()?;
    let reset_zero = zero(&zeroed);
    drop(zeroed);
    seed.gpu(gpu)?;
    gpu.advance(steps)?;
    gpu.verify_finite()?;
    let repeated = gpu.diagnostic_state()?;
    let repeat = states(&repeated, &first);
    let second_counter = gpu.outputs()?.solve_counter;
    drop(first);
    drop(repeated);

    let (updated, compact, update_kind) = next_forward(plan, request)?;
    let changed_loss = prepared
        .ca
        .iter()
        .zip(&updated.ca)
        .any(|(a, b)| a.to_bits() != b.to_bits())
        || prepared
            .cb
            .iter()
            .zip(&updated.cb)
            .any(|(a, b)| a.to_bits() != b.to_bits());
    let allocated_before = gpu.allocated_bytes();
    let expected_phase_reuse = prepared.frequencies.len() == updated.frequencies.len()
        && prepared
            .frequencies
            .iter()
            .zip(&updated.frequencies)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let t = Instant::now();
    gpu.update_device(&compact)?;
    let resident_update_s = t.elapsed().as_secs_f64();
    let phase_tables_reused = gpu.preparation_timings()["phase_tables_reused_on_last_update"]
        .as_bool()
        .ok_or("phase reuse receipt missing")?;
    let allocated_after = gpu.allocated_bytes();
    let zeroed = gpu.diagnostic_state()?;
    let update_zero = zero(&zeroed);
    drop(zeroed);
    let (reference, endpoints) = cpu(updated.config(), &seed, steps)?;
    seed.gpu(gpu)?;
    advance(gpu, steps)?;
    gpu.verify_finite()?;
    let rebound = gpu.diagnostic_state()?;
    let rebound_outputs = gpu.outputs()?;
    let rebound_states = states(&rebound, &reference);
    let rebound_compact = outputs(&rebound_outputs, &reference, &endpoints);
    let third_counter = rebound_outputs.solve_counter;
    let all_passed = passed(&first_states)
        && passed(&first_compact)
        && passed(&repeat)
        && passed(&rebound_states)
        && passed(&rebound_compact)
        && reset_zero
        && update_zero
        && changed_loss
        && phase_tables_reused == expected_phase_reuse
        && allocated_before == allocated_after
        && first_counter == 1
        && second_counter == 2
        && third_counter == 1;
    Ok(json!({"passed":all_passed,"packed_cpml":true,"steps":steps,
        "initial_fields":"deterministic nonzero E/H, PEC E zero, histories zero",
        "gpu_setup_vs_cpu_prepared_direct":first_states,"compact_outputs":first_compact,
        "reset_all_positive_zero_bits":reset_zero,"reset_repeat":repeat,
        "resident_update":{"kind":update_kind,"changed_loss_coefficients":changed_loss,
            "phase_tables_reused":phase_tables_reused,"expected_phase_reuse":expected_phase_reuse,
            "state_zero_after_update":update_zero,"allocation_bytes":[allocated_before,allocated_after],
            "wall_s":resident_update_s,"full_state":rebound_states,"compact_outputs":rebound_compact},
        "solve_counters":[first_counter,second_counter,third_counter],"cpu_first_s":cpu_s,
        "first_gpu":first_timing,"setup_timings":gpu.setup_timings()}))
}

fn write(path: &Path, result: &Value) -> Result<(), Box<dyn Error>> {
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    file.write_all(&serde_json::to_vec_pretty(result)?)?;
    file.sync_all()?;
    Ok(())
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if !(6..=7).contains(&args.len()) {
        return Err(
            "usage: scene_setup_worker_check PTX SETUP_PTX REQUEST OUTPUT STEPS [DEVICE]".into(),
        );
    }
    let output = Path::new(&args[4]);
    if output.exists() {
        return Err("output exists".into());
    }
    let fields = fs::read_to_string(&args[1])?;
    let setup = fs::read(&args[2])?;
    let request: Value = serde_json::from_slice(&fs::read(&args[3])?)?;
    let device = args.get(6).map_or(Ok(0), |s| s.parse::<i32>())?;
    let plan = ScenePlan::from_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )?;
    let prepared = plan.prepare_forward(0)?;
    let compact = plan
        .prepare_device_forward(0)?
        .ok_or("scene needs host preparation; this check requires the GPU setup route")?;
    let steps = args[5].parse::<usize>()?.min(prepared.pulse.len());
    if steps == 0 {
        return Err("positive step count required".into());
    }
    let t = Instant::now();
    let mut gpu = CudaDirect::from_device_forward(&compact, &fields, &setup, device, None)?;
    let preparation_s = t.elapsed().as_secs_f64();
    let work = check(&mut gpu, &prepared, &plan, &request, steps);
    // Explicit close runs even after a propagation, comparison or update error.
    let close = gpu.close();
    let mut result = match work {
        Ok(result) => result,
        Err(error) => json!({"passed":false,"error":error.to_string()}),
    };
    result["schema"] = json!("metaclaw.harp-scene-gpu-setup-worker-check/1");
    result["request"] = json!(args[3]);
    result["native_device_index"] = json!(device);
    result["gpu_constructor_s"] = json!(preparation_s);
    result["explicit_close_verified"] = json!(close.is_ok());
    if let Err(error) = close {
        result["passed"] = json!(false);
        result["close_error"] = json!(error.to_string());
    }
    result["scope"] = json!(
        "GPU-assembled resident Direct versus CPU-prepared Direct, full bitwise arithmetic, reset and resident loss update; no physical qualification"
    );
    write(output, &result)?;
    println!(
        "{}",
        json!({"passed":result["passed"],"output":args[4],"steps":steps})
    );
    if result["passed"] != true {
        return Err("GPU setup worker check failed; retained output has details".into());
    }
    Ok(())
}
