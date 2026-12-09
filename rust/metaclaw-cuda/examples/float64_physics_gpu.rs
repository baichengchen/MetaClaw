//! FP64 GPU Direct physics (surface copper, closed power monitor, uniform
//! mode) versus the FP64 CPU executor on the Python-oracle coupon cases.
//!
//! Usage: float64_physics_gpu PTX NEW_OUTPUT [DEVICE]
//!
//! Inputs are `metaclaw-harp/tests/fixtures/float64_physics/coupon.json`
//! (coefficients, copper, monitors and terminals from the Python float64
//! Evaluator; the CPU executor reproduces that native loop bitwise in
//! `tests/float64_physics.rs`). The GPU owner starts from zero state, so both
//! sides run the same synthetic 160-step drive. Cases:
//! - `rank_one`: rank-one terminal + copper + power monitor (`Mode::Physical`);
//! - `uniform`: uniform mode + copper + power monitor; CPU with the CUDA
//!   256-lane reduction (bitwise target) and with the sequential native sum;
//! - `plain`: the original rank-one `Mode::Direct` graph (regression).
//!
//! Every accepted state and DFT array is compared bitwise. Host-generated
//! phase tables use the canonical CPU clock order on the GPU; the sequential
//! native uniform reduction remains a separately reported diagnostic only.
//! Small arithmetic fixtures only; no physical qualification or timing claim.
use metaclaw_cuda::float64::{CudaNative, Mode};
use metaclaw_harp::{
    Layout,
    float64::{
        Coefficients,
        executor::{
            Config, Copper, Direct, ModalReduction, Physics, State, SurfaceMonitor, Terminal,
            Uniform,
        },
    },
    observe::Complex64,
};
use serde_json::{Map, Value, json};
use std::{error::Error, fs, path::PathBuf};

const STEPS: usize = 160;

/// HARP admission errors are plain enums; carry their debug form.
fn h<T>(r: Result<T, metaclaw_harp::Error>) -> Result<T, Box<dyn Error>> {
    r.map_err(|e| format!("{e:?}").into())
}
fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}
fn ids(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("index") as usize)
        .collect()
}
fn flat(v: &[Complex64]) -> Vec<f64> {
    v.iter().flat_map(|z| [z.re, z.im]).collect()
}

/// Max absolute, max relative to the reference peak, and bitwise flag.
fn diff(a: &[f64], b: &[f64]) -> Value {
    if a.len() != b.len() {
        return json!({"passed": false, "length": [a.len(), b.len()]});
    }
    let max = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max);
    let peak = b.iter().map(|x| x.abs()).fold(0., f64::max);
    let bitwise = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let finite = a.iter().all(|x| x.is_finite());
    json!({"count": a.len(), "max_absolute": max, "max_relative": if peak > 0. { max / peak } else { max },
        "reference_peak": peak, "bitwise": bitwise, "finite": finite})
}

struct Common {
    layout: Layout,
    widths: Vec<f64>,
    sh: Vec<f64>,
    ie: Vec<f64>,
    ca: Vec<f64>,
    cb: Vec<f64>,
    profiles: Vec<f64>,
    pec: Vec<u8>,
}
struct Case {
    raw: Value,
    pulse: Vec<f64>,
    frequencies: Vec<f64>,
    indices: Vec<usize>,
    g: Vec<f64>,
    skin: Vec<usize>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    coupling: Vec<f64>,
    u: Vec<f64>,
    zero: Vec<usize>,
    monitor: (Vec<usize>, Vec<bool>, Vec<f64>),
}
impl Case {
    fn load(raw: &Value) -> Self {
        let get = |k: &str| raw.get(k).map_or(vec![], f64s);
        let m = &raw["monitor"];
        // Synthetic drive: the oracle's 8-step Gaussian onset is negligible
        // from zero state. Exact same samples on both devices.
        let pulse = (0..STEPS)
            .map(|n| {
                let x = (n as f64 - 60.) / 25.;
                (core::f64::consts::TAU * n as f64 / 40.).sin() * (-x * x).exp()
            })
            .collect();
        Self {
            raw: raw.clone(),
            pulse,
            frequencies: f64s(&raw["frequencies"]),
            indices: ids(&raw["indices"]),
            g: get("g"),
            skin: ids(&raw["skin_indices"]),
            alpha: f64s(&raw["skin_alpha"]),
            beta: f64s(&raw["skin_beta"]),
            coupling: f64s(&raw["skin_coupling"]),
            u: get("port_mode_u"),
            zero: raw.get("port_zero_indices").map_or(vec![], ids),
            monitor: (
                ids(&m["indices"]),
                ids(&m["magnetic"]).iter().map(|&x| x != 0).collect(),
                f64s(&m["scales"]),
            ),
        }
    }
    fn config<'a>(&'a self, c: &'a Common, g: &'a [f64]) -> Config<'a> {
        Config {
            layout: c.layout,
            coefficients: Coefficients {
                widths: &c.widths,
                sh: &c.sh,
                ie: &c.ie,
                ca: &c.ca,
                cb: &c.cb,
                profiles: &c.profiles,
                pec: &c.pec,
            },
            dt: self.raw["dt"].as_f64().unwrap(),
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: 50.,
            indices: &self.indices,
            g,
            observer: None,
        }
    }
    fn physics(&self, reduction: ModalReduction) -> Physics<'_> {
        let terminal = if self.u.is_empty() {
            Terminal::RankOne
        } else {
            Terminal::Uniform(Uniform {
                u: &self.u,
                metric: self.raw["port_mode_metric"].as_f64().unwrap(),
                zero_indices: &self.zero,
                reduction,
            })
        };
        Physics {
            lumped_elements: &[],
            terminal,
            copper: Some(Copper {
                indices: &self.skin,
                alpha: &self.alpha,
                beta: &self.beta,
                coupling: &self.coupling,
            }),
            surface: Some(SurfaceMonitor {
                indices: &self.monitor.0,
                magnetic: &self.monitor.1,
                scales: &self.monitor.2,
            }),
        }
    }
}

/// Exact fields/histories/port/copper and all DFT comparisons.
fn compare(
    gpu: &State,
    gpu_copper: &[f64],
    gpu_surface: &[Complex64],
    cpu: &Direct<'_>,
) -> Map<String, Value> {
    let c = cpu.state();
    let mut out = Map::new();
    for (name, a, b) in [
        ("e", gpu.e.clone(), c.e.clone()),
        ("h", gpu.h.clone(), c.h.clone()),
        ("he", gpu.he.clone(), c.he.clone()),
        ("hh", gpu.hh.clone(), c.hh.clone()),
        ("port", gpu.port.to_vec(), c.port.to_vec()),
        (
            "history",
            gpu.history.iter().flatten().copied().collect(),
            c.history.iter().flatten().copied().collect(),
        ),
        (
            "copper_state",
            gpu_copper.to_vec(),
            cpu.copper_state().to_vec(),
        ),
        ("port_dft", flat(&gpu.port_dft), flat(&c.port_dft)),
        ("surface_dft", flat(gpu_surface), flat(cpu.surface_dft())),
    ] {
        out.insert(name.into(), diff(&a, &b));
    }
    out
}

fn exact_passed(m: &Map<String, Value>) -> bool {
    m.values()
        .all(|v| v["finite"] == true && v["bitwise"] == true)
}

type GpuRun = (State, Vec<f64>, Vec<Complex64>, Value);

fn gpu_run(mode: Mode<'_>, ptx: &str, device: i32) -> Result<GpuRun, Box<dyn Error>> {
    let mut d = CudaNative::new(mode, ptx, device, 512 << 20)?;
    let result = (|| -> Result<_, Box<dyn Error>> {
        assert_eq!(d.advance(STEPS, || false)?, STEPS);
        let state = d.diagnostic_state()?;
        let o = d.outputs()?;
        // Fresh reset and repeat must be bitwise.
        d.reset()?;
        assert_eq!(d.advance(STEPS, || false)?, STEPS);
        let again = d.diagnostic_state()?;
        let o2 = d.outputs()?;
        let repeat =
            again == state && o2.copper_state == o.copper_state && o2.surface_dft == o.surface_dft;
        let info = json!({"allocated_bytes": d.allocated_bytes(), "reset_repeat_bitwise": repeat,
            "solve_counter": o2.solve_counter, "propagation_gpu_s_last": o2.propagation_gpu_s});
        Ok((state, o.copper_state, o.surface_dft, info))
    })();
    let close = d.close();
    let out = result?;
    close?;
    Ok(out)
}

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() < 3 || a.len() > 4 {
        return Err("usage: float64_physics_gpu PTX NEW_OUTPUT [DEVICE]".into());
    }
    let ptx = fs::read_to_string(&a[1])?;
    let out = PathBuf::from(&a[2]);
    fs::create_dir(&out)?;
    let device: i32 = a.get(3).map_or(Ok(0), |s| s.parse())?;
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../metaclaw-harp/tests/fixtures/float64_physics/coupon.json");
    let f: Value = serde_json::from_str(&fs::read_to_string(path)?)?;
    if f["schema"] != "metaclaw.harp.fp64-physics-oracle/1" || f["pec_count"] != 0 {
        return Err("float64 physics oracle fixture required".into());
    }
    let cells = ids(&f["cases"]["rank_one"]["layout_cells"]);
    let layout = h(Layout::new([cells[0], cells[1], cells[2]]))?;
    let k = &f["common"];
    let common = Common {
        layout,
        widths: f64s(&k["widths"]),
        sh: f64s(&k["sh"]),
        ie: f64s(&k["ie"]),
        ca: f64s(&k["ca"]),
        cb: f64s(&k["cb"]),
        profiles: f64s(&k["profiles"]),
        pec: vec![0; layout.count(true)],
    };
    let mut rows = Map::new();
    let mut passed = true;
    let rank = Case::load(&f["cases"]["rank_one"]);
    let config = rank.config(&common, &rank.g);
    let physics = rank.physics(ModalReduction::Cuda256);
    let mut cpu = h(Direct::with_physics(config, physics, usize::MAX))?;
    h(cpu.advance(STEPS, || false))?;
    let (gs, gq, gm, info) = gpu_run(Mode::Physical(&config, &physics), &ptx, device)?;
    let m = compare(&gs, &gq, &gm, &cpu);
    let ok = exact_passed(&m) && info["reset_repeat_bitwise"] == true;
    passed &= ok;
    rows.insert(
        "rank_one_copper_monitor".into(),
        json!({"passed": ok, "gpu": info, "gpu_vs_cpu": m}),
    );

    let uniform = Case::load(&f["cases"]["uniform"]);
    let config = uniform.config(&common, &[]);
    let physics = uniform.physics(ModalReduction::Cuda256);
    let mut cpu = h(Direct::with_physics(config, physics, usize::MAX))?;
    h(cpu.advance(STEPS, || false))?;
    let sequential = uniform.physics(ModalReduction::Sequential);
    let mut cpu_seq = h(Direct::with_physics(config, sequential, usize::MAX))?;
    h(cpu_seq.advance(STEPS, || false))?;
    let (gs, gq, gm, info) = gpu_run(Mode::Physical(&config, &physics), &ptx, device)?;
    let m = compare(&gs, &gq, &gm, &cpu);
    let seq = compare(&gs, &gq, &gm, &cpu_seq);
    let ok = exact_passed(&m) && info["reset_repeat_bitwise"] == true;
    passed &= ok;
    rows.insert(
        "uniform_copper_monitor".into(),
        json!({"passed": ok, "gpu": info,
        "gpu_vs_cpu_cuda256": m, "gpu_vs_cpu_sequential_native_sum": seq}),
    );

    // Original rank-one graph without extended physics (regression).
    let config = rank.config(&common, &rank.g);
    let mut cpu = h(Direct::new(config, usize::MAX))?;
    h(cpu.advance(STEPS, || false))?;
    let (gs, gq, gm, info) = gpu_run(Mode::Direct(&config), &ptx, device)?;
    let m = compare(&gs, &gq, &gm, &cpu);
    let ok = exact_passed(&m) && gq.is_empty() && gm.is_empty();
    passed &= ok;
    rows.insert(
        "plain_rank_one_direct".into(),
        json!({"passed": ok, "gpu": info, "gpu_vs_cpu": m}),
    );

    // The distributed terminal is refused on this device route.
    let refused = {
        let d = f["cases"]["distributed"].clone();
        let r = f64s(&d["port_edge_rate"]);
        let dr = f64s(&d["port_edge_drive"]);
        let v = f64s(&d["port_edge_voltage"]);
        let li = ids(&d["port_loop_indices"]);
        let lw = f64s(&d["port_loop_weights"]);
        let case = Case {
            raw: d.clone(),
            pulse: rank.pulse.clone(),
            frequencies: f64s(&d["frequencies"]),
            indices: ids(&d["indices"]),
            g: vec![],
            skin: vec![],
            alpha: vec![],
            beta: vec![],
            coupling: vec![],
            u: vec![],
            zero: vec![],
            monitor: (vec![], vec![], vec![]),
        };
        let config = case.config(&common, &[]);
        let physics = Physics {
            terminal: Terminal::Distributed(metaclaw_harp::float64::executor::Distributed {
                rate: &r,
                drive: &dr,
                voltage: &v,
                loop_indices: &li,
                loop_weights: &lw,
            }),
            copper: None,
            surface: None,
            lumped_elements: &[],
        };
        let cpu_ok = Direct::with_physics(config, physics, usize::MAX).is_ok();
        let gpu = CudaNative::new(Mode::Physical(&config, &physics), &ptx, device, 512 << 20);
        let refused = gpu.is_err();
        if let Ok(d) = gpu {
            d.close()?;
        }
        cpu_ok && refused
    };
    passed &= refused;

    let result = json!({"status": if passed {"passed"} else {"failed"}, "device": device, "steps": STEPS,
        "ne": layout.count(true), "nh": layout.count(false), "acceptance": "all accepted state and DFT arrays bitwise",
        "distributed_terminal_refused_on_gpu": refused, "rows": rows,
        "scope": "FP64 GPU vs FP64 CPU executor on the Python-oracle coupon coefficients; all accepted state and DFT arrays bitwise with CPU-canonical host phase tables; sequential native uniform sum reported separately and not gated; no physical, installed or performance qualification"});
    fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&result)?)?;
    for (name, row) in &rows {
        println!("{name}: passed={}", row["passed"]);
        for (key, cmp) in row.as_object().unwrap() {
            if let Some(map) = cmp.as_object().filter(|_| key.starts_with("gpu_vs")) {
                for (array, d) in map {
                    println!(
                        "  {key:>32} {array:>13}: max_abs={:.3e} max_rel={:.3e} bitwise={}",
                        d["max_absolute"].as_f64().unwrap_or(f64::NAN),
                        d["max_relative"].as_f64().unwrap_or(f64::NAN),
                        d["bitwise"]
                    );
                }
            }
        }
    }
    println!("distributed terminal refused on FP64 GPU: {refused}");
    println!("status: {}", result["status"]);
    if !passed {
        return Err("FP64 GPU physics comparison failed".into());
    }
    Ok(())
}
