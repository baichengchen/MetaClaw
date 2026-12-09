//! Small original-native fixture versus complete Rust GPU Direct trajectory.
use metaclaw_cuda::harp::CudaDirect;
use metaclaw_harp::{
    Layout, YeeCoefficients,
    direct::{Config, Copper, Direct, ModalReduction, Observer, Port, State, SurfaceMonitor},
};
use serde_json::{Value, json};
use std::{error::Error, fs, io::Write};

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn f32s(v: &Value) -> Vec<f32> {
    f64s(v).into_iter().map(|x| x as f32).collect()
}
fn ids(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}
fn bools(v: &Value) -> Vec<bool> {
    ids(v).iter().map(|x| *x != 0).collect()
}
fn diff(a: &[f64], b: &[f64]) -> Value {
    assert_eq!(a.len(), b.len());
    let max = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let energy = b.iter().map(|x| x * x).sum::<f64>();
    let nrmse =
        (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / energy.max(1e-300)).sqrt();
    json!({"max_absolute":max,"nrmse":nrmse,"count":a.len(),"passed":max<=1e-6 || nrmse<=1e-6})
}
fn flat(s: &State) -> Vec<(&'static str, Vec<f64>)> {
    let c = |v: &[metaclaw_harp::observe::Complex64]| v.iter().flat_map(|z| [z.re, z.im]).collect();
    vec![
        ("e", s.e.iter().map(|x| f64::from(*x)).collect()),
        ("h", s.h.iter().map(|x| f64::from(*x)).collect()),
        ("he", s.he.iter().map(|x| f64::from(*x)).collect()),
        ("hh", s.hh.iter().map(|x| f64::from(*x)).collect()),
        ("skin_state", s.copper.clone()),
        ("port", s.port.to_vec()),
        ("dft", c(&s.port_dft)),
        ("obs_dft", c(&s.observer_dft)),
        ("mon_dft", c(&s.surface_dft)),
        ("history", s.history.iter().flatten().copied().collect()),
    ]
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 && args.len() != 5 {
        return Err("usage: harp_direct_check PTX FIXTURE OUTPUT [ORIGINAL_CUDA_RESULT]".into());
    }
    if std::path::Path::new(&args[3]).exists() {
        return Err("output exists".into());
    }
    let ptx = fs::read_to_string(&args[1])?;
    let v: Value = serde_json::from_str(&fs::read_to_string(&args[2])?)?;
    let a = &v["arrays"];
    let original_cuda: Option<Value> = if args.len() == 5 {
        Some(serde_json::from_str(&fs::read_to_string(&args[4])?)?)
    } else {
        None
    };
    let cells = ids(&v["cells"]);
    let l = Layout::new([cells[0], cells[1], cells[2]]).unwrap();
    let widths = f32s(&a["widths"]);
    let sh = f32s(&a["sh"]);
    let ie = f32s(&a["ie"]);
    let ca = f32s(&a["ca"]);
    let cb = f32s(&a["cb"]);
    let profiles = f32s(&a["profiles"]);
    let pec: Vec<_> = ids(&a["pec"]).iter().map(|x| *x as u8).collect();
    let pids = ids(&a["indices"]);
    let g = f32s(&a["g"]);
    let u = f64s(&v["modal"]["u"]);
    let zero = ids(&v["modal"]["zero_indices"]);
    let pulse = f64s(&a["pulse"]);
    let frequencies = f64s(&a["frequencies"]);
    let ci = ids(&a["skin_indices"]);
    let alpha = f64s(&a["skin_alpha"]);
    let beta = f64s(&a["skin_beta"]);
    let coupling = f64s(&a["skin_coupling"]);
    let oo = ids(&a["obs_offsets"]);
    let oi = ids(&a["obs_indices"]);
    let oc = f64s(&a["obs_coefficients"]);
    let om = bools(&a["obs_magnetic"]);
    let si = ids(&a["mon_indices"]);
    let sm = bools(&a["mon_magnetic"]);
    let ss = f64s(&a["mon_scales"]);
    let initial = &v["initial"];
    let e = f32s(&initial["e"]);
    let h = f32s(&initial["h"]);
    let he = f32s(&initial["he"]);
    let hh = f32s(&initial["hh"]);
    let cu = f64s(&initial["skin_state"]);
    let mut cases = Vec::new();
    for mode in ["rank_one", "uniform"] {
        for packed in [false, true] {
            let config = Config {
                layout: l,
                coefficients: YeeCoefficients {
                    widths: &widths,
                    sh: &sh,
                    ie: &ie,
                    ca: &ca,
                    cb: &cb,
                    profiles: &profiles,
                    pec: &pec,
                },
                dt: v["dt"].as_f64().unwrap(),
                pulse: &pulse,
                frequencies: &frequencies,
                resistance: 50.,
                port: if mode == "rank_one" {
                    Port::RankOne {
                        indices: &pids,
                        g: &g,
                    }
                } else {
                    Port::Uniform {
                        indices: &pids,
                        u: &u,
                        metric: v["modal"]["metric"].as_f64().unwrap(),
                        zero_indices: &zero,
                        reduction: ModalReduction::Cuda256,
                    }
                },
                copper: Some(Copper {
                    indices: &ci,
                    alpha: &alpha,
                    beta: &beta,
                    coupling: &coupling,
                }),
                observer: Some(Observer {
                    offsets: &oo,
                    indices: &oi,
                    coefficients: &oc,
                    magnetic: &om,
                    frequencies: &frequencies,
                }),
                surface: Some(SurfaceMonitor {
                    indices: &si,
                    magnetic: &sm,
                    scales: &ss,
                }),
                packed_cpml: packed,
                lumped_elements: &[],
            };
            let mut cpu = Direct::new(config).unwrap();
            cpu.initialize_fields(&e, &h, &he, &hh, &cu).unwrap();
            cpu.advance(pulse.len()).unwrap();
            let mut gpu = CudaDirect::new(config, &ptx, 0)?;
            gpu.initialize_fields(&e, &h, &he, &hh, &cu)?;
            gpu.advance(2)?;
            gpu.advance(pulse.len() - 2)?;
            let first = gpu.diagnostic_state()?;
            let mut comparisons = serde_json::Map::new();
            for ((name, result), (_, expected)) in flat(&first).iter().zip(flat(cpu.state())) {
                comparisons.insert(name.to_string(), diff(result, &expected));
            }
            let mut native_comparisons = serde_json::Map::new();
            if let Some(native) = &original_cuda {
                let row = &native[if mode == "uniform" && packed {
                    "uniform_packed"
                } else {
                    mode
                }];
                for (name, actual) in flat(&first) {
                    let expected = f64s(&row[name]);
                    if expected.len() == actual.len() {
                        native_comparisons.insert(name.to_string(), diff(&actual, &expected));
                    } else {
                        native_comparisons.insert(name.to_string(),json!({"status":"N/A: original retained history uses different storage layout"}));
                    }
                }
            }
            let raw: serde_json::Map<String, Value> = flat(&first)
                .into_iter()
                .map(|(k, v)| (k.to_string(), json!(v)))
                .collect();
            let out = gpu.outputs()?;
            let count = out.solve_counter;
            let wall = out.propagation_wall_s;
            let gpu_time = out.propagation_gpu_s;
            gpu.reset()?;
            let zeroed = gpu.diagnostic_state()?;
            let zero_pass = flat(&zeroed)
                .iter()
                .all(|(_, x)| x.iter().all(|v| *v == 0.))
                && zeroed.completed_steps == 0;
            gpu.initialize_fields(&e, &h, &he, &hh, &cu)?;
            gpu.advance(pulse.len())?;
            let second = gpu.diagnostic_state()?;
            let repeat = flat(&first)
                .iter()
                .zip(flat(&second))
                .all(|((_, a), (_, b))| a == &b);
            let second_count = gpu.outputs()?.solve_counter;
            let samples = first
                .observer_samples
                .iter()
                .all(|s| *s == pulse.len() as u64);
            gpu.close()?;
            let passed = comparisons.values().all(|v| v["passed"] == true)
                && native_comparisons
                    .values()
                    .all(|v| v.get("passed").is_none_or(|p| p == true))
                && zero_pass
                && repeat
                && samples
                && count == 1
                && second_count == 2;
            cases.push(json!({"mode":mode,"packed_cpml":packed,"passed":passed,"steps":pulse.len(),"comparisons":comparisons,
            "fresh_state_reset":zero_pass,"repeat_exact":repeat,"samples_exact":samples,"solve_counters":[count,second_count],
            "first_propagation_wall_s":wall,"first_cuda_event_s":gpu_time,"explicit_cleanup":true,
            "original_cuda_comparisons":native_comparisons,"raw_state":raw}));
        }
    }
    let passed = cases.iter().all(|c| c["passed"] == true);
    let result = json!({"schema":"metaclaw.rust-gpu-complete-diagnostic/1","passed":passed,"cases":cases,
        "scope":"Small complete Direct arithmetic fixture; no physical antenna qualification or ranked timing"});
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args[3])?;
    f.write_all(&serde_json::to_vec_pretty(&result)?)?;
    f.sync_all()?;
    println!("{}", json!({"passed":passed,"cases":4,"output":args[3]}));
    if !passed {
        return Err("GPU diagnostic mismatch".into());
    }
    Ok(())
}
