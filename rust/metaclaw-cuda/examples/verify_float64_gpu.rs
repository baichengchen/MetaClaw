//! Explicit native diagnostic against retained original CPU and CUDA arrays.
#[path = "../../metaclaw-harp/tests/support/float64_fixture.rs"]
mod support;
use metaclaw_cuda::float64::{CudaNative, Mode};
use metaclaw_harp::{
    float64::{executor::State, hybrid::Plan},
    observe::Complex64,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path, time::Instant};
fn compare(
    s: &State,
    z: &[f64],
    expected: &Value,
    errors: &mut BTreeMap<String, f64>,
) -> Result<(), String> {
    let flatten = |v: &[Complex64]| v.iter().flat_map(|x| [x.re, x.im]).collect::<Vec<_>>();
    let mut arrays = vec![
        ("e", s.e.clone()),
        ("h", s.h.clone()),
        ("he", s.he.clone()),
        ("hh", s.hh.clone()),
        ("port", s.port.to_vec()),
        ("dft", flatten(&s.port_dft)),
        ("history", s.history.iter().flatten().copied().collect()),
        ("obs_dft", flatten(&s.observer_dft)),
        (
            "obs_samples",
            s.observer_samples.iter().map(|&x| x as f64).collect(),
        ),
    ];
    if !z.is_empty() {
        arrays.push(("reduced_state", z.to_vec()));
    }
    for (name, actual) in arrays {
        let reference = support::values(&expected[name]);
        if actual.len() != reference.len() {
            return Err(format!("{name} shape"));
        }
        let scale = reference
            .iter()
            .map(|x| x.abs())
            .fold(0f64, f64::max)
            .max(1e-300);
        let error = actual
            .iter()
            .zip(&reference)
            .map(|(x, y)| (x - y).abs() / scale)
            .fold(0f64, f64::max);
        if actual.iter().any(|v| !v.is_finite()) || !error.is_finite() || error > 2e-13 {
            return Err(format!("{name} scaled error {error}"));
        }
        errors
            .entry(name.into())
            .and_modify(|e| *e = e.max(error))
            .or_insert(error);
    }
    Ok(())
}
fn run(f: &support::Fixture, ptx: &str, out: &Path) -> Result<Value, String> {
    let mut rows = vec![];
    for case in f.raw["cases"].as_array().ok_or("cases")? {
        let mode = case["mode"].as_str().ok_or("mode")?;
        let config = f.config(mode != "direct");
        let plan = if mode != "direct" {
            Some(Plan::prepare(config, &f.local, &f.loss).map_err(|e| format!("{e:?}"))?)
        } else {
            None
        };
        let maps = if mode == "hybrid_response" {
            Some(
                plan.as_ref()
                    .unwrap()
                    .project(&f.basis, f.raw["rank"].as_u64().unwrap() as usize)
                    .map_err(|e| format!("{e:?}"))?,
            )
        } else {
            None
        };
        let m = match (&plan, &maps) {
            (None, _) => Mode::Direct(&config),
            (Some(p), None) => Mode::Hybrid(p),
            (Some(p), Some(m)) => Mode::LocalResponse(p, m),
        };
        let start = Instant::now();
        let mut d = CudaNative::new(m, ptx, 0, 64 * 1024 * 1024).map_err(|e| format!("{e:?}"))?;
        let result: Result<Value, String> = (|| {
            let mut native_errors = BTreeMap::new();
            let mut cpu_errors = BTreeMap::new();
            let cpu = f.raw["original_cpu_cases"]
                .as_array()
                .and_then(|v| v.iter().find(|v| v["mode"] == mode));
            let mut raw = vec![];
            for (step, expected) in case["expected"]
                .as_array()
                .ok_or("expected")?
                .iter()
                .enumerate()
            {
                d.advance(1, || false).map_err(|e| format!("{e:?}"))?;
                let state = d.diagnostic_state().map_err(|e| format!("{e:?}"))?;
                let z = d.reduced_state().map_err(|e| format!("{e:?}"))?;
                compare(&state, &z, expected, &mut native_errors)?;
                if let Some(cpu) = cpu {
                    compare(&state, &z, &cpu["expected"][step], &mut cpu_errors)?;
                }
                raw.push(json!({"e":state.e,"h":state.h,"he":state.he,"hh":state.hh,"port":state.port,"port_dft":state.port_dft.iter().map(|v|[v.re,v.im]).collect::<Vec<_>>(),"history":state.history,"observer_dft":state.observer_dft.iter().map(|v|[v.re,v.im]).collect::<Vec<_>>(),"observer_samples":state.observer_samples,"z":z,"steps":state.completed_steps}));
            }
            let saved = d.diagnostic_state().map_err(|e| format!("{e:?}"))?;
            let z = d.reduced_state().map_err(|e| format!("{e:?}"))?;
            d.reset().map_err(|e| format!("{e:?}"))?;
            d.advance(12, || false).map_err(|e| format!("{e:?}"))?;
            if saved != d.diagnostic_state().map_err(|e| format!("{e:?}"))?
                || z != d.reduced_state().map_err(|e| format!("{e:?}"))?
            {
                return Err("fresh reset mismatch".into());
            }
            d.reset().map_err(|e| format!("{e:?}"))?;
            let mut calls = 0;
            if d.advance(12, || {
                calls += 1;
                calls > 3
            })
            .map_err(|e| format!("{e:?}"))?
                != 3
            {
                return Err("cancel count".into());
            }
            d.reset().map_err(|e| format!("{e:?}"))?;
            d.advance(12, || false).map_err(|e| format!("{e:?}"))?;
            if saved != d.diagnostic_state().map_err(|e| format!("{e:?}"))?
                || z != d.reduced_state().map_err(|e| format!("{e:?}"))?
            {
                return Err("recovery mismatch".into());
            }
            let outputs = d.outputs().map_err(|e| format!("{e:?}"))?;
            if outputs.solve_counter != 3 {
                return Err("fresh counter".into());
            }
            std::fs::write(
                out.join(format!("{mode}-raw.json")),
                serde_json::to_vec(&raw).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            Ok(
                json!({"mode":mode,"original_cuda_scaled_errors":native_errors,"original_cpu_scaled_errors":cpu_errors,"allocated_bytes":d.allocated_bytes(),"steps":39,"fresh_counter":outputs.solve_counter,"reset_bitwise":true,"cancel_steps":3,"recovery_bitwise":true,"final_recovery_propagation_wall_s":outputs.propagation_wall_s,"final_recovery_propagation_gpu_s":outputs.propagation_gpu_s}),
            )
        })();
        let close = d.close().map_err(|e| format!("{e:?}"));
        std::fs::write(out.join(format!("{mode}-CLOSE.json")),serde_json::to_vec_pretty(&json!({"closed":close.is_ok(),"error":close.as_ref().err(),"result_error":result.as_ref().err()})).unwrap()).map_err(|e|e.to_string())?;
        close?;
        let mut row = result?;
        row["diagnostic_elapsed_s"] = json!(start.elapsed().as_secs_f64());
        row["explicit_close"] = json!(true);
        rows.push(row);
    }
    Ok(
        json!({"status":"passed","rows":rows,"rust_steps":117,"original_cuda_steps":36,"tolerance":2e-13,"scope":"source FP64 CUDA parity, dense CPML/rank-one PEC, exterior field observers; no physical/installed/performance qualification"}),
    )
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 4 {
        return Err("usage: verify_float64_gpu FIXTURE PTX NEW_OUTPUT".into());
    }
    let out = Path::new(&a[3]);
    std::fs::create_dir(out)?;
    let f = support::Fixture::parse(&std::fs::read_to_string(&a[1])?);
    if f.raw["schema"] != "metaclaw.harp.fp64-cuda-oracle/1"
        || f.layout.count(true) + f.layout.count(false) > 10000
    {
        return Err("bounded original CUDA fixture required".into());
    }
    match run(&f, &std::fs::read_to_string(&a[2])?, out) {
        Ok(r) => {
            std::fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&r)?)?;
            println!("{}", serde_json::to_string(&r)?);
            Ok(())
        }
        Err(e) => {
            std::fs::write(
                out.join("FAILURE.json"),
                serde_json::to_vec_pretty(&json!({"error":e}))?,
            )?;
            Err(e.into())
        }
    }
}
