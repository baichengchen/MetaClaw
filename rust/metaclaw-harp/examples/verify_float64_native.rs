//! Replay a retained original CPU oracle; never loads its DLL or invokes Python.
#[path = "../tests/support/float64_fixture.rs"]
mod support;
use metaclaw_harp::{
    float64::{
        executor::{Direct, State},
        hybrid::{Hybrid, Plan},
    },
    observe::Complex64,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path, time::Instant};
fn flatten(v: &[Complex64]) -> Vec<f64> {
    v.iter().flat_map(|x| [x.re, x.im]).collect()
}
fn compare(
    s: &State,
    z: &[f64],
    expected: &Value,
    errors: &mut BTreeMap<String, f64>,
) -> Result<(), String> {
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
            return Err(format!("{name}: shape"));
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
        if actual.iter().any(|x| !x.is_finite()) || !error.is_finite() || error > 2e-13 {
            return Err(format!("{name}: native scaled error {error}"));
        }
        errors
            .entry(name.into())
            .and_modify(|e| *e = e.max(error))
            .or_insert(error);
    }
    Ok(())
}
fn run(f: &support::Fixture) -> Result<Value, String> {
    let mut rows = vec![];
    for case in f.raw["cases"].as_array().ok_or("cases")? {
        let mode = case["mode"].as_str().ok_or("mode")?;
        let mut errors = BTreeMap::new();
        let start = Instant::now();
        if mode == "direct" {
            let mut d = Direct::new(f.config(false), 1 << 20).map_err(|e| format!("{e:?}"))?;
            for expected in case["expected"].as_array().ok_or("expected")? {
                d.advance(1, || false).map_err(|e| format!("{e:?}"))?;
                compare(d.state(), &[], expected, &mut errors)?;
            }
            let saved = d.state().clone();
            d.reset();
            d.advance(12, || false).map_err(|e| format!("{e:?}"))?;
            if d.state() != &saved {
                return Err("Direct fresh reset mismatch".into());
            }
            d.reset();
            let mut calls = 0;
            let n = d
                .advance(12, || {
                    calls += 1;
                    calls > 3
                })
                .map_err(|e| format!("{e:?}"))?;
            if n != 3 {
                return Err("Direct cancel count".into());
            }
            d.reset();
            d.advance(12, || false).map_err(|e| format!("{e:?}"))?;
            if d.state() != &saved {
                return Err("Direct recovery".into());
            }
        } else {
            let p =
                Plan::prepare(f.config(true), &f.local, &f.loss).map_err(|e| format!("{e:?}"))?;
            let maps = p
                .project(&f.basis, f.raw["rank"].as_u64().ok_or("rank")? as usize)
                .map_err(|e| format!("{e:?}"))?;
            let mut d = Hybrid::new(&p, (mode == "hybrid_response").then_some(&maps), 1 << 20)
                .map_err(|e| format!("{e:?}"))?;
            for expected in case["expected"].as_array().ok_or("expected")? {
                d.advance(1, || false).map_err(|e| format!("{e:?}"))?;
                compare(d.state(), d.reduced_state(), expected, &mut errors)?;
            }
            let saved = d.state().clone();
            let saved_z = d.reduced_state().to_vec();
            d.reset();
            d.advance(12, || false).map_err(|e| format!("{e:?}"))?;
            if d.state() != &saved || d.reduced_state() != saved_z {
                return Err("local fresh reset mismatch".into());
            }
            d.reset();
            let mut calls = 0;
            let n = d
                .advance(12, || {
                    calls += 1;
                    calls > 3
                })
                .map_err(|e| format!("{e:?}"))?;
            if n != 3 {
                return Err("local cancel count".into());
            }
            d.reset();
            d.advance(12, || false).map_err(|e| format!("{e:?}"))?;
            if d.state() != &saved || d.reduced_state() != saved_z {
                return Err("local recovery".into());
            }
        }
        rows.push(json!({"mode":mode,"scaled_errors":errors,"steps":39,"reset_bitwise":true,"cancel_steps":3,"recovery_bitwise":true,"diagnostic_elapsed_s":start.elapsed().as_secs_f64()}));
    }
    Ok(
        json!({"status":"passed","rows":rows,"native_original_steps":36,"rust_steps":117,"tolerance":2e-13,"new_gpu_calls":0,"physical_qualification":false,"scope":"coefficient-level FP64 original CPU trajectory replay"}),
    )
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 3 {
        return Err("usage: verify_float64_native FIXTURE NEW_OUTPUT".into());
    }
    let out = Path::new(&a[2]);
    std::fs::create_dir(out)?;
    let f = support::Fixture::parse(&std::fs::read_to_string(&a[1])?);
    match run(&f) {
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
