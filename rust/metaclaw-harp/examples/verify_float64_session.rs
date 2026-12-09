//! Tiny CPU caller replay using retained original native arrays; no new oracle.
#[path = "../tests/support/float64_fixture.rs"]
mod support;
use metaclaw_harp::{
    float64::{hybrid::Plan, session::Session},
    whole_device::{
        window_arrays,
        window_selection::{self, Origin},
    },
};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
fn flat(v: &Value) -> Vec<f64> {
    if let Some(a) = v.as_array() {
        a.iter().flat_map(flat).collect()
    } else {
        vec![v.as_f64().unwrap()]
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: verify_float64_session RETAINED_NATIVE CALLER_ORACLE NEW_OUT".into());
    }
    let out = Path::new(&args[3]);
    std::fs::create_dir(out)?;
    let start = Instant::now();
    let f = support::Fixture::parse(&std::fs::read_to_string(&args[1])?);
    let oracle: Value = serde_json::from_slice(&std::fs::read(&args[2])?)?;
    let plan = Plan::prepare(f.config(true), &f.local, &f.loss).map_err(|e| format!("{e:?}"))?;
    let maps = plan.project(&f.basis, 3).map_err(|e| format!("{e:?}"))?;
    let mut rows = vec![];
    for expected in oracle["rf"].as_array().ok_or("RF oracle")? {
        let mode = expected["mode"].as_str().ok_or("mode")?;
        let mut s = match mode {
            "direct" => Session::direct(f.config(false), 1 << 20),
            "hybrid" => Session::local(&plan, None, 1 << 20),
            _ => Session::local(&plan, Some(&maps), 1 << 20),
        }?;
        let actual = s.evaluate(|| false)?;
        let mut errors = serde_json::Map::new();
        for key in [
            "frequencies_hz",
            "voltage",
            "current",
            "source_voltage",
            "s11",
            "impedance_ohm",
        ] {
            let a = flat(&actual[key]);
            let b = flat(&expected["payload"][key]);
            if a.len() != b.len() {
                return Err("roster".into());
            }
            let scale = b.iter().map(|v| v.abs()).fold(0., f64::max).max(1e-300);
            let error = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0., f64::max);
            if error > 2e-13 {
                return Err(format!("{mode}/{key}: {error}").into());
            }
            errors.insert(key.into(), json!(error));
        }
        for key in ["impedance_pole", "excitation_valid"] {
            if actual[key] != expected["payload"][key] {
                return Err("mask".into());
            }
        }
        let saved = s.state().clone();
        let mut calls = 0;
        if s.evaluate(|| {
            calls += 1;
            calls > 3
        })
        .is_ok()
        {
            return Err("cancellation published".into());
        }
        let fresh = s.evaluate(|| false)?;
        if s.state() != &saved {
            return Err("reset/fresh mismatch".into());
        }
        let compare = window_arrays::compare(&oracle["rf"][0]["payload"], &actual)?;
        if !expected["comparison_to_direct"].is_null()
            && compare["passed"] != expected["comparison_to_direct"]["passed"]
        {
            return Err("comparison decision".into());
        }
        s.close();
        if s.evaluate(|| false).is_ok() {
            return Err("closed session accepted".into());
        }
        std::fs::write(
            out.join(format!("{mode}.json")),
            serde_json::to_vec_pretty(&actual)?,
        )?;
        rows.push(json!({"mode":mode,"array_relative_peak_errors":errors,"counter":fresh["native"],"reset_bitwise":true,"cancelled_steps":3,"closed":true}));
    }
    let mut selections = 0;
    for c in oracle["selections"].as_array().ok_or("selections")? {
        let actual = window_selection::select(
            &c["record"],
            &c["identity"],
            c["logical"].as_str().unwrap(),
            c["reduction"].as_str().unwrap(),
            c["evaluations"].as_u64().unwrap() as usize,
            if c["fresh"] == true {
                Origin::FreshCalibration
            } else {
                Origin::Persisted
            },
        )?;
        if actual["selected"] != c["selected"]
            || actual["estimated_remaining_cost_s"] != c["scores"]
        {
            return Err("original selector differential".into());
        }
        selections += 1;
    }
    let result = json!({"passed":true,"native_oracle_regenerated":false,"selector_cases":selections,"rust_steps":81,"rows":rows,"elapsed_s":start.elapsed().as_secs_f64(),"gpu_created":false,"physical_qualified":false});
    std::fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&result)?)?;
    println!(
        "{}",
        json!({"passed":true,"selector_cases":selections,"rows":rows.len()})
    );
    Ok(())
}
