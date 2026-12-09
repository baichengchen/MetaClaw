//! INC baseline: one cold scene and five one-tile edits, with fresh fields.
//! Run only after the lane's acceptance gate and shared GPU admission.
//! Usage: incremental_scene_bench PTX REQUEST TILE NEW_OUTPUT fp32|fp64 [FORWARD]
use metaclaw_cuda::{
    float64::{CudaNative, Mode},
    harp::CudaDirect,
};
use metaclaw_harp::{observe::Complex64, scene::ScenePlan, whole_device::window_arrays};
use serde_json::{Value, json};
use std::{error::Error, fs, path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn identical(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            x.as_f64().map(f64::to_bits) == y.as_f64().map(f64::to_bits)
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| identical(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|w| identical(v, w)))
        }
        _ => a == b,
    }
}

fn compact(port: &[Complex64], observer: &[Complex64], frequencies: &[f64]) -> Result<Value> {
    Ok(
        json!({"rf":window_arrays::from_spectrum(frequencies,port,50.)?,
        "port_dft":port.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>(),
        "observer_dft":observer.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>()}),
    )
}

fn request(text: &str, tile: &str, index: usize) -> Result<(Value, f64)> {
    let start = Instant::now();
    let mut value: Value = serde_json::from_str(text)?;
    if value["settings"]["harp_mode"] != "direct" {
        return Err("benchmark requires an explicit direct request".into());
    }
    let ids = value["candidate"]["conductor_ids"]
        .as_array_mut()
        .ok_or("candidate conductor_ids array required")?;
    if index % 2 != 0 {
        if let Some(position) = ids.iter().position(|v| v == tile) {
            ids.remove(position);
        } else {
            ids.push(json!(tile));
        }
    }
    value["candidate"]["id"] = json!(format!("inc-{index}"));
    Ok((value, start.elapsed().as_secs_f64()))
}

fn write_row(output: &Path, route: &str, index: usize, mut row: Value) -> Result<Value> {
    let start = Instant::now();
    fs::write(
        output.join(format!("{route}-{index}.json")),
        serde_json::to_vec_pretty(&row)?,
    )?;
    row["timings_s"]["result_write"] = json!(start.elapsed().as_secs_f64());
    println!(
        "{}",
        json!({"route":route,"candidate":index,"timings_s":row["timings_s"]})
    );
    Ok(row)
}

fn fp32(text: &str, ptx: &str, tile: &str, output: &Path, forward: usize) -> Result<Value> {
    let mut rows = Vec::new();
    for resident in [false, true] {
        let mut owner: Option<CudaDirect> = None;
        let work = (|| -> Result<()> {
            for index in 0..6 {
                let total = Instant::now();
                let (value, parse_s) = request(text, tile, index)?;
                let start = Instant::now();
                let plan = ScenePlan::from_request(
                    &value["scene"],
                    value.get("candidate"),
                    &value["settings"],
                )?;
                let plan_s = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let prepared = plan.prepare_forward(forward)?;
                let preparation_s = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let reused = if resident && owner.is_some() {
                    owner.as_mut().unwrap().update(prepared.config())?;
                    true
                } else {
                    owner = Some(CudaDirect::new(prepared.config(), ptx, 0)?);
                    false
                };
                let setup_s = start.elapsed().as_secs_f64();
                let gpu = owner.as_mut().ok_or("missing device owner")?;
                let start = Instant::now();
                gpu.reset()?;
                let reset_s = start.elapsed().as_secs_f64();
                let start = Instant::now();
                gpu.advance(prepared.pulse.len())?;
                let propagation_s = start.elapsed().as_secs_f64();
                let start = Instant::now();
                gpu.verify_finite()?;
                let values = gpu.outputs()?;
                let readback_s = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let observed = compact(
                    &values.port_dft,
                    &values.observer_dft,
                    &prepared.frequencies,
                )?;
                let extraction_s = start.elapsed().as_secs_f64();
                let row = json!({"route":if resident {"existing_resident_fp32"}else{"fresh_fp32"},"candidate":index,
                    "selected_tile":value["candidate"]["conductor_ids"].as_array().unwrap().iter().any(|v|v==tile),
                    "precision":"fp32_fields_fp64_dft","resident_reused":reused,"fallback_count":0,
                    "grid_cells":prepared.mesh.layout.v[..3],"electric_states":prepared.mesh.layout.count(true),
                    "magnetic_states":prepared.mesh.layout.count(false),"steps":prepared.pulse.len(),"dt_s":prepared.dt,
                    "initial_state":"zero E, H, CPML and all accumulators via existing reset",
                    "device_allocation_bytes":gpu.allocated_bytes(),"gpu_peak_bytes":null,"host_peak_bytes":null,
                    "observed":observed,"preparation_detail":gpu.preparation_timings(),
                    "timings_s":{"request_parse":parse_s,"geometry_to_grid":plan_s,"coefficient_and_source_assembly":preparation_s,
                    "local_factorization":0.,"device_setup_or_update":setup_s,"reset":reset_s,"propagation":propagation_s,
                    "propagation_gpu":values.propagation_gpu_s,"dft_readback_and_finite_check":readback_s,
                    "observable_extraction":extraction_s,"result_write":null,"candidate_before_write":total.elapsed().as_secs_f64()}});
                rows.push(write_row(
                    output,
                    if resident {
                        "existing_resident_fp32"
                    } else {
                        "fresh_fp32"
                    },
                    index,
                    row,
                )?);
                if !resident {
                    owner.take().ok_or("missing fresh owner")?.close()?;
                }
            }
            Ok(())
        })();
        let close = owner.take().map(CudaDirect::close).transpose();
        close?;
        work?;
    }
    let comparisons: Vec<_> = (0..6).map(|i| json!({"candidate":i,"compact_outputs_identical":identical(&rows[i]["observed"],&rows[i+6]["observed"])})).collect();
    let passed = comparisons
        .iter()
        .all(|v| v["compact_outputs_identical"] == true);
    Ok(
        json!({"rows":rows,"fresh_vs_existing_resident":comparisons,"passed":passed,"all_device_owners_explicitly_closed":true}),
    )
}

fn fp64(text: &str, ptx: &str, tile: &str, output: &Path, forward: usize) -> Result<Value> {
    let mut rows = Vec::new();
    for index in 0..6 {
        let total = Instant::now();
        let (value, parse_s) = request(text, tile, index)?;
        let start = Instant::now();
        let plan =
            ScenePlan::from_request(&value["scene"], value.get("candidate"), &value["settings"])?;
        let plan_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let prepared = plan.prepare_forward_f64(forward)?;
        let preparation_s = start.elapsed().as_secs_f64();
        let (config, physics) = prepared.direct_binding();
        let start = Instant::now();
        let mut gpu = CudaNative::new(
            Mode::Physical(&config, &physics),
            ptx,
            0,
            2 * 1024 * 1024 * 1024,
        )?;
        let setup_s = start.elapsed().as_secs_f64();
        let work = (|| -> Result<Value> {
            let start = Instant::now();
            gpu.reset()?;
            let reset_s = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let completed = gpu.advance(prepared.pulse.len(), || false)?;
            if completed != prepared.pulse.len() {
                return Err("incomplete propagation".into());
            }
            let propagation_s = start.elapsed().as_secs_f64();
            let start = Instant::now();
            gpu.verify_finite()?;
            let values = gpu.outputs()?;
            let readback_s = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let observed = compact(
                &values.port_dft,
                &values.observer_dft,
                &prepared.frequencies,
            )?;
            let extraction_s = start.elapsed().as_secs_f64();
            Ok(
                json!({"route":"fresh_fp64","candidate":index,"precision":"fp64","resident_reused":false,
                "selected_tile":value["candidate"]["conductor_ids"].as_array().unwrap().iter().any(|v|v==tile),
                "electric_states":prepared.mesh.layout.count(true),"magnetic_states":prepared.mesh.layout.count(false),
                "steps":prepared.pulse.len(),"dt_s":prepared.dt,"initial_state":"zero E, H, CPML, copper and accumulators via existing reset",
                "device_allocation_bytes":gpu.allocated_bytes(),"gpu_peak_bytes":null,"host_peak_bytes":null,"observed":observed,
                "timings_s":{"request_parse":parse_s,"geometry_to_grid":plan_s,"coefficient_and_source_assembly":preparation_s,
                "local_factorization":0.,"device_setup_or_update":setup_s,"reset":reset_s,"propagation":propagation_s,
                "propagation_gpu":values.propagation_gpu_s,"dft_readback_and_finite_check":readback_s,
                "observable_extraction":extraction_s,"result_write":null,"candidate_before_write":total.elapsed().as_secs_f64()}}),
            )
        })();
        gpu.close()?;
        rows.push(write_row(output, "fresh_fp64", index, work?)?);
    }
    Ok(
        json!({"rows":rows,"all_device_owners_explicitly_closed":true,"existing_cache":"FP64 CudaNative has reset reuse for exact same operator; no candidate rebind API"}),
    )
}

fn main() -> Result<()> {
    let start = Instant::now();
    println!("{}", json!({"event":"started","pid":std::process::id()}));
    let args: Vec<_> = std::env::args().collect();
    if !(6..=7).contains(&args.len()) {
        return Err(
            "usage: incremental_scene_bench PTX REQUEST TILE NEW_OUTPUT fp32|fp64 [FORWARD]".into(),
        );
    }
    let ptx = fs::read_to_string(&args[1])?;
    let text = fs::read_to_string(&args[2])?;
    let input_read_s = start.elapsed().as_secs_f64();
    let forward = args.get(6).map_or(Ok(0), |s| s.parse::<usize>())?;
    let output = Path::new(&args[4]);
    fs::create_dir(output)?;
    let result = match args[5].as_str() {
        "fp32" => fp32(&text, &ptx, &args[3], output, forward),
        "fp64" => fp64(&text, &ptx, &args[3], output, forward),
        _ => Err("precision must be fp32 or fp64".into()),
    };
    match result {
        Ok(mut value) => {
            value["input_read_s"] = json!(input_read_s);
            value["process_start_s"] = Value::Null;
            value["host_peak_note"] =
                json!("not sampled by this process; external sampler required");
            value["scope"] = json!(
                "Six candidate GPU software baselines; forward index explicit; no physical qualification and no precision-equivalence claim"
            );
            value["elapsed_s"] = json!(start.elapsed().as_secs_f64());
            fs::write(
                output.join("RESULT.json"),
                serde_json::to_vec_pretty(&value)?,
            )?;
            if value["passed"] == false {
                return Err("fresh and existing-resident GPU outputs differ".into());
            }
        }
        Err(e) => {
            fs::write(
                output.join("FAILURE.json"),
                serde_json::to_vec_pretty(&json!({"error":e.to_string()}))?,
            )?;
            return Err(e);
        }
    }
    Ok(())
}
