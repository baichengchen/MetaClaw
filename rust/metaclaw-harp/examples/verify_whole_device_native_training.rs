//! Actual CPU training caller against retained original compiled CPU arrays.
use metaclaw_harp::whole_device::training_run::{Limits, TrainingRun};
use serde_json::{Value, json};
use std::io::Write;
#[path = "../tools/reconstruction_replay.rs"]
#[allow(dead_code)]
mod helper;
fn values(v: &Value) -> Vec<f64> {
    helper::prepared::values(v)
}
fn difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max)
        / b.iter().map(|v| v.abs()).fold(f64::MIN_POSITIVE, f64::max)
}
fn subspace(a: &[f64], b: &[f64], rank: usize) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut cross = vec![0.; rank * rank];
    for (a, b) in a.chunks_exact(rank).zip(b.chunks_exact(rank)) {
        for i in 0..rank {
            for j in 0..rank {
                cross[i * rank + j] += a[i] * b[j];
            }
        }
    }
    let mut sum = 0.;
    for (a, b) in a.chunks_exact(rank).zip(b.chunks_exact(rank)) {
        for j in 0..rank {
            let projected = (0..rank).map(|i| a[i] * cross[i * rank + j]).sum::<f64>();
            sum += (projected - b[j]).powi(2);
        }
    }
    sum.sqrt() / (rank as f64).sqrt()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let v: Value = serde_json::from_slice(&std::fs::read(args.get(1).ok_or("fixture required")?)?)?;
    let output = args.get(2).ok_or("new output required")?;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let steps = v["steps"].as_u64().ok_or("steps")? as usize;
    let mut p = helper::prepared::prepared(&v["request"], None);
    if p.pulse.len() < steps {
        return Err("training horizon unavailable".into());
    }
    p.pulse.truncate(steps);
    let d = helper::prepared::descriptor(&p);
    let family = helper::width(&d, &p);
    let bounds = helper::prepared::bounds(&v);
    let limits = Limits {
        maximum_workspace_bytes: 256 << 20,
        maximum_basis_bytes: 16 << 20,
        maximum_steps: steps,
        seconds: 110.,
        block_columns: 3,
        rank_budgets: &[16],
    };
    let mut run = TrainingRun::prepare(
        &family,
        &p,
        &bounds,
        &[9.5, 10., 11., 12.5],
        16,
        limits,
        || false,
    )
    .map_err(|e| format!("prepare {e:?}"))?;
    let estimate = run.estimated_workspace_bytes();
    let mut records = vec![];
    let mut all_rows = vec![];
    let mut maximum = 0f64;
    let mut first_port = vec![];
    let mut first_rows = Value::Null;
    for (index, expected) in v["widths"].as_array().ok_or("widths")?.iter().enumerate() {
        let width = expected["width_mm"].as_f64().ok_or("width")?;
        let mut current = helper::prepared::prepared(&v["request"], Some(width));
        current.pulse.truncate(steps);
        let mut rows = vec![];
        let mut errors = vec![];
        let mut n = 0;
        let mut sink = |s: metaclaw_harp::whole_device::training_run::Snapshot<'_>| {
            let row = &expected["rows"][n];
            n += 1;
            if row["step"].as_u64() != Some(s.clock.completed_steps as u64)
                || values(&row["clock"]) != [s.clock.electric_s, s.clock.magnetic_s]
            {
                return Err("staggered clock differs".into());
            }
            errors.push(json!({"step":s.clock.completed_steps,"electric":difference(s.electric_fixed,&values(&row["electric"])),"magnetic":difference(s.magnetic_fixed,&values(&row["magnetic"]))}));
            rows.push(json!({"step":s.clock.completed_steps,"electric":s.electric_fixed,"magnetic":s.magnetic_fixed}));
            Ok(())
        };
        let result = if index < 4 {
            run.run_cpu(width, &current, &mut sink, || false)
        } else {
            let mut repeated =
                TrainingRun::prepare(&family, &p, &bounds, &[width], 16, limits, || false)
                    .map_err(|e| format!("repeat prepare {e:?}"))?;
            let value = repeated.run_cpu(width, &current, &mut sink, || false);
            if value.is_ok() {
                let _completed = repeated
                    .finish(|| false)
                    .map_err(|e| format!("repeat finish {e:?}"))?;
            }
            value
        }
        .map_err(|e| format!("width {width}: {e:?}"))?;
        let port: Vec<_> = result.port_dft.iter().flat_map(|z| [z.re, z.im]).collect();
        let native_port: Vec<_> = expected["port_dft"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(values)
            .collect();
        let history: Vec<_> = result.history.iter().flatten().copied().collect();
        let native_history: Vec<_> = expected["history"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(values)
            .collect();
        let port_error = difference(&port, &native_port);
        let history_error = difference(&history, &native_history);
        for error in &errors {
            maximum = maximum
                .max(error["electric"].as_f64().unwrap())
                .max(error["magnetic"].as_f64().unwrap());
        }
        maximum = maximum.max(port_error).max(history_error);
        if result.port[4] != steps as f64 || result.record.steps != steps || n != 8 {
            return Err("fresh counters differ".into());
        }
        if index == 0 {
            first_port = port.clone();
            first_rows = json!(&rows);
        }
        if index == 4 && (first_port != port || first_rows != json!(&rows)) {
            return Err("Rust fresh repeat not exact".into());
        }
        let c = &result.record.cost;
        records.push(json!({"width_mm":width,"repeat":index==4,"steps":result.record.steps,"port_counter":result.port[4],"snapshots":n,
            "snapshot_errors":errors,"port_dft_error":port_error,"history_error":history_error,
            "electric_rank":result.record.electric.rank,"magnetic_rank":result.record.magnetic.rank,
            "cost":{"preparation_s":c.preparation_s,"propagation_s":c.propagation_s,"snapshot_and_sink_s":c.snapshot_and_sink_s,"pod_s":c.pod_s,"complete_s":c.complete_s}}));
        all_rows.push(json!({"width_mm":width,"rows":rows,"port":result.port,"port_dft":result.port_dft.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>(),"history":result.history}));
    }
    let trained = run.finish(|| false).map_err(|e| format!("finish {e:?}"))?;
    let mut pods = vec![];
    for (name, basis, singular, rank) in [
        (
            "electric",
            &trained.electric,
            &trained.electric_singular_values,
            trained.electric_record.rank,
        ),
        (
            "magnetic",
            &trained.magnetic,
            &trained.magnetic_singular_values,
            trained.magnetic_record.rank,
        ),
    ] {
        if v[format!("{name}_rank")].as_u64() != Some(rank as u64) {
            return Err("trained rank mismatch".into());
        }
        let subspace = subspace(basis, &values(&v[format!("{name}_basis")]), rank);
        let singular = difference(singular, &values(&v[format!("{name}_singular_values")]));
        pods.push(json!({"field":name,"rank":rank,"subspace":subspace,"singular":singular}));
        maximum = maximum.max(subspace).max(singular);
    }
    let accepted = maximum <= 2e-6;
    let summary = json!({"schema":"metaclaw.whole-device-native-training-comparison/1","accepted":accepted,"maximum_error":maximum,"threshold":2e-6,
        "records":records,"pods":pods,"native_steps":5*steps,"fresh_repeat_bitwise":true,"estimated_workspace_bytes":estimate,
        "preparation_s":trained.preparation_s,"complete_s":trained.complete_s,"gpu_calls":0,"scope":"CPU native trajectory and trained subspace software parity; short rank16 diagnostic, no physical/output accuracy qualification"});
    serde_json::to_writer(
        &mut file,
        &json!({"summary":summary,"native":all_rows,"electric_basis":trained.electric,"magnetic_basis":trained.magnetic}),
    )?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    println!("{summary}");
    if !accepted {
        return Err("original native training comparison failed; raw retained".into());
    }
    Ok(())
}
