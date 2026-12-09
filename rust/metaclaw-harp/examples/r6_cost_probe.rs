//! Offline FP64 CPU Direct cost probe for the authored R6 passive-access case.
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};
use std::{
    error::Error,
    fs,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const DYNAMIC_LIMIT: usize = 512 << 20;

fn write_values(path: &Path, values: impl IntoIterator<Item = f64>) -> std::io::Result<()> {
    let mut file = BufWriter::new(fs::File::create_new(path)?);
    for value in values {
        if !value.is_finite() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "nonfinite FP64 output",
            ));
        }
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()
}

fn run(case: &Value, output: &Path) -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    if case["cost_probe"]["physical_evidence"] != false {
        return Err("R6 cost-only case required".into());
    }
    let cells = ["x", "y", "z"]
        .iter()
        .try_fold(1usize, |cells, key| {
            let nodes = case["scene"]["mesh"]["axes_m"][*key].as_array()?;
            cells.checked_mul(nodes.len().checked_sub(1)?)
        })
        .ok_or("invalid R6 mesh")?;
    let steps = case["resource"]["required_time_steps_per_forward"]
        .as_u64()
        .ok_or("missing R6 steps")?;
    if !(1..=300_000).contains(&cells) || !(1..=5000).contains(&steps) {
        return Err("R6 cost probe exceeds the cell or step bound".into());
    }
    let duration = case["cost_probe"]["duration_s"]
        .as_f64()
        .ok_or("missing R6 duration")?;
    let dt = case["resource"]["dt_seconds"]
        .as_f64()
        .filter(|v| *v > 0.)
        .ok_or("invalid R6 dt")?;
    let mut settings = case["settings"]
        .as_object()
        .ok_or("missing R6 source settings")?
        .clone();
    settings.insert("duration_ns".into(), json!(duration * 1e9));
    // The R6 fixture authors a 0.75 CFL fraction. ScenePlan starts at 0.8.
    settings.insert("dt_scale".into(), json!(0.75 / 0.8));
    settings.insert(
        "pml_profile".into(),
        case["numerical_boundary"]["pml_profile"].clone(),
    );
    settings.insert("time_steps".into(), json!(steps));
    let plan = ScenePlan::from_request(
        &case["scene"],
        case.get("candidate"),
        &Value::Object(settings),
    )?;
    if plan.resource()["forward_count"] != 1 {
        return Err("R6 cost probe requires one physical forward".into());
    }
    let admitted = started.elapsed().as_secs_f64();
    let prepared = plan.prepare_forward_f64(0)?;
    if prepared.pulse.len() != steps as usize || (prepared.dt - dt).abs() > 2e-13 * dt {
        return Err("compiled clock differs from the authored R6 case".into());
    }
    let (config, physics) = prepared.direct_binding();
    let dynamic_bytes = config.workspace_bytes().map_err(|e| format!("{e:?}"))?
        + physics
            .workspace_bytes(&config)
            .map_err(|e| format!("{e:?}"))?
        + prepared.dispersive.as_ref().map_or(0, |d| d.owned_bytes(8));
    let mut direct = prepared.direct(DYNAMIC_LIMIT)?;
    let ready = started.elapsed().as_secs_f64();
    let tick = Instant::now();
    let advanced = direct
        .advance(steps as usize, || false)
        .map_err(|e| format!("{e:?}"))?;
    let solve_seconds = tick.elapsed().as_secs_f64();
    let state = direct.state();
    if advanced != steps as usize || state.completed_steps != steps as usize {
        return Err("incomplete R6 propagation".into());
    }
    fs::create_dir(output)?;
    write_values(&output.join("e.f64"), state.e.iter().copied())?;
    write_values(&output.join("h.f64"), state.h.iter().copied())?;
    write_values(
        &output.join("dft.c128"),
        state.port_dft.iter().flat_map(|v| [v.re, v.im]),
    )?;
    let result = json!({
        "schema": "metaclaw.r6.fp64-cost/1", "device": "cpu", "native_threads": 1,
        "electric_states": state.e.len(), "magnetic_states": state.h.len(),
        "completed_steps": advanced, "dt_s": prepared.dt, "frequencies_hz": prepared.frequencies,
        "complex_port_channels": ["voltage", "current", "source_voltage"],
        "admission_seconds": admitted, "preparation_seconds": ready,
        "solve_seconds": solve_seconds, "direct_dynamic_reserved_bytes": dynamic_bytes,
        "native_wall_seconds": started.elapsed().as_secs_f64()
    });
    fs::write(
        output.join("result.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: r6_cost_probe CASE_JSON NEW_OUTPUT".into());
    }
    let input = Path::new(&args[1]);
    if fs::metadata(input)?.len() > 2 << 20 {
        return Err("R6 cost case exceeds 2 MiB".into());
    }
    let case = serde_json::from_slice(&fs::read(input)?)?;
    run(&case, Path::new(&args[2]))
}
