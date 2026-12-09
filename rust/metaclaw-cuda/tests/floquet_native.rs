//! Explicit native CUDA parity; ignored without an admitted device/image/input.
use metaclaw_cuda::floquet::CudaFloquet;
use metaclaw_harp::floquet::{
    contract::Request,
    modal::{C, EPS0, MU0},
    solver::{Plan, State},
    worker::ColumnEngine,
};
use serde_json::{Value, json};
use std::{fs, path::PathBuf, time::Instant};

fn metric(
    reference: &[f64],
    actual: &[f64],
    relative: f64,
    absolute: f64,
) -> Result<Value, String> {
    if reference.len() != actual.len() {
        return Err("parity shape mismatch".into());
    }
    let peak = reference.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let error = reference
        .iter()
        .zip(actual)
        .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
    if actual.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite native parity data".into());
    }
    let passed = error <= relative * peak + absolute;
    Ok(
        json!({"reference_peak":peak,"max_absolute_error":error,"relative_to_peak":if peak>0.0 {Some(error/peak)}else{None},"bitwise_equal":reference.iter().zip(actual).all(|(x,y)|x.to_bits()==y.to_bits()),"gate":{"relative_to_peak":relative,"absolute":absolute},"passed":passed}),
    )
}

fn component_diagnostic(reference: &[f64], actual: &[f64]) -> Value {
    let peak = reference.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let delta = reference
        .iter()
        .zip(actual)
        .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
    json!({"reference_peak":peak,"max_absolute_error":delta,"relative_to_component_peak":if peak>0.0 {Some(delta/peak)}else{None},"diagnostic_only":true})
}

#[test]
#[ignore = "requires explicit METACLAW_FLOQUET_CUDA_IMAGE, PARITY_REQUEST, PARITY_OUTPUT and admitted local GPU"]
fn actual_cuda_floquet_fields_and_streaming_dfts_match_cpu_direct() -> Result<(), String> {
    let request =
        PathBuf::from(std::env::var_os("METACLAW_FLOQUET_PARITY_REQUEST").ok_or("PARITY_REQUEST")?);
    let output =
        PathBuf::from(std::env::var_os("METACLAW_FLOQUET_PARITY_OUTPUT").ok_or("PARITY_OUTPUT")?);
    let image = PathBuf::from(std::env::var_os("METACLAW_FLOQUET_CUDA_IMAGE").ok_or("CUDA_IMAGE")?);
    if output.exists() {
        return Err("preserve existing parity evidence".into());
    }
    fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let baseline: Value = serde_json::from_slice(&fs::read(request).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let fp32 = baseline["backend"] == metaclaw_cuda::floquet::BACKEND32;
    let (field_relative, field_absolute) = if fp32 { (1e-4, 1e-8) } else { (1e-12, 1e-14) };
    let (dft_relative, dft_absolute) = if fp32 { (1e-4, 1e-14) } else { (1e-12, 1e-14) };
    let start = Instant::now();
    let mut records = Vec::new();
    for control in [
        Some("CTRL_EMPTY"),
        Some("CTRL_SOLID_PEC"),
        Some("CTRL_SOLID_LOSSY_SLAB"),
        None,
    ] {
        let mut value = baseline.clone();
        value["control_id"] = json!(control);
        let mut p = Plan::new(Request::from_json(&value)?)?;
        p.set_threads(1)?;
        let mut gpu = CudaFloquet::new(&p, &image, 0, 1usize << 30, start, &output)?;
        let run = (|| -> Result<Vec<Value>, String> {
            let mut local = Vec::new();
            for column in 0..4 {
                let count = 1024.min(p.request.steps);
                let actual = gpu.diagnostic_advance(&p, column, count, start, &output)?;
                let mut cpu = State::new(&p);
                let g = &p.request.grid;
                let nxy = g.nx * g.ny;
                let nf = p.request.frequencies_hz.len();
                let mut planes = vec![C::new(0.0, 0.0); 12 * nxy * nf];
                let mut loss = vec![C::new(0.0, 0.0); p.loss_indices.len() * nf];
                for step in 0..count {
                    cpu.step(&p, column);
                    if step % 32 == 0 || step + 1 == count {
                        cpu.check_fields(&p.request)?;
                    }
                    for (fi, &f) in p.request.frequencies_hz.iter().enumerate() {
                        let e = metaclaw_harp::observe::phase(f, step, p.request.dt_s, false);
                        let h = metaclaw_harp::observe::phase(f, step, p.request.dt_s, true);
                        let e = C::new(e.re * p.request.dt_s, e.im * p.request.dt_s);
                        let h = C::new(h.re * p.request.dt_s, h.im * p.request.dt_s);
                        for (port, &k) in p.monitor_k.iter().enumerate() {
                            for q in 0..nxy {
                                let vals = [
                                    cpu.e[0][k * nxy + q],
                                    cpu.e[1][k * nxy + q],
                                    cpu.h[0][k * nxy + q],
                                    cpu.h[1][k * nxy + q],
                                    cpu.h[0][(k - 1) * nxy + q],
                                    cpu.h[1][(k - 1) * nxy + q],
                                ];
                                for field in 0..6 {
                                    planes[((fi * 2 + port) * 6 + field) * nxy + q] +=
                                        vals[field] * if field < 2 { e } else { h };
                                }
                            }
                        }
                        for (q, &(c, idx, _)) in p.loss_indices.iter().enumerate() {
                            loss[fi * p.loss_indices.len() + q] += cpu.e[c][idx] * e;
                        }
                    }
                }
                if cpu.peak_field < 1e-3 {
                    return Err(
                        "parity trajectory did not contain meaningful physical source excitation"
                            .into(),
                    );
                }
                let mut field_metrics = Vec::new();
                let histories = cpu.cpml_histories();
                let reference_arrays: Vec<&[f64]> = cpu
                    .e
                    .iter()
                    .chain(cpu.h.iter())
                    .map(|v| v.as_slice())
                    .chain(histories)
                    .collect();
                let component_diagnostics: Vec<_> = reference_arrays
                    .iter()
                    .zip(&actual.fields)
                    .map(|(a, b)| component_diagnostic(a, b))
                    .collect();
                let reference_axial_means: Vec<Vec<f64>> = reference_arrays
                    .iter()
                    .map(|v| {
                        v.chunks_exact(nxy)
                            .map(|plane| plane.iter().sum::<f64>() / nxy as f64)
                            .collect()
                    })
                    .collect();
                let measured_axial_means: Vec<Vec<f64>> = actual
                    .fields
                    .iter()
                    .map(|v| {
                        v.chunks_exact(nxy)
                            .map(|plane| plane.iter().sum::<f64>() / nxy as f64)
                            .collect()
                    })
                    .collect();
                if fp32 {
                    for (label, range) in [
                        ("electric_vector", 0..3),
                        ("magnetic_vector", 3..6),
                        ("electric_cpml_family", 6..8),
                        ("magnetic_cpml_family", 8..10),
                    ] {
                        let reference: Vec<f64> = reference_arrays[range.clone()]
                            .iter()
                            .flat_map(|v| v.iter().copied())
                            .collect();
                        let measured: Vec<f64> = actual.fields[range]
                            .iter()
                            .flat_map(|v| v.iter().copied())
                            .collect();
                        let mut check =
                            metric(&reference, &measured, field_relative, field_absolute)?;
                        check["family"] = json!(label);
                        field_metrics.push(check);
                    }
                } else {
                    for (c, reference) in reference_arrays.iter().enumerate() {
                        let scale = if (3..6).contains(&c) {
                            (MU0 / EPS0).sqrt()
                        } else {
                            1.0
                        };
                        field_metrics.push(metric(
                            &reference.iter().map(|v| v * scale).collect::<Vec<_>>(),
                            &actual.fields[c]
                                .iter()
                                .map(|v| v * scale)
                                .collect::<Vec<_>>(),
                            field_relative,
                            field_absolute,
                        )?);
                    }
                }
                let normalization = if fp32 {
                    1.0
                } else {
                    2.0 / (count as f64 * p.request.dt_s)
                };
                let flatten = |v: &[C]| {
                    v.iter()
                        .flat_map(|z| [z.re * normalization, z.im * normalization])
                        .collect::<Vec<_>>()
                };
                let mut plane_metric = Vec::new();
                for (label, electric) in [("electric", true), ("magnetic", false)] {
                    let reference: Vec<C> = planes
                        .iter()
                        .enumerate()
                        .filter(|(idx, _)| ((idx / nxy) % 6 < 2) == electric)
                        .map(|(_, v)| *v)
                        .collect();
                    let measured: Vec<C> = actual
                        .plane_integrals
                        .iter()
                        .enumerate()
                        .filter(|(idx, _)| ((idx / nxy) % 6 < 2) == electric)
                        .map(|(_, v)| *v)
                        .collect();
                    let mut check = metric(
                        &flatten(&reference),
                        &flatten(&measured),
                        dft_relative,
                        dft_absolute,
                    )?;
                    check["family"] = json!(label);
                    plane_metric.push(check);
                }
                let loss_metric = metric(
                    &flatten(&loss),
                    &flatten(&actual.loss_integrals),
                    dft_relative,
                    dft_absolute,
                )?;
                let passed = field_metrics
                    .iter()
                    .chain(plane_metric.iter())
                    .chain(std::iter::once(&loss_metric))
                    .all(|v| v["passed"] == true);
                local.push(json!({"control_id":control,"source_column":column,"diagnostics_pass":passed,"completed_steps":actual.completed_steps,"requested_steps":p.request.steps,"physical_result_accepted":false,"meaningful_source_peak":cpu.peak_field,"field_metrics":field_metrics,"component_diagnostics":component_diagnostics,"reference_axial_means":reference_axial_means,"measured_axial_means":measured_axial_means,"plane_dft":plane_metric,"loss_dft":loss_metric,"mesh":{"nx":g.nx,"ny":g.ny,"nz":g.nz,"dx":g.dx,"dy":g.dy,"dz":g.dz},"dt_s":p.request.dt_s}));
            }
            Ok(local)
        })();
        let closed = gpu.close();
        let identity = gpu.identity();
        fs::write(output.join(format!("{}-receipt.json",control.unwrap_or("SCREEN"))),serde_json::to_vec_pretty(&json!({"backend_identity":identity,"cleanup":closed.as_ref().ok(),"error":run.as_ref().err(),"records":run.as_ref().ok()})).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        closed?;
        records.extend(run?);
    }
    let passed = records.iter().all(|r| r["diagnostics_pass"] == true);
    fs::write(output.join("RESULT.json"),serde_json::to_vec_pretty(&json!({"passed":passed,"backend":baseline["backend"],"reference":"same admitted SI binary64 CPU Direct, same requested physical experiment","gate":{"field_relative_to_peak":field_relative,"field_absolute":field_absolute,"dft_relative_to_peak":dft_relative,"dft_absolute":dft_absolute,"dft_comparison_units":if fp32 {"raw field*time integrals"}else{"finite-window peak phasors"}},"records":records,"wall_seconds":start.elapsed().as_secs_f64(),"physical_results_accepted":false})).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    if passed {
        Ok(())
    } else {
        Err("one or more frozen native parity gates failed; all raw diagnostics and cleanup receipts retained".into())
    }
}
