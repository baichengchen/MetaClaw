//! Separate bounded full-grid Hybrid diagnostic. Not an installed executor.
use metaclaw_cuda::harp::diagnostic::{CudaHybridDiagnostic, GpuCheckpoint, Intent, Ptx};
use metaclaw_harp::{
    Layout, YeeCoefficients,
    direct::{Config, Copper, Observer, Port, SurfaceMonitor},
    local_coupling::hybrid::{Hybrid, InitialFields, Metrics, Plan},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn nums(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}
fn floats(v: &Value) -> Vec<f32> {
    nums(v).into_iter().map(|x| x as f32).collect()
}
fn ids(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("indices")
        .iter()
        .map(|x| x.as_u64().expect("index") as usize)
        .collect()
}
fn compare(a: &[f64], b: &[f64], tolerance: f64) -> Value {
    assert_eq!(a.len(), b.len());
    let mut max: f64 = 0.;
    let mut scale: f64 = 0.;
    let mut err = 0.;
    let mut norm = 0.;
    let mut unequal = 0;
    for (&x, &y) in a.iter().zip(b) {
        max = max.max((x - y).abs());
        scale = scale.max(y.abs());
        err += (x - y) * (x - y);
        norm += y * y;
        unequal += usize::from(x.to_bits() != y.to_bits());
    }
    let relative = max / scale.max(1e-300);
    let nrmse = (err / norm.max(1e-300)).sqrt();
    json!({"count":a.len(),"bitwise_equal":unequal==0,"unequal":unequal,"max_absolute":max,"max_relative_to_peak":relative,"nrmse":nrmse,"passed":a.iter().all(|x|x.is_finite())&&relative<=tolerance&&nrmse<=tolerance})
}
fn read(gpu: &CudaHybridDiagnostic<'_>) -> Result<Value> {
    let state = gpu.diagnostic_state()?;
    let s = state.fields;
    Ok(json!({"e":s.e,"h":s.h,"he":s.he,"hh":s.hh,"port":s.port,
        "dft":s.port_dft.iter().flat_map(|z|[z.re,z.im]).collect::<Vec<_>>(),
        "history":s.history.iter().flatten().copied().collect::<Vec<_>>(),
        "obs_dft":s.observer_dft.iter().flat_map(|z|[z.re,z.im]).collect::<Vec<_>>(),
        "reduced_state":state.reduced_state,"skin_state":s.copper,
        "mon_dft":s.surface_dft.iter().flat_map(|z|[z.re,z.im]).collect::<Vec<_>>() }))
}

fn run_case(
    ptx: &[String; 3],
    device: i32,
    v: &Value,
    case: &Value,
    packed: bool,
    foreign_checkpoint: &mut Option<GpuCheckpoint>,
) -> Result<Value> {
    let a = &v["arrays"];
    let metric = &v["metrics"];
    let cells = ids(&v["cells"]);
    let l = Layout::new([cells[0], cells[1], cells[2]]).map_err(|e| format!("layout {e:?}"))?;
    let widths = floats(&a["widths"]);
    let sh = floats(&a["sh"]);
    let ie = floats(&a["ie"]);
    let ca = floats(&a["ca"]);
    let cb = floats(&a["cb"]);
    let profiles = floats(&a["profiles"]);
    let pec: Vec<_> = ids(&a["pec"]).into_iter().map(|x| x as u8).collect();
    let portids = ids(&a["indices"]);
    let g = floats(&a["g"]);
    let pulse = nums(&a["pulse"]);
    let frequencies = nums(&a["frequencies"]);
    let oo = ids(&a["obs_offsets"]);
    let oi = ids(&a["obs_indices"]);
    let oc = nums(&a["obs_coefficients"]);
    let om: Vec<_> = ids(&a["obs_magnetic"])
        .into_iter()
        .map(|x| x != 0)
        .collect();
    let of = nums(&a["obs_frequencies"]);
    if frequencies != of
        || frequencies.is_empty()
        || pulse.is_empty()
        || pulse.len() > 32
        || l.count(true) + l.count(false) > 10000
    {
        return Err("bounded matching frequency/clock/grid contract".into());
    }
    let skin = a.get("skin_indices").map_or_else(Vec::new, ids);
    let alpha = a.get("skin_alpha").map_or_else(Vec::new, nums);
    let beta = a.get("skin_beta").map_or_else(Vec::new, nums);
    let coupling = a.get("skin_coupling").map_or_else(Vec::new, nums);
    let mi = a.get("mon_indices").map_or_else(Vec::new, ids);
    let mm = a.get("mon_magnetic").map_or_else(Vec::new, |v| {
        ids(v).into_iter().map(|x| x != 0).collect::<Vec<_>>()
    });
    let ms = a.get("mon_scales").map_or_else(Vec::new, nums);
    let dt = v["dt"].as_f64().ok_or("dt")?;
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
        dt,
        pulse: &pulse,
        frequencies: &frequencies,
        resistance: 50.,
        port: Port::RankOne {
            indices: &portids,
            g: &g,
        },
        copper: (!skin.is_empty()).then_some(Copper {
            indices: &skin,
            alpha: &alpha,
            beta: &beta,
            coupling: &coupling,
        }),
        observer: Some(Observer {
            offsets: &oo,
            indices: &oi,
            coefficients: &oc,
            magnetic: &om,
            frequencies: &of,
        }),
        surface: (!mi.is_empty()).then_some(SurfaceMonitor {
            indices: &mi,
            magnetic: &mm,
            scales: &ms,
        }),
        packed_cpml: packed,
        lumped_elements: &[],
    };
    let fw = nums(&metric["widths"]);
    let fs = nums(&metric["sh"]);
    let fi = nums(&metric["ie"]);
    let loss = nums(&metric["loss"]);
    let source = nums(&metric["source"]);
    let local = ids(&v["local"]["local_indices"]);
    let plan = Plan::prepare(
        config,
        &local,
        Metrics {
            widths: &fw,
            sh: &fs,
            ie: &fi,
            loss: &loss,
            source: &source,
        },
    )
    .map_err(|e| format!("bound local plan {e:?}"))?;
    let n = local.len();
    let reduced = case["reduced"].as_bool().ok_or("mode")?;
    let rank = if reduced {
        v["rank"].as_u64().ok_or("rank")? as usize
    } else {
        n
    };
    let basis = if reduced {
        nums(&v["basis"])
    } else {
        (0..n * n).map(|q| f64::from(q / n == q % n)).collect()
    };
    let maps = plan
        .project(&basis, rank)
        .map_err(|e| format!("maps {e:?}"))?;
    let mut preparation = serde_json::Map::new();
    for (name, actual) in [
        ("local_c", plan.curl()),
        ("old_map", maps.old_map()),
        ("h_map", maps.magnetic_map()),
        ("source_map", maps.source_map()),
    ] {
        let expected = nums(&case["maps"][name]);
        let result = compare(actual, &expected, 5e-13);
        if result["passed"] != true {
            return Err(format!("prepared {name} differs").into());
        }
        preparation.insert(name.into(), result);
    }
    let mut gpu = CudaHybridDiagnostic::new(
        &plan,
        if reduced { Some(&maps) } else { None },
        Intent::Diagnostic,
        Ptx {
            fields: &ptx[0],
            local: &ptx[1],
            hybrid: &ptx[2],
        },
        device,
    )?;
    let allocated_bytes = gpu.allocated_bytes();
    let admission = json!({"diagnostic_only":gpu.admission().diagnostic_only,"production_qualified":gpu.admission().production_qualified});
    let result = (|| -> Result<Value> {
        let native_maps = gpu.native_maps()?;
        let map_readback = json!({"matched_arrays":native_maps.matched_arrays,"compared_bytes":native_maps.compared_bytes,"strict_invariance_residuals":native_maps.invariance_residuals});
        let foreign_refused = if let Some(foreign) = foreign_checkpoint {
            let before = read(&gpu)?;
            gpu.restore(foreign).is_err() && before == read(&gpu)?
        } else {
            true
        };
        let initial = &case["initial"];
        let ce = floats(&initial["e"]);
        let ch = floats(&initial["h"]);
        let che = floats(&initial["he"]);
        let chh = floats(&initial["hh"]);
        let cq = initial.get("skin_state").map_or_else(Vec::new, nums);
        let cz = if reduced {
            nums(&initial["reduced_state"])
        } else {
            vec![]
        };
        let mut cpu = Hybrid::new(&plan, if reduced { Some(&maps) } else { None })
            .map_err(|e| format!("CPU {e:?}"))?;
        cpu.initialize_fields(InitialFields {
            e: &ce,
            h: &ch,
            he: &che,
            hh: &chh,
            copper: &cq,
            reduced: &cz,
        })
        .map_err(|e| format!("initial {e:?}"))?;
        let mut first = Vec::new();
        let mut rows = Vec::new();
        let mut passed = true;
        let mut reset_exact = true;
        let mut checkpoint_exact = true;
        let mut checkpoint_bytes = 0;
        for replay in 0..2 {
            let mut checkpoint = None;
            gpu.reset()?;
            let zeroed = read(&gpu)?;
            let zero_reset = zeroed
                .as_object()
                .ok_or("zero state")?
                .values()
                .all(|a| nums(a).iter().all(|x| *x == 0.));
            passed &= zero_reset && gpu.outputs()?.completed_steps == 0;
            gpu.initialize_fields(InitialFields {
                e: &ce,
                h: &ch,
                he: &che,
                hh: &chh,
                copper: &cq,
                reduced: &cz,
            })?;
            for step in 0..pulse.len() {
                gpu.advance(1)?;
                if replay == 0 && step + 1 == pulse.len() / 2 {
                    checkpoint = Some(gpu.checkpoint()?);
                }
                gpu.verify_finite()?;
                let raw = read(&gpu)?;
                let native = &case["expected_cuda"][step];
                let mut comparisons = serde_json::Map::new();
                for (name, actual) in raw.as_object().ok_or("raw")? {
                    let reference = native.get(name).map_or_else(Vec::new, nums);
                    let result = compare(&nums(actual), &reference, 1e-6);
                    passed &= result["passed"] == true;
                    comparisons.insert(name.clone(), result);
                }
                let output = gpu.outputs()?;
                let counts = output.observer_samples;
                let clocks = counts.iter().all(|x| *x == (step + 1) as u64)
                    && raw["port"][4] == json!((step + 1) as f64)
                    && output.completed_steps == step + 1
                    && output.solve_counter == replay + 1;
                passed &= clocks;
                let mut cpu_checks = serde_json::Map::new();
                if replay == 0 {
                    cpu.advance(1).map_err(|e| format!("CPU advance {e:?}"))?;
                    let s = cpu.state();
                    let history = |electric: bool, values: &[f32]| {
                        let n = l.count(electric);
                        (0..2 * n)
                            .map(|i| {
                                f64::from(cpu.packed_cpml().map_or_else(
                                    || values[i],
                                    |p| {
                                        p.slot(&l, i % n, i / n, electric).map_or(0., |j| values[j])
                                    },
                                ))
                            })
                            .collect::<Vec<_>>()
                    };
                    let flat = vec![
                        ("e", s.e.iter().map(|x| f64::from(*x)).collect::<Vec<_>>()),
                        ("h", s.h.iter().map(|x| f64::from(*x)).collect()),
                        ("he", history(true, &s.he)),
                        ("hh", history(false, &s.hh)),
                        ("port", s.port.to_vec()),
                        ("skin_state", s.copper.clone()),
                        (
                            "mon_dft",
                            s.surface_dft.iter().flat_map(|z| [z.re, z.im]).collect(),
                        ),
                        ("history", s.history.iter().flatten().copied().collect()),
                        (
                            "dft",
                            s.port_dft.iter().flat_map(|z| [z.re, z.im]).collect(),
                        ),
                        (
                            "obs_dft",
                            s.observer_dft.iter().flat_map(|z| [z.re, z.im]).collect(),
                        ),
                    ];
                    for (name, values) in flat {
                        let expected = case["expected_cpu"][step]
                            .get(name)
                            .map_or_else(Vec::new, nums);
                        let result = compare(&values, &expected, 5e-13);
                        passed &= result["passed"] == true;
                        let gpu = compare(&nums(&raw[name]), &values, 1e-6);
                        passed &= gpu["passed"] == true;
                        cpu_checks.insert(
                            name.into(),
                            json!({"rust_cpu_vs_original_cpu":result,"rust_gpu_vs_rust_cpu":gpu}),
                        );
                    }
                    first.push(raw.clone());
                } else {
                    reset_exact &= first[step] == raw;
                }
                rows.push(json!({"replay":replay,"step":step+1,"clocks_exact":clocks,"completed_steps":output.completed_steps,"solve_counter":output.solve_counter,"native_cuda_comparison":comparisons,"cpu_comparison":cpu_checks,"raw":raw}));
            }
            if let Some(saved) = checkpoint {
                checkpoint_bytes = saved.retained_bytes();
                let before = read(&gpu)?;
                let timing = gpu.outputs()?.propagation_wall_s;
                gpu.restore(&saved)?;
                checkpoint_exact &= gpu.outputs()?.completed_steps == saved.completed_steps();
                gpu.advance(pulse.len() - saved.completed_steps())?;
                let after = gpu.outputs()?;
                checkpoint_exact &= before == read(&gpu)?
                    && after.solve_counter == 1
                    && after.propagation_wall_s >= timing;
            }
            let before = read(&gpu)?;
            let refused = gpu.advance(1).is_err();
            let unchanged = before == read(&gpu)?;
            passed &= refused && unchanged;
        }
        let terminal = gpu.checkpoint()?;
        let before = read(&gpu)?;
        gpu.reset()?;
        gpu.restore(&terminal)?;
        checkpoint_exact &= before == read(&gpu)?
            && gpu.outputs()?.solve_counter == 2
            && gpu.outputs()?.completed_steps == pulse.len()
            && gpu.restore_count() == 2
            && gpu.total_advanced_steps()
                == (2 * pulse.len() + pulse.len() - pulse.len() / 2) as u64;
        if foreign_checkpoint.is_none() {
            *foreign_checkpoint = Some(terminal);
        }
        Ok(
            json!({"passed":passed&&reset_exact&&checkpoint_exact&&foreign_refused,"reduced":reduced,"rank":rank,"nonzero":case["nonzero"],"packed_cpml":packed,"reset_bitwise_exact":reset_exact,"checkpoint_bitwise_exact":checkpoint_exact,"foreign_checkpoint_refused":foreign_refused,"checkpoint_bytes":checkpoint_bytes,"checkpoint_restores":gpu.restore_count(),"total_advanced_steps":gpu.total_advanced_steps(),"native_maps":map_readback,"preparation":preparation,"rows":rows,"allocation_bytes":allocated_bytes,"admission":admission}),
        )
    })();
    let close = gpu.close().map_err(|e| e.to_string());
    match result {
        Ok(mut row) => {
            row["explicit_close"] = json!(close);
            row["passed"] = json!(row["passed"] == true && close.is_ok());
            Ok(row)
        }
        Err(error) => Ok(
            json!({"passed":false,"error":error.to_string(),"explicit_close":close,"reduced":reduced,"nonzero":case["nonzero"]}),
        ),
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 7 {
        return Err("usage: hybrid_gpu_diagnostic YEE_PTX LOCAL_PTX HYBRID_PTX FIXTURE NEW_OUTPUT PREFLIGHT".into());
    }
    let out = Path::new(&args[5]);
    fs::create_dir(out)?;
    let pre: Value = serde_json::from_slice(&fs::read(&args[6])?)?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
    if pre["admitted"] != true
        || pre["device_name"]
            .as_str()
            .is_none_or(|x| !x.contains("5090"))
        || !(0. ..=300.).contains(&(now - pre["recorded_unix_s"].as_f64().ok_or("time")?))
    {
        return Err("fresh local5090 admission required".into());
    }
    let v: Value = serde_json::from_slice(&fs::read(&args[4])?)?;
    if v["schema"] != "metaclaw.hybrid-gpu-oracle/1" {
        return Err("bounded original native fixture required".into());
    }
    let ptx = [
        fs::read_to_string(&args[1])?,
        fs::read_to_string(&args[2])?,
        fs::read_to_string(&args[3])?,
    ];
    let started = Instant::now();
    let device = pre["device_index"].as_i64().ok_or("device")? as i32;
    let mut rows = Vec::new();
    let mut foreign_checkpoint = None;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
        for packed in [false, true] {
            for case in v["cases"].as_array().ok_or("cases")? {
                rows.push(run_case(
                    &ptx,
                    device,
                    &v,
                    case,
                    packed,
                    &mut foreign_checkpoint,
                )?);
            }
        }
        Ok(())
    }));
    let error = match outcome {
        Ok(Ok(())) => None,
        Ok(Err(e)) => Some(e.to_string()),
        Err(_) => Some("diagnostic panic retained".into()),
    };
    let pass = error.is_none() && !rows.is_empty() && rows.iter().all(|v| v["passed"] == true);
    let budget = rows
        .iter()
        .filter_map(|v| v["allocation_bytes"].as_u64())
        .max()
        .unwrap_or(0);
    let result = json!({"schema":"metaclaw.hybrid-gpu-shared-owner-diagnostic/1","passed":pass,"cases":rows,"allocation_bytes":budget,"error":error,"seconds_contexts_through_closes":started.elapsed().as_secs_f64(),"scope":"shared-owner small-grid graph parity only; no antenna, installed or rank qualification"});
    fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&result)?)?;
    println!(
        "{}",
        json!({"passed":pass,"allocation_bytes":budget,"error":result["error"],"case_closure_required":true})
    );
    if !pass {
        return Err("GPU parity failed; receipt retained".into());
    }
    Ok(())
}
