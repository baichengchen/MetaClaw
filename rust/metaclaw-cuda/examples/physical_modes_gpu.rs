//! Bounded physical rank-one mode proof. Requires a fresh coordinator admission.
//! No installed worker, Python numerical import, HFSS or remote dispatch.
use metaclaw_cuda::harp::{
    Outputs,
    modes::{GpuSelection, Ptx, Resources},
};
use metaclaw_harp::{
    direct::Direct,
    local_coupling::{
        hybrid::Hybrid,
        physical::PreparedRankOne,
        qualification::{Mode, SourceFloors},
    },
};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[path = "support/rank_one_fixture.rs"]
mod fixture;

fn arrays(o: &Outputs) -> Value {
    json!({"port":o.port,"port_dft":o.port_dft.iter().flat_map(|z|[z.re,z.im]).collect::<Vec<_>>(),"history":o.history,
        "observer_dft":o.observer_dft.iter().flat_map(|z|[z.re,z.im]).collect::<Vec<_>>(),"observer_samples":o.observer_samples,
        "surface_dft":o.surface_dft.iter().flat_map(|z|[z.re,z.im]).collect::<Vec<_>>(),"copper_state":o.copper_state,
        "copper_endpoint":o.copper_electric_endpoint,"port_endpoint":o.port_electric_endpoint,"zero_endpoint":o.zero_electric_endpoint})
}
fn compare(actual: &[f64], expected: &[f64]) -> Value {
    let mut delta = 0f64;
    let mut peak = 0f64;
    let mut error = 0f64;
    let mut norm = 0f64;
    for (&a, &b) in actual.iter().zip(expected) {
        delta = delta.max((a - b).abs());
        peak = peak.max(b.abs());
        error += (a - b).powi(2);
        norm += b * b;
    }
    let relative = delta / peak.max(1e-300);
    let nrmse = (error / norm.max(1e-300)).sqrt();
    json!({"count":actual.len(),"max_absolute":delta,"max_relative_to_peak":relative,"nrmse":nrmse,"passed":actual.len()==expected.len()&&actual.iter().chain(expected).all(|x|x.is_finite())&&relative<=1e-6&&nrmse<=1e-6})
}
fn one(
    model: &PreparedRankOne,
    ptx: &[String; 3],
    device: i32,
    packed: bool,
    expected_mode: Mode,
) -> Result<Value> {
    let steps = model.direct_config().pulse.len();
    let qualify_start = Instant::now();
    let selection = GpuSelection::qualify(
        model,
        Mode::Hybrid,
        SourceFloors {
            absolute_v_s: 1e-30,
            relative: 1e-8,
        },
        Ptx {
            fields: &ptx[0],
            local: &ptx[1],
            hybrid: &ptx[2],
        },
        Resources {
            device,
            maximum_allocation_bytes: 64 * 2usize.pow(20),
            packed_cpml: packed,
        },
    )?;
    let trials:Vec<_>=selection.trials().iter().map(|t|json!({"mode":format!("{:?}",t.mode),"admitted":t.admitted,"steps":t.completed_steps,"vs_direct_s":t.versus_direct.complex_s11_max,"vs_direct_fields":t.versus_direct.field_group_relative_max,"vs_hybrid_s":t.versus_hybrid.complex_s11_max,"vs_hybrid_fields":t.versus_hybrid.field_group_relative_max,"evaluation_close_s":t.measured_evaluation_s})).collect();
    let qualification_s = qualify_start.elapsed().as_secs_f64();
    let selected = selection.selected();
    let mut gpu = selection.resident()?;
    let bytes = gpu.allocated_bytes();
    let body = (|| -> Result<Value> {
        let partial_refused = gpu.outputs().is_err();
        gpu.advance(steps)?;
        let first = gpu.outputs()?;
        let counter1 = first.solve_counter;
        let readback = arrays(&first);
        let mut checks = serde_json::Map::new();
        let cpu = if selected == Mode::Direct {
            let mut run = Direct::new(model.direct_config_with(packed))
                .map_err(|e| format!("CPU Direct {e:?}"))?;
            run.advance(steps)
                .map_err(|e| format!("CPU Direct advance {e:?}"))?;
            run.into_state()
        } else {
            let plan = model
                .plan_with(packed)
                .map_err(|e| format!("CPU plan {e:?}"))?;
            let mut run = Hybrid::new(&plan, None).map_err(|e| format!("CPU Hybrid {e:?}"))?;
            run.advance(steps)
                .map_err(|e| format!("CPU Hybrid advance {e:?}"))?;
            run.into_state()
        };
        for (name, a, b) in [
            ("port", first.port.to_vec(), cpu.port.to_vec()),
            (
                "history",
                first.history.iter().flatten().copied().collect(),
                cpu.history.iter().flatten().copied().collect(),
            ),
            (
                "port_dft",
                first.port_dft.iter().flat_map(|z| [z.re, z.im]).collect(),
                cpu.port_dft.iter().flat_map(|z| [z.re, z.im]).collect(),
            ),
            (
                "observer_dft",
                first
                    .observer_dft
                    .iter()
                    .flat_map(|z| [z.re, z.im])
                    .collect(),
                cpu.observer_dft.iter().flat_map(|z| [z.re, z.im]).collect(),
            ),
            (
                "surface_dft",
                first
                    .surface_dft
                    .iter()
                    .flat_map(|z| [z.re, z.im])
                    .collect(),
                cpu.surface_dft.iter().flat_map(|z| [z.re, z.im]).collect(),
            ),
            (
                "copper_state",
                first.copper_state.clone(),
                cpu.copper.clone(),
            ),
        ] {
            checks.insert(name.into(), compare(&a, &b));
        }
        let observers = first.observer_samples == cpu.observer_samples;
        let native_propagation_s = first.propagation_gpu_s;
        gpu.reset()?;
        let reset_steps = gpu.completed_steps();
        gpu.advance(steps / 2)?;
        let incomplete_refused = gpu.outputs().is_err();
        gpu.advance(steps - steps / 2)?;
        let second = gpu.outputs()?;
        let reset_exact = readback == arrays(&second);
        let counter2 = second.solve_counter;
        let pass = selected == expected_mode
            && checks.values().all(|x| x["passed"] == true)
            && observers
            && counter1 == 1
            && counter2 == 2
            && reset_steps == 0
            && reset_exact
            && partial_refused
            && incomplete_refused;
        Ok(
            json!({"passed":pass,"selected":format!("{selected:?}"),"expected":format!("{expected_mode:?}"),"packed_cpml":packed,"steps":steps,"dt_s":model.direct_config().dt,
            "qualification_steps":selection.qualification_steps(),"qualification_wall_s":selection.qualification_wall_s(),"outer_qualification_s":qualification_s,"trials":trials,"local_trajectory_admitted":selection.local_trajectory_admitted(),
            "allocation_bytes":bytes,"comparisons":checks,"observer_counters_exact":observers,"fresh_counter":counter1,"reset_counter":counter2,"reset_bitwise_exact":reset_exact,"partial_output_refused":partial_refused&&incomplete_refused,"selected_native_propagation_s":native_propagation_s,"outputs":readback}),
        )
    })();
    let close = gpu.close();
    match body {
        Ok(mut value) => {
            value["explicit_close"] =
                json!(close.as_ref().map(|_| true).map_err(|e| e.to_string()));
            value["passed"] = json!(value["passed"] == true && close.is_ok());
            Ok(value)
        }
        Err(error) => Ok(
            json!({"passed":false,"error":error.to_string(),"explicit_close":close.map_err(|e|e.to_string()),"packed_cpml":packed}),
        ),
    }
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 6 {
        return Err(
            "usage: physical_modes_gpu YEE_PTX LOCAL_PTX HYBRID_PTX NEW_OUTPUT PREFLIGHT".into(),
        );
    }
    let out = Path::new(&args[4]);
    fs::create_dir(out)?;
    let pre: Value = serde_json::from_slice(&fs::read(&args[5])?)?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
    if pre["admitted"] != true
        || pre["device_name"]
            .as_str()
            .is_none_or(|x| !x.contains("5090"))
        || !(0. ..=300.).contains(&(now - pre["recorded_unix_s"].as_f64().ok_or("admission time")?))
    {
        return Err("fresh local5090 admission required".into());
    }
    let ptx = [
        fs::read_to_string(&args[1])?,
        fs::read_to_string(&args[2])?,
        fs::read_to_string(&args[3])?,
    ];
    let device = pre["device_index"].as_i64().ok_or("device")? as i32;
    let mut rows = Vec::new();
    let started = Instant::now();
    let result = (|| -> Result<()> {
        for (dt, steps, expected) in [(1e-12, 128, Mode::Direct), (0.5e-12, 256, Mode::Hybrid)] {
            let model = fixture::physical(dt, steps, None)?;
            for packed in [false, true] {
                rows.push(one(&model, &ptx, device, packed, expected)?);
            }
        }
        Ok(())
    })();
    let pass = result.is_ok() && rows.len() == 4 && rows.iter().all(|r| r["passed"] == true);
    fs::write(
        out.join("RESULT.json"),
        serde_json::to_vec_pretty(
            &json!({"schema":"metaclaw.harp.physical-gpu-mode-proof/1","passed":pass,"cases":rows,"error":result.err().map(|e|e.to_string()),"outer_s":started.elapsed().as_secs_f64(),"scope":"16cubed aligned SI rank-one source; two explicit Cu poles; unchanged original mode gates; contended correctness diagnostic, no scientific accuracy or installed acceptance"}),
        )?,
    )?;
    println!(
        "{}",
        json!({"passed":pass,"receipt":out.join("RESULT.json")})
    );
    if !pass {
        return Err("physical GPU proof failed; retained receipt".into());
    }
    Ok(())
}
