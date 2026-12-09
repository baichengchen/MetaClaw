//! Same-scene transient and harmonic checks for the FDSWEEP point gate.
use metaclaw_cuda::{
    float64::{CudaNative, Mode},
    frequency_sweep::PointSession,
};
use metaclaw_harp::{
    copper_edit::C64,
    frequency_sweep::{
        point::{PointControls, PreparedPoint},
        request::RESULT_SCHEMA,
    },
    scene::ScenePlan,
};
use serde_json::{Value, json};
use std::{error::Error, fs, path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const FREQUENCIES: [f64; 3] = [7e9, 9e9, 11e9];
const DEVICE_CAP: usize = 8 << 30;

fn scene(cells: usize) -> Value {
    let h = 0.09 / cells as f64;
    let a: Vec<_> = (0..=cells).map(|i| i as f64 * h).collect();
    let (c, lo, hi) = (a[cells / 2], a[cells / 2 - 1], a[cells / 2 + 1]);
    let padding_cells = if cells > 100 { 10 } else { (cells / 12).max(1) };
    let span = (0.009 / h).round().max(3.0) as usize;
    json!({"schema":"metaclaw.antenna-scene/1","id":"fdsweep-dipole","revision":0,"name":"FDSWEEP dipole","units":"m",
        "provenance":{"scope":"same discrete operator comparison"},
        "materials":[],"dielectrics":[],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[lo,hi,a[cells/2-span],lo,c,c]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[lo,hi,hi,a[cells/2+span],c,c]}
        ],
        "initial_conductor_ids":[],
        "ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],
            "negative_conductor_ids":["negative"],"sheet_bounds_m":[lo,hi,lo,hi,c,c],
            "integration_line_m":[[c,hi,c],[c,lo,c]],"deembed_m":0}],
        "frequencies_hz":FREQUENCIES,
        "targets":[{"id":"band","start_hz":FREQUENCIES[0],"stop_hz":FREQUENCIES[2],"max_s11_db":-10,"weight":1}],
        "mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":padding_cells},
        "boundary":{"type":"open","padding_m":h * padding_cells as f64}})
}

fn source_dft(pulse: &[f64], dt: f64, f: f64) -> C64 {
    pulse
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            s * C64::from_polar(
                1.0,
                -std::f64::consts::TAU * (f * dt * (i as f64 + 0.5)).fract(),
            )
        })
        .sum()
}

fn s_values(o: &metaclaw_cuda::float64::Outputs) -> Vec<C64> {
    o.port_dft
        .chunks_exact(3)
        .map(|v| {
            let vmid = C64::new(v[0].re, v[0].im);
            let ri = 50.0 * C64::new(v[1].re, v[1].im);
            (vmid - ri) / (vmid + ri)
        })
        .collect()
}

fn same_native_bits(
    a: &metaclaw_harp::float64::executor::State,
    b: &metaclaw_harp::float64::executor::State,
) -> bool {
    let same = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits())
    };
    let same_complex = |a: &[metaclaw_harp::observe::Complex64],
                        b: &[metaclaw_harp::observe::Complex64]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
    };
    a.completed_steps == b.completed_steps
        && a.observer_samples == b.observer_samples
        && same(&a.e, &b.e)
        && same(&a.h, &b.h)
        && same(&a.he, &b.he)
        && same(&a.hh, &b.hh)
        && same(&a.port, &b.port)
        && same(a.history.as_flattened(), b.history.as_flattened())
        && same_complex(&a.port_dft, &b.port_dft)
        && same_complex(&a.observer_dft, &b.observer_dft)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if !(3..=6).contains(&args.len()) {
        return Err("usage: frequency_sweep_polish_gpu PTX NEW_OUTPUT [CELLS_PER_AXIS] [DURATION_NS] [DEVICE]".into());
    }
    let ptx = fs::read_to_string(&args[1])?;
    let output = Path::new(&args[2]);
    let cells: usize = args.get(3).map_or(Ok(120), |s| s.parse())?;
    let duration_ns: f64 = args.get(4).map_or(Ok(30.0), |s| s.parse())?;
    let device: i32 = args.get(5).map_or(Ok(0), |s| s.parse())?;
    if ![24, 100, 120].contains(&cells) || ![30.0, 60.0].contains(&duration_ns) {
        return Err("Point gate supports 120 or 100 cells per axis, or the 24-cell diagnostic, and 30 or 60 ns.".into());
    }
    let scene = scene(cells);
    let settings = json!({"duration_ns":duration_ns});
    let plan = ScenePlan::from_request(&scene, None, &settings)?;
    let prepared = plan.prepare_forward_f64(0)?;
    let case = json!({"scene":scene,"settings":settings});
    let context = PreparedPoint::scene_context(&case, &prepared)?;
    let config = prepared.rank_one_config()?;
    let steps = prepared.pulse.len();
    let trunc = steps / 4;
    let replay_steps = 2000.min(trunc);
    let ne = prepared.mesh.layout.count(true);
    fs::create_dir(output)?;
    let mut native = CudaNative::new(Mode::Direct(&config), &ptx, device, DEVICE_CAP)?;
    let native_result = (|| -> Result<_> {
        native.enable_field_dft(&FREQUENCIES)?;
        let allocated = native.allocated_bytes();
        native.advance(replay_steps, || false)?;
        let replay_reference = native.diagnostic_state()?;
        native.advance(trunc - replay_steps, || false)?;
        let x_trunc = native.field_dft()?;
        native.advance(steps * 4 / 5 - trunc, || false)?;
        let prefix = s_values(&native.outputs()?);
        native.advance(steps - steps * 4 / 5, || false)?;
        let x_full = native.field_dft()?;
        let full = native.outputs()?;
        let reference = s_values(&full);
        let drift = reference
            .iter()
            .zip(prefix)
            .map(|(&a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        Ok((
            x_trunc,
            x_full,
            reference,
            drift,
            full.propagation_gpu_s,
            full.propagation_wall_s,
            allocated,
            replay_reference,
        ))
    })();
    let cleanup = native.close();
    let (x_trunc, x_full, reference, drift, gpu_s, wall_s, allocated, replay_reference) =
        native_result?;
    cleanup?;
    let mut off = CudaNative::new(Mode::Direct(&config), &ptx, device, DEVICE_CAP)?;
    let off_result = (|| -> Result<_> {
        off.advance(replay_steps, || false)?;
        Ok(same_native_bits(
            &off.diagnostic_state()?,
            &replay_reference,
        ))
    })();
    let cleanup = off.close();
    let dft_off_bit_identical = off_result?;
    cleanup?;
    drop(replay_reference);

    let mut rows = Vec::new();
    let mut session = None::<PointSession>;
    let body = (|| -> Result<()> {
        for (k, &frequency) in FREQUENCIES.iter().enumerate() {
            let booking = Instant::now();
            let point = PreparedPoint::from_context(&context, frequency, 40_000_000)?;
            if let Some(s) = &mut session {
                s.update_point(&point)?;
            } else {
                session = Some(PointSession::new(&point, &ptx, device, DEVICE_CAP)?);
            }
            let setup_seconds = booking.elapsed().as_secs_f64();
            let session = session.as_mut().expect("prepared frequency");
            let x0 = point.reduced_from_native(
                &x_trunc[k * ne..(k + 1) * ne],
                source_dft(&prepared.pulse[..trunc], prepared.dt, frequency),
            )?;
            let xf = point.reduced_from_native(
                &x_full[k * ne..(k + 1) * ne],
                source_dft(&prepared.pulse, prepared.dt, frequency),
            )?;
            let full_residual = point.relative_residual(&point.rhs, &xf)?;
            let trunc_residual = point.relative_residual(&point.rhs, &x0)?;
            let mut modes = serde_json::Map::new();
            for (name, guess, max_iterations, recycled) in [
                ("R1", Some(x0.as_slice()), 50000, 4),
                ("R0", Some(x0.as_slice()), 50000, 0),
                ("R2", None, 5000, 0),
            ] {
                let controls = PointControls {
                    max_iterations,
                    ..PointControls::default()
                };
                let (receipt, solution) =
                    session.solve_with_basis(&point.rhs, guess, controls, recycled)?;
                let s = point.s11(&solution)?;
                modes.insert(name.into(), json!({
                    "frequency_hz":frequency,"s11":[s.re,s.im],"converged":receipt.converged,"reason":receipt.reason,
                    "iterations":receipt.iterations,"restarts":receipt.restarts,"operator_applications":receipt.operator_applications,
                    "device_bytes":receipt.owned_device_bytes,"wall_seconds":receipt.wall_seconds,
                    "true_relative_residual_device":receipt.true_relative_residual,"true_relative_residual_cpu":receipt.true_relative_residual_cpu,
                    "transient_dft_relative_residual":full_residual,"truncated_dft_relative_residual":trunc_residual,
                    "initial_relative_residual":receipt.initial_relative_residual,"recycled_vectors":receipt.recycled_vectors,
                    "host_to_device_bytes":receipt.host_to_device_bytes,"device_to_host_bytes":receipt.device_to_host_bytes,
                    "maximum_complex_s_error":(s-reference[k]).norm()
                }));
            }
            rows.push(
                json!({"frequency_hz":frequency,"preparation_seconds":setup_seconds,"modes":modes}),
            );
            fs::write(
                output.join("POINTS.json"),
                serde_json::to_vec_pretty(&rows)?,
            )?;
        }
        Ok(())
    })();
    let cleanup = session.map(PointSession::close).transpose();
    body?;
    cleanup?;
    let passed = (1_000_000..=5_000_000).contains(&cells.pow(3))
        && drift <= 1e-6
        && rows.iter().all(|row| {
            let r = &row["modes"]["R1"];
            r["converged"] == true
                && r["true_relative_residual_cpu"]
                    .as_f64()
                    .is_some_and(|v| v <= 1e-8)
                && r["maximum_complex_s_error"]
                    .as_f64()
                    .is_some_and(|v| v <= 1e-4)
        });
    let result = json!({"schema":RESULT_SCHEMA,"status":if passed {"passed"} else {"failed"},
        "cells":cells.pow(3),"dt_s":prepared.dt,"transient_steps":steps,"truncated_steps":trunc,
        "transient_device_bytes":allocated,"transient_gpu_seconds":gpu_s,"transient_wall_seconds":wall_s,
        "transient_reference_drift":drift,"transient_reference_converged":drift<=1e-6,
        "dft_off_bit_identical":dft_off_bit_identical,"dft_off_compared_steps":replay_steps,
        "supported_physics":["PEC","isotropic conductivity","recursive CPML","one 50 ohm rank-one port"],
        "ignored_monitors":prepared.observer.is_some() || prepared.radiation.is_some(),"point_polish":rows});
    fs::write(
        output.join("RESULT.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    println!(
        "{}",
        json!({"status":result["status"],"dft_off_bit_identical":dft_off_bit_identical,
        "transient_reference_drift":drift})
    );
    Ok(())
}
