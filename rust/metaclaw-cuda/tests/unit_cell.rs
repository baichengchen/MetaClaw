//! HARP unit-cell solver on the CPU executor: arithmetic equivalence with the
//! periodic-cell solver, exact-reference sanity on coarse grids, and CUDA
//! against CPU when `METACLAW_UNIT_CELL_PTX` names the PTX module (native
//! admission). CPU results here are arithmetic checks, not qualification.
//!
//! Run with `cargo test -p metaclaw-cuda --locked --release --test unit_cell`.
use metaclaw_cuda::unit_cell::{CudaCellExecutor, HostCellExecutor};
use metaclaw_harp::aperture_tiles::Complex64;
use metaclaw_harp::periodic_cell;
use metaclaw_harp::unit_cell::exact::{airy_slab, metal_backed_slab};
use metaclaw_harp::unit_cell::request::parse;
use metaclaw_harp::unit_cell::run::CellExecutor;
use metaclaw_harp::unit_cell::solve::solve;
use serde_json::{Value, json};

fn request(
    pitch: f64,
    parts: Value,
    z_min: &str,
    z_ref: f64,
    frequencies: &[f64],
    mesh: Value,
) -> Value {
    json!({
        "schema": "metaclaw.harp-unit-cell/1",
        "cell": { "pitch_x_m": pitch, "pitch_y_m": pitch },
        "materials": [
            { "id": "d", "kind": "dielectric", "epsilon_r": 2.55, "loss_tangent": 0.0 },
            { "id": "lossy", "kind": "dielectric", "epsilon_r": 2.55, "loss_tangent": 0.01 },
            { "id": "m", "kind": "pec" }
        ],
        "parts": parts,
        "z_min": z_min,
        "excitation": { "incidence_theta_deg": 0, "polarizations": ["x", "y"], "reference_plane_z_m": z_ref },
        "frequencies_hz": frequencies,
        "mesh": mesh,
        "device": "cpu"
    })
}

fn complex(v: &Value) -> Vec<Complex64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|z| Complex64::new(z[0].as_f64().unwrap(), z[1].as_f64().unwrap()))
        .collect()
}

fn run(exec: &mut dyn CellExecutor, v: &Value) -> Value {
    let r = parse(v.to_string().as_bytes()).unwrap();
    solve(&r, exec, &mut |_, _| {}).unwrap()
}

#[test]
fn empty_cell_is_a_free_space_delay() {
    let f = [5.7e10, 6.4e10, 7.1e10];
    let v = request(
        0.001,
        json!([]),
        "open",
        0.002,
        &f,
        json!({ "cells_per_wavelength": 15, "cells_x": 2, "cells_y": 2 }),
    );
    let out = run(&mut HostCellExecutor::new(1), &v);
    for pol in ["x", "y"] {
        let s11 = complex(&out["polarizations"][pol]["s11"]);
        let s21 = complex(&out["polarizations"][pol]["s21"]);
        for (n, &f) in f.iter().enumerate() {
            let k0 = 2.0 * std::f64::consts::PI * f / 299_792_458.0;
            assert!(s11[n].norm() < 1e-9, "{pol} {f} {}", s11[n]);
            let exact = Complex64::from_polar(1.0, -k0 * 0.002);
            assert!((s21[n] - exact).norm() < 1e-9, "{pol} {f}");
        }
    }
}

#[test]
fn coarse_slabs_follow_the_exact_references() {
    let f = [5.7e10, 6.4e10, 7.1e10];
    let slab = json!([{ "id": "s", "shape": "box", "material": "d",
        "center_m": [0, 0, 0.0005], "size_m": [0.001, 0.001, 0.001] }]);
    let mesh = json!({ "cells_per_wavelength": 16, "cells_x": 1, "cells_y": 1 });
    let mut exec = HostCellExecutor::new(1);
    let open = run(
        &mut exec,
        &request(0.001, slab.clone(), "open", 0.002, &f, mesh.clone()),
    );
    let backed = run(&mut exec, &request(0.001, slab, "pec", 0.002, &f, mesh));
    for (n, &f) in f.iter().enumerate() {
        let (r, t) = airy_slab(2.55, 0.0, 0.001, 0.002, f);
        let s11 = complex(&open["polarizations"]["x"]["s11"])[n];
        let s21 = complex(&open["polarizations"]["x"]["s21"])[n];
        assert!((s11 - r).norm() < 0.03, "{f} {s11} {r}");
        assert!((s21 - t).norm() < 0.03, "{f} {s21} {t}");
        let g = metal_backed_slab(2.55, 0.0, 0.001, 0.002, f);
        let b = complex(&backed["polarizations"]["x"]["s11"])[n];
        assert!((b.norm() - 1.0).abs() < 2e-3, "{f} {b}");
        assert!((b / g).arg().abs() < 0.05, "{f} {b} {g}");
    }
    assert!(backed["polarizations"]["x"]["s21"].is_null());
}

/// The CPU unit-cell executor and the periodic-cell solver on the same grid
/// and time step: a lossy square column (one quarter of the cell), mirrored
/// in z (the periodic-cell wave travels +z, the unit-cell wave -z).
#[test]
fn square_column_equals_the_periodic_cell_solver() {
    let pitch = 0.001;
    let n = 4;
    let dz = pitch / n as f64;
    let h = 2.0 * dz;
    let clearance_cells = 6.0;
    let f = [5.5e10, 6.0e10, 6.5e10];
    let fc = 0.5 * (f[0] + f[2]);
    let cpml = 40;
    let cfl = 0.98;
    let ours = request(
        pitch,
        json!([{ "id": "c", "shape": "box", "material": "lossy",
            "center_m": [-0.25 * pitch, -0.25 * pitch, 0.5 * h],
            "size_m": [0.5 * pitch, 0.5 * pitch, h] }]),
        "open",
        h + clearance_cells * dz,
        &f,
        json!({ "cells_per_wavelength": 10, "cells_x": n, "cells_y": n, "dz_m": dz,
                "cfl": cfl, "cpml_cells": cpml }),
    );
    let mut ours = ours;
    ours["time"] = json!({ "decay_db": -160, "max_time_s": 2.0e-8 });
    let out = run(&mut HostCellExecutor::new(1), &ours);
    for pol in ["x", "y"] {
        let theirs = json!({
            "schema": "metaclaw.harp-periodic-cell-request/1",
            "frequencies_hz": f,
            "lattice": { "pitch_x_m": 0.5 * pitch, "pitch_y_m": 0.5 * pitch, "cells_x": 2, "cells_y": 2 },
            "heights_m": [h, 0.0, 0.0, 0.0],
            "material": { "epsilon_r": 2.55, "loss_tangent": 0.01, "loss_reference_hz": fc },
            "mesh": { "per_pitch_x": n / 2, "per_pitch_y": n / 2, "dz_m": dz },
            "domain": { "air_below_m": 18.0 * dz, "air_above_m": 18.0 * dz, "cpml_cells": cpml },
            "source": { "polarization": pol, "sigma_s": 1.2e-11, "delay_s": 7.2e-11, "carrier_hz": fc },
            "time": { "cfl": cfl, "min_time_s": 0.0, "max_time_s": 2.0e-8,
                      "decay_threshold": 1e-16, "check_interval_steps": 200 },
            "observation": { "exit_clearance_m": clearance_cells * dz,
                             "reflection_clearance_m": clearance_cells * dz,
                             "max_order_x": 0, "max_order_y": 0, "volume_loss": false,
                             "write_exit_plane": false },
            "threads": 1,
            "limits": { "max_yee_cells": 10000000, "max_wall_seconds": 600.0 }
        });
        let prepared = periodic_cell::prepare(theirs.to_string().as_bytes()).unwrap();
        assert_eq!(
            prepared.layout.dt.to_bits(),
            out["grid"]["dt_s"].as_f64().unwrap().to_bits()
        );
        let analysis = periodic_cell::run(&prepared, &mut |_| {}).unwrap();
        let freqs = analysis.result["frequencies"].as_array().unwrap();
        let s11 = complex(&out["polarizations"][pol]["s11"]);
        let s21 = complex(&out["polarizations"][pol]["s21"]);
        let co = if pol == "x" { "ex" } else { "ey" };
        for (k, &fk) in f.iter().enumerate() {
            let k0 = 2.0 * std::f64::consts::PI * fk / 299_792_458.0;
            let pick = |key: &str| -> Complex64 {
                let o = &freqs[k][key][0][co];
                Complex64::new(o[0].as_f64().unwrap(), o[1].as_f64().unwrap())
            };
            let t_theirs = pick("transmitted_orders");
            let r_theirs = pick("reflected_orders");
            let t_ours = s21[k] * Complex64::from_polar(1.0, k0 * (h + clearance_cells * dz));
            assert!(
                (t_ours - t_theirs).norm() < 1e-6,
                "{pol} {fk}: T {t_ours} vs {t_theirs}"
            );
            assert!(
                (s11[k] - r_theirs).norm() < 1e-6,
                "{pol} {fk}: R {} vs {r_theirs}",
                s11[k]
            );
        }
    }
}

/// CUDA against CPU on a small cell with a dielectric ring, a PEC sheet and
/// a PEC plane. Needs `METACLAW_UNIT_CELL_PTX` and a CUDA device.
#[test]
fn cuda_equals_cpu_when_the_ptx_module_is_named() {
    let Some(path) = std::env::var_os("METACLAW_UNIT_CELL_PTX") else {
        eprintln!("METACLAW_UNIT_CELL_PTX not set: CUDA parity skipped");
        return;
    };
    let ptx = std::fs::read_to_string(path).unwrap();
    let v = request(
        0.0025,
        json!([
            { "id": "s", "shape": "box", "material": "lossy",
              "center_m": [0, 0, 0.00025], "size_m": [0.0025, 0.0025, 0.0005] },
            { "id": "r", "shape": "ring", "material": "d", "center_m": [0, 0, 0.0006],
              "outer_radius_m": 0.0009, "inner_radius_m": 0.0005, "height_m": 0.0002,
              "gap_width_m": 0.0003, "rotation_z_deg": 30 },
            { "id": "p", "shape": "box", "material": "m",
              "center_m": [0, 0, 0.0005], "size_m": [0.0008, 0.0008, 0.0] }
        ]),
        "pec",
        0.001,
        &[6.0e10, 6.5e10],
        json!({ "cells_per_wavelength": 10, "min_cells_per_feature": 2 }),
    );
    let cpu = run(&mut HostCellExecutor::new(4), &v);
    let mut cuda = CudaCellExecutor::new(0, &ptx).unwrap();
    let gpu = run(&mut cuda, &v);
    let again = run(&mut cuda, &v);
    cuda.close().unwrap();
    assert_eq!(cpu["grid"]["steps"], gpu["grid"]["steps"]);
    for pol in ["x", "y"] {
        let a = complex(&cpu["polarizations"][pol]["s11"]);
        let b = complex(&gpu["polarizations"][pol]["s11"]);
        let c = complex(&again["polarizations"][pol]["s11"]);
        for k in 0..a.len() {
            assert!((a[k] - b[k]).norm() < 1e-10, "{pol}: {} vs {}", a[k], b[k]);
            assert_eq!(b[k], c[k]);
        }
    }
}
