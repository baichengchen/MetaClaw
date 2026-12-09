//! HARP periodic-cell Direct solver: contract refusals, vacuum identity, the
//! exact Airy slab in both polarisations, supercell/symmetry invariances,
//! thread invariance, lossless power conservation with propagating
//! diffraction orders, multi-frequency indexing, the binary dumps, the
//! worker's error.json path and the hazard warnings.
//!
//! Run with `cargo test -p metaclaw-harp --locked --release periodic_cell`.
use metaclaw_harp::periodic_cell::{self, layout::C0};
use rustfft::num_complex::Complex64;
use serde_json::{Value, json};
use std::path::PathBuf;

const PITCH: f64 = 6.245676208333333e-4;
const F0: f64 = 6.0e10;

fn base(cells_x: usize, cells_y: usize, heights: Vec<f64>) -> Value {
    json!({
        "schema": "metaclaw.harp-periodic-cell-request/1",
        "label": "test",
        "frequencies_hz": [F0],
        "lattice": {"pitch_x_m": PITCH, "pitch_y_m": PITCH, "cells_x": cells_x, "cells_y": cells_y},
        "heights_m": heights,
        "material": {"epsilon_r": 2.57, "loss_tangent": 0.015, "loss_reference_hz": F0},
        "mesh": {"per_pitch_x": 2, "per_pitch_y": 2, "dz_m": 1.0e-4},
        "domain": {"air_below_m": 0.003, "air_above_m": 0.003, "cpml_cells": 16},
        "source": {"polarization": "x", "sigma_s": 3.0e-11, "delay_s": 1.5e-10, "carrier_hz": F0},
        "time": {"cfl": 0.9, "min_time_s": 4.0e-10, "max_time_s": 2.0e-9,
                 "decay_threshold": 1.0e-7, "check_interval_steps": 200},
        "observation": {"exit_clearance_m": 0.001, "reflection_clearance_m": 0.001,
                        "max_order_x": 2, "max_order_y": 2,
                        "volume_loss": true, "write_exit_plane": false},
        "threads": 1,
        "limits": {"max_yee_cells": 2_000_000_000u64, "max_wall_seconds": 3600}
    })
}

fn solve(v: &Value) -> periodic_cell::Analysis {
    let p = periodic_cell::prepare(&serde_json::to_vec(v).unwrap()).expect("admitted");
    periodic_cell::run(&p, &mut |_| {}).expect("run")
}

fn refusal(v: &Value) -> String {
    match periodic_cell::prepare(&serde_json::to_vec(v).unwrap()) {
        Ok(_) => panic!("request was admitted"),
        Err(e) => e,
    }
}

fn c(v: &Value) -> Complex64 {
    Complex64::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
}

fn cells(result: &Value, key: &str) -> Vec<Complex64> {
    result["frequencies"][0][key]
        .as_array()
        .unwrap()
        .iter()
        .map(c)
        .collect()
}

fn power(result: &Value, key: &str) -> f64 {
    result["frequencies"][0]["power"][key].as_f64().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "metaclaw-periodic-cell-test-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn periodic_cell_contract_refusals() {
    let ok = base(1, 1, vec![0.002]);
    assert!(periodic_cell::prepare(&serde_json::to_vec(&ok).unwrap()).is_ok());

    let mut v = ok.clone();
    v["mesh"]["extra"] = json!(1);
    assert!(
        refusal(&v).contains("unknown field `extra`"),
        "{}",
        refusal(&v)
    );
    let mut v = ok.clone();
    v["surprise"] = json!(true);
    assert!(refusal(&v).contains("unknown field `surprise`"));

    let mut v = ok.clone();
    v["schema"] = json!("metaclaw.harp-periodic-cell-request/2");
    assert!(refusal(&v).starts_with("schema:"));

    let mut v = ok.clone();
    v["heights_m"] = json!([0.001, 0.002]);
    assert!(refusal(&v).contains("expected cells_x*cells_y = 1"));

    let text = serde_json::to_string(&ok)
        .unwrap()
        .replace("\"cfl\":0.9", "\"cfl\":1e999");
    let e = periodic_cell::prepare(text.as_bytes())
        .err()
        .expect("refused");
    assert!(!e.is_empty());
    let mut v = ok.clone();
    v["time"]["cfl"] = json!("0.9");
    assert!(refusal(&v).contains("time.cfl: expected a number"));

    let mut v = ok.clone();
    v["limits"]["max_yee_cells"] = json!(100);
    assert!(refusal(&v).contains("limits.max_yee_cells"));

    let mut v = ok.clone();
    v["frequencies_hz"] = json!([1.0e9]);
    assert!(refusal(&v).contains("normalised source spectrum"));

    let mut v = ok.clone();
    v["observation"]["exit_height_m"] = json!(0.0021);
    assert!(refusal(&v).contains("exit_height_m"));

    // Existing output directory: refused with exit code 2 and nothing written.
    let dir = scratch("exists");
    let req = dir.join("request.json");
    std::fs::write(&req, serde_json::to_vec(&ok).unwrap()).unwrap();
    let out = dir.join("out");
    std::fs::create_dir(&out).unwrap();
    let e = periodic_cell::run_worker(&req, &out, &mut |_| {}).unwrap_err();
    assert_eq!(e.exit_code, 2);
    assert!(e.message.contains("already exists"));
    assert!(!out.join("result.json").exists());
    let mut v = ok.clone();
    v["bogus"] = json!(0);
    std::fs::write(&req, serde_json::to_vec(&v).unwrap()).unwrap();
    let fresh = dir.join("fresh");
    let e = periodic_cell::run_worker(&req, &fresh, &mut |_| {}).unwrap_err();
    assert_eq!(e.exit_code, 2);
    assert!(!fresh.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn periodic_cell_vacuum_is_identity() {
    let r = solve(&base(2, 3, vec![0.0; 6])).result;
    for t in cells(&r, "cell_transmission_co") {
        assert!((t - 1.0).norm() <= 1e-9, "{t}");
    }
    for t in cells(&r, "cell_transmission_cross") {
        assert!(t.norm() <= 1e-9, "{t}");
    }
    assert!((power(&r, "transmitted") - 1.0).abs() <= 1e-9);
    assert!(power(&r, "reflected").abs() < 1e-12);
    assert_eq!(power(&r, "absorbed_volume"), 0.0);
}

fn airy(h: f64, f: f64) -> (Complex64, Complex64) {
    let j = Complex64::new(0.0, 1.0);
    let n = (Complex64::new(2.57, 0.0) * Complex64::new(1.0, -0.015)).sqrt();
    let k0 = 2.0 * std::f64::consts::PI * f / C0;
    let e = (-j * k0 * n * h).exp();
    let e2 = e * e;
    let den = (n + 1.0).powi(2) - (n - 1.0).powi(2) * e2;
    let t = 4.0 * n * e / den;
    let r = (1.0 - n * n) * (1.0 - e2) / den;
    (t * (j * k0 * h).exp(), r)
}

fn slab(h: f64) -> Value {
    let mut v = base(1, 1, vec![h]);
    v["mesh"] = json!({"per_pitch_x": 1, "per_pitch_y": 1, "dz_m": 5.0e-5});
    v["domain"] = json!({"air_below_m": 0.004, "air_above_m": 0.006, "cpml_cells": 24});
    v["observation"]["exit_clearance_m"] = json!(0.0015);
    v["observation"]["reflection_clearance_m"] = json!(0.0015);
    v["observation"]["write_volume_fields"] = json!(true);
    v
}

#[test]
fn periodic_cell_uniform_slab_matches_airy() {
    for h in [0.002, 0.005] {
        let a = solve(&slab(h));
        let r = &a.result;
        let t = cells(r, "cell_transmission_co")[0];
        let (t_exact, r_exact) = airy(h, F0);
        let (tr, re, ab, cl) = (
            power(r, "transmitted"),
            power(r, "reflected"),
            power(r, "absorbed_volume"),
            power(r, "closure"),
        );
        eprintln!(
            "h={h}: t={t:.6} exact={t_exact:.6} |dt|={:.3e} T={tr:.6} |t|^2={:.6} R={re:.6} |r|^2={:.6} A={ab:.6} closure={cl:.3e}",
            (t - t_exact).norm(),
            t_exact.norm_sqr(),
            r_exact.norm_sqr()
        );
        assert!((t - t_exact).norm() <= 5e-3, "t {t} vs {t_exact}");
        assert!((re - r_exact.norm_sqr()).abs() <= 5e-3, "R {re}");
        assert!(cl.abs() <= 3e-3, "closure {cl}");

        // Addendum 1: the volume dump's co-polar base-plane field equals 1 + r.
        let bytes = a.volume.as_ref().expect("volume dump");
        let sz = r["grid"]["structure_cells_z"].as_u64().unwrap() as usize;
        assert_eq!(bytes.len(), 16 * (3 * sz + 2));
        let at = |n: usize| {
            let f = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
            Complex64::new(f(16 * n), f(16 * n + 8))
        };
        let base_ex = at(0);
        eprintln!(
            "h={h}: volume Ex(base)={base_ex:.6} 1+r={:.6}",
            1.0 + r_exact
        );
        assert!((base_ex - (1.0 + r_exact)).norm() <= 5e-3, "{base_ex}");
        for n in sz + 1..3 * sz + 2 {
            assert!(
                at(n).norm() <= 1e-9,
                "cross/normal component {n}: {}",
                at(n)
            );
        }
    }
}

#[test]
fn periodic_cell_volume_dft_stride_is_exact() {
    // The decimated volume DFT (absorbed power, volume dump) agrees with the
    // every-step DFT.
    let v = slab(0.002);
    let mut p = periodic_cell::prepare(&serde_json::to_vec(&v).unwrap()).unwrap();
    assert!(p.volume_dft_stride > 1, "stride {}", p.volume_dft_stride);
    let a = periodic_cell::run(&p, &mut |_| {}).unwrap();
    p.volume_dft_stride = 1;
    let b = periodic_cell::run(&p, &mut |_| {}).unwrap();
    let (pa, pb) = (
        power(&a.result, "absorbed_volume"),
        power(&b.result, "absorbed_volume"),
    );
    eprintln!(
        "absorbed stride {}: {pa:.9} stride 1: {pb:.9}",
        a.result["grid"]["volume_dft_stride"]
    );
    assert!((pa - pb).abs() <= 1e-6);
    let (va, vb) = (a.volume.unwrap(), b.volume.unwrap());
    let mut worst = 0.0f64;
    for (x, y) in va.chunks(8).zip(vb.chunks(8)) {
        let (x, y) = (
            f64::from_le_bytes(x.try_into().unwrap()),
            f64::from_le_bytes(y.try_into().unwrap()),
        );
        worst = worst.max((x - y).abs());
    }
    eprintln!("volume dump max |difference| {worst:.3e}");
    assert!(worst <= 1e-6);
}

#[test]
fn periodic_cell_supercell_equals_unit_cell() {
    let one = solve(&base(1, 1, vec![0.002])).result;
    let many = solve(&base(3, 2, vec![0.002; 6])).result;
    let t1 = cells(&one, "cell_transmission_co")[0];
    for t in cells(&many, "cell_transmission_co") {
        assert!((t - t1).norm() <= 1e-9, "{t} vs {t1}");
    }
}

#[test]
fn periodic_cell_mirror_and_y_invariance() {
    let pattern = [0.001, 0.0025, 0.0018, 0.0006];
    let mirror: Vec<f64> = pattern.iter().rev().copied().collect();
    let mut a = base(4, 1, pattern.to_vec());
    a["mesh"]["per_pitch_y"] = json!(1);
    let mut b = a.clone();
    b["heights_m"] = json!(mirror);
    let ta = cells(&solve(&a).result, "cell_transmission_co");
    let tb = cells(&solve(&b).result, "cell_transmission_co");
    for ix in 0..4 {
        assert!(
            (ta[ix] - tb[3 - ix]).norm() <= 1e-9,
            "{ix}: {} vs {}",
            ta[ix],
            tb[3 - ix]
        );
    }
    let mut y = base(4, 2, [pattern, pattern].concat());
    y["mesh"]["per_pitch_y"] = json!(2);
    let r = solve(&y).result;
    let ty = cells(&r, "cell_transmission_co");
    let tx = cells(&r, "cell_transmission_cross");
    for ix in 0..4 {
        assert!((ty[ix] - ty[ix + 4]).norm() <= 1e-9);
        assert!(tx[ix].norm() <= 1e-9, "cross {}", tx[ix]);
    }
}

fn strip_performance(mut v: Value) -> Value {
    v.as_object_mut().unwrap().remove("performance");
    v
}

#[test]
fn periodic_cell_thread_count_is_bitwise_invariant() {
    let heights = vec![
        0.001, 0.002, 0.0015, 0.0005, 0.0025, 0.0, 0.0012, 0.0018, 0.0007,
    ];
    let mut one = base(3, 3, heights);
    one["observation"]["write_exit_plane"] = json!(true);
    one["observation"]["write_volume_fields"] = json!(true);
    // nx = 6: 5 threads gives an uneven partition (one thread owns 2 slabs).
    let a = solve(&one);
    let ra = serde_json::to_string(&strip_performance(a.result)).unwrap();
    for threads in [2, 3, 5] {
        let mut v = one.clone();
        v["threads"] = json!(threads);
        let b = solve(&v);
        assert_eq!(b.result["performance"]["threads"], json!(threads));
        let rb = serde_json::to_string(&strip_performance(b.result)).unwrap();
        assert_eq!(ra, rb, "threads {threads}");
        assert_eq!(a.exit_plane, b.exit_plane, "threads {threads}");
        assert_eq!(a.volume, b.volume, "threads {threads}");
    }
}

#[test]
fn periodic_cell_lossless_grating_conserves_power() {
    let heights: Vec<f64> = [vec![0.003; 6], vec![0.001; 6]].concat();
    for pol in ["x", "y"] {
        let mut v = base(12, 1, heights.clone());
        v["material"]["loss_tangent"] = json!(0.0);
        v["mesh"] = json!({"per_pitch_x": 4, "per_pitch_y": 1, "dz_m": 1.0e-4});
        v["source"]["polarization"] = json!(pol);
        v["observation"]["max_order_y"] = json!(0);
        let r = solve(&v).result;
        let (t, rf) = (power(&r, "transmitted"), power(&r, "reflected"));
        let f = &r["frequencies"][0];
        let sum = |key: &str| -> (f64, usize) {
            let mut s = 0.0;
            let mut n = 0;
            for o in f[key].as_array().unwrap() {
                if o["propagating"].as_bool().unwrap() {
                    s += o["power"].as_f64().unwrap();
                    n += 1;
                }
            }
            (s, n)
        };
        let (ts, tn) = sum("transmitted_orders");
        let (rs, rn) = sum("reflected_orders");
        eprintln!(
            "pol {pol}: T={t:.6} R={rf:.6} T+R-1={:.3e} orders T={ts:.6} ({tn}) R={rs:.6} ({rn}) steps={} reason={}",
            t + rf - 1.0,
            r["grid"]["steps"],
            r["termination"]["reason"]
        );
        assert_eq!(tn, 3);
        assert_eq!(rn, 3);
        assert!((t + rf - 1.0).abs() <= 5e-3);
        assert!((ts - t).abs() <= 5e-3);
        assert!((rs - rf).abs() <= 5e-3);
        assert!(power(&r, "absorbed_volume").abs() == 0.0);
    }
}

fn complex_at(bytes: &[u8], n: usize) -> Complex64 {
    let f = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    Complex64::new(f(16 * n), f(16 * n + 8))
}

#[test]
fn periodic_cell_refuses_abrupt_source_and_absurd_dz() {
    let mut v = base(1, 1, vec![0.002]);
    v["source"]["delay_s"] = json!(1.0e-10);
    let e = refusal(&v);
    assert!(e.starts_with("source.delay_s:"), "{e}");
    let mut v = base(1, 1, vec![0.002]);
    v["mesh"]["dz_m"] = json!(1.0e-25);
    let e = refusal(&v);
    assert!(e.starts_with("mesh.dz_m:"), "{e}");
}

#[test]
fn periodic_cell_y_polarised_slab_matches_airy() {
    let h = 0.002;
    let mut x = slab(h);
    x["observation"]["write_volume_fields"] = json!(false);
    let mut y = x.clone();
    y["source"]["polarization"] = json!("y");
    let (rx, ry) = (solve(&x).result, solve(&y).result);
    let (t_exact, r_exact) = airy(h, F0);
    let t = cells(&ry, "cell_transmission_co")[0];
    let (re, cl) = (power(&ry, "reflected"), power(&ry, "closure"));
    eprintln!(
        "y-pol h={h}: t={t:.6} exact={t_exact:.6} |dt|={:.3e} R={re:.6} closure={cl:.3e}",
        (t - t_exact).norm()
    );
    assert!((t - t_exact).norm() <= 5e-3, "t {t} vs {t_exact}");
    assert!((re - r_exact.norm_sqr()).abs() <= 5e-3, "R {re}");
    assert!(cl.abs() <= 3e-3, "closure {cl}");
    let tx = cells(&rx, "cell_transmission_co")[0];
    assert!((t - tx).norm() <= 1e-12, "{t} vs {tx}");
    assert!(cells(&ry, "cell_transmission_cross")[0].norm() <= 1e-12);
    // Normalised H of a y-polarised +z wave is divided by the reference
    // partner Hx, whose ratio to E_y is negative.
    let f = &ry["frequencies"][0];
    let h_exit = c(&f["reference"]["h_exit"]);
    let e_exit = c(&f["reference"]["e_exit"]);
    assert!((e_exit / h_exit).re < 0.0);
    // absorbed_volume carries the cos(w dt/2) time-staggering factor.
    let p = &f["power"];
    let stagger =
        (2.0 * std::f64::consts::PI * F0 * ry["grid"]["dt_s"].as_f64().unwrap() * 0.5).cos();
    let (a, a0) = (
        p["absorbed_volume"].as_f64().unwrap(),
        p["absorbed_volume_uncorrected"].as_f64().unwrap(),
    );
    assert_eq!(a, a0 * stagger);
    assert!(a < a0);
}

#[test]
fn periodic_cell_multi_frequency_blocks_match_single_runs() {
    let heights = vec![0.001, 0.0025, 0.0018, 0.0006];
    let mut three = base(2, 2, heights);
    three["frequencies_hz"] = json!([5.7e10, F0, 6.3e10]);
    three["observation"]["write_exit_plane"] = json!(true);
    three["observation"]["write_volume_fields"] = json!(true);
    let a = solve(&three);
    let (ea, va) = (a.exit_plane.unwrap(), a.volume.unwrap());
    let (nx, ny) = (4usize, 4usize);
    let sz = a.result["grid"]["structure_cells_z"].as_u64().unwrap() as usize;
    let (eb, vb) = (4 * nx * ny * 16, (3 * sz + 2) * nx * ny * 16);
    assert_eq!(ea.len(), 3 * eb);
    assert_eq!(va.len(), 3 * vb);
    for (k, f) in [5.7e10, F0, 6.3e10].into_iter().enumerate() {
        let mut one = three.clone();
        one["frequencies_hz"] = json!([f]);
        let b = solve(&one);
        assert_eq!(a.result["grid"]["steps"], b.result["grid"]["steps"]);
        assert_eq!(
            serde_json::to_string(&a.result["frequencies"][k]).unwrap(),
            serde_json::to_string(&b.result["frequencies"][0]).unwrap(),
            "frequency block {k}"
        );
        assert_eq!(&ea[k * eb..(k + 1) * eb], &b.exit_plane.unwrap()[..]);
        assert_eq!(&va[k * vb..(k + 1) * vb], &b.volume.unwrap()[..]);
    }
}

/// Unit-cell mean of dump block `comp` (0 ex, 1 ey) with half weights on
/// footprint boundaries, recomputed independently of the solver.
fn dump_cell_means(
    bytes: &[u8],
    comp: usize,
    (nx, ny): (usize, usize),
    (ppx, ppy): (usize, usize),
    (cx, cy): (usize, usize),
) -> Vec<Complex64> {
    // Ex sits at (i + 1/2, j), Ey at (i, j + 1/2); positions in half cells.
    let (ox, oy) = if comp == 0 { (1, 0) } else { (0, 1) };
    let weights = |x2: usize, per: usize, cells: usize| -> Vec<(usize, f64)> {
        let span = 2 * per;
        let c = (x2 / span) % cells;
        if x2.is_multiple_of(span) {
            vec![(c, 0.5), ((c + cells - 1) % cells, 0.5)]
        } else {
            vec![(c, 1.0)]
        }
    };
    let mut sum = vec![Complex64::new(0.0, 0.0); cx * cy];
    let mut w = vec![0.0; cx * cy];
    for j in 0..ny {
        for i in 0..nx {
            let v = complex_at(bytes, comp * nx * ny + j * nx + i);
            for (a, wa) in weights(2 * i + ox, ppx, cx) {
                for (b, wb) in weights(2 * j + oy, ppy, cy) {
                    sum[a + cx * b] += v * (wa * wb);
                    w[a + cx * b] += wa * wb;
                }
            }
        }
    }
    for weight in &w {
        assert!((weight - (ppx * ppy) as f64).abs() < 1e-12);
    }
    sum.iter().zip(&w).map(|(s, w)| s / w).collect()
}

#[test]
fn periodic_cell_worker_dumps_match_cell_transmission() {
    let dir = scratch("dumps");
    for pol in ["x", "y"] {
        let heights = vec![0.001, 0.0025, 0.0018, 0.0006, 0.0021, 0.0];
        let mut v = base(3, 2, heights);
        v["source"]["polarization"] = json!(pol);
        v["observation"]["write_exit_plane"] = json!(true);
        v["observation"]["write_volume_fields"] = json!(true);
        let req = dir.join(format!("request_{pol}.json"));
        std::fs::write(&req, serde_json::to_vec(&v).unwrap()).unwrap();
        let out = dir.join(format!("out_{pol}"));
        let r = periodic_cell::run_worker(&req, &out, &mut |_| {}).expect("run");
        let (nx, ny) = (6usize, 4usize);
        let sz = r["grid"]["structure_cells_z"].as_u64().unwrap() as usize;
        let exit = std::fs::read(out.join("exit_plane.f64")).unwrap();
        let volume = std::fs::read(out.join("volume_e.f64")).unwrap();
        assert_eq!(exit.len(), 4 * nx * ny * 16);
        assert_eq!(volume.len(), (3 * sz + 2) * nx * ny * 16);
        assert_eq!(r["exit_plane_file"], json!("exit_plane.f64"));
        assert_eq!(r["volume_file"], json!("volume_e.f64"));
        let (co, cross) = if pol == "x" { (0, 1) } else { (1, 0) };
        for (key, comp) in [
            ("cell_transmission_co", co),
            ("cell_transmission_cross", cross),
        ] {
            let want = cells(&r, key);
            let got = dump_cell_means(&exit, comp, (nx, ny), (2, 2), (3, 2));
            for (a, b) in want.iter().zip(&got) {
                assert!((a - b).norm() <= 1e-13, "{pol} {key}: {a} vs {b}");
            }
        }
        assert!(!out.join("error.json").exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn periodic_cell_worker_writes_error_json_after_creating_the_directory() {
    let dir = scratch("error");
    let mut v = base(1, 1, vec![0.002]);
    v["limits"]["max_wall_seconds"] = json!(1.0e-9);
    v["time"]["check_interval_steps"] = json!(1);
    let req = dir.join("request.json");
    let bytes = serde_json::to_vec(&v).unwrap();
    std::fs::write(&req, &bytes).unwrap();
    let out = dir.join("out");
    let e = periodic_cell::run_worker(&req, &out, &mut |_| {}).unwrap_err();
    assert_eq!(e.exit_code, 1);
    let err: Value =
        serde_json::from_slice(&std::fs::read(out.join("error.json")).unwrap()).unwrap();
    assert_eq!(err["schema"], json!("metaclaw.harp-periodic-cell-error/1"));
    assert!(
        err["error"]
            .as_str()
            .unwrap()
            .contains("limits.max_wall_seconds"),
        "{err}"
    );
    assert_eq!(std::fs::read(out.join("request.json")).unwrap(), bytes);
    assert!(!out.join("result.json").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

fn warnings(r: &Value) -> Vec<String> {
    r["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn periodic_cell_hazard_warnings() {
    // Clean: a unit-cell slab that decays reports no warning.
    let clean = solve(&base(1, 1, vec![0.002])).result;
    assert_eq!(clean["termination"]["reason"], json!("decayed"));
    assert!(warnings(&clean).is_empty(), "{:?}", warnings(&clean));
    let t = &clean["termination"];
    assert_eq!(
        t["truncation_amplitude_estimate"].as_f64().unwrap(),
        t["energy_ratio"].as_f64().unwrap().sqrt()
    );
    let o = &clean["frequencies"][0]["transmitted_orders"][0];
    assert!(o["q"].is_f64() && o["near_cutoff"].is_boolean() && o["aliased"].is_boolean());

    // A 16-cell period is exactly 2 wavelengths at 60 GHz; max_order_x 1 does
    // not list the grazing order +-2, yet the period is reported.
    let heights: Vec<f64> = (0..16).map(|i| 0.0005 * (i % 8) as f64).collect();
    let mut v = base(16, 1, heights);
    v["mesh"] = json!({"per_pitch_x": 1, "per_pitch_y": 1, "dz_m": 1.0e-4});
    v["observation"]["max_order_x"] = json!(1);
    v["observation"]["max_order_y"] = json!(0);
    v["time"]["max_time_s"] = json!(6.0e-10);
    let r = solve(&v).result;
    let w = warnings(&r);
    assert!(
        w.iter()
            .any(|s| s.contains("along x") && s.contains("of 2 wavelengths")),
        "{w:?}"
    );
    let d = &r["frequencies"][0]["diagnostics"];
    assert_eq!(d["period_x"]["nearest_order"], json!(2));
    assert_eq!(d["period_x"]["near_integer"], json!(true));
    assert_eq!(d["nearest_cutoff_order"]["near_cutoff"], json!(true));
    // Listing order +-2 adds the near-cutoff warning naming it.
    v["observation"]["max_order_x"] = json!(2);
    let r = solve(&v).result;
    let w = warnings(&r);
    assert!(
        w.iter()
            .any(|s| s.contains("near cutoff") && s.contains("(2,0)")),
        "{w:?}"
    );
    if r["termination"]["reason"] == json!("max_time") {
        assert!(w.iter().any(|s| s.starts_with("termination:")), "{w:?}");
    }
    for o in r["frequencies"][0]["transmitted_orders"]
        .as_array()
        .unwrap()
    {
        if o["m"].as_i64().unwrap().abs() == 2 {
            assert_eq!(o["near_cutoff"], json!(true));
            assert_eq!(o["propagating"], json!(false));
        }
    }
}
