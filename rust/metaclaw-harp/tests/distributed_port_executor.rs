//! The openEMS-compatible `distributed_edges` port inside the owned CPU
//! executors (FP32 `direct::Direct`, FP64 `float64::executor::Direct`).
//!
//! 1. Native transcription: the `port_models` fixtures generated from the
//!    Python native CPU DLL, embedded in a complete Direct configuration with
//!    `sh = 0` (see `support/distributed_scene.rs`). Per-step port E and port
//!    state, final DFT and history must be bitwise equal.
//! 2. Physical scene (CPML, Cu surface, observers, power monitor): Direct is
//!    compared bitwise with an independent step loop assembled from the shared
//!    Yee/copper/observer primitives and the `port_models::distributed` step
//!    functions, in the native order.
//! 3. Admission refusals.
//!
//! Run with `--nocapture` to print the maximum differences.
#[path = "support/distributed_scene.rs"]
mod scene;

use metaclaw_harp::{
    Error, copper,
    direct::{Config, Direct, Port},
    float64::{self, Coefficients, executor},
    observe::{self, Complex64},
    port_models::distributed::{self, DistributedPort},
    update_e_cell, update_h_cell,
};
use scene::{NativeCase, f64s};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/port_models")
}

fn bitwise(name: &str, actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    let mut max = 0f64;
    for (j, (a, b)) in actual.iter().zip(expected).enumerate() {
        max = max.max((a - b).abs());
        assert_eq!(a.to_bits(), b.to_bits(), "{name}[{j}]: {a:e} != {b:e}");
    }
    max
}

fn widen(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

fn flat(v: &[Complex64]) -> Vec<f64> {
    v.iter().flat_map(|z| [z.re, z.im]).collect()
}

// ---------------------------------------------------------------------------
// 1. Native transcription fixtures.

#[test]
fn fp32_direct_reproduces_native_distributed_loop_bitwise() {
    let case = NativeCase::load(&fixtures(), "distributed_native_float32.json");
    let c = case.f32_coefficients();
    let (ne, nh) = (case.layout.count(true), case.layout.count(false));
    let e0: Vec<f32> = case.e0.iter().map(|&x| x as f32).collect();
    let h0: Vec<f32> = case.h0.iter().map(|&x| x as f32).collect();
    for packed in [false, true] {
        let mut direct = Direct::new(case.config(&c, packed)).unwrap();
        direct
            .initialize_fields(&e0, &h0, &vec![0.; 2 * ne], &vec![0.; 2 * nh], &[])
            .unwrap();
        let mut max = 0f64;
        for k in 0..case.steps {
            direct.advance(1).unwrap();
            let s = direct.state();
            let (e, port) = case.trajectory(k);
            let actual: Vec<f64> = case
                .port
                .indices
                .iter()
                .map(|&i| f64::from(s.e[i]))
                .collect();
            max = max.max(bitwise(&format!("fp32 e step {k}"), &actual, &e));
            max = max.max(bitwise(&format!("fp32 port step {k}"), &s.port, &port));
        }
        let s = direct.state();
        max = max.max(bitwise(
            "fp32 dft",
            &flat(&s.port_dft),
            &f64s(&case.raw["dft"]),
        ));
        let history: Vec<f64> = s.history.iter().flatten().copied().collect();
        max = max.max(bitwise(
            "fp32 history",
            &history,
            &f64s(&case.raw["history"]),
        ));
        // The zero metric keeps H and every non-port E exactly at rest.
        assert_eq!(s.h, h0);
        assert!(
            (0..ne)
                .filter(|i| !case.port.indices.contains(i))
                .all(|i| s.e[i] == 0.)
        );
        println!(
            "FP32 Direct native distributed loop (packed_cpml={packed}): {} steps, {} edges, {} DFT bins; max abs diff {max:e} (bitwise)",
            case.steps,
            case.port.indices.len(),
            case.frequencies.len()
        );
    }
}

#[test]
fn fp64_executor_reproduces_native_distributed_loop_bitwise() {
    let case = NativeCase::load(&fixtures(), "distributed_native_float64.json");
    let (ne, nh) = (case.layout.count(true), case.layout.count(false));
    let sh = vec![0.; nh];
    let ie = vec![1.; ne];
    let profiles: Vec<f64> = (0..case.layout.profile_rows())
        .flat_map(|_| [1., 0., 0.])
        .collect();
    let pec = vec![0; ne];
    let config = executor::Config {
        layout: case.layout,
        coefficients: Coefficients {
            widths: &case.widths,
            sh: &sh,
            ie: &ie,
            ca: &case.ca,
            cb: &case.cb,
            profiles: &profiles,
            pec: &pec,
        },
        dt: case.dt,
        pulse: &case.pulse,
        frequencies: &case.frequencies,
        resistance: 50.,
        indices: &case.port.indices,
        g: &[],
        observer: None,
    };
    let port = executor::Distributed::from_port(&case.port);
    let mut direct = executor::Direct::distributed(config, port, usize::MAX).unwrap();
    direct
        .initialize(&case.e0, &case.h0, &vec![0.; 2 * ne], &vec![0.; 2 * nh])
        .unwrap();
    let mut max = 0f64;
    for k in 0..case.steps {
        assert_eq!(direct.advance(1, || false).unwrap(), 1);
        let s = direct.state();
        let (e, state) = case.trajectory(k);
        let actual: Vec<f64> = case.port.indices.iter().map(|&i| s.e[i]).collect();
        max = max.max(bitwise(&format!("fp64 e step {k}"), &actual, &e));
        max = max.max(bitwise(&format!("fp64 port step {k}"), &s.port, &state));
    }
    let s = direct.state();
    max = max.max(bitwise(
        "fp64 dft",
        &flat(&s.port_dft),
        &f64s(&case.raw["dft"]),
    ));
    let history: Vec<f64> = s.history.iter().flatten().copied().collect();
    max = max.max(bitwise(
        "fp64 history",
        &history,
        &f64s(&case.raw["history"]),
    ));
    assert_eq!(s.h, case.h0);
    // A reset distributed run reproduces the same trajectory exactly.
    let first = s.clone();
    direct.reset();
    direct
        .initialize(&case.e0, &case.h0, &vec![0.; 2 * ne], &vec![0.; 2 * nh])
        .unwrap();
    direct.advance(case.steps, || false).unwrap();
    assert_eq!(direct.state(), &first);
    println!(
        "FP64 executor native distributed loop: {} steps, {} edges, {} DFT bins; max abs diff {max:e} (bitwise)",
        case.steps,
        case.port.indices.len(),
        case.frequencies.len()
    );
}

// ---------------------------------------------------------------------------
// 2. Physical scene against an independent port_models step loop.

#[derive(Clone, Debug)]
struct Reference {
    e: Vec<f32>,
    h: Vec<f32>,
    he: Vec<f32>,
    hh: Vec<f32>,
    copper: Vec<f64>,
    port: [f64; 5],
    port_dft: Vec<Complex64>,
    history: Vec<[f64; 3]>,
    observer_dft: Vec<Complex64>,
    observer_samples: Vec<u64>,
    surface_dft: Vec<Complex64>,
}

/// Dense-history FP32 loop in the native distributed order.
fn reference_fp32(config: &Config<'_>, port: &DistributedPort, steps: usize) -> Reference {
    let l = &config.layout;
    let c = &config.coefficients;
    let (ne, nh) = (l.count(true), l.count(false));
    let cu = config.copper.unwrap();
    let o = config.observer.unwrap();
    let m = config.surface.unwrap();
    let nf = config.frequencies.len();
    let nk = cu.alpha.len();
    let mut r = Reference {
        e: vec![0.; ne],
        h: vec![0.; nh],
        he: vec![0.; 2 * ne],
        hh: vec![0.; 2 * nh],
        copper: vec![0.; cu.coupling.len()],
        port: [0.; 5],
        port_dft: vec![Complex64::default(); 3 * nf],
        history: vec![[0.; 3]; config.pulse.len()],
        observer_dft: vec![Complex64::default(); o.magnetic.len() * o.frequencies.len()],
        observer_samples: vec![0; o.magnetic.len()],
        surface_dft: vec![Complex64::default(); m.indices.len() * nf],
    };
    let mut old_e = vec![0.; port.indices.len()];
    let mut old_cu = vec![0.; cu.indices.len()];
    for step in 0..steps {
        let source = config.pulse[step];
        port.capture_old_e(&r.e, &mut old_e);
        for t in 0..nh {
            let next = update_h_cell(
                t,
                l,
                config.dt as f32,
                c,
                &r.e,
                r.h[t],
                [r.hh[t], r.hh[nh + t]],
            );
            r.h[t] = next.value;
            [r.hh[t], r.hh[nh + t]] = next.history;
        }
        for (q, &i) in cu.indices.iter().enumerate() {
            old_cu[q] = f64::from(r.e[i]);
        }
        for t in 0..ne {
            let next = update_e_cell(t, l, c, &r.h, r.e[t], [r.he[t], r.he[ne + t]]);
            r.e[t] = next.value;
            [r.he[t], r.he[ne + t]] = next.history;
        }
        for (q, &i) in cu.indices.iter().enumerate() {
            let range = q * nk..(q + 1) * nk;
            r.e[i] = copper::correct_e(
                r.e[i],
                c.cb[i],
                cu.alpha,
                &cu.coupling[range.clone()],
                &r.copper[range],
            );
        }
        port.update(&old_e, c.cb, &mut r.e, source);
        port.observe(&r.e, &r.h, source, &mut r.port);
        for (q, &i) in cu.indices.iter().enumerate() {
            for p in 0..nk {
                let t = q * nk + p;
                r.copper[t] = copper::update_pole(
                    cu.alpha[p],
                    cu.beta[p],
                    cu.coupling[t],
                    r.copper[t],
                    old_cu[q],
                    r.e[i],
                );
            }
        }
        r.history[step] = [r.port[1], r.port[2], r.port[3]];
        distributed::accumulate_dft(
            &mut r.port_dft,
            &r.port,
            config.frequencies,
            step,
            config.dt,
        );
        for (q, &magnetic) in o.magnetic.iter().enumerate() {
            let field = if magnetic { &r.h } else { &r.e };
            let range = o.offsets[q]..o.offsets[q + 1];
            let value =
                observe::interpolate(field, &o.indices[range.clone()], &o.coefficients[range]);
            for (f, &frequency) in o.frequencies.iter().enumerate() {
                let phase = observe::phase(frequency, step, config.dt, magnetic);
                observe::accumulate(
                    &mut r.observer_dft[q * o.frequencies.len() + f],
                    value,
                    Complex64 {
                        re: phase.re * config.dt,
                        im: phase.im * config.dt,
                    },
                );
            }
            r.observer_samples[q] += 1;
        }
        for q in 0..m.indices.len() {
            let field = if m.magnetic[q] { &r.h } else { &r.e };
            let value = m.scales[q] * f64::from(field[m.indices[q]]);
            for (f, &frequency) in config.frequencies.iter().enumerate() {
                observe::accumulate_surface(
                    &mut r.surface_dft[q * nf + f],
                    value,
                    observe::phase(frequency, step, config.dt, m.magnetic[q]),
                    config.dt,
                );
            }
        }
    }
    r
}

fn compare_fp32(name: &str, s: &metaclaw_harp::direct::State, r: &Reference, dense: bool) -> f64 {
    let mut max = 0f64;
    max = max.max(bitwise(&format!("{name} e"), &widen(&s.e), &widen(&r.e)));
    max = max.max(bitwise(&format!("{name} h"), &widen(&s.h), &widen(&r.h)));
    if dense {
        max = max.max(bitwise(&format!("{name} he"), &widen(&s.he), &widen(&r.he)));
        max = max.max(bitwise(&format!("{name} hh"), &widen(&s.hh), &widen(&r.hh)));
    }
    max = max.max(bitwise(&format!("{name} copper"), &s.copper, &r.copper));
    max = max.max(bitwise(&format!("{name} port"), &s.port, &r.port));
    max = max.max(bitwise(
        &format!("{name} port dft"),
        &flat(&s.port_dft),
        &flat(&r.port_dft),
    ));
    let steps = s.completed_steps;
    let history = |h: &[[f64; 3]]| h[..steps].iter().flatten().copied().collect::<Vec<_>>();
    max = max.max(bitwise(
        &format!("{name} history"),
        &history(&s.history),
        &history(&r.history),
    ));
    max = max.max(bitwise(
        &format!("{name} observer dft"),
        &flat(&s.observer_dft),
        &flat(&r.observer_dft),
    ));
    assert_eq!(s.observer_samples, r.observer_samples);
    max = max.max(bitwise(
        &format!("{name} surface dft"),
        &flat(&s.surface_dft),
        &flat(&r.surface_dft),
    ));
    max
}

#[test]
fn fp32_direct_matches_port_model_step_loop_on_physical_scene() {
    let steps = 160;
    let (prepared, port) = scene::physical(0.5e-12, steps);
    assert_eq!(
        (port.series_edges, port.parallel_lines, port.indices.len()),
        (2, 3, 6)
    );
    let reference = reference_fp32(
        &scene::physical_config(&prepared, &port, false),
        &port,
        steps,
    );
    assert!(reference.port[1] != 0. && reference.port[2] != 0.);
    for packed in [false, true] {
        let config = scene::physical_config(&prepared, &port, packed);
        let mut direct = Direct::new(config).unwrap();
        direct.advance(37).unwrap();
        direct.advance(steps - 37).unwrap();
        let max = compare_fp32(
            &format!("physical packed={packed}"),
            direct.state(),
            &reference,
            !packed,
        );
        println!(
            "FP32 Direct physical distributed scene (packed_cpml={packed}): {steps} steps, {} edges, {} loop H, {} Cu states, |V|={:e}, |I|={:e}; max abs diff {max:e} (bitwise)",
            port.indices.len(),
            port.loop_indices.len(),
            direct.state().copper.len(),
            reference.port[1].abs(),
            reference.port[2].abs()
        );
    }
}

/// Dense FP64 loop: Yee, distributed port, staggered DFT, observers.
fn reference_fp64(
    config: &executor::Config<'_>,
    port: &DistributedPort,
    steps: usize,
) -> executor::State {
    let l = &config.layout;
    let c = &config.coefficients;
    let (ne, nh) = (l.count(true), l.count(false));
    let o = config.observer.unwrap();
    let nf = config.frequencies.len();
    let mut s = executor::State {
        lumped: Default::default(),
        e: vec![0.; ne],
        h: vec![0.; nh],
        he: vec![0.; 2 * ne],
        hh: vec![0.; 2 * nh],
        port: [0.; 5],
        port_dft: vec![Complex64::default(); 3 * nf],
        history: vec![[0.; 3]; config.pulse.len()],
        observer_dft: vec![Complex64::default(); o.magnetic.len() * o.frequencies.len()],
        observer_samples: vec![0; o.magnetic.len()],
        completed_steps: 0,
    };
    let mut old_e = vec![0.; port.indices.len()];
    for step in 0..steps {
        let source = config.pulse[step];
        port.capture_old_e(&s.e, &mut old_e);
        for t in 0..nh {
            let next =
                float64::update_h_cell(t, l, config.dt, c, &s.e, s.h[t], [s.hh[t], s.hh[nh + t]]);
            s.h[t] = next.value;
            [s.hh[t], s.hh[nh + t]] = next.history;
        }
        for t in 0..ne {
            let next = float64::update_e_cell(t, l, c, &s.h, s.e[t], [s.he[t], s.he[ne + t]]);
            s.e[t] = next.value;
            [s.he[t], s.he[ne + t]] = next.history;
        }
        port.update(&old_e, c.cb, &mut s.e, source);
        port.observe(&s.e, &s.h, source, &mut s.port);
        s.history[step] = [s.port[1], s.port[2], s.port[3]];
        distributed::accumulate_dft(
            &mut s.port_dft,
            &s.port,
            config.frequencies,
            step,
            config.dt,
        );
        for (q, &magnetic) in o.magnetic.iter().enumerate() {
            let field = if magnetic { &s.h } else { &s.e };
            let mut value = 0.;
            for j in o.offsets[q]..o.offsets[q + 1] {
                value += o.coefficients[j] * field[o.indices[j]];
            }
            for (f, &frequency) in o.frequencies.iter().enumerate() {
                let angle = observe::phase_angle(frequency, step, config.dt, magnetic);
                observe::accumulate(
                    &mut s.observer_dft[q * o.frequencies.len() + f],
                    value,
                    Complex64 {
                        re: angle.cos() * config.dt,
                        im: angle.sin() * config.dt,
                    },
                );
            }
            s.observer_samples[q] += 1;
        }
        s.completed_steps += 1;
    }
    s
}

#[test]
fn fp64_executor_matches_port_model_step_loop_on_physical_scene() {
    let steps = 160;
    let (prepared, _) = scene::physical(0.5e-12, steps);
    let mesh = &prepared.mesh;
    let dt = prepared.dt;
    // Native REAL=double coefficients (volume loss, no Cu surface memory).
    let ca: Vec<f64> = mesh
        .loss
        .iter()
        .map(|x| (1. - dt * x / 2.) / (1. + dt * x / 2.))
        .collect();
    let cb: Vec<f64> = mesh.loss.iter().map(|x| dt / (1. + dt * x / 2.)).collect();
    let spec = metaclaw_harp::port_models::distributed::DistributedPortSpec {
        integration_line_m: scene::PORT_LINE,
        reference_ohm: 50.,
        sheet_bounds_m: scene::PORT_BOUNDS,
    };
    let port = DistributedPort::compile(
        &spec,
        &metaclaw_harp::port_models::PortMesh::from_physical(mesh, &prepared.port.indices),
        &cb,
        &ca,
        dt,
        &prepared.surface.indices,
    )
    .unwrap();
    let config = executor::Config {
        layout: mesh.layout,
        coefficients: Coefficients {
            widths: &mesh.widths,
            sh: &mesh.sh,
            ie: &mesh.ie,
            ca: &ca,
            cb: &cb,
            profiles: &prepared.profiles_f64,
            pec: &mesh.pec,
        },
        dt,
        pulse: &prepared.pulse,
        frequencies: &prepared.frequencies,
        resistance: 50.,
        indices: &port.indices,
        g: &[],
        observer: Some(metaclaw_harp::direct::Observer {
            offsets: &prepared.observer.offsets,
            indices: &prepared.observer.indices,
            coefficients: &prepared.observer.coefficients,
            magnetic: &prepared.observer.magnetic,
            frequencies: &prepared.frequencies,
        }),
    };
    let reference = reference_fp64(&config, &port, steps);
    let mut direct =
        executor::Direct::distributed(config, executor::Distributed::from_port(&port), usize::MAX)
            .unwrap();
    assert_eq!(direct.advance(51, || false).unwrap(), 51);
    assert_eq!(direct.advance(steps - 51, || false).unwrap(), steps - 51);
    let s = direct.state();
    let mut max = 0f64;
    for (name, a, b) in [
        ("e", &s.e, &reference.e),
        ("h", &s.h, &reference.h),
        ("he", &s.he, &reference.he),
        ("hh", &s.hh, &reference.hh),
    ] {
        max = max.max(bitwise(&format!("fp64 {name}"), a, b));
    }
    max = max.max(bitwise("fp64 port", &s.port, &reference.port));
    max = max.max(bitwise(
        "fp64 port dft",
        &flat(&s.port_dft),
        &flat(&reference.port_dft),
    ));
    let history = |h: &[[f64; 3]]| h.iter().flatten().copied().collect::<Vec<_>>();
    max = max.max(bitwise(
        "fp64 history",
        &history(&s.history),
        &history(&reference.history),
    ));
    max = max.max(bitwise(
        "fp64 observer dft",
        &flat(&s.observer_dft),
        &flat(&reference.observer_dft),
    ));
    assert_eq!(s, &reference);
    assert!(reference.port[1] != 0. && reference.port[2] != 0.);
    println!(
        "FP64 executor physical distributed scene: {steps} steps, {} edges, {} loop H, |V|={:e}, |I|={:e}; max abs diff {max:e} (bitwise)",
        port.indices.len(),
        port.loop_indices.len(),
        reference.port[1].abs(),
        reference.port[2].abs()
    );
}

// ---------------------------------------------------------------------------
// 3. Admission.

fn refuse<'a>(
    base: Config<'a>,
    indices: &'a [usize],
    rate: &'a [f64],
    drive: &'a [f64],
    voltage: &'a [f64],
    loop_indices: &'a [usize],
    loop_weights: &'a [f64],
) -> Option<Error> {
    let mut config = base;
    config.port = Port::Distributed {
        indices,
        rate,
        drive,
        voltage,
        loop_indices,
        loop_weights,
    };
    Direct::new(config).err()
}

#[test]
fn distributed_admission_refuses_invalid_ports() {
    let steps = 8;
    let (prepared, port) = scene::physical(0.5e-12, steps);
    let base = scene::physical_config(&prepared, &port, false);
    assert!(Direct::new(base).is_ok());
    let nh = prepared.mesh.layout.count(false);
    let short = &port.rate[1..];
    let mut nan = port.drive.clone();
    nan[0] = f64::NAN;
    let mut zero_rate = port.rate.clone();
    zero_rate[2] = 0.;
    let mut far_loop = port.loop_indices.clone();
    far_loop[0] = nh;
    let (r, d, v, l, w) = (
        &port.rate[..],
        &port.drive[..],
        &port.voltage[..],
        &port.loop_indices[..],
        &port.loop_weights[..],
    );
    let i = &port.indices[..];
    assert_eq!(refuse(base, i, r, d, v, l, w), None);
    assert_eq!(refuse(base, i, short, d, v, l, w), Some(Error::Shape));
    assert_eq!(refuse(base, i, r, d, v, l, &[]), Some(Error::Shape));
    assert_eq!(refuse(base, i, r, d, v, &[], &[]), Some(Error::Shape));
    assert_eq!(refuse(base, i, r, &nan, v, l, w), Some(Error::NonFinite));
    assert_eq!(
        refuse(base, i, &zero_rate, d, v, l, w),
        Some(Error::InvalidCoefficient)
    );
    assert_eq!(
        refuse(base, i, r, d, v, &far_loop, w),
        Some(Error::InvalidIndex)
    );
    // Source edges keep the shared PEC and copper overlap admission.
    let mut pec = prepared.mesh.pec.clone();
    pec[port.indices[1]] = 1;
    let mut config = base;
    config.coefficients.pec = &pec;
    assert_eq!(Direct::new(config).err(), Some(Error::Overlap));
    let mut overlap = prepared.surface.indices.clone();
    overlap[0] = port.indices[0];
    let mut config = base;
    let mut cu = config.copper.unwrap();
    cu.indices = &overlap;
    config.copper = Some(cu);
    assert_eq!(Direct::new(config).err(), Some(Error::Overlap));
    // The FP64 executor takes the edges from Config::indices and needs g empty.
    let mesh = &prepared.mesh;
    let cb: Vec<f64> = vec![prepared.dt; mesh.layout.count(true)];
    let ca = vec![1.; cb.len()];
    let config = executor::Config {
        layout: mesh.layout,
        coefficients: Coefficients {
            widths: &mesh.widths,
            sh: &mesh.sh,
            ie: &mesh.ie,
            ca: &ca,
            cb: &cb,
            profiles: &prepared.profiles_f64,
            pec: &mesh.pec,
        },
        dt: prepared.dt,
        pulse: &prepared.pulse,
        frequencies: &prepared.frequencies,
        resistance: 50.,
        indices: &port.indices,
        g: &[],
        observer: None,
    };
    let p = executor::Distributed::from_port(&port);
    assert!(executor::Direct::distributed(config, p, usize::MAX).is_ok());
    assert_eq!(
        executor::Direct::new(config, usize::MAX).err(),
        Some(Error::Shape)
    );
    let g = vec![1.; port.indices.len()];
    let mut with_g = config;
    with_g.g = &g;
    assert_eq!(
        executor::Direct::distributed(with_g, p, usize::MAX).err(),
        Some(Error::Shape)
    );
    let mut bad = p;
    bad.rate = &zero_rate;
    assert_eq!(
        executor::Direct::distributed(config, bad, usize::MAX).err(),
        Some(Error::InvalidCoefficient)
    );
    bad = p;
    bad.loop_indices = &far_loop;
    assert_eq!(
        executor::Direct::distributed(config, bad, usize::MAX).err(),
        Some(Error::InvalidIndex)
    );
    assert_eq!(
        executor::Direct::distributed(config, p, 0).err(),
        Some(Error::Overflow)
    );
}
