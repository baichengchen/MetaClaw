//! Frozen bounded control: 24^3, two40-step windows, <=256MiB, external300s watchdog.
//! Shared discrete-operator agreement is NOT convergence or physical qualification.
use metaclaw_harp::{
    Error,
    copper_edit::C64 as C,
    incident_field::{
        Dipole, Fields, ReciprocalElectricTarget, scattered_interference_power_sample,
    },
    physical::{
        CpmlSettings, EPS0, HeightField, MU0, Material, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    },
    source_transport64::{DipoleTfsf64, SourceBudget64},
    surface_capture_exec64::{CaptureBudget64, SurfaceCapture64},
    symmetry_harmonic64::{ExperimentalCaptureBudget64, ExperimentalSymmetryCapture64},
    symmetry_sampled::RawSampledSymmetryRun,
    symmetry_storage64::{SymmetryInput, SymmetryPlan64},
    symmetry_surface64::ExperimentalSurfaceView64,
    target_stream64::TargetStream64,
    tiled_grid::Field,
    yee_transport64::DielectricYee64,
};
use std::time::{Duration, Instant};
// Generic full-grid eight-corner interpolation, deliberately independent of
// adapter's face-specific two/four-trace interpolation.
fn interpolate_reference(
    axes: &[Vec<f64>; 3],
    cap: &SurfaceCapture64,
    face: usize,
    f: Field,
    c: usize,
    p: [f64; 3],
    mut read: impl FnMut(u64, [u64; 3], [f64; 3]) -> C,
) -> C {
    if c == face / 2 {
        return C::new(0., 0.);
    }
    let coord = |a: usize, q: usize| {
        if (f == Field::Electric) == (a == c) {
            (axes[a][q] + axes[a][q + 1]) / 2.
        } else {
            axes[a][q]
        }
    };
    let b = cap
        .plan()
        .blocks()
        .iter()
        .enumerate()
        .find(|(i, b)| i / 4 == face && b.field == f && b.component == c)
        .unwrap()
        .1;
    let mut lower = [0usize; 3];
    let mut w = [0.; 3];
    for a in 0..3 {
        let mut lo = 0;
        let mut hi = axes[a].len() - 1 - usize::from((f == Field::Electric) == (a == c));
        while hi - lo > 1 {
            let m = (lo + hi) / 2;
            if coord(a, m) <= p[a] {
                lo = m;
            } else {
                hi = m;
            }
        }
        lower[a] = lo;
        w[a] = (p[a] - coord(a, lo)) / (coord(a, hi) - coord(a, lo));
    }
    let dims = core::array::from_fn::<_, 3, _>(|a| b.bounds.end[a] - b.bounds.start[a]);
    let mut sum = C::new(0., 0.);
    for bits in 0..8 {
        let weight = (0..3)
            .map(|a| {
                if (bits >> a) & 1 == 0 {
                    1. - w[a]
                } else {
                    w[a]
                }
            })
            .product::<f64>();
        if weight == 0. {
            continue;
        }
        let q = core::array::from_fn(|a| (lower[a] + ((bits >> a) & 1)) as u64);
        assert!(b.bounds.contains(q));
        let t = b.offset
            + ((q[0] - b.bounds.start[0]) * dims[1] + q[1] - b.bounds.start[1]) * dims[2]
            + q[2]
            - b.bounds.start[2];
        let position = core::array::from_fn(|a| coord(a, q[a] as usize));
        sum += weight * read(t, q, position);
    }
    sum
}
fn evaluate_reference(
    axes: &[Vec<f64>; 3],
    cap: &SurfaceCapture64,
    dipole: &Dipole,
) -> ([C; 2], [C; 2], [f64; 2]) {
    let mut raw = [C::new(0., 0.); 2];
    let mut inc = raw;
    let mut powers = [0.; 2];
    let kernel = ReciprocalElectricTarget::new(60e9, [0., 0., 3000.], 0).unwrap();
    let zero = Fields {
        e: [C::new(0., 0.); 3],
        h: [C::new(0., 0.); 3],
    };
    for face in 0..6 {
        let axis = face / 2;
        let a = (axis + 1) % 3;
        let b = (axis + 2) % 3;
        for i in 7..17 {
            for j in 7..17 {
                let mut p = [0.; 3];
                p[axis] = axes[axis][if face % 2 == 0 { 7 } else { 17 }];
                p[a] = (axes[a][i] + axes[a][i + 1]) / 2.;
                p[b] = (axes[b][j] + axes[b][j + 1]) / 2.;
                let normal = core::array::from_fn(|q| {
                    if q == axis {
                        if face % 2 == 0 { -1. } else { 1. }
                    } else {
                        0.
                    }
                });
                let area = (axes[a][i + 1] - axes[a][i]) * (axes[b][j + 1] - axes[b][j]);
                let weights = kernel.weights(p, normal, area).unwrap();
                let mut total = zero;
                let mut incident = zero;
                for (f, field) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
                    for c in 0..3 {
                        let z = interpolate_reference(axes, cap, face, field, c, p, |t, _, _| {
                            cap.trace(t).unwrap().1
                        });
                        let zi = interpolate_reference(axes, cap, face, field, c, p, |_, _, p| {
                            let v = dipole.field(p).unwrap();
                            if f == 0 { v.e[c].conj() } else { v.h[c].conj() }
                        });
                        if f == 0 {
                            total.e[c] = z;
                            incident.e[c] = zi;
                        } else {
                            total.h[c] = z;
                            incident.h[c] = zi;
                        }
                        raw[f] += weights[3 * f + c].conj() * z;
                        inc[f] += weights[3 * f + c].conj() * zi;
                    }
                }
                let exact = dipole.field(p).unwrap();
                let exact = Fields {
                    e: exact.e.map(|z| z.conj()),
                    h: exact.h.map(|z| z.conj()),
                };
                powers[0] +=
                    scattered_interference_power_sample(total, zero, zero, normal, area).unwrap();
                powers[1] +=
                    scattered_interference_power_sample(total, incident, exact, normal, area)
                        .unwrap();
            }
        }
    }
    (raw, inc, powers)
}
#[test]
fn two_windows_match_full_native_capture_flux_and_finite_target() {
    let watchdog = Instant::now();
    let n = 24usize;
    let dx = 5. * 2f64.powi(-13);
    let axes: [Vec<f64>; 3] =
        core::array::from_fn(|_| (0..=n).map(|i| (i as f64 - 12.) * dx).collect());
    let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[2; 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let materials = [Material {
        id: "assumed PLA control only".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: std::f64::consts::TAU * 60e9 * EPS0 * 2.57 * 0.015,
    }];
    let heights = [HeightField {
        id: "small mirrored dielectric".into(),
        material: 0,
        origin_m: [-dx, -dx, 0.],
        pitch_m: [dx / 2.; 2],
        shape: [4; 2],
        heights_m: (0..16)
            .map(|i| {
                let x = (i % 4usize).min(3 - i % 4);
                let y = (i / 4usize).min(3 - i / 4);
                dx * [0.25, 0.5, 0.75, 1.][2 * y + x]
            })
            .collect(),
    }];
    let bounds = core::array::from_fn(|a| [axes[a][5], axes[a][19]]);
    let plan = SymmetryPlan64::new_exact_node_source(SymmetryInput {
        axes: &axes,
        profiles: &profiles,
        material: &materials[0],
        height: &heights[0],
        source_position_m: [0., 0., -5.],
        moment_x_re_im: [1e-15, 0.3e-15],
        frequency_hz: 60e9,
        mask_bounds: bounds,
    })
    .unwrap();
    let quotient = RawSampledSymmetryRun::new(&plan, dt, 80, 64 << 20).unwrap();
    assert!(matches!(
        ExperimentalSurfaceView64::new(&quotient, [[7, 17]; 3], 100_000),
        Err(Error::InvalidClock)
    ));
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap();
    let dipole = Dipole::new(
        [0., 0., -5.],
        60e9,
        [C::new(1e-15, 0.3e-15), C::new(0., 0.), C::new(0., 0.)],
        "bounded full-domain observer control",
    )
    .unwrap();
    let mut source = DipoleTfsf64::prepare(
        &axes,
        &sampler,
        &profiles,
        dt,
        dipole.clone(),
        bounds,
        SourceBudget64 {
            max_candidates: 100_000,
            max_bytes: 16 << 20,
            max_steps: 80,
        },
    )
    .unwrap();
    let mut full = DielectricYee64::new(
        sampler,
        &axes,
        &profiles,
        dt,
        [8; 3],
        1024,
        16 << 20,
        100_000,
    )
    .unwrap();
    source.initialize(&mut full).unwrap();

    let surface_bounds = core::array::from_fn(|a| [axes[a][7], axes[a][17]]);
    let mut capture = SurfaceCapture64::new(
        &full,
        &source,
        [[7, 17]; 3],
        CaptureBudget64 {
            max_traces: 10_000,
            max_samples: 40,
            segment: 1024,
            max_bytes: 2 << 20,
        },
    )
    .unwrap();
    let mut target = TargetStream64::new(
        &axes,
        &full,
        &source,
        surface_bounds,
        [0., 0., 3000.],
        0,
        600,
        40,
    )
    .unwrap();
    let budget = ExperimentalCaptureBudget64 {
        samples_per_window: 40,
        max_traces: 10_000,
        max_quadrature: 600,
        max_bytes: 64 << 20,
        max_wall_time: Duration::from_secs(290),
    };
    // One additional bounded raw run at a time before main accumulation.
    let make_run = || RawSampledSymmetryRun::new(&plan, dt, 80, 64 << 20).unwrap();
    let mut invalid = budget;
    invalid.max_bytes = 1;
    assert!(
        ExperimentalSymmetryCapture64::new(make_run(), [[7, 17]; 3], [0., 0., 3000.], 0, invalid)
            .is_err()
    );
    invalid = budget;
    invalid.max_quadrature = 599;
    assert!(
        ExperimentalSymmetryCapture64::new(make_run(), [[7, 17]; 3], [0., 0., 3000.], 0, invalid)
            .is_err()
    );
    invalid = budget;
    invalid.samples_per_window = 5;
    assert!(
        ExperimentalSymmetryCapture64::new(make_run(), [[7, 17]; 3], [0., 0., 3000.], 0, invalid)
            .is_err()
    );
    assert!(
        ExperimentalSymmetryCapture64::new(make_run(), [[7, 17]; 3], [0., 0., 0.], 0, budget)
            .is_err()
    );
    invalid = budget;
    invalid.max_wall_time = Duration::from_nanos(1);
    let mut expired =
        ExperimentalSymmetryCapture64::new(make_run(), [[7, 17]; 3], [0., 0., 3000.], 0, invalid)
            .unwrap();
    std::thread::sleep(Duration::from_millis(1));
    assert!(expired.advance_capture().is_err());
    assert!(expired.poisoned());
    assert_eq!(expired.completed_steps(), 0);
    assert!(expired.advance_capture().is_err());
    drop(expired);
    let mut premature =
        ExperimentalSymmetryCapture64::new(make_run(), [[7, 17]; 3], [0., 0., 3000.], 0, budget)
            .unwrap();
    assert!(premature.evaluate(0).is_err());
    assert!(premature.poisoned());
    assert!(premature.advance_capture().is_err());
    assert_eq!(premature.completed_steps(), 0);
    drop(premature);
    let mut observer =
        ExperimentalSymmetryCapture64::new(quotient, [[7, 17]; 3], [0., 0., 3000.], 0, budget)
            .unwrap();
    // Conservative simultaneous allocations: observer includes raw run+borrowed
    // axes/material; independent full run16MiB+source16MiB+capture2MiB,
    // target/evaluator/test scratch1MiB. No full-grid/trace copies are retained.
    let admitted_total = observer.charged_bytes() + (64 + 16 + 16 + 2 + 1) * (1 << 20);
    assert!(admitted_total < 256 << 20);
    println!(
        "pre-admitted observer bytes={}, conservative simultaneous bytes={admitted_total}",
        observer.charged_bytes()
    );
    let mut max_native = [0f64; 2];
    for step in 1..=80 {
        assert!(watchdog.elapsed() < Duration::from_secs(290));
        observer.advance_capture().unwrap();
        source.advance(&mut full).unwrap();
        capture.push(&full).unwrap();
        target.push(&full).unwrap();
        let mut error = [0f64; 2];
        let mut scale = [0f64; 2];
        ExperimentalSurfaceView64::new(observer.run(), [[7, 17]; 3], 10_000)
            .unwrap()
            .visit(|s| {
                let index = plan.grid().index(s.field, s.component, s.point).unwrap();
                let norm = if s.field == Field::Electric {
                    full.sampler()
                        .electric(s.component, s.point)
                        .unwrap()
                        .mass
                        .sqrt()
                } else {
                    MU0 * full.sampler().magnetic(s.component, s.point).unwrap()
                };
                let z = full.transport.field(s.field).get(index).unwrap() / norm;
                let f = usize::from(s.field == Field::Magnetic);
                error[f] = error[f].max((s.value_si - z).abs());
                scale[f] = scale[f].max(z.abs());
                Ok(())
            })
            .unwrap();
        for f in 0..2 {
            assert!(error[f] <= 1e-11 * scale[f].max(1e-300));
            max_native[f] = max_native[f].max(error[f] / scale[f].max(1e-300));
        }
        if step % 40 == 0 {
            let window = step / 40 - 1;
            capture.finish_window(&full).unwrap();
            assert_eq!(observer.completed_windows(), window + 1);
            let mut pe = [0f64; 2];
            let mut ps = [0f64; 2];
            for b in capture.plan().blocks() {
                let f = usize::from(b.field == Field::Magnetic);
                for j in 0..b.bounds.count().unwrap() {
                    let t = b.offset + j;
                    let z = capture.trace(t).unwrap().1;
                    pe[f] = pe[f].max((observer.phasor(window, t).unwrap() - z).norm());
                    ps[f] = ps[f].max(z.norm());
                }
            }
            for f in 0..2 {
                assert!(pe[f] <= 1e-10 * ps[f].max(1e-300));
            }
            let evaluated = observer.evaluate(window).unwrap();
            let (raw, incident, powers) = evaluate_reference(&axes, &capture, &dipole);
            let projection_scale = raw
                .iter()
                .chain(&incident)
                .map(|z| z.norm())
                .fold(1e-300, f64::max);
            for f in 0..2 {
                assert!((evaluated.raw_parts[f] - raw[f]).norm() <= 1e-10 * projection_scale);
                assert!(
                    (evaluated.incident_parts[f] - incident[f]).norm() <= 1e-10 * projection_scale
                );
            }
            let power_scale = powers.iter().map(|v| v.abs()).fold(1e-300, f64::max);
            assert!((evaluated.raw_outward_power_w - powers[0]).abs() <= 1e-10 * power_scale);
            assert!((evaluated.corrected_outward_power_w - powers[1]).abs() <= 1e-10 * power_scale);
            let target_reading = target.reading().unwrap();
            assert!(
                (evaluated.enclosed - target_reading.enclosed_e).norm() <= 1e-10 * projection_scale
            );
            assert_eq!(evaluated.direct_feed, target_reading.direct_feed_e);
            assert!((evaluated.total - target_reading.total_e).norm() <= 1e-10 * projection_scale);
            assert_eq!(evaluated.total, evaluated.enclosed + evaluated.direct_feed);
            assert_eq!(evaluated.quadrature_points, 600);
            println!(
                "window{} steps{}..{}: trace relative E/H={:?}, raw parts={:?}, incident parts={:?}, direct={:?}, enclosed={:?}, total={:?}, raw/corrected power={powers:?}",
                window + 1,
                step - 39,
                step,
                [pe[0] / ps[0], pe[1] / ps[1]],
                evaluated.raw_parts,
                evaluated.incident_parts,
                evaluated.direct_feed,
                evaluated.enclosed,
                evaluated.total
            );
            if step == 40 {
                capture.begin_next_window(&full).unwrap();
                target = TargetStream64::new(
                    &axes,
                    &full,
                    &source,
                    surface_bounds,
                    [0., 0., 3000.],
                    0,
                    600,
                    40,
                )
                .unwrap();
            }
        }
    }
    let mut difference = [0f64; 2];
    let mut norm = [0f64; 2];
    for b in observer.plan().blocks() {
        let f = usize::from(b.field == Field::Magnetic);
        for j in 0..b.bounds.count().unwrap() {
            let t = b.offset + j;
            let old = observer.phasor(0, t).unwrap();
            let new = observer.phasor(1, t).unwrap();
            difference[f] = difference[f].hypot((new - old).norm());
            norm[f] = norm[f].hypot(new.norm());
        }
    }
    println!(
        "window-change E/H L2 diagnostic={:?}; not settling or convergence acceptance",
        [
            difference[0] / norm[0].max(1e-300),
            difference[1] / norm[1].max(1e-300)
        ]
    );
    assert_eq!(observer.completed_steps(), 80);
    assert!(!observer.poisoned());
    assert!(observer.phasor(2, 0).is_err());
    assert!(observer.phasor(0, 10_000).is_err());
    assert!(observer.advance_capture().is_err());
    assert!(observer.poisoned());
    assert_eq!(observer.completed_steps(), 80);
    assert!(observer.phasor(2, 0).is_err());
    assert!(observer.phasor(0, 10_000).is_err());
    assert!(observer.evaluate(2).is_err());
    assert!(observer.poisoned());
    assert!(observer.phasor(0, 0).is_err());
    println!(
        "max instantaneous relative E/H={max_native:?}; elapsed_seconds={}",
        watchdog.elapsed().as_secs_f64()
    );
}
