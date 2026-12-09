//! Cross-section eigenmode and peak-phasor observable tests.

use metaclaw_fem::fem::space::free_numbering;
use metaclaw_fem::mesh::cdt2d::{Cdt2dOptions, Pslg, triangulate};
use metaclaw_fem::mesh::topology::build_topology2;
use metaclaw_fem::mesh::{Topology2, TriMesh2};
#[cfg(feature = "harp-lu")]
use metaclaw_fem::oracle::analytic::coax_z0;
use metaclaw_fem::oracle::analytic::{coax_tem_beta, rect_waveguide_beta, te10_alpha_c, wr90};
use metaclaw_fem::port::observables::{
    contour_current, line_voltage, mode_power, polarity_by_voltage, z_power_current,
};
use metaclaw_fem::port::waveguide::{
    ModeMaterial, ModeOptions, ModeProblem, WallKind, mode_fields_at, mode_pencil, solve_modes,
};
use metaclaw_fem::{C64, FemError, MU0};
use std::f64::consts::{PI, TAU};

const F: f64 = 10e9;
const AIR: C64 = C64::new(1.0, 0.0);
const COAX_EPS: f64 = 2.1;
const R_IN: f64 = 0.5e-3;
const R_OUT: f64 = 1.75e-3;
const SIDES: usize = 96;

fn meshing_options() -> Cdt2dOptions {
    Cdt2dOptions {
        min_angle_deg: 0.0,
        ..Default::default()
    }
}

fn rectangle_pslg(nx: usize, ny: usize, slab: bool) -> Pslg {
    let (a, b) = wr90();
    let split = 8e-3;
    let left = nx / 3;
    let x = |i| {
        if !slab {
            a * i as f64 / nx as f64
        } else if i <= left {
            split * i as f64 / left as f64
        } else {
            split + (a - split) * (i - left) as f64 / (nx - left) as f64
        }
    };
    let id = |i, j| (j * (nx + 1) + i) as u32;
    let mut pslg = Pslg {
        label_names: vec!["wall".into()],
        region_names: vec!["air".into()],
        region_seeds: vec![([0.81 * a, 0.43 * b], 0)],
        ..Default::default()
    };
    for j in 0..=ny {
        for i in 0..=nx {
            pslg.points.push([x(i), b * j as f64 / ny as f64]);
        }
    }
    let mut segment = |a, b, label| {
        pslg.segments.push([a, b]);
        pslg.segment_label.push(label);
    };
    for i in 0..nx {
        segment(id(i, 0), id(i + 1, 0), 0);
        segment(id(i, ny), id(i + 1, ny), 0);
    }
    for j in 0..ny {
        segment(id(0, j), id(0, j + 1), 0);
        segment(id(nx, j), id(nx, j + 1), 0);
        if slab {
            segment(id(left, j), id(left, j + 1), 1);
        }
    }
    if slab {
        pslg.region_names.push("slab".into());
        pslg.label_names.push("interface".into());
        pslg.region_seeds.push(([0.40 * split, 0.39 * b], 1));
    }
    pslg
}

fn rectangle(nx: usize, ny: usize, slab: bool) -> TriMesh2 {
    triangulate(&rectangle_pslg(nx, ny, slab), &meshing_options()).unwrap()
}

#[cfg(feature = "harp-lu")]
fn fine_wr90() -> TriMesh2 {
    let (nx, ny) = (32, 18);
    let (a, _) = wr90();
    let h = a / nx as f64;
    let mut pslg = rectangle_pslg(nx, ny, false);
    // Stagger interior rows so triangle diagonals also fit the a/32 limit.
    for j in (1..ny).step_by(2) {
        let start = (nx + 1) * j;
        let y = pslg.points[start][1];
        for i in 1..nx {
            pslg.points[start + i][0] -= h / 2.0;
        }
        pslg.points.push([a - h / 2.0, y]);
    }
    let mesh = triangulate(&pslg, &meshing_options()).unwrap();
    for &[i, j, k] in &mesh.tris {
        for (i, j) in [(i, j), (j, k), (k, i)] {
            let [x, y] = mesh.points[i as usize];
            let [u, v] = mesh.points[j as usize];
            assert!((x - u).hypot(y - v) <= h * (1.0 + 1e-12));
        }
    }
    mesh
}

fn coax(interior: &[f64]) -> TriMesh2 {
    let mut pslg = Pslg {
        label_names: vec!["inner conductor".into(), "outer conductor".into()],
        region_names: vec!["dielectric".into()],
        holes: vec![[0.0, 0.0]],
        region_seeds: vec![([0.51 * (R_IN + R_OUT), 0.007 * R_OUT], 0)],
        ..Default::default()
    };
    for (ring, radius) in [R_IN, R_OUT]
        .into_iter()
        .chain(interior.iter().copied())
        .enumerate()
    {
        for i in 0..SIDES {
            let phi = TAU * i as f64 / SIDES as f64;
            pslg.points.push([radius * phi.cos(), radius * phi.sin()]);
            if ring < 2 {
                let offset = ring * SIDES;
                pslg.segments
                    .push([(offset + i) as u32, (offset + (i + 1) % SIDES) as u32]);
                pslg.segment_label.push(ring as u32);
            }
        }
    }
    triangulate(&pslg, &meshing_options()).unwrap()
}

fn inner_contour(mesh: &TriMesh2) -> Vec<u32> {
    let mut contour = vec![u32::MAX; SIDES];
    for (edge, &[a, b]) in mesh.boundary_edges.iter().enumerate() {
        if mesh.boundary_label[edge] == 0 {
            let start = if (a + 1) % SIDES as u32 == b { a } else { b };
            contour[start as usize] = edge as u32;
        }
    }
    contour
}

fn medium(eps: C64) -> ModeMaterial {
    ModeMaterial { eps, mu_r: 1.0 }
}

fn problem<'a>(mesh: &'a TriMesh2, topo: &'a Topology2, order: u8) -> ModeProblem<'a> {
    ModeProblem {
        mesh,
        topo,
        order,
        frequency_hz: F,
        materials: vec![medium(AIR); mesh.region_names.len()],
        walls: vec![WallKind::Pec; mesh.boundary_names.len()],
    }
}

fn options(beta2: C64) -> ModeOptions {
    ModeOptions {
        target_beta_squared: beta2 * 1.003,
        candidates: 1,
        threads: 1,
        ..Default::default()
    }
}

fn rect_beta(m: u32, n: u32, f: f64, eps: C64) -> C64 {
    let (a, b) = wr90();
    rect_waveguide_beta(a, b, m, n, f, eps, 1.0)
}

fn relative(value: C64, expected: C64) -> f64 {
    (value - expected).norm() / expected.norm()
}

#[test]
fn wr90_te10_order1_to_3() {
    #[cfg(feature = "harp-lu")]
    let mesh = fine_wr90();
    // The dense-only fixture resolves the y-invariant mode on a smaller mesh
    // so unoptimized dense LU stays within the test runtime budget.
    #[cfg(not(feature = "harp-lu"))]
    let mesh = rectangle(16, 1, false);
    let topo = build_topology2(&mesh).unwrap();
    let beta = rect_beta(1, 0, F, AIR);
    let mut o = options(beta * beta);
    if cfg!(feature = "harp-lu") {
        o.threads = 2;
    }
    for (order, cap) in [(1, 1e-3), (2, 1e-6), (3, 1e-8)] {
        let set = solve_modes(&problem(&mesh, &topo, order), &o).unwrap();
        let err = relative(set.modes[0].beta, beta);
        println!(
            "WR-90 TE10 order {order}, {} free DOFs, relative beta error {err:.6e}",
            set.free_dofs
        );
        assert!(err <= cap, "order {order}: {err} > {cap}");
    }
}

#[test]
fn wr90_first_modes_count_and_order() {
    let mesh = rectangle(10, 5, false);
    let topo = build_topology2(&mesh).unwrap();
    let mut problem = problem(&mesh, &topo, 1);
    problem.frequency_hz = 5e9;
    let expected = [(1, 0), (2, 0), (0, 1), (1, 1)]
        .map(|(m, n)| rect_beta(m, n, problem.frequency_hz, AIR).powu(2));
    // Below the first cutoff a single shift isolates the first four physical
    // modes from the pencil's longitudinal zero eigenvalues.
    let shift = expected[0] * 0.52 + expected[3] * 0.48;
    let set = solve_modes(
        &problem,
        &ModeOptions {
            target_beta_squared: shift,
            candidates: 4,
            modes: 4,
            admit_evanescent: true,
            ..options(expected[0])
        },
    )
    .unwrap();
    assert!(set.modes.iter().all(|mode| mode.beta.im.abs() > 80.0));
    let mut found: Vec<_> = set.modes.iter().map(|mode| mode.beta_squared).collect();
    found.sort_by(|a, b| b.re.total_cmp(&a.re));
    assert_eq!(found.len(), 4);
    for (&value, expected) in found.iter().zip(expected) {
        assert!(relative(value, expected) < 0.08, "{value} vs {expected}");
    }
    let refusal = solve_modes(&problem, &options(expected[0])).unwrap_err();
    assert!(refusal.to_string().contains("nonpropagating"));
}

#[test]
fn coax_tem_exact() {
    let mesh = coax(&[]);
    let topo = build_topology2(&mesh).unwrap();
    let mut problem = problem(&mesh, &topo, 0);
    problem.materials[0] = medium(C64::new(COAX_EPS, 0.0));
    let beta = C64::new(coax_tem_beta(F, COAX_EPS, 1.0), 0.0);
    let mut o = options(beta * beta);
    if cfg!(feature = "harp-lu") {
        o.dense_limit = 0;
    }
    let mut set = solve_modes(&problem, &o).unwrap();
    let error = relative(set.modes[0].beta, beta);
    println!("Coax TEM relative beta error {error:.6e}");
    assert!(error <= 1e-10);
    let power = mode_power(&problem, &set, 0).unwrap();
    assert!((power.re - 1.0).abs() < 1e-12);
    let contour = inner_contour(&mesh);
    let current = contour_current(&problem, &set, 0, &contour).unwrap();
    let z = z_power_current(&problem, &set, 0, &contour).unwrap();
    assert!(relative(z * current.norm_sqr(), 2.0 * power) < 1e-12);
    let reversed: Vec<_> = contour.iter().rev().copied().collect();
    assert!(contour_current(&problem, &set, 0, &reversed).is_err());
    set.modes[0].u.fill(C64::new(0.0, 0.0));
    assert!(matches!(
        z_power_current(&problem, &set, 0, &contour),
        Err(FemError::Refused(m)) if m == "nonpositive_incident_power"
    ));
}

#[cfg(feature = "harp-lu")]
#[test]
fn coax_z0_power_current() {
    let mesh = coax(&[0.72e-3, 1.65e-3]);
    let topo = build_topology2(&mesh).unwrap();
    let mut problem = problem(&mesh, &topo, 3);
    problem.materials[0] = medium(C64::new(COAX_EPS, 0.0));
    let beta = C64::new(coax_tem_beta(F, COAX_EPS, 1.0), 0.0);
    let mut o = options(beta * beta);
    o.target_beta_squared = beta * beta * 1.015;
    o.threads = 2;
    let mut set = solve_modes(&problem, &o).unwrap();
    assert!(set.modes[0].relative_residual <= o.residual_tolerance);
    let contour = inner_contour(&mesh);
    let z = z_power_current(&problem, &set, 0, &contour).unwrap();
    let expected = C64::new(coax_z0(R_IN, R_OUT, COAX_EPS, 1.0), 0.0);
    let error = relative(z, expected);
    println!("Coax impedance {z:.8} ohms, relative error {error:.6e}");
    assert!(error <= 2e-3);

    let a = [R_IN, 0.0];
    let b = [R_OUT, 0.0];
    let v = line_voltage(&problem, &set, 0, a, b).unwrap();
    let reverse = line_voltage(&problem, &set, 0, b, a).unwrap();
    assert!((v + reverse).norm() <= 1e-11 * v.norm());
    assert!(line_voltage(&problem, &set, 0, [-R_OUT, 0.0], b).is_err());
    assert!(contour_current(&problem, &set, 0, &contour[1..]).is_err());
    let power = mode_power(&problem, &set, 0).unwrap();
    polarity_by_voltage(&problem, &mut set, 0, a, b).unwrap();
    assert!(line_voltage(&problem, &set, 0, a, b).unwrap().re > 0.0);
    assert_eq!(mode_power(&problem, &set, 0).unwrap(), power);
}

#[test]
fn slab_loaded_two_regions() {
    let mesh = rectangle(9, 3, true);
    let topo = build_topology2(&mesh).unwrap();
    let mut problem = problem(&mesh, &topo, 1);
    let eps = C64::new(2.2, 0.0);
    problem.materials[1] = medium(eps);
    problem.walls[1] = WallKind::Pmc;
    assert!(mesh.tri_region.contains(&0) && mesh.tri_region.contains(&1));
    let empty = rect_beta(1, 0, F, AIR);
    let filled = rect_beta(1, 0, F, eps);
    let target = (empty * empty + filled * filled) * 0.5;
    let set = solve_modes(&problem, &options(target)).unwrap();
    let mode = &set.modes[0];
    assert!(mode.relative_residual <= 1e-10);
    assert!(mode.beta.re > empty.re && mode.beta.re < filled.re);
}

#[test]
fn impedance_walls_attenuation() {
    #[cfg(feature = "harp-lu")]
    let mesh = fine_wr90();
    #[cfg(not(feature = "harp-lu"))]
    let mesh = rectangle(8, 4, false);
    let topo = build_topology2(&mesh).unwrap();
    let mut problem = problem(&mesh, &topo, 1);
    let sigma = 58e6;
    problem.walls[0] = WallKind::Impedance(C64::new(1.0, 1.0) * (PI * F * MU0 / sigma).sqrt());
    let (a, b) = wr90();
    let alpha = te10_alpha_c(a, b, F, sigma, 1.0);
    let beta = rect_beta(1, 0, F, AIR);
    let set = solve_modes(&problem, &options(beta * beta)).unwrap();
    let measured = -set.modes[0].beta.im;
    let err = (measured / alpha - 1.0).abs();
    println!("WR-90 copper attenuation {measured:.8e} Np/m, relative error {err:.6e}");
    assert!(err <= 2e-2, "{measured} vs {alpha}");
}

#[test]
fn power_normalised_and_phase_pivot() {
    let mesh = rectangle(8, 4, false);
    let topo = build_topology2(&mesh).unwrap();
    let problem = problem(&mesh, &topo, 1);
    let mut o = options(rect_beta(1, 0, F, AIR).powu(2));
    o.power_w = 2.75;
    let mut set = solve_modes(&problem, &o).unwrap();
    let mode = &set.modes[0];
    let power = mode_power(&problem, &set, 0).unwrap();
    assert!((power.re - o.power_w).abs() <= 1e-12 * o.power_w);
    assert_eq!(mode.power, power);
    let (_, u) = free_numbering(&set.hcurl);
    let (_, p) = free_numbering(&set.h1);
    let coefficients: Vec<_> = u
        .iter()
        .map(|&i| mode.u[i as usize])
        .chain(p.iter().map(|&i| mode.p[i as usize]))
        .collect();
    let pivot = coefficients[mode.pivot];
    assert!(pivot.re > 0.0 && pivot.im.abs() <= 1e-15 * pivot.re);
    assert!(
        coefficients
            .iter()
            .all(|c| c.norm() <= pivot.re * (1.0 + 1e-15))
    );
    let (e, h) = mode_fields_at(&problem, &set, 0, 0, [0.31, 0.45, 0.24]).unwrap();
    assert!(
        e.iter()
            .chain(&h)
            .all(|v| v.re.is_finite() && v.im.is_finite())
    );
    assert!(mode_fields_at(&problem, &set, 0, 0, [0.31, 0.45, -0.24]).is_err());

    let (a, b) = wr90();
    let (bottom, top) = ([a / 2.0, 0.0], [a / 2.0, b]);
    let v = line_voltage(&problem, &set, 0, bottom, top).unwrap();
    let reverse = line_voltage(&problem, &set, 0, top, bottom).unwrap();
    assert!(v.norm() > 0.0 && (v + reverse).norm() <= 1e-12 * v.norm());
    let inside = line_voltage(&problem, &set, 0, [bottom[0], f64::MIN_POSITIVE], top).unwrap();
    assert!(relative(inside, v) <= 1e-12);
    assert!(line_voltage(&problem, &set, 0, [bottom[0], -f64::MIN_POSITIVE], top).is_err());
    polarity_by_voltage(&problem, &mut set, 0, bottom, top).unwrap();
    assert!(line_voltage(&problem, &set, 0, bottom, top).unwrap().re > 0.0);
    assert_eq!(mode_power(&problem, &set, 0).unwrap(), power);
}

#[cfg(feature = "harp-lu")]
#[test]
fn dense_and_sparse_paths_agree() {
    let mesh = rectangle(8, 4, false);
    let topo = build_topology2(&mesh).unwrap();
    let mut problem = problem(&mesh, &topo, 1);
    problem.materials[0].eps.im = -0.001;
    let mut o = options(rect_beta(1, 0, F, problem.materials[0].eps).powu(2));
    let dense = solve_modes(&problem, &o).unwrap();
    o.dense_limit = 0;
    let sparse = solve_modes(&problem, &o).unwrap();
    assert_eq!(dense.path, "dense_lu");
    assert_eq!(sparse.path, "rust_sparse_lu");
    assert!(relative(sparse.modes[0].beta_squared, dense.modes[0].beta_squared) <= 1e-10);
}

#[test]
fn pencil_bitwise_across_threads() {
    let mesh = rectangle(10, 5, true);
    let topo = build_topology2(&mesh).unwrap();
    let mut problem = problem(&mesh, &topo, 2);
    problem.materials[1] = medium(C64::new(2.2, -0.001));
    problem.walls[0] = WallKind::Impedance(C64::new(0.025, 0.025));
    problem.walls[1] = WallKind::Pmc;
    let one = mode_pencil(&problem, 1).unwrap();
    for threads in [2, 4] {
        let parallel = mode_pencil(&problem, threads).unwrap();
        for (a, b) in [(&one.0, &parallel.0), (&one.1, &parallel.1)] {
            assert_eq!(a, b);
            assert_eq!(*a, a.transpose());
            for (a, b) in a.data.iter().zip(&b.data) {
                assert_eq!(a.re.to_bits(), b.re.to_bits());
                assert_eq!(a.im.to_bits(), b.im.to_bits());
            }
        }
        assert_eq!(one.2, parallel.2);
        assert_eq!(one.3, parallel.3);
    }
}

#[test]
fn refusals() {
    let empty = TriMesh2::default();
    let topo = Topology2::default();
    let mut empty_problem = problem(&empty, &topo, 1);
    empty_problem.walls.clear();
    let beta = rect_beta(1, 0, F, AIR);
    let o = options(beta * beta);
    assert!(
        matches!(solve_modes(&empty_problem, &o), Err(FemError::Invalid(m)) if m.contains("no elements"))
    );

    let mesh = rectangle(2, 1, false);
    let topo = build_topology2(&mesh).unwrap();
    let mut p = problem(&mesh, &topo, 1);
    p.walls.clear();
    assert!(matches!(solve_modes(&p, &o), Err(FemError::Invalid(m)) if m.contains("wall kind")));
    p.walls.push(WallKind::Pec);

    let mut invalid = o.clone();
    invalid.target_beta_squared.re = f64::NAN;
    assert!(matches!(solve_modes(&p, &invalid), Err(FemError::Invalid(m)) if m.contains("target")));
    invalid = o.clone();
    invalid.candidates = 100;
    assert!(
        matches!(solve_modes(&p, &invalid), Err(FemError::Refused(m)) if m.contains("too few free DOFs"))
    );
    invalid = o;
    invalid.power_w = 0.0;
    assert!(
        matches!(solve_modes(&p, &invalid), Err(FemError::Invalid(m)) if m.contains("incident power"))
    );

    let mut unlabelled = mesh.clone();
    unlabelled.boundary_edges.pop();
    unlabelled.boundary_label.pop();
    let mut incomplete_topology = topo.clone();
    incomplete_topology.boundary_edge_index.pop();
    let p = problem(&unlabelled, &incomplete_topology, 1);
    assert!(
        matches!(mode_pencil(&p, 1), Err(FemError::Invalid(m)) if m.contains("missing wall label"))
    );
}

#[test]
#[ignore = "fine order-three mode benchmark"]
fn bench_modes_wr90_order3() {
    #[cfg(feature = "harp-lu")]
    let mesh = fine_wr90();
    #[cfg(not(feature = "harp-lu"))]
    let mesh = rectangle(16, 1, false);
    let topo = build_topology2(&mesh).unwrap();
    let problem = problem(&mesh, &topo, 3);
    let mut o = options(rect_beta(1, 0, F, AIR).powu(2));
    o.threads = 4;
    let start = std::time::Instant::now();
    let set = solve_modes(&problem, &o).unwrap();
    println!(
        "WR-90 order 3: {} free DOFs via {} in {:.3?}",
        set.free_dofs,
        set.path,
        start.elapsed()
    );
}
