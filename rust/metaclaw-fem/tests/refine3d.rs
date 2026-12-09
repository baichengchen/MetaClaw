use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use metaclaw_fem::mesh::TetMesh;
use metaclaw_fem::mesh::io::{read_tet_mesh_npz, write_tet_mesh_npz};
use metaclaw_fem::mesh::optimize::improve_slivers;
use metaclaw_fem::mesh::plc::{BoxSpec, Plc, box_stack_plc, cylinder_plc};
use metaclaw_fem::mesh::predicates::{orient3d, orient3d_sign};
use metaclaw_fem::mesh::quality::{dihedral_angles, radius_edge_ratio};
use metaclaw_fem::mesh::refine3d::{MeshReport, RefineOptions, SizeField, mesh_plc};
use metaclaw_fem::mesh::topology::build_topology;
use metaclaw_fem::{FemError, NONE, Point3};

fn labels() -> [String; 6] {
    ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"].map(String::from)
}

fn a_box(min: Point3, max: Point3, region: u32) -> BoxSpec {
    BoxSpec { min, max, region }
}

fn stack(boxes: &[BoxSpec], names: &[&str]) -> Plc {
    box_stack_plc(
        boxes,
        &names.iter().map(|&s| s.into()).collect::<Vec<_>>(),
        &labels(),
    )
    .unwrap()
}

fn cube() -> BoxSpec {
    a_box([0.0; 3], [1.0; 3], 0)
}

fn uniform(h: f64) -> SizeField {
    SizeField {
        global_maxh: h,
        region_maxh: Vec::new(),
        points: Vec::new(),
        grading: 0.3,
    }
}

fn generate(plc: &Plc, size: &SizeField, threads: usize) -> (TetMesh, MeshReport) {
    let opts = RefineOptions {
        threads,
        max_points: 20_000,
        ..RefineOptions::default()
    };
    let (mesh, report) = mesh_plc(plc, size, &opts).unwrap();
    println!("{report:?}");
    check(plc, &mesh, &report, size);
    (mesh, report)
}

fn min_angle(p: [Point3; 4]) -> f64 {
    dihedral_angles(p)
        .into_iter()
        .fold(f64::INFINITY, f64::min)
        .to_degrees()
}

fn check(plc: &Plc, mesh: &TetMesh, report: &MeshReport, size: &SizeField) {
    let topo = build_topology(mesh).unwrap();
    assert_eq!(mesh.boundary_names, plc.boundary_names);
    assert_eq!(mesh.region_names, plc.region_names);
    assert_eq!(report.tets, mesh.tets.len());
    assert_eq!(report.points, mesh.points.len());
    assert_eq!(report.steiner, mesh.points.len() - plc.points.len());
    assert!(!mesh.tets.is_empty());
    let mut labelled = vec![false; topo.faces.len()];
    for &f in &topo.boundary_tri_face {
        labelled[f as usize] = true;
    }
    for (i, &[a, b]) in topo.face_tets.iter().enumerate() {
        assert!(
            labelled[i]
                || (b != NONE && mesh.tet_region[a as usize] == mesh.tet_region[b as usize])
        );
    }
    let mut angle = f64::INFINITY;
    let mut below = 0;
    let mut radius = 0.0_f64;
    let mut relative = 0.0_f64;
    for (t, &region) in mesh.tets.iter().zip(&mesh.tet_region) {
        let p = t.map(|i| mesh.points[i as usize]);
        let deg = min_angle(p);
        angle = angle.min(deg);
        below += usize::from(deg < 10.0);
        radius = radius.max(radius_edge_ratio(p));
        let c = std::array::from_fn(|i| p.iter().map(|v| v[i] / 4.0).sum::<f64>());
        let h = size.h_at(c, region);
        for a in p {
            for b in p {
                let d = (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2]);
                relative = relative.max(d / h);
            }
        }
    }
    assert_eq!(report.min_dihedral_deg.to_bits(), angle.to_bits());
    assert_eq!(
        report.fraction_below_10_deg,
        below as f64 / mesh.tets.len() as f64
    );
    assert!((report.max_radius_edge_unprotected - radius).abs() < 1e-12);
    assert!((report.max_edge_over_h - relative).abs() < 1e-12);
    assert!(angle >= 5.0 && radius <= 2.0 && relative <= 1.05);
}

fn assert_volumes(mesh: &TetMesh, expected: &[f64]) {
    let mut volumes = vec![0.0; expected.len()];
    for (&tet, &r) in mesh.tets.iter().zip(&mesh.tet_region) {
        let [a, b, c, d] = tet.map(|v| mesh.points[v as usize]);
        volumes[r as usize] += orient3d(a, b, c, d) / 6.0;
    }
    for (volume, &target) in volumes.into_iter().zip(expected) {
        assert!(
            (volume - target).abs() <= 1e-12 * target,
            "{volume} != {target}"
        );
    }
}
#[test]
fn cube_uniform_maxh() {
    let plc = stack(&[cube()], &["solid"]);
    let (mesh, _) = generate(&plc, &uniform(0.2), 2);
    assert_volumes(&mesh, &[1.0]);
}

#[test]
fn box_in_box_region_maxh() {
    let plc = stack(
        &[cube(), a_box([0.25; 3], [0.75; 3], 1)],
        &["outer", "inner"],
    );
    let mut size = uniform(0.32);
    size.region_maxh = vec![None, Some(0.17)];
    let (mesh, _) = generate(&plc, &size, 2);
    assert_volumes(&mesh, &[0.875, 0.125]);
    assert!(mesh.tet_region.contains(&0));
    assert!(mesh.tet_region.contains(&1));
    let mut size_sums = [0.0; 2];
    let mut counts = [0; 2];
    for (&tet, &r) in mesh.tets.iter().zip(&mesh.tet_region) {
        let corners = tet.map(|v| mesh.points[v as usize]);
        let longest = metaclaw_fem::mesh::TET_EDGES
            .map(|[a, b]| {
                let [p, q] = [corners[a], corners[b]];
                (p[0] - q[0]).hypot(p[1] - q[1]).hypot(p[2] - q[2])
            })
            .into_iter()
            .fold(0.0, f64::max);
        size_sums[r as usize] += longest;
        counts[r as usize] += 1;
    }
    assert!(size_sums[1] / f64::from(counts[1]) < size_sums[0] / f64::from(counts[0]));
}

struct TempMeshFolder(PathBuf);

impl TempMeshFolder {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let parent =
            std::env::var_os("CARGO_TARGET_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let path = parent.join(format!(
            "m6-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempMeshFolder {
    fn drop(&mut self) {
        for name in ["coarse.npz", "fine.npz"] {
            let path = self.0.join(name);
            if path.exists() {
                std::fs::remove_file(path).unwrap();
            }
        }
        std::fs::remove_dir(&self.0).unwrap();
    }
}

#[test]
fn c2_box_for_m6() {
    let plc = stack(&[a_box([0.0; 3], [1.0, 0.6, 0.8], 0)], &["c2"]);
    let tmp = TempMeshFolder::new();
    let mut counts = Vec::new();
    for (name, h) in [("coarse.npz", 0.25), ("fine.npz", 0.125)] {
        let (mesh, _) = generate(&plc, &uniform(h), 2);
        assert_volumes(&mesh, &[0.48]);
        let path = tmp.0.join(name);
        write_tet_mesh_npz(&path, &mesh).unwrap();
        assert_eq!(read_tet_mesh_npz(&path).unwrap(), mesh);
        counts.push(mesh.tets.len());
    }
    assert!(counts[1] > counts[0]);
    let path = tmp.0.clone();
    drop(tmp);
    assert!(!path.exists());
}

#[test]
fn slab_c3_two_regions() {
    let plc = stack(
        &[cube(), a_box([0.0, 0.0, 0.3], [1.0; 3], 1)],
        &["lower", "upper"],
    );
    let (mesh, _) = generate(&plc, &uniform(0.26), 2);
    assert_volumes(&mesh, &[0.3, 0.7]);
    let topo = build_topology(&mesh).unwrap();
    let interface = mesh
        .boundary_names
        .iter()
        .position(|name| name == "iface:0-1")
        .unwrap();
    let mut count = 0;
    for (&face, &label) in topo.boundary_tri_face.iter().zip(&mesh.boundary_label) {
        if label as usize != interface {
            continue;
        }
        count += 1;
        for v in topo.faces[face as usize] {
            assert_eq!(mesh.points[v as usize][2], 0.3);
        }
        let mut regions = topo.face_tets[face as usize].map(|t| mesh.tet_region[t as usize]);
        regions.sort_unstable();
        assert_eq!(regions, [0, 1]);
    }
    assert!(count > 0);
}

#[test]
fn cylinder_in_box_grading() {
    let mut plc = cylinder_plc(
        [0.5; 2],
        0.25,
        32,
        0.25,
        0.75,
        1,
        Some((cube(), labels())),
        &["matrix".into(), "cylinder".into()],
        "side",
    )
    .unwrap();
    plc.region_seeds = vec![([0.117, 0.283, 0.493], 0), ([0.481, 0.533, 0.619], 1)];
    let mut size = uniform(0.45);
    size.points = vec![
        ([0.5, 0.5, 0.375], 0.25, 0.6),
        ([0.5, 0.5, 0.625], 0.25, 0.6),
    ];
    assert_eq!(size.h_at([0.5, 0.5, 0.375], 1), 0.25);
    assert!((size.h_at([0.5, 0.5, 0.5], 1) - 0.2875).abs() < 1e-15);
    let (mesh, _) = generate(&plc, &size, 2);
    let volume = 16.0 * 0.25_f64.powi(2) * (std::f64::consts::TAU / 32.0).sin() * 0.5;
    assert_volumes(&mesh, &[1.0 - volume, volume]);
}

fn tetrahedron(points: [Point3; 4], seed: Point3) -> Plc {
    Plc {
        points: points.into(),
        facet_tris: vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        facet_label: vec![0; 4],
        facet_polygon: (0..4).collect(),
        region_seeds: vec![(seed, 0)],
        region_names: vec!["tetrahedron".into()],
        boundary_names: vec!["surface".into()],
        ..Plc::default()
    }
}

#[test]
fn sliver_improvement_monotone() {
    let shell = tetrahedron(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        [0.2; 3],
    );
    let mut mesh = TetMesh {
        points: shell.points,
        boundary_tris: shell.facet_tris,
        boundary_label: shell.facet_label,
        region_names: shell.region_names,
        boundary_names: shell.boundary_names,
        tet_region: vec![0; 4],
        ..TetMesh::default()
    };
    mesh.points.push([0.29, 0.32, 0.004]);
    for &[a, b, c] in &mesh.boundary_tris {
        let mut tet = [a, b, c, 4];
        let [p, q, r, s] = tet.map(|v| mesh.points[v as usize]);
        if orient3d_sign(p, q, r, s) < 0 {
            tet.swap(2, 3);
        }
        mesh.tets.push(tet);
    }
    let metrics = |m: &TetMesh| {
        let q: Vec<_> = m
            .tets
            .iter()
            .map(|t| min_angle(t.map(|v| m.points[v as usize])))
            .collect();
        (
            q.iter().copied().fold(f64::INFINITY, f64::min),
            q.iter().filter(|&&x| x < 10.0).count() as f64 / q.len() as f64,
        )
    };
    let before = metrics(&mesh);
    assert!(before.0 < 5.0);
    assert!(improve_slivers(&mut mesh, &[], 10.0, 2).unwrap() > 0);
    let after = metrics(&mesh);
    println!("minimum dihedral and fraction below ten degrees: {before:?} to {after:?}");
    assert!(after.0 > before.0 && after.1 <= before.1);
    assert!(after.0 >= 5.0);
    build_topology(&mesh).unwrap();
}

#[test]
fn bitwise_identical_across_threads() {
    let plc = stack(&[cube()], &["solid"]);
    let (a, mut qa) = generate(&plc, &uniform(0.3), 1);
    let (b, mut qb) = generate(&plc, &uniform(0.3), 4);
    assert_eq!(a, b);
    let bits = |m: &TetMesh| {
        m.points
            .iter()
            .map(|p| p.map(f64::to_bits))
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&a), bits(&b));
    qa.seconds_by_stage.clear();
    qb.seconds_by_stage.clear();
    assert_eq!(qa, qb);
    // A regular tetrahedron exercises the non-lattice refinement path.
    let plc = tetrahedron(
        [[0.0; 3], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
        [0.4; 3],
    );
    let opts = RefineOptions {
        max_points: 128,
        ..RefineOptions::default()
    };
    let size = uniform(1.35);
    let (a, report) = mesh_plc(&plc, &size, &opts).unwrap();
    let (b, _) = mesh_plc(&plc, &size, &RefineOptions { threads: 4, ..opts }).unwrap();
    assert_eq!(a, b);
    assert_eq!(bits(&a), bits(&b));
    assert!(report.steiner > 0);
    build_topology(&a).unwrap();
}

#[test]
fn refuses_below_5_deg_when_impossible() {
    let plc = tetrahedron(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.01],
        ],
        [0.1, 0.5, 0.001],
    );
    let err = mesh_plc(&plc, &uniform(0.5), &RefineOptions::default()).unwrap_err();
    assert!(matches!(err, FemError::Geometry(_)));
    assert!(err.to_string().contains("degrees"), "{err}");
    println!("{err}");
}

#[test]
#[ignore = "P5 measurement, approximately one million tetrahedra"]
fn bench_mesh_board_1m() {
    let plc = stack(
        &[
            a_box([0.0; 3], [1.0, 0.8, 0.25], 0),
            a_box([0.125, 0.125, 0.0625], [0.875, 0.625, 0.1875], 1),
        ],
        &["air", "dielectric"],
    );
    let opts = RefineOptions {
        threads: 4,
        max_points: 500_000,
        ..RefineOptions::default()
    };
    let (_, r) = mesh_plc(&plc, &uniform(0.018), &opts).unwrap();
    println!(
        "{} tets, {} points, {} Steiner",
        r.tets, r.points, r.steiner
    );
    for (stage, sec) in r.seconds_by_stage {
        println!("{stage} {sec:.6} s");
    }
}
