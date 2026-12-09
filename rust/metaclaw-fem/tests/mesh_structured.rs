use metaclaw_fem::mesh::{
    TET_FACES, TetMesh, TriMesh2,
    extrude::{ExtrudeSpec, Layer, LayerRegion, extrude},
    structured::{BoxRegion, StructuredSpec, graded_axis, structured_tet_mesh},
};
use metaclaw_fem::{FemError, Point3, par::with_threads};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

fn grid(nx: u32, ny: u32, nz: u32) -> StructuredSpec {
    let lines = |n| (0..=n).map(f64::from).collect();
    StructuredSpec {
        x: lines(nx),
        y: lines(ny),
        z: lines(nz),
        background_region: 0,
        boxes: Vec::new(),
        region_names: vec!["bulk".into()],
        void_regions: Vec::new(),
        outer_names: ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"].map(String::from),
    }
}

fn rectangle(nx: u32, ny: u32) -> TriMesh2 {
    let mut mesh = TriMesh2 {
        region_names: vec!["base".into()],
        boundary_names: ["left", "right", "front", "back"]
            .map(String::from)
            .to_vec(),
        ..TriMesh2::default()
    };
    let vertex = |i, j| j * (nx + 1) + i;
    for j in 0..=ny {
        for i in 0..=nx {
            mesh.points.push([f64::from(i), f64::from(j)]);
        }
    }
    for j in 0..ny {
        for i in 0..nx {
            let [a, b, c, d] = [
                vertex(i, j),
                vertex(i + 1, j),
                vertex(i, j + 1),
                vertex(i + 1, j + 1),
            ];
            mesh.tris.extend([[a, b, d], [a, d, c]]);
            for (on_boundary, edge, label) in [
                (i == 0, [a, c], 0),
                (i + 1 == nx, [b, d], 1),
                (j == 0, [a, b], 2),
                (j + 1 == ny, [c, d], 3),
            ] {
                if on_boundary {
                    mesh.boundary_edges.push(edge);
                    mesh.boundary_label.push(label);
                }
            }
        }
    }
    mesh.tri_region.resize(mesh.tris.len(), 0);
    mesh
}

fn triangle() -> TriMesh2 {
    TriMesh2 {
        points: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        tris: vec![[0, 1, 2]],
        tri_region: vec![0],
        region_names: vec!["base".into()],
        boundary_edges: vec![[0, 1], [1, 2], [2, 0]],
        boundary_label: vec![0, 0, 0],
        boundary_names: vec!["rim".into()],
    }
}

fn layer(z0: f64, z1: f64, divisions: u32) -> Layer {
    Layer {
        z0,
        z1,
        divisions,
        regions: vec![LayerRegion::Solid(0)],
    }
}

fn extrusion(base: TriMesh2, layers: Vec<Layer>) -> ExtrudeSpec {
    ExtrudeSpec {
        base,
        layers,
        region_names: vec!["solid".into()],
        void_names: Vec::new(),
        bottom_name: "bottom".into(),
        top_name: "top".into(),
    }
}

fn conforming(mesh: &TetMesh) {
    mesh.validate_basic().unwrap();
    let mut faces = HashMap::new();
    for tet in &mesh.tets {
        for face in TET_FACES {
            let mut key = face.map(|v| tet[v]);
            key.sort_unstable();
            let count = faces.entry(key).or_insert(0);
            *count += 1;
            assert!(*count <= 2, "nonmanifold face {key:?}");
        }
    }
    let mut labelled = HashSet::new();
    for &face in &mesh.boundary_tris {
        let mut key = face;
        key.sort_unstable();
        assert!(labelled.insert(key), "duplicate labelled face {key:?}");
        assert!(
            faces.contains_key(&key),
            "label has no incident tet {key:?}"
        );
    }
    for (face, count) in faces {
        assert!(
            count == 2 || labelled.contains(&face),
            "unlabelled exterior face {face:?}"
        );
    }
}

fn sub(a: Point3, b: Point3) -> Point3 {
    std::array::from_fn(|i| a[i] - b[i])
}

fn cross(a: Point3, b: Point3) -> Point3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: Point3, b: Point3) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn volumes(mesh: &TetMesh) -> Vec<f64> {
    let mut sums = vec![0.0; mesh.region_names.len()];
    for (&tet, &region) in mesh.tets.iter().zip(&mesh.tet_region) {
        let [a, b, c, d] = tet.map(|id| mesh.points[id as usize]);
        let volume = dot(sub(b, a), cross(sub(c, a), sub(d, a))) / 6.0;
        assert!(volume > 0.0, "nonpositive volume for {tet:?}");
        sums[region as usize] += volume;
    }
    sums
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

fn label_count(mesh: &TetMesh, name: &str) -> usize {
    mesh.boundary_label
        .iter()
        .filter(|&&id| mesh.boundary_names[id as usize] == name)
        .count()
}

#[test]
fn single_cell_six_tets_fill_cube() {
    let mesh = structured_tet_mesh(&grid(1, 1, 1)).unwrap();
    assert_eq!(
        mesh.tets,
        [
            [0, 1, 3, 7],
            [0, 1, 7, 5],
            [0, 2, 7, 3],
            [0, 2, 6, 7],
            [0, 4, 5, 7],
            [0, 4, 7, 6],
        ]
    );
    assert_eq!(mesh.boundary_label.len(), 12);
    close(volumes(&mesh)[0], 1.0, 1e-15);
    conforming(&mesh);
}

#[test]
fn structured_box_regions_volumes_and_labels() {
    let mut spec = grid(4, 3, 2);
    spec.region_names.extend(["zinc".into(), "alloy".into()]);
    spec.boxes = vec![
        BoxRegion {
            min: [0., 0., 0.],
            max: [3., 2., 2.],
            region: 1,
        },
        BoxRegion {
            min: [1., 1., 0.],
            max: [4., 3., 1.],
            region: 2,
        },
    ];
    let mesh = structured_tet_mesh(&spec).unwrap();
    for (actual, expected) in volumes(&mesh).into_iter().zip([8., 10., 6.]) {
        close(actual, expected, expected * 1e-14);
    }
    assert_eq!(
        mesh.boundary_names,
        [
            "xmin",
            "xmax",
            "ymin",
            "ymax",
            "zmin",
            "zmax",
            "iface:alloy|bulk",
            "iface:alloy|zinc",
            "iface:bulk|zinc",
        ]
    );
    conforming(&mesh);
}

#[test]
fn structured_void_walls() {
    let mut spec = grid(4, 4, 4);
    spec.region_names.push("metal".into());
    spec.void_regions.push(1);
    spec.boxes.push(BoxRegion {
        min: [1.; 3],
        max: [3.; 3],
        region: 1,
    });
    let mesh = structured_tet_mesh(&spec).unwrap();
    assert_eq!(mesh.points.len(), 5_usize.pow(3) - 1);
    assert!(mesh.tet_region.iter().all(|&r| r == 0));
    let mut area = 0.0;
    for (&face, &label) in mesh.boundary_tris.iter().zip(&mesh.boundary_label) {
        if mesh.boundary_names[label as usize] == "wall:metal" {
            let [a, b, c] = face.map(|v| mesh.points[v as usize]);
            let normal = cross(sub(b, a), sub(c, a));
            area += dot(normal, normal).sqrt() / 2.0;
        }
    }
    close(area, 24.0, 1e-14);
    close(volumes(&mesh)[0], 56.0, 56.0 * 1e-14);
    conforming(&mesh);
}

#[test]
fn structured_refuses_box_off_grid() {
    let mut spec = grid(2, 2, 2);
    spec.boxes.push(BoxRegion {
        min: [0.5, 0., 0.],
        max: [1.; 3],
        region: 0,
    });
    assert!(matches!(
        structured_tet_mesh(&spec),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn structured_refuses_unsorted_lines() {
    let mut spec = grid(2, 2, 2);
    spec.x.swap(1, 2);
    assert!(matches!(
        structured_tet_mesh(&spec),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn kuhn_dihedral_angles_on_cubes() {
    let mesh = structured_tet_mesh(&grid(2, 2, 2)).unwrap();
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for tet in mesh.tets {
        let points = tet.map(|v| mesh.points[v as usize]);
        let normals = std::array::from_fn::<_, 4, _>(|i| {
            let [a, b, c] = TET_FACES[i].map(|v| points[v]);
            let mut n = cross(sub(b, a), sub(c, a));
            if dot(n, sub(points[i], a)) > 0.0 {
                n = n.map(|v| -v);
            }
            n
        });
        for (i, &a) in normals.iter().enumerate() {
            for &b in &normals[i + 1..] {
                let cosine = -dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
                let angle = cosine.clamp(-1.0, 1.0).acos().to_degrees();
                min = min.min(angle);
                max = max.max(angle);
            }
        }
    }
    close(min, 45.0, 1e-12);
    close(max, 90.0, 1e-12);
}

#[test]
fn graded_axis_hits_refinement_points() {
    let lines = graded_axis(-1.0, 4.0, 0.6, &[(2.3, 0.08), (0.5, 0.1), (2.3, 0.1)], 0.2).unwrap();
    assert_eq!(lines.first(), Some(&-1.0));
    assert_eq!(lines.last(), Some(&4.0));
    assert!(lines.contains(&0.5) && lines.contains(&2.3));
    assert!(lines.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn graded_axis_ratio_bounded() {
    let grading = 0.25;
    let lines = graded_axis(0.0, 2.0, 0.4, &[(0.0, 0.02)], grading).unwrap();
    for w in lines.windows(3) {
        let [a, b] = [w[1] - w[0], w[2] - w[1]];
        assert!(a.max(b) / a.min(b) <= 1.0 + grading + 1e-12);
    }
}

#[test]
fn extrude_counts() {
    let spec = extrusion(triangle(), vec![layer(0., 2., 2), layer(2., 5., 3)]);
    let mesh = extrude(&spec).unwrap();
    assert_eq!(mesh.tets.len(), 15);
    assert_eq!(mesh.points.len(), 18);
    assert_eq!(mesh.tets[..3], [[0, 1, 2, 5], [0, 1, 5, 4], [0, 3, 4, 5]]);
    close(volumes(&mesh)[0], 2.5, 1e-14);
    conforming(&mesh);
}

#[test]
fn extrude_conformity_and_volume() {
    let mut spec = extrusion(
        rectangle(6, 4),
        vec![layer(-1., 0., 2), layer(0., 2., 2), layer(2., 3., 2)],
    );
    spec.region_names.push("coating".into());
    spec.layers[1].regions[0] = LayerRegion::Solid(1);
    let mesh = extrude(&spec).unwrap();
    conforming(&mesh);
    let volume: f64 = volumes(&mesh).iter().sum();
    close(volume, 24.0 * 4.0, 24.0 * 4.0 * 1e-14);
    assert_eq!(label_count(&mesh, "iface:coating|solid"), 96);
}

#[test]
fn extrude_void_and_interior_labels() {
    let mut base = rectangle(1, 1);
    base.region_names.push("cutout".into());
    base.tri_region[1] = 1;
    base.boundary_edges.push([3, 0]);
    base.boundary_names.push("sheet".into());
    base.boundary_label.push(4);
    let mut spec = extrusion(
        base,
        vec![layer(0., 1., 1), layer(1., 2., 1), layer(2., 3., 1)],
    );
    spec.void_names.push("cavity".into());
    for layer in &mut spec.layers {
        layer.regions.push(LayerRegion::Solid(0));
    }
    spec.layers[1].regions[1] = LayerRegion::Void(0);
    let mesh = extrude(&spec).unwrap();
    assert_eq!(mesh.tets.len(), 15);
    assert_eq!(
        mesh.boundary_names,
        [
            "bottom", "top", "left", "right", "front", "back", "sheet", "cavity"
        ]
    );
    assert_eq!(label_count(&mesh, "sheet"), 4);
    assert_eq!(label_count(&mesh, "cavity"), 4);
    assert_eq!(label_count(&mesh, "bottom"), 2);
    assert_eq!(label_count(&mesh, "top"), 2);
    close(volumes(&mesh)[0], 2.5, 1e-14);
    conforming(&mesh);

    spec.layers[0].regions.fill(LayerRegion::Void(0));
    spec.layers[1].regions.fill(LayerRegion::Void(0));
    let mesh = extrude(&spec).unwrap();
    assert_eq!(mesh.points.len(), 8);
    assert_eq!(mesh.points[0][2], 2.0);
    assert_eq!(label_count(&mesh, "bottom"), 0);
    assert_eq!(label_count(&mesh, "cavity"), 2);
    conforming(&mesh);
}

#[test]
fn extrude_refuses_gap_between_layers() {
    let spec = extrusion(triangle(), vec![layer(0., 1., 1), layer(2., 3., 1)]);
    assert!(matches!(extrude(&spec), Err(FemError::Invalid(_))));
}

#[test]
fn extrude_refuses_clockwise_base() {
    let mut base = triangle();
    base.tris[0].swap(1, 2);
    let spec = extrusion(base, vec![layer(0., 1., 1)]);
    assert!(matches!(extrude(&spec), Err(FemError::Invalid(_))));
}

#[test]
fn meshes_identical_across_threads() {
    let mut spec = grid(4, 4, 4);
    spec.region_names.extend(["void".into(), "box".into()]);
    spec.void_regions.push(1);
    spec.boxes.extend([
        BoxRegion {
            min: [1.; 3],
            max: [3.; 3],
            region: 1,
        },
        BoxRegion {
            min: [2., 0., 0.],
            max: [4.; 3],
            region: 2,
        },
    ]);
    let extrusion = extrusion(rectangle(6, 4), vec![layer(0., 1., 3), layer(1., 2., 4)]);
    let run = |threads| {
        with_threads(threads, || {
            (
                structured_tet_mesh(&spec).unwrap(),
                extrude(&extrusion).unwrap(),
            )
        })
        .unwrap()
    };
    let (one_box, one_extrusion) = run(1);
    let (four_box, four_extrusion) = run(4);
    for (one, four) in [(one_box, four_box), (one_extrusion, four_extrusion)] {
        assert_eq!(one, four);
        assert!(
            one.points
                .iter()
                .zip(&four.points)
                .all(|(a, b)| a.map(f64::to_bits) == b.map(f64::to_bits))
        );
    }
}

#[test]
#[ignore]
fn bench_structured_and_extrude_1m() {
    let spec = grid(55, 55, 55);
    let start = Instant::now();
    let mesh = with_threads(4, || structured_tet_mesh(&spec))
        .unwrap()
        .unwrap();
    println!(
        "structured: {} tets in {:.3} s",
        mesh.tets.len(),
        start.elapsed().as_secs_f64()
    );
    assert_eq!(mesh.tets.len(), 998_250);
    drop(mesh);

    let spec = extrusion(rectangle(75, 75), vec![layer(0., 30., 30)]);
    let start = Instant::now();
    let mesh = with_threads(4, || extrude(&spec)).unwrap().unwrap();
    println!(
        "extrude: {} tets in {:.3} s",
        mesh.tets.len(),
        start.elapsed().as_secs_f64()
    );
    assert_eq!(mesh.tets.len(), 1_012_500);
}
