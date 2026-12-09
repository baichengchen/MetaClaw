use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use metaclaw_fem::mesh::TetMesh;
use metaclaw_fem::mesh::cdt2d::{Cdt2dOptions, Pslg, triangulate};
use metaclaw_fem::mesh::delaunay3d::delaunay3d;
use metaclaw_fem::mesh::plc::{BoxSpec, Plc, box_stack_plc, cylinder_plc, write_plc_npz};
use metaclaw_fem::mesh::predicates::{orient2d, orient3d};
use metaclaw_fem::mesh::recover::{RecoverOptions, RecoverStats, recover_plc};
use metaclaw_fem::mesh::topology::build_topology;
use metaclaw_fem::{FemError, NONE, Point2, Point3};

const RELATIVE_TOLERANCE: f64 = 1e-12;

fn names<const N: usize>(names: [&str; N]) -> [String; N] {
    names.map(String::from)
}

fn outer_names() -> [String; 6] {
    names(["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"])
}

fn unit_box() -> BoxSpec {
    BoxSpec {
        min: [0.0; 3],
        max: [1.0; 3],
        region: 0,
    }
}

fn inner_box(region: u32) -> BoxSpec {
    BoxSpec {
        min: [0.25; 3],
        max: [0.75; 3],
        region,
    }
}

fn cube() -> Plc {
    // Use the cube hull's Delaunay diagonals for this zero-Steiner fixture.
    Plc {
        points: vec![
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
        ],
        facet_tris: vec![
            [0, 1, 3],
            [1, 2, 3],
            [4, 5, 7],
            [5, 6, 7],
            [0, 3, 4],
            [3, 4, 7],
            [1, 2, 5],
            [2, 5, 6],
            [0, 1, 4],
            [1, 4, 5],
            [2, 3, 7],
            [2, 6, 7],
        ],
        facet_label: (0..6).flat_map(|label| [label; 2]).collect(),
        facet_polygon: (0..6).flat_map(|id| [id; 2]).collect(),
        region_seeds: vec![([0.211, 0.327, 0.419], 0)],
        region_names: vec!["solid".into()],
        boundary_names: outer_names().into(),
        ..Plc::default()
    }
}

fn box_in_box() -> Plc {
    box_stack_plc(
        &[unit_box(), inner_box(1)],
        &names(["outer", "inner"]),
        &outer_names(),
    )
    .unwrap()
}

fn save_reproducer(name: &str, plc: &Plc) {
    if std::env::var_os("METACLAW_FEM_RECOVER_REPRO").is_some() {
        let target = PathBuf::from(std::env::var_os("CARGO_TARGET_DIR").unwrap());
        write_plc_npz(&target.join(format!("{name}.npz")), plc).unwrap();
    }
}

fn recover(name: &str, plc: &Plc) -> (TetMesh, RecoverStats) {
    save_reproducer(name, plc);
    let start = Instant::now();
    let (mesh, stats) = recover_plc(plc, &RecoverOptions::default())
        .unwrap_or_else(|err| panic!("{name} after {:?}: {err}", start.elapsed()));
    println!(
        "{name}: {:.6} s, segment Steiner {}, facet Steiner {}, interior Steiner {}, flips {}, tets {}",
        start.elapsed().as_secs_f64(),
        stats.steiner_on_segments,
        stats.steiner_on_facets,
        stats.steiner_interior,
        stats.flips,
        stats.tets
    );
    assert_eq!(stats.input_points, plc.points.len());
    assert_eq!(stats.tets, mesh.tets.len());
    let mut counts = vec![0; plc.region_names.len()];
    for &id in &mesh.tet_region {
        counts[id as usize] += 1;
    }
    assert_eq!(stats.regions, counts);
    (mesh, stats)
}

fn assert_relative(actual: f64, expected: f64, quantity: &str) {
    assert!(
        (actual - expected).abs() <= RELATIVE_TOLERANCE * expected.abs(),
        "{quantity}: {actual} differs from {expected} by more than {RELATIVE_TOLERANCE} relative"
    );
}

fn assert_volumes(mesh: &TetMesh, expected: &[f64]) {
    let mut volumes = vec![0.0; mesh.region_names.len()];
    for (tet, &region) in mesh.tets.iter().zip(&mesh.tet_region) {
        let [a, b, c, d] = tet.map(|id| mesh.points[id as usize]);
        volumes[region as usize] += orient3d(a, b, c, d) / 6.0;
    }
    assert_eq!(volumes.len(), expected.len());
    for (i, (volume, &expected)) in volumes.into_iter().zip(expected).enumerate() {
        assert_relative(volume, expected, &format!("region {i} volume"));
    }
}

fn project(p: Point3, axis: usize) -> Point2 {
    [p[(axis + 1) % 3], p[(axis + 2) % 3]]
}

struct Facet {
    points: [Point3; 3],
    bounds: [Point3; 2],
    axis: usize,
    projected: [Point2; 3],
    twice_projected_area: f64,
}

impl Facet {
    fn new(points: [Point3; 3]) -> Self {
        let bounds = [
            std::array::from_fn(|d| points[0][d].min(points[1][d]).min(points[2][d])),
            std::array::from_fn(|d| points[0][d].max(points[1][d]).max(points[2][d])),
        ];
        let projected_area = |axis| {
            let [a, b, c] = points.map(|p| project(p, axis));
            orient2d(a, b, c).abs()
        };
        let axis = (0..3)
            .max_by(|&a, &b| projected_area(a).total_cmp(&projected_area(b)))
            .unwrap();
        let twice_projected_area = projected_area(axis);
        assert!(twice_projected_area > 0.0);
        Self {
            points,
            bounds,
            axis,
            projected: points.map(|p| project(p, axis)),
            twice_projected_area,
        }
    }

    fn contains(&self, p: Point3) -> bool {
        if (0..3).any(|d| p[d] < self.bounds[0][d] || p[d] > self.bounds[1][d]) {
            return false;
        }
        let [a, b, c] = self.points;
        if orient3d(a, b, c, p) != 0.0 {
            return false;
        }
        let [a, b, c] = self.projected;
        let p = project(p, self.axis);
        let signs = [orient2d(a, b, p), orient2d(b, c, p), orient2d(c, a, p)];
        signs.iter().all(|&sign| sign >= 0.0) || signs.iter().all(|&sign| sign <= 0.0)
    }

    fn covers(&self, triangle: [Point3; 3]) -> bool {
        triangle.into_iter().all(|point| self.contains(point))
    }
}

fn assert_conforming(plc: &Plc, mesh: &TetMesh) {
    let topology = build_topology(mesh).unwrap();
    assert_eq!(mesh.region_names, plc.region_names);
    assert_eq!(mesh.boundary_names, plc.boundary_names);
    let unique_points: BTreeSet<_> = mesh
        .points
        .iter()
        .map(|p| p.map(|x| if x == 0.0 { 0 } else { x.to_bits() }))
        .collect();
    assert_eq!(unique_points.len(), mesh.points.len());
    let used_points: BTreeSet<_> = mesh.tets.iter().flatten().copied().collect();
    assert_eq!(used_points.len(), mesh.points.len());

    let labelled: BTreeSet<_> = topology.boundary_tri_face.iter().copied().collect();
    for (i, &[a, b]) in topology.face_tets.iter().enumerate() {
        if b == NONE || mesh.tet_region[a as usize] != mesh.tet_region[b as usize] {
            assert!(labelled.contains(&(i as u32)), "unlabelled face {i}");
        }
    }

    let input_facets: Vec<_> = plc
        .facet_tris
        .iter()
        .map(|tri| Facet::new(tri.map(|id| plc.points[id as usize])))
        .collect();
    let mut twice_areas = vec![0.0; input_facets.len()];
    for (tri, &label) in mesh.boundary_tris.iter().zip(&mesh.boundary_label) {
        let triangle = tri.map(|id| mesh.points[id as usize]);
        let mut parents = input_facets
            .iter()
            .zip(&plc.facet_label)
            .enumerate()
            .filter(|&(_, (facet, &parent_label))| label == parent_label && facet.covers(triangle))
            .map(|(id, (facet, _))| (id, facet));
        let (id, facet) = parents.next().unwrap_or_else(|| {
            panic!("mesh face {tri:?} with label {label} is outside its input facets: {triangle:?}")
        });
        assert!(
            parents.next().is_none(),
            "mesh face {tri:?} has two input facets"
        );
        let [a, b, c] = triangle.map(|p| project(p, facet.axis));
        twice_areas[id] += orient2d(a, b, c).abs();
    }
    for (id, (facet, area)) in input_facets.into_iter().zip(twice_areas).enumerate() {
        assert_relative(
            area,
            facet.twice_projected_area,
            &format!("facet {id} area"),
        );
    }
}

fn assert_boundary_label(mesh: &TetMesh, name: &str, regions: [u32; 2]) {
    let label = mesh
        .boundary_names
        .iter()
        .position(|label| label == name)
        .unwrap() as u32;
    let topology = build_topology(mesh).unwrap();
    let mut count = 0;
    for (&face, &boundary_label) in topology.boundary_tri_face.iter().zip(&mesh.boundary_label) {
        if boundary_label == label {
            let mut actual = topology.face_tets[face as usize].map(|tet| {
                if tet == NONE {
                    NONE
                } else {
                    mesh.tet_region[tet as usize]
                }
            });
            actual.sort_unstable();
            assert_eq!(actual, regions, "face {face} with label {name}");
            count += 1;
        }
    }
    assert!(count > 0, "missing boundary label {name}");
}

#[test]
fn cube_no_steiner() {
    let plc = cube();
    let (mesh, stats) = recover("cube_no_steiner", &plc);
    assert_eq!(
        [
            stats.steiner_on_segments,
            stats.steiner_on_facets,
            stats.steiner_interior
        ],
        [0; 3]
    );
    assert_conforming(&plc, &mesh);
    assert_volumes(&mesh, &[1.0]);
}

#[test]
fn box_in_box_interface() {
    let plc = box_in_box();
    let (mesh, _) = recover("box_in_box_interface", &plc);
    assert_conforming(&plc, &mesh);
    assert_boundary_label(&mesh, "iface:0-1", [0, 1]);
    assert_volumes(&mesh, &[0.875, 0.125]);
}

#[test]
fn nested_hole() {
    let mut plc = box_stack_plc(
        &[unit_box(), inner_box(NONE)],
        &names(["solid"]),
        &outer_names(),
    )
    .unwrap();
    plc.region_seeds[0].0 = [0.117, 0.283, 0.493];
    plc.holes[0] = [0.381, 0.433, 0.619];
    let (mesh, _) = recover("nested_hole", &plc);
    assert_conforming(&plc, &mesh);
    assert_boundary_label(&mesh, "wall:0", [0, NONE]);
    assert_volumes(&mesh, &[0.875]);
}

#[test]
fn cylinder_prism_32() {
    let mut plc = cylinder_plc(
        [0.5; 2],
        0.25,
        32,
        0.25,
        0.75,
        1,
        Some((unit_box(), outer_names())),
        &names(["matrix", "cylinder"]),
        "cylinder-side",
    )
    .unwrap();
    plc.region_seeds = vec![([0.117, 0.283, 0.493], 0), ([0.481, 0.533, 0.619], 1)];
    let (mesh, _) = recover("cylinder_prism_32", &plc);
    assert_conforming(&plc, &mesh);
    assert_boundary_label(&mesh, "iface:0-1", [0, 1]);
    assert_boundary_label(&mesh, "cylinder-side", [0, 1]);
    let prism_volume = 16.0 * 0.25_f64.powi(2) * (std::f64::consts::TAU / 32.0).sin() * 0.5;
    assert_volumes(&mesh, &[1.0 - prism_volume, prism_volume]);
}

#[test]
fn schoenhardt_prism_needs_steiner() {
    // An affine image of a Schoenhardt prism. In the equilateral-triangle
    // frame the rotation has cos = 61/67 and sin = 16*sqrt(3)/67.
    // The three side diagonals i--(i+1)%3+3 are reflex edges.
    let mut plc = Plc {
        points: vec![
            [67.0, 0.0, 0.0],
            [0.0, 67.0, 0.0],
            [-67.0, -67.0, 0.0],
            [77.0, 32.0, 80.0],
            [-32.0, 45.0, 80.0],
            [-45.0, -77.0, 80.0],
        ],
        region_seeds: vec![([1.1, 3.17, 31.3], 0)],
        region_names: vec!["solid".into()],
        boundary_names: vec!["surface".into()],
        facet_tris: vec![[0, 2, 1], [3, 4, 5]],
        ..Plc::default()
    };
    for i in 0..3 {
        let j = (i + 1) % 3;
        plc.facet_tris.extend([[i, j, j + 3], [i, j + 3, i + 3]]);
    }
    plc.facet_label = vec![0; 8];
    plc.facet_polygon = (0..8).collect();

    let (mesh, stats) = recover("schoenhardt_prism_needs_steiner", &plc);
    assert!(stats.steiner_on_segments + stats.steiner_on_facets + stats.steiner_interior >= 1);
    assert_conforming(&plc, &mesh);
    assert_volumes(&mesh, &[393_960.0]);

    let limited = RecoverOptions {
        max_steiner_factor: 0.0,
        ..Default::default()
    };
    let err = recover_plc(&plc, &limited).unwrap_err();
    assert!(matches!(
        err,
        FemError::Refused(message)
            if message.starts_with("Steiner limit exceeded: 1 requested, 0 allowed for 6 PLC points")
    ));
}

#[test]
fn thin_layer_1_to_1000() {
    let outer = BoxSpec {
        min: [-10.0, -10.0, -1.0],
        max: [110.0, 110.0, 1.0],
        region: 0,
    };
    let layer = BoxSpec {
        min: [0.0, 0.0, 0.0],
        max: [100.0, 100.0, 0.1],
        region: 1,
    };
    let mut plc = box_stack_plc(&[outer, layer], &names(["air", "layer"]), &outer_names()).unwrap();
    // The short Delaunay edge between these vertices crosses the layer floor.
    // It exercises facet recovery after the boundary segments are recovered.
    plc.points
        .extend([[31.0, 67.0, -0.00390625], [31.0, 67.0, 0.00390625]]);
    plc.region_seeds = vec![([17.193, 24.387, -0.478], 0), ([41.379, 58.311, 0.0431], 1)];
    let (mesh, stats) = recover("thin_layer_1_to_1000", &plc);
    assert!(
        stats.flips > 0,
        "the slab fixture must exercise facet flips"
    );
    assert_conforming(&plc, &mesh);
    assert_boundary_label(&mesh, "iface:0-1", [0, 1]);
    let layer_volume = 100.0 * 100.0 * 0.1;
    assert_volumes(&mesh, &[120.0 * 120.0 * 2.0 - layer_volume, layer_volume]);
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn planar_section(
    points: Vec<Point2>,
    loops: &[Vec<u32>],
    seeds: Vec<(Point2, u32)>,
) -> Vec<([u32; 3], u32)> {
    let segments: Vec<_> = loops
        .iter()
        .flat_map(|ring| {
            ring.iter()
                .zip(ring.iter().cycle().skip(1))
                .map(|(&a, &b)| [a, b])
        })
        .collect();
    let nregions = seeds.iter().map(|&(_, id)| id).max().unwrap() as usize + 1;
    let pslg = Pslg {
        points,
        segment_label: vec![0; segments.len()],
        segments,
        label_names: vec!["edge".into()],
        region_seeds: seeds,
        region_names: (0..nregions).map(|id| id.to_string()).collect(),
        holes: Vec::new(),
    };
    let section = triangulate(
        &pslg,
        &Cdt2dOptions {
            min_angle_deg: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(section.points, pslg.points);
    section.tris.into_iter().zip(section.tri_region).collect()
}

#[test]
fn random_points_in_cube_with_facets() {
    let mut plc = cube();
    let mut random = SplitMix64(7_243);
    plc.facet_tris.clear();
    plc.facet_label.clear();
    plc.facet_polygon.clear();
    for label in 0..6 {
        let axis = label / 2;
        let plane = (label % 2) as f64;
        let mut planar = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let lift = |[u, v]: Point2| {
            let mut point = [plane; 3];
            point[(axis + 1) % 3] = u;
            point[(axis + 2) % 3] = v;
            point
        };
        let mut ids: Vec<_> = planar
            .iter()
            .map(|&p| plc.points.iter().position(|&q| q == lift(p)).unwrap() as u32)
            .collect();
        for _ in 0..12 {
            let p = loop {
                let p = std::array::from_fn(|_| (random.next() % 57 + 4) as f64 / 64.0);
                if !planar.contains(&p) {
                    break p;
                }
            };
            planar.push(p);
            ids.push(plc.points.len() as u32);
            plc.points.push(lift(p));
        }
        for (tri, _) in planar_section(planar, &[vec![0, 1, 2, 3]], vec![([0.5, 0.5], 0)]) {
            plc.facet_tris.push(tri.map(|id| ids[id as usize]));
            plc.facet_label.push(label as u32);
            plc.facet_polygon.push(label as u32);
        }
    }
    let (mesh, _) = recover("random_points_in_cube_with_facets", &plc);
    assert_conforming(&plc, &mesh);
    assert_volumes(&mesh, &[1.0]);
}

#[test]
fn seed_leak_refused() {
    let mut plc = cube();
    let extra_seed = [0.573, 0.193, 0.349];
    plc.region_seeds.push((extra_seed, 0));
    let result = recover_plc(&plc, &RecoverOptions::default());
    assert_eq!(
        result.unwrap_err(),
        FemError::Geometry("region seeds leak".into())
    );

    plc.region_names.push("second".into());
    plc.region_seeds[1].1 = 1;
    let result = recover_plc(&plc, &RecoverOptions::default());
    assert_eq!(
        result.unwrap_err(),
        FemError::Geometry("region seeds leak".into())
    );

    plc.region_names.pop();
    plc.region_seeds.pop();
    plc.holes.push(extra_seed);
    let result = recover_plc(&plc, &RecoverOptions::default());
    assert_eq!(
        result.unwrap_err(),
        FemError::Geometry("region seeds leak".into())
    );
}

#[test]
fn unconstrained_seed_outside_refused() {
    let mut plc = cube();
    let offset = plc.points.len() as u32;
    let polygon_offset = plc.facet_polygon.iter().max().unwrap() + 1;
    let second = cube();
    plc.points
        .extend(second.points.into_iter().map(|[x, y, z]| [x + 3.0, y, z]));
    plc.facet_tris.extend(
        second
            .facet_tris
            .into_iter()
            .map(|tri| tri.map(|id| id + offset)),
    );
    plc.facet_label.extend(second.facet_label);
    plc.facet_polygon.extend(
        second
            .facet_polygon
            .into_iter()
            .map(|id| id + polygon_offset),
    );
    // The gap lies inside the convex hull. Its component has open hull faces.
    plc.region_seeds[0].0 = [1.611, 0.237, 0.413];
    save_reproducer("unconstrained_seed_outside_refused", &plc);
    let result = recover_plc(&plc, &RecoverOptions::default());
    assert_eq!(
        result.unwrap_err(),
        FemError::Geometry("region seed outside the PLC".into())
    );
}

#[test]
fn output_bitwise_across_threads() {
    let plc = box_in_box();
    let (expected, expected_stats) = recover("output_bitwise_across_threads", &plc);
    for threads in [2, 4] {
        let (actual, stats) = recover_plc(
            &plc,
            &RecoverOptions {
                threads,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(actual, expected);
        for (p, q) in actual.points.iter().zip(&expected.points) {
            assert_eq!(p.map(f64::to_bits), q.map(f64::to_bits));
        }
        assert_eq!(stats, expected_stats);
    }
}

#[test]
fn delaunay3d_unchanged() {
    // Grid IDs in the baseline run used i outermost, j in the middle, k innermost.
    // Compare both tetrahedron order and local vertex order exactly as returned.
    let points: Vec<_> = (0..5)
        .flat_map(|i| (0..5).flat_map(move |j| (0..5).map(move |k| [i as f64, j as f64, k as f64])))
        .collect();
    let mesh = delaunay3d(&points).unwrap();
    assert_eq!(mesh.tets.as_slice(), &GRID_TETS);
}

fn add_board_facet(plc: &mut Plc, tri: [u32; 3], label: u32, polygon: u32) {
    plc.facet_tris.push(tri);
    plc.facet_label.push(label);
    plc.facet_polygon.push(polygon);
}

fn layered_board() -> Plc {
    const WIDTH: f64 = 20.0;
    const DEPTH: f64 = 8.0;
    const VIA_RADIUS: f64 = 0.375;
    let z_levels = [0.0, 0.125, 0.375, 0.5];
    let mut points = vec![[0.0, 0.0], [WIDTH, 0.0], [WIDTH, DEPTH], [0.0, DEPTH]];
    let mut rings = vec![vec![0, 1, 2, 3]];
    let mut via_centres = Vec::new();
    for y in [2.0, 6.0] {
        for x in [2.0, 6.0, 10.0, 14.0, 18.0] {
            via_centres.push([x, y]);
            let first = points.len() as u32;
            for i in 0..32 {
                let (sin, cos) = (std::f64::consts::TAU * f64::from(i) / 32.0).sin_cos();
                points.push([x + VIA_RADIUS * cos, y + VIA_RADIUS * sin]);
            }
            rings.push((first..first + 32).collect());
        }
    }
    let mut section_seeds = vec![([0.517, 0.391], 0)];
    section_seeds.extend(via_centres.iter().map(|&p| (p, 1)));
    let section = planar_section(points.clone(), &rings, section_seeds);
    let mut plc = Plc {
        points: z_levels
            .into_iter()
            .flat_map(|z| points.iter().map(move |&[x, y]| [x, y, z]))
            .collect(),
        boundary_names: outer_names()
            .into_iter()
            .chain(names(["layer-0/1", "layer-1/2", "via-wall"]))
            .collect(),
        region_names: names(["bottom", "middle", "top", "vias"]).into(),
        region_seeds: vec![
            ([0.517, 0.391, 0.059], 0),
            ([0.549, 0.437, 0.237], 1),
            ([0.573, 0.461, 0.429], 2),
        ],
        source: "layered board with 10 through vias".into(),
        ..Plc::default()
    };
    plc.region_seeds.extend(
        via_centres
            .into_iter()
            .map(|[x, y]| ([x + 0.021, y + 0.043, 0.257], 3)),
    );
    let stride = points.len() as u32;
    for (plane, label) in [4, 6, 7, 5].into_iter().enumerate() {
        for &(tri, region) in &section {
            if plane == 0 || plane == 3 || region == 0 {
                add_board_facet(
                    &mut plc,
                    tri.map(|v| v + plane as u32 * stride),
                    label,
                    plane as u32,
                );
            }
        }
    }
    let mut polygon = 4;
    for z in 0..3u32 {
        for (ring, vertices) in rings.iter().enumerate() {
            for (side, (&a, &b)) in vertices
                .iter()
                .zip(vertices.iter().cycle().skip(1))
                .enumerate()
            {
                let label = if ring == 0 { [2, 1, 3, 0][side] } else { 8 };
                let [a, b, c, d] = [
                    a + z * stride,
                    b + z * stride,
                    b + (z + 1) * stride,
                    a + (z + 1) * stride,
                ];
                // Use one diagonal convention throughout the extruded stack.
                let [ax, ay] = points[(a % stride) as usize];
                let [bx, by] = points[(b % stride) as usize];
                if ax.total_cmp(&bx).then(ay.total_cmp(&by)).is_gt() {
                    add_board_facet(&mut plc, [a, b, c], label, polygon);
                    add_board_facet(&mut plc, [a, c, d], label, polygon);
                } else {
                    add_board_facet(&mut plc, [a, b, d], label, polygon);
                    add_board_facet(&mut plc, [b, c, d], label, polygon);
                }
                polygon += 1;
            }
        }
    }
    plc
}

#[test]
#[ignore = "full layered board benchmark"]
fn bench_recover_board() {
    let plc = layered_board();
    let (mesh, _) = recover("bench_recover_board", &plc);
    assert_conforming(&plc, &mesh);
    let via_area = 10.0 * 16.0 * 0.375_f64.powi(2) * (std::f64::consts::TAU / 32.0).sin();
    let board_area = 20.0 * 8.0 - via_area;
    assert_volumes(
        &mesh,
        &[
            0.125 * board_area,
            0.25 * board_area,
            0.125 * board_area,
            0.5 * via_area,
        ],
    );
}

const GRID_TETS: [[u32; 4]; 384] = [
    [0, 1, 25, 5],
    [1, 2, 26, 6],
    [1, 5, 6, 25],
    [1, 6, 26, 25],
    [2, 3, 27, 7],
    [2, 6, 7, 26],
    [2, 7, 27, 26],
    [3, 4, 28, 8],
    [3, 7, 8, 27],
    [3, 8, 28, 27],
    [4, 8, 9, 28],
    [4, 9, 29, 28],
    [5, 6, 30, 10],
    [5, 6, 25, 30],
    [6, 7, 31, 11],
    [6, 7, 26, 31],
    [6, 10, 11, 30],
    [6, 11, 31, 30],
    [6, 25, 30, 26],
    [6, 26, 30, 31],
    [7, 8, 32, 12],
    [7, 8, 27, 32],
    [7, 11, 12, 31],
    [7, 12, 32, 31],
    [7, 26, 31, 27],
    [7, 27, 31, 32],
    [8, 9, 33, 13],
    [8, 9, 28, 33],
    [8, 12, 13, 32],
    [8, 13, 33, 32],
    [8, 27, 32, 28],
    [8, 28, 32, 33],
    [9, 13, 14, 33],
    [9, 14, 34, 33],
    [9, 28, 33, 29],
    [9, 29, 33, 34],
    [10, 11, 35, 15],
    [10, 11, 30, 35],
    [11, 12, 36, 16],
    [11, 12, 31, 36],
    [11, 15, 16, 35],
    [11, 16, 36, 35],
    [11, 30, 35, 31],
    [11, 31, 35, 36],
    [12, 13, 37, 17],
    [12, 13, 32, 37],
    [12, 16, 17, 36],
    [12, 17, 37, 36],
    [12, 31, 36, 32],
    [12, 32, 36, 37],
    [13, 14, 38, 18],
    [13, 14, 33, 38],
    [13, 17, 18, 37],
    [13, 18, 38, 37],
    [13, 32, 37, 33],
    [13, 33, 37, 38],
    [14, 18, 19, 38],
    [14, 19, 39, 38],
    [14, 33, 38, 34],
    [14, 34, 38, 39],
    [15, 16, 40, 20],
    [15, 16, 35, 40],
    [16, 17, 41, 21],
    [16, 17, 36, 41],
    [16, 20, 21, 40],
    [16, 21, 41, 40],
    [16, 35, 40, 36],
    [16, 36, 40, 41],
    [17, 18, 42, 22],
    [17, 18, 37, 42],
    [17, 21, 22, 41],
    [17, 22, 42, 41],
    [17, 36, 41, 37],
    [17, 37, 41, 42],
    [18, 19, 43, 23],
    [18, 19, 38, 43],
    [18, 22, 23, 42],
    [18, 23, 43, 42],
    [18, 37, 42, 38],
    [18, 38, 42, 43],
    [19, 23, 24, 43],
    [19, 24, 44, 43],
    [19, 38, 43, 39],
    [19, 39, 43, 44],
    [20, 21, 40, 45],
    [21, 22, 41, 46],
    [21, 40, 45, 41],
    [21, 41, 45, 46],
    [22, 23, 42, 47],
    [22, 41, 46, 42],
    [22, 42, 46, 47],
    [23, 24, 43, 48],
    [23, 42, 47, 43],
    [23, 43, 47, 48],
    [24, 43, 48, 44],
    [24, 44, 48, 49],
    [25, 26, 50, 30],
    [26, 27, 51, 31],
    [26, 30, 31, 50],
    [26, 31, 51, 50],
    [27, 28, 52, 32],
    [27, 31, 32, 51],
    [27, 32, 52, 51],
    [28, 29, 53, 33],
    [28, 32, 33, 52],
    [28, 33, 53, 52],
    [29, 33, 34, 53],
    [29, 34, 54, 53],
    [30, 31, 55, 35],
    [30, 31, 50, 55],
    [31, 32, 56, 36],
    [31, 32, 51, 56],
    [31, 35, 36, 55],
    [31, 36, 56, 55],
    [31, 50, 55, 51],
    [31, 51, 55, 56],
    [32, 33, 57, 37],
    [32, 33, 52, 57],
    [32, 36, 37, 56],
    [32, 37, 57, 56],
    [32, 51, 56, 52],
    [32, 52, 56, 57],
    [33, 34, 58, 38],
    [33, 34, 53, 58],
    [33, 37, 38, 57],
    [33, 38, 58, 57],
    [33, 52, 57, 53],
    [33, 53, 57, 58],
    [34, 38, 39, 58],
    [34, 39, 59, 58],
    [34, 53, 58, 54],
    [34, 54, 58, 59],
    [35, 36, 60, 40],
    [35, 36, 55, 60],
    [36, 37, 61, 41],
    [36, 37, 56, 61],
    [36, 40, 41, 60],
    [36, 41, 61, 60],
    [36, 55, 60, 56],
    [36, 56, 60, 61],
    [37, 38, 62, 42],
    [37, 38, 57, 62],
    [37, 41, 42, 61],
    [37, 42, 62, 61],
    [37, 56, 61, 57],
    [37, 57, 61, 62],
    [38, 39, 63, 43],
    [38, 39, 58, 63],
    [38, 42, 43, 62],
    [38, 43, 63, 62],
    [38, 57, 62, 58],
    [38, 58, 62, 63],
    [39, 43, 44, 63],
    [39, 44, 64, 63],
    [39, 58, 63, 59],
    [39, 59, 63, 64],
    [40, 41, 65, 45],
    [40, 41, 60, 65],
    [41, 42, 66, 46],
    [41, 42, 61, 66],
    [41, 45, 46, 65],
    [41, 46, 66, 65],
    [41, 60, 65, 61],
    [41, 61, 65, 66],
    [42, 43, 67, 47],
    [42, 43, 62, 67],
    [42, 46, 47, 66],
    [42, 47, 67, 66],
    [42, 61, 66, 62],
    [42, 62, 66, 67],
    [43, 44, 68, 48],
    [43, 44, 63, 68],
    [43, 47, 48, 67],
    [43, 48, 68, 67],
    [43, 62, 67, 63],
    [43, 63, 67, 68],
    [44, 48, 49, 68],
    [44, 49, 69, 68],
    [44, 63, 68, 64],
    [44, 64, 68, 69],
    [45, 46, 65, 70],
    [46, 47, 66, 71],
    [46, 65, 70, 66],
    [46, 66, 70, 71],
    [47, 48, 67, 72],
    [47, 66, 71, 67],
    [47, 67, 71, 72],
    [48, 49, 68, 73],
    [48, 67, 72, 68],
    [48, 68, 72, 73],
    [49, 68, 73, 69],
    [49, 69, 73, 74],
    [50, 51, 75, 55],
    [51, 52, 76, 56],
    [51, 55, 56, 75],
    [51, 56, 76, 75],
    [52, 53, 77, 57],
    [52, 56, 57, 76],
    [52, 57, 77, 76],
    [53, 54, 78, 58],
    [53, 57, 58, 77],
    [53, 58, 78, 77],
    [54, 58, 59, 78],
    [54, 59, 79, 78],
    [55, 56, 80, 60],
    [55, 56, 75, 80],
    [56, 57, 81, 61],
    [56, 57, 76, 81],
    [56, 60, 61, 80],
    [56, 61, 81, 80],
    [56, 75, 80, 76],
    [56, 76, 80, 81],
    [57, 58, 82, 62],
    [57, 58, 77, 82],
    [57, 61, 62, 81],
    [57, 62, 82, 81],
    [57, 76, 81, 77],
    [57, 77, 81, 82],
    [58, 59, 83, 63],
    [58, 59, 78, 83],
    [58, 62, 63, 82],
    [58, 63, 83, 82],
    [58, 77, 82, 78],
    [58, 78, 82, 83],
    [59, 63, 64, 83],
    [59, 64, 84, 83],
    [59, 78, 83, 79],
    [59, 79, 83, 84],
    [60, 61, 85, 65],
    [60, 61, 80, 85],
    [61, 62, 86, 66],
    [61, 62, 81, 86],
    [61, 65, 66, 85],
    [61, 66, 86, 85],
    [61, 80, 85, 81],
    [61, 81, 85, 86],
    [62, 63, 87, 67],
    [62, 63, 82, 87],
    [62, 66, 67, 86],
    [62, 67, 87, 86],
    [62, 81, 86, 82],
    [62, 82, 86, 87],
    [63, 64, 88, 68],
    [63, 64, 83, 88],
    [63, 67, 68, 87],
    [63, 68, 88, 87],
    [63, 82, 87, 83],
    [63, 83, 87, 88],
    [64, 68, 69, 88],
    [64, 69, 89, 88],
    [64, 83, 88, 84],
    [64, 84, 88, 89],
    [65, 66, 90, 70],
    [65, 66, 85, 90],
    [66, 67, 91, 71],
    [66, 67, 86, 91],
    [66, 70, 71, 90],
    [66, 71, 91, 90],
    [66, 85, 90, 86],
    [66, 86, 90, 91],
    [67, 68, 92, 72],
    [67, 68, 87, 92],
    [67, 71, 72, 91],
    [67, 72, 92, 91],
    [67, 86, 91, 87],
    [67, 87, 91, 92],
    [68, 69, 93, 73],
    [68, 69, 88, 93],
    [68, 72, 73, 92],
    [68, 73, 93, 92],
    [68, 87, 92, 88],
    [68, 88, 92, 93],
    [69, 73, 74, 93],
    [69, 74, 94, 93],
    [69, 88, 93, 89],
    [69, 89, 93, 94],
    [70, 71, 90, 95],
    [71, 72, 91, 96],
    [71, 90, 95, 91],
    [71, 91, 95, 96],
    [72, 73, 92, 97],
    [72, 91, 96, 92],
    [72, 92, 96, 97],
    [73, 74, 93, 98],
    [73, 92, 97, 93],
    [73, 93, 97, 98],
    [74, 93, 98, 94],
    [74, 94, 98, 99],
    [75, 76, 100, 80],
    [76, 77, 101, 81],
    [76, 80, 81, 100],
    [76, 81, 101, 100],
    [77, 78, 102, 82],
    [77, 81, 82, 101],
    [77, 82, 102, 101],
    [78, 79, 103, 83],
    [78, 82, 83, 102],
    [78, 83, 103, 102],
    [79, 83, 84, 103],
    [79, 84, 104, 103],
    [80, 81, 105, 85],
    [80, 81, 100, 105],
    [81, 82, 106, 86],
    [81, 82, 101, 106],
    [81, 85, 86, 105],
    [81, 86, 106, 105],
    [81, 100, 105, 101],
    [81, 101, 105, 106],
    [82, 83, 107, 87],
    [82, 83, 102, 107],
    [82, 86, 87, 106],
    [82, 87, 107, 106],
    [82, 101, 106, 102],
    [82, 102, 106, 107],
    [83, 84, 108, 88],
    [83, 84, 103, 108],
    [83, 87, 88, 107],
    [83, 88, 108, 107],
    [83, 102, 107, 103],
    [83, 103, 107, 108],
    [84, 88, 89, 108],
    [84, 89, 109, 108],
    [84, 103, 108, 104],
    [84, 104, 108, 109],
    [85, 86, 110, 90],
    [85, 86, 105, 110],
    [86, 87, 111, 91],
    [86, 87, 106, 111],
    [86, 90, 91, 110],
    [86, 91, 111, 110],
    [86, 105, 110, 106],
    [86, 106, 110, 111],
    [87, 88, 112, 92],
    [87, 88, 107, 112],
    [87, 91, 92, 111],
    [87, 92, 112, 111],
    [87, 106, 111, 107],
    [87, 107, 111, 112],
    [88, 89, 113, 93],
    [88, 89, 108, 113],
    [88, 92, 93, 112],
    [88, 93, 113, 112],
    [88, 107, 112, 108],
    [88, 108, 112, 113],
    [89, 93, 94, 113],
    [89, 94, 114, 113],
    [89, 108, 113, 109],
    [89, 109, 113, 114],
    [90, 91, 115, 95],
    [90, 91, 110, 115],
    [91, 92, 116, 96],
    [91, 92, 111, 116],
    [91, 95, 96, 115],
    [91, 96, 116, 115],
    [91, 110, 115, 111],
    [91, 111, 115, 116],
    [92, 93, 117, 97],
    [92, 93, 112, 117],
    [92, 96, 97, 116],
    [92, 97, 117, 116],
    [92, 111, 116, 112],
    [92, 112, 116, 117],
    [93, 94, 118, 98],
    [93, 94, 113, 118],
    [93, 97, 98, 117],
    [93, 98, 118, 117],
    [93, 112, 117, 113],
    [93, 113, 117, 118],
    [94, 98, 99, 118],
    [94, 99, 119, 118],
    [94, 113, 118, 114],
    [94, 114, 118, 119],
    [95, 96, 115, 120],
    [96, 97, 116, 121],
    [96, 115, 120, 116],
    [96, 116, 120, 121],
    [97, 98, 117, 122],
    [97, 116, 121, 117],
    [97, 117, 121, 122],
    [98, 99, 118, 123],
    [98, 117, 122, 118],
    [98, 118, 122, 123],
    [99, 118, 123, 119],
    [99, 119, 123, 124],
];
