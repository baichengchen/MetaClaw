use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use metaclaw_fem::mesh::TriMesh2;
use metaclaw_fem::mesh::cdt2d::{Cdt2dOptions, Pslg, triangulate, triangulate_with_stats};
use metaclaw_fem::mesh::predicates::{incircle, orient2d};
use metaclaw_fem::{FemError, Point2};

fn no_refinement() -> Cdt2dOptions {
    Cdt2dOptions {
        min_angle_deg: 0.0,
        ..Cdt2dOptions::default()
    }
}

fn square() -> Pslg {
    Pslg {
        points: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        segments: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
        segment_label: vec![0, 1, 2, 3],
        label_names: ["south", "east", "north", "west"].map(String::from).into(),
        region_names: vec![String::from("interior")],
        ..Pslg::default()
    }
}

fn rectangle_with_slab() -> Pslg {
    Pslg {
        points: vec![
            [0.0, 0.0],
            [8.0, 0.0],
            [22.86, 0.0],
            [22.86, 10.16],
            [8.0, 10.16],
            [0.0, 10.16],
        ],
        segments: vec![[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [1, 4]],
        segment_label: vec![0, 0, 0, 0, 0, 0, 1],
        label_names: vec![String::from("wall"), String::from("slab")],
        region_seeds: vec![([1.0, 2.0], 0), ([20.0, 2.0], 1)],
        region_names: vec![String::from("dielectric"), String::from("air")],
        ..Pslg::default()
    }
}

fn edge(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

fn triangle_points(mesh: &TriMesh2, tri: [u32; 3]) -> [Point2; 3] {
    tri.map(|id| mesh.points[id as usize])
}

fn area([a, b, c]: [Point2; 3]) -> f64 {
    ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * 0.5
}

fn area_sum(mesh: &TriMesh2, region: Option<u32>) -> f64 {
    mesh.tris
        .iter()
        .zip(&mesh.tri_region)
        .filter(|&(_, &id)| region.is_none_or(|region| id == region))
        .map(|(&tri, _)| area(triangle_points(mesh, tri)))
        .sum()
}

fn assert_relative_area(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs(),
        "area {actual} does not match {expected}"
    );
}

fn angle_deg(at: Point2, a: Point2, b: Point2) -> f64 {
    let u = [a[0] - at[0], a[1] - at[1]];
    let v = [b[0] - at[0], b[1] - at[1]];
    let cross = u[0] * v[1] - u[1] * v[0];
    let dot = u[0] * v[0] + u[1] * v[1];
    cross.abs().atan2(dot).to_degrees()
}

fn triangle_angles([a, b, c]: [Point2; 3]) -> [f64; 3] {
    [angle_deg(a, b, c), angle_deg(b, c, a), angle_deg(c, a, b)]
}

fn assert_min_angle(mesh: &TriMesh2, bound: f64) {
    for &tri in &mesh.tris {
        let angles = triangle_angles(triangle_points(mesh, tri));
        assert!(
            angles.iter().all(|&angle| angle >= bound),
            "triangle {tri:?} has angles {angles:?}, below {bound}°"
        );
    }
}

type EdgeIncidence = BTreeMap<[u32; 2], Vec<(usize, u32)>>;

fn assert_conforming(mesh: &TriMesh2) -> EdgeIncidence {
    mesh.validate_basic().unwrap();
    assert!(mesh.tris.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(mesh.boundary_edges.windows(2).all(|pair| pair[0] < pair[1]));

    let mut incidence = EdgeIncidence::new();
    for (id, &tri) in mesh.tris.iter().enumerate() {
        let [u, v, w] = tri;
        assert!(u < v && u < w);
        let [a, b, c] = triangle_points(mesh, tri);
        assert!(orient2d(a, b, c) > 0.0, "triangle {tri:?} is not CCW");
        for (side, opposite) in [(edge(u, v), w), (edge(v, w), u), (edge(w, u), v)] {
            incidence.entry(side).or_default().push((id, opposite));
        }
    }
    let constraints: BTreeSet<_> = mesh.boundary_edges.iter().copied().collect();
    for (&side, adjacent) in &incidence {
        assert!(
            adjacent.len() == 2 || (adjacent.len() == 1 && constraints.contains(&side)),
            "edge {side:?} has {} incident triangles",
            adjacent.len()
        );
    }
    for side in constraints {
        assert!(side[0] < side[1]);
        assert!(incidence.contains_key(&side), "missing subsegment {side:?}");
    }
    incidence
}

fn assert_constrained_delaunay(mesh: &TriMesh2) {
    for (side, adjacent) in assert_conforming(mesh) {
        if let [(first, _), (_, other)] = adjacent.as_slice()
            && mesh.boundary_edges.binary_search(&side).is_err()
        {
            let [a, b, c] = triangle_points(mesh, mesh.tris[*first]);
            let d = mesh.points[*other as usize];
            assert!(incircle(a, b, c, d) <= 0.0, "edge {side:?} is not Delaunay");
        }
    }
}

#[test]
fn square_without_refinement() {
    let pslg = square();
    let mesh = triangulate(&pslg, &no_refinement()).unwrap();
    assert_eq!(mesh.points, pslg.points);
    assert_eq!(mesh.tris.len(), 2);
    assert_eq!(area_sum(&mesh, None), 1.0);
    assert_eq!(mesh.tri_region, [0, 0]);
    assert_eq!(mesh.boundary_names, pslg.label_names);
    assert_eq!(mesh.boundary_edges, [[0, 1], [0, 3], [1, 2], [2, 3]]);
    assert_eq!(mesh.boundary_label, [0, 3, 1, 2]);
    assert_constrained_delaunay(&mesh);
}

#[test]
fn presplit_tenth_of_unit_square() {
    let pslg = square();
    for (limit, parts) in [(0.1, 10), (0.2, 5), (0.05, 20)] {
        let opts = Cdt2dOptions {
            max_segment_length: Some(limit),
            ..no_refinement()
        };
        let mesh = triangulate(&pslg, &opts).unwrap();
        let expected_count = pslg.segments.len() * parts as usize;
        assert_eq!(mesh.boundary_edges.len(), expected_count);
        assert_eq!(mesh.points.len(), expected_count);
        assert_eq!(mesh.points[..pslg.points.len()], pslg.points);
        assert_eq!(mesh.boundary_names, pslg.label_names);

        let mut next_point = pslg.points.len() as u32;
        for (&[a, b], &label) in pslg.segments.iter().zip(&pslg.segment_label) {
            let [start, end] = [pslg.points[a as usize], pslg.points[b as usize]];
            let mut previous = a;
            for i in 1..=parts {
                let next = if i == parts {
                    b
                } else {
                    let expected: Point2 = std::array::from_fn(|axis| {
                        (start[axis] * f64::from(parts - i) + end[axis] * f64::from(i))
                            / f64::from(parts)
                    });
                    let next = next_point;
                    assert_eq!(mesh.points[next as usize], expected);
                    next_point += 1;
                    next
                };
                let id = mesh
                    .boundary_edges
                    .binary_search(&edge(previous, next))
                    .unwrap();
                assert_eq!(mesh.boundary_label[id], label);
                let [p, q] = [mesh.points[previous as usize], mesh.points[next as usize]];
                assert!((p[0] - q[0]).hypot(p[1] - q[1]) <= limit * (1.0 + 1e-12));
                previous = next;
            }
        }
        assert_constrained_delaunay(&mesh);
        assert_relative_area(area_sum(&mesh, None), 1.0);
    }
}

#[test]
fn square_with_area_limit() {
    let opts = Cdt2dOptions {
        max_area: Some(0.01),
        ..Cdt2dOptions::default()
    };
    let mesh = triangulate(&square(), &opts).unwrap();
    assert_constrained_delaunay(&mesh);
    for &tri in &mesh.tris {
        assert!(area(triangle_points(&mesh, tri)) <= 0.01);
    }
    assert_min_angle(&mesh, 20.7);
    assert_relative_area(area_sum(&mesh, None), 1.0);
}

#[test]
fn l_shape_two_regions_and_labels() {
    let pslg = Pslg {
        points: vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ],
        segments: vec![
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [6, 0],
            [1, 4],
        ],
        segment_label: vec![0, 0, 0, 0, 0, 0, 0, 1],
        label_names: vec![String::from("wall"), String::from("interface")],
        region_seeds: vec![([0.5, 1.25], 0), ([1.75, 0.25], 1)],
        region_names: vec![String::from("vertical"), String::from("horizontal")],
        ..Pslg::default()
    };
    let mesh = triangulate(&pslg, &no_refinement()).unwrap();
    let incidence = assert_conforming(&mesh);
    assert_eq!(area_sum(&mesh, Some(0)), 2.0);
    assert_eq!(area_sum(&mesh, Some(1)), 1.0);
    assert_eq!(mesh.region_names, pslg.region_names);
    let interface = mesh.boundary_edges.binary_search(&[1, 4]).unwrap();
    assert_eq!(
        mesh.boundary_names[mesh.boundary_label[interface] as usize],
        "interface"
    );
    assert_eq!(incidence[&[1, 4]].len(), 2);
}

#[test]
fn rectangle_with_dielectric_slab() {
    let pslg = rectangle_with_slab();
    let mesh = triangulate(&pslg, &no_refinement()).unwrap();
    let incidence = assert_conforming(&mesh);
    assert_relative_area(area_sum(&mesh, Some(0)), 8.0 * 10.16);
    assert_relative_area(area_sum(&mesh, Some(1)), (22.86 - 8.0) * 10.16);
    assert_eq!(mesh.region_names, pslg.region_names);
    let slab = mesh.boundary_edges.binary_search(&[1, 4]).unwrap();
    assert_eq!(
        mesh.boundary_names[mesh.boundary_label[slab] as usize],
        "slab"
    );
    let adjacent = &incidence[&[1, 4]];
    assert_eq!(adjacent.len(), 2);
    assert_ne!(
        mesh.tri_region[adjacent[0].0],
        mesh.tri_region[adjacent[1].0]
    );
}

#[test]
fn coax_annulus_96gon() {
    const SIDES: u32 = 96;
    let radii: [f64; 2] = [1.75, 0.5];
    let step = std::f64::consts::TAU / f64::from(SIDES);
    let mut pslg = Pslg {
        holes: vec![[0.0, 0.0]],
        label_names: vec![String::from("outer"), String::from("inner")],
        region_names: vec![String::from("annulus")],
        ..Pslg::default()
    };
    for (label, radius) in (0..).zip(radii) {
        let offset = label * SIDES;
        for side in 0..SIDES {
            let (sin, cos) = (f64::from(side) * step).sin_cos();
            pslg.points.push([radius * cos, radius * sin]);
            pslg.segments
                .push([offset + side, offset + (side + 1) % SIDES]);
            pslg.segment_label.push(label);
        }
    }
    let mesh = triangulate(&pslg, &Cdt2dOptions::default()).unwrap();
    assert_constrained_delaunay(&mesh);
    let expected_area = (radii[0].powi(2) - radii[1].powi(2)) * f64::from(SIDES) * step.sin() * 0.5;
    assert_relative_area(area_sum(&mesh, None), expected_area);
    assert_eq!(mesh.boundary_names, pslg.label_names);
    for label in [0, 1] {
        assert!(
            mesh.boundary_label
                .iter()
                .filter(|&&id| id == label)
                .count()
                >= SIDES as usize
        );
    }
    assert_min_angle(&mesh, 20.7);
}

#[test]
fn small_input_angle_terminates() {
    let height = 2.5_f64.to_radians().tan();
    let pslg = Pslg {
        points: vec![[0.0, 0.0], [1.0, -height], [1.0, height]],
        segments: vec![[0, 1], [1, 2], [2, 0]],
        segment_label: vec![0; 3],
        label_names: vec![String::from("wall")],
        region_names: vec![String::from("interior")],
        ..Pslg::default()
    };
    let opts = Cdt2dOptions {
        max_steiner: 128,
        ..Cdt2dOptions::default()
    };
    let mesh = triangulate(&pslg, &opts).unwrap();
    assert_constrained_delaunay(&mesh);
    assert_relative_area(area_sum(&mesh, None), height);
    let mut exempt_count = 0;
    for &tri in &mesh.tris {
        let angles = triangle_angles(triangle_points(&mesh, tri));
        let (corner, &angle) = angles
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        if angle < opts.min_angle_deg {
            exempt_count += 1;
            let vertex = tri[corner];
            assert_eq!(vertex, 0);
            assert!((angle - 5.0).abs() < 1e-12);
            for other in [tri[(corner + 1) % 3], tri[(corner + 2) % 3]] {
                assert!(
                    mesh.boundary_edges
                        .binary_search(&edge(vertex, other))
                        .is_ok()
                );
            }
        }
    }
    assert!(exempt_count > 0);
}

#[test]
fn cocircular_grid_input() {
    let mut pslg = square();
    for y in 1..=6 {
        for x in 1..=6 {
            pslg.points.push([f64::from(x) / 8.0, f64::from(y) / 8.0]);
        }
    }
    let mesh = triangulate(&pslg, &no_refinement()).unwrap();
    assert_eq!(mesh.points, pslg.points);
    assert_eq!(mesh.tris.len(), 74);
    assert_relative_area(area_sum(&mesh, None), 1.0);
    assert_constrained_delaunay(&mesh);
}

#[test]
fn refuses_crossing_segments() {
    let mut pslg = square();
    pslg.segments.extend([[0, 2], [1, 3]]);
    pslg.segment_label.extend([0, 0]);
    assert!(matches!(
        triangulate(&pslg, &no_refinement()),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn refuses_duplicate_points() {
    let mut pslg = square();
    pslg.points.push([0.0, -0.0]);
    assert!(matches!(
        triangulate(&pslg, &no_refinement()),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn refuses_point_inside_segment() {
    let mut pslg = square();
    pslg.points.push([0.5, 0.0]);
    assert!(matches!(
        triangulate(&pslg, &no_refinement()),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn refuses_uncovered_region() {
    let mut pslg = rectangle_with_slab();
    pslg.region_seeds.pop();
    assert!(matches!(
        triangulate(&pslg, &no_refinement()),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn refuses_steiner_limit() {
    let opts = Cdt2dOptions {
        max_area: Some(0.005),
        max_steiner: 1,
        ..Cdt2dOptions::default()
    };
    assert!(matches!(
        triangulate(&square(), &opts),
        Err(FemError::Refused(_))
    ));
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

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
    }

    fn point(&mut self) -> Point2 {
        [self.unit(), self.unit()]
    }
}

fn strictly_crosses(a: Point2, b: Point2, c: Point2, d: Point2) -> bool {
    orient2d(a, b, c) * orient2d(a, b, d) < 0.0 && orient2d(c, d, a) * orient2d(c, d, b) < 0.0
}

#[test]
fn constrained_delaunay_property() {
    let mut rng = SplitMix64(0x5F3D_F0E1_C4D2_087A);
    let mut pslg = square();
    pslg.points.extend((0..2_000).map(|_| rng.point()));
    for _ in 0..10_000 {
        let u = 4 + (rng.next() % 2_000) as u32;
        let v = 4 + (rng.next() % 2_000) as u32;
        let side = edge(u, v);
        if u == v
            || pslg.segments.contains(&side)
            || pslg.segments.iter().any(|&[a, b]| {
                strictly_crosses(
                    pslg.points[u as usize],
                    pslg.points[v as usize],
                    pslg.points[a as usize],
                    pslg.points[b as usize],
                )
            })
        {
            continue;
        }
        pslg.segments.push(side);
        pslg.segment_label.push(0);
        if pslg.segments.len() == 34 {
            break;
        }
    }
    assert_eq!(pslg.segments.len(), 34);
    let mesh = triangulate(&pslg, &no_refinement()).unwrap();
    assert_eq!(mesh.points, pslg.points);
    assert_constrained_delaunay(&mesh);
    for [u, v] in pslg.segments {
        assert!(mesh.boundary_edges.binary_search(&edge(u, v)).is_ok());
    }
}

#[test]
fn deterministic_output() {
    let pslg = square();
    let opts = Cdt2dOptions {
        max_area: Some(0.03),
        region_max_area: vec![(0, 0.02)],
        max_segment_length: Some(0.3),
        ..Cdt2dOptions::default()
    };
    let (mesh, stats) = triangulate_with_stats(&pslg, &opts).unwrap();
    let (again, again_stats) = triangulate_with_stats(&pslg, &opts).unwrap();
    assert_eq!(mesh, again);
    assert_eq!(stats, again_stats);
    assert!(
        mesh.points
            .iter()
            .zip(again.points)
            .all(|(a, b)| a.map(f64::to_bits) == b.map(f64::to_bits))
    );
    assert_eq!(
        stats.min_angle_deg.to_bits(),
        again_stats.min_angle_deg.to_bits()
    );
    assert_eq!(mesh.points[..4], pslg.points);
    assert_eq!(mesh.points[4..7], [[0.25, 0.0], [0.5, 0.0], [0.75, 0.0]]);
    assert_eq!(mesh.points[7..10], [[1.0, 0.25], [1.0, 0.5], [1.0, 0.75]]);
    assert!(
        mesh.tris
            .iter()
            .all(|&tri| area(triangle_points(&mesh, tri)) <= 0.02)
    );
}

#[test]
#[ignore]
fn bench_cdt_random_1m() {
    let mut rng = SplitMix64(0x5F3D_F0E1_C4D2_087A);
    let mut pslg = square();
    pslg.points.extend((0..1_000_000).map(|_| rng.point()));
    let start = Instant::now();
    let mesh = triangulate(&pslg, &no_refinement()).unwrap();
    println!(
        "{} triangles in {:.3} s",
        mesh.tris.len(),
        start.elapsed().as_secs_f64()
    );
    assert_eq!(mesh.tris.len(), 2_000_002);
}

#[test]
#[ignore]
fn bench_refine_100k() {
    let opts = Cdt2dOptions {
        min_angle_deg: 25.0,
        max_area: Some(0.00001),
        ..Cdt2dOptions::default()
    };
    let start = Instant::now();
    let mesh = triangulate(&square(), &opts).unwrap();
    println!(
        "{} triangles in {:.3} s",
        mesh.tris.len(),
        start.elapsed().as_secs_f64()
    );
    assert!(mesh.tris.len() >= 100_000);
}
