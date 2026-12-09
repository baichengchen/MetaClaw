use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::time::Instant;

use metaclaw_fem::mesh::TET_FACES;
use metaclaw_fem::mesh::delaunay3d::*;
use metaclaw_fem::mesh::predicates::{insphere, orient3d};
use metaclaw_fem::par;
use metaclaw_fem::{FemError, NONE, Point3};

const SIMPLEX: [Point3; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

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
}

fn random_points(count: usize, seed: u64) -> Vec<Point3> {
    let mut random = SplitMix64(seed);
    (0..count)
        .map(|_| [random.unit(), random.unit(), random.unit()])
        .collect()
}

fn grid(side: u32) -> Vec<Point3> {
    (0..side)
        .flat_map(|x| (0..side).flat_map(move |y| (0..side).map(move |z| [x, y, z].map(f64::from))))
        .collect()
}

fn face_key(tet: [u32; 4], face: usize) -> [u32; 3] {
    let mut key = TET_FACES[face].map(|local| tet[local]);
    key.sort_unstable();
    key
}

fn check_neighbors(mesh: &Delaunay3) {
    assert_eq!(mesh.tets.len(), mesh.neighbors.len());
    let mut faces = HashMap::new();
    let mut represented = vec![false; mesh.points.len()];
    let mut previous = None;
    for (id, &tet) in mesh.tets.iter().enumerate() {
        let mut key = tet;
        key.sort_unstable();
        assert_eq!(tet[0], key[0]);
        assert!(previous.is_none_or(|last| last < key));
        previous = Some(key);
        for vertex in tet {
            represented[vertex as usize] = true;
        }
        for (face, neighbor) in mesh.neighbors[id].into_iter().enumerate() {
            let key = face_key(tet, face);
            let owners = faces.entry(key).or_insert((id, neighbor, false));
            if owners.0 != id {
                assert!(!owners.2, "more than two owners of face {key:?}");
                assert_eq!(owners.1 as usize, id, "missing neighbor at face {key:?}");
                assert_eq!(
                    neighbor as usize, owners.0,
                    "missing reciprocal neighbor at {key:?}"
                );
                owners.2 = true;
            }
        }
    }
    for (key, (_, neighbor, paired)) in faces {
        assert_eq!(paired, neighbor != NONE, "incorrect hull status at {key:?}");
    }
    assert!(
        represented.into_iter().all(|present| present),
        "unused input point"
    );
}

fn check_local_delaunay(mesh: &Delaunay3) {
    check_local_range(mesh, 0..mesh.tets.len());
}

fn check_local_range(mesh: &Delaunay3, range: Range<usize>) {
    for id in range {
        let tet = mesh.tets[id];
        let [a, b, c, d] = tet.map(|v| mesh.points[v as usize]);
        assert!(orient3d(a, b, c, d) > 0.0, "tetrahedron {id}");
        for neighbor in mesh.neighbors[id] {
            if neighbor == NONE || neighbor as usize <= id {
                continue;
            }
            let opposite = mesh.tets[neighbor as usize]
                .into_iter()
                .find(|v| !tet.contains(v))
                .expect("adjacent tet has an opposite vertex");
            assert!(
                insphere(a, b, c, d, mesh.points[opposite as usize]) <= 0.0,
                "non-Delaunay face between tetrahedra {id} and {neighbor}"
            );
        }
    }
}

fn volume_six(a: Point3, b: Point3, c: Point3, d: Point3) -> f64 {
    let [x, y, z]: [[f64; 3]; 3] = [b, c, d].map(|p| std::array::from_fn(|i| p[i] - a[i]));
    x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0])
        + x[2] * (y[0] * z[1] - y[1] * z[0])
}

fn tet_volume(mesh: &Delaunay3) -> f64 {
    mesh.tets
        .iter()
        .map(|tet| {
            let [a, b, c, d] = tet.map(|v| mesh.points[v as usize]);
            volume_six(a, b, c, d)
        })
        .sum::<f64>()
        / 6.0
}

fn check_box_volume(mesh: &Delaunay3, known: f64) {
    let mut low = mesh.points[0];
    let mut high = mesh.points[0];
    for p in &mesh.points {
        for (axis, &coordinate) in p.iter().enumerate() {
            low[axis] = low[axis].min(coordinate);
            high[axis] = high[axis].max(coordinate);
        }
    }
    // The input contains all eight box corners, which determine its convex hull.
    for corner in 0..8 {
        let p: Point3 = std::array::from_fn(|i| {
            if corner & (1 << i) == 0 {
                low[i]
            } else {
                high[i]
            }
        });
        assert!(mesh.points.contains(&p), "box corner missing");
    }
    let box_volume: f64 = low.into_iter().zip(high).map(|(lo, hi)| hi - lo).product();
    let mut boundary_six = 0.0;
    for (&tet, neighbors) in mesh.tets.iter().zip(&mesh.neighbors) {
        for (face, &neighbor) in neighbors.iter().enumerate() {
            if neighbor == NONE {
                let [a, b, c] = TET_FACES[face].map(|local| mesh.points[tet[local] as usize]);
                assert!(
                    (0..3).any(|i| (a[i] == low[i] || a[i] == high[i])
                        && a[i] == b[i]
                        && b[i] == c[i])
                );
                boundary_six += volume_six(low, a, b, c).abs();
            }
        }
    }
    assert!((box_volume - known).abs() <= 1e-14);
    assert!((boundary_six / 6.0 - box_volume).abs() <= 1e-14);
    assert!((tet_volume(mesh) - box_volume).abs() <= 1e-14);
}

#[test]
fn single_tet() {
    let mesh = delaunay3d(&SIMPLEX).unwrap();
    assert_eq!(mesh.points, SIMPLEX);
    assert_eq!(mesh.tets, [[0, 1, 2, 3]]);
    assert_eq!(mesh.neighbors, [[NONE; 4]]);
    assert!((tet_volume(&mesh) - 1.0 / 6.0).abs() <= 1e-14);
    check_neighbors(&mesh);
    check_local_delaunay(&mesh);
}

#[test]
fn cube_corners() {
    let mesh = delaunay3d(&grid(2)).unwrap();
    check_neighbors(&mesh);
    check_local_delaunay(&mesh);
    check_box_volume(&mesh, 1.0);
}

#[test]
fn unique_triangulation_independent_of_insertion_order() {
    let points = grid(5);
    let sorted: Vec<_> = (0..points.len() as u32).collect();
    let mut random = SplitMix64(0x172A_0125);
    let mut reference = None;
    for run in 0..5 {
        let mut order = sorted.clone();
        if run == 1 {
            order.reverse();
        } else if run >= 2 {
            for i in (1..order.len()).rev() {
                order.swap(i, (random.next() % (i as u64 + 1)) as usize);
            }
        }
        let mut builder = Delaunay3Builder::new();
        for &id in &order {
            builder.insert(points[id as usize]).unwrap();
        }
        let mesh = builder.finish().unwrap();
        check_neighbors(&mesh);
        check_local_delaunay(&mesh);
        check_box_volume(&mesh, 64.0);
        let mut tets = BTreeSet::new();
        let mut faces = BTreeSet::new();
        for tet in mesh.tets {
            let mut key = tet.map(|id| order[id as usize]);
            key.sort_unstable();
            tets.insert(key);
            faces.extend((0..4).map(|face| face_key(key, face)));
        }
        let canonical = (tets, faces);
        if let Some(reference) = &reference {
            assert_eq!(&canonical, reference, "insertion order {run}");
        } else {
            reference = Some(canonical);
        }
    }
}

#[test]
fn random_20k_locally_delaunay() {
    let points: Vec<_> = random_points(20_000, 0x1270_0020)
        .into_iter()
        .map(|p| p.map(|coordinate| 1.0 + coordinate))
        .collect();
    let mesh = delaunay3d(&points).unwrap();
    assert_eq!(mesh.points, points);
    check_neighbors(&mesh);
    par::with_threads(3, || {
        par::for_each_chunk(mesh.tets.len(), par::DEFAULT_CHUNK, |range| {
            check_local_range(&mesh, range);
        });
    })
    .unwrap();
}

#[test]
fn clustered_and_far_points() {
    let mut points = random_points(2_000, 0x1270_2000);
    for p in &mut points {
        *p = p.map(|coordinate| (coordinate - 0.5) * 1e-9);
    }
    points.extend(
        random_points(500, 0x1270_0500)
            .into_iter()
            .map(|p| p.map(|coordinate| 2.0 * coordinate - 1.0)),
    );
    let mesh = delaunay3d(&points).unwrap();
    assert_eq!(mesh.points, points);
    check_neighbors(&mesh);
    check_local_delaunay(&mesh);
}

#[test]
fn points_on_hull_planes() {
    let points: Vec<_> = grid(5)
        .into_iter()
        .filter(|p| p.iter().any(|&x| x == 0.0 || x == 4.0))
        .collect();
    let mesh = delaunay3d(&points).unwrap();
    check_neighbors(&mesh);
    check_local_delaunay(&mesh);
    check_box_volume(&mesh, 64.0);

    // On z = x the xy projection disagrees with the true circumcircle
    // for both queries. The base face survives only the exterior query.
    let initial = [[0.0; 3], [2.0, 0.0, 2.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    for (p, base_survives) in [([2.25, 0.75, 2.25], true), ([0.75, 2.5, 0.75], false)] {
        let mut builder = Delaunay3Builder::new();
        for q in initial.into_iter().chain([p]) {
            builder.insert(q).unwrap();
        }
        let mesh = builder.finish().unwrap();
        check_neighbors(&mesh);
        check_local_delaunay(&mesh);
        assert_eq!(
            mesh.tets
                .iter()
                .zip(&mesh.neighbors)
                .any(|(&tet, neighbors)| {
                    neighbors.iter().enumerate().any(|(face, &neighbor)| {
                        neighbor == NONE && face_key(tet, face) == [0, 1, 2]
                    })
                }),
            base_survives
        );
    }
}

#[test]
fn refuses_duplicates() {
    let mut builder = Delaunay3Builder::new();
    let origin = SIMPLEX[0];
    assert_eq!(builder.insert(origin), Ok(0));
    assert!(matches!(
        builder.insert([-0.0, 0.0, -0.0]),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        builder.insert_all(&[SIMPLEX[1], origin]),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        builder.insert_all(&[SIMPLEX[1]; 2]),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        builder.insert([f64::NAN, 1.0, 2.0]),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        builder.insert_all(&[SIMPLEX[1], [f64::INFINITY; 3]]),
        Err(FemError::Invalid(_))
    ));
    assert_eq!(builder.num_points(), 1);
    assert_eq!(builder.insert_all(&SIMPLEX[1..]).unwrap(), [1, 2, 3]);
    assert!(matches!(
        builder.insert(SIMPLEX[2]),
        Err(FemError::Invalid(_))
    ));
    assert_eq!(builder.finish().unwrap(), delaunay3d(&SIMPLEX).unwrap());
}

#[test]
fn refuses_coplanar_set() {
    let expected = Err(FemError::Geometry("degenerate point set".into()));
    assert_eq!(delaunay3d(&[]), expected);
    assert_eq!(delaunay3d(&SIMPLEX[..3]), expected);
    let plane = [
        [0.0; 3],
        [1.0, 0.0, 1.0],
        [2.0, 0.0, 2.0],
        [0.0, 1.0, 1.0],
        [4.0, 1.0, 5.0],
    ];
    assert_eq!(delaunay3d(&plane), expected);
    let mut builder = Delaunay3Builder::new();
    for p in plane.into_iter().chain([[0.0, 0.0, 1.0]]) {
        builder.insert(p).unwrap();
    }
    let mesh = builder.finish().unwrap();
    check_neighbors(&mesh);
    check_local_delaunay(&mesh);
}

#[test]
fn locate_inside_and_outside() {
    let mut builder = Delaunay3Builder::new();
    assert_eq!(builder.locate(SIMPLEX[0]), Ok(Location::Outside));
    builder.insert_all(&SIMPLEX).unwrap();
    assert_eq!(builder.locate([0.125; 3]), Ok(Location::Inside(0)));
    assert_eq!(
        builder.locate([0.25, 0.25, 0.0]),
        Ok(Location::OnBoundaryOf(0))
    );
    assert_eq!(
        builder.locate([0.5, 0.5, 0.0]),
        Ok(Location::OnBoundaryOf(0))
    );
    assert_eq!(builder.locate(SIMPLEX[2]), Ok(Location::OnBoundaryOf(0)));
    assert_eq!(builder.locate([1.0; 3]), Ok(Location::Outside));
    assert_eq!(builder.locate([0.75, 0.75, 0.0]), Ok(Location::Outside));
    assert!(matches!(
        builder.locate([f64::INFINITY; 3]),
        Err(FemError::Invalid(_))
    ));
    builder.insert([1.0; 3]).unwrap();
    assert!(matches!(builder.locate([0.5; 3]), Ok(Location::Inside(_))));
    assert!(matches!(
        builder.locate([0.5, 0.25, 0.25]),
        Ok(Location::OnBoundaryOf(_))
    ));
    assert_eq!(builder.locate([2.0; 3]), Ok(Location::Outside));
}

#[test]
fn neighbors_symmetric_and_faces_shared() {
    let points = random_points(128, 0x1270_0128);
    let mesh = delaunay3d(&points).unwrap();
    assert!(
        mesh.neighbors
            .iter()
            .flatten()
            .any(|&neighbor| neighbor != NONE)
    );
    assert!(
        mesh.neighbors
            .iter()
            .flatten()
            .any(|&neighbor| neighbor == NONE)
    );
    check_neighbors(&mesh);
    check_local_delaunay(&mesh);
}

#[test]
fn incremental_equals_batch() {
    let points = random_points(3_000, 0x1270_3000);
    let mut incremental = Delaunay3Builder::new();
    for (id, &p) in points.iter().enumerate() {
        assert_eq!(incremental.insert(p).unwrap(), id as u32);
    }
    let mut batch = Delaunay3Builder::new();
    assert_eq!(
        batch.insert_all(&points).unwrap(),
        (0..3_000).collect::<Vec<_>>()
    );
    assert_eq!(batch.num_points(), points.len());
    assert_eq!(incremental.finish().unwrap(), batch.finish().unwrap());
}

#[test]
#[ignore]
fn bench_random_1m() {
    let points = random_points(1_000_000, 0x1270_000F);
    let start = Instant::now();
    let mesh = delaunay3d(&points).unwrap();
    println!("random 1M: {:.3} s", start.elapsed().as_secs_f64());
    assert_eq!(mesh.points.len(), points.len());
    assert!(!mesh.tets.is_empty());
}

#[test]
#[ignore]
fn bench_grid_1m() {
    let points = grid(100);
    let start = Instant::now();
    let mesh = delaunay3d(&points).unwrap();
    println!("grid 1M: {:.3} s", start.elapsed().as_secs_f64());
    assert_eq!(mesh.points.len(), points.len());
    assert!((tet_volume(&mesh) - 99.0_f64.powi(3)).abs() <= 1e-14);
}
