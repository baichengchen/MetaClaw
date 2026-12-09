use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::time::Instant;

use metaclaw_fem::fem::hcurl_tet::hcurl_tet_layout;
use metaclaw_fem::fem::interpolate::{
    FieldRequest, SampleStatus, eval_hcurl_at, evaluate_fields, hcurl_errors, l2_project_hcurl,
};
use metaclaw_fem::fem::{DofKind, DofMap, Entity, HCurlFamily, TetOrders};
use metaclaw_fem::mesh::locate::{PointLocation, TetLocator, face_clearance};
use metaclaw_fem::mesh::predicates::orient3d;
use metaclaw_fem::mesh::structured::{StructuredSpec, structured_tet_mesh};
use metaclaw_fem::mesh::topology::build_topology;
use metaclaw_fem::mesh::{TetMesh, Topology};
use metaclaw_fem::{C64, FemError, MU0, NONE, Point3, par};

const FAMILY: HCurlFamily = HCurlFamily::Ned2;
const ZERO: C64 = C64::new(0.0, 0.0);
const J: C64 = C64::new(0.0, 1.0);

fn grid(shape: [usize; 3]) -> TetMesh {
    grid_with_extent(shape, [1.0; 3])
}

fn grid_with_extent(shape: [usize; 3], extent: Point3) -> TetMesh {
    let [x, y, z] = std::array::from_fn(|d| {
        let n = shape[d];
        (0..=n).map(|i| extent[d] * i as f64 / n as f64).collect()
    });
    structured_tet_mesh(&StructuredSpec {
        x,
        y,
        z,
        background_region: 0,
        boxes: Vec::new(),
        region_names: vec!["air".into()],
        void_regions: Vec::new(),
        outer_names: ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"].map(str::to_owned),
    })
    .unwrap()
}

fn uniform_dofmap(mesh: &TetMesh, top: &Topology, family: HCurlFamily, p: u8) -> DofMap {
    let orders = TetOrders::uniform(p);
    let layout = hcurl_tet_layout(family, &orders).unwrap();
    let keys = |t: usize| {
        layout.iter().map(move |dof| {
            let (group, entity) = match dof.entity {
                Entity::Edge(e) => (
                    u8::from(dof.kind != DofKind::Whitney),
                    top.tet_edges[t][usize::from(e)],
                ),
                Entity::Face(f) => (2, top.tet_faces[t][usize::from(f)]),
                Entity::Cell => (3, t as u32),
                Entity::Vertex(_) => unreachable!(),
            };
            ((group, entity, dof.index), dof.order)
        })
    };
    let mut numbering = BTreeMap::new();
    for t in 0..mesh.tets.len() {
        numbering.extend(keys(t).map(|(key, order)| (key, (0, order))));
    }
    let ndof = numbering.len();
    let mut map = DofMap {
        ndof,
        elem_ptr: vec![0],
        elem_orders: vec![orders; mesh.tets.len()],
        free: vec![true; ndof],
        ..DofMap::default()
    };
    for (global, (&(group, entity, _), (index, order))) in numbering.iter_mut().enumerate() {
        *index = global as u32;
        map.dof_entity.push((group.saturating_sub(1), entity));
        map.dof_order.push(*order);
    }
    for t in 0..mesh.tets.len() {
        map.elem_dofs
            .extend(keys(t).map(|(key, _)| numbering[&key].0));
        map.elem_ptr.push(map.elem_dofs.len());
    }
    map
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((bits ^ (bits >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn points(n: usize) -> Vec<Point3> {
    let mut random = SplitMix64(1729);
    (0..n)
        .map(|_| std::array::from_fn(|_| random.unit()))
        .collect()
}

fn locator(mesh: &TetMesh) -> TetLocator {
    par::with_threads(4, || TetLocator::new(mesh))
        .unwrap()
        .unwrap()
}

fn contains(mesh: &TetMesh, t: usize, p: Point3) -> bool {
    (0..4).all(|k| {
        let mut vertices = mesh.tets[t].map(|id| mesh.points[id as usize]);
        vertices[k] = p;
        let [a, b, c, d] = vertices;
        orient3d(a, b, c, d) >= 0.0
    })
}

fn brute_force(mesh: &TetMesh, p: Point3) -> Option<u32> {
    (0..mesh.tets.len())
        .find(|&t| contains(mesh, t, p))
        .map(|t| t as u32)
}

fn inside(location: PointLocation) -> (u32, [f64; 4]) {
    match location {
        PointLocation::Inside { tet, lambda } => (tet, lambda),
        PointLocation::Outside => panic!("expected a point in the mesh"),
    }
}

fn all_dofs(map: &DofMap) -> Vec<u32> {
    (0..map.ndof as u32).collect()
}

#[test]
fn locate_structured_grid() {
    let mesh = grid([3; 3]);
    let locator = locator(&mesh);
    for p in points(2_000) {
        let (t, lambda) = inside(locator.locate(&mesh, p).unwrap());
        assert!(contains(&mesh, t as usize, p));
        assert_eq!(Some(t), brute_force(&mesh, p));
        assert!(lambda.iter().all(|l| (0.0..=1.0).contains(l)));
        assert!((lambda.iter().sum::<f64>() - 1.0).abs() < 4.0 * f64::EPSILON);
    }
}

#[test]
fn locate_vertices_edges_faces() {
    let mesh = grid([2; 3]);
    let loc = locator(&mesh);
    let topo = build_topology(&mesh).unwrap();
    let edges = topo.edges.iter().map(|edge| {
        let [a, b] = edge.map(|id| mesh.points[id as usize]);
        std::array::from_fn(|d| (a[d] + b[d]) * 0.5)
    });
    let faces = topo
        .faces
        .iter()
        .zip(&topo.face_tets)
        .map(|(face, adjacent)| {
            let [a, b, c] = face.map(|id| mesh.points[id as usize]);
            // Dyadic weights keep this face-interior point exactly on the plane.
            let p = std::array::from_fn(|d| a[d] * 0.5 + b[d] * 0.25 + c[d] * 0.25);
            let (t, _) = inside(loc.locate(&mesh, p).unwrap());
            assert_eq!(t, adjacent[0]);
            assert_eq!(face_clearance(&mesh, t, p), 0.0);
            p
        });
    for p in mesh.points.iter().copied().chain(edges).chain(faces) {
        let (t, _) = inside(loc.locate(&mesh, p).unwrap());
        assert_eq!(Some(t), brute_force(&mesh, p));
    }
    for p in [[-0.01, 0.0, 0.0], [0.2, 1.01, 0.4], [0.0, 0.0, 1.01]] {
        assert_eq!(loc.locate(&mesh, p).unwrap(), PointLocation::Outside);
    }
}

#[test]
fn locate_bitwise_across_threads() {
    let mesh = grid([10; 3]);
    let points = points(4_123);
    let run = |threads| {
        let loc = par::with_threads(threads, || TetLocator::new(&mesh))
            .unwrap()
            .unwrap();
        loc.locate_many(&mesh, &points, threads).unwrap()
    };
    let serial = run(1);
    for threads in [2, 4] {
        let parallel = run(threads);
        assert_eq!(serial.len(), parallel.len());
        for (&first, second) in serial.iter().zip(parallel) {
            let (t1, l1) = inside(first);
            let (t2, l2) = inside(second);
            assert_eq!((t1, l1.map(f64::to_bits)), (t2, l2.map(f64::to_bits)));
        }
    }
}

#[test]
fn whitney_reproduces_constant_field() {
    let mesh = grid([3; 3]);
    let topo = build_topology(&mesh).unwrap();
    let map = uniform_dofmap(&mesh, &topo, FAMILY, 0);
    let field = [1.0, 2.0, 3.0];
    let coefficients: Vec<_> = topo
        .edges
        .iter()
        .map(|edge| {
            let [a, b] = edge.map(|id| mesh.points[id as usize]);
            C64::new((0..3).map(|d| field[d] * (b[d] - a[d])).sum(), 0.0)
        })
        .collect();
    let points = points(500);
    let req = FieldRequest {
        mesh: &mesh,
        map: &map,
        family: FAMILY,
        coefficients: &coefficients,
        points: &points,
        expected_region: &[],
        clearance_m: 0.0,
        frequency_hz: 1e9,
        mu_r: &[C64::new(1.0, 0.0)],
    };
    let samples = evaluate_fields(&locator(&mesh), &req, 4).unwrap();
    assert!(samples.status.iter().all(|&s| s == SampleStatus::Ok));
    for (e, curl) in samples.e.iter().zip(&samples.curl_e) {
        for d in 0..3 {
            assert!((e[d] - field[d]).norm() <= 1e-13);
            assert!(curl[d].norm() <= 1e-13);
        }
    }
}

#[test]
fn ned2_reproduces_polynomials() {
    let mesh = grid([2; 3]);
    let topo = build_topology(&mesh).unwrap();
    let samples = points(200);
    let locations = locator(&mesh).locate_many(&mesh, &samples, 4).unwrap();
    let mut random = SplitMix64(42);
    for p in 1..=3 {
        let map = uniform_dofmap(&mesh, &topo, FAMILY, p);
        let mut terms = Vec::new();
        for i in 0..=p {
            for j in 0..=p - i {
                for k in 0..=p - i - j {
                    let c: [C64; 3] =
                        std::array::from_fn(|_| C64::new(random.unit() - 0.5, random.unit() - 0.5));
                    terms.push(([i, j, k], c));
                }
            }
        }
        let exact = |[x, y, z]: Point3| {
            terms.iter().fold([ZERO; 3], |mut sum, &([i, j, k], c)| {
                let term = x.powi(i.into()) * y.powi(j.into()) * z.powi(k.into());
                for d in 0..3 {
                    sum[d] += c[d] * term;
                }
                sum
            })
        };
        let dofs = all_dofs(&map);
        let coefficients =
            l2_project_hcurl(&mesh, &map, FAMILY, &exact, &dofs, 2 * u32::from(p) + 2, 4).unwrap();
        let (mut error, mut scale) = (0.0_f64, 0.0_f64);
        for (&point, &location) in samples.iter().zip(&locations) {
            let (t, lambda) = inside(location);
            let (value, _) =
                eval_hcurl_at(&mesh, &map, FAMILY, &coefficients, t as usize, lambda).unwrap();
            for (actual, reference) in value.into_iter().zip(exact(point)) {
                error = error.max((actual - reference).norm());
                scale = scale.max(reference.norm());
            }
        }
        assert!(
            error <= 1e-10 * scale,
            "p={p}, relative error={}",
            error / scale
        );
    }
}

#[test]
fn h_from_curl() {
    let extent = [0.5; 3];
    let mesh = grid_with_extent([4; 3], extent);
    let topo = build_topology(&mesh).unwrap();
    let map = uniform_dofmap(&mesh, &topo, FAMILY, 3);
    let step = extent[0] / 4.0;
    // A continuous cubic Hermite interpolant of sin(pi*x) is exactly in Ned2.
    // Recover its coefficients on one strip, then reuse the same local
    // coefficients on each translation of that strip along y and z.
    let strip = grid_with_extent([4, 1, 1], [extent[0], step, step]);
    let strip_top = build_topology(&strip).unwrap();
    let strip_map = uniform_dofmap(&strip, &strip_top, FAMILY, 3);
    let interpolant = |[x, _, _]: Point3| {
        let left = (x / step).floor() * step;
        let right = left + step;
        let u = (x - left) / step;
        let v = 1.0 - u;
        let value = v
            * v
            * ((1.0 + 2.0 * u) * (PI * left).sin() + u * step * PI * (PI * left).cos())
            + u * u * ((1.0 + 2.0 * v) * (PI * right).sin() - v * step * PI * (PI * right).cos());
        [ZERO, ZERO, C64::new(value, 0.0)]
    };
    let strip_coefficients = l2_project_hcurl(
        &strip,
        &strip_map,
        FAMILY,
        &interpolant,
        &all_dofs(&strip_map),
        6,
        4,
    )
    .unwrap();
    let local_dofs = |map: &DofMap, t: usize| map.elem_ptr[t]..map.elem_ptr[t + 1];
    let mut coefficients = vec![None::<C64>; map.ndof];
    for (t, gids) in mesh.tets.iter().enumerate() {
        let s = t % strip.tets.len();
        let vertices = gids.map(|id| mesh.points[id as usize]);
        let reference = strip.tets[s].map(|id| strip.points[id as usize]);
        for (p, q) in vertices.iter().zip(reference) {
            assert_eq!(p[0], q[0]);
            assert_eq!(p[1] - q[1], vertices[0][1] - reference[0][1]);
            assert_eq!(p[2] - q[2], vertices[0][2] - reference[0][2]);
        }
        let full = &map.elem_dofs[local_dofs(&map, t)];
        let source = &strip_map.elem_dofs[local_dofs(&strip_map, s)];
        for (&dof, &source) in full.iter().zip(source) {
            let coefficient = strip_coefficients[source as usize];
            let destination = &mut coefficients[dof as usize];
            if let Some(previous) = *destination {
                assert!((previous - coefficient).norm() <= 1e-9);
            } else {
                *destination = Some(coefficient);
            }
        }
    }
    let coefficients: Vec<_> = coefficients.into_iter().map(Option::unwrap).collect();
    let points: Vec<_> = points(1_024)
        .into_iter()
        .map(|p| p.map(|x| 0.5 * x))
        .collect();
    let req = FieldRequest {
        mesh: &mesh,
        map: &map,
        family: FAMILY,
        coefficients: &coefficients,
        points: &points,
        expected_region: &[],
        clearance_m: 0.0,
        frequency_hz: 2e9,
        mu_r: &[C64::new(1.3, -0.1)],
    };
    let sampled = evaluate_fields(&locator(&mesh), &req, 4).unwrap();
    let denominator = TAU * req.frequency_hz * MU0 * req.mu_r[0];
    let mut error = 0.0;
    let mut scale = 0.0;
    for (i, &[x, _, _]) in points.iter().enumerate() {
        assert_eq!(sampled.status[i], SampleStatus::Ok);
        assert_eq!(
            sampled.h[i],
            sampled.curl_e[i].map(|curl| J * curl / denominator)
        );
        let analytic = [
            ZERO,
            J * C64::new(-PI * (PI * x).cos(), 0.0) / denominator,
            ZERO,
        ];
        for (actual, reference) in sampled.h[i].into_iter().zip(analytic) {
            error += (actual - reference).norm_sqr();
            scale += reference.norm_sqr();
        }
    }
    let relative = (error / scale).sqrt();
    assert!(relative <= 1e-3, "relative magnetic error={relative}");
}

#[test]
fn skeleton_and_region_statuses() {
    let mut mesh = grid([2; 3]);
    mesh.region_names.push("dielectric".into());
    mesh.tet_region[0] = 1;
    let topo = build_topology(&mesh).unwrap();
    let map = uniform_dofmap(&mesh, &topo, FAMILY, 0);
    let coefficients = vec![ZERO; map.ndof];
    let [a, b, c, d] = mesh.tets[0].map(|id| mesh.points[id as usize]);
    let face = std::array::from_fn(|k| (2.0 * a[k] + b[k] + c[k]) / 4.0);
    let interior = std::array::from_fn(|k| (a[k] + b[k] + c[k] + d[k]) / 4.0);
    let req = FieldRequest {
        mesh: &mesh,
        map: &map,
        family: FAMILY,
        coefficients: &coefficients,
        points: &[face, interior, [-0.1, 0.2, 0.3], interior],
        expected_region: &[0, 0, 1, 1],
        clearance_m: 1e-9,
        frequency_hz: 1e9,
        mu_r: &[C64::new(1.0, 0.0), C64::new(2.0, -0.1)],
    };
    let result = evaluate_fields(&locator(&mesh), &req, 4).unwrap();
    assert_eq!(
        result.status,
        [
            SampleStatus::Skeleton,
            SampleStatus::RegionMismatch,
            SampleStatus::Outside,
            SampleStatus::Ok
        ]
    );
    assert_eq!(result.tet, [NONE, NONE, NONE, 0]);
    for field in [&result.e, &result.curl_e, &result.h] {
        assert!(
            field[..3]
                .iter()
                .flatten()
                .all(|v| v.re.is_nan() && v.im.is_nan())
        );
        assert_eq!(field[3], [ZERO; 3]);
    }
}

#[test]
fn hcurl_errors_converge() {
    let exact = |p: Point3| {
        let [x, y, z] = p.map(|x| PI * x);
        let e = [
            C64::new(y.sin() * z.sin(), 0.0),
            C64::new(z.sin() * x.sin(), 0.0),
            C64::new(x.sin() * y.sin(), 0.0),
        ];
        let curl = [
            C64::new(PI * x.sin() * (y.cos() - z.cos()), 0.0),
            C64::new(PI * y.sin() * (z.cos() - x.cos()), 0.0),
            C64::new(PI * z.sin() * (x.cos() - y.cos()), 0.0),
        ];
        (e, curl)
    };
    let error = |n| {
        let mesh = grid([n; 3]);
        let topo = build_topology(&mesh).unwrap();
        let map = uniform_dofmap(&mesh, &topo, FAMILY, 1);
        let f = |p| exact(p).0;
        let coefficients =
            l2_project_hcurl(&mesh, &map, FAMILY, &f, &all_dofs(&map), 10, 4).unwrap();
        let serial = hcurl_errors(&mesh, &map, FAMILY, &coefficients, &exact, 10, 1).unwrap();
        let parallel = hcurl_errors(&mesh, &map, FAMILY, &coefficients, &exact, 10, 4).unwrap();
        assert_eq!(
            (serial.0.to_bits(), serial.1.to_bits()),
            (parallel.0.to_bits(), parallel.1.to_bits())
        );
        parallel
    };
    let (coarse_e, coarse_curl) = error(4);
    let (fine_e, fine_curl) = error(8);
    let l2_ratio = coarse_e / fine_e;
    let curl_ratio = coarse_curl / fine_curl;
    println!("L2 ratio={l2_ratio:.6}, curl L2 ratio={curl_ratio:.6}");
    assert!(l2_ratio >= 3.0, "L2 ratio={l2_ratio}");
    assert!(curl_ratio >= 1.7, "curl L2 ratio={curl_ratio}");
}

#[test]
fn refusals() {
    let mesh = grid([1; 3]);
    let loc = locator(&mesh);
    let top = build_topology(&mesh).unwrap();
    let map = uniform_dofmap(&mesh, &top, FAMILY, 0);
    let coefficients = vec![ZERO; map.ndof];
    let mut req = FieldRequest {
        mesh: &mesh,
        map: &map,
        family: FAMILY,
        coefficients: &coefficients,
        points: &[[0.25, 0.5, 0.75]],
        expected_region: &[],
        clearance_m: 0.0,
        frequency_hz: 1e9,
        mu_r: &[C64::new(1.0, 0.0)],
    };
    let valid_mu = req.mu_r;
    assert!(matches!(
        loc.locate(&mesh, [f64::NAN, 0.0, 0.0]),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        loc.locate_many(&mesh, req.points, 0),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        evaluate_fields(&loc, &req, 0),
        Err(FemError::Invalid(_))
    ));
    let invalid_permeabilities = [
        [C64::new(0.0, 0.0)],
        [C64::new(1.0, 0.1)],
        [C64::new(f64::INFINITY, 0.0)],
    ];
    for mu in &invalid_permeabilities {
        req.mu_r = mu;
        assert!(matches!(
            evaluate_fields(&loc, &req, 4),
            Err(FemError::Invalid(_))
        ));
    }
    req.mu_r = valid_mu;
    req.coefficients = &coefficients[1..];
    assert!(matches!(
        evaluate_fields(&loc, &req, 4),
        Err(FemError::Invalid(_))
    ));
    req.coefficients = &coefficients;
    for frequency in [0.0, -1.0, f64::NAN] {
        req.frequency_hz = frequency;
        assert!(matches!(
            evaluate_fields(&loc, &req, 4),
            Err(FemError::Invalid(_))
        ));
    }
}

#[test]
#[ignore]
fn bench_locate_1m() {
    let mut mesh = par::with_threads(4, || grid([50, 50, 67])).unwrap();
    mesh.tets.truncate(1_000_000);
    mesh.tet_region.truncate(mesh.tets.len());
    let mut points = points(1_000_000);
    for point in &mut points {
        // The first 66 slabs are complete after truncating to one million tets.
        point[2] *= 66.0 / 67.0;
    }
    let start = Instant::now();
    let loc = locator(&mesh);
    let build = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let found = loc.locate_many(&mesh, &points, 4).unwrap();
    let query = start.elapsed().as_secs_f64();
    assert_eq!(found.len(), points.len());
    assert!(
        found
            .iter()
            .all(|p| matches!(p, PointLocation::Inside { .. }))
    );
    println!("1 M tetrahedra, 1 M queries, 4 threads: build {build:.3} s, query {query:.3} s");
}
