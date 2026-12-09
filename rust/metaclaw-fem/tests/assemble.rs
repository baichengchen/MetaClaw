//! Reference tables and deterministic finite element assembly.

use metaclaw_fem::fem::assemble::{
    AssemblyPlan, CurlCurlMassKernel, TangentialMassKernel, assemble_matrix, assemble_vector,
    boundary_owners, color_and_pattern,
};
use metaclaw_fem::fem::hcurl_tet::{hcurl_tet_eval, hcurl_tet_layout};
use metaclaw_fem::fem::quadrature::tet_rule;
use metaclaw_fem::fem::tables::{HCurlTable, TableCache, class_gids, permutation_class};
use metaclaw_fem::fem::{
    DofKind, DofMap, ElementKernel, ElementVectorKernel, Entity, FaceKernel, FaceVectorKernel,
    HCurlFamily, TetAffine, TetOrders,
};
use metaclaw_fem::mesh::structured::{StructuredSpec, structured_tet_mesh};
use metaclaw_fem::mesh::topology::build_topology;
use metaclaw_fem::mesh::{TET_EDGES, TET_FACES, TetMesh, Topology};
use metaclaw_fem::solve::eigen::dense_generalized_eigenvalues;
use metaclaw_fem::sparse::Csr;
use metaclaw_fem::{C64, FemError, Point3, Result, par};
use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::time::Instant;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);
const REFERENCE_VERTICES: [Point3; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];
const FAMILY_ORDERS: [(HCurlFamily, std::ops::RangeInclusive<u8>); 2] =
    [(HCurlFamily::Ned2, 0..=4), (HCurlFamily::Ned1, 1..=3)];

fn structured(cells: [u32; 3], size: Point3) -> (TetMesh, Topology) {
    let [x, y, z] = std::array::from_fn(|axis| {
        (0..=cells[axis])
            .map(|step| size[axis] * f64::from(step) / f64::from(cells[axis]))
            .collect()
    });
    let spec = StructuredSpec {
        x,
        y,
        z,
        background_region: 0,
        boxes: Vec::new(),
        region_names: vec!["vacuum".into()],
        void_regions: Vec::new(),
        outer_names: ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"].map(String::from),
    };
    let mesh = structured_tet_mesh(&spec).unwrap();
    let topo = build_topology(&mesh).unwrap();
    (mesh, topo)
}

fn single_tet(vertices: [Point3; 4], gids: [u32; 4]) -> (TetMesh, Topology) {
    let mut points = vec![[0.0; 3]; 4];
    for (gid, point) in gids.into_iter().zip(vertices) {
        points[gid as usize] = point;
    }
    let mesh = TetMesh {
        points,
        tets: vec![gids],
        tet_region: vec![0],
        region_names: vec!["vacuum".into()],
        boundary_tris: TET_FACES.map(|face| face.map(|i| gids[i])).to_vec(),
        boundary_label: vec![0; 4],
        boundary_names: vec!["boundary".into()],
    };
    let topo = build_topology(&mesh).unwrap();
    (mesh, topo)
}

fn uniform_dofmap(mesh: &TetMesh, topo: &Topology, family: HCurlFamily, p: u8) -> DofMap {
    let orders = TetOrders::uniform(p);
    let layout = hcurl_tet_layout(family, &orders).unwrap();
    let entity_orders = |entity| {
        layout
            .iter()
            .filter(|dof| dof.entity == entity && dof.kind != DofKind::Whitney)
            .map(|dof| dof.order)
            .collect::<Vec<_>>()
    };
    let edge_orders = entity_orders(Entity::Edge(0));
    let face_orders = entity_orders(Entity::Face(0));
    let cell_orders = entity_orders(Entity::Cell);
    let mut map = DofMap {
        elem_ptr: vec![0],
        elem_dofs: Vec::with_capacity(mesh.tets.len() * layout.len()),
        elem_orders: vec![orders; mesh.tets.len()],
        ..DofMap::default()
    };
    let edge_count = topo.edges.len();
    map.dof_entity
        .extend((0..edge_count as u32).map(|e| (0, e)));
    map.dof_order.resize(edge_count, 0);
    let mut offsets = [0; 3];
    for (kind, count, orders) in [
        (0_u8, edge_count, &edge_orders),
        (1, topo.faces.len(), &face_orders),
        (2, mesh.tets.len(), &cell_orders),
    ] {
        offsets[usize::from(kind)] = map.dof_entity.len();
        for entity in 0..count as u32 {
            for &order in orders {
                map.dof_entity.push((kind, entity));
                map.dof_order.push(order);
            }
        }
    }
    map.ndof = map.dof_entity.len();
    map.free = vec![true; map.ndof];
    for (element, (edges, faces)) in topo.tet_edges.iter().zip(&topo.tet_faces).enumerate() {
        for dof in &layout {
            let index = usize::from(dof.index);
            let global = match dof.entity {
                Entity::Edge(edge) => {
                    let edge = edges[usize::from(edge)] as usize;
                    if dof.kind == DofKind::Whitney {
                        edge
                    } else {
                        offsets[0] + edge * edge_orders.len() + index - 1
                    }
                }
                Entity::Face(face) => {
                    offsets[1] + faces[usize::from(face)] as usize * face_orders.len() + index
                }
                Entity::Cell => offsets[2] + element * cell_orders.len() + index,
                Entity::Vertex(_) => unreachable!("H(curl) has no vertex DOFs"),
            };
            map.elem_dofs.push(global as u32);
        }
        map.elem_ptr.push(map.elem_dofs.len());
    }
    map
}

fn local_dofs(map: &DofMap, element: usize) -> &[u32] {
    &map.elem_dofs[map.elem_ptr[element]..map.elem_ptr[element + 1]]
}

fn affine(mesh: &TetMesh, element: usize) -> TetAffine {
    TetAffine::new(mesh.tets[element].map(|vertex| mesh.points[vertex as usize])).unwrap()
}

fn dot(a: Point3, b: Point3) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: Point3, b: Point3) -> Point3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn max_norm(v: &[C64]) -> f64 {
    v.iter().map(|x| x.norm()).fold(0.0, f64::max)
}

fn assert_relative(actual: &[C64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    let scale = expected.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let error = actual
        .iter()
        .zip(expected)
        .map(|(&a, &b)| (a - b).norm())
        .fold(0.0, f64::max);
    assert!(
        actual.iter().all(|x| x.re.is_finite() && x.im.is_finite()) && error <= tolerance * scale,
        "maximum error {error:e} at scale {scale:e}"
    );
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn random_vertices(state: &mut u64) -> [Point3; 4] {
    let mut centered = || ((splitmix64(state) >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5;
    let origin: Point3 = std::array::from_fn(|_| centered());
    // Perturb the identity by a strictly smaller matrix, retaining positive orientation.
    std::array::from_fn(|vertex| {
        if vertex == 0 {
            origin
        } else {
            std::array::from_fn(|axis| {
                origin[axis] + f64::from(axis + 1 == vertex) + 0.4 * centered()
            })
        }
    })
}

fn random_gids(state: &mut u64) -> [u32; 4] {
    // Use disjoint quarters of the index range before shuffling to ensure distinct IDs.
    let mut gids =
        std::array::from_fn(|i| ((i as u32) << 30) | (splitmix64(state) as u32 & 0x3fff_ffff));
    for i in (1..4).rev() {
        gids.swap(i, (splitmix64(state) % (i + 1) as u64) as usize);
    }
    gids
}

fn prepare_tables(
    mesh: &TetMesh,
    map: &DofMap,
    family: HCurlFamily,
    p: u8,
    threads: usize,
) -> TableCache {
    let mut tables = TableCache::new(family, (2 * u32::from(p)).max(2));
    par::with_threads(threads, || tables.prepare(&mesh.tets, &map.elem_orders))
        .unwrap()
        .unwrap();
    tables
}

fn matrix_form(
    mesh: &TetMesh,
    map: &DofMap,
    tables: &TableCache,
    plan: &AssemblyPlan,
    curl: C64,
    mass: C64,
) -> Csr<C64> {
    let kernel = CurlCurlMassKernel {
        mesh,
        map,
        tables,
        curl_coeff: &vec![curl; mesh.tets.len()],
        mass_coeff: &vec![mass; mesh.tets.len()],
    };
    assemble_matrix(plan, map, Some(&kernel), &[], &[], 1).unwrap()
}

#[test]
fn permutation_classes() {
    let mut classes = BTreeSet::new();
    let mut rank = 0;
    for a in 0..4 {
        for b in (0..4).filter(|&b| b != a) {
            for c in (0..4).filter(|&c| c != a && c != b) {
                let order = [a, b, c, 6 - a - b - c];
                let gids = class_gids(rank);
                assert_eq!(order.map(|i| gids[i]), [0, 1, 2, 3]);
                assert!(classes.insert(gids));
                assert_eq!(permutation_class(&gids).unwrap(), rank);
                assert_eq!(permutation_class(&gids.map(|g| 11 * g + 9)).unwrap(), rank);
                rank += 1;
            }
        }
    }
    assert_eq!(classes.len(), 24);
}

#[test]
fn tables_match_direct_evaluation() {
    let mut state = 0xcef0_0922_b542_ace1;
    for (family, orders) in FAMILY_ORDERS {
        for p in orders {
            let orders = TetOrders::uniform(p);
            for _ in 0..4 {
                let vertices = random_vertices(&mut state);
                let aff = TetAffine::new(vertices).unwrap();
                let gids = random_gids(&mut state);
                let class = permutation_class(&gids).unwrap();
                let table = HCurlTable::new(family, &orders, class, 2).unwrap();
                let columns: [Point3; 3] = std::array::from_fn(|i| {
                    std::array::from_fn(|axis| vertices[i + 1][axis] - vertices[0][axis])
                });
                let mut values = vec![[0.0; 3]; table.ndof];
                let mut curls = values.clone();
                for (q, &lam) in table.rule.points.iter().enumerate() {
                    hcurl_tet_eval(family, &orders, &gids, &aff, lam, &mut values, &mut curls)
                        .unwrap();
                    let value_scale = values.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
                    let curl_scale = curls.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
                    for (i, (value, curl)) in values.iter().zip(&curls).enumerate() {
                        let reference_value = table.values[q * table.ndof + i];
                        let reference_curl = table.curls[q * table.ndof + i];
                        for axis in 0..3 {
                            let transformed_value = dot(
                                reference_value,
                                std::array::from_fn(|r| aff.grad_lambda[r + 1][axis]),
                            );
                            let transformed_curl =
                                dot(reference_curl, std::array::from_fn(|j| columns[j][axis]))
                                    / aff.det_j;
                            assert!((transformed_value - value[axis]).abs() <= 1e-13 * value_scale);
                            assert!((transformed_curl - curl[axis]).abs() <= 1e-13 * curl_scale);
                        }
                    }
                }
            }
        }
    }
}

fn direct_matrices(
    mesh: &TetMesh,
    map: &DofMap,
    family: HCurlFamily,
    element: usize,
    degree: u32,
) -> (Vec<f64>, Vec<f64>) {
    let aff = affine(mesh, element);
    let n = local_dofs(map, element).len();
    let rule = tet_rule(degree).unwrap();
    let mut values = vec![[0.0; 3]; n];
    let mut curls = values.clone();
    let mut stiffness = vec![0.0; n * n];
    let mut mass = stiffness.clone();
    for (lam, weight) in rule.points.into_iter().zip(rule.weights) {
        hcurl_tet_eval(
            family,
            &map.elem_orders[element],
            &mesh.tets[element],
            &aff,
            lam,
            &mut values,
            &mut curls,
        )
        .unwrap();
        let weight = weight * aff.det_j;
        for (i, (value, curl)) in values.iter().zip(&curls).enumerate() {
            for (j, (&other_value, &other_curl)) in values.iter().zip(&curls).enumerate() {
                stiffness[i * n + j] += weight * dot(*curl, other_curl);
                mass[i * n + j] += weight * dot(*value, other_value);
            }
        }
    }
    (stiffness, mass)
}

#[test]
fn moment_matrices_match_quadrature() {
    par::with_threads(1, || {
        let mut state = 0xf8f1_7a02_e399_8411;
        for (family, orders) in FAMILY_ORDERS {
            for p in orders {
                let gids = class_gids((splitmix64(&mut state) % 24) as u8);
                let (mesh, topo) = single_tet(random_vertices(&mut state), gids);
                let map = uniform_dofmap(&mesh, &topo, family, p);
                let tables = prepare_tables(&mesh, &map, family, p, 1);
                let plan = color_and_pattern(&map).unwrap();
                let stiffness = matrix_form(&mesh, &map, &tables, &plan, ONE, ZERO);
                let mass = matrix_form(&mesh, &map, &tables, &plan, ZERO, ONE);
                let positions = &plan.positions;
                let k: Vec<_> = positions.iter().map(|&s| stiffness.data[s]).collect();
                let m: Vec<_> = positions.iter().map(|&s| mass.data[s]).collect();
                let (k_ref, m_ref) = direct_matrices(&mesh, &map, family, 0, 2 * u32::from(p) + 2);
                assert_relative(&k, &k_ref, 1e-12);
                assert_relative(&m, &m_ref, 1e-12);
            }
        }
    })
    .unwrap();
}

#[test]
fn whitney_unit_tet_closed_form() {
    par::with_threads(1, || {
        let (mesh, topo) = single_tet(REFERENCE_VERTICES, [0, 1, 2, 3]);
        let family = HCurlFamily::Ned2;
        let map = uniform_dofmap(&mesh, &topo, family, 0);
        let tables = prepare_tables(&mesh, &map, family, 0, 1);
        let plan = color_and_pattern(&map).unwrap();
        let stiffness = matrix_form(&mesh, &map, &tables, &plan, ONE, ZERO);
        let mass = matrix_form(&mesh, &map, &tables, &plan, ZERO, ONE);
        let g = [[-1.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let volume = 1.0 / 6.0;
        let barycentric_moment = |a, b| volume * (1.0 + f64::from(a == b)) / 20.0;
        for (i, [a, b]) in TET_EDGES.into_iter().enumerate() {
            for (j, [c, d]) in TET_EDGES.into_iter().enumerate() {
                let expected_k = 4.0 * volume * dot(cross(g[a], g[b]), cross(g[c], g[d]));
                let expected_m = barycentric_moment(a, c) * dot(g[b], g[d])
                    - barycentric_moment(a, d) * dot(g[b], g[c])
                    - barycentric_moment(b, c) * dot(g[a], g[d])
                    + barycentric_moment(b, d) * dot(g[a], g[c]);
                let s = plan.positions[i * 6 + j];
                assert!((stiffness.data[s] - expected_k).norm() <= 1e-13 * volume);
                assert!((mass.data[s] - expected_m).norm() <= 1e-13 * volume);
            }
        }
    })
    .unwrap();
}

#[test]
fn assembled_matrix_matches_triplet_reference() {
    par::with_threads(1, || {
        let (mesh, topo) = structured([2; 3], [1.0; 3]);
        let family = HCurlFamily::Ned2;
        for p in 1..=3 {
            let map = uniform_dofmap(&mesh, &topo, family, p);
            let tables = prepare_tables(&mesh, &map, family, p, 1);
            let plan = color_and_pattern(&map).unwrap();
            let kernel = CurlCurlMassKernel {
                mesh: &mesh,
                map: &map,
                tables: &tables,
                curl_coeff: &vec![C64::new(0.75, -0.3); mesh.tets.len()],
                mass_coeff: &vec![C64::new(0.25, 0.1); mesh.tets.len()],
            };
            let assembled = assemble_matrix(&plan, &map, Some(&kernel), &[], &[], 1).unwrap();
            let capacity = plan.positions.len();
            let mut rows = Vec::with_capacity(capacity);
            let mut cols = Vec::with_capacity(capacity);
            let mut vals = Vec::with_capacity(capacity);
            for e in 0..mesh.tets.len() {
                let dofs = local_dofs(&map, e);
                let mut local = vec![ZERO; dofs.len() * dofs.len()];
                kernel.compute(e, &mut local).unwrap();
                for &row in dofs {
                    rows.extend(std::iter::repeat_n(row, dofs.len()));
                    cols.extend_from_slice(dofs);
                }
                vals.extend(local);
            }
            let expected = Csr::from_triplets(map.ndof, map.ndof, &rows, &cols, &vals).unwrap();
            let scales: Vec<_> = vals.iter().map(|z| z.norm()).collect();
            let scales = Csr::from_triplets(map.ndof, map.ndof, &rows, &cols, &scales).unwrap();
            assert_eq!(assembled.indptr, expected.indptr);
            assert_eq!(assembled.indices, expected.indices);
            for ((&a, &b), &scale) in assembled.data.iter().zip(&expected.data).zip(&scales.data) {
                // The sum of term magnitudes bounds roundoff even at cancelled entries.
                assert!((a - b).norm() <= 1e-13 * scale, "p={p}: {a} vs {b}");
            }
        }
    })
    .unwrap();
}

#[test]
fn bitwise_identical_across_threads() {
    let (mesh, topo) = par::with_threads(1, || structured([4, 3, 4], [1.0, 0.6, 0.8])).unwrap();
    let family = HCurlFamily::Ned2;
    let map = uniform_dofmap(&mesh, &topo, family, 2);
    let curl_coeff: Vec<_> = (0..mesh.tets.len())
        .map(|e| C64::new(0.7 + e as f64 * 0.003, (e % 7) as f64 * -0.23))
        .collect();
    let mass_coeff: Vec<_> = (0..mesh.tets.len())
        .map(|e| C64::new((e % 11) as f64 * 0.1, 0.4 + e as f64 * 0.007))
        .collect();
    let assemble = |threads| {
        let tables = prepare_tables(&mesh, &map, family, 2, threads);
        let plan = par::with_threads(threads, || color_and_pattern(&map))
            .unwrap()
            .unwrap();
        let kernel = CurlCurlMassKernel {
            mesh: &mesh,
            map: &map,
            tables: &tables,
            curl_coeff: &curl_coeff,
            mass_coeff: &mass_coeff,
        };
        assemble_matrix(&plan, &map, Some(&kernel), &[], &[], threads).unwrap()
    };
    let serial = assemble(1);
    for threads in [2, 4] {
        let parallel = assemble(threads);
        assert_eq!(serial, parallel);
        for (a, b) in serial.data.iter().zip(&parallel.data) {
            assert_eq!(a.re.to_bits(), b.re.to_bits());
            assert_eq!(a.im.to_bits(), b.im.to_bits());
        }
    }
}

#[test]
fn colouring_valid() {
    par::with_threads(1, || {
        let (mesh, topo) = structured([3; 3], [1.0; 3]);
        let map = uniform_dofmap(&mesh, &topo, HCurlFamily::Ned2, 2);
        let plan = color_and_pattern(&map).unwrap();
        let mut elements = BTreeSet::new();
        for color in &plan.colors {
            let mut dofs = BTreeSet::new();
            for &element in color {
                assert!(elements.insert(element));
                for &dof in local_dofs(&map, element as usize) {
                    assert!(dofs.insert(dof), "repeated DOF {dof} in one colour");
                }
            }
        }
        assert_eq!(elements.len(), mesh.tets.len());
        println!("{} element colours", plan.colors.len());
    })
    .unwrap();
}

fn whitney_differences(
    mesh: &TetMesh,
    topo: &Topology,
    map: &DofMap,
    scalar: impl Fn(Point3) -> f64,
) -> Vec<C64> {
    let mut gradient = vec![ZERO; map.ndof];
    for (value, &[a, b]) in gradient.iter_mut().zip(&topo.edges) {
        value.re = scalar(mesh.points[b as usize]) - scalar(mesh.points[a as usize]);
    }
    gradient
}

#[test]
fn gradient_null_space() {
    par::with_threads(1, || {
        let (mesh, topo) = structured([3; 3], [1.0; 3]);
        let family = HCurlFamily::Ned2;
        for p in 1..=2 {
            let map = uniform_dofmap(&mesh, &topo, family, p);
            let tables = prepare_tables(&mesh, &map, family, p, 1);
            let plan = color_and_pattern(&map).unwrap();
            let stiffness = matrix_form(&mesh, &map, &tables, &plan, ONE, ZERO);
            let gradient = whitney_differences(&mesh, &topo, &map, |[x, y, z]| x * y * z);
            let mut residual = vec![ZERO; map.ndof];
            stiffness.matvec(&gradient, &mut residual).unwrap();
            let error = max_norm(&residual);
            let scale = stiffness.max_abs() * max_norm(&gradient);
            assert!(
                error <= 1e-12 * scale,
                "p={p}: residual {error:e} at scale {scale:e}"
            );
        }
    })
    .unwrap();
}

fn pec_free_dofs(topo: &Topology, map: &DofMap) -> Vec<u32> {
    let mut boundary_faces = vec![false; topo.faces.len()];
    let mut boundary_edges = vec![false; topo.edges.len()];
    for &face in &topo.boundary_tri_face {
        boundary_faces[face as usize] = true;
        let [a, b, c] = topo.faces[face as usize];
        for edge in [[a, b], [a, c], [b, c]] {
            boundary_edges[topo.edges.binary_search(&edge).unwrap()] = true;
        }
    }
    map.dof_entity
        .iter()
        .enumerate()
        .filter_map(|(dof, &(kind, entity))| {
            let boundary = match kind {
                0 => boundary_edges[entity as usize],
                1 => boundary_faces[entity as usize],
                2 => false,
                _ => unreachable!("H(curl) has no vertex DOFs"),
            };
            (!boundary).then_some(dof as u32)
        })
        .collect()
}

#[test]
fn cavity_eigenvalues_small() {
    par::with_threads(1, || {
        let (mesh, topo) = structured([2; 3], [1.0; 3]);
        let family = HCurlFamily::Ned2;
        let map = uniform_dofmap(&mesh, &topo, family, 2);
        let tables = prepare_tables(&mesh, &map, family, 2, 1);
        let plan = color_and_pattern(&map).unwrap();
        let free = pec_free_dofs(&topo, &map);
        let dense_free = |curl, mass| {
            matrix_form(&mesh, &map, &tables, &plan, curl, mass)
                .submatrix(&free, &free)
                .unwrap()
                .to_dense()
                .unwrap()
        };
        let stiffness = dense_free(ONE, ZERO);
        let mass = dense_free(ZERO, ONE);
        let values = dense_generalized_eigenvalues(free.len(), &stiffness, &mass).unwrap();
        let first = values
            .into_iter()
            .filter(|z| z.re > 1e-6)
            .min_by(|a, b| a.re.total_cmp(&b.re))
            .unwrap();
        let expected = 2.0 * PI * PI;
        assert!(
            first.im.abs() <= 1e-10 * expected,
            "first eigenvalue {first}"
        );
        assert!(
            (first.re - expected).abs() <= 0.05 * expected,
            "first eigenvalue {first}"
        );
    })
    .unwrap();
}

#[test]
fn tangential_mass_on_unit_square_face() {
    par::with_threads(1, || {
        let (mesh, topo) = structured([2; 3], [1.0; 3]);
        let family = HCurlFamily::Ned2;
        let map = uniform_dofmap(&mesh, &topo, family, 2);
        let plan = color_and_pattern(&map).unwrap();
        let owners = boundary_owners(&topo);
        let zmin: Vec<_> = mesh
            .boundary_label
            .iter()
            .enumerate()
            .filter_map(|(b, &label)| (label == 4).then_some(b as u32))
            .collect();
        let kernel = TangentialMassKernel {
            mesh: &mesh,
            map: &map,
            family,
            coeff: &vec![ONE; mesh.boundary_tris.len()],
            rule_degree: 4,
        };
        let matrix = assemble_matrix(&plan, &map, None, &[(&zmin, &kernel)], &owners, 1).unwrap();
        let field = whitney_differences(&mesh, &topo, &map, |[x, _, _]| x);
        let mut load = vec![ZERO; map.ndof];
        matrix.matvec(&field, &mut load).unwrap();
        let integral: C64 = field.iter().zip(load).map(|(&a, b)| a * b).sum();
        assert!(
            (integral - ONE).norm() <= 1e-13,
            "surface integral {integral}"
        );
        assert_ordered_face_scatter();
    })
    .unwrap();
}

struct ConstantLoad<'a> {
    mesh: &'a TetMesh,
    map: &'a DofMap,
    tables: &'a TableCache,
    field: Point3,
}

impl ElementVectorKernel for ConstantLoad<'_> {
    fn compute(&self, element: usize, local: &mut [C64]) -> Result<()> {
        let aff = affine(self.mesh, element);
        let class = permutation_class(&self.mesh.tets[element])?;
        let table = self.tables.get(&self.map.elem_orders[element], class)?;
        let pullback = std::array::from_fn(|axis| dot(self.field, aff.grad_lambda[axis + 1]));
        for (&weight, values) in table
            .rule
            .weights
            .iter()
            .zip(table.values.chunks(table.ndof))
        {
            for (load, &value) in local.iter_mut().zip(values) {
                load.re += weight * aff.det_j * dot(pullback, value);
            }
        }
        Ok(())
    }
}

#[test]
fn assemble_vector_matches_reference() {
    par::with_threads(1, || {
        let (mesh, topo) = structured([3; 3], [1.0; 3]);
        let family = HCurlFamily::Ned2;
        let p = 2;
        let map = uniform_dofmap(&mesh, &topo, family, p);
        let tables = prepare_tables(&mesh, &map, family, p, 1);
        let field = [0.4, -0.2, 0.7];
        let kernel = ConstantLoad {
            mesh: &mesh,
            map: &map,
            tables: &tables,
            field,
        };
        let actual = assemble_vector(&map, Some(&kernel), &[], &[], 4).unwrap();
        let serial = assemble_vector(&map, Some(&kernel), &[], &[], 1).unwrap();
        for (a, b) in serial.iter().zip(&actual) {
            assert_eq!(a.re.to_bits(), b.re.to_bits());
            assert_eq!(a.im.to_bits(), b.im.to_bits());
        }
        let rule = tet_rule(2 * u32::from(p) + 2).unwrap();
        let mut expected = vec![0.0; map.ndof];
        let mut values = vec![[0.0; 3]; local_dofs(&map, 0).len()];
        let mut curls = values.clone();
        for (element, gids) in mesh.tets.iter().enumerate() {
            let aff = affine(&mesh, element);
            for (&lam, &weight) in rule.points.iter().zip(&rule.weights) {
                hcurl_tet_eval(
                    family,
                    &map.elem_orders[element],
                    gids,
                    &aff,
                    lam,
                    &mut values,
                    &mut curls,
                )
                .unwrap();
                for (&dof, &value) in local_dofs(&map, element).iter().zip(&values) {
                    expected[dof as usize] += weight * aff.det_j * dot(field, value);
                }
            }
        }
        assert_relative(&actual, &expected, 1e-13);
    })
    .unwrap();
}

struct Nonfinite;

impl ElementKernel for Nonfinite {
    fn compute(&self, _: usize, local: &mut [C64]) -> Result<()> {
        local[0].re = f64::NAN;
        Ok(())
    }
}

impl ElementVectorKernel for Nonfinite {
    fn compute(&self, _: usize, local: &mut [C64]) -> Result<()> {
        local[0].im = f64::INFINITY;
        Ok(())
    }
}

struct FirstEntry([f64; 4]);

impl ElementKernel for FirstEntry {
    fn compute(&self, element: usize, local: &mut [C64]) -> Result<()> {
        local[0].re = self.0[element];
        Ok(())
    }
}

impl ElementVectorKernel for FirstEntry {
    fn compute(&self, element: usize, local: &mut [C64]) -> Result<()> {
        ElementKernel::compute(self, element, local)
    }
}

impl FaceKernel for FirstEntry {
    fn compute(&self, boundary_tri: usize, local: &mut [C64]) -> Result<()> {
        ElementKernel::compute(self, boundary_tri, local)
    }
}

impl FaceVectorKernel for FirstEntry {
    fn compute(&self, boundary_tri: usize, local: &mut [C64]) -> Result<()> {
        ElementKernel::compute(self, boundary_tri, local)
    }
}

fn assert_ordered_face_scatter() {
    let (mesh, topo) = single_tet(REFERENCE_VERTICES, [0, 1, 2, 3]);
    let map = uniform_dofmap(&mesh, &topo, HCurlFamily::Ned2, 0);
    let plan = color_and_pattern(&map).unwrap();
    let owners = boundary_owners(&topo);
    let volume = FirstEntry([1.0, 0.0, 0.0, 0.0]);
    let face = FirstEntry([1.0, -1e20, 1e20, 1.0]);
    let first = [2, 1, 0];
    let second = [3];
    // The large terms erase the volume sum. Changing the face order changes the result.
    let matrix = assemble_matrix(
        &plan,
        &map,
        Some(&volume),
        &[(&first, &face), (&second, &face)],
        &owners,
        1,
    )
    .unwrap();
    let vector = assemble_vector(
        &map,
        Some(&volume),
        &[(&first, &face), (&second, &face)],
        &owners,
        1,
    )
    .unwrap();
    let dof = local_dofs(&map, 0)[0] as usize;
    let expected = C64::new(2.0, 0.0);
    assert_eq!(matrix.get(dof, dof), expected);
    assert_eq!(
        matrix.data.iter().filter(|&&value| value != ZERO).count(),
        1
    );
    assert_eq!(vector[dof], expected);
    assert_eq!(vector.iter().filter(|&&value| value != ZERO).count(), 1);
}

#[test]
fn refusals() {
    par::with_threads(1, || {
        let (mesh, topo) = single_tet(REFERENCE_VERTICES, [0, 1, 2, 3]);
        let mut map = uniform_dofmap(&mesh, &topo, HCurlFamily::Ned2, 0);
        let mut plan = color_and_pattern(&map).unwrap();
        let owners = boundary_owners(&topo);
        let nonfinite_face = FirstEntry([f64::NEG_INFINITY; 4]);
        assert!(matches!(
            assemble_matrix(&plan, &map, None, &[], &[], 0),
            Err(FemError::Invalid(_))
        ));
        assert!(matches!(
            assemble_vector(&map, None, &[], &[], 0),
            Err(FemError::Invalid(_))
        ));
        assert!(matches!(
            assemble_matrix(&plan, &map, Some(&Nonfinite), &[], &[], 1),
            Err(FemError::Numerical(_))
        ));
        assert!(matches!(
            assemble_vector(&map, Some(&Nonfinite), &[], &[], 1),
            Err(FemError::Numerical(_))
        ));
        assert!(matches!(
            assemble_matrix(&plan, &map, None, &[(&[0], &nonfinite_face)], &owners, 1),
            Err(FemError::Numerical(_))
        ));
        assert!(matches!(
            assemble_vector(&map, None, &[(&[0], &nonfinite_face)], &owners, 1),
            Err(FemError::Numerical(_))
        ));
        assert!(matches!(
            assemble_vector(&map, None, &[(&[0], &nonfinite_face)], &[], 1),
            Err(FemError::Invalid(_))
        ));
        assert!(matches!(
            assemble_matrix(&plan, &map, None, &[(&[0], &nonfinite_face)], &[9], 1),
            Err(FemError::Invalid(_))
        ));
        assert!(matches!(
            permutation_class(&[0, 1, 1, 3]),
            Err(FemError::Invalid(_))
        ));
        plan.positions.swap(0, 1);
        assert!(matches!(
            assemble_matrix(&plan, &map, None, &[], &[], 1),
            Err(FemError::Invalid(_))
        ));
        plan.positions.swap(0, 1);
        plan.colors[0].push(0);
        assert!(matches!(
            assemble_matrix(&plan, &map, None, &[], &[], 1),
            Err(FemError::Invalid(_))
        ));
        plan.colors[0].pop();
        map.elem_dofs[1] = map.elem_dofs[0];
        assert!(matches!(color_and_pattern(&map), Err(FemError::Invalid(_))));
        assert!(matches!(
            assemble_matrix(&plan, &map, None, &[], &[], 1),
            Err(FemError::Invalid(_))
        ));
        assert!(matches!(
            assemble_vector(&map, None, &[], &[], 1),
            Err(FemError::Invalid(_))
        ));
    })
    .unwrap();
}

#[test]
#[ignore]
fn bench_assembly_2x() {
    par::with_threads(1, || {
        let (mesh, topo) = structured([8; 3], [1.0; 3]);
        let family = HCurlFamily::Ned2;
        let map = uniform_dofmap(&mesh, &topo, family, 2);
        let curl_coeff = vec![ONE; mesh.tets.len()];
        let mass_coeff = vec![ONE; mesh.tets.len()];
        for threads in [1, 4] {
            par::with_threads(threads, || {
                let start = Instant::now();
                let tables = prepare_tables(&mesh, &map, family, 2, threads);
                let table_seconds = start.elapsed().as_secs_f64();
                let symbolic_start = Instant::now();
                let plan = color_and_pattern(&map).unwrap();
                let symbolic_seconds = symbolic_start.elapsed().as_secs_f64();
                let kernel = CurlCurlMassKernel {
                    mesh: &mesh,
                    map: &map,
                    tables: &tables,
                    curl_coeff: &curl_coeff,
                    mass_coeff: &mass_coeff,
                };
                let numeric_start = Instant::now();
                let matrix =
                    assemble_matrix(&plan, &map, Some(&kernel), &[], &[], threads).unwrap();
                let numeric_seconds = numeric_start.elapsed().as_secs_f64();
                println!(
                    "8 cells per axis, order 2, {threads} threads: {} DOFs, {} nnz, {} colours; \
                     tables {table_seconds:.6} s, symbolic {symbolic_seconds:.6} s, \
                     numeric {numeric_seconds:.6} s, total {:.6} s",
                    map.ndof,
                    matrix.nnz(),
                    plan.colors.len(),
                    start.elapsed().as_secs_f64(),
                );
            })
            .unwrap();
        }
    })
    .unwrap();
}
