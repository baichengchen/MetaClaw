//! Original-equation oracles for static condensation.

use metaclaw_fem::fem::hcurl_tet::{hcurl_tet_eval, hcurl_tet_layout};
use metaclaw_fem::fem::quadrature::tet_rule;
use metaclaw_fem::fem::{DofMap, Entity, HCurlFamily, Rule3, TetAffine, TetOrders};
use metaclaw_fem::mesh::structured::{StructuredSpec, structured_tet_mesh};
use metaclaw_fem::mesh::topology::build_topology;
use metaclaw_fem::mesh::{TetMesh, Topology};
use metaclaw_fem::solve::LinearSolver;
use metaclaw_fem::solve::condense::{condense, condense_rhs, original_residual, reconstruct};
use metaclaw_fem::solve::dense::DenseLu;
use metaclaw_fem::sparse::{Csr, ops::norm2, pattern::element_pattern};
use metaclaw_fem::{C64, FemError, par};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::time::Instant;

const FAMILY: HCurlFamily = HCurlFamily::Ned2;
const K2: f64 = 3.7;
const ORACLE_TOL: f64 = 1e-10;

fn mesh(cells: [usize; 3], lengths: [f64; 3]) -> TetMesh {
    let [x, y, z] = std::array::from_fn(|d| {
        (0..=cells[d])
            .map(|i| i as f64 * lengths[d] / cells[d] as f64)
            .collect()
    });
    structured_tet_mesh(&StructuredSpec {
        x,
        y,
        z,
        background_region: 0,
        boxes: vec![],
        region_names: vec!["box".into()],
        void_regions: vec![],
        outer_names: std::array::from_fn(|i| format!("side {i}")),
    })
    .unwrap()
}

fn append_entity(map: &mut DofMap, kind: u8, entity: usize, orders: &[u8], free: bool) -> usize {
    let start = map.ndof;
    for &order in orders {
        map.dof_entity.push((kind, entity as u32));
        map.dof_order.push(order);
        map.free.push(free);
        map.ndof += 1;
    }
    start
}

fn uniform_map(mesh: &TetMesh, topology: &Topology, p: u8) -> DofMap {
    let orders = TetOrders::uniform(p);
    let layout = hcurl_tet_layout(FAMILY, &orders).unwrap();
    let entity_orders = |entity| {
        layout
            .iter()
            .filter(|dof| dof.entity == entity)
            .map(|dof| dof.order)
            .collect::<Vec<_>>()
    };
    let higher_edge_orders = &entity_orders(Entity::Edge(0))[1..];
    let face_orders = entity_orders(Entity::Face(0));
    let cell_orders = entity_orders(Entity::Cell);
    let mut map = DofMap {
        elem_ptr: vec![0],
        elem_orders: vec![orders; mesh.tets.len()],
        ..DofMap::default()
    };

    let boundary_faces: HashSet<_> = topology.boundary_tri_face.iter().copied().collect();
    let mut boundary_edges = HashSet::new();
    for &f in &boundary_faces {
        let [a, b, c] = topology.faces[f as usize];
        boundary_edges.extend([[a, b], [a, c], [b, c]]);
    }
    let edge_free: Vec<_> = topology
        .edges
        .iter()
        .map(|edge| !boundary_edges.contains(edge))
        .collect();
    for (e, &free) in edge_free.iter().enumerate() {
        append_entity(&mut map, 0, e, &[0], free);
    }
    let higher_edges: Vec<_> = edge_free
        .iter()
        .enumerate()
        .map(|(e, &free)| append_entity(&mut map, 0, e, higher_edge_orders, free))
        .collect();
    let faces: Vec<_> = (0..topology.faces.len())
        .map(|f| {
            append_entity(
                &mut map,
                1,
                f,
                &face_orders,
                !boundary_faces.contains(&(f as u32)),
            )
        })
        .collect();
    for tet in 0..mesh.tets.len() {
        let cells = append_entity(&mut map, 2, tet, &cell_orders, true);
        for dof in &layout {
            let i = usize::from(dof.index);
            let global = match dof.entity {
                Entity::Edge(e) => {
                    let edge = topology.tet_edges[tet][usize::from(e)] as usize;
                    if i == 0 {
                        edge
                    } else {
                        higher_edges[edge] + i - 1
                    }
                }
                Entity::Face(f) => faces[topology.tet_faces[tet][usize::from(f)] as usize] + i,
                Entity::Cell => cells + i,
                Entity::Vertex(_) => unreachable!(),
            };
            map.elem_dofs.push(global as u32);
        }
        map.elem_ptr.push(map.elem_dofs.len());
    }
    map
}

fn restrict_pec(full: &DofMap) -> (DofMap, Vec<Vec<usize>>) {
    let mut map = DofMap {
        elem_ptr: vec![0],
        elem_orders: full.elem_orders.clone(),
        ..DofMap::default()
    };
    let global: Vec<_> = full
        .free
        .iter()
        .enumerate()
        .map(|(d, &free)| {
            free.then(|| {
                let (kind, entity) = full.dof_entity[d];
                append_entity(&mut map, kind, entity as usize, &[full.dof_order[d]], true) as u32
            })
        })
        .collect();
    let mut locals = Vec::new();
    for pair in full.elem_ptr.windows(2) {
        let mut positions = Vec::new();
        for (i, &d) in full.elem_dofs[pair[0]..pair[1]].iter().enumerate() {
            if let Some(d) = global[d as usize] {
                positions.push(i);
                map.elem_dofs.push(d);
            }
        }
        map.elem_ptr.push(map.elem_dofs.len());
        locals.push(positions);
    }
    (map, locals)
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn local_matrix(
    gids: [u32; 4],
    affine: &TetAffine,
    orders: &TetOrders,
    rule: &Rule3,
    n: usize,
    local: &[usize],
    lossy: bool,
) -> Vec<C64> {
    let mut v = vec![[0.0; 3]; n];
    let mut curl = v.clone();
    let mut k = vec![0.0; local.len() * local.len()];
    let mut m = k.clone();
    for (&point, &weight) in rule.points.iter().zip(&rule.weights) {
        hcurl_tet_eval(FAMILY, orders, &gids, affine, point, &mut v, &mut curl).unwrap();
        let weight = weight * affine.det_j;
        for (i, &r) in local.iter().enumerate() {
            for (j, &c) in local[..=i].iter().enumerate() {
                let p = i * local.len() + j;
                k[p] += weight * dot3(curl[r], curl[c]);
                m[p] += weight * dot3(v[r], v[c]);
            }
        }
    }
    let eps = if lossy { C64::new(4.0, -0.4) } else { C64::ONE };
    let mut matrix = vec![C64::ZERO; k.len()];
    for i in 0..local.len() {
        for j in 0..=i {
            let p = i * local.len() + j;
            let entry = C64::from(k[p]) - (K2 * m[p]) * eps;
            matrix[p] = entry;
            matrix[j * local.len() + i] = entry;
        }
    }
    matrix
}

fn assemble(mesh: &TetMesh, p: u8, shift: C64) -> (Csr<C64>, DofMap) {
    let full = uniform_map(mesh, &build_topology(mesh).unwrap(), p);
    let (map, locals) = restrict_pec(&full);
    let rule = tet_rule(2 * u32::from(p)).unwrap();
    let mut rows = Vec::new();
    let mut columns = Vec::new();
    let mut values = Vec::new();
    for (tet, (gids, local)) in mesh.tets.iter().zip(locals).enumerate() {
        let affine = TetAffine::new(gids.map(|g| mesh.points[g as usize])).unwrap();
        let dofs = &map.elem_dofs[map.elem_ptr[tet]..map.elem_ptr[tet + 1]];
        values.extend(local_matrix(
            *gids,
            &affine,
            &map.elem_orders[tet],
            &rule,
            full.elem_ptr[tet + 1] - full.elem_ptr[tet],
            &local,
            tet % 2 == 0,
        ));
        for &r in dofs {
            rows.extend(std::iter::repeat_n(r, dofs.len()));
            columns.extend_from_slice(dofs);
        }
    }
    if shift != C64::ZERO {
        for (d, &(kind, _)) in map.dof_entity.iter().enumerate() {
            if kind == 1 {
                rows.push(d as u32);
                columns.push(d as u32);
                values.push(shift);
            }
        }
    }
    (
        Csr::from_triplets(map.ndof, map.ndof, &rows, &columns, &values).unwrap(),
        map,
    )
}

fn unit_order3() -> &'static (Csr<C64>, DofMap) {
    static FIXTURE: OnceLock<(Csr<C64>, DofMap)> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        par::with_threads(1, || {
            assemble(&mesh([2, 2, 2], [1.0; 3]), 3, C64::new(0.0, 0.03))
        })
        .unwrap()
    })
}

fn random_vector(len: usize, mut state: u64) -> Vec<C64> {
    let mut next = || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)) - 0.5
    };
    (0..len).map(|_| C64::new(next(), next())).collect()
}

fn dense_solve(a: &Csr<C64>, b: &[C64]) -> Vec<C64> {
    assert!(a.nrows <= 3000);
    let mut x = vec![C64::ZERO; b.len()];
    DenseLu::new(a.nrows, &a.to_dense().unwrap())
        .unwrap()
        .solve(b, &mut x)
        .unwrap();
    x
}

fn relative_difference(a: &[C64], b: &[C64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let difference: Vec<_> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    norm2(&difference) / norm2(b)
}

fn assert_same_bits(a: &[C64], b: &[C64]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(
            (a.re.to_bits(), a.im.to_bits()),
            (b.re.to_bits(), b.im.to_bits())
        );
    }
}

#[test]
fn condensed_solution_equals_direct_order3() {
    par::with_threads(4, || {
        let check = |a: &Csr<C64>, map: &DofMap| {
            let b = random_vector(a.nrows, 30);
            let c = condense(a, map, 4).unwrap();
            let b_kept = condense_rhs(&c, &b, 4).unwrap();
            let x_kept = dense_solve(&c.schur, &b_kept);
            let x = reconstruct(&c, &b, &x_kept, 4).unwrap();
            let expected = dense_solve(a, &b);
            let difference = relative_difference(&x, &expected);
            let residual = original_residual(a, &x, &b).unwrap();
            assert!(
                difference <= ORACLE_TOL,
                "relative L2 difference {difference:e}"
            );
            assert!(residual <= ORACLE_TOL, "original residual {residual:e}");
            assert!(matches!(
                original_residual(&c.schur, &x, &b),
                Err(FemError::Invalid(_))
            ));
        };
        let (a, map) = unit_order3();
        check(a, map);
        let (a4, map4) = assemble(&mesh([1, 1, 1], [1.0; 3]), 4, C64::ZERO);
        check(&a4, &map4);
    })
    .unwrap();
}

#[test]
fn order2_has_no_cell_dofs() {
    par::with_threads(1, || {
        let mesh = mesh([3, 2, 2], [1.0; 3]);
        for p in 0..=2 {
            let (mut a, map) = assemble(&mesh, p, C64::ZERO);
            a.data[0].im = -0.0;
            let c = condense(&a, &map, 1).unwrap();
            assert_eq!(c.kept, (0..a.nrows as u32).collect::<Vec<_>>());
            assert_eq!(c.retained_bytes(), 0);
            assert_eq!(c.schur, a);
            assert_same_bits(&c.schur.data, &a.data);
            let b = random_vector(a.nrows, 20);
            let x = random_vector(a.nrows, 21);
            assert_same_bits(&condense_rhs(&c, &b, 1).unwrap(), &b);
            assert_same_bits(&reconstruct(&c, &b, &x, 1).unwrap(), &x);
        }
    })
    .unwrap();
}

#[test]
fn schur_pattern_is_restriction() {
    let (a, map) = unit_order3();
    let c = condense(a, map, 2).unwrap();
    let kept: Vec<_> = map
        .dof_entity
        .iter()
        .enumerate()
        .filter_map(|(d, &(kind, _))| (kind != 2).then_some(d as u32))
        .collect();
    assert_eq!(c.kept, kept);
    assert!(c.retained_bytes() > 0);
    let ak = a.submatrix(&kept, &kept).unwrap();
    assert_eq!(c.schur.indptr, ak.indptr);
    assert_eq!(c.schur.indices, ak.indices);
    assert_ne!(c.schur.data, ak.data);
}

#[test]
fn bitwise_identical_across_threads() {
    let (a, map) = par::with_threads(1, || {
        assemble(&mesh([3, 2, 3], [1.0, 0.6, 0.8]), 3, C64::new(0.0, 0.03))
    })
    .unwrap();
    let expected = random_vector(a.nrows, 40);
    let mut b = vec![C64::ZERO; a.nrows];
    par::with_threads(1, || a.matvec(&expected, &mut b))
        .unwrap()
        .unwrap();
    let baseline = condense(&a, &map, 1).unwrap();
    let x_kept: Vec<_> = baseline
        .kept
        .iter()
        .map(|&d| expected[d as usize])
        .collect();
    let reduced = condense_rhs(&baseline, &b, 1).unwrap();
    let x = reconstruct(&baseline, &b, &x_kept, 1).unwrap();
    assert!(relative_difference(&x, &expected) <= ORACLE_TOL);
    assert!(original_residual(&a, &x, &b).unwrap() <= ORACLE_TOL);
    let mut schur_action = vec![C64::ZERO; reduced.len()];
    baseline.schur.matvec(&x_kept, &mut schur_action).unwrap();
    assert!(relative_difference(&schur_action, &reduced) <= ORACLE_TOL);
    for threads in [2, 4] {
        let c = condense(&a, &map, threads).unwrap();
        assert_eq!(baseline.kept, c.kept);
        assert_eq!(baseline.schur.indptr, c.schur.indptr);
        assert_eq!(baseline.schur.indices, c.schur.indices);
        assert_same_bits(&baseline.schur.data, &c.schur.data);
        assert_same_bits(&reduced, &condense_rhs(&c, &b, threads).unwrap());
        assert_same_bits(&x, &reconstruct(&c, &b, &x_kept, threads).unwrap());
    }
}

#[test]
fn rhs_and_reconstruct_linear() {
    let (a, map) = unit_order3();
    let c = condense(a, map, 2).unwrap();
    let b1 = random_vector(a.nrows, 50);
    let b2 = random_vector(a.nrows, 51);
    let x1 = random_vector(c.kept.len(), 52);
    let x2 = random_vector(c.kept.len(), 53);
    let combine = |u: &[C64], v: &[C64]| -> Vec<C64> {
        u.iter()
            .zip(v)
            .map(|(&u, &v)| C64::new(1.0, 0.5) * u + C64::new(-0.25, 0.75) * v)
            .collect()
    };
    let b = combine(&b1, &b2);
    let r1 = condense_rhs(&c, &b1, 2).unwrap();
    let r2 = condense_rhs(&c, &b2, 2).unwrap();
    assert!(relative_difference(&condense_rhs(&c, &b, 2).unwrap(), &combine(&r1, &r2)) < 1e-13);
    let y1 = reconstruct(&c, &b1, &x1, 2).unwrap();
    let y2 = reconstruct(&c, &b2, &x2, 2).unwrap();
    let y = reconstruct(&c, &b, &combine(&x1, &x2), 2).unwrap();
    assert!(relative_difference(&y, &combine(&y1, &y2)) < 1e-13);
    assert!(matches!(
        condense_rhs(&c, &b[1..], 2),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        reconstruct(&c, &b, &x1[1..], 2),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(condense_rhs(&c, &b, 0), Err(FemError::Invalid(_))));
    assert!(matches!(
        original_residual(a, &y, &vec![C64::ZERO; a.nrows]),
        Err(FemError::Refused(_))
    ));
    let mut b_nonfinite = b;
    b_nonfinite[0].im = f64::NAN;
    assert!(matches!(
        condense_rhs(&c, &b_nonfinite, 2),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn refuses_outside_coupling() {
    let (a, map) = unit_order3();
    let i = map.dof_entity.iter().position(|&e| e == (2, 0)).unwrap() as u32;
    let tet0 = &map.elem_dofs[..map.elem_ptr[1]];
    let j = map
        .dof_entity
        .iter()
        .enumerate()
        .find(|&(d, &(kind, _))| kind != 2 && !tet0.contains(&(d as u32)))
        .unwrap()
        .0 as u32;
    for (row, col) in [(i, j), (j, i)] {
        let mut modified = a.clone();
        let r = row as usize;
        let start = modified.indptr[r];
        let end = modified.indptr[r + 1];
        let offset = start
            + modified.indices[start..end]
                .binary_search(&col)
                .unwrap_err();
        modified.indices.insert(offset, col);
        modified.data.insert(offset, C64::ONE);
        for end in &mut modified.indptr[r + 1..] {
            *end += 1;
        }
        assert!(
            matches!(condense(&modified, map, 2), Err(FemError::Invalid(message))
            if message == "cell DOF couples outside its element")
        );
        modified.data[offset] = C64::ZERO;
        assert!(condense(&modified, map, 2).is_ok());
    }
}

#[test]
fn refuses_singular_cell_block() {
    let (a, map) = unit_order3();
    let mut singular = a.clone();
    for (i, &entity) in map.dof_entity.iter().enumerate() {
        if entity == (2, 0) {
            for p in singular.indptr[i]..singular.indptr[i + 1] {
                if map.dof_entity[singular.indices[p] as usize] == entity {
                    singular.data[p] = C64::ZERO;
                }
            }
        }
    }
    assert!(
        matches!(condense(&singular, map, 2), Err(FemError::Numerical(message))
        if message == "singular cell block at tet 0")
    );
}

#[cfg(feature = "harp-lu")]
#[test]
fn harp_lu_path() {
    use metaclaw_fem::solve::SolverFactory;
    use metaclaw_fem::solve::direct::{HarpLuFactory, solve_verified};

    par::with_threads(4, || {
        let (a, map) = assemble(&mesh([3; 3], [1.0; 3]), 3, C64::new(0.0, 0.03));
        let c = condense(&a, &map, 4).unwrap();
        let b = random_vector(a.nrows, 80);
        let reduced = condense_rhs(&c, &b, 4).unwrap();
        let factor = HarpLuFactory::default().factor(&c.schur).unwrap();
        let (x_kept, verified) = solve_verified(&c.schur, &reduced, &*factor, 4, 1e-12).unwrap();
        assert!(verified.relative_residual <= 1e-12);
        let x = reconstruct(&c, &b, &x_kept, 4).unwrap();
        let residual = original_residual(&a, &x, &b).unwrap();
        assert!(residual <= ORACLE_TOL, "original residual {residual:e}");
    })
    .unwrap();
}

#[test]
#[ignore = "large structured-mesh timing"]
fn bench_condense() {
    let (a, map) = par::with_threads(4, benchmark_equation).unwrap();
    let b = random_vector(a.nrows, 90);
    let start = Instant::now();
    let c = condense(&a, &map, 4).unwrap();
    let factor_seconds = start.elapsed().as_secs_f64();
    let x_kept = random_vector(c.kept.len(), 91);
    let start = Instant::now();
    let reduced = condense_rhs(&c, &b, 4).unwrap();
    let rhs_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let x = reconstruct(&c, &b, &x_kept, 4).unwrap();
    let reconstruct_seconds = start.elapsed().as_secs_f64();
    assert_eq!(reduced.len(), c.kept.len());
    assert_eq!(x.len(), a.nrows);
    println!(
        "condense {factor_seconds:.3}s, RHS {rhs_seconds:.3}s, reconstruct {reconstruct_seconds:.3}s, kept/total {}/{} ({:.3})",
        c.kept.len(),
        a.nrows,
        c.kept.len() as f64 / a.nrows as f64
    );
}

fn benchmark_equation() -> (Csr<C64>, DofMap) {
    let mesh = mesh([12, 11, 10], [12.0, 11.0, 10.0]);
    let orders = TetOrders::uniform(3);
    let full = uniform_map(&mesh, &build_topology(&mesh).unwrap(), 3);
    let (map, local_positions) = restrict_pec(&full);
    let rule = tet_rule(6).unwrap();
    let n = hcurl_tet_layout(FAMILY, &orders).unwrap().len();
    let locals: Vec<_> = (0..n).collect();
    let pattern = element_pattern(map.ndof, &map.elem_ptr, &map.elem_dofs).unwrap();
    let mut a = Csr {
        nrows: map.ndof,
        ncols: map.ndof,
        data: vec![C64::ZERO; pattern.nnz()],
        indptr: pattern.indptr,
        indices: pattern.indices,
    };
    let mut cache = HashMap::new();
    for (tet, &gids) in mesh.tets.iter().enumerate() {
        let points = gids.map(|g| mesh.points[g as usize]);
        // With integer-spaced cells, translations share exactly the same affine gradients.
        let shape = points
            .map(|point| std::array::from_fn::<_, 3, _>(|d| (point[d] - points[0][d]) as i32));
        let orientation = gids.map(|g| gids.iter().filter(|&&other| other < g).count() as u32);
        let lossy = tet % 2 == 0;
        let local = cache.entry((shape, orientation, lossy)).or_insert_with(|| {
            let affine = TetAffine::new(shape.map(|point| point.map(f64::from))).unwrap();
            local_matrix(orientation, &affine, &orders, &rule, n, &locals, lossy)
        });
        let dofs = &map.elem_dofs[map.elem_ptr[tet]..map.elem_ptr[tet + 1]];
        let positions = &local_positions[tet];
        for (&r, &i) in dofs.iter().zip(positions) {
            let [start, end] = [a.indptr[r as usize], a.indptr[r as usize + 1]];
            for (&c, &j) in dofs.iter().zip(positions) {
                let offset = a.indices[start..end].binary_search(&c).unwrap();
                a.data[start + offset] += local[i * n + j];
            }
        }
    }
    (a, map)
}
