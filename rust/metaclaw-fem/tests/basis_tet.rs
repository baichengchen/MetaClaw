use std::{hint::black_box, time::Instant};

use metaclaw_fem::fem::h1_tet::{MAX_H1_ORDER, h1_tet_eval, h1_tet_layout, h1_tet_ndof};
use metaclaw_fem::fem::hcurl_tet::{
    MAX_HCURL_ORDER, hcurl_tet_eval, hcurl_tet_layout, hcurl_tet_ndof,
};
use metaclaw_fem::fem::{DofKind, Entity, HCurlFamily, LocalDof, TetAffine, TetOrders};
use metaclaw_fem::mesh::{TET_EDGES, TET_FACES};
use metaclaw_fem::{FemError, Point3};
use nalgebra::DMatrix;

const FAMILIES: [HCurlFamily; 2] = [HCurlFamily::Ned2, HCurlFamily::Ned1];
const VARIABLE: [TetOrders; 4] = [
    TetOrders {
        edge: [2, 1, 1, 0, 1, 2],
        face: [2, 1, 1, 0],
        cell: 1,
    },
    TetOrders {
        edge: [0, 5, 3, 1, 4, 2],
        face: [5, 0, 3, 2],
        cell: 5,
    },
    TetOrders {
        edge: [1, 2, 5, 3, 1, 2],
        face: [0, 4, 1, 5],
        cell: 3,
    },
    TetOrders {
        edge: [5, 4, 4, 2, 2, 3],
        face: [3, 2, 4, 0],
        cell: 4,
    },
];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        ((self.next() >> 12) as f64 + 0.5) / (1_u64 << 52) as f64
    }

    fn point(&mut self) -> Point3 {
        std::array::from_fn(|_| self.unit())
    }

    fn barycentric<const N: usize>(&mut self) -> [f64; N] {
        let weights: [f64; N] = std::array::from_fn(|_| -self.unit().ln());
        let sum = weights.iter().sum::<f64>();
        weights.map(|w| w / sum)
    }

    fn gids<const N: usize>(&mut self) -> [u32; N] {
        let mut ids = [0; N];
        for i in 0..N {
            loop {
                let id = self.next() as u32;
                if !ids[..i].contains(&id) {
                    ids[i] = id;
                    break;
                }
            }
        }
        ids
    }

    fn permutation(&mut self) -> [usize; 4] {
        let mut permutation = [0, 1, 2, 3];
        for i in (1..4).rev() {
            permutation.swap(i, self.next() as usize % (i + 1));
        }
        permutation
    }
}

struct Tet {
    aff: TetAffine,
    gids: [u32; 4],
}

fn dot(a: Point3, b: Point3) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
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

fn norm(a: Point3) -> f64 {
    dot(a, a).sqrt()
}

fn det([a, b, c, d]: [Point3; 4]) -> f64 {
    dot(cross(sub(b, a), sub(c, a)), sub(d, a))
}

fn positive_tet(mut vertices: [Point3; 4], mut gids: [u32; 4]) -> Tet {
    if det(vertices) < 0.0 {
        vertices.swap(0, 1);
        gids.swap(0, 1);
    }
    let aff = TetAffine::new(vertices).unwrap();
    assert!(aff.volume > 1e-3);
    Tet { aff, gids }
}

fn random_tet(rng: &mut SplitMix64) -> Tet {
    loop {
        let vertices = std::array::from_fn(|_| rng.point());
        if det(vertices).abs() > 6e-3 {
            return positive_tet(vertices, rng.gids());
        }
    }
}

fn h1(tet: &Tet, o: &TetOrders, lam: [f64; 4]) -> (Vec<f64>, Vec<Point3>) {
    let n = h1_tet_ndof(o).unwrap();
    let (mut values, mut grads) = (vec![f64::NAN; n], vec![[f64::NAN; 3]; n]);
    h1_tet_eval(o, &tet.gids, &tet.aff, lam, &mut values, &mut grads).unwrap();
    (values, grads)
}

fn hcurl(
    family: HCurlFamily,
    tet: &Tet,
    o: &TetOrders,
    lam: [f64; 4],
) -> (Vec<Point3>, Vec<Point3>) {
    let n = hcurl_tet_ndof(family, o).unwrap();
    let (mut values, mut curls) = (vec![[f64::NAN; 3]; n], vec![[f64::NAN; 3]; n]);
    hcurl_tet_eval(family, o, &tet.gids, &tet.aff, lam, &mut values, &mut curls).unwrap();
    (values, curls)
}

fn hcurl_scales(
    family: HCurlFamily,
    tet: &Tet,
    o: &TetOrders,
    rng: &mut SplitMix64,
) -> (Vec<f64>, Vec<f64>) {
    let n = hcurl_tet_ndof(family, o).unwrap();
    let (mut value_scale, mut curl_scale) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    for _ in 0..20 {
        let (values, curls) = hcurl(family, tet, o, rng.barycentric());
        for mode in 0..n {
            value_scale[mode] = value_scale[mode].max(norm(values[mode]));
            curl_scale[mode] = curl_scale[mode].max(norm(curls[mode]));
        }
    }
    (value_scale, curl_scale)
}

fn orders_for(family: HCurlFamily, mut orders: TetOrders) -> TetOrders {
    if matches!(family, HCurlFamily::Ned1) {
        orders.edge = orders.edge.map(|p| p.max(1));
    }
    orders
}

fn per_entity(family: HCurlFamily, entity: Entity, p: u8) -> usize {
    let p = usize::from(p);
    match (family, entity) {
        (HCurlFamily::Ned2, Entity::Edge(_)) => p + 1,
        (HCurlFamily::Ned2, Entity::Face(_)) => (p * p).saturating_sub(1),
        (HCurlFamily::Ned2, Entity::Cell) => {
            p.saturating_sub(2) * p.saturating_sub(1) * (p + 1) / 2
        }
        (HCurlFamily::Ned1, Entity::Edge(_)) => p,
        (HCurlFamily::Ned1, Entity::Face(_)) => p * p.saturating_sub(1),
        (HCurlFamily::Ned1, Entity::Cell) => p * p.saturating_sub(1) * p.saturating_sub(2) / 2,
        (_, Entity::Vertex(_)) => 0,
    }
}

fn entity_orders(o: &TetOrders) -> impl Iterator<Item = (Entity, u8)> + '_ {
    o.edge
        .iter()
        .enumerate()
        .map(|(i, &p)| (Entity::Edge(i as u8), p))
        .chain(
            o.face
                .iter()
                .enumerate()
                .map(|(i, &p)| (Entity::Face(i as u8), p)),
        )
        .chain([(Entity::Cell, o.cell)])
}

#[test]
fn ned2_dimensions() {
    for (p, n) in [6, 12, 30, 60, 105, 168].into_iter().enumerate() {
        let o = TetOrders::uniform(p as u8);
        assert_eq!(hcurl_tet_ndof(HCurlFamily::Ned2, &o).unwrap(), n);
        assert_eq!(hcurl_tet_layout(HCurlFamily::Ned2, &o).unwrap().len(), n);
    }
}

#[test]
fn ned1_dimensions() {
    for (p, n) in (1..).zip([6, 20, 45, 84, 140]) {
        let o = TetOrders::uniform(p);
        assert_eq!(hcurl_tet_ndof(HCurlFamily::Ned1, &o).unwrap(), n);
        assert_eq!(hcurl_tet_layout(HCurlFamily::Ned1, &o).unwrap().len(), n);
    }
}

#[test]
fn h1_dimensions() {
    for q in 1..=MAX_H1_ORDER {
        let o = TetOrders::uniform(q);
        let q = usize::from(q);
        let n = (q + 1) * (q + 2) * (q + 3) / 6;
        assert_eq!(h1_tet_ndof(&o).unwrap(), n);
        let layout = h1_tet_layout(&o).unwrap();
        assert_eq!(layout.len(), n);
        for (i, dof) in layout[..4].iter().enumerate() {
            assert_eq!(dof.entity, Entity::Vertex(i as u8));
            assert_eq!(dof.kind, DofKind::Vertex);
            assert_eq!((dof.index, dof.order, dof.i, dof.j, dof.k), (0, 1, 0, 0, 0));
        }
    }
}

#[test]
fn per_entity_counts() {
    for family in FAMILIES {
        let first = u8::from(matches!(family, HCurlFamily::Ned1));
        for p in first..=MAX_HCURL_ORDER {
            let o = TetOrders::uniform(p);
            let layout = hcurl_tet_layout(family, &o).unwrap();
            let mut start = 0;
            for (entity, p) in entity_orders(&o) {
                let end = start + per_entity(family, entity, p);
                for (i, dof) in layout[start..end].iter().enumerate() {
                    assert_eq!(dof.entity, entity);
                    assert_eq!(usize::from(dof.index), i);
                }
                start = end;
            }
            assert_eq!(start, layout.len());
        }
    }
}

#[test]
fn variable_order_dimensions() {
    for o in VARIABLE {
        let edges = o
            .edge
            .iter()
            .map(|&q| usize::from(q.saturating_sub(1)))
            .sum::<usize>();
        let faces = o
            .face
            .iter()
            .map(|&q| usize::from(q.saturating_sub(1)) * usize::from(q.saturating_sub(2)) / 2)
            .sum::<usize>();
        let q = usize::from(o.cell);
        let cell = q.saturating_sub(1) * q.saturating_sub(2) * q.saturating_sub(3) / 6;
        assert_eq!(h1_tet_ndof(&o).unwrap(), 4 + edges + faces + cell);
        assert_eq!(h1_tet_layout(&o).unwrap().len(), 4 + edges + faces + cell);
        for family in FAMILIES {
            let o = orders_for(
                family,
                TetOrders {
                    edge: o.edge,
                    face: o.face,
                    cell: o.cell,
                },
            );
            let layout = hcurl_tet_layout(family, &o).unwrap();
            let mut total = 0;
            for (entity, p) in entity_orders(&o) {
                let expected = per_entity(family, entity, p);
                assert_eq!(
                    layout.iter().filter(|dof| dof.entity == entity).count(),
                    expected
                );
                total += expected;
            }
            assert_eq!(hcurl_tet_ndof(family, &o).unwrap(), total);
            assert_eq!(layout.len(), total);
        }
    }
}

fn exponents(n: u8) -> Vec<[i32; 3]> {
    let mut powers = Vec::new();
    for degree in 0..=i32::from(n) {
        for i in 0..=degree {
            for j in 0..=degree - i {
                powers.push([i, j, degree - i - j]);
            }
        }
    }
    powers
}

fn monomial([x, y, z]: Point3, [i, j, k]: [i32; 3]) -> f64 {
    x.powi(i) * y.powi(j) * z.powi(k)
}

fn vector_monomials(points: &[Point3], p: u8) -> DMatrix<f64> {
    let powers = exponents(p);
    DMatrix::from_fn(3 * points.len(), 3 * powers.len(), |row, col| {
        if row % 3 == col % 3 {
            monomial(points[row / 3], powers[col / 3])
        } else {
            0.0
        }
    })
}

fn field_samples(
    family: HCurlFamily,
    tet: &Tet,
    o: &TetOrders,
    points: &[[f64; 4]],
) -> Vec<Vec<Point3>> {
    points
        .iter()
        .map(|&lam| hcurl(family, tet, o, lam).0)
        .collect()
}

fn vector_sample_matrix(samples: &[Vec<Point3>]) -> DMatrix<f64> {
    DMatrix::from_fn(3 * samples.len(), samples[0].len(), |row, col| {
        samples[row / 3][col][row % 3]
    })
}

fn assert_reproduces(basis: &DMatrix<f64>, targets: &DMatrix<f64>, context: &str) {
    let svd = basis.clone().svd(true, true);
    let largest = svd.singular_values.max();
    let ratio = svd.singular_values.min() / largest;
    assert!(ratio > 1e-12, "{context}, singular-value ratio {ratio:e}");
    let coefficients = svd.solve(targets, 1e-13 * largest).unwrap();
    let residuals = basis * coefficients - targets;
    for col in 0..targets.ncols() {
        let relative = residuals.column(col).norm() / targets.column(col).norm();
        assert!(
            relative <= 1e-11,
            "{context}, column {col}, relative residual {relative:e}"
        );
    }
}

#[test]
fn ned2_spans_full_polynomials() {
    let mut rng = SplitMix64(0x066d_a529);
    for p in 0..=MAX_HCURL_ORDER {
        let tet = random_tet(&mut rng);
        let o = TetOrders::uniform(p);
        let n = hcurl_tet_ndof(HCurlFamily::Ned2, &o).unwrap();
        let points: Vec<_> = (0..3 * n).map(|_| rng.barycentric()).collect();
        let xyz: Vec<_> = points.iter().map(|&lam| tet.aff.point_at(lam)).collect();
        let basis = vector_sample_matrix(&field_samples(HCurlFamily::Ned2, &tet, &o, &points));
        let targets = if p == 0 {
            DMatrix::from_fn(3 * xyz.len(), 6, |row, col| {
                let unit = std::array::from_fn(|i| f64::from(u8::from(i == col % 3)));
                if col < 3 {
                    unit[row % 3]
                } else {
                    cross(unit, xyz[row / 3])[row % 3]
                }
            })
        } else {
            vector_monomials(&xyz, p)
        };
        assert_reproduces(&basis, &targets, &format!("Ned2 p={p}"));
    }
}

#[test]
fn ned1_span_contains_lower_degree_and_is_in_pk() {
    let mut rng = SplitMix64(0xe5d4_ee7b);
    for p in 1..=MAX_HCURL_ORDER {
        let tet = random_tet(&mut rng);
        let o = TetOrders::uniform(p);
        let n = hcurl_tet_ndof(HCurlFamily::Ned1, &o).unwrap();
        let points: Vec<_> = (0..3 * n).map(|_| rng.barycentric()).collect();
        let xyz: Vec<_> = points.iter().map(|&lam| tet.aff.point_at(lam)).collect();
        let samples = field_samples(HCurlFamily::Ned1, &tet, &o, &points);
        assert_reproduces(
            &vector_sample_matrix(&samples),
            &vector_monomials(&xyz, p - 1),
            &format!("Ned1 p={p} contains degree {}", p - 1),
        );

        // Affine barycentric coordinates span the same scalar P_p space as x, y, z.
        // Fit all nonzero components in one solve using the scalar sample matrix.
        let powers = exponents(p);
        let polynomials = DMatrix::from_fn(points.len(), powers.len(), |row, col| {
            let [_, x, y, z] = points[row];
            monomial([x, y, z], powers[col])
        });
        let components: Vec<_> = (0..n)
            .flat_map(|mode| (0..3).map(move |axis| (mode, axis)))
            .filter(|&(mode, axis)| samples.iter().any(|sample| sample[mode][axis] != 0.0))
            .collect();
        let targets = DMatrix::from_fn(points.len(), components.len(), |row, col| {
            let (mode, axis) = components[col];
            samples[row][mode][axis]
        });
        assert_reproduces(
            &polynomials,
            &targets,
            &format!("Ned1 p={p} lies in degree {p}"),
        );
    }
}

fn grad_scale(tet: &Tet) -> f64 {
    tet.aff
        .grad_lambda
        .iter()
        .map(|&g| norm(g))
        .fold(0.0, f64::max)
}

fn matches_indices(a: &LocalDof, b: &LocalDof) -> bool {
    (a.i, a.j, a.k) == (b.i, b.j, b.k)
}

#[test]
fn gradient_functions_are_curl_free() {
    let mut rng = SplitMix64(0x14fa_30d9);
    for family in FAMILIES {
        for p in 1..=MAX_HCURL_ORDER {
            let tet = random_tet(&mut rng);
            let o = TetOrders::uniform(p);
            let layout = hcurl_tet_layout(family, &o).unwrap();
            let tolerance = 1e-11 * grad_scale(&tet).powi(2);
            for _ in 0..8 {
                let (_, curls) = hcurl(family, &tet, &o, rng.barycentric());
                for (dof, curl) in layout.iter().zip(curls) {
                    if dof.kind == DofKind::Gradient {
                        assert!(norm(curl) <= tolerance, "{dof:?}: {curl:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn gradients_equal_h1_gradients() {
    let mut rng = SplitMix64(0xcc11_e32a);
    for family in FAMILIES {
        let h1_orders = TetOrders::uniform(MAX_H1_ORDER);
        let h1_layout = h1_tet_layout(&h1_orders).unwrap();
        for p in 1..=MAX_HCURL_ORDER {
            let tet = random_tet(&mut rng);
            let o = TetOrders::uniform(p);
            let gradient_modes: Vec<_> = hcurl_tet_layout(family, &o)
                .unwrap()
                .into_iter()
                .enumerate()
                .filter(|(_, dof)| dof.kind == DofKind::Gradient)
                .map(|(mode, dof)| {
                    let h1_mode = h1_layout
                        .iter()
                        .position(|h1_dof| {
                            h1_dof.entity == dof.entity && matches_indices(h1_dof, &dof)
                        })
                        .unwrap();
                    (mode, h1_mode)
                })
                .collect();
            for _ in 0..8 {
                let lam = rng.barycentric();
                let (_, grads) = h1(&tet, &h1_orders, lam);
                let (values, _) = hcurl(family, &tet, &o, lam);
                for &(mode, h1_mode) in &gradient_modes {
                    assert!(
                        norm(sub(values[mode], grads[h1_mode])) <= 1e-12 * norm(grads[h1_mode])
                    );
                }
            }
        }
    }
}

fn difference_points(tet: &Tet, lam: [f64; 4]) -> (f64, [[[f64; 4]; 2]; 3]) {
    let mut size: f64 = 0.0;
    for [a, b] in TET_EDGES {
        size = size.max(norm(sub(tet.aff.vertices[a], tet.aff.vertices[b])));
    }
    let h = 1e-6 * size;
    let point = tet.aff.point_at(lam);
    let points = std::array::from_fn(|axis| {
        let mut plus = point;
        let mut minus = point;
        plus[axis] += h;
        minus[axis] -= h;
        [tet.aff.lambda_at(plus), tet.aff.lambda_at(minus)]
    });
    (h, points)
}

#[test]
fn curls_match_finite_differences() {
    let mut rng = SplitMix64(0x7d2f_2ecc);
    let mut scale_rng = SplitMix64(0xa56b_830d);
    for family in FAMILIES {
        let first = u8::from(matches!(family, HCurlFamily::Ned1));
        for p in first..=MAX_HCURL_ORDER {
            let tet = random_tet(&mut rng);
            let o = TetOrders::uniform(p);
            let layout = hcurl_tet_layout(family, &o).unwrap();
            let scale = grad_scale(&tet).powi(2);
            let (_, curl_scale) = hcurl_scales(family, &tet, &o, &mut scale_rng);
            for _ in 0..5 {
                let lam = rng.barycentric();
                let (_, curls) = hcurl(family, &tet, &o, lam);
                let (h, points) = difference_points(&tet, lam);
                let samples = points.map(|p| p.map(|lam| hcurl(family, &tet, &o, lam).0));
                for (mode, expected) in curls.into_iter().enumerate() {
                    let derivative = |axis: usize, comp: usize| {
                        (samples[axis][0][mode][comp] - samples[axis][1][mode][comp]) / (2.0 * h)
                    };
                    let actual = [
                        derivative(1, 2) - derivative(2, 1),
                        derivative(2, 0) - derivative(0, 2),
                        derivative(0, 1) - derivative(1, 0),
                    ];
                    let mode_scale = if layout[mode].kind == DofKind::Gradient {
                        scale
                    } else {
                        curl_scale[mode].max(norm(expected))
                    };
                    let error = norm(sub(actual, expected));
                    assert!(
                        error <= 1e-6 * mode_scale,
                        "p={p}, {:?}, error {error:e}, scale {mode_scale:e}",
                        layout[mode]
                    );
                }
            }
        }
    }
}

#[test]
fn h1_gradients_match_finite_differences() {
    let mut rng = SplitMix64(0x49a4_4ef5);
    for q in 1..=MAX_H1_ORDER {
        let tet = random_tet(&mut rng);
        let o = TetOrders::uniform(q);
        for _ in 0..5 {
            let lam = rng.barycentric();
            let (_, grads) = h1(&tet, &o, lam);
            let (h, points) = difference_points(&tet, lam);
            let samples = points.map(|p| p.map(|lam| h1(&tet, &o, lam).0));
            for (mode, expected) in grads.into_iter().enumerate() {
                let actual = std::array::from_fn(|axis| {
                    (samples[axis][0][mode] - samples[axis][1][mode]) / (2.0 * h)
                });
                let error = norm(sub(actual, expected));
                assert!(
                    error <= 1e-6 * norm(expected),
                    "q={q}, mode {mode}, error {error:e}"
                );
            }
        }
    }
}

fn entity_gids(entity: Entity, gids: &[u32; 4]) -> Vec<u32> {
    let mut ids = match entity {
        Entity::Vertex(i) => vec![gids[usize::from(i)]],
        Entity::Edge(i) => TET_EDGES[usize::from(i)].map(|i| gids[i]).to_vec(),
        Entity::Face(i) => TET_FACES[usize::from(i)].map(|i| gids[i]).to_vec(),
        Entity::Cell => gids.to_vec(),
    };
    ids.sort_unstable();
    ids
}

fn matching_modes(
    left: &Tet,
    left_layout: &[LocalDof],
    right: &Tet,
    right_layout: &[LocalDof],
) -> Vec<Option<usize>> {
    left_layout
        .iter()
        .map(|a| {
            let ids = entity_gids(a.entity, &left.gids);
            right_layout.iter().position(|b| {
                a.kind == b.kind
                    && matches_indices(a, b)
                    && ids == entity_gids(b.entity, &right.gids)
            })
        })
        .collect()
}

fn on_face(entity: Entity, gids: &[u32; 4], face: &[u32; 3]) -> bool {
    entity_gids(entity, gids).iter().all(|id| face.contains(id))
}

fn remap_orders(from: &Tet, orders: &TetOrders, to: &Tet, mut defaults: TetOrders) -> TetOrders {
    for (entity, p) in entity_orders(orders) {
        let ids = entity_gids(entity, &from.gids);
        let target = entity_orders(&defaults)
            .map(|(entity, _)| entity)
            .find(|&entity| entity_gids(entity, &to.gids) == ids);
        match target {
            Some(Entity::Edge(i)) => defaults.edge[usize::from(i)] = p,
            Some(Entity::Face(i)) => defaults.face[usize::from(i)] = p,
            Some(Entity::Cell) => defaults.cell = p,
            Some(Entity::Vertex(_)) | None => {}
        }
    }
    defaults
}

struct SharedFace {
    left: Tet,
    right: Tet,
    gids: [u32; 3],
    tangents: [Point3; 2],
}

impl SharedFace {
    fn random(rng: &mut SplitMix64) -> Self {
        loop {
            let [a, b, c, d, e] = std::array::from_fn(|_| rng.point());
            let left = [a, b, c, d];
            let right = [a, b, c, e];
            let dl = det(left);
            let dr = det(right);
            if dl.abs() > 6e-3 && dr.abs() > 6e-3 && dl.signum() != dr.signum() {
                let [id_a, id_b, id_c, id_d, id_e] = rng.gids();
                let lp = rng.permutation();
                let rp = rng.permutation();
                let left_ids = [id_a, id_b, id_c, id_d];
                let right_ids = [id_a, id_b, id_c, id_e];
                return Self {
                    left: positive_tet(lp.map(|i| left[i]), lp.map(|i| left_ids[i])),
                    right: positive_tet(rp.map(|i| right[i]), rp.map(|i| right_ids[i])),
                    gids: [id_a, id_b, id_c],
                    tangents: [sub(b, a), sub(c, a)].map(|t| t.map(|x| x / norm(t))),
                };
            }
        }
    }

    fn point(&self, rng: &mut SplitMix64) -> ([f64; 4], [f64; 4]) {
        let weights = rng.barycentric::<3>();
        let barycentric = |tet: &Tet| {
            tet.gids.map(|id| {
                self.gids
                    .iter()
                    .position(|&gid| gid == id)
                    .map_or(0.0, |i| weights[i])
            })
        };
        (barycentric(&self.left), barycentric(&self.right))
    }

    fn trace(&self, v: Point3) -> [f64; 2] {
        self.tangents.map(|t| dot(v, t))
    }
}

#[test]
fn tangential_conformity_shared_face() {
    let mut rng = SplitMix64(0xb3c5_ffe4);
    let mut scale_rng = SplitMix64(0xd719_4ce8);
    for family in FAMILIES {
        let first = u8::from(matches!(family, HCurlFamily::Ned1));
        for o in (first..=MAX_HCURL_ORDER)
            .map(TetOrders::uniform)
            .chain(VARIABLE)
        {
            let shared = SharedFace::random(&mut rng);
            let o = orders_for(family, o);
            let defaults = TetOrders {
                edge: o.edge,
                face: o.face,
                cell: o.cell,
            };
            let right_o = remap_orders(&shared.left, &o, &shared.right, defaults);
            let left_layout = hcurl_tet_layout(family, &o).unwrap();
            let right_layout = hcurl_tet_layout(family, &right_o).unwrap();
            let modes = matching_modes(&shared.left, &left_layout, &shared.right, &right_layout);
            let (left_scale, _) = hcurl_scales(family, &shared.left, &o, &mut scale_rng);
            let (right_scale, _) = hcurl_scales(family, &shared.right, &right_o, &mut scale_rng);
            for _ in 0..30 {
                let (a, b) = shared.point(&mut rng);
                let (left, _) = hcurl(family, &shared.left, &o, a);
                let (right, _) = hcurl(family, &shared.right, &right_o, b);
                for (i, dof) in left_layout.iter().enumerate() {
                    let [x, y] = shared.trace(left[i]);
                    if on_face(dof.entity, &shared.left.gids, &shared.gids) {
                        let j = modes[i].unwrap();
                        let [u, v] = shared.trace(right[j]);
                        let scale = left_scale[i].max(right_scale[j]);
                        assert!(
                            (x - u).hypot(y - v) <= 1e-12 * scale,
                            "{dof:?}, error {:e}, scale {scale:e}, trace {:e}, lam {a:?} / {b:?}",
                            (x - u).hypot(y - v),
                            x.hypot(y)
                        );
                    } else {
                        assert!(modes[i].is_none(), "{dof:?}");
                        assert!(
                            x.hypot(y) <= 1e-13 * left_scale[i],
                            "{dof:?}, trace {:e}, scale {:e}, lam {a:?}",
                            x.hypot(y),
                            left_scale[i]
                        );
                    }
                }
                for (j, dof) in right_layout.iter().enumerate() {
                    if on_face(dof.entity, &shared.right.gids, &shared.gids) {
                        assert!(modes.contains(&Some(j)), "{dof:?}");
                    } else {
                        let [x, y] = shared.trace(right[j]);
                        assert!(
                            x.hypot(y) <= 1e-13 * right_scale[j],
                            "{dof:?}, trace {:e}, scale {:e}, value {:e}, gscale {:e}, lam {b:?}",
                            x.hypot(y),
                            right_scale[j],
                            norm(right[j]),
                            grad_scale(&shared.right)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn h1_conformity_shared_face() {
    let mut rng = SplitMix64(0xbfb4_2710);
    for o in (1..=MAX_H1_ORDER).map(TetOrders::uniform).chain(VARIABLE) {
        let shared = SharedFace::random(&mut rng);
        let defaults = TetOrders {
            edge: o.edge,
            face: o.face,
            cell: o.cell,
        };
        let right_o = remap_orders(&shared.left, &o, &shared.right, defaults);
        let left_layout = h1_tet_layout(&o).unwrap();
        let right_layout = h1_tet_layout(&right_o).unwrap();
        let modes = matching_modes(&shared.left, &left_layout, &shared.right, &right_layout);
        for _ in 0..30 {
            let (a, b) = shared.point(&mut rng);
            let (left, _) = h1(&shared.left, &o, a);
            let (right, _) = h1(&shared.right, &right_o, b);
            for (i, dof) in left_layout.iter().enumerate() {
                if on_face(dof.entity, &shared.left.gids, &shared.gids) {
                    let j = modes[i].unwrap();
                    assert!((left[i] - right[j]).abs() <= 1e-12, "{dof:?}");
                } else {
                    assert!(modes[i].is_none(), "{dof:?}");
                    assert!(left[i].abs() <= 1e-12, "{dof:?}");
                }
            }
            for (j, dof) in right_layout.iter().enumerate() {
                if on_face(dof.entity, &shared.right.gids, &shared.gids) {
                    assert!(modes.contains(&Some(j)), "{dof:?}");
                } else {
                    assert!(right[j].abs() <= 1e-12, "{dof:?}");
                }
            }
        }
    }
}

#[test]
fn vertex_order_independence() {
    let mut rng = SplitMix64(0x4904_33e1);
    let tet = random_tet(&mut rng);
    let lam = rng.barycentric();
    let point = tet.aff.point_at(lam);
    for permutation in [[1, 2, 0, 3], [2, 0, 3, 1], [3, 2, 1, 0]] {
        let permuted = positive_tet(
            permutation.map(|i| tet.aff.vertices[i]),
            permutation.map(|i| tet.gids[i]),
        );
        assert_ne!(tet.gids, permuted.gids);
        let perm_lam = permuted.aff.lambda_at(point);
        for o in [TetOrders::uniform(MAX_HCURL_ORDER), VARIABLE[2]] {
            let perm_o = remap_orders(&tet, &o, &permuted, TetOrders::uniform(0));
            let modes = matching_modes(
                &tet,
                &h1_tet_layout(&o).unwrap(),
                &permuted,
                &h1_tet_layout(&perm_o).unwrap(),
            );
            let (a, grad_a) = h1(&tet, &o, lam);
            let (b, grad_b) = h1(&permuted, &perm_o, perm_lam);
            assert_eq!(a.len(), b.len());
            for (i, mode) in modes.into_iter().enumerate() {
                let j = mode.unwrap();
                assert!((a[i] - b[j]).abs() <= 1e-12);
                assert!(norm(sub(grad_a[i], grad_b[j])) <= 1e-12 * grad_scale(&tet));
            }
            for family in FAMILIES {
                let modes = matching_modes(
                    &tet,
                    &hcurl_tet_layout(family, &o).unwrap(),
                    &permuted,
                    &hcurl_tet_layout(family, &perm_o).unwrap(),
                );
                let (a, curls_a) = hcurl(family, &tet, &o, lam);
                let (b, curls_b) = hcurl(family, &permuted, &perm_o, perm_lam);
                assert_eq!(a.len(), b.len());
                for (i, mode) in modes.into_iter().enumerate() {
                    let j = mode.unwrap();
                    assert!(norm(sub(a[i], b[j])) <= 1e-12 * grad_scale(&tet));
                    assert!(norm(sub(curls_a[i], curls_b[j])) <= 1e-12 * grad_scale(&tet).powi(2));
                }
            }
        }
    }
}

#[test]
fn refusals() {
    let mut rng = SplitMix64(0x8f2c_4320);
    let tet = random_tet(&mut rng);
    let o = TetOrders::uniform(1);
    let lam = [0.25; 4];
    let mut duplicate = tet.gids;
    duplicate[2] = duplicate[0];
    for excessive in [
        TetOrders {
            edge: [MAX_H1_ORDER + 1; 6],
            ..o
        },
        TetOrders {
            face: [MAX_H1_ORDER + 1; 4],
            ..o
        },
        TetOrders {
            cell: MAX_H1_ORDER + 1,
            ..o
        },
    ] {
        assert!(matches!(h1_tet_ndof(&excessive), Err(FemError::Refused(_))));
        assert!(matches!(
            h1_tet_layout(&excessive),
            Err(FemError::Refused(_))
        ));
    }
    let (mut values, mut grads) = ([99.0; 5], [[99.0; 3]; 5]);
    for (gids, nv, ng) in [(&duplicate, 4, 4), (&tet.gids, 3, 4), (&tet.gids, 4, 3)] {
        assert!(matches!(
            h1_tet_eval(&o, gids, &tet.aff, lam, &mut values[..nv], &mut grads[..ng]),
            Err(FemError::Invalid(_))
        ));
    }
    h1_tet_eval(&o, &tet.gids, &tet.aff, lam, &mut values, &mut grads).unwrap();
    assert_eq!(values, [0.25, 0.25, 0.25, 0.25, 99.0]);
    assert_eq!(grads[4], [99.0; 3]);

    for family in FAMILIES {
        for excessive in [
            TetOrders {
                edge: [MAX_HCURL_ORDER + 1; 6],
                ..o
            },
            TetOrders {
                face: [MAX_HCURL_ORDER + 1; 4],
                ..o
            },
            TetOrders {
                cell: MAX_HCURL_ORDER + 1,
                ..o
            },
        ] {
            assert!(matches!(
                hcurl_tet_ndof(family, &excessive),
                Err(FemError::Refused(_))
            ));
            assert!(matches!(
                hcurl_tet_layout(family, &excessive),
                Err(FemError::Refused(_))
            ));
        }
        let n = hcurl_tet_ndof(family, &o).unwrap();
        let (mut values, mut curls) = (vec![[99.0; 3]; n + 1], vec![[99.0; 3]; n + 1]);
        for (gids, nv, nc) in [
            (&duplicate, n, n),
            (&tet.gids, n - 1, n),
            (&tet.gids, n, n - 1),
        ] {
            assert!(matches!(
                hcurl_tet_eval(
                    family,
                    &o,
                    gids,
                    &tet.aff,
                    lam,
                    &mut values[..nv],
                    &mut curls[..nc]
                ),
                Err(FemError::Invalid(_))
            ));
        }
        hcurl_tet_eval(
            family,
            &o,
            &tet.gids,
            &tet.aff,
            lam,
            &mut values,
            &mut curls,
        )
        .unwrap();
        assert_eq!(values[n], [99.0; 3]);
        assert_eq!(curls[n], [99.0; 3]);
    }
    let zero_edge = TetOrders {
        edge: [1, 1, 1, 1, 0, 1],
        ..o
    };
    assert!(matches!(
        hcurl_tet_ndof(HCurlFamily::Ned1, &zero_edge),
        Err(FemError::Invalid(_))
    ));
}

#[test]
#[ignore]
fn bench_eval_order3() {
    let mut rng = SplitMix64(0xa977_bd12);
    let tet = random_tet(&mut rng);
    let o = TetOrders::uniform(3);
    let lam = rng.barycentric();
    let mut values = [[0.0; 3]; 60];
    let mut curls = [[0.0; 3]; 60];
    let start = Instant::now();
    for _ in 0..1_000_000 {
        hcurl_tet_eval(
            HCurlFamily::Ned2,
            black_box(&o),
            black_box(&tet.gids),
            black_box(&tet.aff),
            black_box(lam),
            &mut values,
            &mut curls,
        )
        .unwrap();
        black_box((&values, &curls));
    }
    println!(
        "{:.1} ns per Ned2 p=3 tetrahedron evaluation",
        start.elapsed().as_secs_f64() * 1e3
    );
}
