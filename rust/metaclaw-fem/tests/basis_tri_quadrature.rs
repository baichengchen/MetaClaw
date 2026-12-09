use metaclaw_fem::FemError;
use metaclaw_fem::fem::h1_tri::{h1_tri_eval, h1_tri_layout, h1_tri_ndof};
use metaclaw_fem::fem::hcurl_tri::{hcurl_tri_eval, hcurl_tri_layout, hcurl_tri_ndof};
use metaclaw_fem::fem::quadrature::{MAX_RULE_DEGREE, gauss_jacobi, seg_rule, tet_rule, tri_rule};
use metaclaw_fem::fem::{DofKind, Entity, HCurlFamily, LocalDof, TriAffine, TriOrders};
use metaclaw_fem::polys::MAX_DEGREE;
use nalgebra::DMatrix;

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual {actual:.17e}, expected {expected:.17e}, tolerance {tolerance:.3e}"
    );
}

#[test]
fn gauss_jacobi_small_cases() {
    let cases = [
        (0.0, -1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()),
        (
            1.0,
            (-1.0 - 6.0_f64.sqrt()) / 5.0,
            (-1.0 + 6.0_f64.sqrt()) / 5.0,
        ),
        (
            2.0,
            (-5.0 - 2.0 * 10.0_f64.sqrt()) / 15.0,
            (-5.0 + 2.0 * 10.0_f64.sqrt()) / 15.0,
        ),
    ];
    for (alpha, lo, hi) in cases {
        let mean = -alpha / (alpha + 2.0);
        let mass = 2.0_f64.powf(alpha + 1.0) / (alpha + 1.0);
        let (nodes, weights) = gauss_jacobi(1, alpha).unwrap();
        assert_eq!((nodes.len(), weights.len()), (1, 1));
        close(nodes[0], mean, 2e-15);
        close(weights[0], mass, 2e-15);
        let (nodes, weights) = gauss_jacobi(2, alpha).unwrap();
        assert_eq!((nodes.len(), weights.len()), (2, 2));
        close(nodes[0], lo, 2e-15);
        close(nodes[1], hi, 2e-15);
        close(weights[0], mass * (hi - mean) / (hi - lo), 2e-15);
        close(weights[1], mass * (mean - lo) / (hi - lo), 2e-15);
    }
}

fn for_each_exponent<const N: usize>(
    degree: usize,
    exponents: &mut [usize; N],
    axis: usize,
    check: &mut impl FnMut([usize; N]),
) {
    if axis == N {
        check(*exponents);
        return;
    }
    for exponent in 0..=degree {
        exponents[axis] = exponent;
        for_each_exponent(degree - exponent, exponents, axis + 1, check);
    }
}

fn check_monomials<const N: usize>(degree: u32, points: &[[f64; N]], weights: &[f64]) {
    let degree = degree as usize;
    let mut factorials = [1.0; MAX_RULE_DEGREE as usize + 4];
    for i in 1..factorials.len() {
        factorials[i] = factorials[i - 1] * i as f64;
    }
    let powers: Vec<_> = points
        .iter()
        .map(|point| {
            point.map(|coordinate| {
                let mut powers = [1.0; MAX_RULE_DEGREE as usize + 1];
                for exponent in 1..=degree {
                    powers[exponent] = powers[exponent - 1] * coordinate;
                }
                powers
            })
        })
        .collect();
    for_each_exponent(degree, &mut [0; N], 0, &mut |exponents| {
        let numerator = exponents.iter().map(|&e| factorials[e]).product::<f64>();
        let expected = numerator / factorials[exponents.iter().sum::<usize>() + N - 1];
        let actual: f64 = powers
            .iter()
            .zip(weights)
            .map(|(point_powers, &weight)| {
                point_powers
                    .iter()
                    .zip(exponents)
                    .fold(weight, |product, (axis, power)| product * axis[power])
            })
            .sum();
        assert!(
            (actual - expected).abs() <= 1e-13 * expected,
            "degree {degree}, exponents {exponents:?}: got {actual:.17e}, expected {expected:.17e}"
        );
    });
}

#[test]
fn seg_rule_exact_degree_0_to_40() {
    for degree in 0..=40 {
        let rule = seg_rule(degree).unwrap();
        check_monomials(degree, &rule.points, &rule.weights);
    }
}

#[test]
fn tri_rule_exact_degree_0_to_20() {
    for degree in 0..=20 {
        let rule = tri_rule(degree).unwrap();
        check_monomials(degree, &rule.points, &rule.weights);
    }
}

#[test]
fn tet_rule_exact_degree_0_to_20() {
    for degree in 0..=20 {
        let rule = tet_rule(degree).unwrap();
        check_monomials(degree, &rule.points, &rule.weights);
    }
}

fn check_interior<const N: usize>(degree: u32, points: &[[f64; N]], weights: &[f64]) {
    assert_eq!(points.len(), (degree as usize / 2 + 1).pow(N as u32 - 1));
    assert_eq!(points.len(), weights.len());
    for (point, &weight) in points.iter().zip(weights) {
        assert!(weight.is_finite() && weight > 0.0);
        assert!(
            point
                .iter()
                .all(|&coordinate| (0.0..1.0).contains(&coordinate) && coordinate > 0.0)
        );
        close(point.iter().sum(), 1.0, 4.0 * f64::EPSILON);
    }
}

#[test]
fn rules_have_positive_weights_and_interior_points() {
    for degree in 0..=MAX_RULE_DEGREE {
        let seg = seg_rule(degree).unwrap();
        check_interior(degree, &seg.points, &seg.weights);
        let tri = tri_rule(degree).unwrap();
        check_interior(degree, &tri.points, &tri.weights);
        let tet = tet_rule(degree).unwrap();
        check_interior(degree, &tet.points, &tet.weights);
    }
}

#[test]
fn rule_degree_above_maximum_refused() {
    assert_eq!(MAX_RULE_DEGREE, 40);
    for degree in [41, u32::MAX] {
        assert!(matches!(seg_rule(degree), Err(FemError::Refused(_))));
        assert!(matches!(tri_rule(degree), Err(FemError::Refused(_))));
        assert!(matches!(tet_rule(degree), Err(FemError::Refused(_))));
    }
}

fn dof(entity: Entity, kind: DofKind, index: u16, order: u8, i: u8, j: u8) -> LocalDof {
    LocalDof {
        entity,
        kind,
        index,
        order,
        i,
        j,
        k: 0,
    }
}

#[test]
fn h1_tri_dimensions() {
    for q in 1..=6 {
        let orders = TriOrders::uniform(q);
        let count = (usize::from(q) + 1) * (usize::from(q) + 2) / 2;
        assert_eq!(h1_tri_ndof(&orders).unwrap(), count);
        assert_eq!(h1_tri_layout(&orders).unwrap().len(), count);
    }
    let orders = TriOrders {
        edge: [1, 3, 2],
        cell: 4,
    };
    use DofKind::{Bubble, Vertex};
    use Entity::{Cell, Edge};
    assert_eq!(
        h1_tri_layout(&orders).unwrap(),
        [
            dof(Entity::Vertex(0), Vertex, 0, 1, 0, 0),
            dof(Entity::Vertex(1), Vertex, 0, 1, 0, 0),
            dof(Entity::Vertex(2), Vertex, 0, 1, 0, 0),
            dof(Edge(1), Bubble, 0, 2, 2, 0),
            dof(Edge(1), Bubble, 1, 3, 3, 0),
            dof(Edge(2), Bubble, 0, 2, 2, 0),
            dof(Cell, Bubble, 0, 3, 0, 0),
            dof(Cell, Bubble, 1, 4, 0, 1),
            dof(Cell, Bubble, 2, 4, 1, 0),
        ]
    );
    assert_eq!(h1_tri_ndof(&orders).unwrap(), 9);
}

#[test]
fn hcurl_tri_dimensions_ned2_and_ned1() {
    use HCurlFamily::{Ned1, Ned2};
    for (family, counts, first) in [
        (Ned2, &[3, 6, 12, 20, 30, 42][..], 0),
        (Ned1, &[3, 8, 15, 24, 35][..], 1),
    ] {
        for (p, &count) in (first..=5).zip(counts) {
            let orders = TriOrders::uniform(p);
            let layout = hcurl_tri_layout(family, &orders).unwrap();
            assert_eq!(hcurl_tri_ndof(family, &orders).unwrap(), count);
            assert_eq!(layout.len(), count);
            let edge_count = usize::from(p) + usize::from(family == Ned2);
            for e in 0..3 {
                let edge: Vec<_> = layout
                    .iter()
                    .filter(|d| d.entity == Entity::Edge(e))
                    .collect();
                assert_eq!(edge.len(), edge_count);
                assert_eq!(*edge[0], dof(Entity::Edge(e), DofKind::Whitney, 0, 0, 0, 0));
                for (index, entry) in edge.iter().enumerate().skip(1) {
                    let n = index as u8 + 1;
                    assert_eq!(
                        **entry,
                        dof(
                            Entity::Edge(e),
                            DofKind::Gradient,
                            index as u16,
                            n - u8::from(family == Ned2),
                            n,
                            0
                        )
                    );
                }
            }
            assert_eq!(
                layout.iter().filter(|d| d.entity == Entity::Cell).count(),
                count - 3 * edge_count
            );
        }
    }
    let orders = TriOrders {
        edge: [1, 3, 2],
        cell: 3,
    };
    for (family, edge_count, expected) in [
        (
            Ned2,
            9,
            vec![
                (DofKind::Gradient, 2, 0, 0),
                (DofKind::Gradient, 3, 0, 1),
                (DofKind::Gradient, 3, 1, 0),
                (DofKind::TypeTwo, 2, 0, 0),
                (DofKind::TypeTwo, 3, 0, 1),
                (DofKind::TypeTwo, 3, 1, 0),
                (DofKind::TypeThree, 2, 0, 0),
                (DofKind::TypeThree, 3, 0, 1),
            ],
        ),
        (
            Ned1,
            6,
            vec![
                (DofKind::Gradient, 3, 0, 0),
                (DofKind::TypeTwo, 2, 0, 0),
                (DofKind::TypeTwo, 3, 0, 1),
                (DofKind::TypeTwo, 3, 1, 0),
                (DofKind::TypeThree, 2, 0, 0),
                (DofKind::TypeThree, 3, 0, 1),
            ],
        ),
    ] {
        let layout = hcurl_tri_layout(family, &orders).unwrap();
        assert_eq!(
            hcurl_tri_ndof(family, &orders).unwrap(),
            edge_count + expected.len()
        );
        let expected: Vec<_> = expected
            .into_iter()
            .enumerate()
            .map(|(index, (kind, order, i, j))| dof(Entity::Cell, kind, index as u16, order, i, j))
            .collect();
        assert_eq!(layout[edge_count..], expected);
    }
}

fn sample_affine() -> TriAffine {
    TriAffine::new([[0.1, -0.2], [1.7, 0.6], [-0.2, 1.2]]).unwrap()
}

fn curl_values(
    family: HCurlFamily,
    orders: &TriOrders,
    gids: &[u32; 3],
    aff: &TriAffine,
    lam: [f64; 3],
) -> (Vec<[f64; 2]>, Vec<f64>) {
    let count = hcurl_tri_ndof(family, orders).unwrap();
    let mut values = vec![[f64::NAN; 2]; count];
    let mut curls = vec![f64::NAN; count];
    hcurl_tri_eval(family, orders, gids, aff, lam, &mut values, &mut curls).unwrap();
    (values, curls)
}

fn h1_values(
    orders: &TriOrders,
    gids: &[u32; 3],
    aff: &TriAffine,
    lam: [f64; 3],
) -> (Vec<f64>, Vec<[f64; 2]>) {
    let count = h1_tri_ndof(orders).unwrap();
    let mut values = vec![f64::NAN; count];
    let mut gradients = vec![[f64::NAN; 2]; count];
    h1_tri_eval(orders, gids, aff, lam, &mut values, &mut gradients).unwrap();
    (values, gradients)
}

#[test]
fn hcurl_tri_spans_full_polynomials() {
    let aff = TriAffine::new([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]).unwrap();
    for p in 1..=5 {
        let family = HCurlFamily::Ned2;
        let orders = TriOrders::uniform(p);
        let count = hcurl_tri_ndof(family, &orders).unwrap();
        let monomials: Vec<_> = (0..=i32::from(p))
            .flat_map(|total| (0..=total).map(move |a| (a, total - a)))
            .collect();
        // An interior lattice of order p+1 gives more sample rows than basis columns.
        let grid_order = p + 1;
        let points: Vec<_> = (0..=grid_order)
            .flat_map(|i| (0..=grid_order - i).map(move |j| (i, j)))
            .map(|(i, j)| {
                let x = f64::from(i + 1) / f64::from(grid_order + 3);
                let y = f64::from(j + 1) / f64::from(grid_order + 3);
                [1.0 - x - y, x, y]
            })
            .collect();
        let mut basis = DMatrix::zeros(2 * points.len(), count);
        let mut targets = DMatrix::zeros(2 * points.len(), 2 * monomials.len());
        for (row, &lam) in points.iter().enumerate() {
            let (values, _) = curl_values(family, &orders, &[31, 7, 19], &aff, lam);
            for (col, value) in values.into_iter().enumerate() {
                basis[(2 * row, col)] = value[0];
                basis[(2 * row + 1, col)] = value[1];
            }
            for (col, &(a, b)) in monomials.iter().enumerate() {
                let scalar = lam[1].powi(a) * lam[2].powi(b);
                targets[(2 * row, 2 * col)] = scalar;
                targets[(2 * row + 1, 2 * col + 1)] = scalar;
            }
        }
        let svd = basis.clone().svd(true, true);
        let cutoff = f64::EPSILON * basis.nrows() as f64 * svd.singular_values[0];
        assert_eq!(svd.rank(cutoff), count, "order {p}");
        let coefficients = svd.solve(&targets, cutoff).unwrap();
        let residual = basis * coefficients - &targets;
        for (col, residual) in residual.column_iter().enumerate() {
            let relative = residual.norm() / targets.column(col).norm();
            assert!(
                relative <= 1e-11,
                "order {p}, column {col}, relative residual {relative}"
            );
        }
    }
}

#[test]
fn hcurl_tri_gradients_curl_free() {
    let aff = sample_affine();
    let orders = TriOrders::uniform(5);
    for family in [HCurlFamily::Ned1, HCurlFamily::Ned2] {
        let layout = hcurl_tri_layout(family, &orders).unwrap();
        let (values, curls) = curl_values(family, &orders, &[5, 1, 2], &aff, [0.23, 0.31, 0.46]);
        for ((dof, value), curl) in layout.iter().zip(values).zip(curls) {
            if dof.kind == DofKind::Gradient {
                close(curl, 0.0, 1e-14);
                assert!(value.iter().all(|x| x.is_finite()));
            }
            if dof.kind == DofKind::Whitney {
                close(curl.abs(), 2.0 / aff.det_j, 1e-14);
            }
        }
    }
}

#[test]
fn hcurl_tri_curl_matches_finite_differences() {
    let aff = sample_affine();
    let gids = [51, 13, 8];
    // At these interior points the element scale is near one. The centered
    // stencil's O(h²) error and roundoff divided by h fit within 1e-7.
    let h = 1e-5;
    for family in [HCurlFamily::Ned1, HCurlFamily::Ned2] {
        for p in 1..=5 {
            let orders = TriOrders::uniform(p);
            for lam in [[0.20, 0.31, 0.49], [0.09, 0.75, 0.16], [0.67, 0.16, 0.17]] {
                let (_, curls) = curl_values(family, &orders, &gids, &aff, lam);
                let [x, y] = aff.point_at(lam);
                let sample =
                    |point| curl_values(family, &orders, &gids, &aff, aff.lambda_at(point)).0;
                let (xp, xm, yp, ym) = (
                    sample([x + h, y]),
                    sample([x - h, y]),
                    sample([x, y + h]),
                    sample([x, y - h]),
                );
                for (i, &curl) in curls.iter().enumerate() {
                    let fd = ((xp[i][1] - xm[i][1]) - (yp[i][0] - ym[i][0])) / (2.0 * h);
                    close(fd, curl, 1e-7 * curl.abs().max(1.0));
                }
            }
        }
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn shared_affines() -> (TriAffine, TriAffine) {
    let left = sample_affine();
    let right = TriAffine::new([[2.0, -1.0], left.vertices[1], left.vertices[0]]).unwrap();
    (left, right)
}

fn shared_gids(state: &mut u64) -> ([u32; 3], [u32; 3]) {
    // Reserve the bottom two bits to guarantee distinct ids.
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| ((splitmix64(state) as u32) & !3) | i);
    ([a, b, c], [d, b, a])
}

fn random_orders(state: &mut u64, max: u8) -> TriOrders {
    let [a, b, c, cell] = [(); 4].map(|()| 1 + (splitmix64(state) % u64::from(max)) as u8);
    TriOrders {
        edge: [a, b, c],
        cell,
    }
}

#[test]
fn hcurl_tri_tangential_conformity_shared_edge() {
    let (left, right) = shared_affines();
    let tangent =
        std::array::from_fn::<_, 2, _>(|axis| left.vertices[1][axis] - left.vertices[0][axis]);
    let mut state = 73;
    for family in [HCurlFamily::Ned1, HCurlFamily::Ned2] {
        for _ in 0..8 {
            let (gids_l, gids_r) = shared_gids(&mut state);
            let orders_l = random_orders(&mut state, 5);
            let mut orders_r = random_orders(&mut state, 5);
            orders_r.edge[0] = orders_l.edge[2];
            let layout_l = hcurl_tri_layout(family, &orders_l).unwrap();
            let layout_r = hcurl_tri_layout(family, &orders_r).unwrap();
            for i in 0..20 {
                let t = f64::from(i) / 19.0;
                let point = left.point_at([1.0 - t, t, 0.0]);
                let values_l =
                    curl_values(family, &orders_l, &gids_l, &left, left.lambda_at(point)).0;
                let values_r =
                    curl_values(family, &orders_r, &gids_r, &right, right.lambda_at(point)).0;
                let shared_traces = |layout: &[LocalDof], values: Vec<[f64; 2]>, edge| {
                    let mut shared = Vec::new();
                    for (dof, value) in layout.iter().zip(values) {
                        let trace = value[0] * tangent[0] + value[1] * tangent[1];
                        if dof.entity == Entity::Edge(edge) {
                            shared.push(trace);
                        } else {
                            close(trace, 0.0, 1e-12);
                        }
                    }
                    shared
                };
                let traces_l = shared_traces(&layout_l, values_l, 2);
                let traces_r = shared_traces(&layout_r, values_r, 0);
                assert_eq!(traces_l.len(), traces_r.len());
                close(traces_l[0].abs(), 1.0, 1e-12);
                for (a, b) in traces_l.into_iter().zip(traces_r) {
                    close(a, b, 1e-12);
                }
            }
        }
    }
}

#[test]
fn h1_tri_conformity_shared_edge() {
    let (left, right) = shared_affines();
    let mut state = 153;
    for _ in 0..8 {
        let (gids_l, gids_r) = shared_gids(&mut state);
        let orders_l = random_orders(&mut state, 6);
        let mut orders_r = random_orders(&mut state, 6);
        orders_r.edge[0] = orders_l.edge[2];
        let layout_l = h1_tri_layout(&orders_l).unwrap();
        let layout_r = h1_tri_layout(&orders_r).unwrap();
        for i in 0..20 {
            let t = f64::from(i) / 19.0;
            let point = left.point_at([1.0 - t, t, 0.0]);
            let (values_l, _) = h1_values(&orders_l, &gids_l, &left, left.lambda_at(point));
            let (values_r, _) = h1_values(&orders_r, &gids_r, &right, right.lambda_at(point));
            close(values_l[0], 1.0 - t, 1e-12);
            close(values_l[1], t, 1e-12);
            close(values_l[0], values_r[2], 1e-12);
            close(values_l[1], values_r[1], 1e-12);
            close(values_l[2], 0.0, 1e-12);
            close(values_r[0], 0.0, 1e-12);
            let shared_traces = |layout: &[LocalDof], values: Vec<f64>, edge| {
                let mut shared = Vec::new();
                for (dof, value) in layout.iter().zip(values).skip(3) {
                    if dof.entity == Entity::Edge(edge) {
                        shared.push(value);
                    } else {
                        close(value, 0.0, 1e-12);
                    }
                }
                shared
            };
            let traces_l = shared_traces(&layout_l, values_l, 2);
            let traces_r = shared_traces(&layout_r, values_r, 0);
            assert_eq!(traces_l.len(), usize::from(orders_l.edge[2] - 1));
            assert_eq!(traces_l.len(), traces_r.len());
            for (a, b) in traces_l.into_iter().zip(traces_r) {
                close(a, b, 1e-12);
            }
        }
    }
}

#[test]
fn tri_gradients_equal_h1_gradients() {
    let aff = sample_affine();
    let gids = [44, 19, 30];
    for family in [HCurlFamily::Ned1, HCurlFamily::Ned2] {
        for p in 1..=5 {
            let curl_orders = TriOrders {
                edge: [p, 2, 4],
                cell: p,
            };
            let shift = u8::from(family == HCurlFamily::Ned2);
            let h1_orders = TriOrders {
                edge: curl_orders.edge.map(|order| order + shift),
                cell: p + shift,
            };
            let curl_layout = hcurl_tri_layout(family, &curl_orders).unwrap();
            let h1_layout = h1_tri_layout(&h1_orders).unwrap();
            for lam in [[0.16, 0.28, 0.56], [0.49, 0.07, 0.44], [0.0, 0.66, 0.34]] {
                let (curl_values, _) = curl_values(family, &curl_orders, &gids, &aff, lam);
                let (_, grads) = h1_values(&h1_orders, &gids, &aff, lam);
                let gradients = curl_layout
                    .iter()
                    .zip(curl_values)
                    .filter(|(d, _)| d.kind == DofKind::Gradient);
                let mut checked = 0;
                for ((curl_dof, value), (h1_dof, grad)) in
                    gradients.zip(h1_layout.iter().zip(grads).skip(3))
                {
                    assert_eq!(
                        (curl_dof.entity, curl_dof.i, curl_dof.j),
                        (h1_dof.entity, h1_dof.i, h1_dof.j)
                    );
                    for (actual, expected) in value.into_iter().zip(grad) {
                        close(actual, expected, 1e-12);
                    }
                    checked += 1;
                }
                assert_eq!(checked, h1_layout.len() - 3);
                assert_eq!(
                    checked,
                    curl_layout
                        .iter()
                        .filter(|d| d.kind == DofKind::Gradient)
                        .count()
                );
            }
        }
    }
}

#[test]
fn refusals() {
    let aff = sample_affine();
    let lam = [0.2, 0.3, 0.5];
    let gids = [6, 4, 9];
    let repeated = [6, 4, 6];
    for alpha in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(gauss_jacobi(1, alpha), Err(FemError::Invalid(_))));
    }
    assert!(matches!(gauss_jacobi(0, 0.0), Err(FemError::Invalid(_))));
    assert!(matches!(
        gauss_jacobi(MAX_DEGREE + 1, 0.0),
        Err(FemError::Refused(_))
    ));

    let h1 = TriOrders::uniform(1);
    for excessive in [
        TriOrders {
            edge: [1, 7, 1],
            cell: 1,
        },
        TriOrders {
            edge: [1; 3],
            cell: 7,
        },
    ] {
        assert!(matches!(h1_tri_ndof(&excessive), Err(FemError::Refused(_))));
        assert!(matches!(
            h1_tri_layout(&excessive),
            Err(FemError::Refused(_))
        ));
        assert!(matches!(
            h1_tri_eval(
                &excessive,
                &gids,
                &aff,
                lam,
                &mut [0.0; 50],
                &mut [[0.0; 2]; 50]
            ),
            Err(FemError::Refused(_))
        ));
    }
    for (ids, values_len, grads_len) in [(repeated, 3, 3), (gids, 2, 3), (gids, 3, 2)] {
        assert!(matches!(
            h1_tri_eval(
                &h1,
                &ids,
                &aff,
                lam,
                &mut [0.0; 3][..values_len],
                &mut [[0.0; 2]; 3][..grads_len]
            ),
            Err(FemError::Invalid(_))
        ));
    }

    for family in [HCurlFamily::Ned1, HCurlFamily::Ned2] {
        for excessive in [
            TriOrders {
                edge: [1, 6, 1],
                cell: 1,
            },
            TriOrders {
                edge: [1; 3],
                cell: 6,
            },
        ] {
            assert!(matches!(
                hcurl_tri_ndof(family, &excessive),
                Err(FemError::Refused(_))
            ));
            assert!(matches!(
                hcurl_tri_layout(family, &excessive),
                Err(FemError::Refused(_))
            ));
            assert!(matches!(
                hcurl_tri_eval(
                    family,
                    &excessive,
                    &gids,
                    &aff,
                    lam,
                    &mut [[0.0; 2]; 50],
                    &mut [0.0; 50]
                ),
                Err(FemError::Refused(_))
            ));
        }
        let orders = TriOrders::uniform(1);
        let count = hcurl_tri_ndof(family, &orders).unwrap();
        for (ids, values_len, curls_len) in [
            (repeated, count, count),
            (gids, count - 1, count),
            (gids, count, count - 1),
        ] {
            assert!(matches!(
                hcurl_tri_eval(
                    family,
                    &orders,
                    &ids,
                    &aff,
                    lam,
                    &mut [[0.0; 2]; 6][..values_len],
                    &mut [0.0; 6][..curls_len]
                ),
                Err(FemError::Invalid(_))
            ));
        }
    }
    let zero_edge = TriOrders {
        edge: [1, 1, 0],
        cell: 1,
    };
    let family = HCurlFamily::Ned1;
    assert!(matches!(
        hcurl_tri_ndof(family, &zero_edge),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        hcurl_tri_layout(family, &zero_edge),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        hcurl_tri_eval(
            family,
            &zero_edge,
            &gids,
            &aff,
            lam,
            &mut [[0.0; 2]; 6],
            &mut [0.0; 6]
        ),
        Err(FemError::Invalid(_))
    ));
}
