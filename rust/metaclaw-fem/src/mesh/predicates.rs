//! Adaptive geometric predicates with exact signs.
//!
//! Based on Jonathan Richard Shewchuk's public-domain predicates.c. The
//! floating-point stages use IEEE binary64 arithmetic rounded to nearest.

use super::predicates_exact;
use crate::{Point2, Point3};

const EPSILON: f64 = 0.5 * f64::EPSILON;
const SPLITTER: f64 = 134_217_729.0;
const RESULT_ERR_BOUND: f64 = (3.0 + 8.0 * EPSILON) * EPSILON;

const CCW_ERR_BOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;
const CCW_ERR_BOUND_B: f64 = (2.0 + 12.0 * EPSILON) * EPSILON;
const CCW_ERR_BOUND_C: f64 = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;
const O3D_ERR_BOUND_A: f64 = (7.0 + 56.0 * EPSILON) * EPSILON;
const O3D_ERR_BOUND_B: f64 = (3.0 + 28.0 * EPSILON) * EPSILON;
const O3D_ERR_BOUND_C: f64 = (26.0 + 288.0 * EPSILON) * EPSILON * EPSILON;
const IC_ERR_BOUND_A: f64 = (10.0 + 96.0 * EPSILON) * EPSILON;
const IC_ERR_BOUND_B: f64 = (4.0 + 48.0 * EPSILON) * EPSILON;
const IC_ERR_BOUND_C: f64 = (44.0 + 576.0 * EPSILON) * EPSILON * EPSILON;
const IS_ERR_BOUND_A: f64 = (16.0 + 224.0 * EPSILON) * EPSILON;
const IS_ERR_BOUND_B: f64 = (5.0 + 72.0 * EPSILON) * EPSILON;
const IS_ERR_BOUND_C: f64 = (71.0 + 1_408.0 * EPSILON) * EPSILON * EPSILON;

#[inline]
fn coordinates_in_range(degree: i32, mut coordinates: impl Iterator<Item = f64>) -> bool {
    let minimum_exponent = 1023 - (1022 - 106 * degree) / degree;
    let maximum_exponent = 1023 + 1000 / degree - 2;
    // Positive float bit patterns are ordered by magnitude. The upper
    // endpoint includes every mantissa at the maximum permitted exponent.
    let minimum = ((minimum_exponent as u64) << 52).max(1e-140_f64.to_bits());
    let maximum = ((((maximum_exponent + 1) as u64) << 52) - 1).min(1e140_f64.to_bits());
    coordinates.all(|coordinate| {
        let magnitude = coordinate.to_bits() & (u64::MAX >> 1);
        magnitude == 0 || (minimum..=maximum).contains(&magnitude)
    })
}

fn translate<const DIM: usize, const N: usize>(
    points: [[f64; DIM]; N],
    origin: [f64; DIM],
) -> [[f64; DIM]; N] {
    points.map(|point| std::array::from_fn(|i| point[i] - origin[i]))
}

#[derive(Clone, Copy)]
struct Cross {
    positive: f64,
    negative: f64,
}

impl Cross {
    fn value(self) -> f64 {
        self.positive - self.negative
    }

    fn size(self) -> f64 {
        self.positive.abs() + self.negative.abs()
    }
}

fn xy_cross<const DIM: usize>(a: [f64; DIM], b: [f64; DIM]) -> Cross {
    Cross {
        positive: a[0] * b[1],
        negative: a[1] * b[0],
    }
}

fn xy_cross_tail<const DIM: usize>(
    a: [f64; DIM],
    b: [f64; DIM],
    da: [f64; DIM],
    db: [f64; DIM],
) -> f64 {
    (a[0] * db[1] + b[1] * da[0]) - (a[1] * db[0] + b[0] * da[1])
}

fn dot3([a, b, c]: Point3, [x, y, z]: Point3) -> f64 {
    a * x + b * y + c * z
}

fn dot3_tail(x: Point3, y: Point3, dx: Point3, dy: Point3) -> f64 {
    (x[0] * dy[0] + dx[0] * y[0]) + (x[1] * dy[1] + dx[1] * y[1]) + (x[2] * dy[2] + dx[2] * y[2])
}

fn lift2([x, y]: Point2) -> f64 {
    x * x + y * y
}

fn lift3(point: Point3) -> f64 {
    dot3(point, point)
}

fn triangle_crosses<const DIM: usize>([a, b, c]: [[f64; DIM]; 3]) -> [Cross; 3] {
    [xy_cross(b, c), xy_cross(c, a), xy_cross(a, b)]
}

fn sphere_crosses([a, b, c, d]: [Point3; 4]) -> [Cross; 6] {
    [
        xy_cross(a, b),
        xy_cross(b, c),
        xy_cross(c, d),
        xy_cross(d, a),
        xy_cross(a, c),
        xy_cross(b, d),
    ]
}

fn sphere_volumes(
    [az, bz, cz, dz]: [f64; 4],
    [ab, bc, cd, da, ac, bd]: [f64; 6],
    reverse: impl Fn(f64) -> f64,
) -> [f64; 4] {
    [
        dot3([az, bz, cz], [bc, reverse(ac), ab]),
        dot3([bz, cz, dz], [cd, reverse(bd), bc]),
        dot3([cz, dz, az], [da, ac, cd]),
        dot3([dz, az, bz], [ab, bd, da]),
    ]
}

fn sphere_determinant([a, b, c, d]: [f64; 4], [abc, bcd, cda, dab]: [f64; 4]) -> f64 {
    (d * abc - c * dab) + (b * cda - a * bcd)
}

/// Returns a positive value for counter-clockwise `a, b, c`, a negative
/// value for clockwise `a, b, c`, and zero for collinear points.
///
/// # Panics
///
/// Panics if any coordinate is nonfinite.
#[inline]
pub fn orient2d(a: Point2, b: Point2, c: Point2) -> f64 {
    if !coordinates_in_range(2, [a, b, c].into_iter().flatten()) {
        return predicates_exact::orient2d(a, b, c);
    }

    let rows = translate([a, b], c);
    let cross = xy_cross(rows[0], rows[1]);
    let det = cross.value();
    let permanent = cross.size();
    if det.abs() > CCW_ERR_BOUND_A * permanent {
        return det;
    }
    adapt(
        rows,
        [a, b],
        c,
        permanent,
        [CCW_ERR_BOUND_B, CCW_ERR_BOUND_C],
        |[a, b]| cross_expansion(a, b),
        |[a, b], [da, db]| xy_cross_tail(a, b, da, db),
    )
}

/// Returns the sign of `det[b - a, c - a, d - a]` as a floating-point
/// value. A positive sign denotes a positively oriented tetrahedron.
///
/// # Panics
///
/// Panics if any coordinate is nonfinite.
#[inline]
pub fn orient3d(a: Point3, b: Point3, c: Point3, d: Point3) -> f64 {
    if !coordinates_in_range(3, [a, b, c, d].into_iter().flatten()) {
        return predicates_exact::orient3d(a, b, c, d);
    }

    let rows = translate([a, b, c], d);
    let cross = triangle_crosses(rows);
    let z = rows.map(|point| point[2]);
    let det = dot3(z, cross.map(Cross::value));
    let permanent = dot3(z.map(f64::abs), cross.map(Cross::size));
    if det.abs() > O3D_ERR_BOUND_A * permanent {
        return -det;
    }
    -adapt(
        rows,
        [a, b, c],
        d,
        permanent,
        [O3D_ERR_BOUND_B, O3D_ERR_BOUND_C],
        |[a, b, c]| volume_expansion(a, b, c),
        orient3d_correction,
    )
}

/// For counter-clockwise `a, b, c`, returns a positive value if `d` is
/// inside their circle, zero on the circle, and a negative value outside.
///
/// # Panics
///
/// Panics if any coordinate is nonfinite.
#[inline]
pub fn incircle(a: Point2, b: Point2, c: Point2, d: Point2) -> f64 {
    if !coordinates_in_range(4, [a, b, c, d].into_iter().flatten()) {
        return predicates_exact::incircle(a, b, c, d);
    }

    let rows = translate([a, b, c], d);
    let cross = triangle_crosses(rows);
    let lifts = rows.map(lift2);
    let det = dot3(lifts, cross.map(Cross::value));
    let permanent = dot3(lifts, cross.map(Cross::size));
    if det.abs() > IC_ERR_BOUND_A * permanent {
        return det;
    }
    adapt(
        rows,
        [a, b, c],
        d,
        permanent,
        [IC_ERR_BOUND_B, IC_ERR_BOUND_C],
        circle_expansion,
        incircle_correction,
    )
}

/// For positively oriented `a, b, c, d`, returns a positive value if `e`
/// is inside their sphere, zero on the sphere, and a negative value outside.
///
/// # Panics
///
/// Panics if any coordinate is nonfinite.
#[inline]
pub fn insphere(a: Point3, b: Point3, c: Point3, d: Point3, e: Point3) -> f64 {
    if !coordinates_in_range(5, [a, b, c, d, e].into_iter().flatten()) {
        return predicates_exact::insphere(a, b, c, d, e);
    }

    let rows = translate([a, b, c, d], e);
    let cross = sphere_crosses(rows);
    let z = rows.map(|point| point[2]);
    let lifts = rows.map(lift3);
    let volumes = sphere_volumes(z, cross.map(Cross::value), |x| -x);
    let det = sphere_determinant(lifts, volumes);
    let [abc, bcd, cda, dab] = sphere_volumes(z.map(f64::abs), cross.map(Cross::size), |x| x);
    let [alift, blift, clift, dlift] = lifts;
    let permanent = (dlift * abc + clift * dab) + (blift * cda + alift * bcd);
    if det.abs() > IS_ERR_BOUND_A * permanent {
        return -det;
    }
    -adapt(
        rows,
        [a, b, c, d],
        e,
        permanent,
        [IS_ERR_BOUND_B, IS_ERR_BOUND_C],
        sphere_expansion,
        insphere_correction,
    )
}

fn sign(det: f64) -> i8 {
    (det > 0.0) as i8 - (det < 0.0) as i8
}

/// Returns the exact sign of [`orient2d`] as `-1`, `0`, or `1`.
///
/// # Panics
///
/// Panics if any coordinate is nonfinite.
pub fn orient2d_sign(a: Point2, b: Point2, c: Point2) -> i8 {
    sign(orient2d(a, b, c))
}

/// Returns the exact sign of [`orient3d`] as `-1`, `0`, or `1`.
///
/// # Panics
///
/// Panics if any coordinate is nonfinite.
pub fn orient3d_sign(a: Point3, b: Point3, c: Point3, d: Point3) -> i8 {
    sign(orient3d(a, b, c, d))
}

/// Returns the exact sign of [`incircle`] as `-1`, `0`, or `1`.
///
/// # Panics
///
/// Panics if any coordinate is nonfinite.
pub fn incircle_sign(a: Point2, b: Point2, c: Point2, d: Point2) -> i8 {
    sign(incircle(a, b, c, d))
}

/// Returns the exact sign of [`insphere`] as `-1`, `0`, or `1`.
///
/// # Panics
///
/// Panics if any coordinate is nonfinite.
pub fn insphere_sign(a: Point3, b: Point3, c: Point3, d: Point3, e: Point3) -> i8 {
    sign(insphere(a, b, c, d, e))
}

fn orient3d_correction(rows: [Point3; 3], tails: [Point3; 3]) -> f64 {
    let [a, b, c] = rows;
    let [da, db, dc] = tails;
    let cross_tails = [
        xy_cross_tail(b, c, db, dc),
        xy_cross_tail(c, a, dc, da),
        xy_cross_tail(a, b, da, db),
    ];
    dot3_tail(
        rows.map(|point| point[2]),
        triangle_crosses(rows).map(Cross::value),
        tails.map(|point| point[2]),
        cross_tails,
    )
}

fn incircle_correction(rows: [Point2; 3], tails: [Point2; 3]) -> f64 {
    let [a, b, c] = rows;
    let [da, db, dc] = tails;
    let cross_tails = [
        xy_cross_tail(b, c, db, dc),
        xy_cross_tail(c, a, dc, da),
        xy_cross_tail(a, b, da, db),
    ];
    let lift_tails =
        std::array::from_fn(|i| 2.0 * (rows[i][0] * tails[i][0] + rows[i][1] * tails[i][1]));
    dot3_tail(
        rows.map(lift2),
        triangle_crosses(rows).map(Cross::value),
        lift_tails,
        cross_tails,
    )
}

fn insphere_correction(rows: [Point3; 4], tails: [Point3; 4]) -> f64 {
    let [a, b, c, d] = rows;
    let [da, db, dc, dd] = tails;
    let z = rows.map(|point| point[2]);
    let z_tails = tails.map(|point| point[2]);
    let lifts = rows.map(lift3);
    let lift_tails = std::array::from_fn(|i| 2.0 * dot3(rows[i], tails[i]));
    let crosses = sphere_crosses(rows).map(Cross::value);
    let cross_tails = [
        xy_cross_tail(a, b, da, db),
        xy_cross_tail(b, c, db, dc),
        xy_cross_tail(c, d, dc, dd),
        xy_cross_tail(d, a, dd, da),
        xy_cross_tail(a, c, da, dc),
        xy_cross_tail(b, d, db, dd),
    ];

    sphere_determinant(lifts, sphere_volumes(z, cross_tails, |x| -x))
        + sphere_determinant(lifts, sphere_volumes(z_tails, crosses, |x| -x))
        + sphere_determinant(lift_tails, sphere_volumes(z, crosses, |x| -x))
}

// Shared adaptive stages. Each predicate supplies its own determinant and
// first-order correction for the residuals of the translated coordinates.
#[cold]
fn adapt<const DIM: usize, const N: usize>(
    rows: [[f64; DIM]; N],
    points: [[f64; DIM]; N],
    origin: [f64; DIM],
    permanent: f64,
    [bound_b, bound_c]: [f64; 2],
    expand: impl Fn(&[[Expansion; DIM]; N]) -> Expansion,
    correction: impl Fn([[f64; DIM]; N], [[f64; DIM]; N]) -> f64,
) -> f64 {
    let heads = rows.map(|row| row.map(|head| grow_expansion(&[], head)));
    let det = estimate(&expand(&heads));
    if det.abs() > bound_b * permanent {
        return det;
    }

    let tails = points.map(|point| std::array::from_fn(|i| two_sum(point[i], -origin[i]).1));
    if tails.iter().flatten().all(|&tail| tail == 0.0) {
        return det;
    }

    let bound = bound_c * permanent + RESULT_ERR_BOUND * det.abs();
    let corrected = det + correction(rows, tails);
    if corrected.abs() > bound {
        return corrected;
    }

    let exact_rows = std::array::from_fn(|i| {
        std::array::from_fn(|j| grow_expansion(&[tails[i][j]], rows[i][j]))
    });
    // Nonoverlapping components are ordered from least to most significant.
    expand(&exact_rows).last().copied().unwrap_or(0.0)
}

// An empty expansion is exact zero. All other expansions store nonzero
// components in increasing order of magnitude.
type Expansion = Vec<f64>;

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_virtual = sum - a;
    let a_virtual = sum - b_virtual;
    let tail = (a - a_virtual) + (b - b_virtual);
    (sum, tail)
}

fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    (sum, b - (sum - a))
}

fn split(a: f64) -> (f64, f64) {
    let product = SPLITTER * a;
    let high = product - (product - a);
    (high, a - high)
}

fn two_product(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    let (a_high, a_low) = split(a);
    let (b_high, b_low) = split(b);
    let error = ((product - a_high * b_high) - a_low * b_high) - a_high * b_low;
    (product, a_low * b_low - error)
}

fn push_nonzero(expansion: &mut Expansion, value: f64) {
    if value != 0.0 {
        expansion.push(value);
    }
}

fn grow_expansion(expansion: &[f64], mut q: f64) -> Expansion {
    let mut result = Vec::with_capacity(expansion.len() + 1);
    for &component in expansion {
        let (sum, tail) = two_sum(q, component);
        push_nonzero(&mut result, tail);
        q = sum;
    }
    push_nonzero(&mut result, q);
    result
}

fn fast_expansion_sum_zeroelim(left: &[f64], right: &[f64]) -> Expansion {
    let mut result = Vec::with_capacity(left.len() + right.len());
    let mut left = left.iter().copied().peekable();
    let mut right = right.iter().copied().peekable();
    let mut merged = std::iter::from_fn(|| match (left.peek(), right.peek()) {
        (Some(&a), Some(&b)) if a.abs() <= b.abs() => left.next(),
        (_, Some(_)) => right.next(),
        _ => left.next(),
    });
    let Some(mut q) = merged.next() else {
        return result;
    };
    if let Some(component) = merged.next() {
        let (sum, tail) = fast_two_sum(component, q);
        push_nonzero(&mut result, tail);
        q = sum;
    }
    for component in merged {
        let (sum, tail) = two_sum(q, component);
        push_nonzero(&mut result, tail);
        q = sum;
    }
    push_nonzero(&mut result, q);
    result
}

fn scale_expansion_zeroelim(expansion: &[f64], factor: f64) -> Expansion {
    let Some((&first, rest)) = expansion.split_first() else {
        return Vec::new();
    };
    let mut result = Vec::with_capacity(expansion.len() * 2);
    let (mut q, tail) = two_product(first, factor);
    push_nonzero(&mut result, tail);
    for &component in rest {
        let (product, low) = two_product(component, factor);
        let (sum, tail) = two_sum(q, low);
        push_nonzero(&mut result, tail);
        let (high, tail) = fast_two_sum(product, sum);
        push_nonzero(&mut result, tail);
        q = high;
    }
    push_nonzero(&mut result, q);
    result
}

fn estimate(expansion: &[f64]) -> f64 {
    expansion.iter().sum()
}

fn multiply_expansions(left: &[f64], right: &[f64]) -> Expansion {
    left.iter().fold(Vec::new(), |product, &component| {
        fast_expansion_sum_zeroelim(&product, &scale_expansion_zeroelim(right, component))
    })
}

fn subtract_expansions(left: &[f64], right: &[f64]) -> Expansion {
    let negated: Expansion = right.iter().map(|&component| -component).collect();
    fast_expansion_sum_zeroelim(left, &negated)
}

fn cross_expansion<const DIM: usize>(a: &[Expansion; DIM], b: &[Expansion; DIM]) -> Expansion {
    subtract_expansions(
        &multiply_expansions(&a[0], &b[1]),
        &multiply_expansions(&a[1], &b[0]),
    )
}

fn lift_expansion(point: &[Expansion]) -> Expansion {
    point.iter().fold(Vec::new(), |lift, component| {
        fast_expansion_sum_zeroelim(&lift, &multiply_expansions(component, component))
    })
}

fn volume_expansion(a: &[Expansion; 3], b: &[Expansion; 3], c: &[Expansion; 3]) -> Expansion {
    let az_bc = multiply_expansions(&a[2], &cross_expansion(b, c));
    let bz_ca = multiply_expansions(&b[2], &cross_expansion(c, a));
    let cz_ab = multiply_expansions(&c[2], &cross_expansion(a, b));
    fast_expansion_sum_zeroelim(&fast_expansion_sum_zeroelim(&az_bc, &bz_ca), &cz_ab)
}

fn circle_expansion([a, b, c]: &[[Expansion; 2]; 3]) -> Expansion {
    let a_bc = multiply_expansions(&lift_expansion(a), &cross_expansion(b, c));
    let b_ca = multiply_expansions(&lift_expansion(b), &cross_expansion(c, a));
    let c_ab = multiply_expansions(&lift_expansion(c), &cross_expansion(a, b));
    fast_expansion_sum_zeroelim(&fast_expansion_sum_zeroelim(&a_bc, &b_ca), &c_ab)
}

fn sphere_expansion([a, b, c, d]: &[[Expansion; 3]; 4]) -> Expansion {
    let d_abc = multiply_expansions(&lift_expansion(d), &volume_expansion(a, b, c));
    let c_dab = multiply_expansions(&lift_expansion(c), &volume_expansion(d, a, b));
    let b_cda = multiply_expansions(&lift_expansion(b), &volume_expansion(c, d, a));
    let a_bcd = multiply_expansions(&lift_expansion(a), &volume_expansion(b, c, d));
    fast_expansion_sum_zeroelim(
        &subtract_expansions(&d_abc, &c_dab),
        &subtract_expansions(&b_cda, &a_bcd),
    )
}
