//! Exact geometric predicates by big-integer arithmetic (reference and fallback).
//!
//! Every finite f64 is m * 2^e with integer m; all coordinates of one call are
//! rescaled by the same power of two to big integers, so the determinant sign
//! is exact. Slow; `predicates` provides the fast adaptive versions with the
//! same signatures. Returned values carry the exact sign; their magnitude is
//! -1, 0 or 1. Nonfinite input panics (callers validate meshes first).
use crate::{Point2, Point3};
use num_bigint::BigInt;
use num_traits::{Float, Signed, Zero};

fn exact_ints(values: &[f64]) -> Vec<BigInt> {
    assert!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite predicate input"
    );
    let decoded: Vec<(u64, i16, i8)> = values.iter().map(|v| Float::integer_decode(*v)).collect();
    let emin = decoded
        .iter()
        .filter(|d| d.0 != 0)
        .map(|d| d.1)
        .min()
        .unwrap_or(0);
    decoded
        .iter()
        .map(|&(m, e, s)| {
            if m == 0 {
                return BigInt::zero();
            }
            let v = BigInt::from(m) << ((e - emin) as usize);
            if s < 0 { -v } else { v }
        })
        .collect()
}

fn sign(v: &BigInt) -> f64 {
    if v.is_zero() {
        0.0
    } else if v.is_positive() {
        1.0
    } else {
        -1.0
    }
}

fn det3(m: &[[BigInt; 3]; 3]) -> BigInt {
    &m[0][0] * (&m[1][1] * &m[2][2] - &m[1][2] * &m[2][1])
        - &m[0][1] * (&m[1][0] * &m[2][2] - &m[1][2] * &m[2][0])
        + &m[0][2] * (&m[1][0] * &m[2][1] - &m[1][1] * &m[2][0])
}

/// > 0 iff a, b, c are counter-clockwise.
pub fn orient2d(a: Point2, b: Point2, c: Point2) -> f64 {
    let v = exact_ints(&[a[0], a[1], b[0], b[1], c[0], c[1]]);
    let (bx, by, cx, cy) = (&v[2] - &v[0], &v[3] - &v[1], &v[4] - &v[0], &v[5] - &v[1]);
    sign(&(bx * cy - by * cx))
}

/// > 0 iff d lies strictly inside the circle through counter-clockwise a, b, c.
pub fn incircle(a: Point2, b: Point2, c: Point2, d: Point2) -> f64 {
    let v = exact_ints(&[a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]]);
    let row = |i: usize| {
        let x = &v[2 * i] - &v[6];
        let y = &v[2 * i + 1] - &v[7];
        let l = &x * &x + &y * &y;
        [x, y, l]
    };
    let m = [row(0), row(1), row(2)];
    sign(&det3(&m))
}

/// Sign of det[b - a, c - a, d - a]; > 0 iff (a, b, c, d) is a positive tetrahedron.
/// This is the OPPOSITE sign of Shewchuk's `orient3d`.
pub fn orient3d(a: Point3, b: Point3, c: Point3, d: Point3) -> f64 {
    let v = exact_ints(&[
        a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d[0], d[1], d[2],
    ]);
    let row = |i: usize| {
        [
            &v[3 * i] - &v[0],
            &v[3 * i + 1] - &v[1],
            &v[3 * i + 2] - &v[2],
        ]
    };
    let m = [row(1), row(2), row(3)];
    sign(&det3(&m))
}

/// > 0 iff e lies strictly inside the sphere through the positive tetrahedron (a, b, c, d).
pub fn insphere(a: Point3, b: Point3, c: Point3, d: Point3, e: Point3) -> f64 {
    let v = exact_ints(&[
        a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d[0], d[1], d[2], e[0], e[1], e[2],
    ]);
    let row = |i: usize| {
        let x = &v[3 * i] - &v[12];
        let y = &v[3 * i + 1] - &v[13];
        let z = &v[3 * i + 2] - &v[14];
        let l = &x * &x + &y * &y + &z * &z;
        [x, y, z, l]
    };
    let r = [row(0), row(1), row(2), row(3)];
    // 4x4 determinant by expansion along the last column.
    let minor = |skip: usize| {
        let rows: Vec<usize> = (0..4).filter(|&k| k != skip).collect();
        let m = [
            [
                r[rows[0]][0].clone(),
                r[rows[0]][1].clone(),
                r[rows[0]][2].clone(),
            ],
            [
                r[rows[1]][0].clone(),
                r[rows[1]][1].clone(),
                r[rows[1]][2].clone(),
            ],
            [
                r[rows[2]][0].clone(),
                r[rows[2]][1].clone(),
                r[rows[2]][2].clone(),
            ],
        ];
        det3(&m)
    };
    // det = sum_i (-1)^(i+3) r[i][3] * minor(i)
    let mut det = BigInt::zero();
    for (i, ri) in r.iter().enumerate() {
        let term = &ri[3] * minor(i);
        if (i + 3) % 2 == 0 {
            det += term;
        } else {
            det -= term;
        }
    }
    // det > 0 means outside for a positive tetrahedron (checked in tests).
    -sign(&det)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signs_of_reference_configurations() {
        assert_eq!(orient2d([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]), 1.0);
        assert_eq!(orient2d([0.0, 0.0], [1.0, 1.0], [2.0, 2.0]), 0.0);
        assert_eq!(
            incircle([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.3, 0.3]),
            1.0
        );
        assert_eq!(
            incircle([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]),
            0.0
        );
        assert_eq!(
            incircle([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 3.0]),
            -1.0
        );
        let (o, x, y, z) = ([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        assert_eq!(orient3d(o, x, y, z), 1.0);
        assert_eq!(orient3d(o, y, x, z), -1.0);
        assert_eq!(insphere(o, x, y, z, [0.25, 0.25, 0.25]), 1.0);
        assert_eq!(insphere(o, x, y, z, [3.0, 3.0, 3.0]), -1.0);
        assert_eq!(insphere(o, x, y, z, [1.0, 1.0, 0.0]), 0.0);
    }

    #[test]
    fn exact_on_nearly_degenerate_input() {
        let a = [0.5, 0.5];
        let b = [12.0, 12.0];
        let c = [24.0, 24.0];
        assert_eq!(orient2d(a, b, c), 0.0);
        let c2 = [24.0, 24.0 + f64::EPSILON * 32.0];
        assert_eq!(orient2d(a, b, c2), 1.0);
    }
}
