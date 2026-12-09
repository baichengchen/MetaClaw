//! One-dimensional polynomial families used by the hierarchical bases.
//!
//! Every function fills `val[0..=n]` (and derivative slices of the same
//! length) for degrees 0..=n. Slices must have length at least n + 1 and
//! n must be at most `MAX_DEGREE`. Scaled forms `p^S(x, t) = t^i p(x / t)` are
//! evaluated by recurrences without division by `t`, so they are valid at
//! `t = 0`.

/// Largest supported degree (H1 order 6 needs 6; margin for tests).
pub const MAX_DEGREE: usize = 24;

fn check(n: usize, lens: &[usize]) {
    assert!(n <= MAX_DEGREE, "polynomial degree above MAX_DEGREE");
    for &l in lens {
        assert!(l > n, "output slice shorter than n + 1");
    }
}

/// Legendre P_i(x) and dP_i/dx, i = 0..=n.
pub fn legendre_d(n: usize, x: f64, val: &mut [f64], dx: &mut [f64]) {
    check(n, &[val.len(), dx.len()]);
    val[0] = 1.0;
    dx[0] = 0.0;
    if n == 0 {
        return;
    }
    val[1] = x;
    dx[1] = 1.0;
    for i in 2..=n {
        let a = (2 * i - 1) as f64;
        let b = (i - 1) as f64;
        let c = i as f64;
        val[i] = (a * x * val[i - 1] - b * val[i - 2]) / c;
        dx[i] = (a * (val[i - 1] + x * dx[i - 1]) - b * dx[i - 2]) / c;
    }
}

/// Scaled Legendre S_i(x, t) = t^i P_i(x / t) and its partial derivatives.
pub fn scaled_legendre_d(
    n: usize,
    x: f64,
    t: f64,
    val: &mut [f64],
    dx: &mut [f64],
    dt: &mut [f64],
) {
    check(n, &[val.len(), dx.len(), dt.len()]);
    val[0] = 1.0;
    dx[0] = 0.0;
    dt[0] = 0.0;
    if n == 0 {
        return;
    }
    val[1] = x;
    dx[1] = 1.0;
    dt[1] = 0.0;
    let t2 = t * t;
    for i in 2..=n {
        let a = (2 * i - 1) as f64;
        let b = (i - 1) as f64;
        let c = i as f64;
        val[i] = (a * x * val[i - 1] - b * t2 * val[i - 2]) / c;
        dx[i] = (a * (val[i - 1] + x * dx[i - 1]) - b * t2 * dx[i - 2]) / c;
        dt[i] = (a * x * dt[i - 1] - b * (2.0 * t * val[i - 2] + t2 * dt[i - 2])) / c;
    }
}

/// Scaled integrated Legendre L_i^S(x, t) = t^i L_i(x / t), with
/// L_i(x) = (P_i(x) - P_{i-2}(x)) / (2i - 1), for i = 2..=n; entries 0 and 1
/// are set to zero. L_i^S vanishes at x = +-t (it contains the factor t^2 - x^2).
pub fn scaled_integrated_legendre_d(
    n: usize,
    x: f64,
    t: f64,
    val: &mut [f64],
    dx: &mut [f64],
    dt: &mut [f64],
) {
    check(n, &[val.len(), dx.len(), dt.len()]);
    let mut s = [0.0; MAX_DEGREE + 1];
    let mut sx = [0.0; MAX_DEGREE + 1];
    let mut st = [0.0; MAX_DEGREE + 1];
    scaled_legendre_d(n, x, t, &mut s, &mut sx, &mut st);
    val[0] = 0.0;
    dx[0] = 0.0;
    dt[0] = 0.0;
    if n >= 1 {
        val[1] = 0.0;
        dx[1] = 0.0;
        dt[1] = 0.0;
    }
    let t2 = t * t;
    for i in 2..=n {
        let d = (2 * i - 1) as f64;
        val[i] = (s[i] - t2 * s[i - 2]) / d;
        dx[i] = (sx[i] - t2 * sx[i - 2]) / d;
        dt[i] = (st[i] - 2.0 * t * s[i - 2] - t2 * st[i - 2]) / d;
    }
}

/// Jacobi P_i^(alpha, 0)(x) and d/dx, i = 0..=n (standard three-term recurrence).
pub fn jacobi_d(n: usize, alpha: f64, x: f64, val: &mut [f64], dx: &mut [f64]) {
    check(n, &[val.len(), dx.len()]);
    val[0] = 1.0;
    dx[0] = 0.0;
    if n == 0 {
        return;
    }
    val[1] = ((alpha + 2.0) * x + alpha) / 2.0;
    dx[1] = (alpha + 2.0) / 2.0;
    for i in 2..=n {
        let k = i as f64;
        let a = 2.0 * k * (k + alpha) * (2.0 * k + alpha - 2.0);
        let b = 2.0 * k + alpha - 1.0;
        let c1 = b * (2.0 * k + alpha) * (2.0 * k + alpha - 2.0);
        let c0 = b * alpha * alpha;
        let e = 2.0 * (k + alpha - 1.0) * (k - 1.0) * (2.0 * k + alpha);
        val[i] = ((c1 * x + c0) * val[i - 1] - e * val[i - 2]) / a;
        dx[i] = (c1 * val[i - 1] + (c1 * x + c0) * dx[i - 1] - e * dx[i - 2]) / a;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legendre_matches_closed_forms() {
        let (mut v, mut d) = ([0.0; 5], [0.0; 5]);
        legendre_d(4, 0.3, &mut v, &mut d);
        let x: f64 = 0.3;
        assert!((v[2] - (3.0 * x * x - 1.0) / 2.0).abs() < 1e-15);
        assert!((v[3] - (5.0 * x.powi(3) - 3.0 * x) / 2.0).abs() < 1e-15);
        assert!((d[3] - (15.0 * x * x - 3.0) / 2.0).abs() < 1e-14);
    }

    #[test]
    fn scaled_reduces_to_plain_at_unit_t_and_is_homogeneous() {
        let (mut a, mut ax, mut at) = ([0.0; 7], [0.0; 7], [0.0; 7]);
        let (mut p, mut px) = ([0.0; 7], [0.0; 7]);
        scaled_legendre_d(6, 0.4, 1.0, &mut a, &mut ax, &mut at);
        legendre_d(6, 0.4, &mut p, &mut px);
        for i in 0..=6 {
            assert!((a[i] - p[i]).abs() < 1e-14);
        }
        let (mut b, mut bx, mut bt) = ([0.0; 7], [0.0; 7], [0.0; 7]);
        scaled_legendre_d(6, 0.8, 2.0, &mut b, &mut bx, &mut bt);
        for i in 0..=6 {
            assert!((b[i] - 2f64.powi(i as i32) * a[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn integrated_legendre_vanishes_at_ends() {
        let (mut v, mut dx, mut dt) = ([0.0; 9], [0.0; 9], [0.0; 9]);
        scaled_integrated_legendre_d(8, 0.7, 0.7, &mut v, &mut dx, &mut dt);
        for item in v.iter().skip(2) {
            assert!(item.abs() < 1e-14);
        }
        scaled_integrated_legendre_d(8, -0.3, 0.3, &mut v, &mut dx, &mut dt);
        for item in v.iter().skip(2) {
            assert!(item.abs() < 1e-14);
        }
    }

    #[test]
    fn jacobi_alpha_zero_is_legendre() {
        let (mut j, mut jd, mut p, mut pd) = ([0.0; 6], [0.0; 6], [0.0; 6], [0.0; 6]);
        jacobi_d(5, 0.0, -0.45, &mut j, &mut jd);
        legendre_d(5, -0.45, &mut p, &mut pd);
        for i in 0..=5 {
            assert!((j[i] - p[i]).abs() < 1e-14);
            assert!((jd[i] - pd[i]).abs() < 1e-13);
        }
    }
}
