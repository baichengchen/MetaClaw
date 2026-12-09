//! NumPy-compatible numerical kernels used by the Python reference.

/// `numpy.add.reduce` of a contiguous float64 array: identity plus the
/// 8-accumulator pairwise summation with 128-element blocks.
pub(crate) fn pairwise_sum(values: &[f64]) -> f64 {
    0. + pairwise(values)
}

fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.;
        for x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for (j, acc) in r.iter_mut().enumerate() {
                *acc += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// `numpy.isclose` for finite operands.
pub(crate) fn isclose(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    (a - b).abs() <= atol + rtol * b.abs()
}

/// `numpy.linspace(start, stop, num)` with an endpoint.
pub(crate) fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 1 {
        return vec![start];
    }
    let div = (num - 1) as f64;
    let step = (stop - start) / div;
    let mut y: Vec<f64> = if step == 0. {
        (0..num)
            .map(|i| i as f64 / div * (stop - start) + start)
            .collect()
    } else {
        (0..num).map(|i| i as f64 * step + start).collect()
    };
    y[num - 1] = stop;
    y
}

/// `numpy.polynomial.legendre.legval` for one abscissa (Clenshaw recursion).
fn legval(x: f64, c: &[f64]) -> f64 {
    let (c0, c1) = match c.len() {
        1 => (c[0], 0.),
        2 => (c[0], c[1]),
        len => {
            let mut nd = len;
            let mut c0 = c[len - 2];
            let mut c1 = c[len - 1];
            for i in 3..=len {
                let tmp = c0;
                nd -= 1;
                let n = nd as f64;
                c0 = c[len - i] - (c1 * (n - 1.)) / n;
                c1 = tmp + (c1 * x * (2. * n - 1.)) / n;
            }
            (c0, c1)
        }
    };
    c0 + c1 * x
}

/// `numpy.polynomial.legendre.legder(c)` (first derivative, unit scale).
fn legder(c: &[f64]) -> Vec<f64> {
    let mut c = c.to_vec();
    let mut n = c.len();
    if n <= 1 {
        return vec![c[0] * 0.];
    }
    n -= 1;
    let mut der = vec![0.; n];
    for j in (3..=n).rev() {
        der[j - 1] = (2 * j - 1) as f64 * c[j];
        c[j - 2] += c[j];
    }
    if n > 1 {
        der[1] = 3. * c[2];
    }
    der[0] = c[1];
    der
}

/// Converged ascending roots of the Legendre polynomial `P_deg`.
///
/// This replaces NumPy's symmetric companion eigenvalue solve (LAPACK). The
/// subsequent Newton step, weights, symmetrization and scaling are NumPy's.
fn legendre_roots(deg: usize) -> Vec<f64> {
    let n = deg as f64;
    let mut roots = Vec::with_capacity(deg);
    for i in 0..deg {
        let mut x = (core::f64::consts::PI * (i as f64 + 0.75) / (n + 0.5)).cos();
        for _ in 0..100 {
            let (mut p0, mut p1) = (1., x);
            for k in 2..=deg {
                let k = k as f64;
                let p2 = ((2. * k - 1.) * x * p1 - (k - 1.) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            let p = if deg == 0 { 1. } else { p1 };
            let dp = n * (x * p - p0) / (x * x - 1.);
            let dx = p / dp;
            x -= dx;
            if dx.abs() <= 1e-17 {
                break;
            }
        }
        roots.push(x);
    }
    roots.sort_by(f64::total_cmp);
    roots
}

/// `numpy.polynomial.legendre.leggauss(deg)` nodes and weights.
pub(crate) fn leggauss(deg: usize) -> (Vec<f64>, Vec<f64>) {
    let mut c = vec![0.; deg + 1];
    c[deg] = 1.;
    let mut x = legendre_roots(deg);
    let dc = legder(&c);
    let dy: Vec<f64> = x.iter().map(|&v| legval(v, &c)).collect();
    let mut df: Vec<f64> = x.iter().map(|&v| legval(v, &dc)).collect();
    for i in 0..deg {
        x[i] -= dy[i] / df[i];
    }
    let mut fm: Vec<f64> = x.iter().map(|&v| legval(v, &c[1..])).collect();
    let fmax = fm.iter().fold(0f64, |m, v| m.max(v.abs()));
    let dmax = df.iter().fold(0f64, |m, v| m.max(v.abs()));
    fm.iter_mut().for_each(|v| *v /= fmax);
    df.iter_mut().for_each(|v| *v /= dmax);
    let w: Vec<f64> = fm.iter().zip(&df).map(|(f, d)| 1. / (f * d)).collect();
    let mut w: Vec<f64> = (0..deg).map(|i| (w[i] + w[deg - 1 - i]) / 2.).collect();
    let x: Vec<f64> = (0..deg).map(|i| (x[i] - x[deg - 1 - i]) / 2.).collect();
    let scale = 2. / pairwise_sum(&w);
    w.iter_mut().for_each(|v| *v *= scale);
    (x, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_matches_exact_small_sums() {
        let v: Vec<f64> = (0..300).map(|i| i as f64).collect();
        assert_eq!(pairwise_sum(&v), 44850.);
        assert_eq!(pairwise_sum(&[]), 0.);
    }

    #[test]
    fn gauss_integrates_polynomials() {
        for deg in 1..=16 {
            let (x, w) = leggauss(deg);
            let integral: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(2)).sum();
            if deg >= 2 {
                assert!((integral - 2. / 3.).abs() < 1e-14, "{deg}");
            }
            assert!((w.iter().sum::<f64>() - 2.).abs() < 1e-14);
        }
    }
}
