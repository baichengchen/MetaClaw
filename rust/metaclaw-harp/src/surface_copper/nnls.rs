//! Lawson-Hanson nonnegative least squares (Solving Least Squares Problems,
//! 1974/1995, algorithm NNLS with H12 Householder and G1 Givens updates).
//!
//! SciPy 1.17 `optimize.nnls` runs a C translation of the same active-set
//! algorithm through its bundled BLAS, so the active set and solution agree
//! while the last bits follow each implementation's summation order.

use super::{Result, refuse};
use crate::Error;

const FACTOR: f64 = 0.01;

/// H12 construction (mode 1) on column `u`, pivot `p`, rows `l1..m`.
/// Returns `up`; the pivot element is overwritten as in the original.
fn h12_construct(u: &mut [f64], p: usize, l1: usize) -> Option<f64> {
    let m = u.len();
    if p >= l1 || l1 >= m {
        return None;
    }
    let mut cl = u[p].abs();
    for value in &u[l1..m] {
        cl = cl.max(value.abs());
    }
    if cl <= 0. {
        return None;
    }
    let clinv = 1. / cl;
    let mut sm = (u[p] * clinv).powi(2);
    for value in &u[l1..m] {
        sm += (value * clinv).powi(2);
    }
    cl *= sm.sqrt();
    if u[p] > 0. {
        cl = -cl;
    }
    let up = u[p] - cl;
    u[p] = cl;
    Some(up)
}

/// H12 application (mode 2) of the transformation stored in `u` to `c`.
fn h12_apply(u: &[f64], p: usize, l1: usize, up: f64, c: &mut [f64]) {
    let m = u.len();
    if p >= l1 || l1 >= m || u[p].abs() <= 0. {
        return;
    }
    let b = up * u[p];
    if b >= 0. {
        return;
    }
    let b = 1. / b;
    let mut sm = c[p] * up;
    for i in l1..m {
        sm += c[i] * u[i];
    }
    if sm == 0. {
        return;
    }
    sm *= b;
    c[p] += sm * up;
    for i in l1..m {
        c[i] += sm * u[i];
    }
}

/// G1 Givens rotation: returns `(c, s, sig)`.
fn g1(a: f64, b: f64) -> (f64, f64, f64) {
    if a.abs() > b.abs() {
        let xr = b / a;
        let yr = (1. + xr * xr).sqrt();
        let c = (1. / yr).copysign(a);
        (c, c * xr, a.abs() * yr)
    } else if b != 0. {
        let xr = a / b;
        let yr = (1. + xr * xr).sqrt();
        let s = (1. / yr).copysign(b);
        (s * xr, s, b.abs() * yr)
    } else {
        (0., 1., 0.)
    }
}

/// Back substitution for the `nsetp` passive coefficients into `zz`.
fn solve_triangular(a: &[f64], m: usize, index: &[usize], nsetp: usize, zz: &mut [f64]) {
    let mut jj = 0;
    for l in 0..nsetp {
        let ip = nsetp - 1 - l;
        if l != 0 {
            let carried = zz[ip + 1];
            for ii in 0..=ip {
                zz[ii] -= a[jj * m + ii] * carried;
            }
        }
        jj = index[ip];
        zz[ip] /= a[jj * m + ip];
    }
}

/// `argmin ||A x - b||, x >= 0` for a row-major `m x n` matrix. Returns the
/// solution and residual 2-norm. Exceeding `maxiter` secondary iterations is
/// a refusal, as SciPy raises; `maxiter == 0` means SciPy's default `3 n`.
pub fn nnls(
    a_rows: &[f64],
    m: usize,
    n: usize,
    b: &[f64],
    maxiter: usize,
) -> Result<(Vec<f64>, f64)> {
    if m == 0 || n == 0 || a_rows.len() != m * n || b.len() != m {
        return Err(refuse(
            Error::Shape,
            "NNLS requires a nonempty m x n matrix and length-m vector",
        ));
    }
    if a_rows.iter().chain(b).any(|v| !v.is_finite()) {
        return Err(refuse(
            Error::NonFinite,
            "array must not contain infs or NaNs",
        ));
    }
    let maxiter = if maxiter == 0 { 3 * n } else { maxiter };
    // Column-major working copy: a[j * m + i].
    let mut a = vec![0.; m * n];
    for i in 0..m {
        for j in 0..n {
            a[j * m + i] = a_rows[i * n + j];
        }
    }
    let mut b = b.to_vec();
    let mut x = vec![0.; n];
    let mut w = vec![0.; n];
    let mut zz = vec![0.; m];
    let mut index: Vec<usize> = (0..n).collect();
    // Zero-based: passive set P = index[..iz1], zero set Z = index[iz1..n].
    let mut iz1 = 0usize;
    let mut nsetp = 0usize;
    let mut iter = 0usize;
    'main: while iz1 < n && nsetp < m {
        let npp1 = nsetp;
        for &j in &index[iz1..n] {
            let mut sm = 0.;
            for l in npp1..m {
                sm += a[j * m + l] * b[l];
            }
            w[j] = sm;
        }
        let (iz, j, up) = loop {
            let mut wmax = 0.;
            let mut izmax = usize::MAX;
            for iz in iz1..n {
                let j = index[iz];
                if w[j] > wmax {
                    wmax = w[j];
                    izmax = iz;
                }
            }
            if wmax <= 0. {
                break 'main;
            }
            let j = index[izmax];
            let asave = a[j * m + npp1];
            let constructed = h12_construct(&mut a[j * m..(j + 1) * m], npp1, npp1 + 1);
            let mut unorm = 0.;
            for l in 0..nsetp {
                unorm += a[j * m + l] * a[j * m + l];
            }
            unorm = unorm.sqrt();
            if (unorm + a[j * m + npp1].abs() * FACTOR) - unorm > 0. {
                zz.copy_from_slice(&b);
                let up = constructed.unwrap_or(0.);
                if constructed.is_some() {
                    h12_apply(&a[j * m..(j + 1) * m], npp1, npp1 + 1, up, &mut zz);
                }
                if zz[npp1] / a[j * m + npp1] > 0. {
                    break (izmax, j, up);
                }
            }
            a[j * m + npp1] = asave;
            w[j] = 0.;
        };
        b.copy_from_slice(&zz);
        index[iz] = index[iz1];
        index[iz1] = j;
        iz1 += 1;
        nsetp = npp1 + 1;
        let next = nsetp;
        let householder = a[j * m..(j + 1) * m].to_vec();
        for jz in iz1..n {
            let jj = index[jz];
            h12_apply(
                &householder,
                nsetp - 1,
                next,
                up,
                &mut a[jj * m..(jj + 1) * m],
            );
        }
        for l in next..m {
            a[j * m + l] = 0.;
        }
        w[j] = 0.;
        solve_triangular(&a, m, &index, nsetp, &mut zz);
        // Secondary loop: restore feasibility of the passive coefficients.
        loop {
            iter += 1;
            if iter > maxiter {
                return Err(refuse(
                    Error::DecompositionDidNotConverge,
                    "Maximum number of iterations reached.",
                ));
            }
            let mut alpha = 2.;
            let mut jj = usize::MAX;
            for ip in 0..nsetp {
                let l = index[ip];
                if zz[ip] <= 0. {
                    let t = -x[l] / (zz[ip] - x[l]);
                    if alpha > t {
                        alpha = t;
                        jj = ip;
                    }
                }
            }
            if alpha == 2. {
                break;
            }
            for ip in 0..nsetp {
                let l = index[ip];
                x[l] += alpha * (zz[ip] - x[l]);
            }
            let mut i = index[jj];
            loop {
                x[i] = 0.;
                for jn in jj + 1..nsetp {
                    let ii = index[jn];
                    index[jn - 1] = ii;
                    let (cc, ss, sig) = g1(a[ii * m + jn - 1], a[ii * m + jn]);
                    a[ii * m + jn - 1] = sig;
                    a[ii * m + jn] = 0.;
                    for l in 0..n {
                        if l != ii {
                            let temp = a[l * m + jn - 1];
                            let below = a[l * m + jn];
                            a[l * m + jn - 1] = cc * temp + ss * below;
                            a[l * m + jn] = -ss * temp + cc * below;
                        }
                    }
                    let temp = b[jn - 1];
                    b[jn - 1] = cc * temp + ss * b[jn];
                    b[jn] = -ss * temp + cc * b[jn];
                }
                nsetp -= 1;
                iz1 -= 1;
                index[iz1] = i;
                // Coefficients made nonpositive by round-off move to Z too.
                match (0..nsetp).find(|&p| x[index[p]] <= 0.) {
                    Some(p) => {
                        jj = p;
                        i = index[p];
                    }
                    None => break,
                }
            }
            zz.copy_from_slice(&b);
            solve_triangular(&a, m, &index, nsetp, &mut zz);
        }
        for ip in 0..nsetp {
            x[index[ip]] = zz[ip];
        }
    }
    let mut sm = 0.;
    for value in &b[nsetp.min(m)..] {
        sm += value * value;
    }
    Ok((x, sm.sqrt()))
}
