//! `scipy.optimize.least_squares` as the Filter Studio sources call it.
//!
//! * `method='trf'` with bounds (the `_polish` call): `least_squares` -> `make_strictly_feasible`
//!   -> `trf_bounds` with `tr_solver='exact'`, `x_scale='jac'`, translated from
//!   `scipy/optimize/_lsq/{least_squares.py, trf.py, common.py}`.  SciPy takes the thin SVD of the
//!   augmented Jacobian from LAPACK (`gesdd`); this port uses its own Householder QR followed by
//!   one-sided Jacobi on R instead.  The two factorizations are not bit-identical; the size of the
//!   resulting differences is measured by `tests/filter_search.rs` and the ignored oracle tests
//!   below, not assumed.  Termination statuses are SciPy's (-1 .. 4).
//! * `method='lm'` (the coupling-matrix fit): `call_minpack` -> MINPACK `lmder` with `factor=100`;
//!   the source passes no `x_scale`, which in the pinned SciPy 1.17.1 (`least_squares.py`
//!   `check_x_scale` / `call_minpack`, changed in 1.16.0) means `diag=None`, i.e. MINPACK mode 1
//!   (Jacobian column-norm scaling).  `lmpar`, `qrfac`, `qrsolv` and `enorm` are translated from
//!   the MINPACK Fortran routines of the same names.  MINPACK `info` is mapped to SciPy statuses
//!   with `FROM_MINPACK_TO_COMMON`.
//!
//! Residual and Jacobian callbacks return `Err` to abort (the studio's stop/deadline signal or a
//! model-domain error); the error is returned unchanged.
//!
//! Third-party notices for the translated code (they must also accompany distributed binaries;
//! texts reproduced here for source redistribution, to be checked against the upstream files when
//! they are added to the workspace's third-party notices):
//!
//! ```text
//! SciPy (scipy/optimize/_lsq: least_squares.py, trf.py, common.py)
//! Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
//! All rights reserved.
//!
//! Redistribution and use in source and binary forms, with or without modification, are permitted
//! provided that the following conditions are met:
//! 1. Redistributions of source code must retain the above copyright notice, this list of
//!    conditions and the following disclaimer.
//! 2. Redistributions in binary form must reproduce the above copyright notice, this list of
//!    conditions and the following disclaimer in the documentation and/or other materials provided
//!    with the distribution.
//! 3. Neither the name of the copyright holder nor the names of its contributors may be used to
//!    endorse or promote products derived from this software without specific prior written
//!    permission.
//! THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
//! IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
//! FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
//! CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//! DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
//! DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
//! IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
//! OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//!
//! MINPACK (lmder, lmpar, qrfac, qrsolv, enorm)
//! Minpack Copyright Notice (1999) University of Chicago.  All rights reserved
//!
//! Redistribution and use in source and binary forms, with or without modification, are permitted
//! provided that the following conditions are met:
//! 1. Redistributions of source code must retain the above copyright notice, this list of
//!    conditions and the following disclaimer.
//! 2. Redistributions in binary form must reproduce the above copyright notice, this list of
//!    conditions and the following disclaimer in the documentation and/or other materials provided
//!    with the distribution.
//! 3. The end-user documentation included with the redistribution, if any, must include the
//!    following acknowledgment:
//!       "This product includes software developed by the University of Chicago, as Operator of
//!       Argonne National Laboratory.
//!    Alternately, this acknowledgment may appear in the software itself, if and wherever such
//!    third-party acknowledgments normally appear.
//! 4. WARRANTY DISCLAIMER. THE SOFTWARE IS SUPPLIED "AS IS" WITHOUT WARRANTY OF ANY KIND. THE
//!    COPYRIGHT HOLDER, THE UNITED STATES, THE UNITED STATES DEPARTMENT OF ENERGY, AND THEIR
//!    EMPLOYEES: (1) DISCLAIM ANY WARRANTIES, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY
//!    IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE OR
//!    NON-INFRINGEMENT, (2) DO NOT ASSUME ANY LEGAL LIABILITY OR RESPONSIBILITY FOR THE ACCURACY,
//!    COMPLETENESS, OR USEFULNESS OF THE SOFTWARE, (3) DO NOT REPRESENT THAT USE OF THE SOFTWARE
//!    WOULD NOT INFRINGE PRIVATELY OWNED RIGHTS, (4) DO NOT WARRANT THAT THE SOFTWARE WILL FUNCTION
//!    UNINTERRUPTED, THAT IT IS ERROR-FREE OR THAT ANY ERRORS WILL BE CORRECTED.
//! 5. LIMITATION OF LIABILITY. IN NO EVENT WILL THE COPYRIGHT HOLDER, THE UNITED STATES, THE UNITED
//!    STATES DEPARTMENT OF ENERGY, OR THEIR EMPLOYEES: BE LIABLE FOR ANY INDIRECT, INCIDENTAL,
//!    CONSEQUENTIAL, SPECIAL OR PUNITIVE DAMAGES OF ANY KIND OR NATURE, INCLUDING BUT NOT LIMITED TO
//!    LOSS OF PROFITS OR LOSS OF DATA, FOR ANY REASON WHATSOEVER, WHETHER SUCH LIABILITY IS ASSERTED
//!    ON THE BASIS OF CONTRACT, TORT (INCLUDING NEGLIGENCE OR STRICT LIABILITY), OR OTHERWISE, EVEN
//!    IF ANY OF SAID PARTIES HAS BEEN ADVISED OF THE POSSIBILITY OF SUCH LOSS OR DAMAGES.
//! ```

pub(crate) type Fun<'a> = dyn FnMut(&[f64]) -> Result<Vec<f64>, String> + 'a;
pub(crate) type Jac<'a> = dyn FnMut(&[f64]) -> Result<Vec<Vec<f64>>, String> + 'a;

const EPS: f64 = f64::EPSILON;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |acc, (x, y)| acc + x * y)
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn norm_inf(a: &[f64]) -> f64 {
    a.iter().fold(0.0f64, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v.abs()) })
}

fn matvec(j: &[Vec<f64>], s: &[f64]) -> Vec<f64> {
    j.iter().map(|row| dot(row, s)).collect()
}

fn mat_t_vec(j: &[Vec<f64>], f: &[f64]) -> Vec<f64> {
    let n = j.first().map_or(0, Vec::len);
    let mut g = vec![0.0; n];
    for (row, fi) in j.iter().zip(f) {
        for (gk, jk) in g.iter_mut().zip(row) {
            *gk += jk * fi;
        }
    }
    g
}

/// Result of a least-squares run.
#[derive(Clone, Debug)]
pub(crate) struct LsqResult {
    pub x: Vec<f64>,
    pub fun: Vec<f64>,
    #[allow(dead_code)]
    pub cost: f64,
    pub status: i32,
    pub nfev: usize,
}

// ---------------------------------------------------------------------------
// common.py helpers
// ---------------------------------------------------------------------------

fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter().zip(lb).zip(ub).all(|((x, l), u)| x >= l && x <= u)
}

/// `find_active_constraints(x, lb, ub, rtol)`.
fn find_active_constraints(x: &[f64], lb: &[f64], ub: &[f64], rtol: f64) -> Vec<i32> {
    let mut active = vec![0; x.len()];
    for i in 0..x.len() {
        if rtol == 0.0 {
            if x[i] <= lb[i] {
                active[i] = -1;
            }
            if x[i] >= ub[i] {
                active[i] = 1;
            }
            continue;
        }
        let lower_dist = x[i] - lb[i];
        let upper_dist = ub[i] - x[i];
        let lower_threshold = rtol * 1f64.max(lb[i].abs());
        let upper_threshold = rtol * 1f64.max(ub[i].abs());
        if lb[i].is_finite() && lower_dist <= upper_dist.min(lower_threshold) {
            active[i] = -1;
        }
        if ub[i].is_finite() && upper_dist <= lower_dist.min(upper_threshold) {
            active[i] = 1;
        }
    }
    active
}

fn next_after(x: f64, toward: f64) -> f64 {
    if x.is_nan() || toward.is_nan() {
        return f64::NAN;
    }
    if x == toward {
        return toward;
    }
    if x == 0.0 {
        let tiny = f64::from_bits(1);
        return if toward > 0.0 { tiny } else { -tiny };
    }
    let bits = x.to_bits();
    let up = (toward > x) == (x > 0.0);
    f64::from_bits(if up { bits + 1 } else { bits - 1 })
}

/// `make_strictly_feasible(x, lb, ub, rstep)`.
fn make_strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let mut x_new = x.to_vec();
    let active = find_active_constraints(x, lb, ub, rstep);
    for i in 0..x.len() {
        if active[i] == -1 {
            x_new[i] = if rstep == 0.0 { next_after(lb[i], ub[i]) } else { lb[i] + rstep * 1f64.max(lb[i].abs()) };
        } else if active[i] == 1 {
            x_new[i] = if rstep == 0.0 { next_after(ub[i], lb[i]) } else { ub[i] - rstep * 1f64.max(ub[i].abs()) };
        }
        if x_new[i] < lb[i] || x_new[i] > ub[i] {
            x_new[i] = 0.5 * (lb[i] + ub[i]);
        }
    }
    x_new
}

/// `CL_scaling_vector(x, g, lb, ub)`.
fn cl_scaling_vector(x: &[f64], g: &[f64], lb: &[f64], ub: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![1.0; x.len()];
    let mut dv = vec![0.0; x.len()];
    for i in 0..x.len() {
        if g[i] < 0.0 && ub[i].is_finite() {
            v[i] = ub[i] - x[i];
            dv[i] = -1.0;
        }
        if g[i] > 0.0 && lb[i].is_finite() {
            v[i] = x[i] - lb[i];
            dv[i] = 1.0;
        }
    }
    (v, dv)
}

/// `compute_jac_scale(J, scale_inv_old)`.
fn compute_jac_scale(j: &[Vec<f64>], old: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let n = j.first().map_or(0, Vec::len);
    let mut scale_inv = vec![0.0; n];
    for row in j {
        for (s, v) in scale_inv.iter_mut().zip(row) {
            *s += v * v;
        }
    }
    for (k, s) in scale_inv.iter_mut().enumerate() {
        *s = s.sqrt();
        match old {
            None => {
                if *s == 0.0 {
                    *s = 1.0;
                }
            }
            Some(prev) => {
                *s = if s.is_nan() || prev[k].is_nan() { f64::NAN } else { s.max(prev[k]) };
            }
        }
    }
    (scale_inv.iter().map(|s| 1.0 / s).collect(), scale_inv)
}

/// `evaluate_quadratic(J, g, s, diag)`.
fn evaluate_quadratic(j: &[Vec<f64>], g: &[f64], s: &[f64], diag: &[f64]) -> f64 {
    let js = matvec(j, s);
    let mut q = dot(&js, &js);
    let sd: Vec<f64> = s.iter().zip(diag).map(|(a, b)| a * b).collect();
    q += dot(&sd, s);
    let l = dot(s, g);
    0.5 * q + l
}

/// `build_quadratic_1d(J, g, s, diag, s0)` -> (a, b, c).
fn build_quadratic_1d(j: &[Vec<f64>], g: &[f64], s: &[f64], diag: &[f64], s0: Option<&[f64]>) -> (f64, f64, f64) {
    let v = matvec(j, s);
    let mut a = dot(&v, &v);
    let sd: Vec<f64> = s.iter().zip(diag).map(|(x, d)| x * d).collect();
    a += dot(&sd, s);
    a *= 0.5;
    let mut b = dot(g, s);
    let mut c = 0.0;
    if let Some(s0) = s0 {
        let u = matvec(j, s0);
        b += dot(&u, &v);
        c = 0.5 * dot(&u, &u) + dot(g, s0);
        let s0d: Vec<f64> = s0.iter().zip(diag).map(|(x, d)| x * d).collect();
        b += dot(&s0d, s);
        c += 0.5 * dot(&s0d, s0);
    }
    (a, b, c)
}

/// `minimize_quadratic_1d(a, b, lb, ub, c)` -> (t, y).
fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut t = vec![lb, ub];
    if a != 0.0 {
        let extremum = -0.5 * b / a;
        if lb < extremum && extremum < ub {
            t.push(extremum);
        }
    }
    let y: Vec<f64> = t.iter().map(|&ti| ti * (a * ti + b) + c).collect();
    let mut k = 0;
    for i in 1..y.len() {
        if y[k].is_nan() {
            break;
        }
        if y[i].is_nan() || y[i] < y[k] {
            k = i;
        }
    }
    (t[k], y[k])
}

/// `step_size_to_bound(x, s, lb, ub)` -> (min_step, hits).
fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i32>) {
    let steps: Vec<f64> = (0..x.len())
        .map(|i| {
            if s[i] != 0.0 {
                let a = (lb[i] - x[i]) / s[i];
                let b = (ub[i] - x[i]) / s[i];
                if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
            } else {
                f64::INFINITY
            }
        })
        .collect();
    let mut min_step = f64::INFINITY;
    for &v in &steps {
        if v.is_nan() {
            min_step = f64::NAN;
            break;
        }
        min_step = min_step.min(v);
    }
    let hits = (0..x.len())
        .map(|i| if steps[i] == min_step { if s[i] > 0.0 { 1 } else if s[i] < 0.0 { -1 } else { 0 } } else { 0 })
        .collect();
    (min_step, hits)
}

/// `intersect_trust_region(x, s, Delta)` -> (t_neg, t_pos).
fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> Result<(f64, f64), String> {
    let a = dot(s, s);
    if a == 0.0 {
        return Err("`s` is zero.".into());
    }
    let b = dot(x, s);
    let c = dot(x, x) - delta * delta;
    if c > 0.0 {
        return Err("`x` is not within the trust region.".into());
    }
    let d = (b * b - a * c).sqrt();
    let q = -(b + d.copysign(b));
    let t1 = q / a;
    let t2 = c / q;
    Ok(if t1 < t2 { (t1, t2) } else { (t2, t1) })
}

/// `update_tr_radius` -> (Delta, ratio).
fn update_tr_radius(delta: f64, actual: f64, predicted: f64, step_norm: f64, bound_hit: bool) -> (f64, f64) {
    let ratio = if predicted > 0.0 {
        actual / predicted
    } else if predicted == actual && actual == 0.0 {
        1.0
    } else {
        0.0
    };
    let mut delta = delta;
    if ratio < 0.25 {
        delta = 0.25 * step_norm;
    } else if ratio > 0.75 && bound_hit {
        delta *= 2.0;
    }
    (delta, ratio)
}

/// `check_termination(dF, F, dx_norm, x_norm, ratio, ftol, xtol)`.
fn check_termination(df: f64, f: f64, dx_norm: f64, x_norm: f64, ratio: f64, ftol: f64, xtol: f64) -> Option<i32> {
    let ftol_satisfied = df < ftol * f && ratio > 0.25;
    let xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    match (ftol_satisfied, xtol_satisfied) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Thin SVD of the augmented Jacobian: (s descending, V, U^T f)
// ---------------------------------------------------------------------------

/// Householder QR of `a` (rows >= cols) applied to `f`; returns (R, (Q^T f)[..n]).
fn householder_qr(mut a: Vec<Vec<f64>>, mut f: Vec<f64>) -> (Vec<Vec<f64>>, Vec<f64>) {
    let m = a.len();
    let n = a.first().map_or(0, Vec::len);
    for k in 0..n.min(m) {
        let mut alpha = 0.0;
        for row in a.iter().skip(k) {
            alpha += row[k] * row[k];
        }
        alpha = alpha.sqrt();
        if alpha == 0.0 {
            continue;
        }
        if a[k][k] > 0.0 {
            alpha = -alpha;
        }
        // v = a[k:, k] - alpha e_k
        let mut v: Vec<f64> = a.iter().skip(k).map(|row| row[k]).collect();
        v[0] -= alpha;
        let vnorm2 = dot(&v, &v);
        if vnorm2 == 0.0 {
            continue;
        }
        for j in k..n {
            let mut s = 0.0;
            for (vi, row) in v.iter().zip(a.iter().skip(k)) {
                s += vi * row[j];
            }
            let t = 2.0 * s / vnorm2;
            for (vi, row) in v.iter().zip(a.iter_mut().skip(k)) {
                row[j] -= t * vi;
            }
        }
        let mut s = 0.0;
        for (i, vi) in v.iter().enumerate() {
            s += vi * f[k + i];
        }
        let t = 2.0 * s / vnorm2;
        for (i, vi) in v.iter().enumerate() {
            f[k + i] -= t * vi;
        }
    }
    let r: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if j >= i && i < m { a[i][j] } else { 0.0 }).collect()).collect();
    (r, f[..n.min(m)].to_vec())
}

/// SVD pieces of `a` used by the trust-region solver: singular values (descending), V (columns are
/// right singular vectors, row-major n x n) and `U^T f`.
fn svd_projection(a: Vec<Vec<f64>>, f: Vec<f64>) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let n = a.first().map_or(0, Vec::len);
    let (r, qtf) = householder_qr(a, f);
    // One-sided Jacobi on the columns of R: W = R V with orthogonal columns.
    let mut w: Vec<Vec<f64>> = (0..n).map(|j| (0..n).map(|i| r[i][j]).collect()).collect(); // columns
    let mut v: Vec<Vec<f64>> = (0..n).map(|j| (0..n).map(|i| if i == j { 1.0 } else { 0.0 }).collect()).collect(); // columns
    for _sweep in 0..100 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let alpha = dot(&w[p], &w[p]);
                let beta = dot(&w[q], &w[q]);
                let gamma = dot(&w[p], &w[q]);
                if gamma == 0.0 || gamma.abs() <= EPS * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..n {
                    let (wp, wq) = (w[p][i], w[q][i]);
                    w[p][i] = c * wp - s * wq;
                    w[q][i] = s * wp + c * wq;
                    let (vp, vq) = (v[p][i], v[q][i]);
                    v[p][i] = c * vp - s * vq;
                    v[q][i] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let sv: Vec<f64> = w.iter().map(|col| norm(col)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| sv[b].partial_cmp(&sv[a]).unwrap_or(std::cmp::Ordering::Equal));
    let s: Vec<f64> = order.iter().map(|&k| sv[k]).collect();
    let uf: Vec<f64> = order.iter().map(|&k| if sv[k] > 0.0 { dot(&w[k], &qtf) / sv[k] } else { 0.0 }).collect();
    // Row-major V with columns in singular-value order.
    let vmat: Vec<Vec<f64>> = (0..n).map(|i| order.iter().map(|&k| v[k][i]).collect()).collect();
    (s, vmat, uf)
}

/// `solve_lsq_trust_region(n, m, uf, s, V, Delta, initial_alpha)` -> (p, alpha, iterations).
fn solve_lsq_trust_region(n: usize, m: usize, uf: &[f64], s: &[f64], v: &[Vec<f64>], delta: f64, initial_alpha: Option<f64>) -> (Vec<f64>, f64) {
    let suf: Vec<f64> = s.iter().zip(uf).map(|(a, b)| a * b).collect();
    let phi_and_derivative = |alpha: f64| {
        let denom: Vec<f64> = s.iter().map(|si| si * si + alpha).collect();
        let pv: Vec<f64> = suf.iter().zip(&denom).map(|(a, d)| a / d).collect();
        let p_norm = norm(&pv);
        let phi = p_norm - delta;
        let sum: f64 = suf.iter().zip(&denom).fold(0.0, |acc, (a, d)| acc + a * a / (d * d * d));
        (phi, -sum / p_norm)
    };
    let full_rank = if m >= n { s[n - 1] > EPS * m as f64 * s[0] } else { false };
    if full_rank {
        let q: Vec<f64> = uf.iter().zip(s).map(|(a, b)| a / b).collect();
        let p: Vec<f64> = v.iter().map(|row| -dot(row, &q)).collect();
        if norm(&p) <= delta {
            return (p, 0.0);
        }
    }
    let mut alpha_upper = norm(&suf) / delta;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.0);
        -phi / phi_prime
    } else {
        0.0
    };
    let mut alpha = match initial_alpha {
        Some(a) if !(!full_rank && a == 0.0) => a,
        _ => (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt()),
    };
    for _ in 0..10 {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt());
        }
        let (phi, phi_prime) = phi_and_derivative(alpha);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        let ratio = phi / phi_prime;
        alpha_lower = alpha_lower.max(alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < 0.01 * delta {
            break;
        }
    }
    let q: Vec<f64> = suf.iter().zip(s).map(|(a, si)| a / (si * si + alpha)).collect();
    let mut p: Vec<f64> = v.iter().map(|row| -dot(row, &q)).collect();
    let scale = delta / norm(&p);
    for pi in p.iter_mut() {
        *pi *= scale;
    }
    (p, alpha)
}

/// `select_step` of the Trust Region Reflective algorithm -> (step, step_h, predicted_reduction).
#[allow(clippy::too_many_arguments)]
fn select_step(
    x: &[f64],
    j_h: &[Vec<f64>],
    diag_h: &[f64],
    g_h: &[f64],
    mut p: Vec<f64>,
    mut p_h: Vec<f64>,
    d: &[f64],
    delta: f64,
    lb: &[f64],
    ub: &[f64],
    theta: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let n = x.len();
    let xp: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();
    if in_bounds(&xp, lb, ub) {
        let value = evaluate_quadratic(j_h, g_h, &p_h, diag_h);
        return Ok((p, p_h, -value));
    }
    let (p_stride, hits) = step_size_to_bound(x, &p, lb, ub);
    let mut r_h = p_h.clone();
    for i in 0..n {
        if hits[i] != 0 {
            r_h[i] *= -1.0;
        }
    }
    let r: Vec<f64> = d.iter().zip(&r_h).map(|(a, b)| a * b).collect();
    for i in 0..n {
        p[i] *= p_stride;
        p_h[i] *= p_stride;
    }
    let x_on_bound: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();
    let (_, to_tr) = intersect_trust_region(&p_h, &r_h, delta)?;
    let (to_bound, _) = step_size_to_bound(&x_on_bound, &r, lb, ub);
    let mut r_stride = to_bound.min(to_tr);
    let (r_stride_l, r_stride_u) = if r_stride > 0.0 {
        let lower = (1.0 - theta) * p_stride / r_stride;
        let upper = if r_stride == to_bound { theta * to_bound } else { to_tr };
        (lower, upper)
    } else {
        (0.0, -1.0)
    };
    let (r_out, r_h_out, r_value) = if r_stride_l <= r_stride_u {
        let (a, b, c) = build_quadratic_1d(j_h, g_h, &r_h, diag_h, Some(&p_h));
        let (stride, value) = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c);
        r_stride = stride;
        let rh: Vec<f64> = r_h.iter().zip(&p_h).map(|(rv, pv)| rv * r_stride + pv).collect();
        let rr: Vec<f64> = rh.iter().zip(d).map(|(a, b)| a * b).collect();
        (rr, rh, value)
    } else {
        (r, r_h, f64::INFINITY)
    };
    for i in 0..n {
        p[i] *= theta;
        p_h[i] *= theta;
    }
    let p_value = evaluate_quadratic(j_h, g_h, &p_h, diag_h);
    let mut ag_h: Vec<f64> = g_h.iter().map(|v| -v).collect();
    let mut ag: Vec<f64> = d.iter().zip(&ag_h).map(|(a, b)| a * b).collect();
    let to_tr = delta / norm(&ag_h);
    let (to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
    let ag_stride = if to_bound < to_tr { theta * to_bound } else { to_tr };
    let (a, b, _) = build_quadratic_1d(j_h, g_h, &ag_h, diag_h, None);
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0.0, ag_stride, 0.0);
    for i in 0..n {
        ag_h[i] *= ag_stride;
        ag[i] *= ag_stride;
    }
    if p_value < r_value && p_value < ag_value {
        Ok((p, p_h, -p_value))
    } else if r_value < p_value && r_value < ag_value {
        Ok((r_out, r_h_out, -r_value))
    } else {
        Ok((ag, ag_h, -ag_value))
    }
}

/// `least_squares(fun, x0, jac, bounds=(lb, ub), method='trf', x_scale='jac', max_nfev, ftol,
/// xtol, gtol)` with a callable dense Jacobian.
#[allow(clippy::too_many_arguments)]
pub(crate) fn least_squares_trf(
    fun: &mut Fun<'_>,
    jac: &mut Jac<'_>,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: usize,
) -> Result<LsqResult, String> {
    if !in_bounds(x0, lb, ub) {
        return Err("`x0` is infeasible.".into());
    }
    let x0 = make_strictly_feasible(x0, lb, ub, 1e-10);
    let f0 = fun(&x0)?;
    if !f0.iter().all(|v| v.is_finite()) {
        return Err("Residuals are not finite in the initial point.".into());
    }
    let m = f0.len();
    let n = x0.len();
    let j0 = jac(&x0)?;
    if j0.len() != m || j0.iter().any(|row| row.len() != n) {
        return Err(format!("The return value of `jac` has wrong shape: expected ({m}, {n})."));
    }
    let mut x = x0.clone();
    let mut f = f0;
    let mut nfev = 1usize;
    let mut j = j0;
    let mut cost = 0.5 * dot(&f, &f);
    let mut g = mat_t_vec(&j, &f);
    let (mut scale, mut scale_inv) = compute_jac_scale(&j, None);
    let (mut v, mut dv) = cl_scaling_vector(&x, &g, lb, ub);
    for i in 0..n {
        if dv[i] != 0.0 {
            v[i] *= scale_inv[i];
        }
    }
    let scaled: Vec<f64> = (0..n).map(|i| x0[i] * scale_inv[i] / v[i].sqrt()).collect();
    let mut delta = norm(&scaled);
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut alpha = 0.0;
    let mut termination: Option<i32> = None;
    let mut actual_reduction;
    loop {
        let cl = cl_scaling_vector(&x, &g, lb, ub);
        v = cl.0;
        dv = cl.1;
        let gv: Vec<f64> = g.iter().zip(&v).map(|(a, b)| a * b).collect();
        let g_norm = norm_inf(&gv);
        if g_norm < gtol {
            termination = Some(1);
        }
        if termination.is_some() || nfev == max_nfev {
            break;
        }
        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= scale_inv[i];
            }
        }
        let d: Vec<f64> = (0..n).map(|i| v[i].sqrt() * scale[i]).collect();
        let diag_h: Vec<f64> = (0..n).map(|i| g[i] * dv[i] * scale[i]).collect();
        let g_h: Vec<f64> = (0..n).map(|i| d[i] * g[i]).collect();
        let j_h: Vec<Vec<f64>> = j.iter().map(|row| row.iter().zip(&d).map(|(a, b)| a * b).collect()).collect();
        let mut aug = j_h.clone();
        for i in 0..n {
            let mut row = vec![0.0; n];
            row[i] = diag_h[i].sqrt();
            aug.push(row);
        }
        let mut f_aug = f.clone();
        f_aug.extend(std::iter::repeat_n(0.0, n));
        let (s, vmat, uf) = svd_projection(aug, f_aug);
        let theta = 0.995f64.max(1.0 - g_norm);
        actual_reduction = -1.0;
        let mut accepted: Option<(Vec<f64>, Vec<f64>, f64)> = None;
        while actual_reduction <= 0.0 && nfev < max_nfev {
            let (p_h, new_alpha) = solve_lsq_trust_region(n, m, &uf, &s, &vmat, delta, Some(alpha));
            alpha = new_alpha;
            let p: Vec<f64> = d.iter().zip(&p_h).map(|(a, b)| a * b).collect();
            let (step, step_h, predicted) = select_step(&x, &j_h, &diag_h, &g_h, p, p_h, &d, delta, lb, ub, theta)?;
            let trial: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            let x_new = make_strictly_feasible(&trial, lb, ub, 0.0);
            let f_new = fun(&x_new)?;
            nfev += 1;
            let step_h_norm = norm(&step_h);
            if !f_new.iter().all(|v| v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            let cost_new = 0.5 * dot(&f_new, &f_new);
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(delta, actual_reduction, predicted, step_h_norm, step_h_norm > 0.95 * delta);
            let step_norm = norm(&step);
            termination = check_termination(actual_reduction, cost, step_norm, norm(&x), ratio, ftol, xtol);
            accepted = Some((x_new, f_new, cost_new));
            if termination.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }
        if actual_reduction > 0.0
            && let Some((x_new, f_new, cost_new)) = accepted {
                x = x_new;
                f = f_new;
                cost = cost_new;
                j = jac(&x)?;
                g = mat_t_vec(&j, &f);
                let js = compute_jac_scale(&j, Some(&scale_inv));
                scale = js.0;
                scale_inv = js.1;
            }
    }
    let status = termination.unwrap_or(0);
    Ok(LsqResult { x, fun: f, cost, status, nfev })
}

// ---------------------------------------------------------------------------
// MINPACK lmder (method='lm')
// ---------------------------------------------------------------------------

const DWARF: f64 = f64::MIN_POSITIVE;

/// MINPACK `enorm` (scaled sum of squares).
fn enorm(x: &[f64]) -> f64 {
    let rdwarf = 3.834e-20;
    let rgiant = 1.304e19;
    let (mut s1, mut s2, mut s3, mut x1max, mut x3max) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let agiant = rgiant / x.len() as f64;
    for &v in x {
        let xabs = v.abs();
        if xabs > rdwarf && xabs < agiant {
            s2 += xabs * xabs;
        } else if xabs <= rdwarf {
            if xabs > x3max {
                s3 = 1.0 + s3 * (x3max / xabs) * (x3max / xabs);
                x3max = xabs;
            } else if xabs != 0.0 {
                s3 += (xabs / x3max) * (xabs / x3max);
            }
        } else if xabs > x1max {
            s1 = 1.0 + s1 * (x1max / xabs) * (x1max / xabs);
            x1max = xabs;
        } else {
            s1 += (xabs / x1max) * (xabs / x1max);
        }
    }
    if s1 != 0.0 {
        x1max * (s1 + (s2 / x1max) / x1max).sqrt()
    } else if s2 != 0.0 {
        if s2 >= x3max {
            (s2 * (1.0 + (x3max / s2) * (x3max * s3))).sqrt()
        } else {
            (x3max * ((s2 / x3max) + (x3max * s3))).sqrt()
        }
    } else {
        x3max * s3.sqrt()
    }
}

/// MINPACK `qrfac` with column pivoting on `a` (column-major m x n, `a[j][i]` = row i of column j).
/// Returns (ipvt, rdiag, acnorm).
fn qrfac(m: usize, n: usize, a: &mut [Vec<f64>]) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
    let mut acnorm = vec![0.0; n];
    let mut rdiag = vec![0.0; n];
    let mut wa = vec![0.0; n];
    let mut ipvt: Vec<usize> = (0..n).collect();
    for j in 0..n {
        acnorm[j] = enorm(&a[j][..m]);
        rdiag[j] = acnorm[j];
        wa[j] = rdiag[j];
    }
    for j in 0..m.min(n) {
        let mut kmax = j;
        for k in j..n {
            if rdiag[k] > rdiag[kmax] {
                kmax = k;
            }
        }
        if kmax != j {
            a.swap(j, kmax);
            rdiag[kmax] = rdiag[j];
            wa[kmax] = wa[j];
            ipvt.swap(j, kmax);
        }
        let mut ajnorm = enorm(&a[j][j..m]);
        if ajnorm != 0.0 {
            if a[j][j] < 0.0 {
                ajnorm = -ajnorm;
            }
            for x in &mut a[j][j..m] {
                *x /= ajnorm;
            }
            a[j][j] += 1.0;
            for k in j + 1..n {
                let (head, tail) = a.split_at_mut(k);
                let (aj, ak) = (&head[j][j..m], &mut tail[0][j..m]);
                let mut sum = 0.0;
                for (p, q) in aj.iter().zip(ak.iter()) {
                    sum += p * q;
                }
                let temp = sum / aj[0];
                for (q, p) in ak.iter_mut().zip(aj) {
                    *q -= temp * p;
                }
                if rdiag[k] != 0.0 {
                    let temp = a[k][j] / rdiag[k];
                    rdiag[k] *= (0.0f64).max(1.0 - temp * temp).sqrt();
                    if 0.05 * (rdiag[k] / wa[k]) * (rdiag[k] / wa[k]) <= EPS {
                        rdiag[k] = enorm(&a[k][j + 1..m]);
                        wa[k] = rdiag[k];
                    }
                }
            }
        }
        rdiag[j] = -ajnorm;
    }
    (ipvt, rdiag, acnorm)
}

/// MINPACK `qrsolv`.  `r` is column-major (r[j][i] = R(i, j)); returns x, writes sdiag.
fn qrsolv(n: usize, r: &mut [Vec<f64>], ipvt: &[usize], diag: &[f64], qtb: &[f64], sdiag: &mut [f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    let mut wa = vec![0.0; n];
    for j in 0..n {
        let (head, tail) = r.split_at_mut(j + 1);
        for (dst, row) in head[j][j + 1..n].iter_mut().zip(tail.iter()) {
            *dst = row[j];
        }
        x[j] = r[j][j];
        wa[j] = qtb[j];
    }
    for j in 0..n {
        let l = ipvt[j];
        if diag[l] != 0.0 {
            for s in sdiag.iter_mut().take(n).skip(j) {
                *s = 0.0;
            }
            sdiag[j] = diag[l];
            let mut qtbpj = 0.0;
            for k in j..n {
                if sdiag[k] == 0.0 {
                    continue;
                }
                let (sin, cos);
                if r[k][k].abs() < sdiag[k].abs() {
                    let cotan = r[k][k] / sdiag[k];
                    sin = 0.5 / (0.25 + 0.25 * cotan * cotan).sqrt();
                    cos = sin * cotan;
                } else {
                    let tan = sdiag[k] / r[k][k];
                    cos = 0.5 / (0.25 + 0.25 * tan * tan).sqrt();
                    sin = cos * tan;
                }
                r[k][k] = cos * r[k][k] + sin * sdiag[k];
                let temp = cos * wa[k] + sin * qtbpj;
                qtbpj = -sin * wa[k] + cos * qtbpj;
                wa[k] = temp;
                for i in k + 1..n {
                    let temp = cos * r[k][i] + sin * sdiag[i];
                    sdiag[i] = -sin * r[k][i] + cos * sdiag[i];
                    r[k][i] = temp;
                }
            }
        }
        sdiag[j] = r[j][j];
        r[j][j] = x[j];
    }
    let mut nsing = n;
    for j in 0..n {
        if sdiag[j] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa[j] = 0.0;
        }
    }
    for k in 0..nsing {
        let j = nsing - 1 - k;
        let mut sum = 0.0;
        for i in j + 1..nsing {
            sum += r[j][i] * wa[i];
        }
        wa[j] = (wa[j] - sum) / sdiag[j];
    }
    for j in 0..n {
        x[ipvt[j]] = wa[j];
    }
    x
}

/// MINPACK `lmpar`: returns (par, x) and leaves `sdiag` from the last `qrsolv`.
#[allow(clippy::too_many_arguments)]
fn lmpar(n: usize, r: &mut [Vec<f64>], ipvt: &[usize], diag: &[f64], qtb: &[f64], delta: f64, par_in: f64) -> (f64, Vec<f64>) {
    let mut par = par_in;
    let mut x = vec![0.0; n];
    let mut sdiag = vec![0.0; n];
    let mut wa1 = vec![0.0; n];
    let mut wa2 = vec![0.0; n];
    let mut nsing = n;
    for j in 0..n {
        wa1[j] = qtb[j];
        if r[j][j] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa1[j] = 0.0;
        }
    }
    for k in 0..nsing {
        let j = nsing - 1 - k;
        wa1[j] /= r[j][j];
        let temp = wa1[j];
        for i in 0..j {
            wa1[i] -= r[j][i] * temp;
        }
    }
    for j in 0..n {
        x[ipvt[j]] = wa1[j];
    }
    let mut iter = 0;
    for j in 0..n {
        wa2[j] = diag[j] * x[j];
    }
    let mut dxnorm = enorm(&wa2);
    let mut fp = dxnorm - delta;
    if fp <= 0.1 * delta {
        if iter == 0 {
            par = 0.0;
        }
        return (par, x);
    }
    let mut parl = 0.0;
    if nsing >= n {
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            let mut sum = 0.0;
            for i in 0..j {
                sum += r[j][i] * wa1[i];
            }
            wa1[j] = (wa1[j] - sum) / r[j][j];
        }
        let temp = enorm(&wa1);
        parl = ((fp / delta) / temp) / temp;
    }
    for j in 0..n {
        let mut sum = 0.0;
        for i in 0..=j {
            sum += r[j][i] * qtb[i];
        }
        wa1[j] = sum / diag[ipvt[j]];
    }
    let gnorm = enorm(&wa1);
    let mut paru = gnorm / delta;
    if paru == 0.0 {
        paru = DWARF / delta.min(0.1);
    }
    par = par.max(parl);
    par = par.min(paru);
    if par == 0.0 {
        par = gnorm / dxnorm;
    }
    loop {
        iter += 1;
        if par == 0.0 {
            par = DWARF.max(0.001 * paru);
        }
        let temp = par.sqrt();
        for j in 0..n {
            wa1[j] = temp * diag[j];
        }
        x = qrsolv(n, r, ipvt, &wa1, qtb, &mut sdiag);
        for j in 0..n {
            wa2[j] = diag[j] * x[j];
        }
        dxnorm = enorm(&wa2);
        let temp = fp;
        fp = dxnorm - delta;
        if fp.abs() <= 0.1 * delta || (parl == 0.0 && fp <= temp && temp < 0.0) || iter == 10 {
            break;
        }
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            wa1[j] /= sdiag[j];
            let temp = wa1[j];
            for i in j + 1..n {
                wa1[i] -= r[j][i] * temp;
            }
        }
        let temp = enorm(&wa1);
        let parc = ((fp / delta) / temp) / temp;
        if fp > 0.0 {
            parl = parl.max(par);
        }
        if fp < 0.0 {
            paru = paru.min(par);
        }
        par = parl.max(par + parc);
    }
    if iter == 0 {
        par = 0.0;
    }
    (par, x)
}

/// `least_squares(fun, x0, jac, method='lm', ftol, xtol, gtol, max_nfev)`.
///
/// `jac_scale = true` is SciPy >= 1.16's default for `method='lm'` (`x_scale=None` -> `'jac'` ->
/// `call_minpack(diag=None)` -> MINPACK mode 1: `diag` starts at the initial Jacobian column norms
/// (1 where a norm is zero) and is raised to `max(diag, column norm)` every outer iteration).
/// `jac_scale = false` is mode 2 with `diag = 1` (`x_scale=1.0`, the pre-1.16 default).
#[allow(clippy::too_many_arguments)]
pub(crate) fn least_squares_lm(
    fun: &mut Fun<'_>,
    jac: &mut Jac<'_>,
    x0: &[f64],
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: usize,
    jac_scale: bool,
) -> Result<LsqResult, String> {
    let n = x0.len();
    let f0 = fun(x0)?;
    if !f0.iter().all(|v| v.is_finite()) {
        return Err("Residuals are not finite in the initial point.".into());
    }
    let m = f0.len();
    if m < n {
        return Err("Method 'lm' doesn't work when the number of residuals is less than the number of variables.".into());
    }
    let _ = jac(x0)?;
    let mut diag = vec![1.0; n];
    let factor = 100.0;
    let mut x = x0.to_vec();
    let mut fvec = fun(&x)?;
    let mut nfev = 1usize;
    let mut fnorm = enorm(&fvec);
    let mut par = 0.0;
    let mut iter = 1;
    let mut info = 0;
    let (mut delta, mut xnorm) = (0.0, 0.0);
    'outer: loop {
        let jrows = jac(&x)?;
        // Column-major copy of the Jacobian.
        let mut fjac: Vec<Vec<f64>> = (0..n).map(|j| (0..m).map(|i| jrows[i][j]).collect()).collect();
        let (ipvt, rdiag, acnorm) = qrfac(m, n, &mut fjac);
        if iter == 1 {
            if jac_scale {
                // Mode 1: scale according to the norms of the columns of the initial Jacobian.
                for j in 0..n {
                    diag[j] = if acnorm[j] == 0.0 { 1.0 } else { acnorm[j] };
                }
            }
            let wa3: Vec<f64> = (0..n).map(|j| diag[j] * x[j]).collect();
            xnorm = enorm(&wa3);
            delta = factor * xnorm;
            if delta == 0.0 {
                delta = factor;
            }
        }
        let mut wa4 = fvec.clone();
        let mut qtf = vec![0.0; n];
        for j in 0..n {
            if fjac[j][j] != 0.0 {
                let mut sum = 0.0;
                for i in j..m {
                    sum += fjac[j][i] * wa4[i];
                }
                let temp = -sum / fjac[j][j];
                for i in j..m {
                    wa4[i] += fjac[j][i] * temp;
                }
            }
            fjac[j][j] = rdiag[j];
            qtf[j] = wa4[j];
        }
        let mut gnorm: f64 = 0.0;
        if fnorm != 0.0 {
            for j in 0..n {
                let l = ipvt[j];
                if acnorm[l] != 0.0 {
                    let mut sum = 0.0;
                    for i in 0..=j {
                        sum += fjac[j][i] * (qtf[i] / fnorm);
                    }
                    gnorm = gnorm.max((sum / acnorm[l]).abs());
                }
            }
        }
        if gnorm <= gtol {
            info = 4;
        }
        if info != 0 {
            break 'outer;
        }
        if jac_scale {
            // Mode 1: rescale if necessary (diag(j) = dmax1(diag(j), wa2(j))).
            for j in 0..n {
                diag[j] = diag[j].max(acnorm[j]);
            }
        }
        loop {
            let (new_par, step) = lmpar(n, &mut fjac, &ipvt, &diag, &qtf, delta, par);
            par = new_par;
            let wa1: Vec<f64> = step.iter().map(|v| -v).collect();
            let wa2: Vec<f64> = (0..n).map(|j| x[j] + wa1[j]).collect();
            let wa3: Vec<f64> = (0..n).map(|j| diag[j] * wa1[j]).collect();
            let pnorm = enorm(&wa3);
            if iter == 1 {
                delta = delta.min(pnorm);
            }
            let wa4 = fun(&wa2)?;
            nfev += 1;
            let fnorm1 = enorm(&wa4);
            let mut actred = -1.0;
            if 0.1 * fnorm1 < fnorm {
                actred = 1.0 - (fnorm1 / fnorm) * (fnorm1 / fnorm);
            }
            let mut wa3b = vec![0.0; n];
            for j in 0..n {
                let temp = wa1[ipvt[j]];
                for i in 0..=j {
                    wa3b[i] += fjac[j][i] * temp;
                }
            }
            let temp1 = enorm(&wa3b) / fnorm;
            let temp2 = (par.sqrt() * pnorm) / fnorm;
            let prered = temp1 * temp1 + temp2 * temp2 / 0.5;
            let dirder = -(temp1 * temp1 + temp2 * temp2);
            let ratio = if prered != 0.0 { actred / prered } else { 0.0 };
            if ratio.partial_cmp(&0.25) != Some(std::cmp::Ordering::Greater) {
                let mut temp = if actred >= 0.0 { 0.5 } else { 0.5 * dirder / (dirder + 0.5 * actred) };
                if 0.1 * fnorm1 >= fnorm || temp < 0.1 {
                    temp = 0.1;
                }
                delta = temp * delta.min(pnorm / 0.1);
                par /= temp;
            } else if par == 0.0 || ratio >= 0.75 {
                delta = pnorm / 0.5;
                par *= 0.5;
            }
            if ratio.partial_cmp(&0.0001) != Some(std::cmp::Ordering::Less) {
                x = wa2;
                let wx: Vec<f64> = (0..n).map(|j| diag[j] * x[j]).collect();
                fvec = wa4;
                xnorm = enorm(&wx);
                fnorm = fnorm1;
                iter += 1;
            }
            if actred.abs() <= ftol && prered <= ftol && 0.5 * ratio <= 1.0 {
                info = 1;
            }
            if delta <= xtol * xnorm {
                info = 2;
            }
            if actred.abs() <= ftol && prered <= ftol && 0.5 * ratio <= 1.0 && info == 2 {
                info = 3;
            }
            if info != 0 {
                break 'outer;
            }
            if nfev >= max_nfev {
                info = 5;
            }
            if actred.abs() <= EPS && prered <= EPS && 0.5 * ratio <= 1.0 {
                info = 6;
            }
            if delta <= EPS * xnorm {
                info = 7;
            }
            if gnorm <= EPS {
                info = 8;
            }
            if info != 0 {
                break 'outer;
            }
            if ratio.partial_cmp(&0.0001) != Some(std::cmp::Ordering::Less) {
                break;
            }
        }
    }
    let status = match info {
        0 => -1,
        1 => 2,
        2 => 3,
        3 => 4,
        4 => 1,
        5 => 0,
        other => -(other),
    };
    let cost = 0.5 * dot(&fvec, &fvec);
    Ok(LsqResult { x, fun: fvec, cost, status, nfev })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rosenbrock(x: &[f64]) -> Result<Vec<f64>, String> {
        Ok(vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]])
    }

    fn rosenbrock_jac(x: &[f64]) -> Result<Vec<Vec<f64>>, String> {
        Ok(vec![vec![-20.0 * x[0], 10.0], vec![-1.0, 0.0]])
    }

    #[test]
    fn bounded_trf_reproduces_the_scipy_documentation_example() {
        // scipy.optimize.least_squares docs: bounds=([-inf, 1.5], inf) from x0 = [2, 2]
        // gives x = [1.22437075, 1.5] and cost 0.025213093946805685 (x_scale defaults to 1 there;
        // with x_scale='jac' the same optimum is reached).
        let mut fun = rosenbrock;
        let mut jac = rosenbrock_jac;
        let res = least_squares_trf(
            &mut fun,
            &mut jac,
            &[2.0, 2.0],
            &[f64::NEG_INFINITY, 1.5],
            &[f64::INFINITY, f64::INFINITY],
            1e-8,
            1e-8,
            1e-8,
            200,
        )
        .unwrap();
        assert!((res.x[0] - 1.22437075).abs() < 1e-6, "{:?}", res.x);
        assert!((res.x[1] - 1.5).abs() < 1e-9, "{:?}", res.x);
        assert!((res.cost - 0.025213093946805685).abs() < 1e-9);
        assert!(res.status > 0);
    }

    #[test]
    fn minpack_lm_reaches_the_rosenbrock_minimum() {
        let mut fun = rosenbrock;
        let mut jac = rosenbrock_jac;
        for jac_scale in [true, false] {
            let res = least_squares_lm(&mut fun, &mut jac, &[2.0, 2.0], 1e-14, 1e-14, 1e-14, 400, jac_scale).unwrap();
            assert!((res.x[0] - 1.0).abs() < 1e-10 && (res.x[1] - 1.0).abs() < 1e-10, "{:?}", res.x);
            assert!(res.status > 0);
        }
    }

    #[test]
    fn enorm_matches_the_plain_norm_in_range() {
        let v = [3.0, 4.0, 12.0];
        assert!((enorm(&v) - 13.0).abs() < 1e-14);
        assert_eq!(enorm(&[0.0, 0.0]), 0.0);
    }

    #[test]
    fn minpack_enorm_preserves_mixed_small_and_extreme_components() {
        // Pinned SciPy 1.17.1 __minpack.c/enorm combines the scaled small
        // accumulator s3 with the ordinary squared sum s2 in both branches.
        // The mixed cases caught an s2-for-s3 transcription error. Expected
        // values also agree with the independently scaled Euclidean norm.
        let cases: &[(&[f64], f64)] = &[
            (&[1e-19, 1e-20], 1.004987562112089e-19),
            (&[1e-19, 1e-20, 1e-20], 1.0099504938362078e-19),
            (&[1.0, 1e-20], 1.0),
            (&[3e-300, 4e-300], 5e-300),
            (&[3e300, 4e300], 5e300),
        ];
        for &(input, expected) in cases {
            let actual = enorm(input);
            assert!(actual.is_finite());
            assert!((actual / expected - 1.0).abs() <= 4.0 * f64::EPSILON,
                "{input:?}: {actual:e} vs {expected:e}");
        }
    }

    #[test]
    fn svd_projection_recovers_singular_values() {
        let a = vec![vec![3.0, 0.0], vec![0.0, 2.0], vec![0.0, 0.0]];
        let (s, v, uf) = svd_projection(a, vec![3.0, 4.0, 5.0]);
        assert!((s[0] - 3.0).abs() < 1e-14 && (s[1] - 2.0).abs() < 1e-14);
        // U^T f = [sign*3, sign*4] consistent with V signs: V diag(1/s) U^T f solves the LS problem.
        let x: Vec<f64> = (0..2).map(|i| (0..2).map(|k| v[i][k] * uf[k] / s[k]).sum()).collect();
        assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 2.0).abs() < 1e-14, "{x:?}");
    }

    fn oracle(name: &str) -> serde_json::Value {
        let root = std::path::PathBuf::from(std::env::var("METACLAW_FILTER_SEARCH_ORACLE").expect("oracle directory"));
        serde_json::from_slice(&std::fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap()
    }

    /// Measured against SciPy: same status and evaluation count, x and cost within the stated bounds.
    #[test]
    #[ignore = "reads tests/filter-search-original.py output; set METACLAW_FILTER_SEARCH_ORACLE"]
    fn trf_and_lm_match_scipy_on_the_oracle_problems() {
        let mut fun = rosenbrock;
        let mut jac = rosenbrock_jac;
        let trf = least_squares_trf(&mut fun, &mut jac, &[2.0, 2.0], &[f64::NEG_INFINITY, 1.5], &[f64::INFINITY, f64::INFINITY], 1e-10, 1e-10, 1e-10, 60).unwrap();
        // The oracle calls least_squares(method='lm') without x_scale: SciPy 1.17.1 -> mode 1.
        let lm = least_squares_lm(&mut fun, &mut jac, &[2.0, 2.0], 1e-14, 1e-14, 1e-14, 400, true).unwrap();
        for (res, name) in [(trf, "lsq-trf-rosenbrock-bounded"), (lm, "lsq-lm-rosenbrock")] {
            let o = &oracle(name)["output"];
            assert_eq!(i64::from(res.status), o["status"].as_i64().unwrap(), "{name} status");
            assert_eq!(res.nfev as i64, o["nfev"].as_i64().unwrap(), "{name} nfev");
            for (k, xv) in res.x.iter().enumerate() {
                let d = (xv - o["x"][k].as_f64().unwrap()).abs();
                assert!(d <= 1e-10, "{name} x[{k}] differs by {d:e}");
            }
            let d = (res.cost - o["cost"].as_f64().unwrap()).abs();
            assert!(d <= 1e-14 + 1e-10 * res.cost.abs(), "{name} cost differs by {d:e}");
        }
    }
}
