//! Port of `filterlib.synthesis.generalized_chebyshev` / `transversal_matrix`,
//! `filterlib.planar_coupled.chebyshev_g` and `filterlib.response.cm_sparams_bandpass`.
//!
//! Polynomials are complex coefficient vectors, highest power first, as NumPy's.  NumPy's
//! `np.roots` takes companion-matrix eigenvalues from LAPACK; this port finds the same roots with
//! Aberth-Ehrlich iteration plus Newton polishing in f64 complex arithmetic, so roots agree to
//! rounding (root order may differ; every consumer here is order-independent up to rounding or
//! sorts, as the source does).
use super::complex::{solve, C64, J, ONE, ZERO};
use std::f64::consts::PI;

pub(crate) type Poly = Vec<C64>;

/// `planar_coupled.chebyshev_g`: Chebyshev-I prototype values including source and load.
pub(crate) fn chebyshev_g(order: usize, ripple_db: f64) -> Result<Vec<f64>, String> {
    if !(1..=12).contains(&order) {
        return Err("order must be an integer from 1 to 12".into());
    }
    if !ripple_db.is_finite() || ripple_db <= 0.0 {
        return Err("ripple_db must be finite and positive".into());
    }
    if !(1e-6..=60.0).contains(&ripple_db) {
        return Err("this numerical prototype implementation requires 1e-6 <= ripple_db <= 60".into());
    }
    let n = order as f64;
    let eps = (ripple_db * 10f64.ln() / 10.0).exp_m1().sqrt();
    let beta = 2.0 * (1.0 / eps).asinh();
    let gamma = (beta / (2.0 * n)).sinh();
    let mut g = vec![1.0];
    for k in 1..=order {
        let kf = k as f64;
        let a = ((2.0 * kf - 1.0) * PI / (2.0 * n)).sin();
        let value = if k == 1 {
            2.0 * a / gamma
        } else {
            let s = ((kf - 1.0) * PI / n).sin();
            4.0 * a * ((2.0 * kf - 3.0) * PI / (2.0 * n)).sin() / ((gamma * gamma + s * s) * g[g.len() - 1])
        };
        g.push(value);
    }
    let t = (beta / 4.0).tanh();
    g.push(if order % 2 == 1 { 1.0 } else { 1.0 / (t * t) });
    Ok(g)
}

pub(crate) fn polyval(p: &[C64], x: C64) -> C64 {
    let mut y = ZERO;
    for &c in p {
        y = y * x + c;
    }
    y
}

fn polyder(p: &[C64]) -> Poly {
    let n = p.len() - 1;
    (0..n).map(|i| p[i] * ((n - i) as f64)).collect()
}

fn polymul(a: &[C64], b: &[C64]) -> Poly {
    let mut out = vec![ZERO; a.len() + b.len() - 1];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut acc = ZERO;
        for (i, &ai) in a.iter().enumerate() {
            if k >= i && k - i < b.len() {
                acc = acc + ai * b[k - i];
            }
        }
        *slot = acc;
    }
    out
}

fn polyadd(a: &[C64], b: &[C64]) -> Poly {
    let n = a.len().max(b.len());
    let pad = |p: &[C64]| {
        let mut v = vec![ZERO; n - p.len()];
        v.extend_from_slice(p);
        v
    };
    let (a, b) = (pad(a), pad(b));
    a.iter().zip(&b).map(|(x, y)| *x + *y).collect()
}

fn cmp_complex(a: &C64, b: &C64) -> std::cmp::Ordering {
    a.re.partial_cmp(&b.re)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then(a.im.partial_cmp(&b.im).unwrap_or(std::cmp::Ordering::Equal))
}

/// `np.poly` (with its real cast for exactly conjugate-symmetric root sets), as complex coefficients.
pub(crate) fn poly_from_roots(roots: &[C64]) -> Poly {
    if roots.is_empty() {
        return vec![ONE];
    }
    let mut a = vec![ONE];
    for &r in roots {
        a = polymul(&a, &[ONE, -r]);
    }
    let mut sorted = roots.to_vec();
    sorted.sort_by(cmp_complex);
    let mut conj: Vec<C64> = roots.iter().map(|r| r.conj()).collect();
    conj.sort_by(cmp_complex);
    if sorted == conj {
        a = a.into_iter().map(|c| C64::real(c.re)).collect();
    }
    a
}

/// `np.roots`: leading zeros stripped, trailing zeros as zero roots, the rest by Aberth-Ehrlich.
pub(crate) fn roots(p: &[C64]) -> Vec<C64> {
    let start = p.iter().position(|c| *c != ZERO).unwrap_or(p.len());
    let p = &p[start..];
    if p.len() <= 1 {
        return Vec::new();
    }
    let mut end = p.len();
    while end > 1 && p[end - 1] == ZERO {
        end -= 1;
    }
    let trailing = p.len() - end;
    let q: Vec<C64> = p[..end].iter().map(|c| *c / p[0]).collect();
    let n = q.len() - 1;
    let mut out = Vec::new();
    if n > 0 {
        let dq = polyder(&q);
        let radius = (1..=n).map(|i| q[i].abs().powf(1.0 / i as f64)).fold(0.0, f64::max).max(1e-3);
        let mut z: Vec<C64> = (0..n)
            .map(|k| {
                let ang = 2.0 * PI * k as f64 / n as f64 + 0.4;
                C64::new(radius * ang.cos(), radius * ang.sin())
            })
            .collect();
        for _ in 0..1000 {
            let mut worst: f64 = 0.0;
            for k in 0..n {
                let pz = polyval(&q, z[k]);
                let dz = polyval(&dq, z[k]);
                if pz == ZERO {
                    continue;
                }
                let ratio = pz / dz;
                let mut sum = ZERO;
                for j in 0..n {
                    if j != k {
                        sum = sum + ONE / (z[k] - z[j]);
                    }
                }
                let w = ratio / (ONE - ratio * sum);
                if w.is_finite() {
                    z[k] = z[k] - w;
                    worst = worst.max(w.abs() / z[k].abs().max(1.0));
                }
            }
            if worst < 1e-16 {
                break;
            }
        }
        for zk in z.iter_mut() {
            for _ in 0..3 {
                let d = polyval(&dq, *zk);
                if d == ZERO {
                    break;
                }
                let step = polyval(&q, *zk) / d;
                if step.is_finite() {
                    *zk = *zk - step;
                }
            }
        }
        // A real-coefficient polynomial yields real roots exactly real (as LAPACK's real eigensolver).
        if q.iter().all(|c| c.im == 0.0) {
            for zk in z.iter_mut() {
                if zk.im.abs() <= 1e-10 * zk.abs().max(1.0) {
                    zk.im = 0.0;
                }
            }
        }
        out = z;
    }
    out.extend(std::iter::repeat_n(ZERO, trailing));
    out
}

fn paraconjugate(p: &[C64]) -> Poly {
    let n = p.len() - 1;
    p.iter().enumerate().map(|(i, c)| if (n - i).is_multiple_of(2) { c.conj() } else { -c.conj() }).collect()
}

pub(crate) struct Synthesis {
    pub n: usize,
    pub f: Poly,
    pub p: Poly,
    pub e: Poly,
    pub eps: f64,
    pub eps_r: f64,
    pub nfz: usize,
}

/// Cameron's recursive generalized Chebyshev synthesis (`synthesis.generalized_chebyshev`).
pub(crate) fn generalized_chebyshev(n: usize, return_loss_db: f64, tx_zeros: &[f64]) -> Result<Synthesis, String> {
    let nfz = tx_zeros.len();
    if n < 1 {
        return Err("order N must be >= 1".into());
    }
    if nfz > n {
        return Err("more transmission zeros than filter order".into());
    }
    if tx_zeros.iter().any(|w| w.abs() <= 1.0) {
        return Err("prototype transmission zeros must lie outside the band (|w| > 1)".into());
    }
    let real = |v: &[f64]| v.iter().map(|&x| C64::real(x)).collect::<Poly>();
    let mut a: Option<Poly> = None;
    let mut b: Option<Poly> = None;
    let wz: Vec<f64> = tx_zeros.iter().copied().chain(std::iter::repeat_n(f64::INFINITY, n - nfz)).collect();
    for wn in wz {
        let c = if wn.is_infinite() { 0.0 } else { 1.0 / wn };
        let t = if wn.is_infinite() { 1.0 } else { (1.0 - 1.0 / (wn * wn)).sqrt() };
        if let (Some(pa), Some(pb)) = (a.take(), b.take()) {
            let lin = real(&[1.0, -c]);
            let quad = real(&[1.0, 0.0, -1.0]);
            let a_new = polyadd(&polymul(&lin, &pa), &polymul(&quad, &pb).into_iter().map(|v| v * t).collect::<Poly>());
            let b_new = polyadd(&polymul(&lin, &pb), &pa.iter().map(|v| *v * t).collect::<Poly>());
            a = Some(a_new);
            b = Some(b_new);
        } else {
            a = Some(real(&[1.0, -c]));
            b = Some(real(&[t]));
        }
    }
    let a = a.unwrap_or_default();
    let refl_w = roots(&a);
    let f = poly_from_roots(&refl_w.iter().map(|w| J * *w).collect::<Vec<_>>());
    let p0 = poly_from_roots(&tx_zeros.iter().map(|&w| J * w).collect::<Vec<_>>());
    let fj = polyval(&f, J);
    let pj = polyval(&p0, J);
    let eps = (1.0 / (10f64.powf(return_loss_db / 10.0) - 1.0).sqrt()) * (pj / fj).abs();
    let eps_r = if nfz == n { eps / (eps * eps - 1.0).sqrt() } else { 1.0 };
    let p: Poly = if (n - nfz).is_multiple_of(2) { p0.iter().map(|c| *c * J).collect() } else { p0.iter().map(|c| *c * 1.0).collect() };
    let g = polyadd(
        &polymul(&f, &paraconjugate(&f)).into_iter().map(|c| c / (eps_r * eps_r)).collect::<Poly>(),
        &polymul(&p, &paraconjugate(&p)).into_iter().map(|c| c / (eps * eps)).collect::<Poly>(),
    );
    let lhp: Vec<C64> = roots(&g).into_iter().filter(|r| r.re < 0.0).collect();
    if lhp.len() != n {
        return Err(format!("spectral factorization failed: {} LHP roots, expected {n}", lhp.len()));
    }
    let e = poly_from_roots(&lhp);
    if roots(&e).iter().any(|r| r.re >= 0.0) {
        return Err("E(s) is not strictly Hurwitz".into());
    }
    Ok(Synthesis { n, f, p, e, eps, eps_r, nfz })
}

/// N+2 transversal coupling matrix (`synthesis.transversal_matrix`), row-major.
pub(crate) fn transversal_matrix(s: &Synthesis) -> Result<Vec<Vec<f64>>, String> {
    let n = s.n;
    let sum = polyadd(&s.e, &s.f.iter().map(|c| *c / s.eps_r).collect::<Poly>());
    let mut ef = vec![ZERO; n + 1];
    for (i, c) in sum.iter().rev().enumerate().take(n + 1) {
        ef[i] = *c;
    }
    let m1: Vec<C64> = (0..=n).map(|k| if k % 2 == 0 { C64::real(ef[k].re) } else { J * ef[k].im }).collect();
    let n1: Vec<C64> = (0..=n).map(|k| if k % 2 == 0 { J * ef[k].im } else { C64::real(ef[k].re) }).collect();
    let (yd_asc, y22n_asc) = if n.is_multiple_of(2) { (m1, n1) } else { (n1, m1) };
    let yd: Poly = yd_asc.into_iter().rev().collect();
    let y22n: Poly = y22n_asc.into_iter().rev().collect();
    let s_k = roots(&yd);
    let max_abs = s_k.iter().map(|r| r.abs()).fold(f64::NEG_INFINITY, f64::max);
    let max_re = s_k.iter().map(|r| r.re.abs()).fold(f64::NEG_INFINITY, f64::max);
    if max_re > 1e-8 * max_abs.max(1.0) {
        return Err("yd roots are not purely imaginary".into());
    }
    let ydp = polyder(&yd);
    let mut items: Vec<(f64, C64, C64)> = s_k
        .iter()
        .map(|&sk| {
            let denom = polyval(&ydp, sk);
            (sk.im, polyval(&y22n, sk) / denom, (polyval(&s.p, sk) / s.eps) / denom)
        })
        .collect();
    let max_r22 = items.iter().map(|i| i.1.abs()).fold(f64::NEG_INFINITY, f64::max);
    let tol = 1e-8 * max_r22.max(1.0);
    let im22 = items.iter().map(|i| i.1.im.abs()).fold(f64::NEG_INFINITY, f64::max);
    let im21 = items.iter().map(|i| i.2.im.abs()).fold(f64::NEG_INFINITY, f64::max);
    if im22 > tol || im21 > tol {
        return Err("transversal residues are not real".into());
    }
    if items.iter().any(|i| i.1.re <= 0.0) {
        return Err("y22 residues must be positive".into());
    }
    items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut m = vec![vec![0.0; n + 2]; n + 2];
    for (i, (lam, r22, r21)) in items.iter().enumerate() {
        let ms = r22.re.sqrt();
        let ml = r21.re / ms;
        m[1 + i][1 + i] = -lam;
        m[0][1 + i] = ms;
        m[1 + i][0] = ms;
        m[1 + i][n + 1] = ml;
        m[n + 1][1 + i] = ml;
    }
    if s.nfz == n {
        let k_inf = (s.p[0] / s.eps) / yd[0];
        let v = -(J * k_inf).re;
        m[0][n + 1] = v;
        m[n + 1][0] = v;
    }
    Ok(m)
}

/// `response.cm_sparams_bandpass` S11 and S21 of an N+2 matrix with uniform unloaded Q.
pub(crate) fn cm_sparams_bandpass(m: &[Vec<f64>], f_hz: &[f64], f0: f64, bw: f64, qu: Option<f64>) -> (Vec<C64>, Vec<C64>) {
    let n = m.len();
    let qu_norm = match qu {
        Some(q) if q != 0.0 => (f0 / bw) / q,
        _ => 0.0,
    };
    let mut s11 = Vec::with_capacity(f_hz.len());
    let mut s21 = Vec::with_capacity(f_hz.len());
    for &f in f_hz {
        let omega = (f0 / bw) * (f / f0 - f0 / f);
        let a: Vec<Vec<C64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let resonator = i == j && i > 0 && i < n - 1;
                        let port = i == j && (i == 0 || i == n - 1);
                        let w = if resonator { 1.0 } else { 0.0 };
                        let r = if port { 1.0 } else { 0.0 };
                        C64::real(m[i][j]) + C64::real(omega * w) - C64::new(0.0, r) - C64::new(0.0, qu_norm * w)
                    })
                    .collect()
            })
            .collect();
        let mut rhs = vec![vec![ZERO]; n];
        rhs[0][0] = ONE;
        let col = solve(a, rhs);
        let x0 = col[0][0];
        let xl = col[n - 1][0];
        s11.push(ONE + C64::new(0.0, 2.0) * x0);
        s21.push(C64::new(-0.0, -2.0) * xl);
    }
    (s11, s21)
}
