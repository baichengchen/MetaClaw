//! Tests of the closed-form oracle references (W1-10).

use core::f64::consts::PI;
use metaclaw_fem::oracle::analytic::{
    CavityMode, coax_tem_beta, coax_z0, rect_cavity_modes, rect_waveguide_beta, rect_waveguide_kc,
    shorted_guide_gamma, slab_cavity_te10p_k, te_wave_impedance, te10_alpha_c, te10_cascade_s,
    wr90,
};
use metaclaw_fem::{C0, C64, FemError, MU0};

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

/// Private splitmix64 generator for deterministic test inputs.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn te10_beta_real(a: f64, f: f64, eps: f64) -> f64 {
    let k0 = 2.0 * PI * f / C0;
    (eps * k0 * k0 - (PI / a) * (PI / a)).sqrt()
}

#[test]
fn wr90_te10_cutoff() {
    let (a, b) = wr90();
    assert_eq!((a, b), (0.02286, 0.01016));
    let fc = rect_waveguide_kc(a, b, 1, 0) * C0 / (2.0 * PI);
    let expected = C0 / (2.0 * a);
    assert!(rel(fc, expected) <= 1e-12, "fc = {fc}, expected {expected}");
    assert!(
        (fc / 1e9 - 6.557).abs() < 5e-4,
        "fc = {fc} Hz is not 6.557 GHz"
    );
}

#[test]
fn beta_branches() {
    let (a, b) = wr90();
    let prop = rect_waveguide_beta(a, b, 1, 0, 10e9, c(1.0, 0.0), 1.0);
    assert!(prop.re > 0.0 && prop.im == 0.0, "propagating beta = {prop}");
    assert!(rel(prop.re, te10_beta_real(a, 10e9, 1.0)) <= 1e-14);

    let evan = rect_waveguide_beta(a, b, 1, 0, 5e9, c(1.0, 0.0), 1.0);
    assert!(evan.re == 0.0 && evan.im < 0.0, "evanescent beta = {evan}");
    let k0 = 2.0 * PI * 5e9 / C0;
    let alpha = ((PI / a) * (PI / a) - k0 * k0).sqrt();
    assert!(rel(-evan.im, alpha) <= 1e-14);

    // A lossy fill (Im eps < 0 for exp(+j omega t)) attenuates forward waves.
    let lossy = rect_waveguide_beta(a, b, 1, 0, 10e9, c(2.2, -0.01), 1.0);
    assert!(lossy.re > 0.0 && lossy.im < 0.0, "lossy beta = {lossy}");
    let lossy_below = rect_waveguide_beta(a, b, 1, 0, 3e9, c(2.2, -0.01), 1.0);
    assert!(lossy_below.im < 0.0 && lossy_below.re >= 0.0);

    let z = te_wave_impedance(prop, 10e9, 1.0);
    let expected = 2.0 * PI * 10e9 * MU0 / prop.re;
    assert!(rel(z.re, expected) <= 1e-14 && z.im == 0.0);
}

#[test]
fn unit_cube_lowest_mode_is_triple() {
    let modes = rect_cavity_modes(1.0, 1.0, 1.0, 4);
    assert_eq!(modes.len(), 4);
    for m in &modes[..3] {
        assert!(rel(m.k * m.k, 2.0 * PI * PI) <= 1e-14, "mode {m:?}");
    }
    assert!(modes[3].k * modes[3].k > 2.0 * PI * PI * (1.0 + 1e-6));
    let ids: Vec<(bool, u32, u32, u32)> =
        modes[..3].iter().map(|m| (m.te, m.m, m.n, m.p)).collect();
    assert_eq!(
        ids,
        vec![(true, 0, 1, 1), (true, 1, 0, 1), (false, 1, 1, 0)]
    );
}

#[test]
fn cavity_mode_index_rules() {
    // a = 1, b = 3/5, d = 4/5: 144 (k / pi)^2 = 144 m^2 + 400 n^2 + 225 p^2 exactly.
    let (a, b, d) = (1.0, 0.6, 0.8);
    let mut brute: Vec<(u64, bool, u32, u32, u32)> = Vec::new();
    for m in 0..12u32 {
        for n in 0..12u32 {
            for p in 0..12u32 {
                let key = 144 * u64::from(m * m) + 400 * u64::from(n * n) + 225 * u64::from(p * p);
                if p >= 1 && (m, n) != (0, 0) {
                    brute.push((key, true, m, n, p));
                }
                if m >= 1 && n >= 1 {
                    brute.push((key, false, m, n, p));
                }
            }
        }
    }
    brute.sort_by(|x, y| {
        x.0.cmp(&y.0)
            .then(y.1.cmp(&x.1))
            .then(x.2.cmp(&y.2))
            .then(x.3.cmp(&y.3))
            .then(x.4.cmp(&y.4))
    });
    let modes = rect_cavity_modes(a, b, d, 12);
    assert_eq!(modes.len(), 12);
    for (got, want) in modes.iter().zip(&brute) {
        let k_want = PI * (want.0 as f64 / 144.0).sqrt();
        assert_eq!(
            (got.te, got.m, got.n, got.p),
            (want.1, want.2, want.3, want.4),
            "mode {got:?} vs brute force {want:?}"
        );
        assert!(rel(got.k, k_want) <= 1e-13, "k {} vs {k_want}", got.k);
    }
    assert!(modes.windows(2).all(|w| w[0].k <= w[1].k));
    let _: &CavityMode = &modes[0];

    // A small but nonzero difference in the sides splits the two TE modes.
    let split = rect_cavity_modes(1.0, 1.0 - 5e-13, 2.0, 2);
    assert_eq!(split.len(), 2);
    assert_eq!((split[0].m, split[0].n), (1, 0));
    assert_eq!((split[1].m, split[1].n), (0, 1));
    assert!(split[0].k < split[1].k);
}

/// Independent evaluation of H(k0) and its magnitude scale.
fn slab_h_and_scale(k0: f64, a: f64, d: f64, t: f64, eps: f64) -> (f64, f64) {
    let kc2 = (PI / a).powi(2);
    let b1s = eps * k0 * k0 - kc2;
    let b2s = k0 * k0 - kc2;
    let cs = |bs: f64, l: f64| -> (f64, f64) {
        if bs > 0.0 {
            let bb = bs.sqrt();
            ((bb * l).cos(), (bb * l).sin() / bb)
        } else if bs < 0.0 {
            let g = (-bs).sqrt();
            ((g * l).cosh(), (g * l).sinh() / g)
        } else {
            (1.0, l)
        }
    };
    let (c1, s1) = cs(b1s, t);
    let (c2, s2) = cs(b2s, d - t);
    let t1 = c1 * s2;
    let t2 = s1 * c2;
    (t1 + t2, t1.abs() + t2.abs())
}

#[test]
fn slab_cavity_limits() {
    // (a) eps_r = 1 reproduces the empty-box TE_10p modes.
    let (a, d) = (1.0, 0.8);
    let roots = slab_cavity_te10p_k(a, d, 0.3, 1.0, 3).unwrap();
    assert_eq!(roots.len(), 3);
    for (p, r) in roots.iter().enumerate() {
        let p = (p + 1) as f64;
        let k = ((PI / a).powi(2) + (p * PI / d).powi(2)).sqrt();
        assert!(rel(*r, k) <= 1e-12, "p = {p}: {r} vs {k}");
    }

    // (b) a = 1, d = 0.8, t = 0.3, eps_r = 4.
    let (t, eps) = (0.3, 4.0);
    let roots = slab_cavity_te10p_k(a, d, t, eps, 6).unwrap();
    assert_eq!(roots.len(), 6);
    assert!(roots.windows(2).all(|w| w[0] < w[1]));
    for r in &roots {
        let (h, scale) = slab_h_and_scale(*r, a, d, t, eps);
        assert!(h.abs() <= 1e-12 * scale, "H({r}) = {h}, scale {scale}");
    }

    // Independent scan and bisection of G = b1 b2 H where b1^2, b2^2 > 0.
    let g = |k: f64| -> f64 {
        let kc2 = (PI / a).powi(2);
        let b1 = (eps * k * k - kc2).sqrt();
        let b2 = (k * k - kc2).sqrt();
        b1 * (b1 * t).cos() * (b2 * (d - t)).sin() + b2 * (b1 * t).sin() * (b2 * (d - t)).cos()
    };
    let k_lo = PI / a * (1.0 + 1e-9);
    let k_hi = roots[roots.len() - 1] * 1.01;
    let n_steps = 40_000;
    let mut g_roots = Vec::new();
    let mut x0 = k_lo;
    let mut g0 = g(x0);
    for i in 1..=n_steps {
        let x1 = k_lo + (k_hi - k_lo) * i as f64 / n_steps as f64;
        let g1 = g(x1);
        if (g0 < 0.0) != (g1 < 0.0) {
            let (mut lo, mut hi, mut glo) = (x0, x1, g0);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi {
                    break;
                }
                let gm = g(mid);
                if (gm < 0.0) == (glo < 0.0) {
                    lo = mid;
                    glo = gm;
                } else {
                    hi = mid;
                }
            }
            g_roots.push(0.5 * (lo + hi));
        }
        x0 = x1;
        g0 = g1;
    }
    let mut checked = 0;
    for r in &roots {
        if *r <= PI / a {
            continue; // b2^2 <= 0: outside the independent check.
        }
        let nearest = g_roots
            .iter()
            .copied()
            .min_by(|x, y| (x - r).abs().total_cmp(&(y - r).abs()))
            .unwrap();
        assert!(
            rel(*r, nearest) <= 1e-12,
            "root {r} vs independent {nearest}"
        );
        checked += 1;
    }
    assert!(checked >= 4, "only {checked} roots had b1^2, b2^2 > 0");
}

#[test]
fn cascade_empty_line_is_pure_phase() {
    let (a, _) = wr90();
    let f = 10e9;
    let len = 0.0123;
    let s = te10_cascade_s(a, f, &[(len, c(1.0, 0.0))], c(1.0, 0.0)).unwrap();
    let beta = te10_beta_real(a, f, 1.0);
    let expected = C64::new(0.0, -beta * len).exp();
    assert!(s[0][0].norm() <= 1e-14, "S11 = {}", s[0][0]);
    assert!(s[1][1].norm() <= 1e-14, "S22 = {}", s[1][1]);
    assert!((s[1][0] - expected).norm() <= 1e-14, "S21 = {}", s[1][0]);
    assert!((s[0][1] - expected).norm() <= 1e-14, "S12 = {}", s[0][1]);

    let empty = te10_cascade_s(a, f, &[], c(1.0, 0.0)).unwrap();
    assert!(empty[0][0].norm() <= 1e-15 && (empty[1][0] - c(1.0, 0.0)).norm() <= 1e-15);
}

#[test]
fn cascade_reciprocal_and_lossless() {
    let (a, _) = wr90();
    let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
    for _ in 0..50 {
        let f = 8e9 + 4e9 * rng.unit();
        let n = 1 + (rng.next_u64() % 5) as usize;
        let sections: Vec<(f64, C64)> = (0..n)
            .map(|_| (0.002 + 0.02 * rng.unit(), c(1.0 + 9.0 * rng.unit(), 0.0)))
            .collect();
        let s = te10_cascade_s(a, f, &sections, c(1.0, 0.0)).unwrap();
        let p1 = s[0][0].norm_sqr() + s[1][0].norm_sqr();
        let p2 = s[1][1].norm_sqr() + s[0][1].norm_sqr();
        assert!((p1 - 1.0).abs() <= 1e-13, "port 1 power {p1}");
        assert!((p2 - 1.0).abs() <= 1e-13, "port 2 power {p2}");
        assert!(
            (s[0][1] - s[1][0]).norm() <= 1e-13,
            "S12 {} vs S21 {}",
            s[0][1],
            s[1][0]
        );

        let reversed_sections: Vec<_> = sections.iter().rev().copied().collect();
        let reversed = te10_cascade_s(a, f, &reversed_sections, c(1.0, 0.0)).unwrap();
        let s21_error = (reversed[1][0] - s[1][0]).norm();
        let s11_error = (reversed[0][0] - s[1][1]).norm();
        let s22_error = (reversed[1][1] - s[0][0]).norm();
        assert!(
            s21_error <= 1e-13,
            "reversed S21 vs forward S21: {s21_error:e}"
        );
        assert!(
            s11_error <= 1e-13,
            "reversed S11 vs forward S22: {s11_error:e}"
        );
        assert!(
            s22_error <= 1e-13,
            "reversed S22 vs forward S11: {s22_error:e}"
        );
    }

    let evanescent = te10_cascade_s(a, 10e9, &[(0.2, c(0.1, 0.0))], c(1.0, 0.0)).unwrap();
    assert!(evanescent[1][0].norm() > 0.0);
    assert!((evanescent[0][1] - evanescent[1][0]).norm() <= 1e-13);
    assert!(evanescent[1][0].norm() < 1e-3);
    assert!(evanescent[0][0].norm() > 0.999);

    let sections = [(0.2, c(0.1, 0.0)), (0.01, c(4.0, 0.0))];
    let s = te10_cascade_s(a, 10e9, &sections, c(1.0, 0.0)).unwrap();
    let reversed = te10_cascade_s(a, 10e9, &[sections[1], sections[0]], c(1.0, 0.0)).unwrap();
    let s21_error = (reversed[1][0] - s[1][0]).norm();
    let s11_error = (reversed[0][0] - s[1][1]).norm();
    let s22_error = (reversed[1][1] - s[0][0]).norm();
    let s21_tolerance = 1e-13 * s[1][0].norm() + 1e-30;
    assert!(
        s21_error <= s21_tolerance,
        "evanescent reversed S21 vs forward S21: {s21_error:e} (tolerance {s21_tolerance:e})"
    );
    assert!(
        s11_error <= 1e-12,
        "evanescent reversed S11 vs forward S22: {s11_error:e}"
    );
    assert!(
        s22_error <= 1e-12,
        "evanescent reversed S22 vs forward S11: {s22_error:e}"
    );
}

#[test]
fn cascade_half_wave_slab_transparent() {
    let (a, _) = wr90();
    let f = 10e9;
    let eps = 4.0;
    let t = PI / te10_beta_real(a, f, eps);
    let sections = [(0.005, c(1.0, 0.0)), (t, c(eps, 0.0)), (0.007, c(1.0, 0.0))];
    let s = te10_cascade_s(a, f, &sections, c(1.0, 0.0)).unwrap();
    assert!(s[0][0].norm() <= 1e-13, "|S11| = {}", s[0][0].norm());
    // A quarter-wave slab is not transparent: the test can fail.
    let q = [(t / 2.0, c(eps, 0.0))];
    let sq = te10_cascade_s(a, f, &q, c(1.0, 0.0)).unwrap();
    assert!(sq[0][0].norm() > 0.1);
}

#[test]
fn coax_z0_reference() {
    let eta0 = MU0 * C0;
    let (z0, eps): (f64, f64) = (50.0, 2.1);
    let ratio = (2.0 * PI * z0 * eps.sqrt() / eta0).exp();
    let r_in = 0.000_456;
    let r_out = r_in * ratio;
    let z = coax_z0(r_in, r_out, eps, 1.0);
    assert!(rel(z, z0) <= 1e-12, "Z0 = {z}");
    assert!(rel((r_out / r_in).ln(), 2.0 * PI * z * eps.sqrt() / eta0) <= 1e-12);
    let beta = coax_tem_beta(1e9, eps, 1.0);
    assert!(rel(beta, 2.0 * PI * 1e9 / C0 * eps.sqrt()) <= 1e-14);
}

#[test]
fn shorted_guide_unit_modulus() {
    let (a, _) = wr90();
    for i in 0..20 {
        let l = 0.001 * i as f64;
        for f in [7e9, 10e9, 12.4e9] {
            let g = shorted_guide_gamma(a, l, f, c(1.0, 0.0));
            assert!((g.norm() - 1.0).abs() <= 1e-14, "|Gamma| = {}", g.norm());
            let beta = te10_beta_real(a, f, 1.0);
            let expected = -C64::new(0.0, -2.0 * beta * l).exp();
            assert!((g - expected).norm() <= 1e-14);
        }
    }
    let at_port = shorted_guide_gamma(a, 0.0, 10e9, c(1.0, 0.0));
    assert!((at_port - c(-1.0, 0.0)).norm() <= 1e-15);
}

/// Gauss-Legendre nodes and weights on [-1, 1] (Newton on P_n).
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let k = k as f64;
                let p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() <= 1e-16 {
                break;
            }
        }
        out.push((x, 2.0 / ((1.0 - x * x) * dp * dp)));
    }
    out
}

fn integrate<F: Fn(f64) -> f64>(rule: &[(f64, f64)], lo: f64, hi: f64, f: F) -> f64 {
    let (h, m) = (0.5 * (hi - lo), 0.5 * (hi + lo));
    rule.iter().map(|&(x, w)| w * f(m + h * x)).sum::<f64>() * h
}

#[test]
fn alpha_c_matches_numerical_wall_integral() {
    let (a, b) = wr90();
    let f = 10e9;
    let sigma = 5.8e7;
    let rule = gauss_legendre(24);
    let total: f64 = rule.iter().map(|&(_, w)| w).sum();
    assert!((total - 2.0).abs() <= 1e-14);
    for mu_r in [1.0, 2.5] {
        let omega = 2.0 * PI * f;
        let beta = te10_beta_real(a, f, 1.0);
        let rs = (omega * MU0 * mu_r / (2.0 * sigma)).sqrt();
        // TE10 with H0 = 1: Hz = cos(pi x / a), Hx = j beta a / pi sin(pi x / a),
        // Ey = -j omega mu0 a / pi sin(pi x / a).
        let hz = |x: f64| (PI * x / a).cos();
        let hx = |x: f64| beta * a / PI * (PI * x / a).sin();
        let ey = |x: f64| omega * MU0 * a / PI * (PI * x / a).sin();
        // Transported power: 1/2 Re integral of -Ey Hx* over the cross-section.
        let power = 0.5 * b * integrate(&rule, 0.0, a, |x| ey(x) * hx(x));
        // Side walls x = 0, a: tangential Hz (constant in y).
        let side = 2.0 * integrate(&rule, 0.0, b, |_| hz(0.0).powi(2));
        // Broad walls y = 0, b: tangential Hx and Hz.
        let broad = 2.0 * integrate(&rule, 0.0, a, |x| hx(x).powi(2) + hz(x).powi(2));
        let loss = 0.5 * rs * (side + broad);
        let alpha_num = loss / (2.0 * power);
        let alpha = te10_alpha_c(a, b, f, sigma, mu_r);
        assert!(
            rel(alpha, alpha_num) <= 1e-10,
            "alpha {alpha} vs numeric {alpha_num}"
        );
    }
}

#[test]
fn invalid_inputs_refused_or_nan() {
    let (a, b) = wr90();
    let invalid = |r: Result<Vec<f64>, FemError>| matches!(r, Err(FemError::Invalid(_)));
    assert!(invalid(slab_cavity_te10p_k(0.0, 0.8, 0.3, 4.0, 3)));
    assert!(invalid(slab_cavity_te10p_k(1.0, -0.8, 0.3, 4.0, 3)));
    assert!(invalid(slab_cavity_te10p_k(1.0, 0.8, 0.8, 4.0, 3)));
    assert!(invalid(slab_cavity_te10p_k(1.0, 0.8, 0.0, 4.0, 3)));
    assert!(invalid(slab_cavity_te10p_k(1.0, 0.8, 0.3, -4.0, 3)));
    assert!(invalid(slab_cavity_te10p_k(1.0, 0.8, 0.3, f64::NAN, 3)));
    assert!(invalid(slab_cavity_te10p_k(1.0, 0.8, 0.3, 4.0, usize::MAX)));
    assert_eq!(slab_cavity_te10p_k(1.0, 0.8, 0.3, 4.0, 0), Ok(Vec::new()));

    let one = c(1.0, 0.0);
    assert!(matches!(
        te10_cascade_s(-a, 1e10, &[], one),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        te10_cascade_s(a, 0.0, &[], one),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        te10_cascade_s(a, 1e10, &[(-0.01, one)], one),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        te10_cascade_s(a, 1e10, &[(0.01, c(f64::NAN, 0.0))], one),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        te10_cascade_s(a, 1e10, &[], c(f64::INFINITY, 0.0)),
        Err(FemError::Invalid(_))
    ));

    assert!(rect_waveguide_kc(0.0, b, 1, 0).is_nan());
    let nb = rect_waveguide_beta(a, b, 1, 0, -1.0, one, 1.0);
    assert!(nb.re.is_nan() && nb.im.is_nan());
    let nz = te_wave_impedance(c(0.0, 0.0), 1e10, 1.0);
    assert!(nz.re.is_nan() && nz.im.is_nan());
    assert!(rect_cavity_modes(1.0, 0.0, 1.0, 5).is_empty());
    assert!(rect_cavity_modes(1.0, 1.0, 1.0, 0).is_empty());
    assert!(coax_z0(2.0, 1.0, 1.0, 1.0).is_nan());
    assert!(coax_tem_beta(1e9, 0.0, 1.0).is_nan());
    let ng = shorted_guide_gamma(a, -0.01, 1e10, one);
    assert!(ng.re.is_nan() && ng.im.is_nan());
    assert!(te10_alpha_c(a, b, 5e9, 5.8e7, 1.0).is_nan()); // below cutoff
    assert!(te10_alpha_c(a, b, 1e10, 0.0, 1.0).is_nan());
}
