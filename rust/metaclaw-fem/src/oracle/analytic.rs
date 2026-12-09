//! Closed-form electromagnetic references used by the oracle stages (ORACLE.md).
//!
//! SI units, peak phasors, time convention `exp(+j omega t)`. Functions whose
//! signature returns `Result` refuse invalid input with [`FemError::Invalid`].
//! Functions that return a plain number never panic on invalid input: they
//! return NaN (both parts for a complex result) or an empty list, as stated
//! in each doc comment.

use crate::error::{FemError, Result};
use crate::types::{C0, C64, MU0};
use core::f64::consts::PI;

/// Free-space wave impedance `eta0 = MU0 * C0` in ohms.
fn eta0() -> f64 {
    MU0 * C0
}

/// Free-space wavenumber `2 pi f / C0`.
fn k0_of(freq_hz: f64) -> f64 {
    2.0 * PI * freq_hz / C0
}

fn pos(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn c_nan() -> C64 {
    C64::new(f64::NAN, f64::NAN)
}

fn c_finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// Inner (a, b) dimensions of the WR-90 rectangular waveguide in metres:
/// `(0.02286, 0.01016)`.
pub fn wr90() -> (f64, f64) {
    (0.02286, 0.01016)
}

/// Cutoff wavenumber `sqrt((m pi / a)^2 + (n pi / b)^2)` of the TE/TM_mn mode
/// of an `a x b` rectangular guide.
///
/// Precondition: `a > 0`, `b > 0` finite. Otherwise returns NaN.
pub fn rect_waveguide_kc(a: f64, b: f64, m: u32, n: u32) -> f64 {
    if !pos(a) || !pos(b) {
        return f64::NAN;
    }
    let kx = f64::from(m) * PI / a;
    let ky = f64::from(n) * PI / b;
    (kx * kx + ky * ky).sqrt()
}

/// Square root on the guided-wave branch: `Im <= 0`, and `Re >= 0` when the
/// imaginary part vanishes.
fn guided_sqrt(z: C64) -> C64 {
    let mut s = z.sqrt();
    if s.im > 0.0 {
        s = -s;
    }
    if s.im == 0.0 {
        // Normalise the sign of a real root and any negative zero.
        s = C64::new(s.re.abs(), 0.0);
    }
    s
}

/// Propagation constant of the TE/TM_mn mode of an `a x b` guide filled with
/// `eps_r`, `mu_r`: `beta = sqrt(k0^2 eps_r mu_r - kc^2)`, on the branch with
/// `Im(beta) <= 0` (and `Re(beta) >= 0` when propagating).
///
/// Precondition: `a, b, freq_hz > 0`, `mu_r > 0`, `eps_r` finite. Otherwise
/// returns NaN in both parts.
pub fn rect_waveguide_beta(
    a: f64,
    b: f64,
    m: u32,
    n: u32,
    freq_hz: f64,
    eps_r: C64,
    mu_r: f64,
) -> C64 {
    if !pos(a) || !pos(b) || !pos(freq_hz) || !pos(mu_r) || !c_finite(eps_r) {
        return c_nan();
    }
    let k0 = k0_of(freq_hz);
    let kc = rect_waveguide_kc(a, b, m, n);
    let beta_sq = eps_r * (k0 * k0 * mu_r) - C64::new(kc * kc, 0.0);
    guided_sqrt(beta_sq)
}

/// TE wave impedance `omega MU0 mu_r / beta` in ohms.
///
/// Precondition: `freq_hz > 0`, `mu_r > 0`, `beta` finite and nonzero.
/// Otherwise returns NaN in both parts.
pub fn te_wave_impedance(beta: C64, freq_hz: f64, mu_r: f64) -> C64 {
    if !pos(freq_hz) || !pos(mu_r) || !c_finite(beta) || beta == C64::new(0.0, 0.0) {
        return c_nan();
    }
    C64::new(2.0 * PI * freq_hz * MU0 * mu_r, 0.0) / beta
}

/// One resonant mode of a rectangular PEC cavity.
#[derive(Clone, Debug, PartialEq)]
pub struct CavityMode {
    /// Resonant wavenumber in rad/m.
    pub k: f64,
    /// `true` for TE_mnp, `false` for TM_mnp.
    pub te: bool,
    /// Index along x (side `a`).
    pub m: u32,
    /// Index along y (side `b`).
    pub n: u32,
    /// Index along z (side `d`).
    pub p: u32,
}

/// Lowest `count` PEC box modes counting multiplicity: TE_mnp (p >= 1, (m, n) != (0, 0)),
/// TM_mnp (m >= 1, n >= 1, p >= 0); sorted by k, then TE before TM, then (m, n, p).
///
/// Precondition: `a, b, d > 0` finite. Otherwise (or for
/// `count == 0`) returns an empty list.
pub fn rect_cavity_modes(a: f64, b: f64, d: f64, count: usize) -> Vec<CavityMode> {
    if !pos(a) || !pos(b) || !pos(d) || count == 0 {
        return Vec::new();
    }
    let mut sides = [a, b, d];
    sides.sort_by(f64::total_cmp);
    let mut limit = 2.0 * (PI / sides[1]).hypot(PI / sides[2]);
    let index_cap = f64::from(u32::MAX - 1);
    loop {
        let ma = (limit * a / PI).floor();
        let nb = (limit * b / PI).floor();
        let pd = (limit * d / PI).floor();
        if !(ma.is_finite() && nb.is_finite() && pd.is_finite())
            || ma > index_cap
            || nb > index_cap
            || pd > index_cap
        {
            return Vec::new();
        }
        let (ma, nb, pd) = (ma as u32, nb as u32, pd as u32);
        let mut modes = Vec::new();
        for m in 0..=ma {
            for n in 0..=nb {
                for p in 0..=pd {
                    let kx = f64::from(m) * PI / a;
                    let ky = f64::from(n) * PI / b;
                    let kz = f64::from(p) * PI / d;
                    // Sum in a consistent order for permutations of the same terms.
                    let mut components = [kx, ky, kz];
                    components.sort_by(f64::total_cmp);
                    let [x, y, z] = components;
                    let k = x.hypot(y).hypot(z);
                    if k > limit {
                        continue;
                    }
                    if p >= 1 && (m, n) != (0, 0) {
                        modes.push(CavityMode {
                            k,
                            te: true,
                            m,
                            n,
                            p,
                        });
                    }
                    if m >= 1 && n >= 1 {
                        modes.push(CavityMode {
                            k,
                            te: false,
                            m,
                            n,
                            p,
                        });
                    }
                }
            }
        }
        if modes.len() >= count {
            modes.sort_by(|x, y| {
                x.k.total_cmp(&y.k)
                    .then(y.te.cmp(&x.te))
                    .then(x.m.cmp(&y.m))
                    .then(x.n.cmp(&y.n))
                    .then(x.p.cmp(&y.p))
            });
            modes.truncate(count);
            return modes;
        }
        limit *= 2.0;
    }
}

/// `cos(b L)` written in terms of `b^2` (cosh form when `b^2 < 0`).
fn cos_of_sq(b_sq: f64, len: f64) -> f64 {
    if b_sq > 0.0 {
        (b_sq.sqrt() * len).cos()
    } else if b_sq < 0.0 {
        ((-b_sq).sqrt() * len).cosh()
    } else {
        1.0
    }
}

/// `S(b, L) = sin(b L) / b` written in terms of `b^2` (`L` when `b = 0`, sinh
/// form when `b^2 < 0`).
fn sinc_of_sq(b_sq: f64, len: f64) -> f64 {
    if b_sq > 0.0 {
        let b = b_sq.sqrt();
        (b * len).sin() / b
    } else if b_sq < 0.0 {
        let g = (-b_sq).sqrt();
        (g * len).sinh() / g
    } else {
        len
    }
}

/// Characteristic function `H(k0)` of the slab-loaded TE_10p cavity.
fn slab_h(k0: f64, a: f64, d: f64, t: f64, eps_r: f64) -> f64 {
    let kc_sq = (PI / a) * (PI / a);
    let b1_sq = eps_r * k0 * k0 - kc_sq;
    let b2_sq = k0 * k0 - kc_sq;
    cos_of_sq(b1_sq, t) * sinc_of_sq(b2_sq, d - t) + sinc_of_sq(b1_sq, t) * cos_of_sq(b2_sq, d - t)
}

/// Maximum number of scan steps before [`slab_cavity_te10p_k`] gives up.
const SLAB_SCAN_MAX_STEPS: u64 = 100_000_000;

/// k0 of the TE_10p modes of a PEC box (x: a, z: d) with dielectric eps_r for 0 <= z < t:
/// roots of H(k0) = cos(b1 t) S(b2, d - t) + S(b1, t) cos(b2 (d - t)), S(b, L) = sin(b L) / b
/// (L when b = 0; sinh/cosh forms when b^2 < 0), b1^2 = eps_r k0^2 - (pi/a)^2, b2^2 = k0^2 - (pi/a)^2.
/// Scan k0 upward from pi/a / sqrt(eps_r) in steps of 1e-3 of that value, bisect each sign
/// change to relative 1e-15, return the first `count` roots.
///
/// Refuses (`Invalid`) nonpositive or nonfinite `a`, `d`, `eps_r`, and `t`
/// outside `(0, d)`. Returns `Numerical` if fewer than `count` roots are found
/// within 1e8 scan steps or `H` is not finite.
pub fn slab_cavity_te10p_k(a: f64, d: f64, t: f64, eps_r: f64, count: usize) -> Result<Vec<f64>> {
    if !pos(a) {
        return Err(FemError::Invalid(format!(
            "slab cavity: width a must be positive and finite, got {a}"
        )));
    }
    if !pos(d) {
        return Err(FemError::Invalid(format!(
            "slab cavity: length d must be positive and finite, got {d}"
        )));
    }
    if !(t.is_finite() && t > 0.0 && t < d) {
        return Err(FemError::Invalid(format!(
            "slab cavity: slab thickness t must lie in (0, d) = (0, {d}), got {t}"
        )));
    }
    if !pos(eps_r) {
        return Err(FemError::Invalid(format!(
            "slab cavity: eps_r must be positive and finite, got {eps_r}"
        )));
    }
    if count as u64 > SLAB_SCAN_MAX_STEPS + 1 {
        return Err(FemError::Invalid(format!(
            "slab cavity: root count {count} exceeds the scan budget"
        )));
    }
    let mut roots = Vec::new();
    if count == 0 {
        return Ok(roots);
    }
    let start = PI / a / eps_r.sqrt();
    let step = 1e-3 * start;
    let h = |k: f64| slab_h(k, a, d, t, eps_r);
    let mut lo = start;
    let mut h_lo = h(lo);
    if !pos(step) || !h_lo.is_finite() {
        return Err(FemError::Numerical(format!(
            "slab cavity: cannot start a finite scan at k0 = {lo} with step {step}"
        )));
    }
    if h_lo == 0.0 {
        roots.push(lo);
    }
    let mut i: u64 = 0;
    while roots.len() < count {
        i += 1;
        if i > SLAB_SCAN_MAX_STEPS {
            return Err(FemError::Numerical(format!(
                "slab cavity: found {} of {count} roots within {SLAB_SCAN_MAX_STEPS} scan steps",
                roots.len()
            )));
        }
        let hi = start + (i as f64) * step;
        let h_hi = h(hi);
        if !h_hi.is_finite() {
            return Err(FemError::Numerical(format!(
                "slab cavity: H(k0) is not finite at k0 = {hi}"
            )));
        }
        if h_hi == 0.0 {
            roots.push(hi);
        } else if h_lo != 0.0 && (h_lo < 0.0) != (h_hi < 0.0) {
            roots.push(bisect(&h, lo, hi, h_lo));
        }
        lo = hi;
        h_lo = h_hi;
    }
    roots.truncate(count);
    Ok(roots)
}

/// Bisects a sign change of `f` on `[lo, hi]` to relative width 1e-15.
fn bisect<F: Fn(f64) -> f64>(f: &F, mut lo: f64, mut hi: f64, mut f_lo: f64) -> f64 {
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if hi - lo <= 1e-15 * hi.abs() || mid <= lo || mid >= hi {
            break;
        }
        let f_mid = f(mid);
        if f_mid == 0.0 {
            return mid;
        }
        if (f_mid < 0.0) == (f_lo < 0.0) {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Characteristic impedance of a coaxial line,
/// `eta0 sqrt(mu_r / eps_r) ln(r_out / r_in) / (2 pi)` with `eta0 = MU0 * C0`.
///
/// Precondition: `0 < r_in < r_out`, `eps_r, mu_r > 0`, all finite.
/// Otherwise returns NaN.
pub fn coax_z0(r_in: f64, r_out: f64, eps_r: f64, mu_r: f64) -> f64 {
    if !pos(r_in) || !pos(r_out) || r_out <= r_in || !pos(eps_r) || !pos(mu_r) {
        return f64::NAN;
    }
    eta0() * (mu_r / eps_r).sqrt() * (r_out / r_in).ln() / (2.0 * PI)
}

/// TEM propagation constant of a coaxial line, `k0 sqrt(eps_r mu_r)` in rad/m.
///
/// Precondition: `freq_hz, eps_r, mu_r > 0` finite. Otherwise returns NaN.
pub fn coax_tem_beta(freq_hz: f64, eps_r: f64, mu_r: f64) -> f64 {
    if !pos(freq_hz) || !pos(eps_r) || !pos(mu_r) {
        return f64::NAN;
    }
    k0_of(freq_hz) * (eps_r * mu_r).sqrt()
}

/// TE10 propagation constant in an `a`-wide guide filled with `eps_r`.
fn te10_beta(a: f64, freq_hz: f64, eps_r: C64) -> C64 {
    let k0 = k0_of(freq_hz);
    let kc = PI / a;
    guided_sqrt(eps_r * (k0 * k0) - C64::new(kc * kc, 0.0))
}

fn validate_te10(a: f64, freq_hz: f64, what: &str) -> Result<()> {
    if !pos(a) {
        return Err(FemError::Invalid(format!(
            "{what}: guide width a must be positive and finite, got {a}"
        )));
    }
    if !pos(freq_hz) {
        return Err(FemError::Invalid(format!(
            "{what}: frequency must be positive and finite, got {freq_hz}"
        )));
    }
    Ok(())
}

/// TE10 S-matrix of a cascade of full-cross-section sections [(length, eps_r)], reference planes at
/// the outer ends, normalised to the TE10 impedance of `port_eps_r`; ABCD of a section:
/// [[cos bL, j Z sin bL], [j sin bL / Z, cos bL]], Z = omega mu0 / b.
///
/// Returns `[[S11, S12], [S21, S22]]`. An empty `sections` list is a
/// zero-length line. Refuses (`Invalid`) nonpositive `a` or frequency,
/// negative or nonfinite lengths and nonfinite permittivities; returns
/// `Numerical` when the port medium is exactly at cutoff or the result is
/// not finite. A section at cutoff uses the finite limit of its ABCD matrix.
/// S12 is returned equal to S21 (reciprocal sections).
pub fn te10_cascade_s(
    a: f64,
    freq_hz: f64,
    sections: &[(f64, C64)],
    port_eps_r: C64,
) -> Result<[[C64; 2]; 2]> {
    validate_te10(a, freq_hz, "te10 cascade")?;
    if !c_finite(port_eps_r) {
        return Err(FemError::Invalid(format!(
            "te10 cascade: port eps_r must be finite, got {port_eps_r}"
        )));
    }
    let omega_mu0 = C64::new(2.0 * PI * freq_hz * MU0, 0.0);
    let j = C64::new(0.0, 1.0);
    let one = C64::new(1.0, 0.0);
    let zero = C64::new(0.0, 0.0);
    // Running ABCD product, from port 1 towards port 2.
    let mut abcd = [[one, zero], [zero, one]];
    for (idx, &(len, eps)) in sections.iter().enumerate() {
        if !(len.is_finite() && len >= 0.0) {
            return Err(FemError::Invalid(format!(
                "te10 cascade: section {idx} length must be finite and nonnegative, got {len}"
            )));
        }
        if !c_finite(eps) {
            return Err(FemError::Invalid(format!(
                "te10 cascade: section {idx} eps_r must be finite, got {eps}"
            )));
        }
        let b = te10_beta(a, freq_hz, eps);
        let bl = b * len;
        let c = bl.cos();
        let s_over_b = if b == zero {
            C64::new(len, 0.0)
        } else {
            bl.sin() / b
        };
        let sec = [
            [c, j * omega_mu0 * s_over_b],
            [j * b * b * s_over_b / omega_mu0, c],
        ];
        abcd = [
            [
                abcd[0][0] * sec[0][0] + abcd[0][1] * sec[1][0],
                abcd[0][0] * sec[0][1] + abcd[0][1] * sec[1][1],
            ],
            [
                abcd[1][0] * sec[0][0] + abcd[1][1] * sec[1][0],
                abcd[1][0] * sec[0][1] + abcd[1][1] * sec[1][1],
            ],
        ];
    }
    let bp = te10_beta(a, freq_hz, port_eps_r);
    if bp == zero {
        return Err(FemError::Numerical(
            "te10 cascade: the port medium is exactly at TE10 cutoff".to_string(),
        ));
    }
    let z0 = omega_mu0 / bp;
    let [[aa, bb], [cc, dd]] = abcd;
    let den = aa + bb / z0 + cc * z0 + dd;
    let s11 = (aa + bb / z0 - cc * z0 - dd) / den;
    let s21 = C64::new(2.0, 0.0) / den;
    let s22 = (-aa + bb / z0 - cc * z0 + dd) / den;
    // Every section's ABCD matrix has unit determinant, so the cascade is
    // reciprocal and S12 = S21. Computing 2 (AD - BC) / den instead cancels
    // catastrophically for evanescent sections.
    let s = [[s11, s21], [s21, s22]];
    if !s.iter().flatten().all(|&v| c_finite(v)) {
        return Err(FemError::Numerical(
            "te10 cascade: S-matrix is not finite".to_string(),
        ));
    }
    Ok(s)
}

/// Reflection at a port a distance l before a PEC short in an empty TE10 guide: -exp(-2 j beta l).
///
/// `beta` is the TE10 propagation constant of a guide of width `a` filled
/// with `eps_r` (branch `Im(beta) <= 0`). Precondition: `a, freq_hz > 0`,
/// `l >= 0`, all finite. Otherwise returns NaN in both parts.
pub fn shorted_guide_gamma(a: f64, l: f64, freq_hz: f64, eps_r: C64) -> C64 {
    if !pos(a) || !pos(freq_hz) || !(l.is_finite() && l >= 0.0) || !c_finite(eps_r) {
        return c_nan();
    }
    let b = te10_beta(a, freq_hz, eps_r);
    -(C64::new(0.0, -2.0) * b * l).exp()
}

/// TE10 conductor attenuation (Np/m) with Leontovich walls, R_s = sqrt(omega mu0 mu_r / (2 sigma)):
/// alpha_c = R_s (2 b pi^2 + a^3 k^2) / (a^3 b beta k eta), k = k0, eta = eta0 (vacuum fill).
///
/// `mu_r` is the wall permeability. Precondition: `a, b, freq_hz, sigma,
/// mu_r > 0` finite and the frequency above the TE10 cutoff. Otherwise
/// returns NaN.
pub fn te10_alpha_c(a: f64, b: f64, freq_hz: f64, sigma: f64, mu_r: f64) -> f64 {
    if !pos(a) || !pos(b) || !pos(freq_hz) || !pos(sigma) || !pos(mu_r) {
        return f64::NAN;
    }
    let omega = 2.0 * PI * freq_hz;
    let k = k0_of(freq_hz);
    let beta_sq = k * k - (PI / a) * (PI / a);
    if beta_sq <= 0.0 {
        return f64::NAN;
    }
    let beta = beta_sq.sqrt();
    let rs = (omega * MU0 * mu_r / (2.0 * sigma)).sqrt();
    let a3 = a * a * a;
    rs * (2.0 * b * PI * PI + a3 * k * k) / (a3 * b * beta * k * eta0())
}
