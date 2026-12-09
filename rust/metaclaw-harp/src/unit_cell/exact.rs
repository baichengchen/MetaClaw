//! Exact normal-incidence references in the result's convention
//! (`exp(+j omega t)`, incidence from +z, S11 referred to the reference plane
//! `z_r`, S21 from `z_r` to z = 0). Used by tests and qualification scripts.
use crate::aperture_tiles::Complex64;
use crate::periodic_cell::layout::{C0, ETA0};

/// Refractive index of `epsilon_r (1 - j tan delta)` with `Im(n) <= 0`.
pub fn index(epsilon_r: f64, loss_tangent: f64) -> Complex64 {
    let n = Complex64::new(epsilon_r, -epsilon_r * loss_tangent).sqrt();
    if n.im > 0.0 { -n } else { n }
}

/// Free-standing slab from z = 0 to `d` in vacuum: `(S11 at z_r, S21 z_r -> 0)`.
pub fn airy_slab(
    epsilon_r: f64,
    loss_tangent: f64,
    d: f64,
    z_r: f64,
    f: f64,
) -> (Complex64, Complex64) {
    let k0 = 2.0 * std::f64::consts::PI * f / C0;
    let n = index(epsilon_r, loss_tangent);
    let one = Complex64::new(1.0, 0.0);
    let r12 = (one - n) / (one + n);
    let jd = Complex64::new(0.0, -1.0) * n * k0 * d;
    let e1 = jd.exp();
    let e2 = (jd * 2.0).exp();
    let den = one - r12 * r12 * e2;
    let r = r12 * (one - e2) / den;
    let t = (one - r12 * r12) * e1 / den;
    let back = Complex64::from_polar(1.0, -2.0 * k0 * (z_r - d));
    let path = Complex64::from_polar(1.0, -k0 * (z_r - d));
    (r * back, t * path)
}

/// Slab from z = 0 to `d` on an ideal metal plane at z = 0: S11 at `z_r`.
pub fn metal_backed_slab(epsilon_r: f64, loss_tangent: f64, d: f64, z_r: f64, f: f64) -> Complex64 {
    let k0 = 2.0 * std::f64::consts::PI * f / C0;
    let n = index(epsilon_r, loss_tangent);
    let eta = Complex64::new(ETA0, 0.0) / n;
    let x = n * k0 * d;
    let z_in = Complex64::new(0.0, 1.0) * eta * x.tan();
    let gamma = (z_in - ETA0) / (z_in + ETA0);
    gamma * Complex64::from_polar(1.0, -2.0 * k0 * (z_r - d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vacuum_slab_is_a_pure_delay() {
        let (s11, s21) = airy_slab(1.0, 0.0, 1e-3, 2e-3, 6e10);
        let k0 = 2.0 * std::f64::consts::PI * 6e10 / C0;
        assert!(s11.norm() < 1e-15);
        assert!((s21 - Complex64::from_polar(1.0, -k0 * 2e-3)).norm() < 1e-12);
    }

    #[test]
    fn lossless_slab_conserves_power_and_metal_reflects_fully() {
        let (s11, s21) = airy_slab(2.55, 0.0, 1e-3, 2e-3, 6.4e10);
        assert!((s11.norm_sqr() + s21.norm_sqr() - 1.0).abs() < 1e-12);
        let g = metal_backed_slab(2.55, 0.0, 1e-3, 2e-3, 6.4e10);
        assert!((g.norm() - 1.0).abs() < 1e-12);
        // Zero thickness: a short at z = 0 seen from z_r.
        let k0 = 2.0 * std::f64::consts::PI * 6.4e10 / C0;
        let g0 = metal_backed_slab(2.55, 0.0, 0.0, 2e-3, 6.4e10);
        assert!((g0 + Complex64::from_polar(1.0, -2.0 * k0 * 2e-3)).norm() < 1e-12);
        let (_, t) = airy_slab(2.55, 0.02, 1e-3, 2e-3, 6.4e10);
        assert!(t.norm() < 1.0);
    }
}
