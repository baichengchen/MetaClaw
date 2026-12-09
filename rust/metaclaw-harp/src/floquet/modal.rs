//! Two-direction Floquet extraction for a homogeneous-air Yee observation plane.
//!
//! Reported fields use peak phasors with `exp(+j omega t)` and transverse
//! dependence `exp(-j(kx*x+ky*y))`. A spatial projection therefore uses the
//! positive exponential. E and H temporal DFTs must each use their **actual**
//! timestamps; this module never applies an additional half-step correction.
//!
//! Every modal coefficient is a tangential electric-field amplitude in V/m.
//! At (0,0), the basis is global (+X,+Y) on BOTH sides. Otherwise the signed
//! tangential basis is TE=(-qy,qx)/qt, TM=(qx,qy)/qt, for both +Z and -Z waves.
//! Here q is the centered Yee derivative symbol, or k for continuum extraction.
//! This deliberately avoids direction-dependent flips in the electric basis.
//! Evanescent amplitudes retain that field convention and have no power wave.

use std::f64::consts::PI;

pub type C = rustfft::num_complex::Complex64;
pub const EPS0: f64 = 8.854_187_812_8e-12;
pub const MU0: f64 = 1.256_637_062_12e-6;
pub const C0: f64 = 299_792_458.0;
pub const BASIS_CONVENTION: &str = "peak exp(+jwt), exp(-j k_parallel dot r); 00 global +X,+Y both directions; higher TE=(-qy,qx)/qt, TM=(qx,qy)/qt both directions; tangential-E amplitudes; evanescent power unavailable";

#[derive(Clone, Copy, Debug, Default)]
pub struct PlaneCoefficients {
    pub ex: C,
    pub ey: C,
    pub hx: C,
    pub hy: C,
}

impl PlaneCoefficients {
    /// Signed +Z physical Poynting flux. Inputs must share one z reference.
    pub fn signed_flux(self, area_m2: f64) -> f64 {
        0.5 * area_m2 * (self.ex * self.hy.conj() - self.ey * self.hx.conj()).re
    }

    fn finite(self) -> bool {
        [self.ex, self.ey, self.hx, self.hy]
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Extracted {
    /// +Z wave tangential-electric amplitudes, in V/m, at the requested z_ref.
    pub plus: [C; 2],
    /// -Z wave tangential-electric amplitudes, in V/m, at the requested z_ref.
    pub minus: [C; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Mode {
    pub frequency_hz: f64,
    pub kx: f64,
    pub ky: f64,
    /// Physical outgoing branch: positive real or negative imaginary.
    pub kz_physical: C,
    /// Yee axial phase constant (continuum value for Mode::continuum).
    pub kz_discrete: C,
    /// Tangential-E modal admittances: TE/TM, or X/Y at (0,0).
    pub admittance: [C; 2],
    pub basis: [[f64; 2]; 2],
    pub propagating: bool,
    pub discrete_propagating: bool,
    pub qx: f64,
    pub qy: f64,
    pub qz: C,
    pub omega_effective: f64,
}

fn branch(value: f64) -> C {
    if value > 0.0 {
        C::new(value.sqrt(), 0.0)
    } else {
        C::new(0.0, -(-value).sqrt())
    }
}

fn finite_positive(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite() && *v > 0.0)
}

impl Mode {
    /// Physical air modes, useful for analytic tests and a converged continuum
    /// extraction. Production Yee propagation should use Mode::yee instead.
    pub fn continuum(frequency_hz: f64, kx: f64, ky: f64) -> Result<Self, String> {
        Self::build(frequency_hz, kx, ky, None)
    }

    /// Exact eigenvectors of the lossless Cartesian leapfrog Yee exterior.
    /// dx,dy,dz are metres, dt seconds, kx/ky radians per metre.
    pub fn yee(
        frequency_hz: f64,
        kx: f64,
        ky: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        dt: f64,
    ) -> Result<Self, String> {
        if !finite_positive(&[dx, dy, dz, dt]) {
            return Err("modal Yee spacings and dt must be positive and finite".into());
        }
        if kx.abs() * dx >= PI || ky.abs() * dy >= PI {
            return Err("retained mode exceeds the transverse Yee Nyquist range".into());
        }
        if frequency_hz * dt >= 0.5 {
            return Err("frequency exceeds temporal Nyquist range".into());
        }
        let courant =
            C0 * dt * (dx.recip().powi(2) + dy.recip().powi(2) + dz.recip().powi(2)).sqrt();
        if !courant.is_finite() || courant > 1.0 + 1e-12 {
            return Err("modal Yee clock violates the 3D vacuum CFL bound".into());
        }
        Self::build(frequency_hz, kx, ky, Some([dx, dy, dz, dt]))
    }

    fn build(frequency_hz: f64, kx: f64, ky: f64, grid: Option<[f64; 4]>) -> Result<Self, String> {
        if !finite_positive(&[frequency_hz]) || !kx.is_finite() || !ky.is_finite() {
            return Err("modal frequency and wave numbers must be finite".into());
        }
        let omega = 2.0 * PI * frequency_hz;
        // Constitutive constants are kept consistent with the propagation
        // coefficients. The tabulated vacuum c differs by <3e-10 relatively.
        let k0 = omega * (EPS0 * MU0).sqrt();
        let physical_sq = k0 * k0 - kx * kx - ky * ky;
        if physical_sq.abs() <= 1e-14 * k0 * k0 {
            return Err("exactly grazing physical mode has singular power normalization".into());
        }
        let (qx, qy, omega_effective) = match grid {
            Some([dx, dy, _, dt]) => (
                2.0 * (0.5 * kx * dx).sin() / dx,
                2.0 * (0.5 * ky * dy).sin() / dy,
                2.0 * (0.5 * omega * dt).sin() / dt,
            ),
            None => (kx, ky, omega),
        };
        let discrete_sq = omega_effective.powi(2) * EPS0 * MU0 - qx * qx - qy * qy;
        if discrete_sq.abs() <= 1e-14 * k0 * k0 {
            return Err("exactly grazing discrete mode has singular extraction admittance".into());
        }
        let qz = branch(discrete_sq);
        let kz_discrete = match grid {
            Some([_, _, dz, _]) if discrete_sq > 0.0 => {
                let sine = qz.re * dz / 2.0;
                if sine >= 1.0 {
                    return Err("mode falls in the axial Yee stop band".into());
                }
                C::new(2.0 * sine.asin() / dz, 0.0)
            }
            Some([_, _, dz, _]) => C::new(0.0, -2.0 * (-qz.im * dz / 2.0).asinh() / dz),
            None => qz,
        };
        let qt = qx.hypot(qy);
        let (basis, admittance) = if qt == 0.0 {
            let y = qz / (omega_effective * MU0);
            ([[1.0, 0.0], [0.0, 1.0]], [y, y])
        } else {
            (
                [[-qy / qt, qx / qt], [qx / qt, qy / qt]],
                [
                    qz / (omega_effective * MU0),
                    C::new(omega_effective * EPS0, 0.0) / qz,
                ],
            )
        };
        Ok(Self {
            frequency_hz,
            kx,
            ky,
            kz_physical: branch(physical_sq),
            kz_discrete,
            admittance,
            basis,
            propagating: physical_sq > 0.0,
            discrete_propagating: discrete_sq > 0.0,
            qx,
            qy,
            qz,
            omega_effective,
        })
    }

    /// Separate both directions while aligning staggered tangential E and H
    /// directly to z_ref. No interpolation or cosine attenuation is introduced.
    /// The E components share z_e, the H components z_h. Their independent
    /// xy phases and actual-clock temporal DFTs must already have been applied.
    pub fn extract(
        self,
        fields: PlaneCoefficients,
        z_e: f64,
        z_h: f64,
        z_ref: f64,
    ) -> Result<Extracted, String> {
        if !fields.finite() || ![z_e, z_h, z_ref].iter().all(|v| v.is_finite()) {
            return Err("nonfinite plane fields or observation coordinates".into());
        }
        let ep = phase(self.kz_discrete, z_e - z_ref);
        let em = phase(self.kz_discrete, z_ref - z_e);
        let hp = phase(self.kz_discrete, z_h - z_ref);
        let hm = phase(self.kz_discrete, z_ref - z_h);
        let den = ep * hm + em * hp;
        if !den.re.is_finite() || !den.im.is_finite() || den.norm() < 1e-12 {
            return Err("singular or overflowing staggered plane extraction".into());
        }
        let mut out = Extracted::default();
        for p in 0..2 {
            let e = fields.ex * self.basis[p][0] + fields.ey * self.basis[p][1];
            // -zhat cross H = (Hy,-Hx): +Y*E for a +Z wave, -Y*E for -Z.
            let h_over_y =
                (fields.hy * self.basis[p][0] - fields.hx * self.basis[p][1]) / self.admittance[p];
            out.plus[p] = (e * hm + h_over_y * em) / den;
            out.minus[p] = (e * hp - h_over_y * ep) / den;
            if ![out.plus[p], out.minus[p]]
                .iter()
                .all(|z| z.re.is_finite() && z.im.is_finite())
            {
                return Err("nonfinite extracted modal coefficients".into());
            }
        }
        Ok(out)
    }

    /// Multiply a propagating tangential-E coefficient by this factor to
    /// obtain a peak-convention power wave in sqrt(W). Evanescent modes and
    /// physical/discrete classification mismatches deliberately return None.
    pub fn power_scale(self, area_m2: f64, polarization: usize) -> Option<f64> {
        if polarization >= 2
            || !area_m2.is_finite()
            || area_m2 <= 0.0
            || !self.propagating
            || !self.discrete_propagating
            || self.admittance[polarization].re <= 0.0
        {
            None
        } else {
            Some((0.5 * area_m2 * self.admittance[polarization].re).sqrt())
        }
    }

    /// Reconstruct coincident fields at displacement z from the extraction
    /// reference. This retains evanescent interference in signed flux checks.
    pub fn fields_at(self, waves: Extracted, z: f64) -> PlaneCoefficients {
        let mut f = PlaneCoefficients::default();
        let pp = phase(self.kz_discrete, z);
        let pm = phase(self.kz_discrete, -z);
        for p in 0..2 {
            let e = waves.plus[p] * pp + waves.minus[p] * pm;
            let h = self.admittance[p] * (waves.plus[p] * pp - waves.minus[p] * pm);
            f.ex += e * self.basis[p][0];
            f.ey += e * self.basis[p][1];
            f.hy += h * self.basis[p][0];
            f.hx -= h * self.basis[p][1];
        }
        f
    }
}

/// exp(-j*kz*distance), decaying for kz=-j*alpha and distance>0.
pub fn phase(kz: C, distance_m: f64) -> C {
    (C::new(0.0, -1.0) * kz * distance_m).exp()
}

/// Move a measured scattering coefficient inward to both interface planes.
/// `kz_out` and `kz_in` are positive-real/negative-imaginary outward branches;
/// distances are each measured from that port's observation plane to its face.
pub fn deembed(s_plane: C, kz_out: C, d_out_m: f64, kz_in: C, d_in_m: f64) -> C {
    s_plane * phase(kz_out, -d_out_m) * phase(kz_in, -d_in_m)
}

/// Area-weighted spatial Fourier coefficient over one Nx*Ny period, with no
/// duplicated endpoint. Values use x-fast indexing. Offsets and origins are
/// actual component sample positions, in metres; output is area-AVERAGED E/H.
#[allow(clippy::too_many_arguments)]
pub fn spatial_project(
    values: &[C],
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    x_origin: f64,
    y_origin: f64,
    x_offset: f64,
    y_offset: f64,
    kx: f64,
    ky: f64,
) -> Result<C, String> {
    if nx == 0 || ny == 0 || nx.checked_mul(ny) != Some(values.len()) {
        return Err("plane projection requires exactly one complete period".into());
    }
    if !finite_positive(&[dx, dy])
        || ![x_origin, y_origin, x_offset, y_offset, kx, ky]
            .iter()
            .all(|v| v.is_finite())
    {
        return Err("nonfinite plane projection geometry".into());
    }
    let mut sum = C::new(0.0, 0.0);
    for j in 0..ny {
        let y = y_origin + j as f64 * dy + y_offset;
        for i in 0..nx {
            let v = values[j * nx + i];
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err("nonfinite spatial Fourier sample".into());
            }
            let x = x_origin + i as f64 * dx + x_offset;
            sum += v * C::from_polar(1.0, kx * x + ky * y);
        }
    }
    Ok(sum / values.len() as f64)
}

/// Independent continuum normal-incidence air/material/air slab oracle.
/// Conductivity enters eps_r exactly once, with the reported exp(+jwt) sign.
pub fn exact_slab(
    frequency_hz: f64,
    thickness_m: f64,
    epsilon_r: f64,
    conductivity_s_m: f64,
) -> Result<(C, C), String> {
    if !finite_positive(&[frequency_hz, thickness_m, epsilon_r])
        || !conductivity_s_m.is_finite()
        || conductivity_s_m < 0.0
    {
        return Err("invalid exact slab material or frequency".into());
    }
    let omega = 2.0 * PI * frequency_hz;
    let n = C::new(epsilon_r, -conductivity_s_m / (omega * EPS0)).sqrt();
    let r = (C::new(1.0, 0.0) - n) / (C::new(1.0, 0.0) + n);
    let propagation = phase(n * (omega * (EPS0 * MU0).sqrt()), thickness_m);
    let den = C::new(1.0, 0.0) - r * r * propagation * propagation;
    Ok((
        r * (C::new(1.0, 0.0) - propagation * propagation) / den,
        (C::new(1.0, 0.0) - r * r) * propagation / den,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: C, b: C) {
        assert!(
            (a - b).norm() <= 2e-12 * a.norm().max(b.norm()).max(1.0),
            "{a:?} != {b:?}"
        );
    }

    // Independent full-vector plane-wave synthesis from Maxwell k cross E,
    // rather than using fields_at/extract's tangential characteristic formulas.
    fn physical_fields(f: f64, kx: f64, ky: f64, kz: C, e_xy: [C; 2], z: f64) -> PlaneCoefficients {
        let ez = -(e_xy[0] * kx + e_xy[1] * ky) / kz;
        let omega_mu = 2.0 * PI * f * MU0;
        let spatial = (C::new(0.0, -1.0) * kz * z).exp();
        PlaneCoefficients {
            ex: e_xy[0] * spatial,
            ey: e_xy[1] * spatial,
            hx: (ky * ez - kz * e_xy[1]) / omega_mu * spatial,
            hy: (kz * e_xy[0] - kx * ez) / omega_mu * spatial,
        }
    }

    #[test]
    fn modal_global_xy_forward_backward_and_cross_polarization() {
        let mode = Mode::continuum(81e9, 0.0, 0.0).unwrap();
        let ze = 0.0025;
        let zh = 0.00253;
        let a = [C::new(0.7, -0.3), C::new(-0.25, 0.11)];
        let b = [C::new(0.04, 0.17), C::new(0.2, -0.8)];
        let e1 = physical_fields(81e9, 0.0, 0.0, mode.kz_physical, a, ze);
        let e2 = physical_fields(81e9, 0.0, 0.0, -mode.kz_physical, b, ze);
        let h1 = physical_fields(81e9, 0.0, 0.0, mode.kz_physical, a, zh);
        let h2 = physical_fields(81e9, 0.0, 0.0, -mode.kz_physical, b, zh);
        let out = mode
            .extract(
                PlaneCoefficients {
                    ex: e1.ex + e2.ex,
                    ey: e1.ey + e2.ey,
                    hx: h1.hx + h2.hx,
                    hy: h1.hy + h2.hy,
                },
                ze,
                zh,
                0.0,
            )
            .unwrap();
        for p in 0..2 {
            near(out.plus[p], a[p]);
            near(out.minus[p], b[p]);
        }
    }

    #[test]
    fn modal_oblique_te_tm_and_signed_flux() {
        let f = 81e9;
        let kx = 2.0 * PI / 0.0047;
        let ky = -2.0 * PI / 0.008140638795573723;
        let mode = Mode::continuum(f, kx, ky).unwrap();
        assert!(mode.propagating);
        let a = [C::new(-0.3, 0.8), C::new(0.4, -0.7)];
        let b = [C::new(0.1, 0.0), C::new(0.15, 0.23)];
        let xy = |v: [C; 2]| {
            [
                v[0] * mode.basis[0][0] + v[1] * mode.basis[1][0],
                v[0] * mode.basis[0][1] + v[1] * mode.basis[1][1],
            ]
        };
        let ze = -0.0021;
        let zh = ze + 0.000031;
        let e1 = physical_fields(f, kx, ky, mode.kz_physical, xy(a), ze);
        let e2 = physical_fields(f, kx, ky, -mode.kz_physical, xy(b), ze);
        let h1 = physical_fields(f, kx, ky, mode.kz_physical, xy(a), zh);
        let h2 = physical_fields(f, kx, ky, -mode.kz_physical, xy(b), zh);
        let out = mode
            .extract(
                PlaneCoefficients {
                    ex: e1.ex + e2.ex,
                    ey: e1.ey + e2.ey,
                    hx: h1.hx + h2.hx,
                    hy: h1.hy + h2.hy,
                },
                ze,
                zh,
                0.0,
            )
            .unwrap();
        let area = 0.0047 * 0.008140638795573723;
        let mut net = 0.0;
        for p in 0..2 {
            near(out.plus[p], a[p]);
            near(out.minus[p], b[p]);
            net += mode.power_scale(area, p).unwrap().powi(2) * (a[p].norm_sqr() - b[p].norm_sqr());
        }
        let same = mode.fields_at(out, 0.0);
        assert!((same.signed_flux(area) - net).abs() < 1e-17);
    }

    #[test]
    fn modal_evanescent_both_directions_and_no_real_power_wave() {
        let f = 81e9;
        let kx = 2500.0;
        let ky = -1300.0;
        let mode = Mode::continuum(f, kx, ky).unwrap();
        assert!(!mode.propagating);
        assert!(mode.kz_physical.im < 0.0);
        assert!(mode.power_scale(1.0, 0).is_none());
        for p in 0..2 {
            let amp = C::new(0.21, -0.17);
            let e = [amp * mode.basis[p][0], amp * mode.basis[p][1]];
            for sign in [1.0, -1.0] {
                let ze = 0.0003;
                let zh = 0.00033;
                let ef = physical_fields(f, kx, ky, mode.kz_physical * sign, e, ze);
                let hf = physical_fields(f, kx, ky, mode.kz_physical * sign, e, zh);
                let out = mode
                    .extract(
                        PlaneCoefficients {
                            ex: ef.ex,
                            ey: ef.ey,
                            hx: hf.hx,
                            hy: hf.hy,
                        },
                        ze,
                        zh,
                        0.0,
                    )
                    .unwrap();
                near(
                    if sign > 0.0 {
                        out.plus[p]
                    } else {
                        out.minus[p]
                    },
                    amp,
                );
                near(
                    if sign > 0.0 {
                        out.minus[p]
                    } else {
                        out.plus[p]
                    },
                    C::new(0.0, 0.0),
                );
            }
        }
        assert!(
            (phase(mode.kz_physical, 0.001).norm() - (-mode.kz_physical.im.abs() * 0.001).exp())
                .abs()
                < 1e-14
        );
    }

    #[test]
    fn modal_unequal_offsets_both_reference_phases_and_raw_empty() {
        let f = 81e9;
        let mode = Mode::continuum(f, 0.0, 0.0).unwrap();
        let d1 = 0.001850570728395;
        let d2 = 0.00261;
        let t = 0.001;
        let raw = phase(mode.kz_physical, t + d1 + d2);
        near(
            deembed(raw, mode.kz_physical, d2, mode.kz_physical, d1),
            phase(mode.kz_physical, t),
        );
        assert!((phase(mode.kz_physical, t) - C::new(1.0, 0.0)).norm() > 1.0);
        let r = C::new(-0.23, 0.19);
        near(
            deembed(
                r * phase(mode.kz_physical, 2.0 * d1),
                mode.kz_physical,
                d1,
                mode.kz_physical,
                d1,
            ),
            r,
        );
        let higher = Mode::continuum(f, 400.0, -700.0).unwrap();
        let conversion = C::new(0.31, -0.11);
        near(
            deembed(
                conversion * phase(higher.kz_physical, d2) * phase(mode.kz_physical, d1),
                higher.kz_physical,
                d2,
                mode.kz_physical,
                d1,
            ),
            conversion,
        );
    }

    #[test]
    fn modal_exact_lossy_slab_sign_and_air_limit() {
        let f = 81e9;
        let t = 0.001;
        let (r_air, t_air) = exact_slab(f, t, 1.0, 0.0).unwrap();
        near(r_air, C::new(0.0, 0.0));
        near(
            t_air,
            phase(Mode::continuum(f, 0.0, 0.0).unwrap().kz_physical, t),
        );
        let (r, t1) = exact_slab(f, t, 3.0, 10.0).unwrap();
        assert!(r.norm_sqr() + t1.norm_sqr() < 1.0);
        assert!(t1.im < 0.0);
        // Independent transfer matrix with +jwt convention and vacuum
        // impedance normalized to one. This also checks transmission phase.
        let n = C::new(3.0, -10.0 / (2.0 * PI * f * EPS0)).sqrt();
        let delta = n * (2.0 * PI * f * (EPS0 * MU0).sqrt() * t);
        let j = C::new(0.0, 1.0);
        let a = delta.cos();
        let b = j * delta.sin() / n;
        let c = j * n * delta.sin();
        let den = 2.0 * a + b + c;
        near(r, (b - c) / den);
        near(t1, C::new(2.0, 0.0) / den);
    }

    #[test]
    fn modal_discrete_eigenvector_half_cell_and_actual_clocks() {
        let f = 81e9;
        let dx = 0.000071;
        let dy = 0.000067;
        let dz = 0.0000625;
        let dt = 0.45 * dz / C0;
        let mode = Mode::yee(f, 800.0, -650.0, dx, dy, dz, dt).unwrap();
        let amp = [C::new(0.3, -0.7), C::new(0.2, 0.8)];
        // Maxwell synthesis with the discrete derivative symbols q and omega_t.
        let mut fields_e = PlaneCoefficients::default();
        let mut fields_h = PlaneCoefficients::default();
        let ze = 0.0025;
        let zh = ze + dz / 2.0;
        for (p, &amplitude) in amp.iter().enumerate() {
            let ex = amplitude * mode.basis[p][0];
            let ey = amplitude * mode.basis[p][1];
            let ez = -(ex * mode.qx + ey * mode.qy) / mode.qz;
            let h_x = (mode.qy * ez - mode.qz * ey) / (mode.omega_effective * MU0);
            let h_y = (mode.qz * ex - mode.qx * ez) / (mode.omega_effective * MU0);
            fields_e.ex += ex * phase(mode.kz_discrete, ze);
            fields_e.ey += ey * phase(mode.kz_discrete, ze);
            fields_h.hx += h_x * phase(mode.kz_discrete, zh);
            fields_h.hy += h_y * phase(mode.kz_discrete, zh);
        }
        let out = mode
            .extract(
                PlaneCoefficients {
                    ex: fields_e.ex,
                    ey: fields_e.ey,
                    hx: fields_h.hx,
                    hy: fields_h.hy,
                },
                ze,
                zh,
                0.0,
            )
            .unwrap();
        for (p, &amplitude) in amp.iter().enumerate() {
            near(out.plus[p], amplitude);
            near(out.minus[p], C::new(0.0, 0.0));
        }
        // A phasor sampled with its actual E and H clocks recovers unchanged
        // complex amplitude over an integer number of periods; no extra H
        // correction belongs in extraction.
        let count = 128;
        let clock = 1.0 / f / count as f64;
        for offset in [1.0, 0.5] {
            let mut dft = C::new(0.0, 0.0);
            for n in 0..count {
                let time = (n as f64 + offset) * clock;
                let signal = (C::new(0.2, 0.7) * C::from_polar(1.0, 2.0 * PI * f * time)).re;
                dft += signal * C::from_polar(1.0, -2.0 * PI * f * time) * 2.0 / count as f64;
            }
            near(dft, C::new(0.2, 0.7));
        }
    }

    #[test]
    fn modal_fourier_uses_component_locations_and_no_duplicate_endpoint() {
        let nx = 20;
        let ny = 22;
        let dx = 0.0047 / nx as f64;
        let dy = 0.008140638795573723 / ny as f64;
        let kx = 2.0 * PI * 3.0 / (nx as f64 * dx);
        let ky = -2.0 * PI * 4.0 / (ny as f64 * dy);
        let amp = C::new(0.5, -0.8);
        for (xo, yo) in [(dx / 2.0, 0.0), (0.0, dy / 2.0), (dx / 2.0, dy / 2.0)] {
            let mut v = Vec::new();
            for j in 0..ny {
                for i in 0..nx {
                    let x = -0.00235 + i as f64 * dx + xo;
                    let y = -0.004070319397786862 + j as f64 * dy + yo;
                    v.push(amp * C::from_polar(1.0, -kx * x - ky * y));
                }
            }
            near(
                spatial_project(
                    &v,
                    nx,
                    ny,
                    dx,
                    dy,
                    -0.00235,
                    -0.004070319397786862,
                    xo,
                    yo,
                    kx,
                    ky,
                )
                .unwrap(),
                amp,
            );
            near(
                spatial_project(
                    &v,
                    nx,
                    ny,
                    dx,
                    dy,
                    -0.00235,
                    -0.004070319397786862,
                    xo,
                    yo,
                    kx + 2.0 * PI / (nx as f64 * dx),
                    ky,
                )
                .unwrap(),
                C::new(0.0, 0.0),
            );
        }
    }

    #[test]
    fn modal_rejects_aliasing_grazing_nonfinite_and_unstable_inputs() {
        assert!(Mode::yee(81e9, 1e6, 0.0, 1e-4, 1e-4, 1e-4, 1e-14).is_err());
        assert!(Mode::yee(81e9, 0.0, 0.0, 1e-4, 1e-4, 1e-4, 1e-11).is_err());
        let k0 = 2.0 * PI * 81e9 * (EPS0 * MU0).sqrt();
        assert!(Mode::continuum(81e9, k0, 0.0).is_err());
        let m = Mode::continuum(81e9, 0.0, 0.0).unwrap();
        assert!(
            m.extract(
                PlaneCoefficients {
                    ex: C::new(f64::NAN, 0.0),
                    ..PlaneCoefficients::default()
                },
                0.0,
                0.0,
                0.0
            )
            .is_err()
        );
    }
}
