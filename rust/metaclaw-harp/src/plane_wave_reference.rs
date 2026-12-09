//! Independent continuum references and normalization for plane-wave studies.
//!
//! These calculations do not propagate a Yee field and cannot qualify a solve.
//! Mie coefficients follow Bohren and Huffman equations 4.47, 4.74 and 4.88,
//! as documented by S. Prahl, https://miepython.readthedocs.io/en/latest/07_algorithm.html.
//! The native convention is exp(+i omega t), outgoing exp(-i k r).
use crate::physical::{EPS0, MU0};
use ReferenceComplex as C;
pub use rustfft::num_complex::Complex64 as ReferenceComplex;
use std::f64::consts::PI;

pub type Result<T> = std::result::Result<T, String>;
const C0: f64 = 299_792_458.;

/// Lossless, nonmagnetic homogeneous sphere in vacuum, or its PEC limit.
/// Deliberately bounded to 0.1 <= ka <= 8 and 1 <= epsilon_r <= 16.
/// The truncation includes eight extra orders beyond ceil(x+4*cbrt(x)+2).
#[derive(Clone, Debug)]
pub struct MieSphere {
    radius_m: f64,
    wavenumber_rad_m: f64,
    a: Vec<C>,
    b: Vec<C>,
}

impl MieSphere {
    pub fn pec(radius_m: f64, frequency_hz: f64) -> Result<Self> {
        Self::prepare(radius_m, frequency_hz, None)
    }

    pub fn dielectric(radius_m: f64, frequency_hz: f64, epsilon_r: f64) -> Result<Self> {
        if !epsilon_r.is_finite() || !(1. ..=16.).contains(&epsilon_r) {
            return Err(
                "Mie dielectric reference requires lossless nonmagnetic epsilon_r in [1,16]".into(),
            );
        }
        Self::prepare(radius_m, frequency_hz, Some(epsilon_r.sqrt()))
    }

    fn prepare(radius_m: f64, frequency_hz: f64, index: Option<f64>) -> Result<Self> {
        let k = 2. * PI * frequency_hz / C0;
        let x = k * radius_m;
        if !radius_m.is_finite()
            || radius_m <= 0.
            || !frequency_hz.is_finite()
            || frequency_hz <= 0.
            || !k.powi(2).is_finite()
            || k.powi(2) == 0.
            || !radius_m.powi(2).is_finite()
            || !x.is_finite()
            || !(0.1..=8.).contains(&x)
        {
            return Err(
                "Mie reference requires positive SI radius and frequency with 0.1 <= ka <= 8"
                    .into(),
            );
        }
        let nmax = (x + 4. * x.cbrt() + 2.).ceil() as usize + 8;
        let psi = riccati_psi(x, nmax);
        // chi=-x*y_n; xi=psi+i*chi is the outgoing native h_n^(2).
        let mut chi = vec![0.; nmax + 1];
        chi[0] = x.cos();
        chi[1] = x.cos() / x + x.sin();
        for n in 1..nmax {
            chi[n + 1] = (2 * n + 1) as f64 / x * chi[n] - chi[n - 1];
        }
        let interior = index.map(|m| riccati_psi(m * x, nmax));
        let mut a = Vec::with_capacity(nmax);
        let mut b = Vec::with_capacity(nmax);
        for n in 1..=nmax {
            let dpsi = psi[n - 1] - n as f64 / x * psi[n];
            let xi = C::new(psi[n], chi[n]);
            let dxi = C::new(dpsi, chi[n - 1] - n as f64 / x * chi[n]);
            let (an, bn) = if let (Some(m), Some(p)) = (index, &interior) {
                let dp = p[n - 1] - n as f64 / (m * x) * p[n];
                (
                    C::new(m * p[n] * dpsi - psi[n] * dp, 0.) / (dxi * (m * p[n]) - xi * dp),
                    C::new(p[n] * dpsi - m * psi[n] * dp, 0.) / (dxi * p[n] - xi * (m * dp)),
                )
            } else {
                (C::new(dpsi, 0.) / dxi, C::new(psi[n], 0.) / xi)
            };
            if !finite(an) || !finite(bn) {
                return Err("Mie reference coefficient was nonfinite".into());
            }
            a.push(an);
            b.push(bn);
        }
        Ok(Self {
            radius_m,
            wavenumber_rad_m: k,
            a,
            b,
        })
    }

    pub fn size_parameter(&self) -> f64 {
        self.radius_m * self.wavenumber_rad_m
    }

    /// (S1,S2), for electric fields perpendicular/parallel to scattering plane.
    /// mu is incident propagation direction dotted with observation direction.
    /// mu=-1 is monostatic backscatter; these amplitudes are dimensionless.
    pub fn amplitudes(&self, mu: f64) -> Result<[C; 2]> {
        if !mu.is_finite() || !(-1. ..=1.).contains(&mu) {
            return Err("Mie scattering cosine must be finite and in [-1,1]".into());
        }
        let mut s = [C::new(0., 0.); 2];
        let (mut previous, mut current) = (0., 1.);
        for i in 0..self.a.len() {
            let n = (i + 1) as f64;
            let tau = n * mu * current - (n + 1.) * previous;
            let scale = (2. * n + 1.) / (n * (n + 1.));
            s[0] += (self.a[i] * current + self.b[i] * tau) * scale;
            s[1] += (self.a[i] * tau + self.b[i] * current) * scale;
            let next = ((2. * n + 1.) * mu * current - (n + 1.) * previous) / n;
            previous = current;
            current = next;
        }
        Ok(s)
    }

    /// Bistatic radar cross section (4*pi times differential cross section).
    /// The perpendicular fraction is |E_perp|²/(|E_perp|²+|E_parallel|²).
    /// Circular polarization has fraction 1/2; sphere symmetry removes phase.
    pub fn rcs_m2(&self, mu: f64, perpendicular_fraction: f64) -> Result<f64> {
        if !perpendicular_fraction.is_finite() || !(0. ..=1.).contains(&perpendicular_fraction) {
            return Err("Mie perpendicular incident power fraction must be in [0,1]".into());
        }
        let [s1, s2] = self.amplitudes(mu)?;
        Ok(4. * PI / self.wavenumber_rad_m.powi(2)
            * (perpendicular_fraction * s1.norm_sqr()
                + (1. - perpendicular_fraction) * s2.norm_sqr()))
    }

    pub fn total_scattering_cross_section_m2(&self) -> f64 {
        2. * PI / self.wavenumber_rad_m.powi(2)
            * self
                .a
                .iter()
                .zip(&self.b)
                .enumerate()
                .map(|(i, (a, b))| (2 * i + 3) as f64 * (a.norm_sqr() + b.norm_sqr()))
                .sum::<f64>()
    }

    pub fn extinction_cross_section_m2(&self) -> f64 {
        2. * PI / self.wavenumber_rad_m.powi(2)
            * self
                .a
                .iter()
                .zip(&self.b)
                .enumerate()
                .map(|(i, (a, b))| (2 * i + 3) as f64 * (a.re + b.re))
                .sum::<f64>()
    }
}

/// Miller downward recurrence, normalized by whichever exact base is larger.
/// Extra orders and scaling avoid unstable upward j_n recurrence and overflow.
fn riccati_psi(x: f64, nmax: usize) -> Vec<f64> {
    let top = nmax + 64 + x.ceil() as usize;
    let mut values = vec![0.; top + 2];
    values[top] = 1.;
    for n in (1..=top).rev() {
        values[n - 1] = (2 * n + 1) as f64 / x * values[n] - values[n + 1];
        if values[n - 1].abs() > 1e150 {
            for v in &mut values[n - 1..] {
                *v *= 1e-150;
            }
        }
    }
    let exact = [x.sin(), x.sin() / x - x.cos()];
    let base = usize::from(exact[1].abs() > exact[0].abs());
    let scale = exact[base] / values[base];
    values.truncate(nmax + 1);
    for value in &mut values {
        *value *= scale;
    }
    values
}

/// Small adapter over the existing Huygens result, requiring a calibrated
/// incident peak spectrum. F has units V, since E_far=F*exp(-ikr)/r.
pub fn scattered_rcs_m2(
    far: &crate::near_to_far::FarField,
    incident_peak_v_m_squared: f64,
) -> Result<Vec<f64>> {
    positive(
        incident_peak_v_m_squared,
        "Incident peak electric spectrum squared",
    )?;
    let values: Vec<f64> = far
        .e_theta()
        .iter()
        .zip(far.e_phi())
        .map(|(t, p)| {
            4. * PI * (t.re * t.re + t.im * t.im + p.re * p.re + p.im * p.im)
                / incident_peak_v_m_squared
        })
        .collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err("Scattered RCS normalization overflow".into());
    }
    Ok(values)
}

/// Vector effective length from transmit Ftheta,Fphi and peak terminal current.
/// F is sampled looking from antenna toward the remote source; incident E must
/// use that SAME theta/phi basis for open_circuit_voltage (no conjugation).
/// This is the native exp(+iwt) reciprocity relation F=-i*eta*k*I*l/(4*pi).
pub fn effective_length_from_transmit(
    far: [C; 2],
    frequency_hz: f64,
    feed_current_a: C,
) -> Result<[C; 2]> {
    positive(frequency_hz, "Frequency")?;
    if !finite(feed_current_a) || feed_current_a.norm_sqr() == 0. || far.iter().any(|z| !finite(*z))
    {
        return Err(
            "Effective length requires finite far fields and nonzero finite peak feed current"
                .into(),
        );
    }
    let scale = C::new(0., 4. * PI)
        / (feed_current_a * ((MU0 / EPS0).sqrt() * 2. * PI * frequency_hz / C0));
    let values = far.map(|f| f * scale);
    if values.iter().any(|z| !finite(*z)) {
        return Err("Effective length normalization overflow".into());
    }
    Ok(values)
}

/// Negative bilinear reciprocity projection in the signed terminal convention.
pub fn open_circuit_voltage(effective_length_m: [C; 2], incident_v_m: [C; 2]) -> Result<C> {
    if effective_length_m
        .iter()
        .chain(&incident_v_m)
        .any(|z| !finite(*z))
    {
        return Err(
            "Receive projection requires finite effective length and incident field".into(),
        );
    }
    let out = -(effective_length_m[0] * incident_v_m[0] + effective_length_m[1] * incident_v_m[1]);
    if !finite(out) {
        return Err("Receive projection overflow".into());
    }
    Ok(out)
}

/// Available received power with conjugate impedance matching, peak phasors.
pub fn matched_receive_power_w(open_voltage_v: C, antenna_resistance_ohm: f64) -> Result<f64> {
    positive(antenna_resistance_ohm, "Antenna resistance")?;
    if !finite(open_voltage_v) {
        return Err("Receive voltage must be finite".into());
    }
    let power = open_voltage_v.norm_sqr() / (8. * antenna_resistance_ohm);
    if !power.is_finite() {
        return Err("Receive power overflow".into());
    }
    Ok(power)
}

pub fn effective_aperture_m2(received_power_w: f64, incident_intensity_w_m2: f64) -> Result<f64> {
    positive(incident_intensity_w_m2, "Incident intensity")?;
    if !received_power_w.is_finite() || received_power_w < 0. {
        return Err("Received power must be finite and nonnegative".into());
    }
    let aperture = received_power_w / incident_intensity_w_m2;
    if !aperture.is_finite() {
        return Err("Effective aperture overflow".into());
    }
    Ok(aperture)
}

fn finite(z: C) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn positive(x: f64, name: &str) -> Result<()> {
    if !x.is_finite() || x <= 0. {
        return Err(format!("{name} must be finite and positive"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mie_matches_published_lossless_efficiencies() {
        // Prahl algorithm notebook: m=1.55, x=2*pi*0.525/0.6328.
        let radius = 0.525;
        let sphere = MieSphere::dielectric(radius, C0 / 0.6328, 1.55f64.powi(2)).unwrap();
        let area = PI * radius * radius;
        assert!((sphere.total_scattering_cross_section_m2() / area - 3.1054255).abs() < 5e-8);
        assert!((sphere.rcs_m2(-1., 0.5).unwrap() / area - 2.9253406).abs() < 5e-8);
    }

    #[test]
    fn mie_matches_independent_scipy_spherical_bessel_values() {
        // Independent direct j_n/y_n and derivative evaluation with SciPy
        // 1.17.1, rather than the Miller recurrence used by this module.
        let cases = [
            (
                1.,
                false,
                [
                    0.9093916357129258,
                    0.6514539207968932,
                    0.435082066515009,
                    0.3256543997010411,
                    0.4218697896789365,
                ],
            ),
            (
                1.,
                true,
                [
                    0.13394687923965604,
                    0.10983470117224291,
                    0.1412013901541566,
                    0.25836307133964403,
                    0.5020555828377196,
                ],
            ),
            (
                2.,
                false,
                [
                    0.25203577081183626,
                    0.24982158596565213,
                    0.6066573501984918,
                    0.7536994529820575,
                    1.2936402713756214,
                ],
            ),
            (
                2.,
                true,
                [
                    0.3463567187548157,
                    0.47346549708150354,
                    0.5900523772869168,
                    1.0828883154377846,
                    6.90304996814683,
                ],
            ),
            (
                3.,
                false,
                [
                    0.13019135708841065,
                    0.3717631404745894,
                    0.17307869093905398,
                    0.6868404874205312,
                    2.6991669746622313,
                ],
            ),
            (
                3.,
                true,
                [
                    1.3562614804908688,
                    0.4134319451782766,
                    0.3611949495680345,
                    0.5815131047502532,
                    6.391807859922645,
                ],
            ),
        ];
        for (x, dielectric, expected) in cases {
            let frequency = x * C0 / (2. * PI);
            let sphere = if dielectric {
                MieSphere::dielectric(1., frequency, 4.).unwrap()
            } else {
                MieSphere::pec(1., frequency).unwrap()
            };
            for (mu, value) in [-1., -0.5, 0., 0.5, 1.].into_iter().zip(expected) {
                assert!((sphere.rcs_m2(mu, 0.5).unwrap() / (4. * PI) - value).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn mie_lossless_energy_identity_and_angular_normalization() {
        for x in [0.1, 1., 2., 3., 8.] {
            for sphere in [
                MieSphere::pec(1., x * C0 / (2. * PI)).unwrap(),
                MieSphere::dielectric(1., x * C0 / (2. * PI), 4.).unwrap(),
            ] {
                let total = sphere.total_scattering_cross_section_m2();
                assert!((sphere.extinction_cross_section_m2() / total - 1.).abs() < 2e-13);
                let count = 8000;
                let angular = (0..count)
                    .map(|i| {
                        let mu = -1. + 2. * (i as f64 + 0.5) / count as f64;
                        sphere.rcs_m2(mu, 0.5).unwrap() / count as f64
                    })
                    .sum::<f64>();
                assert!((angular / total - 1.).abs() < 2e-5);
                assert!(
                    (sphere.rcs_m2(-1., 0.).unwrap() / sphere.rcs_m2(-1., 1.).unwrap() - 1.).abs()
                        < 1e-12
                );
            }
        }
    }

    #[test]
    fn dielectric_equal_to_background_does_not_scatter() {
        let sphere = MieSphere::dielectric(1., C0 / PI, 1.).unwrap();
        assert_eq!(sphere.total_scattering_cross_section_m2(), 0.);
        assert_eq!(sphere.rcs_m2(0.37, 0.2).unwrap(), 0.);
    }

    #[test]
    fn short_dipole_reciprocity_reconstructs_length_and_aperture() {
        let (frequency, length) = (1e9, 0.001);
        let k = 2. * PI * frequency / C0;
        let eta = (MU0 / EPS0).sqrt();
        let feed = C::new(0.7, -0.2);
        let far = [
            C::new(0., -eta * k * length / (4. * PI)) * feed,
            C::new(0., 0.),
        ];
        let effective = effective_length_from_transmit(far, frequency, feed).unwrap();
        assert!((effective[0] - C::new(length, 0.)).norm() < 1e-17);
        let incident = [C::new(1., 0.4), C::new(0., 0.)];
        let voc = open_circuit_voltage(effective, incident).unwrap();
        assert!((voc + incident[0] * length).norm() < 1e-17);
        let radiation_resistance = eta * k * k * length * length / (6. * PI);
        let power = matched_receive_power_w(voc, radiation_resistance).unwrap();
        let aperture = effective_aperture_m2(power, incident[0].norm_sqr() / (2. * eta)).unwrap();
        assert!((aperture / (1.5 * (C0 / frequency).powi(2) / (4. * PI)) - 1.).abs() < 1e-14);
    }

    #[test]
    fn open_circuit_voltage_sign() {
        let f = 1e8;
        let length = 0.01;
        let far = [
            C::new(0., (MU0 / EPS0).sqrt() * f * length / (2. * C0)),
            C::new(0., 0.),
        ];
        let h = effective_length_from_transmit(far, f, C::new(1., 0.)).unwrap();
        assert!((h[0].re + length).abs() < 1e-12);
        let v = open_circuit_voltage(h, [C::new(-1., 0.), C::new(0., 0.)]).unwrap();
        assert!((v.re + length).abs() < 1e-12);
    }

    #[test]
    fn invalid_reference_inputs_fail_closed() {
        assert!(MieSphere::pec(1., 0.).is_err());
        assert!(MieSphere::dielectric(1., C0 / PI, f64::INFINITY).is_err());
        let sphere = MieSphere::pec(1., C0 / PI).unwrap();
        assert!(sphere.amplitudes(1.01).is_err());
        assert!(sphere.rcs_m2(0., -0.1).is_err());
        assert!(effective_length_from_transmit([C::new(0., 0.); 2], 1e9, C::new(0., 0.)).is_err());
        assert!(matched_receive_power_w(C::new(1., 0.), 0.).is_err());
    }
}
