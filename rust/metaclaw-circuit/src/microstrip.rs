//! Uniform, open microstrip frequency model; distinct from the frozen PEC model.
//!
//! HJ finite thickness and Kirschning/Jansen, Kobayashi and Yamashita dispersion
//! follow the cited equations in https://qucs.github.io/tech/node75.html and
//! Hammerstad/Jensen (1980), Kirschning/Jansen (1982/1983), Kobayashi (1988).
//! Dielectric relaxation is Svensson/Dermer and Djordjevic et al. (2001), as
//! documented in ADS 2027 "About Dielectric Loss Models". Conductor internal
//! impedance uses Lee/Itoh's phenomenological coth expression (IEEE MTT 1989,
//! doi:10.1109/22.44101): its DC and skin limits are analytic, not fitted to ADS.
//! This is NOT an implementation of ADS's proprietary full-frequency Wheeler
//! correction, enclosed microstrip, radiation, or a time-domain realization.
use crate::transmission_line::{VACUUM_IMPEDANCE_OHMS as ETA, VACUUM_LIGHT_SPEED_M_S as C};
use crate::{Error, Result};
use num_complex::Complex64 as Z;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

pub const MODEL: &str = "mlin_hj_dispersion_loss_v1";
// ABCD has exponentially large, nearly dependent entries for strongly lossy
// lines. Bound this formulation rather than returning a nonreciprocal result
// after determinant/linear-solve cancellation; longer lines can be sectioned.
pub const MAXIMUM_ATTENUATION_NP: f64 = 5.;
const MU0: f64 = 1.256_637_062_12e-6;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dispersion {
    #[default]
    KirschningJansen,
    Kobayashi,
    Yamashita,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DielectricLossModel {
    #[default]
    DjordjevicSvensson,
    FrequencyIndependent,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoughnessModel {
    #[default]
    Smooth,
    Hammerstad,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConductorModel {
    /// HJ/Wheeler attenuation; finite conductivity requires T >= 3 skin depths.
    WheelerIncremental,
    /// Separate, explicitly approximate DC-to-skin internal impedance extension.
    #[default]
    LeeItohInternalImpedance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MicrostripParameters {
    pub model: String,
    pub width_m: f64,
    pub height_m: f64,
    pub length_m: f64,
    pub relative_permittivity: f64,
    pub thickness_m: f64,
    pub conductivity_s_m: f64,
    pub loss_tangent: f64,
    #[serde(default)]
    pub dispersion: Dispersion,
    #[serde(default)]
    pub dielectric_loss_model: DielectricLossModel,
    #[serde(default)]
    pub roughness_model: RoughnessModel,
    #[serde(default)]
    pub conductor_model: ConductorModel,
    #[serde(default)]
    pub roughness_m: f64,
    #[serde(default = "reference_frequency")]
    pub dielectric_reference_hz: f64,
    #[serde(default = "low_frequency")]
    pub dielectric_low_hz: f64,
    #[serde(default = "high_frequency")]
    pub dielectric_high_hz: f64,
}
fn reference_frequency() -> f64 {
    1e9
}
fn low_frequency() -> f64 {
    1e3
}
fn high_frequency() -> f64 {
    1e12
}

#[derive(Clone, Debug)]
pub struct MicrostripPoint {
    pub impedance_ohms: Z,
    pub propagation_per_m: Z,
    pub effective_permittivity: Z,
    pub a: Z,
    pub b: Z,
    pub c: Z,
    pub d: Z,
}
fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}
fn finite(z: Z) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn one() -> Z {
    Z::new(1., 0.)
}

impl MicrostripParameters {
    pub fn validate(&self) -> Result<()> {
        if self.model != MODEL {
            return Err(Error::Unsupported(format!(
                "explicit {MODEL} model required"
            )));
        }
        let p = self;
        if ![
            p.width_m,
            p.height_m,
            p.length_m,
            p.relative_permittivity,
            p.thickness_m,
            p.conductivity_s_m,
            p.loss_tangent,
            p.roughness_m,
            p.dielectric_reference_hz,
            p.dielectric_low_hz,
            p.dielectric_high_hz,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(invalid("nonfinite microstrip parameter"));
        }
        if p.width_m <= 0.
            || p.height_m <= 0.
            || p.length_m < 0.
            || p.thickness_m < 0.
            || p.conductivity_s_m <= 0.
            || !(1. ..=18.).contains(&p.relative_permittivity)
            || !(0. ..=0.1).contains(&p.loss_tangent)
            || p.roughness_m < 0.
            || p.dielectric_low_hz <= 0.
            || p.dielectric_reference_hz <= p.dielectric_low_hz
            || p.dielectric_high_hz <= p.dielectric_reference_hz
        {
            return Err(invalid(
                "microstrip requires positive SI dimensions/conductivity, Er in [1,18], TanD in [0,0.1], ordered positive dielectric frequencies",
            ));
        }
        let u = p.width_m / p.height_m;
        if !(0.1..=10.).contains(&u)
            || p.length_m / p.height_m > 100.
            || p.thickness_m / p.height_m > 0.1
            || p.thickness_m > p.width_m / 2.
        {
            return Err(Error::Unsupported(
                "microstrip domain: W/H [0.1,10], L/H <=100, T/H <=0.1, T <=W/2".into(),
            ));
        }
        if matches!(p.roughness_model, RoughnessModel::Smooth) && p.roughness_m != 0.
            || p.roughness_m > p.thickness_m / 2.
        {
            return Err(Error::Unsupported(
                "roughness requires Hammerstad selection and RMS height <=T/2".into(),
            ));
        }
        if p.relative_permittivity == 1. && p.loss_tangent != 0. {
            return Err(Error::Unsupported(
                "lossy Er=1 substrate is outside this microstrip model".into(),
            ));
        }
        if matches!(p.dispersion, Dispersion::Yamashita)
            && !(2. ..=16.).contains(&p.relative_permittivity)
        {
            return Err(Error::Unsupported("Yamashita requires Er in [2,16]".into()));
        }
        let eps = self.dielectric(0.)?;
        if eps.re < 1.
            || self.dielectric(p.dielectric_high_hz)?.re < 1.
            || p.height_m / C == 0.
            || p.length_m > 0. && p.length_m / C == 0.
        {
            return Err(invalid(
                "microstrip dielectric model or geometric scale is outside its domain",
            ));
        }
        Ok(())
    }
    pub fn conducting(&self) -> bool {
        self.conductivity_s_m < 4.1e17 && self.thickness_m > 1e-9
    }
    pub fn dc_resistance_ohms(&self) -> Result<f64> {
        self.validate()?;
        let r = if self.conducting() {
            self.length_m / self.width_m / self.thickness_m / self.conductivity_s_m
        } else {
            0.
        };
        if !r.is_finite() || self.conducting() && self.length_m > 0. && r == 0. {
            return Err(invalid("microstrip DC resistance overflow/underflow"));
        }
        Ok(r)
    }
    pub fn dielectric(&self, frequency_hz: f64) -> Result<Z> {
        let er = self.relative_permittivity;
        let td = self.loss_tangent;
        let eps = match self.dielectric_loss_model {
            DielectricLossModel::FrequencyIndependent => {
                Z::new(er, if frequency_hz == 0. { 0. } else { -er * td })
            }
            DielectricLossModel::DjordjevicSvensson => {
                let k = (Z::new(self.dielectric_high_hz, self.dielectric_reference_hz)
                    / Z::new(self.dielectric_low_hz, self.dielectric_reference_hz))
                .ln();
                let slope = -er * td / k.im;
                Z::new(er - slope * k.re, 0.)
                    + slope
                        * (Z::new(self.dielectric_high_hz, frequency_hz)
                            / Z::new(self.dielectric_low_hz, frequency_hz))
                        .ln()
            }
        };
        if !finite(eps) || eps.re < 1. {
            return Err(invalid("invalid derived dielectric permittivity"));
        }
        Ok(eps)
    }
    pub fn at_frequency(&self, frequency_hz: f64) -> Result<MicrostripPoint> {
        self.validate()?;
        if !frequency_hz.is_finite() {
            return Err(Error::NonFinite);
        }
        let f = frequency_hz.abs();
        let normalized = f * (self.height_m / C);
        if normalized > 0.1 || f > 100e9 {
            return Err(Error::Unsupported(
                "microstrip requires |f| H/c <=0.1 and |f| <=100 GHz".into(),
            ));
        }
        if f != 0. && normalized == 0. {
            return Err(invalid("microstrip normalized frequency underflow"));
        }
        let er = self.dielectric(f)?;
        let maximum_er = if matches!(self.dispersion, Dispersion::Yamashita) {
            16.
        } else {
            20.
        };
        let minimum_er = if matches!(self.dispersion, Dispersion::Yamashita) {
            2.
        } else {
            1.
        };
        if !(minimum_er..=maximum_er).contains(&er.re) {
            return Err(Error::Unsupported("frequency-dependent dielectric permittivity leaves the selected dispersion model's published domain".into()));
        }
        // Geometry/dispersion equations describe the stored electric energy.
        // Apply dielectric dissipation as a shunt conductance using the
        // published microstrip filling factor, rather than substituting a
        // complex Er into empirical real-valued dispersion power laws.
        let geometry_er = Z::new(er.re, 0.);
        let (zqs, eqs, _) = quasistatic(
            self.width_m / self.height_m,
            self.thickness_m / self.height_m,
            geometry_er,
        );
        // Dispersion equations define u as the physical W/H; the HJ
        // thickness-adjusted width belongs only to the static calculation.
        let (z, e) = dispersion(
            self.dispersion,
            self.width_m / self.height_m,
            f,
            self.height_m,
            geometry_er,
            eqs,
            zqs,
        )?;
        if !finite(z) || !finite(e) || z.re <= 0. || e.re < 1. || z.im != 0. || e.im != 0. {
            return Err(invalid("nonfinite/unphysical microstrip dispersion"));
        }
        let rdc = self.dc_resistance_ohms()?;
        if f == 0. {
            return Ok(MicrostripPoint {
                impedance_ohms: z,
                propagation_per_m: Z::new(0., 0.),
                effective_permittivity: e,
                a: one(),
                b: Z::new(rdc, 0.),
                c: Z::new(0., 0.),
                d: one(),
            });
        }
        let effective_tand = if er.re == 1. {
            0.
        } else {
            (-er.im) / (er.re - 1.) * (e.re - 1.) / e.re
        };
        let dielectric_factor = Z::new(1., -effective_tand);
        let effective_e = e * dielectric_factor;
        let g0 = Z::new(0., TAU * f / C) * effective_e.sqrt();
        let dielectric_z = z / dielectric_factor.sqrt();
        if matches!(self.conductor_model, ConductorModel::WheelerIncremental) {
            // Classical filling-factor dielectric attenuation, and HJ/Wheeler
            // surface-current attenuation (Qucs 11.79--11.83). No extra complex
            // dielectric wave number is added, which would count loss twice.
            let mut alpha = g0.re;
            if self.conducting() {
                let skin = (1. / (PI * f * MU0 * self.conductivity_s_m)).sqrt();
                if self.thickness_m < 3. * skin {
                    return Err(Error::Unsupported("Wheeler incremental conductor model requires thickness >=3 skin depths; select the explicitly approximate Lee/Itoh model for lower frequencies".into()));
                }
                let ki = (-1.2 * (z.re / ETA).powf(0.7)).exp();
                let kr = if matches!(self.roughness_model, RoughnessModel::Hammerstad) {
                    1. + 2. / PI * (1.4 * (self.roughness_m / skin).powi(2)).atan()
                } else {
                    1.
                };
                alpha +=
                    (PI * f * MU0 / self.conductivity_s_m).sqrt() / (z.re * self.width_m) * ki * kr;
            }
            return point_from_gamma(
                frequency_hz,
                self.length_m,
                dielectric_z,
                Z::new(alpha, g0.im),
                effective_e,
            );
        }
        // The separate internal-impedance extension carries dielectric loss
        // via the complex wave number exactly once.
        let mut series = g0 * dielectric_z;
        let shunt = g0 / dielectric_z;
        if self.conducting() {
            let skin = (1. / (PI * f * MU0 * self.conductivity_s_m)).sqrt();
            let ki = (-1.2 * (z.re / ETA).powf(0.7)).exp();
            let geom = 2. * ki / self.width_m;
            let q = Z::new(1., 1.) * (geom * self.width_m * self.thickness_m / skin);
            // q*coth(q) = 1+q²/3-q⁴/45+... avoids catastrophic small-q cancellation.
            let qcoth = if q.norm() < 1e-3 {
                one() + q * q / 3. - q.powu(4) / 45. + 2. * q.powu(6) / 945.
            } else if q.re > 40. {
                q
            } else {
                q / q.tanh()
            };
            let mut internal = qcoth / (self.conductivity_s_m * self.width_m * self.thickness_m);
            if matches!(self.roughness_model, RoughnessModel::Hammerstad) {
                let kr = 1. + 2. / PI * (1.4 * (self.roughness_m / skin).powi(2)).atan();
                internal *= kr;
            }
            series += internal;
        }
        let gamma = (series * shunt).sqrt();
        let zc = (series / shunt).sqrt();
        point_from_gamma(frequency_hz, self.length_m, zc, gamma, effective_e)
    }
}

fn point_from_gamma(
    frequency_hz: f64,
    length_m: f64,
    zc: Z,
    gamma: Z,
    e: Z,
) -> Result<MicrostripPoint> {
    let gl = gamma * length_m;
    if !finite(gl) || gl.im.abs() > 1e5 || gl.re > MAXIMUM_ATTENUATION_NP {
        return Err(Error::Unsupported(
            "microstrip electrical length exceeds numerical domain (phase 1e5 radians or attenuation 5 nepers); section a longer line".into(),
        ));
    }
    if length_m > 0. && gl.norm() == 0. {
        return Err(invalid("microstrip electrical length underflow"));
    }
    let a = gl.cosh();
    let sinh = gl.sinh();
    let mut out = MicrostripPoint {
        impedance_ohms: zc,
        propagation_per_m: gamma,
        effective_permittivity: e,
        a,
        b: zc * sinh,
        c: sinh / zc,
        d: a,
    };
    if [
        out.a,
        out.b,
        out.c,
        out.d,
        out.impedance_ohms,
        out.propagation_per_m,
    ]
    .iter()
    .any(|v| !finite(*v))
    {
        return Err(invalid("nonfinite microstrip ABCD"));
    }
    if frequency_hz < 0. {
        out.impedance_ohms = out.impedance_ohms.conj();
        out.propagation_per_m = out.propagation_per_m.conj();
        out.effective_permittivity = out.effective_permittivity.conj();
        out.a = out.a.conj();
        out.b = out.b.conj();
        out.c = out.c.conj();
        out.d = out.d.conj();
    }
    Ok(out)
}

fn air_impedance(u: Z) -> Z {
    let fu = 6. + (TAU - 6.) * (-(30.666 / u).powf(0.7528)).exp();
    ETA / TAU * (fu / u + (one() + (2. / u).powu(2)).sqrt()).ln()
}
fn quasistatic(u: f64, t: f64, er: Z) -> (Z, Z, f64) {
    let du = if t > 0. {
        t / PI * (1. + 4. * std::f64::consts::E / t * (6.517 * u).sqrt().tanh().powi(2)).ln()
    } else {
        0.
    };
    let ur = Z::new(u, 0.) + du * (one() + one() / (er - 1.).sqrt().cosh()) / 2.;
    let u1 = Z::new(u + du, 0.);
    let u4 = ur.powu(4);
    let a = one()
        + ((u4 + (ur / 52.).powu(2)) / (u4 + 0.432)).ln() / 49.
        + (one() + (ur / 18.1).powu(3)).ln() / 18.7;
    let b = 0.564 * ((er - 0.9) / (er + 3.)).powf(0.053);
    let e = (er + 1.) / 2. + (er - 1.) / 2. * (one() + 10. / ur).powc(-a * b);
    let zr = air_impedance(ur);
    let z1 = air_impedance(u1);
    (zr / e.sqrt(), e * (z1 / zr).powu(2), ur.re)
}
fn dispersion(kind: Dispersion, u: f64, f: f64, h: f64, er: Z, e0: Z, z0: Z) -> Result<(Z, Z)> {
    if f == 0. || er == one() {
        return Ok((z0, e0));
    }
    let n = f * h * 1e-6;
    let e = match kind {
        Dispersion::KirschningJansen => {
            let p1 = 0.27488 + (0.6315 + 0.525 / (1. + 0.0157 * n).powi(20)) * u
                - 0.065683 * (-8.7513 * u).exp();
            let p2 = 0.33622 * (one() - (-0.03442 * er).exp());
            let p3 = 0.0363 * (-4.6 * u).exp() * (1. - (-(n / 38.7).powf(4.97)).exp());
            let p4 = one() + 2.751 * (one() - (-(er / 15.916).powu(8)).exp());
            er - (er - e0) / (one() + p1 * p2 * ((0.1844 + p3 * p4) * n).powf(1.5763))
        }
        Dispersion::Kobayashi => {
            let fk =
                C * (er * ((e0 - 1.) / (er - e0)).sqrt()).atan() / (TAU * h * (er - e0).sqrt());
            let f50 = fk / (0.75 + (0.75 - 0.332 / er.powf(1.73)) * u);
            let m0 = 1. + 1. / (1. + u.sqrt()) + 0.32 / (1. + u.sqrt()).powi(3);
            let mc = if u < 0.7 {
                one() + 1.4 / (1. + u) * (0.15 - 0.235 * (-0.45 * f / f50).exp())
            } else {
                one()
            };
            let mut m = m0 * mc;
            if m.re > 2.32 {
                m = Z::new(2.32, 0.);
            }
            er - (er - e0) / (one() + (f / f50).powc(m))
        }
        Dispersion::Yamashita => {
            let k = (er / e0).sqrt();
            let fp =
                4. * h * f / C * (er - 1.).sqrt() * (0.5 + (1. + 2. * (1. + u).log10()).powi(2));
            let q = fp.powf(1.5) / 4.;
            e0 * ((one() + k * q) / (one() + q)).powu(2)
        }
    };
    let capped = |v: Z| if v.re > 20. { Z::new(20., 0.) } else { v };
    let r1 = capped(0.03891 * er.powf(1.4));
    let r2 = (0.2671 * u.powi(7)).min(20.);
    let r3 = 4.766 * (-3.228 * u.powf(0.641)).exp();
    let r4 = 0.016 + (0.0514 * er).powf(4.524);
    let r5 = (n / 28.843).powi(12);
    let r6 = (22.20 * u.powf(1.92)).min(20.);
    let r7 = 1.206 - 0.3144 * (-r1).exp() * (1. - (-r2).exp());
    let r8 = one()
        + 1.275 * (one() - (-0.004625 * r3 * er.powf(1.674) * (n / 18.365).powf(2.745)).exp());
    let r9 = 5.086 * r4 * r5 / (0.3838 + 0.386 * r4) * (-r6).exp() / (1. + 1.2992 * r5)
        * (er - 1.).powu(6)
        / (one() + 10. * (er - 1.).powu(6));
    let r10 = 0.00044 * er.powf(2.136) + 0.0184;
    let r11 = (n / 19.47).powi(6) / (1. + 0.0962 * (n / 19.47).powi(6));
    let r12 = 1. / (1. + 0.00245 * u * u);
    let r13 = 0.9408 * e.powc(r8) - 0.9603;
    let r14 = (0.9408 - r9) * e0.powc(r8) - 0.9603;
    // This empirical impedance formula has a pole near effective Er=1.0207.
    // Reject its nonphysical complex continuation even if Re(Z) is positive.
    if !finite(r13) || !finite(r14) || r13.im != 0. || r14.im != 0. || r13.re <= 0. || r14.re <= 0.
    {
        return Err(Error::Unsupported("selected microstrip impedance-dispersion formula is outside its positive real branch near an empirical pole".into()));
    }
    let r15 = 0.707 * r10 * (n / 12.3).powf(1.097);
    let r16 = one() + 0.0503 * er * er * r11 * (1. - (-(u / 15.).powi(6)).exp());
    let r17 = r7 * (one() - 1.1241 * r12 / r16 * (-0.026 * n.powf(1.15656) - r15).exp());
    Ok((z0 * (r13 / r14).powc(r17), e))
}
