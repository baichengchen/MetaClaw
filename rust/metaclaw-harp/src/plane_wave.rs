//! Dispersion-matched broadband plane waves for a Yee TFSF boundary.
//!
//! This is analytic field propagation: each Fourier component is an exact
//! eigenmode of the homogeneous, uniform orthogonal Yee update, including its
//! discrete transverse polarization. It is not continuum-field injection.
//! The real field convention is Re{A exp(i k.r - i omega t)}. The supplied
//! component coordinates and E/H half-step clocks must retain their staggering.
//! The waveform is a finite Gaussian-weighted Fourier wave packet: its envelope
//! repeats, and it is initialized analytically rather than truncated to zero.
//! The carrier need not be commensurate with the envelope period. A finite-run
//! receiver must normalize with the actual incident waveform and observation
//! window, not assume Fourier-bin orthogonality or an infinite Gaussian pulse.
//! Source: J. B. Schneider, IEEE TAP 52(12), 3280-3287 (2004),
//! https://eecs.wsu.edu/~schneidj/journal-papers/perfect-tfsf.pdf.
use crate::physical::{EPS0, MU0};
use rustfft::num_complex::Complex64 as C;
use serde_json::Value;
use std::f64::consts::PI;

pub type Result<T> = std::result::Result<T, String>;

/// Spherical direction is the direction of travel: theta from +z and phi
/// from +x toward +y, in degrees. Linear angle is from e_theta toward e_phi.
/// Circular right uses u+i v, left uses u-i v, for the convention above,
/// where v = K_hat cross u and u is projected e_theta. Thus at a fixed point
/// right rotates from u toward v as time increases.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Polarization {
    Linear { angle_deg: f64 },
    Circular { right: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub struct PulseSpec {
    pub center_frequency_hz: f64,
    /// Full synthesized frequency span; Gaussian sigma is this span / 10.
    /// This is not the -3 dB bandwidth of the electric-field spectrum.
    pub bandwidth_hz: f64,
    pub delay_s: f64,
    /// Odd count, 3..=513. Zero denotes an unresolved scene default.
    pub modes: usize,
    /// Optional explicit envelope period; must equal (modes-1)/bandwidth.
    pub period_s: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub theta_deg: f64,
    pub phi_deg: f64,
    pub polarization: Polarization,
    /// Sum of mode electric major-axis amplitudes, V/m. For a circular mode
    /// its instantaneous field magnitude is this mode's major-axis amplitude;
    /// its complex vector norm is sqrt(2) times that amplitude.
    pub electric_peak_v_m: f64,
    pub pulse: PulseSpec,
    pub bounds_m: [[f64; 2]; 3],
    pub phase_origin_m: [f64; 3],
}

fn object<'a>(
    v: &'a Value,
    allowed: &[&str],
    name: &str,
) -> Result<&'a serde_json::Map<String, Value>> {
    let o = v
        .as_object()
        .ok_or_else(|| format!("Plane-wave {name} must be an object"))?;
    if let Some(key) = o.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(format!("Unsupported plane-wave {name} key: {key}"));
    }
    Ok(o)
}
fn number(o: &serde_json::Map<String, Value>, name: &str) -> Result<f64> {
    o.get(name)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("Plane-wave {name} must be finite"))
}
fn vector<const N: usize>(v: &Value, name: &str) -> Result<[f64; N]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == N)
        .ok_or_else(|| format!("Plane-wave {name} must have {N} entries"))?;
    let mut out = [0.; N];
    for (out, v) in out.iter_mut().zip(a) {
        *out = v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("Plane-wave {name} entries must be finite"))?;
    }
    Ok(out)
}

impl Spec {
    pub fn from_json(v: &Value) -> Result<Self> {
        let o = object(
            v,
            &[
                "type",
                "theta_deg",
                "phi_deg",
                "polarization",
                "electric_peak_v_m",
                "pulse",
                "bounds_m",
                "phase_origin_m",
                "leakage_monitor",
                "scattering",
            ],
            "excitation",
        )?;
        if o.get("type").and_then(Value::as_str) != Some("plane_wave") {
            return Err("Plane-wave excitation type must be plane_wave".into());
        }
        let p = object(
            o.get("polarization")
                .ok_or("Plane-wave polarization is required")?,
            &["type", "angle_deg", "handedness"],
            "polarization",
        )?;
        let polarization = match p.get("type").and_then(Value::as_str) {
            Some("linear") if !p.contains_key("handedness") => Polarization::Linear {
                angle_deg: p
                    .get("angle_deg")
                    .map(|_| number(p, "angle_deg"))
                    .transpose()?
                    .unwrap_or(0.),
            },
            Some("circular") if !p.contains_key("angle_deg") => Polarization::Circular {
                right: match p.get("handedness").and_then(Value::as_str) {
                    Some("right") => true,
                    Some("left") => false,
                    _ => return Err("Circular plane-wave handedness must be right or left".into()),
                },
            },
            _ => return Err("Plane-wave polarization must be linear or circular".into()),
        };
        let p = object(
            o.get("pulse").ok_or("Plane-wave pulse is required")?,
            &[
                "center_frequency_hz",
                "bandwidth_hz",
                "delay_s",
                "modes",
                "period_s",
            ],
            "pulse",
        )?;
        let modes = p
            .get("modes")
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n != 0)
                    .ok_or("Plane-wave modes must be an integer")
            })
            .transpose()?
            .unwrap_or(0);
        let bounds = o
            .get("bounds_m")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 3)
            .ok_or("Plane-wave bounds_m must have three intervals")?;
        let mut bounds_m = [[0.; 2]; 3];
        for (out, v) in bounds_m.iter_mut().zip(bounds) {
            *out = vector(v, "bounds_m")?;
        }
        let spec = Self {
            theta_deg: number(o, "theta_deg")?,
            phi_deg: number(o, "phi_deg")?,
            polarization,
            electric_peak_v_m: o
                .get("electric_peak_v_m")
                .map(|_| number(o, "electric_peak_v_m"))
                .transpose()?
                .unwrap_or(1.),
            pulse: PulseSpec {
                center_frequency_hz: number(p, "center_frequency_hz")?,
                bandwidth_hz: number(p, "bandwidth_hz")?,
                delay_s: p
                    .get("delay_s")
                    .map(|_| number(p, "delay_s"))
                    .transpose()?
                    .unwrap_or(f64::INFINITY),
                modes,
                period_s: p
                    .get("period_s")
                    .map(|_| number(p, "period_s"))
                    .transpose()?,
            },
            bounds_m,
            phase_origin_m: o
                .get("phase_origin_m")
                .map(|v| vector(v, "phase_origin_m"))
                .transpose()?
                .unwrap_or([0.; 3]),
        };
        spec.validate_input(true)?;
        Ok(spec)
    }
    pub fn validate(&self) -> Result<()> {
        self.validate_input(false)
    }
    fn validate_input(&self, defaults: bool) -> Result<()> {
        let p = &self.pulse;
        if !self.theta_deg.is_finite()
            || !(0. ..=180.).contains(&self.theta_deg)
            || !self.phi_deg.is_finite()
            || !self.electric_peak_v_m.is_finite()
            || self.electric_peak_v_m <= 0.
            || self.phase_origin_m.iter().any(|x| !x.is_finite())
            || self
                .bounds_m
                .iter()
                .any(|b| !b[0].is_finite() || !b[1].is_finite() || b[0] >= b[1])
            || !p.center_frequency_hz.is_finite()
            || !p.bandwidth_hz.is_finite()
            || p.bandwidth_hz <= 0.
            || p.center_frequency_hz <= p.bandwidth_hz / 2.
            || !(p.delay_s.is_finite() || defaults && p.delay_s == f64::INFINITY)
            || p.delay_s < 0.
            || !(defaults && p.modes == 0 || (3..=513).contains(&p.modes) && p.modes % 2 == 1)
        {
            return Err("Invalid plane-wave direction, amplitude, box or pulse band".into());
        }
        if let Polarization::Linear { angle_deg } = self.polarization
            && !angle_deg.is_finite()
        {
            return Err("Plane-wave linear polarization angle must be finite".into());
        }
        if let Some(period) = p.period_s {
            let expected = p.modes.saturating_sub(1) as f64 / p.bandwidth_hz;
            if !period.is_finite()
                || period <= 0.
                || p.modes != 0 && (period / expected - 1.).abs() > 1e-12
            {
                return Err("Plane-wave period_s must equal (modes-1)/bandwidth_hz".into());
            }
        }
        Ok(())
    }
    pub fn direction(&self) -> [f64; 3] {
        let (st, ct) = self.theta_deg.to_radians().sin_cos();
        let (sp, cp) = self.phi_deg.to_radians().sin_cos();
        [st * cp, st * sp, ct]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PulseTiming {
    pub sigma_t_s: f64,
    pub delay_s: f64,
    pub period_s: f64,
    pub modes: usize,
    pub box_projection_m: f64,
    pub duration_s: f64,
    transit_s: f64,
}

impl PulseTiming {
    pub fn resolve(spec: &mut Spec, duration_s: f64) -> Result<Self> {
        spec.validate_input(true)?;
        let direction = spec.direction();
        let box_projection_m = (0..8)
            .map(|corner| {
                (0..3)
                    .map(|a| {
                        direction[a]
                            * (spec.bounds_m[a][(corner >> a) & 1] - spec.phase_origin_m[a])
                    })
                    .sum::<f64>()
                    .abs()
            })
            .fold(0., f64::max);
        let transit_s = box_projection_m * (EPS0 * MU0).sqrt() / 0.9;
        let p = &mut spec.pulse;
        let sigma_t_s = 10. / (2. * PI * p.bandwidth_hz);
        let quiet = 6. * sigma_t_s + transit_s;
        if p.delay_s == f64::INFINITY {
            p.delay_s = quiet;
        }
        if p.modes == 0 {
            let intervals = ((duration_s + (quiet - p.delay_s)).max(0.) * p.bandwidth_hz).ceil();
            p.modes = (intervals as usize).max(2).saturating_add(1) | 1;
        }
        let timing = Self {
            sigma_t_s,
            delay_s: p.delay_s,
            period_s: (p.modes - 1) as f64 / p.bandwidth_hz,
            modes: p.modes,
            box_projection_m,
            duration_s,
            transit_s,
        };
        spec.validate()?;
        Ok(timing)
    }

    pub fn validate(self) -> Result<()> {
        let quiet = 6. * self.sigma_t_s + self.transit_s;
        if self.delay_s < quiet {
            return Err(
                "Plane-wave run starts before the incident pulse is quiet in the total-field box"
                    .into(),
            );
        }
        if !self.duration_s.is_finite() || self.duration_s < self.delay_s + quiet {
            return Err(
                "Plane-wave run ends before the incident pulse has crossed the total-field box"
                    .into(),
            );
        }
        if self.period_s + 1e-14 * self.period_s < self.duration_s - self.delay_s + quiet {
            return Err(
                "Plane-wave envelope period is shorter than the run requires; increase pulse modes"
                    .into(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Mode {
    pub frequency_hz: f64,
    pub omega_rad_s: f64,
    pub wavevector_rad_m: [f64; 3],
    pub discrete_wavevector_rad_m: [f64; 3],
    /// Includes Fourier weight and pulse-delay phase, in SI V/m and A/m.
    pub electric: [C; 3],
    pub magnetic: [C; 3],
}
impl Mode {
    /// Complex amplitude at a physical component location, relative to origin.
    pub fn phase_at(&self, position_m: [f64; 3], origin_m: [f64; 3]) -> C {
        C::from_polar(
            1.,
            (0..3)
                .map(|a| self.wavevector_rad_m[a] * (position_m[a] - origin_m[a]))
                .sum(),
        )
    }
}

#[derive(Clone, Debug)]
pub struct PreparedPulse {
    pub spec: Spec,
    pub modes: Vec<Mode>,
    pub widths_m: [f64; 3],
    pub dt_s: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|q| a[q] * b[q]).sum()
}
fn unit(a: [f64; 3]) -> Result<[f64; 3]> {
    let n = dot(a, a).sqrt();
    if !n.is_finite() || n <= 0. {
        return Err("Degenerate plane-wave polarization".into());
    }
    Ok(a.map(|v| v / n))
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// First-Brillouin-zone propagating branch. No continuum or evanescent fallback.
pub fn numerical_wavevector(
    direction: [f64; 3],
    frequency_hz: f64,
    widths_m: [f64; 3],
    dt_s: f64,
) -> Result<([f64; 3], [f64; 3])> {
    let c = 1. / (EPS0 * MU0).sqrt();
    if widths_m.iter().any(|d| !d.is_finite() || *d <= 0.)
        || !dt_s.is_finite()
        || dt_s <= 0.
        || !frequency_hz.is_finite()
        || frequency_hz <= 0.
        || direction.iter().any(|x| !x.is_finite())
        || (dot(direction, direction) - 1.).abs() > 1e-12
        || dt_s >= 1. / (c * widths_m.iter().map(|d| 1. / (d * d)).sum::<f64>().sqrt())
        || 2. * frequency_hz * dt_s >= 1.
    {
        return Err("Plane-wave grid, CFL clock or frequency is invalid".into());
    }
    let target = (PI * frequency_hz * dt_s).sin() / (c * dt_s);
    let mut hi = (0..3)
        .filter(|&q| direction[q].abs() > 1e-15)
        .map(|q| PI / (direction[q].abs() * widths_m[q]))
        .fold(f64::INFINITY, f64::min);
    let symbol = |k: f64| -> f64 {
        (0..3)
            .map(|q| ((0.5 * k * direction[q] * widths_m[q]).sin() / widths_m[q]).powi(2))
            .sum()
    };
    if symbol(hi) <= target * target {
        return Err("Plane-wave band has no first-zone propagating Yee mode".into());
    }
    let mut lo = 0.;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if symbol(mid) < target * target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let k = 0.5 * (lo + hi);
    let physical = direction.map(|v| k * v);
    Ok((
        physical,
        std::array::from_fn(|q| 2. * (0.5 * physical[q] * widths_m[q]).sin() / widths_m[q]),
    ))
}

impl PreparedPulse {
    pub fn new(spec: Spec, widths_m: [f64; 3], dt_s: f64) -> Result<Self> {
        spec.validate()?;
        let direction = spec.direction();
        let theta = spec.theta_deg.to_radians();
        let phi = spec.phi_deg.to_radians();
        let et = [
            theta.cos() * phi.cos(),
            theta.cos() * phi.sin(),
            -theta.sin(),
        ];
        let ep = [-phi.sin(), phi.cos(), 0.];
        let sigma = spec.pulse.bandwidth_hz / 10.;
        let count = spec.pulse.modes;
        let spacing = spec.pulse.bandwidth_hz / (count - 1) as f64;
        let weights: Vec<f64> = (0..count)
            .map(|q| {
                let offset = (q as f64 - (count - 1) as f64 / 2.) * spacing;
                (-0.5 * (offset / sigma).powi(2)).exp()
            })
            .collect();
        let total: f64 = weights.iter().sum();
        let mut modes = Vec::with_capacity(count);
        for (q, &weight) in weights.iter().enumerate() {
            let frequency =
                spec.pulse.center_frequency_hz + (q as f64 - (count - 1) as f64 / 2.) * spacing;
            let (wavevector, discrete) =
                numerical_wavevector(direction, frequency, widths_m, dt_s)?;
            let kn = unit(discrete)?;
            let desired = match spec.polarization {
                Polarization::Linear { angle_deg } => {
                    let (s, c) = angle_deg.to_radians().sin_cos();
                    std::array::from_fn(|a| et[a] * c + ep[a] * s)
                }
                Polarization::Circular { .. } => et,
            };
            let longitudinal = dot(desired, kn);
            let u = unit(std::array::from_fn(|a| desired[a] - longitudinal * kn[a]))?;
            let v = cross(kn, u);
            let handedness = match spec.polarization {
                Polarization::Circular { right } => {
                    if right {
                        1.
                    } else {
                        -1.
                    }
                }
                _ => 0.,
            };
            let omega = 2. * PI * frequency;
            if !omega.is_finite() || !(omega * spec.pulse.delay_s).is_finite() {
                return Err("Plane-wave frequency or delay phase overflows".into());
            }
            let factor = C::from_polar(
                spec.electric_peak_v_m * weight / total,
                omega * spec.pulse.delay_s,
            );
            let electric: [C; 3] =
                std::array::from_fn(|a| C::new(u[a], handedness * v[a]) * factor);
            let denominator = MU0 * (2. * (0.5 * omega * dt_s).sin() / dt_s);
            let magnetic = std::array::from_fn(|a| {
                let b = (a + 1) % 3;
                let c = (a + 2) % 3;
                (electric[c] * discrete[b] - electric[b] * discrete[c]) / denominator
            });
            modes.push(Mode {
                frequency_hz: frequency,
                omega_rad_s: omega,
                wavevector_rad_m: wavevector,
                discrete_wavevector_rad_m: discrete,
                electric,
                magnetic,
            });
        }
        Ok(Self {
            spec,
            modes,
            widths_m,
            dt_s,
        })
    }
    pub fn envelope_period_s(&self) -> f64 {
        (self.modes.len() - 1) as f64 / self.spec.pulse.bandwidth_hz
    }
    pub fn sample_e(&self, position_m: [f64; 3], time_s: f64) -> [f64; 3] {
        self.sample(position_m, time_s, false)
    }
    pub fn sample_h(&self, position_m: [f64; 3], time_s: f64) -> [f64; 3] {
        self.sample(position_m, time_s, true)
    }
    fn sample(&self, position_m: [f64; 3], time_s: f64, magnetic: bool) -> [f64; 3] {
        let mut out = [0.; 3];
        for mode in &self.modes {
            let phase = mode.phase_at(position_m, self.spec.phase_origin_m)
                * C::from_polar(1., -mode.omega_rad_s * time_s);
            let field = if magnetic {
                mode.magnetic
            } else {
                mode.electric
            };
            for q in 0..3 {
                out[q] += (field[q] * phase).re;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn spec(polarization: Polarization) -> Spec {
        Spec {
            theta_deg: 57.,
            phi_deg: 31.,
            polarization,
            electric_peak_v_m: 2.,
            pulse: PulseSpec {
                center_frequency_hz: 1e9,
                bandwidth_hz: 0.8e9,
                delay_s: 8e-9,
                modes: 33,
                period_s: None,
            },
            bounds_m: [[-0.1, 0.1]; 3],
            phase_origin_m: [0.; 3],
        }
    }

    fn timing_spec() -> Spec {
        let mut s = spec(Polarization::Linear { angle_deg: 0. });
        s.theta_deg = 0.;
        s.bounds_m = [[-0.1, 0.1]; 3];
        s.pulse.delay_s = f64::INFINITY;
        s.pulse.modes = 0;
        s
    }

    #[test]
    fn pulse_timing_defaults() {
        let timing = PulseTiming::resolve(&mut timing_spec(), 20e-9).unwrap();
        assert!((timing.delay_s - 12.307247504e-9).abs() < 1e-14);
        assert_eq!(timing.modes, 17);
        let timing = PulseTiming::resolve(&mut timing_spec(), 30e-9).unwrap();
        assert!(timing.validate().is_ok());
    }

    #[test]
    fn pulse_timing_refusals() {
        let mut s = timing_spec();
        s.pulse.delay_s = 1e-9;
        assert!(
            PulseTiming::resolve(&mut s, 30e-9)
                .unwrap()
                .validate()
                .unwrap_err()
                .contains("starts before")
        );
        let mut s = timing_spec();
        assert!(
            PulseTiming::resolve(&mut s, 5e-9)
                .unwrap()
                .validate()
                .unwrap_err()
                .contains("ends before")
        );
        let mut s = timing_spec();
        s.pulse.modes = 5;
        assert!(
            PulseTiming::resolve(&mut s, 30e-9)
                .unwrap()
                .validate()
                .unwrap_err()
                .contains("period is shorter")
        );
    }
    #[test]
    fn matches_three_dimensional_discrete_maxwell_equations() {
        let widths = [0.008, 0.01, 0.012];
        for p in [
            Polarization::Linear { angle_deg: 23. },
            Polarization::Circular { right: true },
            Polarization::Circular { right: false },
        ] {
            let pulse = PreparedPulse::new(spec(p), widths, 1e-11).unwrap();
            for m in &pulse.modes {
                let omega_tilde = 2. * (m.omega_rad_s * pulse.dt_s / 2.).sin() / pulse.dt_s;
                let k = m.discrete_wavevector_rad_m;
                let scale = m.electric.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
                assert!(
                    (0..3).map(|a| m.electric[a] * k[a]).sum::<C>().norm()
                        < 1e-12 * scale * dot(k, k).sqrt()
                );
                for a in 0..3 {
                    let b = (a + 1) % 3;
                    let c = (a + 2) % 3;
                    let ampere = (m.magnetic[c] * k[b] - m.magnetic[b] * k[c])
                        + m.electric[a] * (EPS0 * omega_tilde);
                    assert!(ampere.norm() < 1e-12 * scale * EPS0 * omega_tilde);
                }
            }
        }
    }
    #[test]
    fn finite_difference_faraday_and_ampere_keep_staggered_clocks() {
        let p = PreparedPulse::new(
            spec(Polarization::Circular { right: true }),
            [0.008, 0.01, 0.012],
            1e-11,
        )
        .unwrap();
        let x = [0.013, -0.017, 0.022];
        let t = 8.2e-9;
        for a in 0..3 {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            let derivative = |component: usize, axis: usize, magnetic: bool| {
                let mut xp = x;
                let mut xm = x;
                xp[axis] += p.widths_m[axis] / 2.;
                xm[axis] -= p.widths_m[axis] / 2.;
                let fp = if magnetic {
                    p.sample_h(xp, t)
                } else {
                    p.sample_e(xp, t)
                };
                let fm = if magnetic {
                    p.sample_h(xm, t)
                } else {
                    p.sample_e(xm, t)
                };
                (fp[component] - fm[component]) / p.widths_m[axis]
            };
            let de =
                (p.sample_e(x, t + p.dt_s / 2.)[a] - p.sample_e(x, t - p.dt_s / 2.)[a]) / p.dt_s;
            let dh =
                (p.sample_h(x, t + p.dt_s / 2.)[a] - p.sample_h(x, t - p.dt_s / 2.)[a]) / p.dt_s;
            assert!((EPS0 * de - derivative(c, b, true) + derivative(b, c, true)).abs() < 1e-11);
            assert!((MU0 * dh + derivative(c, b, false) - derivative(b, c, false)).abs() < 1e-9);
        }
    }
    #[test]
    fn explicit_schema_and_refusals() {
        let v = serde_json::json!({"type":"plane_wave","theta_deg":30.,"phi_deg":20.,
            "polarization":{"type":"linear","angle_deg":45.},"bounds_m":[[-1.,1.],[-1.,1.],[-1.,1.]],
            "pulse":{"center_frequency_hz":1e9,"bandwidth_hz":0.5e9,"delay_s":1e-8}});
        assert!(Spec::from_json(&v).is_ok());
        let mut unknown = v.clone();
        unknown["unknown"] = Value::Bool(true);
        assert!(Spec::from_json(&unknown).is_err());
        let mut even = Spec::from_json(&v).unwrap();
        even.pulse.modes = 32;
        assert!(even.validate().is_err());
        assert!(numerical_wavevector([0., 0., 1.], 1e9, [0.01; 3], 1.).is_err());
        assert!(numerical_wavevector([0., 0., 1.], 1e9, [1.; 3], 1e-11).is_err());
    }
    #[test]
    fn envelope_period_and_axis_linear_amplitude_are_explicit() {
        let mut s = spec(Polarization::Linear { angle_deg: 90. });
        s.theta_deg = 0.;
        let p = PreparedPulse::new(s, [0.01; 3], 1e-11).unwrap();
        let field = p.sample_e(p.spec.phase_origin_m, p.spec.pulse.delay_s);
        assert!((dot(field, field).sqrt() - 2.).abs() < 1e-14);
        assert_eq!(p.envelope_period_s(), 40e-9);
        for right in [false, true] {
            let mut spec = p.spec.clone();
            spec.polarization = Polarization::Circular { right };
            let circular = PreparedPulse::new(spec, [0.01; 3], 1e-11).unwrap();
            let peak = (0..=256)
                .map(|n| {
                    let t = circular.spec.pulse.delay_s
                        + (n as f64 / 256. - 0.5) / circular.spec.pulse.center_frequency_hz;
                    let field = circular.sample_e(circular.spec.phase_origin_m, t);
                    dot(field, field).sqrt()
                })
                .fold(0., f64::max);
            assert!((peak - circular.spec.electric_peak_v_m).abs() < 1e-6);
        }
    }
}
