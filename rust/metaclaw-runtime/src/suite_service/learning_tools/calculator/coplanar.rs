//! Coplanar waveguide with and without a lower ground plane.
//!
//! Runtime-owned Learning calculators `coplanar_waveguide` and
//! `coplanar_waveguide_synthesis`. The model is the quasi-static conformal
//! mapping behind the two calculators the owner named on 2026-11-12:
//!
//! - everythingRF coplanar waveguide calculator (Wen 1969; Ghione and Naldi
//!   1983, 1984, 1987; Gupta, Garg, Bahl and Bhartia 1996; Gevorgian et al.
//!   1997; Hammerstad and Jensen 1980), prefactor `eta0`;
//! - Chemandy coplanar waveguide with ground calculator (Wadell 1991, p. 79),
//!   prefactor `60 pi`. For grounded CPW with infinite side grounds and zero
//!   metal thickness the two are the same mapping and differ only by the
//!   constant `eta0 / (120 pi)` (-0.0692 %).
//!
//! This kernel uses `eta0 = mu0 c0` with `mu0 = 4e-7 pi` and reports the
//! `60 pi` value beside it. The two older ids `grounded_coplanar_waveguide`
//! and `grounded_coplanar_synthesis` in `lines.rs` keep the `60 pi` form.
//!
//! Numerics: every modulus is carried as `(ln k, ln k')` so that neither the
//! modulus nor its complement is formed by a cancelling subtraction, and the
//! hyperbolic terms are reduced analytically to their bounded parts
//! `ln(1 - e^-2x)` and `ln(1 + e^-2x)`, so no `sinh` can overflow. Elliptic
//! ratios come from the arithmetic-geometric mean; `K'` is never formed alone
//! except inside the conductor-loss product, where both integrals are needed.
//! These analytical values are not a field solve and carry no manufacturing
//! validation.
use super::lines::agm;
use super::{C0, MU0, Result, Value, json};
use std::f64::consts::{LN_2, LN_10, PI};

#[cfg(test)]
mod tests;

/// Free-space wave impedance used by this kernel: `mu0 c0` with the defined
/// `mu0 = 4e-7 pi`, 376.730313461... ohm.
pub(super) const ETA0: f64 = MU0 * C0;
const DB_PER_NEPER: f64 = 20. / LN_10;
/// `t / W` at which the first-order effective width `W + Delta` reaches zero:
/// root of `1 + (1.25 / pi) x (1 + ln(4 pi) - ln x)`.
const THICKNESS_OVER_WIDTH_LIMIT: f64 = 36.58783370684173;
const RANGE: &str = "Geometry is outside the numerically supported model range";

const EVERYTHING_RF: &str =
    "https://www.everythingrf.com/rf-calculators/coplanar-waveguide-calculator";
const CHEMANDY: &str =
    "https://chemandy.com/calculators/coplanar-waveguide-with-ground-calculator.htm";
const QUCS: &str = "https://qucs.sourceforge.net/tech/node86.html";

pub(super) const ANALYSIS: &str = "coplanar_waveguide";
pub(super) const SYNTHESIS: &str = "coplanar_waveguide_synthesis";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Structure {
    /// Conventional coplanar waveguide: no plane underneath the substrate.
    Cpw,
    /// Grounded (conductor-backed) coplanar waveguide.
    Gcpw,
}
impl Structure {
    pub(super) fn parse(text: &str) -> Option<Self> {
        match text {
            "cpw" => Some(Self::Cpw),
            "gcpw" => Some(Self::Gcpw),
            _ => None,
        }
    }
    pub(super) fn id(self) -> &'static str {
        match self {
            Self::Cpw => "cpw",
            Self::Gcpw => "gcpw",
        }
    }
}

/// All quantities in SI units (m, Hz, ohm m).
#[derive(Clone, Debug)]
pub(super) struct Input {
    pub structure: Structure,
    pub width: f64,
    pub gap: f64,
    pub height: f64,
    pub eps_r: f64,
    /// Metal thickness; 0 selects the ideal zero-thickness result.
    pub thickness: f64,
    /// Lateral ground width; `None` means infinitely wide.
    pub ground_width: Option<f64>,
    pub frequency: Option<f64>,
    pub tan_delta: Option<f64>,
    pub resistivity: Option<f64>,
    /// RMS surface roughness; 0 means smooth.
    pub roughness: f64,
}
impl Input {
    #[cfg(test)]
    pub(super) fn geometry(
        structure: Structure,
        width: f64,
        gap: f64,
        height: f64,
        er: f64,
    ) -> Self {
        Self {
            structure,
            width,
            gap,
            height,
            eps_r: er,
            thickness: 0.,
            ground_width: None,
            frequency: None,
            tan_delta: None,
            resistivity: None,
            roughness: 0.,
        }
    }
    /// The same cross-section with every frequency and loss input removed.
    fn geometry_only(&self) -> Self {
        Self {
            frequency: None,
            tan_delta: None,
            resistivity: None,
            roughness: 0.,
            ..self.clone()
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Advice {
    pub code: &'static str,
    pub message: String,
    pub source: &'static str,
    pub url: &'static str,
}

#[derive(Clone, Debug)]
pub(super) struct Thickness {
    pub delta: f64,
    pub effective_width: f64,
    pub effective_gap: f64,
}
#[derive(Clone, Debug)]
pub(super) struct FiniteGround {
    pub outer_edge: f64,
    pub air_side_factor: f64,
}
#[derive(Clone, Debug)]
pub(super) struct Dispersion {
    pub f_te: f64,
    pub f_over_f_te: f64,
    pub g: f64,
    pub in_validity_box: bool,
}
#[derive(Clone, Debug)]
pub(super) struct Frequency {
    pub frequency: f64,
    /// Absent for `er = 1`, where no dispersion applies.
    pub dispersion: Option<Dispersion>,
    pub eps_eff: f64,
    pub z0: f64,
    pub velocity_factor: f64,
    pub phase_velocity: f64,
    pub guided_wavelength: f64,
    pub quarter_wave: f64,
    pub delay: f64,
    pub inductance: f64,
    pub capacitance: f64,
}
#[derive(Clone, Debug)]
pub(super) struct Conductor {
    pub surface_resistance: f64,
    pub skin_depth: f64,
    pub roughness_factor: f64,
    /// Ohm per metre: the strip in series with the two grounds in parallel,
    /// `rho / (t W) + rho / (2 t Wg)`.
    pub dc_resistance: f64,
    /// The DC-resistance bound `R_dc / (2 Z0(f))` in dB per metre.
    pub dc_floor_db: f64,
    /// The closed form read below the bound, and `alpha_db` is the bound.
    pub floored: bool,
    /// dB per metre; absent when the closed form gives no positive value.
    pub alpha_db: Option<f64>,
}
#[derive(Clone, Debug)]
pub(super) struct Output {
    /// Thickness-corrected quasi-static values when `t > 0`, else zero thickness.
    pub z0: f64,
    pub eps_eff: f64,
    pub z0_zero_thickness: f64,
    pub eps_eff_zero_thickness: f64,
    pub k1: f64,
    /// `k2` (substrate, sinh) for CPW; `k3` (lower ground, tanh) for GCPW.
    pub k_substrate: f64,
    pub kt: f64,
    pub ratio_k1: f64,
    pub ratio_substrate: f64,
    pub ratio_kt: f64,
    pub filling_factor: f64,
    pub thickness: Option<Thickness>,
    pub finite_ground: Option<FiniteGround>,
    pub frequency: Option<Frequency>,
    pub conductor: Option<Conductor>,
    /// dB per metre.
    pub dielectric_db: Option<f64>,
    /// Wadell/Chemandy `60 pi` value: grounded CPW, infinite grounds, zero thickness.
    pub wadell_60pi: Option<f64>,
    pub warnings: Vec<Advice>,
    pub notes: Vec<Advice>,
    pub not_evaluated: Vec<String>,
}

/// One elliptic modulus held as `(ln k, ln k')`.
#[derive(Clone, Copy, Debug)]
struct Modulus {
    ln_k: f64,
    ln_kp: f64,
}
impl Modulus {
    fn new(ln_k: f64, ln_kp: f64) -> Self {
        // Rounding may leave a logarithm a few ulp above zero.
        Self {
            ln_k: ln_k.min(0.),
            ln_kp: ln_kp.min(0.),
        }
    }
    fn k(self) -> f64 {
        self.ln_k.exp()
    }
    /// `K(k) / K'(k) = AGM(1, k) / AGM(1, k')`, with the logarithmic limits
    /// where a modulus underflows.
    fn ratio(self) -> Result<f64> {
        if self.ln_kp < -350. {
            Ok((2. * LN_2 - self.ln_kp) * 2. / PI)
        } else if self.ln_k < -350. {
            Ok((PI / 2.) / (2. * LN_2 - self.ln_k))
        } else {
            Ok(agm(1., self.ln_k.exp())? / agm(1., self.ln_kp.exp())?)
        }
    }
}

/// `ln(1 - e^-2x)`: the bounded part of `ln sinh x = x - ln 2 + lsr(x)`.
fn lsr(x: f64) -> f64 {
    (-(-2. * x).exp_m1()).ln()
}
/// `ln(1 + e^-2x)`: the bounded part of `ln cosh x = x - ln 2 + lcr(x)`.
fn lcr(x: f64) -> f64 {
    (-2. * x).exp().ln_1p()
}
fn log_add(x: f64, y: f64) -> f64 {
    let m = x.max(y);
    m + ((x - m).exp() + (y - m).exp()).ln()
}
/// Finite-ground air-side factor `F = sqrt((c^2 - b^2) / (c^2 - a^2))` as
/// `(ln F, ln(1 - F^2))` with `a = W/2`, `b = a + S`, `c = b + Wg`.
fn air_side(w: f64, s: f64, wg: f64) -> (f64, f64) {
    let outer = (s + wg).ln() + (w + s + wg).ln();
    (
        (wg.ln() + (w + 2. * s + wg).ln() - outer) / 2.,
        s.ln() + (w + s).ln() - outer,
    )
}
/// `k1 = a/b`, with the Ghione-Naldi finite-ground transformation when `wg`
/// is given: `k = (a/b) F`, `k' = (c/b) sqrt((b^2 - a^2) / (c^2 - a^2))`.
fn strip_modulus(w: f64, s: f64, wg: Option<f64>) -> Modulus {
    let b2 = w + 2. * s;
    let mut ln_k = w.ln() - b2.ln();
    let mut ln_kp = ((2. * s).ln() + (2. * w + 2. * s).ln()) / 2. - b2.ln();
    if let Some(g) = wg {
        let (ln_f, ln_one_minus_f2) = air_side(w, s, g);
        ln_k += ln_f;
        ln_kp = (b2 + 2. * g).ln() - b2.ln() + ln_one_minus_f2 / 2.;
    }
    Modulus::new(ln_k, ln_kp)
}
/// `k2 = sinh(pi a / 2h) / sinh(pi b / 2h)` (dielectric interface), with the
/// same finite-ground transformation applied in the sinh domain.
fn substrate_modulus(w: f64, s: f64, h: f64, wg: Option<f64>) -> Modulus {
    let a = PI * w / (4. * h);
    let d = PI * s / (2. * h);
    let b = a + d;
    let mut ln_k = -d + lsr(a) - lsr(b);
    let mut ln_kp = (lsr(d) + lsr(a + b)) / 2. - lsr(b);
    if let Some(g) = wg {
        // e = C - B with C = pi c / 2h; every sinh^2 difference is
        // sinh(x - y) sinh(x + y) and all linear terms cancel exactly.
        let e = PI * g / (2. * h);
        let outer = lsr(d + e) + lsr(a + b + e);
        ln_k += (lsr(e) + lsr(2. * b + e) - outer) / 2.;
        ln_kp = lsr(b + e) - lsr(b) + (lsr(d) + lsr(a + b) - outer) / 2.;
    }
    Modulus::new(ln_k, ln_kp)
}
/// `k3 = tanh(pi a / 2h) / tanh(pi b / 2h)` (conducting lower wall). With a
/// finite ground the modulus is scaled by the air-side factor, which is the
/// source page's approximation and is reported as indicative:
/// `1 - (F k3)^2 = (1 - F^2) + F^2 k3'^2`.
fn lower_ground_modulus(w: f64, s: f64, h: f64, wg: Option<f64>) -> Modulus {
    let a = PI * w / (4. * h);
    let d = PI * s / (2. * h);
    let b = a + d;
    let mut ln_k = lsr(a) - lcr(a) - lsr(b) + lcr(b);
    let mut ln_kp = -a + LN_2 + (lsr(d) + lsr(a + b)) / 2. - lcr(a) - lsr(b);
    if let Some(g) = wg {
        let (ln_f, ln_one_minus_f2) = air_side(w, s, g);
        ln_kp = log_add(ln_one_minus_f2, 2. * ln_f + 2. * ln_kp.min(0.)) / 2.;
        ln_k += ln_f;
    }
    Modulus::new(ln_k, ln_kp)
}
fn impedance(structure: Structure, ratio_strip: f64, ratio_substrate: f64, eps: f64) -> f64 {
    match structure {
        Structure::Cpw => ETA0 / (4. * eps.sqrt() * ratio_strip),
        Structure::Gcpw => ETA0 / (2. * eps.sqrt() * (ratio_strip + ratio_substrate)),
    }
}
/// Gupta et al. first-order thickness correction `Delta`.
fn thickness_delta(w: f64, t: f64) -> f64 {
    (1.25 * t / PI) * (1. + (4. * PI * w / t).ln())
}
fn within(x: f64, low: f64, high: f64) -> bool {
    // The slack absorbs the last-bit error of a wire-unit conversion at a bound.
    x.is_finite() && x >= low * (1. - 1e-12) && x <= high * (1. + 1e-12)
}
/// Four significant digits without an exponent, for messages only.
fn show(x: f64) -> String {
    if x == 0. || !x.is_finite() {
        return format!("{x}");
    }
    let digits = (3 - x.abs().log10().floor() as i32).clamp(0, 12) as usize;
    let text = format!("{x:.digits$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
}

/// Range and cross-input refusals that do not depend on the solved geometry.
fn check(i: &Input) -> Result<()> {
    if !(i.eps_r.is_finite() && (1. ..=1000.).contains(&i.eps_r)) {
        return Err("Relative permittivity must be between 1 and 1000".into());
    }
    for x in [i.width, i.gap, i.height] {
        if !within(x, 1e-9, 1.) {
            return Err("CPW dimension must be between 1e-6 and 1000 mm".into());
        }
    }
    if !(i.thickness.is_finite() && i.thickness >= 0. && within(i.thickness, 0., 0.01)) {
        return Err("Metal thickness must be between 0 and 10 mm".into());
    }
    if i.ground_width.is_some_and(|g| !within(g, 1e-9, 1.)) {
        return Err("Lateral ground width must be between 1e-6 and 1000 mm".into());
    }
    if i.frequency
        .is_some_and(|f| !(f > 0. && within(f, 0., 3e12)))
    {
        return Err("Frequency must be above 0 and at most 3000 GHz".into());
    }
    if i.tan_delta
        .is_some_and(|x| !(x.is_finite() && (0. ..=10.).contains(&x)))
    {
        return Err("Loss tangent must be between 0 and 10".into());
    }
    if i.resistivity
        .is_some_and(|x| !(x > 0. && within(x, 0., 1e-3)))
    {
        return Err("Conductor resistivity must be above 0 and at most 1e-3 ohm m".into());
    }
    if !(i.roughness.is_finite() && i.roughness >= 0. && within(i.roughness, 0., 1e-4)) {
        return Err("RMS roughness must be between 0 and 100 um".into());
    }
    Ok(())
}

/// Loss inputs that were supplied but cannot be used with the other inputs.
/// They are not an error: the geometry result does not depend on them, the
/// loss they belong to is left out, and each is named in `not_evaluated`.
/// The everythingRF page behaves the same way (t = 0 gives the zero-thickness
/// result with no conductor loss).
fn unused_loss_inputs(i: &Input) -> Vec<String> {
    let mut lines = Vec::new();
    if i.frequency.is_none() {
        let given: Vec<&str> = [
            (i.tan_delta.is_some(), "tan_delta"),
            (i.resistivity.is_some(), "resistivity_ohm_m"),
            (i.roughness > 0., "roughness_um"),
        ]
        .into_iter()
        .filter_map(|(given, name)| given.then_some(name))
        .collect();
        if !given.is_empty() {
            lines.push(format!(
                "loss inputs not used ({}): loss is defined at a frequency; provide freq_ghz",
                given.join(", ")
            ));
        }
        return lines;
    }
    if i.resistivity.is_some() && i.thickness == 0. {
        lines.push(
            "conductor loss: resistivity_ohm_m was given but t_mm is 0; the conductor-loss formula needs a metal thickness above 0"
                .to_owned(),
        );
    }
    if i.roughness > 0. && (i.resistivity.is_none() || i.thickness == 0.) {
        lines.push(
            "roughness: roughness_um only scales the conductor loss, which is not evaluated here"
                .to_owned(),
        );
    }
    lines
}

/// Conductor attenuation in neper per metre (Gupta et al. after Owyang and
/// Wu), or `None` where the closed form gives no positive finite value.
fn conductor_alpha(
    i: &Input,
    kt: Modulus,
    root_eps_f: f64,
    surface_resistance: f64,
    roughness_factor: f64,
) -> Option<f64> {
    let k = kt.k();
    let complement_squared = (2. * kt.ln_kp).exp();
    let big_k = PI / (2. * agm(1., kt.ln_kp.exp()).ok()?);
    let big_kp = PI / (2. * agm(1., k).ok()?);
    // (1 - k) / (1 + k) = k'^2 / (1 + k)^2 without the subtraction.
    let n = 8. * PI * complement_squared / ((1. + k).powi(2) * i.thickness);
    let a = i.width / 2.;
    let b = a + i.gap;
    let edges = (PI + (n * a).ln()) / a + (PI + (n * b).ln()) / b;
    let alpha = surface_resistance * root_eps_f / (4. * ETA0 * big_k * big_kp * complement_squared)
        * edges
        * roughness_factor;
    (alpha.is_finite() && alpha > 0.).then_some(alpha)
}

pub(super) fn evaluate(i: &Input) -> Result<Output> {
    check(i)?;
    let (w, s, h, er, t) = (i.width, i.gap, i.height, i.eps_r, i.thickness);
    let grounded = i.structure == Structure::Gcpw;
    let mut warnings = Vec::new();
    let mut notes = Vec::new();
    let mut not_evaluated = Vec::new();
    let mut warn = |code, message: String, source, url| {
        warnings.push(Advice {
            code,
            message,
            source,
            url,
        })
    };

    // Zero-thickness quasi-static solution.
    let k1 = strip_modulus(w, s, i.ground_width);
    let ks = if grounded {
        lower_ground_modulus(w, s, h, i.ground_width)
    } else {
        substrate_modulus(w, s, h, i.ground_width)
    };
    let ratio_k1 = k1.ratio()?;
    let ratio_substrate = ks.ratio()?;
    let filling_factor = if grounded {
        ratio_substrate / (ratio_k1 + ratio_substrate)
    } else {
        ratio_substrate / (2. * ratio_k1)
    };
    let eps_zero = 1. + filling_factor * (er - 1.);
    let z_zero = impedance(i.structure, ratio_k1, ratio_substrate, eps_zero);
    let wadell_60pi = (grounded && i.ground_width.is_none())
        .then(|| 60. * PI / (eps_zero.sqrt() * (ratio_k1 + ratio_substrate)));

    // Metal thickness: only the strip modulus moves; the lower-ground modulus
    // and the permittivity correction keep the drawn geometry.
    let mut kt = k1;
    let mut ratio_kt = ratio_k1;
    let mut eps_t = eps_zero;
    let mut z_t = z_zero;
    let mut thickness_share = 1.;
    let mut thickness = None;
    if t > 0. {
        let delta = thickness_delta(w, t);
        if !delta.is_finite() || delta >= s {
            return Err(format!(
                "Thickness correction Delta = {} mm reaches the gap S = {} mm: the first-order thickness model is meaningless here. Use t_mm = 0 or a wider gap",
                show(delta * 1e3),
                show(s * 1e3)
            ));
        }
        let effective_width = w + delta;
        let effective_gap = s - delta;
        let effective_ground = i.ground_width.map(|g| g + delta / 2.);
        if effective_width <= 0. || effective_ground.is_some_and(|g| g <= 0.) {
            return Err("Metal is too thick relative to the trace for the first-order thickness correction. Use a thinner metal or t_mm = 0".into());
        }
        kt = strip_modulus(effective_width, effective_gap, effective_ground);
        ratio_kt = kt.ratio()?;
        let x = 0.7 * t / s;
        thickness_share = ratio_k1 / (ratio_k1 + x);
        eps_t = eps_zero - (eps_zero - 1.) * x / (ratio_k1 + x);
        z_t = impedance(i.structure, ratio_kt, ratio_substrate, eps_t);
        if delta >= 0.9 * s {
            warn(
                "thickness_correction_critical",
                format!(
                    "The thickness correction Delta is {} % of the gap (90 % or more). The effective gap has almost closed: the thickness-corrected impedance and the conductor loss are not trustworthy. Use the zero-thickness value as an upper bound, or a wider gap.",
                    show(100. * delta / s)
                ),
                "everythingRF coplanar waveguide calculator, thickness note",
                EVERYTHING_RF,
            );
        } else if delta > 0.35 * s {
            warn(
                "thickness_correction_degraded",
                format!(
                    "The thickness correction Delta is {} % of the gap (above 35 %). The correction is first order in t: treat the zero-thickness and the thickness-corrected values as a bracket.",
                    show(100. * delta / s)
                ),
                "everythingRF coplanar waveguide calculator, thickness note",
                EVERYTHING_RF,
            );
        }
        if delta <= 0. || z_t > z_zero {
            warn(
                "thickness_correction_wrong_direction",
                format!(
                    "The metal is {} times as thick as the trace is wide. The first-order correction assumes t well below W; here it gives Delta = {} mm and {} ohm with metal against {} ohm at zero thickness, and added metal cannot raise the impedance. Use the zero-thickness value.",
                    show(t / w),
                    show(delta * 1e3),
                    show(z_t),
                    show(z_zero)
                ),
                "this kernel",
                EVERYTHING_RF,
            );
        }
        thickness = Some(Thickness {
            delta,
            effective_width,
            effective_gap,
        });
    } else {
        not_evaluated
            .push("metal thickness correction: t_mm is 0 (ideal zero-thickness metal)".to_owned());
    }

    if grounded {
        if s > h {
            warn(
                "gcpw_gap_wider_than_substrate",
                format!(
                    "The gap is {} times the substrate height (S/h above 1). The grounded mapping does not reduce to microstrip as the side grounds recede, so the impedance reads high; use a microstrip model for this geometry.",
                    show(s / h)
                ),
                "everythingRF coplanar waveguide calculator, grounded CPW note",
                EVERYTHING_RF,
            );
        }
        notes.push(Advice {
            code: "gcpw_substrate_ratio",
            message: format!(
                "(W + 2S)/h = {}. The Wadell form shown by the Chemandy page asks for h much greater than W + 2S.",
                show((w + 2. * s) / h)
            ),
            source: "Chemandy coplanar waveguide with ground calculator (Wadell 1991, p. 79)",
            url: CHEMANDY,
        });
    } else if h < w + 2. * s {
        warn(
            "cpw_substrate_thinner_than_ground_span",
            format!(
                "The substrate height {} mm is below the ground-to-ground span W + 2S = {} mm. The model assumes air below the substrate; with a substrate this thin a noticeable part of the field reaches whatever lies underneath, and any metal there makes this a grounded line.",
                show(h * 1e3),
                show((w + 2. * s) * 1e3)
            ),
            "everythingRF coplanar waveguide calculator, substrate note",
            EVERYTHING_RF,
        );
    }
    if w > 60. * s || w < 0.02 * s {
        warn(
            "extreme_width_to_gap_ratio",
            format!(
                "W/S = {} is outside 0.02 to 60. The mapping is still defined, but such a geometry is rarely practical and a small etch error moves the impedance strongly.",
                show(w / s)
            ),
            "everythingRF coplanar waveguide calculator, geometry note",
            EVERYTHING_RF,
        );
    }
    let finite_ground = i.ground_width.map(|g| {
        if grounded {
            warn(
                "finite_ground_gcpw_indicative",
                "With a lower ground plane the finite-ground correction scales the lower-ground modulus by the air-side factor. That is an approximation, not a published result: treat the finite-ground grounded values as indicative.".to_owned(),
                "everythingRF coplanar waveguide calculator, finite ground note",
                EVERYTHING_RF,
            );
            // 1 - (F k3)^2 = (1 - F^2) + F^2 k3'^2: once the first term is the
            // larger one, the scaling and not the distance to the plane sets
            // the lower-plane term, and the impedance stops falling with W.
            let (ln_f, ln_one_minus_f2) = air_side(w, s, g);
            let plane_term = 2. * ln_f + 2. * lower_ground_modulus(w, s, h, None).ln_kp;
            if ln_one_minus_f2 > plane_term {
                warn(
                    "finite_ground_gcpw_plane_term_capped",
                    format!(
                        "The finite-ground scaling, not the distance to the lower plane, sets the lower-plane term here: 1 - F^2 = {} is {} % of 1 - (F k3)^2. The model then under-reads the capacitance to the plane: the impedance reads high and stops falling, or rises, as the trace is widened. Use infinitely wide grounds or a microstrip model for this geometry.",
                        show(ln_one_minus_f2.exp()),
                        show(100. / (1. + (plane_term - ln_one_minus_f2).exp()))
                    ),
                    "this kernel",
                    EVERYTHING_RF,
                );
            }
        }
        if g <= w + 2. * s {
            warn(
                "ground_narrower_than_b",
                format!(
                    "Lateral ground width {} mm does not exceed W + 2S = {} mm. The top grounds should extend beyond the gap by more than W + 2S.",
                    show(g * 1e3),
                    show((w + 2. * s) * 1e3)
                ),
                "Chemandy coplanar waveguide with ground calculator (Wadell 1991, p. 79)",
                CHEMANDY,
            );
        }
        FiniteGround {
            outer_edge: w / 2. + s + g,
            air_side_factor: air_side(w, s, g).0.exp(),
        }
    });

    // Frequency: dispersion acts on the thickness-corrected permittivity and
    // uses the drawn W, S and h.
    let mut conductor = None;
    let mut dielectric_db = None;
    let frequency = if let Some(f) = i.frequency {
        let root_t = eps_t.sqrt();
        let (root_f, dispersion) = if er > 1. {
            let f_te = C0 / (4. * h * (er - 1.).sqrt());
            let p = (w / h).ln();
            let u = 0.54 - 0.64 * p + 0.015 * p * p;
            let v = 0.43 - 0.86 * p + 0.54 * p * p;
            let g = (u * (w / s).ln() + v).exp();
            let root_f = root_t + (er.sqrt() - root_t) / (1. + g * (f / f_te).powf(-1.8));
            let mut outside = Vec::new();
            for (value, low, high, name) in [
                (w / h, 0.1, 5., "W/h"),
                (w / s, 0.1, 5., "W/S"),
                (er, 1.5, 50., "er"),
                (f / f_te, 0., 10., "f/f_TE"),
            ] {
                if value < low || value > high {
                    outside.push(format!("{name} = {}", show(value)));
                }
            }
            if !outside.is_empty() {
                warn(
                    "dispersion_extrapolated",
                    format!(
                        "Outside the stated range of the dispersion expression ({}). It is stated to be better than 5 % inside 0.1 <= W/h <= 5, 0.1 <= W/S <= 5, 1.5 <= er <= 50 and f/f_TE <= 10.",
                        outside.join(", ")
                    ),
                    "Gevorgian et al. 1997, as stated by the everythingRF coplanar waveguide calculator",
                    EVERYTHING_RF,
                );
            }
            if f > f_te {
                warn(
                    "above_te_cutoff",
                    format!(
                        "Frequency is above the lowest surface-wave cutoff f_TE = {} GHz: the quasi-TEM picture is incomplete and the reported loss is optimistic.",
                        show(f_te / 1e9)
                    ),
                    "everythingRF coplanar waveguide calculator, dispersion note",
                    EVERYTHING_RF,
                );
            } else if f > 0.5 * f_te {
                warn(
                    "approaching_te_cutoff",
                    format!(
                        "Frequency is {} % of the lowest surface-wave cutoff f_TE = {} GHz (above one half). Coupling to the substrate mode grows towards f_TE, so the quasi-TEM values and the loss are less reliable here.",
                        show(100. * f / f_te),
                        show(f_te / 1e9)
                    ),
                    "everythingRF coplanar waveguide calculator, dispersion note",
                    EVERYTHING_RF,
                );
            }
            (
                root_f,
                Some(Dispersion {
                    f_te,
                    f_over_f_te: f / f_te,
                    g,
                    in_validity_box: outside.is_empty(),
                }),
            )
        } else {
            notes.push(Advice {
                code: "no_dispersion_at_unit_permittivity",
                message: "er = 1: there is no dielectric, so no dispersion is applied and f_TE is undefined.".to_owned(),
                source: "this kernel",
                url: QUCS,
            });
            (root_t, None)
        };
        let eps_f = root_f * root_f;
        let z_f = z_t * root_t / root_f;
        let guided_wavelength = C0 / (f * root_f);
        // lambda_d as the everythingRF page computes it: with the quasi-static
        // effective permittivity (thickness-corrected), not with er.
        let dielectric_wavelength = C0 / (f * root_t);
        if w + 2. * s > dielectric_wavelength / 20. {
            warn(
                "electrically_large_cross_section",
                format!(
                    "W + 2S = {} mm exceeds lambda_d/20 = {} mm (lambda_d = c0 / (f sqrt(eps_eff))): radiation is no longer negligible.",
                    show((w + 2. * s) * 1e3),
                    show(dielectric_wavelength / 20. * 1e3)
                ),
                "Riaziat et al. 1990 criterion, as applied by the everythingRF coplanar waveguide calculator",
                EVERYTHING_RF,
            );
        }
        if let Some(g) = i.ground_width
            && g > dielectric_wavelength / 4.
        {
            warn(
                "ground_wider_than_quarter_wave",
                format!(
                    "Lateral ground width {} mm exceeds lambda_d/4 = {} mm (lambda_d = c0 / (f sqrt(eps_eff))): the ground strips can resonate.",
                    show(g * 1e3),
                    show(dielectric_wavelength / 4. * 1e3)
                ),
                "everythingRF coplanar waveguide calculator, finite ground note",
                EVERYTHING_RF,
            );
        }
        notes.push(Advice {
            code: "ground_tie_spacing",
            message: if grounded {
                format!(
                    "Stitch the coplanar grounds to the lower plane with a via fence at most every lambda_g/10 = {} mm.",
                    show(guided_wavelength / 10. * 1e3)
                )
            } else {
                format!(
                    "Tie the two coplanar grounds together with straps or air bridges at most every lambda_g/10 = {} mm.",
                    show(guided_wavelength / 10. * 1e3)
                )
            },
            source: "everythingRF coplanar waveguide calculator, layout note",
            url: EVERYTHING_RF,
        });

        if let (Some(rho), true) = (i.resistivity, t > 0.) {
            let surface_resistance = (PI * f * MU0 * rho).sqrt();
            let skin_depth = (rho / (PI * f * MU0)).sqrt();
            let roughness_factor =
                1. + (2. / PI) * (1.4 * (i.roughness / skin_depth).powi(2)).atan();
            let closed = conductor_alpha(i, kt, root_f, surface_resistance, roughness_factor);
            if closed.is_none() {
                warn(
                    "conductor_loss_formula_invalid",
                    "The conductor-loss closed form gives no positive value for this geometry (metal too thick for the remaining gap); conductor loss is not reported.".to_owned(),
                    "this kernel",
                    EVERYTHING_RF,
                );
                not_evaluated.push(
                    "conductor loss: the closed form is not valid for this geometry".to_owned(),
                );
            }
            if t < 3. * skin_depth {
                warn(
                    "metal_thinner_than_three_skin_depths",
                    format!(
                        "The metal is {} skin depths thick (below 3): the conductor-loss closed form assumes thick metal and reads optimistically below that.",
                        show(t / skin_depth)
                    ),
                    "everythingRF coplanar waveguide calculator, conductor loss note",
                    EVERYTHING_RF,
                );
            }
            // DC-resistance bound as on the everythingRF page: the strip in
            // series with the two grounds in parallel, each ground taken as
            // 3 (W + 2S) wide when the grounds are infinitely wide. No
            // roughness factor: roughness does not act on a uniform current.
            let return_width = i.ground_width.unwrap_or(3. * (w + 2. * s));
            let dc_resistance = rho / (t * w) + rho / (2. * t * return_width);
            let dc_floor = dc_resistance / (2. * z_f);
            let floored = closed.is_some_and(|alpha| dc_floor > alpha);
            if let (Some(alpha), true) = (closed, floored) {
                warn(
                    "conductor_loss_floored_at_dc",
                    format!(
                        "The conductor-loss closed form reads {} dB/m, below the DC-resistance bound R_dc / (2 Z0) = {} dB/m with R_dc = rho/(t W) + rho/(2 t Wg) = {} ohm/m{}. The bound is reported as the conductor loss.",
                        show(alpha * DB_PER_NEPER),
                        show(dc_floor * DB_PER_NEPER),
                        show(dc_resistance),
                        if i.ground_width.is_some() {
                            ""
                        } else {
                            " (Wg taken as 3 (W + 2S) for infinitely wide grounds)"
                        }
                    ),
                    "everythingRF coplanar waveguide calculator, conductor loss note",
                    EVERYTHING_RF,
                );
            }
            if i.roughness > 0. && f > 20e9 {
                warn(
                    "roughness_model_above_20_ghz",
                    "Above 20 GHz the Hammerstad-Jensen roughness factor saturates at 2 and under-reads the loss of rough foils.".to_owned(),
                    "Hammerstad and Jensen 1980, as stated by the everythingRF coplanar waveguide calculator",
                    EVERYTHING_RF,
                );
            }
            conductor = Some(Conductor {
                surface_resistance,
                skin_depth,
                roughness_factor,
                dc_resistance,
                dc_floor_db: dc_floor * DB_PER_NEPER,
                floored,
                alpha_db: if floored { Some(dc_floor) } else { closed }.map(|a| a * DB_PER_NEPER),
            });
        } else if i.resistivity.is_none() {
            not_evaluated.push(
                "conductor loss: provide resistivity_ohm_m and a metal thickness t_mm above 0"
                    .to_owned(),
            );
        }
        if let Some(tan_delta) = i.tan_delta {
            // (eps(f) - 1) / (er - 1); at er = 1 its exact limit.
            let share = if er > 1. {
                (eps_f - 1.) / (er - 1.)
            } else {
                filling_factor * thickness_share
            };
            dielectric_db = Some((PI * tan_delta * f / C0) * (er / root_f) * share * DB_PER_NEPER);
        } else {
            not_evaluated.push("dielectric loss: provide tan_delta".to_owned());
        }
        Some(Frequency {
            frequency: f,
            dispersion,
            eps_eff: eps_f,
            z0: z_f,
            velocity_factor: 1. / root_f,
            phase_velocity: C0 / root_f,
            guided_wavelength,
            quarter_wave: guided_wavelength / 4.,
            delay: root_f / C0,
            inductance: z_f * root_f / C0,
            capacitance: root_f / (C0 * z_f),
        })
    } else {
        not_evaluated.push(
            "frequency outputs (dispersion, wavelength, delay, per-length L and C, loss): provide freq_ghz"
                .to_owned(),
        );
        None
    };
    not_evaluated.extend(unused_loss_inputs(i));

    let output = Output {
        z0: z_t,
        eps_eff: eps_t,
        z0_zero_thickness: z_zero,
        eps_eff_zero_thickness: eps_zero,
        k1: k1.k(),
        k_substrate: ks.k(),
        kt: kt.k(),
        ratio_k1,
        ratio_substrate,
        ratio_kt,
        filling_factor,
        thickness,
        finite_ground,
        frequency,
        conductor,
        dielectric_db,
        wadell_60pi,
        warnings,
        notes,
        not_evaluated,
    };
    if !output.is_physical(er) {
        return Err(RANGE.into());
    }
    Ok(output)
}

impl Output {
    /// Every reported number is finite, impedances are positive and the
    /// permittivities stay between 1 and `er`.
    fn is_physical(&self, er: f64) -> bool {
        let slack = 1e-12 * er;
        let mut numbers = vec![
            self.k1,
            self.k_substrate,
            self.kt,
            self.ratio_k1,
            self.ratio_substrate,
            self.ratio_kt,
            self.filling_factor,
        ];
        let mut positive = vec![self.z0, self.z0_zero_thickness];
        let mut permittivity = vec![self.eps_eff, self.eps_eff_zero_thickness];
        if let Some(x) = &self.thickness {
            numbers.extend([x.delta, x.effective_width, x.effective_gap]);
        }
        if let Some(x) = &self.finite_ground {
            numbers.extend([x.outer_edge, x.air_side_factor]);
        }
        if let Some(x) = &self.frequency {
            positive.extend([
                x.z0,
                x.velocity_factor,
                x.phase_velocity,
                x.guided_wavelength,
                x.quarter_wave,
                x.delay,
                x.inductance,
                x.capacitance,
            ]);
            permittivity.push(x.eps_eff);
            if let Some(d) = &x.dispersion {
                numbers.extend([d.f_te, d.f_over_f_te, d.g]);
            }
        }
        if let Some(x) = &self.conductor {
            numbers.extend([
                x.surface_resistance,
                x.skin_depth,
                x.roughness_factor,
                x.dc_resistance,
                x.dc_floor_db,
            ]);
            numbers.extend(x.alpha_db);
        }
        numbers.extend(self.dielectric_db);
        positive.extend(self.wadell_60pi);
        numbers.iter().all(|x| x.is_finite())
            && positive.iter().all(|x| x.is_finite() && *x > 0.)
            && permittivity
                .iter()
                .all(|x| x.is_finite() && *x >= 1. - slack && *x <= er + slack)
    }
    pub(super) fn total_db(&self) -> Option<f64> {
        Some(self.conductor.as_ref()?.alpha_db? + self.dielectric_db?)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Solve {
    Width,
    Gap,
}
impl Solve {
    fn id(self) -> &'static str {
        match self {
            Self::Width => "width",
            Self::Gap => "gap",
        }
    }
}
#[derive(Clone, Debug)]
pub(super) struct Synthesis {
    pub solve_for: Solve,
    pub target: f64,
    /// The smallest dimension that gives the target.
    pub solution: f64,
    /// Every dimension inside the searched interval that gives the target,
    /// ascending. More than one where the impedance is not monotone.
    pub solutions: Vec<f64>,
    pub residual: f64,
    /// Halvings spent on the returned solution.
    pub iterations: u32,
    /// Present when the requested interval was narrowed to keep the
    /// thickness correction valid.
    pub searched: Option<[f64; 2]>,
}

/// Halvings of the searched interval before bisection: 2^8 = 256 intervals.
const SCAN_LEVELS: u32 = 8;
const GOLDEN: f64 = 0.618_033_988_749_894_9;

/// Geometric subdivision of `[low, high]` from products and square roots
/// only, so that another implementation reproduces the abscissae bit for bit.
fn scan_points(low: f64, high: f64) -> Vec<f64> {
    let mut points = vec![low, high];
    for _ in 0..SCAN_LEVELS {
        let mut next = Vec::with_capacity(2 * points.len() - 1);
        for pair in points.windows(2) {
            next.push(pair[0]);
            next.push((pair[0] * pair[1]).sqrt());
        }
        next.push(high);
        points = next;
    }
    points
}

/// Golden-section refinement of the single turning point of `f` inside
/// `[a, b]`; returns its abscissa and value.
fn turning_point(
    f: &impl Fn(f64) -> Result<f64>,
    mut a: f64,
    mut b: f64,
    maximum: bool,
) -> Result<(f64, f64)> {
    let value = |x: f64| f(x).map(|z| if maximum { -z } else { z });
    let mut c = b - GOLDEN * (b - a);
    let mut d = a + GOLDEN * (b - a);
    let mut fc = value(c)?;
    let mut fd = value(d)?;
    for _ in 0..40 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - GOLDEN * (b - a);
            fc = value(c)?;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + GOLDEN * (b - a);
            fd = value(d)?;
        }
    }
    let x = (a + b) / 2.;
    Ok((x, f(x)?))
}

/// Solves the width or the gap for a target quasi-static impedance (the
/// thickness-corrected value when `t > 0`). The solved field of `fixed` is
/// ignored.
///
/// The impedance is not always monotone in the solved dimension (grounded CPW
/// with a finite lateral ground has an interior minimum in the width), so the
/// searched interval is first scanned on 257 geometrically spaced points and
/// every turning point between them is refined. Each sign change of
/// `Z0 - target` is then bisected: at most 80 halvings, stop at 1e-10
/// relative, and a residual check that refuses instead of returning a value
/// that did not converge. All solutions are reported; the smallest is the one
/// returned. A target outside the scanned range is refused with that range.
pub(super) fn synthesize(
    fixed: &Input,
    solve_for: Solve,
    target: f64,
    minimum: f64,
    maximum: f64,
) -> Result<(Input, Output, Synthesis)> {
    if !within(target, 1e-3, 1e4) {
        return Err("Target impedance must be between 0.001 and 10000 ohm".into());
    }
    if !within(minimum, 1e-9, 1.) || !within(maximum, 1e-9, 1.) {
        return Err("Synthesis bounds must be between 1e-6 and 1000 mm".into());
    }
    if minimum >= maximum {
        return Err("minimum_mm must be smaller than maximum_mm".into());
    }
    let with = |x: f64| {
        let mut input = fixed.clone();
        match solve_for {
            Solve::Width => input.width = x,
            Solve::Gap => input.gap = x,
        }
        input
    };
    check(&with(minimum))?;
    // Keep 0 < W + Delta and Delta < S over the whole searched interval.
    let (mut low, mut high) = (minimum, maximum);
    let t = fixed.thickness;
    if t > 0. {
        match solve_for {
            Solve::Gap => {
                let delta = thickness_delta(fixed.width, t);
                if low <= delta {
                    low = delta * (1. + 1e-9);
                }
            }
            Solve::Width => {
                let floor = t / THICKNESS_OVER_WIDTH_LIMIT;
                if low <= floor {
                    low = floor * (1. + 1e-9);
                }
                // Delta(W) = S at W = (t / 4 pi) exp(pi S / (1.25 t) - 1).
                let ceiling = (t / (4. * PI)) * (PI * fixed.gap / (1.25 * t) - 1.).exp();
                if high >= ceiling {
                    high = ceiling * (1. - 1e-9);
                }
            }
        }
    }
    if low >= high {
        return Err("No dimension inside the synthesis bounds keeps the thickness correction valid (Delta below the gap). Use t_mm = 0, a wider gap or different bounds".into());
    }
    let searched = (low != minimum || high != maximum).then_some([low, high]);
    let quasi_static = |x: f64| evaluate(&with(x).geometry_only()).map(|o| o.z0);
    let mut curve = Vec::new();
    for x in scan_points(low, high) {
        curve.push((x, quasi_static(x)?));
    }
    let mut turning = Vec::new();
    for k in 1..curve.len() - 1 {
        let (before, here, after) = (curve[k - 1], curve[k], curve[k + 1]);
        if (here.1 - before.1) * (after.1 - here.1) < 0. {
            turning.push(turning_point(
                &quasi_static,
                before.0,
                after.0,
                here.1 > before.1,
            )?);
        }
    }
    curve.extend(turning);
    curve.sort_by(|p, q| p.0.total_cmp(&q.0));
    let tolerance = 1e-10 * target.max(1.);
    let lowest = curve.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let highest = curve.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    let unreachable = || {
        format!(
            "Target impedance is not reachable within CPW synthesis bounds: the searched {} range gives {} to {} ohm",
            solve_for.id(),
            show(lowest),
            show(highest)
        )
    };
    if target < lowest - tolerance || target > highest + tolerance {
        return Err(unreachable());
    }
    // (dimension, impedance, halvings) of every crossing, ascending.
    let mut found: Vec<(f64, f64, u32)> = Vec::new();
    let mut keep = |root: (f64, f64, u32)| {
        // A crossing met from both neighbouring intervals is one solution.
        match found.last() {
            Some(last) if (root.0 - last.0).abs() <= 1e-6 * root.0 => {}
            _ => found.push(root),
        }
    };
    for (index, &(x, z)) in curve.iter().enumerate() {
        if (z - target).abs() <= tolerance {
            keep((x, z, 0));
        }
        let Some(&(x_next, z_next)) = curve.get(index + 1) else {
            break;
        };
        if (z - target) * (z_next - target) >= 0.
            || (z - target).abs() <= tolerance
            || (z_next - target).abs() <= tolerance
        {
            continue;
        }
        let (mut left, mut right) = (x, x_next);
        let mut root = (x, z, 0);
        for count in 1..=80 {
            let middle = (left + right) / 2.;
            root = (middle, quasi_static(middle)?, count);
            if (root.1 - target).abs() <= tolerance {
                break;
            }
            if (root.1 < target) == (z_next > z) {
                left = middle;
            } else {
                right = middle;
            }
        }
        if (root.1 - target).abs() > 10. * tolerance {
            return Err(
                "CPW synthesis did not converge on the target impedance inside the bounds".into(),
            );
        }
        keep(root);
    }
    let Some(&(solution, _, iterations)) = found.first() else {
        return Err(unreachable());
    };
    let solutions: Vec<f64> = found.iter().map(|root| root.0).collect();
    let input = with(solution);
    let mut output = evaluate(&input)?;
    if solutions.len() > 1 {
        output.warnings.push(Advice {
            code: "synthesis_several_solutions",
            message: format!(
                "The impedance is not monotone in the {} over the searched range: {} values give {} ohm ({} mm). The smallest is returned; narrow the search range to select another.",
                solve_for.id(),
                solutions.len(),
                show(target),
                solutions
                    .iter()
                    .map(|x| show(x * 1e3))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            source: "this kernel",
            url: EVERYTHING_RF,
        });
    }
    let synthesis = Synthesis {
        solve_for,
        target,
        solution,
        solutions,
        residual: output.z0 - target,
        iterations,
        searched,
    };
    Ok((input, output, synthesis))
}

// ---------------------------------------------------------------------------
// Wire contract: mm, GHz, um, dB/mm.
// ---------------------------------------------------------------------------

fn number(p: &Value, key: &str) -> Option<f64> {
    p.get(key).and_then(Value::as_f64)
}
fn required(p: &Value, key: &str) -> Result<f64> {
    number(p, key).ok_or_else(|| format!("Please provide {key}"))
}
fn wire_input(p: &Value, width_mm: f64, gap_mm: f64) -> Result<Input> {
    let structure = p
        .get("structure")
        .and_then(Value::as_str)
        .and_then(Structure::parse)
        .ok_or(
            "Please provide structure: cpw (no plane underneath) or gcpw (ground plane underneath)",
        )?;
    Ok(Input {
        structure,
        width: width_mm * 1e-3,
        gap: gap_mm * 1e-3,
        height: required(p, "height_mm")? * 1e-3,
        eps_r: required(p, "eps_r")?,
        thickness: number(p, "t_mm").unwrap_or(0.) * 1e-3,
        ground_width: number(p, "ground_width_mm").map(|x| x * 1e-3),
        frequency: number(p, "freq_ghz").map(|x| x * 1e9),
        tan_delta: number(p, "tan_delta"),
        resistivity: number(p, "resistivity_ohm_m"),
        roughness: number(p, "roughness_um").unwrap_or(0.) * 1e-6,
    })
}
fn advice(rows: &[Advice]) -> Value {
    rows.iter()
        .map(|a| json!({"code":a.code,"message":a.message,"source":a.source,"url":a.url}))
        .collect()
}
fn wire_result(id: &str, i: &Input, o: &Output, mut inputs: Value) -> Value {
    let grounded = i.structure == Structure::Gcpw;
    inputs["structure"] = json!(i.structure.id());
    for key in ["t_mm", "roughness_um"] {
        if inputs.get(key).is_none() {
            inputs[key] = json!(0.);
        }
    }
    let mut moduli = json!({"k1":o.k1,"kt":o.kt,"ratio_k1":o.ratio_k1,"ratio_kt":o.ratio_kt,"filling_factor":o.filling_factor});
    moduli[if grounded { "k3" } else { "k2" }] = json!(o.k_substrate);
    moduli[if grounded { "ratio_k3" } else { "ratio_k2" }] = json!(o.ratio_substrate);
    let mut result = json!({
        "calculator":id,"status":"calculated","structure":i.structure.id(),
        "Z0_ohm":o.z0,"eps_eff":o.eps_eff,
        "impedance_basis":if o.thickness.is_some(){"thickness_corrected"}else{"zero_thickness"},
        "Z0_zero_thickness_ohm":o.z0_zero_thickness,"eps_eff_zero_thickness":o.eps_eff_zero_thickness,
        "Z0_thickness_corrected_ohm":o.z0,"eps_eff_thickness_corrected":o.eps_eff,
        "moduli":moduli,"not_evaluated":o.not_evaluated,
        "warnings":advice(&o.warnings),"notes":advice(&o.notes),
        "model":"quasi-static conformal mapping (Wen; Ghione and Naldi) with Gupta thickness and loss terms and Gevorgian dispersion",
        "constants":{"eta0_ohm":ETA0,"prefactor":"eta0 = mu0 c0 with mu0 = 4e-7 pi; the Wadell/Chemandy form uses 60 pi and reads higher by 0.0692 %"},
        "sources":[
            {"title":"everythingRF coplanar waveguide calculator (Wen 1969; Ghione and Naldi 1983, 1984, 1987; Gupta, Garg, Bahl and Bhartia 1996; Gevorgian et al. 1997; Hammerstad and Jensen 1980)","url":EVERYTHING_RF,"used_for":"conformal-mapping forms with eta0, finite ground, thickness, dispersion, loss and validity notes"},
            {"title":"Chemandy coplanar waveguide with ground calculator (Wadell, Transmission Line Design Handbook, 1991, p. 79)","url":CHEMANDY,"used_for":"grounded CPW form with prefactor 60 pi and its validity notes"},
            {"title":"Qucs technical documentation, coplanar waveguides (Gevorgian et al. 1997; Frankel et al. 1991)","url":QUCS,"used_for":"square-root form of the dispersion expression"}],
        "limitations":[
            "Quasi-static closed forms: no field solve and no validation against a manufactured stackup.",
            "Symmetric gaps, one homogeneous substrate, no solder mask and no metal lid above.",
            "The thickness correction is first order in t and assumes t well below W; the conductor-loss form assumes metal thicker than about three skin depths and is replaced by the DC-resistance bound R_dc / (2 Z0) where it reads below it.",
            "The dispersion expression is fitted for 0.1 <= W/h <= 5, 0.1 <= W/S <= 5, 1.5 <= er <= 50 and f/f_TE <= 10.",
            "The finite-ground correction is a published result for conventional CPW only; for grounded CPW it is indicative, and for wide traces close to the plane it caps the capacitance to the plane, so the impedance is not monotone in the width.",
            "Not modelled: manufacturing tolerance, radiation limit as a frequency, via-fence placement and discontinuities."],
        "inputs":inputs});
    if let Some(x) = &o.thickness {
        result["thickness"] = json!({"t_mm":i.thickness*1e3,"delta_mm":x.delta*1e3,"delta_over_gap":x.delta/i.gap,"effective_width_mm":x.effective_width*1e3,"effective_gap_mm":x.effective_gap*1e3});
    }
    if let (Some(x), Some(g)) = (&o.finite_ground, i.ground_width) {
        result["finite_ground"] = json!({"ground_width_mm":g*1e3,"outer_edge_mm":x.outer_edge*1e3,"air_side_factor":x.air_side_factor,"indicative":grounded});
    }
    if let Some(x) = &o.frequency {
        let mut section = json!({"freq_ghz":x.frequency/1e9,"eps_eff_f":x.eps_eff,"Z0_f_ohm":x.z0,"velocity_factor":x.velocity_factor,"phase_velocity_mps":x.phase_velocity,"guided_wavelength_mm":x.guided_wavelength*1e3,"quarter_wave_mm":x.quarter_wave*1e3,"delay_ps_per_mm":x.delay*1e9,"inductance_nh_per_mm":x.inductance*1e6,"capacitance_pf_per_mm":x.capacitance*1e9});
        if let Some(d) = &x.dispersion {
            section["f_te_ghz"] = json!(d.f_te / 1e9);
            section["f_over_f_te"] = json!(d.f_over_f_te);
            section["dispersion_g"] = json!(d.g);
            section["dispersion_in_validity_box"] = json!(d.in_validity_box);
        }
        result["frequency"] = section;
    }
    if o.conductor.is_some() || o.dielectric_db.is_some() {
        let mut section = json!({});
        if let Some(x) = &o.conductor {
            section["surface_resistance_ohm_sq"] = json!(x.surface_resistance);
            section["skin_depth_um"] = json!(x.skin_depth * 1e6);
            section["roughness_factor"] = json!(x.roughness_factor);
            section["dc_resistance_ohm_per_m"] = json!(x.dc_resistance);
            section["conductor_dc_floor_db_per_mm"] = json!(x.dc_floor_db * 1e-3);
            section["conductor_floored"] = json!(x.floored);
            if let Some(alpha) = x.alpha_db {
                section["conductor_db_per_mm"] = json!(alpha * 1e-3);
            }
        }
        if let Some(alpha) = o.dielectric_db {
            section["dielectric_db_per_mm"] = json!(alpha * 1e-3);
        }
        if let Some(total) = o.total_db() {
            section["total_db_per_mm"] = json!(total * 1e-3);
        }
        result["loss"] = section;
    }
    if let Some(z) = o.wadell_60pi {
        result["comparisons"] = json!({"wadell_60pi_zero_thickness_ohm":z});
    }
    result
}

/// `p` holds validated wire parameters with defaults applied; ranges and
/// cross-input rules are checked again here because the explicit text grammar
/// calls this without the catalog validator.
pub(super) fn calculate(id: &str, p: &Value) -> Result<Value> {
    if !p.is_object() {
        return Err("Calculator parameters must be an object".into());
    }
    match id {
        ANALYSIS => {
            let input = wire_input(p, required(p, "width_mm")?, required(p, "gap_mm")?)?;
            let output = evaluate(&input)?;
            Ok(wire_result(id, &input, &output, p.clone()))
        }
        SYNTHESIS => {
            let (solve_for, solved, fixed) = match p.get("solve_for").and_then(Value::as_str) {
                None | Some("width") => (Solve::Width, "width_mm", "gap_mm"),
                Some("gap") => (Solve::Gap, "gap_mm", "width_mm"),
                Some(_) => return Err("solve_for must be width or gap".into()),
            };
            if p.get(solved).is_some() {
                return Err(format!("Omit {solved}; it is the dimension being solved"));
            }
            let fixed_mm = number(p, fixed).ok_or_else(|| {
                format!("Please provide {fixed} for {} synthesis", solve_for.id())
            })?;
            let minimum_mm = number(p, "minimum_mm").unwrap_or(0.001);
            let maximum_mm = number(p, "maximum_mm").unwrap_or(100.);
            // The solved field is a placeholder that `synthesize` replaces.
            let input = wire_input(p, fixed_mm, fixed_mm)?;
            let (input, output, found) = synthesize(
                &input,
                solve_for,
                required(p, "target_ohm")?,
                minimum_mm * 1e-3,
                maximum_mm * 1e-3,
            )?;
            let mut inputs = p.clone();
            inputs[solved] = json!(found.solution * 1e3);
            inputs["solve_for"] = json!(solve_for.id());
            let mut result = wire_result(id, &input, &output, inputs);
            let mut block = json!({"solve_for":found.solve_for.id(),"target_ohm":found.target,"solution_mm":found.solution*1e3,"solutions_mm":found.solutions.iter().map(|x| x * 1e3).collect::<Vec<_>>(),"residual_ohm":found.residual,"iterations":found.iterations,"bounds_mm":[minimum_mm,maximum_mm]});
            if let Some([low, high]) = found.searched {
                // A side that was not narrowed keeps the submitted number.
                block["searched_bounds_mm"] = json!([
                    if low == minimum_mm * 1e-3 {
                        minimum_mm
                    } else {
                        low * 1e3
                    },
                    if high == maximum_mm * 1e-3 {
                        maximum_mm
                    } else {
                        high * 1e3
                    }
                ]);
            }
            result["synthesis"] = block;
            Ok(result)
        }
        _ => Err("Unknown coplanar calculator".into()),
    }
}

// ---------------------------------------------------------------------------
// Catalog entries. The packaged catalog is generated from the Python
// calculator signatures; these two ids have no Python implementation, so the
// runtime owns their definitions and merges them when the catalog is opened.
// ---------------------------------------------------------------------------

fn length(title: &str) -> Value {
    json!({"type":"number","title":title,"unit":"mm","minimum":1e-6,"maximum":1000})
}
fn properties(synthesis: bool) -> (Vec<&'static str>, Value) {
    let mut order = vec![
        "structure",
        "width_mm",
        "gap_mm",
        "height_mm",
        "eps_r",
        "t_mm",
        "ground_width_mm",
        "freq_ghz",
        "tan_delta",
        "resistivity_ohm_m",
        "roughness_um",
    ];
    let mut properties = json!({
        "structure":{"type":"string","title":"Structure: cpw has no plane underneath, gcpw has a ground plane underneath","enum":["cpw","gcpw"]},
        "width_mm":length("Trace width W"),
        "gap_mm":length("Gap S between the trace and each coplanar ground"),
        "height_mm":length("Substrate height h"),
        "eps_r":{"type":"number","title":"Relative permittivity","minimum":1,"maximum":1000},
        "t_mm":{"type":"number","title":"Metal thickness t (0 = ideal zero-thickness metal)","unit":"mm","minimum":0,"maximum":10,"default":0},
        "ground_width_mm":length("Lateral ground width Wg (omit for infinitely wide grounds)"),
        "freq_ghz":{"type":"number","title":"Frequency (omit for geometry-only results)","unit":"GHz","exclusiveMinimum":0,"maximum":3000},
        "tan_delta":{"type":"number","title":"Dielectric loss tangent (needs a frequency)","minimum":0,"maximum":10},
        "resistivity_ohm_m":{"type":"number","title":"Conductor resistivity (needs a frequency and t above 0)","unit":"ohm m","exclusiveMinimum":0,"maximum":1e-3},
        "roughness_um":{"type":"number","title":"RMS surface roughness (needs a resistivity)","unit":"µm","minimum":0,"maximum":100,"default":0}});
    if synthesis {
        order.extend(["target_ohm", "solve_for", "minimum_mm", "maximum_mm"]);
        properties["target_ohm"] = json!({"type":"number","title":"Target impedance","unit":"ohm","minimum":0.001,"maximum":10000});
        properties["solve_for"] = json!({"type":"string","title":"Dimension to solve","enum":["width","gap"],"default":"width"});
        properties["minimum_mm"] = length("Minimum synthesis dimension");
        properties["minimum_mm"]["default"] = json!(0.001);
        properties["maximum_mm"] = length("Maximum synthesis dimension");
        properties["maximum_mm"]["default"] = json!(100);
    }
    (order, properties)
}
/// `(definition, argument order)` for the two runtime-owned ids.
pub(super) fn definitions() -> Vec<(Value, Value)> {
    let (analysis_order, analysis) = properties(false);
    let (synthesis_order, synthesis) = properties(true);
    vec![
        (
            json!({"id":ANALYSIS,"title":"Coplanar Waveguide",
                "description":"Coplanar waveguide with (gcpw) or without (cpw) a ground plane underneath: impedance and effective permittivity at zero thickness and with metal thickness, optional finite lateral grounds, dispersion, wavelength, delay and conductor/dielectric loss. Quasi-static closed forms with stated validity warnings; not a field solve.",
                "parameters":{"type":"object","properties":analysis,"required":["structure","width_mm","gap_mm","height_mm","eps_r"],"additionalProperties":false},
                "example":{"structure":"gcpw","width_mm":1,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"t_mm":0.03479,"freq_ghz":5,"tan_delta":0.02,"resistivity_ohm_m":1.72e-8,"roughness_um":0.4}}),
            json!(analysis_order),
        ),
        (
            json!({"id":SYNTHESIS,"title":"Coplanar Waveguide Synthesis",
                "description":"Solve the trace width or the gap of a coplanar waveguide (cpw or gcpw) for a target quasi-static impedance, including metal thickness when t_mm is above 0. Supply only the fixed dimension. Unreachable targets are refused, never clipped; where the impedance is not monotone every solution in the bounds is listed and the smallest is returned.",
                "parameters":{"type":"object","properties":synthesis,"required":["structure","height_mm","eps_r","target_ohm"],"additionalProperties":false},
                "example":{"structure":"gcpw","target_ohm":50,"gap_mm":0.3,"height_mm":0.508,"eps_r":3.48,"t_mm":0.03479,"solve_for":"width"}}),
            json!(synthesis_order),
        ),
    ]
}
