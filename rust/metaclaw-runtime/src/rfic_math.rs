//! WEB-040 (RFIC Studio merge packages L4 and L5): stateless analytical RFIC
//! arithmetic served by the runtime, so the browser no longer owns RF math.
//!
//! Seven route families under [`PREFIX`], each a POST with an `operation`:
//!
//! * `array` — transmitter array analytics: isotropic array factor, the
//!   closed-form two-slot cavity-model patch element, pattern integral,
//!   pattern cuts, the u-v power map, beam summary, 1-bit best states, the
//!   Hammerstad patch resonance and the RF chain power budget.
//! * `equations` — the Data Display vector expression interpreter. It
//!   projects retained samples only; it never interpolates or simulates.
//! * `evidence` — WEB-075: RF arithmetic of the HFSS result-evidence reader
//!   (one-port Touchstone and native S11 CSV parsing, wrapped phase
//!   difference) and the Gauss-Legendre nodes of the radiation-efficiency
//!   check; see [`evidence`].
//! * `filter` — WEB-075: ideal lumped-element insertion-loss filter
//!   synthesis (Pozar sections 8.3-8.4: prototype values, the transformed
//!   ladder and the ideal response), served from
//!   `metaclaw_rfdesign::lumped_filter`; see [`filter`].
//! * `flexible` — WEB-075: flexible-antenna arithmetic (bend curvature and
//!   bent-strip geometry, sweep grid, |S11| in dB, sweep summary with
//!   bracketed reactance zeros, current magnitudes); see [`flexible`].
//! * `linecalc` — closed-form microstrip (Hammerstad-Jensen with
//!   Kirschning-Jansen dispersion), stripline (Cohn) and CPW (Wen/Ghione).
//! * `smith` — lossless matching (Pozar sections 5.1-5.2) and Smith-chart
//!   circle geometry.
//!
//! These are closed-form estimates. No route runs an EM or circuit solve, and
//! no reply is physical RF qualification. Formulas, validation order and error
//! text are ported from the site TypeScript (`lib/rfic-transmitter.ts`,
//! `lib/rfic-ads/display/equations.ts`, `lib/rfic-ads/tools/linecalc.ts`,
//! `lib/rfic-ads/tools/smith.ts`, `lib/rfic-ads/tools/filters.ts`,
//! `lib/result-evidence.ts`, `lib/radiation-efficiency.ts` and the
//! `lib/flexible-antenna*.ts` files); the unit tests pin the TypeScript values.
//!
//! The module has no state and needs no owner namespace. It is wired by
//! `pub mod rfic_math;` in `lib.rs` and one dispatch line in the studio API
//! router, beside the closed-form analytical routes and under normal pairing.
use serde_json::{Value, json};
use std::f64::consts::PI;

pub mod evidence;
pub mod filter;
pub mod flexible;
mod js;
#[cfg(test)]
mod parity_table;

pub const PREFIX: &str = "/api/rfic-math/v1/";
pub const SCHEMA: &str = "metahz.rfic-math/1";
pub type Result<T> = std::result::Result<T, String>;

/// `tail` is the path after [`PREFIX`]; `body` is the parsed request document.
pub fn dispatch(tail: &str, post: bool, body: Value) -> Result<Value> {
    let (family, result) = match (tail, post) {
        ("capabilities", false) => return Ok(capabilities()),
        ("array", true) => ("array", array::handle(&body)?),
        ("equations", true) => ("equations", equations::handle(&body)?),
        ("evidence", true) => ("evidence", evidence::handle(&body)?),
        ("filter", true) => ("filter", filter::handle(&body)?),
        ("flexible", true) => ("flexible", flexible::handle(&body)?),
        ("linecalc", true) => ("linecalc", linecalc::handle(&body)?),
        ("smith", true) => ("smith", smith::handle(&body)?),
        _ => return Err("Unsupported RFIC math route or method".into()),
    };
    Ok(json!({
        "schema": SCHEMA,
        "family": family,
        "operation": body.get("operation").and_then(Value::as_str).unwrap_or("evaluate"),
        "result": result,
        "physical_rf_qualified": false,
    }))
}

pub fn capabilities() -> Value {
    json!({
        "schema": SCHEMA,
        "physical_rf_qualified": false,
        "families": {
            "array": array::OPERATIONS,
            "equations": ["evaluate"],
            "evidence": evidence::OPERATIONS,
            "filter": filter::OPERATIONS,
            "flexible": flexible::OPERATIONS,
            "linecalc": linecalc::OPERATIONS,
            "smith": smith::OPERATIONS,
        },
    })
}

/* ───────────────────────── shared request helpers ───────────────────────── */

fn operation(body: &Value) -> Result<&str> {
    body.get("operation")
        .and_then(Value::as_str)
        .ok_or_else(|| "Request needs an operation name.".to_string())
}
/// A missing or non-numeric field reads as NaN, so the finite/positive checks
/// reject it with the same message the TypeScript reported for `undefined`.
fn num(v: &Value, key: &str) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(f64::NAN)
}
/// Optional numeric field: absent or null is `None`; any other non-number is NaN.
fn opt_num(v: &Value, key: &str) -> Option<f64> {
    match v.get(key) {
        None | Some(Value::Null) => None,
        Some(x) => Some(x.as_f64().unwrap_or(f64::NAN)),
    }
}
fn input(body: &Value, what: &str) -> Result<Value> {
    match body.get("input") {
        Some(v @ Value::Object(_)) => Ok(v.clone()),
        _ => Err(format!("{what} input must be an object.")),
    }
}
/// Non-finite numbers have no JSON form; they are returned as null.
fn jnum(x: f64) -> Value {
    if x.is_finite() { json!(x) } else { Value::Null }
}
/// `Math.max` semantics: NaN in either argument yields NaN.
fn js_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}
fn pair(v: &Value, what: &str) -> Result<[f64; 2]> {
    match v.as_array().map(Vec::as_slice) {
        Some([a, b]) => match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) if a.is_finite() && b.is_finite() => Ok([a, b]),
            _ => Err(format!("{what} must hold two finite numbers.")),
        },
        _ => Err(format!("{what} must hold two finite numbers.")),
    }
}

/* ───────────────────────── LineCalc ───────────────────────── */

pub mod linecalc {
    //! SI-unit closed-form transmission-line estimates; never an EM solve.
    use super::*;
    pub const C0: f64 = 299_792_458.0;
    pub const OPERATIONS: [&str; 7] = [
        "analyze_microstrip",
        "synthesize_microstrip",
        "analyze_stripline",
        "synthesize_stripline",
        "analyze_cpw",
        "synthesize_cpw",
        "elliptic_k",
    ];

    fn positive(values: &[(&str, f64)]) -> Result<()> {
        for (name, value) in values {
            if !value.is_finite() || *value <= 0.0 {
                return Err(format!("{name} must be finite and positive."));
            }
        }
        Ok(())
    }
    fn nonnegative(values: &[(&str, f64)]) -> Result<()> {
        for (name, value) in values {
            if !value.is_finite() || *value < 0.0 {
                return Err(format!("{name} must be finite and non-negative."));
            }
        }
        Ok(())
    }
    fn warnings(w: f64, h: f64, er: f64) -> Vec<String> {
        let mut result = Vec::new();
        if !(0.05..=20.0).contains(&(w / h)) {
            result.push("Outside the recommended width/height range 0.05 to 20.".to_string());
        }
        if !(1.0..=128.0).contains(&er) {
            result
                .push("Outside the recommended relative permittivity range 1 to 128.".to_string());
        }
        result
    }
    /// Hammerstad & Jensen, "Accurate Models for Microstrip Computer-Aided
    /// Design", IEEE MTT-S 1980, static effective permittivity.
    fn hj(u: f64, er: f64) -> f64 {
        let a = 1.0
            + ((u.powf(4.0) + (u / 52.0).powf(2.0)) / (u.powf(4.0) + 0.432)).ln() / 49.0
            + (1.0 + (u / 18.1).powf(3.0)).ln() / 18.7;
        let b = 0.564 * js_max(f64::EPSILON, (er - 0.9) / (er + 3.0)).powf(0.053);
        (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 10.0 / u).powf(-a * b)
    }
    fn air_z(u: f64) -> f64 {
        let f = 6.0 + (2.0 * PI - 6.0) * (-((30.666 / u).powf(0.7528))).exp();
        376.730313668 / (2.0 * PI) * (f / u + (1.0 + (2.0 / u).powf(2.0)).sqrt()).ln()
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct MicrostripAnalysis {
        pub z0: f64,
        pub eeff: f64,
        pub lambda_g: f64,
        pub alpha_d_db_per_m: f64,
        pub warnings: Vec<String>,
    }
    /// Hammerstad-Jensen static impedance and thickness correction, with
    /// Kirschning-Jansen (Electronics Letters 1982) dispersive effective
    /// permittivity. Impedance stays the H-J quasi-static estimate.
    pub fn analyze_microstrip(
        w: f64,
        h: f64,
        t: f64,
        er: f64,
        tan_d: f64,
        f: f64,
    ) -> Result<MicrostripAnalysis> {
        positive(&[("W", w), ("H", h), ("Er", er), ("F", f)])?;
        nonnegative(&[("T", t), ("TanD", tan_d)])?;
        let u = w / h;
        let tt = t / h;
        let du1 = if tt == 0.0 {
            0.0
        } else {
            tt / PI
                * (1.0 + 4.0 * std::f64::consts::E * (6.517 * u).sqrt().tanh().powf(2.0) / tt).ln()
        };
        let dur = du1 * (1.0 + 1.0 / js_max(0.0, er - 1.0).sqrt().cosh()) / 2.0;
        let ee = hj(u + dur, er) * (air_z(u + du1) / air_z(u + dur)).powf(2.0);
        let fn_ = f * h * 1e-6; // GHz * mm in the published Kirschning-Jansen coefficients.
        let p1 = 0.27488 + (0.6315 + 0.525 / (1.0 + 0.0157 * fn_).powf(20.0)) * u
            - 0.065683 * (-8.7513 * u).exp();
        let p2 = 0.33622 * (1.0 - (-0.03442 * er).exp());
        let p3 = 0.0363 * (-4.6 * u).exp() * (1.0 - (-((fn_ / 38.7).powf(4.97))).exp());
        let p4 = 1.0 + 2.751 * (1.0 - (-((er / 15.916).powf(8.0))).exp());
        let dispersion = p1 * p2 * ((0.1844 + p3) * fn_).powf(p4);
        let eeff = er - (er - ee) / (1.0 + dispersion);
        let lambda0 = C0 / f;
        // H-J dielectric attenuation in dB/m; its Er = 1 removable limit is zero.
        let alpha = if er == 1.0 {
            0.0
        } else {
            27.3 * er * (eeff - 1.0) * tan_d / (eeff.sqrt() * (er - 1.0) * lambda0)
        };
        Ok(MicrostripAnalysis {
            z0: air_z(u + dur) / hj(u + dur, er).sqrt(),
            eeff,
            lambda_g: lambda0 / eeff.sqrt(),
            alpha_d_db_per_m: alpha,
            warnings: warnings(w, h, er),
        })
    }
    /// Monotone width synthesis by bounded bisection (1e-10 relative width).
    fn width_for(
        target: f64,
        mut lo: f64,
        mut hi: f64,
        analyze: impl Fn(f64) -> Result<f64>,
    ) -> Result<f64> {
        positive(&[("Z0", target)])?;
        if target > analyze(lo)? || target < analyze(hi)? {
            return Err("Requested impedance is outside the synthesis width range.".into());
        }
        let mut i = 0;
        while i < 120 && (hi - lo) / ((hi + lo) / 2.0) > 1e-10 {
            let mid = (lo + hi) / 2.0;
            if analyze(mid)? > target {
                lo = mid;
            } else {
                hi = mid;
            }
            i += 1;
        }
        Ok((lo + hi) / 2.0)
    }
    #[derive(Clone, Debug, PartialEq)]
    pub struct Synthesis {
        pub w: f64,
        pub l: f64,
        pub warnings: Vec<String>,
    }
    /// Width bisection on H-J impedance; L = E/360 * guided wavelength.
    pub fn synthesize_microstrip(
        z0: f64,
        e: f64,
        h: f64,
        t: f64,
        er: f64,
        f: f64,
    ) -> Result<Synthesis> {
        positive(&[("H", h), ("F", f)])?;
        nonnegative(&[("E", e)])?;
        let w = width_for(z0, 1e-3 * h, 100.0 * h, |w| {
            Ok(analyze_microstrip(w, h, t, er, 0.0, f)?.z0)
        })?;
        let result = analyze_microstrip(w, h, t, er, 0.0, f)?;
        Ok(Synthesis {
            w,
            l: e / 360.0 * result.lambda_g,
            warnings: result.warnings,
        })
    }
    /// Complete elliptic integral K(k) by Gauss's arithmetic-geometric mean.
    pub fn elliptic_k(k: f64) -> Result<f64> {
        if !k.is_finite() || !(0.0..=1.0).contains(&k) {
            return Err("Elliptic modulus must be between zero and one.".into());
        }
        if k == 1.0 {
            return Ok(f64::INFINITY);
        }
        let mut a = 1.0_f64;
        let mut b = (1.0 - k * k).sqrt();
        let mut i = 0;
        while i < 80 && (a - b).abs() > 1e-15 * a {
            let next = (a + b) / 2.0;
            b = (a * b).sqrt();
            a = next;
            i += 1;
        }
        Ok(PI / (2.0 * a))
    }
    #[derive(Clone, Debug, PartialEq)]
    pub struct LineAnalysis {
        pub z0: f64,
        pub eeff: f64,
        pub warnings: Vec<String>,
    }
    /// Cohn's centred homogeneous stripline, K(k')/K(k), with the
    /// finite-thickness effective width (IRE Trans. MTT 1955). B is the total
    /// ground spacing.
    pub fn analyze_stripline(w: f64, b: f64, t: f64, er: f64) -> Result<LineAnalysis> {
        positive(&[("W", w), ("B", b), ("Er", er)])?;
        nonnegative(&[("T", t)])?;
        if t >= b {
            return Err("Strip thickness must be below ground spacing.".into());
        }
        let effective_width = w + if t == 0.0 {
            0.0
        } else {
            t / PI * (1.0 + (4.0 * PI * w / t).ln())
        };
        if effective_width <= 0.0 {
            return Err("Thickness correction is outside its valid width range.".into());
        }
        let k = (PI * effective_width / (2.0 * (b - t))).tanh();
        let z0 = 30.0 * PI / er.sqrt() * elliptic_k((1.0 - k * k).sqrt())? / elliptic_k(k)?;
        Ok(LineAnalysis {
            z0,
            eeff: er,
            warnings: warnings(w, b, er),
        })
    }
    /// Inversion of the Cohn expression; homogeneous TEM velocity c/sqrt(Er).
    pub fn synthesize_stripline(
        z0: f64,
        b: f64,
        t: f64,
        er: f64,
        e: Option<f64>,
        f: Option<f64>,
    ) -> Result<Synthesis> {
        positive(&[("B", b)])?;
        let w = width_for(z0, js_max(1e-3 * b, t), 20.0 * b, |w| {
            Ok(analyze_stripline(w, b, t, er)?.z0)
        })?;
        let result = analyze_stripline(w, b, t, er)?;
        if let Some(e) = e {
            nonnegative(&[("E", e)])?;
        }
        if let Some(f) = f {
            positive(&[("F", f)])?;
        }
        Ok(Synthesis {
            w,
            l: e.unwrap_or(0.0) / 360.0 * C0 / (f.unwrap_or(1.0) * er.sqrt()),
            warnings: result.warnings,
        })
    }
    /// Wen/Ghione unbacked CPW finite-substrate conformal mapping:
    /// Z0 = 30 pi K(k') / [sqrt(eeff) K(k)] (Wen, IEEE MTT 1969; Ghione and
    /// Naldi, IEEE MTT 1987). Zero conductor thickness; no lower ground.
    pub fn analyze_cpw(w: f64, s: f64, h: f64, er: f64) -> Result<LineAnalysis> {
        positive(&[("W", w), ("S", s), ("H", h), ("Er", er)])?;
        let k = w / (w + 2.0 * s);
        let a = PI * w / (4.0 * h);
        let b = PI * (w + 2.0 * s) / (4.0 * h);
        let k1 = if b > 350.0 {
            (a - b).exp() * (1.0 - (-2.0 * a).exp()) / (1.0 - (-2.0 * b).exp())
        } else {
            a.sinh() / b.sinh()
        };
        let ratio = elliptic_k((1.0 - k * k).sqrt())? / elliptic_k(k)?;
        let eeff =
            1.0 + (er - 1.0) / 2.0 * ratio * elliptic_k(k1)? / elliptic_k((1.0 - k1 * k1).sqrt())?;
        Ok(LineAnalysis {
            z0: 30.0 * PI / eeff.sqrt() * ratio,
            eeff,
            warnings: warnings(w, h, er),
        })
    }
    /// Inversion of the Wen/Ghione expression at fixed gap S.
    pub fn synthesize_cpw(
        z0: f64,
        s: f64,
        h: f64,
        er: f64,
        e: Option<f64>,
        f: Option<f64>,
    ) -> Result<Synthesis> {
        positive(&[("H", h)])?;
        let w = width_for(
            z0,
            1e-3 * h,
            100.0 * h,
            |w| Ok(analyze_cpw(w, s, h, er)?.z0),
        )?;
        let result = analyze_cpw(w, s, h, er)?;
        if let Some(e) = e {
            nonnegative(&[("E", e)])?;
        }
        if let Some(f) = f {
            positive(&[("F", f)])?;
        }
        Ok(Synthesis {
            w,
            l: e.unwrap_or(0.0) / 360.0 * C0 / (f.unwrap_or(1.0) * result.eeff.sqrt()),
            warnings: result.warnings,
        })
    }

    fn synthesis_json(s: Synthesis) -> Value {
        json!({"W": jnum(s.w), "L": jnum(s.l), "warnings": s.warnings})
    }
    fn line_json(r: LineAnalysis) -> Value {
        json!({"Z0": jnum(r.z0), "Eeff": jnum(r.eeff), "warnings": r.warnings})
    }
    pub fn handle(body: &Value) -> Result<Value> {
        let op = operation(body)?;
        let i = input(body, "LineCalc")?;
        Ok(match op {
            "analyze_microstrip" => {
                let r = analyze_microstrip(
                    num(&i, "W"),
                    num(&i, "H"),
                    num(&i, "T"),
                    num(&i, "Er"),
                    num(&i, "TanD"),
                    num(&i, "F"),
                )?;
                json!({"Z0": jnum(r.z0), "Eeff": jnum(r.eeff), "lambda_g": jnum(r.lambda_g),
                    "alpha_d_dB_per_m": jnum(r.alpha_d_db_per_m), "warnings": r.warnings})
            }
            "synthesize_microstrip" => synthesis_json(synthesize_microstrip(
                num(&i, "Z0"),
                num(&i, "E"),
                num(&i, "H"),
                num(&i, "T"),
                num(&i, "Er"),
                num(&i, "F"),
            )?),
            "analyze_stripline" => line_json(analyze_stripline(
                num(&i, "W"),
                num(&i, "B"),
                num(&i, "T"),
                num(&i, "Er"),
            )?),
            "synthesize_stripline" => synthesis_json(synthesize_stripline(
                num(&i, "Z0"),
                num(&i, "B"),
                num(&i, "T"),
                num(&i, "Er"),
                opt_num(&i, "E"),
                opt_num(&i, "F"),
            )?),
            "analyze_cpw" => line_json(analyze_cpw(
                num(&i, "W"),
                num(&i, "S"),
                num(&i, "H"),
                num(&i, "Er"),
            )?),
            "synthesize_cpw" => synthesis_json(synthesize_cpw(
                num(&i, "Z0"),
                num(&i, "S"),
                num(&i, "H"),
                num(&i, "Er"),
                opt_num(&i, "E"),
                opt_num(&i, "F"),
            )?),
            "elliptic_k" => {
                let k = elliptic_k(num(&i, "k"))?;
                json!({"K": jnum(k), "infinite": k.is_infinite()})
            }
            _ => return Err("Unknown LineCalc operation.".into()),
        })
    }
}

/* ───────────────────────── Smith chart and matching ───────────────────────── */

pub mod smith {
    //! Lossless closed-form matching (Pozar, Microwave Engineering, 4th ed.,
    //! sections 5.1-5.2) and Smith-chart circle geometry.
    use super::*;
    pub const OPERATIONS: [&str; 6] = [
        "gamma_from_z",
        "z_from_gamma",
        "l_section",
        "single_stub",
        "resistance_circle",
        "reactance_circle",
    ];

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct C {
        pub re: f64,
        pub im: f64,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Element {
        pub series: bool,
        pub inductor: bool,
        pub value: f64,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Stub {
        pub d_wavelengths: f64,
        pub l_wavelengths: f64,
    }
    fn validate(z: C, z0: f64, f: Option<f64>) -> Result<()> {
        if !z.re.is_finite() || !z.im.is_finite() || z.re <= 0.0 {
            return Err("Load resistance must be positive and load reactance finite.".into());
        }
        if !z0.is_finite() || z0 <= 0.0 || f.is_some_and(|f| !f.is_finite() || f <= 0.0) {
            return Err("Reference impedance and frequency must be finite and positive.".into());
        }
        Ok(())
    }
    fn div(a: C, b: C) -> Result<C> {
        let den = b.re * b.re + b.im * b.im;
        if den == 0.0 {
            return Err("Impedance transformation has a pole.".into());
        }
        Ok(C {
            re: (a.re * b.re + a.im * b.im) / den,
            im: (a.im * b.re - a.re * b.im) / den,
        })
    }
    /// Gamma = (Z - Z0) / (Z + Z0) with a real positive reference.
    pub fn gamma_from_z(z: C, z0: f64) -> Result<C> {
        if !z.re.is_finite() || !z.im.is_finite() || !z0.is_finite() || z0 <= 0.0 {
            return Err("Finite impedance and positive Z0 are required.".into());
        }
        div(
            C {
                re: z.re - z0,
                im: z.im,
            },
            C {
                re: z.re + z0,
                im: z.im,
            },
        )
    }
    /// Z = Z0 (1 + Gamma) / (1 - Gamma); the pole is refused explicitly.
    pub fn z_from_gamma(g: C, z0: f64) -> Result<C> {
        if !g.re.is_finite() || !g.im.is_finite() || !z0.is_finite() || z0 <= 0.0 {
            return Err("Finite reflection coefficient and positive Z0 are required.".into());
        }
        let z = div(
            C {
                re: 1.0 + g.re,
                im: g.im,
            },
            C {
                re: 1.0 - g.re,
                im: -g.im,
            },
        )?;
        Ok(C {
            re: z.re * z0,
            im: z.im * z0,
        })
    }
    fn part(value: f64, series: bool, omega: f64) -> Option<Element> {
        if value.abs() < 1e-15 {
            return None;
        }
        let inductor = if series { value > 0.0 } else { value < 0.0 };
        let value = match (series, inductor) {
            (true, true) => value / omega,
            (true, false) => -1.0 / (omega * value),
            (false, true) => -1.0 / (omega * value),
            (false, false) => value / omega,
        };
        Some(Element {
            series,
            inductor,
            value,
        })
    }
    /// Pozar 5.1: exact real-part solution; elements ordered source to load.
    /// R < Z0 puts the shunt element at the source, otherwise at the load.
    pub fn l_section(zl: C, z0: f64, f: f64) -> Result<Vec<Vec<Element>>> {
        validate(zl, z0, Some(f))?;
        let omega = 2.0 * PI * f;
        if zl.re == z0 && zl.im == 0.0 {
            return Ok(vec![vec![]]);
        }
        let mut solutions: Vec<Vec<Element>> = Vec::new();
        for sign in [1.0, -1.0] {
            let entries = if zl.re < z0 {
                let q = sign * js_max(0.0, zl.re * (z0 - zl.re)).sqrt();
                [
                    part(q / (zl.re * z0), false, omega),
                    part(q - zl.im, true, omega),
                ]
            } else {
                let norm = zl.re * zl.re + zl.im * zl.im;
                let g = zl.re / norm;
                let q = sign * js_max(0.0, g / z0 - g * g).sqrt();
                [
                    part(q * z0 / g, true, omega),
                    part(q + zl.im / norm, false, omega),
                ]
            };
            let result: Vec<Element> = entries.into_iter().flatten().collect();
            if !solutions.contains(&result) {
                solutions.push(result);
            }
        }
        Ok(solutions)
    }
    /// JavaScript `%` (truncated remainder) folded into [0, 0.5).
    fn modulo_half(value: f64) -> f64 {
        ((value % 0.5) + 0.5) % 0.5
    }
    /// Pozar 5.2: solve Re{y(d)} = 1, cancel Im{y(d)} with an open or short
    /// shunt stub. Lengths are in wavelengths.
    pub fn single_stub(zl: C, z0: f64, f: f64, open: bool) -> Result<Vec<Stub>> {
        validate(zl, z0, Some(f))?;
        let den = zl.re * zl.re + zl.im * zl.im;
        let g = z0 * zl.re / den;
        let b = -z0 * zl.im / den;
        let a = g * g + b * b - g;
        let c = 1.0 - g;
        let roots = if a.abs() < 1e-14 {
            if b.abs() < 1e-14 {
                [0.0, f64::INFINITY]
            } else {
                [c / (2.0 * b), f64::INFINITY]
            }
        } else {
            let disc = js_max(0.0, b * b - a * c);
            [(b + disc.sqrt()) / a, (b - disc.sqrt()) / a]
        };
        roots
            .iter()
            .map(|&t| -> Result<Stub> {
                let d = if t.is_finite() {
                    modulo_half(t.atan() / (2.0 * PI))
                } else {
                    0.25
                };
                // Admittance through sin/cos avoids tan poles at quarter wavelengths.
                let theta = d * 2.0 * PI;
                let (sn, cs) = theta.sin_cos();
                let y = div(
                    C {
                        re: g * cs,
                        im: b * cs + sn,
                    },
                    C {
                        re: cs - b * sn,
                        im: g * sn,
                    },
                )?;
                let angle = if open {
                    (-y.im).atan()
                } else {
                    1.0_f64.atan2(y.im)
                };
                Ok(Stub {
                    d_wavelengths: d,
                    l_wavelengths: modulo_half(angle / (2.0 * PI)),
                })
            })
            .collect()
    }
    /// Constant normalized resistance circle on the Gamma plane: (cx, cy, r).
    pub fn resistance_circle(r: f64) -> Result<[f64; 3]> {
        if !r.is_finite() || r < 0.0 {
            return Err("Normalized resistance must be finite and non-negative.".into());
        }
        Ok([r / (1.0 + r), 0.0, 1.0 / (1.0 + r)])
    }
    /// Constant normalized reactance circle; x = 0 is the real-axis line.
    pub fn reactance_circle(x: f64) -> Result<[f64; 3]> {
        if !x.is_finite() || x == 0.0 {
            return Err("Normalized reactance must be finite and nonzero.".into());
        }
        Ok([1.0, 1.0 / x, (1.0 / x).abs()])
    }

    fn complex(i: &Value, key: &str) -> C {
        let v = i.get(key).unwrap_or(&Value::Null);
        C {
            re: num(v, "re"),
            im: num(v, "im"),
        }
    }
    /// The TypeScript reference defaults Z0 to 50 ohm only when omitted.
    fn reference(i: &Value) -> f64 {
        if i.get("Z0").is_none() {
            50.0
        } else {
            num(i, "Z0")
        }
    }
    fn c_json(c: C) -> Value {
        json!({"re": jnum(c.re), "im": jnum(c.im)})
    }
    fn circle_json([cx, cy, r]: [f64; 3]) -> Value {
        json!({"cx": jnum(cx), "cy": jnum(cy), "r": jnum(r)})
    }
    pub fn handle(body: &Value) -> Result<Value> {
        let op = operation(body)?;
        let i = input(body, "Smith")?;
        Ok(match op {
            "gamma_from_z" => c_json(gamma_from_z(complex(&i, "z"), reference(&i))?),
            "z_from_gamma" => c_json(z_from_gamma(complex(&i, "gamma"), reference(&i))?),
            "l_section" => {
                let solutions = l_section(complex(&i, "ZL"), num(&i, "Z0"), num(&i, "f"))?;
                Value::Array(
                    solutions
                        .into_iter()
                        .map(|s| {
                            Value::Array(
                                s.into_iter()
                                    .map(|e| {
                                        let position = if e.series { "series" } else { "shunt" };
                                        let kind = if e.inductor { "inductor" } else { "capacitor" };
                                        json!({"position": position, "kind": kind, "value": jnum(e.value)})
                                    })
                                    .collect(),
                            )
                        })
                        .collect(),
                )
            }
            "single_stub" => {
                let open = match i.get("stub").and_then(Value::as_str) {
                    Some("open") => true,
                    Some("short") => false,
                    _ => return Err("Stub termination must be 'open' or 'short'.".into()),
                };
                let stubs = single_stub(complex(&i, "ZL"), num(&i, "Z0"), num(&i, "f"), open)?;
                Value::Array(
                    stubs
                        .into_iter()
                        .map(|s| json!({"d_wavelengths": jnum(s.d_wavelengths), "l_wavelengths": jnum(s.l_wavelengths)}))
                        .collect(),
                )
            }
            "resistance_circle" => circle_json(resistance_circle(num(&i, "r"))?),
            "reactance_circle" => circle_json(reactance_circle(num(&i, "x"))?),
            _ => return Err("Unknown Smith operation.".into()),
        })
    }
}

/* ───────────────────────── Data Display equations ───────────────────────── */

pub mod equations {
    //! Safe vector expression interpreter over a retained native dataset. It
    //! projects samples only: no interpolation, no simulation.
    use super::*;
    use std::collections::HashMap;
    use std::f64::consts::LN_10;

    pub const MAX_EXPRESSION_UTF16: usize = 8192;
    pub const MAX_TOKENS: usize = 2048;
    pub const MAX_DEPTH: usize = 128;
    pub const MAX_ROWS: usize = 250_000;
    pub const MAX_PORTS: usize = 256;
    pub const MAX_EQUATIONS: usize = 256;
    pub const MAX_BATCH: usize = 64;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Z {
        pub re: f64,
        pub im: f64,
    }
    #[derive(Clone, Debug, PartialEq)]
    pub struct Sweep {
        pub x: Vec<f64>,
        pub x_name: &'static str,
        pub x_unit: &'static str,
        pub re: Vec<f64>,
        pub im: Vec<f64>,
        pub unit: String,
    }
    #[derive(Clone, Debug, PartialEq)]
    pub enum Val {
        Scalar(Z),
        Sweep(Sweep),
    }
    impl Val {
        pub fn to_json(&self) -> Value {
            match self {
                Val::Scalar(z) => json!({"kind": "scalar", "re": z.re, "im": z.im}),
                Val::Sweep(s) => {
                    json!({"kind": "sweep", "x": s.x, "xName": s.x_name, "xUnit": s.x_unit,
                    "re": s.re, "im": s.im, "unit": s.unit})
                }
            }
        }
    }
    #[derive(Clone, Debug)]
    pub struct Row {
        pub frequency_hz: Option<f64>,
        pub time_s: Option<f64>,
        pub parameter: Option<f64>,
        pub id: String,
        pub label: String,
        pub unit: String,
        pub output_port: Option<String>,
        pub incident_port: Option<String>,
        pub re: f64,
        pub im: f64,
    }
    #[derive(Clone, Debug, Default)]
    pub struct Dataset {
        pub rows: Vec<Row>,
        pub ports: Vec<String>,
    }
    #[derive(Clone, Debug)]
    pub struct Equation {
        pub name: String,
        pub expression: String,
    }

    fn finite(z: Z) -> Result<Z> {
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err("Expression produced a nonfinite value.".into());
        }
        // `x || 0` in the reference: negative zero becomes zero.
        Ok(Z {
            re: if z.re == 0.0 { 0.0 } else { z.re },
            im: if z.im == 0.0 { 0.0 } else { z.im },
        })
    }
    fn real(re: f64) -> Result<Z> {
        finite(Z { re, im: 0.0 })
    }
    fn add(a: Z, b: Z) -> Result<Z> {
        finite(Z {
            re: a.re + b.re,
            im: a.im + b.im,
        })
    }
    fn sub(a: Z, b: Z) -> Result<Z> {
        finite(Z {
            re: a.re - b.re,
            im: a.im - b.im,
        })
    }
    fn mul(a: Z, b: Z) -> Result<Z> {
        finite(Z {
            re: a.re * b.re - a.im * b.im,
            im: a.re * b.im + a.im * b.re,
        })
    }
    fn div(a: Z, b: Z) -> Result<Z> {
        let scale = b.re.abs().max(b.im.abs());
        if scale == 0.0 {
            return Err("Division by zero.".into());
        }
        let r = b.re / scale;
        let i = b.im / scale;
        let d = r * r + i * i;
        finite(Z {
            re: ((a.re / scale) * r + (a.im / scale) * i) / d,
            im: ((a.im / scale) * r - (a.re / scale) * i) / d,
        })
    }
    fn logmag(z: Z) -> f64 {
        let s = z.re.abs().max(z.im.abs());
        s.ln() + 0.5 * ((z.re / s).powi(2) + (z.im / s).powi(2)).ln()
    }
    fn logz(z: Z) -> Result<Z> {
        if z.re == 0.0 && z.im == 0.0 {
            return Err("Logarithm of zero magnitude is undefined.".into());
        }
        finite(Z {
            re: logmag(z),
            im: z.im.atan2(z.re),
        })
    }
    fn expz(z: Z) -> Result<Z> {
        finite(Z {
            re: z.re.exp() * z.im.cos(),
            im: z.re.exp() * z.im.sin(),
        })
    }

    /* tokenizer and parser */

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Kind {
        Number,
        Str,
        Name,
        Symbol,
        End,
    }
    #[derive(Clone, Debug)]
    struct Token {
        text: String,
        kind: Kind,
    }
    #[derive(Clone, Debug)]
    pub enum Node {
        Number(Z),
        Str(String),
        Name(String),
        Unary(Box<Node>),
        Binary(char, Box<Node>, Box<Node>),
        Call(String, Vec<Node>),
    }
    /// JavaScript `\s`: Unicode white space plus BOM, without U+0085.
    fn js_space(c: char) -> bool {
        (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}'
    }
    fn digits(cs: &[char], from: usize) -> usize {
        cs[from.min(cs.len())..]
            .iter()
            .take_while(|c| c.is_ascii_digit())
            .count()
    }
    /// `^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:meg|[fpnumkMGT])?[ij]?`
    fn number_len(cs: &[char], pos: usize) -> Option<usize> {
        let at = |i: usize| cs.get(i).copied();
        let mut i = pos;
        let lead = digits(cs, i);
        if lead > 0 {
            i += lead;
            if at(i) == Some('.') {
                i += 1;
                i += digits(cs, i);
            }
        } else if at(i) == Some('.') && digits(cs, i + 1) > 0 {
            i += 1;
            i += digits(cs, i);
        } else {
            return None;
        }
        if matches!(at(i), Some('e' | 'E')) {
            let mut j = i + 1;
            if matches!(at(j), Some('+' | '-')) {
                j += 1;
            }
            let d = digits(cs, j);
            if d > 0 {
                i = j + d;
            }
        }
        if at(i) == Some('m') && at(i + 1) == Some('e') && at(i + 2) == Some('g') {
            i += 3;
        } else if at(i).is_some_and(|c| "fpnumkMGT".contains(c)) {
            i += 1;
        }
        if matches!(at(i), Some('i' | 'j')) {
            i += 1;
        }
        Some(i - pos)
    }
    /// `^"(?:[^"\\]|\\["\\])*"`
    fn string_len(cs: &[char], pos: usize) -> Option<usize> {
        if cs.get(pos) != Some(&'"') {
            return None;
        }
        let mut i = pos + 1;
        loop {
            match cs.get(i) {
                None => return None,
                Some('"') => return Some(i + 1 - pos),
                Some('\\') => match cs.get(i + 1) {
                    Some('"' | '\\') => i += 2,
                    _ => return None,
                },
                Some(_) => i += 1,
            }
        }
    }
    fn name_len(cs: &[char], pos: usize) -> Option<usize> {
        match cs.get(pos) {
            Some(c) if c.is_ascii_alphabetic() || *c == '_' => Some(
                1 + cs[pos + 1..]
                    .iter()
                    .take_while(|c| c.is_ascii_alphanumeric() || **c == '_')
                    .count(),
            ),
            _ => None,
        }
    }
    fn tokens(text: &str) -> Result<Vec<Token>> {
        if text.encode_utf16().count() > MAX_EXPRESSION_UTF16 {
            return Err("Expression exceeds 8192 characters.".into());
        }
        let cs: Vec<char> = text.chars().collect();
        let mut result: Vec<Token> = Vec::new();
        let mut pos = 0;
        while pos < cs.len() {
            if js_space(cs[pos]) {
                pos += cs[pos..].iter().take_while(|c| js_space(**c)).count();
                continue;
            }
            let (len, kind) = if let Some(n) = number_len(&cs, pos) {
                (n, Kind::Number)
            } else if let Some(n) = string_len(&cs, pos) {
                (n, Kind::Str)
            } else if let Some(n) = name_len(&cs, pos) {
                (n, Kind::Name)
            } else if "+-*/^(),".contains(cs[pos]) {
                (1, Kind::Symbol)
            } else {
                let column: usize = cs[..pos].iter().map(|c| c.len_utf16()).sum();
                return Err(format!("Unexpected character at position {}.", column + 1));
            };
            result.push(Token {
                text: cs[pos..pos + len].iter().collect(),
                kind,
            });
            pos += len;
            if result.len() > MAX_TOKENS {
                return Err("Expression is too complex.".into());
            }
        }
        result.push(Token {
            text: String::new(),
            kind: Kind::End,
        });
        Ok(result)
    }
    fn number_value(text: &str) -> Result<Z> {
        let (body, imaginary) = match text.strip_suffix(['i', 'j']) {
            Some(rest) => (rest, true),
            None => (text, false),
        };
        let (mantissa, scale) = if let Some(rest) = body.strip_suffix("meg") {
            (rest, 1e6)
        } else {
            let scale = match body.chars().last() {
                Some('f') => 1e-15,
                Some('p') => 1e-12,
                Some('n') => 1e-9,
                Some('u') => 1e-6,
                Some('m') => 1e-3,
                Some('k') => 1e3,
                Some('M') => 1e6,
                Some('G') => 1e9,
                Some('T') => 1e12,
                _ => 1.0,
            };
            if scale == 1.0 {
                (body, 1.0)
            } else {
                (&body[..body.len() - 1], scale)
            }
        };
        let base: f64 = mantissa.parse().map_err(|_| {
            "Numeric literal is outside the finite representable range.".to_string()
        })?;
        let value = base * scale;
        if !value.is_finite() || (value == 0.0 && base != 0.0) {
            return Err("Numeric literal is outside the finite representable range.".into());
        }
        Ok(if imaginary {
            Z { re: 0.0, im: value }
        } else {
            real(value)?
        })
    }
    fn string_value(text: &str) -> Result<String> {
        let inner = &text[1..text.len() - 1];
        let mut out = String::new();
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if (c as u32) < 0x20 {
                return Err("Invalid string literal.".into());
            }
            if c == '\\' {
                match chars.next() {
                    Some(escaped @ ('"' | '\\')) => out.push(escaped),
                    _ => return Err("Invalid string literal.".into()),
                }
            } else {
                out.push(c);
            }
        }
        Ok(out)
    }
    struct Parser {
        ts: Vec<Token>,
        at: usize,
        depth: usize,
    }
    impl Parser {
        fn peek(&self) -> &Token {
            &self.ts[self.at.min(self.ts.len() - 1)]
        }
        fn next(&mut self) -> Token {
            let token = self.peek().clone();
            self.at += 1;
            token
        }
        fn expression(&mut self, minimum: u8) -> Result<Node> {
            self.depth += 1;
            if self.depth > MAX_DEPTH {
                return Err("Expression nesting exceeds 128 levels.".into());
            }
            let token = self.next();
            let mut left = if token.text == "-" {
                Node::Unary(Box::new(self.expression(25)?))
            } else if token.text == "+" {
                self.expression(25)?
            } else if token.text == "(" {
                let inner = self.expression(0)?;
                if self.next().text != ")" {
                    return Err("Expected closing parenthesis.".into());
                }
                inner
            } else if token.kind == Kind::Number {
                Node::Number(number_value(&token.text)?)
            } else if token.kind == Kind::Str {
                Node::Str(string_value(&token.text)?)
            } else if token.kind == Kind::Name {
                if self.peek().text == "(" {
                    self.at += 1;
                    let mut args = Vec::new();
                    if self.peek().text != ")" {
                        loop {
                            args.push(self.expression(0)?);
                            if self.peek().text != "," {
                                break;
                            }
                            self.at += 1;
                        }
                    }
                    if self.next().text != ")" {
                        return Err("Expected closing function parenthesis.".into());
                    }
                    Node::Call(token.text, args)
                } else {
                    Node::Name(token.text)
                }
            } else {
                return Err("Expected a number, variable or function.".into());
            };
            loop {
                let op = self.peek().text.clone();
                let precedence = match op.as_str() {
                    "+" | "-" => 10,
                    "*" | "/" => 20,
                    "^" => 30,
                    _ => break,
                };
                if precedence < minimum {
                    break;
                }
                self.at += 1;
                let right = self.expression(if op == "^" {
                    precedence
                } else {
                    precedence + 1
                })?;
                let symbol = op.chars().next().unwrap_or('+');
                left = Node::Binary(symbol, Box::new(left), Box::new(right));
            }
            self.depth -= 1;
            Ok(left)
        }
    }
    pub fn parse(text: &str) -> Result<Node> {
        let mut parser = Parser {
            ts: tokens(text)?,
            at: 0,
            depth: 0,
        };
        let node = parser.expression(0)?;
        if parser.peek().kind != Kind::End {
            return Err(format!("Unexpected token '{}'.", parser.peek().text));
        }
        Ok(node)
    }

    /* sweep helpers */

    pub fn same_sweep(a: &Sweep, b: &Sweep) -> bool {
        a.x_name == b.x_name && a.x_unit == b.x_unit && a.x == b.x
    }
    type Fun<'f> = &'f dyn Fn(&[Z]) -> Result<Z>;
    fn map(values: &[Val], f: Fun<'_>, unit: Option<&str>) -> Result<Val> {
        let sweep = values.iter().find_map(|v| match v {
            Val::Sweep(s) => Some(s),
            Val::Scalar(_) => None,
        });
        let Some(sweep) = sweep else {
            let args: Vec<Z> = values
                .iter()
                .map(|v| {
                    if let Val::Scalar(z) = v {
                        *z
                    } else {
                        Z { re: 0.0, im: 0.0 }
                    }
                })
                .collect();
            return Ok(Val::Scalar(finite(f(&args)?)?));
        };
        if values
            .iter()
            .any(|v| matches!(v, Val::Sweep(o) if !same_sweep(sweep, o)))
        {
            return Err("Traces have different sweeps; no interpolation is performed.".into());
        }
        let mut re = Vec::with_capacity(sweep.x.len());
        let mut im = Vec::with_capacity(sweep.x.len());
        for i in 0..sweep.x.len() {
            let args: Vec<Z> = values
                .iter()
                .map(|v| match v {
                    Val::Scalar(z) => *z,
                    Val::Sweep(s) => Z {
                        re: s.re[i],
                        im: s.im[i],
                    },
                })
                .collect();
            let z = finite(f(&args)?)?;
            re.push(z.re);
            im.push(z.im);
        }
        Ok(Val::Sweep(Sweep {
            re,
            im,
            unit: unit.map_or_else(|| sweep.unit.clone(), str::to_string),
            ..sweep.clone()
        }))
    }
    fn series(rows: &[&Row]) -> Result<Sweep> {
        let first = rows.first().ok_or("Dataset series is empty.")?;
        let time = rows.iter().all(|r| r.time_s.is_some_and(f64::is_finite));
        let parameter = rows.iter().all(|r| r.parameter.is_some_and(f64::is_finite));
        let frequency = rows
            .iter()
            .all(|r| r.frequency_hz.is_some_and(f64::is_finite));
        let (x_name, x_unit) = if time {
            ("time", "s")
        } else if parameter {
            ("parameter", "")
        } else if frequency {
            ("freq", "Hz")
        } else {
            ("index", "")
        };
        let mut samples = Vec::with_capacity(rows.len());
        for (i, r) in rows.iter().enumerate() {
            let x = match x_name {
                "time" => r.time_s.unwrap_or(f64::NAN),
                "parameter" => r.parameter.unwrap_or(f64::NAN),
                "freq" => r.frequency_hz.unwrap_or(f64::NAN),
                _ => i as f64,
            };
            samples.push((x, finite(Z { re: r.re, im: r.im })?));
        }
        samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok(Sweep {
            x: samples.iter().map(|s| s.0).collect(),
            x_name,
            x_unit,
            re: samples.iter().map(|s| s.1.re).collect(),
            im: samples.iter().map(|s| s.1.im).collect(),
            unit: first.unit.clone(),
        })
    }
    fn derivative(v: &Sweep) -> Result<Sweep> {
        if v.x.len() < 2 {
            return Err("A derivative needs at least two samples.".into());
        }
        if v.x.windows(2).any(|w| w[1] <= w[0]) {
            return Err("A derivative needs strictly increasing independent samples.".into());
        }
        let d = |values: &[f64]| -> Vec<f64> {
            (0..values.len())
                .map(|i| {
                    let lo = i.saturating_sub(1);
                    let hi = (i + 1).min(values.len() - 1);
                    (values[hi] - values[lo]) / (v.x[hi] - v.x[lo])
                })
                .collect()
        };
        let re = d(&v.re);
        let im = d(&v.im);
        for (r, i) in re.iter().zip(&im) {
            finite(Z { re: *r, im: *i })?;
        }
        let per = if v.x_unit.is_empty() {
            v.x_name
        } else {
            v.x_unit
        };
        Ok(Sweep {
            re,
            im,
            unit: format!("{}/{}", v.unit, per),
            ..v.clone()
        })
    }
    fn unwrapped(v: Val) -> Result<Val> {
        let s = match v {
            Val::Sweep(s) => s,
            scalar @ Val::Scalar(_) => return Ok(scalar),
        };
        if s.im.iter().any(|x| *x != 0.0) {
            return Err("unwrap expects real phase values in degrees.".into());
        }
        let mut offset = 0.0;
        let mut re = Vec::with_capacity(s.re.len());
        for (i, n) in s.re.iter().enumerate() {
            if i > 0 {
                let delta = n - s.re[i - 1];
                offset -= 360.0 * ((delta + 180.0) / 360.0).floor();
            }
            re.push(n + offset);
        }
        Ok(Val::Sweep(Sweep { re, ..s }))
    }

    /* evaluator */

    struct Ctx<'a> {
        dataset: &'a Dataset,
        defs: &'a [(String, Node)],
        resolved: HashMap<String, Val>,
        stack: Vec<String>,
    }
    fn arity(name: &str, n: usize, lo: usize, hi: usize) -> Result<()> {
        if !(lo..=hi).contains(&n) {
            let expected = if lo == hi {
                lo.to_string()
            } else {
                format!("{lo}..{hi}")
            };
            return Err(format!("{name} expects {expected} argument(s)."));
        }
        Ok(())
    }
    fn scalar(re: f64) -> Result<Val> {
        Ok(Val::Scalar(real(re)?))
    }
    impl<'a> Ctx<'a> {
        fn lookup(&mut self, name: &str) -> Result<Val> {
            if let Some(v) = self.resolved.get(name) {
                return Ok(v.clone());
            }
            if let Some(start) = self.stack.iter().position(|s| s == name) {
                let mut cycle: Vec<&str> = self.stack[start..].iter().map(String::as_str).collect();
                cycle.push(name);
                return Err(format!("Equation cycle: {}.", cycle.join(" -> ")));
            }
            let defs = self.defs;
            let node = &defs
                .iter()
                .find(|(n, _)| n == name)
                .ok_or_else(|| format!("Unknown variable '{name}'."))?
                .1;
            self.stack.push(name.to_string());
            let value = self.eval(node)?;
            self.stack.pop();
            self.resolved.insert(name.to_string(), value.clone());
            Ok(value)
        }
        fn independent(&self, name: &'static str) -> Result<Val> {
            let mut xs: Vec<f64> = self
                .dataset
                .rows
                .iter()
                .filter_map(|r| {
                    if name == "freq" {
                        r.frequency_hz
                    } else {
                        r.time_s
                    }
                })
                .filter(|x| x.is_finite())
                .map(|x| if x == 0.0 { 0.0 } else { x })
                .collect();
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            xs.dedup();
            if xs.is_empty() {
                return Err(format!("Dataset has no {name} independent variable."));
            }
            let unit = if name == "freq" { "Hz" } else { "s" };
            Ok(Val::Sweep(Sweep {
                im: vec![0.0; xs.len()],
                re: xs.clone(),
                x: xs,
                x_name: name,
                x_unit: unit,
                unit: unit.into(),
            }))
        }
        fn eval(&mut self, node: &Node) -> Result<Val> {
            match node {
                Node::Number(z) => Ok(Val::Scalar(finite(*z)?)),
                Node::Str(_) => {
                    Err("String literals are only permitted as data/V function arguments.".into())
                }
                Node::Name(name) => match name.as_str() {
                    "pi" => scalar(PI),
                    "e" => scalar(std::f64::consts::E),
                    "i" | "j" => Ok(Val::Scalar(Z { re: 0.0, im: 1.0 })),
                    "freq" => self.independent("freq"),
                    "time" => self.independent("time"),
                    _ => self.lookup(name),
                },
                Node::Unary(inner) => {
                    let v = self.eval(inner)?;
                    map(
                        &[v],
                        &|z| {
                            Ok(Z {
                                re: -z[0].re,
                                im: -z[0].im,
                            })
                        },
                        None,
                    )
                }
                Node::Binary(op, l, r) => {
                    let left = self.eval(l)?;
                    let right = self.eval(r)?;
                    let op = *op;
                    map(
                        &[left, right],
                        &move |z| {
                            let (a, b) = (z[0], z[1]);
                            match op {
                                '+' => add(a, b),
                                '-' => sub(a, b),
                                '*' => mul(a, b),
                                '/' => div(a, b),
                                _ => {
                                    if b.re == 0.0 && b.im == 0.0 {
                                        return real(1.0);
                                    }
                                    if a.re == 0.0 && a.im == 0.0 && b.im == 0.0 && b.re > 0.0 {
                                        return real(0.0);
                                    }
                                    if a.im == 0.0
                                        && b.im == 0.0
                                        && (a.re >= 0.0 || b.re.fract() == 0.0)
                                    {
                                        return real(a.re.powf(b.re));
                                    }
                                    expz(mul(b, logz(a)?)?)
                                }
                            }
                        },
                        None,
                    )
                }
                Node::Call(name, args) => self.call(name, args),
            }
        }
        fn call(&mut self, name: &str, args: &[Node]) -> Result<Val> {
            let n = args.len();
            match name {
                "S" => {
                    arity(name, n, 2, 2)?;
                    let mut indices = [0.0; 2];
                    for (slot, arg) in indices.iter_mut().zip(args) {
                        match self.eval(arg)? {
                            Val::Scalar(z) if z.im == 0.0 && z.re.fract() == 0.0 && z.re >= 1.0 => {
                                *slot = z.re
                            }
                            _ => return Err("S indices must be positive scalar integers.".into()),
                        }
                    }
                    let [i, j] = indices;
                    let ports = &self.dataset.ports;
                    let port = |k: f64| {
                        if k <= ports.len() as f64 {
                            ports.get(k as usize - 1).cloned()
                        } else {
                            None
                        }
                    };
                    let rows: Vec<&Row> = match (port(i), port(j)) {
                        (Some(out), Some(incident)) => self
                            .dataset
                            .rows
                            .iter()
                            .filter(|r| {
                                r.output_port.as_deref() == Some(out.as_str())
                                    && r.incident_port.as_deref() == Some(incident.as_str())
                            })
                            .collect(),
                        _ => vec![],
                    };
                    if rows.is_empty() {
                        return Err(format!("Dataset has no S({i},{j})."));
                    }
                    Ok(Val::Sweep(series(&rows)?))
                }
                "data" | "V" => {
                    arity(name, n, 1, 1)?;
                    let Node::Str(text) = &args[0] else {
                        return Err(format!("{name} expects a quoted series/net name."));
                    };
                    let rows: Vec<&Row> = self
                        .dataset
                        .rows
                        .iter()
                        .filter(|r| {
                            if name == "data" {
                                r.id == *text || r.label == *text
                            } else {
                                r.unit == "V"
                                    && (r.id == *text
                                        || r.id == format!("net:{text}")
                                        || r.label == *text
                                        || r.label == format!("{text} voltage"))
                            }
                        })
                        .collect();
                    if rows.is_empty() {
                        return Err(if name == "V" {
                            format!("Dataset has no node voltage V(\"{text}\").")
                        } else {
                            format!("Dataset has no series '{text}'.")
                        });
                    }
                    let first = &rows[0].id;
                    if rows.iter().any(|r| r.id != *first) {
                        return Err(format!(
                            "Series name '{text}' is ambiguous; use its exact id."
                        ));
                    }
                    Ok(Val::Sweep(series(&rows)?))
                }
                "indep" => {
                    arity(name, n, 1, 1)?;
                    let Val::Sweep(v) = self.eval(&args[0])? else {
                        return Err("indep needs a sweep.".into());
                    };
                    Ok(Val::Sweep(Sweep {
                        re: v.x.clone(),
                        im: vec![0.0; v.x.len()],
                        unit: v.x_unit.into(),
                        ..v
                    }))
                }
                "diff" | "group_delay" => {
                    arity(name, n, 1, 1)?;
                    let Val::Sweep(v) = self.eval(&args[0])? else {
                        return Err(format!("{name} needs a sweep."));
                    };
                    if name == "diff" {
                        return Ok(Val::Sweep(derivative(&v)?));
                    }
                    if v.x_name != "freq" {
                        return Err("group_delay needs a frequency sweep.".into());
                    }
                    let phase = map(
                        &[Val::Sweep(v)],
                        &|z| {
                            if z[0].re == 0.0 && z[0].im == 0.0 {
                                return Err("Phase of zero magnitude is undefined.".into());
                            }
                            real(z[0].im.atan2(z[0].re) * 180.0 / PI)
                        },
                        Some("deg"),
                    )?;
                    let Val::Sweep(unwrapped_phase) = unwrapped(phase)? else {
                        return Err("group_delay needs a sweep.".into());
                    };
                    let d = derivative(&unwrapped_phase)?;
                    Ok(Val::Sweep(Sweep {
                        re: d.re.iter().map(|x| -x / 360.0).collect(),
                        im: vec![0.0; d.im.len()],
                        unit: "s".into(),
                        ..d
                    }))
                }
                "unwrap" => {
                    arity(name, n, 1, 1)?;
                    let v = self.eval(&args[0])?;
                    unwrapped(v)
                }
                "max" | "min" | "mean" => {
                    arity(name, n, 1, 1)?;
                    match self.eval(&args[0])? {
                        Val::Scalar(z) => scalar(if z.im != 0.0 { z.re.hypot(z.im) } else { z.re }),
                        Val::Sweep(v) => {
                            if v.re.is_empty() {
                                return Err(format!("{name} needs nonempty data."));
                            }
                            let complex = v.im.iter().any(|x| *x != 0.0);
                            let values: Vec<f64> =
                                v.re.iter()
                                    .zip(&v.im)
                                    .map(|(r, i)| if complex { r.hypot(*i) } else { *r })
                                    .collect();
                            let len = values.len() as f64;
                            scalar(match name {
                                "mean" => values.iter().fold(0.0, |s, x| s + x / len),
                                "max" => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                                _ => values.iter().copied().fold(f64::INFINITY, f64::min),
                            })
                        }
                    }
                }
                "stab_fact" => {
                    arity(name, n, 4, 4)?;
                    let mut values = Vec::with_capacity(4);
                    for arg in args {
                        values.push(self.eval(arg)?);
                    }
                    map(
                        &values,
                        &|z| {
                            let (s11, s12, s21, s22) = (z[0], z[1], z[2], z[3]);
                            let d = sub(mul(s11, s22)?, mul(s12, s21)?)?;
                            let m = mul(s12, s21)?;
                            let denominator = 2.0 * m.re.hypot(m.im);
                            if denominator == 0.0 {
                                return Err("Stability factor denominator is zero.".into());
                            }
                            real(
                                (1.0 - s11.re.hypot(s11.im).powi(2) - s22.re.hypot(s22.im).powi(2)
                                    + d.re.hypot(d.im).powi(2))
                                    / denominator,
                            )
                        },
                        Some(""),
                    )
                }
                "zin" | "yin" | "gamma" => {
                    arity(name, n, 1, 2)?;
                    let z = self.eval(&args[0])?;
                    let z0 = if n > 1 {
                        self.eval(&args[1])?
                    } else {
                        Val::Scalar(real(50.0)?)
                    };
                    let unit = match name {
                        "zin" => "ohm",
                        "yin" => "S",
                        _ => "1",
                    };
                    map(
                        &[z, z0],
                        &|v| {
                            let (z, z0) = (v[0], v[1]);
                            if z0.im != 0.0 || z0.re.is_nan() || z0.re <= 0.0 {
                                return Err("Reference impedance must be positive and real.".into());
                            }
                            let one = real(1.0)?;
                            let impedance =
                                || -> Result<Z> { mul(z0, div(add(one, z)?, sub(one, z)?)?) };
                            match name {
                                "gamma" => div(sub(z, z0)?, add(z, z0)?),
                                "zin" => impedance(),
                                _ => div(one, impedance()?),
                            }
                        },
                        Some(unit),
                    )
                }
                _ => {
                    arity(name, n, 1, 1)?;
                    let v = self.eval(&args[0])?;
                    let unit = match name {
                        "dB" | "dB10" => Some("dB"),
                        "dBm" => Some("dBm"),
                        "phase" => Some("deg"),
                        "phaserad" => Some("rad"),
                        _ => None,
                    };
                    map(&[v], &|zs| unary(name, zs[0]), unit)
                }
            }
        }
    }
    fn unary(name: &str, z: Z) -> Result<Z> {
        let magnitude = z.re.hypot(z.im);
        let sin = || {
            finite(Z {
                re: z.re.sin() * z.im.cosh(),
                im: z.re.cos() * z.im.sinh(),
            })
        };
        let cos = || {
            finite(Z {
                re: z.re.cos() * z.im.cosh(),
                im: -z.re.sin() * z.im.sinh(),
            })
        };
        match name {
            "mag" | "abs" => real(magnitude),
            "real" => real(z.re),
            "imag" => real(z.im),
            "conj" => Ok(Z {
                re: z.re,
                im: -z.im,
            }),
            "dB" | "dB10" | "dBm" => {
                if magnitude == 0.0 {
                    return Err("dB of zero magnitude is undefined".into());
                }
                let k = if name == "dB10" { 10.0 } else { 20.0 };
                real(k * logmag(z) / LN_10 + if name == "dBm" { 10.0 } else { 0.0 })
            }
            "phase" | "phaserad" => {
                if magnitude == 0.0 {
                    return Err("Phase of zero magnitude is undefined.".into());
                }
                real(z.im.atan2(z.re) * if name == "phase" { 180.0 / PI } else { 1.0 })
            }
            "vswr" => {
                if magnitude >= 1.0 {
                    return Err("VSWR requires magnitude below one.".into());
                }
                real((1.0 + magnitude) / (1.0 - magnitude))
            }
            "sqrt" => {
                let root = magnitude.sqrt();
                let angle = z.im.atan2(z.re) / 2.0;
                finite(Z {
                    re: root * angle.cos(),
                    im: root * angle.sin(),
                })
            }
            "exp" => expz(z),
            "ln" => logz(z),
            "log10" => div(logz(z)?, real(LN_10)?),
            "sin" => sin(),
            "cos" => cos(),
            "tan" => div(sin()?, cos()?),
            _ => Err(format!("Unknown function '{name}'.")),
        }
    }
    const RESERVED: [&str; 6] = ["freq", "time", "pi", "e", "i", "j"];
    fn valid_name(name: &str) -> bool {
        let mut chars = name.chars();
        chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    }
    /// Evaluate one trace expression with the page's equations. Every
    /// equation is resolved (so a broken one reports), then the expression.
    pub fn evaluate_trace(
        expression: &str,
        dataset: &Dataset,
        equations: &[Equation],
    ) -> Result<Val> {
        let mut defs: Vec<(String, Node)> = Vec::with_capacity(equations.len());
        for equation in equations {
            if !valid_name(&equation.name) || RESERVED.contains(&equation.name.as_str()) {
                return Err(format!(
                    "Invalid or reserved equation name '{}'.",
                    equation.name
                ));
            }
            if defs.iter().any(|(n, _)| *n == equation.name) {
                return Err(format!("Duplicate equation '{}'.", equation.name));
            }
            defs.push((equation.name.clone(), parse(&equation.expression)?));
        }
        let mut ctx = Ctx {
            dataset,
            defs: &defs,
            resolved: HashMap::new(),
            stack: Vec::new(),
        };
        for (name, _) in &defs {
            ctx.lookup(name)?;
        }
        let node = parse(expression)?;
        ctx.eval(&node)
    }

    /* request admission */

    fn text(v: &Value, key: &str, what: &str) -> Result<String> {
        v.get(key)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("{what} needs a text {key}."))
    }
    fn opt_text(v: &Value, key: &str, what: &str) -> Result<Option<String>> {
        match v.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(_) => Err(format!("{what} {key} must be text or null.")),
        }
    }
    fn opt_number(v: &Value, key: &str, what: &str) -> Result<Option<f64>> {
        match v.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => Ok(n.as_f64()),
            Some(_) => Err(format!("{what} {key} must be a number or null.")),
        }
    }
    pub fn admit_dataset(v: &Value) -> Result<Dataset> {
        let rows = v
            .get("rows")
            .and_then(Value::as_array)
            .ok_or("Dataset needs a rows list.")?;
        let ports = v
            .get("ports")
            .and_then(Value::as_array)
            .ok_or("Dataset needs a ports list.")?;
        if rows.len() > MAX_ROWS || ports.len() > MAX_PORTS {
            return Err("Dataset exceeds the analytical request bound.".into());
        }
        let ports = ports
            .iter()
            .map(|p| {
                p.get("id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .ok_or_else(|| "Dataset port needs a text id.".to_string())
            })
            .collect::<Result<Vec<_>>>()?;
        let rows = rows
            .iter()
            .map(|r| -> Result<Row> {
                let what = "Dataset row";
                Ok(Row {
                    frequency_hz: opt_number(r, "frequency_hz", what)?,
                    time_s: opt_number(r, "time_s", what)?,
                    parameter: opt_number(r, "parameter", what)?,
                    id: text(r, "id", what)?,
                    label: text(r, "label", what)?,
                    unit: text(r, "unit", what)?,
                    output_port: opt_text(r, "output_port", what)?,
                    incident_port: opt_text(r, "incident_port", what)?,
                    re: num(r, "re"),
                    im: num(r, "im"),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Dataset { rows, ports })
    }
    pub fn admit_equations(v: Option<&Value>) -> Result<Vec<Equation>> {
        let Some(v) = v.filter(|v| !v.is_null()) else {
            return Ok(vec![]);
        };
        let list = v.as_array().ok_or("Equations must be a list.")?;
        if list.len() > MAX_EQUATIONS {
            return Err("Too many equations for one analytical request.".into());
        }
        list.iter()
            .map(|e| -> Result<Equation> {
                Ok(Equation {
                    name: text(e, "name", "Equation")?,
                    expression: text(e, "expression", "Equation")?,
                })
            })
            .collect()
    }
    /// `{expression}` returns `{value}`; `{expressions: [...]}` returns
    /// `{values: [{value} | {error}]}`, each evaluated independently.
    pub fn handle(body: &Value) -> Result<Value> {
        if !body.is_object() {
            return Err("Equation request must be an object.".into());
        }
        let dataset = admit_dataset(
            body.get("dataset")
                .ok_or("Equation request needs a dataset.")?,
        )?;
        let equations = admit_equations(body.get("equations"))?;
        if let Some(list) = body.get("expressions") {
            let list = list.as_array().ok_or("Expressions must be a list.")?;
            if list.len() > MAX_BATCH {
                return Err("Too many expressions for one analytical request.".into());
            }
            let values: Vec<Value> = list
                .iter()
                .map(|e| match e.as_str() {
                    None => json!({"error": "Expression must be text."}),
                    Some(e) => match evaluate_trace(e, &dataset, &equations) {
                        Ok(v) => json!({"value": v.to_json()}),
                        Err(error) => json!({"error": error}),
                    },
                })
                .collect();
            return Ok(json!({"values": values}));
        }
        let expression = body
            .get("expression")
            .and_then(Value::as_str)
            .ok_or("Equation request needs an expression.")?;
        Ok(json!({"value": evaluate_trace(expression, &dataset, &equations)?.to_json()}))
    }
}

/* ───────────────────────── Transmitter array analytics ───────────────────────── */

pub mod array {
    //! Analytical array preview: AF(u) = sum w_i exp(+j k r_i . u) over
    //! isotropic elements, optionally multiplied by a closed-form two-slot
    //! cavity-model patch element (linear polarization along y). Coupling,
    //! distribution imbalance and losses are omitted; not an RF solve.
    use super::*;
    pub const C0: f64 = 299_792_458.0;
    const DEG: f64 = PI / 180.0;
    pub const MAX_ELEMENTS: usize = 4096;
    pub const MAX_POINTS: usize = 200_000;
    pub const OPERATIONS: [&str; 9] = [
        "array_power",
        "pattern_integral",
        "pattern_cut",
        "uv_power",
        "beam_summary",
        "preview",
        "best_bits",
        "patch",
        "power_budget",
    ];

    #[derive(Clone, Debug, PartialEq)]
    pub struct Patches {
        pub widths_m: Vec<f64>,
        pub effective_lengths_m: Vec<f64>,
        pub uniform: bool,
    }
    #[derive(Clone, Debug, PartialEq)]
    pub struct Aperture {
        pub positions: Vec<[f64; 2]>,
        pub weights: Vec<[f64; 2]>,
        pub frequency_hz: f64,
        pub element: Option<Patches>,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Direction {
        pub theta_deg: f64,
        pub phi_deg: f64,
    }

    pub fn direction(theta: f64, phi: f64) -> [f64; 3] {
        [
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        ]
    }
    fn wavenumber(frequency_hz: f64) -> f64 {
        2.0 * PI * frequency_hz / C0
    }
    /// f = sinc(k0 W ux / 2) cos(k0 Le uy / 2), zero below the ground plane.
    /// The common polarization factor 1 - ux^2 is applied by the caller.
    pub fn patch_element_field(
        width_m: f64,
        effective_length_m: f64,
        frequency_hz: f64,
        theta: f64,
        phi: f64,
    ) -> f64 {
        if theta > PI / 2.0 + 1e-12 {
            return 0.0;
        }
        let k = wavenumber(frequency_hz);
        let [ux, uy, _] = direction(theta, phi);
        let x = k * width_m * ux / 2.0;
        (if x.abs() < 1e-12 { 1.0 } else { x.sin() / x })
            * (k * effective_length_m * uy / 2.0).cos()
    }
    /// Normalized patch power (1 at broadside): field^2 (1 - ux^2).
    pub fn patch_element_power(
        width_m: f64,
        effective_length_m: f64,
        frequency_hz: f64,
        theta: f64,
        phi: f64,
    ) -> f64 {
        let f = patch_element_field(width_m, effective_length_m, frequency_hz, theta, phi);
        let ux = theta.sin() * phi.cos();
        f * f * (1.0 - ux * ux)
    }
    pub fn af_power(ap: &Aperture, theta: f64, phi: f64) -> f64 {
        let k = wavenumber(ap.frequency_hz);
        let [ux, uy, _] = direction(theta, phi);
        let (mut re, mut im) = (0.0, 0.0);
        for (p, [wr, wi]) in ap.positions.iter().zip(&ap.weights) {
            let phase = k * (p[0] * ux + p[1] * uy);
            let (s, c) = phase.sin_cos();
            re += wr * c - wi * s;
            im += wr * s + wi * c;
        }
        re * re + im * im
    }
    /// |AF|^2 for isotropic elements, else |sum w_i f_i(u) e^{jk r_i.u}|^2 (1 - ux^2).
    pub fn array_power(ap: &Aperture, theta: f64, phi: f64) -> f64 {
        let Some(element) = &ap.element else {
            return af_power(ap, theta, phi);
        };
        if theta > PI / 2.0 + 1e-12 {
            return 0.0;
        }
        let k = wavenumber(ap.frequency_hz);
        let [ux, uy, _] = direction(theta, phi);
        if element.uniform && !ap.positions.is_empty() {
            let f = patch_element_field(
                element.widths_m[0],
                element.effective_lengths_m[0],
                ap.frequency_hz,
                theta,
                phi,
            );
            return f * f * af_power(ap, theta, phi) * (1.0 - ux * ux);
        }
        let (mut re, mut im) = (0.0, 0.0);
        for (i, (p, [wr, wi])) in ap.positions.iter().zip(&ap.weights).enumerate() {
            if *wr == 0.0 && *wi == 0.0 {
                continue;
            }
            let f = patch_element_field(
                element.widths_m[i],
                element.effective_lengths_m[i],
                ap.frequency_hz,
                theta,
                phi,
            );
            let phase = k * (p[0] * ux + p[1] * uy);
            let c = phase.cos() * f;
            let s = phase.sin() * f;
            re += wr * c - wi * s;
            im += wr * s + wi * c;
        }
        (re * re + im * im) * (1.0 - ux * ux)
    }
    /// (1/4 pi) closed integral of |AF|^2 = sum Re(w_i w_j*) sinc(k |r_i - r_j|).
    pub fn isotropic_integral(ap: &Aperture) -> f64 {
        let k = wavenumber(ap.frequency_hz);
        let mut total = 0.0;
        for (pi_, wi) in ap.positions.iter().zip(&ap.weights) {
            for (pj, wj) in ap.positions.iter().zip(&ap.weights) {
                let x = k * (pi_[0] - pj[0]).hypot(pi_[1] - pj[1]);
                total += (wi[0] * wj[0] + wi[1] * wj[1]) * if x == 0.0 { 1.0 } else { x.sin() / x };
            }
        }
        total
    }
    /// Closed form for isotropic elements; midpoint quadrature over the upper
    /// hemisphere (nt x np cells) for patches, which radiate nothing below ground.
    pub fn pattern_integral(ap: &Aperture, nt: usize, np: usize) -> f64 {
        if ap.element.is_none() {
            return isotropic_integral(ap);
        }
        let dt = PI / 2.0 / nt as f64;
        let dp = 2.0 * PI / np as f64;
        let mut total = 0.0;
        for a in 0..nt {
            let theta = (a as f64 + 0.5) * dt;
            let weight = theta.sin() * dt * dp;
            for b in 0..np {
                total += array_power(ap, theta, (b as f64 + 0.5) * dp) * weight;
            }
        }
        total / (4.0 * PI)
    }
    fn coherent(ap: &Aperture) -> f64 {
        ap.weights
            .iter()
            .fold(0.0, |sum, [re, im]| sum + re.hypot(*im))
            .powi(2)
    }
    fn norm(ap: &Aperture) -> f64 {
        let n = coherent(ap);
        if n == 0.0 || n.is_nan() { 1.0 } else { n }
    }
    fn to_db(value: f64) -> f64 {
        (10.0 * value.max(1e-12).log10()).max(-60.0)
    }
    /// Signed theta from -90 to 90 degrees; negative theta lies at phi + 180.
    pub fn pattern_cut(ap: &Aperture, phi_deg: f64, samples: usize) -> (Vec<f64>, Vec<f64>) {
        let norm = norm(ap);
        let mut theta_deg = Vec::with_capacity(samples);
        let mut db = Vec::with_capacity(samples);
        for index in 0..samples {
            let signed = -90.0 + 180.0 * index as f64 / (samples - 1) as f64;
            theta_deg.push(signed);
            let phi = if signed >= 0.0 {
                phi_deg
            } else {
                phi_deg + 180.0
            };
            db.push(to_db(array_power(ap, signed.abs() * DEG, phi * DEG) / norm));
        }
        (theta_deg, db)
    }
    /// Row-major size x size map over u, v in [-1, 1] (v up); NaN outside u^2 + v^2 <= 1.
    pub fn uv_power(ap: &Aperture, size: usize) -> Vec<f64> {
        let norm = norm(ap);
        let mut out = vec![f64::NAN; size * size];
        for row in 0..size {
            for column in 0..size {
                let u = -1.0 + 2.0 * column as f64 / (size - 1) as f64;
                let v = 1.0 - 2.0 * row as f64 / (size - 1) as f64;
                let s = u.hypot(v);
                if s <= 1.0 {
                    out[row * size + column] = array_power(ap, s.asin(), v.atan2(u)) / norm;
                }
            }
        }
        out
    }
    fn angle(a: Direction, b: Direction) -> f64 {
        let [ax, ay, az] = direction(a.theta_deg * DEG, a.phi_deg * DEG);
        let [bx, by, bz] = direction(b.theta_deg * DEG, b.phi_deg * DEG);
        (ax * bx + ay * by + az * bz).clamp(-1.0, 1.0).acos() / DEG
    }
    fn wrap_phi(phi: f64) -> f64 {
        ((phi % 360.0) + 360.0) % 360.0
    }
    #[derive(Clone, Debug, PartialEq)]
    pub struct BeamSummary {
        pub peak: (Direction, f64),
        pub mirror: (Direction, f64),
        pub directivity_dbi: f64,
        pub other_lobe_db: Option<f64>,
        pub target: Option<(Direction, f64, f64)>,
        pub active: usize,
    }
    /// Peak on a 1 x 2 degree upper-hemisphere grid (ties toward the target),
    /// its +180 degree mirror, directivity, the strongest lobe 20 degrees away
    /// from both, and the target gain and pointing error.
    pub fn beam_summary(ap: &Aperture, target: Option<Direction>, active: usize) -> BeamSummary {
        let norm = norm(ap);
        let mut grid: Vec<(Direction, f64)> = Vec::new();
        for theta in 0..=90 {
            let step = if theta == 0 { 360 } else { 2 };
            let mut phi = 0;
            while phi < 360 {
                let d = Direction {
                    theta_deg: theta as f64,
                    phi_deg: phi as f64,
                };
                grid.push((d, array_power(ap, d.theta_deg * DEG, d.phi_deg * DEG)));
                phi += step;
            }
        }
        let mut best = grid[0];
        for &b in &grid[1..] {
            let better = b.1 > best.1 * (1.0 + 1e-9)
                || ((b.1 - best.1).abs() <= 1e-9 * best.1
                    && target.is_some_and(|t| angle(b.0, t) < angle(best.0, t)));
            if better {
                best = b;
            }
        }
        let mirror = Direction {
            theta_deg: best.0.theta_deg,
            phi_deg: wrap_phi(best.0.phi_deg + 180.0),
        };
        let other = grid
            .iter()
            .filter(|p| angle(p.0, best.0) >= 20.0 && angle(p.0, mirror) >= 20.0)
            .map(|p| p.1)
            .fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x))));
        let integral = pattern_integral(ap, 90, 180);
        BeamSummary {
            peak: (best.0, to_db(best.1 / norm)),
            mirror: (
                mirror,
                to_db(array_power(ap, mirror.theta_deg * DEG, mirror.phi_deg * DEG) / norm),
            ),
            directivity_dbi: if integral > 1e-12 {
                10.0 * (best.1 / integral).log10()
            } else {
                f64::NAN
            },
            other_lobe_db: match other {
                Some(o) if best.1 > 0.0 => Some(to_db(o / best.1)),
                _ => None,
            },
            target: target.map(|t| {
                let tp = array_power(ap, t.theta_deg * DEG, t.phi_deg * DEG);
                (t, to_db(tp / norm), angle(best.0, t).min(angle(mirror, t)))
            }),
            active,
        }
    }
    pub fn beam_summary_json(s: &BeamSummary) -> Value {
        let point = |(d, db): (Direction, f64)| json!({"thetaDeg": d.theta_deg, "phiDeg": d.phi_deg, "db": jnum(db)});
        let target = match s.target {
            Some((t, db, error)) => {
                json!({"thetaDeg": t.theta_deg, "phiDeg": t.phi_deg, "db": jnum(db), "pointingErrorDeg": jnum(error)})
            }
            None => Value::Null,
        };
        let other = s.other_lobe_db.map_or(Value::Null, jnum);
        json!({
            "peak": point(s.peak),
            "mirror": point(s.mirror),
            "directivityDbi": jnum(s.directivity_dbi),
            "otherLobeDb": other,
            "target": target,
            "active": s.active,
        })
    }
    /// Best 1-bit states toward a direction using the isotropic array factor.
    /// `ap` holds every channel's state-0 weight. `state_one` holds measured
    /// state-1 weights from a current phase-cell link; without it the ideal
    /// equal-loss 180 degree cell is used (state 1 = -state 0). Exhaustive Gray
    /// code search for up to 20 active channels (ties toward the smaller word),
    /// otherwise the swept-reference quantization. Disabled channels keep `bits`.
    pub fn best_bits(
        ap: &Aperture,
        state_one: Option<&[[f64; 2]]>,
        mut bits: Vec<u8>,
        theta_deg: f64,
        phi_deg: f64,
    ) -> Vec<u8> {
        let k = wavenumber(ap.frequency_hz);
        let [ux, uy, _] = direction(theta_deg * DEG, phi_deg * DEG);
        let project = |[wr, wi]: [f64; 2], i: usize| -> [f64; 2] {
            let phase = k * (ap.positions[i][0] * ux + ap.positions[i][1] * uy);
            let (s, c) = (phase.sin(), phase.cos());
            [wr * c - wi * s, wr * s + wi * c]
        };
        let active: Vec<usize> = (0..ap.weights.len())
            .filter(|&i| ap.weights[i][0] != 0.0 || ap.weights[i][1] != 0.0)
            .collect();
        if active.is_empty() {
            return bits;
        }
        let terms: Vec<[f64; 2]> = active.iter().map(|&i| project(ap.weights[i], i)).collect();
        let ones: Vec<[f64; 2]> = active
            .iter()
            .enumerate()
            .map(|(j, &i)| match state_one {
                Some(w) => project(w[i], i),
                None => [-terms[j][0], -terms[j][1]],
            })
            .collect();
        let linked = state_one.is_some();
        let n = active.len();
        let chosen: Vec<u8> = if n <= 20 {
            let mut state = vec![0u8; n];
            let mut re = terms.iter().fold(0.0, |a, t| a + t[0]);
            let mut im = terms.iter().fold(0.0, |a, t| a + t[1]);
            let mut best = re * re + im * im;
            let mut best_code: u32 = 0;
            for step in 1u32..(1u32 << n) {
                let bit = step.trailing_zeros() as usize;
                let sign = if state[bit] == 1 { -1.0 } else { 1.0 };
                state[bit] = 1 - state[bit];
                if linked {
                    re += sign * (ones[bit][0] - terms[bit][0]);
                    im += sign * (ones[bit][1] - terms[bit][1]);
                } else {
                    re -= 2.0 * sign * terms[bit][0];
                    im -= 2.0 * sign * terms[bit][1];
                }
                let code = step ^ (step >> 1);
                let power = re * re + im * im;
                let tolerance = 1e-9 * best.max(1.0);
                if power > best + tolerance
                    || ((power - best).abs() <= tolerance && code < best_code)
                {
                    best = power;
                    best_code = code;
                }
            }
            (0..n).map(|j| ((best_code >> j) & 1) as u8).collect()
        } else {
            let mut best = -1.0;
            let mut chosen = vec![0u8; n];
            for step in 0..(if linked { 360 } else { 180 }) {
                let a = PI * step as f64 / 180.0;
                let (ca, sa) = (a.cos(), a.sin());
                let pick: Vec<u8> = (0..n)
                    .map(|j| {
                        u8::from(
                            terms[j][0] * ca + terms[j][1] * sa < ones[j][0] * ca + ones[j][1] * sa,
                        )
                    })
                    .collect();
                let (mut re, mut im) = (0.0, 0.0);
                for (j, p) in pick.iter().enumerate() {
                    let t = if *p == 1 { ones[j] } else { terms[j] };
                    re += t[0];
                    im += t[1];
                }
                if re * re + im * im > best {
                    best = re * re + im * im;
                    chosen = pick;
                }
            }
            chosen
        };
        for (j, &i) in active.iter().enumerate() {
            bits[i] = chosen[j];
        }
        bits
    }
    fn effective_permittivity(width_mm: f64, epsilon: f64, height_um: f64) -> (f64, f64, f64) {
        let h = height_um / 1e3;
        let ratio = width_mm / h;
        (
            h,
            ratio,
            (epsilon + 1.0) / 2.0 + (epsilon - 1.0) / 2.0 / (1.0 + 12.0 / ratio).sqrt(),
        )
    }
    /// Resonant length extended by Hammerstad's fringing at both radiating
    /// edges: Le = L + 2 dL (mm).
    pub fn patch_effective_length_mm(
        width_mm: f64,
        length_mm: f64,
        epsilon: f64,
        height_um: f64,
    ) -> f64 {
        let (h, ratio, eff) = effective_permittivity(width_mm, epsilon, height_um);
        length_mm
            + 2.0 * 0.412 * h * ((eff + 0.3) * (ratio + 0.264)) / ((eff - 0.258) * (ratio + 0.8))
    }
    /// Transmission-line cavity estimate of the TM010 resonance (GHz).
    pub fn patch_resonance_ghz(width_mm: f64, length_mm: f64, epsilon: f64, height_um: f64) -> f64 {
        let (_, _, eff) = effective_permittivity(width_mm, epsilon, height_um);
        C0 / (2.0 * patch_effective_length_mm(width_mm, length_mm, epsilon, height_um) / 1e3
            * eff.sqrt())
            / 1e9
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Chain {
        pub input_power_dbm: f64,
        pub splitter_excess_loss_db: f64,
        pub phase_cell_loss_db: f64,
        pub pa_gain_db: f64,
        pub transition_loss_db: f64,
    }
    /// Ideal 1:N split, then phase cell, amplifier and feed transition.
    pub fn power_budget(c: Chain, enabled: usize) -> Vec<(String, f64)> {
        let active = enabled.max(1);
        let gain = 10.0 * (active as f64).log10();
        let split = c.input_power_dbm - gain - c.splitter_excess_loss_db;
        let cell = split - c.phase_cell_loss_db;
        let amp = cell + c.pa_gain_db;
        let feed = amp - c.transition_loss_db;
        vec![
            ("RF input".into(), c.input_power_dbm),
            (format!("After 1:{active} split"), split),
            ("After phase cell".into(), cell),
            ("Amplifier output".into(), amp),
            ("Each antenna feed".into(), feed),
            (format!("Total at {active} feeds"), feed + gain),
        ]
    }

    /* admission */

    fn finite_list(v: &Value, what: &str, len: usize) -> Result<Vec<f64>> {
        let list = v
            .as_array()
            .ok_or_else(|| format!("{what} must be a list."))?;
        if list.len() != len {
            return Err(format!("{what} must hold one value per element."));
        }
        list.iter()
            .map(|x| {
                x.as_f64()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .ok_or_else(|| format!("{what} must be finite and positive."))
            })
            .collect()
    }
    fn pairs(v: Option<&Value>, what: &str) -> Result<Vec<[f64; 2]>> {
        let list = v
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{what} must be a list."))?;
        if list.len() > MAX_ELEMENTS {
            return Err("Aperture exceeds the analytical element bound.".into());
        }
        list.iter().map(|p| pair(p, what)).collect()
    }
    /// Relative complex channel weight: 0 when disabled, else
    /// 10^(gain/20) exp(j phase), from the document's relative chain gain (dB)
    /// and total channel phase (degrees).
    pub fn channel_weight(enabled: bool, relative_gain_db: f64, phase_deg: f64) -> [f64; 2] {
        if !enabled {
            return [0.0, 0.0];
        }
        let amplitude = 10f64.powf(relative_gain_db / 20.0);
        let phase = phase_deg * DEG;
        [amplitude * phase.cos(), amplitude * phase.sin()]
    }
    fn admit_weight(c: &Value, what: &str) -> Result<[f64; 2]> {
        let enabled = c
            .get("enabled")
            .and_then(Value::as_bool)
            .ok_or_else(|| format!("{what} needs a boolean enabled."))?;
        let (gain, phase) = (num(c, "relative_gain_db"), num(c, "phase_deg"));
        if !gain.is_finite() || !phase.is_finite() {
            return Err(format!(
                "{what} needs finite relative_gain_db and phase_deg."
            ));
        }
        Ok(channel_weight(enabled, gain, phase))
    }
    fn channel_list<'v>(v: Option<&'v Value>, what: &str) -> Result<&'v Vec<Value>> {
        let list = v
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{what} must be a list."))?;
        if list.len() > MAX_ELEMENTS {
            return Err("Aperture exceeds the analytical element bound.".into());
        }
        Ok(list)
    }
    /// Patch element from per-channel patch sizes (mm) and the substrate; the
    /// effective lengths come from the Hammerstad fringing extension.
    fn patches_from_channels(channels: &[Value], substrate: Option<&Value>) -> Result<Patches> {
        let substrate = substrate
            .filter(|s| s.is_object())
            .ok_or("A patch element needs a substrate object.")?;
        let (epsilon, height_um) = (num(substrate, "epsilon"), num(substrate, "height_um"));
        positive_inputs(&[
            ("Substrate epsilon", epsilon),
            ("Substrate height_um", height_um),
        ])?;
        let mut widths_m = Vec::with_capacity(channels.len());
        let mut effective_lengths_m = Vec::with_capacity(channels.len());
        for c in channels {
            let patch = c.get("patch").unwrap_or(&Value::Null);
            let (w, l) = (num(patch, "width_mm"), num(patch, "length_mm"));
            positive_inputs(&[("Patch width_mm", w), ("Patch length_mm", l)])?;
            widths_m.push(w / 1e3);
            effective_lengths_m.push(patch_effective_length_mm(w, l, epsilon, height_um) / 1e3);
        }
        let uniform = widths_m.iter().all(|w| *w == widths_m[0])
            && effective_lengths_m
                .iter()
                .all(|l| *l == effective_lengths_m[0]);
        Ok(Patches {
            widths_m,
            effective_lengths_m,
            uniform,
        })
    }
    /// An aperture is either explicit (`positions`, complex `weights`, and an
    /// optional `element` with metre widths and effective lengths) or a
    /// document projection: `channels` of `{position_m, enabled,
    /// relative_gain_db, phase_deg, patch?: {width_mm, length_mm}}`, with
    /// `element: "patch"` and `substrate: {epsilon, height_um}` for patches.
    pub fn admit_aperture(v: Option<&Value>) -> Result<Aperture> {
        let v = v
            .filter(|v| v.is_object())
            .ok_or("Request needs an aperture object.")?;
        let frequency_hz = num(v, "frequencyHz");
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return Err("Aperture frequency must be finite and positive.".into());
        }
        if v.get("channels").is_some() {
            let channels = channel_list(v.get("channels"), "Aperture channels")?;
            let positions = channels
                .iter()
                .map(|c| {
                    pair(
                        c.get("position_m").unwrap_or(&Value::Null),
                        "Channel position_m",
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let weights = channels
                .iter()
                .map(|c| admit_weight(c, "Channel"))
                .collect::<Result<Vec<_>>>()?;
            let element = match v.get("element") {
                None | Some(Value::Null) => None,
                Some(Value::String(kind)) if kind == "patch" => {
                    Some(patches_from_channels(channels, v.get("substrate"))?)
                }
                Some(_) => return Err("Channel aperture element must be 'patch' or null.".into()),
            };
            return Ok(Aperture {
                positions,
                weights,
                frequency_hz,
                element,
            });
        }
        let positions = pairs(v.get("positions"), "Aperture positions")?;
        let weights = pairs(v.get("weights"), "Aperture weights")?;
        if positions.len() != weights.len() {
            return Err("Aperture needs one weight per position.".into());
        }
        let element = match v.get("element") {
            None | Some(Value::Null) => None,
            Some(e @ Value::Object(_)) => Some(Patches {
                widths_m: finite_list(
                    e.get("widths_m").unwrap_or(&Value::Null),
                    "Patch widths",
                    positions.len(),
                )?,
                effective_lengths_m: finite_list(
                    e.get("effective_lengths_m").unwrap_or(&Value::Null),
                    "Patch effective lengths",
                    positions.len(),
                )?,
                uniform: e.get("uniform").and_then(Value::as_bool).unwrap_or(false),
            }),
            Some(_) => return Err("Aperture element must be an object or null.".into()),
        };
        Ok(Aperture {
            positions,
            weights,
            frequency_hz,
            element,
        })
    }
    fn direction_of(v: &Value, what: &str) -> Result<Direction> {
        let d = Direction {
            theta_deg: num(v, "thetaDeg"),
            phi_deg: num(v, "phiDeg"),
        };
        if !d.theta_deg.is_finite() || !d.phi_deg.is_finite() {
            return Err(format!("{what} needs finite thetaDeg and phiDeg."));
        }
        Ok(d)
    }
    fn count(body: &Value, key: &str, default: usize, lo: usize, hi: usize) -> Result<usize> {
        match body.get(key) {
            None | Some(Value::Null) => Ok(default),
            Some(v) => v
                .as_u64()
                .map(|n| n as usize)
                .filter(|n| (lo..=hi).contains(n))
                .ok_or_else(|| format!("{key} must be an integer from {lo} to {hi}.")),
        }
    }
    fn positive_inputs(values: &[(&str, f64)]) -> Result<()> {
        for (name, v) in values {
            if !v.is_finite() || *v <= 0.0 {
                return Err(format!("{name} must be finite and positive."));
            }
        }
        Ok(())
    }
    pub fn handle(body: &Value) -> Result<Value> {
        let op = operation(body)?;
        Ok(match op {
            "array_power" => {
                let ap = admit_aperture(body.get("aperture"))?;
                let points = body
                    .get("points")
                    .and_then(Value::as_array)
                    .ok_or("array_power needs a points list.")?;
                if points.len() > MAX_POINTS {
                    return Err("Too many directions for one analytical request.".into());
                }
                let power = points
                    .iter()
                    .map(|p| {
                        pair(p, "Direction [theta_rad, phi_rad]")
                            .map(|[t, p]| jnum(array_power(&ap, t, p)))
                    })
                    .collect::<Result<Vec<_>>>()?;
                json!({"power": power})
            }
            "pattern_integral" => {
                let ap = admit_aperture(body.get("aperture"))?;
                let nt = count(body, "nt", 90, 1, 720)?;
                let np = count(body, "np", 180, 1, 1440)?;
                json!({"integral": jnum(pattern_integral(&ap, nt, np))})
            }
            "pattern_cut" => {
                let ap = admit_aperture(body.get("aperture"))?;
                let phi = num(body, "phiDeg");
                if !phi.is_finite() {
                    return Err("pattern_cut needs a finite phiDeg.".into());
                }
                let samples = count(body, "samples", 361, 2, 3601)?;
                let (theta, db) = pattern_cut(&ap, phi, samples);
                json!({"phiDeg": phi, "thetaDeg": theta, "db": db})
            }
            "uv_power" => {
                let ap = admit_aperture(body.get("aperture"))?;
                let size = count(body, "size", 141, 2, 301)?;
                let power: Vec<Value> = uv_power(&ap, size).into_iter().map(jnum).collect();
                json!({"size": size, "power": power})
            }
            "beam_summary" => {
                let ap = admit_aperture(body.get("aperture"))?;
                let target = match body.get("target") {
                    None | Some(Value::Null) => None,
                    Some(t) => Some(direction_of(t, "Target")?),
                };
                let active = count(body, "active", ap.positions.len(), 0, MAX_ELEMENTS)?;
                beam_summary_json(&beam_summary(&ap, target, active))
            }
            "preview" => {
                // One round trip for a results view: the beam summary, up to
                // 16 cuts and an optional u-v map of the same aperture.
                let ap = admit_aperture(body.get("aperture"))?;
                let target = match body.get("target") {
                    None | Some(Value::Null) => None,
                    Some(t) => Some(direction_of(t, "Target")?),
                };
                let active = count(body, "active", ap.positions.len(), 0, MAX_ELEMENTS)?;
                let samples = count(body, "samples", 361, 2, 3601)?;
                let phis = match body.get("cuts") {
                    None | Some(Value::Null) => vec![],
                    Some(list) => list
                        .as_array()
                        .filter(|l| l.len() <= 16)
                        .ok_or("cuts must be a list of at most 16 phiDeg values.")?
                        .iter()
                        .map(|phi| {
                            phi.as_f64()
                                .filter(|p| p.is_finite())
                                .ok_or_else(|| "Cut phiDeg must be finite.".to_string())
                        })
                        .collect::<Result<Vec<_>>>()?,
                };
                let cuts: Vec<Value> = phis
                    .into_iter()
                    .map(|phi| {
                        let (theta, db) = pattern_cut(&ap, phi, samples);
                        json!({"phiDeg": phi, "thetaDeg": theta, "db": db})
                    })
                    .collect();
                let uv = match body.get("uv_size") {
                    None | Some(Value::Null) => Value::Null,
                    Some(_) => {
                        let size = count(body, "uv_size", 141, 2, 301)?;
                        let power: Vec<Value> = uv_power(&ap, size).into_iter().map(jnum).collect();
                        json!({"size": size, "power": power})
                    }
                };
                let summary = beam_summary_json(&beam_summary(&ap, target, active));
                json!({"summary": summary, "cuts": cuts, "uv": uv})
            }
            "best_bits" => {
                let ap = admit_aperture(body.get("aperture"))?;
                let bits = body
                    .get("bits")
                    .and_then(Value::as_array)
                    .filter(|b| b.len() == ap.positions.len())
                    .ok_or("best_bits needs one current bit per element.")?
                    .iter()
                    .map(|b| match b.as_u64() {
                        Some(0) => Ok(0u8),
                        Some(1) => Ok(1u8),
                        _ => Err("Phase bits must be 0 or 1.".to_string()),
                    })
                    .collect::<Result<Vec<_>>>()?;
                let state_one = match (
                    body.get("state_one_weights"),
                    body.get("state_one_channels"),
                ) {
                    (None | Some(Value::Null), None | Some(Value::Null)) => None,
                    (None | Some(Value::Null), channels) => {
                        let list = channel_list(channels, "State-1 channels")?;
                        if list.len() != ap.positions.len() {
                            return Err(
                                "State-1 channels must hold one channel per element.".into()
                            );
                        }
                        Some(
                            list.iter()
                                .map(|c| admit_weight(c, "State-1 channel"))
                                .collect::<Result<Vec<_>>>()?,
                        )
                    }
                    (some, _) => {
                        let w = pairs(some, "State-1 weights")?;
                        if w.len() != ap.positions.len() {
                            return Err("State-1 weights must hold one weight per element.".into());
                        }
                        Some(w)
                    }
                };
                let toward = direction_of(body, "best_bits")?;
                json!({"bits": best_bits(&ap, state_one.as_deref(), bits, toward.theta_deg, toward.phi_deg)})
            }
            "patch" => {
                let (w, l, e, h) = (
                    num(body, "widthMm"),
                    num(body, "lengthMm"),
                    num(body, "epsilon"),
                    num(body, "heightUm"),
                );
                positive_inputs(&[
                    ("widthMm", w),
                    ("lengthMm", l),
                    ("epsilon", e),
                    ("heightUm", h),
                ])?;
                json!({"resonanceGhz": jnum(patch_resonance_ghz(w, l, e, h)), "effectiveLengthMm": jnum(patch_effective_length_mm(w, l, e, h))})
            }
            "power_budget" => {
                let chain = Chain {
                    input_power_dbm: num(body, "input_power_dbm"),
                    splitter_excess_loss_db: num(body, "splitter_excess_loss_db"),
                    phase_cell_loss_db: num(body, "phase_cell_loss_db"),
                    pa_gain_db: num(body, "pa_gain_db"),
                    transition_loss_db: num(body, "transition_loss_db"),
                };
                if [
                    chain.input_power_dbm,
                    chain.splitter_excess_loss_db,
                    chain.phase_cell_loss_db,
                    chain.pa_gain_db,
                    chain.transition_loss_db,
                ]
                .iter()
                .any(|v| !v.is_finite())
                {
                    return Err("Power budget needs finite chain values.".into());
                }
                let active = count(body, "active", 1, 0, MAX_ELEMENTS)?;
                let planes: Vec<Value> = power_budget(chain, active)
                    .into_iter()
                    .map(|(label, dbm)| json!({"label": label, "dbm": dbm}))
                    .collect();
                json!({"planes": planes})
            }
            _ => return Err("Unknown array analytical operation.".into()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }
    #[track_caller]
    fn assert_close(a: f64, b: f64, rel: f64) {
        assert!(close(a, b, rel), "{a} != {b} (rel {rel})");
    }
    const REL: f64 = 1e-11;

    /* LineCalc: values pinned from the TypeScript reference, 2026-11-29. */

    #[test]
    fn microstrip_matches_reference() {
        let r = linecalc::analyze_microstrip(1.8e-3, 1e-3, 35e-6, 4.4, 0.02, 2.4e9).unwrap();
        assert_close(r.z0, 51.1579362661297, REL);
        assert_close(r.eeff, 3.319066225369426, REL);
        assert_close(r.lambda_g, 0.06856484557811726, REL);
        assert_close(r.alpha_d_db_per_m, 7.200491347761593, REL);
        assert!(r.warnings.is_empty());
        let air = linecalc::analyze_microstrip(3e-3, 1.6e-3, 0.0, 1.0, 0.0, 10e9).unwrap();
        assert_close(air.z0, 92.3047758772388, REL);
        assert_eq!(air.eeff, 1.0);
        assert_eq!(air.alpha_d_db_per_m, 0.0);
        let s = linecalc::synthesize_microstrip(50.0, 90.0, 1e-3, 35e-6, 4.4, 2.4e9).unwrap();
        assert_close(s.w, 0.0018719875106369935, 1e-9);
        assert_close(s.l, 0.017108344156683206, 1e-9);
        // Synthesis inverts analysis.
        assert_close(
            linecalc::analyze_microstrip(s.w, 1e-3, 35e-6, 4.4, 0.0, 2.4e9)
                .unwrap()
                .z0,
            50.0,
            1e-8,
        );
    }
    #[test]
    fn stripline_cpw_and_elliptic_match_reference() {
        let r = linecalc::analyze_stripline(0.5e-3, 1.6e-3, 17e-6, 4.4).unwrap();
        assert_close(r.z0, 58.288185838170335, REL);
        assert_eq!(r.eeff, 4.4);
        let s = linecalc::synthesize_stripline(50.0, 1.6e-3, 17e-6, 4.4, Some(90.0), Some(5e9))
            .unwrap();
        assert_close(s.w, 0.0006918954838627988, 1e-9);
        assert_close(s.l, 0.007146022331024511, 1e-12);
        let c = linecalc::analyze_cpw(0.5e-3, 0.2e-3, 1e-3, 4.4).unwrap();
        assert_close(c.z0, 69.58889478332324, REL);
        assert_close(c.eeff, 2.641456503666314, REL);
        let cs = linecalc::synthesize_cpw(50.0, 0.2e-3, 1e-3, 4.4, Some(45.0), Some(10e9)).unwrap();
        assert_close(cs.w, 0.002053476494333508, 1e-9);
        assert_close(cs.l, 0.0024086563692829804, 1e-9);
        assert_close(linecalc::elliptic_k(0.5).unwrap(), 1.685750354812596, 1e-14);
        // K(0) = pi / 2 exactly; K(1) diverges.
        assert_close(linecalc::elliptic_k(0.0).unwrap(), PI / 2.0, 1e-15);
        assert!(linecalc::elliptic_k(1.0).unwrap().is_infinite());
    }
    #[test]
    fn linecalc_fails_closed() {
        let err = |v: Value| linecalc::handle(&v).unwrap_err();
        assert_eq!(
            err(
                json!({"operation":"analyze_microstrip","input":{"H":1e-3,"T":0,"Er":4,"TanD":0,"F":1e9}})
            ),
            "W must be finite and positive."
        );
        assert_eq!(
            err(
                json!({"operation":"analyze_microstrip","input":{"W":1e-3,"H":1e-3,"T":-1,"Er":4,"TanD":0,"F":1e9}})
            ),
            "T must be finite and non-negative."
        );
        assert_eq!(
            err(
                json!({"operation":"analyze_stripline","input":{"W":1e-3,"B":1e-3,"T":1e-3,"Er":4}})
            ),
            "Strip thickness must be below ground spacing."
        );
        assert_eq!(
            err(
                json!({"operation":"synthesize_microstrip","input":{"Z0":1e6,"E":0,"H":1e-3,"T":0,"Er":4,"F":1e9}})
            ),
            "Requested impedance is outside the synthesis width range."
        );
        assert_eq!(
            err(json!({"operation":"elliptic_k","input":{"k":1.5}})),
            "Elliptic modulus must be between zero and one."
        );
        assert_eq!(
            err(json!({"operation":"nope","input":{}})),
            "Unknown LineCalc operation."
        );
        assert_eq!(
            err(json!({"operation":"analyze_cpw"})),
            "LineCalc input must be an object."
        );
        assert_eq!(
            err(json!({"operation":"analyze_cpw","input":{"W":"1","S":1,"H":1,"Er":1}})),
            "W must be finite and positive."
        );
        let ok = linecalc::handle(&json!({"operation":"elliptic_k","input":{"k":1}})).unwrap();
        assert_eq!(ok, json!({"K": null, "infinite": true}));
    }

    /* Smith */

    #[test]
    fn smith_matches_reference() {
        use smith::*;
        let g = gamma_from_z(C { re: 25.0, im: 10.0 }, 50.0).unwrap();
        assert_close(g.re, -0.31004366812227074, 1e-14);
        assert_close(g.im, 0.17467248908296942, 1e-14);
        let z = z_from_gamma(C { re: 0.2, im: -0.3 }, 75.0).unwrap();
        assert_close(z.re, 89.3835616438356, 1e-14);
        assert_close(z.im, -61.643835616438345, 1e-14);
        let back = z_from_gamma(
            gamma_from_z(
                C {
                    re: 33.0,
                    im: -12.0,
                },
                50.0,
            )
            .unwrap(),
            50.0,
        )
        .unwrap();
        assert_close(back.re, 33.0, 1e-13);
        assert_close(back.im, -12.0, 1e-13);
        let low = l_section(
            C {
                re: 25.0,
                im: -15.0,
            },
            50.0,
            1e9,
        )
        .unwrap();
        let expect_low = [
            [
                (false, false, 3.1830988618379067e-12),
                (true, true, 6.366197723675813e-9),
            ],
            [
                (false, true, 7.957747154594767e-9),
                (true, false, 1.5915494309189532e-11),
            ],
        ];
        let high = l_section(
            C {
                re: 100.0,
                im: 50.0,
            },
            50.0,
            1e9,
        )
        .unwrap();
        let expect_high = [
            [
                (true, true, 9.746210015420952e-9),
                (false, false, 2.196013374834934e-12),
            ],
            [
                (true, false, 2.5989893374455867e-12),
                (false, true, 2.7450167185436666e-8),
            ],
        ];
        for (got, want) in [(low, expect_low), (high, expect_high)] {
            assert_eq!(got.len(), 2);
            for (s, w) in got.iter().zip(want) {
                for (e, (series, inductor, value)) in s.iter().zip(w) {
                    assert_eq!((e.series, e.inductor), (series, inductor));
                    assert_close(e.value, value, 1e-12);
                }
            }
        }
        assert_eq!(
            l_section(C { re: 50.0, im: 0.0 }, 50.0, 1e9).unwrap(),
            vec![Vec::<Element>::new()]
        );
        let open = single_stub(C { re: 60.0, im: 80.0 }, 50.0, 2e9, true).unwrap();
        let short = single_stub(C { re: 60.0, im: 80.0 }, 50.0, 2e9, false).unwrap();
        for (got, want) in [
            (
                open,
                [
                    (0.3895767813616997, 0.15502537836410857),
                    (0.2405554693771742, 0.34497462163589143),
                ],
            ),
            (
                short,
                [
                    (0.3895767813616997, 0.4050253783641087),
                    (0.2405554693771742, 0.09497462163589143),
                ],
            ),
        ] {
            for (s, (d, l)) in got.iter().zip(want) {
                assert_close(s.d_wavelengths, d, 1e-12);
                assert_close(s.l_wavelengths, l, 1e-12);
            }
        }
        assert_eq!(resistance_circle(1.0).unwrap(), [0.5, 0.0, 0.5]);
        assert_eq!(reactance_circle(-2.0).unwrap(), [1.0, -0.5, 0.5]);
    }
    #[test]
    fn smith_fails_closed() {
        let err = |v: Value| smith::handle(&v).unwrap_err();
        assert_eq!(
            err(json!({"operation":"l_section","input":{"ZL":{"re":-1,"im":0},"Z0":50,"f":1e9}})),
            "Load resistance must be positive and load reactance finite."
        );
        assert_eq!(
            err(json!({"operation":"l_section","input":{"ZL":{"re":10,"im":0},"Z0":50,"f":0}})),
            "Reference impedance and frequency must be finite and positive."
        );
        assert_eq!(
            err(json!({"operation":"z_from_gamma","input":{"gamma":{"re":1,"im":0}}})),
            "Impedance transformation has a pole."
        );
        assert_eq!(
            err(json!({"operation":"gamma_from_z","input":{"z":{"re":1,"im":0},"Z0":null}})),
            "Finite impedance and positive Z0 are required."
        );
        assert_eq!(
            err(
                json!({"operation":"single_stub","input":{"ZL":{"re":10,"im":0},"Z0":50,"f":1e9,"stub":"x"}})
            ),
            "Stub termination must be 'open' or 'short'."
        );
        assert_eq!(
            err(json!({"operation":"reactance_circle","input":{"x":0}})),
            "Normalized reactance must be finite and nonzero."
        );
        let default_z0 =
            smith::handle(&json!({"operation":"gamma_from_z","input":{"z":{"re":50,"im":0}}}))
                .unwrap();
        assert_eq!(default_z0, json!({"re": 0.0, "im": 0.0}));
    }

    /* Equations */

    fn dataset() -> equations::Dataset {
        let mut rows = Vec::new();
        for (i, f) in [1e9, 2e9, 3e9, 4e9].into_iter().enumerate() {
            let i_f = i as f64;
            let row = |id: &str,
                       label: &str,
                       unit: &str,
                       out: Option<&str>,
                       inc: Option<&str>,
                       re: f64,
                       im: f64| equations::Row {
                frequency_hz: Some(f),
                time_s: None,
                parameter: None,
                id: id.into(),
                label: label.into(),
                unit: unit.into(),
                output_port: out.map(Into::into),
                incident_port: inc.map(Into::into),
                re,
                im,
            };
            rows.push(row(
                "s11",
                "S11",
                "1",
                Some("p1"),
                Some("p1"),
                0.5 - 0.1 * i_f,
                -0.2 * i_f,
            ));
            rows.push(row(
                "s21",
                "S21",
                "1",
                Some("p2"),
                Some("p1"),
                i_f.cos(),
                -(i_f * 1.3).sin(),
            ));
            rows.push(row(
                "s12",
                "S12",
                "1",
                Some("p1"),
                Some("p2"),
                0.05,
                0.01 * i_f,
            ));
            rows.push(row(
                "s22",
                "S22",
                "1",
                Some("p2"),
                Some("p2"),
                -0.3,
                0.1 * i_f,
            ));
            rows.push(row(
                "net:out",
                "out voltage",
                "V",
                None,
                None,
                1.0 + i_f,
                0.5,
            ));
        }
        equations::Dataset {
            rows,
            ports: vec!["p1".into(), "p2".into()],
        }
    }
    fn eqs() -> Vec<equations::Equation> {
        vec![
            equations::Equation {
                name: "a".into(),
                expression: "dB(S(2,1))".into(),
            },
            equations::Equation {
                name: "b".into(),
                expression: "a*2 + 1k".into(),
            },
        ]
    }
    fn eval(e: &str) -> std::result::Result<equations::Val, String> {
        equations::evaluate_trace(e, &dataset(), &eqs())
    }
    #[track_caller]
    fn sweep(e: &str, re: &[f64], im: &[f64], unit: &str) {
        let equations::Val::Sweep(s) = eval(e).unwrap() else {
            panic!("{e} is not a sweep")
        };
        assert_eq!(s.x, vec![1e9, 2e9, 3e9, 4e9], "{e}");
        assert_eq!(
            (s.x_name, s.x_unit, s.unit.as_str()),
            ("freq", "Hz", unit),
            "{e}"
        );
        for (a, b) in s.re.iter().zip(re) {
            assert!(
                close(*a, *b, 1e-11) || (a - b).abs() < 1e-24,
                "{e}: {a} != {b}"
            );
        }
        for (a, b) in s.im.iter().zip(im) {
            assert!(
                close(*a, *b, 1e-11) || (a - b).abs() < 1e-24,
                "{e}: {a} != {b}"
            );
        }
    }
    #[track_caller]
    fn scalar(e: &str, re: f64, im: f64) {
        let equations::Val::Scalar(z) = eval(e).unwrap() else {
            panic!("{e} is not a scalar")
        };
        assert!(
            close(z.re, re, 1e-12) || (z.re - re).abs() < 1e-15,
            "{e}: {} != {re}",
            z.re
        );
        assert!(
            close(z.im, im, 1e-12) || (z.im - im).abs() < 1e-15,
            "{e}: {} != {im}",
            z.im
        );
    }
    #[test]
    fn equations_match_reference() {
        let zero = [0.0; 4];
        sweep(
            "dB(S(1,1))",
            &[
                -6.020599913279623,
                -6.9897000433601875,
                -6.020599913279622,
                -3.979400086720375,
            ],
            &zero,
            "dB",
        );
        sweep(
            "phase(S(2,1))",
            &[
                0.0,
                -60.71905677657225,
                -128.91276544483534,
                145.2115742857281,
            ],
            &zero,
            "deg",
        );
        sweep(
            "unwrap(phase(S(2,1)))",
            &[
                0.0,
                -60.71905677657225,
                -128.91276544483534,
                -214.7884257142719,
            ],
            &zero,
            "deg",
        );
        sweep(
            "group_delay(S(2,1))",
            &[
                1.686640466015896e-10,
                1.790455075622713e-10,
                2.1398523463569397e-10,
                2.385435007484349e-10,
            ],
            &zero,
            "s",
        );
        sweep(
            "stab_fact(S(1,1),S(1,2),S(2,1),S(2,2))",
            &[
                7.0,
                6.560183211600741,
                9.331406354639892,
                3.6386971623801028,
            ],
            &zero,
            "",
        );
        sweep(
            "zin(S(1,1))",
            &[150.0, 100.0, 57.692307692307686, 29.999999999999982],
            &[0.0, -50.0, -61.538461538461554, -59.999999999999986],
            "ohm",
        );
        sweep(
            "yin(S(1,1), 75)",
            &[
                0.0044444444444444444,
                0.005333333333333334,
                0.005405405405405404,
                0.0044444444444444444,
            ],
            &[
                0.0,
                0.002666666666666667,
                0.005765765765765766,
                0.008888888888888892,
            ],
            "S",
        );
        sweep(
            "diff(S(1,1))",
            &[
                -9.999999999999998e-11,
                -1e-10,
                -1.0000000000000003e-10,
                -1.0000000000000003e-10,
            ],
            &[
                -2e-10,
                -2e-10,
                -2.0000000000000003e-10,
                -2.0000000000000006e-10,
            ],
            "1/Hz",
        );
        sweep(
            "vswr(S(1,1))",
            &[3.0, 2.618033988749895, 3.0, 4.441518440112254],
            &zero,
            "1",
        );
        sweep("indep(S(1,1))", &[1e9, 2e9, 3e9, 4e9], &zero, "Hz");
        sweep("freq", &[1e9, 2e9, 3e9, 4e9], &zero, "Hz");
        scalar("max(b)", 1003.2459544862812, 0.0);
        scalar("mean(V(\"out\"))", 2.5630242352142774, 0.0);
        scalar("mean(data(\"S11\"))", 0.5199172818834085, 0.0);
        scalar("sqrt(-4)", 1.2246467991473532e-16, 2.0);
        scalar("(1+2j)^(0.5-1i)", 4.382565059863358, -1.1243974773611547);
        scalar("-2^2", -4.0, 0.0);
        scalar("tan(1+1j)", 0.2717525853195118, 1.0839233273386946);
        scalar("log10(100meg)", 8.0, 0.0);
        scalar("2^0", 1.0, 0.0);
        scalar("1.5e3 + .5m", 1500.0005, 0.0);
    }
    #[test]
    fn equations_fail_closed_with_reference_messages() {
        for (e, message) in [
            ("1/0", "Division by zero."),
            ("foo(1)", "Unknown function 'foo'."),
            ("S(3,1)", "Dataset has no S(3,1)."),
            ("S(1.5,1)", "S indices must be positive scalar integers."),
            ("dB(0)", "dB of zero magnitude is undefined"),
            ("(1", "Expected closing parenthesis."),
            ("x", "Unknown variable 'x'."),
            (
                "\"s\"",
                "String literals are only permitted as data/V function arguments.",
            ),
            ("mag(1,2)", "mag expects 1 argument(s)."),
            ("zin()", "zin expects 1..2 argument(s)."),
            ("1 $", "Unexpected character at position 3."),
            ("vswr(2)", "VSWR requires magnitude below one."),
            (
                "1e400",
                "Numeric literal is outside the finite representable range.",
            ),
            ("1 2", "Unexpected token '2'."),
            ("data(s11)", "data expects a quoted series/net name."),
            (
                "V(\"nowhere\")",
                "Dataset has no node voltage V(\"nowhere\").",
            ),
            ("S(1,1) + time", "Dataset has no time independent variable."),
        ] {
            assert_eq!(eval(e).unwrap_err(), message, "{e}");
        }
        let cycle = [
            equations::Equation {
                name: "c".into(),
                expression: "d".into(),
            },
            equations::Equation {
                name: "d".into(),
                expression: "c".into(),
            },
        ];
        assert_eq!(
            equations::evaluate_trace("c", &dataset(), &cycle).unwrap_err(),
            "Equation cycle: c -> d -> c."
        );
        let reserved = [equations::Equation {
            name: "pi".into(),
            expression: "1".into(),
        }];
        assert_eq!(
            equations::evaluate_trace("1", &dataset(), &reserved).unwrap_err(),
            "Invalid or reserved equation name 'pi'."
        );
        assert_eq!(
            eval(&"(".repeat(200)).unwrap_err(),
            "Expression nesting exceeds 128 levels."
        );
        assert_eq!(
            eval(&"1".repeat(8193)).unwrap_err(),
            "Expression exceeds 8192 characters."
        );
        assert_eq!(
            eval(&"1+".repeat(1100)).unwrap_err(),
            "Expression is too complex."
        );
    }
    #[test]
    fn equation_route_admits_and_batches() {
        let ds = json!({"analysis":"sp","ports":[{"id":"p1","reference_ohms":50}],"conventions":{},"rows":[
            {"frequency_hz":2e9,"mode":null,"coordinate":null,"id":"s11","label":"S11","unit":"1","output_port":"p1","incident_port":"p1","re":0.5,"im":0},
            {"frequency_hz":1e9,"mode":null,"coordinate":null,"id":"s11","label":"S11","unit":"1","output_port":"p1","incident_port":"p1","re":0.25,"im":0}]});
        let one = dispatch(
            "equations",
            true,
            json!({"dataset": ds, "expression": "mag(S(1,1))"}),
        )
        .unwrap();
        assert_eq!(one["schema"], SCHEMA);
        assert_eq!(one["physical_rf_qualified"], false);
        // Samples are sorted by the independent variable; nothing is interpolated.
        assert_eq!(
            one["result"]["value"],
            json!({"kind":"sweep","x":[1e9,2e9],"xName":"freq","xUnit":"Hz","re":[0.25,0.5],"im":[0.0,0.0],"unit":"1"})
        );
        let batch = dispatch("equations", true, json!({"dataset": ds, "equations":[{"name":"g","expression":"2"}], "expressions": ["g*3", "S(2,1)", 5]})).unwrap();
        assert_eq!(
            batch["result"]["values"][0]["value"],
            json!({"kind":"scalar","re":6.0,"im":0.0})
        );
        assert_eq!(
            batch["result"]["values"][1]["error"],
            "Dataset has no S(2,1)."
        );
        assert_eq!(
            batch["result"]["values"][2]["error"],
            "Expression must be text."
        );
        assert!(
            dispatch("equations", true, json!({"expression":"1"}))
                .unwrap_err()
                .contains("dataset")
        );
        assert!(
            dispatch(
                "equations",
                true,
                json!({"dataset":{"rows":[{"id":1}],"ports":[]},"expression":"1"})
            )
            .is_err()
        );
        assert!(dispatch("equations", false, json!({})).is_err());
    }

    /* Array analytics: the reference 4 x 4 at 60 GHz, steered to (25, 45). */

    const A: f64 = 0.0037474050000000005;
    const B: f64 = 0.0012491350000000002;
    const STEERED: [u8; 16] = [0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0];
    fn reference(bits: &[u8], patch: bool) -> array::Aperture {
        let axis = [-A, -B, B, A];
        let positions = (0..16).map(|i| [axis[i % 4], axis[i / 4]]).collect();
        let weights = bits
            .iter()
            .map(|b| {
                if *b == 1 {
                    [-1.0, 1.2246467991473532e-16]
                } else {
                    [1.0, 0.0]
                }
            })
            .collect();
        let element = patch.then(|| array::Patches {
            widths_m: vec![0.00158; 16],
            effective_lengths_m: vec![0.0012585546734874688; 16],
            uniform: true,
        });
        array::Aperture {
            positions,
            weights,
            frequency_hz: 60e9,
            element,
        }
    }
    #[test]
    fn best_bits_and_integrals_match_reference() {
        let bits = array::best_bits(&reference(&[0; 16], false), None, vec![0; 16], 25.0, 45.0);
        assert_eq!(bits, STEERED);
        assert_close(
            array::pattern_integral(&reference(&STEERED, false), 90, 180),
            11.584792278351337,
            1e-10,
        );
        assert_close(
            array::pattern_integral(&reference(&STEERED, true), 90, 180),
            4.032871187099977,
            1e-10,
        );
        assert_close(
            array::array_power(&reference(&STEERED, true), 0.3, 1.1),
            53.364542288184886,
            1e-10,
        );
        // A uniform-flag-free patch aperture takes the per-element branch and agrees.
        let mut general = reference(&STEERED, true);
        general.element.as_mut().unwrap().uniform = false;
        assert_close(
            array::array_power(&general, 0.3, 1.1),
            53.364542288184886,
            1e-10,
        );
        // Linked state-1 weights equal to the ideal cell reproduce the ideal search.
        let ones: Vec<[f64; 2]> = vec![[-1.0, 0.0]; 16];
        assert_eq!(
            array::best_bits(
                &reference(&[0; 16], false),
                Some(&ones),
                vec![0; 16],
                25.0,
                45.0
            ),
            STEERED
        );
    }
    #[test]
    fn beam_summary_matches_reference() {
        let target = Some(array::Direction {
            theta_deg: 25.0,
            phi_deg: 45.0,
        });
        let iso = array::beam_summary(&reference(&STEERED, false), target, 16);
        assert_eq!(
            (
                iso.peak.0.theta_deg,
                iso.peak.0.phi_deg,
                iso.mirror.0.phi_deg
            ),
            (30.0, 44.0, 224.0)
        );
        assert_close(iso.peak.1, -3.2189553031768052, 1e-10);
        assert_close(iso.directivity_dbi, 10.224561839354651, 1e-10);
        assert_close(iso.other_lobe_db.unwrap(), -4.864599723806279, 1e-9);
        let (_, db, error) = iso.target.unwrap();
        assert_close(db, -3.53714306124781, 1e-10);
        assert_close(error, 5.021112758869064, 1e-9);
        let patch = array::beam_summary(&reference(&STEERED, true), target, 16);
        assert_eq!((patch.peak.0.theta_deg, patch.peak.0.phi_deg), (28.0, 46.0));
        assert_close(patch.peak.1, -4.219550911379244, 1e-10);
        assert_close(patch.directivity_dbi, 13.806705236329801, 1e-10);
        assert_close(patch.other_lobe_db.unwrap(), -5.484619559751235, 1e-9);
        assert_close(patch.target.unwrap().1, -4.316525596714187, 1e-10);
        let json = array::beam_summary_json(&patch);
        assert_eq!(json["active"], 16);
        assert_eq!(json["peak"]["thetaDeg"], 28.0);
    }
    #[test]
    fn cuts_maps_patch_and_budget_match_reference() {
        let (theta, db) = array::pattern_cut(&reference(&STEERED, true), 45.0, 13);
        assert_eq!(
            theta,
            (0..13).map(|i| -90.0 + 15.0 * i as f64).collect::<Vec<_>>()
        );
        let want = [
            -36.675249236086565,
            -36.88679540748511,
            -17.556743776348547,
            -8.328531979435507,
            -4.3183267798220175,
            -6.630936977188759,
            -12.041199826559248,
            -6.63093697718876,
            -4.3183267798220175,
            -8.328531979435501,
            -17.556743776348547,
            -36.88679540748507,
            -36.675249236086565,
        ];
        for (a, b) in db.iter().zip(want) {
            assert_close(*a, b, 1e-9);
        }
        let uv = array::uv_power(&reference(&STEERED, true), 9);
        assert!(uv[0].is_nan() && uv[4] >= 0.0 && uv[4] < 1e-13);
        assert_close(uv[40], 0.0625, 1e-12);
        assert_close(uv[32], 0.3216221023235444, 1e-10);
        assert_eq!(uv.iter().filter(|v| v.is_nan()).count(), 32);
        assert_close(
            array::patch_resonance_ghz(1.58, 1.2492, 4.0, 10.0),
            59.951577895081336,
            1e-13,
        );
        assert_close(
            array::patch_effective_length_mm(1.58, 1.2492, 4.0, 10.0),
            1.2586546734874688,
            1e-13,
        );
        let chain = array::Chain {
            input_power_dbm: 5.0,
            splitter_excess_loss_db: 4.0,
            phase_cell_loss_db: 6.0,
            pa_gain_db: 20.0,
            transition_loss_db: 1.5,
        };
        let planes = array::power_budget(chain, 16);
        let want = [
            ("RF input", 5.0),
            ("After 1:16 split", -11.041199826559248),
            ("After phase cell", -17.04119982655925),
            ("Amplifier output", 2.95880017344075),
            ("Each antenna feed", 1.4588001734407499),
            ("Total at 16 feeds", 13.499999999999998),
        ];
        for ((label, dbm), (l, d)) in planes.iter().zip(want) {
            assert_eq!(label, l);
            assert_close(*dbm, d, 1e-14);
        }
        assert_eq!(array::power_budget(chain, 0)[1].0, "After 1:1 split");
    }
    fn reference_channels(bits: &[u8]) -> Vec<Value> {
        let axis = [-A, -B, B, A];
        (0..16)
            .map(|i| {
                let phase = if bits[i] == 1 { 180 } else { 0 };
                json!({"position_m": [axis[i % 4], axis[i / 4]], "enabled": true, "relative_gain_db": 0,
                    "phase_deg": phase, "patch": {"width_mm": 1.58, "length_mm": 1.2491}})
            })
            .collect()
    }
    #[test]
    fn channel_projection_reproduces_the_reference_aperture() {
        let iso = array::admit_aperture(Some(
            &json!({"channels": reference_channels(&STEERED), "frequencyHz": 60e9}),
        ))
        .unwrap();
        let explicit = reference(&STEERED, false);
        assert_eq!(iso.positions, explicit.positions);
        for (a, b) in iso.weights.iter().zip(&explicit.weights) {
            assert!(
                (a[0] - b[0]).abs() < 1e-15 && (a[1] - b[1]).abs() < 1e-15,
                "{a:?} {b:?}"
            );
        }
        let substrate = json!({"epsilon": 4, "height_um": 10});
        let patch = array::admit_aperture(Some(
            &json!({"channels": reference_channels(&STEERED), "frequencyHz": 60e9,
            "element": "patch", "substrate": substrate}),
        ))
        .unwrap();
        let element = patch.element.clone().unwrap();
        assert!(element.uniform);
        assert_close(element.effective_lengths_m[0], 0.0012585546734874688, 1e-12);
        assert_close(
            array::pattern_integral(&patch, 90, 180),
            4.032871187099977,
            1e-9,
        );
        let off = json!({"channels": [{"position_m": [0, 0], "enabled": false, "relative_gain_db": 3, "phase_deg": 10}], "frequencyHz": 1e9});
        assert_eq!(
            array::admit_aperture(Some(&off)).unwrap().weights,
            vec![[0.0, 0.0]]
        );
        let zeros = vec![0u8; 16];
        let ideal = json!({"operation": "best_bits", "aperture": {"channels": reference_channels(&[0; 16]), "frequencyHz": 60e9},
            "bits": zeros, "thetaDeg": 25, "phiDeg": 45});
        assert_eq!(
            dispatch("array", true, ideal).unwrap()["result"]["bits"],
            json!(STEERED)
        );
        let ones: Vec<Value> = (0..16)
            .map(|_| json!({"enabled": true, "relative_gain_db": 0, "phase_deg": 180}))
            .collect();
        let linked = json!({"operation": "best_bits", "aperture": {"channels": reference_channels(&[0; 16]), "frequencyHz": 60e9},
            "state_one_channels": ones, "bits": zeros, "thetaDeg": 25, "phiDeg": 45});
        assert_eq!(
            dispatch("array", true, linked).unwrap()["result"]["bits"],
            json!(STEERED)
        );
        let preview = json!({"operation": "preview", "aperture": {"channels": reference_channels(&STEERED), "frequencyHz": 60e9,
            "element": "patch", "substrate": substrate}, "target": {"thetaDeg": 25, "phiDeg": 45}, "active": 16,
            "cuts": [45], "samples": 13, "uv_size": 9});
        let preview = dispatch("array", true, preview).unwrap();
        let result = &preview["result"];
        assert_eq!(result["summary"]["peak"]["thetaDeg"], 28.0);
        assert_close(
            result["summary"]["directivityDbi"].as_f64().unwrap(),
            13.806705236329801,
            1e-9,
        );
        assert_close(
            result["cuts"][0]["db"][4].as_f64().unwrap(),
            -4.3183267798220175,
            1e-9,
        );
        assert_eq!(result["uv"]["power"].as_array().unwrap().len(), 81);
        let err = |v: Value| dispatch("array", true, v).unwrap_err();
        let no_enable = json!({"channels": [{"position_m": [0, 0], "relative_gain_db": 0, "phase_deg": 0}], "frequencyHz": 1e9});
        assert_eq!(
            err(json!({"operation": "uv_power", "aperture": no_enable})),
            "Channel needs a boolean enabled."
        );
        let bare = json!({"channels": reference_channels(&STEERED), "frequencyHz": 1e9, "element": "patch"});
        assert_eq!(
            err(json!({"operation": "uv_power", "aperture": bare})),
            "A patch element needs a substrate object."
        );
        let empty = json!({"channels": [], "frequencyHz": 1e9});
        assert_eq!(
            err(json!({"operation": "preview", "aperture": empty, "cuts": ["x"]})),
            "Cut phiDeg must be finite."
        );
    }
    #[test]
    fn array_route_fails_closed() {
        let ap = json!({"positions":[[0,0],[0.0025,0]],"weights":[[1,0],[1,0]],"frequencyHz":60e9,"element":null});
        let ok = dispatch(
            "array",
            true,
            json!({"operation":"pattern_cut","aperture":ap,"phiDeg":0,"samples":3}),
        )
        .unwrap();
        assert_eq!(ok["result"]["thetaDeg"], json!([-90.0, 0.0, 90.0]));
        assert_eq!(ok["operation"], "pattern_cut");
        let uv = dispatch(
            "array",
            true,
            json!({"operation":"uv_power","aperture":ap,"size":3}),
        )
        .unwrap();
        assert_eq!(uv["result"]["power"][0], Value::Null);
        let err = |v: Value| dispatch("array", true, v).unwrap_err();
        assert_eq!(
            err(json!({"operation":"pattern_cut","phiDeg":0})),
            "Request needs an aperture object."
        );
        assert_eq!(
            err(
                json!({"operation":"pattern_cut","aperture":{"positions":[[0,0]],"weights":[],"frequencyHz":1e9},"phiDeg":0})
            ),
            "Aperture needs one weight per position."
        );
        assert_eq!(
            err(
                json!({"operation":"pattern_cut","aperture":{"positions":[[0,0]],"weights":[[1,0]],"frequencyHz":0},"phiDeg":0})
            ),
            "Aperture frequency must be finite and positive."
        );
        assert_eq!(
            err(json!({"operation":"pattern_cut","aperture":ap,"phiDeg":0,"samples":1})),
            "samples must be an integer from 2 to 3601."
        );
        assert_eq!(
            err(
                json!({"operation":"best_bits","aperture":ap,"bits":[0,2],"thetaDeg":0,"phiDeg":0})
            ),
            "Phase bits must be 0 or 1."
        );
        assert_eq!(
            err(json!({"operation":"best_bits","aperture":ap,"bits":[0],"thetaDeg":0,"phiDeg":0})),
            "best_bits needs one current bit per element."
        );
        assert_eq!(
            err(json!({"operation":"patch","widthMm":1,"lengthMm":1,"epsilon":4})),
            "heightUm must be finite and positive."
        );
        assert_eq!(
            err(json!({"operation":"power_budget","input_power_dbm":0})),
            "Power budget needs finite chain values."
        );
        assert_eq!(
            err(json!({"operation":"x"})),
            "Unknown array analytical operation."
        );
        assert_eq!(
            dispatch("nope", true, json!({})).unwrap_err(),
            "Unsupported RFIC math route or method"
        );
        assert_eq!(
            dispatch("capabilities", false, Value::Null).unwrap()["schema"],
            SCHEMA
        );
    }
}
