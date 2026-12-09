//! WEB-075 port of the ideal lumped-element insertion-loss filter synthesis in
//! `demos/metaRayBan_antenna/site/lib/rfic-ads/tools/filters.ts` (Pozar, Microwave Engineering, 4th ed.,
//! sections 8.3-8.4): low-pass prototype values, the impedance- and frequency-transformed ladder and the ideal
//! prototype response. Closed-form estimates only; no circuit or EM simulation is performed. Inputs and error
//! messages mirror the TypeScript original so the two can be compared on one table
//! (`tests/lumped_filter_original.json`).

use std::f64::consts::PI;

/// Filter specification with the TypeScript field meanings. Strings are kept as text so an unknown
/// value is refused with the original message, in the original order.
#[derive(Clone, Debug, PartialEq)]
pub struct FilterSpec {
    pub response: String,       // TS `response`: "butterworth" | "chebyshev"
    pub order: f64,             // TS `order` (validated as an integer 1..=9)
    pub ripple_db: Option<f64>, // TS `rippleDb`; None means the TS default 0.5
    pub filter_type: String,    // TS `type`: "lowpass" | "highpass" | "bandpass" | "bandstop"
    pub f1: f64,
    pub f2: Option<f64>, // TS `f2` (undefined -> None)
    pub z0: f64,         // TS `Z0`
    pub first_element: String, // TS `firstElement`: "shunt" | "series"
}

#[derive(Clone, Debug, PartialEq)]
pub struct LadderElement {
    pub name: String,             // "L1", "C2", "LC3", ...
    pub kind: &'static str,       // "capacitor" | "inductor"
    pub topology: &'static str,   // "series" | "shunt" | "series_resonator" | "shunt_resonator"
    pub connection: &'static str, // "series" | "shunt"
    pub l: Option<f64>,           // TS `L` (henry), None when TS omits it
    pub c: Option<f64>,           // TS `C` (farad), None when TS omits it
}

pub const IDEAL_RESPONSE_LABEL: &str = "ideal prototype response (analytical)";

/// TS `prototype(kind, N, rippleDb = 0.5)`: g0..g(N+1).
pub fn prototype(kind: &str, n: f64, ripple_db: f64) -> Result<Vec<f64>, String> {
    let integer = n.is_finite() && n.fract() == 0.0;
    if !integer || !(1.0..=9.0).contains(&n) {
        return Err("Filter order must be an integer from 1 to 9.".into());
    }
    if !matches!(kind, "butterworth" | "chebyshev") {
        return Err("Unknown prototype response.".into());
    }

    let order = n as usize;
    let mut g = Vec::with_capacity(order + 2);
    g.push(1.0);
    if kind == "butterworth" {
        g.extend((0..order).map(|i| 2.0 * ((2 * i + 1) as f64 * PI / (2.0 * n)).sin()));
        g.push(1.0);
        return Ok(g);
    }
    if !ripple_db.is_finite() || !(0.01..=3.0).contains(&ripple_db) {
        return Err("Chebyshev ripple must be from 0.01 to 3 dB.".into());
    }

    let beta = (1.0 / (ripple_db / 17.37).tanh()).ln();
    let gamma = (beta / (2.0 * n)).sinh();
    let a = |k: usize| (((2 * k - 1) as f64 * PI) / (2.0 * n)).sin();
    let b = |k: usize| gamma * gamma + (k as f64 * PI / n).sin().powi(2);
    g.push(2.0 * a(1) / gamma);
    for k in 2..=order {
        g.push(4.0 * a(k - 1) * a(k) / (b(k - 1) * g[k - 1]));
    }
    g.push(if order.is_multiple_of(2) {
        1.0 / (beta / 4.0).tanh().powi(2)
    } else {
        1.0
    });
    Ok(g)
}

fn validate(spec: &FilterSpec) -> Result<Vec<f64>, String> {
    if !spec.f1.is_finite() || spec.f1 <= 0.0 || !spec.z0.is_finite() || spec.z0 <= 0.0 {
        return Err("Band frequency and impedance must be finite and positive.".into());
    }
    if !matches!(
        spec.filter_type.as_str(),
        "lowpass" | "highpass" | "bandpass" | "bandstop"
    ) {
        return Err("Unknown filter transformation.".into());
    }
    if !matches!(spec.first_element.as_str(), "series" | "shunt") {
        return Err("First element must be series or shunt.".into());
    }
    if matches!(spec.filter_type.as_str(), "bandpass" | "bandstop")
        && !spec.f2.is_some_and(|f2| f2.is_finite() && f2 > spec.f1)
    {
        return Err("Upper band edge must be above the lower band edge.".into());
    }
    prototype(&spec.response, spec.order, spec.ripple_db.unwrap_or(0.5))
}

/// TS `ladder(spec)`.
pub fn ladder(spec: &FilterSpec) -> Result<Vec<LadderElement>, String> {
    let g = validate(spec)?;
    let wc = 2.0 * PI * spec.f1;
    let w2 = 2.0 * PI * spec.f2.unwrap_or(spec.f1);
    let w0sq = wc * w2;
    let bandwidth = w2 - wc;
    let z0 = spec.z0;

    Ok((0..spec.order as usize)
        .map(|i| {
            let series = (spec.first_element == "series") == i.is_multiple_of(2);
            let connection = if series { "series" } else { "shunt" };
            let k = g[i + 1];
            let (prefix, kind, topology, l, c) = match (spec.filter_type.as_str(), series) {
                ("lowpass", true) => ("L", "inductor", connection, Some(k * z0 / wc), None),
                ("lowpass", false) => ("C", "capacitor", connection, None, Some(k / (z0 * wc))),
                ("highpass", true) => (
                    "C",
                    "capacitor",
                    connection,
                    None,
                    Some(1.0 / (k * z0 * wc)),
                ),
                ("highpass", false) => ("L", "inductor", connection, Some(z0 / (k * wc)), None),
                ("bandpass", true) => (
                    "LC",
                    "inductor",
                    "series_resonator",
                    Some(k * z0 / bandwidth),
                    Some(bandwidth / (k * z0 * w0sq)),
                ),
                ("bandpass", false) => (
                    "LC",
                    "inductor",
                    "shunt_resonator",
                    Some(z0 * bandwidth / (k * w0sq)),
                    Some(k / (z0 * bandwidth)),
                ),
                ("bandstop", true) => (
                    "LC",
                    "inductor",
                    "shunt_resonator",
                    Some(k * z0 * bandwidth / w0sq),
                    Some(1.0 / (k * z0 * bandwidth)),
                ),
                ("bandstop", false) => (
                    "LC",
                    "inductor",
                    "series_resonator",
                    Some(z0 / (k * bandwidth)),
                    Some(k * bandwidth / (z0 * w0sq)),
                ),
                _ => unreachable!("filter transformation was validated"),
            };
            LadderElement {
                name: format!("{prefix}{}", i + 1),
                kind,
                topology,
                connection,
                l,
                c,
            }
        })
        .collect())
}

/// TS `idealResponseDb(spec, f)`; returns f64::NEG_INFINITY where TS returns -Infinity.
pub fn ideal_response_db(spec: &FilterSpec, f: f64) -> Result<f64, String> {
    validate(spec)?;
    if !f.is_finite() || f < 0.0 {
        return Err("Response frequency must be finite and non-negative.".into());
    }

    let omega = match spec.filter_type.as_str() {
        "lowpass" => f / spec.f1,
        "highpass" if f == 0.0 => f64::INFINITY,
        "highpass" => spec.f1 / f,
        filter_type => {
            let f2 = spec.f2.expect("upper band edge was validated");
            let square = spec.f1 * f2;
            let bandwidth = f2 - spec.f1;
            if filter_type == "bandpass" {
                if f == 0.0 {
                    f64::INFINITY
                } else {
                    ((f * f - square) / (f * bandwidth)).abs()
                }
            } else if f * f == square {
                f64::INFINITY
            } else {
                (f * bandwidth / (f * f - square)).abs()
            }
        }
    };
    if !omega.is_finite() {
        return Ok(f64::NEG_INFINITY);
    }
    if spec.response == "butterworth" {
        return Ok(-10.0 * (1.0 + omega.powf(2.0 * spec.order)).log10());
    }

    let eps2 = 10.0_f64.powf(spec.ripple_db.unwrap_or(0.5) / 10.0) - 1.0;
    let t = if omega <= 1.0 {
        (spec.order * omega.acos()).cos()
    } else {
        (spec.order * omega.acosh()).cosh()
    };
    Ok(-10.0 * (1.0 + eps2 * t * t).log10())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butterworth_prototype_matches_pozar_table() {
        let g = prototype("butterworth", 3.0, 0.5).unwrap();
        let expected = [1.0, 1.0, 2.0, 1.0, 1.0];
        assert_eq!(g.len(), expected.len());
        for (actual, expected) in g.into_iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-12);
        }
    }

    #[test]
    fn chebyshev_prototype_matches_pozar_table() {
        let g = prototype("chebyshev", 3.0, 0.5).unwrap();
        let expected = [1.0, 1.5963, 1.0967, 1.5963, 1.0];
        assert_eq!(g.len(), expected.len());
        for (actual, expected) in g.into_iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-4);
        }
    }

    #[test]
    fn invalid_inputs_keep_the_original_messages() {
        assert_eq!(
            prototype("unknown", 1.5, f64::NAN).unwrap_err(),
            "Filter order must be an integer from 1 to 9."
        );
        assert_eq!(
            prototype("unknown", 3.0, f64::NAN).unwrap_err(),
            "Unknown prototype response."
        );
        assert_eq!(
            prototype("chebyshev", 3.0, f64::NAN).unwrap_err(),
            "Chebyshev ripple must be from 0.01 to 3 dB."
        );

        let mut spec = FilterSpec {
            response: "butterworth".into(),
            order: 3.0,
            ripple_db: None,
            filter_type: "unknown".into(),
            f1: 0.0,
            f2: None,
            z0: 50.0,
            first_element: "unknown".into(),
        };
        assert_eq!(
            ladder(&spec).unwrap_err(),
            "Band frequency and impedance must be finite and positive."
        );
        spec.f1 = 1e9;
        assert_eq!(ladder(&spec).unwrap_err(), "Unknown filter transformation.");
        spec.filter_type = "bandpass".into();
        assert_eq!(ladder(&spec).unwrap_err(), "First element must be series or shunt.");
        spec.first_element = "series".into();
        assert_eq!(
            ideal_response_db(&spec, -1.0).unwrap_err(),
            "Upper band edge must be above the lower band edge."
        );
        spec.f2 = Some(2e9);
        assert_eq!(
            ideal_response_db(&spec, -1.0).unwrap_err(),
            "Response frequency must be finite and non-negative."
        );
    }
}
