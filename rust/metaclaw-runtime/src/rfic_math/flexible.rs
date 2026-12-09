//! WEB-075 (lane web075c): the `flexible` family of the analytical RFIC routes.
//! It serves the flexible-antenna RF arithmetic the site still computes in
//! TypeScript:
//!
//! * `curvature` — `curvature` of `lib/flexible-antenna.ts`: bend state index
//!   to curvature, 40 (i - 15) / 15 m^-1.
//! * `bent_point` — `bentPoint` of the same file: a printed-layer point (u, v)
//!   at layer offset `offset` on the strip bent with curvature `q` outside its
//!   flat 2 mm feed island, in metres.
//! * `sweep_frequencies` — `sweepFrequencies` of `lib/flexible-antenna-sweep.ts`:
//!   the solved sample grid in whole hertz.
//! * `sweep_db` — `sweepDb`: |S11| in dB, null at zero magnitude.
//! * `summarize_sweep` — `summarizeSweep`: sample count, completeness, the
//!   best sampled match and the input-reactance zeros, linearly interpolated
//!   only inside adjacent solved brackets.
//! * `current_magnitudes` — `currentMagnitudes` of
//!   `lib/flexible-antenna-current.ts`: RMS or instantaneous magnitudes of
//!   peak complex current samples.
//!
//! Formulas and error text follow the TypeScript (JavaScript `Math.sign` and
//! `Math.round` included, see [`super::js`]). The TypeScript functions take
//! already admitted arrays and never refuse them; the routes refuse malformed
//! wire input instead of computing NaN, with their own messages. Closed-form
//! arithmetic only; no solve runs and no reply is physical RF qualification.
use super::{Result, input, jnum, js, num, operation, opt_num, pair};
use serde_json::{Value, json};
use std::f64::consts::PI;

pub const OPERATIONS: [&str; 6] = [
    "curvature",
    "bent_point",
    "sweep_frequencies",
    "sweep_db",
    "summarize_sweep",
    "current_magnitudes",
];
pub const MAX_SAMPLES: usize = 100_000;
/// The decoded-array bound of `decodeArray` in `lib/flexible-antenna.ts`.
pub const MAX_CURRENT_ENTRIES: usize = 2_000_000;

pub fn handle(body: &Value) -> Result<Value> {
    let op = operation(body)?;
    let i = input(body, "Flexible")?;
    Ok(match op {
        "curvature" => json!({ "curvature_m_inv": jnum(curvature(num(&i, "state_index"))) }),
        "bent_point" => {
            let [u, v, offset, q] = ["u", "v", "offset", "q"].map(|k| num(&i, k));
            if ![u, v, offset, q].iter().all(|x| x.is_finite()) {
                return Err("Bent point needs finite u, v, offset and q.".into());
            }
            json!({ "point": bent_point(u, v, offset, q).map(jnum) })
        }
        "sweep_frequencies" => {
            let f = sweep_frequencies(num(&i, "startGHz"), num(&i, "stopGHz"), num(&i, "count"))?;
            json!({ "frequencies_hz": f.into_iter().map(jnum).collect::<Vec<_>>() })
        }
        "sweep_db" => {
            let s11 = pair(i.get("s11").unwrap_or(&Value::Null), "S11")?;
            json!({ "s11_db": sweep_db(s11).map_or(Value::Null, jnum) })
        }
        "summarize_sweep" => summary_json(&summarize_sweep(&samples(&i)?, frequency_count(&i)?)),
        "current_magnitudes" => {
            let samples = current_samples(&i)?;
            let phase = opt_num(&i, "phase").unwrap_or(0.0);
            if !phase.is_finite() {
                return Err("Current phase must be finite.".into());
            }
            let instantaneous = match i.get("instantaneous") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => return Err("Current instantaneous flag must be a boolean.".into()),
            };
            let m = current_magnitudes(&samples, phase, instantaneous);
            json!({ "magnitudes": m.into_iter().map(jnum).collect::<Vec<_>>() })
        }
        _ => return Err("Unknown flexible operation.".into()),
    })
}

/// `curvature`: 40 (i - 15) / 15 in m^-1.
pub fn curvature(state_index: f64) -> f64 {
    40.0 * (state_index - 15.0) / 15.0
}

/// `bentPoint`: the strip is flat for |u| <= 2 mm and bends with curvature q
/// beyond it; `offset` moves the point along the local normal.
pub fn bent_point(u: f64, v: f64, offset: f64, q: f64) -> [f64; 3] {
    let d = (u.abs() - 0.002).max(0.0);
    let alpha = q * d;
    let theta = js::sign(u) * alpha;
    let x = if q == 0.0 || d == 0.0 {
        u
    } else {
        js::sign(u) * (0.002 + alpha.sin() / q)
    };
    let z = if q == 0.0 {
        0.0
    } else {
        2.0 * (alpha / 2.0).sin().powi(2) / q
    };
    [x - offset * theta.sin(), v, z + offset * theta.cos()]
}

/// `sweepFrequencies`.
pub fn sweep_frequencies(start_ghz: f64, stop_ghz: f64, count: f64) -> Result<Vec<f64>> {
    if !start_ghz.is_finite()
        || !stop_ghz.is_finite()
        || start_ghz < 1.0
        || stop_ghz > 4.0
        || start_ghz >= stop_ghz
        || !(count.is_finite() && count.fract() == 0.0)
        || count < 2.0
        || count > 41.0
    {
        return Err(
            "Choose 1\u{2013}4 GHz, with stop above start, and 2\u{2013}41 solved samples.".into(),
        );
    }
    let frequencies: Vec<f64> = (0..count as usize)
        .map(|i| js::round((start_ghz + (stop_ghz - start_ghz) * i as f64 / (count - 1.0)) * 1e9))
        .collect();
    if frequencies.windows(2).any(|w| w[1] <= w[0]) {
        return Err("The requested frequency interval is too narrow for distinct samples.".into());
    }
    Ok(frequencies)
}

/// `sweepDb`: 20 log10 |S11|, `None` at zero magnitude.
pub fn sweep_db(s11: [f64; 2]) -> Option<f64> {
    let magnitude = s11[0].hypot(s11[1]);
    (magnitude != 0.0).then(|| 20.0 * magnitude.log10())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepSample {
    pub point_index: f64,
    pub frequency_hz: f64,
    pub z_in_ohm: [f64; 2],
    pub s11: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepZero {
    pub interpolated: bool,
    pub frequency_hz: f64,
    pub lower_frequency_hz: f64,
    pub upper_frequency_hz: f64,
    pub lower_point_index: f64,
    pub upper_point_index: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BestMatch {
    pub point_index: f64,
    pub frequency_hz: f64,
    pub s11_db: Option<f64>,
    pub abs_s11: f64,
    pub at_sweep_boundary: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SweepSummary {
    pub sample_count: usize,
    pub complete: bool,
    pub best_sampled_match: Option<BestMatch>,
    pub reactance_zero_crossings: Vec<SweepZero>,
}

/// `summarizeSweep`: zeros only inside adjacent solved brackets, never
/// extrapolated; the first sample of least |S11| (in point order) is the best.
pub fn summarize_sweep(samples: &[SweepSample], frequency_count: usize) -> SweepSummary {
    let mut ordered = samples.to_vec();
    ordered.sort_by(|a, b| a.point_index.total_cmp(&b.point_index));
    let mut zeros = Vec::new();
    for (i, a) in ordered.iter().enumerate() {
        let (xa, b) = (a.z_in_ohm[1], ordered.get(i + 1));
        if xa == 0.0 {
            zeros.push(SweepZero {
                interpolated: false,
                frequency_hz: a.frequency_hz,
                lower_frequency_hz: a.frequency_hz,
                upper_frequency_hz: a.frequency_hz,
                lower_point_index: a.point_index,
                upper_point_index: a.point_index,
            });
        }
        if let Some(b) = b {
            let xb = b.z_in_ohm[1];
            if b.point_index == a.point_index + 1.0
                && ((xa < 0.0 && xb > 0.0) || (xa > 0.0 && xb < 0.0))
            {
                let scale = xa.abs().max(xb.abs());
                let fraction = (xa.abs() / scale) / (xa.abs() / scale + xb.abs() / scale);
                zeros.push(SweepZero {
                    interpolated: true,
                    frequency_hz: a.frequency_hz + fraction * (b.frequency_hz - a.frequency_hz),
                    lower_frequency_hz: a.frequency_hz,
                    upper_frequency_hz: b.frequency_hz,
                    lower_point_index: a.point_index,
                    upper_point_index: b.point_index,
                });
            }
        }
    }
    let mut best: Option<&SweepSample> = None;
    for s in &ordered {
        if best.is_none_or(|b| s.s11[0].hypot(s.s11[1]) < b.s11[0].hypot(b.s11[1])) {
            best = Some(s);
        }
    }
    SweepSummary {
        sample_count: ordered.len(),
        complete: ordered.len() == frequency_count,
        best_sampled_match: best.map(|b| BestMatch {
            point_index: b.point_index,
            frequency_hz: b.frequency_hz,
            s11_db: sweep_db(b.s11),
            abs_s11: b.s11[0].hypot(b.s11[1]),
            at_sweep_boundary: b.point_index == 0.0
                || b.point_index == frequency_count as f64 - 1.0,
        }),
        reactance_zero_crossings: zeros,
    }
}

fn summary_json(s: &SweepSummary) -> Value {
    json!({
        "sample_count": s.sample_count,
        "complete": s.complete,
        "best_sampled_match": s.best_sampled_match.map(|b| json!({
            "point_index": jnum(b.point_index),
            "frequency_hz": jnum(b.frequency_hz),
            "s11_db": b.s11_db.map_or(Value::Null, jnum),
            "abs_s11": jnum(b.abs_s11),
            "at_sweep_boundary": b.at_sweep_boundary,
        })),
        "reactance_zero_crossings": s.reactance_zero_crossings.iter().map(|z| json!({
            "kind": if z.interpolated { "linear_interpolation" } else { "sample_zero" },
            "frequency_hz": jnum(z.frequency_hz),
            "lower_frequency_hz": jnum(z.lower_frequency_hz),
            "upper_frequency_hz": jnum(z.upper_frequency_hz),
            "lower_point_index": jnum(z.lower_point_index),
            "upper_point_index": jnum(z.upper_point_index),
        })).collect::<Vec<_>>(),
    })
}

fn samples(i: &Value) -> Result<Vec<SweepSample>> {
    let list = i
        .get("samples")
        .and_then(Value::as_array)
        .ok_or_else(|| "Sweep samples must be a list.".to_string())?;
    if list.len() > MAX_SAMPLES {
        return Err(format!("At most {MAX_SAMPLES} sweep samples per request."));
    }
    list.iter()
        .enumerate()
        .map(|(n, s)| {
            let bad = || {
                format!(
                    "Sweep sample {n} needs finite point_index, frequency_hz, z_in_ohm and s11."
                )
            };
            let (point_index, frequency_hz) = (num(s, "point_index"), num(s, "frequency_hz"));
            if !point_index.is_finite() || !frequency_hz.is_finite() {
                return Err(bad());
            }
            let z_in_ohm =
                pair(s.get("z_in_ohm").unwrap_or(&Value::Null), "z").map_err(|_| bad())?;
            let s11 = pair(s.get("s11").unwrap_or(&Value::Null), "s11").map_err(|_| bad())?;
            Ok(SweepSample {
                point_index,
                frequency_hz,
                z_in_ohm,
                s11,
            })
        })
        .collect()
}

/// `summarizeSweep` reads only the length of the planned frequency list.
fn frequency_count(i: &Value) -> Result<usize> {
    i.get("frequencies")
        .and_then(Value::as_array)
        .map(Vec::len)
        .ok_or_else(|| "Sweep frequencies must be a list.".to_string())
}

/// Peak complex samples, interleaved real/imaginary, `components` per entry.
#[derive(Clone, Debug, PartialEq)]
pub struct CurrentSamples {
    pub values: Vec<f64>,
    pub mask: Vec<bool>,
    pub components: usize,
}

/// `currentMagnitudes`: sqrt(sum |c|^2 / 2) (RMS of the peak phasors) or the
/// instantaneous Re(c e^{j phase}) magnitude; unmasked entries are zero.
pub fn current_magnitudes(
    samples: &CurrentSamples,
    phase_deg: f64,
    instantaneous: bool,
) -> Vec<f64> {
    let angle = phase_deg * PI / 180.0;
    let (cosine, sine) = (angle.cos(), angle.sin());
    samples
        .mask
        .iter()
        .enumerate()
        .map(|(i, &on)| {
            if !on {
                return 0.0;
            }
            let mut squared = 0.0;
            for j in 0..samples.components {
                let offset = (i * samples.components + j) * 2;
                let (re, im) = (samples.values[offset], samples.values[offset + 1]);
                squared += if instantaneous {
                    (re * cosine - im * sine).powi(2)
                } else {
                    (re * re + im * im) / 2.0
                };
            }
            squared.sqrt()
        })
        .collect()
}

fn current_samples(i: &Value) -> Result<CurrentSamples> {
    let components = match i.get("components").and_then(Value::as_f64) {
        Some(c) if c == 1.0 || c == 3.0 => c as usize,
        _ => return Err("Current components must be 1 or 3.".into()),
    };
    let mask = i
        .get("mask")
        .and_then(Value::as_array)
        .ok_or_else(|| "Current mask must be a list.".to_string())?;
    if mask.len() > MAX_CURRENT_ENTRIES {
        return Err(format!(
            "At most {MAX_CURRENT_ENTRIES} current entries per request."
        ));
    }
    let mask = mask
        .iter()
        .map(|m| match m.as_f64() {
            Some(m) if m.fract() == 0.0 && (0.0..=255.0).contains(&m) => Ok(m != 0.0),
            _ => Err("Current mask entries must be integers from 0 to 255.".to_string()),
        })
        .collect::<Result<Vec<bool>>>()?;
    let values = i
        .get("values")
        .and_then(Value::as_array)
        .ok_or_else(|| "Current values must be a list.".to_string())?;
    if values.len() != mask.len() * components * 2 {
        return Err(
            "Current values must hold a real and imaginary part per component for every mask entry."
                .into(),
        );
    }
    let values = values
        .iter()
        .map(|v| v.as_f64().filter(|v| v.is_finite()))
        .collect::<Option<Vec<f64>>>()
        .ok_or_else(|| "Current values must be finite numbers.".to_string())?;
    Ok(CurrentSamples {
        values,
        mask,
        components,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rfic_math::parity_table::{
        DB, EXACT, FINE, assert_number, assert_numbers, assert_record, call, cases, each,
    };

    #[test]
    fn curvature_route_matches_the_typescript_original() {
        let counts = each(
            "flexible",
            "curvature",
            cases("curvature", 48),
            |wire, ts, context| assert_number(&wire["curvature_m_inv"], ts, EXACT, context),
        );
        assert_eq!(counts, (48, 0));
    }

    #[test]
    fn bent_point_route_matches_the_typescript_original() {
        let counts = each(
            "flexible",
            "bent_point",
            cases("bent_point", 258),
            |wire, ts, context| assert_numbers(&wire["point"], ts, FINE, context),
        );
        assert_eq!(counts, (258, 0));
    }

    #[test]
    fn sweep_frequencies_route_matches_the_typescript_original() {
        let counts = each(
            "flexible",
            "sweep_frequencies",
            cases("sweep_frequencies", 62),
            |wire, ts, context| assert_numbers(&wire["frequencies_hz"], ts, EXACT, context),
        );
        assert_eq!(counts, (50, 12));
    }

    #[test]
    fn sweep_db_route_matches_the_typescript_original() {
        let counts = each(
            "flexible",
            "sweep_db",
            cases("sweep_db", 68),
            |wire, ts, context| {
                if ts.is_null() {
                    assert_eq!(wire["s11_db"], Value::Null, "{context}");
                } else {
                    assert_number(&wire["s11_db"], ts, DB, context);
                }
            },
        );
        assert_eq!(counts, (68, 0));
    }

    #[test]
    fn summarize_sweep_route_matches_the_typescript_original() {
        let mut zeros = (0, 0);
        let counts = each(
            "flexible",
            "summarize_sweep",
            cases("summarize_sweep", 48),
            |wire, ts, context| {
                assert_record(wire, ts, &[("sample_count", EXACT)], context);
                assert_eq!(wire["complete"], ts["complete"], "{context}");
                match (&wire["best_sampled_match"], &ts["best_sampled_match"]) {
                    (Value::Null, Value::Null) => {}
                    (w, t) => {
                        assert_record(
                            w,
                            t,
                            &[
                                ("point_index", EXACT),
                                ("frequency_hz", EXACT),
                                ("abs_s11", FINE),
                            ],
                            &format!("{context}, best"),
                        );
                        assert_eq!(w["at_sweep_boundary"], t["at_sweep_boundary"], "{context}");
                        if t["s11_db"].is_null() {
                            assert_eq!(w["s11_db"], Value::Null, "{context}");
                        } else {
                            assert_number(&w["s11_db"], &t["s11_db"], DB, context);
                        }
                    }
                }
                let (w, t) = (
                    wire["reactance_zero_crossings"].as_array().unwrap(),
                    ts["reactance_zero_crossings"].as_array().unwrap(),
                );
                assert_eq!(w.len(), t.len(), "{context}: zero count");
                for (k, (w, t)) in w.iter().zip(t).enumerate() {
                    let fields = [
                        ("frequency_hz", EXACT),
                        ("lower_frequency_hz", EXACT),
                        ("upper_frequency_hz", EXACT),
                        ("lower_point_index", EXACT),
                        ("upper_point_index", EXACT),
                    ];
                    assert_record(w, t, &fields, &format!("{context}, zero {k}"));
                    assert_eq!(w["kind"], t["kind"], "{context}, zero {k}");
                }
            },
        );
        assert_eq!(counts, (48, 0));
        for case in cases("summarize_sweep", 48) {
            for z in case["value"]["reactance_zero_crossings"]
                .as_array()
                .unwrap()
            {
                if z["kind"] == "sample_zero" {
                    zeros.0 += 1
                } else {
                    zeros.1 += 1
                }
            }
        }
        assert!(
            zeros.0 > 0 && zeros.1 > 0,
            "table covers both zero kinds: {zeros:?}"
        );
    }

    #[test]
    fn current_magnitudes_route_matches_the_typescript_original() {
        let counts = each(
            "flexible",
            "current_magnitudes",
            cases("current_magnitudes", 29),
            |wire, ts, context| assert_numbers(&wire["magnitudes"], ts, FINE, context),
        );
        assert_eq!(counts, (29, 0));
    }

    #[test]
    fn closed_forms_hold() {
        // A 50 ohm-matched sample has no dB value; |S11| = 0.1 is -20 dB.
        assert_eq!(sweep_db([0.0, 0.0]), None);
        assert!((sweep_db([0.06, -0.08]).unwrap() + 20.0).abs() < 1e-12);
        // Flat island and zero curvature leave the strip in its plane.
        assert_eq!(
            bent_point(0.0015, 0.003, 0.000125, 30.0),
            [0.0015, 0.003, 0.000125]
        );
        assert_eq!(bent_point(0.02, -0.001, 0.0, 0.0), [0.02, -0.001, 0.0]);
        // A bent point stays on the circle of radius 1/q about (0.002, 1/q).
        let q = 25.0;
        let [x, _, z] = bent_point(0.03, 0.0, 0.0, q);
        assert!(((x - 0.002).hypot(z - 1.0 / q) - 1.0 / q).abs() < 1e-15);
        assert_eq!(curvature(15.0), 0.0);
        assert_eq!(curvature(30.0), 40.0);
        let f = sweep_frequencies(2.0, 3.0, 11.0).unwrap();
        assert_eq!(f.first(), Some(&2e9));
        assert_eq!(f.last(), Some(&3e9));
        let rms = current_magnitudes(
            &CurrentSamples {
                values: vec![3.0, 4.0],
                mask: vec![true],
                components: 1,
            },
            0.0,
            false,
        );
        assert!((rms[0] - 5.0 / 2f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn malformed_route_inputs_are_refused() {
        let refusals = [
            (
                "bent_point",
                json!({ "u": 0.01, "v": 0, "offset": 0 }),
                "Bent point needs finite u, v, offset and q.",
            ),
            (
                "sweep_db",
                json!({ "s11": [1] }),
                "S11 must hold two finite numbers.",
            ),
            (
                "summarize_sweep",
                json!({ "frequencies": [] }),
                "Sweep samples must be a list.",
            ),
            (
                "summarize_sweep",
                json!({ "samples": [] }),
                "Sweep frequencies must be a list.",
            ),
            (
                "summarize_sweep",
                json!({ "samples": [{ "point_index": 0, "frequency_hz": 1e9, "z_in_ohm": [50, "x"], "s11": [0, 0] }], "frequencies": [1e9] }),
                "Sweep sample 0 needs finite point_index, frequency_hz, z_in_ohm and s11.",
            ),
            (
                "current_magnitudes",
                json!({ "values": [], "mask": [], "components": 2 }),
                "Current components must be 1 or 3.",
            ),
            (
                "current_magnitudes",
                json!({ "values": [1, 2], "mask": [256], "components": 1 }),
                "Current mask entries must be integers from 0 to 255.",
            ),
            (
                "current_magnitudes",
                json!({ "values": [1], "mask": [1], "components": 1 }),
                "Current values must hold a real and imaginary part per component for every mask entry.",
            ),
            (
                "current_magnitudes",
                json!({ "values": [1, null], "mask": [1], "components": 1 }),
                "Current values must be finite numbers.",
            ),
            (
                "current_magnitudes",
                json!({ "values": [1, 2], "mask": [1], "components": 1, "phase": "x" }),
                "Current phase must be finite.",
            ),
            (
                "current_magnitudes",
                json!({ "values": [1, 2], "mask": [1], "components": 1, "instantaneous": 1 }),
                "Current instantaneous flag must be a boolean.",
            ),
            ("bend", json!({}), "Unknown flexible operation."),
        ];
        for (operation, input, message) in refusals {
            assert_eq!(
                call("flexible", operation, input).unwrap_err(),
                message,
                "{operation}"
            );
        }
        // Defaults: phase 0 and RMS magnitudes.
        assert_eq!(
            call(
                "flexible",
                "current_magnitudes",
                json!({ "values": [3, 4, 9, 9], "mask": [1, 0], "components": 1 })
            )
            .unwrap(),
            json!({ "magnitudes": [((3.0f64 * 3.0 + 4.0 * 4.0) / 2.0).sqrt(), 0.0] })
        );
        assert_eq!(
            crate::rfic_math::dispatch(
                "flexible",
                true,
                json!({ "operation": "curvature", "input": "x" })
            )
            .unwrap_err(),
            "Flexible input must be an object."
        );
        assert!(crate::rfic_math::dispatch("flexible", false, json!({})).is_err());
    }

    #[test]
    fn capabilities_list_the_flexible_family() {
        assert_eq!(
            crate::rfic_math::capabilities()["families"]["flexible"],
            json!(OPERATIONS)
        );
    }
}
