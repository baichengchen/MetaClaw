//! WEB-075 (lane web075c): the `evidence` family of the analytical RFIC routes.
//! It serves the RF arithmetic of the HFSS result-evidence reader and the
//! radiation-efficiency check that the site still computes in TypeScript:
//!
//! * `touchstone_s1p` — `parseTouchstoneS1P` of `lib/result-evidence.ts`: a
//!   one-port Touchstone file (RI, MA or DB; Hz to GHz; 50 ohm reference only)
//!   as GHz, dB and degrees.
//! * `native_s11_csv` — `parseNativeS11Csv` (with `splitCsvRow`): the native
//!   HFSS `Freq [GHz]` / `dB(S(port,port))` export.
//! * `phase_delta` — `normalizedPhaseDelta`: the absolute wrapped difference
//!   of two phases in degrees, in [0, 180].
//! * `gauss_legendre_nodes` — `gaussLegendreNodes` of
//!   `lib/radiation-efficiency.ts`: Newton roots of the Legendre polynomial,
//!   ascending in mu = cos(theta), with their weights.
//!
//! Formulas, validation order and error text follow the TypeScript, including
//! JavaScript `Number()` and `trim()` (see [`super::js`]). Two documented
//! differences, both for inputs the TypeScript callers never send: a Touchstone
//! frequency unit is looked up in the four admitted units only (the TypeScript
//! object lookup also "found" `constructor` and `__proto__` and returned NaN
//! frequencies), and `gauss_legendre_nodes` admits integer counts 1 to 64 (the
//! TypeScript callers ask for 8 and 12). Parsing and quadrature only; no solve
//! runs and no reply is physical RF qualification.
use super::{Result, input, jnum, js, num, operation};
use serde_json::{Value, json};
use std::f64::consts::PI;

pub const OPERATIONS: [&str; 4] = [
    "touchstone_s1p",
    "native_s11_csv",
    "phase_delta",
    "gauss_legendre_nodes",
];
/// Upper bound on one text document (a compact native export is ~200 kB).
pub const MAX_TEXT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_LEGENDRE_COUNT: usize = 64;

pub fn handle(body: &Value) -> Result<Value> {
    let op = operation(body)?;
    let i = input(body, "Evidence")?;
    Ok(match op {
        "touchstone_s1p" => {
            let points = touchstone_s1p(text(&i, "Touchstone")?)?;
            json!({ "points": points.iter().map(|p| json!({
                "frequencyGHz": jnum(p.frequency_ghz),
                "magnitudeDb": jnum(p.magnitude_db),
                "phaseDeg": jnum(p.phase_deg),
            })).collect::<Vec<_>>() })
        }
        "native_s11_csv" => {
            let points = native_s11_csv(text(&i, "Native S11 CSV")?)?;
            json!({ "points": points.iter().map(|p| json!({
                "frequencyGHz": jnum(p.frequency_ghz),
                "magnitudeDb": jnum(p.magnitude_db),
            })).collect::<Vec<_>>() })
        }
        "phase_delta" => json!({ "delta_deg": jnum(phase_delta(num(&i, "a"), num(&i, "b"))) }),
        "gauss_legendre_nodes" => {
            let count = num(&i, "count");
            if count.fract() != 0.0 || !(1.0..=MAX_LEGENDRE_COUNT as f64).contains(&count) {
                return Err(format!(
                    "Legendre node count must be an integer from 1 to {MAX_LEGENDRE_COUNT}."
                ));
            }
            let nodes = gauss_legendre_nodes(count as usize)?;
            json!({ "nodes": nodes.iter().map(|n| json!({ "mu": jnum(n.mu), "weight": jnum(n.weight) }))
                .collect::<Vec<_>>() })
        }
        _ => return Err("Unknown evidence operation.".into()),
    })
}

fn text<'a>(i: &'a Value, what: &str) -> Result<&'a str> {
    let text = i
        .get("text")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{what} text must be a string."))?;
    if text.len() > MAX_TEXT_BYTES {
        return Err(format!("{what} text exceeds {MAX_TEXT_BYTES} bytes."));
    }
    Ok(text)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct S11Point {
    pub frequency_ghz: f64,
    pub magnitude_db: f64,
    pub phase_deg: f64,
}

/// `parseTouchstoneS1P`.
pub fn touchstone_s1p(text: &str) -> Result<Vec<S11Point>> {
    let lines: Vec<&str> = js::split_lines(text)
        .into_iter()
        .map(|line| js::trim(line.split('!').next().unwrap_or_default()))
        .filter(|line| !line.is_empty())
        .collect();
    let option = lines
        .iter()
        .find(|line| line.starts_with('#'))
        .ok_or_else(|| "Touchstone option line is missing.".to_string())?;
    let option = js::trim(&option[1..]).to_lowercase();
    let tokens: Vec<&str> = option.split(js::is_ws).filter(|t| !t.is_empty()).collect();
    if tokens.len() != 3 && tokens.len() != 5 {
        return Err("Touchstone option line has an unsupported token count.".into());
    }
    let (unit, parameter, format) = (tokens[0], tokens[1], tokens[2]);
    if parameter != "s" || !["ri", "ma", "db"].contains(&format) {
        return Err("Touchstone must contain S parameters in RI, MA, or DB form.".into());
    }
    if tokens.len() == 5 && (tokens[3] != "r" || js::number(tokens[4]) != 50.0) {
        return Err("Touchstone reference impedance is not exactly 50 ohms.".into());
    }
    let factor = match unit {
        "hz" => 1e-9,
        "khz" => 1e-6,
        "mhz" => 1e-3,
        "ghz" => 1.0,
        _ => return Err("Touchstone frequency unit is unsupported.".into()),
    };
    let mut previous = f64::NEG_INFINITY;
    let mut points = Vec::new();
    for (index, line) in lines
        .iter()
        .filter(|line| !line.starts_with('#') && !line.starts_with('['))
        .enumerate()
    {
        let values: Vec<f64> = line
            .split(js::is_ws)
            .filter(|t| !t.is_empty())
            .map(js::number)
            .collect();
        if values.len() != 3 || values.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "Touchstone row {} is not a finite one-port row.",
                index + 1
            ));
        }
        let frequency_ghz = values[0] * factor;
        if frequency_ghz <= previous {
            return Err("Touchstone frequencies must be strictly increasing.".into());
        }
        previous = frequency_ghz;
        let (magnitude_db, phase_deg) = match format {
            "ri" => {
                let magnitude = values[1].hypot(values[2]);
                if magnitude <= 0.0 {
                    return Err(
                        "Touchstone contains a zero-magnitude sample that cannot be expressed in dB."
                            .into(),
                    );
                }
                (
                    20.0 * magnitude.log10(),
                    values[2].atan2(values[1]) * 180.0 / PI,
                )
            }
            "ma" => {
                if values[1] <= 0.0 {
                    return Err("Touchstone MA magnitude must be positive.".into());
                }
                (20.0 * values[1].log10(), values[2])
            }
            _ => (values[1], values[2]),
        };
        points.push(S11Point {
            frequency_ghz,
            magnitude_db,
            phase_deg,
        });
    }
    Ok(points)
}

/// `splitCsvRow`: double-quoted cells with `""` escapes; cells are trimmed.
/// The TypeScript reports an open quote with the far-field message for every
/// caller; that text is kept.
pub fn split_csv_row(line: &str, delimiter: char) -> Result<Vec<String>> {
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if quoted && chars.peek() == Some(&'"') {
                cell.push('"');
                chars.next();
            } else {
                quoted = !quoted;
            }
        } else if c == delimiter && !quoted {
            cells.push(js::trim(&cell).to_string());
            cell.clear();
        } else {
            cell.push(c);
        }
    }
    if quoted {
        return Err("Far-field CSV contains an unterminated quoted field.".into());
    }
    cells.push(js::trim(&cell).to_string());
    Ok(cells)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct S11DbPoint {
    pub frequency_ghz: f64,
    pub magnitude_db: f64,
}

/// `parseNativeS11Csv`.
pub fn native_s11_csv(text: &str) -> Result<Vec<S11DbPoint>> {
    let lines: Vec<&str> = js::split_lines(text)
        .into_iter()
        .map(js::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if lines.len() < 2 {
        return Err("Native S11 CSV has no numeric rows.".into());
    }
    let count = |c: char| lines[0].chars().filter(|&x| x == c).count();
    let delimiter = if count(';') > count(',') { ';' } else { ',' };
    let headers: Vec<String> = split_csv_row(lines[0], delimiter)?
        .iter()
        .map(|h| {
            h.to_lowercase()
                .chars()
                .filter(|&c| !js::is_ws(c))
                .collect()
        })
        .collect();
    let frequency = headers
        .iter()
        .position(|h| h == "freq[ghz]" || h == "frequency[ghz]");
    let magnitude = headers.iter().position(|h| {
        let h = h.strip_suffix("[]").unwrap_or(h);
        h == "db(s(1,1))" || h == "db(s(excitation_lumped_feed,excitation_lumped_feed))"
    });
    let (Some(frequency), Some(magnitude)) = (frequency, magnitude) else {
        return Err("Native S11 CSV must contain exact Freq [GHz] and an admitted physical one-port dB(S(port,port)) column.".into());
    };
    if frequency == magnitude {
        return Err("Native S11 CSV must contain exact Freq [GHz] and an admitted physical one-port dB(S(port,port)) column.".into());
    }
    if headers.len() != 2 {
        return Err("Native S11 CSV must contain exactly the frequency and physical one-port reflection columns.".into());
    }
    let mut previous = f64::NEG_INFINITY;
    let mut points = Vec::with_capacity(lines.len() - 1);
    for (index, line) in lines[1..].iter().enumerate() {
        let cells = split_csv_row(line, delimiter)?;
        if cells.len() != headers.len() || cells.iter().any(String::is_empty) {
            return Err(format!(
                "Native S11 CSV row {} does not contain exactly two values.",
                index + 1
            ));
        }
        let frequency_ghz = js::number(&cells[frequency]);
        let magnitude_db = js::number(&cells[magnitude]);
        if !frequency_ghz.is_finite() || !magnitude_db.is_finite() {
            return Err(format!("Native S11 CSV row {} is not finite.", index + 1));
        }
        if frequency_ghz <= previous {
            return Err("Native S11 CSV frequencies must be strictly increasing.".into());
        }
        previous = frequency_ghz;
        points.push(S11DbPoint {
            frequency_ghz,
            magnitude_db,
        });
    }
    Ok(points)
}

/// `normalizedPhaseDelta`: |wrap(a - b)| in degrees; `%` is the truncated
/// remainder in both languages.
pub fn phase_delta(a: f64, b: f64) -> f64 {
    (((a - b + 180.0) % 360.0 + 360.0) % 360.0 - 180.0).abs()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegendreNode {
    pub mu: f64,
    pub weight: f64,
}

/// `gaussLegendreNodes`: Legendre recurrence with Newton refinement from the
/// Tricomi initial guess, ascending in mu.
pub fn gauss_legendre_nodes(count: usize) -> Result<Vec<LegendreNode>> {
    let n = count as f64;
    let mut nodes = Vec::with_capacity(count);
    for i in 1..=count {
        let mut root = (PI * (i as f64 - 0.25) / (n + 0.5)).cos();
        let mut derivative = 0.0;
        for iteration in 0..30 {
            let (mut previous, mut value) = (1.0, root);
            for degree in 2..=count {
                let d = degree as f64;
                let next = ((2.0 * d - 1.0) * root * value - (d - 1.0) * previous) / d;
                previous = value;
                value = next;
            }
            derivative = n * (root * value - previous) / (root * root - 1.0);
            let delta = value / derivative;
            root -= delta;
            if delta.abs() <= 2e-16 {
                break;
            }
            if iteration == 29 {
                return Err("Legendre root did not converge.".into());
            }
        }
        nodes.push(LegendreNode {
            mu: root,
            weight: 2.0 / ((1.0 - root * root) * derivative * derivative),
        });
    }
    nodes.sort_by(|a, b| a.mu.total_cmp(&b.mu));
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rfic_math::parity_table::{
        DB, DEG, EXACT, FINE, assert_number, assert_numbers, assert_record, call, cases, each,
    };

    #[test]
    fn touchstone_route_matches_the_typescript_original() {
        let (answered, refused) = each(
            "evidence",
            "touchstone_s1p",
            cases("touchstone_s1p", 129),
            |wire, ts, context| {
                let (w, t) = (wire["points"].as_array().unwrap(), ts.as_array().unwrap());
                assert_eq!(w.len(), t.len(), "{context}");
                for (i, (w, t)) in w.iter().zip(t).enumerate() {
                    assert_record(
                        w,
                        t,
                        &[
                            ("frequencyGHz", EXACT),
                            ("magnitudeDb", DB),
                            ("phaseDeg", DEG),
                        ],
                        &format!("{context}, point {i}"),
                    );
                }
            },
        );
        assert_eq!((answered, refused), (93, 36));
    }

    #[test]
    fn native_s11_csv_route_matches_the_typescript_original() {
        let (answered, refused) = each(
            "evidence",
            "native_s11_csv",
            cases("native_s11_csv", 52),
            |wire, ts, context| {
                let (w, t) = (wire["points"].as_array().unwrap(), ts.as_array().unwrap());
                assert_eq!(w.len(), t.len(), "{context}");
                for (i, (w, t)) in w.iter().zip(t).enumerate() {
                    assert_record(
                        w,
                        t,
                        &[("frequencyGHz", EXACT), ("magnitudeDb", EXACT)],
                        &format!("{context}, point {i}"),
                    );
                }
            },
        );
        assert_eq!((answered, refused), (17, 35));
    }

    #[test]
    fn phase_delta_route_matches_the_typescript_original() {
        let (answered, refused) = each(
            "evidence",
            "phase_delta",
            cases("phase_delta", 369),
            |wire, ts, context| assert_number(&wire["delta_deg"], ts, DEG, context),
        );
        assert_eq!((answered, refused), (369, 0));
    }

    #[test]
    fn gauss_legendre_route_matches_the_typescript_original() {
        let (answered, refused) = each(
            "evidence",
            "gauss_legendre_nodes",
            cases("gauss_legendre_nodes", 64),
            |wire, ts, context| {
                let (w, t) = (wire["nodes"].as_array().unwrap(), ts.as_array().unwrap());
                assert_eq!(w.len(), t.len(), "{context}");
                for (i, (w, t)) in w.iter().zip(t).enumerate() {
                    assert_record(
                        w,
                        t,
                        &[("mu", FINE), ("weight", FINE)],
                        &format!("{context}, node {i}"),
                    );
                }
            },
        );
        assert_eq!((answered, refused), (64, 0));
    }

    #[test]
    fn legendre_nodes_integrate_polynomials_exactly() {
        for count in [1usize, 2, 8, 12, 33, 64] {
            let nodes = gauss_legendre_nodes(count).unwrap();
            let weights: f64 = nodes.iter().map(|n| n.weight).sum();
            assert!((weights - 2.0).abs() < 1e-13, "{count}: {weights}");
            // x^(2k) integrates to 2/(2k+1) for 2k <= 2 count - 1.
            for k in 0..count {
                let p = 2 * k as i32;
                let q: f64 = nodes.iter().map(|n| n.weight * n.mu.powi(p)).sum();
                assert!(
                    (q - 2.0 / (p as f64 + 1.0)).abs() < 1e-12,
                    "{count}, x^{p}: {q}"
                );
            }
            assert!(nodes.windows(2).all(|w| w[0].mu < w[1].mu));
        }
    }

    #[test]
    fn malformed_route_inputs_are_refused() {
        assert_eq!(
            call("evidence", "touchstone_s1p", json!({ "text": 3 })).unwrap_err(),
            "Touchstone text must be a string."
        );
        assert_eq!(
            call("evidence", "native_s11_csv", json!({})).unwrap_err(),
            "Native S11 CSV text must be a string."
        );
        for count in [json!(0), json!(65), json!(8.5), json!("8"), Value::Null] {
            assert_eq!(
                call(
                    "evidence",
                    "gauss_legendre_nodes",
                    json!({ "count": count })
                )
                .unwrap_err(),
                "Legendre node count must be an integer from 1 to 64."
            );
        }
        assert_eq!(
            call("evidence", "phase_delta", json!({ "a": 10 })).unwrap(),
            json!({ "delta_deg": null })
        );
        // Documented difference: Object.prototype names are not frequency units.
        for unit in ["constructor", "__proto__"] {
            assert_eq!(
                touchstone_s1p(&format!("# {unit} S RI\n2.4 0.5 0.1\n")).unwrap_err(),
                "Touchstone frequency unit is unsupported."
            );
        }
        assert_eq!(
            call("evidence", "parse", json!({})).unwrap_err(),
            "Unknown evidence operation."
        );
        assert_eq!(
            crate::rfic_math::dispatch(
                "evidence",
                true,
                json!({ "operation": "phase_delta", "input": [] })
            )
            .unwrap_err(),
            "Evidence input must be an object."
        );
        assert!(crate::rfic_math::dispatch("evidence", false, json!({})).is_err());
        let big = "x".repeat(MAX_TEXT_BYTES + 1);
        assert!(call("evidence", "touchstone_s1p", json!({ "text": big })).is_err());
    }

    #[test]
    fn touchstone_values_are_the_textbook_conversions() {
        let p = touchstone_s1p("# MHz S RI R 50\n2400 0 -0.5\n").unwrap();
        assert_eq!(p[0].frequency_ghz, 2.4);
        assert!((p[0].magnitude_db - 20.0 * 0.5f64.log10()).abs() < 1e-15);
        assert_eq!(p[0].phase_deg, -90.0);
        assert_numbers(
            &json!([phase_delta(179.0, -179.0), phase_delta(10.0, 370.0)]),
            &json!([2.0, 0.0]),
            1e-12,
            "phase wrap",
        );
    }

    #[test]
    fn capabilities_list_the_evidence_family() {
        assert_eq!(
            crate::rfic_math::capabilities()["families"]["evidence"],
            json!(OPERATIONS)
        );
    }
}
