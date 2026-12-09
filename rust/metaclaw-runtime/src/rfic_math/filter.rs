//! WEB-075: the `filter` family of the analytical RFIC routes. It serves the
//! ideal lumped-element insertion-loss synthesis of
//! `metaclaw_rfdesign::lumped_filter` (Pozar, Microwave Engineering, 4th ed.,
//! sections 8.3-8.4), the Rust port of the site's
//! `lib/rfic-ads/tools/filters.ts`, so the Filter guide can stop computing it in
//! the browser. Closed-form estimates only; no circuit or EM simulation runs.
//!
//! Field names follow the TypeScript `FilterSpec` (`response`, `order`,
//! `rippleDb`, `type`, `f1`, `f2`, `Z0`, `firstElement`). A missing or
//! non-numeric number reads as NaN, so it is refused with the message the
//! TypeScript gave for `undefined`; an absent `rippleDb` means the TypeScript
//! default 0.5 and an absent or null `f2` means `undefined`. Refusals carry the
//! TypeScript error text. A response of -Infinity dB (a transmission zero) has
//! no JSON form and is returned as null.
use super::{Result, input, jnum, num, operation};
use metaclaw_rfdesign::lumped_filter::{
    FilterSpec, IDEAL_RESPONSE_LABEL, LadderElement, ideal_response_db, ladder, prototype,
};
use serde_json::{Value, json};

pub const OPERATIONS: [&str; 4] = ["prototype", "ladder", "response", "design"];
/// Upper bound on one response request; the Filter guide asks for 241 points.
pub const MAX_FREQUENCIES: usize = 100_000;

pub fn handle(body: &Value) -> Result<Value> {
    let op = operation(body)?;
    let i = input(body, "Filter")?;
    Ok(match op {
        "prototype" => {
            let g = prototype(
                &text(&i, "response"),
                num(&i, "order"),
                ripple(&i).unwrap_or(0.5),
            )?;
            json!({ "g": numbers(&g) })
        }
        "ladder" => json!({ "elements": elements(&ladder(&spec(&i)?)?) }),
        "response" => {
            let spec = spec(&i)?;
            json!({ "label": IDEAL_RESPONSE_LABEL, "response_db": response(&spec, &i)? })
        }
        "design" => {
            // The Filter guide's order: the ladder validates the whole
            // specification, then the prototype, then the response curve.
            let spec = spec(&i)?;
            let elements = elements(&ladder(&spec)?);
            let g = prototype(&spec.response, spec.order, spec.ripple_db.unwrap_or(0.5))?;
            json!({
                "g": numbers(&g),
                "elements": elements,
                "label": IDEAL_RESPONSE_LABEL,
                "response_db": response(&spec, &i)?,
            })
        }
        _ => return Err("Unknown filter operation.".into()),
    })
}

/// A non-string reads as "" so it fails the same membership test as
/// `undefined` did in the TypeScript.
fn text(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}
/// `rippleDb`: absent means the TypeScript default; null or a non-number is
/// NaN (the TypeScript refused a present non-finite ripple, null included).
fn ripple(v: &Value) -> Option<f64> {
    v.get("rippleDb").map(|x| x.as_f64().unwrap_or(f64::NAN))
}
/// `f2`: absent or null is `undefined` (`f2 ?? f1`); a non-number is NaN.
fn upper(v: &Value) -> Option<f64> {
    match v.get("f2") {
        None | Some(Value::Null) => None,
        Some(x) => Some(x.as_f64().unwrap_or(f64::NAN)),
    }
}
fn spec(i: &Value) -> Result<FilterSpec> {
    let s = match i.get("spec") {
        Some(s @ Value::Object(_)) => s,
        _ => return Err("Filter specification must be an object.".into()),
    };
    Ok(FilterSpec {
        response: text(s, "response"),
        order: num(s, "order"),
        ripple_db: ripple(s),
        filter_type: text(s, "type"),
        f1: num(s, "f1"),
        f2: upper(s),
        z0: num(s, "Z0"),
        first_element: text(s, "firstElement"),
    })
}
fn response(spec: &FilterSpec, i: &Value) -> Result<Vec<Value>> {
    let frequencies = i
        .get("frequencies")
        .and_then(Value::as_array)
        .ok_or_else(|| "Response frequencies must be a list.".to_string())?;
    if frequencies.len() > MAX_FREQUENCIES {
        return Err(format!(
            "At most {MAX_FREQUENCIES} response frequencies per request."
        ));
    }
    frequencies
        .iter()
        .map(|f| ideal_response_db(spec, f.as_f64().unwrap_or(f64::NAN)).map(jnum))
        .collect()
}
fn numbers(values: &[f64]) -> Vec<Value> {
    values.iter().copied().map(jnum).collect()
}
fn elements(ladder: &[LadderElement]) -> Vec<Value> {
    ladder
        .iter()
        .map(|e| {
            let mut v = json!({
                "name": e.name,
                "kind": e.kind,
                "topology": e.topology,
                "connection": e.connection,
            });
            if let Some(l) = e.l {
                v["L"] = jnum(l);
            }
            if let Some(c) = e.c {
                v["C"] = jnum(c);
            }
            v
        })
        .collect()
}

#[cfg(test)]
mod tests {
    //! Parity through the route against the table generated from the
    //! TypeScript original (thresholds frozen by lane web075b on
    //! 2026-12-03T02:29:07.439-08:00 before this code was written).
    use crate::rfic_math::{SCHEMA, dispatch};
    use serde_json::{Map, Value, json};

    fn table() -> Value {
        serde_json::from_str(include_str!(
            "../../../metaclaw-rfdesign/tests/lumped_filter_original.json"
        ))
        .unwrap()
    }
    /// The table writes non-finite numbers as "NaN", "Infinity", "-Infinity".
    fn ts_num(v: &Value) -> f64 {
        match v.as_str() {
            Some("NaN") => f64::NAN,
            Some("Infinity") => f64::INFINITY,
            Some("-Infinity") => f64::NEG_INFINITY,
            _ => v
                .as_f64()
                .unwrap_or_else(|| panic!("expected a number, got {v}")),
        }
    }
    fn close(wire: f64, ts: f64, abs: f64) -> bool {
        (wire - ts).abs() <= 1e-12 * wire.abs().max(ts.abs()) + abs
    }
    fn call(operation: &str, input: Value) -> Result<Value, String> {
        dispatch(
            "filter",
            true,
            json!({ "operation": operation, "input": input }),
        )
        .map(|reply| {
            assert_eq!(reply["schema"], SCHEMA);
            assert_eq!(reply["family"], "filter");
            assert_eq!(reply["operation"], operation);
            assert_eq!(reply["physical_rf_qualified"], false);
            reply["result"].clone()
        })
    }
    fn assert_numbers(wire: &Value, ts: &[Value], context: &str) {
        let wire = wire
            .as_array()
            .unwrap_or_else(|| panic!("{context}: {wire}"));
        assert_eq!(wire.len(), ts.len(), "{context}");
        for (i, (w, t)) in wire.iter().zip(ts).enumerate() {
            let w = w
                .as_f64()
                .unwrap_or_else(|| panic!("{context}[{i}]: wire {w}"));
            assert!(
                close(w, ts_num(t), 0.0),
                "{context}[{i}]: wire {w}, TypeScript {t}"
            );
        }
    }
    fn assert_elements(wire: &Value, ts: &[Value], context: &str) {
        let wire = wire
            .as_array()
            .unwrap_or_else(|| panic!("{context}: {wire}"));
        assert_eq!(wire.len(), ts.len(), "{context}");
        for (i, (w, t)) in wire.iter().zip(ts).enumerate() {
            let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
            assert_eq!(keys(w), keys(t), "{context}, element {i} keys");
            for field in ["name", "kind", "topology", "connection"] {
                assert_eq!(w[field], t[field], "{context}, element {i}, {field}");
            }
            for field in ["L", "C"] {
                if let Some(t) = t.get(field) {
                    let w = w[field]
                        .as_f64()
                        .unwrap_or_else(|| panic!("{context}, element {i}, {field}"));
                    assert!(
                        close(w, ts_num(t), 0.0),
                        "{context}, element {i}, {field}: wire {w}, TypeScript {t}"
                    );
                }
            }
        }
    }
    fn assert_response(wire: &Value, ts: &[Value], context: &str) {
        let wire = wire
            .as_array()
            .unwrap_or_else(|| panic!("{context}: {wire}"));
        assert_eq!(wire.len(), ts.len(), "{context}");
        for (i, (w, t)) in wire.iter().zip(ts).enumerate() {
            match (w, ts_num(t)) {
                (Value::Null, t) => {
                    assert_eq!(t, f64::NEG_INFINITY, "{context}[{i}]: null for {t}")
                }
                (w, t) => {
                    let w = w
                        .as_f64()
                        .unwrap_or_else(|| panic!("{context}[{i}]: wire {w}"));
                    assert!(
                        close(w, t, 1e-12),
                        "{context}[{i}]: wire {w}, TypeScript {t}"
                    );
                }
            }
        }
    }
    // Table inputs go on the wire unchanged. A non-finite number cannot be
    // written in JSON; the table holds it as its string name, which the route
    // reads as NaN, and the TypeScript outcome must still be reproduced.

    #[test]
    fn prototype_route_matches_the_typescript_original() {
        let table = table();
        let cases = table["prototype"].as_array().unwrap();
        assert_eq!(cases.len(), 63);
        for (index, case) in cases.iter().enumerate() {
            let i = &case["input"];
            let context = format!("prototype case {index}, input {i}");
            let input = json!({ "response": i["kind"], "order": i["n"], "rippleDb": i["ripple"] });
            match (
                case.get("value"),
                case.get("error"),
                call("prototype", input),
            ) {
                (Some(ts), None, Ok(wire)) => {
                    assert_numbers(&wire["g"], ts.as_array().unwrap(), &context)
                }
                (None, Some(ts), Err(wire)) => assert_eq!(wire, ts.as_str().unwrap(), "{context}"),
                (_, _, wire) => panic!("{context}: route gave {wire:?}, TypeScript {case}"),
            }
        }
    }

    #[test]
    fn ladder_route_matches_the_typescript_original() {
        let table = table();
        let cases = table["ladder"].as_array().unwrap();
        assert_eq!(cases.len(), 271);
        for (index, case) in cases.iter().enumerate() {
            let i = &case["input"];
            let context = format!("ladder case {index}, input {i}");
            match (
                case.get("value"),
                case.get("error"),
                call("ladder", json!({ "spec": i })),
            ) {
                (Some(ts), None, Ok(wire)) => {
                    assert_elements(&wire["elements"], ts.as_array().unwrap(), &context)
                }
                (None, Some(ts), Err(wire)) => assert_eq!(wire, ts.as_str().unwrap(), "{context}"),
                (_, _, wire) => panic!("{context}: route gave {wire:?}, TypeScript {case}"),
            }
        }
    }

    #[test]
    fn response_route_matches_the_typescript_original() {
        let table = table();
        let cases = table["response"].as_array().unwrap();
        assert_eq!(cases.len(), 68);
        // 900 frequency points in all: 896 answered, 4 refused (one each).
        let mut points = 0;
        for (index, case) in cases.iter().enumerate() {
            let i = &case["input"];
            points += i["frequencies"].as_array().unwrap().len();
            let context = format!("response case {index}, input {i}");
            let input = json!({ "spec": i["spec"].clone(), "frequencies": i["frequencies"] });
            match (
                case.get("value"),
                case.get("error"),
                call("response", input),
            ) {
                (Some(ts), None, Ok(wire)) => {
                    assert_eq!(wire["label"], "ideal prototype response (analytical)");
                    assert_response(&wire["response_db"], ts.as_array().unwrap(), &context);
                }
                (None, Some(ts), Err(wire)) => assert_eq!(wire, ts.as_str().unwrap(), "{context}"),
                (_, _, wire) => panic!("{context}: route gave {wire:?}, TypeScript {case}"),
            }
        }
        assert_eq!(points, 900);
    }

    /// `design` returns what the Filter guide computes in one call: ladder,
    /// prototype and response, each equal to its own operation's reply.
    #[test]
    fn design_combines_the_three_operations_in_the_guide_order() {
        let spec = json!({ "response": "chebyshev", "order": 5, "rippleDb": 0.5, "type": "bandpass",
            "f1": 2.3e9, "f2": 2.5e9, "Z0": 50, "firstElement": "shunt" });
        let frequencies = json!([0.0, 1e9, 2.3e9, 2.4e9, 2.5e9, 4e9]);
        let design = call(
            "design",
            json!({ "spec": spec, "frequencies": frequencies }),
        )
        .unwrap();
        let ladder = call("ladder", json!({ "spec": spec })).unwrap();
        let response = call(
            "response",
            json!({ "spec": spec, "frequencies": frequencies }),
        )
        .unwrap();
        let prototype = call(
            "prototype",
            json!({ "response": "chebyshev", "order": 5, "rippleDb": 0.5 }),
        )
        .unwrap();
        assert_eq!(design["elements"], ladder["elements"]);
        assert_eq!(design["response_db"], response["response_db"]);
        assert_eq!(design["g"], prototype["g"]);
        assert_eq!(design["label"], response["label"]);
        assert_eq!(
            design["response_db"][0],
            Value::Null,
            "DC is a transmission zero of a band-pass"
        );
        // The ladder is validated before the response frequencies.
        let bad = json!({ "spec": { "response": "butterworth", "order": 3, "type": "lowpass", "f1": 1e9,
            "Z0": 50, "firstElement": "sideways" }, "frequencies": [-1.0] });
        assert_eq!(
            call("design", bad).unwrap_err(),
            "First element must be series or shunt."
        );
        let bad_frequency = json!({ "spec": spec, "frequencies": [1e9, -1.0] });
        assert_eq!(
            call("design", bad_frequency).unwrap_err(),
            "Response frequency must be finite and non-negative."
        );
    }

    #[test]
    fn wire_forms_of_absent_and_malformed_fields_match_the_typescript() {
        let base = json!({ "response": "chebyshev", "order": 3, "type": "lowpass", "f1": 1e9, "Z0": 50,
            "firstElement": "series" });
        // Absent rippleDb is the TypeScript default 0.5.
        let mut with_default = base.as_object().unwrap().clone();
        with_default.insert("rippleDb".into(), json!(0.5));
        assert_eq!(
            call("ladder", json!({ "spec": base })).unwrap(),
            call("ladder", json!({ "spec": Value::Object(with_default) })).unwrap()
        );
        // null rippleDb was refused by the TypeScript (Number.isFinite(null) is false).
        let mut null_ripple: Map<String, Value> = base.as_object().unwrap().clone();
        null_ripple.insert("rippleDb".into(), Value::Null);
        assert_eq!(
            call("ladder", json!({ "spec": Value::Object(null_ripple) })).unwrap_err(),
            "Chebyshev ripple must be from 0.01 to 3 dB."
        );
        // A missing order reads as undefined.
        let mut no_order = base.as_object().unwrap().clone();
        no_order.remove("order");
        assert_eq!(
            call("ladder", json!({ "spec": Value::Object(no_order) })).unwrap_err(),
            "Filter order must be an integer from 1 to 9."
        );
        // A null f2 is undefined; a band-pass then needs it.
        let mut band = base.as_object().unwrap().clone();
        band.insert("type".into(), json!("bandpass"));
        band.insert("f2".into(), Value::Null);
        assert_eq!(
            call("ladder", json!({ "spec": Value::Object(band) })).unwrap_err(),
            "Upper band edge must be above the lower band edge."
        );
        assert_eq!(
            call("ladder", json!({})).unwrap_err(),
            "Filter specification must be an object."
        );
        assert_eq!(
            call("response", json!({ "spec": base })).unwrap_err(),
            "Response frequencies must be a list."
        );
        assert_eq!(
            call("synthesize", json!({})).unwrap_err(),
            "Unknown filter operation."
        );
        assert_eq!(
            dispatch("filter", true, json!({ "operation": "ladder", "input": 3 })).unwrap_err(),
            "Filter input must be an object."
        );
        assert!(
            dispatch("filter", false, json!({})).is_err(),
            "the family is POST only"
        );
        let too_many = vec![1e9; super::MAX_FREQUENCIES + 1];
        assert!(call("response", json!({ "spec": base, "frequencies": too_many })).is_err());
    }

    #[test]
    fn capabilities_list_the_filter_family() {
        let caps = crate::rfic_math::capabilities();
        assert_eq!(caps["families"]["filter"], json!(super::OPERATIONS));
    }
}
