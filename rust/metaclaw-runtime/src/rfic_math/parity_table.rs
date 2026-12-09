//! Test-only access to the WEB-075 lane web075c reference table
//! (`parity/web075c_original.json`, written by `parity/web075c_original.mjs`
//! from the TypeScript originals).
//!
//! Thresholds frozen 2026-12-04T01:49:06.919-08:00, before the Rust ports were
//! written: |rust - ts| <= 1e-12 * max(|rust|, |ts|) + abs, with abs = 1e-12 for
//! dB and degrees, 1e-15 for Legendre nodes/weights, metres, |S11| and currents,
//! 0 for frequencies and zero-crossing frequencies; sweep frequencies, indices,
//! counts, booleans, strings, key sets, list lengths and error text exact; a
//! TypeScript non-finite number must arrive as null.
use crate::rfic_math::{SCHEMA, dispatch};
use serde_json::{Value, json};
use std::sync::OnceLock;

pub const DB: f64 = 1e-12;
pub const DEG: f64 = 1e-12;
pub const FINE: f64 = 1e-15;
pub const EXACT: f64 = 0.0;

pub fn table() -> &'static Value {
    static TABLE: OnceLock<Value> = OnceLock::new();
    TABLE.get_or_init(|| {
        let table: Value = serde_json::from_str(include_str!("parity/web075c_original.json"))
            .expect("parity table is JSON");
        assert_eq!(table["schema"], "metahz.web075c-original/1");
        table
    })
}

/// The cases of one operation; the count pins the table that was reviewed.
pub fn cases(name: &str, count: usize) -> &'static [Value] {
    let cases = table()[name]
        .as_array()
        .unwrap_or_else(|| panic!("table has no {name}"));
    assert_eq!(cases.len(), count, "{name} case count");
    cases
}

/// The table writes non-finite numbers as "NaN", "Infinity", "-Infinity".
pub fn ts_num(v: &Value) -> f64 {
    match v.as_str() {
        Some("NaN") => f64::NAN,
        Some("Infinity") => f64::INFINITY,
        Some("-Infinity") => f64::NEG_INFINITY,
        _ => v
            .as_f64()
            .unwrap_or_else(|| panic!("expected a number, got {v}")),
    }
}

pub fn close(wire: f64, ts: f64, abs: f64) -> bool {
    (wire - ts).abs() <= 1e-12 * wire.abs().max(ts.abs()) + abs
}

/// One number: a TypeScript non-finite value must arrive as null.
pub fn assert_number(wire: &Value, ts: &Value, abs: f64, context: &str) {
    let t = ts_num(ts);
    if !t.is_finite() {
        assert_eq!(wire, &Value::Null, "{context}: TypeScript {ts}");
        return;
    }
    let w = wire
        .as_f64()
        .unwrap_or_else(|| panic!("{context}: wire {wire}, TypeScript {ts}"));
    assert!(close(w, t, abs), "{context}: wire {w}, TypeScript {t}");
}

pub fn assert_numbers(wire: &Value, ts: &Value, abs: f64, context: &str) {
    let (w, t) = (wire.as_array(), ts.as_array());
    let (Some(w), Some(t)) = (w, t) else {
        panic!("{context}: wire {wire}, TypeScript {ts}")
    };
    assert_eq!(w.len(), t.len(), "{context}: length");
    for (i, (w, t)) in w.iter().zip(t).enumerate() {
        assert_number(w, t, abs, &format!("{context}[{i}]"));
    }
}

/// Objects with the same keys; each named field compared as a number.
pub fn assert_record(wire: &Value, ts: &Value, fields: &[(&str, f64)], context: &str) {
    let keys = |v: &Value| {
        let mut k: Vec<String> = v
            .as_object()
            .unwrap_or_else(|| panic!("{context}: {v}"))
            .keys()
            .cloned()
            .collect();
        k.sort();
        k
    };
    assert_eq!(keys(wire), keys(ts), "{context}: keys");
    for (field, abs) in fields {
        assert_number(
            &wire[*field],
            &ts[*field],
            *abs,
            &format!("{context}.{field}"),
        );
    }
}

pub fn call(family: &str, operation: &str, input: Value) -> Result<Value, String> {
    dispatch(
        family,
        true,
        json!({ "operation": operation, "input": input }),
    )
    .map(|reply| {
        assert_eq!(reply["schema"], SCHEMA);
        assert_eq!(reply["family"], family);
        assert_eq!(reply["operation"], operation);
        assert_eq!(reply["physical_rf_qualified"], false);
        reply["result"].clone()
    })
}

/// Runs every case through the route: a TypeScript value must be answered and
/// is handed to `check`; a TypeScript error must be refused with its text.
pub fn each(
    family: &str,
    operation: &str,
    cases: &[Value],
    check: impl Fn(&Value, &Value, &str),
) -> (usize, usize) {
    let (mut answered, mut refused) = (0, 0);
    for (index, case) in cases.iter().enumerate() {
        let context = format!("{operation} case {index}, input {}", case["input"]);
        match (
            case.get("value"),
            case.get("error"),
            call(family, operation, case["input"].clone()),
        ) {
            (Some(ts), None, Ok(wire)) => {
                check(&wire, ts, &context);
                answered += 1;
            }
            (None, Some(ts), Err(wire)) => {
                assert_eq!(wire, ts.as_str().unwrap(), "{context}");
                refused += 1;
            }
            (_, _, wire) => panic!("{context}: route gave {wire:?}, TypeScript {case}"),
        }
    }
    (answered, refused)
}
