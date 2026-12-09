use metaclaw_rfdesign::lumped_filter::{ideal_response_db, ladder, prototype, FilterSpec};
use serde_json::Value;

fn table() -> Value {
    serde_json::from_str(include_str!("lumped_filter_original.json")).unwrap()
}

fn num(v: &Value) -> f64 {
    match v.as_str() {
        Some("NaN") => f64::NAN,
        Some("Infinity") => f64::INFINITY,
        Some("-Infinity") => f64::NEG_INFINITY,
        _ => v.as_f64().unwrap_or_else(|| panic!("expected a number, got {v}")),
    }
}

fn spec(v: &Value) -> FilterSpec {
    FilterSpec {
        response: v["response"].as_str().unwrap().into(),
        order: num(&v["order"]),
        ripple_db: v.get("rippleDb").map(num),
        filter_type: v["type"].as_str().unwrap().into(),
        f1: num(&v["f1"]),
        f2: v.get("f2").map(num),
        z0: num(&v["Z0"]),
        first_element: v["firstElement"].as_str().unwrap().into(),
    }
}

fn close(rust: f64, ts: f64, abs: f64) -> bool {
    if rust.is_finite() && ts.is_finite() {
        (rust - ts).abs() <= 1e-12 * rust.abs().max(ts.abs()) + abs
    } else {
        rust == ts || (rust.is_nan() && ts.is_nan())
    }
}

#[test]
fn prototype_matches_the_typescript_original() {
    let table = table();
    for (index, case) in table["prototype"].as_array().unwrap().iter().enumerate() {
        let input = &case["input"];
        let context = format!("prototype case {index}, input {input}");
        let actual = prototype(
            input["kind"].as_str().unwrap(),
            num(&input["n"]),
            num(&input["ripple"]),
        );
        match (case.get("value"), case.get("error"), actual) {
            (Some(expected), None, Ok(actual)) => {
                let expected = expected.as_array().unwrap();
                assert_eq!(actual.len(), expected.len(), "{context}");
                for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
                    assert!(
                        close(actual, num(expected), 0.0),
                        "{context}, g{i}: Rust {actual}, TypeScript {expected}"
                    );
                }
            }
            (None, Some(expected), Err(actual)) => {
                assert_eq!(actual, expected.as_str().unwrap(), "{context}");
            }
            (_, _, actual) => panic!("{context}: got {actual:?}, expected {case}"),
        }
    }
}

#[test]
fn ladder_matches_the_typescript_original() {
    let table = table();
    for (index, case) in table["ladder"].as_array().unwrap().iter().enumerate() {
        let input = &case["input"];
        let context = format!("ladder case {index}, input {input}");
        match (case.get("value"), case.get("error"), ladder(&spec(input))) {
            (Some(expected), None, Ok(actual)) => {
                let expected = expected.as_array().unwrap();
                assert_eq!(actual.len(), expected.len(), "{context}");
                for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
                    for (field, actual) in [
                        ("name", actual.name.as_str()),
                        ("kind", actual.kind),
                        ("topology", actual.topology),
                        ("connection", actual.connection),
                    ] {
                        assert_eq!(
                            actual,
                            expected[field].as_str().unwrap(),
                            "{context}, element {i}, {field}"
                        );
                    }
                    for (field, actual) in [("L", actual.l), ("C", actual.c)] {
                        let expected = expected.get(field).map(num);
                        match (actual, expected) {
                            (Some(actual), Some(expected)) => assert!(
                                close(actual, expected, 0.0),
                                "{context}, element {i}, {field}: Rust {actual}, TypeScript {expected}"
                            ),
                            _ => assert_eq!(actual, expected, "{context}, element {i}, {field}"),
                        }
                    }
                }
            }
            (None, Some(expected), Err(actual)) => {
                assert_eq!(actual, expected.as_str().unwrap(), "{context}");
            }
            (_, _, actual) => panic!("{context}: got {actual:?}, expected {case}"),
        }
    }
}

#[test]
fn ideal_response_matches_the_typescript_original() {
    let table = table();
    for (index, case) in table["response"].as_array().unwrap().iter().enumerate() {
        let input = &case["input"];
        let context = format!("response case {index}, input {input}");
        let spec = spec(&input["spec"]);
        let frequencies = input["frequencies"].as_array().unwrap();
        match (case.get("value"), case.get("error")) {
            (Some(expected), None) => {
                let expected = expected.as_array().unwrap();
                assert_eq!(frequencies.len(), expected.len(), "{context}");
                for (i, (frequency, expected)) in frequencies.iter().zip(expected).enumerate() {
                    let actual = ideal_response_db(&spec, num(frequency))
                        .unwrap_or_else(|error| panic!("{context}, frequency {i}: {error}"));
                    assert!(
                        close(actual, num(expected), 1e-12),
                        "{context}, frequency {i}: Rust {actual}, TypeScript {expected}"
                    );
                }
            }
            (None, Some(expected)) => {
                assert_eq!(frequencies.len(), 1, "{context}");
                assert_eq!(
                    ideal_response_db(&spec, num(&frequencies[0])),
                    Err(expected.as_str().unwrap().into()),
                    "{context}"
                );
            }
            _ => panic!("{context}: expected exactly one of value or error, got {case}"),
        }
    }
}

#[test]
fn table_covers_every_case() {
    let table = table();
    assert_eq!(table["schema"], "metahz.lumped-filter-original/1");
    assert_eq!(table["prototype"].as_array().unwrap().len(), 63);
    assert_eq!(table["ladder"].as_array().unwrap().len(), 271);
    assert_eq!(table["response"].as_array().unwrap().len(), 68);
}
