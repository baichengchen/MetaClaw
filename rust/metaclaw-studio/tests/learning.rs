//! Public Learning API: registry, calculations, refusals, rendering and the
//! differential comparison against `tests/learning-original.mjs`.
use metaclaw_studio::learning::{calculate, defaults, invoke, methods, parameter, render};
use serde_json::{Value, json};

#[test]
fn every_registered_method_calculates_its_original_defaults() {
    let registry = methods();
    let list = registry.as_array().expect("method array");
    assert_eq!(list.len(), 12);
    for m in list {
        let id = m["id"].as_str().unwrap();
        let input = defaults(id).unwrap();
        let c = calculate(id, &input).unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_eq!(c["schema"], "metahz.learning-calculation/1");
        assert_eq!(c["method_version"], m["version"]);
        assert_eq!(c["physical_qualified"], false);
        assert_eq!(c["limitations"], m["domain"]);
        assert_eq!(c["inputs"], input);
        let html = render(id, &input, Some(&c), None);
        assert!(html.contains("id=\"learning-method\"") && html.contains("data-action=\"learning-calculate\""));
        for field in m["inputs"].as_array().unwrap() {
            let key = field["key"].as_str().unwrap();
            assert!(html.contains(&format!("data-learning-parameter=\"{key}\"")), "{id} {key}");
        }
        for e in m["equations"].as_array().unwrap() {
            assert!(html.contains(&format!("data-learning-equation=\"{}\"", e["id"].as_str().unwrap())));
        }
    }
}

#[test]
fn edited_parameters_flow_through_si_conversion_and_refusal() {
    let mut input = defaults("divider.equal-wilkinson").unwrap();
    input["fHz"] = parameter("divider.equal-wilkinson", "fHz", "300").unwrap();
    let error = calculate("divider.equal-wilkinson", &input).unwrap_err();
    assert_eq!(error, "Wilkinson lesson requires 0 < f/f0 <= 4");
    let html = render("divider.equal-wilkinson", &input, None, Some(&error));
    assert!(html.contains("value=\"300\"") && html.contains("Wilkinson lesson requires 0 &lt; f/f0 &lt;= 4"));
    let request = json!({"method_id":"line.lossless","method_version":"6.0.0","inputs":{},"component_values":{"L1":1e-9}});
    assert_eq!(invoke(&request).unwrap_err(), "Unknown circuit component L1");
}

/// Numbers agree to 1e-9 relative, or are both below 1e-13 (cancellation noise).
/// dB values below −200 dB, or null for an exact zero, are the same numerical null.
fn compare(path: &str, rust: &Value, original: &Value, errors: &mut Vec<String>) {
    let db_path = path.ends_with("Db") || path.ends_with("_db");
    let null_db = |v: &Value| v.is_null() || v.as_f64().is_some_and(|x| x < -200.0);
    match (rust, original) {
        _ if db_path && null_db(rust) && null_db(original) => {}
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            let ok = (a - b).abs() <= 1e-9 * a.abs().max(b.abs()) || (a.abs() <= 1e-13 && b.abs() <= 1e-13);
            if !ok {
                errors.push(format!("{path}: rust {a:e} original {b:e}"));
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                compare(&format!("{path}[{i}]"), x, y, errors);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            for (k, x) in a {
                match b.get(k) {
                    Some(y) => compare(&format!("{path}.{k}"), x, y, errors),
                    None => errors.push(format!("{path}.{k}: present only in rust")),
                }
            }
            for k in b.keys().filter(|k| !a.contains_key(*k)) {
                errors.push(format!("{path}.{k}: present only in original"));
            }
        }
        (a, b) if a == b => {}
        (a, b) => errors.push(format!("{path}: rust {a} original {b}")),
    }
}

/// Run `node tests/learning-original.mjs > oracle.json`, then
/// `METACLAW_LEARNING_ORACLE=oracle.json cargo test --test learning -- --ignored`.
#[test]
#[ignore = "requires METACLAW_LEARNING_ORACLE output of tests/learning-original.mjs"]
fn rust_matches_original_shared_evaluator() {
    let path = std::env::var("METACLAW_LEARNING_ORACLE").expect("METACLAW_LEARNING_ORACLE must name the oracle JSON");
    let oracle: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("oracle file")).expect("oracle JSON");
    assert_eq!(oracle["schema"], "metaclaw.learning-original-oracle/1");
    let mut errors = Vec::new();
    let cases = oracle["cases"].as_array().expect("cases");
    assert!(!cases.is_empty());
    for case in cases {
        let method = case["method"].as_str().unwrap();
        let label = format!("{method} {}", case["input"]);
        match calculate(method, &case["input"]) {
            Ok(rust) => compare(&label, &rust, &case["result"], &mut errors),
            Err(e) => errors.push(format!("{label}: rust refused: {e}")),
        }
    }
    for case in oracle["refusals"].as_array().expect("refusals") {
        let method = case["method"].as_str().unwrap();
        let label = format!("{method} {}", case["input"]);
        match calculate(method, &case["input"]) {
            Ok(_) => errors.push(format!("{label}: rust accepted an original refusal")),
            Err(e) if e == case["error"].as_str().unwrap_or("") => {}
            Err(e) => errors.push(format!("{label}: rust {e:?} original {:?}", case["error"])),
        }
    }
    for case in oracle["invocations"].as_array().expect("invocations") {
        let label = case["request"].to_string();
        match invoke(&case["request"]) {
            Ok(rust) => compare(&label, &rust, &case["result"], &mut errors),
            Err(e) => errors.push(format!("{label}: rust refused: {e}")),
        }
    }
    assert!(errors.is_empty(), "{} differences:\n{}", errors.len(), errors.iter().take(60).cloned().collect::<Vec<_>>().join("\n"));
}
