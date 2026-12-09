//! Rust/Python parity for CPML profile resolution, per-face CPML layers and
//! the HARP-027 exterior admission report.
//!
//! Fixtures: tests/fixtures/cpml_admission/*.json, written by
//! tools/gen_cpml_admission_fixtures.py from the retained Python functions.
//! JSON records are compared exactly: identical keys, identical JSON number
//! kinds (integer vs float) and floats compared with `==`, i.e. bitwise up to
//! the sign of zero. The CPML coefficient arrays involve `ln`, `powf` and
//! `exp`, whose last-ulp results may differ between numpy and the Rust/C
//! runtime; they are compared with a maximum relative difference <= 1e-12
//! (exact equality where the Python value is zero).
use std::path::PathBuf;

use metaclaw_harp::cpml_admission::{
    CpmlCase, admit_exterior, admitted_cpml_settings, effective_cpml_settings, face_cpml_layers,
};
use metaclaw_harp::physical::{PhysicalMesh, cpml_profiles};
use serde_json::Value;

fn fixture(name: &str) -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/cpml_admission")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("fixture written by the generator");
    let value: Value = serde_json::from_str(&text).expect("fixture JSON");
    assert_eq!(value["schema"], "metaclaw.harp-cpml-admission-parity/1");
    value["rows"].as_array().expect("fixture rows").clone()
}

fn scene_axes(scene: &Value) -> [Vec<f64>; 3] {
    ["x", "y", "z"].map(|a| {
        scene["mesh"]["axes_m"][a]
            .as_array()
            .expect("axis")
            .iter()
            .map(|v| v.as_f64().expect("axis value"))
            .collect()
    })
}

/// Exact structural comparison; collects every mismatching path.
fn diff(path: &str, actual: &Value, expected: &Value, out: &mut Vec<String>) {
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            for (key, x) in a {
                match e.get(key) {
                    Some(y) => diff(&format!("{path}.{key}"), x, y, out),
                    None => out.push(format!("{path}.{key}: only in Rust")),
                }
            }
            for key in e.keys().filter(|k| !a.contains_key(*k)) {
                out.push(format!("{path}.{key}: only in Python"));
            }
        }
        (Value::Array(a), Value::Array(e)) => {
            if a.len() != e.len() {
                out.push(format!("{path}: length {} != {}", a.len(), e.len()));
                return;
            }
            for (i, (x, y)) in a.iter().zip(e).enumerate() {
                diff(&format!("{path}[{i}]"), x, y, out);
            }
        }
        (Value::Number(a), Value::Number(e)) => {
            // Integer/float kinds must agree, and values must be equal.
            if a.is_f64() != e.is_f64() || a != e {
                out.push(format!("{path}: {a} != {e}"));
            }
        }
        _ => {
            if actual != expected {
                out.push(format!("{path}: {actual} != {expected}"));
            }
        }
    }
}

fn assert_same(context: &str, actual: &Value, expected: &Value) {
    let mut mismatches = Vec::new();
    diff("", actual, expected, &mut mismatches);
    assert!(
        mismatches.is_empty(),
        "{context}: {} mismatches, first: {:?}",
        mismatches.len(),
        &mismatches[..mismatches.len().min(8)]
    );
    assert_eq!(actual, expected, "{context}");
}

#[test]
fn admit_exterior_records_equal_python() {
    let rows = fixture("admit_exterior.json");
    assert!(rows.len() >= 100);
    let mut admitted = 0;
    for row in &rows {
        let name = row["name"].as_str().unwrap();
        let result = admit_exterior(&row["scene"], &row["settings"]);
        assert_same(name, &result.as_dict(), &row["expected"]);
        assert_eq!(result.admitted, result.reasons.is_empty(), "{name}");
        admitted += usize::from(result.admitted);
    }
    // Both verdicts are exercised.
    assert!(admitted > 0 && admitted < rows.len());
}

#[test]
fn case_resolution_records_equal_python() {
    let rows = fixture("cases.json");
    assert_eq!(rows.len(), 10);
    for row in &rows {
        let name = row["name"].as_str().unwrap();
        let expected = &row["expected"];
        let case = CpmlCase::from_case(&row["case"]).unwrap();
        let axes = scene_axes(case.scene);

        let layers = face_cpml_layers(&case).unwrap();
        assert_same(
            &format!("{name}: face layers"),
            &serde_json::json!(layers),
            &expected["face_layers"],
        );

        let (parameters, effective) = effective_cpml_settings(&case, &axes).unwrap();
        assert_same(
            &format!("{name}: effective parameters"),
            &parameters.record,
            &expected["effective"]["parameters"],
        );
        assert_same(
            &format!("{name}: effective record"),
            &effective,
            &expected["effective"]["record"],
        );

        let admitted = admitted_cpml_settings(&case, &axes).unwrap();
        let python = &expected["admitted"];
        assert_same(
            &format!("{name}: admitted parameters"),
            &admitted.parameters.record,
            &python["parameters"],
        );
        assert_same(
            &format!("{name}: admitted record"),
            &admitted.effective,
            &python["record"],
        );
        assert_same(
            &format!("{name}: admission"),
            &admitted.admission.as_dict(),
            &python["admission"],
        );
        assert_eq!(admitted.layers, layers, "{name}");
        let s = admitted.parameters.settings;
        let numeric = |key: &str| python["parameters"][key].as_f64().unwrap();
        assert_eq!(
            [s.grading_order, s.kappa, s.alpha_rate, s.reflection],
            ["grading_order", "kappa", "alpha_rate", "reflection"].map(numeric),
            "{name}: numeric parameters"
        );
        match expected["enforce_error"].as_str() {
            Some(message) => {
                assert_eq!(admitted.require_admitted().unwrap_err(), message, "{name}")
            }
            None => admitted.require_admitted().unwrap(),
        }
    }
}

#[test]
fn cpml_profiles_with_resolved_layers_match_python() {
    let rows = fixture("cases.json");
    let mut worst_relative: f64 = 0.;
    let mut inexact = 0usize;
    let mut total = 0usize;
    for row in &rows {
        let name = row["name"].as_str().unwrap();
        let case = CpmlCase::from_case(&row["case"]).unwrap();
        let axes = scene_axes(case.scene);
        let admitted = admitted_cpml_settings(&case, &axes).unwrap();
        let mesh = PhysicalMesh::compile(axes, &[], &[], &[]).unwrap();
        let dt = row["dt"].as_f64().unwrap();
        let actual =
            cpml_profiles(&mesh, dt, admitted.layers, admitted.parameters.settings).unwrap();
        let expected: Vec<f64> = row["expected"]["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let shape = &row["expected"]["profiles_shape"];
        assert_eq!(shape[1], 3, "{name}");
        assert_eq!(actual.len(), expected.len(), "{name}: profile rows");
        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            total += 1;
            if a.to_bits() != e.to_bits() {
                inexact += 1;
            }
            if e == 0. {
                assert_eq!(a, 0., "{name}: profile[{i}]");
                continue;
            }
            let relative = ((a - e) / e).abs();
            worst_relative = worst_relative.max(relative);
            assert!(
                relative <= 1e-12,
                "{name}: profile[{i}] {a:e} vs {e:e} (relative {relative:e})"
            );
        }
    }
    println!(
        "cpml profiles: {total} values, {inexact} not bitwise equal, max relative difference {worst_relative:e}"
    );
}

#[test]
fn case_refusals_equal_python_messages() {
    let rows = fixture("errors.json");
    assert_eq!(rows.len(), 16);
    for row in &rows {
        let name = row["name"].as_str().unwrap();
        assert_eq!(row["error_type"], "ValueError", "{name}");
        let case = CpmlCase::from_case(&row["case"]).unwrap();
        let axes = scene_axes(case.scene);
        let error = admitted_cpml_settings(&case, &axes).unwrap_err();
        assert_eq!(error, row["message"].as_str().unwrap(), "{name}");
    }
}
