//! Filter Studio operations (`filter::operations`) against the source's contracts.
//!
//! * Standalone checks use engine candidates evaluated here and the source's literal messages.
//! * `original_python_filter_operations_differential` compares every case written by
//!   `tests/filter-operations-original.py` (exports byte for byte except Touchstone numbers, which are
//!   compared numerically; reports within float tolerance; rejection messages exactly).
use metaclaw_rfdesign::filter::operations::{
    condition_diagnostics, cross_coupling_ablation, export_candidate, import_candidate_geometry, read_candidate_geometry,
    tolerance_monte_carlo, LOSS_CONDUCTOR_FACTORS, LOSS_TAN_D_FACTOR, READBACK_POLYGON_TOL_MM, READBACK_SCHEMA,
};
use metaclaw_rfdesign::filter::{self, evaluate, normalize_spec};
use serde_json::{json, Value};
use std::path::PathBuf;

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn small_cascade() -> Value {
    json!({"f_start_hz": 2.0e9, "f_stop_hz": 3.0e9, "points": 61,
           "topology": {"kind": "cascade", "resonators_per_path": [3]},
           "mask": {"passbands": [{"start_hz": 2.4e9, "stop_hz": 2.5e9}],
                    "stopbands": [{"start_hz": 2.0e9, "stop_hz": 2.2e9, "max_s21_db": -20.0}]}})
}

fn pla_cross() -> Value {
    filter::engine_presets().unwrap()["presets"][4]["spec"].clone()
}

fn max_design_difference(a: &Value, b: &Value) -> f64 {
    let (a, b) = (a.as_object().unwrap(), b.as_object().unwrap());
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    a.iter().map(|(k, v)| (f(v) - f(&b[k])).abs()).fold(0.0, f64::max)
}

#[test]
fn exports_have_the_source_names_types_and_drawings() {
    let spec = normalize_spec(&small_cascade()).unwrap();
    let candidate = evaluate(&spec, None).unwrap();
    let (body, content_type, filename) = export_candidate(&spec, &candidate, "s2p").unwrap();
    assert_eq!((content_type.as_str(), filename.as_str()), ("text/plain; charset=us-ascii", "filter-studio-seed-0.s2p"));
    let text = String::from_utf8(body).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "! MetaClaw Filter Studio two-port S-parameters");
    assert_eq!(lines[1], "! candidate seed-0: Seed from coupling-matrix design equations");
    assert_eq!(lines[2], "! model quasi_static_microstrip_network_from_dimensions; full-wave validation not run");
    assert_eq!(lines[3], "# HZ S RI R 50");
    let rows: Vec<Vec<f64>> = lines[4..].iter().map(|l| l.split(' ').map(|v| v.parse().unwrap()).collect()).collect();
    assert_eq!(rows.len(), candidate["frequencies_hz"].as_array().unwrap().len());
    for (row, (s21_db, fr)) in rows.iter().zip(candidate["s21_db"].as_array().unwrap().iter().zip(candidate["frequencies_hz"].as_array().unwrap())) {
        assert_eq!(row.len(), 9);
        assert!((row[0] - f(fr)).abs() <= 1e-6);
        let db = 10.0 * (row[3] * row[3] + row[4] * row[4]).log10();
        assert!((db - f(s21_db)).abs() <= 1e-5, "{db} vs {s21_db}");
        // Reciprocity: S12 equals S21.
        assert!((row[5] - row[3]).abs() <= 1e-12 && (row[6] - row[4]).abs() <= 1e-12);
    }
    let (svg, content_type, _) = export_candidate(&spec, &candidate, "svg").unwrap();
    let svg = String::from_utf8(svg).unwrap();
    assert_eq!(content_type, "image/svg+xml");
    assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 "));
    assert_eq!(svg.matches("<polygon").count(), candidate["geometry"]["polygons"].as_array().unwrap().len());
    let (dxf, content_type, filename) = export_candidate(&spec, &candidate, "DXF").unwrap();
    let dxf = String::from_utf8(dxf).unwrap();
    assert_eq!((content_type.as_str(), filename.as_str()), ("application/dxf", "filter-studio-seed-0.dxf"));
    assert!(dxf.contains("$INSUNITS") && dxf.ends_with("0\nENDSEC\n0\nEOF\n"));
    assert_eq!(dxf.matches("LWPOLYLINE").count(), candidate["geometry"]["polygons"].as_array().unwrap().len() + 1);
    let (yaml, content_type, filename) = export_candidate(&spec, &candidate, "yaml").unwrap();
    assert_eq!((content_type.as_str(), filename.as_str()), ("application/yaml; charset=utf-8", "filter-studio-seed-0.yaml"));
    let yaml = String::from_utf8(yaml).unwrap();
    assert!(yaml.starts_with("spec:\n  schema: metaclaw.filter-studio.spec/1\n  f_start_hz: 2000000000.0\n"), "{}", &yaml[..200]);
    assert!(yaml.contains("\ncandidate:\n  id: seed-0\n  source: seed\n"));
    assert_eq!(export_candidate(&spec, &candidate, "gds").unwrap_err(), "format must be s2p, yaml, svg or dxf");
    let mut no_design = candidate.clone();
    no_design.as_object_mut().unwrap().remove("design");
    assert_eq!(export_candidate(&spec, &no_design, "s2p").unwrap_err(), "KeyError: 'design'");
    let mut accented = candidate.clone();
    accented["label"] = json!("Évalué");
    assert!(export_candidate(&spec, &accented, "s2p").unwrap_err().starts_with("UnicodeEncodeError: 'ascii' codec"));
}

#[test]
fn yaml_and_dxf_exports_read_back_to_the_drawn_design() {
    for spec in [normalize_spec(&small_cascade()).unwrap(), normalize_spec(&pla_cross()).unwrap()] {
        let candidate = evaluate(&spec, None).unwrap();
        let (yaml, _, _) = export_candidate(&spec, &candidate, "yaml").unwrap();
        if candidate["geometry"]["layout_feasible"] == false {
            let err = read_candidate_geometry(&yaml, "yaml", None).unwrap_err();
            assert!(err.starts_with("the exported layout is not feasible (shortfall "), "{err}");
            continue;
        }
        let report = read_candidate_geometry(&yaml, "yaml", None).unwrap();
        assert_eq!(report["schema"], READBACK_SCHEMA);
        assert_eq!(report["format"], "yaml");
        assert_eq!(report["spec"], spec);
        assert_eq!(report["polygons"], candidate["geometry"]["polygons"].as_array().unwrap().len());
        assert!(f(&report["max_polygon_error_mm"]) <= READBACK_POLYGON_TOL_MM);
        assert!(max_design_difference(&report["design"], &candidate["design"]) <= 2e-5);
        assert!(f(&report["design_record_max_diff_mm"]) <= 2e-5);
        let again = read_candidate_geometry(&yaml, "yaml", Some(&spec)).unwrap();
        assert_eq!(again["design"], report["design"]);
        assert_eq!(import_candidate_geometry(&yaml, "yaml", None).unwrap(), report["design"]);
        let (dxf, _, _) = export_candidate(&spec, &candidate, "dxf").unwrap();
        let from_dxf = read_candidate_geometry(&dxf, "dxf", Some(&spec)).unwrap();
        assert_eq!(from_dxf["format"], "dxf");
        assert!(max_design_difference(&from_dxf["design"], &candidate["design"]) <= 2e-5);
        assert!(from_dxf["design_record_max_diff_mm"].is_null());
        assert_eq!(
            read_candidate_geometry(&dxf, "dxf", None).unwrap_err(),
            "a DXF readback needs the spec (stackup, ports, grid and topology)"
        );
        let mut other = spec.clone();
        other["z0_ohm"] = json!(60.0);
        assert_eq!(
            read_candidate_geometry(&yaml, "yaml", Some(&other)).unwrap_err(),
            "the supplied spec does not match the exported spec"
        );
    }
    assert_eq!(read_candidate_geometry(b"spec: 1\n", "svg", None).unwrap_err(), "format must be yaml or dxf");
}

#[test]
fn malformed_documents_are_rejected_with_the_source_messages() {
    let cases: [(&str, &str); 12] = [
        ("- 1\n- 2\n", "the YAML export must contain spec and candidate mappings"),
        ("spec:\n\tpoints: 1\n", "Line 2: tabs cannot indent YAML"),
        ("spec: {}\nspec: {}\n", "Duplicate mapping key: spec"),
        ("spec: 'abc\n", "Unterminated quoted string"),
        ("spec: .nan\n", "Nonfinite numbers are not permitted"),
        ("spec: &a 1\n", "Tags, anchors, aliases and directives are not supported"),
        ("spec: [1, 2\n", "Unterminated flow collection"),
        ("  spec: 1\n", "Root document must start without indentation"),
        ("spec: 1\n...\nmore: 2\n", "Line 3: unexpected trailing document content"),
        ("{\"spec\": 1, \"spec\": 2}", "Duplicate mapping key: spec"),
        ("{\"spec\": NaN}", "Nonfinite numbers are not permitted"),
        ("spec: \u{1}\n", "Unescaped control character"),
    ];
    for (body, message) in cases {
        assert_eq!(read_candidate_geometry(body.as_bytes(), "yaml", None).unwrap_err(), message, "{body:?}");
    }
    assert_eq!(
        read_candidate_geometry(b"\xff\xfespec: 1\n", "yaml", None).unwrap_err(),
        "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"
    );
    let spec = normalize_spec(&small_cascade()).unwrap();
    let candidate = evaluate(&spec, None).unwrap();
    let (yaml, _, _) = export_candidate(&spec, &candidate, "yaml").unwrap();
    let text = String::from_utf8(yaml).unwrap();
    let moved = text.replacen("role: resonator", "role: copper", 1);
    let err = read_candidate_geometry(moved.as_bytes(), "yaml", None).unwrap_err();
    assert!(err.starts_with("polygon ") && err.ends_with(" has an unknown role 'copper'"), "{err}");
    let (dxf, _, _) = export_candidate(&spec, &candidate, "dxf").unwrap();
    let dxf = String::from_utf8(dxf).unwrap();
    assert_eq!(
        read_candidate_geometry(dxf.replace("\nBOARD\n", "\nOUTLINE\n").as_bytes(), "dxf", Some(&spec)).unwrap_err(),
        "the DXF has no BOARD outline"
    );
    assert_eq!(
        read_candidate_geometry(dxf.replacen("TOP_FEED", "TOP_GROUND", 1).as_bytes(), "dxf", Some(&spec)).unwrap_err(),
        "unknown DXF copper layer TOP_GROUND"
    );
}

#[test]
fn cross_coupling_ablation_keeps_the_candidate_response_with_the_line() {
    let spec = normalize_spec(&pla_cross()).unwrap();
    let candidate = evaluate(&spec, None).unwrap();
    let ablation = cross_coupling_ablation(&spec, &candidate["design"]).unwrap();
    let with = ablation["with_cross"]["s21_db"].as_array().unwrap();
    for (a, b) in with.iter().zip(candidate["s21_db"].as_array().unwrap()) {
        assert!((f(a) - f(b)).abs() <= 1e-9);
    }
    assert!(f(&ablation["max_abs_s21_change_db"]) > 0.0);
    assert!((f(&ablation["with_cross"]["mask_margin_db"]) - f(&candidate["mask_margin_db"])).abs() <= 1e-5);
    assert_eq!(ablation["conditions"][0], "nominal");
    let mut zero = pla_cross();
    zero["robustness"] = json!({"mode": "worst_case", "corners": [{"er_delta": 0.0}]});
    let zero = cross_coupling_ablation(&zero, &candidate["design"]).unwrap();
    for key in ["with_cross", "without_cross"] {
        let margins = zero[key]["condition_margins_db"].as_array().unwrap();
        assert_eq!(margins.len(), 2);
        assert!((f(&margins[0]) - f(&margins[1])).abs() <= 1e-6, "{key}: {margins:?}");
    }
}

#[test]
fn condition_diagnostics_and_monte_carlo_follow_the_source() {
    let spec = normalize_spec(&pla_cross()).unwrap();
    let candidate = evaluate(&spec, None).unwrap();
    let design = &candidate["design"];
    let diag = condition_diagnostics(&spec, design, &[1.0, 1.3], 1.2).unwrap();
    let conditions = 1 + filter::tolerance_corners(false).len();
    assert_eq!(diag["conditions"], conditions);
    assert_eq!(diag["loss"][0]["case"], "conductor loss K=1");
    assert_eq!(diag["loss"][1]["case"], "conductor loss K=1.3");
    assert_eq!(diag["loss"][2]["case"], "tan_d x1.2");
    assert_eq!(diag["loss"][0]["worst_margin_db"], diag["worst_margin_db"]);
    assert!((f(&diag["binding"]["nominal"]["margin_db"]) - f(&candidate["mask_margin_db"])).abs() <= 1e-3);
    let share = &diag["passband_min_path_share_all_conditions"];
    assert!(f(&share["share"]) <= f(&candidate["metrics"]["passband_min_path_power_share"]) + 1e-6);
    assert_eq!(
        condition_diagnostics(&spec, design, &[0.0], LOSS_TAN_D_FACTOR).unwrap_err(),
        "ZeroDivisionError: float division by zero"
    );
    assert_eq!(
        condition_diagnostics(&spec, design, &LOSS_CONDUCTOR_FACTORS[..1], 100.0).unwrap_err(),
        "substrate tan_d must not exceed 0.2"
    );
    let mc = tolerance_monte_carlo(&spec, design, 8, &[0.0, 0.05], 3).unwrap();
    assert_eq!(mc, tolerance_monte_carlo(&spec, design, 8, &[0.0, 0.05], 3).unwrap());
    assert_eq!(mc["samples"], 8);
    assert_eq!(mc["seed"], 3);
    assert_eq!(mc["distribution"], "independent uniform");
    assert_eq!(mc["box"], json!({"er_delta": 0.05, "h_fraction": 0.05, "etch_mm": 0.013}));
    let zero = &mc["with_length_errors"][0];
    assert_eq!(zero["length_error_mm"], 0.0);
    for key in ["pass_fraction", "margin_db_p10", "margin_db_p50"] {
        assert_eq!(zero[key], mc["substrate_and_etch"][key], "{key}");
    }
    assert_eq!(tolerance_monte_carlo(&spec, design, 0, &[], 1).unwrap_err(), "samples must be between 1 and 20000");
    assert_eq!(tolerance_monte_carlo(&spec, design, 2, &[1.5], 1).unwrap_err(), "length_errors_mm must be at most 1");
}

/// First difference between an actual and an original value: identical JSON types (an original
/// `int` stays an integer, a `float` a float), numbers within the tolerance of `tests/filter.rs`.
fn diff(a: &Value, b: &Value, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            if x.is_f64() != y.is_f64() {
                return Some(format!("{path}: {x} and {y} differ in int/float type"));
            }
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            ((x - y).abs() > 2e-5 + 1e-6 * y.abs()).then(|| format!("{path}: {x} != {y}"))
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: length {} != {}", x.len(), y.len()));
            }
            x.iter().zip(y).enumerate().find_map(|(i, (p, q))| diff(p, q, &format!("{path}[{i}]")))
        }
        (Value::Object(x), Value::Object(y)) => {
            let mut keys: Vec<&String> = x.keys().chain(y.keys()).collect();
            keys.sort();
            keys.dedup();
            keys.into_iter().find_map(|k| match (x.get(k), y.get(k)) {
                (Some(p), Some(q)) => diff(p, q, &format!("{path}.{k}")),
                _ => Some(format!("{path}.{k}: present on one side only")),
            })
        }
        _ => (a != b).then(|| format!("{path}: {a} != {b}")),
    }
}

/// Touchstone text: comment and option lines and the frequency column exactly; the twelve-digit
/// S values within 1e-10 (the nodal solve's summation order is not NumPy/BLAS's, so the last
/// printed digit may legitimately differ).
fn diff_touchstone(actual: &str, expected: &str, name: &str) -> Option<String> {
    let (a, b): (Vec<&str>, Vec<&str>) = (actual.lines().collect(), expected.lines().collect());
    if a.len() != b.len() {
        return Some(format!("{name}: {} lines != {}", a.len(), b.len()));
    }
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        if y.starts_with('!') || y.starts_with('#') {
            if x != y {
                return Some(format!("{name}: line {i}: {x:?} != {y:?}"));
            }
            continue;
        }
        let (xs, ys): (Vec<&str>, Vec<&str>) = (x.split(' ').collect(), y.split(' ').collect());
        if xs.len() != ys.len() || xs[0] != ys[0] {
            return Some(format!("{name}: line {i}: {x:?} != {y:?}"));
        }
        for (u, v) in xs[1..].iter().zip(&ys[1..]) {
            let (u, v): (f64, f64) = (u.parse().unwrap(), v.parse().unwrap());
            if (u - v).abs() > 1e-10 {
                return Some(format!("{name}: line {i}: {u} != {v}"));
            }
        }
    }
    None
}

fn hex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
}

const USER_FACING: [&str; 3] = ["StudioSpecError", "YamlError", "NetworkModelError"];

#[test]
#[ignore = "reads original Python oracle files written by tests/filter-operations-original.py; set METACLAW_FILTER_OPERATIONS_ORACLE"]
fn original_python_filter_operations_differential() {
    let root = PathBuf::from(std::env::var("METACLAW_FILTER_OPERATIONS_ORACLE").expect("oracle directory"));
    let index: Value = serde_json::from_slice(&std::fs::read(root.join("INDEX.json")).unwrap()).unwrap();
    let mut failures = Vec::new();
    let mut count = 0;
    for row in index["cases"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let case: Value = serde_json::from_slice(&std::fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let input = &case["input"];
        let spec_opt = || if input["spec"].is_null() { None } else { Some(&input["spec"]) };
        let body = || match input.get("body_hex") {
            Some(h) => hex(h.as_str().unwrap()),
            None => input["body"].as_str().unwrap().as_bytes().to_vec(),
        };
        let numbers = |key: &str| -> Vec<f64> { input[key].as_array().unwrap().iter().map(f).collect() };
        let actual: Result<Value, String> = match case["kind"].as_str().unwrap() {
            "export" => export_candidate(&input["spec"], &input["candidate"], input["fmt"].as_str().unwrap()).map(
                |(body, content_type, filename)| {
                    json!({"body": String::from_utf8(body).unwrap(), "content_type": content_type, "filename": filename})
                },
            ),
            "readback" => read_candidate_geometry(&body(), input["fmt"].as_str().unwrap(), spec_opt()),
            "import" => import_candidate_geometry(&body(), input["fmt"].as_str().unwrap(), spec_opt()),
            "ablation" => cross_coupling_ablation(&input["spec"], &input["design"]),
            "diagnostics" => condition_diagnostics(
                &input["spec"],
                &input["design"],
                &numbers("conductor_factors"),
                f(&input["tan_d_factor"]),
            ),
            "monte_carlo" => tolerance_monte_carlo(
                &input["spec"],
                &input["design"],
                input["samples"].as_i64().unwrap(),
                &numbers("length_errors_mm"),
                input["seed"].as_u64().unwrap(),
            ),
            other => Err(format!("unknown case kind {other}")),
        };
        let problem = match (&actual, case.get("output"), case.get("error")) {
            (Ok(v), Some(expected), _) => {
                if case["kind"] == "export" {
                    let (a, b) = (v["body"].as_str().unwrap(), expected["body"].as_str().unwrap());
                    let body_problem = if expected["filename"].as_str().unwrap().ends_with(".s2p") {
                        diff_touchstone(a, b, name)
                    } else {
                        (a != b).then(|| {
                            let at = a.chars().zip(b.chars()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
                            format!("{name}: body differs from character {at}")
                        })
                    };
                    body_problem
                        .or_else(|| (v["content_type"] != expected["content_type"]).then(|| format!("{name}: content type")))
                        .or_else(|| (v["filename"] != expected["filename"]).then(|| format!("{name}: filename")))
                } else {
                    diff(v, expected, name)
                }
            }
            (Err(e), _, Some(expected)) => {
                let kind = case["error_type"].as_str().unwrap_or("");
                let expected = expected.as_str().unwrap_or("");
                let matches = if USER_FACING.contains(&kind) { e == expected } else { e.starts_with(&format!("{kind}: ")) };
                (!matches).then(|| format!("{name}: error {e:?} != {kind}: {expected:?}"))
            }
            (Ok(_), None, Some(expected)) => Some(format!("{name}: accepted, original rejected with {expected}")),
            (Err(e), Some(_), _) => Some(format!("{name}: rejected with {e:?}, original accepted")),
            _ => Some(format!("{name}: malformed case")),
        };
        failures.extend(problem);
        count += 1;
    }
    std::fs::write(
        root.join("RUST_FILTER_OPERATIONS_DIFFERENTIAL.json"),
        serde_json::to_vec_pretty(&json!({"passed": failures.is_empty(), "cases": count, "failures": failures})).unwrap(),
    )
    .unwrap();
    assert!(failures.is_empty(), "{} failures; first: {:?}", failures.len(), failures.first());
}
