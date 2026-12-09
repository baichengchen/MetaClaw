//! Filter Studio port checks against independent original values.
//!
//! * The retained headline artifact (`research/filter_platform/artifacts/filter-studio-three-path-2g45`) is
//!   original engine output that `python/simulation/test_filterlib_branched_studio.py` asserts the current
//!   Python engine reproduces (s21 and condition margins within 2e-6 dB); the same tolerances apply here.
//! * Hydra-6 mask numbers are the values frozen in `python/simulation/test_filterlib_hydra_pcb.py`.
//! * Rejection messages are the source's literal strings.
//! * `original_python_filter_differential` compares every case written by `tests/filter-original.py`.
use metaclaw_rfdesign::filter::{self, evaluate, normalize_spec, presets, tolerance_corners};
use serde_json::{json, Value};
use std::path::PathBuf;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn artifact(name: &str) -> Value {
    let path = repo().join("research/filter_platform/artifacts/filter-studio-three-path-2g45").join(name);
    serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn assert_all_close(actual: &Value, expected: &Value, atol: f64, what: &str) {
    let (a, b) = (actual.as_array().unwrap(), expected.as_array().unwrap());
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((f(x) - f(y)).abs() <= atol, "{what}[{i}]: {x} != {y} (atol {atol})");
    }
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

#[test]
fn normalize_spec_reproduces_the_retained_headline_spec_and_preset() {
    let spec = artifact("spec.json");
    assert_eq!(normalize_spec(&spec).unwrap(), spec);
    let doc = filter::engine_presets().unwrap();
    assert_eq!(doc["presets"][0]["spec"], spec);
    let cascade = normalize_spec(&small_cascade()).unwrap();
    assert_eq!(cascade["points"], 61);
    assert_eq!(cascade["z0_ohm"], json!(50.0));
    assert_eq!(cascade["substrate"]["id"], "ro4350b-0.508");
    assert_eq!(cascade["topology"]["divider"], json!({"mode": "equal", "split_percent": null}));
    assert_eq!(cascade["topology"]["phase"], json!({"mode": "zero", "deg": null}));
    assert_eq!(cascade["mask"]["passbands"][0]["min_s21_db"], json!(-3.0));
    assert_eq!(cascade["mask"]["passbands"][0]["max_s11_db"], json!(-10.0));
    assert!(cascade.get("robustness").is_none() && cascade.get("seed").is_none());
}

type Mutation = fn(&mut Value);

fn case(mutate: Mutation, message: &'static str) -> (Mutation, &'static str) {
    (mutate, message)
}

#[test]
fn invalid_specs_are_rejected_with_the_source_messages() {
    let cases = vec![
        case(|s| s["extra"] = json!(1), "spec has unknown field(s): extra"),
        case(|s| s["schema"] = json!("x"), "spec.schema must be 'metaclaw.filter-studio.spec/1'"),
        case(|s| s["f_start_hz"] = json!(1e8), "f_start_hz must be at least 3e+08"),
        case(|s| s["f_stop_hz"] = json!(2.0e9), "f_stop_hz must be greater than f_start_hz"),
        case(|s| s["f_stop_hz"] = json!(13.0e9), "f_stop_hz must be at most 1.2e+10"),
        case(|s| s["f_stop_hz"] = json!(5.0e9), "the quasi-static studio model admits sweeps with f_stop/f_start <= 2"),
        case(|s| s["points"] = json!(60.5), "points must be an integer"),
        case(|s| s["points"] = json!(true), "points must be an integer"),
        case(|s| s["points"] = json!(5000), "points must be between 41 and 1601"),
        case(|s| s["z0_ohm"] = json!("fifty"), "z0_ohm must be a number"),
        case(|s| s["substrate"] = json!({"id": "mine", "er": 3.0}), "a custom substrate needs er, h_mm, tan_d and t_um"),
        case(
            |s| s["substrate"] = json!({"er": 3.0, "h_mm": 0.1, "tan_d": 0.001, "t_um": 20.0}),
            "substrate: copper thickness must not exceed h/10",
        ),
        case(
            |s| s["substrate"] = json!({"er": 3.0, "h_mm": 2.0, "tan_d": 0.001, "t_um": 35.0}),
            "substrate height must keep 0.15-3.0 mm strip widths inside 0.1 <= w/h <= 10",
        ),
        case(|s| s["topology"]["kind"] = json!("mesh"), "topology.kind must be 'parallel_paths' or 'cascade'"),
        case(|s| s["topology"]["paths"] = json!(2), "a cascade has exactly one path"),
        case(
            |s| s["topology"]["resonators_per_path"] = json!([3, 3]),
            "topology.resonators_per_path must list one resonator count per path",
        ),
        case(
            |s| s["topology"]["resonators_per_path"] = json!([13]),
            "topology.resonators_per_path[0] must be between 1 and 12",
        ),
        case(|s| s["mask"]["passbands"] = json!([]), "mask.passbands must contain at least one band"),
        case(
            |s| s["mask"]["stopbands"].as_array_mut().unwrap().push(json!({"start_hz": 2.45e9, "stop_hz": 2.6e9})),
            "passbands and stopbands must not overlap",
        ),
        case(|s| s["mask"]["passbands"][0]["stop_hz"] = json!(2.3e9), "passbands[0] stop_hz must exceed start_hz"),
        case(
            |s| s["mask"]["passbands"][0]["max_dissipated_fraction"] = json!(1.5),
            "passbands[0].max_dissipated_fraction must be at most 0.99",
        ),
        case(|s| s["robustness"] = json!({"mode": "best"}), "robustness.mode must be 'nominal' or 'worst_case'"),
        case(|s| s["robustness"] = json!({"corners": []}), "robustness.corners must list 1 to 32 corners"),
        case(
            |s| s["robustness"] = json!({"corners": [{"label": " "}]}),
            "robustness.corners[0].label must be a nonempty string of at most 80 characters",
        ),
        case(
            |s| s["robustness"] = json!({"corners": [{"er_delta": 0.9}]}),
            "robustness.corners[0].er_delta must be at most 0.5",
        ),
        case(|s| s["seed"] = json!({"kind": "other"}), "seed.kind must be one of hydra6_three_path"),
        case(
            |s| s["seed"] = json!({"kind": "hydra6_three_path"}),
            "seed.kind hydra6_three_path needs three parallel paths of two resonators each",
        ),
    ];
    for (mutate, message) in cases {
        let mut spec = small_cascade();
        mutate(&mut spec);
        assert_eq!(normalize_spec(&spec).unwrap_err(), message);
    }
    let parallel = vec![
        case(
            |s| {
                s["topology"]["paths"] = json!(4);
                s["topology"]["resonators_per_path"] = json!([2, 2, 2, 2]);
            },
            "a drawn single-point junction supports at most three paths (feed plus three branches)",
        ),
        case(
            |s| {
                s["topology"]["cross_couplings"] =
                    json!([{"a": {"path": 0, "resonator": 0}, "b": {"path": 0, "resonator": 1}}])
            },
            "a cross coupling must join resonators on two different paths",
        ),
        case(
            |s| {
                s["topology"]["cross_couplings"] = json!([
                    {"a": {"path": 0, "resonator": 1}, "b": {"path": 1, "resonator": 1}},
                    {"a": {"path": 0, "resonator": 1}, "b": {"path": 1, "resonator": 0}}])
            },
            "each resonator can carry at most one cross-coupling tap",
        ),
        case(
            |s| s["topology"]["divider"] = json!({"mode": "fixed", "split_percent": [30, 30]}),
            "split_percent values must sum to 100",
        ),
        case(
            |s| s["topology"]["phase"] = json!({"mode": "fixed", "deg": [0]}),
            "fixed phase needs deg with one value per path",
        ),
        case(
            |s| s["topology"]["min_path_power_fraction"] = json!(0.9),
            "topology.min_path_power_fraction must be at most 0.5",
        ),
    ];
    for (mutate, message) in parallel {
        let mut spec = pla_cross();
        mutate(&mut spec);
        assert_eq!(normalize_spec(&spec).unwrap_err(), message);
    }
}

#[test]
fn tolerance_corners_are_the_source_box() {
    let single = tolerance_corners(false);
    assert_eq!(single.len(), 6);
    assert_eq!(single[0], json!({"er_delta": -0.05, "h_fraction": 0.0, "etch_mm": 0.0}));
    assert_eq!(single[5], json!({"er_delta": 0.0, "h_fraction": 0.0, "etch_mm": -0.013}));
    let combined = tolerance_corners(true);
    assert_eq!(combined.len(), 14);
    assert_eq!(combined[6], json!({"er_delta": -0.05, "h_fraction": -0.05, "etch_mm": -0.013}));
    assert_eq!(combined[13], json!({"er_delta": 0.05, "h_fraction": 0.05, "etch_mm": 0.013}));
}

fn check_retained(spec: &Value, retained: &Value) -> Value {
    let again = evaluate(spec, Some(&retained["design"])).unwrap();
    assert_all_close(&again["s21_db"], &retained["s21_db"], 2e-6, "s21_db");
    assert_all_close(&again["s11_db"], &retained["s11_db"], 2e-6, "s11_db");
    assert_all_close(
        &again["objective"]["condition_margins_db"],
        &retained["objective"]["condition_margins_db"],
        2e-6,
        "condition_margins_db",
    );
    assert_eq!(again["objective"]["corners_evaluated"], retained["objective"]["corners_evaluated"]);
    assert_eq!(again["objective"]["worst_corner"], retained["objective"]["worst_corner"]);
    assert_eq!(again["feasible"], retained["feasible"]);
    assert_all_close(&again["frequencies_hz"], &retained["frequencies_hz"], 1e-6, "frequencies_hz");
    assert_all_close(&again["divider"]["split_percent"], &retained["divider"]["split_percent"], 2e-4, "split_percent");
    assert_all_close(
        &again["divider"]["nominal_split_percent_from_impedance"],
        &retained["divider"]["nominal_split_percent_from_impedance"],
        2e-4,
        "nominal split",
    );
    for (a, b) in again["robustness"]["corners"].as_array().unwrap().iter().zip(retained["robustness"]["corners"].as_array().unwrap()) {
        assert_eq!(a["corner"], b["corner"]);
        assert!((f(&a["mask_margin_db"]) - f(&b["mask_margin_db"])).abs() <= 2e-4, "{a} vs {b}");
    }
    for key in ["layout_feasible", "layout_shortfall_mm", "row_order", "orientation", "substrate"] {
        assert_eq!(again["geometry"][key], retained["geometry"][key], "geometry.{key}");
    }
    for key in ["width_mm", "height_mm"] {
        assert!((f(&again["geometry"]["board"][key]) - f(&retained["geometry"]["board"][key])).abs() <= 1e-6);
    }
    assert_eq!(again["geometry"]["elements"].as_array().unwrap().len(), retained["geometry"]["elements"].as_array().unwrap().len());
    assert!(f(&again["contribution_closure_max_abs"]) < 1e-9);
    assert_eq!(again["fidelity"], retained["fidelity"]);
    assert_eq!(again["id"], "manual-0");
    assert_eq!(again["source"], "manual");
    again
}

#[test]
fn retained_headline_design_and_controls_are_reproduced() {
    let spec = artifact("spec.json");
    let best = artifact("best_candidate.json");
    let again = check_retained(&spec, &best);
    assert_eq!(again["feasible"], true);
    assert!(f(&again["mask_margin_db"]) >= 0.0);
    check_dimensions(&again);
    let controls = artifact("control_candidates.json");
    let pairs = controls["controls"].as_array().unwrap().iter().zip(controls["control_specs"].as_array().unwrap());
    for (candidate, control_spec) in pairs {
        let normalized = normalize_spec(control_spec).unwrap();
        let again = check_retained(&normalized, candidate);
        assert_eq!(again["feasible"], false);
        check_dimensions(&again);
    }
}

/// Drawn copper equals modelled dimensions (`_check_dimensions` of the Python suite).
fn check_dimensions(candidate: &Value) {
    let geometry = &candidate["geometry"];
    let design = &candidate["design"];
    let elements: std::collections::HashMap<String, &Value> =
        geometry["elements"].as_array().unwrap().iter().map(|e| (e["id"].as_str().unwrap().to_string(), e)).collect();
    for el in geometry["elements"].as_array().unwrap() {
        if el["kind"] == "line" {
            let pts = el["centerline"].as_array().unwrap();
            let drawn: f64 = pts.windows(2).map(|w| (f(&w[1][0]) - f(&w[0][0])).abs() + (f(&w[1][1]) - f(&w[0][1])).abs()).sum();
            assert!((drawn - f(&el["length_mm"])).abs() <= 1e-9, "{}", el["id"]);
        }
    }
    let parallel = candidate["topology_kind"] == "parallel_paths";
    for (p, path) in candidate["paths"].as_array().unwrap().iter().enumerate() {
        let prefix = if parallel { format!("path{p}.") } else { String::new() };
        for (k, _) in path["sections"].as_array().unwrap().iter().enumerate() {
            let lower = elements[&format!("path{p}.section{k}.input")];
            let upper = elements[&format!("path{p}.section{k}.output")];
            let w = f(&design[format!("{prefix}section{k}.width_mm")]);
            for strip in [lower, upper] {
                assert!((f(&strip["width_mm"]) - w).abs() <= 1e-9);
                assert!((f(&strip["length_mm"]) - f(&design[format!("{prefix}section{k}.length_mm")])).abs() <= 1e-9);
            }
            let gap = (f(&lower["centerline"][0][1]) - f(&upper["centerline"][0][1])).abs() - w;
            assert!((gap - f(&design[format!("{prefix}section{k}.gap_mm")])).abs() <= 1e-9);
        }
        if parallel {
            for side in ["branch_in", "branch_out"] {
                let drawn = elements[&format!("path{p}.{side}")];
                assert!((f(&drawn["length_mm"]) - f(&candidate["divider"]["branch_length_mm"][p])).abs() <= 1e-5);
            }
        }
    }
}

#[test]
fn presets_document_has_the_source_entries_and_the_derived_hydra_mask() {
    let doc = presets().unwrap();
    assert_eq!(doc["schema"], filter::PRESETS_SCHEMA);
    let ids: Vec<&str> = doc["presets"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect();
    assert_eq!(
        ids,
        [
            "three-path-divider-2g45",
            "cascade-baseline-2g45",
            "three-path-equal-no-phase-2g45",
            "three-path-nominal-only-2g4",
            "two-path-divider-pla",
            "hydra6-three-path-pcb-2g44"
        ]
    );
    let head = &doc["presets"][0];
    assert_eq!(head["evaluations_warning_below"], 14000);
    assert_eq!(head["evidence"], "research/filter_platform/artifacts/filter-studio-three-path-2g45");
    assert_eq!(head["claim_limits"].as_array().unwrap().len(), 11);
    assert!(head["story"].as_str().unwrap().starts_with("Wi-Fi and Bluetooth"));
    let cascade = &doc["presets"][1]["spec"]["topology"];
    assert_eq!(cascade["kind"], "cascade");
    assert_eq!(cascade["resonators_per_path"], json!([6]));
    assert_eq!(cascade["min_path_power_fraction"], json!(0.1));
    assert_eq!(doc["presets"][2]["spec"]["topology"]["divider"]["mode"], "equal");
    assert_eq!(doc["presets"][3]["spec"]["robustness"]["mode"], "nominal");
    assert_eq!(doc["presets"][4]["search"]["population"], 48);
    let hydra = &doc["presets"][5];
    let band = &hydra["spec"]["mask"]["passbands"][0];
    assert_eq!((f(&band["min_s21_db"]), f(&band["max_s11_db"]), f(&band["max_dissipated_fraction"])), (-10.0, -14.5, 0.86));
    assert!((f(&band["start_hz"]) - 2342048320.570254).abs() <= 1.0);
    assert!((f(&band["stop_hz"]) - 2542048320.570254).abs() <= 1.0);
    let stops = hydra["spec"]["mask"]["stopbands"].as_array().unwrap();
    assert_eq!((f(&stops[0]["max_s21_db"]), f(&stops[1]["max_s21_db"])), (-36.0, -44.5));
    assert!((f(&stops[0]["stop_hz"]) - (2308731777.425665 - 200e6 / 40.0)).abs() <= 1.0);
    assert!((f(&stops[1]["start_hz"]) - (2599918199.040615 + 200e6 / 40.0)).abs() <= 1.0);
    assert_eq!(hydra["spec"]["points"], 201);
    assert_eq!(hydra["spec"]["seed"]["kind"], "hydra6_three_path");
    assert_eq!(hydra["spec"]["substrate"], json!({"id": "pla-1.0", "er": 2.70, "h_mm": 1.0, "tan_d": 0.009, "t_um": 60.0, "sigma_s_per_m": 5.8e7}));
    assert_eq!(hydra["claim_limits"].as_array().unwrap().len(), 6);
}

#[test]
fn public_hydra_seed_uses_the_complete_search_seed_owner() {
    let doc = presets().unwrap();
    let spec = doc["presets"][5]["spec"].clone();
    let direct = evaluate(&spec, None).unwrap();
    let search = filter::search::evaluate_seed(&spec).unwrap();
    assert_eq!(direct, search);
    assert_eq!(direct["id"], "seed-0");
}

#[test]
fn seed_candidates_follow_the_source_schema() {
    let cascade = evaluate(&small_cascade(), None).unwrap();
    assert_eq!(cascade["id"], "seed-0");
    assert_eq!(cascade["source"], "seed");
    assert_eq!(cascade["label"], "Seed from coupling-matrix design equations");
    assert_eq!(cascade["topology_kind"], "cascade");
    assert_eq!(cascade["divider"]["split_percent"], json!([100.0]));
    assert_eq!(cascade["fidelity"]["model"], filter::MODEL_ID);
    assert_eq!(cascade["fidelity"]["full_wave_validation"], "not_run");
    check_dimensions(&cascade);
    let again = evaluate(&small_cascade(), Some(&cascade["design"])).unwrap();
    assert_all_close(&again["s21_db"], &cascade["s21_db"], 1e-9, "manual re-evaluation of the seed");
    // Source behaviour (test_seed_geometry_is_drawn_from_the_modelled_dimensions): the three-path matrix seeds
    // without a cross-coupling channel do not fit the drawn rows; the shortfall is reported, not hidden.
    let head = evaluate(&artifact("spec.json"), None).unwrap();
    assert_eq!(head["geometry"]["layout_feasible"], false);
    assert!(f(&head["geometry"]["layout_shortfall_mm"]) > 0.0);
    assert!(head["violations"].as_array().unwrap().iter().any(|v| v["kind"] == "geometry"));
    assert_eq!(head["feasible"], false);
}

#[test]
fn explicit_designs_are_validated_with_the_source_messages() {
    let spec = artifact("spec.json");
    let best = artifact("best_candidate.json");
    let mut missing = best["design"].clone();
    missing.as_object_mut().unwrap().remove("path0.branch_length_mm");
    assert_eq!(evaluate(&spec, Some(&missing)).unwrap_err(), "design is missing: path0.branch_length_mm");
    let mut unknown = best["design"].clone();
    unknown["extra_mm"] = json!(1.0);
    assert_eq!(evaluate(&spec, Some(&unknown)).unwrap_err(), "design has parameters this topology does not use: extra_mm");
    let mut range = best["design"].clone();
    range["path0.phase_deg"] = json!(400.0);
    assert_eq!(evaluate(&spec, Some(&range)).unwrap_err(), "design.path0.phase_deg=400 is outside [0, 360]");
    assert_eq!(evaluate(&spec, Some(&json!([1]))).unwrap_err(), "design must be an object");
}

/// First difference between an actual and an original value (numbers within tolerance; phases mod 360).
fn diff(a: &Value, b: &Value, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            let mut d = (x - y).abs();
            if path.ends_with("phase_deg") || path.contains("phase_deg[") {
                d = d.min((d - 360.0).abs());
            }
            (d > 2e-5 + 1e-6 * y.abs()).then(|| format!("{path}: {x} != {y}"))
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

#[test]
#[ignore = "reads original Python oracle files written by tests/filter-original.py; set METACLAW_FILTER_ORACLE"]
fn original_python_filter_differential() {
    let root = PathBuf::from(std::env::var("METACLAW_FILTER_ORACLE").expect("oracle directory"));
    let index: Value = serde_json::from_slice(&std::fs::read(root.join("INDEX.json")).unwrap()).unwrap();
    let mut failures = Vec::new();
    let mut count = 0;
    for row in index["cases"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let case: Value = serde_json::from_slice(&std::fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let actual = match case["kind"].as_str().unwrap() {
            "normalize" => normalize_spec(&case["input"]),
            "evaluate" => {
                let design = &case["input"]["design"];
                evaluate(&case["input"]["spec"], if design.is_null() { None } else { Some(design) })
            }
            _ => presets(),
        };
        let problem = match (&actual, case.get("output"), case.get("error")) {
            (Ok(v), Some(expected), _) => diff(v, expected, name),
            (Err(e), _, Some(expected)) => (Value::String(e.clone()) != *expected).then(|| format!("{name}: error {e:?} != {expected}")),
            (Ok(_), None, Some(expected)) => Some(format!("{name}: accepted, original rejected with {expected}")),
            (Err(e), Some(_), _) => Some(format!("{name}: rejected with {e:?}, original accepted")),
            _ => Some(format!("{name}: malformed case")),
        };
        failures.extend(problem);
        count += 1;
    }
    std::fs::write(
        root.join("RUST_FILTER_DIFFERENTIAL.json"),
        serde_json::to_vec_pretty(&json!({"passed": failures.is_empty(), "cases": count, "failures": failures})).unwrap(),
    )
    .unwrap();
    assert!(failures.is_empty(), "{} failures; first: {:?}", failures.len(), failures.first());
}
