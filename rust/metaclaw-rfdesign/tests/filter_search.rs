//! Filter Studio search port checks (`filter::search`).
//!
//! Non-ignored tests use only the port and independent original values:
//! * the retained Hydra-6 matrix and its recorded dense residual (`hydra_pcb._RETAINED_MATRIX`,
//!   `TOPOLOGY_DECISION["circuit_exact_residual"] = 8.758653510864653e-14`);
//! * the source's own exactness criterion (dense residual < 1e-6) and its literal messages;
//! * structural invariants of `run_search` under a frozen clock (no wall-clock dependence).
//!
//! `original_python_search_differential` (ignored) compares against `tests/filter-search-original.py`
//! output and writes the measured differences to `RUST_FILTER_SEARCH_DIFFERENTIAL.json`.  Tolerance classes:
//! * population stage (seeded DE on identical NumPy draws): relative 1e-9 on history and pre-polish trace;
//! * anything downstream of a least-squares polish or a coupling-matrix fit (hand-ported QR/Jacobi SVD and
//!   MINPACK versus LAPACK-backed SciPy): absolute 1e-6 (dB, mm, unit-cube or normalized coupling) plus
//!   relative 1e-9; integer counters must match exactly.
//! These bounds are assertions to be measured by the differential run, not claims of equality.
use metaclaw_rfdesign::filter::{self, search};
use serde_json::{json, Value};
use std::cell::Cell;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

fn small_cascade() -> Value {
    json!({"f_start_hz": 2.0e9, "f_stop_hz": 3.0e9, "points": 41,
           "topology": {"kind": "cascade", "resonators_per_path": [2]},
           "mask": {"passbands": [{"start_hz": 2.4e9, "stop_hz": 2.5e9}],
                    "stopbands": [{"start_hz": 2.0e9, "stop_hz": 2.2e9, "max_s21_db": -20.0}]}})
}

fn two_path_worst() -> Value {
    let mut spec = small_cascade();
    spec["topology"] = json!({"kind": "parallel_paths", "paths": 2, "resonators_per_path": [2, 2],
                              "min_path_power_fraction": 0.1});
    spec["robustness"] = json!({"mode": "worst_case", "corners": [{"er_delta": -0.05}, {"etch_mm": 0.013}]});
    spec
}

fn hydra_spec() -> Value {
    let doc = filter::presets().unwrap();
    doc["presets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "hydra6-three-path-pcb-2g44")
        .expect("Hydra-6 preset")["spec"]
        .clone()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

/// `candidate_view` of the oracle.
fn candidate_view(c: &Value) -> Value {
    let mut out = serde_json::Map::new();
    for k in ["id", "label", "fitness", "mask_margin_db", "feasible", "design"] {
        out.insert(k.into(), c.get(k).cloned().unwrap_or(Value::Null));
    }
    Value::Object(out)
}

/// `result_view` of the oracle.
fn result_view(r: &Value) -> Value {
    let mut out = serde_json::Map::new();
    for k in ["schema", "status", "evaluations", "job_evaluations", "objective", "history", "search", "controls_budget_complete"] {
        out.insert(k.into(), r.get(k).cloned().unwrap_or(Value::Null));
    }
    out.insert("candidates".into(), Value::Array(r["candidates"].as_array().unwrap().iter().map(candidate_view).collect()));
    out.insert("best".into(), candidate_view(&r["best"]));
    out.insert(
        "controls".into(),
        Value::Array(
            r["controls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    let mut v = candidate_view(c);
                    v["budget_complete"] = c["budget_complete"].clone();
                    v["control_label"] = c["label"].clone();
                    v
                })
                .collect(),
        ),
    );
    out.insert(
        "control_runs".into(),
        Value::Array(
            r["control_runs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|run| {
                    let mut m = serde_json::Map::new();
                    for k in ["label", "evaluations", "status", "network_solves", "objective_mode"] {
                        m.insert(k.into(), run.get(k).cloned().unwrap_or(Value::Null));
                    }
                    Value::Object(m)
                })
                .collect(),
        ),
    );
    Value::Object(out)
}

/// `event_view` of the oracle.
fn event_view(e: &Value) -> Value {
    let best = e.get("best").filter(|b| !b.is_null());
    json!({"generation": e.get("generation"), "evaluations": e.get("evaluations"), "phase": e.get("phase"),
           "grid": e.get("grid"), "best_fitness": e.get("best_fitness"), "feasible_fraction": e.get("feasible_fraction"),
           "job_evaluations": e.get("job_evaluations"), "control_index": e.get("control_index"),
           "control_count": e.get("control_count"), "best_id": best.map(|b| b["id"].clone()),
           "best_candidate_fitness": best.map(|b| b["fitness"].clone())})
}

/// Frozen-clock run with the oracle's stop rule (stop once `stop_after` events were emitted).
fn run_frozen(spec: &Value, search_in: &Value, stop_after: Option<usize>) -> Result<(Value, Vec<Value>), String> {
    let emitted = Cell::new(0usize);
    let mut events = Vec::new();
    let clock = || 0.0;
    let stop = || stop_after.is_some_and(|n| emitted.get() >= n);
    let mut progress = |e: Value| {
        emitted.set(emitted.get() + 1);
        events.push(event_view(&e));
    };
    let result = {
        let mut control = search::SearchControl { clock: &clock, stop: &stop, progress: &mut progress };
        search::run_search(spec, search_in, &mut control)?
    };
    Ok((result, events))
}

#[test]
fn normalize_search_defaults_and_source_messages() {
    let defaults = json!({"population": 48, "generations": 400, "max_seconds": 110.0, "seed": 1, "include_controls": false});
    assert_eq!(search::normalize_search(&json!({})).unwrap(), defaults);
    assert_eq!(search::normalize_search(&Value::Null).unwrap(), defaults);
    let cases = [
        (json!({"pop": 8}), "search has unknown field(s): pop"),
        (json!({"include_controls": 1}), "search.include_controls must be true or false"),
        (json!({"population": 4}), "search.population must be between 8 and 256"),
        (json!({"generations": 0}), "search.generations must be between 1 and 100000"),
        (json!({"max_seconds": 0.5}), "search.max_seconds must be at least 1"),
        (json!({"seed": -1}), "search.seed must be between 0 and 2147483647"),
        (json!([1]), "search must be an object"),
    ];
    for (input, message) in cases {
        assert_eq!(search::normalize_search(&input).unwrap_err(), message);
    }
}

#[test]
fn frozen_clock_search_is_deterministic_and_self_consistent() {
    let spec = small_cascade();
    let search_in = json!({"population": 8, "generations": 3, "max_seconds": 5, "seed": 7});
    let (a, trace_a) = run_frozen(&spec, &search_in, None).unwrap();
    let (b, trace_b) = run_frozen(&spec, &search_in, None).unwrap();
    assert_eq!(a, b, "a frozen-clock run must not depend on anything but its inputs");
    assert_eq!(trace_a, trace_b);
    assert_eq!(a["schema"], search::RESULT_SCHEMA);
    assert_eq!(a["status"], "completed");
    assert_eq!(a["controls"], json!([]));
    assert_eq!(a["controls_budget_complete"], false);
    let history = a["history"].as_array().unwrap();
    assert_eq!(history.len(), 3);
    for (g, h) in history.iter().enumerate() {
        assert_eq!(h["generation"], g + 1);
        assert_eq!(h["elapsed_s"], json!(0.0));
        assert_eq!(h["grid"], "coarse", "under a frozen clock the population stays on the coarse grid");
    }
    let candidates = a["candidates"].as_array().unwrap();
    assert!(!candidates.is_empty() && candidates.len() <= 8);
    assert_eq!(a["best"], candidates[0]);
    let key = |c: &Value| if f(&c["fitness"]) > 0.0 { (f(&c["fitness"]), -f(&c["mask_margin_db"])) } else { (0.0, -f(&c["mask_margin_db"])) };
    for w in candidates.windows(2) {
        assert!(key(&w[0]) <= key(&w[1]), "candidates must be sorted as the source sorts them");
    }
    for c in candidates {
        assert_eq!(c["source"], "search");
        let again = filter::evaluate(&spec, Some(&c["design"])).unwrap();
        assert_eq!(again["fitness"], c["fitness"], "a returned design must re-evaluate to its reported fitness");
        assert_eq!(again["s21_db"], c["s21_db"]);
    }
    // Trace: forced emit at generation 0, one emit per generation, a polish note, the final event.
    assert_eq!(trace_a.first().unwrap()["generation"], 0);
    assert!(trace_a.first().unwrap()["best_id"].is_string());
    let last = trace_a.last().unwrap();
    assert_eq!(last["grid"], "full");
    assert_eq!(last["best_id"], a["best"]["id"]);
    assert_eq!(last["evaluations"], a["evaluations"]);
    assert_eq!(last["job_evaluations"], a["job_evaluations"]);
    let evaluations: Vec<f64> = trace_a.iter().map(|e| f(&e["evaluations"])).collect();
    assert!(evaluations.windows(2).all(|w| w[0] <= w[1]), "evaluation counter must not decrease");
    assert!(trace_a.iter().any(|e| e["phase"] == "polish"), "the final polish reports progress");
    assert_eq!(a["objective"]["conditions_per_evaluation"], 1);
    assert_eq!(a["objective"]["network_solves_pruned"], 0);
}

#[test]
fn worst_case_search_prunes_exactly_and_keeps_the_objective() {
    let (r, _) = run_frozen(&two_path_worst(), &json!({"population": 8, "generations": 2, "max_seconds": 5, "seed": 3}), None).unwrap();
    assert_eq!(r["status"], "completed");
    assert_eq!(r["objective"]["mode"], "worst_case");
    assert_eq!(r["objective"]["conditions_per_evaluation"], 3);
    let solves = f(&r["objective"]["network_solves"]);
    let pruned = f(&r["objective"]["network_solves_pruned"]);
    assert!(solves > 0.0 && pruned >= 0.0);
    for c in r["candidates"].as_array().unwrap() {
        assert_eq!(c["objective"]["corners_evaluated"].as_array().unwrap().len(), 3);
    }
}

#[test]
fn stop_requests_end_the_search_as_the_source_does() {
    // Stop raised after the first progress event: the generation loop stops before any trial and no
    // polish runs (status "stopped"), but the incumbent population still yields candidates.
    let spec = small_cascade();
    let search_in = json!({"population": 8, "generations": 3, "max_seconds": 5, "seed": 7});
    let (r, trace) = run_frozen(&spec, &search_in, Some(1)).unwrap();
    assert_eq!(r["status"], "stopped");
    assert_eq!(r["history"], json!([]));
    assert!(trace.iter().all(|e| e["phase"] != "polish"));
    assert!(!r["candidates"].as_array().unwrap().is_empty());
    // The runtime entry point with an already raised stop flag.
    let flag = AtomicBool::new(true);
    let mut events = Vec::new();
    let r = search::run_search_until_stopped(&spec, &search_in, &flag, &mut |e| events.push(e)).unwrap();
    assert_eq!(r["status"], "stopped");
    assert!(!events.is_empty());
}

// hydra_pcb._RETAINED_MATRIX (start 0 of the source's fit on the drawable graph {Ay-By, Bx-Cy}).
const RETAINED: [[f64; 8]; 8] = [
    [0.0, 0.7257821198163183, 0.0, -0.5852344024663135, 0.0, -0.3458103487716704, 0.0, 0.0],
    [0.7257821198163183, 0.4833978477468734, 0.4090342443223931, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.4090342443223931, 0.1655132802632482, 0.0, -0.6102961790449968, 0.0, 0.0, -0.18357175906601986],
    [-0.5852344024663135, 0.0, 0.0, -0.814228125327847, 0.4384510169709189, 0.0, -0.03131959775477901, 0.0],
    [0.0, 0.0, -0.6102961790449968, 0.4384510169709189, 0.2934724120273634, 0.0, 0.0, -0.8695338680873648],
    [-0.3458103487716704, 0.0, 0.0, 0.0, 0.0, 0.16774081370223107, -1.1452176221196313, 0.0],
    [0.0, 0.0, 0.0, -0.03131959775477901, 0.0, -1.1452176221196313, -0.18494521434276168, -0.44615697922950665],
    [0.0, 0.0, -0.18357175906601986, 0.0, -0.8695338680873648, 0.0, -0.44615697922950665, 0.0],
];

#[test]
fn retained_hydra_circuit_targets_are_refitted_exactly() {
    let t = search::hydra_circuit_targets(&hydra_spec()).unwrap();
    // The fit is judged by the source's own criterion on the dense 1001-point grid, not assumed.
    let residual = f(&t["residual"]);
    assert!(residual < 1e-6, "dense residual {residual}");
    assert_eq!(t["circuit_exact"], true);
    assert_eq!(t["starts_run"], 1, "the retained start is circuit-exact, so the multi-start loop stops at start 0");
    // TOPOLOGY_DECISION records 8.758653510864653e-14 for this graph; a refit from the retained start must not
    // move the matrix beyond the stated bound.
    assert!(residual < 1e-9, "dense residual {residual} far above the recorded 8.76e-14");
    let m = t["matrix"].as_array().unwrap();
    for (i, row) in m.iter().enumerate() {
        for (j, v) in row.as_array().unwrap().iter().enumerate() {
            assert!((f(v) - RETAINED[i][j]).abs() <= 1e-8, "M[{i}][{j}] = {v} vs retained {}", RETAINED[i][j]);
        }
    }
    let shares: f64 = t["paths"].as_array().unwrap().iter().map(|p| f(&p["source_power_share"])).sum();
    assert!((shares - 1.0).abs() < 1e-12);
    assert_eq!(t["cross_couplings"].as_array().unwrap().len(), 2);
}

#[test]
fn hydra_matrix_seed_designs_are_valid_studio_designs() {
    let spec = hydra_spec();
    for scale in 0..3 {
        let design = search::hydra_seed_design(&spec, scale).unwrap();
        let cand = filter::evaluate(&spec, Some(&design)).expect("seed design inside the design bounds");
        assert_eq!(cand["topology_kind"], "parallel_paths");
    }
    assert!(search::hydra_seed_design(&spec, 3).is_err());
    let seed = search::evaluate_seed(&spec).unwrap();
    assert_eq!(seed["id"], "seed-0");
    assert_eq!(seed["source"], "seed");
    assert!(search::hydra_seed_design(&small_cascade(), 0).unwrap_err().contains("no hydra6_three_path seed hint"));
}

// ---------------------------------------------------------------------------
// Differential against the original Python (ignored; needs the oracle directory)
// ---------------------------------------------------------------------------

struct Diff {
    max_abs: f64,
    failures: Vec<String>,
}

/// Compare numbers with `tol(path) = (atol, rtol)`; integers exactly; strings/bools/null exactly.
fn compare(a: &Value, b: &Value, path: &str, tol: &dyn Fn(&str) -> (f64, f64), out: &mut Diff) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            if x.is_f64() || y.is_f64() {
                let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
                let d = (x - y).abs();
                out.max_abs = out.max_abs.max(d);
                let (atol, rtol) = tol(path);
                if d > atol + rtol * y.abs() {
                    // Report-only: phase parameters span 0-360 deg in the optimizer's unit cube.
                    let unit = if path.ends_with("phase_deg") { format!("; unit-cube difference {:e}", d / 360.0) } else { String::new() };
                    out.failures.push(format!("{path}: {x} vs original {y} (|d| = {d:e}, bound {atol:e} + {rtol:e}*|y|{unit})"));
                }
            } else if x != y {
                out.failures.push(format!("{path}: {x} vs original {y} (integer counter)"));
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                out.failures.push(format!("{path}: length {} vs original {}", x.len(), y.len()));
                return;
            }
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                compare(p, q, &format!("{path}[{i}]"), tol, out);
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            let mut keys: Vec<&String> = x.keys().chain(y.keys()).collect();
            keys.sort();
            keys.dedup();
            for k in keys {
                match (x.get(k), y.get(k)) {
                    (Some(p), Some(q)) => compare(p, q, &format!("{path}.{k}"), tol, out),
                    _ => out.failures.push(format!("{path}.{k}: present on one side only")),
                }
            }
        }
        _ => {
            if a != b {
                out.failures.push(format!("{path}: {a} vs original {b}"));
            }
        }
    }
}

const POPULATION_STAGE: (f64, f64) = (0.0, 1e-9);
const DOWNSTREAM_OF_LSQ: (f64, f64) = (1e-6, 1e-9);

/// `METACLAW_FILTER_SEARCH_CASES=name1,name2` reruns only those oracle cases and writes
/// `RUST_FILTER_SEARCH_DIFFERENTIAL_FOCUSED.json`, leaving the full report untouched.
fn selected_cases() -> Option<Vec<String>> {
    std::env::var("METACLAW_FILTER_SEARCH_CASES")
        .ok()
        .map(|s| s.split(',').map(|c| c.trim().to_string()).filter(|c| !c.is_empty()).collect())
}

#[test]
#[ignore = "reads tests/filter-search-original.py output; set METACLAW_FILTER_SEARCH_ORACLE"]
fn original_python_search_differential() {
    let root = PathBuf::from(std::env::var("METACLAW_FILTER_SEARCH_ORACLE").expect("oracle directory"));
    let index: Value = serde_json::from_slice(&std::fs::read(root.join("INDEX.json")).unwrap()).unwrap();
    let selection = selected_cases();
    let mut report = Vec::new();
    let mut failed = 0;
    for row in index["cases"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        if selection.as_ref().is_some_and(|names| !names.iter().any(|n| n == name)) {
            continue;
        }
        let case: Value = serde_json::from_slice(&std::fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        let input = &case["input"];
        let mut diff = Diff { max_abs: 0.0, failures: Vec::new() };
        let mut diagnostics: Option<Value> = None;
        type Tol = Box<dyn Fn(&str) -> (f64, f64)>;
        let (actual, tol): (Result<Value, String>, Tol) = match case["kind"].as_str().unwrap() {
            "normalize_search" => (search::normalize_search(input), Box::new(|_: &str| (0.0, 0.0)) as Tol),
            "search" => {
                let stop_after = input["stop_after_events"].as_u64().map(|n| n as usize);
                let out = run_frozen(&input["spec"], &input["search"], stop_after)
                    .map(|(r, trace)| json!({"result": result_view(&r), "trace": trace}));
                // The population stage precedes every polish: history and the trace up to the first
                // polish note are held to the population-stage bound.
                let polish_at = case["output"]["trace"]
                    .as_array()
                    .and_then(|t| t.iter().position(|e| e["phase"] == "polish"))
                    .unwrap_or(usize::MAX);
                (
                    out,
                    Box::new(move |path: &str| {
                        if path.contains(".history[") {
                            return POPULATION_STAGE;
                        }
                        if let Some(rest) = path.split(".trace[").nth(1) {
                            let idx: usize = rest.split(']').next().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
                            if idx < polish_at {
                                return POPULATION_STAGE;
                            }
                        }
                        DOWNSTREAM_OF_LSQ
                    }) as Tol,
                )
            }
            "seed" => (
                search::evaluate_seed(&input["spec"]).map(|c| {
                    let mut v = candidate_view(&c);
                    v["s21_db"] = c["s21_db"].clone();
                    v
                }),
                Box::new(|_: &str| DOWNSTREAM_OF_LSQ) as Tol,
            ),
            "hydra_targets" => (
                search::hydra_circuit_targets(&input["spec"]).map(|t| {
                    diagnostics = Some(json!({"rust_start_diagnostics": t["start_diagnostics"], "rust_residual": t["residual"],
                                              "rust_starts_run": t["starts_run"]}));
                    json!({"matrix": t["matrix"], "residual": t["residual"], "circuit_exact": t["circuit_exact"],
                           "paths": t["paths"].as_array().unwrap().iter().map(|p| json!({
                               "path": p["path"], "modes": p["modes"], "resonant_frequency_hz": p["resonant_frequency_hz"],
                               "coupling_k": p["coupling_k"], "external_q_in": p["external_q_in"],
                               "external_q_out": p["external_q_out"], "source_power_share": p["source_power_share"],
                               "sign": p["sign"]})).collect::<Vec<_>>(),
                           "cross_couplings": t["cross_couplings"]})
                }),
                // The dense residual is compared by the exactness criterion below, not digit by digit.
                Box::new(|path: &str| if path.ends_with(".residual") { (1e-6, 0.0) } else { DOWNSTREAM_OF_LSQ }) as Tol,
            ),
            "hydra_seed_design" => (
                search::hydra_seed_design(&input["spec"], input["scale_index"].as_u64().unwrap() as usize),
                Box::new(|_: &str| DOWNSTREAM_OF_LSQ) as Tol,
            ),
            // rng / lsq cases are consumed by the unit tests in src/filter/search/{rng,lsq}.rs.
            _ => continue,
        };
        // Focused diagnostics retain complete actual values before the comparison
        // projection. Existing evidence is immutable; use a fresh oracle directory.
        if selection.is_some() {
            use std::io::Write;
            let receipt = match &actual {
                Ok(value) => json!({"case": name, "input": input, "output": value}),
                Err(error) => json!({"case": name, "input": input, "error": error}),
            };
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(root.join(format!("RUST_ACTUAL_{name}.json")))
                .expect("focused diagnostics need a fresh output directory");
            file.write_all(&serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
            file.sync_all().unwrap();
        }
        let expected = case.get("output").cloned();
        match (actual, expected, case.get("error")) {
            (Ok(v), Some(e), _) => {
                let mut v = v;
                let mut e = e;
                if case["kind"] == "hydra_targets" {
                    // Original keeps extra target fields; compare the shared ones.
                    for p in e["paths"].as_array_mut().into_iter().flatten() {
                        if let Some(m) = p.as_object_mut() {
                            m.retain(|k, _| matches!(k.as_str(), "path" | "modes" | "resonant_frequency_hz" | "coupling_k"
                                | "external_q_in" | "external_q_out" | "source_power_share" | "sign"));
                        }
                    }
                    for c in e["cross_couplings"].as_array_mut().into_iter().flatten() {
                        if let Some(m) = c.as_object_mut() {
                            m.retain(|k, _| matches!(k.as_str(), "a" | "b" | "coupling_k" | "sign"));
                        }
                    }
                    for c in v["cross_couplings"].as_array_mut().into_iter().flatten() {
                        if let Some(m) = c.as_object_mut() {
                            m.retain(|k, _| matches!(k.as_str(), "a" | "b" | "coupling_k" | "sign"));
                        }
                    }
                    let exact_rust = v["residual"].as_f64().is_some_and(|r| r < 1e-6);
                    let exact_orig = e["residual"].as_f64().is_some_and(|r| r < 1e-6);
                    if exact_rust != exact_orig {
                        diff.failures.push(format!("{name}: exactness differs (rust {}, original {})", v["residual"], e["residual"]));
                    }
                }
                compare(&v, &e, name, &*tol, &mut diff);
            }
            (Err(err), _, Some(e)) => {
                if Value::String(err.clone()) != *e {
                    diff.failures.push(format!("{name}: error {err:?} vs original {e}"));
                }
            }
            (Ok(_), None, Some(e)) => diff.failures.push(format!("{name}: accepted, original rejected with {e}")),
            (Err(err), Some(_), _) => diff.failures.push(format!("{name}: rejected with {err:?}, original accepted")),
            _ => diff.failures.push(format!("{name}: malformed case")),
        }
        if !diff.failures.is_empty() {
            failed += 1;
        }
        report.push(json!({"name": name, "max_abs_difference": diff.max_abs, "passed": diff.failures.is_empty(),
                           "failure_count": diff.failures.len(),
                           "failures": diff.failures.iter().take(5).collect::<Vec<_>>(), "diagnostics": diagnostics}));
    }
    let report_name = if selection.is_some() { "RUST_FILTER_SEARCH_DIFFERENTIAL_FOCUSED.json" } else { "RUST_FILTER_SEARCH_DIFFERENTIAL.json" };
    assert!(!report.is_empty(), "no oracle case matched METACLAW_FILTER_SEARCH_CASES");
    std::fs::write(
        root.join(report_name),
        serde_json::to_vec_pretty(&json!({"passed": failed == 0, "cases": report,
                                          "bounds": {"population_stage_rtol": POPULATION_STAGE.1,
                                                     "downstream_of_least_squares_atol": DOWNSTREAM_OF_LSQ.0,
                                                     "downstream_of_least_squares_rtol": DOWNSTREAM_OF_LSQ.1}}))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(failed, 0, "see RUST_FILTER_SEARCH_DIFFERENTIAL.json");
}
