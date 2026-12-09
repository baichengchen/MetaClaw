//! Python-reference parity for the automatic-duration port (HARP-033).
//!
//! Fixtures come from `tools/gen_automatic_duration_fixtures.py`, which drives
//! the retained Python policy, estimate, DurationMonitor, port observables and
//! the Evaluator failure path. Every number must agree bitwise and keep its
//! Python int/float literal type: the port follows the Python/NumPy
//! evaluation order, ports NumPy's SIMD complex `abs` kernel and calls the
//! same C runtime `log` as CPython.
//! No tolerance is applied. Wall-clock report fields are measurements, so the
//! fixtures hold null there and the Rust values are only checked for presence
//! and finiteness. The Direct-driver tests are Rust self-consistency checks
//! (replay and same-step fixed trajectory), not Python native comparisons.
use metaclaw_harp::{
    automatic_duration::{
        Decision, DurationError, ErrorKind, Monitor, MonitorParams, Observation, Policy, Readback,
        drive_direct, estimate_duration, numpy_abs, port_observables,
    },
    compiled::GaussianSource,
    direct::Direct,
    observe::Complex64,
    scene::ScenePlan,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;

const WALL: [&str; 2] = ["observation_wall_s", "sampling_wall_s"];

fn fixture(name: &str) -> Value {
    let path = format!(
        "{}/tests/fixtures/automatic_duration/{name}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(&path).expect(&path)).expect("fixture JSON")
}

fn real(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().expect("f64"),
        Value::Object(o) => match o["nonfinite"].as_str().expect("tag") {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            tag => panic!("unknown tag {tag}"),
        },
        _ => panic!("number expected, found {v}"),
    }
}
fn reals(v: &Value) -> Vec<f64> {
    v.as_array().expect("array").iter().map(real).collect()
}
fn complexes(v: &Value) -> Vec<Complex64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|z| Complex64 {
            re: real(&z[0]),
            im: real(&z[1]),
        })
        .collect()
}

/// Exact structural comparison; counts compared numbers and the largest
/// difference seen (asserted to be zero).
#[derive(Default)]
struct Diff {
    numbers: usize,
    max_abs: f64,
    max_rel: f64,
}
impl Diff {
    fn number(&mut self, path: &str, x: f64, y: f64) {
        self.numbers += 1;
        if x.is_nan() && y.is_nan() {
            return;
        }
        let abs = (x - y).abs();
        let rel = if x == y {
            0.
        } else {
            abs / x.abs().max(y.abs())
        };
        self.max_abs = self.max_abs.max(abs);
        self.max_rel = self.max_rel.max(rel);
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{path}: python {x:e} vs rust {y:e}"
        );
    }
    fn same(&mut self, expected: &Value, actual: &Value, path: &str) {
        match (expected, actual) {
            (Value::Object(e), Value::Object(a)) => {
                let ek: BTreeSet<_> = e.keys().collect();
                let ak: BTreeSet<_> = a.keys().collect();
                assert_eq!(ek, ak, "{path}: keys");
                for (key, value) in e {
                    if WALL.contains(&key.as_str()) {
                        // Measurements: null in Python fixtures, never compared.
                        for side in [value, &a[key]] {
                            assert!(
                                side.is_null() || side.as_f64().is_some_and(|w| w >= 0.),
                                "{path}.{key}"
                            );
                        }
                        assert!(a[key].is_number(), "{path}.{key}: Rust wall time");
                        continue;
                    }
                    self.same(value, &a[key], &format!("{path}.{key}"));
                }
            }
            (Value::Array(e), Value::Array(a)) => {
                assert_eq!(e.len(), a.len(), "{path}: length");
                for (i, (x, y)) in e.iter().zip(a).enumerate() {
                    self.same(x, y, &format!("{path}[{i}]"));
                }
            }
            (Value::Number(e), Value::Number(a)) => {
                assert_eq!(
                    e.is_f64(),
                    a.is_f64(),
                    "{path}: Python literal type {e} vs Rust {a}"
                );
                if e.is_f64() {
                    self.number(path, e.as_f64().unwrap(), a.as_f64().unwrap());
                } else {
                    self.numbers += 1;
                    assert_eq!(e, a, "{path}");
                }
            }
            _ => assert_eq!(expected, actual, "{path}"),
        }
    }
    fn report(&self, label: &str) {
        println!(
            "{label}: {} numbers, max abs diff {:e}, max rel diff {:e}",
            self.numbers, self.max_abs, self.max_rel
        );
        assert_eq!(self.max_abs, 0.);
        assert_eq!(self.max_rel, 0.);
    }
}

fn same_error(expected: &Value, actual: &DurationError, compare_message: bool, path: &str) {
    let kind = match actual.kind {
        ErrorKind::Value => "Value",
        ErrorKind::Type => "Type",
        ErrorKind::Arithmetic => "Arithmetic",
        ErrorKind::Callback => "Callback",
        ErrorKind::Execution => "Execution",
    };
    assert_eq!(expected["type"], kind, "{path}: {actual}");
    if compare_message {
        assert_eq!(expected["message"], actual.message.as_str(), "{path}");
    }
}

fn policy(v: &Value) -> Policy {
    Policy::from_json(v).expect("fixture policy is admitted")
}

struct Params {
    dt_s: f64,
    max_steps: usize,
    frequencies_hz: Vec<f64>,
    source_width_hz: f64,
    source_frequency_hz: f64,
    source_amplitude: f64,
}
impl Params {
    fn from(v: &Value) -> Self {
        Self {
            dt_s: real(&v["dt_s"]),
            max_steps: v["max_steps"].as_u64().expect("steps") as usize,
            frequencies_hz: reals(&v["frequencies_hz"]),
            source_width_hz: real(&v["source_width_hz"]),
            source_frequency_hz: real(&v["source_frequency_hz"]),
            source_amplitude: real(&v["source_amplitude"]),
        }
    }
    fn get(&self) -> MonitorParams<'_> {
        MonitorParams {
            dt_s: self.dt_s,
            max_steps: self.max_steps,
            frequencies_hz: &self.frequencies_hz,
            source_width_hz: self.source_width_hz,
            source_frequency_hz: self.source_frequency_hz,
            source_amplitude: self.source_amplitude,
        }
    }
}

struct Sample {
    steps: usize,
    s11: Vec<Complex64>,
    source: Vec<Complex64>,
    incident: Vec<Complex64>,
    electric: f64,
    magnetic: f64,
}
impl Sample {
    fn from(v: &Value) -> Self {
        Self {
            steps: v["steps"].as_u64().expect("steps") as usize,
            s11: complexes(&v["s11"]),
            source: complexes(&v["source_voltage"]),
            incident: complexes(&v["incident_wave"]),
            electric: real(&v["electric_energy"]),
            magnetic: real(&v["magnetic_energy"]),
        }
    }
    fn get(&self) -> Observation<'_> {
        Observation {
            steps: self.steps,
            s11: &self.s11,
            source_voltage: &self.source,
            incident_wave: &self.incident,
            electric_energy: self.electric,
            magnetic_energy: self.magnetic,
        }
    }
}

#[test]
fn policies_match_python() {
    let mut diff = Diff::default();
    for case in fixture("policies").as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let expected = &case["expected"];
        match (Policy::from_json(&case["input"]), expected.get("ok")) {
            (Ok(p), Some(ok)) => {
                diff.same(ok, &p.to_json(), name);
                // Round trip: the reported policy is itself an admitted input.
                assert_eq!(Policy::from_json(&p.to_json()).unwrap(), p, "{name}");
            }
            (Err(e), None) => {
                let interpreter = case["interpreter_message"].as_bool().unwrap_or(false);
                same_error(&expected["error"], &e, !interpreter, name);
            }
            (result, _) => panic!("{name}: {result:?} vs {expected}"),
        }
    }
    assert_eq!(Policy::default(), policy(&json!({})));
    diff.report("policies");
}

#[test]
fn estimates_match_python() {
    let mut diff = Diff::default();
    for case in fixture("estimates").as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let frequencies = match case.get("frequencies_rule") {
            Some(rule) => {
                let (start, step) = (real(&rule["start"]), real(&rule["step"]));
                (0..rule["count"].as_u64().unwrap())
                    .map(|k| start + k as f64 * step)
                    .collect()
            }
            None => reals(&case["frequencies_hz"]),
        };
        let result = estimate_duration(
            &policy(&case["policy"]),
            &frequencies,
            real(&case["source_width_hz"]),
        );
        match (result, case["expected"].get("ok")) {
            (Ok(estimate), Some(ok)) => diff.same(ok, &estimate.to_json(), name),
            (Err(e), None) => same_error(&case["expected"]["error"], &e, true, name),
            (result, _) => panic!("{name}: {result:?}"),
        }
    }
    diff.report("estimates");
}

#[test]
fn monitor_construction_matches_python() {
    let mut diff = Diff::default();
    for case in fixture("constructors").as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let params = Params::from(&case["params"]);
        let result = Monitor::new(policy(&case["policy"]), &params.get());
        match (result, case["expected"].get("ok")) {
            (Ok(monitor), Some(ok)) => {
                let targets: Vec<usize> = ok["targets"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| t.as_u64().unwrap() as usize)
                    .collect();
                assert_eq!(monitor.targets(), targets.as_slice(), "{name}");
                assert_eq!(
                    monitor.max_steps() as u64,
                    ok["max_steps"].as_u64().unwrap()
                );
                diff.number(name, real(&ok["window_steps"]), monitor.window_steps());
                diff.number(name, real(&ok["stride"]), monitor.sample_stride_steps());
                diff.number(name, real(&ok["pulse_end_s"]), monitor.pulse_end_s());
                diff.number(
                    name,
                    real(&ok["source_reference"]),
                    monitor.source_reference(),
                );
                diff.number(name, real(&ok["eligible_s"]), monitor.first_eligible_s());
                diff.same(&ok["report"], &monitor.report(), name);
            }
            (Err(e), None) => same_error(&case["expected"]["error"], &e, true, name),
            (result, _) => panic!("{name}: {:?}", result.err()),
        }
    }
    diff.report("constructors");
}

#[test]
fn observation_sequences_match_python() {
    let mut diff = Diff::default();
    let mut observations = 0;
    for case in fixture("sequences").as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let params = Params::from(&case["params"]);
        let mut monitor = Monitor::new(policy(&case["policy"]), &params.get()).unwrap();
        let fail_at = case["callback"]
            .get("fail_at")
            .and_then(Value::as_u64)
            .map(|k| k as usize);
        let mut calls = Vec::new();
        let mut callback = |d: &Decision| -> Result<(), String> {
            calls.push(d.steps);
            if Some(calls.len() - 1) == fail_at {
                Err("observation publication failed".into())
            } else {
                Ok(())
            }
        };
        let expected = &case["expected"];
        let history = expected["report"]["decision_history"].as_array().unwrap();
        let mut accepted = 0;
        for (index, (sample, result)) in case["observations"]
            .as_array()
            .unwrap()
            .iter()
            .zip(expected["results"].as_array().unwrap())
            .enumerate()
        {
            let sample = Sample::from(sample);
            let path = format!("{name}[{index}]");
            let actual = if case["callback"].is_null() {
                monitor.observe(&sample.get())
            } else {
                monitor.observe_with(&sample.get(), &mut callback)
            };
            observations += 1;
            match (actual, result.get("error")) {
                (Ok(decision), None) => {
                    diff.same(&history[accepted], &decision.to_json(), &path);
                    accepted += 1;
                }
                (Err(e), Some(error)) => same_error(error, &e, true, &path),
                (actual, _) => panic!("{path}: {actual:?} vs {result}"),
            }
        }
        diff.same(&expected["report"], &monitor.report(), name);
        let steps: Vec<u64> = calls.iter().map(|&s| s as u64).collect();
        assert_eq!(
            json!(steps),
            expected["callback_steps"],
            "{name}: callback calls"
        );
    }
    println!("sequences: {observations} observations");
    diff.report("sequences");
}

#[test]
fn evaluation_failure_reports_match_python() {
    let mut diff = Diff::default();
    for case in fixture("evaluation_failures").as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let params = Params::from(&case["params"]);
        let mut monitor = Monitor::new(policy(&case["policy"]), &params.get()).unwrap();
        for sample in case["observations"].as_array().unwrap() {
            // The invalid final sample is refused exactly as in Python.
            let _ = monitor.observe(&Sample::from(sample).get());
        }
        let completed = case["completed_steps"].as_u64().unwrap() as usize;
        let report = monitor.evaluation_failure_report(completed);
        diff.same(&case["expected"]["report"], &report, name);
    }
    diff.report("evaluation failures");
}

#[test]
fn port_observables_match_numpy() {
    let case = fixture("observables");
    let voltage = complexes(&case["voltage"]);
    let current = complexes(&case["current"]);
    let s11 = complexes(&case["s11"]);
    let incident = complexes(&case["incident_wave"]);
    let mut diff = Diff::default();
    for (k, (&v, &i)) in voltage.iter().zip(&current).enumerate() {
        let ports = port_observables(v, i);
        for (label, x, y) in [
            ("s11.re", s11[k].re, ports.s11.re),
            ("s11.im", s11[k].im, ports.s11.im),
            ("incident.re", incident[k].re, ports.incident_wave.re),
            ("incident.im", incident[k].im, ports.incident_wave.im),
        ] {
            let path = format!("observables[{k}].{label}");
            if x.is_nan() || y.is_nan() {
                assert!(x.is_nan() && y.is_nan(), "{path}: {x} vs {y}");
                diff.numbers += 1;
            } else {
                diff.number(&path, x, y);
            }
        }
    }
    // Array np.abs is NumPy's SIMD kernel, not the C runtime hypot.
    for (k, (z, expected)) in voltage
        .iter()
        .chain(&current)
        .zip(reals(&case["abs"]))
        .enumerate()
    {
        let actual = numpy_abs(*z);
        if expected.is_nan() {
            assert!(actual.is_nan(), "abs[{k}]");
        } else {
            diff.number(&format!("abs[{k}]"), expected, actual);
        }
    }
    diff.report("observables");
}

// --- Direct driver (Rust self-consistency) ---------------------------------

fn scene() -> Value {
    let a: Vec<_> = (0..=12).map(|i| i as f64 * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"automatic-duration-driver","revision":0,
        "name":"automatic-duration driver fixture","units":"m",
        "provenance":{"scope":"unqualified small Direct trajectory; not antenna evidence"},
        "materials":[{"id":"substrate","epsilon_r":3.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.05}}],
        "dielectrics":[{"id":"board","material_id":"substrate","bounds_m":[0.002,0.005,0.002,0.005,0.002,0.004]}],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.002,0.003,0.004,0.004]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.004,0.005,0.004,0.004]}],
        "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,
            "positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],
            "sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],
            "integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0}],
        "frequencies_hz":[1e9,2e9,3e9],"targets":[{"id":"band","start_hz":1e9,"stop_hz":3e9,"max_s11_db":-10,"weight":1}],
        "mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}})
}

fn driver_policy(max_ns: f64) -> Policy {
    policy(
        &json!({"min_ns":0.05,"initial_ns":0.1,"max_ns":max_ns,"check_window_ns":0.05,
        "samples_per_window":4,"consecutive_passes":2,"s11_tolerance":1e-3,
        "energy_decay_tolerance":1e-3,"minimum_cycles":0.01,"max_observations":4096}),
    )
}

#[test]
fn direct_driver_stops_early_replays_and_matches_fixed_trajectory() {
    // 2 ns allocation, 1.8 ns cap; the 0.9 ns pulse rings down well before it.
    let plan = ScenePlan::from_request(&scene(), None, &json!({"duration_ns":2.0})).unwrap();
    let prepared = plan.prepare_forward(0).unwrap();
    let config = prepared.config();
    let nf = config.frequencies.len();
    let mut driven = Direct::new(config).unwrap();
    let mut seen = Vec::new();
    let mut callback = |d: &Decision| -> Result<(), String> {
        seen.push(d.clone());
        Ok(())
    };
    let outcome = drive_direct(
        &mut driven,
        driver_policy(1.8),
        prepared.source,
        Some(&mut callback),
    )
    .unwrap();
    let report = outcome.receipt_report();
    println!(
        "driver: dt {:e} s, allocated {} steps, stopped at {} ({}), {} samples",
        config.dt,
        config.pulse.len(),
        outcome.completed_steps,
        report["stop_reason"],
        outcome.advances.len()
    );
    assert_eq!(seen.as_slice(), outcome.monitor.history());
    assert_eq!(report["actual_steps"], outcome.completed_steps);
    assert!(report["cost_scope"].is_string());
    // A genuine early stop: settled indicators before the floored cap.
    assert_eq!(report["stop_reason"], "indicators_converged");
    assert_eq!(report["converged"], true);
    assert!(outcome.monitor.converged());
    assert!(outcome.completed_steps < outcome.monitor.max_steps());
    assert!(outcome.monitor.max_steps() <= config.pulse.len());
    // One continuous trajectory: contiguous advances from step 0.
    assert_eq!(outcome.advances[0].0, 0);
    let mut cursor = 0;
    for &(start, count) in &outcome.advances {
        assert_eq!(start, cursor);
        cursor += count;
    }
    assert_eq!(cursor, outcome.completed_steps);
    assert_eq!(driven.state().completed_steps, outcome.completed_steps);
    assert!(outcome.completed_steps <= outcome.monitor.max_steps());

    // Replay with the public readback reproduces every decision.
    let mut replay = Direct::new(config).unwrap();
    let mut monitor = Monitor::new(
        driver_policy(1.8),
        &MonitorParams {
            dt_s: config.dt,
            max_steps: config.pulse.len(),
            frequencies_hz: config.frequencies,
            source_width_hz: prepared.source.width_hz,
            source_frequency_hz: prepared.source.frequency_hz,
            source_amplitude: prepared.source.amplitude,
        },
    )
    .unwrap();
    for &(_, count) in &outcome.advances {
        replay.advance(count).unwrap();
        monitor
            .observe(&Readback::from_state(replay.state(), nf).observation())
            .unwrap();
    }
    let mut diff = Diff::default();
    diff.same(&monitor.report(), &outcome.monitor.report(), "replay");
    diff.report("driver replay");

    // A fixed solve to the same step count is the same trajectory, bit for bit.
    let mut fixed = Direct::new(config).unwrap();
    fixed.advance(outcome.completed_steps).unwrap();
    let (a, b) = (driven.state(), fixed.state());
    let bits32 = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits32(&a.e), bits32(&b.e));
    assert_eq!(bits32(&a.h), bits32(&b.h));
    assert_eq!(bits32(&a.he), bits32(&b.he));
    assert_eq!(bits32(&a.hh), bits32(&b.hh));
    assert_eq!(a.port.map(f64::to_bits), b.port.map(f64::to_bits));
    assert_eq!(a.port_dft, b.port_dft);
    assert_eq!(a.history, b.history);
}

#[test]
fn direct_driver_refusals_and_failures_are_reported() {
    let plan = ScenePlan::from_request(&scene(), None, &json!({"duration_ns":1.0})).unwrap();
    let prepared = plan.prepare_forward(0).unwrap();
    let config = prepared.config();
    let source = prepared.source;

    // Rust has no reset: a used trajectory is refused before propagation.
    let mut used = Direct::new(config).unwrap();
    used.advance(1).unwrap();
    let refused = drive_direct(&mut used, driver_policy(0.9), source, None).unwrap_err();
    assert_eq!(refused.error.kind, ErrorKind::Value);
    assert!(refused.report.is_none());
    assert_eq!(used.state().completed_steps, 1);

    // Source parameters must reproduce the executed pulse.
    let mut fresh = Direct::new(config).unwrap();
    let wrong = GaussianSource {
        amplitude: 2. * source.amplitude,
        ..source
    };
    assert!(drive_direct(&mut fresh, driver_policy(0.9), wrong, None).is_err());
    assert_eq!(fresh.state().completed_steps, 0);

    // Incident normalization is the 50 ohm reference of the Python readback.
    let mut other = config;
    other.resistance = 49.;
    let mut fresh = Direct::new(other).unwrap();
    assert!(drive_direct(&mut fresh, driver_policy(0.9), source, None).is_err());

    // The pulse ends at 0.896 ns, so a 0.9 ns cap can never settle: the run
    // reaches the floored cap and is reported unconverged, not settled.
    let mut fresh = Direct::new(config).unwrap();
    let exhausted = drive_direct(&mut fresh, driver_policy(0.9), source, None).unwrap();
    let report = exhausted.receipt_report();
    assert_eq!(report["stop_reason"], "maximum_exhausted");
    assert_eq!(report["converged"], false);
    assert_eq!(report["failed"], false);
    assert_eq!(exhausted.completed_steps, exhausted.monitor.max_steps());
    assert_eq!(
        exhausted.completed_steps,
        (0.9e-9 / config.dt).floor() as usize
    );
    assert!(exhausted.completed_steps < config.pulse.len());

    // A policy cap beyond the allocation is the Python constructor refusal.
    let mut fresh = Direct::new(config).unwrap();
    let refused = drive_direct(&mut fresh, driver_policy(1000.), source, None).unwrap_err();
    assert_eq!(
        refused.error.message,
        "already-allocated native horizon must cover the policy maximum"
    );
    assert!(refused.report.is_none());

    // A failing callback stops the run as failed, never converged.
    let mut fresh = Direct::new(config).unwrap();
    let mut calls = 0;
    let mut callback = |_: &Decision| -> Result<(), String> {
        calls += 1;
        if calls == 2 {
            Err("publisher closed".into())
        } else {
            Ok(())
        }
    };
    let failed =
        drive_direct(&mut fresh, driver_policy(0.9), source, Some(&mut callback)).unwrap_err();
    assert_eq!(failed.error.kind, ErrorKind::Callback);
    assert_eq!(failed.error.message, "publisher closed");
    let report = failed.report.unwrap();
    assert_eq!(report["failed"], true);
    assert_eq!(report["converged"], false);
    assert_eq!(report["stop_reason"], "callback_failed");
    assert_eq!(report["actual_steps"], fresh.state().completed_steps);
    assert_eq!(report["decision_history"].as_array().unwrap().len(), 2);
    assert!(report["completed_steps_scope"].is_string());
}
