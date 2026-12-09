#[path = "support/float64_fixture.rs"]
#[allow(dead_code)]
mod support;
use metaclaw_harp::{
    float64::{hybrid::Plan, session::Session as Native},
    whole_device::{
        window_native_worker::{Limits, Session},
        window_payload,
    },
};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};
fn root() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let parent = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .canonicalize()
        .unwrap();
    let p = parent.join(format!(
        "fp64-worker-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&p).unwrap();
    p
}
fn cleanup(root: &Path) {
    for entry in std::fs::read_dir(root).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            cleanup(&p)
        } else {
            std::fs::remove_file(p).unwrap();
        }
    }
    std::fs::remove_dir(root).unwrap();
}
fn limits() -> Limits {
    Limits {
        maximum_output_bytes: 1 << 20,
        maximum_queries: 8,
        query_seconds: 10.,
        session_seconds: 30.,
    }
}
fn query(frequencies: &[f64]) -> Value {
    json!({"schema":"metaclaw.harp-finite-window-query/1","family_id":"test-family","width_mm":10.,"frequencies_hz":frequencies,"accuracy_policy":"validated_points","expected_evaluations":3})
}
fn check(native: Native<'_>, root: &Path) {
    let q = query(native.config().frequencies);
    let n = native.config().pulse.len();
    let mut owner = Session::new(
        native,
        root,
        &q,
        limits(),
        json!({"model_id":"fixture","load_and_admission_s":0.}),
    )
    .unwrap();
    let first = owner.evaluate("first", &q, || false).unwrap();
    let second = owner.evaluate("second", &q, || false).unwrap();
    assert_eq!(first["event"], "result");
    assert_eq!(second["result"]["native"]["fresh_solve_count"], 2);
    for name in [
        "voltage",
        "current",
        "source_voltage",
        "s11",
        "impedance_ohm",
        "impedance_pole",
        "excitation_valid",
    ] {
        assert_eq!(first["result"][name], second["result"][name]);
    }
    window_payload::verify_arrays(&root.join("second/payload.npz"), &second["result"], 1 << 20)
        .unwrap();
    let saved: Value =
        serde_json::from_slice(&std::fs::read(root.join("second/RESULT.json")).unwrap()).unwrap();
    assert_eq!(saved, second["result"]);
    let mut calls = 0;
    let failed = owner
        .evaluate("cancelled", &q, || {
            calls += 1;
            calls > 3
        })
        .unwrap();
    assert_eq!(failed["event"], "failed");
    assert_eq!(failed["completed_steps_this_attempt"], 3);
    assert!(!root.join("cancelled/complete.json").exists());
    assert_eq!(owner.fresh_solve_count(), 2);
    let fresh = owner.evaluate("fresh", &q, || false).unwrap();
    assert_eq!(fresh["result"]["s11"], first["result"]["s11"]);
    assert_eq!(fresh["result"]["native"]["fresh_solve_count"], 3);
    let closed = owner.close("test").unwrap();
    assert_eq!(closed["owned_dynamic_resources_released"], true);
    assert_eq!(closed["full_grid_steps"], 3 * n + 3);
    assert!(owner.evaluate("after-close", &q, || false).is_err());
    assert!(owner.close("twice").is_err());
}
#[test]
fn three_actual_native_modes_keep_state_allocation_reset_cancel_and_durable_outputs() {
    let f = support::Fixture::parse(include_str!("fixtures/hybrid-cpu-oracle-01.json"));
    let mut direct = f.config(false);
    direct.observer = None;
    let mut local = f.config(true);
    local.observer = None;
    let plan = Plan::prepare(local, &f.local, &f.loss).unwrap();
    let maps = plan.project(&f.basis, 3).unwrap();
    let r = root();
    check(Native::direct(direct, 1 << 20).unwrap(), &r.join("direct"));
    check(
        Native::local(&plan, None, 1 << 20).unwrap(),
        &r.join("hybrid"),
    );
    check(
        Native::local(&plan, Some(&maps), 1 << 20).unwrap(),
        &r.join("response"),
    );
    cleanup(&r);
}
#[test]
fn changed_query_and_repeated_owner_refuse_before_propagation() {
    let f = support::Fixture::parse(include_str!("fixtures/hybrid-cpu-oracle-01.json"));
    let mut c = f.config(false);
    c.observer = None;
    let q = query(c.frequencies);
    let r = root();
    let mut owner = Session::new(
        Native::direct(c, 1 << 20).unwrap(),
        &r.join("owner"),
        &q,
        limits(),
        json!({}),
    )
    .unwrap();
    for key in [
        "family_id",
        "width_mm",
        "expected_evaluations",
        "frequencies_hz",
    ] {
        let mut bad = q.clone();
        bad[key] = match key {
            "family_id" => json!("different"),
            "width_mm" => json!(10.5),
            "expected_evaluations" => json!(4),
            _ => json!([1e9]),
        };
        assert!(owner.evaluate("different", &bad, || false).is_err());
    }
    assert!(!r.join("owner/different").exists());
    assert_eq!(owner.fresh_solve_count(), 0);
    assert!(
        Session::new(
            Native::direct(c, 1 << 20).unwrap(),
            &r.join("owner"),
            &q,
            limits(),
            json!({})
        )
        .is_err()
    );
    let closed = owner.close("refusals").unwrap();
    assert_eq!(closed["full_grid_steps"], 0);
    cleanup(&r);
}
#[test]
fn invalid_limits_observers_and_unknown_frequency_fail_without_creating_owner() {
    let f = support::Fixture::parse(include_str!("fixtures/hybrid-cpu-oracle-01.json"));
    let q = query(&f.frequencies);
    let r = root();
    assert!(
        Session::new(
            Native::direct(f.config(false), 1 << 20).unwrap(),
            &r.join("observer"),
            &q,
            limits(),
            json!({})
        )
        .is_err()
    );
    let mut c = f.config(false);
    c.observer = None;
    let mut bad = q.clone();
    bad["frequencies_hz"] = json!([1e9]);
    assert!(
        Session::new(
            Native::direct(c, 1 << 20).unwrap(),
            &r.join("freq"),
            &bad,
            limits(),
            json!({})
        )
        .is_err()
    );
    let mut l = limits();
    l.session_seconds = f64::NAN;
    assert!(l.validate().is_err());
    l = limits();
    l.maximum_output_bytes = usize::MAX;
    assert!(l.validate().is_err());
    assert_eq!(std::fs::read_dir(&r).unwrap().count(), 0);
    cleanup(&r);
}
