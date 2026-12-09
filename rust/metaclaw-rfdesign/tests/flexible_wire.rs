use metaclaw_rfdesign::flexible_wire::{self as wire, Config};
use serde_json::json;
#[test]
fn original_geometry_policy_and_source_extent() {
    for q in [-40., 0., 40.] {
        let mesh = wire::mesh::build(q, 0.0005, wire::RADIUS_M).unwrap();
        let v = serde_json::to_value(&mesh).unwrap();
        assert_eq!(v["nodes_m"].as_array().unwrap().len(), 117);
        assert_eq!(
            v["source_segments"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|v| **v == true)
                .count(),
            4
        );
        assert!(
            (wire::mesh::source_weights(&mesh)
                .unwrap()
                .iter()
                .sum::<f64>()
                - 1.)
                .abs()
                < 1e-12
        );
    }
    for (q, step, radius) in [
        (41., 0.0005, 5e-5),
        (0., 0.0001, 5e-5),
        (0., 0.0011, 5e-5),
        (0., 0.0005, 6e-5),
        (40., 0.0004, 5e-5),
    ] {
        assert!(wire::mesh::build(q, step, radius).is_err());
    }
}
#[test]
fn cancellation_and_admission_fail_before_success() {
    let config = Config::default();
    assert_eq!(
        wire::solve(&config, &[], &|| true).unwrap_err().code,
        "cancelled"
    );
    let mesh = wire::mesh::build(0., 0.0005, 5e-5).unwrap();
    assert_eq!(
        wire::operator::assemble(&mesh, wire::FREQUENCY_HZ, 1e-6, 1e-8, &|| true)
            .err()
            .unwrap()
            .code,
        "cancelled"
    );
    assert!(
        wire::fields::evaluate(&mesh, &[], &[], wire::FREQUENCY_HZ, 5., 24, &|| false).is_err()
    );
    let bad: Config = serde_json::from_value(json!({"frequency_hz":2.5e9})).unwrap();
    assert!(wire::solve(&bad, &[], &|| false).is_err());
    assert!(wire::solve(&config, &[[f64::NAN, 0., 0.]], &|| false).is_err());
    assert!(wire::fields::sphere(0, 32).is_err());
    assert!(wire::fields::sphere(16, 0).is_err());
}

#[test]
fn cancellation_after_progress_stops_assembly_and_field_traversals() {
    use std::cell::Cell;
    let mesh = wire::mesh::build(40., 0.0005, wire::RADIUS_M).unwrap();
    let calls = Cell::new(0);
    let cancelled = || {
        calls.set(calls.get() + 1);
        calls.get() >= 4
    };
    let error = wire::operator::assemble(&mesh, wire::FREQUENCY_HZ, 1e-6, 1e-8, &cancelled)
        .err()
        .unwrap();
    assert_eq!(error.code, "cancelled");
    assert_eq!(calls.get(), 4);
    let coeff = vec![wire::C(1., 0.); 115];
    calls.set(0);
    let error = wire::fields::evaluate(
        &mesh,
        &coeff,
        &[[0., 0.01, 0.02]; 8],
        wire::FREQUENCY_HZ,
        5.,
        24,
        &cancelled,
    )
    .err()
    .unwrap();
    assert_eq!(error.code, "cancelled");
    assert_eq!(calls.get(), 4);
    calls.set(0);
    let error = wire::fields::far_field(
        &mesh,
        &coeff,
        &[[0., 1., 0.]; 8],
        wire::FREQUENCY_HZ,
        16,
        &cancelled,
    )
    .err()
    .unwrap();
    assert_eq!(error.code, "cancelled");
    assert_eq!(calls.get(), 4);
}
