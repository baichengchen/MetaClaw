use metaclaw_harp::whole_device::{
    offline::Projection,
    preparation::Limits as ModelLimits,
    reconstruction::{FieldKind, Limits, ProjectedFamily, ReconstructionError},
    response::Limits as ResponseLimits,
};
use serde_json::Value;
#[path = "../tools/reconstruction_replay.rs"]
mod replay;
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/whole-device-reconstruction-original-01.json"
    ))
    .unwrap()
}
#[test]
fn original_current_model_and_full_physical_field_scaling() {
    let f = fixture();
    let result = replay::replay(&f).unwrap();
    assert_eq!(result["records"].as_array().unwrap().len(), 1);
    assert_eq!(result["records"][0]["field_values"], 12315);
    assert_eq!(result["records"][0]["field_blocks"], 33);
}
#[test]
fn exact_descriptor_owner_required_and_preparation_budget_cancel_refuse() {
    let f = fixture();
    let p = replay::prepared::prepared(&f["request"], None);
    let d = replay::prepared::descriptor(&p);
    let other = replay::prepared::descriptor(&p);
    let e = replay::prepared::values(&f["electric_basis"]);
    let h = replay::prepared::values(&f["magnetic_basis"]);
    let projection = Projection::prepare(&d, &e, 4, &h, 3, 1 << 20, || false).unwrap();
    let wrong = replay::width(&other, &p);
    assert_eq!(
        ProjectedFamily::prepare(
            &projection,
            &wrong,
            "family",
            [4e9, 8e9],
            1 << 20,
            ModelLimits::default(),
            || false
        )
        .err(),
        Some(ReconstructionError::Owner)
    );
    let width = replay::width(&d, &p);
    assert_eq!(
        ProjectedFamily::prepare(
            &projection,
            &width,
            "family",
            [4e9, 8e9],
            1,
            ModelLimits::default(),
            || false
        )
        .err(),
        Some(ReconstructionError::Budget)
    );
    assert_eq!(
        ProjectedFamily::prepare(
            &projection,
            &width,
            "family",
            [4e9, 8e9],
            1 << 20,
            ModelLimits::default(),
            || true
        )
        .err(),
        Some(ReconstructionError::Cancelled)
    );
}
#[test]
fn fresh_field_runs_repeat_exactly_and_chunking_does_not_change_values() {
    let f = fixture();
    let p = replay::prepared::prepared(&f["request"], None);
    let d = replay::prepared::descriptor(&p);
    let e = replay::prepared::values(&f["electric_basis"]);
    let h = replay::prepared::values(&f["magnetic_basis"]);
    let projection = Projection::prepare(&d, &e, 4, &h, 3, 1 << 20, || false).unwrap();
    let width = replay::width(&d, &p);
    let family = ProjectedFamily::prepare(
        &projection,
        &width,
        "family",
        [4e9, 8e9],
        1 << 20,
        ModelLimits::default(),
        || false,
    )
    .unwrap();
    assert_eq!(family.electric_rank(), 4);
    assert_eq!(family.magnetic_rank(), 3);
    assert!(core::ptr::eq(family.projection(), &projection));
    assert_eq!(family.model().rank(), 7);
    let mut first = vec![];
    let one = family
        .evaluate_fields(
            10.375,
            &[4.1e9, 5.9e9],
            Limits {
                row_chunk: 17,
                ..Limits::default()
            },
            ResponseLimits::default(),
            |b| {
                first.extend_from_slice(b.values);
                Ok(())
            },
            || false,
        )
        .unwrap();
    let mut second = vec![];
    let two = family
        .evaluate_fields(
            10.375,
            &[4.1e9, 5.9e9],
            Limits {
                row_chunk: 128,
                ..Limits::default()
            },
            ResponseLimits::default(),
            |b| {
                second.extend_from_slice(b.values);
                Ok(())
            },
            || false,
        )
        .unwrap();
    assert_eq!(first, second);
    assert_eq!(one.spectrum.s11, two.spectrum.s11);
    assert_eq!(one.spectrum.fresh_solve_count, 1);
    assert_eq!(two.spectrum.fresh_solve_count, 1);
    assert!(!one.spectrum.same_operator_factors_reused);
    assert!(!two.spectrum.same_operator_factors_reused);
}
#[test]
fn output_and_workspace_budgets_are_checked_before_sink() {
    let f = fixture();
    let p = replay::prepared::prepared(&f["request"], None);
    let d = replay::prepared::descriptor(&p);
    let e = replay::prepared::values(&f["electric_basis"]);
    let h = replay::prepared::values(&f["magnetic_basis"]);
    let projection = Projection::prepare(&d, &e, 4, &h, 3, 1 << 20, || false).unwrap();
    let width = replay::width(&d, &p);
    let family = ProjectedFamily::prepare(
        &projection,
        &width,
        "family",
        [4e9, 8e9],
        1 << 20,
        ModelLimits::default(),
        || false,
    )
    .unwrap();
    for limits in [
        Limits {
            maximum_output_bytes: 1,
            ..Limits::default()
        },
        Limits {
            maximum_workspace_bytes: 1,
            ..Limits::default()
        },
    ] {
        let mut called = false;
        let result = family.evaluate_fields(
            10.,
            &[5e9],
            limits,
            ResponseLimits::default(),
            |_| {
                called = true;
                Ok(())
            },
            || false,
        );
        assert_eq!(result.err(), Some(ReconstructionError::Budget));
        assert!(!called);
    }
}
#[test]
fn partial_sink_failure_or_cancellation_never_returns_completion() {
    use std::cell::Cell;
    let f = fixture();
    let p = replay::prepared::prepared(&f["request"], None);
    let d = replay::prepared::descriptor(&p);
    let e = replay::prepared::values(&f["electric_basis"]);
    let h = replay::prepared::values(&f["magnetic_basis"]);
    let projection = Projection::prepare(&d, &e, 4, &h, 3, 1 << 20, || false).unwrap();
    let width = replay::width(&d, &p);
    let family = ProjectedFamily::prepare(
        &projection,
        &width,
        "family",
        [4e9, 8e9],
        1 << 20,
        ModelLimits::default(),
        || false,
    )
    .unwrap();
    let mut blocks = 0;
    let failure = family.evaluate_fields(
        10.,
        &[5e9],
        Limits {
            row_chunk: 128,
            ..Limits::default()
        },
        ResponseLimits::default(),
        |b| {
            blocks += 1;
            assert_eq!(b.kind, FieldKind::Electric);
            Err(ReconstructionError::Output("retained write failure".into()))
        },
        || false,
    );
    assert_eq!(blocks, 1);
    assert_eq!(
        failure.err(),
        Some(ReconstructionError::Output("retained write failure".into()))
    );
    let stop = Cell::new(false);
    let failure = family.evaluate_fields(
        10.,
        &[5e9],
        Limits {
            row_chunk: 128,
            ..Limits::default()
        },
        ResponseLimits::default(),
        |_| {
            stop.set(true);
            Ok(())
        },
        || stop.get(),
    );
    assert_eq!(failure.err(), Some(ReconstructionError::Cancelled));
    let retry = family
        .evaluate_fields(
            10.,
            &[5e9],
            Limits::default(),
            ResponseLimits::default(),
            |_| Ok(()),
            || false,
        )
        .unwrap();
    assert_eq!(retry.field_values, 4105);
    assert_eq!(retry.spectrum.fresh_solve_count, 1);
}
