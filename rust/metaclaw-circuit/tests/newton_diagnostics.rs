use metaclaw_circuit::{
    Error, Result,
    numerics::{
        self, NewtonOptions,
        diagnostics::{DiagnosticLimits, DiagnosticPhase, DiagnosticSession, NewtonContext},
    },
};
use nalgebra::DMatrix;
use serde_json::{Value, json};
use std::cell::Cell;
fn snapshot(s: &DiagnosticSession) -> Value {
    serde_json::from_slice(&s.snapshot_bytes().unwrap()).unwrap()
}
fn run_success(session: Option<&DiagnosticSession>) -> (Value, (usize, usize)) {
    let calls = Cell::new(0);
    let jac = Cell::new(0);
    let f = |x: &[f64]| {
        calls.set(calls.get() + 1);
        Ok(vec![x[0] * x[0] - 2.])
    };
    let j = |x: &[f64]| {
        jac.set(jac.get() + 1);
        Ok(DMatrix::from_element(1, 1, 2. * x[0]))
    };
    let options = NewtonOptions::default();
    let out = if let Some(s) = session {
        numerics::solve_newton_with_jacobian_observed(&[0.1], &options, f, j, s)
    } else {
        numerics::solve_newton_with_jacobian(&[0.1], &options, f, j)
    }
    .unwrap();
    (serde_json::to_value(out).unwrap(), (calls.get(), jac.get()))
}
#[test]
fn default_and_observed_results_and_exact_evaluation_counts_match() {
    let before = run_success(None);
    let s = DiagnosticSession::new(1, Default::default()).unwrap();
    let after = run_success(Some(&s));
    assert_eq!(before, after);
    let data = snapshot(&s);
    assert_eq!(data["counts"]["newton_successes"], 1);
    assert_eq!(data["recent_failed_frames"], json!([]));
    assert_eq!(data["qualification_claim"], false);
    assert_eq!(data["complete"], true);
}
fn constant(
    session: Option<&DiagnosticSession>,
    options: &NewtonOptions,
) -> (String, usize, usize) {
    let r = Cell::new(0);
    let j = Cell::new(0);
    let f = |_: &[f64]| {
        r.set(r.get() + 1);
        Ok(vec![1.])
    };
    let a = |_: &[f64]| {
        j.set(j.get() + 1);
        Ok(DMatrix::identity(1, 1))
    };
    let error = if let Some(s) = session {
        numerics::solve_newton_with_jacobian_observed(&[1.], options, f, a, s)
    } else {
        numerics::solve_newton_with_jacobian(&[1.], options, f, a)
    }
    .unwrap_err();
    (format!("{error:?}"), r.get(), j.get())
}
#[test]
fn finite_rejected_trials_are_not_domain_errors_and_old_error_is_exact() {
    let options = NewtonOptions::default();
    let before = constant(None, &options);
    let s = DiagnosticSession::new(1, Default::default()).unwrap();
    assert_eq!(before, constant(Some(&s), &options));
    assert_eq!((before.1, before.2), (21, 1));
    let data = snapshot(&s);
    let frame = &data["recent_failed_frames"][0];
    assert_eq!(frame["attempted_trials"], 20);
    assert_eq!(frame["state"][0], json!({"kind":"finite","value":1.}));
    for t in frame["trials"].as_array().unwrap().iter().take(20) {
        assert_eq!(t["kind"], "insufficient_decrease");
        assert_eq!(t["returned_error"]["kind"], "unobserved");
        assert!(
            t["observed_nested_failed_frames"]
                .as_array()
                .unwrap()
                .is_empty()
        );
    }
}
fn nested(session: Option<&DiagnosticSession>, domain: bool) -> (String, usize) {
    let calls = Cell::new(0);
    let options = NewtonOptions {
        max_backtracks: 3,
        ..Default::default()
    };
    let _scope = session.map(|s| {
        s.scope(NewtonContext {
            phase: DiagnosticPhase::DrivenShooting,
            period_s: Some(0.5),
            grid_steps: Some(512),
            ..Default::default()
        })
    });
    let f = |x: &[f64]| -> Result<Vec<f64>> {
        calls.set(calls.get() + 1);
        if x[0] == 1. {
            return Ok(vec![1.]);
        }
        let _inner = session.map(|s| {
            s.scope(NewtonContext {
                phase: if domain {
                    DiagnosticPhase::TrStage
                } else {
                    DiagnosticPhase::Bdf2Endpoint
                },
                period_s: Some(0.5),
                grid_steps: Some(512),
                step_index: Some(7),
                time_s: Some(0.007),
                step_s: Some(0.001),
                ..Default::default()
            })
        });
        let inner_options = NewtonOptions {
            max_backtracks: 2,
            ..Default::default()
        };
        let inner = |_: &[f64]| -> Result<Vec<f64>> {
            calls.set(calls.get() + 1);
            if domain {
                Err(Error::AnalysisFailure {
                    stage: "manufactured model-domain refusal".into(),
                    receipt: json!({"source_unit_only":true,"within_domain":false}),
                })
            } else {
                Ok(vec![1.])
            }
        };
        let solved = if let Some(s) = session {
            numerics::solve_newton_with_jacobian_observed(
                &[0.],
                &inner_options,
                inner,
                |_| Ok(DMatrix::identity(1, 1)),
                s,
            )
        } else {
            numerics::solve_newton_with_jacobian(&[0.], &inner_options, inner, |_| {
                Ok(DMatrix::identity(1, 1))
            })
        };
        solved.map(|v| v.state)
    };
    let error = if let Some(s) = session {
        numerics::solve_newton_with_jacobian_observed(
            &[1.],
            &options,
            f,
            |_| Ok(DMatrix::identity(1, 1)),
            s,
        )
    } else {
        numerics::solve_newton_with_jacobian(&[1.], &options, f, |_| Ok(DMatrix::identity(1, 1)))
    }
    .unwrap_err();
    (format!("{error:?}"), calls.get())
}
#[test]
fn nested_inner_domain_or_integration_failure_is_linked_without_mislabeling_outer_error() {
    for domain in [false, true] {
        let before = nested(None, domain);
        let s = DiagnosticSession::new(1, Default::default()).unwrap();
        assert_eq!(before, nested(Some(&s), domain));
        assert!(before.0.contains("Newton line search"));
        let data = snapshot(&s);
        let frames = data["recent_failed_frames"].as_array().unwrap();
        let root = frames
            .iter()
            .find(|f| f["parent_frame_id"].is_null())
            .unwrap();
        assert_eq!(root["context"]["phase"], "driven_shooting");
        assert_eq!(root["attempted_trials"], 3);
        for t in root["trials"].as_array().unwrap().iter().take(3) {
            assert_eq!(t["kind"], "returned_error");
            let ids = t["observed_nested_failed_frames"].as_array().unwrap();
            assert_eq!(ids.len(), 1);
            let child = frames.iter().find(|f| f["id"] == ids[0]).unwrap();
            assert_eq!(child["context"]["grid_steps"], 512);
            assert_eq!(child["context"]["step_index"], 7);
            assert_eq!(
                child["error"]["kind"],
                if domain {
                    "analysis_failure"
                } else {
                    "non_converged"
                }
            );
            if domain {
                assert_eq!(child["residual_observed"], false);
                assert_eq!(child["residual"][0]["kind"], "unobserved");
            }
        }
        assert_eq!(data["complete"], true);
    }
}
#[test]
fn caps_eviction_and_missing_links_are_explicit_without_changing_math() {
    let limits = DiagnosticLimits {
        maximum_failed_frames: 1,
        maximum_trials: 1,
        ..Default::default()
    };
    let s = DiagnosticSession::new(1, limits).unwrap();
    let before = nested(None, true);
    assert_eq!(before, nested(Some(&s), true));
    let data = snapshot(&s);
    assert_eq!(data["recent_failed_frames"].as_array().unwrap().len(), 1);
    assert_eq!(data["complete"], false);
    assert!(data["counts"]["frame_evictions"].as_u64().unwrap() > 0);
    assert!(data["counts"]["trial_overflows"].as_u64().unwrap() > 0);
    assert!(data["missing_nested_links"].as_u64().unwrap() > 0);
}
#[test]
fn nonfinite_input_tags_and_serialization_budget_do_not_replace_math_error() {
    let s = DiagnosticSession::new(1, Default::default()).unwrap();
    let error = numerics::solve_newton_with_jacobian_observed(
        &[f64::NAN],
        &NewtonOptions::default(),
        |x| Ok(x.into()),
        |_| Ok(DMatrix::identity(1, 1)),
        &s,
    )
    .unwrap_err();
    assert!(matches!(error, Error::NonFinite));
    assert_eq!(
        snapshot(&s)["recent_failed_frames"][0]["state"][0]["kind"],
        "nan"
    );
    let tiny = DiagnosticSession::new(
        1,
        DiagnosticLimits {
            maximum_bytes: 64,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        constant(None, &Default::default()),
        constant(Some(&tiny), &Default::default())
    );
    assert!(tiny.snapshot_bytes().is_err());
}
#[test]
fn two_sessions_and_reentrant_callback_observation_have_no_shared_state() {
    let a = DiagnosticSession::new(1, Default::default()).unwrap();
    let b = DiagnosticSession::new(1, Default::default()).unwrap();
    let _scope = a.scope(NewtonContext {
        phase: DiagnosticPhase::DrivenShooting,
        grid_steps: Some(512),
        ..Default::default()
    });
    constant(Some(&a), &Default::default());
    let calls = Cell::new(0);
    let _ = numerics::solve_newton_with_jacobian_observed(
        &[1.],
        &Default::default(),
        |_| {
            calls.set(calls.get() + 1);
            let data = snapshot(&b);
            assert_eq!(data["active_frames"].as_array().unwrap().len(), 1);
            Ok(vec![1.])
        },
        |_| Ok(DMatrix::identity(1, 1)),
        &b,
    );
    assert_eq!(calls.get(), 21);
    assert_eq!(
        snapshot(&a)["recent_failed_frames"][0]["context"]["grid_steps"],
        512
    );
    assert!(snapshot(&b)["recent_failed_frames"][0]["context"]["grid_steps"].is_null());
}
#[test]
fn preflight_refuses_invalid_bounds_and_messages_truncate_truthfully() {
    assert!(DiagnosticSession::new(129, Default::default()).is_err());
    assert!(
        DiagnosticSession::new(
            1,
            DiagnosticLimits {
                maximum_scalar_cells: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
    let s = DiagnosticSession::new(1, Default::default()).unwrap();
    let _ = numerics::solve_newton_with_jacobian_observed(
        &[0.],
        &Default::default(),
        |_| Err(Error::Unsupported("λ".repeat(5000))),
        |_| Ok(DMatrix::identity(1, 1)),
        &s,
    );
    let data = snapshot(&s);
    assert_eq!(data["complete"], false);
    assert_eq!(data["truncated_error_messages"], 1);
    assert!(
        data["recent_failed_frames"][0]["error"]["message"]
            .as_str()
            .unwrap()
            .len()
            <= 1024
    );
}
fn recurse(depth: usize, session: Option<&DiagnosticSession>) -> Result<()> {
    let residual = |_: &[f64]| -> Result<Vec<f64>> {
        if depth == 0 {
            return Err(Error::Unsupported("manufactured innermost refusal".into()));
        }
        recurse(depth - 1, session)?;
        Ok(vec![0.])
    };
    if let Some(s) = session {
        numerics::solve_newton_with_jacobian_observed(
            &[0.],
            &Default::default(),
            residual,
            |_| Ok(DMatrix::identity(1, 1)),
            s,
        )?;
    } else {
        numerics::solve_newton_with_jacobian(&[0.], &Default::default(), residual, |_| {
            Ok(DMatrix::identity(1, 1))
        })?;
    }
    Ok(())
}
#[test]
fn depth_refusal_keeps_primary_error_and_marks_missing_evidence() {
    let expected = format!("{:?}", recurse(10, None).unwrap_err());
    let session = DiagnosticSession::new(1, Default::default()).unwrap();
    assert_eq!(
        expected,
        format!("{:?}", recurse(10, Some(&session)).unwrap_err())
    );
    let data = snapshot(&session);
    assert_eq!(data["counts"]["newton_calls"], 11);
    assert_eq!(data["counts"]["depth_refusals"], 3);
    assert_eq!(data["recent_failed_frames"].as_array().unwrap().len(), 8);
    assert_eq!(data["complete"], false);
}
