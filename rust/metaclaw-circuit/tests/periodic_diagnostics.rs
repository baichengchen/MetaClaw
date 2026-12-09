use metaclaw_circuit::{
    DaeModel, Error, JacobianEntries, Result,
    numerics::diagnostics::DiagnosticSession,
    periodic::{self, IntegrationMethod, ShootingOptions, TimeOptions},
};
use serde_json::{Value, json};
use std::{cell::Cell, f64::consts::TAU};

#[derive(Default)]
struct Counts {
    q: Cell<usize>,
    f: Cell<usize>,
    j: Cell<usize>,
}
impl Counts {
    fn values(&self) -> [usize; 3] {
        [self.q.get(), self.f.get(), self.j.get()]
    }
}
struct Rc<'a> {
    counts: &'a Counts,
    refuse: bool,
}
impl DaeModel for Rc<'_> {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.counts.q.set(self.counts.q.get() + 1);
        out.copy_from_slice(&[0.1 * x[0], 0.]);
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.counts.f.set(self.counts.f.get() + 1);
        if self.refuse && x[0] > 0.25 {
            return Err(Error::AnalysisFailure {
                stage: "manufactured source-only model-domain boundary".into(),
                receipt: json!({"within_domain":false,"source_test_not_device_qualification":true}),
            });
        }
        out.copy_from_slice(&[x[0], x[1] - x[0]]);
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        self.counts.j.set(self.counts.j.get() + 1);
        Ok(Some(JacobianEntries {
            dimension: 2,
            charge: vec![(0, 0, 0.1)],
            current: vec![(0, 0, 1.), (1, 1, 1.), (1, 0, -1.)],
        }))
    }
}
fn options() -> ShootingOptions {
    ShootingOptions {
        time: TimeOptions {
            method: IntegrationMethod::ConstrainedTrBdf2,
            charge_rank: Some(1),
            ..Default::default()
        },
        ..ShootingOptions::with_scales(vec![1.; 2])
    }
}
fn source(t: f64, out: &mut [f64]) -> Result<()> {
    out.copy_from_slice(&[(TAU * t).sin(), 0.]);
    Ok(())
}
fn run(
    steps: usize,
    refuse: bool,
    session: Option<&DiagnosticSession>,
) -> (std::result::Result<Value, String>, [usize; 3]) {
    let counts = Counts::default();
    let model = Rc {
        counts: &counts,
        refuse,
    };
    let result = if let Some(s) = session {
        periodic::driven_pss_observed(&model, &source, &[0.; 2], 1., steps, &options(), s)
    } else {
        periodic::driven_pss(&model, &source, &[0.; 2], 1., steps, &options())
    };
    (
        result
            .map(|x| serde_json::to_value(x).unwrap())
            .map_err(|e| format!("{e:?}")),
        counts.values(),
    )
}
#[test]
fn three_actual_grids_keep_every_endpoint_stage_source_and_model_call_exact() {
    for steps in [512, 1024, 2048] {
        let plain = run(steps, false, None);
        let session = DiagnosticSession::new(2, Default::default()).unwrap();
        let observed = run(steps, false, Some(&session));
        assert_eq!(plain, observed, "actual grid {steps}");
        let orbit = observed.0.unwrap();
        assert_eq!(
            orbit["trajectory"]["states"].as_array().unwrap().len(),
            steps + 1
        );
        assert_eq!(
            orbit["trajectory"]["stage_states"]
                .as_array()
                .unwrap()
                .len(),
            steps
        );
        assert_eq!(orbit["source_samples"].as_array().unwrap().len(), steps + 1);
        assert_eq!(
            orbit["stage_source_samples"].as_array().unwrap().len(),
            steps
        );
        assert!(session.complete());
        let trace: Value = serde_json::from_slice(&session.snapshot_bytes().unwrap()).unwrap();
        assert_eq!(trace["counts"]["newton_failures"], 0);
        assert!(trace["counts"]["newton_calls"].as_u64().unwrap() > steps as u64);
        assert!(
            trace["last_observed_context"]["phase"] == "bdf2_endpoint"
                || trace["last_observed_context"]["phase"] == "tr_stage"
        );
    }
}
#[test]
fn failed_initial_shooting_trajectory_preserves_nested_domain_error_and_actual_step_context() {
    let plain = run(64, true, None);
    let session = DiagnosticSession::new(2, Default::default()).unwrap();
    let observed = run(64, true, Some(&session));
    assert_eq!(plain, observed);
    assert!(observed.0.unwrap_err().contains("Newton line search"));
    let trace: Value = serde_json::from_slice(&session.snapshot_bytes().unwrap()).unwrap();
    let frames = trace["recent_failed_frames"].as_array().unwrap();
    assert!(
        frames
            .iter()
            .flat_map(|f| f["trials"].as_array().unwrap())
            .any(|t| t["kind"] == "returned_error"
                && t["returned_error"]["kind"] == "analysis_failure"
                && t["returned_error"]["message"]
                    .as_str()
                    .is_some_and(|s| s.contains("manufactured source-only model-domain boundary")))
    );
    let outer = frames
        .iter()
        .find(|f| f["parent_frame_id"].is_null())
        .unwrap();
    assert_eq!(outer["context"]["phase"], "driven_shooting");
    assert_eq!(outer["error_origin"], "initial_residual");
    let child_ids = outer["failure_children"].as_array().unwrap();
    assert!(!child_ids.is_empty());
    for id in child_ids {
        let child = frames.iter().find(|f| f["id"] == *id).unwrap();
        assert_eq!(child["context"]["grid_steps"], 64);
        assert!(child["context"]["step_index"].as_u64().unwrap() > 0);
        assert!(matches!(
            child["context"]["phase"].as_str(),
            Some("tr_stage" | "bdf2_endpoint")
        ));
        assert_eq!(
            child["context"]["integration_method"],
            "constrained_tr_bdf2"
        );
    }
    assert_eq!(trace["complete"], true);
}
