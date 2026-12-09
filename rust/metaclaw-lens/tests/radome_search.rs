use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_lens::{
    radome_contract,
    radome_search::{self, Hooks},
};
use serde_json::{Value, json};
use std::collections::VecDeque;
#[derive(Default)]
struct Owner {
    proposals: VecDeque<Value>,
    requests: Vec<Value>,
    states: Vec<Value>,
    checkpoints: Vec<Value>,
    cancel: bool,
    exhaust: bool,
    fail_retain: bool,
}
impl Hooks for Owner {
    fn elapsed_seconds(&self) -> f64 {
        if self.exhaust && !self.checkpoints.is_empty() {
            59.9
        } else {
            0.
        }
    }
    fn check(&mut self) -> Result<(), ApiError> {
        if self.cancel && !self.checkpoints.is_empty() {
            Err(ApiError::new(
                ErrorCode::Cancelled,
                "test owned cancellation",
            ))
        } else {
            Ok(())
        }
    }
    fn progress(&mut self, _: &Value) -> Result<(), ApiError> {
        Ok(())
    }
    fn retain(&mut self, v: &Value) -> Result<(), ApiError> {
        if self.fail_retain {
            return Err(ApiError::invalid("test durable sink failed"));
        }
        self.states.push(v.clone());
        Ok(())
    }
    fn checkpoint(&mut self, v: &Value, s: &Value) -> Result<(), ApiError> {
        assert_eq!(s["complete"], false);
        assert_eq!(v["evaluation"]["probe_count"], 1);
        self.checkpoints.push(v.clone());
        Ok(())
    }
    fn propose(&mut self, v: &Value) -> Result<(Value, Value), ApiError> {
        self.requests.push(v.clone());
        Ok((
            self.proposals
                .pop_front()
                .ok_or_else(|| ApiError::invalid("No further fixture proposal"))?,
            json!({"fixture":true}),
        ))
    }
}
fn scene() -> Value {
    let mut s = radome_contract::default_scene();
    s["grid_shape"] = json!([8, 8]);
    s["pitch_m"] = json!(0.001);
    s["cap_radius_m"] = json!(0.04);
    s["target_m"] = json!([0., 0., 3.]);
    s["observation"]["offsets_m"] = json!([
        [0., 0., 0.],
        [0.1, 0., 0.],
        [-0.1, 0., 0.],
        [0., 0.1, 0.],
        [0., -0.1, 0.],
        [0., 0., -1.],
        [0., 0., 1.]
    ]);
    s["optimization"]["max_evaluations"] = json!(5);
    s["optimization"]["max_seconds"] = json!(60.);
    s
}
#[test]
fn actual_search_keeps_controls_new_proposal_and_fresh_complete_final() {
    let mut h = Owner {
        proposals: VecDeque::from([json!({"values":[0.1,0.,0.,0.]})]),
        ..Owner::default()
    };
    let r = radome_search::optimize(&scene(), "explicit-fixture", "new-run", &mut h).unwrap();
    let rows = r["search"]["trace"].as_array().unwrap();
    assert_eq!(rows.len(), 5);
    assert_eq!(
        rows.iter()
            .map(|v| v["kind"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec![
            "no_lens",
            "uniform_control",
            "initialization",
            "ado_proposal",
            "fresh_final"
        ]
    );
    assert_eq!(rows.last().unwrap()["candidate_id"], r["candidate_id"]);
    assert_eq!(r["evaluation"]["probe_count"], 7);
    assert_eq!(r["evaluation"]["evaluated_cell_count"], 64);
    assert_eq!(h.requests.len(), 1);
    assert_eq!(h.requests[0]["model"], "explicit-fixture");
    assert_eq!(
        h.requests[0]["schema"]["properties"]["values"]["not"]["enum"],
        json!([[0., 0., 0., 0.]])
    );
    assert_eq!(h.checkpoints.len(), 2);
    assert!(
        h.checkpoints[1]["metrics"]["target_intensity"]
            .as_f64()
            .unwrap()
            >= h.checkpoints[0]["metrics"]["target_intensity"]
                .as_f64()
                .unwrap()
    );
}
#[test]
fn duplicate_rejection_does_not_spend_a_solve_and_bound_exhaustion_keeps_checkpoint() {
    let mut h = Owner {
        proposals: VecDeque::from([
            json!({"values":[0.,0.,0.,0.]}),
            json!({"values":[0.1,0.,0.,0.]}),
        ]),
        ..Owner::default()
    };
    let r = radome_search::optimize(&scene(), "fixture", "repeat", &mut h).unwrap();
    assert_eq!(r["search"]["evaluations"], 5);
    assert_eq!(r["search"]["proposals"][0]["status"], "duplicate_rejected");
    assert_eq!(h.requests.len(), 2);
    let mut h = Owner {
        proposals: VecDeque::from(vec![json!({"values":[0.,0.,0.,0.]}); 3]),
        ..Owner::default()
    };
    assert!(radome_search::optimize(&scene(), "fixture", "bounded", &mut h).is_err());
    assert_eq!(h.requests.len(), 3);
    assert_eq!(
        h.states.last().unwrap()["status"],
        "proposal_allowance_exhausted"
    );
    assert_eq!(h.checkpoints.len(), 1);
}
#[test]
fn invalid_model_proposals_never_become_numerical_inputs() {
    for p in [
        json!({"values":[0.1,0.,0.,0.],"score":99}),
        json!({"values":[0.123,0.,0.,0.]}),
        json!({"values":[99.,0.,0.,0.]}),
    ] {
        let mut h = Owner {
            proposals: VecDeque::from([p]),
            ..Owner::default()
        };
        assert!(radome_search::optimize(&scene(), "fixture", "invalid", &mut h).is_err());
        assert_eq!(h.states.last().unwrap()["evaluations"], 3);
        assert_eq!(h.checkpoints.len(), 1);
    }
}
#[test]
fn timeout_cancel_and_durable_failure_never_fabricate_fresh_final() {
    for mut h in [
        Owner {
            exhaust: true,
            ..Owner::default()
        },
        Owner {
            cancel: true,
            ..Owner::default()
        },
        Owner {
            fail_retain: true,
            ..Owner::default()
        },
    ] {
        assert!(radome_search::optimize(&scene(), "fixture", "interrupted", &mut h).is_err());
        assert!(h.requests.is_empty());
        assert!(h.states.iter().all(|v| v["complete"] == false));
    }
    assert!(radome_search::optimize(&scene(), "", "absent", &mut Owner::default()).is_err());
}
