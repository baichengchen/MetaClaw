use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_lens::{
    planar_contract,
    planar_search::{self, Hooks},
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
    fail_sink: bool,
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
                "Owned test cancellation",
            ))
        } else {
            Ok(())
        }
    }
    fn progress(&mut self, _: &Value) -> Result<(), ApiError> {
        Ok(())
    }
    fn retain(&mut self, v: &Value) -> Result<(), ApiError> {
        if self.fail_sink && !self.checkpoints.is_empty() {
            return Err(ApiError::invalid("Required evidence unavailable"));
        }
        self.states.push(v.clone());
        Ok(())
    }
    fn checkpoint(&mut self, r: &Value, s: &Value) -> Result<(), ApiError> {
        assert_eq!(s["complete"], false);
        self.checkpoints.push(r.clone());
        Ok(())
    }
    fn propose(&mut self, v: &Value) -> Result<(Value, Value), ApiError> {
        self.requests.push(v.clone());
        Ok((
            self.proposals
                .pop_front()
                .ok_or_else(|| ApiError::invalid("Test advisor exhausted"))?,
            json!({"fixture":true}),
        ))
    }
}
fn scene() -> Value {
    let mut s = planar_contract::presets().unwrap()["default"].clone();
    s["frequencies_Hz"] = json!([s["reference_frequency_Hz"]]);
    s["observation"]["points_m"] = json!([[0.002, 0.001, 0.23]]);
    s["lenses"][0]["grid_shape"] = json!([4, 4]);
    s["optimization"]["max_seconds"] = json!(60.);
    s["optimization"]["max_evaluations"] = json!(6);
    s["optimization"]["variables"] =
        json!([{"path":"lenses.0.transform.position_m.0","lower":-0.02,"upper":0.02,"step":0.001}]);
    s
}
fn run(h: &mut Owner) -> Result<Value, ApiError> {
    planar_search::optimize(
        &scene(),
        &json!({"model":"fixture","endpoint_origin":"http://127.0.0.1:1"}),
        "test-search",
        "2026-10-13T00:00:00.000Z",
        h,
    )
}
fn owner() -> Owner {
    Owner {
        proposals: vec![json!({"values":[0.001]}), json!({"values":[-0.001]})].into(),
        ..Default::default()
    }
}
fn numerical_scene(fidelity: &str) -> Value {
    let mut s = scene();
    s["optimization"]["mode"] = json!("ado");
    s["optimization"]["max_evaluations"] = json!(if fidelity == "hybrid" { 7 } else { 5 });
    s["optimization"]["variables"] = json!([{"path":"lenses.0.transform.position_m.0","lower":-0.0002,"upper":0.0002,"step":0.0001}]);
    s["lenses"][0]["grid_shape"] = json!([1,1]);
    s["lenses"][0]["size_m"] = json!([0.0006,0.0006]);
    s["lenses"][0]["transform"]["position_m"] = json!([0.,0.,0.01]);
    s["lenses"][0]["min_thickness_m"] = json!(0.0002);
    s["lenses"][0]["max_thickness_m"] = json!(0.0003);
    s["lenses"][0]["thickness_step_m"] = json!(0.0001);
    s["lenses"][0]["min_feature_m"] = json!(0.0004);
    s["observation"]["points_m"] = json!([[0.002,0.001,0.02]]);
    s["beams"][0]["goal"]["points_m"] = json!([[0.,0.,0.02]]);
    s["solver"]["voxel_size_m"] = json!(0.0001);
    s["solver"]["max_voxels"] = json!(384);
    s["solver"]["domain_min_m"] = json!([-0.002,-0.002,0.009]);
    s["solver"]["domain_max_m"] = json!([0.002,0.002,0.012]);
    s
}

#[test]
fn numerical_search_finishes_with_actual_new_fields_and_bound_finalists() {
    for fidelity in ["pngf", "hybrid"] {
        let s = numerical_scene(fidelity);
        let mut h = Owner { proposals: vec![json!({"values":[0.0001]})].into(), ..Default::default() };
        let r = planar_search::optimize_with_fidelity(&s,
            &json!({"model":"scripted-test-advisor","endpoint_origin":"local_loopback"}),
            "numerical-search", "2026-10-13T00:00:00.000Z", fidelity, &mut h).unwrap();
        metaclaw_lens::planar_result::validate_result(&r, None, Some(&s)).unwrap();
        assert_eq!(r["fidelity"], fidelity);
        assert_eq!(r["search"]["evaluations"], if fidelity == "hybrid" { 7 } else { 5 });
        assert_eq!(r["search"]["fresh_final_evaluation"]["fresh_pngf_source_solve"], true);
        assert_eq!(r["search"]["fresh_final_evaluation"]["maximum_relative_complex_field_change"], 0.);
        let trace = r["search"]["trace"].as_array().unwrap();
        assert_eq!(trace.iter().filter(|row| row["kind"] == "physical_final_validation").count(), if fidelity == "hybrid" { 2 } else { 0 });
        let mut wrong = r.clone();
        wrong["search"]["requested_fidelity"] = json!("analytical");
        assert!(metaclaw_lens::planar_result::validate_result(&wrong, None, Some(&s)).is_err());
        if fidelity == "hybrid" {
            let mut wrong = r;
            let rows=wrong["search"]["trace"].as_array_mut().unwrap();
            let row=rows.iter_mut().find(|row| row["kind"] == "physical_final_validation").unwrap();
            row["candidate_id"] = json!("different-physical-model");
            assert!(metaclaw_lens::planar_result::validate_result(&wrong, None, Some(&s)).is_err());
        }
    }
}
#[test]
fn distinct_absolute_edits_finish_with_new_complete_fields() {
    let mut h = owner();
    let r = run(&mut h).unwrap();
    metaclaw_lens::planar_result::validate_result(&r, None, Some(&scene())).unwrap();
    assert_eq!(r["search"]["evaluations"], 6);
    assert_eq!(h.checkpoints.len(), 3);
    let f = &r["search"]["fresh_final_evaluation"];
    assert_eq!(f["performed"], true);
    assert_eq!(f["candidate_result_cache_used"], false);
    assert_ne!(f["previous_evaluation_id"], f["fresh_evaluation_id"]);
    assert_eq!(
        r["source_scene"]["lenses"][0]["transform"]["position_m"][0],
        0.
    );
    assert_eq!(
        h.requests[1]["evidence"]["evaluated_vectors"],
        json!([[0.], [0.001]])
    );
}
#[test]
fn duplicate_model_proposal_never_consumes_an_evaluation() {
    let mut h = owner();
    h.proposals.push_front(json!({"values":[0.]}));
    let r = run(&mut h).unwrap();
    assert_eq!(r["search"]["evaluations"], 6);
    assert_eq!(r["search"]["model_decisions"], 3);
    assert!(
        r["search"]["trace"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["kind"] == "duplicate_proposal")
    );
}
#[test]
fn invalid_model_edit_is_rejected_with_feedback_and_search_continues() {
    let mut h = owner();
    h.proposals.push_front(json!({"values":[0.0011]}));
    let r = run(&mut h).unwrap();
    metaclaw_lens::planar_result::validate_result(&r, None, Some(&scene())).unwrap();
    assert_eq!(r["search"]["stop_reason"], "evaluation_limit");
    assert_eq!(r["search"]["evaluations"], 6);
    assert_eq!(r["search"]["model_decisions"], 3);
    let trace = r["search"]["trace"].as_array().unwrap();
    let invalid: Vec<_> = trace.iter().filter(|v| v["kind"] == "invalid_proposal").collect();
    assert_eq!(invalid.len(), 1);
    assert_eq!(invalid[0]["decision"], 1);
    assert_eq!(invalid[0]["values"], json!([0.0011]));
    assert!(invalid[0]["reason"].as_str().unwrap().contains("lenses.0.transform.position_m.0"));
    assert!(!trace.iter().any(|v| v["kind"] == "proposal" && v["values"] == json!([0.0011])));
    assert_eq!(h.requests[1]["evidence"]["recent_rejections"], json!([invalid[0]]));
    assert_eq!(h.requests[1]["evidence"]["evaluated_vectors"], json!([[0.]]));
}
#[test]
fn exhausted_invalid_proposal_allowance_stops_with_fresh_final() {
    let mut h = owner();
    h.proposals = vec![json!({"values":[99]}); 31].into();
    let r = run(&mut h).unwrap();
    metaclaw_lens::planar_result::validate_result(&r, None, Some(&scene())).unwrap();
    assert_eq!(r["search"]["stop_reason"], "proposal_allowance_exhausted");
    assert_eq!(r["search"]["evaluations"], 4);
    assert_eq!(r["search"]["model_decisions"], 31);
    assert!(h.proposals.is_empty());
    assert!(!r["search"]["trace"].as_array().unwrap().iter().any(|v| matches!(v["kind"].as_str(), Some("proposal" | "search_failure"))));
    assert_eq!(r["search"]["fresh_final_evaluation"]["performed"], true);
    assert_eq!(
        r["candidate"]["lenses"][0]["transform"]["position_m"][0],
        0.
    );
}
#[test]
fn cancellation_and_deadline_retain_checkpoint_without_a_completed_result() {
    for deadline in [false, true] {
        let mut h = owner();
        h.cancel = !deadline;
        h.exhaust = deadline;
        assert_eq!(run(&mut h).unwrap_err().code, ErrorCode::Cancelled);
        assert_eq!(h.checkpoints.len(), 1);
        assert!(!h.states.iter().any(|v| {
            v["trace"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["kind"] == "fresh_final_evaluation")
        }));
    }
}
#[test]
fn required_evidence_failure_cannot_turn_into_a_successful_final() {
    let mut h = owner();
    h.fail_sink = true;
    assert_eq!(run(&mut h).unwrap_err().code, ErrorCode::Io);
    assert_eq!(h.checkpoints.len(), 1);
}
#[test]
fn final_geometry_and_trace_cannot_be_rebound_on_reopening() {
    let mut h = owner();
    let r = run(&mut h).unwrap();
    for path in [
        "/source_scene/lenses/0/material/epsilon_r",
        "/evaluated_scene/lenses/0/material/epsilon_r",
        "/candidate/lenses/0/transform/position_m/0",
        "/search/optimized_variables/0/step",
        "/search/fresh_final_evaluation/relative_repeatability_tolerance",
    ] {
        let mut bad = r.clone();
        *bad.pointer_mut(path).unwrap() = json!(9.);
        assert!(
            metaclaw_lens::planar_result::validate_result(&bad, None, Some(&scene())).is_err(),
            "{path}"
        );
    }
    let mut bad = r;
    bad["search"]["trace"].as_array_mut().unwrap().pop();
    assert!(metaclaw_lens::planar_result::validate_result(&bad, None, None).is_err());
}
#[test]
fn search_trace_export_and_reopen_preserve_complete_outputs() {
    let mut h = owner();
    let mut r = run(&mut h).unwrap();
    let root = std::env::current_dir().unwrap().join("tmp").join(format!(
        "planar-search-export-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).unwrap();
    metaclaw_lens::planar_outputs::save(&root, &mut r).unwrap();
    assert!(
        r["artifacts"]
            .as_array()
            .unwrap()
            .contains(&json!("trace.yaml"))
    );
    let reopened = metaclaw_lens::planar_outputs::verify(&root).unwrap();
    assert_eq!(r, reopened);
    let file = root.join("trace.yaml");
    std::fs::write(&file, "mode: fabricated\n").unwrap();
    assert!(metaclaw_lens::planar_outputs::verify(&root).is_err());
    std::fs::remove_dir_all(root).unwrap();
}
