use metaclaw_studio::rfic60::{self, STUDY, admit, stability};
use serde_json::{Value, json};

#[test]
fn retained_complete_evidence_and_scope_are_preserved() {
    let s = admit(STUDY).unwrap();
    assert_eq!(s.candidates.len(), 2);
    assert_eq!(s.selected_candidate_id, "s1");
    assert_eq!(
        s.raw_proposal,
        "{\"cq_ff\": 40.0, \"lq_ph\": 100.0, \"vcc_v\": 1.4, \"vbias_v\": 1.1}"
    );
    assert!(rfic60::EVIDENCE.starts_with(b"PK\x03\x04"));
    let html = rfic60::view::study(&s);
    assert_eq!(html.matches("data-rfic60-frequency=").count(), 6);
    assert_eq!(html.matches("data-rfic60-complex=").count(), 24);
    assert!(html.contains("Gemma 4 E4B corrective S1 / step-0192"));
    assert!(html.contains("blocked · not executed"));
    assert!(!html.contains("data-action=\"run"));
}

#[test]
fn altered_ownership_frequency_proposal_and_physical_success_refuse() {
    let baseline: Value = serde_json::from_str(STUDY).unwrap();
    for (pointer, value) in [
        ("/schema", json!("unrelated")),
        ("/created_at", json!("2026-02-30T11:01:38Z")),
        ("/created_at", json!("not a date")),
        ("/adapter/inference_id", json!("")),
        ("/selected_candidate_id", json!("missing")),
        ("/candidates/1/id", json!("baseline")),
        ("/candidates/0/proposal/cq_ff", json!(61)),
        ("/candidates/0/proposal/lq_ph", json!(49)),
        ("/candidates/0/pdc_w", json!(-1)),
        ("/candidates/0/frequency_hz/1", json!(59e9)),
        ("/candidates/0/s_re/1", json!([[0, 0]])),
        ("/candidates/0/model_limits_passed", json!(null)),
        ("/physical_gates/hfss/executed", json!(true)),
        ("/physical_gates/pngf/status", json!("passed")),
        (
            "/evidence_url",
            json!("https://example.invalid/evidence.zip"),
        ),
        ("/assumptions", json!([])),
    ] {
        let mut v = baseline.clone();
        *v.pointer_mut(pointer).unwrap() = value;
        assert!(admit(&v.to_string()).is_err(), "{pointer}");
    }
    let mut extra = baseline;
    extra["physical_gates"]["hfss"]["additional"] = json!(true);
    assert!(admit(&extra.to_string()).is_err());
    assert!(admit(&" ".repeat(4_000_001)).is_err());
}

#[test]
fn singular_and_overflow_stability_remain_unknown() {
    let zero = [[0.; 2]; 2];
    let s = stability(zero, zero);
    assert!(s.k.is_none());
    assert_eq!(s.abs_delta, Some(0.));
    assert_eq!(s.status, "unknown");
    assert_eq!(rfic60::db(0., 0.), "−∞");
    let huge = [[1e300; 2]; 2];
    let s = stability(huge, zero);
    assert!(s.k.is_none());
    assert!(s.abs_delta.is_none());
    assert_eq!(s.status, "unknown");
    let s = stability([[0., 0.1], [0.1, 0.]], zero);
    assert_eq!(s.status, "passed");
    let s = stability([[2., 1.], [1., 2.]], zero);
    assert_eq!(s.status, "failed");
}

#[test]
#[ignore = "Reads original TypeScript numerical/admission fixture; no execution"]
fn original_typescript_contract_and_frequency_local_math() {
    let p = std::env::var("METACLAW_RFIC60_ORACLE").expect("fixture path");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    for case in v["admission"].as_array().unwrap() {
        assert_eq!(
            admit(&case["study"].to_string()).is_ok(),
            case["admitted"].as_bool().unwrap()
        );
    }
    for case in v["stability"].as_array().unwrap() {
        let actual = stability(
            serde_json::from_value(case["real"].clone()).unwrap(),
            serde_json::from_value(case["imaginary"].clone()).unwrap(),
        );
        assert_eq!(actual.status, case["expected"]["status"]);
        for (a, key) in [(actual.k, "k"), (actual.abs_delta, "absDelta")] {
            let b = case["expected"][key].as_f64();
            match (a, b) {
                (Some(a), Some(b)) => assert!((a - b).abs() <= 2e-14 * b.abs().max(1.)),
                _ => assert_eq!(a, b),
            }
        }
    }
}
