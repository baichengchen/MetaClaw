//! Caller-owned manufactured guard contracts; never compiled into the worker.
use super::*;
use crate as circuit;
#[path = "../../tests/support/advanced_guard_fixtures.rs"]
mod fixtures;
fn find_refusal(v: &Value) -> Option<&Value> {
    if v["schema"] == "metaclaw.circuit-operating-limits-refusal/1" {
        return Some(v);
    }
    match v {
        Value::Object(o) => o.values().find_map(find_refusal),
        Value::Array(a) => a.iter().find_map(find_refusal),
        _ => None,
    }
}
#[test]
fn thirteen_actual_analysis_branches_refuse_manufactured_guard_after_otherwise_converged_math() {
    for kind in [
        "hb",
        "hb_refined",
        "hb_sweep",
        "envelope",
        "envelope_accelerated",
        "bandlimited_envelope",
        "transient",
        "transient_sparse",
        "adaptive_transient",
        "driven_pss",
        "periodic_rf",
        "autonomous_rf",
        "power_characterization",
    ] {
        let input = if kind == "autonomous_rf" {
            fixtures::autonomous_input()
        } else {
            fixtures::base(fixtures::analysis(kind, 0.), 0.)
        };
        let request: Request = serde_json::from_value(input).unwrap();
        let mut plain = request.clone();
        plain.require_operating_limits = false;
        let converged = execute_internal(plain, None, None)
            .unwrap_or_else(|e| panic!("old math {kind}: {e:?}"));
        assert_eq!(converged["status"], "numerical_converged");
        let mut manufactured = operating_limits::Guard::new(&request.network).unwrap();
        manufactured.manufactured = Some(|state, _| (-2. ..=-1.).contains(&state[0]));
        let error = execute_internal(request, None, Some(manufactured)).unwrap_err();
        let Error::AnalysisFailure { receipt, .. } = error else {
            panic!("new guard did not identify {kind}: {error:?}")
        };
        let refusal = find_refusal(&receipt)
            .unwrap_or_else(|| panic!("missing guard-specific {kind}: {receipt}"));
        assert_eq!(refusal["all_passed"], false, "{kind}");
        assert_eq!(refusal["checked_samples"], 1, "{kind}");
        assert!(refusal["member"].is_object(), "{kind}");
        assert_eq!(
            refusal["source_reference"], "enclosing_circuit_request.analysis",
            "{kind}"
        );
        eprintln!("GUARD_ROUTE_ASSERTED {kind} schema/member/source/prefix1");
    }
}
#[test]
fn manufactured_overrides_have_no_serialized_or_public_request_field() {
    let mut input = fixtures::base(fixtures::analysis("hb", 0.), 0.);
    input["manufactured_guard"] = json!(true);
    assert!(serde_json::from_value::<Request>(input).is_err());
}

/// Export the exact parsed fixtures for separately owned worker/HTTP checks.
/// This function never evaluates a model or invokes the job executor.
#[test]
#[ignore = "source-only export requires a fresh caller-owned temporary directory"]
fn export_genuine_public_requests_without_model_evaluation() {
    use std::{fs, path::PathBuf};
    let root = PathBuf::from(
        std::env::var_os("METACLAW_ADVANCED_REQUEST_EXPORT").expect("explicit export directory"),
    );
    fs::create_dir(&root).unwrap();
    let mut rows = Vec::new();
    let advanced = [
        "hb",
        "hb_refined",
        "hb_sweep",
        "envelope",
        "envelope_accelerated",
        "bandlimited_envelope",
        "transient",
        "transient_sparse",
        "adaptive_transient",
        "driven_pss",
        "periodic_rf",
        "autonomous_rf",
        "power_characterization",
    ];
    for kind in ["dc", "ac", "scattering", "hb_accelerated"]
        .into_iter()
        .chain(advanced)
    {
        let input = if kind == "autonomous_rf" {
            fixtures::autonomous_input()
        } else {
            fixtures::base(fixtures::analysis(kind, 0.), 0.)
        };
        // Parse and serialize with the exact production request type. No test-only override.
        let parsed: Request = serde_json::from_value(input).unwrap();
        let path = format!("guarded-{kind}.json");
        fs::write(
            root.join(&path),
            serde_json::to_vec_pretty(&parsed).unwrap(),
        )
        .unwrap();
        let mut legacy = parsed;
        legacy.require_operating_limits = false;
        let legacy_path = format!("legacy-{kind}.json");
        fs::write(
            root.join(&legacy_path),
            serde_json::to_vec_pretty(&legacy).unwrap(),
        )
        .unwrap();
        let ideal_path = if advanced.contains(&kind) {
            let ideal = fixtures::ideal_input(serde_json::to_value(&legacy).unwrap());
            let mut ideal: Request = serde_json::from_value(ideal).unwrap();
            ideal.require_operating_limits = true;
            let name = format!("ideal-{kind}.json");
            fs::write(root.join(&name), serde_json::to_vec_pretty(&ideal).unwrap()).unwrap();
            Some(name)
        } else {
            None
        };
        rows.push(json!({"kind":kind,"guarded":path,"legacy":legacy_path,"advanced":advanced.contains(&kind),
            "expected_certificate":"metaclaw.circuit-operating-limits/1","expected_child_schema":"metaclaw.circuit-operating-limit-member/1",
            "model_contracts_reference":"result.operating_limits.model_contracts","declared_semiconductor_count":1,"ideal_counterpart":ideal_path,
            "expected_member_scope":if advanced.contains(&kind){json!("all_actual_analysis_members")}else{Value::Null},"initialization_contract":"fresh worker capabilities.initialization_contracts[kind]"}));
    }
    fs::write(root.join("ROSTER.json"),serde_json::to_vec_pretty(&json!({"schema":"metaclaw.advanced-guard-public-request-fixtures/1","source":"exact parsed positive fixtures; no manufactured overrides or model evaluation in export","rows":rows})).unwrap()).unwrap();
}
