use metaclaw_studio::dashboard_circuits::{API, State, render};
use serde_json::{Value, json};

fn settings() -> Value {
    json!({"t1":{"ngspice_executable":"C:/Circuit tools/ngspice.exe","expected_version":"ngspice-44.2","model_root":"C:/Models/IHP","model_endpoint":"http://127.0.0.1:11434","default_model":"local-example-model"},"amplifier":null})
}
fn reply(revision: u64, settings: Value) -> Value {
    let mut services = json!({});
    for service in ["t1", "amplifier"] {
        services[service] = json!({"configured":settings[service].is_object(),"structurally_valid":true,"ready":false,"error":null});
    }
    json!({"schema":"metaclaw.suite-circuits/1","revision":revision,"settings":settings,"services":services,"restart_required":false,"execution_started":false,"scope":"Structural configuration only; no executable/version probe or numerical solve"})
}
fn state() -> State {
    let mut s = State::default();
    s.observe(reply(7, settings())).unwrap();
    s
}

#[test]
fn exact_runtime_fields_and_null_disabling_preserve_other_service() {
    let mut s = state();
    let r = s.request("save").unwrap();
    assert_eq!(r["path"], format!("{API}/save"));
    assert_eq!(
        r["body"],
        json!({"revision":7,"t1":settings()["t1"],"amplifier":null})
    );
    s.input("amplifier.enabled", "true".into()).unwrap();
    for (name, value) in [
        ("ngspice_executable", "C:/Circuit tools/ngspice.exe"),
        ("model_root", "C:/Models/IHP"),
        ("qualification_root", "C:/Evidence/qualified"),
        ("allocation_plan", "C:/Evidence/approved-plan.yaml"),
        ("allocation_ledger", "C:/Evidence/owned-ledger.json"),
    ] {
        s.input(&format!("amplifier.{name}"), value.into()).unwrap();
    }
    let configured = s.request("validate").unwrap()["body"].clone();
    assert_eq!(configured["amplifier"].as_object().unwrap().len(), 5);
    assert_eq!(configured["t1"], settings()["t1"]);
    s.input("t1.enabled", "false".into()).unwrap();
    let disabled = s.request("save").unwrap()["body"].clone();
    assert!(disabled["t1"].is_null());
    assert_eq!(disabled["amplifier"], configured["amplifier"]);
    assert!(disabled.get("worker_executable").is_none());
}

#[test]
fn stale_read_keeps_draft_revision_until_explicit_revert() {
    let mut s = state();
    s.input("t1.default_model", "my-unsaved-model".into())
        .unwrap();
    let mut changed = settings();
    changed["t1"]["default_model"] = json!("other-tab-model");
    s.observe(reply(8, changed.clone())).unwrap();
    assert_eq!(s.request("save").unwrap()["body"]["revision"], 7);
    assert_eq!(s.draft.fields["t1.default_model"], "my-unsaved-model");
    assert!(s.dirty);
    s.revert().unwrap();
    assert_eq!(
        s.request("save").unwrap()["body"],
        json!({"revision":8,"t1":changed["t1"],"amplifier":null})
    );
    assert!(!s.dirty);
}

#[test]
fn save_and_validation_require_exact_settings_and_revision() {
    let mut s = state();
    s.input("t1.default_model", "new-model".into()).unwrap();
    let body = s.request("save").unwrap()["body"].clone();
    let submitted = json!({"t1":body["t1"],"amplifier":body["amplifier"]});
    let mut checked = reply(7, submitted.clone());
    checked["valid"] = json!(true);
    s.validation(checked.clone(), &body).unwrap();
    assert!(s.dirty);
    s.observe(reply(7, settings())).unwrap();
    assert!(s.validation.is_none());
    assert_eq!(s.request("save").unwrap()["body"], body);
    checked["settings"]["t1"]["default_model"] = json!("wrong-model");
    assert!(s.validation(checked, &body).is_err());
    let mut wrong = reply(9, submitted.clone());
    wrong["restart_required"] = json!(true);
    assert!(s.saved(wrong, &body).is_err());
    assert!(s.dirty && s.observed.as_ref().unwrap()["revision"] == 7);
    let mut saved = reply(8, submitted);
    saved["restart_required"] = json!(true);
    s.saved(saved, &body).unwrap();
    assert!(!s.dirty && s.validation.is_none());
    assert!(render(&s, false).contains("Saved changes require a runtime restart"));
}

#[test]
fn invalid_fields_and_malformed_saved_document_preserve_draft() {
    let mut s = state();
    let before = s.request("save").unwrap();
    assert!(
        s.input("t1.worker_executable", "C:/other.exe".into())
            .is_err()
    );
    assert!(s.input("t1.model_root", "C:/Models\nother".into()).is_err());
    assert_eq!(s.request("save").unwrap(), before);
    let mut incomplete = reply(7, settings());
    incomplete["settings"]
        .as_object_mut()
        .unwrap()
        .remove("amplifier");
    assert!(s.observe(incomplete).is_err());
    let mut contradictory = reply(7, settings());
    contradictory["services"]["t1"]["configured"] = json!(false);
    assert!(s.observe(contradictory).is_err());
    let error = s.observe(json!({"schema":"metaclaw.suite-circuits/1","revision":null,"settings_error":"original document malformed","services":{}})).unwrap_err();
    assert!(error.contains("original document malformed") && error.contains("unchanged"));
    assert_eq!(s.request("save").unwrap(), before);
    s.input("t1.model_root", " C:/Models".into()).unwrap();
    assert!(s.request("save").is_err());
}

#[test]
fn desktop_view_exposes_structural_policy_and_per_service_errors_safely() {
    let mut s = state();
    let mut observed = reply(7, settings());
    observed["services"]["t1"]["error"] = json!("Missing <model> & qualification");
    observed["services"]["t1"]["structurally_valid"] = json!(false);
    s.observe(observed).unwrap();
    s.input("t1.model_root", "C:/Model\"<test>".into()).unwrap();
    let html = render(&s, false);
    for text in [
        "Local ngspice executable",
        "Expected ngspice version",
        "Approved allocation plan file",
        "Allocation ledger file",
        "Save for next restart",
        "Numerical readiness: not established here",
        "Missing &lt;model&gt; &amp; qualification",
    ] {
        assert!(html.contains(text), "{text}");
    }
    assert!(!html.contains("type=\"file\"") && !html.contains("value=\"C:/Model\"<test>"));
    assert!(html.contains("C:/Model&quot;&lt;test&gt;"));
    assert!(render(&State::default(), false).contains("Opening this panel does not scan folders"));
}
