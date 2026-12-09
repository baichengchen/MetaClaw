use metaclaw_studio::amplifier::{Session, remote, response, view};
use serde_json::{Value, json};
fn caps() -> Value {
    json!({"schema":"metaclaw.amplifier-capabilities/1","namespace_id":"a".repeat(32),"supports_client_request_id":true,"supports_exact_input":true,"resource_execution":"owned_windows_job_process","hard_process_memory_limit":true,"external_solver":"ngspice"})
}
fn session() -> Session {
    let mut s = Session::default();
    s.bind_runtime("http://127.0.0.1:8523", &caps()).unwrap();
    s
}
fn status(s: &Session, state: &str, cleanup: Value) -> (Value, Value) {
    let id = s
        .remote
        .submission
        .as_ref()
        .map(|s| s.client_request_id.clone());
    let j = json!({"run_id":"123456abcdef","input_id":"abcdef123456","status":state,"project_revision":s.work.project["revision"],"client_request_id":id,"namespace_id":"a".repeat(32),"cleanup_verified":cleanup});
    let input = json!({"run_id":j["run_id"],"input_id":j["input_id"],"namespace_id":j["namespace_id"],"client_request_id":id,"project":s.work.project});
    (j, input)
}
#[test]
fn exact_pending_survives_reload_blocks_edits_and_never_gets_replaced() {
    let mut s = session();
    let request = s.begin_run(&"b".repeat(32)).unwrap();
    let raw = s.persist().unwrap();
    let mut restored = Session::restore(&raw).unwrap();
    assert_eq!(restored.request().unwrap(), request);
    restored
        .pending
        .insert("parameters.collector_supply_V".into(), "1.4".into());
    assert!(restored.apply().is_err());
    assert!(restored.begin_run(&"c".repeat(32)).is_err());
    assert_eq!(restored.request().unwrap(), request);
    let mut c = caps();
    c["namespace_id"] = json!("d".repeat(32));
    assert!(restored.bind_runtime("http://127.0.0.1:8523", &c).is_err());
    assert!(
        restored
            .bind_runtime("http://127.0.0.1:8524", &caps())
            .is_err()
    );
    let mut altered: Value = serde_json::from_str(&raw).unwrap();
    altered["remote"]["submission"]["project"]["parameters"]["collector_supply_V"] = json!(1.4);
    assert!(Session::restore(&altered.to_string()).is_err());
}
#[test]
fn status_requires_exact_request_input_namespace_and_cleanup() {
    let mut s = session();
    s.begin_run(&"b".repeat(32)).unwrap();
    let before = s.persist().unwrap();
    let (j, i) = status(&s, "running", json!(false));
    for key in ["run_id", "input_id", "namespace_id", "client_request_id"] {
        let mut bad = i.clone();
        bad[key] = json!("c".repeat(32));
        assert!(s.accept_job(j.clone(), &bad).is_err());
        assert_eq!(s.persist().unwrap(), before);
    }
    let mut bad = i.clone();
    bad["project"]["source"]["available_power_dBm"] = json!(-25.);
    assert!(s.accept_job(j.clone(), &bad).is_err());
    s.accept_job(j, &i).unwrap();
    assert!(s.runtime_locked());
    let (mut j, i) = status(&s, "cancelled", Value::Null);
    s.accept_job(j.clone(), &i).unwrap();
    assert!(s.runtime_locked());
    j["cleanup_verified"] = json!(true);
    s.accept_job(j, &i).unwrap();
    assert!(!s.runtime_locked());
    assert!(s.remote.submission.is_none());
}
#[test]
fn capability_origin_and_artifact_paths_refuse_unsupported_owners() {
    let mut c = caps();
    c["hard_process_memory_limit"] = json!(false);
    assert!(remote::capabilities(&c).is_err());
    for base in [
        "https://remote.example",
        "http://localhost.attacker",
        "http://127.0.0.1:0",
        "http://127.0.0.1:8/path",
    ] {
        assert!(Session::default().bind_runtime(base, &caps()).is_err());
    }
    for name in [
        "../result.yaml",
        "C:result.yaml",
        ".hidden",
        "a/b.raw",
        "a\\b.raw",
    ] {
        assert!(!remote::artifact(name));
    }
}
#[test]
#[ignore = "read-only actual accepted result fixture via METACLAW_AMPLIFIER_UI_REPLAY"]
fn complete_recorded_geometry_response_and_source_draft_are_independent() {
    let directory =
        std::path::PathBuf::from(std::env::var("METACLAW_AMPLIFIER_UI_REPLAY").unwrap());
    for name in ["baseline.json", "nonlinear.json"] {
        let r: Value =
            serde_json::from_str(&std::fs::read_to_string(directory.join(name)).unwrap()).unwrap();
        let mut s = session();
        s.pending.insert(
            "physical_parameters.access_widening_um".into(),
            "0.5".into(),
        );
        s.apply().unwrap();
        let draft = s.work.project.clone();
        let geometry = s.layout.clone();
        let j = json!({"run_id":r["run_id"],"input_id":r["input_id"],"status":"succeeded","project_revision":r["project"]["revision"]});
        let i = json!({"run_id":r["run_id"],"input_id":r["input_id"],"project":r["project"]});
        s.accept_job(j, &i).unwrap();
        s.admit_result(r.clone()).unwrap();
        assert_eq!(s.work.project, draft);
        assert_eq!(s.layout, geometry);
        assert_ne!(s.layout(), &geometry);
        let h = view::render(&s, "", "", false, false);
        assert!(
            h.find("class=\"amplifier-scene\"").unwrap()
                < h.find("data-amplifier-result=").unwrap()
        );
        assert!(h.contains(&format!(
            "data-amplifier-result=\"{}\"",
            r["run_id"].as_str().unwrap()
        )));
        assert!(!h.contains("data-amplifier-property="));
        let response = response::render(&s);
        assert_eq!(
            response.matches("data-amplifier-frequency-hz=").count(),
            r["small_signal"]["frequencies_Hz"]
                .as_array()
                .unwrap()
                .len()
        );
        assert_eq!(
            response.matches("data-complex=").count(),
            4 * r["small_signal"]["frequencies_Hz"]
                .as_array()
                .unwrap()
                .len()
        );
        if name == "nonlinear.json" {
            assert_eq!(response.matches("data-amplifier-power-point=").count(), 5);
            assert!(response.contains("performance_valid"));
        }
        let raw = s.persist().unwrap();
        let mut restored = Session::restore(&raw).unwrap();
        assert_eq!(restored.remote.result.as_ref(), Some(&r));
        assert_eq!(restored.layout(), s.layout());
        restored.remote.displaying_result = false;
        assert_eq!(restored.layout(), &geometry);
        let mut bad = r;
        bad["project"]["revision"] = json!(999);
        assert!(s.admit_result(bad).is_err());
        assert_eq!(s.persist().unwrap(), raw);
    }
}
