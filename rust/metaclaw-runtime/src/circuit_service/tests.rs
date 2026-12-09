use crate::circuit_service::{Config, Service};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};
struct Fixture {
    root: PathBuf,
    worker: PathBuf,
}
impl Fixture {
    fn new(name: &str) -> Self {
        let parent =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/circuit-service-tests");
        fs::create_dir_all(&parent).unwrap();
        let mut random = [0; 8];
        getrandom::fill(&mut random).unwrap();
        let id: String = random.iter().map(|b| format!("{b:02x}")).collect();
        let root = parent.join(format!("{name}-{id}"));
        fs::create_dir(&root).unwrap();
        let worker = std::env::var_os("METACLAW_CIRCUIT_TEST_WORKER")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../tmp/rust-target/debug/metaclaw-circuit.exe")
            });
        assert!(
            worker.is_file(),
            "Build the actual metaclaw-circuit worker before this lifecycle suite"
        );
        Self {
            root: root.canonicalize().unwrap(),
            worker: worker.canonicalize().unwrap(),
        }
    }
    fn config(&self) -> Config {
        Config {
            root: self.root.join("state"),
            worker_executable: self.worker.clone(),
            max_wall_seconds: 10,
            max_artifact_bytes: 32 << 20,
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let path = self.root.canonicalize().unwrap();
            let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/circuit-service-tests")
                .canonicalize()
                .unwrap();
            assert_eq!(path.parent(), Some(parent.as_path()));
            fs::remove_dir_all(path).unwrap();
        }
    }
}
fn dc() -> Value {
    json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":1000.}]},"state_scales":[1.],"equation_scales":[0.001],"em":null,"analysis":{"kind":"dc","source":[0.001],"initial":[0.]}})
}
fn long() -> Value {
    let n = 60;
    let mut elements = Vec::new();
    for i in 0..n {
        elements.push(json!({"kind":"resistor","positive":i,"negative":null,"ohms":1000.}));
        elements.push(json!({"kind":"capacitor","positive":i,"negative":null,"farads":1e-9}));
    }
    json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":n,"elements":elements},"state_scales":vec![1.;n],"equation_scales":vec![0.001;n],"em":null,"analysis":{"kind":"transient","source":{"dc":vec![0.001;n],"cosines":[]},"initial":vec![0.;n],"duration_s":0.01,"steps":16384}})
}
fn submit(service: &mut Service, id: &str, request: Value) -> String {
    service
        .request(
            "jobs",
            true,
            Some(json!({"client_request_id":id,"request":request})),
        )
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .into()
}
fn settle(service: &mut Service, id: &str) -> Value {
    let start = Instant::now();
    loop {
        service.tick().unwrap();
        let row = service.request(&format!("jobs/{id}"), false, None).unwrap();
        if row["status"] != "running" {
            return row;
        }
        assert!(start.elapsed() < Duration::from_secs(15));
        thread::sleep(Duration::from_millis(5));
    }
}
#[test]
fn actual_cpu_worker_completes_reopens_exact_results_and_refuses_input_or_record_forgery() {
    let fixture = Fixture::new("complete");
    let config = fixture.config();
    let mut service = Service::open(config.clone()).unwrap();
    assert_eq!(service.capabilities()["ready"], true);
    assert_eq!(service.capabilities()["worker"]["protocol_version"], 2);
    let input = dc();
    let id = submit(&mut service, "dc-1", input.clone());
    let row = settle(&mut service, &id);
    assert_eq!(row["status"], "numerical_converged");
    assert_eq!(row["cleanup_verified"], true);
    let result = service
        .request(&format!("jobs/{id}/result"), false, None)
        .unwrap();
    assert_eq!(result["physical_qualified"], false);
    assert!((result["result"]["physical_state"][0].as_f64().unwrap() - 1.).abs() < 1e-10);
    assert_eq!(
        service
            .request(&format!("jobs/{id}/input"), false, None)
            .unwrap(),
        input
    );
    assert_eq!(submit(&mut service, "dc-1", dc()), id);
    assert!(
        service
            .request(
                "jobs",
                true,
                Some(json!({"client_request_id":"dc-1","request":long()}))
            )
            .is_err()
    );
    service.close().unwrap();
    drop(service);
    let mut service = Service::open(config.clone()).unwrap();
    assert_eq!(
        service
            .request(&format!("jobs/{id}/result"), false, None)
            .unwrap(),
        result
    );
    let path = config.root.join("jobs").join(&id).join("record.json");
    let saved = fs::read(&path).unwrap();
    let mut forged: Value = serde_json::from_slice(&saved).unwrap();
    forged["result"]["physical_qualified"] = json!(true);
    fs::write(&path, serde_json::to_vec(&forged).unwrap()).unwrap();
    assert!(
        service
            .request(&format!("jobs/{id}/result"), false, None)
            .is_err()
    );
    fs::write(&path, saved).unwrap();
    fs::write(config.root.join("jobs").join(&id).join("input.json"), b"{}").unwrap();
    assert!(
        service
            .request(&format!("jobs/{id}/result"), false, None)
            .is_err()
    );
    drop(service);
    let mut reopened = Service::open(config).unwrap();
    assert!(reopened.busy());
    assert_eq!(reopened.capabilities()["ready"], false);
    assert!(
        reopened
            .request(&format!("jobs/{id}/result"), false, None)
            .is_err()
    );
}
#[test]
fn actual_typed_worker_refusal_has_durable_input_and_failure() {
    let fixture = Fixture::new("failure");
    let mut service = Service::open(fixture.config()).unwrap();
    let mut bad = dc();
    bad["analysis"]["kind"] = json!("invented_solver");
    let id = submit(&mut service, "bad-1", bad.clone());
    let row = settle(&mut service, &id);
    assert_eq!(row["status"], "failed");
    assert_eq!(row["cleanup_verified"], true);
    assert_eq!(
        service
            .request(&format!("jobs/{id}/input"), false, None)
            .unwrap(),
        bad
    );
    let failure = service
        .request(&format!("jobs/{id}/failure"), false, None)
        .unwrap();
    assert_eq!(failure["physical_qualified"], false);
    assert!(
        failure["error"]
            .as_str()
            .unwrap()
            .contains("invented_solver")
    );
    assert_eq!(row["diagnostic"], failure["error"]);
    // Exposing the verified worker message must not replace durable process
    // diagnostics, and the same message is available after a normal reopen.
    let original_error = row["error"].clone();
    let record_path = fixture
        .config()
        .root
        .join("jobs")
        .join(&id)
        .join("record.json");
    let original_record = fs::read(&record_path).unwrap();
    let list = service.request("jobs", false, None).unwrap();
    assert_eq!(list["jobs"][0]["diagnostic"], failure["error"]);
    assert_eq!(fs::read(&record_path).unwrap(), original_record);
    service.close().unwrap();
    drop(service);
    let mut service = Service::open(fixture.config()).unwrap();
    let reopened = service.request(&format!("jobs/{id}"), false, None).unwrap();
    assert_eq!(reopened["error"], original_error);
    assert_eq!(reopened["diagnostic"], failure["error"]);
    assert_eq!(fs::read(&record_path).unwrap(), original_record);
    assert!(
        service
            .request(&format!("jobs/{id}/result"), false, None)
            .is_err()
    );
    let failure_path = fixture
        .config()
        .root
        .join("jobs")
        .join(&id)
        .join("process/output/failure.json");
    let mut tampered = failure;
    tampered["error"] = json!("unbound replacement");
    fs::write(failure_path, serde_json::to_vec(&tampered).unwrap()).unwrap();
    assert!(service.request(&format!("jobs/{id}"), false, None).is_err());
    let fenced = service.request(&format!("jobs/{id}"), false, None).unwrap();
    assert_eq!(fenced["status"], "unknown");
    assert!(fenced.get("diagnostic").is_none());
    assert!(
        service.request("jobs", false, None).unwrap()["jobs"][0]
            .get("diagnostic")
            .is_none()
    );
}

#[test]
fn native_failure_diagnostic_is_bounded_and_never_rewrites_records() {
    use super::{native_diagnostic, public};
    let fixture = Fixture::new("diagnostic");
    let mut service = Service::open(fixture.config()).unwrap();
    let mut bad = dc();
    bad["analysis"]["kind"] = json!("invalid_diagnostic_case");
    let id = submit(&mut service, "diagnostic-test", bad);
    settle(&mut service, &id);
    let original = service.jobs.get(&id).unwrap().clone();
    let mut row = original.clone();
    let saved = serde_json::to_value(&row).unwrap();
    assert_eq!(
        public(&row)["diagnostic"],
        row.failure.as_ref().unwrap()["error"]
    );
    assert_eq!(serde_json::to_value(&row).unwrap(), saved);
    for text in ["x".repeat(2048), "é".repeat(1024)] {
        row.failure.as_mut().unwrap()["error"] = json!(text);
        assert_eq!(native_diagnostic(&row).unwrap().len(), 2048);
    }
    for text in [
        "".to_string(),
        " ".into(),
        "bad\nmessage".into(),
        "bad\u{85}message".into(),
        "bad\0message".into(),
        "bad\u{1b}message".into(),
        "bad\u{7f}message".into(),
        "bad\u{9f}message".into(),
        "bad\u{2028}message".into(),
        "bad\u{2029}message".into(),
        "x".repeat(2049),
        "é".repeat(1025),
    ] {
        row.failure.as_mut().unwrap()["error"] = json!(text);
        assert_eq!(native_diagnostic(&row), None);
        assert!(public(&row).get("diagnostic").is_none());
    }
    for key in ["physical_qualified", "installed_runtime_admitted"] {
        let mut forged = original.clone();
        forged.failure.as_mut().unwrap()[key] = json!(true);
        assert!(native_diagnostic(&forged).is_none());
    }
    for failure in [Value::Null, json!([]), json!({"schema":"other"})] {
        let mut forged = original.clone();
        forged.failure = Some(failure);
        assert!(native_diagnostic(&forged).is_none());
    }
    let mut forged = original.clone();
    forged.failure.as_mut().unwrap()["error"] = json!(42);
    assert!(native_diagnostic(&forged).is_none());
    forged = original.clone();
    forged.process = None;
    assert!(native_diagnostic(&forged).is_none());
    forged = original.clone();
    forged.receipt = None;
    assert!(native_diagnostic(&forged).is_none());
    forged = original.clone();
    forged.error = Some("artifact budget or path policy exceeded".into());
    assert!(native_diagnostic(&forged).is_none());
    forged = original.clone();
    forged.receipt.as_mut().unwrap().exit_code = Some(0);
    assert!(native_diagnostic(&forged).is_none());
    forged = original.clone();
    forged
        .receipt
        .as_mut()
        .unwrap()
        .cleanup
        .forced_root_termination = true;
    assert!(native_diagnostic(&forged).is_none());
    row.failure.as_mut().unwrap()["error"] = json!("valid message");
    assert_eq!(native_diagnostic(&row), Some("valid message"));
    for key in [
        "schema",
        "status",
        "physical_qualified",
        "installed_runtime_admitted",
    ] {
        let before = row.failure.as_ref().unwrap()[key].clone();
        row.failure.as_mut().unwrap()[key] = Value::Null;
        assert_eq!(native_diagnostic(&row), None);
        row.failure.as_mut().unwrap()[key] = before;
    }
    row.cleanup_verified = false;
    assert_eq!(native_diagnostic(&row), None);
    row.cleanup_verified = true;
    for status in ["numerical_converged", "cancelled", "timed_out", "unknown"] {
        row.status = status.into();
        assert_eq!(native_diagnostic(&row), None);
    }
}
#[test]
fn actual_rust_leaf_cancellation_and_wall_cap_reap_only_owned_children() {
    let fixture = Fixture::new("cancel");
    let mut service = Service::open(fixture.config()).unwrap();
    let id = submit(&mut service, "long-1", long());
    assert!(service.busy());
    let row = service
        .request(&format!("jobs/{id}/cancel"), true, Some(json!({})))
        .unwrap();
    assert_eq!(row["status"], "cancelled");
    assert_eq!(row["cleanup_verified"], true);
    assert!(!service.busy());
    let receipt: Value = serde_json::from_slice(
        &fs::read(
            fixture
                .config()
                .root
                .join("jobs")
                .join(id)
                .join("process/receipt.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(receipt["cleanup"]["worker_reaped"], true);
    assert_eq!(receipt["cleanup"]["forced_root_termination"], true);
    drop(service);
    let mut config = fixture.config();
    config.max_wall_seconds = 1;
    let mut service = Service::open(config).unwrap();
    let id = submit(&mut service, "timeout-1", long());
    let row = settle(&mut service, &id);
    assert_eq!(row["status"], "timed_out");
    assert_eq!(row["cleanup_verified"], true);
}
#[test]
fn restart_with_unknown_saved_process_fences_new_work_without_pid_attachment() {
    let fixture = Fixture::new("unknown");
    let config = fixture.config();
    let mut service = Service::open(config.clone()).unwrap();
    let id = submit(&mut service, "known", dc());
    settle(&mut service, &id);
    drop(service);
    let path = config.root.join("jobs").join(&id).join("record.json");
    let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value["status"] = json!("running");
    value["receipt"] = Value::Null;
    value["cleanup_verified"] = json!(false);
    fs::write(path, serde_json::to_vec(&value).unwrap()).unwrap();
    let mut service = Service::open(config).unwrap();
    assert!(service.busy());
    assert_eq!(service.capabilities()["ready"], false);
    assert!(
        service
            .request(
                "jobs",
                true,
                Some(json!({"client_request_id":"retry","request":dc()}))
            )
            .is_err()
    );
    assert!(
        service
            .request(&format!("jobs/{id}/result"), false, None)
            .is_err()
    );
}
