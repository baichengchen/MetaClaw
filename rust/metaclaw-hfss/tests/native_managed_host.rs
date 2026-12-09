//! Actual packaged native planning and production result projection; zero AEDT.
use metaclaw_hfss::{
    HfssClient,
    native::{
        managed_host::{self, Request, Stage},
        session,
    },
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "h36_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn request(&self) -> Request {
        let payload = json!({"schema":"metaclaw.hfss.native-procedural-fresh/1",
   "scene":{"schema":"metaclaw.hfss.native-simir-scene/1","run_root":self.0.join("native"),"project_name":"Managed","design_name":"Design1","simir":serde_json::from_str::<Value>(include_str!("fixtures/printed_patch_scene.json")).unwrap()},
   "solve_id":"managed-design1","output_scope":"all_declared_procedural_outputs",
   "grid_budget":{"max_points":100000,"max_working_bytes":33554432,"max_file_bytes":16777216},
   "analysis_timeout_s":600,"cancellation_fence_s":30});
        let path = self.0.join("input.json");
        fs::write(&path, serde_json::to_vec(&payload).unwrap()).unwrap();
        Request {
            stage: Stage::Plan,
            solve_id: "managed-design1".into(),
            input_file: path,
            authorize_analyze: false,
        }
    }
    fn client(&self) -> HfssClient<session::NativeSession> {
        HfssClient::open_native(session::Config {
            native_worker: PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-hfss-native")),
            session_root: self.0.join("session"),
        })
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
#[test]
fn actual_managed_original_result_fields_replay_and_drift_refusal() {
    let f = Fixture::new();
    let request = f.request();
    let mut client = f.client();
    let (outcome, result) =
        managed_host::run_managed(&mut client, "production-design", &request, false, None).unwrap();
    assert_eq!(result["schema"], "metaclaw.hfss-simir-result/1");
    assert_eq!(result["stage"], "bound_preflight_verified");
    assert_eq!(result["success"], true);
    assert_eq!(result["execution_id"], "managed-design1");
    assert_eq!(result["fresh_solve_count"], 0);
    assert!(result["artifact_evidence"].is_object());
    for flag in [
        "solver_execution_verified",
        "retained_solution_export_verified",
        "convergence_verified",
        "scientific_validation_verified",
    ] {
        assert_eq!(result[flag], false);
    }
    assert_eq!(result["plan"]["outputs"].as_array().unwrap().len(), 3);
    assert!(!f.0.join("native").exists());
    assert!(!outcome.replayed);
    let (replay, result) =
        managed_host::run_managed(&mut client, "production-design", &request, false, None).unwrap();
    assert!(replay.replayed);
    assert_eq!(result["replayed"], true);
    assert_eq!(result["fresh_solve_count"], 0);
    let mut input: Value = serde_json::from_slice(&fs::read(&request.input_file).unwrap()).unwrap();
    input["solve_id"] = json!("changed");
    fs::write(&request.input_file, serde_json::to_vec(&input).unwrap()).unwrap();
    assert!(
        managed_host::run_managed(&mut client, "production-design", &request, false, None).is_err()
    );
    assert!(client.close().unwrap().cleanup_verified);
}
#[test]
fn changed_plan_or_unverified_cleanup_cannot_gain_production_flags() {
    let f = Fixture::new();
    let request = f.request();
    let input = request.input().unwrap();
    let mut client = f.client();
    let (mut outcome, _) =
        managed_host::run_managed(&mut client, "production-design", &request, false, None).unwrap();
    outcome
        .receipt
        .reply
        .artifacts
        .push(metaclaw_hfss::ArtifactRecord {
            role: "test".into(),
            path: f.0.join("foreign.txt").to_string_lossy().into(),
            sha256: "a".repeat(64),
            size_bytes: 1,
        });
    assert!(managed_host::result_from_run(&request, &input, &outcome).is_err());
    outcome.receipt.reply.artifacts.clear();
    outcome.receipt.native_cleanup_verified = false;
    let failed = managed_host::result_from_run(&request, &input, &outcome).unwrap();
    assert_eq!(failed["success"], false);
    assert_eq!(failed["fresh_solve_count"], 0);
    outcome.receipt.native_cleanup_verified = true;
    outcome.receipt.reply.payload.as_mut().unwrap()["native_worker_result"]["fresh_plan"]["outputs"] =
        json!([]);
    assert!(managed_host::result_from_run(&request, &input, &outcome).is_err());
    assert!(client.close().unwrap().cleanup_verified);
}
#[test]
fn permission_stage_and_unknown_output_are_not_fallback_routes() {
    let f = Fixture::new();
    let mut request = f.request();
    request.authorize_analyze = true;
    assert!(request.input().is_err());
    request.stage = Stage::SolveFresh;
    request.authorize_analyze = false;
    assert!(request.input().is_err());
    request.stage = Stage::Plan;
    let mut input: Value = serde_json::from_slice(&fs::read(&request.input_file).unwrap()).unwrap();
    input["output_scope"] = json!("network_only");
    fs::write(&request.input_file, serde_json::to_vec(&input).unwrap()).unwrap();
    assert!(request.input().is_err());
    let mut value = serde_json::to_value(&request).unwrap();
    value["python_fallback"] = json!(true);
    assert!(serde_json::from_value::<Request>(value).is_err());
    assert!(!f.0.join("session").exists());
}
