//! Real packaged worker/coordinator IPC, no AEDT launch or Analyze.
use metaclaw_runtime::hfss_service::{Config, Service};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
static FIXTURE_SEQUENCE: AtomicU64 = AtomicU64::new(0);
impl Fixture {
    fn new() -> Self {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "hfss-service-{}-{}-{}",
                std::process::id(),
                FIXTURE_SEQUENCE.fetch_add(1, Ordering::Relaxed),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn config(&self) -> Config {
        Config {
            worker: PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-hfss-native")),
            root: self.0.join("service"),
            archive_roots: vec![self.0.clone()],
            source_binding: json!({"fixture":"actual-rust-worker-no-native"}),
            allow_native_prepare: false,
            allow_native_analyze: false,
            manual_resource_policy: None,
            unit_cell_sources: None,
            unit_cell_retained_root: None,
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
fn wait(service: &mut Service, id: &str) -> Value {
    let began = Instant::now();
    loop {
        let s = service.status(id).unwrap();
        if s["status"] != "running" {
            return s;
        }
        assert!(began.elapsed() < Duration::from_secs(30));
        thread::sleep(Duration::from_millis(10));
    }
}
#[test]
fn retained_unit_cell_read_uses_packaged_coordinator_and_explicit_archive() {
    let f = Fixture::new();
    let mut config = f.config();
    let mut service = Service::new(config.clone()).unwrap();
    assert_eq!(
        service.unit_cell_capabilities()["retained_archive_configured"],
        false
    );
    assert!(service.unit_cell_retained_runs().is_err());
    assert_eq!(fs::read_dir(config.root.join("jobs")).unwrap().count(), 0);
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
    config.root = f.0.join("with-archive");
    config.unit_cell_retained_root = Some(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../research/artifacts/filter-modeler-native-20260908/unit-cell-managed-v5")
            .canonicalize()
            .unwrap(),
    );
    let mut service = Service::new(config).unwrap();
    let list = service.unit_cell_retained_runs().unwrap();
    assert_eq!(list["schema"], "metaclaw.unit-cell-retained-runs/1");
    assert_eq!(list["runs"].as_array().unwrap().len(), 1);
    assert_eq!(list["runs"][0]["readable"], true);
    let id = list["runs"][0]["run_id"].as_str().unwrap();
    let view = service.unit_cell_retained_run(id, Some(30.0)).unwrap();
    assert_eq!(view["display_tier"], "native_not_admitted");
    assert_eq!(view["scientific_validation"], "not established");
    assert_eq!(view["series"].as_array().unwrap().len(), 3);
    assert!(service.unit_cell_retained_run(id, Some(f64::NAN)).is_err());
    assert!(service.unit_cell_retained_run("../outside", None).is_err());
    assert!(!service.busy());
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}
#[test]
fn unit_cell_original_builder_and_durable_refused_submission_survive_restart() {
    let f = Fixture::new();
    let config = f.config();
    let mut service = Service::new(config.clone()).unwrap();
    let request = json!({"frequency_ghz":60,"edge_lambda":0.5,"void_lambda":0.3,"pitch_lambda":0.6,"material_name":"custom PLA","eps_r":2.57,"loss_tangent":0.015});
    let built = service.build_unit_cell(request.clone()).unwrap();
    assert_eq!(built["success"], true);
    assert_eq!(built["request"]["frequency_ghz"], 60);
    assert_eq!(built["simir"]["nodes"].as_array().unwrap().len(), 7);
    assert_eq!(built["solver_execution_verified"], false);
    assert_eq!(built["native_readiness"]["native_ready"], false);
    let id = "55555555555555555555555555555555";
    assert_eq!(service.unit_cell_request(id).unwrap()["found"], false);
    let submitted = json!({"client_request_id":id,"native_request":built["native_request"]});
    let result = service.run_unit_cell(submitted.clone()).unwrap();
    assert_eq!(result["job"]["status"], "refused");
    assert_eq!(result["job"]["native_launched"], false);
    assert_eq!(
        service.unit_cell_request(id).unwrap()["native_request"],
        built["native_request"]
    );
    assert_eq!(service.run_unit_cell(submitted.clone()).unwrap(), result);
    let mut changed = submitted.clone();
    changed["native_request"]["overrides"]["simir"]["metadata"]["created_at"] =
        json!("2026-10-14T01:00:00Z");
    assert!(service.run_unit_cell(changed).is_err());
    assert_eq!(service.cancel(id).unwrap()["status"], "refused");
    assert_eq!(service.unit_cell_job(id).unwrap()["status"], "failed");
    assert!(service.unit_cell_trace(id).is_err());
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
    let mut service = Service::new(config).unwrap();
    assert_eq!(service.unit_cell_request(id).unwrap()["job_id"], id);
    assert_eq!(service.run_unit_cell(submitted).unwrap(), result);
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}
fn plan(id: &str) -> Value {
    json!({"client_request_id":id,"session_id":"11111111111111111111111111111111","operation":{"kind":"plan_simir","operation_key":"antenna-plan","simir":serde_json::from_str::<Value>(include_str!("fixtures/free_space_dipole_scene.json")).unwrap(),"project_name":"Dipole","design_name":"Design1"}})
}
fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn original_source_and_reuse_callers_run_through_packaged_service_without_vendor() {
    let f = Fixture::new();
    let mut service = Service::new(f.config()).unwrap();
    let old = json!({"schema":"metaclaw.hfss.plan/1","family":"antenna_scene","identity":{"physical":"a","source":"b","output_scope":"c","numerics":"d","request":"e","environment":"f"}});
    let mut new = old.clone();
    new["identity"]["output_scope"] = json!("new-output");
    for (id, operation) in [
        (
            "334456789abcdef0123456789abcdef0",
            json!({"kind":"classify_reuse","operation_key":"reuse","request":{"old_plan":old,"new_plan":new}}),
        ),
        (
            "434456789abcdef0123456789abcdef0",
            json!({"kind":"plan_unit_sources","operation_key":"unit-source","request":{"simir":{"excitations":[{"id":"P1","kind":"lumped_port"},{"id":"P2","kind":"lumped_port"}]},"source_id":"P2","native_port_names":{"P1":"One","P2":"Two"}}}),
        ),
    ] {
        let request = json!({"client_request_id":id,"session_id":id,"operation":operation});
        service.dispatch(request.clone()).unwrap();
        assert_eq!(wait(&mut service, id)["status"], "completed");
        let result = service.result(id).unwrap();
        let output = &result["output"]["receipt"];
        assert_eq!(output["native_analysis_requested"], false);
        assert_eq!(output["python_calls"], 0);
        let projection = &output["source_projection"]["receipt"];
        assert_eq!(projection["fresh_solve_count"], 0);
        assert_eq!(projection["native_calls"], 0);
        if operation["kind"] == "classify_reuse" {
            assert_eq!(
                projection["result"]["reuse_class"],
                "extraction_only_from_retained_solution"
            );
        } else {
            assert_eq!(projection["result"]["sources"][0]["power_w"], 0.);
            assert_eq!(projection["result"]["sources"][1]["power_w"], 1.);
        }
        let pid =
            f.0.join("service/jobs")
                .join(id)
                .join("worker/process-started.json");
        let before = fs::read(&pid).unwrap();
        assert_eq!(
            service.dispatch(request.clone()).unwrap()["status"],
            "completed"
        );
        assert_eq!(fs::read(pid).unwrap(), before);
        let mut different = request;
        different["operation"]["operation_key"] = json!("changed");
        assert!(service.dispatch(different).is_err());
    }
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
    let mut reopened = Service::new(f.config()).unwrap();
    for id in [
        "334456789abcdef0123456789abcdef0",
        "434456789abcdef0123456789abcdef0",
    ] {
        assert_eq!(reopened.result(id).unwrap()["fresh_solve_count"], 0);
    }
    assert_eq!(reopened.close().unwrap()["cleanup_verified"], true);
}

fn network_plan(f: &Fixture, id: &str) -> Value {
    let source = f.0.join("original.aedt");
    fs::write(&source, "Synthetic file for no-launch path admission only").unwrap();
    json!({"client_request_id":id,"session_id":"123456789abcdef0123456789abcdef0","operation":{"kind":"plan_simir_network","operation_key":"network-plan","simir":serde_json::from_str::<Value>(include_str!("fixtures/microstrip_scene.json")).unwrap(),"source_project":source,"design_name":"Design1","original_solve_id":"retained-original","output_index":0,"output_scope":"network_only"}})
}

#[test]
fn service_original_grid_plan_replays_and_refuses_scope_and_native_permission() {
    let f = Fixture::new();
    let mut service = Service::new(f.config()).unwrap();
    let id = "213456789abcdef0123456789abcdef0";
    let mut request = network_plan(&f, id);
    request["operation"]["kind"] = json!("plan_simir_grid");
    request["operation"]["output_index"] = json!(1);
    request["operation"]["output_scope"] = json!("complex_eh_grid_only");
    request["operation"]["expression_namespace"] = json!("grid01");
    request["operation"]["budget"] =
        json!({"max_points":100000,"max_working_bytes":33554432,"max_file_bytes":16777216});
    service.dispatch(request.clone()).unwrap();
    assert_eq!(wait(&mut service, id)["status"], "completed");
    let result = service.result(id).unwrap();
    let plan = &result["output"]["receipt"]["outcome"]["receipt"]["reply"]["payload"]
        ["native_worker_result"]["cartesian_field_plan"];
    assert_eq!(plan["grid"]["counts"], json!([33, 33, 33]));
    assert_eq!(plan["frequency_hz"], 60e9);
    assert_eq!(plan["quantity_names"].as_array().unwrap().len(), 12);
    let launched = fs::read(
        f.0.join("service/jobs")
            .join(id)
            .join("worker/process-started.json"),
    )
    .unwrap();
    assert_eq!(
        service.dispatch(request.clone()).unwrap()["status"],
        "completed"
    );
    assert_eq!(
        fs::read(
            f.0.join("service/jobs")
                .join(id)
                .join("worker/process-started.json")
        )
        .unwrap(),
        launched
    );
    for (new_id, kind, scope) in [
        (
            "313456789abcdef0123456789abcdef0",
            "extract_simir_grid",
            "complex_eh_grid_only",
        ),
        (
            "413456789abcdef0123456789abcdef0",
            "plan_simir_grid",
            "complete",
        ),
    ] {
        let mut bad = request.clone();
        bad["client_request_id"] = json!(new_id);
        bad["operation"]["kind"] = json!(kind);
        bad["operation"]["output_scope"] = json!(scope);
        assert_eq!(service.dispatch(bad).unwrap()["status"], "refused");
        assert!(!f
            .0
            .join("service/jobs")
            .join(new_id)
            .join("worker")
            .exists());
    }
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}

#[test]
fn service_original_network_plan_replays_and_refuses_full_output_and_native_dispatch() {
    let f = Fixture::new();
    let config = f.config();
    let mut service = Service::new(config.clone()).unwrap();
    let id = "123456789abcdef0123456789abcdef0";
    let request = network_plan(&f, id);
    service.dispatch(request.clone()).unwrap();
    assert_eq!(wait(&mut service, id)["status"], "completed");
    let result = service.result(id).unwrap();
    let plan = &result["output"]["receipt"]["outcome"]["receipt"]["reply"]["payload"]
        ["native_worker_result"]["network_export_plan"];
    assert_eq!(plan["request"]["output_file"], "Setup1_full_network_0.s2p");
    assert_eq!(plan["native_calls"], 0);
    let process = fs::read(
        config
            .root
            .join("jobs")
            .join(id)
            .join("worker/process-started.json"),
    )
    .unwrap();
    assert_eq!(
        service.dispatch(request.clone()).unwrap()["status"],
        "completed"
    );
    assert_eq!(
        process,
        fs::read(
            config
                .root
                .join("jobs")
                .join(id)
                .join("worker/process-started.json")
        )
        .unwrap()
    );
    let mut changed = request.clone();
    changed["operation"]["output_index"] = json!(1);
    assert!(service.dispatch(changed).is_err());
    for (key, kind, scope) in [
        (
            "223456789abcdef0123456789abcdef0",
            "extract_simir_network",
            "network_only",
        ),
        (
            "323456789abcdef0123456789abcdef0",
            "plan_simir_network",
            "complete",
        ),
    ] {
        let mut bad = request.clone();
        bad["client_request_id"] = json!(key);
        bad["operation"]["kind"] = json!(kind);
        bad["operation"]["output_scope"] = json!(scope);
        assert_eq!(service.dispatch(bad).unwrap()["status"], "refused");
        assert!(!config.root.join("jobs").join(key).join("worker").exists());
    }
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}

#[test]
fn recovery_rejects_escaped_payload_source_and_output_before_any_worker() {
    let f = Fixture::new();
    let mut service = Service::new(f.config()).unwrap();
    let command = f.0.join("command.json");
    let payload = f.0.join("payload.json");
    let base = json!({"schema":"metaclaw.hfss.command/1","operation":"extract","payload_ref":"payload.json"});
    for i in 0..3 {
        let mut c = base.clone();
        let mut p = json!({"schema":"metaclaw.hfss.native-extraction/2","inspection":{"network_outputs":{},"source_project":f.0.join("original.aedt"),"run_root":f.0}});
        fs::write(f.0.join("original.aedt"), "no vendor fixture").unwrap();
        match i {
            0 => c["payload_ref"] = json!("../payload.json"),
            1 => p["inspection"]["source_project"] = json!(std::env::current_exe().unwrap()),
            _ => p["inspection"]["run_root"] = json!(std::env::temp_dir()),
        };
        fs::write(&command, serde_json::to_vec(&c).unwrap()).unwrap();
        fs::write(&payload, serde_json::to_vec(&p).unwrap()).unwrap();
        let id = format!("{i:032x}");
        let request = json!({"client_request_id":id,"session_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","operation":{"kind":"recover_extract","operation_key":"recover","command_file":command}});
        assert_eq!(service.dispatch(request).unwrap()["status"], "refused");
        assert!(!f.0.join("service/jobs").join(&id).join("worker").exists());
    }
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}

#[test]
fn installed_service_plans_exact_original_scene_and_deduplicates_after_restart() {
    let f = Fixture::new();
    let config = f.config();
    let mut service = Service::new(config.clone()).unwrap();
    let id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let request = plan(id);
    assert_eq!(service.capabilities()["analyze"], false);
    service.dispatch(request.clone()).unwrap();
    assert_eq!(wait(&mut service, id)["status"], "completed");
    let result = service.result(id).unwrap();
    let p = &result["output"]["receipt"]["outcome"]["receipt"]["reply"]["payload"]
        ["native_worker_result"]["plan"];
    assert_eq!(p["family"], "free_space_dipole");
    assert_eq!(p["ports"][0]["signal"], "arm_positive");
    assert_eq!(
        p["requested_outputs"],
        request["operation"]["simir"]["studies"][0]["outputs"]
    );
    let started = fs::read(
        config
            .root
            .join("jobs")
            .join(id)
            .join("worker/process-started.json"),
    )
    .unwrap();
    assert_eq!(
        service.dispatch(request.clone()).unwrap()["status"],
        "completed"
    );
    let mut changed = request.clone();
    changed["operation"]["design_name"] = json!("Changed");
    assert!(service.dispatch(changed).is_err());
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
    let mut reopened = Service::new(config.clone()).unwrap();
    assert_eq!(reopened.dispatch(request).unwrap()["status"], "completed");
    assert_eq!(
        started,
        fs::read(
            config
                .root
                .join("jobs")
                .join(id)
                .join("worker/process-started.json")
        )
        .unwrap()
    );
    assert_eq!(reopened.result(id).unwrap()["fresh_solve_count"], 0);
    let replay_id = "abababababababababababababababab";
    reopened.dispatch(json!({"client_request_id":replay_id,"session_id":"11111111111111111111111111111111","resume":true,
        "operation":{"kind":"replay","operation_key":"antenna-plan"}})).unwrap();
    assert_eq!(wait(&mut reopened, replay_id)["status"], "completed");
    let replay = reopened.result(replay_id).unwrap();
    assert_eq!(replay["output"]["receipt"]["outcome"]["replayed"], true);
    assert_eq!(
        started,
        fs::read(
            config
                .root
                .join("jobs")
                .join(id)
                .join("worker/process-started.json")
        )
        .unwrap()
    );
    assert_eq!(reopened.close().unwrap()["cleanup_verified"], true);
}

#[test]
fn installed_service_refuses_new_analysis_native_disabled_and_path_escape() {
    let f = Fixture::new();
    let mut service = Service::new(f.config()).unwrap();
    let mut request = plan("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
    request["operation"] = json!({"kind":"solve_fresh"});
    assert!(service.dispatch(request).is_err());
    let mut request = plan("cccccccccccccccccccccccccccccccc");
    request["operation"]["kind"] = json!("prepare_simir");
    assert_eq!(
        service.dispatch(request.clone()).unwrap()["status"],
        "refused"
    );
    assert_eq!(service.dispatch(request).unwrap()["status"], "refused");
    assert!(!f
        .0
        .join("service/jobs/cccccccccccccccccccccccccccccccc/worker")
        .exists());
    let mut request = plan("dddddddddddddddddddddddddddddddd");
    request["operation"] = json!({"kind":"select_production","operation_key":"external","run_root":std::env::temp_dir(),"run_id":"foreign"});
    assert_eq!(service.dispatch(request).unwrap()["status"], "refused");
    assert!(service.status("../escape").is_err());
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}

#[test]
fn installed_service_reopens_saved_network_with_explicit_archive_and_detects_corrupt_owner() {
    let f = Fixture::new();
    let config = f.config();
    let exports = f.0.join("exports");
    fs::create_dir(&exports).unwrap();
    fs::write(exports.join("saved.s1p"), "# GHz S RI R 50\n60 0.25 -0.5\n").unwrap();
    let id = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
    let request = json!({"client_request_id":id,"session_id":"22222222222222222222222222222222","operation":{"kind":"read_network","operation_key":"saved-network","request":{"exports_root":exports,"relative_file":"saved.s1p","expected_port_count":1,"expected_port_names":null,"expected_frequencies_hz":[60e9],"require_native_medium_rows":false,"declared_original_solve_id":"historical-solve","declared_solution":"Setup : Sweep"}}});
    let mut service = Service::new(config.clone()).unwrap();
    service.dispatch(request).unwrap();
    assert_eq!(wait(&mut service, id)["status"], "completed");
    let result = service.result(id).unwrap();
    assert_eq!(
        result["output"]["receipt"]["saved_network"]["receipt"]["native_calls"],
        0
    );
    let path = config.root.join("jobs").join(id).join("worker/output.json");
    let mut corrupt = read(&path);
    corrupt["request"]["operation"]["operation_key"] = json!("another-owner");
    fs::write(&path, serde_json::to_vec(&corrupt).unwrap()).unwrap();
    assert!(service.result(id).is_err());
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}

#[test]
fn coordinator_existing_cli_schema_stays_closed_and_native_backend_is_explicit() {
    use metaclaw_hfss::native::coordinator;
    let f = Fixture::new();
    let raw = json!({"schema":"metaclaw.hfss.cli-request/3","backend":"rust_native_session","native_worker":env!("CARGO_BIN_EXE_metaclaw-hfss-native"),"session_root":f.0.join("session"),"operation":{"kind":"execute","operation_key":"caps","operation":{"kind":"capabilities"}}});
    let request = coordinator::parse(&serde_json::to_vec(&raw).unwrap()).unwrap();
    let receipt = coordinator::execute(request, None).unwrap();
    assert!(receipt.succeeded);
    assert!(receipt.close.unwrap().cleanup_verified);
    let mut changed = raw.clone();
    changed["python"] = json!("forbidden");
    assert!(coordinator::parse(&serde_json::to_vec(&changed).unwrap()).is_err());
    let mut changed = raw;
    changed["operation"]["operation"] = json!({"kind":"solve_fresh"});
    assert!(coordinator::parse(&serde_json::to_vec(&changed).unwrap()).is_err());
}

#[test]
fn installed_coordinator_cancel_is_observed_by_owned_process_and_close_is_polled() {
    let f = Fixture::new();
    let mut service = Service::new(f.config()).unwrap();
    let id = "ffffffffffffffffffffffffffffffff";
    service.dispatch(plan(id)).unwrap();
    let cancel = service.cancel(id).unwrap();
    assert_eq!(cancel["cancel_requested"], true);
    let began = Instant::now();
    loop {
        let close = service.close().unwrap();
        if close["closed"] == true {
            assert_eq!(close["cleanup_verified"], true);
            break;
        }
        assert_eq!(close["pending_owned_completion"], true);
        assert!(began.elapsed() < Duration::from_secs(30));
        thread::sleep(Duration::from_millis(10));
    }
    let worker = read(
        &f.0.join("service/jobs")
            .join(id)
            .join("worker/receipt.json"),
    );
    assert_eq!(worker["cleanup"]["worker_reaped"], true);
    assert_eq!(worker["cleanup"]["cancellation_requested"], true);
    assert_eq!(worker["cleanup"]["forced_root_termination"], false);
    // This is coordinator IPC cancellation. No vendor process was launched,
    // and a racing completed plan is never called a cancelled native solve.
    assert_eq!(service.status(id).unwrap()["fresh_solve_count"], 0);
}

#[test]
fn unresolved_prior_cleanup_blocks_new_native_work_and_stays_false_on_idempotent_close() {
    let f = Fixture::new();
    let mut config = f.config();
    config.allow_native_prepare = true;
    let mut service = Service::new(config.clone()).unwrap();
    let prior = "edededededededededededededededed";
    service.dispatch(plan(prior)).unwrap();
    assert_eq!(wait(&mut service, prior)["status"], "completed");
    // A deliberately corrupted terminal fixture represents unobserved cleanup;
    // this test never dispatches native preparation or starts AEDT.
    let path = config.root.join("jobs").join(prior).join("TERMINAL.json");
    let mut state = read(&path);
    state["native_cleanup_verified"] = json!(false);
    fs::write(path, serde_json::to_vec(&state).unwrap()).unwrap();
    let next = "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd";
    let mut request = plan(next);
    request["operation"]["kind"] = json!("prepare_simir");
    assert!(service
        .dispatch(request)
        .unwrap_err()
        .message
        .contains("unresolved process cleanup"));
    assert!(!config.root.join("jobs").join(next).exists());
    let close = service.close().unwrap();
    assert_eq!(close["cleanup_verified"], false);
    assert_eq!(service.close().unwrap(), close);
}

fn fresh_plan(id: &str) -> Value {
    json!({"client_request_id":id,"session_id":"61616161616161616161616161616161","operation":{"kind":"plan_fresh","operation_key":"fresh-plan","input":{
        "simir":serde_json::from_str::<Value>(include_str!("fixtures/printed_patch_scene.json")).unwrap(),
        "project_name":"FreshPatch","design_name":"Design1","solve_id":"fresh-physical-patch",
        "output_scope":"all_declared_procedural_outputs","grid_budget":{"max_points":100000,"max_working_bytes":33554432,"max_file_bytes":16777216},
        "analysis_timeout_s":600,"cancellation_fence_s":30}}})
}
#[test]
fn fresh_http_plan_retains_all_declared_outputs_and_reopens_without_a_solve() {
    let f = Fixture::new();
    let config = f.config();
    let raw=serde_json::to_value(json!({"worker":config.worker,"root":config.root,"archive_roots":config.archive_roots,"source_binding":config.source_binding})).unwrap();
    let default_config: Config = serde_json::from_value(raw).unwrap();
    assert!(!default_config.allow_native_analyze && !default_config.allow_native_prepare);
    let mut service = Service::new(config.clone()).unwrap();
    assert_eq!(service.capabilities()["fresh_solve_implemented"], true);
    assert_eq!(service.capabilities()["fresh_native_verified"], false);
    assert_eq!(service.capabilities()["analyze"], false);
    let id = "51515151515151515151515151515151";
    let request = fresh_plan(id);
    service.dispatch(request.clone()).unwrap();
    let state = wait(&mut service, id);
    assert_eq!(state["status"], "completed");
    assert_eq!(state["fresh_solve_count"], 0);
    let output = service.result(id).unwrap();
    let managed = &output["output"]["receipt"]["design_result"];
    assert_eq!(managed["schema"], "metaclaw.hfss-simir-result/1");
    assert_eq!(managed["stage"], "bound_preflight_verified");
    assert_eq!(managed["success"], true);
    assert_eq!(managed["solver_execution_verified"], false);
    assert_eq!(managed["fresh_solve_count"], 0);
    assert_eq!(managed["execution_id"], "fresh-physical-patch");
    assert_eq!(managed["session_close"]["cleanup_verified"], true);
    let plan = &output["output"]["receipt"]["outcome"]["receipt"]["reply"]["payload"]
        ["native_worker_result"]["fresh_plan"];
    assert_eq!(plan["outputs"].as_array().unwrap().len(), 3);
    assert_eq!(plan["finite_copper_power_outputs"], false);
    let job = config.root.join("jobs").join(id);
    let payload = read(&job.join("fresh-input.json"));
    assert_eq!(
        payload["scene"]["simir"],
        request["operation"]["input"]["simir"]
    );
    assert_eq!(
        PathBuf::from(payload["scene"]["run_root"].as_str().unwrap())
            .canonicalize()
            .ok(),
        None
    );
    assert_eq!(
        payload["scene"]["run_root"],
        json!(job.canonicalize().unwrap().join("native"))
    );
    let started = fs::read(job.join("worker/process-started.json")).unwrap();
    let mut changed = request.clone();
    changed["operation"]["input"]["solve_id"] = json!("changed");
    assert!(service.dispatch(changed).is_err());
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
    let mut service = Service::new(config).unwrap();
    assert_eq!(service.dispatch(request).unwrap()["status"], "completed");
    assert_eq!(
        fs::read(job.join("worker/process-started.json")).unwrap(),
        started
    );
    assert_eq!(service.result(id).unwrap()["fresh_solve_count"], 0);
    assert_eq!(
        service.result(id).unwrap()["original_job_fresh_solve_count"],
        0
    );
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}
#[test]
fn fresh_analysis_requires_both_installed_and_request_permission_before_dispatch() {
    let f = Fixture::new();
    let mut config = f.config();
    config.allow_native_analyze = true;
    assert!(Service::new(config.clone()).is_err());
    assert!(!config.root.exists());
    for (i, prepare, analyze, authorize) in [
        (0, false, false, true),
        (1, true, false, true),
        (2, true, true, false),
    ] {
        config.root = f.0.join(format!("gate{i}"));
        config.allow_native_prepare = prepare;
        config.allow_native_analyze = analyze;
        let mut service = Service::new(config.clone()).unwrap();
        let id = format!("{i:032x}");
        let mut request = fresh_plan(&id);
        request["operation"]["kind"] = json!("solve_fresh");
        request["operation"]["authorize_analyze"] = json!(authorize);
        assert_eq!(
            service.dispatch(request.clone()).unwrap()["status"],
            "refused"
        );
        assert_eq!(service.dispatch(request).unwrap()["status"], "refused");
        assert!(!config.root.join("jobs").join(id).join("worker").exists());
        assert_eq!(service.close().unwrap()["cleanup_verified"], true);
    }
}
#[test]
fn fresh_http_payload_paths_scope_and_deadlines_refuse_before_worker() {
    let f = Fixture::new();
    let config = f.config();
    let mut service = Service::new(config.clone()).unwrap();
    for (i, key, value) in [
        (0, "run_root", json!(std::env::temp_dir())),
        (1, "native_worker", json!(std::env::current_exe().unwrap())),
        (2, "authorize_analyze", json!(true)),
    ] {
        let id = format!("{i:032x}");
        let mut request = fresh_plan(&id);
        request["operation"]["input"][key] = value;
        assert!(service.dispatch(request).is_err());
        assert!(!config.root.join("jobs").join(id).exists());
    }
    for (i, key, value) in [
        (3, "output_scope", json!("network_only")),
        (4, "analysis_timeout_s", json!(0)),
        (5, "cancellation_fence_s", json!(121)),
    ] {
        let id = format!("{i:032x}");
        let mut request = fresh_plan(&id);
        request["operation"]["input"][key] = value;
        assert_eq!(service.dispatch(request).unwrap()["status"], "refused");
        assert!(!config.root.join("jobs").join(id).join("worker").exists());
    }
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}
#[test]
fn fresh_recovery_cannot_redirect_original_command_or_native_output_root() {
    let f = Fixture::new();
    let config = f.config();
    let mut service = Service::new(config.clone()).unwrap();
    let command = f.0.join("command.json");
    let payload = f.0.join("payload.json");
    for i in 0..4 {
        let mut c = json!({"schema":"metaclaw.hfss.command/1","operation":"solve_fresh","payload_ref":"payload.json"});
        let mut p = json!({"schema":"metaclaw.hfss.native-procedural-fresh/1","scene":{"schema":"metaclaw.hfss.native-simir-scene/1","run_root":f.0},"output_scope":"all_declared_procedural_outputs"});
        match i {
            0 => c["payload_ref"] = json!("../payload.json"),
            1 => c["operation"] = json!("extract"),
            2 => p["scene"]["run_root"] = json!(std::env::temp_dir()),
            _ => p["output_scope"] = json!("network_only"),
        };
        fs::write(&command, serde_json::to_vec(&c).unwrap()).unwrap();
        fs::write(&payload, serde_json::to_vec(&p).unwrap()).unwrap();
        let id = format!("{i:032x}");
        let req = json!({"client_request_id":id,"session_id":"62626262626262626262626262626262","operation":{"kind":"recover_fresh","operation_key":"recover","command_file":command}});
        assert_eq!(service.dispatch(req).unwrap()["status"], "refused");
        assert!(!config.root.join("jobs").join(id).join("worker").exists());
    }
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
}
#[test]
fn fresh_plan_cancellation_joins_owned_coordinator_without_vendor_work() {
    let f = Fixture::new();
    let mut service = Service::new(f.config()).unwrap();
    let id = "71717171717171717171717171717171";
    service.dispatch(fresh_plan(id)).unwrap();
    assert_eq!(service.cancel(id).unwrap()["cancel_requested"], true);
    let t = Instant::now();
    loop {
        let close = service.close().unwrap();
        if close["closed"] == true {
            assert_eq!(close["cleanup_verified"], true);
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(30));
        thread::sleep(Duration::from_millis(10));
    }
    let receipt = read(
        &f.0.join("service/jobs")
            .join(id)
            .join("worker/receipt.json"),
    );
    assert_eq!(receipt["cleanup"]["worker_reaped"], true);
    assert_eq!(receipt["cleanup"]["cancellation_requested"], true);
    assert_eq!(receipt["cleanup"]["forced_root_termination"], false);
    assert_eq!(service.status(id).unwrap()["fresh_solve_count"], 0);
}
