use metaclaw_amplifier::source;
use metaclaw_runtime::amplifier_service::{Config, Reply, Service};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
struct Fixture {
    base: PathBuf,
    config: Config,
}
impl Fixture {
    fn new(worker: Option<PathBuf>) -> Self {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/amplifier-service-tests")
            .join(format!(
                "{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir_all(&base).unwrap();
        let base = base.canonicalize().unwrap();
        for p in [
            "model/ngspice",
            "model/academy",
            "qualification/circuit",
            "ledger",
        ] {
            fs::create_dir_all(base.join(p)).unwrap();
        }
        for p in [
            "ngspice/cornerHBT.lib",
            "ngspice/sg13g2_hbt_mod.lib",
            "ngspice/sg13g2_hbt_mod_mismatch.lib",
            "ngspice/sg13g2_hbt_stat.lib",
            "LICENSE",
            "academy/input_matching.sch",
            "academy/LICENSE",
        ] {
            fs::write(
                base.join("model").join(p),
                b".subckt npn13G2 c b e bn\nlevel = 9\n",
            )
            .unwrap();
        }
        let write =
            |p: &str, v: &Value| fs::write(base.join(p), serde_json::to_vec(v).unwrap()).unwrap();
        let rev = &source::reference()["project"]["model_revision"];
        write(
            "qualification/circuit/model-admission.yaml",
            &json!({"native_model_load_passed":true,"model_revision":rev,"solver_version":"ngspice-fixture : inert software only"}),
        );
        write(
            "qualification/circuit/numerical-qualification.yaml",
            &json!({"model_revision":rev,"solver":{"engine":"ngspice","version":"ngspice-fixture : inert software only"},"dc_ac_passed":true,"nonlinear_passed":true}),
        );
        let limits = json!({"maximum_runs":2,"timeout_seconds":5,"memory_bytes":536870912,"artifact_bytes":16777216,"threads":2});
        write(
            "plan.yaml",
            &json!({"schema":"metahz.rfic-amplifier-run-plan/v1","project_id":source::reference()["project"]["project_id"],"ownership":"Inert software test; no solver allowed","recorded_at":"2026-10-13T00:00:00.000Z", "limits":{"aggregate_native_runs":4,"aggregate_native_seconds":20,"circuit":limits,"nonlinear":limits,"em":limits}}),
        );
        let config = Config {
            root: base.join("root"),
            archive_root: None,
            worker_executable: worker.unwrap_or(base.join("missing-worker.exe")),
            ngspice_executable: std::env::current_exe().unwrap(),
            model_root: base.join("model"),
            qualification_root: base.join("qualification"),
            allocation_plan: base.join("plan.yaml"),
            allocation_ledger: base.join("ledger"),
        };
        Self { base, config }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            assert!(
                self.base.starts_with(
                    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                        .join("../../tmp/amplifier-service-tests")
                        .canonicalize()
                        .unwrap()
                )
            );
            fs::remove_dir_all(&self.base).unwrap();
        }
    }
}
#[test]
fn unavailable_native_preserves_source_and_namespace_and_lease() {
    let f = Fixture::new(None);
    let mut s = Service::open(f.config.clone()).unwrap();
    assert_eq!(s.readiness()["ready"], false);
    assert!(!s.busy());
    let ns = s.capabilities()["namespace_id"].clone();
    assert!(Service::open(f.config.clone()).is_err());
    let mut project = source::reference()["project"].clone();
    project["physical_parameters"]["access_widening_um"] = json!(0.5);
    let model = s.model(Some(&project)).unwrap();
    assert_eq!(model["project"], project);
    assert_eq!(
        model["layout"]["flattened_shapes"]
            .as_array()
            .unwrap()
            .len(),
        2881
    );
    assert!(s.submit(project, None).is_err());
    assert_eq!(s.close().unwrap()["cleanup_verified"], true);
    let mut reopened = Service::open(f.config.clone()).unwrap();
    assert_eq!(reopened.capabilities()["namespace_id"], ns);
    reopened.close().unwrap();
}
#[test]
fn recorded_field_overlay_is_served_only_for_its_die_and_operating_point() {
    // No native worker: the overlay is retained evidence, not a native analysis.
    let f = Fixture::new(None);
    let mut s = Service::open(f.config.clone()).unwrap();
    let preset = source::reference()["project"].clone();
    let default = s.model(None).unwrap();
    assert_eq!(default["project"], preset);
    assert_eq!(default["capabilities"]["fields"]["ready"], false);
    assert!(default.get("field_overlay").is_none());
    assert_eq!(s.readiness()["capabilities"]["fields"]["ready"], false);
    assert_eq!(s.readiness()["preset"], preset);
    let recorded = s.capabilities()["recorded_field_overlay"].clone();
    assert_eq!(recorded["sample_count"], 2668);
    let mut project = preset.clone();
    project["layout_revision"] = recorded["layout_revision"].clone();
    project["parameters"]["collector_supply_V"] = json!(1.3);
    project["parameters"]["base_bias_supply_V"] = json!(1.1);
    project["source"]["available_power_dBm"] = json!(-20.0);
    let Reply::Json(model) = s.dispatch("model", true, project.clone()).unwrap() else {
        panic!("model route must answer JSON")
    };
    assert_eq!(model["project"], project);
    assert_eq!(model["capabilities"]["fields"]["ready"], true);
    assert_eq!(model["field_overlay"]["sample_count"], 2668);
    // Optional export of the exact route reply for the page's own validators.
    if let Ok(path) = std::env::var("METACLAW_AMPLIFIER_FIELD_MODEL_EXPORT") {
        fs::write(path, serde_json::to_vec(&model).unwrap()).unwrap();
    }
    assert_eq!(
        model["field_overlay"]["x_um"].as_array().unwrap().len(),
        2668
    );
    assert_eq!(
        model["field_overlay"]["binding"]["circuit_settings"],
        recorded["circuit_settings"]
    );
    assert_eq!(
        model["layout"]["flattened_shapes"]
            .as_array()
            .unwrap()
            .len(),
        3105
    );
    for (section, key, value) in [
        ("parameters", "collector_supply_V", json!(1.5)),
        ("parameters", "base_bias_supply_V", json!(1.05)),
        ("source", "available_power_dBm", json!(-30.0)),
        ("analysis", "frequency_Hz", json!(49e9)),
    ] {
        let mut other = project.clone();
        other[section][key] = value;
        let model = s.model(Some(&other)).unwrap();
        assert_eq!(model["capabilities"]["fields"]["ready"], false, "{key}");
        assert!(
            !model["capabilities"]["fields"]["reason"]
                .as_str()
                .unwrap()
                .is_empty()
        );
        assert!(model.get("field_overlay").is_none(), "{key}");
    }
    let mut core = project.clone();
    core["layout_revision"] = preset["layout_revision"].clone();
    let model = s.model(Some(&core)).unwrap();
    assert_eq!(model["capabilities"]["fields"]["ready"], false);
    assert!(model.get("field_overlay").is_none());
    let mut widened = project.clone();
    widened["physical_parameters"]["access_widening_um"] = json!(0.5);
    assert!(s.model(Some(&widened)).is_err());
    // The routed-die project is an ordinary circuit input; without a native
    // worker its submission is still refused.
    assert!(s.submit(project, None).is_err());
    s.close().unwrap();
}
#[test]
fn partial_reservation_never_mints_a_new_namespace() {
    let f = Fixture::new(None);
    fs::create_dir_all(f.config.root.join("jobs/abcdef012345")).unwrap();
    fs::write(f.config.root.join("jobs/abcdef012345/request.yaml"), b"{}").unwrap();
    assert!(Service::open(f.config.clone()).is_err());
    assert!(!f.config.root.join("namespace.json").exists());
}
#[test]
#[ignore = "requires compiled inert amplifier_test_worker, no native solver"]
fn software_worker_ownership_dedup_cancel_failure_restart_and_close() {
    let worker = PathBuf::from(std::env::var("METACLAW_AMPLIFIER_TEST_WORKER").unwrap());
    let f = Fixture::new(Some(worker));
    let mut s = Service::open(f.config.clone()).unwrap();
    assert_eq!(s.readiness()["ready"], true);
    let p = source::reference()["project"].clone();
    let key = "11111111111111111111111111111111".to_string();
    let job = s.submit(p.clone(), Some(key.clone())).unwrap();
    let id = job["run_id"].as_str().unwrap();
    assert!(s.busy());
    let repeat = s.submit(p.clone(), Some(key.clone())).unwrap();
    assert_eq!(repeat["run_id"], id);
    let mut changed = p.clone();
    changed["parameters"]["base_bias_supply_V"] = json!(1.08);
    assert!(s.submit(changed, Some(key.clone())).is_err());
    assert!(
        s.submit(p.clone(), Some("22222222222222222222222222222222".into()))
            .is_err()
    );
    s.cancel(id).unwrap();
    wait(&mut s, id);
    let ended = s.status(id).unwrap();
    assert_eq!(ended["status"], "cancelled");
    assert_eq!(ended["cleanup_verified"], true);
    assert_eq!(ended["fresh_native_started"], false);
    assert_eq!(
        s.submit(p.clone(), Some(key.clone())).unwrap()["run_id"],
        id
    );
    assert!(s.result(id).is_err());
    let mut disabled = p.clone();
    disabled["source"]["enabled"] = json!(false);
    let failed = s
        .submit(disabled, Some("33333333333333333333333333333333".into()))
        .unwrap();
    let failed = failed["run_id"].as_str().unwrap();
    wait(&mut s, failed);
    assert_eq!(s.status(failed).unwrap()["status"], "failed");
    assert_eq!(
        s.status(failed).unwrap()["error"],
        "inert test worker failure"
    );
    let active = s
        .submit(p.clone(), Some("44444444444444444444444444444444".into()))
        .unwrap();
    assert_eq!(s.close().unwrap()["cleanup_verified"], true);
    assert_eq!(
        s.status(active["run_id"].as_str().unwrap()).unwrap()["status"],
        "cancelled"
    );
    let mut reopened = Service::open(f.config.clone()).unwrap();
    assert_eq!(reopened.submit(p, Some(key)).unwrap()["run_id"], id);
    assert!(!reopened.busy());
    assert_eq!(reopened.close().unwrap()["cleanup_verified"], true);
    assert_eq!(
        fs::read_dir(&f.config.allocation_ledger).unwrap().count(),
        0,
        "Inert fixture must never reserve native execution"
    );
}
fn wait(s: &mut Service, id: &str) {
    let start = Instant::now();
    while s.busy() {
        assert!(start.elapsed() < Duration::from_secs(10));
        s.poll().unwrap();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(s.status(id).is_ok());
}
#[test]
#[ignore = "requires retained original amplifier archive, read-only; no solver"]
fn original_native_archive_reopens_without_worker_or_native_dispatch() {
    let f = Fixture::new(None);
    let mut c = f.config.clone();
    c.archive_root = Some(PathBuf::from(
        std::env::var("METACLAW_AMPLIFIER_ARCHIVE").unwrap(),
    ));
    let mut s = Service::open(c).unwrap();
    for id in ["de10bae09938", "a4c6be8b102d", "09be9f7dda41"] {
        let result = s.result(id).unwrap();
        assert_eq!(result["run_id"], id);
        assert!(!s.busy());
        let Reply::Artifact { bytes, .. } = s.artifact(id, "result.yaml").unwrap() else {
            panic!("artifact")
        };
        assert!(!bytes.is_empty());
        assert!(s.artifact(id, "../input.yaml").is_err());
    }
    assert_eq!(s.close().unwrap()["cleanup_verified"], true);
}

#[test]
#[ignore = "actual Rust worker with inert ngspice stand-in and retained raw; zero native calculations"]
fn rust_worker_ledger_readback_cancel_descendant_cleanup_and_unknown_restart() {
    let worker = PathBuf::from(std::env::var("METACLAW_AMPLIFIER_RUST_WORKER").unwrap());
    let mut f = Fixture::new(Some(worker));
    f.config.ngspice_executable =
        PathBuf::from(std::env::var("METACLAW_AMPLIFIER_NGSPICE_FIXTURE").unwrap());
    let raw =
        PathBuf::from(std::env::var("METACLAW_AMPLIFIER_ARCHIVE").unwrap()).join("de10bae09938");
    fs::create_dir(f.config.model_root.join("fixture-raw")).unwrap();
    for name in ["op.raw", "ac1.raw", "ac2.raw"] {
        fs::copy(
            raw.join(name),
            f.config.model_root.join("fixture-raw").join(name),
        )
        .unwrap();
    }
    let mut plan: Value =
        serde_json::from_slice(&fs::read(&f.config.allocation_plan).unwrap()).unwrap();
    plan["limits"]["circuit"]["memory_bytes"] = json!(4294967296u64);
    plan["limits"]["circuit"]["maximum_runs"] = json!(3);
    fs::write(
        &f.config.allocation_plan,
        serde_json::to_vec(&plan).unwrap(),
    )
    .unwrap();
    let mut s = Service::open(f.config.clone()).unwrap();
    assert_eq!(s.readiness()["ready"], true, "{}", s.readiness());
    assert_eq!(
        fs::read_dir(&f.config.allocation_ledger).unwrap().count(),
        0
    );
    let p = source::reference()["project"].clone();
    let key = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string();
    let j = s.submit(p.clone(), Some(key.clone())).unwrap();
    let id = j["run_id"].as_str().unwrap();
    wait(&mut s, id);
    assert_eq!(
        s.status(id).unwrap()["status"],
        "succeeded",
        "{}",
        s.status(id).unwrap()
    );
    let result = s.result(id).unwrap();
    assert_eq!(
        result["solver"]["version"],
        "ngspice-fixture : inert software only"
    );
    assert_eq!(result["project"], p);
    assert_eq!(
        result["small_signal"]["frequencies_Hz"]
            .as_array()
            .unwrap()
            .len(),
        101
    );
    for name in result["artifacts"].as_object().unwrap().keys() {
        assert!(matches!(
            s.artifact(id, name).unwrap(),
            Reply::Artifact { .. }
        ));
    }
    let cleanup: Value = serde_json::from_slice(
        &fs::read(f.config.root.join("jobs").join(id).join("cleanup.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(cleanup["identity"]["job_memory_limit_bytes"], 4294967296u64);
    assert_eq!(cleanup["active_job_processes"], 0);
    if let Ok(output)=std::env::var("METACLAW_AMPLIFIER_PACKET") {
        let output=PathBuf::from(output);fs::create_dir(&output).unwrap();
        for name in ["result.yaml","model-snapshot.yaml","input.yaml","cleanup.json"] {fs::copy(f.config.root.join("jobs").join(id).join(name),output.join(name)).unwrap();}
        fs::write(output.join("FIXTURE.json"),serde_json::to_vec_pretty(&json!({"software_fixture":true,"new_native_calculations":0,"description":"Actual Rust worker and private Windows Job; inert external test executable replays retained baseline raw","readiness":s.readiness(),"model":s.model(None).unwrap(),"job":s.status(id).unwrap()})).unwrap()).unwrap();
    }
    assert_eq!(
        s.submit(p.clone(), Some(key.clone())).unwrap()["run_id"],
        id
    );
    assert_eq!(
        fs::read_dir(&f.config.allocation_ledger).unwrap().count(),
        1
    );
    let mut slow = p.clone();
    slow["parameters"]["base_bias_supply_V"] = json!(1.05);
    let j = s
        .submit(slow, Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into()))
        .unwrap();
    let slow_id = j["run_id"].as_str().unwrap();
    let start = Instant::now();
    while s.status(slow_id).unwrap()["fresh_native_started"] != true {
        assert!(start.elapsed() < Duration::from_secs(10));
        s.poll().unwrap();
        std::thread::sleep(Duration::from_millis(10));
    }
    s.cancel(slow_id).unwrap();
    wait(&mut s, slow_id);
    assert_eq!(s.status(slow_id).unwrap()["status"], "cancelled");
    let mut descendants = p.clone();
    descendants["parameters"]["base_bias_supply_V"] = json!(1.06);
    let j = s
        .submit(descendants, Some("cccccccccccccccccccccccccccccccc".into()))
        .unwrap();
    let desc_id = j["run_id"].as_str().unwrap();
    wait(&mut s, desc_id);
    assert_eq!(s.status(desc_id).unwrap()["status"], "failed");
    assert!(
        s.status(desc_id).unwrap()["error"]
            .as_str()
            .unwrap()
            .contains("descendants")
    );
    assert_eq!(s.status(desc_id).unwrap()["cleanup_verified"], true);
    for e in fs::read_dir(&f.config.allocation_ledger).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|e| e == "yaml") {
            let v: Value = serde_yaml_ng::from_slice(&fs::read(p).unwrap()).unwrap();
            assert_eq!(v["cleanup_verified"], true);
            assert_eq!(v["owned_job_cleanup"]["active_job_processes"], 0);
        }
    }
    assert_eq!(s.close().unwrap()["cleanup_verified"], true);
    let mut reopened = Service::open(f.config.clone()).unwrap();
    assert_eq!(reopened.result(id).unwrap(), result);
    assert_eq!(
        reopened.submit(p.clone(), Some(key.clone())).unwrap()["run_id"],
        id
    );
    reopened.close().unwrap();
    let row_path = f.config.root.join("jobs").join(id).join("job.json");
    let mut row: Value = serde_json::from_slice(&fs::read(&row_path).unwrap()).unwrap();
    row["status"] = json!("running");
    row["cleanup_verified"] = json!(false);
    fs::write(&row_path, serde_json::to_vec(&row).unwrap()).unwrap();
    let mut unknown = Service::open(f.config.clone()).unwrap();
    assert!(unknown.busy());
    assert_eq!(unknown.status(id).unwrap()["status"], "interrupted");
    assert!(
        unknown
            .submit(p.clone(), Some("dddddddddddddddddddddddddddddddd".into()))
            .is_err()
    );
    assert_eq!(unknown.submit(p, Some(key)).unwrap()["run_id"], id);
    assert_eq!(unknown.close().unwrap()["cleanup_verified"], false);
    assert_eq!(
        fs::read_dir(&f.config.allocation_ledger).unwrap().count(),
        3
    );
}
