use metaclaw_runtime::rfic_service::{Config, Service, canonical_project_id};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    time::{Duration, Instant},
};
struct Fixture(PathBuf);
impl Fixture {
    fn new(name: &str) -> Self {
        let mut bytes = [0; 6];
        getrandom::fill(&mut bytes).unwrap();
        let id = bytes.iter().map(|v| format!("{v:02x}")).collect::<String>();
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/rfic-beam-tests")
            .join(format!("{name}-{id}"));
        fs::create_dir_all(&p).unwrap();
        Self(fs::canonicalize(p).unwrap())
    }
    fn config(&self) -> Config {
        Config {
            root: self.0.join("owner"),
        }
    }
    fn open(&self) -> Service {
        let mut s = Service::open(self.config()).unwrap();
        s.create(
            "monolithic_on_die",
            canonical_project_id("design_monolithic_on_die").unwrap(),
        )
        .unwrap();
        s
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let p = fs::canonicalize(&self.0).unwrap();
            let root = fs::canonicalize(
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/rfic-beam-tests"),
            )
            .unwrap();
            assert_eq!(p.parent(), Some(root.as_path()));
            fs::remove_dir_all(p).unwrap();
        }
    }
}
fn request(key: &str, mode: &str) -> Value {
    json!({"revision_id":"rev_0001","phase_bits":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"word":0,"mode":mode,"operating_model":"analytical_array_factor","request":{"theta_rad":0.47,"phi_rad":-0.36,"frequency_hz":60000000000u64},"locked_bits":{},"idempotency_key":key})
}
fn complete(s: &mut Service, run: &str) -> Value {
    let start = Instant::now();
    loop {
        s.poll().unwrap();
        let j = s.beam_job(run).unwrap();
        if !["queued", "running", "cancelling"].contains(&j["state"].as_str().unwrap()) {
            return j;
        }
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(5));
    }
}
#[test]
fn frozen_revision_exact_idempotency_reopening_and_selected_word_are_separate() {
    let f = Fixture::new("reopen");
    let mut s = f.open();
    let project = canonical_project_id("design_monolithic_on_die").unwrap();
    let original = s.get(project).unwrap();
    assert_eq!(
        s.readiness()["capabilities"]["beam_evaluate"]["ready"],
        true
    );
    let req = request("eval", "evaluate_word");
    let j = s.submit_beam("design_monolithic_on_die", &req).unwrap();
    let run = j["job_id"].as_str().unwrap();
    assert_eq!(run.len(), 12);
    assert_eq!(
        s.submit_beam("design_monolithic_on_die", &req).unwrap()["job_id"],
        run
    );
    let mut conflict = req.clone();
    conflict["request"]["theta_rad"] = json!(0.6);
    assert!(
        s.submit_beam("design_monolithic_on_die", &conflict)
            .is_err()
    );
    assert_eq!(complete(&mut s, run)["state"], "succeeded");
    let result = s.beam_result(run).unwrap();
    assert_eq!(result["physical_rf_evidence"], false);
    assert_eq!(s.get(project).unwrap(), original);
    let (raw, media) = s.beam_artifact(run, "result.yaml").unwrap();
    assert_eq!(media, "application/yaml");
    let parsed: Value = serde_yaml_ng::from_slice(&raw).unwrap();
    assert_eq!(parsed["result"]["register_word"], 0);
    let changed = json!({"expected_revision_id":"rev_0001","idempotency_key":"geometry","operations":[{"op":"set_parameter","scope":"instance","entity_id":"ant_ch_00","parameter":"patch_length","value":{"value":1.2,"unit":"mm"}}]});
    assert_eq!(s.transact(project, &changed).unwrap()["status"], "applied");
    assert_eq!(s.beam_result(run).unwrap(), result);
    let namespace = s.capabilities()["namespace_id"].clone();
    assert_eq!(s.close().unwrap()["cleanup_verified"], true);
    let mut s = Service::open(f.config()).unwrap();
    assert_eq!(s.capabilities()["namespace_id"], namespace);
    assert_eq!(s.beam_result(run).unwrap(), result);
    assert_eq!(
        s.submit_beam("design_monolithic_on_die", &req).unwrap()["job_id"],
        run
    );
    let j = s
        .submit_beam("design_monolithic_on_die", &request("search", "find_word"))
        .unwrap();
    let search = j["job_id"].as_str().unwrap();
    assert_eq!(complete(&mut s, search)["state"], "succeeded");
    let r = s.beam_result(search).unwrap();
    assert_eq!(r["candidates_evaluated"], 65536);
    assert_eq!(r["applies_to_project"], false);
    assert_eq!(
        s.get(project).unwrap()["operating_state"]["register_word"],
        0
    );
    assert_eq!(
        s.beam_results("design_monolithic_on_die").unwrap()["results"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    s.close().unwrap();
}
#[test]
fn cancellation_and_close_join_the_only_controller_without_publishing() {
    let f = Fixture::new("cancel");
    let mut s = f.open();
    let j = s
        .submit_beam("design_monolithic_on_die", &request("cancel", "find_word"))
        .unwrap();
    let run = j["job_id"].as_str().unwrap();
    s.cancel_beam(run).unwrap();
    assert_eq!(complete(&mut s, run)["state"], "cancelled");
    assert!(s.beam_result(run).is_err());
    assert_eq!(s.beam_job(run).unwrap()["execution"]["thread_joined"], true);
    let j = s
        .submit_beam("design_monolithic_on_die", &request("close", "find_word"))
        .unwrap();
    let run = j["job_id"].as_str().unwrap();
    assert_eq!(
        s.close_bounded(Duration::from_secs(3)).unwrap()["cleanup_verified"],
        true
    );
    assert_eq!(s.beam_job(run).unwrap()["state"], "cancelled");
    assert!(Service::open(f.config()).is_err());
    assert!(
        s.submit_beam(
            "design_monolithic_on_die",
            &request("late", "evaluate_word")
        )
        .is_err()
    );
    s.close().unwrap();
}
#[test]
fn result_publication_failure_preserves_join_and_explicit_failure() {
    let f = Fixture::new("publication");
    let mut s = f.open();
    let j = s
        .submit_beam(
            "design_monolithic_on_die",
            &request("write", "evaluate_word"),
        )
        .unwrap();
    let run = j["job_id"].as_str().unwrap();
    fs::create_dir(
        f.config()
            .root
            .join("beam-jobs")
            .join(run)
            .join("result.json"),
    )
    .unwrap();
    let j = complete(&mut s, run);
    assert_eq!(j["state"], "failed");
    assert_eq!(j["execution"]["thread_joined"], true);
    assert!(s.beam_result(run).is_err());
    assert_eq!(s.close().unwrap()["cleanup_verified"], true);
}
#[test]
fn corruption_and_unknown_restart_never_become_new_evaluations() {
    let f = Fixture::new("corruption");
    let mut s = f.open();
    let req = request("first", "evaluate_word");
    let j = s.submit_beam("design_monolithic_on_die", &req).unwrap();
    let run = j["job_id"].as_str().unwrap();
    assert_eq!(complete(&mut s, run)["state"], "succeeded");
    let dir = f.config().root.join("beam-jobs").join(run);
    let p = dir.join("result.json");
    let mut bad: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    bad["requested"]["theta_rad"] = json!(0.1);
    fs::write(p, serde_json::to_vec(&bad).unwrap()).unwrap();
    assert!(s.beam_result(run).is_err());
    s.close().unwrap();
    let p = dir.join("job.json");
    let mut job: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    job["state"] = json!("running");
    fs::write(&p, serde_json::to_vec(&job).unwrap()).unwrap();
    let mut s = Service::open(f.config()).unwrap();
    assert_eq!(s.beam_job(run).unwrap()["state"], "blocked");
    assert!(s.busy());
    assert_eq!(
        s.submit_beam("design_monolithic_on_die", &req).unwrap()["job_id"],
        run
    );
    assert!(
        s.submit_beam("design_monolithic_on_die", &request("new", "evaluate_word"))
            .is_err()
    );
    assert_eq!(s.close().unwrap()["cleanup_verified"], false);
}
#[test]
fn request_domain_refusals_do_not_create_an_owner() {
    let f = Fixture::new("refusal");
    let mut s = f.open();
    let mut req = request("bad", "evaluate_word");
    req["word"] = json!(1);
    assert!(s.submit_beam("design_monolithic_on_die", &req).is_err());
    req = request("native", "evaluate_word");
    req["operating_model"] = json!("integrated_cosim");
    assert!(s.submit_beam("design_monolithic_on_die", &req).is_err());
    assert_eq!(s.beam_history().unwrap()["jobs"], json!([]));
    assert_eq!(s.close().unwrap()["native_jobs_started"], 0);
}
