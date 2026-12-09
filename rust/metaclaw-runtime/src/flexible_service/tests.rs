use super::*;
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tmp/flexible-service-tests")
        .join(id(32).unwrap())
}
fn config(root: PathBuf) -> Config {
    Config {
        root,
        worker_executable: std::env::current_exe().unwrap(),
        source_binding: json!({"test":"inert; no numerical worker"}),
        browser_origin: None,
        memory_limit_bytes: 128 << 20,
        printed_memory_limit_bytes: None,
        max_seconds: 10,
    }
}
fn body() -> Value {
    json!({"client_request_id":"a".repeat(32),"project":contract::project(Model::Wire),"operation":"flat"})
}
fn job(run: &str) -> Value {
    json!({"run_id":run,"project":contract::project(Model::Wire),"operation":"flat","status":"cancelled","completed_states":[],"current_state":null,"phase":"cancelled","qualified":false,"solver_progress":null,"field_scale_v_per_m":null,"field_scale_a_per_m":null,"worker_active":false,"created_at":"2026-10-14T00:00:00.000Z"})
}
#[test]
fn exact_request_admission_and_original_sequence() {
    let b = body();
    assert!(request(&b).is_ok());
    let mut p = b.clone();
    p["project"] = contract::project(Model::Printed);
    if cfg!(all(windows, feature = "flexible-printed")) {
        assert!(request(&p).is_ok());
    } else {
        assert!(request(&p).unwrap_err().contains("no replacement"));
    }
    p = b.clone();
    p["project"]["frequency_hz"] = json!(2.5e9);
    assert!(request(&p).is_err());
    p = b.clone();
    p["extra"] = json!(true);
    assert!(request(&p).is_err());
    p = b;
    p["client_request_id"] = json!("..");
    assert!(request(&p).is_err());
    assert_eq!(order("flat"), vec![15]);
    assert_eq!(
        order("bends"),
        (15..31).chain((0..15).rev()).collect::<Vec<_>>()
    );
}
#[test]
fn resume_preserves_project_and_accepts_original_flat_to_bends_operation() {
    let old = job(&"a".repeat(12));
    let mut b = body();
    b["operation"] = json!("bends");
    let (key, r) = resume_input(&old, &b).unwrap();
    assert_eq!(key, "a".repeat(32));
    assert_eq!(r["operation"], "bends");
    assert_eq!(r["project"], old["project"]);
    b["project"]["gap_m"] = json!(0.003);
    assert!(resume_input(&old, &b).is_err());
}
#[test]
fn repeated_close_preserves_receipt_and_successor_lease_without_worker() {
    let r = root();
    let c = config(r.clone());
    let mut first = Service::open(c.clone()).unwrap();
    let receipt = first.close().unwrap();
    assert_eq!(receipt["cleanup_verified"], true);
    assert_eq!(first.close().unwrap(), receipt);
    assert!(first.submit(&body()).is_err());
    let mut successor = Service::open(c.clone()).unwrap();
    assert_eq!(successor.namespace, first.namespace);
    assert_eq!(first.close().unwrap(), receipt);
    assert!(Service::open(c.clone()).is_err());
    drop(first); // Drop also calls close; it must not release the successor lease.
    assert!(Service::open(c).is_err());
    assert_eq!(successor.close().unwrap(), receipt);
    drop(successor);
    std::fs::remove_dir_all(r).unwrap();
}
#[test]
fn repeated_close_does_not_promote_blocked_ownership_or_release_lease() {
    let r = root();
    let c = config(r.clone());
    let mut service = Service::open(c.clone()).unwrap();
    service.blocked = Some("retained unknown worker ownership".into());
    let receipt = service.close().unwrap();
    assert_eq!(receipt["cleanup_verified"], false);
    assert_eq!(service.close().unwrap(), receipt);
    assert!(service.close_receipt.is_none());
    assert!(Service::open(c).is_err());
    drop(service);
    std::fs::remove_dir_all(r).unwrap();
}
#[test]
fn namespace_lease_and_reopen_are_durable_without_worker() {
    let r = root();
    let c = config(r.clone());
    let mut s = Service::open(c.clone()).unwrap();
    assert!(Service::open(c.clone()).is_err());
    let namespace = s.namespace.clone();
    assert_eq!(s.list().unwrap()["jobs"], json!([]));
    assert_eq!(s.close().unwrap()["cleanup_verified"], true);
    drop(s);
    let mut reopened = Service::open(c).unwrap();
    assert_eq!(reopened.namespace, namespace);
    assert!(!reopened.busy());
    reopened.close().unwrap();
    drop(reopened);
    std::fs::remove_dir_all(r).unwrap();
}
#[test]
fn sweep_reservation_reopen_and_changed_resume_are_bound_without_dispatch() {
    let r = root();
    let c = config(r.clone());
    let mut s = Service::open(c.clone()).unwrap();
    let b = json!({"client_request_id":"d".repeat(32),"project":contract::project(Model::Wire),"state_index":15,"frequencies_hz":[1e9,4e9]});
    let (key, req) = sweep::request(&b).unwrap();
    let run = "e".repeat(12);
    let mut j = job(&run);
    j["operation"] = json!("sweep");
    sweep::initialize(&mut j, &req).unwrap();
    let d = r.join("jobs").join(&run);
    std::fs::create_dir(&d).unwrap();
    store::save(&d.join("job.json"), &j, false).unwrap();
    store::save(
        &r.join("requests").join(&key),
        &json!({"client_request_id":key,"run_id":run,"request":req,"resumed_from_run_id":null}),
        false,
    )
    .unwrap();
    assert_eq!(s.submit_sweep(&b).unwrap()["run_id"], run);
    assert!(!s.busy());
    assert!(s.get_kind(&run, false).is_err());
    assert_eq!(s.list_kind(false).unwrap()["jobs"], json!([]));
    assert_eq!(
        s.list_kind(true).unwrap()["sweeps"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let mut changed = b.clone();
    changed["state_index"] = json!(16);
    assert!(s.submit_sweep(&changed).is_err());
    assert!(
        s.resume_sweep(
            &run,
            &json!({"client_request_id":"f".repeat(32),"frequencies_hz":[1e9,3e9]})
        )
        .is_err()
    );
    s.close().unwrap();
    drop(s);
    let mut s = Service::open(c).unwrap();
    assert_eq!(s.lookup(&key).unwrap()["run_id"], run);
    assert!(!s.busy());
    s.close().unwrap();
    drop(s);
    std::fs::remove_dir_all(r).unwrap();
}
#[test]
fn reservation_retry_is_exact_and_does_not_dispatch() {
    let r = root();
    let mut s = Service::open(config(r.clone())).unwrap();
    let b = body();
    let (key, req) = request(&b).unwrap();
    let run = "b".repeat(12);
    let d = r.join("jobs").join(&run);
    std::fs::create_dir(&d).unwrap();
    store::save(&d.join("job.json"), &job(&run), false).unwrap();
    store::save(
        &r.join("requests").join(&key),
        &json!({"client_request_id":key,"run_id":run,"request":req,"resumed_from_run_id":null}),
        false,
    )
    .unwrap();
    assert_eq!(s.submit(&b).unwrap()["run_id"], run);
    assert!(!s.busy());
    let mut changed = b;
    changed["operation"] = json!("bends");
    assert!(s.submit(&changed).unwrap_err().contains("different exact"));
    assert_eq!(s.by_request(&key).unwrap()["status"], "cancelled");
    s.close().unwrap();
    drop(s);
    std::fs::remove_dir_all(r).unwrap();
}
#[test]
fn interrupted_owner_is_not_silently_reused_or_resumed() {
    let r = root();
    let c = config(r.clone());
    let mut s = Service::open(c.clone()).unwrap();
    let run = "c".repeat(12);
    let d = r.join("jobs").join(&run);
    std::fs::create_dir(&d).unwrap();
    let mut j = job(&run);
    j["status"] = json!("running");
    store::save(&d.join("job.json"), &j, false).unwrap();
    s.close().unwrap();
    drop(s);
    let mut s = Service::open(c).unwrap();
    assert!(s.busy());
    assert_eq!(s.get(&run).unwrap()["completion_unknown"], true);
    assert!(s.resume(&run, &body()).is_err());
    assert!(s.submit(&body()).is_err());
    assert_eq!(s.close().unwrap()["cleanup_verified"], false);
    drop(s);
    std::fs::remove_dir_all(r).unwrap();
}
#[test]
fn malformed_progress_cannot_publish_completion() {
    let mut j = job(&"e".repeat(12));
    let mut p = j.clone();
    p["project"]["frequency_hz"] = json!(5e9);
    assert!(apply_progress(&mut j, &p, Path::new("unread")).is_err());
    p = j.clone();
    p["completed_states"] = json!([15]);
    p["field_scale_v_per_m"] = json!(1);
    p["field_scale_a_per_m"] = json!(1);
    assert!(apply_progress(&mut j, &p, Path::new("unread")).is_err());
    assert_eq!(j["completed_states"], json!([]));
}
#[test]
fn paths_and_bounds_are_closed() {
    let r = root();
    let mut c = config(r.clone());
    c.memory_limit_bytes = 1;
    assert!(Service::open(c).is_err());
    let mut s = Service::open(config(r.clone())).unwrap();
    assert!(s.get("../escape").is_err());
    assert!(s.by_request("../escape").is_err());
    assert!(s.frame(&"a".repeat(12), 31).is_err());
    s.close().unwrap();
    drop(s);
    std::fs::remove_dir_all(r).unwrap();
}
#[test]
fn browser_owner_and_request_absence_are_explicit() {
    let r = root();
    let mut c = config(r.clone());
    c.browser_origin = Some("https://metahz.ai".into());
    let mut s = Service::open(c.clone()).unwrap();
    let key = "a".repeat(32);
    assert_eq!(
        s.lookup(&key).unwrap(),
        json!({"found":false,"client_request_id":key,"namespace_id":s.namespace})
    );
    assert_eq!(s.catalog()["schema"], "metaclaw.flexible-antenna/1");
    assert_eq!(s.catalog()["model_availability"]["printed"]["ready"], false);
    s.close().unwrap();
    drop(s);
    c.browser_origin = Some("https://foreign.invalid".into());
    assert!(Service::open(c.clone()).is_err());
    c.browser_origin = None;
    assert!(Service::open(c).is_err());
    std::fs::remove_dir_all(r).unwrap();
}
#[cfg(windows)]
#[test]
fn exited_inert_worker_cannot_report_success_and_cleanup_is_explicit() {
    let r = root();
    let mut s = Service::open(config(r.clone())).unwrap();
    // The Rust test executable does not implement --run-dir; it exits without
    // output. This exercises actual process ownership, never numerical work.
    let j = s.submit(&body()).unwrap();
    let run = j["run_id"].as_str().unwrap().to_owned();
    let start = Instant::now();
    while s.busy() && start.elapsed() < Duration::from_secs(4) {
        s.poll().unwrap();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!s.busy());
    let j = s.get(&run).unwrap();
    assert_eq!(j["status"], "error");
    assert_eq!(j["completed_states"], json!([]));
    assert_eq!(j["cleanup"]["child_exited"], true);
    assert_eq!(j["cleanup"]["active_job_processes"], 0);
    assert_eq!(s.close().unwrap()["cleanup_verified"], true);
    drop(s);
    std::fs::remove_dir_all(r).unwrap();
}

#[test]
fn qualification_aggregation_keeps_prior_unqualified_states() {
    let mut job = json!({"completed_states":[],"qualified":false});
    let mut frame = json!({"state_index":15,"status":"qualified","field_scale_v_per_m":1.,"field_scale_a_per_m":2.});
    absorb(&mut job, &frame).unwrap();
    assert_eq!(job["qualified"], true);
    frame["state_index"] = json!(16);
    frame["status"] = json!("computed");
    absorb(&mut job, &frame).unwrap();
    assert_eq!(job["qualified"], false);
    frame["state_index"] = json!(17);
    frame["status"] = json!("qualified");
    absorb(&mut job, &frame).unwrap();
    assert_eq!(job["qualified"], false);
    assert_eq!(job["completed_states"], json!([15, 16, 17]));
    // Re-reading a later qualified state cannot upgrade historical computed data.
    absorb(&mut job, &frame).unwrap();
    assert_eq!(job["qualified"], false);
}
