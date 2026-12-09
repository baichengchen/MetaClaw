use super::*;
use std::fs;
fn root() -> PathBuf {
    let mut b = [0; 8];
    getrandom::fill(&mut b).unwrap();
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tmp/filter-service-tests")
        .join(b.iter().map(|b| format!("{b:02x}")).collect::<String>())
}
fn service() -> (Service, PathBuf) {
    let r = root();
    (
        Service::new(Config {
            root: r.clone(),
            source_binding: json!({"test":"owned software fixture; no numerical evidence"}),
        })
        .unwrap(),
        r,
    )
}
fn request() -> Value {
    let mut v = filter::engine_presets().unwrap()["presets"][3]["spec"].clone();
    v["points"] = json!(41);
    json!({"spec":v,"search":{"population":8,"generations":1,"max_seconds":1,"include_controls":false},"client_request_id":"0123456789abcdef0123456789abcdef"})
}
fn fake_candidate() -> Value {
    json!({"id":"search-0","label":"Software lifecycle fixture","source":"fixture","feasible":false,"design":{},"divider":{"split_percent":[],"branch_impedance_ohm":[],"branch_length_mm":[]},"metrics":{"transmission_zeros_hz":[]},"geometry":{"board":{},"polygons":[],"ports":[]},"fidelity":{"neglected":[]},"frequencies_hz":[1.,2.],"s11_db":[0.,0.],"s21_db":[0.,0.],"s21_phase_deg":[0.,0.],"group_delay_ns":[0.,0.],"paths":[],"cross_couplings":[],"path_contributions":[],"violations":[]})
}
fn result(status: &str) -> Value {
    json!({"schema":"metaclaw.filter-studio.result/1","status":status,"candidates":[fake_candidate()],"controls":[],"history":[],"best":fake_candidate()})
}
fn fast(
    _: &Value,
    _: &Value,
    _: &AtomicBool,
    progress: &mut dyn FnMut(Value),
) -> std::result::Result<Value, String> {
    progress(
        json!({"generation":1,"generations":1,"evaluations":8,"elapsed_s":0.01,"best_fitness":1.,"feasible_fraction":0.,"phase":"search","best":fake_candidate()}),
    );
    Ok(result("completed"))
}
fn cancellable(
    _: &Value,
    _: &Value,
    stop: &AtomicBool,
    progress: &mut dyn FnMut(Value),
) -> std::result::Result<Value, String> {
    let mut n = 0;
    while !stop.load(Ordering::SeqCst) {
        n += 1;
        progress(
            json!({"generation":n,"generations":2000,"evaluations":n*8,"elapsed_s":n as f64*0.001,"best_fitness":1.,"feasible_fraction":0.,"phase":"search","best":fake_candidate()}),
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(result("stopped"))
}
fn finish(s: &mut Service, id: &str) -> Value {
    let start = Instant::now();
    loop {
        let job = s.status(id, "test-owner").unwrap();
        if job["status"] != "running" {
            return job;
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn cleanup(mut s: Service, r: PathBuf) {
    assert_eq!(
        s.close_bounded(Duration::from_secs(2)).unwrap()["cleanup_verified"],
        true
    );
    drop(s);
    fs::remove_dir_all(r).unwrap();
}

#[test]
fn durable_exact_request_replay_and_restart_no_dispatch() {
    let (mut s, r) = service();
    assert!(metaclaw_studio::filter_studio::contract::capabilities(&s.capabilities()).unwrap());
    let namespace = s.capabilities()["namespace_id"].clone();
    s.runner = fast;
    let req = request();
    let first = s.start(&req, "test-owner").unwrap();
    let id = first["job_id"].as_str().unwrap();
    let job = finish(&mut s, id);
    metaclaw_studio::filter_studio::contract::job(&job, Some(id)).unwrap();
    assert_eq!(job["status"], "completed");
    assert_eq!(job["execution"]["thread_joined"], true);
    assert_eq!(s.dispatch_count, 1);
    assert_eq!(s.start(&req, "test-owner").unwrap()["replayed"], true);
    assert_eq!(s.dispatch_count, 1);
    let mut changed = req.clone();
    changed["search"]["seed"] = json!(44);
    assert_eq!(s.start(&changed, "test-owner").unwrap_err().status, 409);
    assert_eq!(
        s.request(sv(&req["client_request_id"]), "test-owner")
            .unwrap()["job_id"],
        id
    );
    assert_eq!(
        s.request(sv(&req["client_request_id"]), "different-owner")
            .unwrap()["found"],
        false
    );
    assert_eq!(s.status(id, "different-owner").unwrap_err().status, 404);
    assert_eq!(
        s.list_jobs("test-owner").unwrap()["jobs"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(s.export_input(id, None, "yaml", "test-owner").is_ok());
    let (bytes, mime, filename) = s.export(id, None, "yaml", "test-owner").unwrap();
    assert!(mime.contains("yaml") && filename.ends_with(".yaml"));
    let export: Value = serde_yaml_ng::from_slice(&bytes).unwrap();
    assert_eq!(export["candidate"], job["result"]["best"]);
    let missing = s
        .request("ffffffffffffffffffffffffffffffff", "test-owner")
        .unwrap();
    assert_eq!(
        missing,
        json!({"schema":"metaclaw.filter-studio.request/1","namespace_id":namespace,"client_request_id":"ffffffffffffffffffffffffffffffff","found":false})
    );
    assert_eq!(
        s.export_input(id, Some("unknown"), "svg", "test-owner")
            .unwrap_err()
            .status,
        404
    );
    let config = s.config.clone();
    s.close_bounded(Duration::from_secs(1)).unwrap();
    drop(s);
    let mut reopened = Service::new(config).unwrap();
    assert_eq!(reopened.capabilities()["namespace_id"], namespace);
    let binding = reopened
        .request(sv(&req["client_request_id"]), "test-owner")
        .unwrap();
    metaclaw_studio::filter_studio::contract::binding(&binding).unwrap();
    assert!(metaclaw_studio::model::same_data(&binding["body"], &req));
    assert_eq!(reopened.start(&req, "test-owner").unwrap()["job_id"], id);
    assert_eq!(reopened.dispatch_count, 0);
    assert!(reopened.result(id, "test-owner").unwrap()["result"].is_object());
    cleanup(reopened, r);
}
fn sv(v: &Value) -> &str {
    v.as_str().unwrap()
}

#[test]
fn cancellation_positive_progress_join_and_fresh_restart() {
    let (mut s, r) = service();
    s.runner = cancellable;
    let req = request();
    let first = s.start(&req, "test-owner").unwrap();
    let id = sv(&first["job_id"]);
    let start = Instant::now();
    while s.status(id, "test-owner").unwrap()["progress"]["evaluations"]
        .as_u64()
        .unwrap_or(0)
        == 0
    {
        assert!(start.elapsed() < Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut other = req.clone();
    other["client_request_id"] = json!("11111111111111111111111111111111");
    assert_eq!(
        s.start(&other, "different-owner").unwrap_err().extra,
        json!({"owned":false})
    );
    assert_eq!(s.start(&req, "test-owner").unwrap()["replayed"], true);
    assert_eq!(s.stop(id, "different-owner").unwrap_err().status, 404);
    assert!(!s.active.as_ref().unwrap().stop.load(Ordering::SeqCst));
    assert_eq!(s.stop(id, "test-owner").unwrap()["stop_requested"], true);
    assert!(s.busy());
    let job = finish(&mut s, id);
    assert_eq!(job["status"], "stopped");
    assert!(!s.busy());
    assert!(
        !s.events(id, "test-owner", 0).unwrap()["events"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    s.runner = fast;
    let next = s.start(&other, "test-owner").unwrap();
    assert_eq!(finish(&mut s, sv(&next["job_id"]))["status"], "completed");
    assert_eq!(s.dispatch_count, 2);
    cleanup(s, r);
}

#[test]
fn exclusive_root_and_original_bounds_before_dispatch() {
    let (mut s, r) = service();
    assert!(Service::new(s.config.clone()).is_err());
    let mut req = request();
    req["search"]["generations"] = json!(2001);
    assert!(s.start(&req, "test-owner").is_err());
    req = request();
    req["search"]["population"] = json!(257);
    assert!(s.start(&req, "test-owner").is_err());
    req = request();
    req["search"]["max_seconds"] = json!(601);
    assert!(s.start(&req, "test-owner").is_err());
    req = request();
    req["spec"]["points"] = json!(2002);
    assert!(s.start(&req, "test-owner").is_err());
    req = request();
    req["unexpected"] = json!(true);
    assert!(s.start(&req, "test-owner").is_err());
    assert_eq!(s.dispatch_count, 0);
    assert!(
        s.list_jobs("test-owner").unwrap()["jobs"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    cleanup(s, r);
}

#[test]
fn storage_failure_still_stops_and_joins_owned_thread() {
    let (mut s, r) = service();
    s.runner = cancellable;
    let _ = s.start(&request(), "test-owner").unwrap();
    s.store.db.pragma_update(None, "query_only", true).unwrap();
    std::thread::sleep(Duration::from_millis(10));
    assert!(s.poll().is_err());
    assert!(s.busy());
    assert!(s.close_bounded(Duration::from_secs(2)).is_err());
    assert_eq!(s.close_receipt()["thread_joined"], true);
    assert!(!s.close_receipt()["controller_active"].as_bool().unwrap());
    drop(s);
    fs::remove_dir_all(r).unwrap();
}

#[test]
fn corrupted_saved_output_is_rejected_without_new_work() {
    let (mut s, r) = service();
    s.runner = fast;
    let first = s.start(&request(), "test-owner").unwrap();
    let id = sv(&first["job_id"]);
    finish(&mut s, id);
    s.store
        .db
        .execute(
            "UPDATE studio_jobs SET payload_yaml=? WHERE job_id=?",
            rusqlite::params![b"broken: [".as_slice(), id],
        )
        .unwrap();
    assert_eq!(s.status(id, "test-owner").unwrap_err().status, 503);
    assert_eq!(s.dispatch_count, 1);
    cleanup(s, r);
}

#[test]
fn old_v2_checkpoint_reopens_as_interrupted_without_worker() {
    let (mut s, r) = service();
    let req = request();
    let (spec, search) =
        filter::search::validate_search_inputs(&req["spec"], &req["search"]).unwrap();
    let v = json!({"schema":"metaclaw.filter-studio.saved-job/1","job_id":"abababababababab","owner":"old-owner","status":"running","spec":spec,"search":search,"progress":{},"best":null,"result":null,"error":null,"created_at":1000.,"finished_at":null});
    s.store.save(&v, None, None).unwrap();
    let row = s.status("abababababababab", "old-owner").unwrap();
    assert_eq!(row["status"], "stopped");
    assert!(sv(&row["error"]).contains("Runtime restarted"));
    assert_eq!(s.dispatch_count, 0);
    cleanup(s, r);
}

#[test]
fn corrupt_request_record_is_never_reported_absent_or_redispatched() {
    let (mut s, r) = service();
    s.runner = fast;
    let req = request();
    let first = s.start(&req, "test-owner").unwrap();
    finish(&mut s, sv(&first["job_id"]));
    s.store
        .db
        .execute(
            "UPDATE rust_filter_requests SET request_yaml=?",
            [vec![b'x'; MAX_REQUEST_BYTES + 1]],
        )
        .unwrap();
    assert_eq!(
        s.request(sv(&req["client_request_id"]), "test-owner")
            .unwrap_err()
            .status,
        503
    );
    assert!(s.start(&req, "test-owner").is_err());
    assert_eq!(s.dispatch_count, 1);
    cleanup(s, r);
}

#[test]
#[ignore = "requires FILTER_STORE_ORACLE directory from test_filter_service_store.py"]
fn original_store_consumer_fixture() {
    let out = PathBuf::from(std::env::var("FILTER_STORE_ORACLE").unwrap());
    assert!(out.is_absolute() && out.is_dir());
    let config = Config {
        root: out.join("v2"),
        source_binding: json!({"test":"original Python storage compatibility; synthetic circuit arrays"}),
    };
    let mut s = Service::new(config).unwrap();
    let old = s.status("1111111111111111", "test-owner").unwrap();
    assert_eq!(old["status"], "stopped");
    assert_eq!(s.dispatch_count, 0);
    s.runner = fast;
    let first = s.start(&request(), "test-owner").unwrap();
    let completed = finish(&mut s, sv(&first["job_id"]));
    fs::write(
        out.join("rust-status.json"),
        serde_json::to_vec_pretty(&completed).unwrap(),
    )
    .unwrap();
    assert_eq!(
        s.close_bounded(Duration::from_secs(1)).unwrap()["cleanup_verified"],
        true
    );
    drop(s);
    let mut legacy = Service::new(Config {
        root: out.join("v1"),
        source_binding: json!({"test":"v1 transactional migration"}),
    })
    .unwrap();
    assert_eq!(
        legacy.status("1111111111111111", "test-owner").unwrap()["status"],
        "stopped"
    );
    assert_eq!(
        legacy
            .store
            .db
            .query_row("SELECT count(*) FROM studio_jobs_legacy_v1", [], |r| r
                .get::<_, i64>(0))
            .unwrap(),
        1
    );
    legacy.close_bounded(Duration::from_secs(1)).unwrap();
}
