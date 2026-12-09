use super::*;

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("metaclaw-evaluation-requests-{}", id().unwrap()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn session(&self, n: &str) -> PathBuf {
        let path = self
            .0
            .join(format!("session-{}", n.repeat(32)))
            .join("jobs");
        fs::create_dir_all(&path).unwrap();
        path
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn request() -> Value {
    json!({"scene":{"id":"original"},"candidate":{"id":"initial"},"solver":"harp_v1","settings":{"harp_mode":"direct"}})
}
const ORIGIN: &str = "https://metahz.ai";
const PROFILE: &str = "general-profile-test";

#[test]
fn public_job_fields_survive_live_reads_archive_reopen_and_keyed_replay() {
    use super::super::{tests::lifecycle_fixture, write};

    let f = Fixture::new();
    let jobs = f.session("1");
    let mut state = lifecycle_fixture(jobs.clone());
    state.archive_root = Some(f.0.clone());
    let (mut job, mut delivery, mut result) = crate::scene_feature_routes::tests::plane_job();
    let mut request = json!({"scene":job["scene"],"candidate":job["requested_candidate"],
        "solver":job["solver"],"settings":job["settings"]});
    let key = "c".repeat(32);
    let store = Store::new(&jobs, Some(&f.0)).unwrap();
    let (record, _) = store.reserve(&key, ORIGIN, state.profile(), &request).unwrap();
    let id = &record.job_id;
    job["id"] = json!(id);
    delivery["native_run_id"] = json!(id);
    result["native_run_id"] = json!(id);
    let output = jobs.join("outputs").join(id);
    fs::create_dir_all(&output).unwrap();
    write(&output.join("DELIVERY.json"), &delivery).unwrap();
    write(&output.join("RESULT.json"), &result).unwrap();
    let verified = crate::scene_feature_routes::verify(&output, &job, &delivery).unwrap();
    job["candidates"] = json!([{"candidate":job["requested_candidate"],"result":verified,
        "score":{"value":0.0,"kind":"single_evaluation_no_optimization"}}]);
    // A Release Z wave job has result resources but no job aggregates or progress events.
    state.jobs.insert(id.clone(), job.clone());
    state.save(id).unwrap();
    let saved_job = jobs.join(format!("{id}.json"));
    let original = fs::read(&saved_job).unwrap();
    let path = format!("{API}/jobs/{id}");
    let live = state.api(&path, false, Value::Null).unwrap();
    assert_eq!(live.get("error"), Some(&Value::Null));
    assert_eq!(live["progress"], json!({}));
    assert_eq!(live["resources"], json!({}));
    assert_eq!(live["candidates"], job["candidates"]);
    drop(state);

    let mut next = lifecycle_fixture(f.session("2"));
    next.archive_root = Some(f.0.clone());
    assert_eq!(next.api(&path, false, Value::Null).unwrap(), live);
    let recovered = next.evaluation_request_api(
        &format!("{API}/evaluation-requests/{key}"), false, Value::Null, ORIGIN,
    ).unwrap();
    let mut expected = live;
    expected["client_request_id"] = json!(key);
    assert_eq!(recovered["job"], expected);
    request["client_request_id"] = json!(key);
    expected["replayed"] = json!(true);
    assert_eq!(next.evaluation_request_api(
        &format!("{API}/evaluations"), true, request, ORIGIN,
    ).unwrap(), expected);
    assert_eq!(fs::read(saved_job).unwrap(), original);
}

#[test]
fn public_job_fields_preserve_reported_progress_resources_and_failure_events() {
    let event = json!({"event":"failed","reason":"worker refused","gpu_cleanup_verified":true});
    let job = json!({"status":"failed","error":event,"progress":{"steps":16},"resources":{"seconds":2}});
    assert_eq!(State::status_reply(job.clone()), job);
    let openapi: Value = serde_yaml_ng::from_str(include_str!(
        "../../../../../demos/metaRayBan_antenna/site/public/api-reference/openapi.yaml"
    )).unwrap();
    let error_types = openapi["components"]["schemas"]["Job"]["properties"]["error"]["type"]
        .as_array().unwrap();
    for variant in ["null", "string", "object"] {
        assert!(error_types.contains(&json!(variant)), "missing Job.error type {variant}");
    }
}

#[test]
fn exact_replay_survives_completed_failed_and_cancelled_work_without_new_owner() {
    let f = Fixture::new();
    let store = Store::new(&f.0, None).unwrap();
    let key = "a".repeat(32);
    assert!(store.lookup(&key, ORIGIN, PROFILE).unwrap().is_none());
    let (first, fresh) = store.reserve(&key, ORIGIN, PROFILE, &request()).unwrap();
    assert!(fresh);
    for state in [
        "queued",
        "running",
        "succeeded",
        "failed",
        "cancelled",
        "interrupted",
    ] {
        // The journal is independent of mutable job status: none can create a new reservation.
        fs::write(
            f.0.join(format!("{}.json", first.job_id)),
            serde_json::to_vec(&json!({"status":state})).unwrap(),
        )
        .unwrap();
        let (again, fresh) = store.reserve(&key, ORIGIN, PROFILE, &request()).unwrap();
        assert!(!fresh);
        assert_eq!(again.job_id, first.job_id);
        assert_eq!(again.request, request());
    }
    let mut changed = request();
    changed["settings"]["harp_mode"] = json!("hybrid");
    assert!(store.reserve(&key, ORIGIN, PROFILE, &changed).is_err());
}

#[test]
fn shared_installed_journal_survives_restart_and_two_session_owners() {
    let f = Fixture::new();
    let a = f.session("1");
    let b = f.session("2");
    let first = Store::new(&a, Some(&f.0)).unwrap();
    let second = Store::new(&b, Some(&f.0)).unwrap();
    let key = "b".repeat(32);
    let (one, fresh) = first.reserve(&key, ORIGIN, PROFILE, &request()).unwrap();
    assert!(fresh);
    drop(first);
    let (two, fresh) = second.reserve(&key, ORIGIN, PROFILE, &request()).unwrap();
    assert!(!fresh);
    assert_eq!(one.job_id, two.job_id);
    assert_eq!(second.job_root(&two).unwrap(), fs::canonicalize(a).unwrap());
    assert!(
        second
            .lookup(&key, "https://different.test", PROFILE)
            .is_err()
    );
    assert!(second.lookup(&key, ORIGIN, "another-profile").is_err());
}

#[test]
fn incomplete_or_corrupt_reservations_never_become_not_found_or_new_dispatch() {
    let f = Fixture::new();
    let s = Store::new(&f.0, None).unwrap();
    let key = "c".repeat(32);
    let (r, _) = s.reserve(&key, ORIGIN, PROFILE, &request()).unwrap();
    assert!(!f.0.join(format!("{}.json", r.job_id)).exists());
    assert!(s.lookup(&key, ORIGIN, PROFILE).unwrap().is_some());
    assert!(!s.reserve(&key, ORIGIN, PROFILE, &request()).unwrap().1);
    fs::write(s.path(&key).unwrap(), b"{\"schema\":").unwrap();
    assert!(s.lookup(&key, ORIGIN, PROFILE).is_err());
    assert!(s.reserve(&key, ORIGIN, PROFILE, &request()).is_err());
    assert_eq!(fs::read(s.path(&key).unwrap()).unwrap(), b"{\"schema\":");
}

#[test]
fn rejects_invalid_input_paths_and_out_of_archive_sessions() {
    let f = Fixture::new();
    let s = Store::new(&f.0, None).unwrap();
    for key in ["../escape", "", &"A".repeat(32), &"z".repeat(32)] {
        assert!(s.lookup(key, ORIGIN, PROFILE).is_err());
    }
    assert!(Store::new(&f.0, Some(&f.0)).is_err());
    let nested = f.0.join("wrong").join("jobs");
    fs::create_dir_all(&nested).unwrap();
    assert!(Store::new(&nested, Some(&f.0)).is_err());
    let key = "d".repeat(32);
    let (mut r, _) = s.reserve(&key, ORIGIN, PROFILE, &request()).unwrap();
    r.session = "../foreign".into();
    fs::write(s.path(&key).unwrap(), serde_json::to_vec(&r).unwrap()).unwrap();
    assert!(s.lookup(&key, ORIGIN, PROFILE).is_err());
    assert!(
        s.reserve(&"e".repeat(32), ORIGIN, PROFILE, &json!({"scene":{}}))
            .is_err()
    );
}

#[test]
fn concurrent_same_id_claims_never_create_two_native_owners() {
    let f = Fixture::new();
    let a = f.session("3");
    let b = f.session("4");
    let base = f.0.clone();
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let threads: Vec<_> = [a, b]
        .into_iter()
        .map(|root| {
            let barrier = barrier.clone();
            let base = base.clone();
            std::thread::spawn(move || {
                let s = Store::new(&root, Some(&base)).unwrap();
                barrier.wait();
                s.reserve(&"f".repeat(32), ORIGIN, PROFILE, &request())
            })
        })
        .collect();
    let answers: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert_eq!(
        answers
            .iter()
            .filter(|r| r.as_ref().is_ok_and(|(_, fresh)| *fresh))
            .count(),
        1
    );
    // A reader racing the initial durable write may conservatively receive unknown;
    // it must never become a second fresh reservation.
    let owners: Vec<_> = answers
        .iter()
        .filter_map(|r| r.as_ref().ok().map(|(r, _)| &r.job_id))
        .collect();
    assert!(owners.iter().all(|owner| *owner == owners[0]));
}
