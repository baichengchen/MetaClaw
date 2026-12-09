//! Replays retained scalar values only. No evaluator, GPU, AEDT or worker is
//! launched. The fixture is the retained installed-lens10/result.yaml; only test
//! ownership identities are changed before writing compatibility artifacts.
use metaclaw_contracts::ErrorCode;
use metaclaw_runtime::lens_jobs::LensJobs;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const C: &str = "cccccccccccccccccccccccccccccccc";

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/lens-archive-fixtures")
            .join(format!(
                "{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&p).unwrap();
        Self(p.canonicalize().unwrap())
    }
    fn sessions(&self) -> PathBuf {
        self.0.join("sessions")
    }
    fn lens(&self, session: &str) -> PathBuf {
        self.sessions()
            .join(format!("session-{session}"))
            .join("jobs/lens")
    }
    fn manager(&self) -> LensJobs {
        fs::create_dir_all(self.sessions()).unwrap();
        LensJobs::new_with_worker(
            self.lens(C),
            Some(self.sessions()),
            json!({"current_fixture_build":3}),
            PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-lens-worker")),
        )
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/lens-archive-fixtures")
                .canonicalize()
                .unwrap();
            assert!(self.0.canonicalize().unwrap().starts_with(base));
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
fn save(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}
fn saved(base: &Path, id: &str, key: &str) -> Value {
    let dir = base.join(id);
    fs::create_dir_all(&dir).unwrap();
    let mut result: Value =
        serde_yaml_ng::from_str(include_str!("fixtures/lens_saved_result.yaml")).unwrap();
    result["run_id"] = json!(id);
    result["candidate_id"] = json!(format!("{id}-design"));
    result["candidate"]["id"] = result["candidate_id"].clone();
    result["runtime"] = json!({"dispatch_counter":1,"source_binding":{"retained_fixture_build":1},"fresh_solve":true});
    metaclaw_lens::outputs::save(&dir.join("outputs"), &mut result).unwrap();
    let request = json!({"scene":result["scene"],"action":"evaluate","solver":"analytical","search_mode":"ado","client_request_id":key});
    let mut input = request.clone();
    input["schema"] = json!("metaclaw.lens-job/1");
    input["run_id"] = json!(id);
    input["dispatch_counter"] = json!(1);
    input["source_binding"] = result["runtime"]["source_binding"].clone();
    input["accepted_unix_ms"] = json!(1791882000000u64);
    save(&dir.join("input.json"), &input);
    save(
        &dir.join("status.json"),
        &json!({"schema":"metaclaw.lens-job/1","run_id":id,
        "dispatch_counter":1,"source_binding":input["source_binding"],"state":"succeeded",
        "process_reaped":true,"outputs_verified":true,"accepted_unix_ms":input["accepted_unix_ms"]}),
    );
    request
}

#[test]
fn installed_sessions_reopen_list_input_and_exact_key_replay_without_dispatch() {
    let f = Fixture::new();
    let a = saved(&f.lens(A), A, A);
    let b = saved(&f.lens(B), B, B);
    let mut m = f.manager();
    let list = m.list().unwrap();
    assert_eq!(list["jobs"].as_array().unwrap().len(), 2);
    assert_eq!(list["dispatch_counter"], 0);
    for (id, request) in [(A, a), (B, b)] {
        assert_eq!(m.input(id).unwrap()["scene"], request["scene"]);
        let result = m.reopen(id).unwrap();
        assert_eq!(result["run_id"], id);
        assert_eq!(
            result["runtime"]["source_binding"],
            json!({"retained_fixture_build":1})
        );
        for name in metaclaw_contracts::hemisphere::ARTIFACTS {
            assert!(!m.artifact(id, name).unwrap().is_empty());
        }
        assert_eq!(m.dispatch(request.clone()).unwrap()["run_id"], id);
        let mut changed = request;
        changed["scene"]["revision"] = json!(2);
        assert!(
            m.dispatch(changed)
                .unwrap_err()
                .message
                .contains("different complete request")
        );
    }
    assert_eq!(m.list().unwrap()["dispatch_counter"], 0);
    assert!(
        m.close().unwrap()["owned_processes_reaped"]
            .as_bool()
            .unwrap()
    );
    assert!(!f.lens(C).join(A).exists());
}

#[test]
fn current_session_is_listed_once_when_it_is_also_under_archive() {
    let f = Fixture::new();
    let request = saved(&f.lens(C), A, A);
    let mut m = f.manager();
    assert_eq!(m.list().unwrap()["jobs"].as_array().unwrap().len(), 1);
    assert_eq!(m.dispatch(request).unwrap()["run_id"], A);
    assert_eq!(m.list().unwrap()["dispatch_counter"], 1);
    m.close().unwrap();
}

#[test]
fn flat_archive_remains_compatible_and_foreign_nested_layout_is_not_walked() {
    let f = Fixture::new();
    let request = saved(&f.sessions(), A, A);
    saved(&f.sessions().join("other/arbitrary/jobs/lens"), B, B);
    let mut m = f.manager();
    assert_eq!(m.list().unwrap()["jobs"].as_array().unwrap().len(), 1);
    assert_eq!(m.dispatch(request).unwrap()["run_id"], A);
    assert!(m.reopen(B).is_err());
    for id in ["../other", "session-a/../../", "", "a"] {
        assert!(m.status(id).is_err());
    }
    assert_eq!(m.list().unwrap()["dispatch_counter"], 0);
    m.close().unwrap();
}

#[test]
fn duplicate_run_or_request_identity_and_stale_source_binding_fail_closed() {
    let f = Fixture::new();
    let request = saved(&f.lens(A), A, A);
    saved(&f.lens(B), A, A);
    let mut m = f.manager();
    assert_eq!(m.list().unwrap_err().code, ErrorCode::UnknownCompletion);
    assert_eq!(m.reopen(A).unwrap_err().code, ErrorCode::UnknownCompletion);
    assert!(m.dispatch(request.clone()).is_err());
    let duplicate = f.lens(B).join(A);
    assert!(duplicate.canonicalize().unwrap().starts_with(&f.0));
    fs::remove_dir_all(duplicate).unwrap();
    saved(&f.lens(B), B, A);
    assert_eq!(
        m.dispatch(request).unwrap_err().code,
        ErrorCode::UnknownCompletion
    );
    let input_path = f.lens(A).join(A).join("input.json");
    let mut input: Value = serde_json::from_slice(&fs::read(&input_path).unwrap()).unwrap();
    input["source_binding"] = json!({"wrong":true});
    save(&input_path, &input);
    assert!(m.list().is_err());
    assert!(m.reopen(A).is_err());
    m.close().unwrap();
}

#[cfg(windows)]
#[test]
fn session_jobs_lens_and_leaf_junctions_are_rejected_without_touching_target() {
    let f = Fixture::new();
    let request = saved(&f.0.join("outside"), A, A);
    let mut m = f.manager();
    for (link, target) in [
        (
            f.sessions().join(format!("session-{A}")),
            f.0.join("outside"),
        ),
        (
            f.sessions().join(format!("session-{A}/jobs")),
            f.0.join("outside"),
        ),
        (f.lens(A), f.0.join("outside")),
        (f.lens(A).join(A), f.0.join("outside").join(A)),
    ] {
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        let creation = std::process::Command::new("cmd.exe")
            .args(["/c", "mklink", "/J"])
            .arg(&link)
            .arg(&target)
            .output()
            .unwrap();
        assert!(
            creation.status.success(),
            "junction fixture creation failed: {creation:?}"
        );
        assert!(m.list().unwrap_err().message.contains("reparse"));
        assert!(m.status(A).is_err());
        assert!(m.dispatch(request.clone()).is_err());
        fs::remove_dir(&link).unwrap();
        assert!(
            f.0.join("outside")
                .join(A)
                .join("outputs/result.yaml")
                .is_file()
        );
    }
    assert_eq!(m.list().unwrap()["dispatch_counter"], 0);
    m.close().unwrap();
}

#[test]
#[ignore = "explicit retained installed archive readback; no evaluator launch"]
fn retained_installed_session_readback_without_dispatch() {
    let archive = PathBuf::from(std::env::var("METACLAW_LENS_ARCHIVE_READONLY_ROOT").unwrap());
    let id = std::env::var("METACLAW_LENS_ARCHIVE_READONLY_ID").unwrap();
    let f = Fixture::new();
    let mut m = LensJobs::new_with_worker(
        f.0.join("active"),
        Some(archive),
        json!({"archive_readback_only":true}),
        PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-lens-worker")),
    )
    .unwrap();
    let before = m.list().unwrap();
    assert_eq!(before["dispatch_counter"], 0);
    let input = m.input(&id).unwrap();
    assert!(
        input["client_request_id"].is_string(),
        "Replay requires the actual retained key"
    );
    let result = m.reopen(&id).unwrap();
    assert_eq!(result["run_id"], id);
    let mut sizes = serde_json::Map::new();
    for name in metaclaw_contracts::hemisphere::ARTIFACTS {
        sizes.insert(name.to_owned(), json!(m.artifact(&id, name).unwrap().len()));
    }
    let request = json!({"scene":input["scene"],"action":input["action"],"solver":input["solver"],"search_mode":input["search_mode"],"client_request_id":input["client_request_id"]});
    assert_eq!(m.dispatch(request).unwrap()["run_id"], id);
    assert_eq!(m.list().unwrap()["dispatch_counter"], 0);
    let close = m.close().unwrap();
    println!(
        "ARCHIVE_READBACK={}",
        json!({"run_id":id,"before_count":before["jobs"].as_array().unwrap().len(),"artifacts_bytes":sizes,"exact_key_replay":true,"fresh_dispatches":0,"close":close})
    );
}
