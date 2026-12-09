//! Process stubs exercise host admission and cleanup without a numerical solve.
use super::*;
use std::process::Command;

pub(crate) struct Fixture {
    pub(crate) root: PathBuf,
    worker: PathBuf,
}
impl Fixture {
    pub(crate) fn new() -> Self {
        let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/board-kit-harp/layout-host-tests");
        fs::create_dir_all(&parent).unwrap();
        let root = parent.join(storage::id().unwrap());
        fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let source = root.join("stub.rs");
        let worker = root.join(if cfg!(windows) { "stub.exe" } else { "stub" });
        fs::write(&source, STUB).unwrap();
        let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let output = Command::new(compiler)
            .args(["--edition=2021", "--crate-name", "layout_host_stub"])
            .arg(&source)
            .arg("-o")
            .arg(&worker)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "stub compilation: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let fixture = Self { root, worker };
        fixture.capabilities(json!({
            "schema":"metaclaw.layout-em-worker-capabilities/1",
            "request_schema":"metaclaw.layout-em-request/1","protocol_version":1,
            "input_schemas":["metahz.layout-em-input/1","metahz.layout-em-input/2"],
            "physical_qualified":false,"leaf_worker":true,"external_engines":false,
            "gpu":true,"analysis_kinds":["layout_scattering"]
        }));
        fixture
    }
    pub(crate) fn config(&self) -> Config {
        Config {
            root: self.root.join("state"),
            worker_executable: self.worker.clone(),
            max_wall_seconds: 604800,
            max_artifact_bytes: 128 << 20,
        }
    }
    fn capabilities(&self, value: Value) {
        fs::write(
            self.root.join("capabilities.json"),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
    }
    pub(crate) fn sleep(&self) {
        fs::write(self.root.join("sleep"), b"bounded by host").unwrap();
    }
    pub(crate) fn wake(&self) {
        let _ = fs::remove_file(self.root.join("sleep"));
    }
    /// Advertise the given input schemas in the stub's capability reply.
    pub(crate) fn schemas(&self, schemas: &[&str]) {
        let mut caps: Value =
            serde_json::from_slice(&fs::read(self.root.join("capabilities.json")).unwrap())
                .unwrap();
        caps["input_schemas"] = json!(schemas);
        self.capabilities(caps);
    }
    /// A file the stub writes beside result.json before publishing it.
    pub(crate) fn extra(&self, name: &str, bytes: &[u8]) {
        fs::create_dir_all(self.root.join("extra")).unwrap();
        fs::write(self.root.join("extra").join(name), bytes).unwrap();
    }
    pub(crate) fn extra_directory(&self, name: &str) {
        fs::create_dir_all(self.root.join("extra").join(name)).unwrap();
    }
    pub(crate) fn clear_extra(&self) {
        let _ = fs::remove_dir_all(self.root.join("extra"));
    }
    /// Write the stub's result with an explicit dataset (source_input bound).
    pub(crate) fn result_dataset(&self, request: &Value, mut dataset: Value) {
        dataset["source_input"] = request["input"].clone();
        fs::write(
            self.root.join("result.json"),
            serde_json::to_vec(&json!({
                "schema":"metaclaw.layout-em-result/1","status":"completed",
                "physical_qualified":false,"installed_runtime_admitted":false,
                "dataset":dataset
            }))
            .unwrap(),
        )
        .unwrap();
    }
    fn result(&self, request: &Value, gpu: bool) {
        let resources = if gpu {
            json!({"device_ordinal":0,"device_name":"Stub CUDA device",
            "device_memory_total_bytes":8589934592u64,
            "device_runs":[{"device_ordinal":0,"device_name":"Stub CUDA device",
                "frequency_group_index":0,"discretization":"base","excitation":"P1"}]})
        } else {
            json!({})
        };
        fs::write(
            self.root.join("result.json"),
            serde_json::to_vec(&json!({
                "schema":"metaclaw.layout-em-result/1","status":"completed",
                "physical_qualified":false,"installed_runtime_admitted":false,
                "dataset":{"schema":"metahz.layout-em-dataset/2","source_input":request["input"],
                    "resources":resources,"retained_details":"x".repeat(200_000)}
            }))
            .unwrap(),
        )
        .unwrap();
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/board-kit-harp/layout-host-tests")
                .canonicalize()
                .unwrap();
            let root = self.root.canonicalize().unwrap();
            assert_eq!(root.parent(), Some(parent.as_path()));
            fs::remove_dir_all(root).unwrap();
        }
    }
}
const STUB: &str = r#"
use std::{env,fs,path::PathBuf,thread,time::Duration};
fn main() {
    let a:Vec<_>=env::args().skip(1).collect();
    let root=env::current_dir().unwrap().parent().unwrap().to_path_buf();
    if a[0]=="--capabilities" { fs::copy(root.join("capabilities.json"),&a[1]).unwrap(); return; }
    fs::write(root.join("pid"),std::process::id().to_string()).unwrap();
    let out=PathBuf::from(&a[1]); fs::create_dir(&out).unwrap();
    fs::copy(&a[0],out.join("input.json")).unwrap();
    while root.join("sleep").exists() {thread::sleep(Duration::from_millis(10));}
    if let Ok(entries)=fs::read_dir(root.join("extra")) {
        for entry in entries {
            let path=entry.unwrap().path();
            if path.is_dir() { fs::create_dir(out.join(path.file_name().unwrap())).unwrap(); }
            else { fs::copy(&path,out.join(path.file_name().unwrap())).unwrap(); }
        }
    }
    fs::copy(root.join("result.json"),out.join("result.json")).unwrap();
}
"#;

pub(crate) fn request(wall: f64) -> Value {
    json!({"schema":"metaclaw.layout-em-request/1","input":{
        "schema":"metahz.layout-em-input/2","settings":{"max_wall_s":wall,"device":"cuda:0"}}})
}
pub(crate) fn stack_request(wall: f64) -> Value {
    let mut value = request(wall);
    value["input"]["schema"] = json!("metahz.layout-em-input/4");
    value
}
/// A liveness check for an owned stub. On Windows the handle stays bound to
/// that child even after it exits and its PID can be reused.
pub(crate) struct StubProcess {
    #[cfg(windows)]
    handle: std::os::windows::io::OwnedHandle,
    #[cfg(not(windows))]
    pid: u32,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> std::os::windows::io::RawHandle;
    fn WaitForSingleObject(handle: std::os::windows::io::RawHandle, milliseconds: u32) -> u32;
}

impl StubProcess {
    pub(crate) fn open(pid: u32) -> Self {
        #[cfg(windows)]
        {
            use std::os::windows::io::{FromRawHandle, OwnedHandle};
            const SYNCHRONIZE: u32 = 0x0010_0000;
            // SAFETY: OpenProcess takes scalar arguments and returns a handle or null.
            let handle = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) };
            assert!(
                !handle.is_null(),
                "could not open layout stub {pid}: {}",
                std::io::Error::last_os_error()
            );
            // SAFETY: The handle was opened above and ownership transfers here.
            let handle = unsafe { OwnedHandle::from_raw_handle(handle) };
            Self { handle }
        }
        #[cfg(not(windows))]
        {
            Self { pid }
        }
    }

    pub(crate) fn is_alive(&self) -> bool {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            const WAIT_OBJECT_0: u32 = 0;
            const WAIT_TIMEOUT: u32 = 258;
            // SAFETY: The handle remains valid for the call and has SYNCHRONIZE access.
            match unsafe { WaitForSingleObject(self.handle.as_raw_handle(), 0) } {
                WAIT_OBJECT_0 => false,
                WAIT_TIMEOUT => true,
                status => panic!(
                    "could not observe the layout stub (wait status {status}): {}",
                    std::io::Error::last_os_error()
                ),
            }
        }
        #[cfg(not(windows))]
        {
            Command::new("kill")
                .args(["-0", &self.pid.to_string()])
                .status()
                .is_ok_and(|status| status.success())
        }
    }
}

fn submit(service: &mut Service, id: &str, request: Value) -> Result<Value> {
    service.request(
        "jobs",
        true,
        Some(json!({"client_request_id":id,"request":request})),
    )
}
fn settle(service: &mut Service, id: &str) -> Value {
    let started = Instant::now();
    loop {
        let result = service.request(&format!("jobs/{id}"), false, None).unwrap();
        if result["status"] != "running" {
            return result;
        }
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "layout fixture did not settle: {result}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn gpu_build_is_admitted_only_for_layout_and_is_not_a_device_fact() {
    let fixture = Fixture::new();
    let mut layout = Service::open_layout_em(fixture.config()).unwrap();
    assert_eq!(layout.capabilities()["ready"], true);
    assert_eq!(layout.capabilities()["worker"]["gpu"], true);
    assert_eq!(layout.capabilities()["gpu"], false);
    layout.close().unwrap();
    drop(layout);
    let mut caps: Value =
        serde_json::from_slice(&fs::read(fixture.root.join("capabilities.json")).unwrap()).unwrap();
    caps["schema"] = json!("metaclaw.circuit-worker-capabilities/1");
    caps["request_schema"] = json!("metaclaw.circuit-request/1");
    caps["protocol_version"] = json!(2);
    fixture.capabilities(caps);
    let mut config = fixture.config();
    config.root = fixture.root.join("circuit");
    config.max_wall_seconds = 1800;
    let circuit = Service::open(config).unwrap();
    assert_eq!(circuit.capabilities()["ready"], false);
    assert!(
        circuit.capabilities()["reason"]
            .as_str()
            .unwrap()
            .contains("protocol/version")
    );
}

#[test]
fn schema_wall_limits_bound_admission_and_the_owned_kill_timer() {
    let fixture = Fixture::new();
    fixture.sleep();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    assert_eq!(
        service.capabilities()["maximum_wall_seconds_by_input_schema"]["metahz.layout-em-input/1"],
        3600
    );
    assert_eq!(
        service.capabilities()["maximum_wall_seconds_by_input_schema"]["metahz.layout-em-input/2"],
        604800
    );
    assert!(
        submit(&mut service, "over", request(604801.))
            .unwrap_err()
            .contains("wall limit")
    );
    let accepted = submit(&mut service, "long", request(604800.)).unwrap();
    let id = accepted["id"].as_str().unwrap();
    assert_eq!(
        service.active.as_ref().unwrap().wall_limit,
        Duration::from_secs(604800)
    );
    service.active.as_mut().unwrap().started = Instant::now() - Duration::from_secs(1801);
    service.tick().unwrap();
    assert!(service.busy());
    service.active.as_mut().unwrap().started = Instant::now() - Duration::from_secs(604801);
    service.tick().unwrap();
    let row = service.request(&format!("jobs/{id}"), false, None).unwrap();
    assert_eq!(row["status"], "timed_out");
    assert_eq!(row["cleanup_verified"], true);
    assert!(!service.busy());
    let short = submit(&mut service, "short", request(1.)).unwrap();
    service.active.as_mut().unwrap().started = Instant::now() - Duration::from_secs(2);
    service.tick().unwrap();
    assert_eq!(
        service
            .request(
                &format!("jobs/{}", short["id"].as_str().unwrap()),
                false,
                None
            )
            .unwrap()["status"],
        "timed_out"
    );
    let mut legacy = request(3601.);
    legacy["input"]["schema"] = json!("metahz.layout-em-input/1");
    assert!(submit(&mut service, "legacy-over", legacy).is_err());
}

#[test]
fn board_roundtrip_accepts_four_mib_and_reports_only_verified_device_evidence() {
    let fixture = Fixture::new();
    let mut input = request(28800.);
    input["input"]["fixture_padding"] = json!("");
    let bytes = serde_json::to_vec(&input).unwrap().len();
    input["input"]["fixture_padding"] = json!("x".repeat(INPUT_MAX as usize - bytes));
    assert_eq!(
        serde_json::to_vec(&input).unwrap().len(),
        INPUT_MAX as usize
    );
    fixture.result(&input, true);
    let config = fixture.config();
    let mut service = Service::open_layout_em(config.clone()).unwrap();
    let row = submit(&mut service, "four-mib", input.clone()).unwrap();
    let id = row["id"].as_str().unwrap();
    assert_eq!(settle(&mut service, id)["status"], "completed");
    assert_eq!(
        service
            .request(&format!("jobs/{id}/input"), false, None)
            .unwrap(),
        input
    );
    let result = service
        .request(&format!("jobs/{id}/result"), false, None)
        .unwrap();
    assert!(serde_json::to_vec(&result).unwrap().len() > INPUT_MAX as usize);
    assert_eq!(service.capabilities()["maximum_result_bytes"], 16 << 20);
    assert_eq!(result["dataset"]["source_input"], input["input"]);
    assert_eq!(service.capabilities()["gpu"], true);
    assert_eq!(
        service.capabilities()["observed_devices"][0]["device"],
        "cuda:0"
    );
    assert_eq!(
        service.capabilities()["observed_devices"][0]["source"],
        "completed_job_resources"
    );
    let mut too_big = input.clone();
    too_big["input"]["fixture_padding"] = json!("x".repeat(INPUT_MAX as usize));
    assert!(
        submit(&mut service, "oversize", too_big)
            .unwrap_err()
            .contains("4MiB")
    );
    service.close().unwrap();
    drop(service);
    let reopened = Service::open_layout_em(config).unwrap();
    assert_eq!(reopened.capabilities()["gpu"], true);
    let path = fixture
        .root
        .join("state/jobs")
        .join(id)
        .join("process/output/result.json");
    fs::write(path, b"{}").unwrap();
    assert_eq!(reopened.capabilities()["gpu"], false);
}

#[test]
fn host_schema_policy_works_without_numeric_worker_limits_and_preserves_operator_bound() {
    let fixture = Fixture::new();
    let mut caps: Value =
        serde_json::from_slice(&fs::read(fixture.root.join("capabilities.json")).unwrap()).unwrap();
    // Current HARP advertises schemas only. Even a future untrusted numeric
    // extension cannot override the host's explicitly pinned policy table.
    caps["input_limits"] = json!({"metahz.layout-em-input/2":{"maximum_wall_seconds":1}});
    fixture.capabilities(caps);
    let service = Service::open_layout_em(fixture.config()).unwrap();
    assert_eq!(
        service.request_wall_limit(&request(604800.)).unwrap(),
        Duration::from_secs(604800)
    );
    assert_eq!(
        service.capabilities()["wall_limit_source"],
        "host_configuration"
    );
    let mut legacy = request(3600.);
    legacy["input"]["schema"] = json!("metahz.layout-em-input/1");
    assert_eq!(
        service.request_wall_limit(&legacy).unwrap(),
        Duration::from_secs(3600)
    );
    drop(service);
    let mut config = fixture.config();
    config.max_wall_seconds = 900;
    let service = Service::open_layout_em(config).unwrap();
    assert!(service.request_wall_limit(&legacy).is_err());
    assert_eq!(
        service.capabilities()["maximum_wall_seconds_by_input_schema"]["metahz.layout-em-input/1"],
        900
    );
    assert_eq!(
        service.capabilities()["maximum_wall_seconds_by_input_schema"]["metahz.layout-em-input/2"],
        900
    );
    assert_eq!(
        service.request_wall_limit(&request(900.)).unwrap(),
        Duration::from_secs(900)
    );
}

#[test]
fn layout_admission_rejects_unadvertised_unknown_and_invalid_schema_budgets() {
    let fixture = Fixture::new();
    let mut caps: Value =
        serde_json::from_slice(&fs::read(fixture.root.join("capabilities.json")).unwrap()).unwrap();
    caps["input_schemas"] = json!(["metahz.layout-em-input/1", "metahz.layout-em-input/3"]);
    fixture.capabilities(caps.clone());
    let service = Service::open_layout_em(fixture.config()).unwrap();
    assert!(service.request_wall_limit(&request(1.)).is_err());
    let mut unknown = request(1.);
    unknown["input"]["schema"] = json!("metahz.layout-em-input/3");
    assert!(service.request_wall_limit(&unknown).is_err());
    assert!(
        service.capabilities()["maximum_wall_seconds_by_input_schema"]
            .get("metahz.layout-em-input/3")
            .is_none()
    );
    for wall in [
        Value::Null,
        json!(0),
        json!(-1),
        json!(3600.01),
        json!("3600"),
    ] {
        let mut invalid = request(1.);
        invalid["input"]["schema"] = json!("metahz.layout-em-input/1");
        invalid["input"]["settings"]["max_wall_s"] = wall;
        assert!(service.request_wall_limit(&invalid).is_err());
    }
    drop(service);
    caps["input_schemas"] = Value::Null;
    fixture.capabilities(caps);
    let service = Service::open_layout_em(fixture.config()).unwrap();
    assert_eq!(
        service.capabilities()["maximum_wall_seconds_by_input_schema"],
        json!({})
    );
    assert!(service.request_wall_limit(&request(1.)).is_err());
    drop(service);
    for bound in [0, 604801, u64::MAX] {
        let mut config = fixture.config();
        config.max_wall_seconds = bound;
        assert!(Service::open_layout_em(config).is_err());
    }
}

#[test]
fn gpu_device_fact_requires_matching_completed_job_resources() {
    let fixture = Fixture::new();
    let input = request(3600.);
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    let incomplete = [
        json!({}),
        json!({"device_ordinal":0,"device_name":"Stub CUDA device",
            "device_memory_total_bytes":8589934592u64,"device_runs":[]}),
        json!({"device_ordinal":0,"device_name":"Stub CUDA device",
            "device_memory_total_bytes":8589934592u64,
            "device_runs":[{"device_ordinal":1,"device_name":"Stub CUDA device"}]}),
        json!({"device_ordinal":0,"device_name":"Stub CUDA device",
            "device_memory_total_bytes":8589934592u64,
            "device_runs":[{"device_ordinal":0,"device_name":"Different device"}]}),
    ];
    for (index, resources) in incomplete.into_iter().enumerate() {
        fixture.result(&input, false);
        let path = fixture.root.join("result.json");
        let mut result: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        result["dataset"]["resources"] = resources;
        fs::write(path, serde_json::to_vec(&result).unwrap()).unwrap();
        let row = submit(&mut service, &format!("no-fact-{index}"), input.clone()).unwrap();
        assert_eq!(
            settle(&mut service, row["id"].as_str().unwrap())["status"],
            "completed"
        );
        assert_eq!(service.capabilities()["gpu"], false);
    }
    fixture.sleep();
    fixture.result(&input, true);
    let row = submit(&mut service, "pending-device", input).unwrap();
    assert_eq!(service.capabilities()["gpu"], false);
    fs::remove_file(fixture.root.join("sleep")).unwrap();
    assert_eq!(
        settle(&mut service, row["id"].as_str().unwrap())["status"],
        "completed"
    );
    assert_eq!(service.capabilities()["gpu"], true);
    service.close().unwrap();
}

#[path = "layout_em_artifact_tests.rs"]
mod artifact_tests;
#[path = "layout_em_deembed_tests.rs"]
mod deembed_tests;
#[path = "layout_em_device_tests.rs"]
mod device_tests;
