//! Service tests with a stub worker: this test executable itself, started with
//! `--exact unit_cell_harp::tests::stub_worker --ignored`. The stub reads the
//! REQUEST.json it is given and writes a contract-shaped result. No GPU, no
//! solver and no CUDA context is involved.
use super::*;

const STUB: &str = "unit_cell_harp::tests::stub_worker";
/// One malformation applied to a valid body.
type Edit = Box<dyn Fn(&mut Value)>;

/// Stub entry: the worker's command line (`--ptx KERNEL` then one or more
/// `REQUEST OUTPUT` pairs) and event format. `parts[0].id` selects a state's
/// behaviour; like the worker, later states still run after a refusal or a
/// failure, and the exit code is 0, 2 (a refusal, no failure) or 1 (a failure).
#[test]
#[ignore = "stub worker entrypoint; the service tests start it as a child process"]
fn stub_worker() {
    let args: Vec<String> = std::env::args().collect();
    let Some(at) = args.iter().position(|a| a == "--ptx") else {
        return;
    };
    assert!(args[at + 1].ends_with("kernel.ptx"));
    let pairs = &args[at + 2..];
    if pairs.is_empty() || !pairs.len().is_multiple_of(2) {
        return;
    }
    let say = |line: String| {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{line}").unwrap();
        out.flush().unwrap();
    };
    // libtest's own "test ... " line has no newline yet: end it first.
    say(String::new());
    let (mut refused, mut failed, mut release_fails) = (false, false, false);
    for (state, pair) in pairs.chunks(2).enumerate() {
        let (request, output) = (PathBuf::from(&pair[0]), PathBuf::from(&pair[1]));
        // Short paths relative to the job directory (the current directory).
        assert!(request.is_relative() && request.ends_with("REQUEST.json"));
        let value: Value = serde_json::from_slice(&fs::read(&request).unwrap()).unwrap();
        let mode = value["parts"][0]["id"].as_str().unwrap_or("ok").to_owned();
        say(json!({"event":"progress","state":state,"fraction":0.25,"text":"setup"}).to_string());
        say("plain text noise is ignored".into());
        say(format!(
            "{{\"event\":\"progress\",\"state\":{state},\"text\":\"{}\"}}",
            "x".repeat(70_000)
        ));
        match mode.as_str() {
            "fail" => {
                fs::create_dir(&output).unwrap();
                say(
                    json!({"event":"failed","state":state,"error":"The field solve diverged."})
                        .to_string(),
                );
                failed = true;
                continue;
            }
            "refused" => {
                say(json!({"event":"refused","state":state,"error":"Period at or above one wavelength."})
                    .to_string());
                refused = true;
                continue;
            }
            "crash" => {
                eprintln!("Part ground lies outside the cell.");
                std::process::exit(3);
            }
            "slow" => {
                say(
                    json!({"event":"progress","state":state,"fraction":0.5,"text":"time stepping"})
                        .to_string(),
                );
                std::thread::sleep(Duration::from_secs(60));
            }
            "release" => release_fails = true,
            _ => {}
        }
        fs::create_dir(&output).unwrap();
        let frequencies = value["frequencies_hz"].clone();
        let count = frequencies.as_array().unwrap().len();
        let mut result = json!({"schema":RESULT_SCHEMA,"status":RESULT_STATUS,
            "convention":"exp(+j omega t)","engine":"stub","frequencies_hz":frequencies,
            "polarizations":{"x":{"s11":vec![json!([0.1,-0.99]);count],"s21":null}},
            "echo":{"part":mode,"label":value["cell"]["label"],"pid":std::process::id(),"state":state}});
        match mode.as_str() {
            "big" => result["padding"] = json!("p".repeat(MAX_RESULT_BYTES as usize)),
            "bad_status" => result["status"] = json!("qualified"),
            _ => {}
        }
        let path = output.join("result.json");
        fs::write(&path, serde_json::to_vec(&result).unwrap()).unwrap();
        say(json!({"event":"progress","state":state,"fraction":1.0,"text":"done"}).to_string());
        // "silent" writes its result without a `completed` event.
        if mode != "silent" {
            say(
                json!({"event":"completed","state":state,"result":path.display().to_string()})
                    .to_string(),
            );
        }
    }
    if release_fails {
        say(json!({"event":"failed","error":"device release: stub context lost"}).to_string());
        failed = true;
    }
    std::process::exit(if failed {
        1
    } else if refused {
        2
    } else {
        0
    });
}

struct Fixture {
    root: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        let parent =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/unit-cell-harp-tests");
        fs::create_dir_all(&parent).unwrap();
        let root = parent.join(random_id().unwrap());
        fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        fs::write(root.join("kernel.ptx"), b".version 8.0\n.target sm_86\n").unwrap();
        fs::create_dir(root.join("jobs")).unwrap();
        Self { root }
    }
    fn config(&self) -> Config {
        Config {
            worker_executable: std::env::current_exe().unwrap(),
            kernel: self.root.join("kernel.ptx"),
            store_root: Some(self.root.join("store")),
            max_state_seconds: 120,
        }
    }
    fn open_with(&self, config: Config) -> Service {
        Service::open(config, &self.root.join("jobs"), None)
            .unwrap()
            .with_stub(prefix(), Some(device()))
    }
    fn open(&self) -> Service {
        self.open_with(self.config())
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}
fn prefix() -> Vec<String> {
    [
        "--exact",
        STUB,
        "--ignored",
        "--nocapture",
        "--test-threads=1",
        // getopts ends the options here: `--ptx FILE REQUEST OUTPUT` become test filters.
        "--",
    ]
    .map(String::from)
    .to_vec()
}
fn device() -> Value {
    json!({"ordinal":0,"name":"Stub GPU","free_bytes":1u64<<34,"total_bytes":1u64<<35,"compute_capability":"12.0"})
}
fn request(mode: &str) -> Value {
    json!({"schema":REQUEST_SCHEMA,"cell":{"pitch_x_m":0.0025,"pitch_y_m":0.0025},
        "materials":[{"id":"copper","kind":"conductor","conductivity_s_per_m":5.8e7}],
        "parts":[{"id":mode,"shape":"box","material":"copper","center_m":[0,0,7.5e-6],"size_m":[0.0025,0.0025,1.5e-5]}],
        "z_min":"pec","excitation":{"incidence_theta_deg":0,"polarizations":["x"],"reference_plane_z_m":0.002015},
        "frequencies_hz":[5.7e10,5.75e10],"mesh":{"cells_per_wavelength":30,"min_cells_per_feature":4}})
}
fn body(id: char, modes: &[&str]) -> Value {
    let states: Vec<Value> = modes
        .iter()
        .enumerate()
        .map(|(i, mode)| json!({"id":format!("h_{i}"),"label":format!("h = {i}"),"request":request(mode)}))
        .collect();
    json!({"request_id":id.to_string().repeat(32),"states":states})
}
fn wait(service: &mut Service, id: &str, until: &[&str]) -> Value {
    let start = Instant::now();
    loop {
        service.poll();
        let status = service.status(id).unwrap();
        if until.contains(&status["status"].as_str().unwrap()) {
            return status;
        }
        assert!(start.elapsed() < Duration::from_secs(60), "{status}");
        std::thread::sleep(Duration::from_millis(10));
    }
}
fn submit(service: &mut Service, value: Value) -> String {
    service.submit(value, false).unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
fn envelope_admits_contract_requests_and_refuses_malformed_ones() {
    let (id, states) = admit(&body('a', &["ok", "ok"])).unwrap();
    assert_eq!(id, "a".repeat(32));
    assert_eq!(states.len(), 2);
    assert_eq!(states[1].0, "h_1");
    let mut minimal = request("ok");
    minimal.as_object_mut().unwrap().remove("mesh");
    assert!(
        admit(
            &json!({"request_id":"b".repeat(32),"states":[{"id":"s","label":"","request":minimal}]})
        )
        .is_ok()
    );
    let edits: Vec<(&str, Edit)> = vec![
        (
            "request_id",
            Box::new(|v| v["request_id"] = json!("A".repeat(32))),
        ),
        (
            "request_id",
            Box::new(|v| v["request_id"] = json!("a".repeat(31))),
        ),
        ("exactly", Box::new(|v| v["extra"] = json!(1))),
        ("states", Box::new(|v| v["states"] = json!([]))),
        (
            "exactly id",
            Box::new(|v| v["states"][0]["note"] = json!("x")),
        ),
        ("id", Box::new(|v| v["states"][0]["id"] = json!("a/b"))),
        ("repeats", Box::new(|v| v["states"][1]["id"] = json!("h_0"))),
        (
            "label",
            Box::new(|v| v["states"][0]["label"] = json!("bad\nlabel")),
        ),
        (
            "schema",
            Box::new(|v| v["states"][0]["request"]["schema"] = json!("metaclaw.harp-unit-cell/2")),
        ),
        (
            "not an accepted",
            Box::new(|v| v["states"][0]["request"]["solver"] = json!("hfss")),
        ),
        (
            "is required",
            Box::new(|v| {
                v["states"][0]["request"]
                    .as_object_mut()
                    .unwrap()
                    .remove("parts");
            }),
        ),
        (
            "parts",
            Box::new(|v| v["states"][0]["request"]["parts"] = json!([])),
        ),
        (
            "parts",
            Box::new(|v| v["states"][0]["request"]["parts"] = json!(vec![json!({}); 257])),
        ),
        (
            "materials",
            Box::new(|v| v["states"][0]["request"]["materials"] = json!(["copper"])),
        ),
        (
            "z_min",
            Box::new(|v| v["states"][0]["request"]["z_min"] = json!("pml")),
        ),
        (
            "cell",
            Box::new(|v| v["states"][0]["request"]["cell"] = json!([])),
        ),
        (
            "polarizations",
            Box::new(|v| {
                v["states"][0]["request"]["excitation"]["polarizations"] = json!(["x", "y", "z"])
            }),
        ),
        (
            "frequencies_hz",
            Box::new(|v| v["states"][0]["request"]["frequencies_hz"] = json!(vec![1e9; 65])),
        ),
        (
            "increasing",
            Box::new(|v| v["states"][0]["request"]["frequencies_hz"] = json!([6e10, 5e10])),
        ),
        (
            "increasing",
            Box::new(|v| v["states"][0]["request"]["frequencies_hz"] = json!([-1.0])),
        ),
        (
            "exceeds",
            Box::new(|v| {
                v["states"][0]["request"]["mesh"]["note"] =
                    json!("m".repeat(MAX_STATE_REQUEST_BYTES))
            }),
        ),
    ];
    for (needle, edit) in edits {
        let mut value = body('a', &["ok", "ok"]);
        edit(&mut value);
        let error = admit(&value).unwrap_err();
        assert!(error.contains(needle), "{needle}: {error}");
    }
    // The solver's optional keys pass the envelope; their types are checked.
    let mut optional = body('d', &["ok"]);
    optional["states"][0]["request"]["time"] = json!({"decay_db":-60});
    optional["states"][0]["request"]["label"] = json!("h_0p5");
    optional["states"][0]["request"]["device"] = json!("cuda:0");
    assert!(admit(&optional).is_ok());
    for (key, bad) in [
        ("device", json!(0)),
        ("time", json!([])),
        ("label", json!("l".repeat(201))),
    ] {
        let mut value = optional.clone();
        value["states"][0]["request"][key] = bad;
        assert!(admit(&value).unwrap_err().contains(key), "{key}");
    }
    let many: Vec<Value> = (0..=MAX_STATES)
        .map(|i| json!({"id":format!("s{i}"),"label":"","request":request("ok")}))
        .collect();
    assert!(admit(&json!({"request_id":"c".repeat(32),"states":many})).is_err());
}

#[test]
fn capabilities_degrade_without_worker_kernel_device_or_verification() {
    let fixture = Fixture::new();
    let absent = dispatch(None, false, "capabilities", false, Value::Null).unwrap();
    assert_eq!(absent["schema"], CAPABILITIES_SCHEMA);
    assert_eq!(absent["available"], false);
    assert_eq!(absent["reason"], "No unit-cell worker installed");
    assert_eq!(absent["limits"]["max_states"], 256);
    assert_eq!(absent["limits"]["max_frequencies"], 64);
    assert!(dispatch(None, false, "jobs", true, body('a', &["ok"])).is_err());

    let mut ready = fixture.open();
    let value = ready.capabilities();
    assert_eq!(value["available"], true, "{value}");
    assert!(value.get("reason").is_none());
    assert_eq!(value["device"]["name"], "Stub GPU");
    assert!(ready.installed());

    let mut config = fixture.config();
    config.worker_executable = fixture.root.join("absent.exe");
    let mut missing = fixture.open_with(config);
    assert_eq!(
        missing.capabilities()["reason"],
        "Unit-cell worker not installed"
    );
    assert!(!missing.installed());
    assert!(
        missing
            .submit(body('b', &["ok"]), false)
            .unwrap_err()
            .contains("not installed")
    );

    let mut config = fixture.config();
    config.kernel = fixture.root.join("absent.ptx");
    assert_eq!(
        fixture.open_with(config).capabilities()["reason"],
        "HARP kernel file missing"
    );

    let mut unverified = Service::open(
        fixture.config(),
        &fixture.root.join("jobs"),
        Some("Worker file not verified".into()),
    )
    .unwrap()
    .with_stub(prefix(), Some(device()));
    assert_eq!(unverified.capabilities()["available"], false);
    assert_eq!(
        unverified.capabilities()["reason"],
        "Worker file not verified"
    );

    let mut no_device = Service::open(fixture.config(), &fixture.root.join("jobs"), None)
        .unwrap()
        .with_stub(prefix(), None);
    let value = no_device.capabilities();
    assert_eq!(value["available"], false);
    assert_eq!(value["reason"], "No CUDA device reported");
    assert!(
        no_device
            .submit(body('c', &["ok"]), false)
            .unwrap_err()
            .contains("CUDA")
    );
    // Test builds never start the system device tool: the real probe reports none.
    let mut probed = Service::open(fixture.config(), &fixture.root.join("jobs"), None).unwrap();
    assert_eq!(probed.capabilities()["reason"], "No CUDA device reported");
    let mut config = fixture.config();
    config.max_state_seconds = 0;
    assert!(Service::open(config, &fixture.root.join("jobs"), None).is_err());
}

#[test]
fn states_run_in_order_and_results_are_reported_while_the_job_runs() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    let job = submit(&mut service, body('a', &["ok", "ok", "ok"]));
    assert!(service.busy());
    let running = service.status(&job).unwrap();
    assert_eq!(running["status"], "running");
    assert_eq!(running["total_states"], 3);
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(done["done_states"], 3);
    assert_eq!(done["progress"], 1.0);
    assert!(done["current_state"].is_null());
    assert!(done.get("error").is_none());
    let ids: Vec<&str> = done["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["h_0", "h_1", "h_2"]);
    assert_eq!(done["results"][1]["label"], "h = 1");
    assert_eq!(done["results"][0]["result"]["schema"], RESULT_SCHEMA);
    assert_eq!(
        done["results"][0]["result"]["status"],
        "completed_unvalidated"
    );
    assert!(!service.busy());
    // Each state ran from its own REQUEST.json in its own directory, and all
    // three ran in one worker process, as pairs 0, 1, 2 of its command line.
    let mut pids = BTreeSet::new();
    for index in 0..3 {
        let directory = fixture
            .root
            .join("jobs/unit-cell")
            .join(&job)
            .join(index.to_string());
        let written: Value =
            serde_json::from_slice(&fs::read(directory.join("REQUEST.json")).unwrap()).unwrap();
        assert_eq!(written, request("ok"));
        assert!(directory.join("output/result.json").is_file());
        let echo = &done["results"][index]["result"]["echo"];
        assert_eq!(echo["state"], index);
        pids.insert(echo["pid"].as_u64().unwrap());
    }
    assert_eq!(pids.len(), 1, "{done}");
    for index in 0..3 {
        assert_eq!(done["states"][index]["status"], "completed");
        assert!(done["states"][index]["seconds"].as_f64().is_some());
    }
    assert_eq!(
        dispatch(
            Some(&mut service),
            false,
            &format!("jobs/{job}"),
            false,
            Value::Null
        )
        .unwrap(),
        done
    );
    assert!(
        dispatch(
            Some(&mut service),
            false,
            "jobs/unknown",
            false,
            Value::Null
        )
        .is_err()
    );
    assert!(
        dispatch(
            Some(&mut service),
            false,
            &format!("jobs/{job}/cancel"),
            false,
            Value::Null
        )
        .is_err()
    );
    assert!(dispatch(Some(&mut service), false, "other", false, Value::Null).is_err());
}

#[test]
fn a_solver_failure_mid_sweep_is_that_states_and_later_states_still_run() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    // Exit 1: the worker reports state 1 failed and still solves state 2.
    let job = submit(&mut service, body('a', &["ok", "fail", "ok"]));
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert_eq!(done["status"], "failed");
    assert_eq!(done["done_states"], 2);
    let ids: Vec<&str> = done["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["h_0", "h_2"]);
    assert_eq!(done["states"][1]["status"], "failed");
    assert_eq!(done["states"][1]["error"], "The field solve diverged.");
    assert_eq!(done["states"][2]["status"], "completed");
    assert_eq!(
        done["error"],
        "State 2 (h_1) failed: The field solve diverged."
    );
    assert_eq!(
        done["results"][0]["result"]["echo"]["pid"],
        done["results"][1]["result"]["echo"]["pid"]
    );
    // A failure without a state index after every state completed (device
    // release) fails the job but keeps every state's result.
    let job = submit(&mut service, body('b', &["ok", "release"]));
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert_eq!(done["status"], "failed");
    assert_eq!(done["done_states"], 2);
    assert_eq!(
        done["error"],
        "Worker failed after its states: device release: stub context lost"
    );
}

#[test]
fn a_refusal_is_reported_for_its_state_with_the_workers_sentence() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    // Exit 2: state 0 refused, state 1 still solved by the same process.
    let job = submit(&mut service, body('a', &["refused", "ok"]));
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert_eq!(done["status"], "failed");
    assert_eq!(done["states"][0]["status"], "failed");
    assert_eq!(
        done["states"][0]["error"],
        "Period at or above one wavelength."
    );
    assert_eq!(done["states"][1]["status"], "completed");
    assert_eq!(done["results"][0]["id"], "h_1");
    assert_eq!(
        done["error"],
        "State 1 (h_0) failed: Period at or above one wavelength."
    );
}

#[test]
fn a_worker_that_dies_mid_sweep_fails_its_state_and_later_states_did_not_run() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    let job = submit(&mut service, body('a', &["ok", "crash", "ok"]));
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert_eq!(done["status"], "failed");
    assert_eq!(done["done_states"], 1);
    assert_eq!(done["results"][0]["id"], "h_0");
    // No event for state 1: the last stderr line is its reason.
    assert_eq!(done["states"][1]["status"], "failed");
    assert_eq!(
        done["states"][1]["error"],
        "Part ground lies outside the cell."
    );
    assert_eq!(
        done["error"],
        "State 2 (h_1) failed: Part ground lies outside the cell."
    );
    // State 2 was never reached: not a solver failure.
    assert_eq!(done["states"][2]["status"], "cancelled");
    assert_eq!(done["states"][2]["error"], NOT_RUN);
    let directory = fixture.root.join("jobs/unit-cell").join(&job);
    assert!(directory.join("2/REQUEST.json").is_file());
    assert!(!directory.join("2/output").exists());
    // A worker that writes results but reports no `completed` event: exit 0
    // still admits each state's result.json.
    let job = submit(&mut service, body('b', &["silent", "silent"]));
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(done["done_states"], 2);
}

#[test]
fn a_long_command_line_is_split_into_several_processes() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    // 256 states with the real budget fit one process.
    let all: Vec<usize> = (0..MAX_STATES).collect();
    assert_eq!(service.plan_chunk(&all).len(), MAX_STATES);
    // A budget below one pair: one state per process, still in order.
    service.command_budget = 0;
    assert_eq!(service.plan_chunk(&all), [0]);
    let job = submit(&mut service, body('a', &["ok", "ok", "ok"]));
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert_eq!(done["status"], "completed", "{done}");
    let pids: BTreeSet<u64> = (0..3)
        .map(|i| {
            assert_eq!(done["results"][i]["result"]["echo"]["state"], 0);
            done["results"][i]["result"]["echo"]["pid"]
                .as_u64()
                .unwrap()
        })
        .collect();
    assert_eq!(pids.len(), 3);
    let directory = fixture.root.join("jobs/unit-cell").join(&job);
    for first in 0..3 {
        assert!(directory.join(format!("stderr-{first}.log")).is_file());
    }
}

#[test]
fn oversized_or_overclaiming_results_are_refused() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    let job = submit(&mut service, body('a', &["ok", "big"]));
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert_eq!(done["status"], "failed");
    assert_eq!(done["done_states"], 1);
    assert!(
        done["states"][1]["error"]
            .as_str()
            .unwrap()
            .contains("exceeds"),
        "{done}"
    );
    let job = submit(&mut service, body('b', &["bad_status"]));
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert!(
        done["error"]
            .as_str()
            .unwrap()
            .contains("completed_unvalidated"),
        "{done}"
    );
    assert_eq!(done["results"], json!([]));
}

#[test]
fn cancel_terminates_the_running_worker_and_keeps_finished_results() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    let job = submit(&mut service, body('a', &["ok", "slow", "ok"]));
    let start = Instant::now();
    loop {
        service.poll();
        let status = service.status(&job).unwrap();
        if status["current_state"]["index"] == 1 && status["current_state"]["fraction"] == 0.5 {
            assert_eq!(status["current_state"]["text"], "time stepping");
            assert!((status["progress"].as_f64().unwrap() - 1.5 / 3.0).abs() < 1e-12);
            assert_eq!(status["results"].as_array().unwrap().len(), 1);
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(30), "{status}");
        std::thread::sleep(Duration::from_millis(10));
    }
    let cancelled = dispatch(
        Some(&mut service),
        false,
        &format!("jobs/{job}/cancel"),
        true,
        json!({}),
    )
    .unwrap();
    assert!(start.elapsed() < Duration::from_secs(30));
    assert_eq!(cancelled["status"], "cancelled");
    assert_eq!(cancelled["done_states"], 1);
    assert_eq!(cancelled["results"][0]["id"], "h_0");
    assert_eq!(cancelled["states"][0]["status"], "completed");
    assert_eq!(cancelled["states"][1]["status"], "cancelled");
    assert_eq!(cancelled["states"][2]["status"], "cancelled");
    // Cancelled by the user, not failed and not reported as "did not run".
    assert!(cancelled["states"][1]["error"].is_null());
    assert!(cancelled["states"][2]["error"].is_null());
    assert!(cancelled.get("error").is_none());
    // The one process held state 2's request as well; it never produced output.
    let directory = fixture.root.join("jobs/unit-cell").join(&job);
    assert!(directory.join("2/REQUEST.json").is_file());
    assert!(!directory.join("2/output").exists());
    assert!(!directory.join("stderr-1.log").exists());
    assert!(service.active.is_none());
    assert!(!service.busy());
    // Cancelling a finished job reports it unchanged.
    assert_eq!(service.cancel(&job).unwrap()["status"], "cancelled");
    // A queued job is cancelled before it starts.
    let first = submit(&mut service, body('b', &["slow"]));
    let second = submit(&mut service, body('c', &["ok"]));
    assert_eq!(service.status(&second).unwrap()["status"], "queued");
    assert_eq!(service.cancel(&second).unwrap()["status"], "cancelled");
    assert!(!fixture.root.join("jobs/unit-cell").join(&second).exists());
    service.cancel(&first).unwrap();
}

#[test]
fn a_state_past_its_time_limit_is_terminated() {
    let fixture = Fixture::new();
    let mut config = fixture.config();
    config.max_state_seconds = 1;
    let mut service = fixture.open_with(config);
    let job = submit(&mut service, body('a', &["slow"]));
    let done = wait(&mut service, &job, &["completed", "failed"]);
    assert!(
        done["error"].as_str().unwrap().contains("time limit"),
        "{done}"
    );
    assert!(service.active.is_none());
}

#[test]
fn request_id_is_idempotent_and_bound_to_its_body() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    let first = body('a', &["ok"]);
    let job = submit(&mut service, first.clone());
    assert_eq!(submit(&mut service, first.clone()), job);
    let mut other = first.clone();
    other["states"][0]["label"] = json!("changed");
    assert!(
        service
            .submit(other.clone(), false)
            .unwrap_err()
            .contains("different job")
    );
    wait(&mut service, &job, &["completed"]);
    drop(service);
    let mut reopened = fixture.open();
    assert_eq!(submit(&mut reopened, first), job);
    assert!(reopened.submit(other, false).is_err());
}

#[test]
fn another_compute_owner_blocks_admission_and_own_work_reports_busy() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    assert!(
        service
            .submit(body('a', &["ok"]), true)
            .unwrap_err()
            .contains("Another compute owner")
    );
    assert!(service.jobs.is_empty());
    let job = submit(&mut service, body('a', &["slow"]));
    assert!(service.busy());
    assert_eq!(service.capabilities()["busy"], true);
    service.cancel(&job).unwrap();
    assert!(!service.busy());
}

#[test]
fn finished_jobs_reopen_after_restart_and_interrupted_ones_fail() {
    let fixture = Fixture::new();
    let mut service = fixture.open();
    let done_job = submit(&mut service, body('a', &["ok", "ok"]));
    let done = wait(&mut service, &done_job, &["completed"]);
    let running_job = submit(&mut service, body('b', &["ok", "slow"]));
    let start = Instant::now();
    while service.status(&running_job).unwrap()["current_state"]["index"] != 1 {
        service.poll();
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(10));
    }
    // The record as a runtime that stopped abruptly would leave it.
    let record = fixture
        .root
        .join("store")
        .join(&running_job)
        .join("JOB.json");
    let interrupted = fs::read(&record).unwrap();
    let receipt = service.close();
    assert_eq!(receipt["terminated_running_state"], true);
    assert_eq!(receipt["cleanup_verified"], true);
    assert_eq!(
        service.status(&running_job).unwrap()["error"],
        "State 2 (h_1) failed: Runtime shut down"
    );
    assert!(
        service
            .submit(body('c', &["ok"]), false)
            .unwrap_err()
            .contains("closing")
    );
    drop(service);
    fs::write(&record, interrupted).unwrap();
    let mut reopened = fixture.open();
    assert_eq!(reopened.status(&done_job).unwrap(), done);
    let restarted = reopened.status(&running_job).unwrap();
    assert_eq!(restarted["status"], "failed");
    assert_eq!(restarted["error"], "Runtime restarted");
    assert_eq!(restarted["states"][1]["error"], "Runtime restarted");
    assert_eq!(restarted["results"].as_array().unwrap().len(), 1);
    assert!(!reopened.busy());
    // A damaged record is skipped and counted, never trusted.
    let damaged = fixture.root.join("store").join("d".repeat(32));
    fs::create_dir(&damaged).unwrap();
    fs::write(damaged.join("JOB.json"), b"{").unwrap();
    drop(reopened);
    let mut reopened = fixture.open();
    assert_eq!(reopened.capabilities()["unreadable_saved_jobs"], 1);
    assert!(reopened.status(&"d".repeat(32)).is_err());
}

#[test]
fn progress_reader_ignores_noise_and_bounds_lines() {
    let slot: EventSlot = Arc::new(Mutex::new(Events::default()));
    let mut raw = Vec::new();
    raw.extend_from_slice(b"garbage\n");
    raw.extend_from_slice(format!("{}\n", "y".repeat(PROGRESS_LINE_BYTES * 3)).as_bytes());
    raw.extend_from_slice(b"{\"event\":\"progress\",\"state\":0,\"fraction\":1.5}\n");
    // Progress without a state index cannot be placed and is ignored.
    raw.extend_from_slice(b"{\"event\":\"progress\",\"fraction\":0.9}\n");
    raw.extend_from_slice(
        b"{\"event\":\"progress\",\"state\":0,\"fraction\":0.4,\"text\":\"a\\nb\"}\n",
    );
    raw.extend_from_slice(
        b"{\"event\":\"completed\",\"state\":0,\"result\":\"0/output/result.json\"}\n",
    );
    raw.extend_from_slice(
        b"{\"event\":\"refused\",\"state\":1,\"error\":\"Unsupported shape.\"}\n",
    );
    raw.extend_from_slice(b"{\"event\":\"failed\",\"state\":2}\n");
    raw.extend_from_slice(b"{\"event\":\"completed\"}\n");
    raw.extend_from_slice(b"{\"event\":\"error\",\"message\":\"device release: lost\"}\n");
    raw.extend_from_slice(b"{\"event\":\"progress\",\"state\":3,\"fraction\":0.6}");
    read_events(std::io::Cursor::new(raw), &slot);
    let events = slot.lock().unwrap().clone();
    assert_eq!(events.progress, Some((3, 0.6, String::new())));
    assert_eq!(
        events.outcomes,
        vec![
            (0, None),
            (1, Some("Unsupported shape.".to_string())),
            (
                2,
                Some("Worker reported failed without a reason".to_string())
            ),
        ]
    );
    assert_eq!(events.failure.as_deref(), Some("device release: lost"));
    assert_eq!(plain("a\nb"), "a b");
}
