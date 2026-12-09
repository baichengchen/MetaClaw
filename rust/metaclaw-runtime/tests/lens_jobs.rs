use metaclaw_contracts::{ErrorCode, hemisphere as contract};
use metaclaw_runtime::lens_jobs::LensJobs;
use serde_json::{Value, json};
use std::{
    fs,
    io::{Cursor, Read, Write},
    path::PathBuf,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn manager(
    root: PathBuf,
    archive: Option<PathBuf>,
    binding: Value,
) -> Result<LensJobs, metaclaw_contracts::ApiError> {
    LensJobs::new_with_worker(
        root,
        archive,
        binding,
        PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-lens-worker")),
    )
}

struct Fixture {
    root: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/lens-job-fixtures");
        fs::create_dir_all(&parent).unwrap();
        let root = parent.join(format!(
            "{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        Self {
            root: root.canonicalize().unwrap(),
        }
    }
    fn service(&self) -> LensJobs {
        manager(
            self.root.join("jobs"),
            None,
            json!({"test_build":"native-rust-lens-jobs/1"}),
        )
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !thread::panicking() {
            let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/lens-job-fixtures")
                .canonicalize()
                .unwrap();
            assert!(self.root.canonicalize().unwrap().starts_with(parent));
            fs::remove_dir_all(&self.root).unwrap();
        }
    }
}
fn small() -> Value {
    let mut s = contract::default_scene();
    s["shell"]["inner_radius_m"] = json!(0.02);
    s["shell"]["nominal_pitch_m"] = json!(0.002);
    s
}
fn square_cap() -> Value {
    let mut s = metaclaw_lens::radome_contract::default_scene();
    s["grid_shape"] = json!([32, 30]);
    s["pitch_m"] = json!(0.001);
    s["cap_radius_m"] = json!(0.04);
    s["target_m"] = json!([0., 0., 3.]);
    s["observation"]["offsets_m"] = json!([[0., 0., 0.], [0.1, 0., 0.]]);
    s
}
fn model_fixture(replies: Vec<Option<&'static str>>) -> (String, thread::JoinHandle<usize>) {
    model_fixture_within(replies, 10)
}
/// `accept_seconds` bounds the wait for each expected connection. A search whose
/// evaluations take seconds each needs more than the default between proposals.
fn model_fixture_within(
    replies: Vec<Option<&'static str>>,
    accept_seconds: u64,
) -> (String, thread::JoinHandle<usize>) {
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let mut calls = 0;
        for reply in replies {
            for chat in [false, true] {
                listener.set_nonblocking(true).unwrap();
                let begin = Instant::now();
                let mut stream = loop {
                    match listener.accept() {
                        Ok((s, _)) => break s,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            assert!(begin.elapsed() < Duration::from_secs(accept_seconds));
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(e) => panic!("{e}"),
                    }
                };
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut header = vec![];
                let mut byte = [0];
                while !header.ends_with(b"\r\n\r\n") {
                    stream.read_exact(&mut byte).unwrap();
                    header.push(byte[0]);
                    assert!(header.len() < 16384);
                }
                let header = String::from_utf8(header).unwrap();
                let len = header
                    .lines()
                    .find_map(|l| l.strip_prefix("Content-Length: "))
                    .unwrap()
                    .parse::<usize>()
                    .unwrap();
                let mut request = vec![0; len];
                stream.read_exact(&mut request).unwrap();
                if chat {
                    calls += 1;
                    assert!(header.starts_with("POST /api/chat"));
                    let request: Value = serde_json::from_slice(&request).unwrap();
                    assert_eq!(request["model"], "native-test-fixture");
                    if reply.is_none() {
                        assert_eq!(stream.read(&mut byte).unwrap(), 0);
                        continue;
                    }
                }
                let response = if chat {
                    json!({"model":"native-test-fixture","done":true,"done_reason":"stop","message":{"content":reply.unwrap()}})
                } else {
                    json!({"models":[{"name":"native-test-fixture"}]})
                };
                let bytes = serde_json::to_vec(&response).unwrap();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                    bytes.len()
                )
                .unwrap();
                stream.write_all(&bytes).unwrap();
            }
        }
        calls
    });
    (base, worker)
}
fn configure(service: &mut LensJobs, base: String) {
    service
        .configure_model(Some(metaclaw_runtime::lens_model::Selection {
            provider: "ollama".into(),
            model: "native-test-fixture".into(),
            base_url: base,
            remote: None,
        }))
        .unwrap();
}
fn planar_search_scene()->Value {
    let mut s=metaclaw_lens::planar_contract::presets().unwrap()["default"].clone();
    s["frequencies_Hz"]=json!([s["reference_frequency_Hz"]]);s["observation"]["points_m"]=json!([[0.002,0.001,0.23]]);
    s["lenses"][0]["grid_shape"]=json!([4,4]);s["optimization"]["max_evaluations"]=json!(6);
    s["optimization"]["variables"]=json!([{"path":"lenses.0.transform.position_m.0","lower":-0.02,"upper":0.02,"step":0.001}]);s
}
#[test]
fn planar_ado_real_worker_checkpoint_npz_outputs_and_restart(){
    let fixture=Fixture::new();let mut service=fixture.service();let mut input=request(planar_search_scene());input["action"]=json!("optimize");
    assert!(service.dispatch(input.clone()).is_err());assert_eq!(service.list().unwrap()["dispatch_counter"],0);
    let (base,server)=model_fixture(vec![Some("values: [0.001]"),Some("values: [-0.001]")]);configure(&mut service,base);
    assert_eq!(service.configured_capabilities()["planar"]["ado_search_available"],true);
    let accepted=service.dispatch(input).unwrap();let id=accepted["run_id"].as_str().unwrap();let end=terminal(&mut service,id);assert_eq!(end["state"],"succeeded","{end}");assert_eq!(server.join().unwrap(),2);
    let result=service.reopen(id).unwrap();assert_eq!(result["runtime"]["fresh_evaluation_count"],6);assert_eq!(result["search"]["fresh_final_evaluation"]["performed"],true);
    for name in result["artifacts"].as_array().unwrap(){assert!(!service.artifact(id,name.as_str().unwrap()).unwrap().is_empty());}
    let pointer=service.artifact(id,"best-checkpoint.yaml").unwrap();let checkpoint:Value=serde_yaml_ng::from_slice(&pointer).unwrap();assert_eq!(checkpoint["complete"],false);
    let name=checkpoint["fields_artifact"].as_str().unwrap();let fields=service.artifact(id,name).unwrap();assert!(fields.starts_with(b"PK"));
    assert!(service.artifact(id,"checkpoint-fields-999999.npz").is_err());
    let path=fixture.root.join("jobs").join(id).join(name);fs::write(&path,b"corrupt").unwrap();assert!(service.artifact(id,"best-checkpoint.yaml").is_err());fs::write(&path,fields).unwrap();
    service.close().unwrap();drop(service);let mut reopened=fixture.service();assert_eq!(reopened.reopen(id).unwrap(),result);assert_eq!(reopened.artifact(id,"best-checkpoint.yaml").unwrap(),pointer);assert_eq!(reopened.list().unwrap()["dispatch_counter"],1);reopened.close().unwrap();
}
#[test]
fn planar_invalid_proposals_exhaust_allowance_with_original_fresh_final_behavior(){
    let fixture=Fixture::new();let mut service=fixture.service();let(base,server)=model_fixture(vec![Some("values: [99]");31]);configure(&mut service,base);
    // 31 refused proposals take 9.8-10.0 s alone in an unoptimized build (measured), so the
    // default 10 s wait fails under any concurrent load. The wait is not a speed assertion.
    let mut input=request(planar_search_scene());input["action"]=json!("optimize");let accepted=service.dispatch(input).unwrap();let id=accepted["run_id"].as_str().unwrap();let end=terminal_within(&mut service,id,60);assert_eq!(end["state"],"succeeded","{end}");assert_eq!(server.join().unwrap(),31);
    let result=service.reopen(id).unwrap();assert_eq!(result["search"]["stop_reason"],"proposal_allowance_exhausted");assert_eq!(result["search"]["trace"].as_array().unwrap().iter().filter(|v|v["kind"]=="invalid_proposal").count(),31);assert_eq!(result["runtime"]["fresh_evaluation_count"],4);assert_eq!(result["source_scene"]["lenses"],result["evaluated_scene"]["lenses"]);service.close().unwrap();
}
#[test]
fn planar_model_wait_cancel_keeps_checkpoint_then_fresh_evaluate_recovers(){
    let fixture=Fixture::new();let mut service=fixture.service();let(base,server)=model_fixture(vec![None]);configure(&mut service,base);
    let mut input=request(planar_search_scene());input["action"]=json!("optimize");let accepted=service.dispatch(input).unwrap();let id=accepted["run_id"].as_str().unwrap();let started=Instant::now();
    while service.status(id).unwrap()["progress"]["phase"]!="ado_proposal"{assert!(started.elapsed()<Duration::from_secs(5));thread::sleep(Duration::from_millis(10));}
    thread::sleep(Duration::from_millis(100));service.cancel(id).unwrap();let end=terminal(&mut service,id);assert_eq!(end["state"],"cancelled","{end}");assert_eq!(end["process_reaped"],true);assert_eq!(server.join().unwrap(),1);
    assert!(!service.artifact(id,"best-checkpoint.yaml").unwrap().is_empty());assert!(service.reopen(id).is_err());let fresh=start(&mut service,planar_search_scene());assert_eq!(terminal(&mut service,&fresh)["state"],"succeeded");service.close().unwrap();
}
#[test]
fn procedural_ado_real_worker_preserves_trace_checkpoint_and_fresh_final() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let mut input = request(square_cap());
    input["action"] = json!("optimize");
    assert!(service.dispatch(input.clone()).is_err());
    assert_eq!(service.list().unwrap()["dispatch_counter"], 0);
    let (base, server) = model_fixture(vec![
        Some("values: [0.1, 0, 0, 0]"),
        Some("values: [-0.1, 0, 0, 0]"),
    ]);
    configure(&mut service, base);
    let accepted = service.dispatch(input).unwrap();
    let id = accepted["run_id"].as_str().unwrap();
    let end = terminal(&mut service, id);
    assert_eq!(end["state"], "succeeded", "{end}");
    assert_eq!(server.join().unwrap(), 2);
    let result = service.reopen(id).unwrap();
    assert_eq!(result["search"]["evaluations"], 6);
    assert_eq!(result["evaluation"]["probe_count"], 2);
    assert_eq!(result["runtime"]["fresh_evaluation_count"], 6);
    for name in metaclaw_lens::radome_result::artifacts("optimize") {
        assert!(!service.artifact(id, name).unwrap().is_empty());
    }
    assert!(
        !service
            .artifact(id, "radome-checkpoint.yaml")
            .unwrap()
            .is_empty()
    );
    let trace = fixture
        .root
        .join("jobs")
        .join(id)
        .join("outputs/trace.yaml");
    let bytes = fs::read(&trace).unwrap();
    fs::write(&trace, b"invalid: true").unwrap();
    assert!(service.reopen(id).is_err());
    fs::write(trace, bytes).unwrap();
    let checkpoint = fixture
        .root
        .join("jobs")
        .join(id)
        .join("radome-checkpoint.yaml");
    let bytes = fs::read(&checkpoint).unwrap();
    fs::write(&checkpoint, b"complete: true").unwrap();
    assert!(service.artifact(id, "radome-checkpoint.yaml").is_err());
    fs::write(checkpoint, bytes).unwrap();
    service.close().unwrap();
    drop(service);
    let mut reopened = fixture.service();
    assert_eq!(reopened.reopen(id).unwrap(), result);
    assert_eq!(reopened.list().unwrap()["dispatch_counter"], 1);
    reopened.close().unwrap();
}
#[test]
fn procedural_ado_failed_proposal_retains_only_intermediate_evidence() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let (base, server) = model_fixture(vec![Some("values: [99, 0, 0, 0]")]);
    configure(&mut service, base);
    let mut input = request(square_cap());
    input["action"] = json!("optimize");
    let accepted = service.dispatch(input).unwrap();
    let id = accepted["run_id"].as_str().unwrap();
    let end = terminal(&mut service, id);
    assert_eq!(end["state"], "failed");
    assert_eq!(server.join().unwrap(), 1);
    assert!(service.reopen(id).is_err());
    let bytes = service.artifact(id, "radome-checkpoint.yaml").unwrap();
    let checkpoint: Value = serde_yaml_ng::from_slice(&bytes).unwrap();
    assert_eq!(checkpoint["complete"], false);
    assert_eq!(checkpoint["search"]["evaluations"], 3);
    assert_eq!(end["search"]["proposals"][0]["status"], "bounds_rejected");
    service.close().unwrap();
}
#[test]
fn procedural_ado_model_wait_cancels_and_new_native_evaluation_recovers() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let (base, server) = model_fixture(vec![None]);
    configure(&mut service, base);
    let mut input = request(square_cap());
    input["action"] = json!("optimize");
    let accepted = service.dispatch(input).unwrap();
    let id = accepted["run_id"].as_str().unwrap();
    let wait_started = Instant::now();
    loop {
        let status = service.status(id).unwrap();
        if status["progress"]["phase"] == "ado_proposal" {
            break;
        }
        assert!(wait_started.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(10));
    }
    // Let the owned request enter the configured test server before cancellation.
    thread::sleep(Duration::from_millis(100));
    service.cancel(id).unwrap();
    let end = terminal(&mut service, id);
    assert_eq!(end["state"], "cancelled", "{end}");
    assert_eq!(end["process_reaped"], true);
    assert_eq!(server.join().unwrap(), 1);
    assert!(
        !service
            .artifact(id, "radome-checkpoint.yaml")
            .unwrap()
            .is_empty()
    );
    let fresh = start(&mut service, square_cap());
    assert_eq!(terminal(&mut service, &fresh)["state"], "succeeded");
    service.close().unwrap();
}
#[test]
fn procedural_cap_fresh_artifacts_exact_reopen_and_corruption_refusal() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let id = start(&mut service, square_cap());
    let done = terminal(&mut service, &id);
    assert_eq!(done["state"], "succeeded", "{done}");
    assert_eq!(done["process_cleanup"]["active_job_processes"], 0);
    let result = service.reopen(&id).unwrap();
    assert_eq!(result["evaluation"]["evaluated_cell_count"], 960);
    assert_eq!(result["evaluation"]["probe_count"], 2);
    assert_eq!(result["evaluation"]["full_wave"], false);
    for name in metaclaw_lens::radome_result::ARTIFACTS {
        let original = service.artifact(&id, name).unwrap();
        let path = fixture
            .root
            .join("jobs")
            .join(&id)
            .join("outputs")
            .join(name);
        fs::write(&path, b"corrupt").unwrap();
        assert!(service.reopen(&id).is_err(), "accepted corrupt {name}");
        fs::write(&path, &original).unwrap();
    }
    assert_eq!(service.list().unwrap()["dispatch_counter"], 1);
    service.close().unwrap();
    drop(service);
    let mut reopened = fixture.service();
    assert_eq!(reopened.reopen(&id).unwrap(), result);
    assert_eq!(reopened.list().unwrap()["dispatch_counter"], 1);
    let fresh = start(&mut reopened, square_cap());
    assert_eq!(terminal(&mut reopened, &fresh)["state"], "succeeded");
    assert_eq!(
        reopened.reopen(&fresh).unwrap()["observation"],
        result["observation"]
    );
    reopened.close().unwrap();
}
#[test]
fn procedural_cap_v2_harp_design_evaluates_reopens_and_refuses_corruption() {
    let caps = LensJobs::capabilities();
    let radome = &caps["procedural_radome"];
    assert_eq!(radome["scene_schema"], metaclaw_lens::radome_contract::SCHEMA_V2);
    assert_eq!(
        radome["result_schema"],
        metaclaw_lens::radome_contract::RESULT_SCHEMA_V2
    );
    assert_eq!(
        radome["legacy_scene_schemas"],
        json!([metaclaw_lens::radome_contract::SCHEMA])
    );
    assert_eq!(
        radome["preset"],
        metaclaw_lens::radome_contract::current_default_scene()
    );
    assert_eq!(radome["design"]["id"], "radome-60ghz-1m-harp-v1");
    assert_eq!(radome["design"]["cell_count"], 1_188_973);
    assert_eq!(radome["design"]["ring_count"], 866);
    let mut scene = metaclaw_lens::radome_contract::current_default_scene();
    scene["observation"]["offsets_m"] = json!([[0., 0., 0.], [3., 0., 0.]]);
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let id = start(&mut service, scene.clone());
    let done = terminal_within(&mut service, &id, 300);
    assert_eq!(done["state"], "succeeded", "{done}");
    assert_eq!(done["process_cleanup"]["active_job_processes"], 0);
    let result = service.reopen(&id).unwrap();
    assert_eq!(
        result["schema"],
        metaclaw_lens::radome_contract::RESULT_SCHEMA_V2
    );
    assert_eq!(result["evaluation"]["evaluated_cell_count"], 1_188_973);
    assert_eq!(result["evaluation"]["probe_count"], 2);
    assert_eq!(result["evaluation"]["ring_count"], 866);
    assert_eq!(result["evaluation"]["design_id"], "radome-60ghz-1m-harp-v1");
    // The runtime names an evaluate candidate after its run, for v1 and v2 alike.
    assert_eq!(result["candidate"]["id"], json!(format!("{id}-design")));
    assert_eq!(result["candidate_id"], result["candidate"]["id"]);
    for name in metaclaw_lens::radome_result::ARTIFACTS {
        let original = service.artifact(&id, name).unwrap();
        let path = fixture
            .root
            .join("jobs")
            .join(&id)
            .join("outputs")
            .join(name);
        fs::write(&path, b"corrupt").unwrap();
        assert!(service.reopen(&id).is_err(), "accepted corrupt {name}");
        fs::write(&path, &original).unwrap();
    }
    service.close().unwrap();
    drop(service);
    let mut reopened = fixture.service();
    assert_eq!(reopened.reopen(&id).unwrap(), result);
    let fresh = start(&mut reopened, scene);
    assert_eq!(
        terminal_within(&mut reopened, &fresh, 300)["state"],
        "succeeded"
    );
    assert_eq!(
        reopened.reopen(&fresh).unwrap()["observation"],
        result["observation"]
    );
    reopened.close().unwrap();
}
#[test]
fn rust_studio_cap_page_still_admits_the_runtime_that_advertises_v2() {
    // The Rust Studio page authors v1 square caps; the runtime lists v1 as legacy.
    let caps = LensJobs::capabilities();
    assert_eq!(
        caps["procedural_radome"]["legacy_result_schemas"],
        json!([metaclaw_lens::radome_contract::RESULT_SCHEMA])
    );
    metaclaw_studio::procedural::capability(&caps).unwrap();
    // No model is configured in the static capability document.
    assert!(metaclaw_studio::procedural::search_capability(&caps).is_err());
}
/// The runtime's level rule on the embedded design table: wrap, level for a
/// delay (including the exact midpoints between adjacent principal delays, where
/// rounding decides the level) and the focal ring phase for the asset's own and
/// for a moved source/target. Every row carries its inputs and its outputs.
fn level_rule_vectors() -> Value {
    use metaclaw_lens::radome_design as rd;
    use std::f64::consts::PI;
    let d = rd::design().unwrap();
    let principal = d.principal_level_count;
    let level = |delay: f64| rd::level_for_delay(&d.delay, principal, delay);
    let turns = [0., 0.5, 1., 1.5, 2., 3.];
    let offsets = [0., 0.5, 1e-17, 7.25, 123.456];
    let wrap: Vec<Value> = turns
        .iter()
        .flat_map(|&n| offsets.map(move |x| [n * PI + x, -(n * PI + x)]))
        .flatten()
        .map(|x| json!([x, rd::wrap_phase(x)]))
        .collect();
    let mut delays = vec![0., 2. * PI - 1e-12, d.delay[principal - 1], PI];
    for pair in d.delay[..principal].windows(2) {
        let middle = (pair[0] + pair[1]) / 2.;
        delays.extend([middle, middle - 1e-9, middle + 1e-9]);
    }
    // The wrap-around tie between the last principal delay and delay 0 + 2 pi.
    delays.push(((d.delay[principal - 1] + 2. * PI) / 2.).rem_euclid(2. * PI));
    let levels: Vec<Value> = delays.iter().map(|&x| json!([x, level(x)])).collect();
    let k = rd::wavenumber();
    let pairs = [
        (rd::SOURCE_M, rd::TARGET_M),
        ([0., 0., 0.], [0., 0., 2500.]),
        ([0.01, -0.02, 0.03], [3., -2., 2999.5]),
    ];
    // Rows are [theta_rad, phase_rad, delay_rad, level]: every ring for the
    // asset's own pair, every fifth ring for the moved pairs.
    let focal: Vec<Value> = pairs
        .iter()
        .enumerate()
        .map(|(index, (source, target))| {
            let t: [f64; 3] = std::array::from_fn(|i| target[i] - source[i]);
            let rows: Vec<Value> = d
                .tessellation
                .rings
                .iter()
                .step_by(if index == 0 { 1 } else { 5 })
                .map(|ring| {
                    let phase = rd::focal_phase(k, rd::CAP_RADIUS_M, ring.theta, t);
                    let delay = (-phase).rem_euclid(2. * PI);
                    json!([ring.theta, phase, delay, level(delay)])
                })
                .collect();
            json!({"source_m":source,"target_m":target,"rows":rows})
        })
        .collect();
    json!({"schema":"metahz.lens-radome-level-rule-vectors/1","design_revision_utc":d.revision_utc,
        "delay_rad":d.delay,"principal_level_count":principal,"wrap":wrap,"level_for_delay":levels,"focal":focal})
}
/// Replaces every worker executable path with its file name.
fn without_local_paths(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, item) in map.iter_mut() {
                match item.as_str() {
                    Some(path) if key == "worker_executable" || key == "executable" => {
                        let name = std::path::Path::new(path).file_name().unwrap();
                        *item = json!(name.to_string_lossy());
                    }
                    _ => without_local_paths(item),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(without_local_paths),
        _ => {}
    }
}
/// Real producer output for the website's radome v2 validators. The default v2
/// scene is evaluated and ADO-optimised through the owned worker, and what
/// `/api/lens/capabilities`, `/api/lens/jobs/{id}`, `/api/lens/jobs/{id}/result`
/// and `/artifacts/radome-checkpoint.yaml` serve is checked here and, on request,
/// written as JSON for `tests/lens-radome-runtime-fixtures.test.ts` in the site.
///
/// Regenerate the fixtures (from the repository root, Git Bash):
/// `METAHZ_WRITE_RADOME_FIXTURES=1 cargo test -p metaclaw-runtime --locked --features flexible-printed --test lens_jobs radome_v2_runtime_outputs_for_the_website_fixtures`
///
/// The only values changed on the way to disk are the worker executable paths
/// (`worker_executable`, `executable`), reduced to their file name so no local
/// path is stored. `level-rule.json` records the runtime's own level-rule
/// arithmetic (contract section 3) on the embedded design table, inputs and
/// outputs together, so the page's functions are compared bit for bit.
#[test]
fn radome_v2_runtime_outputs_for_the_website_fixtures() {
    let scene = metaclaw_lens::radome_contract::current_default_scene();
    let fixture = Fixture::new();
    let mut service = fixture.service();
    // The evaluate job and three full ADO evaluations run before the first
    // proposal request, so the stub waits far longer than the default.
    let (base, server) = model_fixture_within(
        vec![
            Some("values: [0.1, 0, 0, 0]"),
            Some("values: [-0.1, 0, 0, 0]"),
        ],
        600,
    );
    configure(&mut service, base);
    let capabilities = service.configured_capabilities();
    let radome = &capabilities["procedural_radome"];
    assert_eq!(radome["supported"], true);
    assert_eq!(radome["scene_schema"], scene["schema"]);
    assert_eq!(radome["supported_actions"], json!(["evaluate", "optimize"]));
    assert_eq!(capabilities["search_modes"]["ado"]["supported"], true);
    assert_eq!(radome["preset"], scene);

    let evaluate = start(&mut service, scene.clone());
    let evaluate_job = terminal_within(&mut service, &evaluate, 600);
    assert_eq!(evaluate_job["state"], "succeeded", "{evaluate_job}");
    let evaluate_result = service.reopen(&evaluate).unwrap();
    assert_eq!(
        evaluate_result["candidate"]["id"],
        json!(format!("{evaluate}-design"))
    );
    assert_eq!(evaluate_result["evaluation"]["probe_count"], 7);
    assert_eq!(
        evaluate_result["artifacts"],
        json!(metaclaw_lens::radome_result::ARTIFACTS)
    );
    assert!(evaluate_result.get("search").is_none());

    let mut input = request(scene.clone());
    input["action"] = json!("optimize");
    let optimize = service.dispatch(input).unwrap()["run_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let optimize_job = terminal_within(&mut service, &optimize, 900);
    assert_eq!(optimize_job["state"], "succeeded", "{optimize_job}");
    assert_eq!(server.join().unwrap(), 2);
    assert_eq!(
        optimize_job["checkpoint_artifacts"],
        json!(["radome-checkpoint.yaml"])
    );
    let optimize_result = service.reopen(&optimize).unwrap();
    assert_eq!(optimize_result["action"], "optimize");
    let trace = optimize_result["search"]["trace"].as_array().unwrap();
    assert_eq!(trace.len(), 6);
    // ADO candidates are `<run>-<six-digit index>`; the fresh final repeats the winner's ID.
    let ids: Vec<&str> = trace
        .iter()
        .map(|row| row["candidate_id"].as_str().unwrap())
        .collect();
    for (index, id) in ids[..5].iter().enumerate() {
        assert_eq!(*id, format!("{optimize}-{index:06}"));
    }
    assert!(ids[2..5].contains(&ids[5]));
    assert_eq!(optimize_result["candidate_id"], json!(ids[5]));
    let checkpoint: Value = serde_yaml_ng::from_slice(
        &service
            .artifact(&optimize, "radome-checkpoint.yaml")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(checkpoint["run_id"], json!(optimize));
    assert_eq!(checkpoint["complete"], false);
    assert_eq!(checkpoint["best_result"]["evaluation"]["probe_count"], 1);
    assert!(ids[2..5].contains(&checkpoint["candidate_id"].as_str().unwrap()));
    service.close().unwrap();

    if std::env::var_os("METAHZ_WRITE_RADOME_FIXTURES").is_none() {
        return;
    }
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../demos/metaRayBan_antenna/site/tests/fixtures/lens-radome-v2");
    fs::create_dir_all(&directory).unwrap();
    for (name, mut value) in [
        ("level-rule.json", level_rule_vectors()),
        ("capabilities.json", capabilities),
        ("evaluate-job.json", evaluate_job),
        ("evaluate-result.json", evaluate_result),
        ("optimize-job.json", optimize_job),
        ("optimize-result.json", optimize_result),
        ("checkpoint.json", checkpoint),
    ] {
        without_local_paths(&mut value);
        let mut bytes = serde_json::to_vec(&value).unwrap();
        bytes.push(b'\n');
        fs::write(directory.join(name), bytes).unwrap();
    }
}
#[test]
fn procedural_cap_cancel_after_positive_progress_fences_then_fresh_restart() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let id = start(
        &mut service,
        metaclaw_lens::radome_contract::default_scene(),
    );
    let progress = fixture.root.join("jobs").join(&id).join("progress.json");
    let begin = Instant::now();
    loop {
        let status = service.status(&id).unwrap();
        assert_eq!(status["state"], "running", "{status}");
        if let Ok(bytes) = fs::read(&progress) {
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            if value["progress"]["cells_completed"]
                .as_u64()
                .is_some_and(|v| v > 0)
            {
                break;
            }
        }
        assert!(begin.elapsed() < Duration::from_secs(15));
        thread::sleep(Duration::from_millis(5));
    }
    service.cancel(&id).unwrap();
    let done = terminal(&mut service, &id);
    assert_eq!(done["state"], "cancelled", "{done}");
    assert_eq!(done["process_reaped"], true);
    assert_eq!(done["process_cleanup"]["active_job_processes"], 0);
    assert!(service.reopen(&id).is_err());
    let next = start(&mut service, square_cap());
    assert_eq!(terminal(&mut service, &next)["state"], "succeeded");
    service.close().unwrap();
}
fn request(scene: Value) -> Value {
    json!({"scene":scene,"action":"evaluate","solver":"analytical","search_mode":"ado"})
}
fn start(service: &mut LensJobs, scene: Value) -> String {
    service.dispatch(request(scene)).unwrap()["run_id"]
        .as_str()
        .unwrap()
        .to_owned()
}
fn terminal(service: &mut LensJobs, id: &str) -> Value {
    terminal_within(service, id, 10)
}
/// The full 1,188,973-cell v2 cap needs longer than the small fixtures in an
/// unoptimized test build.
fn terminal_within(service: &mut LensJobs, id: &str, seconds: u64) -> Value {
    let begin = Instant::now();
    loop {
        let status = service.status(id).unwrap();
        if !matches!(status["state"].as_str(), Some("running" | "cancelling")) {
            return status;
        }
        assert!(
            begin.elapsed() < Duration::from_secs(seconds),
            "job did not terminate: {status}"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn fresh_solves_six_artifacts_reopen_and_restart_keep_exact_identity() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let first = start(&mut service, small());
    let done = terminal(&mut service, &first);
    assert_eq!(done["state"], "succeeded", "{done}");
    assert_eq!(done["fresh_solve_started"], true);
    assert_eq!(done["fresh_solve_count"], 1);
    assert_eq!(done["resources"]["hard_process_memory_limit"], true);
    assert_eq!(
        done["process_cleanup"]["identity"]["job_memory_limit_assigned_before_resume"],
        true
    );
    assert_eq!(done["process_cleanup"]["active_job_processes"], 0);
    assert_eq!(service.input(&first).unwrap()["scene"], small());
    assert_eq!(done["status"], done["state"]);
    assert_eq!(done["scene_revision"], 1);
    assert_eq!(done["action"], "evaluate");
    assert_eq!(done["solver"], "analytical");
    assert_eq!(done["search_mode"], "ado");
    assert!(done["created_at"].as_str().unwrap().ends_with('Z'));
    assert_eq!(done["created_at"].as_str().unwrap().len(), 24);
    let result = service.reopen(&first).unwrap();
    for name in contract::ARTIFACTS {
        assert!(!service.artifact(&first, name).unwrap().is_empty());
    }
    assert_eq!(service.list().unwrap()["dispatch_counter"], 1);
    assert_eq!(service.reopen(&first).unwrap(), result);
    let second = start(&mut service, small());
    assert_ne!(first, second);
    assert_eq!(terminal(&mut service, &second)["state"], "succeeded");
    let r2 = service.reopen(&second).unwrap();
    assert_eq!(r2["observation"], result["observation"]);
    assert_eq!(r2["runtime"]["dispatch_counter"], 2);
    assert_eq!(service.close().unwrap()["active"], false);
    assert_eq!(service.close().unwrap()["idempotent"], true);
    drop(service);
    let mut restarted = fixture.service();
    assert_eq!(restarted.reopen(&first).unwrap(), result);
    assert_eq!(restarted.list().unwrap()["dispatch_counter"], 2);
    let third = start(&mut restarted, small());
    assert_eq!(terminal(&mut restarted, &third)["dispatch_counter"], 3);
    restarted.close().unwrap();
}

#[test]
fn unsupported_and_invalid_requests_reserve_no_job() {
    let caps = LensJobs::capabilities();
    assert_eq!(caps["schema"], "metahz.lens-capabilities/v1");
    assert_eq!(caps["ready"], true);
    assert_eq!(caps["hard_process_memory_limit"], true);
    assert_eq!(caps["resource_execution"], "owned_windows_job_process");
    assert_eq!(caps["hemisphere_radome"]["supported"], true);
    assert_eq!(caps["hemisphere_radome"]["scene_schema"], contract::SCHEMA);
    assert_eq!(
        caps["hemisphere_radome"]["result_schema"],
        contract::RESULT_SCHEMA
    );
    assert_eq!(
        caps["hemisphere_radome"]["preset"],
        contract::default_scene()
    );
    assert_eq!(caps["search_modes"]["ado"]["supported"], false);
    let fixture = Fixture::new();
    let mut service = fixture.service();
    for (key, value) in [
        ("solver", json!("harp")),
        ("solver", json!("hfss")),
        ("solver", json!("pngf")),
        ("action", json!("optimize")),
        ("search_mode", json!("genetic")),
        ("extra", json!(true)),
    ] {
        let mut r = request(small());
        r[key] = value;
        assert!(service.dispatch(r).is_err());
    }
    let mut scene = small();
    scene["material"]["loss_tangent"] = json!(-1.0);
    assert!(service.dispatch(request(scene)).is_err());
    let mut scene = small();
    scene["schema"] = json!("other-lens");
    assert!(service.dispatch(request(scene)).is_err());
    let state = service.list().unwrap();
    assert_eq!(state["dispatch_counter"], 0);
    assert!(state["jobs"].as_array().unwrap().is_empty());
    assert!(manager(fixture.root.join("jobs"), None, json!({"other":true})).is_err());
    service.close().unwrap();
    assert!(service.dispatch(request(small())).is_err());
}

#[test]
fn real_large_inflight_job_cancels_joins_then_fresh_solve_works() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let mut scene = contract::default_scene();
    scene["solver"]["patch_chunk_size"] = json!(256);
    let id = start(&mut service, scene);
    assert_eq!(
        service.dispatch(request(small())).unwrap_err().code,
        ErrorCode::ResourceUnavailable
    );
    let begin = Instant::now();
    loop {
        let status = service.status(&id).unwrap();
        if status["progress"]["patches_completed"]
            .as_u64()
            .unwrap_or(0)
            > 0
        {
            break;
        }
        assert_eq!(status["state"], "running", "{status}");
        assert!(
            begin.elapsed() < Duration::from_secs(8),
            "No observed numerical work: {status}"
        );
        thread::sleep(Duration::from_millis(5));
    }
    let begin = Instant::now();
    assert_eq!(service.cancel(&id).unwrap()["state"], "cancelling");
    let done = terminal(&mut service, &id);
    assert_eq!(done["state"], "cancelled", "{done}");
    assert_eq!(done["process_reaped"], true);
    assert!(begin.elapsed() < Duration::from_secs(5));
    assert!(service.reopen(&id).is_err());
    let fresh = start(&mut service, small());
    assert_eq!(terminal(&mut service, &fresh)["state"], "succeeded");
    assert_eq!(
        service.reopen(&fresh).unwrap()["runtime"]["dispatch_counter"],
        2
    );
    service.close().unwrap();
}

#[test]
fn close_fences_actual_active_cpu_work() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let id = start(&mut service, contract::default_scene());
    let begin = Instant::now();
    while service.status(&id).unwrap()["fresh_solve_started"] != true {
        assert!(begin.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(5));
    }
    let close = service.close().unwrap();
    assert_eq!(close["closed"], true);
    assert_eq!(service.status(&id).unwrap()["process_reaped"], true);
    assert!(!fixture.root.join("jobs/service.lease").exists());
}

#[test]
fn each_corrupted_or_missing_logical_artifact_is_rejected_without_solve() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let id = start(&mut service, small());
    assert_eq!(terminal(&mut service, &id)["state"], "succeeded");
    for name in contract::ARTIFACTS {
        let path = fixture
            .root
            .join("jobs")
            .join(&id)
            .join("outputs")
            .join(name);
        let original = fs::read(&path).unwrap();
        fs::write(&path, b"corrupt").unwrap();
        assert!(service.reopen(&id).is_err(), "accepted {name}");
        fs::remove_file(&path).unwrap();
        assert!(service.reopen(&id).is_err());
        fs::write(&path, original).unwrap();
        assert!(service.reopen(&id).is_ok());
    }
    let path = fixture
        .root
        .join("jobs")
        .join(&id)
        .join("outputs/result.yaml");
    let original = fs::read(&path).unwrap();
    let mut stale: Value = serde_yaml_ng::from_slice(&original).unwrap();
    stale["run_id"] = json!("stale");
    fs::write(&path, serde_yaml_ng::to_string(&stale).unwrap()).unwrap();
    assert!(service.reopen(&id).is_err());
    fs::write(&path, original).unwrap();
    assert!(service.artifact(&id, "../input.json").is_err());
    assert_eq!(service.list().unwrap()["dispatch_counter"], 1);
    service.close().unwrap();
}

#[test]
fn archived_result_reopens_without_dispatch() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let id = start(&mut service, small());
    assert_eq!(terminal(&mut service, &id)["state"], "succeeded");
    let expected = service.reopen(&id).unwrap();
    service.close().unwrap();
    drop(service);
    let mut next = manager(
        fixture.root.join("new"),
        Some(fixture.root.join("jobs")),
        json!({"next_build":2}),
    )
    .unwrap();
    assert_eq!(next.reopen(&id).unwrap(), expected);
    assert_eq!(next.list().unwrap()["dispatch_counter"], 0);
    next.close().unwrap();
}

#[test]
fn valid_format_numeric_mutation_and_stale_input_are_rejected() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let id = start(&mut service, small());
    assert_eq!(terminal(&mut service, &id)["state"], "succeeded");
    let dir = fixture.root.join("jobs").join(&id);
    let path = dir.join("outputs/fields.npz");
    let original = fs::read(&path).unwrap();
    let mut old = zip::ZipArchive::new(Cursor::new(&original)).unwrap();
    let mut changed = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for i in 0..old.len() {
        let mut entry = old.by_index(i).unwrap();
        let name = entry.name().unwrap().into_owned();
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).unwrap();
        if name == "lens.npy" {
            let last = bytes.len() - 1;
            bytes[last] ^= 1;
        }
        changed
            .start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        changed.write_all(&bytes).unwrap();
    }
    fs::write(&path, changed.finish().unwrap().into_inner()).unwrap();
    assert!(
        service
            .reopen(&id)
            .unwrap_err()
            .message
            .contains("values differ")
    );
    fs::write(&path, &original).unwrap();
    let csv = dir.join("outputs/fields.csv");
    let original = fs::read_to_string(&csv).unwrap();
    let changed = original.replacen("3000,", "3001,", 1);
    assert_ne!(changed, original);
    fs::write(&csv, changed).unwrap();
    assert!(service.reopen(&id).is_err());
    fs::write(&csv, original).unwrap();
    let input = dir.join("input.json");
    let original = fs::read(&input).unwrap();
    let mut changed: Value = serde_json::from_slice(&original).unwrap();
    changed["source_binding"] = json!({"other":true});
    fs::write(&input, serde_json::to_vec(&changed).unwrap()).unwrap();
    assert!(service.reopen(&id).is_err());
    fs::write(&input, original).unwrap();
    assert!(service.reopen(&id).is_ok());
    assert_eq!(service.list().unwrap()["dispatch_counter"], 1);
    service.close().unwrap();
}

#[test]
fn constructor_failure_after_lease_creation_releases_only_its_lease() {
    let fixture = Fixture::new();
    let jobs = fixture.root.join("jobs");
    let dir = jobs.join("00000000000000000000000000000001");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("input.json"), br#"{"dispatch_counter":1}"#).unwrap();
    assert!(manager(jobs.clone(), None, json!({"build":1})).is_err());
    assert!(!jobs.join("service.lease").exists());
    assert!(dir.join("input.json").is_file());
}

#[test]
fn status_storage_failure_does_not_skip_explicit_process_reap() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    let id = start(&mut service, contract::default_scene());
    fs::remove_file(fixture.root.join("jobs").join(&id).join("status.json")).unwrap();
    let error = service.close().unwrap_err();
    assert_eq!(error.code, ErrorCode::CleanupFailed);
    let receipt: Value =
        serde_json::from_slice(&fs::read(fixture.root.join("jobs/close.json")).unwrap()).unwrap();
    assert_eq!(receipt["active"], false);
    assert_eq!(receipt["owned_processes_reaped"], true);
    assert!(!receipt["errors"].as_array().unwrap().is_empty());
    assert!(service.close().unwrap()["closed"].as_bool().unwrap());
}

#[test]
fn request_key_replays_complete_active_cancelled_and_restarted_jobs_without_solve() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    assert_eq!(LensJobs::capabilities()["supports_client_request_id"], true);
    let mut first = request(small());
    first["client_request_id"] = json!("11111111111111111111111111111111");
    let a = service.dispatch(first.clone()).unwrap();
    let id = a["run_id"].as_str().unwrap();
    assert_eq!(service.dispatch(first.clone()).unwrap()["run_id"], id);
    assert_eq!(terminal(&mut service, id)["state"], "succeeded");
    assert_eq!(service.dispatch(first.clone()).unwrap()["run_id"], id);
    let mut conflict = first.clone();
    conflict["scene"]["revision"] = json!(2);
    assert!(
        service
            .dispatch(conflict)
            .unwrap_err()
            .message
            .contains("different complete request")
    );
    let mut active = request(contract::default_scene());
    active["client_request_id"] = json!("22222222222222222222222222222222");
    let b = service.dispatch(active.clone()).unwrap();
    let bid = b["run_id"].as_str().unwrap();
    assert_eq!(service.dispatch(active.clone()).unwrap()["run_id"], bid);
    service.cancel(bid).unwrap();
    assert_eq!(terminal(&mut service, bid)["state"], "cancelled");
    assert_eq!(
        service.dispatch(active.clone()).unwrap()["status"],
        "cancelled"
    );
    assert_eq!(
        service.input(bid).unwrap()["scene"],
        contract::default_scene()
    );
    assert_eq!(service.list().unwrap()["dispatch_counter"], 2);
    service.close().unwrap();
    drop(service);
    let mut resumed = fixture.service();
    assert_eq!(resumed.dispatch(first.clone()).unwrap()["run_id"], id);
    assert_eq!(resumed.dispatch(active).unwrap()["status"], "cancelled");
    assert_eq!(resumed.list().unwrap()["dispatch_counter"], 2);
    resumed.close().unwrap();
    drop(resumed);
    let mut archived = manager(
        fixture.root.join("fresh-root"),
        Some(fixture.root.join("jobs")),
        json!({"next":true}),
    )
    .unwrap();
    assert_eq!(archived.dispatch(first).unwrap()["run_id"], id);
    assert_eq!(archived.list().unwrap()["dispatch_counter"], 0);
    archived.close().unwrap();
}

#[test]
fn invalid_request_key_and_conflicting_route_do_not_launch() {
    let fixture = Fixture::new();
    let mut service = fixture.service();
    for value in [
        json!("../path"),
        json!("f".repeat(129)),
        json!("x".repeat(32)),
        json!(123),
    ] {
        let mut r = request(small());
        r["client_request_id"] = value;
        assert!(service.dispatch(r).is_err());
    }
    assert_eq!(service.list().unwrap()["dispatch_counter"], 0);
    service.close().unwrap();
}
