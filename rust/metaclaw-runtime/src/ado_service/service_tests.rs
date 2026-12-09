//! Software controller fixtures only. No native worker/model process or GPU is
//! constructed; synthetic RF exists solely to exercise durable ownership logic.
use super::*;
use crate::ado_service::bridge::Admission;
use crate::ado_service::provider::ModelReply;
use metaclaw_studio::antenna_presets;
use std::sync::atomic::AtomicU64;
static SERIAL: AtomicU64 = AtomicU64::new(0);

#[test]
fn history_chronology_is_explicit_and_ambiguous_dates_are_not_ranked() {
    let older = json!({"id":"f".repeat(32),"created_unix_ms":1000});
    let newer = json!({"id":"a".repeat(32),"created_unix_ms":2000});
    assert_eq!(latest_history_run(&[older.clone(), newer.clone()]), Some("a".repeat(32)));
    assert_eq!(latest_history_run(&[newer.clone(), older]), Some("a".repeat(32)));
    assert_eq!(latest_history_run(&[newer.clone(), json!({"id":"b".repeat(32),"created_unix_ms":2000})]), None);
    assert_eq!(latest_history_run(&[newer, json!({"id":"b".repeat(32),"created_unix_ms":null})]), None);
    assert_eq!(latest_history_run(&[]), None);
    let path = root("history-dates");
    fs::create_dir_all(path.join("journal")).unwrap();
    assert_eq!(journal_created_ms(&path), None);
    let file = File::create(path.join("journal/command.json")).unwrap();
    file.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(2)).unwrap();
    drop(file);
    assert_eq!(journal_created_ms(&path), Some(2000));
    cleanup(path);
}

#[test]
fn snapshot_contention_returns_last_complete_status_and_allows_stop_close() {
    let path = root("snapshot-contention");
    let trace = Arc::new(Mutex::new(Trace::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let bridge = Bridge {
        journal: path.join("unused"),
        trace: trace.clone(),
        jobs: BTreeMap::new(),
        fault: "unused",
        stop: stop.clone(),
    };
    let config: Config =
        serde_json::from_value(json!({"root":path,"enabled":true,"max_campaigns":8})).unwrap();
    let mut service = Service::open(config, Box::new(bridge)).unwrap();
    let id = "a".repeat(32);
    fs::create_dir(path.join("campaigns").join(&id)).unwrap();
    let initial = Record::new(&id);
    let snapshot = SnapshotReader::new(&initial);
    let shared = snapshot.shared.clone();
    let (locked_tx, locked_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (published_tx, published_rx) = std::sync::mpsc::channel();
    let (finish_tx, finish_rx) = std::sync::mpsc::channel();
    let owned_bridge = service.bridge.take().unwrap();
    let model = Model {
        trace: trace.clone(),
        fault: "unused",
    };
    let mut next = initial.clone();
    next.phase = "software_next_publication".into();
    next.round = 1;
    let thread = thread::spawn(move || {
        let mut guard = shared.lock().unwrap();
        *guard = Arc::new(next.clone());
        locked_tx.send(()).unwrap();
        release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(guard);
        published_tx.send(()).unwrap();
        finish_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        next.status = "stopped".into();
        next.cleanup = json!({"cleanup_verified":true,"software_fixture":true});
        Finished {
            bridge: owned_bridge,
            record: next,
            model: Box::new(model),
        }
    });
    service.active = Some(Active {
        id: id.clone(),
        stop: stop.clone(),
        pause: Arc::new(AtomicBool::new(false)),
        snapshot,
        thread,
    });
    locked_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    // A blocking read would hit the fixture deadline: publication is released
    // only after status, history, stop, and close-pending have all returned.
    let during = service.status(&id).unwrap();
    assert_eq!(during, initial.value());
    let history = service.history().unwrap();
    assert_eq!(history["runs"][0]["phase"], "admitting");
    assert_eq!(history["active_run_id"], id);
    assert_eq!(history["latest_run_id"], Value::Null);
    assert_eq!(history["new_evaluations_started"], 0);
    assert_eq!(service.request_pause(&id).unwrap()["pause_requested"], true);
    assert!(!stop.load(Ordering::Acquire));
    assert!(service.active.as_ref().unwrap().pause.load(Ordering::Acquire));
    assert_eq!(service.request_stop(&id).unwrap()["stop_requested"], true);
    assert!(stop.load(Ordering::Acquire));
    service.begin_close();
    service.poll().unwrap();
    assert_eq!(service.close_receipt()["cleanup_verified"], false);
    release_tx.send(()).unwrap();
    published_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let after = service.status(&id).unwrap();
    assert_eq!(after["round"], 1);
    assert_eq!(after["phase"], "software_next_publication");
    assert_eq!(during, initial.value());
    finish_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while !service.is_closed() && Instant::now() < deadline {
        service.poll().unwrap();
        thread::yield_now();
    }
    assert_eq!(service.close_receipt()["cleanup_verified"], true);
    assert_eq!(service.status(&id).unwrap()["status"], "stopped");
    let receipt = service.close_receipt();
    service.begin_close();
    service.poll().unwrap();
    assert_eq!(service.close_receipt(), receipt);
    assert!(trace.lock().unwrap().submitted.is_empty());
    drop(service);
    cleanup(path);
}

#[test]
fn snapshot_poison_is_not_hidden_by_last_consistent_record() {
    let snapshot = SnapshotReader::new(&Record::new(&"b".repeat(32)));
    let shared = snapshot.shared.clone();
    assert!(
        thread::spawn(move || {
            let _guard = shared.lock().unwrap();
            panic!("deliberate publisher poison fixture");
        })
        .join()
        .is_err()
    );
    assert!(snapshot.read().unwrap_err().contains("poisoned"));
}

#[test]
fn snapshot_returned_record_does_not_hold_publication_lock() {
    let first = Record::new(&"c".repeat(32));
    let snapshot = SnapshotReader::new(&first);
    let immutable_first = snapshot.read().unwrap();
    assert!(snapshot.shared.try_lock().is_ok());
    let mut second = first.clone();
    second.round = 2;
    publish_snapshot(&snapshot.shared, &second);
    assert_eq!(immutable_first.value(), first.value());
    assert_eq!(snapshot.read().unwrap().value(), second.value());
}

fn command() -> Command {
    let workspace = antenna_presets::seed(antenna_presets::METAMATERIAL).unwrap();
    serde_json::from_value(json!({"schema":"metaclaw.scene-discovery-command/1","preset_id":"metamaterial-antenna","goal_text":"Software controller test only","input":workspace.request().unwrap(),"objective":{"targets":[{"id":"target","frequency_hz":2450000000u64,"threshold_db":-10.0}],"sample_tolerance_hz":0,"min_improvement_db":0.1},"budget":{"max_design_evaluations":4,"max_native_forwards":484,"max_model_calls":8,"max_active_seconds":2400.0,"verification_designs":1,"verification_native_forwards":121,"verification_reserve_seconds":600.0,"evaluation_timeout_seconds":600.0,"verification_timeout_seconds":600.0,"model_timeout_seconds":120.0},"search":{"beam_width":2,"max_rounds":1,"max_experiments_per_parent":4096,"max_prompt_experiments":24,"stagnant_rounds":8,"stop_when_targets_met":true},"model":{"name":"software-fixture","master_seed":42,"repair_attempts":1,"unavailable_policy":"stop"}})).unwrap()
}

#[test]
fn reopened_completed_run_uses_verified_snapshot_without_replaying_on_http_reads() {
    let (campaign, finished, trace) = run("point_fields");
    let expected = finished.record.value();
    assert_eq!(expected["phase"], "closed");
    let id = finished.record.id.clone();
    drop(finished);
    let path = root("retained-http-snapshot");
    fs::create_dir_all(path.join("campaigns")).unwrap();
    fs::rename(&campaign, path.join("campaigns").join(&id)).unwrap();
    let config: Config = serde_json::from_value(json!({"root":path,"enabled":true,"max_campaigns":8})).unwrap();
    let bridge = Bridge { journal:path.join("unused"),trace:trace.clone(),jobs:BTreeMap::new(),fault:"unused",stop:Arc::new(AtomicBool::new(false)) };
    let mut service = Service::open(config, Box::new(bridge)).unwrap();
    assert!(service.terminal_records.contains_key(&id));
    let before = trace.lock().unwrap().submitted.len();
    // A second journal reader cannot acquire this lock. Status/history must use
    // the already verified terminal snapshot, not reread/replay the journal.
    let lock = File::options().read(true).write(true).open(path.join("campaigns").join(&id).join("journal/owner.lock")).unwrap();
    lock.try_lock().unwrap();
    assert_eq!(service.status(&id).unwrap(), expected);
    let history = service.history().unwrap();
    assert_eq!(history["latest_run_id"], id);
    assert_eq!(history["runs"][0]["budget"]["design_evaluations"], expected["budget"]["design_evaluations"]);
    assert_eq!(trace.lock().unwrap().submitted.len(), before);
    drop(lock);
    service.begin_close(); drop(service); cleanup(path);
}

#[test]
fn configured_service_route_has_no_fallback_and_locks_exact_provider_binding() {
    let path = root("configured-service-binding");
    let config: Config =
        serde_json::from_value(json!({"root":path,"enabled":true,"max_campaigns":8})).unwrap();
    assert!(config.model_service.is_none());
    assert!(config.model_runtime_config.as_os_str().is_empty());
    let trace = Arc::new(Mutex::new(Trace::default()));
    let bridge = Bridge {
        journal: path.join("unused"),
        trace: trace.clone(),
        jobs: BTreeMap::new(),
        fault: "unused",
        stop: Arc::new(AtomicBool::new(false)),
    };
    let mut service = Service::open(config.clone(), Box::new(bridge)).unwrap();
    assert_eq!(service.capabilities()["available"], false);
    assert_eq!(service.capabilities()["model_name"], Value::Null);
    let selection = crate::lens_model::Selection {
        provider: "ollama".into(),
        model: "software-fixture".into(),
        base_url: "http://127.0.0.1:11434".into(),
        remote: None,
    };
    service
        .configure_model_service(Some(selection.clone()))
        .unwrap();
    assert_eq!(service.capabilities()["model_name"], "software-fixture");
    assert_eq!(
        service.capabilities()["model_engine"],
        "configured_external_ollama_service"
    );
    let campaign = path.join("binding-fixture");
    fs::create_dir(&campaign).unwrap();
    crate::atomic_json_new(
        &campaign.join("model-service-binding.json"),
        &service.model.binding().unwrap(),
    )
    .unwrap();
    service.verify_provider_binding(&campaign).unwrap();
    service.blocked_owner = Some("b".repeat(32));
    service
        .configure_model_service(Some(selection.clone()))
        .unwrap();
    assert!(service.configure_model_service(None).is_err());
    service.blocked_owner = None;
    let mut other = selection;
    other.base_url = "http://127.0.0.1:11435".into();
    service.configure_model_service(Some(other)).unwrap();
    assert!(service.verify_provider_binding(&campaign).is_err());
    service.configure_model_service(None).unwrap();
    assert_eq!(service.capabilities()["available"], false);
    assert!(service.start_with_id(&"c".repeat(32), command()).is_err());
    assert!(trace.lock().unwrap().submitted.is_empty());
    let mut ambiguous = config;
    ambiguous.model_runtime_config = path.join("old.json");
    ambiguous.model_service = Some(crate::lens_model::Selection {
        provider: "ollama".into(),
        model: "fixture".into(),
        base_url: "http://127.0.0.1:11434".into(),
        remote: None,
    });
    assert!(ambiguous.validate().is_err());
    service.begin_close();
    assert_eq!(service.close_receipt()["cleanup_verified"], true);
    drop(service);
    cleanup(path);
}
fn root(name: &str) -> PathBuf {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let path = repo.join("tmp/ado-controller-tests").join(format!(
        "{name}-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).unwrap();
    path
}
fn cleanup(path: PathBuf) {
    let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tmp/ado-controller-tests")
        .canonicalize()
        .unwrap();
    let owned = path.canonicalize().unwrap();
    assert!(owned.starts_with(&parent) && owned != parent);
    fs::remove_dir_all(owned).unwrap();
}
fn fixture_job(input: &Value, id: &str, coefficient: f64) -> Value {
    let count = input["scene"]["frequencies_hz"].as_array().unwrap().len();
    let z = 50.0 * (1.0 + coefficient) / (1.0 - coefficient);
    let mut result = json!({"scene_ref":{"id":input["scene"]["id"],"revision":input["scene"]["revision"]},"candidate":input["candidate"],"solver":"harp_v1","frequencies_hz":input["scene"]["frequencies_hz"],"s11":vec![[coefficient,0.0];count],"impedance_ohm":vec![[z,0.0];count],"reference_ohm":50.0,"resources":{"software_fixture":true},"evidence":{"execution":"completed","native_run_id":id,"native_forward_count":count,"software_fixture":true},"native_run_id":id,"fresh_solve_performed":true,"gpu_fence_verified":true});
    if count == 16 {
        // Full precision software values exercise prompt size realistically;
        // these are controller fixtures, never a published antenna response.
        let samples = (0..count).map(|i| [coefficient + i as f64 * 0.0012345678901234, 0.123456789012345]).collect::<Vec<_>>();
        let impedance = samples.iter().map(|[re, im]| {
            let denominator = (1.-re).powi(2) + im*im;
            [50.*(1.-re*re-im*im)/denominator, 100.*im/denominator]
        }).collect::<Vec<_>>();
        result["s11"] = json!(samples); result["impedance_ohm"] = json!(impedance);
    }
    if let Some(observer) = input["settings"].get("field_observer") {
        let p = observer["points"].as_array().unwrap().len();
        let f = observer["frequencies_hz"].as_array().unwrap().len();
        result["field_observations"] = json!({"schema":"metaclaw.antenna-field-observations/1","observer":observer,"values":vec![vec![vec![[coefficient,0.0];f];6];p],"source_voltage_dft":vec![[1.,0.];f],"source_valid":vec![true;f],"sample_count":20,"native_run_id":id,"metadata":{"software_fixture":true}});
    }
    json!({"id":id,"status":"succeeded","algorithm":"evaluate","solver":"harp_v1","scene":input["scene"],"requested_candidate":input["candidate"],"settings":input["settings"],"best_candidate_id":input["candidate"]["id"],"candidates":[{"candidate":input["candidate"],"result":result,"score":{"value":0.0}}],"application_timing":{"accepted_to_verified_durable_s":0.001},"software_fixture":true})
}
#[test]
fn cancelled_forward_accounting_uses_fenced_roster_and_keeps_admission_charge() {
    let input = command().input;
    let handle = NativeHandle {
        job_id: "a".repeat(32),
    };
    let mut job = fixture_job(&input, &handle.job_id, 0.5);
    job["status"] = json!("cancelled");
    let rows=(0..109).map(|i|json!({"index":i,"native_run_id":format!("{}-f{i:04}",handle.job_id),"execution":"completed","gpu_fence_verified":true,"dynamic_state_reset":true})).collect::<Vec<_>>();
    job["cleanup"] = json!({"native_run_id":handle.job_id,"gpu_fence_verified":true,"dynamic_state_reset":true,"completed_native_forwards":rows});
    job["progress"] = json!({"forward":0,"forward_index":109});
    assert_eq!(
        failed_native_work(&job, &input, &handle, 121).unwrap(),
        Some(109)
    );
    for bad in [
        "index",
        "native_run_id",
        "gpu_fence_verified",
        "dynamic_state_reset",
    ] {
        let mut changed = job.clone();
        changed["cleanup"]["completed_native_forwards"][3][bad] = Value::Null;
        assert!(failed_native_work(&changed, &input, &handle, 121).is_err());
    }
    assert!(failed_native_work(&job, &input, &handle, 108).is_err());
    job["cleanup"] = Value::Null;
    assert_eq!(
        failed_native_work(&job, &input, &handle, 121).unwrap(),
        None
    );
    let (root, finished, _) = run("cancel");
    assert_eq!(finished.record.budget.native_forwards, 121);
    assert_eq!(
        finished.record.candidates[0]
            .native_accounting
            .as_ref()
            .unwrap()["observed_completed_forwards"],
        Value::Null
    );
    drop(finished);
    cleanup(root);
}
#[test]
#[ignore = "Explicit read-only actual cancelled native job path required; no native execution"]
fn retained_native_cancelled_forward_accounting() {
    let path = std::env::var_os("METACLAW_ADO_CANCELLED_JOB").expect("retained job path");
    let job = regular_json(Path::new(&path), 8 << 20).unwrap();
    let input = json!({"scene":job["scene"],"candidate":job["requested_candidate"],"settings":job["settings"]});
    let handle = NativeHandle {
        job_id: job["id"].as_str().unwrap().into(),
    };
    assert_eq!(
        failed_native_work(&job, &input, &handle, 121).unwrap(),
        Some(109)
    );
}
#[derive(Default)]
struct Trace {
    submitted: Vec<Value>,
    cancelled: u32,
    selected: u32,
    warmed: u32,
    closed: u32,
    model_receipt: Value,
}
struct Bridge {
    journal: PathBuf,
    trace: Arc<Mutex<Trace>>,
    jobs: BTreeMap<String, Value>,
    fault: &'static str,
    stop: Arc<AtomicBool>,
}
impl EvaluationBridge for Bridge {
    fn admit(&mut self, input: &Value) -> Result<Admission> {
        if self.fault=="admit_rejected" {return Err("Software-only admission refusal before model startup".into());}
        let count = if self.fault == "sixteen_targets" || self.fault == "topology16" || self.fault == "coupled16" { 16 } else { 121 };
        assert_eq!(input["scene"]["frequencies_hz"].as_array().unwrap().len(), count);
        Ok(Admission {
            native_forwards: count as u32,
            admission: json!({"software_fixture":true}),
        })
    }
    fn submit(&mut self, id: &str, input: &Value, _timeout: f64) -> Result<NativeHandle> {
        let mut files = fs::read_dir(&self.journal)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("e-"))
            .collect::<Vec<_>>();
        files.sort();
        let saved = regular_json(files.last().unwrap(), 8 << 20).unwrap();
        assert_eq!(saved["event"]["change"]["operation"]["request_id"], id);
        assert_eq!(saved["event"]["change"]["operation"]["payload"], *input);
        let mut trace = self.trace.lock().unwrap();
        trace.submitted.push(input.clone());
        if self.fault == "submit_unknown" {
            return Err("Software transport lost after request ownership".into());
        }
        let job_id = format!("{:032x}", trace.submitted.len());
        let value = fixture_job(
            input,
            &job_id,
            if trace.submitted.len() == 1 {
                0.5
            } else {
                0.25
            },
        );
        self.jobs.insert(job_id.clone(), value);
        Ok(NativeHandle { job_id })
    }
    fn read(&mut self, h: &NativeHandle) -> Result<NativeState> {
        if self.fault.starts_with("stop_after_baseline") && self.trace.lock().unwrap().submitted.len() == 1 {
            self.stop.store(true, Ordering::Release);
        }
        if self.fault == "cancel" && self.trace.lock().unwrap().cancelled == 0 {
            self.stop.store(true, Ordering::Release);
            return Ok(NativeState::Running {
                progress: json!({"software_fixture":true}),
            });
        }
        if self.fault == "cancel" {
            return Ok(NativeState::Failed {
                job: self.jobs[&h.job_id].clone(),
                detail: "software cancellation terminal".into(),
            });
        }
        Ok(NativeState::Completed {
            job: self.jobs[&h.job_id].clone(),
        })
    }
    fn cancel(&mut self, _: &NativeHandle) -> Result<()> {
        self.trace.lock().unwrap().cancelled += 1;
        Ok(())
    }
    fn reconcile(&mut self, _id: &str, _input: &Value) -> Result<Reconciliation> {
        if self.fault == "recover_completed" {
            let (id, job) = self.jobs.first_key_value().unwrap();
            return Ok(Reconciliation::Completed {
                handle: NativeHandle { job_id: id.clone() },
                job: job.clone(),
            });
        }
        Ok(Reconciliation::NeverStarted)
    }
}
struct Model {
    trace: Arc<Mutex<Trace>>,
    fault: &'static str,
}
impl ModelProvider for Model {
    fn describe(&self) -> Value {
        json!({"name":"software-fixture","context_tokens":if self.fault=="sixteen_targets" || self.fault=="topology16" || self.fault=="coupled16" {8192}else{32768},"output_tokens":200,"test_only":true,
            "last_request":self.trace.lock().unwrap().model_receipt,
            "prompt_preferred_bytes":if self.fault=="sixteen_targets" || self.fault=="topology16" || self.fault=="coupled16" {json!(9000)}else{Value::Null},
            "prompt_bytes_max":if self.fault=="byte_bound"{json!(9000)}else{Value::Null}})
    }
    fn warm(&mut self, _: &str, _: f64, _: &AtomicBool) -> Result<Value> {
        self.trace.lock().unwrap().warmed += 1;
        if self.fault == "warm" {
            return Err("Software unavailable provider".into());
        }
        Ok(json!({"software_fixture":true}))
    }
    fn count_prompt(&mut self, _: &str, _: &str, _: &str, _: f64, _: &AtomicBool) -> Result<u32> {
        Ok(1000)
    }
    fn admit_prompt(
        &mut self,
        id: &str,
        system: &str,
        user: &str,
        seconds: f64,
        stop: &AtomicBool,
    ) -> Result<crate::ado_service::provider::PromptAdmission> {
        Ok(crate::ado_service::provider::PromptAdmission {
            tokens: if self.fault == "deferred_service" {
                None
            } else {
                Some(self.count_prompt(id, system, user, seconds, stop)?)
            },
            token_count_kind: if self.fault == "deferred_service" {
                "unavailable_until_terminal_server_reply"
            } else {
                "tokenizer_framed"
            },
            input_bytes: system.len() + user.len(),
        })
    }
    fn select(&mut self, id: &str, r: &ModelRequest, _: f64, stop: &AtomicBool) -> Result<ModelReply> {
        self.trace.lock().unwrap().selected += 1;
        if self.fault == "pre_inference_rejected" {
            self.trace.lock().unwrap().model_receipt = json!({"request_id":id,"completion":"rejected_before_inference",
                "elapsed_seconds":0.001,"prompt_tokens":null,"output_tokens":null,"inference_count":0,
                "http_error":{"status":400,"body_complete":true,"body":{"error":"explicit context rejection"}}});
            return Err("software fixture: complete pre-inference rejection".into());
        }
        if self.fault == "context_overflow" && self.trace.lock().unwrap().selected == 1 {
            self.trace.lock().unwrap().model_receipt = json!({"request_id":id,"completion":"observed_terminal_rejected",
                "terminal_observed":true,"elapsed_seconds":0.001,"prompt_tokens":3834,"output_tokens":44,
                "retryable_prompt_context":true,"terminal_response":{"done":true,"message":{"content":"retained context rejection"}}});
            return Err("prompt_context_allowance_exceeded:3834+200+64>4096".into());
        }
        if self.fault == "terminal_rejected" {
            self.trace.lock().unwrap().model_receipt = json!({"request_id":id,"completion":"observed_terminal_rejected",
                "terminal_observed":true,"elapsed_seconds":0.001,"prompt_tokens":3900,"output_tokens":32,
                "terminal_response":{"done":true,"message":{"content":"retained invalid model content"}}});
            return Err("software fixture: observed terminal exceeds allowance".into());
        }
        if self.fault == "service_unknown" {
            return Err("software fixture: shared service inference completion unknown".into());
        }
        let user: Value = serde_json::from_str(&r.user).unwrap();
        assert!(user["parent"]["topology"]["faces"].is_object());
        assert_eq!(user["parent"]["measurements"]["reference_ohm"], 50.0);
        assert!(!user["parent"]["measurements"]["rows"].as_array().unwrap().is_empty());
        let chosen = if self.fault=="coupled16" && user["search_lane"]["name"]=="removal" {
            user["experiments"].as_array().unwrap().iter().find(|e|e[1]=="remove_run").unwrap()[0].clone()
        }else{user["experiments"][0][0].clone()};
        let reference = if self.fault == "point_fields" {
            assert_eq!(user["point_fields"]["rows"].as_array().unwrap().len(), 1);
            assert_eq!(
                user["point_fields"]["native_run_id"],
                "00000000000000000000000000000001"
            );
            "r2"
        } else {
            "r1"
        };
        let content = if self.fault.starts_with("invalid_reply") {
            "{}".into()
        } else {
            json!({"experiment_id":chosen,"evidence_refs":[reference],"explanation":"Measured response motivates the listed test"}).to_string()
        };
        if self.fault == "stop_after_choice" {stop.store(true,Ordering::Release);}
        Ok(ModelReply {
            content,
            done_reason: "stop".into(),
            model: "software-fixture".into(),
            elapsed_seconds: 0.001,
            prompt_tokens: 1000,
            output_tokens: 32,
            receipt: json!({"software_fixture":true}),
        })
    }
    fn close(&mut self) -> Value {
        self.trace.lock().unwrap().closed += 1;
        json!({"cleanup_verified":self.fault!="close"&&self.fault!="service_unknown","software_fixture":true})
    }
}
fn run(fault: &'static str) -> (PathBuf, Finished, Arc<Mutex<Trace>>) {
    let root = root(fault);
    let mut cmd = command();
    if fault == "stop_after_baseline_one_call" {
        cmd.budget.max_model_calls = 2;
    }
    if fault == "stop_after_baseline_two_bands" || (fault.starts_with("topology") || fault=="coupled16") {
        let frequencies=cmd.input["scene"]["frequencies_hz"].as_array().unwrap();
        let first=frequencies.first().unwrap().as_f64().unwrap() as u64;
        let last=frequencies.last().unwrap().as_f64().unwrap() as u64;
        cmd.objective.targets=vec![scoring::Target{id:"low".into(),frequency_hz:first,threshold_db:-10.},scoring::Target{id:"high".into(),frequency_hz:last,threshold_db:-10.}];
        cmd.input["scene"]["targets"]=json!([{"id":"low","start_hz":first,"stop_hz":first,"max_s11_db":-10.,"weight":1.},{"id":"high","start_hz":last,"stop_hz":last,"max_s11_db":-10.,"weight":1.}]);
    }
    if fault.starts_with("topology") || fault=="coupled16" {
        cmd.search.beam_width=4;cmd.search.max_rounds=4;cmd.search.stop_when_targets_met=false;
        cmd.budget.max_design_evaluations=7;cmd.budget.max_native_forwards=847;cmd.budget.max_model_calls=12;
        cmd.budget.max_active_seconds=4800.;
        cmd.input["scene"]["provenance"]["support_model"]=json!("four_wall_open_top");
        cmd.input["scene"]["conductors"].as_array_mut().unwrap().retain(|r|!r["id"].as_str().unwrap().starts_with("top:"));
        cmd.input["candidate"]["conductor_ids"]=json!((2..8).map(|v|format!("front:5:{v}")).collect::<Vec<_>>());
    }
    if fault == "point_fields" {
        let mut observer =
            metaclaw_studio::antenna_fields::demo_observer(&cmd.input["scene"]).unwrap();
        observer["frequencies_hz"] = json!([2450000000u64]);
        cmd.input["settings"]["field_observer"] = observer;
    }
    if fault == "invalid_reply_stop" {
        cmd.model.invalid_reply_policy = "stop".into();
    }
    if fault == "byte_bound" {
        cmd.goal_text = "g".repeat(3500);
    }
    if fault == "sixteen_targets" || fault == "topology16" || fault == "coupled16" {
        cmd.search.max_prompt_experiments=16;
        let frequencies = [2400000000u64,2412500000,2425000000,2437500000,2450000000,2462500000,2475000000,2483500000,
            5150000000,5250000000,5350000000,5450000000,5550000000,5650000000,5750000000,5850000000];
        cmd.input["scene"]["frequencies_hz"] = json!(frequencies);
        cmd.input["scene"]["targets"] = json!([
            {"id":"wifi24","start_hz":2400000000u64,"stop_hz":2483500000u64,"max_s11_db":-10.,"weight":1.},
            {"id":"wifi5","start_hz":5150000000u64,"stop_hz":5850000000u64,"max_s11_db":-10.,"weight":1.}]);
        cmd.objective.targets = frequencies.iter().enumerate().map(|(i, &frequency_hz)| scoring::Target {
            id: format!("wifi-target-{i:02}"), frequency_hz, threshold_db: -10. }).collect();
        cmd.input["settings"]["field_observer"] = metaclaw_studio::antenna_fields::demo_observer(&cmd.input["scene"]).unwrap();
        cmd.input["settings"]["field_observer"]["frequencies_hz"] = json!(frequencies);
        cmd.goal_text = "Four-wall open-top dual Wi-Fi antenna; retain PCB, feed, material laws, source and mesh. Improve every declared measured target below -10 dB; no guarantee between sampled frequencies.".into();
    }
    if fault=="topology16" {
        cmd.search.max_rounds=1;
        cmd.input["candidate"]["conductor_ids"]=json!((1..9).flat_map(|v|(1..9).filter_map(move |u|{
            let id=format!("front:{u}:{v}");(!["front:4:1","front:5:1"].contains(&id.as_str())).then_some(id)
        })).collect::<Vec<_>>());
    }
    if fault=="coupled16" {
        cmd.search.max_rounds=2;
        cmd.input["candidate"]["conductor_ids"]=json!(["front:6:1","back:2:5","back:3:5","back:4:5"]);
    }
    let mut journal = Journal::open(&root.join("journal"), &cmd).unwrap();
    let mut record = Record::new("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    if fault.starts_with("topology") || fault=="coupled16" {
        let policy=if fault=="coupled16" {super::super::parent_policy::Policy::admit_coupled(&cmd.objective,&cmd.input["scene"]["targets"],4).unwrap()}
            else{super::super::parent_policy::Policy::admit_topology(&cmd.objective,&cmd.input["scene"]["targets"],4).unwrap()};
        record.decisions.push(super::super::parent_policy::activation(&policy,0,0,"c000000"));
    }
    journal.append(None, record.value()).unwrap();
    let trace = Arc::new(Mutex::new(Trace::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let bridge = Bridge {
        journal: root.join("journal"),
        trace: trace.clone(),
        jobs: BTreeMap::new(),
        fault,
        stop: stop.clone(),
    };
    let model = Model {
        trace: trace.clone(),
        fault,
    };
    let result = controller(
        journal,
        record.clone(),
        Box::new(bridge),
        Box::new(model),
        stop,
        Arc::new(Mutex::new(Arc::new(record))),
        false,
    );
    (root, result, trace)
}
#[test]
fn topology_controller_freezes_policy_rotates_lanes_and_preserves_source_and_budget() {
    let (path,finished,trace)=run("topology");
    assert_eq!(finished.record.status,"completed","{:?}",finished.record.reason);
    assert_eq!(finished.record.reason.as_deref(),Some("max_rounds"));
    assert_eq!(finished.record.budget.design_evaluations,5);
    assert_eq!(finished.record.budget.native_forwards,605);
    assert_eq!(finished.record.budget.model_calls,5);
    assert_eq!(finished.record.cleanup["cleanup_verified"],true);
    let rows=finished.record.decisions.iter().filter(|r|r["accepted"]==true).collect::<Vec<_>>();
    assert_eq!(rows.len(),4);
    let cat=Catalogue::from_input(&trace.lock().unwrap().submitted[0]).unwrap();
    for (i,row) in rows.iter().enumerate() {
        assert_eq!(row["search_lane"]["revision"],"dual_wifi_topology/1");
        assert_eq!(row["search_lane"]["lane"],["removal","reroute","absolute_path","all_edits"][i]);
        let user:Value=serde_json::from_str(row["prompt"]["user_text"].as_str().unwrap()).unwrap();
        assert_eq!(user["search_lane"]["name"],row["search_lane"]["lane"]);
        assert_eq!(row["parent_selection"]["revision"],"dual_wifi_topology/1");
    }
    let trace=trace.lock().unwrap();
    assert_eq!(trace.submitted.len(),5);
    for submitted in &trace.submitted {
        assert_eq!(submitted["scene"],trace.submitted[0]["scene"]);
        assert_eq!(submitted["settings"],trace.submitted[0]["settings"]);
        let ids:Vec<String>=serde_json::from_value(submitted["candidate"]["conductor_ids"].clone()).unwrap();
        cat.validate_finite_edge_connected(&ids).unwrap();
    }
    drop(trace);drop(finished);cleanup(path);
}
#[test]
fn topology_sixteen_target_prompt_keeps_native_rf_fields_and_structural_menu() {
    let (path,finished,_)=run("topology16");
    assert_eq!(finished.record.status,"completed","{:?}",finished.record.reason);
    let row=finished.record.decisions.iter().find(|r|r["accepted"]==true).unwrap();
    let user:Value=serde_json::from_str(row["prompt"]["user_text"].as_str().unwrap()).unwrap();
    assert_eq!(row["prompt"]["point_field_rows_shown"],16);
    assert_eq!(user["experiments"].as_array().unwrap().len(),16,"{:?}",row["prompt"]["input_bytes"]);
    assert_eq!(user["search_lane"]["name"],"removal");
    assert_eq!(user["point_fields"]["native_run_id"],finished.record.candidates[0].point_field_feedback.as_ref().unwrap().native_run_id);
    assert_eq!(finished.record.budget.native_forwards,32);
    assert_eq!(finished.record.budget.design_evaluations,2);
    drop(finished);cleanup(path);
}
#[test]
fn coupled_sixteen_target_prompt_preserves_component_roles_and_bounded_choices() {
    let (path,finished,trace)=run("coupled16");
    assert_eq!(finished.record.status,"completed","{:?}",finished.record.reason);
    let row=finished.record.decisions.iter().find(|r|r["accepted"]==true).unwrap();
    let user:Value=serde_json::from_str(row["prompt"]["user_text"].as_str().unwrap()).unwrap();
    assert_eq!(user["parent"]["components"]["active_selected_tiles"],1);
    assert_eq!(user["parent"]["components"]["passive"].as_array().unwrap().len(),1);
    assert!(user["experiments"].as_array().unwrap().len()<=16);
    assert_eq!(row["search_lane"]["revision"],"dual_wifi_coupled_topology/1");
    assert_eq!(finished.record.budget.native_forwards,48);
    assert_eq!(finished.record.budget.design_evaluations,3);
    assert_eq!(trace.lock().unwrap().submitted.len(),3);
    let second=finished.record.decisions.iter().filter(|r|r["accepted"]==true).nth(1).unwrap();
    assert!(second["prompt"]["reply_max_bytes"].as_u64().unwrap()<=200);
    let user:Value=serde_json::from_str(second["prompt"]["user_text"].as_str().unwrap()).unwrap();
    assert_eq!(user["search_lane"]["name"],"passive_coupling");
    assert!(user["experiments"].as_array().unwrap().iter().any(|e|e[1]=="tune_passive"));
    for e in user["experiments"].as_array().unwrap() {
        if e[1]=="tune_passive" {
            let description=user["passive_edits"].as_array().unwrap().iter().find(|p|p[0]==e[0]).unwrap()[1].as_str().unwrap();
            assert!(description.contains("strip:")&&description.contains(" to strip:")&&description.contains(":n"),"{description}");
        }
    }
    assert_eq!(user["parent"]["measurements"]["rows"].as_array().unwrap().len(),16);
    assert_eq!(second["prompt"]["point_field_rows_shown"],16);
    let parent=finished.record.candidates.iter().find(|c|c.id==second["parent_id"].as_str().unwrap()).unwrap();
    assert_eq!(user["point_fields"]["native_run_id"],parent.point_field_feedback.as_ref().unwrap().native_run_id);
    drop(finished);cleanup(path);
}
#[test]
fn explicit_topology_creation_binds_policy_before_admission_and_rejects_id_reinterpretation() {
    explicit_topology_creation_fixture(false);
}
#[test]
fn explicit_coupled_creation_binds_policy_before_admission_and_rejects_id_reinterpretation() {
    explicit_topology_creation_fixture(true);
}
fn explicit_topology_creation_fixture(coupled:bool) {
    let path=root("topology-start");let trace=Arc::new(Mutex::new(Trace::default()));
    let config:Config=serde_json::from_value(json!({"root":path,"enabled":true,"max_campaigns":8,
        "model_service":{"provider":"ollama","model":"software-fixture","base_url":"http://127.0.0.1:1","remote":null}})).unwrap();
    let bridge=Bridge{journal:path.join("unused"),trace:trace.clone(),jobs:BTreeMap::new(),fault:"admit_rejected",stop:Arc::new(AtomicBool::new(false))};
    let mut service=Service::open(config,Box::new(bridge)).unwrap();
    let mut cmd=command();cmd.search.beam_width=4;
    cmd.input["scene"]["provenance"]["support_model"]=json!("four_wall_open_top");
    cmd.input["scene"]["conductors"].as_array_mut().unwrap().retain(|r|!r["id"].as_str().unwrap().starts_with("top:"));
    cmd.input["candidate"]["conductor_ids"]=if coupled {json!(["back:2:5","back:3:5","back:4:5"])}else{json!(["front:5:2"])};
    let hz=cmd.input["scene"]["frequencies_hz"].as_array().unwrap();
    let a=hz.first().unwrap().as_f64().unwrap() as u64;let b=hz.last().unwrap().as_f64().unwrap() as u64;
    cmd.objective.targets=vec![scoring::Target{id:"low".into(),frequency_hz:a,threshold_db:-10.},scoring::Target{id:"high".into(),frequency_hz:b,threshold_db:-10.}];
    cmd.input["scene"]["targets"]=json!([{"id":"low","start_hz":a,"stop_hz":a,"max_s11_db":-10.,"weight":1.},{"id":"high","start_hz":b,"stop_hz":b,"max_s11_db":-10.,"weight":1.}]);
    let id="a".repeat(32);
    if coupled {service.start_coupled_topology(&id,cmd.clone()).unwrap();}else{service.start_dual_wifi_topology(&id,cmd.clone()).unwrap();}
    let campaign=path.join("campaigns").join(&id);
    let binding=regular_json(&campaign.join("model-service-binding.json"),16384).unwrap();
    assert_eq!(binding["execution_policy"]["policy"]["revision"],if coupled{"dual_wifi_coupled_topology/1"}else{"dual_wifi_topology/1"});
    let deadline=Instant::now()+Duration::from_secs(20);
    while service.active.is_some()&&Instant::now()<deadline {service.poll().unwrap();thread::sleep(Duration::from_millis(10));}
    assert!(service.active.is_none());
    let record=service.status(&id).unwrap();assert_eq!(record["status"],"failed");
    assert!(record["reason"].as_str().unwrap().contains("Software-only admission refusal"));
    assert_eq!(record["budget"]["model_calls"],0);assert_eq!(record["budget"]["design_evaluations"],0);
    assert_eq!(record["decisions"][0],binding["execution_policy"]);
    if coupled {
        assert_eq!(service.start_coupled_topology(&id,cmd.clone()).unwrap(),record);
        assert!(service.start_dual_wifi_topology(&id,cmd.clone()).unwrap_err().contains("different execution policy"));
    }else{
        assert_eq!(service.start_dual_wifi_topology(&id,cmd.clone()).unwrap(),record);
        assert!(service.start_coupled_topology(&id,cmd.clone()).unwrap_err().contains("different execution policy"));
    }
    assert!(service.start_with_id(&id,cmd).unwrap_err().contains("different execution policy"));
    assert!(trace.lock().unwrap().submitted.is_empty());
    drop(service);cleanup(path);
}
#[test]
fn configured_service_deferred_count_keeps_actual_reply_counts_and_unknown_charge() {
    let (root, finished, trace) = run("deferred_service");
    assert_eq!(
        finished.record.status, "completed",
        "{:?}",
        finished.record.reason
    );
    let d = &finished.record.decisions[0];
    assert_eq!(d["prompt"]["tokens"], Value::Null);
    assert_eq!(
        d["prompt"]["token_count_kind"],
        "unavailable_until_terminal_server_reply"
    );
    assert_eq!(d["reply"]["prompt_tokens"], 1000);
    assert_eq!(d["reply"]["output_tokens"], 32);
    assert_eq!(finished.record.budget.model_calls, 2);
    assert_eq!(trace.lock().unwrap().selected, 1);
    drop(finished);
    cleanup(root);
    let (root, finished, trace) = run("service_unknown");
    // The retained model budget settles an unanswered attempt as a charged
    // loss. The separate service ownership gate remains blocked by cleanup.
    assert_eq!(finished.record.status, "cleanup_failed");
    assert!(finished.record.budget.pending.is_none());
    assert!(finished.record.budget.charged_seconds >= 120.);
    assert_eq!(finished.record.budget.model_calls, 2);
    assert_eq!(finished.record.budget.native_forwards, 121);
    assert_eq!(finished.record.cleanup["cleanup_verified"], false);
    assert_eq!(trace.lock().unwrap().selected, 1);
    drop(finished);
    cleanup(root);
}

#[test]
fn pre_inference_rejection_charges_call_without_leaving_unknown_owner_or_edit() {
    let (root, finished, trace)=run("pre_inference_rejected");
    assert_eq!(finished.record.status,"failed");
    assert_eq!(finished.record.cleanup["cleanup_verified"],true);
    assert!(finished.record.budget.pending.is_none());
    assert_eq!(finished.record.budget.model_calls,2);
    assert_eq!(finished.record.decisions.len(),1);
    assert_eq!(finished.record.decisions[0]["completion"],"rejected_before_inference");
    assert_eq!(finished.record.decisions[0]["reply"]["inference_count"],0);
    assert_eq!(trace.lock().unwrap().selected,1);
    assert_eq!(finished.record.candidates.len(),1);
    drop(finished);cleanup(root);
}

#[test]
fn observed_terminal_rejection_is_saved_and_charged_without_unknown_or_an_edit() {
    let (root, finished, trace) = run("terminal_rejected");
    assert_eq!(
        finished.record.status, "failed",
        "{:?}",
        finished.record.reason
    );
    assert!(
        finished
            .record
            .reason
            .as_ref()
            .unwrap()
            .contains("Completed model reply rejected")
    );
    assert_eq!(finished.record.decisions.len(), 1);
    let decision = &finished.record.decisions[0];
    assert_eq!(decision["completion"], "observed_terminal_rejected");
    assert_eq!(
        decision["reply"]["terminal_response"]["message"]["content"],
        "retained invalid model content"
    );
    assert_eq!(decision["reply"]["prompt_tokens"], 3900);
    assert!(finished.record.budget.pending.is_none());
    assert!(finished.record.budget.charged_seconds < 120.);
    assert_eq!(finished.record.cleanup["cleanup_verified"], true);
    assert_eq!(trace.lock().unwrap().submitted.len(), 1);
    assert_eq!(trace.lock().unwrap().selected, 1);
    drop(finished);
    cleanup(root);
}

#[test]
fn observed_context_overflow_charges_rejected_call_then_repairs_smaller_prompt() {
    let (root, finished, trace) = run("context_overflow");
    assert_eq!(
        finished.record.status, "completed",
        "{:?}",
        finished.record.reason
    );
    assert_eq!(finished.record.decisions.len(), 2);
    let rejected = &finished.record.decisions[0];
    let repaired = &finished.record.decisions[1];
    assert_eq!(rejected["reply"]["prompt_tokens"], 3834);
    assert_eq!(rejected["reply"]["output_tokens"], 44);
    assert_eq!(rejected["accepted"], false);
    assert_eq!(repaired["accepted"], true);
    assert_ne!(rejected["request_id"], repaired["request_id"]);
    let first: Value =
        serde_json::from_str(rejected["prompt"]["user_text"].as_str().unwrap()).unwrap();
    let next: Value =
        serde_json::from_str(repaired["prompt"]["user_text"].as_str().unwrap()).unwrap();
    assert!(
        next["experiments"].as_array().unwrap().len()
            < first["experiments"].as_array().unwrap().len()
    );
    assert_eq!(next["parent"], first["parent"]);
    assert_eq!(finished.record.budget.model_calls, 3);
    assert_eq!(trace.lock().unwrap().selected, 2);
    assert_eq!(trace.lock().unwrap().submitted.len(), 2);
    assert_eq!(finished.record.cleanup["cleanup_verified"], true);
    assert!(finished.record.candidates[0].rf_feedback.is_some());
    assert!(finished.record.budget.pending.is_none());
    drop(finished);
    cleanup(root);
}

#[test]
fn byte_bounded_prompt_uses_smaller_menu_before_model_admission() {
    let (root, finished, _) = run("byte_bound");
    assert_eq!(
        finished.record.status, "completed",
        "{:?}",
        finished.record.reason
    );
    let prompt = &finished.record.decisions[0]["prompt"];
    assert!(prompt["reduction_level"].as_u64().unwrap() > 0);
    assert!(prompt["input_bytes"].as_u64().unwrap() <= 9000);
    drop(finished);
    cleanup(root);
}
#[test]
fn sixteen_target_prompt_preserves_every_criterion_rf_and_point_field_under_nine_kibibytes() {
    let (root, finished, trace) = run("sixteen_targets");
    assert_eq!(finished.record.status, "completed", "{:?}", finished.record.reason);
    let prompt = &finished.record.decisions[0]["prompt"];
    assert!(prompt["input_bytes"].as_u64().unwrap() <= 9000);
    let user: Value = serde_json::from_str(prompt["user_text"].as_str().unwrap()).unwrap();
    assert_eq!(user["numeric_display"]["significant_digits"],6);
    assert_eq!(user["experiments"].as_array().unwrap().len(),16);
    assert!(user["experiments"].as_array().unwrap().iter().all(|row| !row[3].as_str().unwrap().is_empty()));
    let measured = &user["parent"]["measurements"];
    let parent = &finished.record.candidates[0];
    let score = parent.score.as_ref().unwrap();
    assert_eq!(measured["rows"].as_array().unwrap().len(), 16);
    assert_eq!(user["point_fields"]["rows"].as_array().unwrap().len(), 16);
    for (i, target) in score.targets.iter().enumerate() {
        let row = &measured["rows"][i];
        assert_eq!(row[0], target.id); assert_eq!(row[1], target.frequency_hz);
        assert_eq!(row[2], target.sample_hz); assert_eq!(row[3], search_context::display_number(target.s11_db).unwrap());
        assert_eq!(row[4], target.threshold_db);
        let rf = &parent.rf_feedback.as_ref().unwrap().rows[i];
        assert_eq!(row[5], search_context::display_number(rf.s11[0]).unwrap()); assert_eq!(row[6], search_context::display_number(rf.s11[1]).unwrap());
        assert_eq!(row[7], search_context::display_number(rf.impedance_ohm[0]).unwrap()); assert_eq!(row[8], search_context::display_number(rf.impedance_ohm[1]).unwrap());
        assert_eq!(user["point_fields"]["rows"][i][1], target.frequency_hz);
        let field = &parent.point_field_feedback.as_ref().unwrap().observed_targets[i];
        let field_row = &user["point_fields"]["rows"][i];
        assert_eq!(field_row[2], search_context::display_number(field.e_peak_v_per_m.magnitude).unwrap());
        assert_eq!(field_row[3], field.e_peak_v_per_m.point_id);
        assert_eq!(field_row[4], search_context::display_number(field.h_peak_a_per_m.magnitude).unwrap());
        assert_eq!(field_row[5], field.h_peak_a_per_m.point_id);
        assert_eq!(user["point_fields"]["point_positions_m"][&field.e_peak_v_per_m.point_id], json!(field.e_peak_v_per_m.position_m));
        assert_eq!(user["point_fields"]["point_positions_m"][&field.h_peak_a_per_m.point_id], json!(field.h_peak_a_per_m.position_m));
    }
    assert_eq!(measured["objective"], score.objective);
    assert_eq!(measured["all_met"], score.all_met);
    assert_eq!(trace.lock().unwrap().selected, 1);
    drop(finished); cleanup(root);
}
#[test]
fn software_full_round_charges_before_each_dispatch_and_records_model_selected_edit() {
    let (root, finished, trace) = run("normal");
    assert_eq!(
        finished.record.status, "completed",
        "{:?}",
        finished.record.reason
    );
    assert_eq!(finished.record.budget.design_evaluations, 2);
    assert_eq!(finished.record.budget.native_forwards, 242);
    assert_eq!(finished.record.budget.model_calls, 2);
    assert_eq!(finished.record.decisions.len(), 1);
    assert_eq!(finished.record.decisions[0]["accepted"], true);
    assert_eq!(
        finished.record.field_selection,
        "no_parent_regional_field_evidence"
    );
    assert_eq!(finished.record.qualification, "not_performed");
    let t = trace.lock().unwrap();
    assert_eq!(t.submitted.len(), 2);
    assert_eq!(t.selected, 1);
    assert_eq!(t.warmed, 1);
    assert_eq!(t.closed, 1);
    assert_eq!(t.submitted[0]["scene"], t.submitted[1]["scene"]);
    assert_eq!(t.submitted[0]["settings"], t.submitted[1]["settings"]);
    assert_ne!(
        t.submitted[0]["candidate"]["conductor_ids"],
        t.submitted[1]["candidate"]["conductor_ids"]
    );
    drop(t);
    drop(finished);
    cleanup(root);
}
#[test]
fn exact_parent_point_feedback_is_durable_and_citable_without_regional_claim() {
    let (root, finished, trace) = run("point_fields");
    assert_eq!(
        finished.record.status, "completed",
        "{:?}",
        finished.record.reason
    );
    let parent = finished.record.candidates[0]
        .point_field_feedback
        .as_ref()
        .unwrap();
    assert_eq!(parent.native_run_id, "00000000000000000000000000000001");
    assert_eq!(parent.candidate_id, "c000000");
    let decision = &finished.record.decisions[0];
    assert_eq!(decision["accepted"], true);
    assert_eq!(decision["prompt"]["point_field_rows_shown"], 1);
    assert_eq!(decision["prompt"]["field_rows_shown"], 0);
    assert_eq!(decision["field_use"], "current_parent_point_fields_cited");
    assert_eq!(decision["validation"]["field_refs_cited"], json!([]));
    assert_eq!(
        decision["point_field_refs_cited"][0],
        "point-field:c000000:00000000000000000000000000000001:2450000000"
    );
    assert_eq!(
        finished.record.field_selection,
        "no_parent_regional_field_evidence"
    );
    assert_eq!(trace.lock().unwrap().submitted.len(), 2);
    drop(finished);
    cleanup(root);
}
#[test]
fn recovered_point_feedback_must_match_original_native_values() {
    let (root, finished, _) = run("point_fields");
    let cmd: Command =
        serde_json::from_value(regular_json(&root.join("journal/command.json"), 8 << 20).unwrap())
            .unwrap();
    let journal = Journal::open(&root.join("journal"), &cmd).unwrap();
    let snapshot = Arc::new(Mutex::new(Arc::new(finished.record.clone())));
    let mut runner = Runner {
        journal,
        record: finished.record,
        bridge: finished.bridge,
        model: finished.model,
        stop: Arc::new(AtomicBool::new(false)),
        pause: Arc::new(AtomicBool::new(false)),
        snapshot,
        clock: Instant::now(),
        prior_provider_cleanup_unknown: false,
    };
    runner.validate_recovery().unwrap();
    let original_rf = runner.record.candidates[0].rf_feedback.clone();
    runner.record.candidates[0]
        .rf_feedback
        .as_mut()
        .unwrap()
        .rows[0]
        .impedance_ohm[0] += 1.;
    assert!(
        runner
            .validate_recovery()
            .unwrap_err()
            .contains("Retained RF feedback differs")
    );
    runner.record.candidates[0].rf_feedback = original_rf;
    runner.record.candidates[0]
        .point_field_feedback
        .as_mut()
        .unwrap()
        .observed_targets[0]
        .e_peak_v_per_m
        .magnitude *= 2.;
    assert!(
        runner
            .validate_recovery()
            .unwrap_err()
            .contains("Retained point feedback differs")
    );
    let Runner { journal, .. } = runner;
    journal.close().unwrap();
    cleanup(root);
}

#[test]
fn stop_after_model_choice_does_not_launch_or_charge_another_native_design() {
    let (path,finished,trace)=run("stop_after_choice");
    assert_eq!(finished.record.status,"stopped");
    assert_eq!(finished.record.cleanup["cleanup_verified"],true);
    assert_eq!(finished.record.candidates.len(),1);
    assert_eq!(finished.record.decisions.len(),1);
    assert_eq!(finished.record.budget.design_evaluations,1);
    assert_eq!(finished.record.budget.model_calls,2);
    assert!(finished.record.budget.pending.is_none());
    assert_eq!(trace.lock().unwrap().submitted.len(),1);
    drop(finished);cleanup(path);
}

#[test]
fn clean_resume_refuses_a_budget_that_can_only_warm_the_model() {
    let (path, finished, trace) = run("stop_after_baseline_one_call");
    assert_eq!(finished.record.status,"stopped");
    assert_eq!(finished.record.budget.model_calls,1);
    let before=finished.record.value();drop(finished);
    let cmd:Command=serde_json::from_value(regular_json(&path.join("journal/command.json"),8<<20).unwrap()).unwrap();
    let mut journal=Journal::open(&path.join("journal"),&cmd).unwrap();
    let sequence=journal.sequence();
    let mut record:Record=serde_json::from_value(journal.record().clone()).unwrap();
    assert!(prepare_clean_resume(&mut journal,&mut record).is_err());
    assert_eq!(journal.sequence(),sequence);
    assert_eq!(record.value(),before);
    assert_eq!(trace.lock().unwrap().warmed,1);
    journal.close().unwrap();cleanup(path);
}

pub(super) fn stopped_channel_resume_fixture(path:&Path,bridge:Box<dyn EvaluationBridge>)->(Service,Value) {
    let (campaign,finished,_)=run("stop_after_baseline");
    let original=finished.record.value();let id=finished.record.id.clone();drop(finished);
    fs::create_dir_all(path.join("campaigns")).unwrap();
    fs::rename(campaign,path.join("campaigns").join(&id)).unwrap();
    let config:Config=serde_json::from_value(json!({"root":path,"enabled":true,"max_campaigns":8})).unwrap();
    let mut service=Service::open(config,bridge).unwrap();
    // This provider is constructed, never contacted: native-owner refusal must
    // precede warmup. Port1 cannot accidentally reach the user's Ollama server.
    service.configure_model_service(Some(crate::lens_model::Selection {
        provider:"ollama".into(),model:"software-fixture".into(),base_url:"http://127.0.0.1:1".into(),remote:None,
    })).unwrap();
    crate::atomic_json_new(&path.join("campaigns").join(id).join("model-service-binding.json"),&service.model.binding().unwrap()).unwrap();
    (service,original)
}

#[test]
fn resumed_admission_budget_refusal_does_not_warm_or_resolve_baseline() {
    let (path,finished,trace)=run("stop_after_baseline");
    let original=finished.record.value();drop(finished);
    let cmd:Command=serde_json::from_value(regular_json(&path.join("journal/command.json"),8<<20).unwrap()).unwrap();
    let mut journal=Journal::open(&path.join("journal"),&cmd).unwrap();
    let mut record:Record=serde_json::from_value(journal.record().clone()).unwrap();
    prepare_clean_resume(&mut journal,&mut record).unwrap();
    let before=record.budget.clone();
    assert!(preview_resume_budget(&journal,&record,cmd.budget.max_native_forwards).is_err());
    assert_eq!(record.budget,before);assert_eq!(*journal.state(),before);
    assert_eq!(record.value()["candidates"],original["candidates"]);
    assert_eq!(trace.lock().unwrap().warmed,1);assert_eq!(trace.lock().unwrap().submitted.len(),1);
    journal.close().unwrap();cleanup(path);
}

#[test]
fn clean_stopped_restart_resume_preserves_history_and_budget_without_baseline_resolve() {
    let (path, finished, trace) = run("stop_after_baseline");
    assert_eq!(finished.record.status, "stopped");
    assert_eq!(finished.record.cleanup["cleanup_verified"], true);
    assert_eq!(finished.record.budget.design_evaluations, 1);
    let original = finished.record.value();
    drop(finished);
    let cmd:Command=serde_json::from_value(regular_json(&path.join("journal/command.json"),8<<20).unwrap()).unwrap();
    let prefix=fs::read_dir(path.join("journal")).unwrap().map(|e|e.unwrap().path())
        .filter(|p|p.file_name().unwrap()!="owner.lock").map(|p|{let bytes=fs::read(&p).unwrap();(p,bytes)}).collect::<Vec<_>>();
    let mut journal=Journal::open(&path.join("journal"),&cmd).unwrap();
    let mut record:Record=serde_json::from_value(journal.record().clone()).unwrap();
    for status in ["completed","failed","manual_reconciliation","cleanup_failed","interrupted","running"] {
        let mut refused=record.clone();refused.status=status.into();
        assert!(prepare_clean_resume(&mut journal,&mut refused).is_err());
    }
    let mut unknown=record.clone();unknown.cleanup=json!({"cleanup_verified":false});
    assert!(prepare_clean_resume(&mut journal,&mut unknown).is_err());
    let mut exhausted=record.clone();exhausted.round=cmd.search.max_rounds;
    assert!(prepare_clean_resume(&mut journal,&mut exhausted).is_err());
    prepare_clean_resume(&mut journal,&mut record).unwrap();
    assert_eq!(record.budget,serde_json::from_value(original["budget"].clone()).unwrap());
    assert_eq!(record.value()["candidates"],original["candidates"]);
    assert_eq!(record.value()["decisions"],original["decisions"]);
    for (file,bytes) in prefix {assert_eq!(fs::read(file).unwrap(),bytes);}
    let mut jobs=BTreeMap::new();
    for (i,input) in trace.lock().unwrap().submitted.iter().enumerate() {
        let id=format!("{:032x}",i+1);jobs.insert(id.clone(),fixture_job(input,&id,0.5));
    }
    let stop=Arc::new(AtomicBool::new(false));
    let bridge=Bridge{journal:path.join("journal"),trace:trace.clone(),jobs,fault:"normal",stop:stop.clone()};
    let model=Model{trace:trace.clone(),fault:"normal"};
    let snapshot=Arc::new(Mutex::new(Arc::new(record.clone())));
    let resumed=controller(journal,record,Box::new(bridge),Box::new(model),stop,snapshot,true);
    assert_eq!(resumed.record.status,"completed","{:?}",resumed.record.reason);
    assert_eq!(resumed.record.budget.design_evaluations,2);
    assert_eq!(resumed.record.budget.native_forwards,242);
    assert_eq!(resumed.record.budget.model_calls,3); // original warm + new warm + new choice
    assert!(resumed.record.budget.active_seconds()>=original["budget"]["charged_seconds"].as_f64().unwrap());
    assert_eq!(resumed.record.value()["candidates"][0],original["candidates"][0]);
    assert_eq!(resumed.record.candidates[1].id,"c000001");
    let t=trace.lock().unwrap();assert_eq!(t.submitted.len(),2);assert_ne!(t.submitted[0]["candidate"],t.submitted[1]["candidate"]);
    assert_eq!(t.warmed,2);drop(t);drop(resumed);cleanup(path);
}

#[test]
#[ignore = "Explicit retained read-only RUN snapshot and command paths; no model or native dispatch"]
fn retained_dualwifi_prompt_preserves_sixteen_choices_and_exact_output_ownership() {
    let path=root("retained-prompt-only");
    let original:Record=serde_json::from_value(regular_json(Path::new(&std::env::var_os("METACLAW_ADO_PROMPT_SNAPSHOT").expect("RUN snapshot")),64<<20).unwrap()).unwrap();
    let request=regular_json(Path::new(&std::env::var_os("METACLAW_ADO_PROMPT_COMMAND").expect("frozen request")),8<<20).unwrap();
    let cmd:Command=serde_json::from_value(request["command"].clone()).unwrap();
    assert_eq!(cmd.objective.targets.len(),16);assert_eq!(cmd.search.max_prompt_experiments,16);
    let catalogue=Catalogue::from_input(&cmd.input).unwrap();
    let journal=Journal::open(&path.join("journal"),&cmd).unwrap();
    let trace=Arc::new(Mutex::new(Trace::default()));let stop=Arc::new(AtomicBool::new(false));
    let mut runner=Runner{journal,record:original.clone(),bridge:Box::new(Bridge{journal:path.join("journal"),trace:trace.clone(),jobs:BTreeMap::new(),fault:"unused",stop:stop.clone()}),model:Box::new(Model{trace:trace.clone(),fault:"sixteen_targets"}),stop,pause:Arc::new(AtomicBool::new(false)),snapshot:Arc::new(Mutex::new(Arc::new(original.clone()))),clock:Instant::now(),prior_provider_cleanup_unknown:false};
    let parents=original.decisions.iter().filter_map(|d|d["parent_id"].as_str()).collect::<BTreeSet<_>>();
    assert!(parents.len()>1);let mut evidence=vec![];
    for parent_id in parents {
        let parent=original.candidates.iter().find(|c|c.id==parent_id).unwrap();
        let full=catalogue.build(&parent.conductor_ids,&Limits::default()).unwrap();
        let legal=experiments(&full).unwrap();
        let (shown,omitted)=search_context::shortlist(&legal,16,42);
        let (_,context,receipt)=runner.prompt(parent,&shown,omitted,None,"retained-prompt-only").unwrap();
        let user:Value=serde_json::from_str(receipt["user_text"].as_str().unwrap()).unwrap();
        println!("parent={parent_id} actual_bytes={} level={} menu={}",receipt["input_bytes"],receipt["reduction_level"],context.experiment_ids.len());
        assert_eq!(context.experiment_ids.len(),16,"parent={parent_id}");
        assert_eq!(context.experiment_ids,shown.iter().map(|v|v.experiment_id.clone()).collect::<Vec<_>>());
        assert!(user["experiments"].as_array().unwrap().iter().all(|r|!r[3].as_str().unwrap().is_empty()));
        assert_eq!(receipt["reduction_level"],0);assert!(receipt["input_bytes"].as_u64().unwrap()<=9000);
        let rf=parent.rf_feedback.as_ref().unwrap();let fields=parent.point_field_feedback.as_ref().unwrap();
        assert_eq!(user["parent"]["measurements"]["native_run_id"],rf.native_run_id);
        assert_eq!(user["point_fields"]["native_run_id"],fields.native_run_id);
        assert_eq!(user["parent"]["measurements"]["all_met"],parent.score.as_ref().unwrap().all_met);
        assert_eq!(user["parent"]["measurements"]["rows"].as_array().unwrap().len(),16);
        assert_eq!(user["point_fields"]["rows"].as_array().unwrap().len(),16);
        for (i,target) in cmd.objective.targets.iter().enumerate(){
            let row=&user["parent"]["measurements"]["rows"][i];assert_eq!(row[0],target.id);assert_eq!(row[1],target.frequency_hz);assert_eq!(row[2],rf.rows[i].frequency_hz);assert_eq!(row[4],target.threshold_db);
            for (j,value) in [rf.rows[i].s11[0],rf.rows[i].s11[1],rf.rows[i].impedance_ohm[0],rf.rows[i].impedance_ohm[1]].iter().enumerate(){assert_eq!(row[j+5],search_context::display_number(*value).unwrap());}
            let field=&fields.observed_targets[i];let display=&user["point_fields"]["rows"][i];assert_eq!(display[1],field.frequency_hz);assert_eq!(display[3],field.e_peak_v_per_m.point_id);assert_eq!(display[5],field.h_peak_a_per_m.point_id);
            assert_eq!(display[2],search_context::display_number(field.e_peak_v_per_m.magnitude).unwrap());assert_eq!(display[4],search_context::display_number(field.h_peak_a_per_m.magnitude).unwrap());
            assert_eq!(user["point_fields"]["point_positions_m"][&field.e_peak_v_per_m.point_id],json!(field.e_peak_v_per_m.position_m));assert_eq!(user["point_fields"]["point_positions_m"][&field.h_peak_a_per_m.point_id],json!(field.h_peak_a_per_m.position_m));
        }
        evidence.push(json!({"parent":parent_id,"input_bytes":receipt["input_bytes"],"menu_count":16,"reduction_level":0,"field_rows":16,"target_rows":16,"numeric_display_significant_digits":6,"raw_rf_field_score_and_topology_unchanged":true}));
    }
    assert_eq!(runner.record.value(),original.value());
    assert_eq!(trace.lock().unwrap().selected,0);assert!(trace.lock().unwrap().submitted.is_empty());
    println!("RETAINED_PROMPT_EVIDENCE={}",serde_json::to_string(&evidence).unwrap());
    let Runner{journal,..}=runner;journal.close().unwrap();cleanup(path);
}
#[test]
fn software_unavailable_model_spends_no_native_and_unknown_submit_never_repeats() {
    for fault in ["warm", "submit_unknown"] {
        let (root, finished, trace) = run(fault);
        let t = trace.lock().unwrap();
        assert_eq!(t.submitted.len(), usize::from(fault == "submit_unknown"));
        assert_eq!(t.selected, 0);
        if fault == "submit_unknown" {
            assert_eq!(finished.record.status, "manual_reconciliation");
            assert!(finished.record.budget.pending.is_some());
            assert_eq!(finished.record.budget.native_forwards, 121);
        } else {
            assert_eq!(finished.record.budget.native_forwards, 0);
        }
        drop(t);
        drop(finished);
        cleanup(root);
    }
}
#[test]
fn software_cancel_and_provider_cleanup_failure_are_separate_terminal_outcomes() {
    let (root, finished, trace) = run("cancel");
    assert_eq!(finished.record.status, "stopped");
    assert_eq!(trace.lock().unwrap().cancelled, 1);
    assert!(finished.record.budget.pending.is_none());
    drop(finished);
    cleanup(root);
    let (root, finished, _) = run("close");
    assert_eq!(finished.record.status, "cleanup_failed");
    assert_eq!(finished.record.cleanup["cleanup_verified"], false);
    drop(finished);
    cleanup(root);
}
#[test]
fn software_invalid_replies_use_only_recorded_deterministic_fallback() {
    let (root, finished, trace) = run("invalid_reply");
    assert_eq!(
        finished.record.status, "completed",
        "{:?}",
        finished.record.reason
    );
    assert_eq!(trace.lock().unwrap().selected, 2);
    assert_eq!(finished.record.decisions.len(), 3);
    assert!(
        finished.record.decisions[2]
            .get("deterministic_fallback")
            .is_some()
    );
    assert_eq!(finished.record.budget.model_calls, 3);
    drop(finished);
    cleanup(root);
}

#[test]
fn explicit_stop_policy_retains_invalid_replies_and_never_dispatches_a_fallback() {
    let (root, finished, trace) = run("invalid_reply_stop");
    assert_eq!(finished.record.status, "failed");
    assert_eq!(finished.record.budget.design_evaluations, 1);
    assert_eq!(finished.record.budget.native_forwards, 121);
    assert_eq!(trace.lock().unwrap().submitted.len(), 1);
    assert_eq!(finished.record.decisions.len(), 2);
    assert!(
        finished
            .record
            .decisions
            .iter()
            .all(|d| d["accepted"] == false && d.get("deterministic_fallback").is_none())
    );
    assert!(
        finished
            .record
            .reason
            .as_ref()
            .unwrap()
            .contains("no fallback edit")
    );
    drop(finished);
    cleanup(root);
}

#[test]
fn software_recovery_of_charged_never_started_request_keeps_identity_without_submit() {
    let root = root("recover-never");
    let cmd = command();
    let mut journal = Journal::open(&root.join("journal"), &cmd).unwrap();
    let mut record = Record::new("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
    let cat = Catalogue::from_input(&cmd.input).unwrap();
    record.candidates.push(Candidate {
        id: "c000000".into(),
        parent: None,
        experiment: None,
        conductor_ids: vec![],
        mask_key: cat.key(&[]).unwrap(),
        handle: None,
        score: None,
        status: "pending".into(),
        native_accounting: None,
        point_field_feedback: None,
        rf_feedback: None,
    });
    let mut input = cmd.input.clone();
    input["candidate"]["id"] = json!("c000000");
    let request_id = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-eval-000000";
    let event = journal
        .state()
        .plan(
            &cmd.budget,
            Kind::Evaluation,
            request_id.into(),
            input.clone(),
            121,
        )
        .unwrap();
    record.budget = journal.state().fold(&cmd.budget, &event).unwrap().0;
    journal.append(Some(event), record.value()).unwrap();
    journal.close().unwrap();
    let journal = Journal::open(&root.join("journal"), &cmd).unwrap();
    let trace = Arc::new(Mutex::new(Trace::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let bridge = Bridge {
        journal: root.join("journal"),
        trace: trace.clone(),
        jobs: BTreeMap::new(),
        fault: "recover",
        stop: stop.clone(),
    };
    let model = Model {
        trace: trace.clone(),
        fault: "recover",
    };
    let result = controller(
        journal,
        record.clone(),
        Box::new(bridge),
        Box::new(model),
        stop,
        Arc::new(Mutex::new(Arc::new(record))),
        true,
    );
    assert_eq!(result.record.status, "manual_reconciliation");
    let op = &result.record.budget.pending.as_ref().unwrap().operation;
    assert_eq!(op.request_id, request_id);
    assert_eq!(op.payload, input);
    assert_eq!(result.record.budget.native_forwards, 121);
    assert_eq!(trace.lock().unwrap().submitted.len(), 0);
    assert_eq!(trace.lock().unwrap().warmed, 0);
    drop(result);
    cleanup(root);
}

#[test]
fn completed_pending_recovery_charges_once_and_never_resubmits_native() {
    let path = root("recover-completed");
    let cmd = command();
    let mut journal = Journal::open(&path.join("journal"), &cmd).unwrap();
    let mut record = Record::new(&"a".repeat(32));
    let cat = Catalogue::from_input(&cmd.input).unwrap();
    record.candidates.push(Candidate {
        id: "c000000".into(),
        parent: None,
        experiment: None,
        conductor_ids: vec![],
        mask_key: cat.key(&[]).unwrap(),
        handle: None,
        score: None,
        status: "pending".into(),
        native_accounting: None,
        point_field_feedback: None,
        rf_feedback: None,
    });
    let mut input = cmd.input.clone();
    input["candidate"]["id"] = json!("c000000");
    input["candidate"]["conductor_ids"] = json!([]);
    let rid = "retained-eval";
    let charge = journal
        .state()
        .plan(
            &cmd.budget,
            Kind::Evaluation,
            rid.into(),
            input.clone(),
            121,
        )
        .unwrap();
    record.budget = journal.state().fold(&cmd.budget, &charge).unwrap().0;
    journal.append(Some(charge), record.value()).unwrap();
    journal.close().unwrap();
    let journal = Journal::open(&path.join("journal"), &cmd).unwrap();
    let trace = Arc::new(Mutex::new(Trace::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let native_id = "1".repeat(32);
    let bridge = Bridge {
        journal: path.join("journal"),
        trace: trace.clone(),
        jobs: BTreeMap::from([(native_id.clone(), fixture_job(&input, &native_id, 0.25))]),
        fault: "recover_completed",
        stop: stop.clone(),
    };
    let mut runner = Runner {
        journal,
        record: record.clone(),
        bridge: Box::new(bridge),
        model: Box::new(Model {
            trace: trace.clone(),
            fault: "unused",
        }),
        stop,
        pause: Arc::new(AtomicBool::new(false)),
        snapshot: Arc::new(Mutex::new(Arc::new(record))),
        clock: Instant::now(),
        prior_provider_cleanup_unknown: false,
    };
    runner.validate_recovery().unwrap();
    assert!(runner.journal.state().pending.is_none());
    assert_eq!(runner.record.candidates[0].status, "evaluated");
    let budget = runner.journal.state().clone();
    runner.validate_recovery().unwrap();
    assert_eq!(*runner.journal.state(), budget);
    assert_eq!(budget.design_evaluations, 1);
    assert_eq!(budget.native_forwards, 121);
    assert!(trace.lock().unwrap().submitted.is_empty());
    assert_eq!(trace.lock().unwrap().warmed, 0);
    drop(runner);
    cleanup(path);
}

#[test]
fn explicit_parent_activation_is_readable_idempotent_and_recovers_only_exact_marker() {
    let (old_path,finished,_) = run("stop_after_baseline_two_bands");
    assert_eq!(finished.record.status,"stopped");let original=finished.record.value();drop(finished);
    let path=root("parent-policy-service");
    let trace=Arc::new(Mutex::new(Trace::default()));let stop=Arc::new(AtomicBool::new(false));
    let config:Config=serde_json::from_value(json!({"root":path,"enabled":true,"max_campaigns":8,
        "model_service":{"provider":"ollama","model":"software-fixture","base_url":"http://127.0.0.1:1","remote":null}})).unwrap();
    let bridge=Bridge{journal:path.join("unused"),trace:trace.clone(),jobs:BTreeMap::new(),fault:"unused",stop};
    let mut service=Service::open(config,Box::new(bridge)).unwrap();
    let id=original["id"].as_str().unwrap();let campaign=path.join("campaigns").join(id);fs::create_dir(&campaign).unwrap();
    fs::rename(old_path.join("journal"),campaign.join("journal")).unwrap();
    let command_bytes=fs::read(campaign.join("journal/command.json")).unwrap();
    let cmd:Command=serde_json::from_slice(&command_bytes).unwrap();
    let binding=service.model.binding().unwrap();crate::atomic_json_new(&campaign.join("model-service-binding.json"),&binding).unwrap();
    // Simulate a crash after the marker was made durable, before journal append.
    let policy=super::super::parent_policy::Policy::admit(&cmd.objective,&cmd.input["scene"]["targets"],cmd.search.beam_width as usize).unwrap();
    let parent=original["beam"].as_array().unwrap().first().and_then(Value::as_str).unwrap_or("c000000");
    let marker=super::super::parent_policy::activation(&policy,original["round"].as_u64().unwrap() as u32,original["budget"]["revision"].as_u64().unwrap(),parent);
    let mut marked=binding.clone();marked["execution_policy"]=marker.clone();
    fs::write(campaign.join("model-service-binding.json"),serde_json::to_vec(&marked).unwrap()).unwrap();
    assert!(service.resume(id).unwrap_err().contains("durable activation disagree"));
    assert!(service.active.is_none());assert!(trace.lock().unwrap().submitted.is_empty());
    let activated=service.activate_dual_band_exploration(id).unwrap();
    assert_eq!(activated["schema"],original["schema"]);assert_eq!(activated["status"],"stopped");
    for key in ["budget","candidates","beam","round","stagnant"] {assert_eq!(activated[key],original[key]);}
    assert_eq!(activated["decisions"].as_array().unwrap().last().unwrap(),&marker);
    assert_eq!(service.status(id).unwrap(),activated);
    assert_eq!(service.activate_dual_band_exploration(id).unwrap(),activated);
    assert_eq!(fs::read(campaign.join("journal/command.json")).unwrap(),command_bytes);
    assert_eq!(regular_json(&campaign.join("model-service-binding.before-parent-policy.json"),16384).unwrap(),binding);
    assert_ne!(regular_json(&campaign.join("model-service-binding.json"),16384).unwrap(),binding); // legacy executor refuses, status remains readable
    let record:Record=serde_json::from_value(activated).unwrap();service.verify_provider_binding_record(&campaign,&record.decisions).unwrap();
    assert!(trace.lock().unwrap().submitted.is_empty());
    service.begin_close();drop(service);cleanup(path);cleanup(old_path);
}

/// Pause during a model request keeps the hard-cancel signal clear. The
/// completed reply is charged and retained, but creates no new native design.
struct PauseInFlightModel { inner:Model,pause:Arc<AtomicBool> }
impl ModelProvider for PauseInFlightModel {
    fn describe(&self)->Value {self.inner.describe()}
    fn warm(&mut self,id:&str,seconds:f64,stop:&AtomicBool)->Result<Value>{self.inner.warm(id,seconds,stop)}
    fn count_prompt(&mut self,id:&str,system:&str,user:&str,seconds:f64,stop:&AtomicBool)->Result<u32>{self.inner.count_prompt(id,system,user,seconds,stop)}
    fn select(&mut self,id:&str,request:&ModelRequest,seconds:f64,stop:&AtomicBool)->Result<ModelReply>{
        self.pause.store(true,Ordering::Release);
        assert!(!stop.load(Ordering::Acquire),"Pause must not cancel shared-service transport");
        let reply=self.inner.select(id,request,seconds,stop)?;
        assert!(!stop.load(Ordering::Acquire));
        Ok(reply)
    }
    fn close(&mut self)->Value{self.inner.close()}
}
#[test]
fn graceful_pause_drains_and_charges_model_reply_without_another_native_design() {
    let path=root("pause-inflight");let cmd=command();
    let mut journal=Journal::open(&path.join("journal"),&cmd).unwrap();
    let record=Record::new("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");journal.append(None,record.value()).unwrap();
    let trace=Arc::new(Mutex::new(Trace::default()));let stop=Arc::new(AtomicBool::new(false));let pause=Arc::new(AtomicBool::new(false));
    let bridge=Bridge{journal:path.join("journal"),trace:trace.clone(),jobs:BTreeMap::new(),fault:"normal",stop:stop.clone()};
    let model=PauseInFlightModel{inner:Model{trace:trace.clone(),fault:"normal"},pause:pause.clone()};
    let first=controller_with_pause(journal,record.clone(),Box::new(bridge),Box::new(model),ControllerHandles{stop:stop.clone(),pause,snapshot:Arc::new(Mutex::new(Arc::new(record)))},false,Instant::now());
    assert_eq!(first.record.status,"stopped","{:?}",first.record.reason);
    assert_eq!(first.record.cleanup["cleanup_verified"],true);
    assert_eq!(first.record.cleanup["pause_requested"],true);
    assert_eq!(first.record.cleanup["hard_stop_requested"],false);
    assert!(first.record.pending.is_none());assert_eq!(first.record.budget.design_evaluations,1);
    assert_eq!(first.record.budget.model_calls,2);assert_eq!(first.record.candidates.len(),1);
    assert_eq!(first.record.decisions.len(),1);assert_eq!(first.record.decisions[0]["reply"]["elapsed_seconds"],0.001);
    assert_eq!(first.record.decisions[0]["accepted"],true);assert!(!stop.load(Ordering::Acquire));
    let retained=first.record.value();let mut resumed_record=first.record.clone();
    let mut journal=Journal::open(&path.join("journal"),&cmd).unwrap();
    prepare_clean_resume(&mut journal,&mut resumed_record).unwrap();
    let resumed=controller(journal,resumed_record,first.bridge,Box::new(Model{trace:trace.clone(),fault:"normal"}),Arc::new(AtomicBool::new(false)),Arc::new(Mutex::new(Arc::new(first.record))),true);
    assert_eq!(resumed.record.status,"completed","{:?}",resumed.record.reason);
    assert_eq!(resumed.record.budget.design_evaluations,2);assert_eq!(resumed.record.budget.model_calls,4);
    assert_eq!(resumed.record.value()["candidates"][0],retained["candidates"][0]);
    assert_eq!(resumed.record.decisions[0],retained["decisions"][0]);
    assert_eq!(trace.lock().unwrap().submitted.len(),2);drop(resumed);cleanup(path);
}

#[test]
fn explicit_cancel_reconciliation_appends_once_and_preserves_failed_history_budget_and_command() {
    let (old_path,finished,_)=run("service_unknown");
    assert_eq!(finished.record.status,"cleanup_failed");let mut failed=finished.record.clone();drop(finished);
    let path=root("cancellation-service");let trace=Arc::new(Mutex::new(Trace::default()));
    let config:Config=serde_json::from_value(json!({"root":path,"enabled":true,"max_campaigns":8,
        "model_service":{"provider":"ollama","model":"software-fixture","base_url":"http://127.0.0.1:11434","remote":null}})).unwrap();
    let bridge=Bridge{journal:path.join("unused"),trace:trace.clone(),jobs:BTreeMap::new(),fault:"unused",stop:Arc::new(AtomicBool::new(false))};
    let mut service=Service::open(config.clone(),Box::new(bridge)).unwrap();
    let id=failed.id.clone();let campaign=path.join("campaigns").join(&id);fs::create_dir(&campaign).unwrap();
    fs::rename(old_path.join("journal"),campaign.join("journal")).unwrap();
    let bytes=fs::read(campaign.join("journal/command.json")).unwrap();let cmd:Command=serde_json::from_slice(&bytes).unwrap();
    failed.provider=json!({"engine":"configured_external_ollama_service","name":"software-fixture","context_tokens":8192,"output_tokens":200,
        "selection":{"provider":"ollama"},"last_request":{"request_id":format!("{id}-model-000001"),"completion":"unknown","error":"NativeFailure: Discovery model request cancelled","elapsed_seconds":1.0478391}});
    failed.cleanup=json!({"cleanup_verified":false,"unknown_inference":true,"inference_completion_verified":false,
        "client_transport_returned":true,"transport_cleanup_verified":true,"server_process_owned":false});
    let original=failed.value();let mut journal=Journal::open(&campaign.join("journal"),&cmd).unwrap();journal.append(None,original.clone()).unwrap();drop(journal);
    let binding=service.model.binding().unwrap();crate::atomic_json_new(&campaign.join("model-service-binding.json"),&binding).unwrap();
    super::super::provider_cancellation::fixture_receipt(&campaign,&original,&binding).unwrap();
    service.unresolved_runs.insert(id.clone());service.blocked_owner=Some(id.clone());
    let after=service.reconcile_provider_cancellation(&id).unwrap();
    assert_eq!(after["status"],"stopped");assert_eq!(after["cleanup"]["cleanup_verified"],true);
    for key in ["budget","candidates","round","stagnant","exhausted","beam","provider"]{assert_eq!(after[key],original[key]);}
    assert_eq!(after["decisions"].as_array().unwrap().len(),original["decisions"].as_array().unwrap().len()+1);
    assert_eq!(service.active_run(),None);assert_eq!(service.status(&id).unwrap(),after);
    assert_eq!(service.reconcile_provider_cancellation(&id).unwrap(),after);
    let retained=regular_json(&campaign.join(super::super::provider_cancellation::receipt_name(&original).unwrap()),16<<20).unwrap();
    assert_eq!(retained["retained_record"],original);assert_eq!(fs::read(campaign.join("journal/command.json")).unwrap(),bytes);
    assert_eq!(trace.lock().unwrap().warmed,0);assert!(trace.lock().unwrap().submitted.is_empty());
    service.begin_close();drop(service);
    let bridge=Bridge{journal:path.join("unused"),trace:trace.clone(),jobs:BTreeMap::new(),fault:"unused",stop:Arc::new(AtomicBool::new(false))};
    let mut reopened=Service::open(config,Box::new(bridge)).unwrap();assert_eq!(reopened.status(&id).unwrap(),after);
    assert_eq!(reopened.active_run(),None);assert_eq!(reopened.reconcile_provider_cancellation(&id).unwrap(),after);
    reopened.begin_close();drop(reopened);cleanup(path);cleanup(old_path);
}

#[test]
fn native_failure_settlement_keeps_full_charge_original_unknown_and_one_failed_candidate(){
    let(old_path,finished,_)=run("submit_unknown");let mut failed=finished.record.clone();drop(finished);
    let path=root("native-settlement");let trace=Arc::new(Mutex::new(Trace::default()));
    let config:Config=serde_json::from_value(json!({"root":path,"enabled":true,"max_campaigns":8,"model_service":{"provider":"ollama","model":"software-fixture","base_url":"http://127.0.0.1:11434","remote":null}})).unwrap();
    let bridge=Bridge{journal:path.join("unused"),trace:trace.clone(),jobs:BTreeMap::new(),fault:"unused",stop:Arc::new(AtomicBool::new(false))};
    let mut service=Service::open(config.clone(),Box::new(bridge)).unwrap();let id=failed.id.clone();
    let campaign=path.join("campaigns").join(&id);fs::create_dir(&campaign).unwrap();fs::rename(old_path.join("journal"),campaign.join("journal")).unwrap();
    let bytes=fs::read(campaign.join("journal/command.json")).unwrap();let cmd:Command=serde_json::from_slice(&bytes).unwrap();
    failed.candidates[0].handle=Some(NativeHandle{job_id:"b".repeat(32)});
    failed.cleanup=json!({"cleanup_verified":true,"inference_completion_verified":true,"unknown_inference":false});
    let original=failed.value();let mut journal=Journal::open(&campaign.join("journal"),&cmd).unwrap();journal.append(None,original.clone()).unwrap();drop(journal);
    let binding=service.model.binding().unwrap();crate::atomic_json_new(&campaign.join("model-service-binding.json"),&binding).unwrap();
    super::super::native_failure::fixture_evidence(&campaign,&original).unwrap();
    service.unresolved_runs.insert(id.clone());let after=service.settle_native_failure(&id).unwrap();
    assert_eq!(after["status"],"stopped");assert_eq!(after["candidates"][0]["status"],"failed");assert!(after["candidates"][0]["score"].is_null());
    for key in ["design_evaluations","native_forwards","model_calls","charged_seconds","overhead_seconds","request_ids"] {assert_eq!(after["budget"][key],original["budget"][key]);}
    assert_eq!(after["budget"]["revision"].as_u64(),Some(original["budget"]["revision"].as_u64().unwrap()+1));
    assert!(after["budget"]["pending"].is_null());assert!(after["pending"].is_null());
    for key in ["beam","round","stagnant","exhausted","provider","cleanup"]{assert_eq!(after[key],original[key]);}
    assert_eq!(service.settle_native_failure(&id).unwrap(),after);assert_eq!(service.active_run(),None);
    let receipt=service.settled_native_failure(&id).unwrap();assert_eq!(receipt["original_record"],original);assert_eq!(receipt["proof"]["gpu_fence_verified"],false);
    assert_eq!(fs::read(campaign.join("journal/command.json")).unwrap(),bytes);
    assert!(trace.lock().unwrap().submitted.is_empty());assert_eq!(trace.lock().unwrap().warmed,0);
    service.begin_close();drop(service);
    let bridge=Bridge{journal:path.join("unused"),trace:trace.clone(),jobs:BTreeMap::new(),fault:"unused",stop:Arc::new(AtomicBool::new(false))};
    let mut reopened=Service::open(config,Box::new(bridge)).unwrap();assert_eq!(reopened.status(&id).unwrap(),after);assert_eq!(reopened.settle_native_failure(&id).unwrap(),after);
    reopened.begin_close();drop(reopened);cleanup(path);cleanup(old_path);
}
