use super::{Config, Reply, Result, policy, storage, worker};
use crate::lens_process::LensProcess;
use metaclaw_amplifier::{contract, same_data, source};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
const NS: &str = "metaclaw.rust-amplifier-namespace/1";
struct Saved {
    directory: PathBuf,
    row: Value,
    historical: bool,
}
struct Active {
    id: String,
    process: LensProcess,
    started: Instant,
    timeout: u64,
    artifact_limit: u64,
    cancel: Option<Instant>,
    exited_at: Option<Instant>,
}
pub struct Service {
    config: Config,
    namespace: String,
    lease: File,
    jobs: BTreeMap<String, Saved>,
    active: Option<Active>,
    profile: Value,
    blocked: Option<String>,
    closing: bool,
    closed: bool,
    last_cleanup: Option<Value>,
}
fn unknown_profile(error: &str) -> Value {
    let caps: [(&str, Value); 4] = ["dc_ac", "nonlinear", "passive_em", "fields"]
        .map(|k| (k, json!({"ready":false,"reason":error})));
    json!({"capabilities":caps.into_iter().collect::<BTreeMap<_,_>>(),"solver":{},"readiness":{"source_available":true,"native_model_load":false},"run_allowance":{}})
}
fn public(row: &Value) -> Value {
    let mut out = serde_json::Map::new();
    for key in [
        "run_id",
        "status",
        "input_id",
        "project_revision",
        "created_at",
        "updated_at",
        "error",
        "namespace_id",
        "client_request_id",
        "cleanup_verified",
        "process_reaped",
        "cancel_requested",
        "fresh_native_started",
    ] {
        if let Some(v) = row.get(key) {
            out.insert(key.into(), v.clone());
        }
    }
    Value::Object(out)
}
fn request_id(s: &str) -> bool {
    s.len() == 32
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
impl Service {
    pub fn open(config: Config) -> Result<Self> {
        storage::directory(&config.root)?;
        let root = config.root.canonicalize().map_err(|e| e.to_string())?;
        let lease_path = root.join("owner.lock");
        if lease_path.exists() {
            storage::safe(&lease_path)?;
        }
        let lease = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lease_path)
            .map_err(|e| e.to_string())?;
        lease
            .try_lock()
            .map_err(|_| "Another process owns this amplifier namespace")?;
        let mut jobs = BTreeMap::new();
        let mut inventory = 0usize;
        for entry in fs::read_dir(&root).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            storage::safe(&p)?;
            if !matches!(
                p.file_name().and_then(|s| s.to_str()),
                Some("owner.lock" | "namespace.json" | "jobs" | "probes")
            ) {
                return Err("Unexpected amplifier root content; namespace not initialized".into());
            }
        }
        for dir in [root.join("jobs"), root.join("probes")] {
            storage::directory(&dir)?;
        }
        for entry in fs::read_dir(root.join("jobs")).map_err(|e| e.to_string())? {
            inventory += 1;
            if inventory > 4096 {
                return Err("Amplifier job inventory exceeds bound".into());
            }
            let dir = entry.map_err(|e| e.to_string())?.path();
            storage::safe(&dir)?;
            let id = dir
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| contract::run_id(s))
                .ok_or("Invalid retained amplifier directory")?;
            let row = storage::json(&dir.join("job.json"), 256 << 10)?;
            if row["schema"] != "metaclaw.amplifier-job/1"
                || row["run_id"] != id
                || !contract::run_id(row["input_id"].as_str().unwrap_or_default())
            {
                return Err("Invalid retained amplifier journal".into());
            }
            source::validate_project(&row["project"])?;
            jobs.insert(
                id.into(),
                Saved {
                    directory: dir,
                    row,
                    historical: false,
                },
            );
        }
        let namespace = crate::source_namespace::open(&root, NS, jobs.is_empty())?;
        let mut blocked = None;
        for saved in jobs.values_mut() {
            if saved.row["namespace_id"] != namespace {
                return Err("Retained amplifier job belongs to another namespace".into());
            }
            let terminal = ["succeeded", "failed", "cancelled", "interrupted"]
                .contains(&saved.row["status"].as_str().unwrap_or_default());
            if !terminal || saved.row["cleanup_verified"] != true {
                blocked=Some("Retained amplifier completion or cleanup is unknown; explicit ownership reconciliation required".into());
                if !terminal {
                    saved.row["status"] = json!("interrupted");
                    saved.row["error"] = json!(
                        "Previous host ended without verified amplifier completion; never automatically resubmitted"
                    );
                    saved.row["cleanup_verified"] = json!(false);
                    storage::save(
                        &saved.directory.join("job.json"),
                        &serde_json::to_vec_pretty(&saved.row).map_err(|e| e.to_string())?,
                        true,
                    )?;
                }
            }
        }
        if let Some(archive) = &config.archive_root {
            if !archive.is_absolute() {
                return Err("Amplifier archive must be explicit and absolute".into());
            }
            storage::safe(archive)?;
            for entry in fs::read_dir(archive).map_err(|e| e.to_string())? {
                inventory += 1;
                if inventory > 8192 {
                    return Err("Amplifier archive inventory exceeds bound".into());
                }
                let dir = entry.map_err(|e| e.to_string())?.path();
                let Some(id) = dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .filter(|s| contract::run_id(s))
                else {
                    continue;
                };
                storage::safe(&dir)?;
                let row = if dir.join("job.json").exists() {
                    storage::json(&dir.join("job.json"), 256 << 10)?
                } else {
                    let m = storage::yaml(&dir.join("run.yaml"), 512 << 10)?;
                    let p = storage::yaml(&dir.join("input.yaml"), 128 << 10)?;
                    if m["schema"] != "metahz.rfic-amplifier-run/v1"
                        || m["run_id"] != id
                        || !contract::run_id(m["input_id"].as_str().unwrap_or_default())
                    {
                        return Err("Invalid original amplifier archive manifest".into());
                    }
                    json!({"run_id":id,"input_id":m["input_id"],"status":m["status"],"project_revision":p["revision"],"project":p,"created_at":m["created_at"],"updated_at":m["updated_at"],"error":m["error"]})
                };
                source::validate_project(&row["project"])?;
                if !["succeeded", "failed", "cancelled", "interrupted"]
                    .contains(&row["status"].as_str().unwrap_or_default())
                {
                    return Err(
                        "Nonterminal historical amplifier owner requires reconciliation".into(),
                    );
                }
                if jobs
                    .insert(
                        id.into(),
                        Saved {
                            directory: dir,
                            row,
                            historical: true,
                        },
                    )
                    .is_some()
                {
                    return Err("Amplifier archive has a colliding run identity".into());
                }
            }
        }
        let mut s = Self {
            config: Config { root, ..config },
            namespace,
            lease,
            jobs,
            active: None,
            profile: unknown_profile("Native dependency probe pending"),
            blocked,
            closing: false,
            closed: false,
            last_cleanup: None,
        };
        for id in s.jobs.keys() {
            s.verify_input(id)?;
        }
        if s.blocked.is_none() {
            match s.probe() {
                Ok(p) => s.profile = p,
                Err(e) => s.profile = unknown_profile(&e),
            }
        } else {
            s.profile = unknown_profile(s.blocked.as_deref().unwrap());
        }
        Ok(s)
    }
    fn probe(&mut self) -> Result<Value> {
        worker::validate_paths(&self.config)?;
        if fs::read_dir(self.config.root.join("probes"))
            .map_err(|e| e.to_string())?
            .count()
            >= 256
        {
            return Err("Amplifier probe retention bound reached".into());
        }
        let dir = self.config.root.join("probes").join(storage::id()?);
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        let path = dir.join("request.json");
        storage::new(
            &path,
            &json!({"schema":"metaclaw.amplifier-worker/1","command":"probe","config":self.config}),
        )?;
        let mut process = LensProcess::spawn(
            &self.config.worker_executable,
            &[path.to_string_lossy().into()],
            &dir,
            512 << 20,
        )
        .map_err(|e| e.to_string())?;
        let start = Instant::now();
        let output = (|| {
            while !process.exited().map_err(|e| e.to_string())? {
                if start.elapsed() > Duration::from_secs(15)
                    || storage::tree_bytes(&dir)? > 16 << 20
                {
                    return Err("Amplifier dependency probe exceeded bounds".into());
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            let cleanup = process.finish().map_err(|e| e.to_string())?;
            storage::new(&dir.join("cleanup.json"), &cleanup)?;
            if cleanup["exit_code"] != 0 {
                return Err(
                    "Amplifier dependency probe failed; retained probe logs are available".into(),
                );
            }
            storage::json(&dir.join("probe.json"), 128 << 10)
        })();
        if output.is_err() {
            match process.terminate_and_wait(Duration::from_secs(2)) {
                Ok(c) => {
                    self.last_cleanup = Some(c.clone());
                    if !dir.join("cleanup.json").exists() {
                        storage::new(&dir.join("cleanup.json"), &c)?;
                    }
                }
                Err(e) => {
                    self.blocked = Some(format!("Amplifier probe cleanup unverified: {e}"));
                    return Err(self.blocked.clone().unwrap());
                }
            }
        }
        output
    }
    fn profile(&self) -> Value {
        if self.closed || self.closing {
            return unknown_profile("Amplifier service is closing");
        }
        if let Some(e) = &self.blocked {
            return unknown_profile(e);
        }
        if let Some(v) = self.profile["solver"]["version"].as_str() {
            worker::profile(&self.config, v).unwrap_or_else(|e| unknown_profile(&e))
        } else {
            self.profile.clone()
        }
    }
    pub fn busy(&self) -> bool {
        self.active.is_some() || self.blocked.is_some()
    }
    pub fn capabilities(&self) -> Value {
        json!({"schema":"metaclaw.amplifier-capabilities/1","namespace_id":self.namespace,"supports_client_request_id":true,"supports_exact_input":true,
            "source_model":true,"native_analyses":["dc_ac","nonlinear"],"external_solver":"ngspice","resource_execution":"owned_windows_job_process",
            "hard_process_memory_limit":true,"fields":false,"passive_em":false,"busy":self.busy(),"closed":self.closed,"blocked":self.blocked,
            "recorded_field_overlay":recorded_field_overlay()})
    }
    pub fn model(&self, project: Option<&Value>) -> Result<Value> {
        worker::model(
            project.unwrap_or(&source::reference()["project"]),
            &self.profile(),
        )
    }
    pub fn candidate(&self) -> Value {
        source::candidate().clone()
    }
    pub fn readiness(&self) -> Value {
        let mut p = self.profile();
        let ready = p["capabilities"]["dc_ac"]["ready"] == true;
        // Field readiness of the preset itself; a draft's own model carries its own.
        p["capabilities"]["fields"] = worker::fields(&source::reference()["project"]).0;
        json!({"capability":"rfic.amplifier.sg13g2","ready":ready,"engine_versions":p["solver"],"capabilities":p["capabilities"],"preset":source::reference()["project"],
            "admitted_settings":source::reference()["admitted_settings"],"limitations":["Circuit compact model and ideal passives; physical extraction remains unavailable. A recorded coupled field is drawn only on the routed die at its one solved operating point."],
            "error":if ready{Value::Null}else{p["capabilities"]["dc_ac"]["reason"].clone()},"namespace_id":self.namespace,"run_allowance":p["run_allowance"]})
    }
    fn save(&self, id: &str) -> Result<()> {
        let saved = &self.jobs[id];
        if saved.historical {
            return Err("Historical amplifier evidence is read-only".into());
        }
        storage::save(
            &saved.directory.join("job.json"),
            &serde_json::to_vec_pretty(&saved.row).map_err(|e| e.to_string())?,
            true,
        )
    }
    fn verify_input(&self, id: &str) -> Result<Value> {
        let s = self.jobs.get(id).ok_or("Unknown amplifier run")?;
        let request = storage::yaml(&s.directory.join("request.yaml"), 128 << 10)?;
        let input = storage::yaml(&s.directory.join("input.yaml"), 128 << 10)?;
        if request["run_id"] != id
            || request["input_id"] != s.row["input_id"]
            || !same_data(&input, &s.row["project"])
            || !same_data(&request["project"], &input)
        {
            return Err("Saved amplifier request/input binding differs".into());
        }
        if !s.historical && request["client_request_id"] != s.row["client_request_id"] {
            return Err("Saved amplifier durable request identity differs".into());
        }
        Ok(input)
    }
    pub fn input(&self, id: &str) -> Result<Value> {
        let p = self.verify_input(id)?;
        Ok(
            json!({"run_id":id,"input_id":self.jobs[id].row["input_id"],"project":p,"namespace_id":self.jobs[id].row["namespace_id"],"client_request_id":self.jobs[id].row["client_request_id"]}),
        )
    }
    pub fn status(&self, id: &str) -> Result<Value> {
        self.verify_input(id)?;
        let mut value = public(&self.jobs[id].row);
        if !self.jobs[id].historical {
            value["fresh_native_started"] = self.native_started(&self.jobs[id].directory)?;
        }
        Ok(value)
    }
    pub fn history(&self) -> Value {
        json!({"jobs":self.jobs.values().rev().map(|s|public(&s.row)).collect::<Vec<_>>(),"namespace_id":self.namespace})
    }
    pub fn result(&self, id: &str) -> Result<Value> {
        let project = self.verify_input(id)?;
        let s = &self.jobs[id];
        if s.row["status"] != "succeeded" || !s.historical && s.row["cleanup_verified"] != true {
            return Err("Amplifier run has no admitted successful result".into());
        }
        let manifest = storage::yaml(&s.directory.join("run.yaml"), 512 << 10)?;
        if manifest["schema"] != "metahz.rfic-amplifier-run/v1"
            || manifest["status"] != "succeeded"
            || manifest["run_id"] != id
            || manifest["input_id"] != s.row["input_id"]
        {
            return Err("Amplifier successful manifest binding differs".into());
        }
        let result = storage::yaml(&s.directory.join("result.yaml"), storage::DOCUMENT)?;
        contract::validate_result(&result, &project, id, s.row["input_id"].as_str().unwrap())?;
        let artifacts = result["artifacts"].as_object().unwrap();
        if artifacts.len() > 128 {
            return Err("Amplifier artifact roster exceeds bound".into());
        }
        for (name, v) in artifacts {
            check_artifact(name)?;
            if v["path"] != *name {
                return Err("Amplifier artifact path differs".into());
            }
            let p = s.directory.join(name);
            storage::safe(&p)?;
            let m = fs::metadata(&p).map_err(|e| e.to_string())?;
            if !m.is_file() || m.len() > storage::ARTIFACT || v["bytes"].as_u64() != Some(m.len()) {
                return Err("Amplifier artifact is missing or truncated".into());
            }
        }
        Ok(result)
    }
    pub fn artifact(&self, id: &str, name: &str) -> Result<Reply> {
        check_artifact(name)?;
        let result = self.result(id)?;
        if name != "result.yaml" && result["artifacts"].get(name).is_none() {
            return Err("Unlisted amplifier artifact".into());
        }
        Ok(Reply::Artifact {
            name: name.into(),
            content_type: if name.ends_with(".yaml") {
                "application/yaml"
            } else {
                "application/octet-stream"
            },
            bytes: storage::bytes(&self.jobs[id].directory.join(name), storage::ARTIFACT)?,
        })
    }
    pub fn submit(&mut self, project: Value, client_request_id: Option<String>) -> Result<Value> {
        source::validate_project(&project)?;
        if let Some(id) = &client_request_id {
            if !request_id(id) {
                return Err(
                    "Amplifier client request id must be 32 lowercase hex characters".into(),
                );
            }
            if let Some((run, s)) = self
                .jobs
                .iter()
                .find(|(_, s)| s.row["client_request_id"] == *id)
            {
                self.verify_input(run)?;
                if !same_data(&project, &s.row["project"]) {
                    return Err(
                        "Amplifier request id is already bound to another exact project".into(),
                    );
                }
                return Ok(public(&s.row));
            }
        }
        if self.closed || self.closing || self.busy() {
            return Err("Amplifier native owner is busy, closing or unresolved".into());
        }
        if self.jobs.len() >= 4096 {
            return Err("Amplifier retained job bound reached".into());
        }
        let profile = self.profile();
        let kind = project["analysis"]["kind"].as_str().unwrap();
        if profile["capabilities"][kind]["ready"] != true {
            return Err(profile["capabilities"][kind]["reason"]
                .as_str()
                .unwrap_or("Native amplifier unavailable")
                .into());
        }
        let family = if kind == "nonlinear" {
            "nonlinear"
        } else {
            "circuit"
        };
        let p = policy::plan(&self.config)?;
        let limits = &p["limits"][family];
        let id = storage::id()?;
        let input = storage::id()?;
        let dir = self.config.root.join("jobs").join(&id);
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        let created = storage::now()?;
        let request = json!({"schema":"metaclaw.amplifier-worker/1","command":"evaluate","run_id":id,"input_id":input,"project":project,
            "created_at":created,"client_request_id":client_request_id,"config":self.config});
        let row = json!({"schema":"metaclaw.amplifier-job/1","run_id":id,"input_id":input,"project":project,"project_revision":project["revision"],
            "namespace_id":self.namespace,"client_request_id":client_request_id,"status":"queued","created_at":created,"updated_at":created,"cleanup_verified":false,
            "fresh_native_started":false,"dispatch_may_have_started":true});
        // Exact request and unknown dispatch are durable before the first spawn.
        let prepare = (|| {
            storage::save_yaml(&dir.join("request.yaml"), &request, false)?;
            storage::save_yaml(&dir.join("input.yaml"), &project, false)?;
            storage::new(&dir.join("request.json"), &request)?;
            storage::new(&dir.join("job.json"), &row)
        })();
        if let Err(e) = prepare {
            self.blocked = Some(format!("Partial amplifier reservation: {e}"));
            return Err(e);
        }
        self.jobs.insert(
            id.clone(),
            Saved {
                directory: dir.clone(),
                row,
                historical: false,
            },
        );
        let spawned = LensProcess::spawn_with_max_memory(
            &self.config.worker_executable,
            &[dir.join("request.json").to_string_lossy().into()],
            &dir,
            limits["memory_bytes"].as_u64().unwrap(),
            4 << 30,
        );
        match spawned {
            Ok(process) => {
                self.jobs.get_mut(&id).unwrap().row["process"] = process.identity().clone();
                self.jobs.get_mut(&id).unwrap().row["status"] = json!("running");
                self.active = Some(Active {
                    id: id.clone(),
                    process,
                    started: Instant::now(),
                    timeout: limits["timeout_seconds"].as_u64().unwrap() + 90,
                    artifact_limit: limits["artifact_bytes"].as_u64().unwrap(),
                    cancel: None,
                    exited_at: None,
                });
                if let Err(e) = self.save(&id) {
                    self.blocked = Some(format!("Amplifier dispatch journal failed: {e}"));
                    return Err(e);
                }
            }
            Err(e) => {
                // The generic owner error may include failed cleanup. Keep this
                // unknown until explicit evidence permits safe reconciliation.
                self.blocked = Some(format!("Amplifier startup completion unknown: {e}"));
                self.jobs.get_mut(&id).unwrap().row["error"] = json!(e.to_string());
                self.save(&id)?;
                return Err(e.to_string());
            }
        }
        self.status(&id)
    }
    pub fn cancel(&mut self, id: &str) -> Result<Value> {
        self.verify_input(id)?;
        if let Some(a) = self.active.as_mut().filter(|a| a.id == id)
            && a.cancel.is_none()
        {
            storage::save(
                &self.jobs[id].directory.join("cancel.requested"),
                b"cancel\n",
                false,
            )?;
            a.cancel = Some(Instant::now());
            self.jobs.get_mut(id).unwrap().row["cancel_requested"] = json!(true);
            self.save(id)?;
        }
        self.status(id)
    }
    pub fn poll(&mut self) -> Result<()> {
        if self.active.is_none() {
            if self.closing && !self.closed {
                self.lease.unlock().map_err(|e| e.to_string())?;
                self.closed = true;
            }
            return Ok(());
        }
        let a = self.active.as_mut().unwrap();
        let id = a.id.clone();
        let dir = self.jobs[&id].directory.clone();
        let bound = storage::tree_bytes(&dir);
        if a.cancel.is_none()
            && (a.started.elapsed() > Duration::from_secs(a.timeout)
                || bound.as_ref().map_or(true, |b| *b > a.artifact_limit))
        {
            self.jobs.get_mut(&id).unwrap().row["termination_reason"] = json!(
                bound
                    .err()
                    .unwrap_or("Amplifier execution bound reached".into())
            );
            self.cancel(&id)?;
        }
        let a = self.active.as_mut().unwrap();
        let cleanup = if a
            .cancel
            .is_some_and(|t| t.elapsed() > Duration::from_secs(2))
        {
            Some(
                a.process
                    .terminate_and_wait(Duration::from_secs(2))
                    .map_err(|e| e.to_string()),
            )
        } else {
            match a.process.exited() {
                Ok(true) => match a.process.finish() {
                    Ok(c) => Some(Ok(c)),
                    Err(e) => {
                        // A signalled root handle can briefly precede Windows
                        // Job accounting reaching zero. Poll through that lag;
                        // only persistent descendants require forced cleanup.
                        let exited = a.exited_at.get_or_insert_with(Instant::now);
                        if exited.elapsed() < Duration::from_secs(2)
                            && a.process.resources().is_ok_and(|v| {
                                v["active_job_processes"].as_u64().is_some_and(|n| n > 0)
                            })
                        {
                            None
                        } else {
                            self.jobs.get_mut(&id).unwrap().row["ownership_failure"] =
                                json!(e.to_string());
                            Some(
                                a.process
                                    .terminate_and_wait(Duration::from_secs(2))
                                    .map_err(|e| e.to_string()),
                            )
                        }
                    }
                },
                Ok(false) => None,
                Err(e) => Some(Err(e.to_string())),
            }
        };
        let Some(cleanup) = cleanup else {
            return Ok(());
        };
        let cleanup = match cleanup {
            Ok(c) => c,
            Err(e) => {
                self.blocked = Some(format!("Amplifier process cleanup remains unverified: {e}"));
                return Err(e);
            }
        };
        storage::new(&dir.join("cleanup.json"), &cleanup)?;
        let cancelled = self.active.as_ref().unwrap().cancel.is_some();
        self.finish_ledger(&dir, &cleanup)?;
        let row = &mut self.jobs.get_mut(&id).unwrap().row;
        row["cleanup_verified"] = json!(true);
        row["process_reaped"] = json!(true);
        row["updated_at"] = json!(storage::now()?);
        row["fresh_native_started"] = Value::Null;
        let output = if let Some(e) = row["termination_reason"].as_str() {
            Err(e.to_owned())
        } else if let Some(e) = row["ownership_failure"].as_str() {
            Err(format!(
                "Owned amplifier descendants required forced cleanup: {e}"
            ))
        } else if cancelled {
            Err("Native amplifier analysis cancelled".into())
        } else if cleanup["exit_code"] != 0 {
            Err(storage::json(&dir.join("error.json"), 64 << 10)
                .ok()
                .and_then(|e| e["error"].as_str().map(str::to_owned))
                .unwrap_or("Amplifier worker exited unsuccessfully".into()))
        } else {
            (|| {
                let result = storage::yaml(&dir.join("result.yaml"), storage::DOCUMENT)?;
                contract::validate_result(
                    &result,
                    &row["project"],
                    &id,
                    row["input_id"].as_str().unwrap(),
                )?;
                Ok(())
            })()
        };
        row["status"] = json!(if output.is_ok() {
            "succeeded"
        } else if cancelled
            && row["termination_reason"].is_null()
            && row["ownership_failure"].is_null()
        {
            "cancelled"
        } else {
            "failed"
        });
        if let Err(e) = output {
            row["error"] = json!(e);
        }
        let manifest = json!({"schema":"metahz.rfic-amplifier-run/v1","run_id":id,"input_id":row["input_id"],"project_revision":row["project_revision"],
            "created_at":row["created_at"],"updated_at":row["updated_at"],"status":row["status"],"error":row["error"],"cleanup_verified":true});
        storage::save_yaml(&dir.join("run.yaml"), &manifest, false)?;
        self.save(&id)?;
        if self.jobs[&id].row["status"] == "succeeded"
            && let Err(e) = self.result(&id)
        {
            self.jobs.get_mut(&id).unwrap().row["status"] = json!("failed");
            self.jobs.get_mut(&id).unwrap().row["error"] = json!(e);
            self.save(&id)?;
            let mut manifest = manifest;
            manifest["status"] = json!("failed");
            manifest["error"] = self.jobs[&id].row["error"].clone();
            storage::save_yaml(&dir.join("run.yaml"), &manifest, true)?;
        }
        self.last_cleanup = Some(cleanup);
        self.active.take();
        Ok(())
    }
    fn finish_ledger(&self, dir: &Path, cleanup: &Value) -> Result<()> {
        if !dir.join("native-ledger.json").exists() {
            return Ok(());
        }
        let binding = storage::json(&dir.join("native-ledger.json"), 4096)?;
        let id = binding["ledger_id"]
            .as_str()
            .filter(|s| contract::run_id(s))
            .ok_or("Invalid amplifier ledger binding")?;
        if binding["run_directory"] != json!(dir) {
            return Err("Amplifier ledger owner differs".into());
        }
        let path = self.config.allocation_ledger.join(format!("{id}.yaml"));
        let mut r = storage::yaml(&path, 128 << 10)?;
        if r["run_directory"] != json!(dir) || r["ledger_id"] != id {
            return Err("Amplifier ledger differs from owned run".into());
        }
        r["cleanup_verified"] = json!(true);
        r["owned_job_cleanup"] = cleanup.clone();
        if r["status"] == "running" {
            r["status"] = json!("failed_or_interrupted");
            r["elapsed_seconds"] = json!(
                self.active
                    .as_ref()
                    .unwrap()
                    .started
                    .elapsed()
                    .as_secs_f64()
            );
        }
        storage::save_yaml(&path, &r, true)
    }
    fn native_started(&self, dir: &Path) -> Result<Value> {
        if !dir.join("native-ledger.json").exists() {
            return Ok(json!(false));
        }
        let binding = storage::json(&dir.join("native-ledger.json"), 4096)?;
        let id = binding["ledger_id"]
            .as_str()
            .filter(|s| contract::run_id(s))
            .ok_or("Invalid amplifier ledger binding")?;
        if binding["run_directory"] != json!(dir) {
            return Err("Amplifier ledger owner differs".into());
        }
        let ledger = storage::yaml(
            &self.config.allocation_ledger.join(format!("{id}.yaml")),
            128 << 10,
        )?;
        if ledger["run_directory"] != json!(dir) || ledger["ledger_id"] != id {
            return Err("Amplifier ledger differs from owned run".into());
        }
        Ok(if ledger["native_pid"].as_u64().is_some() {
            json!(true)
        } else if ledger["native_spawn_failed"] == true {
            json!(false)
        } else {
            Value::Null
        })
    }
    pub fn begin_close(&mut self) -> Result<()> {
        self.closing = true;
        if let Some(id) = self.active.as_ref().map(|a| a.id.clone()) {
            self.cancel(&id)?;
        } else {
            self.poll()?;
        }
        Ok(())
    }
    pub fn close_receipt(&self) -> Value {
        json!({"schema":"metaclaw.amplifier-service-close/1","namespace_id":self.namespace,"closed":self.closed,
        "cleanup_verified":self.closed&&self.active.is_none()&&self.blocked.is_none(),"active_run":self.active.as_ref().map(|a|a.id.clone()),"blocked":self.blocked,"last_process_cleanup":self.last_cleanup})
    }
    pub fn close(&mut self) -> Result<Value> {
        self.begin_close()?;
        let start = Instant::now();
        while self.active.is_some() && start.elapsed() < Duration::from_secs(5) {
            self.poll()?;
            std::thread::sleep(Duration::from_millis(20));
        }
        self.poll()?;
        Ok(self.close_receipt())
    }
    pub fn dispatch(&mut self, tail: &str, post: bool, body: Value) -> Result<Reply> {
        self.poll()?;
        let value = match (tail, post) {
            ("readiness", false) => self.readiness(),
            ("capabilities", false) => self.capabilities(),
            ("model", false) => self.model(None)?,
            ("model", true) => self.model(Some(&body))?,
            ("candidate", false) => self.candidate(),
            ("jobs", false) => self.history(),
            ("jobs", true) => {
                if body.get("client_request_id").is_some() {
                    if body.as_object().is_none_or(|o| o.len() != 2)
                        || body.get("project").is_none()
                    {
                        return Err("Amplifier create envelope requires exact project and client_request_id".into());
                    }
                    self.submit(
                        body["project"].clone(),
                        Some(
                            body["client_request_id"]
                                .as_str()
                                .ok_or("Invalid amplifier client request identity")?
                                .into(),
                        ),
                    )?
                } else {
                    self.submit(body, None)?
                }
            }
            _ => {
                let tail = tail
                    .strip_prefix("jobs/")
                    .ok_or("Unknown amplifier route")?;
                let (id, action) = tail.split_once('/').unwrap_or((tail, ""));
                if !contract::run_id(id) {
                    return Err("Invalid amplifier run id".into());
                }
                match (action, post) {
                    ("", false) => self.status(id)?,
                    ("input", false) => self.input(id)?,
                    ("result", false) => self.result(id)?,
                    ("cancel", true) => {
                        if body.as_object().is_none_or(|o| !o.is_empty()) {
                            return Err("Amplifier cancel requires empty object".into());
                        }
                        self.cancel(id)?
                    }
                    (a, false) if a.starts_with("artifacts/") => {
                        return self.artifact(id, &a[10..]);
                    }
                    _ => return Err("Unsupported amplifier route or method".into()),
                }
            }
        };
        Ok(Reply::Json(value))
    }
}
/// Where the one retained overlay applies; `null` when the record is refused.
fn recorded_field_overlay() -> Value {
    match source::field_overlay() {
        Ok(overlay) => {
            json!({"schema":overlay["schema"],"layout_revision":source::candidate()["source"]["revision_id"],
            "geometry_revision":overlay["binding"]["geometry_revision"],"physical_parameters":overlay["binding"]["physical_parameters"],
            "circuit_settings":overlay["binding"]["circuit_settings"],"sample_count":overlay["sample_count"],
            "field_basis_run_id":overlay["binding"]["field_basis_run_id"],"coupled_run_id":overlay["binding"]["coupled_run_id"]})
        }
        Err(_) => Value::Null,
    }
}
fn check_artifact(name: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > 128
        || !name.as_bytes()[0].is_ascii_alphanumeric()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
    {
        return Err("Invalid amplifier artifact name".into());
    }
    Ok(())
}
