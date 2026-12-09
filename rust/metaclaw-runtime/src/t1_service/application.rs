//! One leased T1 namespace and one joinable controller owner. Public documents
//! retain the original desktop schemas; durable request IDs are additive.
use super::{Result, comparison, native, operations, pairs, pilot};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::t1::protocol::{closed, text};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
};
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub native: native::Config,
    pub source_root: PathBuf,
    pub source_files: Vec<String>,
    pub model_root: PathBuf,
    pub model_endpoint: String,
    pub default_model: String,
}
pub enum Reply {
    Json(Value),
    Artifact {
        name: String,
        content_type: &'static str,
        bytes: Vec<u8>,
    },
}
pub(crate) fn validate(config: &Config) -> Result<()> {
    use crate::amplifier_service::storage as files;
    for p in [
        &config.root,
        &config.source_root,
        &config.model_root,
        &config.native.worker_executable,
        &config.native.ngspice_executable,
    ] {
        if !p.is_absolute() {
            return Err("Explicit absolute T1 profile paths required".into());
        }
    }
    if !super::pairs::model_name(&config.default_model) {
        return Err("Explicit installed model name required".into());
    }
    let source = serde_json::json!({"directory":"snapshot","comparison":"direct_byte_equality","maximum_bytes":67108864,"sources":config.source_files,"models":super::pairs::MODELS});
    metaclaw_amplifier::t1::campaign::snapshot(&source)?;
    // Validate the endpoint using the same original immutable planner contract.
    let port = config
        .model_endpoint
        .strip_prefix("http://127.0.0.1:")
        .or_else(|| config.model_endpoint.strip_prefix("http://localhost:"))
        .ok_or("Model endpoint must be explicit loopback HTTP")?;
    if port.starts_with('0')
        || !port.bytes().all(|b| b.is_ascii_digit())
        || port.parse::<u16>().ok().filter(|n| *n > 0).is_none()
    {
        return Err("Invalid model endpoint port".into());
    }
    if !config.native.expected_version.starts_with("ngspice-")
        || config.native.expected_version.len() > 128
    {
        return Err("Explicit bounded ngspice version identity required".into());
    }
    for p in [&config.source_root, &config.model_root] {
        files::safe(p)?;
        if !p.is_dir() {
            return Err("T1 source/model root missing".into());
        }
    }
    for p in [
        &config.native.worker_executable,
        &config.native.ngspice_executable,
    ] {
        files::bytes(p, 128 << 20)?;
    }
    for name in &config.source_files {
        super::store::artifact_name(name)?;
        files::bytes(&config.source_root.join(name), 64 << 20)?;
    }
    super::native::model_files(&config.model_root)?;
    Ok(())
}
fn run_id(s: &str) -> bool {
    s.len() == 12
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn client_id(s: &str) -> bool {
    s.len() == 32
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn active(v: &Value) -> bool {
    ["queued", "running", "cancelling"].contains(&v["status"].as_str().unwrap_or(""))
}
enum Completion {
    Readiness(Result<(Value, bool)>),
    Job(Result<operations::Finished>),
}
struct Active {
    id: Option<String>,
    cancel: Arc<AtomicBool>,
    thread: JoinHandle<Completion>,
}
pub struct Service {
    config: Config,
    namespace: String,
    lease: Option<File>,
    jobs: BTreeMap<String, Value>,
    active: Option<Active>,
    readiness: Value,
    closing: bool,
    unknown: bool,
    last_close: Value,
}
impl Service {
    pub fn open(config: Config) -> Result<Self> {
        validate(&config)?;
        files::directory(&config.root)?;
        let lock = config.root.join("owner.lock");
        if lock.exists() {
            files::safe(&lock)?;
        }
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock)
            .map_err(|e| e.to_string())?;
        lease
            .try_lock()
            .map_err(|_| "Another process owns this T1 namespace")?;
        let identity = config.root.join("namespace.json");
        let namespace = if identity.exists() {
            let v = files::json(&identity, 64 << 10)?;
            if v["schema"] != "metaclaw.rfic-t1-namespace/1"
                || v["config"] != serde_json::to_value(&config).map_err(|e| e.to_string())?
                || !run_id(text(&v["namespace_id"])?)
            {
                return Err("T1 namespace identity differs from configured owner".into());
            }
            text(&v["namespace_id"])?.to_owned()
        } else {
            for entry in fs::read_dir(&config.root).map_err(|e| e.to_string())? {
                if entry.map_err(|e| e.to_string())?.file_name() != "owner.lock" {
                    return Err(
                        "Existing T1 content lacks namespace identity; refusing adoption".into(),
                    );
                }
            }
            let id = files::id()?;
            files::new(
                &identity,
                &json!({"schema":"metaclaw.rfic-t1-namespace/1","namespace_id":id,"config":config}),
            )?;
            id
        };
        for entry in fs::read_dir(&config.root).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            files::safe(&p)?;
            if ![
                "owner.lock",
                "namespace.json",
                "catalog",
                "p",
                "jobs",
                "requests",
                "readiness",
                "close-timeout.json",
            ]
            .contains(&p.file_name().and_then(|n| n.to_str()).unwrap_or(""))
            {
                return Err("Unexpected T1 namespace entry".into());
            }
        }
        for name in ["catalog", "p", "jobs", "requests", "readiness"] {
            files::directory(&config.root.join(name))?
        }
        let mut jobs = BTreeMap::new();
        let mut unknown = config.root.join("close-timeout.json").exists();
        for entry in fs::read_dir(config.root.join("jobs")).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            files::safe(&p)?;
            let id = p
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| run_id(s))
                .ok_or("Unexpected T1 job directory")?;
            if !p.is_dir() || jobs.len() >= 1000 {
                return Err("T1 job inventory exceeds owner bound".into());
            }
            let mut job = files::json(&p.join("job.json"), 64 << 10)?;
            if job["run_id"] != id || job["schema"] != "metahz.rfic-circuit-t1-job/1" {
                return Err("T1 job identity differs".into());
            }
            if active(&job) {
                job["status"] = json!("interrupted");
                job["phase"] = json!("Interrupted");
                job["updated_at"] = json!(files::now()?);
                job["error"] = json!(
                    "The previous controller did not record closure. No native or model request is retried."
                );
                files::save(
                    &p.join("job.json"),
                    &serde_json::to_vec(&job).map_err(|e| e.to_string())?,
                    true,
                )?;
                files::new(
                    &p.join("restart-unknown.json"),
                    &json!({"cleanup_verified":false,"reason":"Controller ownership was interrupted before a durable close receipt"}),
                )?;
            }
            let cleanup = files::json(&p.join("close.json"), 64 << 10).ok();
            if cleanup
                .as_ref()
                .is_none_or(|v| v["cleanup_verified"] != true)
            {
                unknown = true
            }
            jobs.insert(id.into(), job);
        }
        let readiness = json!({"schema":"metahz.rfic-circuit-t1-runtime-readiness/1","ready":false,"checked_at":files::now()?,"worker":{"available":true,"detail":"Checking the configured circuit T1 worker"},"native":{"ready":false,"version":null,"detail":"Version probe pending"},"model":{"ready":false,"default":config.default_model,"installed":[],"detail":"Installed model catalogue pending"},"study":metaclaw_amplifier::t1::reports::catalog()?,"blockers":[if unknown{"Previous controller cleanup is unverified"}else{"Readiness check pending"}]});
        let mut service = Self {
            config,
            namespace,
            lease: Some(lease),
            jobs,
            active: None,
            readiness,
            closing: false,
            unknown,
            last_close: json!({"cleanup_verified":!unknown,"controller_joined":true}),
        };
        if !unknown {
            service.check_readiness()?;
        }
        Ok(service)
    }
    fn check_readiness(&mut self) -> Result<()> {
        if self.active.is_some() {
            return Err("T1 owner is busy".into());
        }
        let dir = self.config.root.join("readiness").join(files::id()?);
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        let config = self.config.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let signal = cancel.clone();
        let thread = std::thread::Builder::new()
            .name("t1-readiness".into())
            .spawn(move || Completion::Readiness(operations::readiness(&config, &dir, &signal)))
            .map_err(|e| e.to_string())?;
        self.active = Some(Active {
            id: None,
            cancel,
            thread,
        });
        Ok(())
    }
    pub fn busy(&self) -> bool {
        self.active.is_some() || self.unknown
    }
    pub fn capabilities(&self) -> Value {
        json!({"schema":"metaclaw.rfic-t1-capabilities/1","available":!self.closing,"namespace_id":self.namespace,"supports_client_request_id":true,"operations":["init","status","run","reconcile","smoke","compare"],"unavailable_operations":{},"native_execution":"owned_windows_job_process","hard_process_memory_limit":true,"external_native":"ngspice","external_model":"local Ollama","unknown_completion":self.unknown,"full_t1_migration":false})
    }
    /// Read-only original job inventory. IDs remain the original 12 hex digits;
    /// dashboard callers must retain this T1 owner and its route contract.
    pub fn history(&self) -> Value {
        let mut jobs = self.jobs.values().collect::<Vec<_>>();
        jobs.sort_by(|a, b| b["created_at"].as_str().cmp(&a["created_at"].as_str()));
        json!({"namespace_id":self.namespace,"jobs":jobs.into_iter().take(100).collect::<Vec<_>>()})
    }
    fn job_path(&self, id: &str, name: &str) -> Result<PathBuf> {
        if !run_id(id) {
            return Err("Invalid T1 job identity".into());
        }
        Ok(self.config.root.join("jobs").join(id).join(name))
    }
    fn save_job(&self, job: &Value, replace: bool) -> Result<()> {
        files::save(
            &self.job_path(text(&job["run_id"])?, "job.json")?,
            &serde_json::to_vec(job).map_err(|e| e.to_string())?,
            replace,
        )
    }
    pub fn poll(&mut self) -> Result<()> {
        if !self.active.as_ref().is_some_and(|a| a.thread.is_finished()) {
            return Ok(());
        }
        let a = self.active.take().unwrap();
        let joined = a.thread.join();
        match (a.id, joined) {
            (None, Ok(Completion::Readiness(Ok((v, clean))))) => {
                self.readiness = v;
                self.unknown |= !clean;
                self.last_close = json!({"cleanup_verified":clean,"controller_joined":true});
            }
            (None, _) => {
                self.unknown = true;
                self.readiness["blockers"] =
                    json!(["Readiness controller failed; cleanup is unverified"]);
                self.last_close = json!({"cleanup_verified":false,"controller_joined":true});
            }
            (Some(id), done) => {
                let mut job = self.jobs.get(&id).cloned().ok_or("Owned T1 job missing")?;
                let (report, usage, evidence, outcome, error, cleanup) = match done {
                    Ok(Completion::Job(Ok(done))) => (
                        if done.report.is_null() {
                            None
                        } else {
                            Some(done.report)
                        },
                        done.usage,
                        done.evidence,
                        done.outcome,
                        done.error,
                        done.cleanup,
                    ),
                    Ok(Completion::Job(Err(e))) => (
                        None,
                        None,
                        None,
                        "failed".into(),
                        Some(e),
                        json!({"cleanup_verified":!["run","smoke","compare"].contains(&job["operation"].as_str().unwrap_or("")),"controller_joined":true,"reason":if ["run","smoke","compare"].contains(&job["operation"].as_str().unwrap_or("")){"Operation did not return an explicit close receipt"}else{"This joined operation has no external compute dispatch"}}),
                    ),
                    _ => (
                        None,
                        None,
                        None,
                        "interrupted".into(),
                        Some("T1 controller panicked; external completion remains unknown".into()),
                        json!({"cleanup_verified":false,"controller_joined":true}),
                    ),
                };
                self.unknown |= cleanup["cleanup_verified"] != true;
                self.last_close = cleanup.clone();
                let finished = (|| -> Result<()> {
                    files::new(&self.job_path(&id, "close.json")?, &cleanup)?;
                    job["status"] = json!(outcome);
                    job["phase"] = job["status"].clone();
                    job["updated_at"] = json!(files::now()?);
                    job["error"] = json!(error);
                    job["usage"] = usage
                        .or_else(|| report.as_ref().and_then(|r| r.get("usage").cloned()))
                        .unwrap_or(Value::Null);
                    if let Some(report) = &report {
                        if let Some(evidence) = &evidence {
                            files::new(&self.job_path(&id, "report-source.json")?, evidence)?;
                        }
                        let record = json!({"schema":"metahz.rfic-circuit-t1-job-record/1","job":job,"final":true,"reported_at":job["updated_at"],"outcome":job["status"],"error":job["error"],"report":report});
                        files::new(&self.job_path(&id, "result.json")?, &record)?;
                    }
                    self.save_job(&job, true)?;
                    if job["operation"] == "init" {
                        let mut pair = pairs::load(&self.config.root, text(&job["pair_id"])?)?;
                        pair["updated_at"] = job["updated_at"].clone();
                        pair["error"] = job["error"].clone();
                        if outcome == "completed" {
                            let r = report.as_ref().ok_or("Initialization lacks its report")?;
                            pair["state"] = json!("ready");
                            pair["campaigns"] = json!({"control":r["arms"]["control"]["campaign"],"ado":r["arms"]["ado"]["campaign"]});
                        } else {
                            pair["state"] = json!("init_failed")
                        }
                        pairs::save(&self.config.root, &pair, true)?;
                    }
                    if job["operation"] == "compare"
                        && ["completed", "partial"].contains(&outcome.as_str())
                        && report.is_some()
                    {
                        let mut pair = pairs::load(&self.config.root, text(&job["pair_id"])?)?;
                        pair["latest_comparison_run_id"] = json!(id);
                        if outcome == "completed" {
                            pair["comparison_run_id"] = json!(id);
                        }
                        pair["updated_at"] = job["updated_at"].clone();
                        pairs::save(&self.config.root, &pair, true)?;
                    }
                    Ok(())
                })();
                self.jobs.insert(id, job);
                if let Err(e) = finished {
                    self.unknown = true;
                    return Err(format!(
                        "T1 final publication incomplete; no redispatch: {e}"
                    ));
                }
            }
        }
        Ok(())
    }
    fn idle(&self) -> Result<()> {
        if self.closing || self.busy() {
            return Err("T1 owner is active, closing or has unknown completion".into());
        }
        if self.jobs.len() >= 1000 {
            return Err("T1 retained job bound reached".into());
        }
        Ok(())
    }
    /// Read-only recovery of a durable request. The route kind is part of its
    /// identity; this never starts a controller or refreshes readiness.
    pub(crate) fn repeated_submission(&self, body: &Value, create: bool) -> Result<Option<Value>> {
        let expected = if create {
            "metahz.rfic-circuit-t1-create/1"
        } else {
            "metahz.rfic-circuit-t1-submit/1"
        };
        if body["schema"] != expected {
            return Err("Submission schema differs from T1 route".into());
        }
        self.duplicate(body)
    }
    fn duplicate(&self, body: &Value) -> Result<Option<Value>> {
        let Some(id) = body.get("client_request_id") else {
            return Ok(None);
        };
        let id = text(id)?;
        if !client_id(id) {
            return Err("Client request ID must be 32 lowercase hexadecimal characters".into());
        }
        let path = self.config.root.join("requests").join(format!("{id}.json"));
        if !path.exists() {
            return Ok(None);
        }
        let v = files::json(&path, 64 << 10)?;
        if v["body"] != *body || v["namespace_id"] != self.namespace {
            return Err("Client request ID is already bound to different input or owner".into());
        }
        let id = text(&v["run_id"])?;
        let job = self
            .jobs
            .get(id)
            .cloned()
            .ok_or("Retained request outcome is uncertain; it cannot be resubmitted")?;
        Ok(Some(if v["create"] == true {
            json!({"pair":pairs::public(&pairs::load(&self.config.root,text(&v["pair_id"])?)?),"job":job})
        } else {
            job
        }))
    }
    fn start(&mut self, body: &Value, create: bool) -> Result<Value> {
        if let Some(v) = self.duplicate(body)? {
            return Ok(v);
        }
        self.idle()?;
        let mut keys = vec!["schema"];
        if create {
            keys.push("model")
        } else {
            keys.extend(["pair_id", "operation"]);
            if ["run", "status", "reconcile"].contains(&body["operation"].as_str().unwrap_or("")) {
                keys.push("arm")
            }
            if body["operation"] == "reconcile" {
                keys.push("reason")
            }
        }
        if body.get("client_request_id").is_some() {
            keys.push("client_request_id")
        }
        closed(body, &keys)?;
        if body["schema"]
            != if create {
                "metahz.rfic-circuit-t1-create/1"
            } else {
                "metahz.rfic-circuit-t1-submit/1"
            }
        {
            return Err("Unsupported T1 operation schema".into());
        }
        let id = files::id()?;
        let pair = if create {
            let model = text(&body["model"])?;
            if self.readiness["ready"] != true
                || !self.readiness["model"]["installed"]
                    .as_array()
                    .is_some_and(|a| a.iter().any(|x| x == model))
            {
                return Err(
                    "Exact configured native and selected installed model readiness required"
                        .into(),
                );
            }
            let record = pairs::new_record(&self.config.root, model, &id)?;
            pairs::save(&self.config.root, &record, false)?;
            record
        } else {
            let pair = pairs::load(&self.config.root, text(&body["pair_id"])?)?;
            if pair["state"] != "ready" {
                return Err("Paired study is not ready".into());
            }
            if !["status", "run", "reconcile", "smoke", "compare"]
                .contains(&text(&body["operation"])?)
            {
                return Err("This operation is not admitted by the circuit T1 service".into());
            }
            if ["status", "run", "reconcile"].contains(&text(&body["operation"])?)
                && !["control", "ado"].contains(&text(&body["arm"])?)
            {
                return Err("Exact control or ado arm required".into());
            }
            if ["run", "reconcile"].contains(&text(&body["operation"])?)
                && !pair["comparison_run_id"].is_null()
            {
                return Err("Completed final comparison freezes further arm mutation".into());
            }
            if body["operation"] == "reconcile" {
                let reason = text(&body["reason"])?;
                if reason.trim().is_empty() || reason.chars().count() > 500 {
                    return Err("Reconcile requires a reason of 1..500 characters".into());
                }
            }
            pair
        };
        let dir = self.config.root.join("jobs").join(&id);
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        let at = files::now()?;
        let arm = body.get("arm").cloned().unwrap_or(Value::Null);
        let operation = if create {
            "init"
        } else {
            text(&body["operation"])?
        };
        let campaign_id = arm
            .as_str()
            .map(|a| pair["arms"][a].clone())
            .unwrap_or(Value::Null);
        let mut request = json!({"schema":"metahz.rfic-circuit-t1-job-request/1","run_id":id,"input_id":files::id()?,"operation":operation,"pair_id":pair["pair_id"],"arm":arm,"campaign_id":campaign_id,"arms":pair["arms"],"pair_root":pairs::directory(&self.config.root,text(&pair["pair_id"])?)?,"model":pair["model"],"reason":body.get("reason").cloned().unwrap_or(Value::Null),"created_at":at,"limits":{"worker_seconds":match operation{"init"=>300,"status"=>180,"reconcile"=>300,"smoke"=>1500,"compare"=>3600,_=>11700},"cancel_grace_seconds":240}});
        // The immutable exact body is saved before the thread can dispatch.
        files::new(&dir.join("submission.json"), body)?;
        files::save_yaml(&dir.join("request.yaml"), &request, false)?;
        if let Some(client) = body.get("client_request_id") {
            files::new(
                &self
                    .config
                    .root
                    .join("requests")
                    .join(format!("{}.json", text(client)?)),
                &json!({"namespace_id":self.namespace,"body":body,"create":create,"run_id":id,"pair_id":pair["pair_id"]}),
            )?;
        }
        let mut job = json!({"schema":"metahz.rfic-circuit-t1-job/1","run_id":id,"pair_id":pair["pair_id"],"operation":operation,"arm":arm,"campaign_id":campaign_id,"status":"queued","phase":"queued","created_at":at,"updated_at":at,"cancel_requested":false,"usage":null,"error":null});
        self.save_job(&job, false)?;
        self.jobs.insert(id.clone(), job.clone());
        job["status"] = json!("running");
        job["phase"] = json!("running");
        self.save_job(&job, true)?;
        self.jobs.insert(id.clone(), job.clone());
        let config = self.config.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let signal = cancel.clone();
        request["run_id"] = json!(id);
        match std::thread::Builder::new()
            .name(format!("t1-{operation}"))
            .spawn(move || Completion::Job(operations::perform(&config, &request, signal)))
        {
            Ok(thread) => {
                self.active = Some(Active {
                    id: Some(id),
                    cancel,
                    thread,
                })
            }
            Err(e) => {
                self.unknown = true;
                return Err(format!(
                    "T1 thread start failed after durable reservation: {e}"
                ));
            }
        }
        Ok(if create {
            json!({"pair":pairs::public(&pair),"job":job})
        } else {
            job
        })
    }
    fn cancel(&mut self, id: &str) -> Result<Value> {
        let mut job = self.jobs.get(id).cloned().ok_or("Unknown T1 job")?;
        if let Some(a) = &self.active
            && a.id.as_deref() == Some(id)
        {
            a.cancel.store(true, Ordering::SeqCst);
            job["cancel_requested"] = json!(true);
            job["status"] = json!("cancelling");
            job["phase"] = json!("cancel_requested");
            job["updated_at"] = json!(files::now()?);
            self.save_job(&job, true)?;
            if let Some(arm) = job["arm"].as_str() {
                let root = pairs::directory(&self.config.root, text(&job["pair_id"])?)?.join(arm);
                let path = root.join("cancel.requested");
                if !path.exists() {
                    files::new(
                        &path,
                        &json!({"schema":"metahz.rfic-circuit-t1-runtime-cancel/1","run_id":id,"campaign_id":job["campaign_id"],"created_at":job["updated_at"]}),
                    )?;
                }
            }
            self.jobs.insert(id.into(), job.clone());
        }
        Ok(job)
    }
    fn pair_public(&self, id: &str, jobs: bool) -> Result<Value> {
        let mut v = pairs::public(&pairs::load(&self.config.root, id)?);
        if jobs {
            v["jobs"] = json!(
                self.jobs
                    .values()
                    .rev()
                    .filter(|j| j["pair_id"] == id)
                    .take(100)
                    .collect::<Vec<_>>()
            )
        }
        Ok(v)
    }
    fn result(&self, id: &str) -> Result<Value> {
        let job = self.jobs.get(id).ok_or("Unknown T1 job")?;
        let v = files::json(&self.job_path(id, "result.json")?, 8 << 20)?;
        if v["schema"] != "metahz.rfic-circuit-t1-job-record/1"
            || v["job"] != *job
            || v["outcome"] != job["status"]
            || v["report"]["pair_id"] != job["pair_id"]
        {
            return Err("T1 retained report differs from owning job".into());
        }
        if files::json(&self.job_path(id, "close.json")?, 64 << 10)?["cleanup_verified"] != true {
            return Err("T1 report has unverified cleanup".into());
        }
        let pair = pairs::load(&self.config.root, text(&job["pair_id"])?)?;
        let root = pairs::directory(&self.config.root, text(&job["pair_id"])?)?;
        match text(&job["operation"])? {
            "compare" => comparison::verify(
                &self.config,
                &pair,
                &files::json(&self.job_path(id, "report-source.json")?, 8 << 20)?,
                &v["report"],
            )?,
            "smoke" => pilot::verify_evidence(
                &root.join("smoke"),
                &files::json(&self.job_path(id, "report-source.json")?, 8 << 20)?,
                text(&job["pair_id"])?,
                &v["report"],
            )?,
            "run" | "status" => pairs::verify_arm_evidence(
                &root.join(text(&job["arm"])?),
                &files::json(&self.job_path(id, "report-source.json")?, 8 << 20)?,
                &v["report"],
            )?,
            "init" => {
                for arm in ["control", "ado"] {
                    let c = files::yaml(&root.join(arm).join("campaign.yaml"), 1 << 20)?;
                    if v["report"]["arms"][arm]["campaign"]
                        != metaclaw_amplifier::t1::reports::inputs(&c)?
                        || c["id"] != pair["arms"][arm]
                    {
                        return Err(
                            "Initialization report differs from exact captured campaign".into()
                        );
                    }
                }
            }
            "reconcile" => {
                if v["report"]["campaign_id"] != job["campaign_id"]
                    || v["report"]["arm"] != job["arm"]
                {
                    return Err("Reconciliation report owner differs".into());
                }
            }
            _ => return Err("Unknown retained report operation".into()),
        }
        Ok(v)
    }
    pub fn dispatch(&mut self, tail: &str, post: bool, body: Option<&Value>) -> Result<Reply> {
        self.poll()?;
        let parts = tail.trim_matches('/').split('/').collect::<Vec<_>>();
        let body = body.unwrap_or(&Value::Null);
        let value = match (post, parts.as_slice()) {
            (false, ["capabilities"]) => self.capabilities(),
            (false, ["readiness"]) => self.readiness.clone(),
            (true, ["readiness"]) => {
                closed(body, &[])?;
                self.idle()?;
                self.check_readiness()?;
                self.readiness.clone()
            }
            (true, ["campaigns"]) => self.start(body, true)?,
            (false, ["campaigns"]) => {
                let mut pairs = vec![];
                for entry in
                    fs::read_dir(self.config.root.join("catalog")).map_err(|e| e.to_string())?
                {
                    let p = entry.map_err(|e| e.to_string())?.path();
                    files::safe(&p)?;
                    if pairs.len() >= 128 {
                        return Err("T1 pair catalogue exceeds bound".into());
                    }
                    pairs.push(
                        self.pair_public(
                            p.file_stem()
                                .and_then(|s| s.to_str())
                                .ok_or("Invalid pair catalogue name")?,
                            false,
                        )?,
                    )
                }
                pairs.sort_by(|a, b| b["created_at"].as_str().cmp(&a["created_at"].as_str()));
                json!({"pairs":pairs.into_iter().take(100).collect::<Vec<_>>()})
            }
            (false, ["campaigns", id]) => self.pair_public(id, true)?,
            (false, ["campaigns", id, "comparison"] | ["comparisons", id]) => {
                let pair = pairs::load(&self.config.root, id)?;
                let run = pair["comparison_run_id"].as_str().ok_or("No completed comparison has been admitted; partial records remain available by job ID")?;
                let v = self.result(run)?;
                if v["job"]["operation"] != "compare"
                    || v["job"]["pair_id"] != *id
                    || v["outcome"] != "completed"
                {
                    return Err("Saved comparison owner differs".into());
                }
                json!({"schema":"metahz.rfic-circuit-t1-comparison-record/1","pair_id":id,"run_id":run,"job":v["job"],"reported_at":v["reported_at"],"outcome":v["outcome"],"error":v["error"],"usage":v["job"]["usage"],"report":v["report"]})
            }
            (true, ["jobs"]) => self.start(body, false)?,
            (false, ["jobs"]) => json!({"jobs":self.history()["jobs"]}),
            (false, ["requests", id]) => {
                if !client_id(id) {
                    return Err("Invalid circuit client request identity".into());
                }
                let binding = files::json(
                    &self.config.root.join("requests").join(format!("{id}.json")),
                    64 << 10,
                )?;
                let create = binding["create"]
                    .as_bool()
                    .ok_or("Invalid saved request route")?;
                let prior = self
                    .repeated_submission(&binding["body"], create)?
                    .ok_or("Saved request binding is incomplete")?;
                let job = if create { &prior["job"] } else { &prior };
                if binding["namespace_id"] != self.namespace
                    || binding["body"]["client_request_id"] != *id
                    || binding["run_id"] != job["run_id"]
                    || binding["pair_id"] != job["pair_id"]
                {
                    return Err("Saved request namespace or job differs".into());
                }
                binding
            }
            (false, ["jobs", id]) => self.jobs.get(*id).cloned().ok_or("Unknown T1 job")?,
            (true, ["jobs", id, "cancel"]) => {
                closed(body, &[])?;
                self.cancel(id)?
            }
            (false, ["jobs", id, "input"]) => {
                files::json(&self.job_path(id, "submission.json")?, 64 << 10)?
            }
            (false, ["jobs", id, "result"]) => self.result(id)?,
            (false, ["jobs", id, "artifacts", name]) => {
                if !["result.yaml", "request.yaml", "close.json"].contains(name) {
                    return Err("Unknown T1 artifact".into());
                }
                let bytes = if *name == "result.yaml" {
                    metaclaw_contracts::yaml_output::encode(&self.result(id)?, 8 << 20)
                        .map_err(|e| e.to_string())?
                        .into_bytes()
                } else {
                    if !self.jobs.contains_key(*id) {
                        return Err("Unknown T1 job".into());
                    }
                    files::bytes(&self.job_path(id, name)?, 1 << 20)?
                };
                return Ok(Reply::Artifact {
                    name: (*name).into(),
                    content_type: if name.ends_with("json") {
                        "application/json"
                    } else {
                        "application/yaml"
                    },
                    bytes,
                });
            }
            _ => return Err("Unknown T1 route or operation".into()),
        };
        Ok(Reply::Json(value))
    }
    pub fn begin_close(&mut self) -> Result<()> {
        self.closing = true;
        if let Some(a) = &self.active {
            a.cancel.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
    /// Bounded cooperative shutdown for bootstrap/service failures. A timeout
    /// never drops the active thread or unlocks its namespace. Its durable
    /// unknown marker also prevents a later process from silently adopting it.
    pub fn close_bounded(&mut self, timeout: std::time::Duration) -> Result<Value> {
        if timeout > std::time::Duration::from_secs(300) {
            return Err("T1 close wait exceeds the five-minute operational ceiling".into());
        }
        self.begin_close()?;
        let deadline = std::time::Instant::now() + timeout;
        loop {
            self.poll()?;
            if self.active.is_none() {
                return self.close();
            }
            if std::time::Instant::now() >= deadline {
                self.unknown = true;
                self.last_close = json!({"cleanup_verified":false,"controller_joined":false,"reason":"Bounded T1 close elapsed while the owned controller remained active","owner_retained":true});
                let path = self.config.root.join("close-timeout.json");
                if !path.exists() {
                    files::new(&path, &self.close_receipt())?;
                }
                return Err("T1 close deadline elapsed; controller and lease remain owned, completion unknown".into());
            }
            std::thread::sleep(
                std::time::Duration::from_millis(20)
                    .min(deadline.saturating_duration_since(std::time::Instant::now())),
            );
        }
    }
    pub fn close_receipt(&self) -> Value {
        json!({"schema":"metaclaw.rfic-t1-service-close/1","namespace_id":self.namespace,"cleanup_verified":self.active.is_none()&&!self.unknown,"controller_active":self.active.is_some(),"completion_unknown":self.unknown,"last_controller_close":self.last_close})
    }
    pub fn close(&mut self) -> Result<Value> {
        self.begin_close()?;
        self.poll()?;
        if self.active.is_some() {
            return Err("T1 controller is still closing; poll until it joins".into());
        }
        let receipt = self.close_receipt();
        if let Some(lease) = self.lease.take() {
            lease.unlock().map_err(|e| e.to_string())?;
        }
        Ok(receipt)
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        if let Some(a) = self.active.take() {
            a.cancel.store(true, Ordering::SeqCst);
            let _ = a.thread.join();
        }
        if let Some(lease) = self.lease.take() {
            let _ = lease.unlock();
        }
    }
}

#[cfg(test)]
mod close_tests {
    use super::*;
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };

    // No process or provider is launched. An explicit gate makes controller
    // ownership deterministic while exercising the real lease/close logic.
    fn held_controller() -> (Service, mpsc::Sender<()>, PathBuf) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/t1-close-tests")
            .join(files::id().unwrap());
        files::directory(&root).unwrap();
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(root.join("owner.lock"))
            .unwrap();
        lease.try_lock().unwrap();
        let (send, receive) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            receive.recv().unwrap();
            Completion::Readiness(Ok((json!({"ready":false}), true)))
        });
        let config = Config {
            root: root.clone(),
            native: native::Config {
                worker_executable: root.join("unused-worker"),
                ngspice_executable: root.join("unused-native"),
                expected_version: "ngspice-inert-test".into(),
            },
            source_root: root.join("source"),
            source_files: vec![],
            model_root: root.join("models"),
            model_endpoint: "http://127.0.0.1:1".into(),
            default_model: "fixture:1".into(),
        };
        (
            Service {
                config,
                namespace: "0123456789ab".into(),
                lease: Some(lease),
                jobs: BTreeMap::new(),
                active: Some(Active {
                    id: None,
                    cancel: Arc::new(AtomicBool::new(false)),
                    thread,
                }),
                readiness: Value::Null,
                closing: false,
                unknown: false,
                last_close: Value::Null,
            },
            send,
            root,
        )
    }

    #[test]
    fn timeout_preserves_thread_lease_and_durable_unknown_after_join() {
        let (mut service, release, root) = held_controller();
        let start = Instant::now();
        assert!(
            service
                .close_bounded(Duration::ZERO)
                .unwrap_err()
                .contains("remain owned")
        );
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(
            service
                .active
                .as_ref()
                .unwrap()
                .cancel
                .load(Ordering::SeqCst)
        );
        assert_eq!(service.close_receipt()["controller_active"], true);
        assert_eq!(service.close_receipt()["completion_unknown"], true);
        let second = OpenOptions::new()
            .read(true)
            .write(true)
            .open(root.join("owner.lock"))
            .unwrap();
        assert!(second.try_lock().is_err());
        assert_eq!(
            files::json(&root.join("close-timeout.json"), 64 << 10).unwrap()["cleanup_verified"],
            false
        );
        release.send(()).unwrap();
        let receipt = service.close_bounded(Duration::from_secs(2)).unwrap();
        assert_eq!(receipt["controller_active"], false);
        assert_eq!(receipt["last_controller_close"]["controller_joined"], true);
        assert_eq!(receipt["cleanup_verified"], false);
        assert_eq!(receipt["completion_unknown"], true);
        second.try_lock().unwrap();
        second.unlock().unwrap();
        drop(second);
        drop(service);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn completed_controller_is_joined_before_clean_close() {
        let (mut service, release, root) = held_controller();
        assert!(service.close_bounded(Duration::from_secs(301)).is_err());
        assert!(!service.closing);
        release.send(()).unwrap();
        let receipt = service.close_bounded(Duration::from_secs(2)).unwrap();
        assert_eq!(receipt["cleanup_verified"], true);
        assert_eq!(receipt["controller_active"], false);
        assert_eq!(receipt["last_controller_close"]["controller_joined"], true);
        assert!(!root.join("close-timeout.json").exists());
        drop(service);
        fs::remove_dir_all(root).unwrap();
    }
}
