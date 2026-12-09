use super::{Result, id, write};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub const FEATURE: &str = "antenna.hfss_candidate_verification";
const SOLVER: &str = "ansys_pyaedt";
const PROTOCOL: &str = "metaclaw.antenna-hfss-verification-worker/1";
const JOB_SCHEMA: &str = "metaclaw.antenna-hfss-verification-job/1";
pub const NOT_CONFIGURED: &str = "Ansys PyAEDT verification is not configured in this runtime";
const PHASES: &[&str] = &[
    "queued",
    "preflight_license",
    "construction",
    "adaptive_solve",
    "discrete_sweep",
    "result_verification",
];
const JOB_LIMIT: usize = 4096;
const BYTE_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub python: PathBuf,
    pub python_arguments: Vec<String>,
    pub working_directory: PathBuf,
    pub aedt_executable: PathBuf,
    pub aedt_version: String,
    #[serde(default)]
    pub allow_native_solve: bool,
    #[serde(default = "default_max_timeout")]
    pub max_native_timeout_seconds: u64,
    #[serde(default = "default_fence")]
    pub cancellation_fence_seconds: u64,
}

fn default_max_timeout() -> u64 {
    3600
}
fn default_fence() -> u64 {
    60
}

pub trait WorkerHandle: Send {
    fn send(&mut self, line: &Value) -> Result<()>;
    fn try_recv(&mut self) -> Vec<Value>;
    fn exited(&mut self) -> Result<Option<i32>>;
    fn kill(&mut self) -> Result<()>;
    fn pid(&self) -> Option<u32>;
}

pub type Spawner = Box<dyn FnMut(&Config, &Path) -> Result<Box<dyn WorkerHandle>> + Send>;

struct ProcessWorker {
    child: Child,
    stdin: ChildStdin,
    events: Receiver<Value>,
    reader: JoinHandle<()>,
    forced_exit_code: Option<i32>,
}

impl ProcessWorker {
    fn spawn(config: &Config, job_dir: &Path) -> Result<Box<dyn WorkerHandle>> {
        let mut command = Command::new(&config.python);
        command
            .args(&config.python_arguments)
            .current_dir(&config.working_directory)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(File::create(job_dir.join("worker-stderr.log"))?);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }
        let mut child = command.spawn()?;
        let stdin = child.stdin.take().expect("worker stdin was piped");
        let stdout = child.stdout.take().expect("worker stdout was piped");
        let (sender, events) = mpsc::channel();
        let reader = thread::Builder::new().name("hfss-verification-stdout".into()).spawn(move || {
            let mut stdout = BufReader::new(stdout);
            let mut line = Vec::new();
            loop {
                line.clear();
                let count = match stdout.by_ref().take((BYTE_LIMIT + 2) as u64).read_until(b'\n', &mut line) {
                    Ok(0) => break,
                    Ok(count) => count,
                    Err(_) => {
                        let _ = sender.send(json!({"event":"protocol_error","line":"worker stdout read failed"}));
                        break;
                    }
                };
                let ended = line.last() == Some(&b'\n');
                let content = line.strip_suffix(b"\n").unwrap_or(&line);
                let content = content.strip_suffix(b"\r").unwrap_or(content);
                let event = if content.len() > BYTE_LIMIT {
                    protocol_error(content)
                } else {
                    serde_json::from_slice(content).unwrap_or_else(|_| protocol_error(content))
                };
                if sender.send(event).is_err() {
                    break;
                }
                if !ended && count == BYTE_LIMIT + 2 && stdout.skip_until(b'\n').is_err() {
                    break;
                }
            }
        });
        match reader {
            Ok(reader) => Ok(Box::new(Self {
                child,
                stdin,
                events,
                reader,
                forced_exit_code: None,
            })),
            Err(error) => {
                if child.try_wait()?.is_none() {
                    child.kill()?;
                    child.wait()?;
                }
                Err(error.into())
            }
        }
    }
}

fn protocol_error(line: &[u8]) -> Value {
    let preview: String = String::from_utf8_lossy(&line[..line.len().min(2048)])
        .chars()
        .take(512)
        .collect();
    json!({"event":"protocol_error","line":preview})
}

impl WorkerHandle for ProcessWorker {
    fn send(&mut self, line: &Value) -> Result<()> {
        serde_json::to_writer(&mut self.stdin, line)?;
        self.stdin.write_all(b"\n")?;
        self.stdin.flush()?;
        Ok(())
    }

    fn try_recv(&mut self) -> Vec<Value> {
        self.events.try_iter().collect()
    }

    fn exited(&mut self) -> Result<Option<i32>> {
        if self.forced_exit_code.is_some() {
            return Ok(self.forced_exit_code);
        }
        let status = self.child.try_wait()?;
        // Normal completion requires the stdout drain before the terminal event is selected.
        Ok(status
            .filter(|_| self.reader.is_finished())
            .map(|status| status.code().unwrap_or(-1)))
    }

    fn kill(&mut self) -> Result<()> {
        if self.child.try_wait()?.is_none() {
            self.child.kill()?;
        }
        self.forced_exit_code = Some(self.child.wait()?.code().unwrap_or(-1));
        Ok(())
    }

    fn pid(&self) -> Option<u32> {
        Some(self.child.id())
    }
}

pub struct Service {
    config: Config,
    root: PathBuf,
    jobs: BTreeMap<String, Value>,
    active: Option<Active>,
    spawner: Spawner,
    spawn_count: usize,
    unresolved_this_process: HashSet<String>,
}

struct Active {
    id: String,
    worker: Box<dyn WorkerHandle>,
    deadline: Instant,
    stop_sent_at: Option<Instant>,
    terminal: Option<Value>,
}

pub fn valid_job_id(value: &str) -> bool {
    value.len() == 32 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn phase_index(value: &Value) -> Option<usize> {
    let phase = value.as_str()?;
    PHASES.iter().position(|known| *known == phase)
}

fn resolve_source(
    source: Option<&Value>,
    _job_id: &str,
    candidate_id: &str,
) -> std::result::Result<(Value, Value), String> {
    let source = source.ok_or("source job is not available in this runtime")?;
    if source["status"] != "succeeded" {
        return Err("source job has not succeeded".into());
    }
    if source["solver"] != "harp_v1" {
        return Err("source job is not a HARP result".into());
    }
    let scene = &source["scene"];
    if !scene.is_object()
        || !scene["id"].is_string()
        || scene.get("revision").is_none()
        || !scene["frequencies_hz"].is_array()
    {
        return Err("source job is not available in this runtime".into());
    }
    let candidate = source["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|entry| &entry["candidate"])
        .find(|candidate| candidate["id"] == candidate_id)
        .ok_or("candidate is not recorded in the source job")?;
    Ok((scene.clone(), candidate.clone()))
}

fn source_binding(job_id: &str, candidate_id: &str, scene: &Value) -> Value {
    json!({"job_id":job_id,"candidate_id":candidate_id,"scene_id":scene["id"],
        "scene_revision":scene["revision"]})
}

struct Request<'a> {
    job_id: &'a str,
    candidate_id: &'a str,
    client_id: Option<&'a str>,
    settings: Value,
    timeout: u64,
}

fn parse_request(
    body: &Value,
    submit: bool,
    max_timeout: u64,
) -> std::result::Result<Request<'_>, &'static str> {
    if body.as_object().map(|object| object.len()) != Some(if submit { 5 } else { 4 })
        || body["solver"] != SOLVER
    {
        return Err("verification request must contain exactly the expected keys and solver");
    }
    let job_id = body["source_job_id"]
        .as_str()
        .filter(|value| valid_job_id(value))
        .ok_or("source_job_id must be a 32-hex string")?;
    let candidate_id = body["source_candidate_id"]
        .as_str()
        .ok_or("source_candidate_id must be a string")?;
    let settings = body["settings"]
        .as_object()
        .ok_or("verification settings must be an object")?;
    if !settings
        .keys()
        .all(|key| matches!(key.as_str(), "native_timeout_seconds" | "hfss_setup"))
    {
        return Err("verification settings contain an unknown key");
    }
    if settings
        .get("hfss_setup")
        .is_some_and(|value| !value.is_object())
    {
        return Err("hfss_setup must be an object");
    }
    let timeout = match settings.get("native_timeout_seconds") {
        Some(value) => value
            .as_u64()
            .filter(|seconds| (60..=max_timeout.min(7200)).contains(seconds))
            .ok_or("native_timeout_seconds is outside the configured integer range")?,
        None => max_timeout,
    };
    let client_id = if submit {
        Some(
            body["client_request_id"]
                .as_str()
                .filter(|value| {
                    (8..=128).contains(&value.len())
                        && value
                            .bytes()
                            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
                })
                .ok_or("client_request_id must be 8..=128 characters of [A-Za-z0-9_-]")?,
        )
    } else {
        None
    };
    let mut settings = body["settings"].clone();
    settings["native_timeout_seconds"] = json!(timeout);
    Ok(Request {
        job_id,
        candidate_id,
        client_id,
        settings,
        timeout,
    })
}

fn requirement(id: &str, error: Option<&str>, message: &str) -> Value {
    json!({"id":id,"status":if error.is_some() {"unavailable"} else {"ok"},
        "message":error.unwrap_or(message)})
}

fn readiness_record(config: Option<&Config>, profile_error: Option<&str>) -> Value {
    json!({
        "schema":"metaclaw.antenna-hfss-verification-readiness/1",
        "solver":SOLVER,"feature":FEATURE,"ready":false,
        "profile":{"configured":config.is_some(),"aedt_version":config.filter(|c| c.aedt_version == "2024.2").map(|c| &c.aedt_version),
            "native_execution_permitted":config.is_some_and(|c| c.allow_native_solve)},
        "license":{"status":"not_checked","checked_by":"each job's own preflight before native allocation"},
        "requirements":[
            requirement("profile",profile_error,"Ansys PyAEDT verification profile is configured"),
            requirement("native_permission",(!config.is_some_and(|c| c.allow_native_solve))
                .then_some("Native HFSS verification is disabled by the runtime profile"),"Native HFSS verification is permitted")
        ]
    })
}

pub fn unconfigured_readiness(body: &Value) -> Value {
    let mut reply = readiness_record(None, Some(NOT_CONFIGURED));
    apply_readiness_context(&mut reply, body, None, false, default_max_timeout());
    reply
}

pub fn unconfigured_feature() -> Value {
    feature(Some(NOT_CONFIGURED), false)
}

fn feature(reason: Option<&str>, permitted: bool) -> Value {
    json!({"id":FEATURE,"version":1,"solver":SOLVER,"label":"Verify with Ansys PyAEDT",
        "scope":"Planar single-port ANT-021 envelope; one completed HARP candidate per job; no optimizer",
        "available":reason.is_none(),"reason":reason,"native_execution_permitted":permitted})
}

pub fn apply_unconfigured_context(
    reply: &mut Value,
    body: &Value,
    source: Option<&Value>,
    busy: bool,
) {
    apply_readiness_context(reply, body, source, busy, default_max_timeout());
}

fn apply_readiness_context(
    reply: &mut Value,
    body: &Value,
    source: Option<&Value>,
    busy: bool,
    max_timeout: u64,
) {
    let request = parse_request(body, false, max_timeout);
    let job_id = body["source_job_id"].as_str().filter(|id| valid_job_id(id));
    let candidate_id = body["source_candidate_id"].as_str();
    let bound = match (job_id, candidate_id) {
        (Some(job_id), Some(candidate_id)) => resolve_source(source, job_id, candidate_id)
            .map(|(scene, _)| source_binding(job_id, candidate_id, &scene)),
        _ => Err("source job is not available in this runtime".into()),
    };
    let requirements = reply["requirements"]
        .as_array_mut()
        .expect("readiness requirements");
    requirements.truncate(2);
    requirements.extend([
        requirement("request", request.err(), "Verification request is valid"),
        requirement(
            "source",
            bound.as_ref().err().map(String::as_str),
            "Completed HARP candidate is recorded",
        ),
        requirement(
            "compute",
            busy.then_some("Another compute owner or HFSS verification cleanup is active"),
            "Compute owner is available",
        ),
    ]);
    reply["ready"] = json!(requirements.iter().all(|row| row["status"] == "ok"));
    reply["compute"] = json!({"owner_busy":busy});
    reply["source"] = bound.unwrap_or(Value::Null);
}

fn terminal(status: &Value) -> bool {
    matches!(
        status.as_str(),
        Some("succeeded" | "failed" | "timed_out" | "cancelled" | "interrupted")
    )
}

fn finish(job: &mut Value, status: &str, error: Option<&str>) {
    let now = unix_ms();
    job["status"] = json!(status);
    job["finished_unix_ms"] = json!(now);
    if let Some(error) = error {
        job["error"] = json!(error);
    }
}

impl Service {
    pub fn open(config: Config, root: PathBuf) -> Result<Self> {
        Self::open_with_spawner(config, root, Box::new(ProcessWorker::spawn))
    }

    pub fn open_with_spawner(config: Config, root: PathBuf, spawner: Spawner) -> Result<Self> {
        if !(60..=7200).contains(&config.max_native_timeout_seconds) {
            return Err("HFSS verification max_native_timeout_seconds must be 60..=7200".into());
        }
        if !(1..=300).contains(&config.cancellation_fence_seconds) {
            return Err("HFSS verification cancellation_fence_seconds must be 1..=300".into());
        }
        let root = std::path::absolute(root)?;
        fs::create_dir_all(&root)?;
        let mut jobs = BTreeMap::new();
        let mut files = 0;
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("json")
                || !entry.file_type()?.is_file()
            {
                continue;
            }
            files += 1;
            if files > JOB_LIMIT {
                return Err("HFSS verification job store exceeds 4096 JSON files".into());
            }
            let mut bytes = Vec::new();
            File::open(&path)?
                .take((BYTE_LIMIT + 1) as u64)
                .read_to_end(&mut bytes)?;
            if bytes.len() > BYTE_LIMIT {
                return Err(
                    "HFSS verification job store contains a JSON file exceeding 16 MiB".into(),
                );
            }
            let Ok(mut job) = serde_json::from_slice::<Value>(&bytes) else {
                continue;
            };
            if job["schema"] != JOB_SCHEMA {
                continue;
            }
            let job_id = job["id"]
                .as_str()
                .filter(|value| valid_job_id(value))
                .ok_or("persisted verification job ID is invalid")?
                .to_owned();
            if path.file_stem().and_then(|stem| stem.to_str()) != Some(job_id.as_str()) {
                return Err("persisted verification job ID differs from its filename".into());
            }
            if !terminal(&job["status"]) {
                // Only the committed JSON is authoritative. An abandoned fragment
                // beside it must not block the atomic interruption update.
                match fs::remove_file(path.with_extension("partial")) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
                finish(
                    &mut job,
                    "interrupted",
                    Some(
                        "runtime restarted before the job reached a terminal state; not resubmitted",
                    ),
                );
                write(&path, &job)?;
            }
            jobs.insert(job_id, job);
        }
        Ok(Self {
            config,
            root,
            jobs,
            active: None,
            spawner,
            spawn_count: 0,
            unresolved_this_process: HashSet::new(),
        })
    }

    pub fn available(&self) -> bool {
        self.config.aedt_version == "2024.2"
            && self.config.aedt_executable.is_file()
            && self.config.python.is_file()
    }

    pub fn unavailable_reason(&self) -> Option<String> {
        if self.available() {
            None
        } else if self.config.aedt_version != "2024.2" {
            Some("Ansys PyAEDT verification requires AEDT version 2024.2".into())
        } else if !self.config.aedt_executable.is_file() {
            Some("Configured AEDT 2024.2 executable is absent".into())
        } else {
            Some("Configured HFSS verification Python executable is absent".into())
        }
    }

    pub fn busy(&self) -> bool {
        self.active.is_some() || !self.unresolved_this_process.is_empty()
    }

    pub fn owns(&self, id: &str) -> bool {
        self.jobs.contains_key(id)
    }

    pub fn feature(&self) -> Value {
        feature(
            self.unavailable_reason().as_deref(),
            self.config.allow_native_solve,
        )
    }

    pub fn readiness(&self, body: &Value, source: Option<&Value>, other_owner_busy: bool) -> Value {
        let mut reply = readiness_record(Some(&self.config), self.unavailable_reason().as_deref());
        apply_readiness_context(
            &mut reply,
            body,
            source,
            other_owner_busy || self.busy(),
            self.config.max_native_timeout_seconds,
        );
        reply
    }

    pub fn submit(
        &mut self,
        body: &Value,
        source: Option<&Value>,
        other_owner_busy: bool,
    ) -> Result<Value> {
        let request = parse_request(body, true, self.config.max_native_timeout_seconds)?;
        let client_id = request
            .client_id
            .expect("submission requires a client_request_id");
        let inputs = json!({"source_job_id":request.job_id,"source_candidate_id":request.candidate_id,
            "settings":request.settings});
        if let Some(job) = self
            .jobs
            .values()
            .find(|job| job["client_request_id"] == client_id)
        {
            if job["request"] != inputs {
                return Err("client_request_id was already used with different inputs".into());
            }
            return Ok(job.clone());
        }

        let readiness_body = json!({"solver":SOLVER,"source_job_id":request.job_id,
            "source_candidate_id":request.candidate_id,"settings":request.settings});
        let readiness = self.readiness(&readiness_body, source, other_owner_busy);
        if readiness["ready"] != true {
            let messages = readiness["requirements"]
                .as_array()
                .expect("readiness requirements")
                .iter()
                .filter(|row| row["status"] == "unavailable")
                .filter_map(|row| row["message"].as_str())
                .collect::<Vec<_>>();
            return Err(messages.join("; ").into());
        }
        if self.jobs.len() >= JOB_LIMIT {
            return Err("HFSS verification job store already has 4096 jobs".into());
        }

        let job_id = id()?;
        let path = self.root.join(format!("{job_id}.json"));
        if self.owns(&job_id) || path.exists() {
            return Err("HFSS verification job ID already exists".into());
        }
        let (scene, candidate) = resolve_source(source, request.job_id, request.candidate_id)?;
        let job_dir = self.root.join(&job_id);
        fs::create_dir(&job_dir)?;
        let now = unix_ms();
        let mut job = json!({
            "schema":JOB_SCHEMA,"id":job_id,"kind":"hfss_candidate_verification","solver":SOLVER,
            "status":"queued","phase_history":[{"phase":"queued","unix_ms":now}],
            "client_request_id":client_id,"request":inputs,"source":readiness["source"],
            "scene":scene,"candidate":candidate,"stop_requested":false,"stop_reason":null,
            "worker_pid":null,"created_unix_ms":now,"finished_unix_ms":null,"error":null,"result":null,
            "native_progress":null,"late_result_discarded":false,"foreign_events":0,
            "cleanup":{"worker_exit_observed":false,"exit_code":null,"killed_after_fence":false,
                "cleanup_unresolved":false},
            "evidence_layers":{"fixture_contract":"not a native result","native_execution":"pending",
                "numerical_convergence":"pending","scientific_qualification":"not_claimed"}
        });
        write(&path, &job)?;
        self.jobs.insert(job_id.clone(), job.clone());
        let mut worker = match (self.spawner)(&self.config, &job_dir) {
            Ok(worker) => worker,
            Err(error) => {
                let message = format!("worker start failed: {error}");
                finish(&mut job, "failed", Some(&message));
                self.save(&job_id, job)?;
                return Err(message.into());
            }
        };
        self.spawn_count += 1;
        let command = json!({"command":"evaluate","protocol":PROTOCOL,"job_id":job_id,
            "scene":scene,"candidate":candidate,"settings":request.settings,
            "output_dir":job_dir.join("native-output")});
        if let Err(error) = worker.send(&command) {
            let mut message = format!("worker evaluate send failed: {error}");
            match worker.kill() {
                Ok(()) => {
                    job["cleanup"]["worker_exit_observed"] = json!(true);
                    job["cleanup"]["exit_code"] =
                        json!(worker.exited().ok().flatten().unwrap_or(-1));
                }
                Err(error) => {
                    message.push_str(&format!("; worker cleanup failed: {error}"));
                    job["cleanup"]["cleanup_unresolved"] = json!(true);
                    self.unresolved_this_process.insert(job_id.clone());
                }
            }
            finish(&mut job, "failed", Some(&message));
            self.save(&job_id, job)?;
            return Err(message.into());
        }
        job["worker_pid"] = json!(worker.pid());
        self.active = Some(Active {
            id: job_id.clone(),
            worker,
            deadline: Instant::now() + Duration::from_secs(request.timeout + 900),
            stop_sent_at: None,
            terminal: None,
        });
        self.save(&job_id, job.clone())?;
        Ok(job)
    }

    fn save(&mut self, id: &str, job: Value) -> Result<()> {
        self.jobs.insert(id.to_owned(), job);
        write(&self.root.join(format!("{id}.json")), &self.jobs[id])
    }

    pub fn status(&self, id: &str) -> Result<Value> {
        self.jobs
            .get(id)
            .cloned()
            .ok_or_else(|| "verification job absent".into())
    }

    pub fn stop(&mut self, id: &str) -> Result<Value> {
        let mut job = self.status(id)?;
        if terminal(&job["status"]) || job["stop_requested"] == true {
            return Ok(job);
        }
        let active = self
            .active
            .as_mut()
            .filter(|active| active.id == id)
            .ok_or("verification worker absent")?;
        let sent = request_stop(active, &mut job, "user", Instant::now());
        self.save(id, job.clone())?;
        // If the pipe closed during Stop, the exit/fence path still owns finalization.
        if let Err(error) = sent {
            eprintln!("metaclaw-runtime: hfss verification cancel send error: {error}");
        }
        Ok(job)
    }

    pub fn poll(&mut self) -> Result<()> {
        self.poll_at(Instant::now())
    }

    pub fn poll_at(&mut self, now: Instant) -> Result<()> {
        let Some(active) = self.active.as_mut() else {
            return Ok(());
        };
        let job_id = active.id.clone();
        let path = self.root.join(format!("{job_id}.json"));
        let job = self
            .jobs
            .get_mut(&job_id)
            .expect("active verification job exists");
        drain(active, job, &path)?;
        if active.stop_sent_at.is_none() && now >= active.deadline {
            let sent = request_stop(active, job, "timeout", now);
            write(&path, job)?;
            if let Err(error) = sent {
                eprintln!("metaclaw-runtime: hfss verification cancel send error: {error}");
            }
        }

        let mut exit = active.worker.exited()?;
        if exit.is_none()
            && active.stop_sent_at.is_some_and(|sent| {
                now >= sent + Duration::from_secs(self.config.cancellation_fence_seconds)
            })
        {
            let killed = active.worker.kill();
            job["cleanup"]["cleanup_unresolved"] = json!(true);
            self.unresolved_this_process.insert(job_id.clone());
            if killed.is_ok() {
                job["cleanup"]["killed_after_fence"] = json!(true);
            }
            write(&path, job)?;
            killed?;
            exit = Some(active.worker.exited().ok().flatten().unwrap_or(-1));
        }
        if let Some(code) = exit {
            // The stdout reader can enqueue a terminal event between the first drain and exit.
            drain(active, job, &path)?;
            let mut finished = job.clone();
            finished["cleanup"]["worker_exit_observed"] = json!(true);
            finished["cleanup"]["exit_code"] = json!(code);
            finalize(
                &mut finished,
                active.terminal.as_ref(),
                &self.root.join(&job_id),
            )?;
            write(&path, &finished)?;
            *job = finished;
            self.active = None;
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn spawn_count(&self) -> usize {
        self.spawn_count
    }
}

fn request_stop(active: &mut Active, job: &mut Value, reason: &str, now: Instant) -> Result<()> {
    let sent = active
        .worker
        .send(&json!({"command":"cancel","job_id":active.id}));
    job["stop_requested"] = json!(true);
    job["stop_reason"] = json!(reason);
    active.stop_sent_at = Some(now);
    sent
}

fn drain(active: &mut Active, job: &mut Value, path: &Path) -> Result<()> {
    let mut persistence = Ok(());
    for event in active.worker.try_recv() {
        let kind = event["event"].as_str().unwrap_or_default();
        if !matches!(kind, "ready" | "protocol_error") && event["job_id"] != active.id {
            job["foreign_events"] = json!(job["foreign_events"].as_u64().unwrap_or(0) + 1);
        } else {
            match kind {
                "phase" => {
                    if !matches!((phase_index(&event["phase"]), phase_index(&job["status"])),
                        (Some(next), Some(current)) if next > current)
                    {
                        continue;
                    }
                    job["status"] = event["phase"].clone();
                    job["phase_history"]
                        .as_array_mut()
                        .expect("job phase history")
                        .push(json!({"phase":event["phase"],"unix_ms":unix_ms()}));
                }
                "native_progress" => job["native_progress"] = event["value"].clone(),
                "protocol_error" => job["error"] = json!("worker protocol error"),
                "succeeded" | "failed" | "cancelled" => {
                    if active.terminal.is_none() {
                        active.terminal = Some(event);
                    }
                    continue;
                }
                _ => continue,
            }
        }
        let saved = write(path, job);
        persistence = persistence.and(saved);
    }
    persistence
}

fn finalize(job: &mut Value, event: Option<&Value>, job_dir: &Path) -> Result<()> {
    let terminal_kind = event.and_then(|value| value["event"].as_str());
    if job["stop_requested"] == true {
        job["late_result_discarded"] = json!(terminal_kind == Some("succeeded"));
        let status = if job["stop_reason"] == "timeout" {
            "timed_out"
        } else {
            "cancelled"
        };
        finish(job, status, None);
        return Ok(());
    }
    match terminal_kind {
        Some("succeeded") => {
            let result = &event.expect("terminal event")["result"];
            match verify_result(job, result) {
                Ok(()) => {
                    job["result"] = result.clone();
                    job["evidence_layers"]["native_execution"] = json!("completed");
                    job["evidence_layers"]["numerical_convergence"] = json!("converged");
                    finish(job, "succeeded", None);
                }
                Err(message) => {
                    write(&job_dir.join("rejected-result.json"), result)?;
                    finish(
                        job,
                        "failed",
                        Some(&format!("result verification refused: {message}")),
                    );
                }
            }
        }
        Some("failed") => {
            let error: String = event
                .and_then(|value| value["error"].as_str())
                .unwrap_or("worker reported failure without an error")
                .chars()
                .take(4096)
                .collect();
            finish(job, "failed", Some(&error));
        }
        Some("cancelled") => finish(
            job,
            "cancelled",
            Some("worker reported cancellation without an accepted Stop"),
        ),
        _ => finish(
            job,
            "failed",
            Some("worker exited without a terminal event"),
        ),
    }
    Ok(())
}

fn verify_result(job: &Value, result: &Value) -> std::result::Result<(), String> {
    if result["solver"] != SOLVER {
        return Err("solver differs from ansys_pyaedt".into());
    }
    if result["scene"] != job["scene"] {
        return Err("scene differs from the recorded source scene".into());
    }
    if result["candidate"] != job["candidate"] {
        return Err("candidate differs from the recorded source candidate".into());
    }
    let frequencies = result["frequencies_hz"]
        .as_array()
        .ok_or("frequencies_hz must be an array")?;
    if result["frequencies_hz"] != job["scene"]["frequencies_hz"] {
        return Err("frequencies_hz differ from the recorded sample order or values".into());
    }
    if result["reference_ohm"].as_f64() != Some(50.0) {
        return Err("reference_ohm must equal 50".into());
    }
    for key in ["s11", "impedance_ohm"] {
        let samples = result[key]
            .as_array()
            .filter(|samples| samples.len() == frequencies.len())
            .ok_or_else(|| format!("{key} sample count differs from frequencies_hz"))?;
        for (index, sample) in samples.iter().enumerate() {
            let pair = sample
                .as_array()
                .filter(|pair| pair.len() == 2)
                .ok_or_else(|| format!("{key} sample {index} must be a complex pair"))?;
            if pair
                .iter()
                .any(|value| !value.as_f64().is_some_and(f64::is_finite))
            {
                return Err(format!(
                    "{key} sample {index} contains a non-finite component"
                ));
            }
        }
    }
    let evidence = &result["evidence"];
    let run = evidence["native_run_id"]
        .as_str()
        .filter(|id| !id.is_empty())
        .ok_or("native_run_id is missing or empty")?;
    if evidence["execution"] != "completed" {
        return Err("native execution was not completed".into());
    }
    if evidence["fresh_solve_performed"] != true {
        return Err("fresh native solve was not established".into());
    }
    if evidence["hfss_api"]["run_id"] != run {
        return Err("hfss_api.run_id differs from native_run_id".into());
    }
    if evidence["convergence"] != true {
        return Err("native adaptive convergence was not established".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    const SOURCE_ID: &str = "0123456789abcdef0123456789abcdef";

    #[derive(Default)]
    struct WorkerState {
        sent: Vec<Value>,
        events: Vec<Value>,
        exit: Option<i32>,
        killed: bool,
    }

    struct FakeWorker(Arc<Mutex<WorkerState>>);

    impl WorkerHandle for FakeWorker {
        fn send(&mut self, line: &Value) -> Result<()> {
            self.0.lock().unwrap().sent.push(line.clone());
            Ok(())
        }
        fn try_recv(&mut self) -> Vec<Value> {
            std::mem::take(&mut self.0.lock().unwrap().events)
        }
        fn exited(&mut self) -> Result<Option<i32>> {
            Ok(self.0.lock().unwrap().exit)
        }
        fn kill(&mut self) -> Result<()> {
            let mut state = self.0.lock().unwrap();
            state.killed = true;
            state.exit = Some(1);
            Ok(())
        }
        fn pid(&self) -> Option<u32> {
            Some(1234)
        }
    }

    struct Fixture {
        root: PathBuf,
        config: Config,
        worker: Arc<Mutex<WorkerState>>,
    }

    impl Fixture {
        fn new() -> Self {
            let root = std::env::current_dir()
                .unwrap()
                .join("tmp")
                .join(format!("hfss-verification-test-{}", id().unwrap()));
            fs::create_dir_all(&root).unwrap();
            let python = root.join("python.exe");
            let aedt_executable = root.join("ansysedt.exe");
            File::create(&python).unwrap();
            File::create(&aedt_executable).unwrap();
            let config = Config {
                python,
                python_arguments: Vec::new(),
                working_directory: root.clone(),
                aedt_executable,
                aedt_version: "2024.2".into(),
                allow_native_solve: true,
                max_native_timeout_seconds: default_max_timeout(),
                cancellation_fence_seconds: default_fence(),
            };
            Self {
                root,
                config,
                worker: Arc::default(),
            }
        }

        fn store(&self) -> PathBuf {
            self.root.join("jobs")
        }

        fn open(&self) -> Service {
            let worker = Arc::clone(&self.worker);
            Service::open_with_spawner(
                self.config.clone(),
                self.store(),
                Box::new(move |_, dir| {
                    let id = dir.file_name().unwrap().to_str().unwrap();
                    let record: Value = serde_json::from_reader(File::open(
                        dir.parent().unwrap().join(format!("{id}.json")),
                    )?)?;
                    assert_eq!(record["id"], id);
                    assert_eq!(record["status"], "queued");
                    assert!(record["worker_pid"].is_null());
                    *worker.lock().unwrap() = WorkerState::default();
                    Ok(Box::new(FakeWorker(Arc::clone(&worker))))
                }),
            )
            .unwrap()
        }

        fn event(&self, event: Value) {
            self.worker.lock().unwrap().events.push(event);
        }

        fn exit(&self, code: i32) {
            self.worker.lock().unwrap().exit = Some(code);
        }

        fn success(&self, job: &Value, result: Value) {
            self.event(json!({"event":"succeeded","job_id":job["id"],"result":result}));
            self.exit(0);
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            if !std::thread::panicking() {
                assert_eq!(
                    self.root.parent(),
                    Some(std::env::current_dir().unwrap().join("tmp").as_path())
                );
                fs::remove_dir_all(&self.root).unwrap();
            }
        }
    }

    fn source() -> Value {
        json!({"id":SOURCE_ID,"status":"succeeded","solver":"harp_v1",
            "scene":{"id":"s1","revision":3,"frequencies_hz":[1e9,2e9,3e9]},
            "candidates":[{"candidate":{"id":"c1"}}]})
    }

    fn readiness_body() -> Value {
        json!({"solver":SOLVER,"source_job_id":SOURCE_ID,"source_candidate_id":"c1","settings":{}})
    }

    fn body() -> Value {
        let mut body = readiness_body();
        body["client_request_id"] = json!("request-1");
        body
    }

    fn submit(service: &mut Service) -> Value {
        service.submit(&body(), Some(&source()), false).unwrap()
    }

    fn good_result(job: &Value) -> Value {
        json!({"solver":SOLVER,"scene":job["scene"],"candidate":job["candidate"],
            "frequencies_hz":job["scene"]["frequencies_hz"],"reference_ohm":50,
            "s11":[[0.1,-0.2],[0.1,-0.2],[0.1,-0.2]],
            "impedance_ohm":[[50.0,1.0],[50.0,1.0],[50.0,1.0]],
            "evidence":{"native_run_id":"run1","execution":"completed","fresh_solve_performed":true,
                "convergence":true,"hfss_api":{"run_id":"run1"}}})
    }

    fn job_id(job: &Value) -> &str {
        job["id"].as_str().unwrap()
    }

    fn check_requirement(reply: &Value, id: &str, status: &str) {
        let requirements = reply["requirements"].as_array().unwrap();
        assert_eq!(
            requirements
                .iter()
                .map(|row| row["id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "profile",
                "native_permission",
                "request",
                "source",
                "compute"
            ]
        );
        let row = requirements.iter().find(|row| row["id"] == id).unwrap();
        assert_eq!(row["status"], status);
    }

    #[test]
    fn readiness_reports_every_requirement_without_spawning() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let reply = service.readiness(&readiness_body(), Some(&source()), false);
        assert_eq!(reply["ready"], true);
        for key in [
            "profile",
            "native_permission",
            "request",
            "source",
            "compute",
        ] {
            check_requirement(&reply, key, "ok");
        }
        assert_eq!(reply["license"]["status"], "not_checked");
        assert_eq!(
            reply["source"],
            json!({"job_id":SOURCE_ID,"candidate_id":"c1","scene_id":"s1","scene_revision":3})
        );
        service.config.allow_native_solve = false;
        let reply = service.readiness(&readiness_body(), Some(&source()), false);
        assert_eq!(reply["ready"], false);
        check_requirement(&reply, "native_permission", "unavailable");
        service.config.allow_native_solve = true;
        let reply = service.readiness(&readiness_body(), Some(&source()), true);
        assert_eq!(reply["ready"], false);
        check_requirement(&reply, "compute", "unavailable");
        assert_eq!(service.spawn_count(), 0);
    }

    #[test]
    fn unconfigured_or_wrong_version_profile_is_unavailable() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        for (version, executable) in [
            ("2025.2", fixture.config.aedt_executable.clone()),
            ("2024.2", fixture.root.join("absent.exe")),
        ] {
            service.config.aedt_version = version.into();
            service.config.aedt_executable = executable;
            assert!(!service.available());
            check_requirement(
                &service.readiness(&readiness_body(), Some(&source()), false),
                "profile",
                "unavailable",
            );
            assert!(service.submit(&body(), Some(&source()), false).is_err());
        }
        let reply = unconfigured_readiness(&readiness_body());
        assert_eq!(reply["ready"], false);
        assert_eq!(reply["profile"]["configured"], false);
        assert_eq!(reply["requirements"][0]["message"], NOT_CONFIGURED);
    }

    #[test]
    fn stale_or_unknown_source_is_refused_before_dispatch() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let mut running = source();
        running["status"] = json!("running");
        let mut other_solver = source();
        other_solver["solver"] = json!("other");
        let mut unknown = body();
        unknown["source_candidate_id"] = json!("absent");
        for (request, job, expected) in [
            (body(), None, "source job is not available in this runtime"),
            (body(), Some(running), "source job has not succeeded"),
            (
                body(),
                Some(other_solver),
                "source job is not a HARP result",
            ),
            (
                unknown,
                Some(source()),
                "candidate is not recorded in the source job",
            ),
        ] {
            assert_eq!(
                service
                    .submit(&request, job.as_ref(), false)
                    .unwrap_err()
                    .to_string(),
                expected
            );
        }
        assert_eq!(service.spawn_count(), 0);
        assert!(fs::read_dir(fixture.store()).unwrap().next().is_none());
    }

    #[test]
    fn request_shape_is_exact() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        assert!(
            service
                .submit(&readiness_body(), Some(&source()), false)
                .is_err()
        );
        for (key, value) in [
            ("extra", json!(true)),
            ("client_request_id", json!("invalid!")),
            ("settings", json!({"extra":true})),
            ("settings", json!({"native_timeout_seconds":59})),
            ("settings", json!({"native_timeout_seconds":7201})),
        ] {
            let mut request = body();
            request[key] = value;
            assert!(service.submit(&request, Some(&source()), false).is_err());
        }
        assert_eq!(service.spawn_count(), 0);
    }

    #[test]
    fn job_is_persisted_queued_before_worker_spawn_and_evaluate_line_is_exact() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        let worker = fixture.worker.lock().unwrap();
        assert_eq!(
            worker.sent,
            [
                json!({"command":"evaluate","protocol":PROTOCOL,"job_id":job["id"],
            "scene":source()["scene"],"candidate":source()["candidates"][0]["candidate"],
            "settings":{"native_timeout_seconds":3600},
            "output_dir":fixture.store().join(job_id(&job)).join("native-output")})
            ]
        );
        assert_eq!(job["worker_pid"], 1234);
    }

    #[test]
    fn identical_retry_returns_same_job_and_changed_input_is_refused() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        assert_eq!(service.submit(&body(), None, true).unwrap(), job);
        for (key, value) in [
            ("source_candidate_id", json!("c2")),
            ("settings", json!({"native_timeout_seconds":60})),
        ] {
            let mut request = body();
            request[key] = value;
            assert!(
                service
                    .submit(&request, Some(&source()), false)
                    .unwrap_err()
                    .to_string()
                    .contains("client_request_id was already used with different inputs")
            );
        }
        assert_eq!(service.spawn_count(), 1);
    }

    #[test]
    fn phases_advance_monotonically_to_verified_success() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        for phase in [
            "preflight_license",
            "construction",
            "adaptive_solve",
            "construction",
            "discrete_sweep",
            "result_verification",
        ] {
            fixture.event(json!({"event":"phase","job_id":job["id"],"phase":phase}));
        }
        let result = good_result(&job);
        fixture.success(&job, result.clone());
        service.poll().unwrap();
        let job = service.status(job_id(&job)).unwrap();
        assert_eq!(job["status"], "succeeded");
        assert_eq!(job["result"], result);
        assert_eq!(job["evidence_layers"]["native_execution"], "completed");
        assert_eq!(job["evidence_layers"]["numerical_convergence"], "converged");
        assert_eq!(
            job["phase_history"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| entry["phase"].as_str().unwrap())
                .collect::<Vec<_>>(),
            PHASES
        );
        assert!(!service.busy());
    }

    #[test]
    fn stop_is_idempotent_and_targets_only_its_job() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        let first = service.stop(job_id(&job)).unwrap();
        assert_eq!(service.stop(job_id(&job)).unwrap(), first);
        assert!(service.stop(SOURCE_ID).is_err());
        fixture.exit(0);
        service.poll().unwrap();
        assert_eq!(service.stop(job_id(&job)).unwrap()["status"], "cancelled");
        assert_eq!(
            fixture.worker.lock().unwrap().sent[1..],
            [json!({"command":"cancel","job_id":job["id"]})]
        );
    }

    #[test]
    fn success_arriving_after_accepted_stop_is_not_published() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        service.stop(job_id(&job)).unwrap();
        fixture.success(&job, good_result(&job));
        service.poll().unwrap();
        let job = service.status(job_id(&job)).unwrap();
        assert_eq!(job["status"], "cancelled");
        assert_eq!(job["late_result_discarded"], true);
        assert!(job["result"].is_null());
    }

    #[test]
    fn restart_reopens_active_job_as_interrupted_without_resubmission() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let completed = submit(&mut service);
        let result = good_result(&completed);
        fixture.success(&completed, result.clone());
        service.poll().unwrap();
        let mut request = body();
        request["client_request_id"] = json!("request-2");
        let active = service.submit(&request, Some(&source()), false).unwrap();
        drop(service);
        let mut reopened = fixture.open();
        let interrupted = reopened.status(job_id(&active)).unwrap();
        assert_eq!(interrupted["status"], "interrupted");
        assert_eq!(
            interrupted["error"],
            "runtime restarted before the job reached a terminal state; not resubmitted"
        );
        assert_eq!(
            reopened.status(job_id(&completed)).unwrap()["result"],
            result
        );
        assert_eq!(reopened.submit(&request, None, false).unwrap(), interrupted);
        assert_eq!(reopened.spawn_count(), 0);
    }

    #[test]
    fn deadline_sends_cancel_and_ends_timed_out() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        let now =
            Instant::now() + Duration::from_secs(fixture.config.max_native_timeout_seconds + 901);
        service.poll_at(now).unwrap();
        assert_eq!(
            service.status(job_id(&job)).unwrap()["stop_reason"],
            "timeout"
        );
        assert_eq!(
            fixture.worker.lock().unwrap().sent[1],
            json!({"command":"cancel","job_id":job["id"]})
        );
        fixture.event(json!({"event":"cancelled","job_id":job["id"]}));
        fixture.exit(0);
        service.poll_at(now).unwrap();
        assert_eq!(service.status(job_id(&job)).unwrap()["status"], "timed_out");
    }

    #[test]
    fn unresponsive_worker_is_killed_after_fence_and_compute_stays_fenced() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        service.stop(job_id(&job)).unwrap();
        service
            .poll_at(
                Instant::now() + Duration::from_secs(fixture.config.cancellation_fence_seconds + 1),
            )
            .unwrap();
        assert!(fixture.worker.lock().unwrap().killed);
        let job = service.status(job_id(&job)).unwrap();
        assert_eq!(job["status"], "cancelled");
        assert_eq!(
            job["cleanup"],
            json!({"worker_exit_observed":true,"exit_code":1,
            "killed_after_fence":true,"cleanup_unresolved":true})
        );
        assert!(service.busy());
        let mut request = body();
        request["client_request_id"] = json!("request-2");
        assert!(
            service
                .submit(&request, Some(&source()), false)
                .unwrap_err()
                .to_string()
                .contains("compute")
        );
        drop(service);
        let service = fixture.open();
        assert!(!service.busy());
        assert_eq!(service.status(job_id(&job)).unwrap(), job);
    }

    #[test]
    fn worker_exit_without_terminal_event_fails() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        fixture.exit(7);
        service.poll().unwrap();
        let job = service.status(job_id(&job)).unwrap();
        assert_eq!(job["status"], "failed");
        assert_eq!(job["error"], "worker exited without a terminal event");
        assert_eq!(job["cleanup"]["exit_code"], 7);
    }

    #[test]
    fn worker_failure_message_is_retained() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        fixture.event(json!({"event":"failed","job_id":job["id"],"error":"license refused"}));
        fixture.success(&job, good_result(&job));
        service.poll().unwrap();
        let job = service.status(job_id(&job)).unwrap();
        assert_eq!(job["status"], "failed");
        assert_eq!(job["error"], "license refused");
    }

    #[test]
    fn wrong_native_results_are_rejected() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let cases = [
            ("/s11", json!([[0.1, 0.2], [0.2, 0.3]]), "sample count"),
            ("/frequencies_hz", json!([2e9, 1e9, 3e9]), "sample order"),
            ("/reference_ohm", json!(75), "reference_ohm"),
            ("/s11/0/0", Value::Null, "non-finite"),
            ("/impedance_ohm/0/1", json!("1.0"), "non-finite"),
            ("/candidate/id", json!("c2"), "candidate differs"),
            ("/scene/revision", json!(4), "scene differs"),
            (
                "/evidence/convergence",
                json!(false),
                "native adaptive convergence was not established",
            ),
            (
                "/evidence/hfss_api/run_id",
                json!("run2"),
                "hfss_api.run_id",
            ),
            (
                "/evidence/native_run_id",
                Value::Null,
                "native_run_id is missing",
            ),
        ];
        for (index, (pointer, value, expected)) in cases.into_iter().enumerate() {
            let mut request = body();
            request["client_request_id"] = json!(format!("wrong-result-{index}"));
            let job = service.submit(&request, Some(&source()), false).unwrap();
            let mut result = good_result(&job);
            if pointer == "/evidence/native_run_id" {
                result["evidence"]
                    .as_object_mut()
                    .unwrap()
                    .remove("native_run_id");
            } else {
                *result.pointer_mut(pointer).unwrap() = value;
            }
            fixture.success(&job, result.clone());
            service.poll().unwrap();
            let job = service.status(job_id(&job)).unwrap();
            assert_eq!(job["status"], "failed");
            let error = job["error"].as_str().unwrap();
            assert!(
                error.starts_with("result verification refused: ") && error.contains(expected),
                "{error}"
            );
            assert!(job["result"].is_null());
            let path = fixture
                .store()
                .join(job_id(&job))
                .join("rejected-result.json");
            assert_eq!(
                serde_json::from_reader::<_, Value>(File::open(path).unwrap()).unwrap(),
                result
            );
        }
    }

    #[test]
    fn foreign_job_events_are_ignored() {
        let fixture = Fixture::new();
        let mut service = fixture.open();
        let job = submit(&mut service);
        fixture.event(json!({"event":"phase","job_id":SOURCE_ID,"phase":"adaptive_solve"}));
        service.poll().unwrap();
        let job = service.status(job_id(&job)).unwrap();
        assert_eq!(job["status"], "queued");
        assert_eq!(job["foreign_events"], 1);
    }

    #[test]
    fn studio_routes_dispatch_pyaedt_bodies_to_the_verification_owner() {
        let fixture = Fixture::new();
        let mut state = super::super::tests::lifecycle_fixture(fixture.root.clone());
        state.jobs.insert(SOURCE_ID.into(), source());
        state.hfss_verification = Some(fixture.open());
        let api = "/api/antenna/live/workspace";
        let readiness = state
            .api(&format!("{api}/readiness"), true, readiness_body())
            .unwrap();
        assert_eq!(
            readiness["schema"],
            "metaclaw.antenna-hfss-verification-readiness/1"
        );
        assert_eq!(readiness["ready"], true);
        let job = state
            .api(&format!("{api}/evaluations"), true, body())
            .unwrap();
        assert_eq!(job["schema"], JOB_SCHEMA);
        assert_eq!(
            state
                .api(&format!("{api}/jobs/{}", job_id(&job)), false, Value::Null)
                .unwrap(),
            job
        );
        let mut harp_body = readiness_body();
        harp_body["solver"] = json!("harp_v1");
        let harp = state
            .api(&format!("{api}/readiness"), true, harp_body)
            .unwrap();
        assert_ne!(harp["schema"], readiness["schema"]);
    }
}
