//! Original harmonic reduced-query service. A configured offline family is
//! admitted once per owned resident CPU process. This route does not train,
//! qualify, reconstruct full fields, run FDTD, or substitute a fallback.
use metaclaw_harp::whole_device::{evaluator, window_evaluator, window_evidence, worker};
mod family;
mod family_cache;
mod family_cuda;
mod setup;
pub use setup::validate_configuration;
pub(crate) use setup::family_id as valid_family_id;
pub use family_cuda::Deployment as CudaFamilyDeployment;
mod window;
fn validate_query(query: &Value) -> Result<()> {
    if query["schema"] == window_evidence::QUERY_SCHEMA {
        window_evidence::validate_query(query)
    } else {
        evaluator::validate_query(query)
    }
}
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread::JoinHandle,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
pub type Result<T> = std::result::Result<T, String>;
const DOCUMENT: u64 = 16 << 20;
const MAX_JOBS: usize = 128;
const NS: &str = "metaclaw.rust-whole-device-source-namespace/1";
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub worker: PathBuf,
    #[serde(default)]
    pub finite_window_worker: Option<PathBuf>,
    #[serde(default)]
    pub finite_window_family_worker: Option<PathBuf>,
    #[serde(default)]
    pub finite_window_family_cuda: Option<CudaFamilyDeployment>,
    /// Deployment-owner paths only. No request may select a file or executable.
    pub families: BTreeMap<String, PathBuf>,
    #[serde(default)]
    pub browser_origin: Option<String>,
}
struct Process {
    child: Child,
    input: Option<ChildStdin>,
    events: Receiver<Value>,
    reader: Option<JoinHandle<()>>,
    directory: PathBuf,
    family: String,
    config: Value,
    ready: Option<Value>,
    counter: u64,
    started: Instant,
    closed: Option<Value>,
    event_count: usize,
    dispatched_queries: usize,
}
fn numerical_close(config: &Value, native: &Value) -> bool {
    native["owned_numerical_resources_released"] == true
        && (if family::configured(config) {
            let n = &native["numerical_close"];
            n["selected_dynamic_owner_released"] == true
                && native["gpu_context_created"] == n["gpu_context_created"]
                && (if n["gpu_context_created"] == true {
                    config["device"] == "cuda"
                        && n["native_close"]["gpu_fence_verified"] == true
                        && n["native_close"]["owned_resources_released"] == true
                } else {
                    n["gpu_context_created"] == false
                })
        } else if window::configured(config) {
            native["full_grid_steps"] == 0 && native["gpu_context_created"] == false
        } else {
            native["native_steps"] == 0 && native["gpu_context_created"] == false
        })
}
impl Process {
    fn send(&mut self, value: &Value) -> Result<()> {
        let input = self.input.as_mut().ok_or("owned input is closed")?;
        serde_json::to_writer(&mut *input, value).map_err(|e| e.to_string())?;
        input
            .write_all(b"\n")
            .and_then(|()| input.flush())
            .map_err(|e| e.to_string())
    }
    fn close(&mut self) -> Value {
        let begin = Instant::now();
        let mut errors = Vec::<String>::new();
        if let Err(e) = self.send(&json!({"command":"close"})) {
            errors.push(e);
        }
        self.input.take();
        let mut exit = None;
        while begin.elapsed() < Duration::from_secs(5) {
            while let Ok(v) = self.events.try_recv() {
                if v["event"] == "closed" {
                    self.closed = Some(v);
                }
            }
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    exit = Some(status);
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                Err(e) => {
                    errors.push(e.to_string());
                    break;
                }
            }
        }
        let forced = exit.is_none();
        if forced {
            errors.push("cooperative close did not complete within 5 seconds".into());
            // This Child was spawned here; no PID lookup or existing process is adopted.
            if let Err(e) = self.child.kill() {
                errors.push(e.to_string());
            }
            let deadline = Instant::now();
            while deadline.elapsed() < Duration::from_secs(2) {
                match self.child.try_wait() {
                    Ok(Some(s)) => {
                        exit = Some(s);
                        break;
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                    Err(e) => {
                        errors.push(e.to_string());
                        break;
                    }
                }
            }
        }
        // Drain the final event after exit as pipe delivery can race process exit.
        while self.reader.as_ref().is_some_and(|h| !h.is_finished())
            && begin.elapsed() < Duration::from_secs(8)
        {
            if let Ok(v) = self.events.recv_timeout(Duration::from_millis(5))
                && v["event"] == "closed"
            {
                self.closed = Some(v);
            }
        }
        while let Ok(v) = self.events.try_recv() {
            if v["event"] == "closed" {
                self.closed = Some(v);
            }
        }
        let reader_closed = self.reader.as_ref().is_none_or(JoinHandle::is_finished);
        if reader_closed
            && let Some(h) = self.reader.take()
            && h.join().is_err()
        {
            errors.push("reader panic".into());
        }
        let native = self.closed.clone().unwrap_or(Value::Null);
        let receipt = read(
            &self.directory.join(if family::configured(&self.config) {
                "session/worker/CLOSED.json"
            } else {
                "session/CLOSED.json"
            }),
            DOCUMENT,
        );
        let explicit =
            numerical_close(&self.config, &native) && receipt.as_ref().is_ok_and(|r| *r == native);
        let verified =
            exit.as_ref().is_some_and(|s| s.success()) && explicit && reader_closed && !forced;
        let result = json!({"schema":"metaclaw.whole-device-process-close/1","pid":self.child.id(),
            "exit_code":exit.and_then(|s| s.code()),"process_exited":exit.is_some(),"reader_closed":reader_closed,
            "forced_owned_leaf_termination":forced,"native":native,"cleanup_verified":verified,
            "elapsed_s":begin.elapsed().as_secs_f64(),"errors":errors});
        if let Err(e) = new(&self.directory.join("CLOSE.json"), &result) {
            return json!({"cleanup_verified":false,"close_attempt":result,"receipt_error":e});
        }
        result
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        self.input.take();
        if self.child.try_wait().ok().flatten().is_none() {
            // Last-resort cleanup is never published as a verified close.
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
struct Active {
    id: String,
    begin: Instant,
    seconds: f64,
    dispatched: bool,
    cancelled: bool,
}
pub struct Service {
    root: PathBuf,
    namespace: String,
    lease: File,
    config: Config,
    deployments: BTreeMap<String, Value>,
    window_catalogue: BTreeMap<String, Value>,
    catalogue_admission_s: f64,
    jobs: BTreeMap<String, Value>,
    sequences: BTreeMap<String, usize>,
    process: Option<Process>,
    active: Option<Active>,
    blocked: Option<String>,
    closed: bool,
    close_receipt: Option<Value>,
    closing_process_receipt: Option<Value>,
}
fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}
fn id() -> Result<String> {
    let mut bytes = [0; 16];
    getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
fn valid_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn checked(path: &Path) -> Result<()> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())
}
fn before_create(path: &Path) -> Result<()> {
    for p in path.ancestors() {
        match fs::symlink_metadata(p) {
            Ok(_) => return checked(p),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    Err("no existing ancestor".into())
}
fn new(path: &Path, value: &Value) -> Result<()> {
    checked(path.parent().ok_or("missing parent")?)?;
    crate::atomic_json_new(path, value).map_err(|e| e.to_string())
}
fn read(path: &Path, cap: u64) -> Result<Value> {
    checked(path)?;
    let m = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !m.is_file() || m.len() > cap {
        return Err("not a bounded regular document".into());
    }
    let mut bytes = vec![];
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > cap {
        return Err("document grew beyond bound".into());
    }
    checked(path)?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}
fn entries(path: &Path, cap: usize) -> Result<Vec<PathBuf>> {
    checked(path)?;
    let mut values = vec![];
    for item in fs::read_dir(path).map_err(|e| e.to_string())? {
        let p = item.map_err(|e| e.to_string())?.path();
        checked(&p)?;
        if values.len() == cap {
            return Err("journal entry bound exceeded".into());
        }
        values.push(p);
    }
    values.sort();
    Ok(values)
}
fn keys(v: &Value, allowed: &[&str]) -> bool {
    v.as_object()
        .is_some_and(|o| o.keys().all(|k| allowed.contains(&k.as_str())))
}
impl Service {
    pub fn open(config: Config) -> Result<Self> {
        if !config.root.is_absolute()
            || !config.worker.is_absolute()
            || config.families.is_empty()
            || config.families.len() > 8
        {
            return Err(
                "explicit absolute root/worker and 1..8 configured families required".into(),
            );
        }
        checked(&config.worker)?;
        if !config.worker.is_file() {
            return Err("worker is not a regular file".into());
        }
        for path in [
            &config.finite_window_worker,
            &config.finite_window_family_worker,
        ]
        .into_iter()
        .flatten()
        {
            checked(path)?;
            if !path.is_absolute() || !path.is_file() {
                return Err("absolute finite-window worker executable required".into());
            }
        }
        let catalog_start = Instant::now();
        if let Some(cuda) = &config.finite_window_family_cuda {
            cuda.validate()?;
        }
        let mut window_catalogue = BTreeMap::new();
        let mut deployments = BTreeMap::new();
        for (family, path) in &config.families {
            let c = worker::read_configuration(path)?;
            if family::configured(&c) {
                if c["family_id"] != *family
                    || (if c["device"] == "cuda" {
                        config.finite_window_family_cuda.is_none()
                    } else {
                        config.finite_window_family_worker.is_none()
                    })
                {
                    return Err("family dispatcher/worker deployment mismatch".into());
                }
                window_catalogue.insert(family.clone(), family::catalogue(&c)?);
            } else if window::configured(&c) {
                if c["family_id"] != *family || config.finite_window_worker.is_none() {
                    return Err("finite-window family/worker deployment mismatch".into());
                }
                window_catalogue.insert(family.clone(), window::catalogue(&c)?);
            } else if c["schema"] != "metaclaw.whole-device-worker-config/1"
                || c["artifact_binding"]["family_id"] != *family
            {
                return Err("configured family/deployment mismatch".into());
            }
            deployments.insert(family.clone(), c);
        }
        before_create(&config.root)?;
        fs::create_dir_all(&config.root).map_err(|e| e.to_string())?;
        let root = config.root.canonicalize().map_err(|e| e.to_string())?;
        checked(&root)?;
        let lock = root.join("owner.lock");
        before_create(&lock)?;
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock)
            .map_err(|e| e.to_string())?;
        lease
            .try_lock()
            .map_err(|_| "another service owns this reduced root")?;
        for p in entries(&root, 5)? {
            if !matches!(
                p.file_name().and_then(|s| s.to_str()),
                Some("owner.lock" | "namespace.json" | "jobs" | "owners")
            ) {
                return Err("unknown or partial reduced-root entry".into());
            }
        }
        for name in ["jobs", "owners"] {
            let p = root.join(name);
            if !p.exists() {
                fs::create_dir(&p).map_err(|e| e.to_string())?;
            }
            checked(&p)?;
        }
        let mut s = Self {
            root,
            namespace: String::new(),
            lease,
            config,
            deployments,
            window_catalogue,
            catalogue_admission_s: catalog_start.elapsed().as_secs_f64(),
            jobs: BTreeMap::new(),
            sequences: BTreeMap::new(),
            process: None,
            active: None,
            blocked: None,
            closed: false,
            close_receipt: None,
            closing_process_receipt: None,
        };
        let mut total = 0u64;
        for dir in entries(&s.root.join("jobs"), MAX_JOBS)? {
            let owner = dir
                .file_name()
                .and_then(|x| x.to_str())
                .filter(|x| valid_id(x))
                .ok_or("invalid job owner")?
                .to_owned();
            let files = entries(&dir, 16)?;
            if files.is_empty() {
                return Err("empty interrupted job reservation".into());
            }
            let mut latest = Value::Null;
            for (index, path) in files.iter().enumerate() {
                if path.file_name().and_then(|s| s.to_str()) != Some(&format!("{index:04}.json")) {
                    return Err("partial or noncontiguous job journal".into());
                }
                total += fs::metadata(path).map_err(|e| e.to_string())?.len();
                if total > 256 << 20 {
                    return Err("aggregate journal read budget".into());
                }
                let row = read(path, DOCUMENT)?;
                if row["id"] != owner
                    || row["schema"] != "metaclaw.whole-device-service-job/1"
                    || row
                        .get("client_request_id")
                        .is_some_and(|key| key.as_str() != Some(owner.as_str()))
                    || (!latest.is_null()
                        && (row["request"] != latest["request"]
                            || row["namespace_id"] != latest["namespace_id"]
                            || row.get("client_request_id") != latest.get("client_request_id")))
                {
                    return Err("job owner or immutable request changed".into());
                }
                validate_query(&row["request"]["query"])?;
                latest = row;
            }
            s.sequences.insert(owner.clone(), files.len());
            s.jobs.insert(owner, latest);
        }
        for dir in entries(&s.root.join("owners"), MAX_JOBS)? {
            if !dir
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(valid_id)
            {
                return Err("invalid worker owner directory".into());
            }
            let close = dir.join("CLOSE.json");
            if !close.exists() || read(&close, DOCUMENT)?["cleanup_verified"] != true {
                s.blocked = Some("an earlier worker has no verified close; explicit ownership reconciliation required".into());
            }
        }
        s.namespace =
            crate::source_namespace::open(&s.root, NS, s.jobs.is_empty() && s.blocked.is_none())?;
        for row in s.jobs.values() {
            if row["namespace_id"] != s.namespace {
                return Err("saved job belongs to another namespace".into());
            }
        }
        for owner in s.jobs.keys() {
            s.verify_saved(owner)?;
        }
        let interrupted: Vec<_> = s
            .jobs
            .iter()
            .filter(|(_, j)| {
                matches!(
                    j["status"].as_str(),
                    Some("queued" | "running" | "cancelling")
                )
            })
            .map(|(id, _)| id.clone())
            .collect();
        for owner in interrupted {
            s.jobs.get_mut(&owner).unwrap()["status"] = json!("interrupted");
            s.jobs.get_mut(&owner).unwrap()["error"] =
                json!("runtime restart; no automatic resubmission");
            s.save(&owner)?;
        }
        Ok(s)
    }
    fn save(&mut self, owner: &str) -> Result<()> {
        let index = *self.sequences.get(owner).unwrap_or(&0);
        if index >= 16 {
            return Err("job transition budget exceeded".into());
        }
        let result = new(
            &self
                .root
                .join("jobs")
                .join(owner)
                .join(format!("{index:04}.json")),
            &self.jobs[owner],
        );
        if result.is_err() {
            self.blocked = Some("job persistence failed; no further dispatch".into());
        }
        result?;
        self.sequences.insert(owner.into(), index + 1);
        Ok(())
    }
    pub fn busy(&self) -> bool {
        self.active.is_some()
    }
    pub fn capabilities(&self) -> Value {
        let families = self
            .deployments
            .iter()
            .map(|(id, c)| {
                let mut row = self
                    .window_catalogue
                    .get(id)
                    .cloned()
                    .map(|mut row| {
                        row["available"] = json!(true);
                        row
                    })
                    .unwrap_or_else(|| {
                        catalog_entry(c).unwrap_or_else(
                            |e| json!({"family_id":id,"available":false,"reason":e}),
                        )
                    });
                row["runtime_admitted"] = json!(
                    self.process
                        .as_ref()
                        .is_some_and(|p| p.family == *id && p.ready.is_some())
                );
                row["configured"] = json!(true);
                row
            })
            .collect::<Vec<_>>();
        json!({"schema":"metaclaw.harp-whole-device-families/1","namespace_id":self.namespace,"families":families,"blocked":self.blocked,"closed":self.closed,"request_identity":"client_request_id/1","supported_query_schema":evaluator::QUERY_SCHEMA,"finite_window_query_supported":!self.window_catalogue.is_empty(),"catalogue_admission_s":self.catalogue_admission_s,"hard_os_memory_limit":false,"memory_scope":"checked numerical workspace limits; no process RSS or committed-memory enforcement"})
    }
    fn start_process(&mut self, family: &str) -> Result<()> {
        if self.process.as_ref().is_some_and(|p| p.family == family) {
            return Ok(());
        }
        if let Some(mut p) = self.process.take() {
            let close = p.close();
            if close["cleanup_verified"] != true {
                self.blocked = Some("family replacement close failed".into());
                return Err("old family did not close".into());
            }
        }
        let deployment = self
            .deployments
            .get(family)
            .ok_or("unknown configured family")?
            .clone();
        let (config, plan_origin) = family_cache::choose(self, &deployment)?;
        let worker_path = if family::configured(&config) {
            if config["device"] == "cuda" {
                &self
                    .config
                    .finite_window_family_cuda
                    .as_ref()
                    .ok_or("CUDA deployment absent")?
                    .worker
            } else {
                self.config
                    .finite_window_family_worker
                    .as_ref()
                    .ok_or("family dispatcher executable absent")?
            }
        } else if window::configured(&config) {
            self.config
                .finite_window_worker
                .as_ref()
                .ok_or("finite-window executable absent")?
        } else {
            &self.config.worker
        };
        checked(worker_path)?;
        let executable = worker_path.canonicalize().map_err(|e| e.to_string())?;
        let dir = self.root.join("owners").join(id()?);
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        new(&dir.join("CONFIG.json"), &config)?;
        if let Some(origin) = plan_origin {
            new(&dir.join("PLAN_ORIGIN.json"), &origin)?;
        }
        let argument = if family::configured(&config) && config["device"] == "cuda" {
            let launch = self
                .config
                .finite_window_family_cuda
                .as_ref()
                .ok_or("CUDA deployment absent")?
                .launch(&dir.join("CONFIG.json"))?;
            new(&dir.join("CUDA_LAUNCH.json"), &launch)?;
            dir.join("CUDA_LAUNCH.json")
        } else {
            dir.join("CONFIG.json")
        };
        let stderr = File::create_new(dir.join("stderr.log")).map_err(|e| e.to_string())?;
        let mut command = Command::new(&executable);
        command
            .arg(argument)
            .arg(dir.join("session"))
            .current_dir(&dir)
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }
        crate::filter_designer_service::process::remove_withheld(&mut command);
        let started = Instant::now();
        let child = command.spawn();
        let mut child = match child {
            Ok(c) => c,
            Err(e) => {
                new(
                    &dir.join("CLOSE.json"),
                    &json!({"cleanup_verified":true,"process_started":false,"error":e.to_string()}),
                )?;
                return Err(e.to_string());
            }
        };
        let input = child.stdin.take();
        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let waited = child.wait();
            new(
                &dir.join("CLOSE.json"),
                &json!({"cleanup_verified":false,"process_exited":waited.is_ok(),"error":"spawned stdout unavailable"}),
            )?;
            return Err("spawned stdout unavailable".into());
        };
        let (tx, events) = mpsc::sync_channel(crate::worker_stream::EVENT_QUEUE_CAPACITY);
        let reader = std::thread::spawn(move || {
            crate::worker_stream::forward_events(BufReader::new(stdout), tx)
        });
        let mut p = Process {
            child,
            input,
            events,
            reader: Some(reader),
            directory: dir,
            family: family.into(),
            config,
            ready: None,
            counter: 0,
            started,
            closed: None,
            event_count: 0,
            dispatched_queries: 0,
        };
        let native = crate::native_times(&p.child);
        let identity = json!({"schema":"metaclaw.whole-device-process-owner/1","namespace_id":self.namespace,"family_id":family,"pid":p.child.id(),"executable":executable,"spawn_unix_s":now(),"creation_filetime_100ns":native.map(|v|v.0),"hard_os_memory_limit":false});
        if let Err(e) = new(&p.directory.join("OWNER.json"), &identity) {
            let close = p.close();
            self.blocked = Some(format!("owner receipt failed: {e}; close={close}"));
            return Err(e);
        }
        self.process = Some(p);
        Ok(())
    }
    fn submit(&mut self, request: Value) -> Result<Value> {
        let begin = Instant::now();
        let (request, client_id) = keyed_request(request)?;
        if let Some(ref key) = client_id
            && let Some(row) = self.jobs.get(key)
        {
            if row["client_request_id"] != *key || row["request"] != request {
                return Err("prepared-family request ID is already bound to another input".into());
            }
            self.verify_saved(key)?;
            return Ok(public_job(row));
        }
        if self.closed
            || self.blocked.is_some()
            || self.active.is_some()
            || self.jobs.len() >= MAX_JOBS
        {
            return Err("service closed, blocked, busy or journal full".into());
        }
        if !keys(&request, &["query", "settings"])
            || request.get("query").is_none()
            || request.get("settings").is_none()
        {
            return Err("only original query/settings accepted".into());
        }
        validate_query(&request["query"])?;
        let family = request["query"]["family_id"]
            .as_str()
            .ok_or("family")?
            .to_owned();
        let config = self.deployments.get(&family).ok_or("unknown family")?;
        let seconds = if family::configured(config) {
            family::settings(&request, config)?
        } else if window::configured(config) {
            window_evaluator::admit_described_query(
                &request["query"],
                self.window_catalogue
                    .get(&family)
                    .ok_or("finite-window descriptor absent")?,
            )?;
            window::settings(&request, config)?
        } else {
            if request["query"]["schema"] != evaluator::QUERY_SCHEMA {
                return Err("query/deployment schema mismatch".into());
            }
            settings(&request, config)?
        };
        let owner = client_id.clone().map(Ok).unwrap_or_else(id)?;
        fs::create_dir(self.root.join("jobs").join(&owner)).map_err(|e| e.to_string())?;
        let created = now();
        let created_iso =
            crate::lens_jobs::utc_iso((created * 1000.) as u64).map_err(|e| e.to_string())?;
        self.jobs.insert(owner.clone(),json!({"schema":"metaclaw.whole-device-service-job/1","id":owner,"namespace_id":self.namespace,"status":"queued","request":request,"created_at_unix_s":created,"created_at":created_iso,"effective_seconds":seconds,"accuracy_qualified":false}));
        if let Some(key) = client_id {
            self.jobs.get_mut(&owner).unwrap()["client_request_id"] = json!(key);
        }
        self.save(&owner)?;
        self.active = Some(Active {
            id: owner.clone(),
            begin,
            seconds,
            dispatched: false,
            cancelled: false,
        });
        if let Err(e) = self.start_process(&family) {
            self.finish_failure(&e)?;
        }
        Ok(public_job(&self.jobs[&owner]))
    }
    fn finish_failure(&mut self, error: &str) -> Result<()> {
        if let Some(a) = self.active.take() {
            let row = self.jobs.get_mut(&a.id).ok_or("active job missing")?;
            row["status"] = json!(if a.cancelled { "cancelled" } else { "failed" });
            row["error"] = json!(error);
            row["complete_request_wall_s"] = json!(a.begin.elapsed().as_secs_f64());
            self.save(&a.id)?;
        }
        Ok(())
    }
    fn consume(&mut self, v: Value) -> Result<()> {
        let p = self.process.as_mut().ok_or("event without owned worker")?;
        if p.event_count >= 4096 {
            return Err("worker event journal allowance exceeded".into());
        }
        new(
            &p.directory.join(format!("EVENT-{:04}.json", p.event_count)),
            &v,
        )?;
        p.event_count += 1;
        match v["event"].as_str() {
            Some("ready") => {
                if family::configured(&p.config) {
                    if p.ready.is_some()
                        || v["numerical_runtime"] != "rust"
                        || v["pid"].as_u64() != Some(p.child.id() as u64)
                        || v["package_identity"] != p.config["package_identity"]
                    {
                        return Err("family worker ready owner mismatch".into());
                    }
                    family::ready(
                        &v,
                        &p.config,
                        &p.directory.join("session"),
                        self.window_catalogue
                            .get(&p.family)
                            .ok_or("family descriptor")?,
                    )?;
                    if p.config["device"] == "cuda" {
                        self.config
                            .finite_window_family_cuda
                            .as_ref()
                            .ok_or("CUDA deployment absent")?
                            .verify_identity(&v["runtime_identity"])?;
                    }
                    new(&p.directory.join("READY.json"), &v)?;
                    p.ready = Some(v);
                    return Ok(());
                }
                if p.ready.is_some()
                    || v["worker_profile"]
                        != if window::configured(&p.config) {
                            "finite_window_cpu"
                        } else {
                            "whole_device_rom_cpu"
                        }
                    || v["numerical_runtime"] != "rust"
                    || v["pid"].as_u64() != Some(p.child.id() as u64)
                    || v["package_identity"] != p.config["package_identity"]
                    || v["family"]["family_id"] != p.family
                    || (if window::configured(&p.config) {
                        self.window_catalogue.get(&p.family) != Some(&v["family"])
                    } else {
                        v["family"]["model_id"] != p.config["artifact_binding"]["artifact_id"]
                    })
                    || v["no_full_grid_arrays_retained"] != true
                    || v["accuracy_qualified"] != false
                {
                    return Err("worker ready identity mismatch".into());
                }
                new(&p.directory.join("READY.json"), &v)?;
                p.ready = Some(v);
            }
            Some("result" | "failed" | "refused") => {
                let a = self.active.as_ref().ok_or("unsolicited terminal event")?;
                if !a.dispatched || v["request_id"] != a.id {
                    return Err("terminal owner differs".into());
                }
                if v["event"] == "result" {
                    verify_output(
                        &p.directory,
                        &v,
                        &self.jobs[&a.id]["request"]["query"],
                        &p.config,
                        p.counter + 1,
                        self.window_catalogue.get(&p.family),
                    )?;
                    p.counter += 1;
                    if !a.cancelled && a.begin.elapsed().as_secs_f64() < a.seconds {
                        let a = self.active.take().unwrap();
                        let row = self.jobs.get_mut(&a.id).unwrap();
                        row["status"] = json!("succeeded");
                        row["worker_owner"] =
                            json!(p.directory.file_name().unwrap().to_string_lossy());
                        row["event"] = v;
                        row["complete_request_wall_s"] = json!(a.begin.elapsed().as_secs_f64());
                        row["worker_startup_s"] =
                            p.ready.as_ref().unwrap()["startup_to_ready_s"].clone();
                        self.save(&a.id)?;
                    } else {
                        self.finish_failure("result arrived after cancellation/deadline; retained but not published")?;
                    }
                } else {
                    let before = v["fresh_solve_count_before"]
                        .as_u64()
                        .or_else(|| v["fresh_solve_count"].as_u64());
                    let after = v["fresh_solve_count_after"].as_u64().or(before);
                    if before != Some(p.counter)
                        || after.is_none_or(|x| x < p.counter || x > p.counter + 1)
                    {
                        return Err("failed attempt counter mismatch".into());
                    }
                    p.counter = after.unwrap();
                    self.jobs.get_mut(&a.id).unwrap()["failure_event"] = v.clone();
                    self.finish_failure(v["error"].as_str().unwrap_or("worker refused"))?;
                }
            }
            Some("cancel_requested") => {
                if self
                    .active
                    .as_ref()
                    .is_none_or(|a| !a.cancelled || v["request_id"] != a.id)
                {
                    return Err("unowned cancellation acknowledgement".into());
                }
            }
            Some("closed") => {
                p.closed = Some(v);
                return Err("resident worker closed outside explicit service close".into());
            }
            _ => return Err(format!("worker protocol failure: {}", v["event"])),
        }
        Ok(())
    }
    pub fn poll(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        let begin = Instant::now();
        let operation = (|| -> Result<()> {
            for _ in 0..32 {
                if begin.elapsed() > Duration::from_millis(20) {
                    break;
                }
                let event = self.process.as_ref().and_then(|p| p.events.try_recv().ok());
                let Some(v) = event else {
                    break;
                };
                self.consume(v)?;
            }
            if let Some(a) = self.active.as_mut() {
                if a.begin.elapsed().as_secs_f64() >= a.seconds {
                    return Err("complete request deadline reached".into());
                }
                let p = self.process.as_mut().ok_or("active job lacks worker")?;
                let startup_seconds = if family::configured(&p.config) {
                    p.config["limits"]["session_seconds"]
                        .as_f64()
                        .filter(|n| n.is_finite() && *n > 0. && *n <= 86400.)
                        .ok_or("family startup limit")?
                } else {
                    30.
                };
                if p.ready.is_none() && p.started.elapsed().as_secs_f64() > startup_seconds {
                    return Err("worker startup exceeded configured deadline".into());
                }
                if p.ready.is_some() && !a.dispatched {
                    if a.cancelled {
                        self.finish_failure("cancelled before numerical dispatch")?;
                    } else {
                        p.send(&json!({"command":"solve","request_id":a.id,"query":self.jobs[&a.id]["request"]["query"]}))?;
                        let row = self.jobs.get_mut(&a.id).ok_or("active row missing")?;
                        row["preparation_wall_s"] = json!(if p.dispatched_queries == 0 {
                            p.started.elapsed().as_secs_f64()
                        } else {
                            0.
                        });
                        row["prepared_worker_reused"] = json!(p.dispatched_queries != 0);
                        p.dispatched_queries += 1;
                        a.dispatched = true;
                        let owner = a.id.clone();
                        self.jobs.get_mut(&owner).unwrap()["status"] = json!("running");
                        self.save(&owner)?;
                    }
                }
            }
            if let Some(p) = self.process.as_mut()
                && p.child.try_wait().map_err(|e| e.to_string())?.is_some()
            {
                return Err("resident worker exited unexpectedly".into());
            }
            Ok(())
        })();
        if let Err(e) = operation {
            let close = self.process.take().map(|mut p| p.close());
            if close
                .as_ref()
                .is_some_and(|v| v["cleanup_verified"] != true)
            {
                self.blocked = Some(format!("{e}; cleanup unverified"));
            }
            self.finish_failure(&e)?;
            if self.active.is_none() && close.is_none() {
                self.blocked = Some(e);
            }
        }
        Ok(())
    }
    pub fn dispatch(&mut self, tail: &str, post: bool, request: Value) -> Result<Value> {
        self.poll()?;
        if !post && let Some(key) = tail.strip_prefix("requests/") {
            if !valid_id(key) {
                return Err("invalid prepared-family request identity".into());
            }
            if let Some(row) = self.jobs.get(key) {
                if row["client_request_id"] != key {
                    return Err("request ID collides with an unrelated legacy job".into());
                }
                self.verify_saved(key)?;
                return Ok(
                    json!({"found":true,"client_request_id":key,"namespace_id":self.namespace,"request":row["request"],"job":public_job(row)}),
                );
            }
            match fs::symlink_metadata(self.root.join("jobs").join(key)) {
                Ok(_) => {
                    return Err(
                        "incomplete request reservation requires ownership reconciliation".into(),
                    );
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(format!("request reservation lookup is unknown: {error}"));
                }
            }
            return Ok(
                json!({"found":false,"client_request_id":key,"namespace_id":self.namespace}),
            );
        }
        match (tail, post) {
            ("families", false) => Ok(self.capabilities()),
            ("evaluations", true) => self.submit(request),
            ("jobs", false) => {
                let mut rows = self.jobs.values().collect::<Vec<_>>();
                rows.sort_by(|a, b| {
                    a["created_at_unix_s"]
                        .as_f64()
                        .unwrap_or(0.)
                        .total_cmp(&b["created_at_unix_s"].as_f64().unwrap_or(0.))
                });
                Ok(
                    json!({"jobs":rows.into_iter().rev().take(50).map(public_job).collect::<Vec<_>>(),"namespace_id":self.namespace}),
                )
            }
            _ => {
                let rest = tail.strip_prefix("jobs/").ok_or("unknown reduced route")?;
                let (owner, action) = rest.split_once('/').unwrap_or((rest, ""));
                if !valid_id(owner) || !self.jobs.contains_key(owner) {
                    return Err("unknown reduced job".into());
                }
                match (action, post) {
                    ("", false) => {
                        self.verify_saved(owner)?;
                        Ok(public_job(&self.jobs[owner]))
                    }
                    ("cancel", true) => {
                        if request.as_object().is_none_or(|o| !o.is_empty()) {
                            return Err("cancel requires empty object".into());
                        }
                        if let Some(a) = self.active.as_mut().filter(|a| a.id == owner)
                            && !a.cancelled
                        {
                            a.cancelled = true;
                            if a.dispatched {
                                self.process
                                    .as_mut()
                                    .ok_or("missing worker")?
                                    .send(&json!({"command":"cancel","request_id":owner}))?;
                            }
                            self.jobs.get_mut(owner).unwrap()["status"] = json!("cancelling");
                            self.save(owner)?;
                        }
                        Ok(public_job(&self.jobs[owner]))
                    }
                    _ => Err("unsupported reduced method/action".into()),
                }
            }
        }
    }
    fn verify_saved(&self, owner: &str) -> Result<()> {
        let row = &self.jobs[owner];
        if let Some(key) = row.get("client_request_id") {
            if key.as_str() != Some(owner) {
                return Err("saved client request identity differs from its job owner".into());
            }
            let index = self
                .sequences
                .get(owner)
                .copied()
                .filter(|v| *v > 0)
                .ok_or("request reservation has no durable job journal")?
                - 1;
            let persisted = read(
                &self
                    .root
                    .join("jobs")
                    .join(owner)
                    .join(format!("{index:04}.json")),
                DOCUMENT,
            )?;
            if persisted != *row {
                return Err("saved request journal differs from its accepted owner/input".into());
            }
        }
        if row["status"] != "succeeded" {
            return Ok(());
        }
        let p = row["worker_owner"]
            .as_str()
            .filter(|s| valid_id(s))
            .ok_or("saved process owner")?;
        let dir = self.root.join("owners").join(p);
        let config = read(&dir.join("CONFIG.json"), 4 << 20)?;
        let family = row["request"]["query"]["family_id"]
            .as_str()
            .ok_or("saved family")?;
        let deployment = self
            .deployments
            .get(family)
            .ok_or("saved family deployment absent")?;
        if deployment != &config {
            family_cache::verify(self, deployment, &config, &dir)?;
        }
        if family::configured(&config) && config["device"] == "cuda" {
            self.config
                .finite_window_family_cuda
                .as_ref()
                .ok_or("saved CUDA deployment absent")?
                .verify_identity(&read(&dir.join("READY.json"), DOCUMENT)?["runtime_identity"])?;
        }
        let counter = row["event"]["result"]["evidence"]["fresh_solve_count"]
            .as_u64()
            .ok_or("saved counter")?;
        verify_output(
            &dir,
            &row["event"],
            &row["request"]["query"],
            &config,
            counter,
            self.window_catalogue.get(family),
        )
    }
    pub fn close(&mut self) -> Result<Value> {
        if self.closed {
            let mut receipt = self
                .close_receipt
                .clone()
                .ok_or("closed owner lacks close receipt")?;
            receipt["already_closed"] = json!(true);
            return Ok(receipt);
        }
        if let Some(a) = self.active.as_mut() {
            a.cancelled = true;
        }
        if let Some(mut process) = self.process.take() {
            self.closing_process_receipt = Some(process.close());
        }
        if let Err(error) = self.finish_failure("service explicitly closed") {
            self.blocked = Some(format!("shutdown job publication failed: {error}"));
            return Err(error);
        }
        let process = self.closing_process_receipt.clone();
        let verified = process
            .as_ref()
            .is_none_or(|v| v["cleanup_verified"] == true)
            && self.blocked.is_none();
        self.lease.unlock().map_err(|e| e.to_string())?;
        self.closed = true;
        let gpu = process
            .as_ref()
            .map_or(json!(false), |v| v["native"]["gpu_context_created"].clone());
        let receipt = json!({"schema":"metaclaw.whole-device-service-close/1","namespace_id":self.namespace,"cleanup_verified":verified,"process":process,"blocked":self.blocked,"native_steps":0,"native_steps_scope":"host executes no numerical steps; worker counters retained in process receipt","gpu_context_created":gpu});
        self.close_receipt = Some(receipt.clone());
        Ok(receipt)
    }
}
fn keyed_request(mut request: Value) -> Result<(Value, Option<String>)> {
    let object = request
        .as_object_mut()
        .ok_or("prepared-family request must be an object")?;
    let key = object
        .remove("client_request_id")
        .map(|v| {
            v.as_str()
                .filter(|s| valid_id(s))
                .map(str::to_owned)
                .ok_or_else(|| "invalid prepared-family request ID".to_string())
        })
        .transpose()?;
    if !keys(&request, &["query", "settings"])
        || request.get("query").is_none()
        || request.get("settings").is_none()
    {
        return Err("only query, settings and optional client_request_id accepted".into());
    }
    Ok((request, key))
}
fn public_job(row: &Value) -> Value {
    let mut out = row.clone();
    out["query"] = row["request"]["query"].clone();
    out["settings"] = row["request"]["settings"].clone();
    out["error"] = row["error"].clone();
    out["progress"] = json!({"stage":row["status"]});
    if row["status"] == "cancelling" {
        out["status"] = json!("running");
    }
    let mut result = row["event"]["result"].clone();
    if !result.is_null() {
        result["preparation_wall_s"] = row["preparation_wall_s"]
            .as_f64()
            .map_or(json!(0.), |s| json!(s));
        result["evaluation_wall_s"] = row["event"]["request_to_completion_marker_s"].clone();
        result["resources"] = json!({"hard_os_memory_limit":false,"actual_device":result["actual_device"],"scope":"checked numerical workspace budgets; see process owner receipt","basis_or_full_grid_held_online":matches!(result["implementation_mode"].as_str(),Some("direct"|"hybrid"|"hybrid_response"))});
        result["service_cost_scope"] = json!(
            "preparation charged once per resident worker; evaluation through durable completion marker; complete_request_wall_s additionally includes host readback"
        );
    }
    out["result"] = result;
    out
}
fn catalog_entry(c: &Value) -> Result<Value> {
    let dir = Path::new(
        c["artifact_directory"]
            .as_str()
            .ok_or("artifact directory absent")?,
    );
    if !dir.is_absolute() {
        return Err("absolute artifact directory required".into());
    }
    let names = entries(dir, 6)?
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    if names
        != [
            "complete.json",
            "electric.f64",
            "magnetic.f64",
            "manifest.json",
            "native.u64",
            "reduced.f64",
        ]
    {
        return Err("incomplete family artifact roster".into());
    }
    let manifest = read(&dir.join("manifest.json"), 4 << 20)?;
    if manifest != read(&dir.join("complete.json"), 4 << 20)?
        || manifest["binding"] != c["artifact_binding"]
        || manifest["schema"] != metaclaw_harp::whole_device::artifact::SCHEMA
        || manifest["numerical_revision"]
            != metaclaw_harp::whole_device::artifact::NUMERICAL_REVISION
    {
        return Err("catalog manifest/complete/expected binding differs".into());
    }
    let mut rank = 0u64;
    let mut dimension = 0u64;
    for name in ["electric.f64", "magnetic.f64", "native.u64", "reduced.f64"] {
        let m = fs::metadata(dir.join(name)).map_err(|e| e.to_string())?;
        if !m.is_file() || Some(m.len()) != manifest["bytes"][name].as_u64() {
            return Err("artifact byte length differs".into());
        }
    }
    for (name, key) in [
        ("electric.f64", "electric_rank"),
        ("magnetic.f64", "magnetic_rank"),
    ] {
        let r = manifest[key]
            .as_u64()
            .filter(|r| *r > 0 && *r <= 4096)
            .ok_or("basis rank")?;
        let bytes = manifest["bytes"][name].as_u64().ok_or("basis bytes")?;
        checked(&dir.join(name))?;
        if bytes % (r * 8) != 0
            || fs::metadata(dir.join(name))
                .map_err(|e| e.to_string())?
                .len()
                != bytes
        {
            return Err("basis length differs".into());
        }
        rank += r;
        dimension = dimension
            .checked_add(bytes / (r * 8))
            .ok_or("dimension overflow")?;
    }
    if dimension < rank {
        return Err("invalid catalog dimension".into());
    }
    Ok(
        json!({"family_id":c["artifact_binding"]["family_id"],"available":true,"model_id":c["artifact_binding"]["artifact_id"],"rank":rank,"full_dimension":dimension,"frequencies_hz":c["artifact_binding"]["online_contract"]["frequencies_hz"],"geometry":c["artifact_binding"]["online_contract"]["geometry"],"width_bounds_mm":c["width_family"]["interval_mm"],"accuracy_scope":manifest["accuracy"],"accuracy_qualified":false,"device":"cpu","actual_mode":"whole_device_rom","query_schema":evaluator::QUERY_SCHEMA,"admission_scope":"structurally available; full numerical source/operator readmission occurs at worker startup"}),
    )
}
fn settings(request: &Value, config: &Value) -> Result<f64> {
    let settings = request
        .get("settings")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if !keys(
        &settings,
        &[
            "seconds",
            "host_memory_bytes",
            "device_memory_bytes",
            "storage_bytes",
        ],
    ) {
        return Err("unsupported reduced settings (finite window is not admitted here)".into());
    }
    let max = config["limits"]["query_seconds"]
        .as_f64()
        .filter(|n| n.is_finite() && *n > 0. && *n <= 3600.)
        .ok_or("configured query deadline")?;
    let seconds = settings
        .get("seconds")
        .map_or(Some(max), Value::as_f64)
        .filter(|s| s.is_finite() && *s > 0. && *s <= 3600.)
        .ok_or("request seconds exceeds configured bound")?;
    let workspace = [
        "physical_workspace_bytes",
        "native_workspace_bytes",
        "artifact_workspace_bytes",
        "response_workspace_bytes",
    ]
    .iter()
    .try_fold(0u64, |n, k| n.checked_add(config["limits"][k].as_u64()?))
    .ok_or("configured workspace budget")?;
    for (name, need) in [
        ("host_memory_bytes", workspace),
        ("device_memory_bytes", 0),
        (
            "storage_bytes",
            config["limits"]["output_bytes"]
                .as_u64()
                .ok_or("output budget")?,
        ),
    ] {
        if let Some(v) = settings.get(name)
            && v.as_u64().is_none_or(|n| n < need)
        {
            return Err(format!("{name} smaller than configured owner allowance"));
        }
    }
    Ok(seconds.min(max))
}
fn verify_output(
    dir: &Path,
    event: &Value,
    query: &Value,
    config: &Value,
    counter: u64,
    description: Option<&Value>,
) -> Result<()> {
    if !window::configured(config)
        && !family::configured(config)
        && query["accuracy_policy"] != "diagnostic"
    {
        return Err("this deployed family has no engineering or certified admission".into());
    }
    let owner = event["request_id"]
        .as_str()
        .filter(|s| valid_id(s))
        .ok_or("result owner")?;
    let output = dir
        .join(if family::configured(config) {
            "session/worker"
        } else {
            "session"
        })
        .join(owner);
    checked(&output)?;
    let reported = Path::new(event["output_directory"].as_str().ok_or("output path")?);
    checked(reported)?;
    if output.canonicalize().map_err(|e| e.to_string())?
        != reported.canonicalize().map_err(|e| e.to_string())?
    {
        return Err("result directory is not the exact owned request".into());
    }
    let files = entries(&output, 5)?;
    let names: Vec<_> = files
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let expected = if window::configured(config) || family::configured(config) {
        vec![
            "DELIVERY.json",
            "QUERY.json",
            "RESULT.json",
            "complete.json",
            "payload.npz",
        ]
    } else {
        vec![
            "DELIVERY.json",
            "QUERY.json",
            "RESULT.json",
            "complete.json",
        ]
    };
    if names != expected {
        return Err("incomplete or extra output roster".into());
    }
    let result = read(&output.join("RESULT.json"), DOCUMENT)?;
    let delivery = read(&output.join("DELIVERY.json"), 1 << 20)?;
    if result != event["result"]
        || read(&output.join("QUERY.json"), 1 << 20)? != *query
        || delivery != event["delivery"]
        || read(&output.join("complete.json"), 1 << 20)? != delivery
    {
        return Err("durable output/event/marker mismatch".into());
    }
    if family::configured(config) {
        family::verify_payload(
            &output,
            query,
            &result,
            &delivery,
            config,
            &dir.join("session"),
        )?;
    } else if window::configured(config) {
        window::verify_payload(
            &output,
            query,
            &result,
            &delivery,
            config,
            description.ok_or("finite-window descriptor missing")?,
        )?;
    } else {
        evaluator::validate_result(&result, query)?;
    }
    if result["request_id"] != owner
        || result["model_id"]
            != if window::configured(config) || family::configured(config) {
                description.ok_or("finite-window descriptor missing")?["model_id"].clone()
            } else {
                config["artifact_binding"]["artifact_id"].clone()
            }
        || result["actual_device"]
            != if family::configured(config) {
                family::actual_device(config, result["implementation_mode"].as_str().unwrap_or(""))
            } else {
                "cpu"
            }
        || result["precision"] != "float64/complex128"
        || result["evidence"]["fresh_solve_count"].as_u64() != Some(counter)
        || delivery["fresh_solve_count"].as_u64() != Some(counter)
        || delivery["request_id"] != owner
        || (if family::configured(config) {
            delivery["payload"]["durable_file_contents_read_back"] != true
        } else {
            delivery["durable_file_contents_read_back"] != true
        })
        || delivery["result_bytes"].as_u64()
            != Some(
                fs::metadata(output.join("RESULT.json"))
                    .map_err(|e| e.to_string())?
                    .len(),
            )
        || (!window::configured(config)
            && !family::configured(config)
            && result["evidence"]["qualification"] != "unqualified")
    {
        return Err("result model/counter/precision/delivery differs".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numerical_close_requires_the_configured_profile_counter() {
        let harmonic = json!({"schema":"metaclaw.whole-device-worker-config/1"});
        let window = json!({"schema":"metaclaw.finite-window-worker-config/1"});
        let h = json!({"owned_numerical_resources_released":true,"gpu_context_created":false,"native_steps":0});
        let w = json!({"owned_numerical_resources_released":true,"gpu_context_created":false,"full_grid_steps":0});
        assert!(numerical_close(&harmonic, &h));
        assert!(numerical_close(&window, &w));
        assert!(!numerical_close(&harmonic, &w));
        assert!(!numerical_close(&window, &h));
        let family =
            json!({"schema":"metaclaw.finite-window-family-worker-config/1","device":"cuda"});
        let close = json!({"owned_numerical_resources_released":true,"gpu_context_created":true,"numerical_close":{"selected_dynamic_owner_released":true,"gpu_context_created":true,"native_close":{"gpu_fence_verified":true,"owned_resources_released":true}}});
        assert!(numerical_close(&family, &close));
        for key in ["gpu_fence_verified", "owned_resources_released"] {
            let mut bad = close.clone();
            bad["numerical_close"]["native_close"][key] = json!(false);
            assert!(!numerical_close(&family, &bad));
        }
        let mut unknown = close.clone();
        unknown["gpu_context_created"] = Value::Null;
        assert!(!numerical_close(&family, &unknown));
        let cpu = json!({"schema":"metaclaw.finite-window-family-worker-config/1","device":"cpu"});
        assert!(!numerical_close(&cpu, &close));
        for key in [
            "owned_numerical_resources_released",
            "gpu_context_created",
            "full_grid_steps",
        ] {
            let mut bad = w.clone();
            bad.as_object_mut().unwrap().remove(key);
            assert!(!numerical_close(&window, &bad));
        }
        let mut bad = w;
        bad["full_grid_steps"] = json!(1);
        assert!(!numerical_close(&window, &bad));
    }
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/whole-device-service-tests")
                .join(id().unwrap());
            fs::create_dir_all(&p).unwrap();
            Self(p.canonicalize().unwrap())
        }
        fn config(&self) -> Config {
            let path = self.0.join("deployment.json");
            if !path.exists() {
                new(&path, &deployment()).unwrap();
            }
            Config {
                root: self.0.join("service"),
                worker: std::env::current_exe().unwrap(),
                finite_window_worker: None,
                finite_window_family_worker: None,
                finite_window_family_cuda: None,
                families: BTreeMap::from([("family".into(), path)]),
                browser_origin: None,
            }
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            if !std::thread::panicking() {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
    }
    fn deployment() -> Value {
        json!({"schema":"metaclaw.whole-device-worker-config/1","package_identity":"test","artifact_binding":{"family_id":"family","artifact_id":"model","online_contract":{"frequencies_hz":[1.,2.]}},"width_family":{"interval_mm":[9.,13.]},"limits":{"query_seconds":2.,"physical_workspace_bytes":1048576,"native_workspace_bytes":1048576,"artifact_workspace_bytes":1048576,"response_workspace_bytes":1048576,"output_bytes":1048576}})
    }
    fn query() -> Value {
        json!({"schema":evaluator::QUERY_SCHEMA,"family_id":"family","width_mm":10.,"frequencies_hz":[1.,2.],"accuracy_policy":"diagnostic"})
    }
    fn request_with_key(key: &str) -> Value {
        json!({"query":query(),"settings":{},"client_request_id":key})
    }
    fn seed_request(s: &mut Service, owner: &str, keyed: bool, status: &str) {
        fs::create_dir(s.root.join("jobs").join(owner)).unwrap();
        let mut row = json!({"schema":"metaclaw.whole-device-service-job/1","id":owner,"namespace_id":s.namespace,"status":status,"request":{"query":query(),"settings":{}},"created_at_unix_s":now()});
        if keyed {
            row["client_request_id"] = json!(owner);
        }
        s.jobs.insert(owner.into(), row);
        s.save(owner).unwrap();
    }
    #[test]
    fn prepared_request_replay_and_conflict_preserve_one_durable_owner() {
        let f = Fixture::new();
        let mut s = Service::open(f.config()).unwrap();
        let key = "a".repeat(32);
        seed_request(&mut s, &key, true, "failed");
        assert_eq!(s.capabilities()["request_identity"], "client_request_id/1");
        let expected = public_job(&s.jobs[&key]);
        for _ in 0..2 {
            assert_eq!(s.submit(request_with_key(&key)).unwrap(), expected);
        }
        let found = s
            .dispatch(&format!("requests/{key}"), false, json!({}))
            .unwrap();
        assert_eq!(found["found"], true);
        assert_eq!(found["client_request_id"], key);
        assert_eq!(found["request"], expected["request"]);
        assert_eq!(found["job"], expected);
        for changed in ["query", "settings"] {
            let mut request = request_with_key(&key);
            if changed == "query" {
                request["query"]["width_mm"] = json!(11.);
            } else {
                request["settings"] = json!({"seconds":1.});
            }
            assert!(s.submit(request).unwrap_err().contains("already bound"));
        }
        assert_eq!(s.jobs.len(), 1);
        assert_eq!(s.sequences[&key], 1);
        assert!(s.process.is_none() && s.active.is_none());
        s.close().unwrap();
    }
    #[test]
    fn prepared_request_restart_recovers_accepted_input_without_dispatch() {
        let f = Fixture::new();
        let c = f.config();
        let key = "b".repeat(32);
        let mut s = Service::open(c.clone()).unwrap();
        seed_request(&mut s, &key, true, "queued");
        let namespace = s.namespace.clone();
        s.close().unwrap();
        drop(s);
        let mut s = Service::open(c).unwrap();
        assert_eq!(s.namespace, namespace);
        let replay = s.submit(request_with_key(&key)).unwrap();
        assert_eq!(replay["status"], "interrupted");
        assert_eq!(replay["client_request_id"], key);
        assert_eq!(replay["query"], query());
        assert_eq!(s.jobs.len(), 1);
        assert_eq!(s.sequences[&key], 2);
        assert!(s.process.is_none() && s.active.is_none());
        s.close().unwrap();
    }
    #[test]
    fn prepared_request_absence_is_distinct_from_partial_reservation() {
        let f = Fixture::new();
        let c = f.config();
        let key = "c".repeat(32);
        let mut s = Service::open(c.clone()).unwrap();
        let found = s
            .dispatch(&format!("requests/{key}"), false, json!({}))
            .unwrap();
        assert_eq!(found["found"], false);
        assert_eq!(found["client_request_id"], key);
        assert!(s.dispatch("requests/../escape", false, json!({})).is_err());
        fs::create_dir(s.root.join("jobs").join(&key)).unwrap();
        assert!(
            s.dispatch(&format!("requests/{key}"), false, json!({}))
                .unwrap_err()
                .contains("incomplete request reservation")
        );
        assert!(s.submit(request_with_key(&key)).is_err());
        assert!(s.jobs.is_empty() && s.process.is_none() && s.active.is_none());
        s.jobs.insert(key.clone(), json!({"id":key,"client_request_id":key,"request":{"query":query(),"settings":{}},"status":"queued"}));
        assert!(
            s.submit(request_with_key(&key))
                .unwrap_err()
                .contains("no durable job journal")
        );
        s.jobs.clear();
        s.close().unwrap();
        drop(s);
        assert!(
            Service::open(c)
                .err()
                .unwrap()
                .contains("empty interrupted job reservation")
        );
    }
    #[test]
    fn prepared_request_legacy_input_and_owner_remain_distinct() {
        let original = json!({"query":query(),"settings":{}});
        assert_eq!(keyed_request(original.clone()).unwrap(), (original, None));
        for invalid in [
            Value::Null,
            json!(17),
            json!("F".repeat(32)),
            json!("a".repeat(31)),
        ] {
            let mut request = request_with_key(&"a".repeat(32));
            request["client_request_id"] = invalid;
            assert!(keyed_request(request).is_err());
        }
        let f = Fixture::new();
        let key = "d".repeat(32);
        let mut s = Service::open(f.config()).unwrap();
        seed_request(&mut s, &key, false, "failed");
        assert!(s.dispatch(&format!("jobs/{key}"), false, json!({})).is_ok());
        assert!(
            s.dispatch(&format!("requests/{key}"), false, json!({}))
                .unwrap_err()
                .contains("legacy")
        );
        assert!(
            s.submit(request_with_key(&key))
                .unwrap_err()
                .contains("already bound")
        );
        assert!(s.process.is_none() && s.active.is_none());
        s.close().unwrap();
    }
    #[test]
    fn prepared_request_persisted_owner_and_transition_identity_are_required() {
        for changed in [json!("e".repeat(32)), Value::Null] {
            let f = Fixture::new();
            let c = f.config();
            let key = "f".repeat(32);
            let mut s = Service::open(c.clone()).unwrap();
            seed_request(&mut s, &key, true, "failed");
            let mut row = s.jobs[&key].clone();
            row["client_request_id"] = changed;
            fs::write(
                s.root.join("jobs").join(&key).join("0000.json"),
                serde_json::to_vec(&row).unwrap(),
            )
            .unwrap();
            assert!(
                s.submit(request_with_key(&key))
                    .unwrap_err()
                    .contains("journal differs")
            );
            s.close().unwrap();
            drop(s);
            assert!(
                Service::open(c)
                    .err()
                    .unwrap()
                    .contains("immutable request changed")
            );
        }
        for initial_keyed in [false, true] {
            let f = Fixture::new();
            let c = f.config();
            let key = "1".repeat(32);
            let mut s = Service::open(c.clone()).unwrap();
            seed_request(&mut s, &key, initial_keyed, "failed");
            if initial_keyed {
                s.jobs
                    .get_mut(&key)
                    .unwrap()
                    .as_object_mut()
                    .unwrap()
                    .remove("client_request_id");
            } else {
                s.jobs.get_mut(&key).unwrap()["client_request_id"] = json!(key);
            }
            s.save(&key).unwrap();
            s.close().unwrap();
            drop(s);
            assert!(
                Service::open(c)
                    .err()
                    .unwrap()
                    .contains("immutable request changed")
            );
        }
    }
    #[test]
    fn repeated_close_preserves_failed_cleanup_after_job_publication_error() {
        let f = Fixture::new();
        let mut service = Service::open(f.config()).unwrap();
        let owner = "e".repeat(32);
        seed_request(&mut service, &owner, true, "running");
        service.sequences.insert(owner.clone(), 16);
        service.active = Some(Active {
            id: owner,
            begin: Instant::now(),
            seconds: 1.,
            dispatched: true,
            cancelled: false,
        });
        // Inject the result retained immediately after process close; no worker starts.
        let process = json!({"cleanup_verified":false,"native":{"gpu_context_created":true},"errors":["fixture: native close unverified"]});
        service.closing_process_receipt = Some(process.clone());
        assert!(service.close().unwrap_err().contains("transition budget"));
        assert!(Service::open(f.config()).is_err());
        let first = service.close().unwrap();
        assert_eq!(first["cleanup_verified"], false);
        assert_eq!(first["process"], process);
        assert!(first["blocked"].as_str().unwrap().contains("publication"));
        let again = service.close().unwrap();
        assert_eq!(again["cleanup_verified"], false);
        assert_eq!(again["process"], process);
        assert_eq!(again["already_closed"], true);
    }
    #[test]
    fn namespace_lease_restart_and_unclosed_owner_fail_closed() {
        let f = Fixture::new();
        let c = f.config();
        let mut s = Service::open(c.clone()).unwrap();
        let ns = s.namespace.clone();
        assert!(Service::open(c.clone()).is_err());
        assert_eq!(s.close().unwrap()["cleanup_verified"], true);
        drop(s);
        let mut s = Service::open(c.clone()).unwrap();
        assert_eq!(s.namespace, ns);
        s.close().unwrap();
        drop(s);
        fs::create_dir(c.root.join("owners").join("a".repeat(32))).unwrap();
        let mut s = Service::open(c).unwrap();
        assert!(s.blocked.is_some());
        assert!(s.submit(json!({"query":query()})).is_err());
        assert_eq!(s.close().unwrap()["cleanup_verified"], false);
        let repeated = s.close().unwrap();
        assert_eq!(repeated["cleanup_verified"], false);
        assert_eq!(repeated["already_closed"], true);
    }
    #[test]
    fn partial_journal_never_mints_namespace() {
        let f = Fixture::new();
        let c = f.config();
        fs::create_dir_all(c.root.join("jobs").join("a".repeat(32))).unwrap();
        fs::write(
            c.root
                .join("jobs")
                .join("a".repeat(32))
                .join("0000.json.partial"),
            b"{}",
        )
        .unwrap();
        assert!(Service::open(c.clone()).is_err());
        assert!(!c.root.join("namespace.json").exists());
    }
    #[test]
    fn original_settings_preserve_smaller_budget_refusals() {
        assert_eq!(
            settings(&json!({"settings":{}}), &deployment()).unwrap(),
            2.
        );
        for v in [
            json!({"seconds":3601}),
            json!({"host_memory_bytes":1}),
            json!({"storage_bytes":1}),
            json!({"harp_mode":"finite_window"}),
            json!({"device_memory_bytes":-1}),
        ] {
            assert!(settings(&json!({"settings":v}), &deployment()).is_err());
        }
        assert_eq!(
            settings(
                &json!({"settings":{"seconds":0.5,"device_memory_bytes":0}}),
                &deployment()
            )
            .unwrap(),
            0.5
        );
        assert_eq!(
            settings(&json!({"settings":{"seconds":120}}), &deployment()).unwrap(),
            2.
        );
    }
    fn output(f: &Fixture) -> (PathBuf, Value) {
        let dir = f.0.join("owner");
        let owner = "b".repeat(32);
        let out = dir.join("session").join(&owner);
        fs::create_dir_all(&out).unwrap();
        let result = json!({"schema":evaluator::RESULT_SCHEMA,"actual_mode":evaluator::MODE,"query":query(),"frequencies_hz":[1.,2.],"s11":[[0.,0.],[0.,0.]],"voltage":[[1.,0.],[1.,0.]],"current":[[0.,0.],[0.,0.]],"impedance_ohm":[null,null],"impedance_pole":[true,true],"request_id":owner,"model_id":"model","actual_device":"cpu","precision":"float64/complex128","evidence":{"fresh_solve_count":1,"qualification":"unqualified","full_grid_update_calls":0,"full_grid_field_allocations":0,"operational_reference_solves":0,"basis_reconstructions":0}});
        new(&out.join("QUERY.json"), &query()).unwrap();
        new(&out.join("RESULT.json"), &result).unwrap();
        let delivery = json!({"request_id":owner,"fresh_solve_count":1,"durable_file_contents_read_back":true,"result_bytes":fs::metadata(out.join("RESULT.json")).unwrap().len()});
        new(&out.join("DELIVERY.json"), &delivery).unwrap();
        new(&out.join("complete.json"), &delivery).unwrap();
        (
            dir,
            json!({"request_id":owner,"result":result,"delivery":delivery,"output_directory":out}),
        )
    }
    #[test]
    fn complete_saved_rf_binds_owner_counter_query_and_marker() {
        let f = Fixture::new();
        let (dir, event) = output(&f);
        verify_output(&dir, &event, &query(), &deployment(), 1, None).unwrap();
        assert!(verify_output(&dir, &event, &query(), &deployment(), 2, None).is_err());
        let mut v = event.clone();
        v["output_directory"] = json!(f.0);
        assert!(verify_output(&dir, &v, &query(), &deployment(), 1, None).is_err());
        let mut v = event.clone();
        v["result"]["voltage"][0][0] = json!(9.);
        assert!(verify_output(&dir, &v, &query(), &deployment(), 1, None).is_err());
        let out = Path::new(event["output_directory"].as_str().unwrap());
        fs::remove_file(out.join("complete.json")).unwrap();
        assert!(verify_output(&dir, &event, &query(), &deployment(), 1, None).is_err());
    }
    #[test]
    fn shared_contract_rejects_invalid_rf_and_stale_fullgrid_claims() {
        let f = Fixture::new();
        let (_, event) = output(&f);
        let result = &event["result"];
        evaluator::validate_result(result, &query()).unwrap();
        for key in ["s11", "voltage", "current"] {
            let mut v = result.clone();
            v[key] = json!([]);
            assert!(evaluator::validate_result(&v, &query()).is_err());
        }
        let mut v = result.clone();
        v["evidence"]["full_grid_update_calls"] = json!(1);
        assert!(evaluator::validate_result(&v, &query()).is_err());
        let mut v = result.clone();
        v["impedance_pole"][0] = json!(false);
        assert!(evaluator::validate_result(&v, &query()).is_err());
    }
    #[test]
    fn bridge_external_owner_blocks_only_new_work() {
        let f = Fixture::new();
        let mut s = Service::open(f.config()).unwrap();
        let call = crate::studio_service::whole_device_bridge::dispatch;
        let prefix = "/api/antenna/live/workspace/reduced/";
        assert!(
            call(
                Some(&mut s),
                true,
                &format!("{prefix}families"),
                false,
                json!({})
            )
            .is_ok()
        );
        let error = call(
            Some(&mut s),
            true,
            &format!("{prefix}evaluations"),
            true,
            json!({"query":query()}),
        )
        .unwrap_err();
        assert!(error.contains("another antenna/discovery"));
        let error = call(
            Some(&mut s),
            true,
            &format!("{prefix}jobs/{}/cancel", "0".repeat(32)),
            true,
            json!({}),
        )
        .unwrap_err();
        assert!(error.contains("unknown reduced job"));
        assert!(s.jobs.is_empty() && s.process.is_none());
        s.close().unwrap();
    }
    #[test]
    fn public_original_job_shape_keeps_durable_result_immutable() {
        let f = Fixture::new();
        let (_, event) = output(&f);
        let row = json!({"id":"a".repeat(32),"status":"succeeded","request":{"query":query(),"settings":{}},"event":event,"preparation_wall_s":0.2});
        let projected = public_job(&row);
        assert_eq!(projected["query"], query());
        assert_eq!(projected["result"]["s11"], row["event"]["result"]["s11"]);
        assert_eq!(projected["result"]["preparation_wall_s"], 0.2);
        assert!(row["event"]["result"].get("preparation_wall_s").is_none());
        let mut row = row;
        row["status"] = json!("cancelling");
        row["event"] = Value::Null;
        let projected = public_job(&row);
        assert_eq!(projected["status"], "running");
        assert_eq!(projected["progress"]["stage"], "cancelling");
        assert!(projected["result"].is_null());
    }
}
