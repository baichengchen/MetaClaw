//! Unit-cell HARP jobs (`/api/unit-cell/harp/`). A job is a list of resolved
//! cell geometries (`metaclaw.harp-unit-cell/1`), one per sweep state. All
//! states of a job run in ONE owned worker process, which keeps its CUDA
//! context between them (`metaclaw-unit-cell-worker --ptx KERNEL REQUEST.json
//! NEW_OUTPUT_DIRECTORY [REQUEST.json NEW_OUTPUT_DIRECTORY ...]`); the worker's
//! `state` index in its JSON-line events maps each event to its state. Only a
//! command line longer than `MAX_COMMAND_CHARS` is split into several
//! processes, one after another. One job runs at a time. This service checks
//! the request envelope and the result
//! envelope only; the worker owns the physics and its refusals. A result is at
//! most `completed_unvalidated`: nothing here qualifies it.
use crate::circuit_service::devices::Probe;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub type Result<T> = std::result::Result<T, String>;

/// Route prefix, including the trailing slash.
pub const PREFIX: &str = "/api/unit-cell/harp/";
pub const CAPABILITIES_SCHEMA: &str = "metaclaw.unit-cell-harp-capabilities/1";
pub const JOB_SCHEMA: &str = "metaclaw.unit-cell-harp-job/1";
const RECORD_SCHEMA: &str = "metaclaw.unit-cell-harp-job-record/1";
pub const REQUEST_SCHEMA: &str = "metaclaw.harp-unit-cell/1";
pub const RESULT_SCHEMA: &str = "metaclaw.harp-unit-cell-result/1";
/// The only status a result file may carry.
pub const RESULT_STATUS: &str = "completed_unvalidated";
/// Installed payload path of the worker.
pub const WORKER_FILE: &str = "bin/metaclaw-unit-cell-worker.exe";
/// Installed payload path of the worker's PTX module (`metaclaw_unit_cell.ptx`
/// of the solver), passed to the worker as `--ptx FILE`.
pub const KERNEL_FILE: &str = "kernels/metaclaw_unit_cell.ptx";
pub const MAX_STATES: usize = 256;
pub const MAX_FREQUENCIES: usize = 64;
const MAX_MATERIALS: usize = 64;
const MAX_PARTS: usize = 256;
const MAX_POLARIZATIONS: usize = 2;
/// One state's request as compact JSON.
pub const MAX_STATE_REQUEST_BYTES: usize = 64 * 1024;
/// The whole submission as compact JSON (the HTTP body limit is 2 MiB).
pub const MAX_SUBMISSION_BYTES: usize = 2 * 1024 * 1024;
/// One state's `result.json`.
pub const MAX_RESULT_BYTES: u64 = 256 * 1024;
const MAX_RECORD_BYTES: u64 = 1024 * 1024;
const MAX_JOBS: usize = 4096;
const MAX_QUEUED: usize = 8;
const MAX_STORE_ENTRIES: usize = 2 * MAX_JOBS;
const PROGRESS_LINE_BYTES: usize = 64 * 1024;
const TEXT_CHARS: usize = 200;
const CLEANUP_SECONDS: f64 = 10.0;
/// Command-line budget of one worker process (Windows allows 32,767 UTF-16
/// units). The pairs are short paths relative to the job directory, so 256
/// states fit easily; a longer list is split into several processes.
const MAX_COMMAND_CHARS: usize = 24_000;
/// Outcome events kept between two polls; a worker reports one per state.
const MAX_PENDING_OUTCOMES: usize = 4 * MAX_STATES;
/// Error of a state the worker never reached.
const NOT_RUN: &str = "Did not run: the worker stopped before this state";
/// Accepted top-level request keys; the first seven are required.
const REQUEST_KEYS: [&str; 11] = [
    "schema",
    "cell",
    "materials",
    "parts",
    "z_min",
    "excitation",
    "frequencies_hz",
    "mesh",
    "time",
    "label",
    "device",
];

fn state_seconds() -> u64 {
    7200
}

/// Deployment-owned paths; never browser input.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub worker_executable: PathBuf,
    pub kernel: PathBuf,
    /// Durable job records. Omitted keeps them in this runtime session's jobs root.
    #[serde(default)]
    pub store_root: Option<PathBuf>,
    /// Wall-clock limit of one state's worker process, 1..=86400 s.
    #[serde(default = "state_seconds")]
    pub max_state_seconds: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct StateRecord {
    id: String,
    label: String,
    /// pending | running | completed | failed | cancelled
    status: String,
    #[serde(default)]
    seconds: Option<f64>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: String,
    job_id: String,
    request_id: String,
    sequence: u64,
    created_unix_ms: u64,
    updated_unix_ms: u64,
    /// queued | running | completed | failed | cancelled
    status: String,
    states: Vec<StateRecord>,
    #[serde(default)]
    error: Option<String>,
}
impl Record {
    fn terminal(&self) -> bool {
        matches!(self.status.as_str(), "completed" | "failed" | "cancelled")
    }
    fn done(&self) -> usize {
        self.states
            .iter()
            .filter(|s| s.status == "completed")
            .count()
    }
}

/// What the worker's stdout said. `state` is the worker's index of a pair on
/// its own command line (0 = first pair of this process).
#[derive(Clone, Debug, Default, PartialEq)]
struct Events {
    /// Latest progress `(state, fraction, text)`.
    progress: Option<(usize, f64, String)>,
    /// Outcomes in arrival order, taken by the service: `(state, None)` for
    /// `completed`, `(state, Some(reason))` for `refused`, `failed` or `error`.
    outcomes: Vec<(usize, Option<String>)>,
    /// Text of a `refused`, `failed` or `error` event without a state index
    /// (for example the worker's device release after its last state).
    failure: Option<String>,
}
type EventSlot = Arc<Mutex<Events>>;

/// One owned worker process. On Windows it starts suspended inside a private
/// kill-on-close Job, so every descendant is owned before it can run.
struct Process {
    child: Child,
    #[cfg(windows)]
    job: crate::board_service::assistant::claude_code::job::Job,
    events: EventSlot,
    reader: Option<JoinHandle<()>>,
}
impl Process {
    /// `pairs` are `(REQUEST.json, NEW_OUTPUT_DIRECTORY)` relative to `cwd`.
    fn spawn(
        executable: &Path,
        prefix: &[String],
        kernel: &Path,
        pairs: &[(PathBuf, PathBuf)],
        cwd: &Path,
        stderr: File,
    ) -> Result<Self> {
        let mut command = Command::new(executable);
        crate::filter_designer_service::process::remove_withheld(&mut command);
        command.args(prefix).arg("--ptx").arg(kernel);
        for (request, output) in pairs {
            command.arg(request).arg(output);
        }
        command
            .current_dir(cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr));
        #[cfg(windows)]
        let job = {
            use crate::board_service::assistant::claude_code::job;
            use std::os::windows::process::CommandExt;
            let owner = job::Job::new()?;
            command.creation_flags(job::CREATE_NO_WINDOW | job::CREATE_SUSPENDED);
            owner
        };
        let mut child = command
            .spawn()
            .map_err(|e| format!("Unit-cell worker did not start: {e}"))?;
        #[cfg(windows)]
        if let Err(error) = job.adopt(&child) {
            // Still suspended: none of its code ran.
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("Unit-cell worker ownership failed: {error}"));
        }
        let stdout = child.stdout.take();
        let events: EventSlot = Arc::new(Mutex::new(Events::default()));
        let slot = events.clone();
        let reader = stdout.map(|stdout| std::thread::spawn(move || read_events(stdout, &slot)));
        Ok(Self {
            child,
            #[cfg(windows)]
            job,
            events,
            reader,
        })
    }
    fn progress(&self) -> Option<(usize, f64, String)> {
        self.events.lock().ok().and_then(|e| e.progress.clone())
    }
    fn failure(&self) -> Option<String> {
        self.events.lock().ok().and_then(|e| e.failure.clone())
    }
    /// The outcomes reported since the last call, in arrival order.
    fn take_outcomes(&self) -> Vec<(usize, Option<String>)> {
        self.events
            .lock()
            .map(|mut e| std::mem::take(&mut e.outcomes))
            .unwrap_or_default()
    }
    fn try_wait(&mut self) -> Result<Option<ExitStatus>> {
        self.child
            .try_wait()
            .map_err(|e| format!("Unit-cell worker status unavailable: {e}"))
    }
    /// After the worker exited by itself: end anything it left, then join the reader.
    fn settle(&mut self) -> Result<()> {
        #[cfg(windows)]
        {
            if self.job.active()? > 0 {
                self.job.terminate()?;
            }
            self.job.drained(CLEANUP_SECONDS)?;
        }
        self.join_reader();
        Ok(())
    }
    /// Ends the worker and every descendant and confirms they ended.
    fn terminate(&mut self) -> Result<()> {
        #[cfg(windows)]
        let terminated = self.job.terminate();
        let _ = self.child.kill();
        let start = Instant::now();
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if start.elapsed().as_secs_f64() < CLEANUP_SECONDS => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Ok(None) => return Err("Unit-cell worker did not exit after termination".into()),
                Err(e) => return Err(format!("Unit-cell worker could not be reaped: {e}")),
            }
        }
        #[cfg(windows)]
        {
            terminated?;
            self.job.drained(CLEANUP_SECONDS)?;
        }
        self.join_reader();
        Ok(())
    }
    fn join_reader(&mut self) {
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

/// Reads worker stdout to its end. `progress` events with a `state` index
/// update the latest progress; `completed` and `refused`/`failed`/`error`
/// events with a `state` index are queued as that state's outcome (the reason
/// is the event's `error` or `message` text); such an event without a state
/// index is kept as the worker's own failure. Other lines, invalid JSON and
/// oversized lines are ignored, so the worker never blocks on a pipe.
fn read_events(stdout: impl Read, slot: &EventSlot) {
    let mut reader = BufReader::new(stdout);
    let mut line = Vec::new();
    loop {
        line.clear();
        match reader
            .by_ref()
            .take(PROGRESS_LINE_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)
        {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        if line.len() > PROGRESS_LINE_BYTES {
            // Discard the rest of this oversized line.
            let mut rest = Vec::new();
            loop {
                rest.clear();
                match reader
                    .by_ref()
                    .take(PROGRESS_LINE_BYTES as u64)
                    .read_until(b'\n', &mut rest)
                {
                    Ok(0) | Err(_) => return,
                    Ok(_) if rest.ends_with(b"\n") => break,
                    Ok(_) => {}
                }
            }
            continue;
        }
        let Ok(event) = serde_json::from_slice::<Value>(&line) else {
            continue;
        };
        let Ok(mut slot) = slot.lock() else { return };
        let state = event["state"]
            .as_u64()
            .and_then(|s| usize::try_from(s).ok());
        match event["event"].as_str() {
            Some("progress") => {
                if let (Some(state), Some(fraction)) = (
                    state,
                    event["fraction"]
                        .as_f64()
                        .filter(|f| f.is_finite() && (0.0..=1.0).contains(f)),
                ) {
                    slot.progress =
                        Some((state, fraction, plain(event["text"].as_str().unwrap_or(""))));
                }
            }
            Some("completed") => {
                if let Some(state) = state
                    && slot.outcomes.len() < MAX_PENDING_OUTCOMES
                {
                    slot.outcomes.push((state, None));
                }
            }
            Some(kind @ ("refused" | "failed" | "error")) => {
                let message = event["error"]
                    .as_str()
                    .or(event["message"].as_str())
                    .filter(|m| !m.trim().is_empty())
                    .map(plain)
                    .unwrap_or_else(|| format!("Worker reported {kind} without a reason"));
                match state {
                    Some(state) if slot.outcomes.len() < MAX_PENDING_OUTCOMES => {
                        slot.outcomes.push((state, Some(message)))
                    }
                    Some(_) => {}
                    None => slot.failure = Some(message),
                }
            }
            _ => {}
        }
    }
}

/// A short single-line text without control characters.
fn plain(text: &str) -> String {
    let cleaned: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(TEXT_CHARS)
        .collect();
    cleaned.trim().to_owned()
}

/// The running worker process of one job.
struct Active {
    job_id: String,
    /// Job state indices this process solves, in the order of its pairs.
    states: Vec<usize>,
    /// Pair index of the first state without an outcome.
    next: usize,
    process: Process,
    /// When the state at `next` started (its time limit counts from here).
    state_started: Instant,
    /// The job's work directory (the worker's current directory).
    directory: PathBuf,
    stderr: PathBuf,
}
impl Active {
    fn current(&self) -> Option<usize> {
        self.states.get(self.next).copied()
    }
}

pub struct Service {
    config: Config,
    work_root: PathBuf,
    store_root: PathBuf,
    /// Why the installed files cannot be used (startup verification).
    unavailable: Option<String>,
    jobs: BTreeMap<String, Record>,
    by_request: BTreeMap<String, String>,
    /// Results of finished states, loaded on first read.
    results: BTreeMap<String, Vec<Option<Value>>>,
    /// The submitted state requests of the running job, read once per job.
    running_input: Option<(String, Vec<Value>)>,
    active: Option<Active>,
    probe: Probe,
    prefix: Vec<String>,
    /// Command-line budget of one worker process.
    command_budget: usize,
    #[cfg(test)]
    device_override: Option<Option<Value>>,
    sequence: u64,
    cleanup_unknown: Option<String>,
    unreadable_records: usize,
    closed: bool,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default()
}
fn iso(ms: u64) -> Value {
    crate::lens_jobs::utc_iso(ms).map_or(Value::Null, Value::String)
}
fn random_id() -> Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
fn lowercase_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn linked(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            m.file_type().is_symlink() || m.file_attributes() & 0x400 != 0
        }
        #[cfg(not(windows))]
        {
            m.file_type().is_symlink()
        }
    })
}
/// A bounded read of a plain file; `None` when it is larger than `limit`.
fn read_bounded(path: &Path, limit: u64) -> Result<Option<Vec<u8>>> {
    if linked(path) {
        return Err("Linked file refused".into());
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    Ok((bytes.len() as u64 <= limit).then_some(bytes))
}
fn read_json(path: &Path, limit: u64) -> Result<Value> {
    let bytes = read_bounded(path, limit)?.ok_or("File exceeds its size limit")?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}
fn save_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let temporary = path.with_extension("partial");
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    let mut file = File::create(&temporary).map_err(|e| e.to_string())?;
    file.write_all(&bytes).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    fs::rename(&temporary, path).map_err(|e| e.to_string())
}
fn write_new(path: &Path, value: &Value) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(&serde_json::to_vec(value).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())
}
/// The last nonempty line of a worker's stderr, bounded.
fn stderr_tail(path: &Path) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let length = file.metadata().ok()?.len();
    file.seek(SeekFrom::Start(length.saturating_sub(4096)))
        .ok()?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    text.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(plain)
}

/// One admitted state: `(id, label, request)`.
pub type AdmittedState = (String, String, Value);

/// The submitted envelope: `(request_id, states)`. Checks keys, types and
/// sizes only; physics validation belongs to the worker.
pub fn admit(body: &Value) -> Result<(String, Vec<AdmittedState>)> {
    let object = body.as_object().ok_or("Job body must be an object")?;
    if object.len() != 2 || !object.contains_key("request_id") || !object.contains_key("states") {
        return Err("Job body must hold exactly request_id and states".into());
    }
    let request_id = body["request_id"]
        .as_str()
        .filter(|id| lowercase_id(id))
        .ok_or("request_id must be 32 lowercase hexadecimal characters")?
        .to_owned();
    if serde_json::to_vec(body).map_err(|e| e.to_string())?.len() > MAX_SUBMISSION_BYTES {
        return Err(format!("Job body exceeds {MAX_SUBMISSION_BYTES} bytes"));
    }
    let states = body["states"]
        .as_array()
        .filter(|s| (1..=MAX_STATES).contains(&s.len()))
        .ok_or(format!("states must be a list of 1 to {MAX_STATES} states"))?;
    let mut seen = BTreeSet::new();
    let mut admitted = Vec::with_capacity(states.len());
    for (index, state) in states.iter().enumerate() {
        let at = format!("states[{index}]");
        let fields = state.as_object().ok_or(format!("{at} must be an object"))?;
        if fields.len() != 3
            || ["id", "label", "request"]
                .iter()
                .any(|k| !fields.contains_key(*k))
        {
            return Err(format!("{at} must hold exactly id, label and request"));
        }
        let id = state["id"]
            .as_str()
            .filter(|id| {
                (1..=64).contains(&id.len())
                    && id
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
            })
            .ok_or(format!(
                "{at}.id must be 1-64 letters, digits, '_', '.' or '-'"
            ))?;
        if !seen.insert(id) {
            return Err(format!("{at}.id repeats an earlier state id"));
        }
        let label = state["label"]
            .as_str()
            .filter(|l| l.chars().count() <= TEXT_CHARS && !l.chars().any(char::is_control))
            .ok_or(format!(
                "{at}.label must be a plain text of at most {TEXT_CHARS} characters"
            ))?;
        admit_request(&state["request"]).map_err(|reason| format!("{at}.request: {reason}"))?;
        admitted.push((id.to_owned(), label.to_owned(), state["request"].clone()));
    }
    Ok((request_id, admitted))
}

fn admit_request(request: &Value) -> Result<()> {
    let object = request.as_object().ok_or("must be an object")?;
    if let Some(key) = object.keys().find(|k| !REQUEST_KEYS.contains(&k.as_str())) {
        return Err(format!("{key} is not an accepted field"));
    }
    if let Some(key) = REQUEST_KEYS[..7].iter().find(|k| !object.contains_key(**k)) {
        return Err(format!("{key} is required"));
    }
    if request["schema"] != REQUEST_SCHEMA {
        return Err(format!("schema must be {REQUEST_SCHEMA}"));
    }
    if serde_json::to_vec(request)
        .map_err(|e| e.to_string())?
        .len()
        > MAX_STATE_REQUEST_BYTES
    {
        return Err(format!("exceeds {MAX_STATE_REQUEST_BYTES} bytes"));
    }
    for key in ["cell", "excitation"] {
        if !request[key].is_object() {
            return Err(format!("{key} must be an object"));
        }
    }
    for key in ["mesh", "time"] {
        if request.get(key).is_some_and(|m| !m.is_object()) {
            return Err(format!("{key} must be an object"));
        }
    }
    for key in ["label", "device"] {
        if request
            .get(key)
            .is_some_and(|v| v.as_str().is_none_or(|t| t.len() > TEXT_CHARS))
        {
            return Err(format!("{key} must be a short text"));
        }
    }
    for (key, max) in [("materials", MAX_MATERIALS), ("parts", MAX_PARTS)] {
        if request[key]
            .as_array()
            .is_none_or(|l| !(1..=max).contains(&l.len()) || !l.iter().all(Value::is_object))
        {
            return Err(format!("{key} must be a list of 1 to {max} objects"));
        }
    }
    if !matches!(request["z_min"].as_str(), Some("pec" | "open")) {
        return Err("z_min must be pec or open".into());
    }
    if let Some(polarizations) = request["excitation"].get("polarizations")
        && polarizations.as_array().is_none_or(|p| {
            !(1..=MAX_POLARIZATIONS).contains(&p.len()) || !p.iter().all(Value::is_string)
        })
    {
        return Err(format!(
            "excitation.polarizations must be a list of 1 to {MAX_POLARIZATIONS} names"
        ));
    }
    let frequencies = request["frequencies_hz"]
        .as_array()
        .filter(|f| (1..=MAX_FREQUENCIES).contains(&f.len()))
        .ok_or(format!(
            "frequencies_hz must be a list of 1 to {MAX_FREQUENCIES} values"
        ))?;
    let mut previous = 0.0;
    for value in frequencies {
        let f = value
            .as_f64()
            .filter(|f| f.is_finite() && *f > previous)
            .ok_or("frequencies_hz must be finite, positive and increasing")?;
        previous = f;
    }
    Ok(())
}

/// Checks a state's `result.json` envelope, bounded by `MAX_RESULT_BYTES`.
fn admit_result(path: &Path) -> Result<Value> {
    if !path.is_file() {
        return Err("Worker exited without result.json".into());
    }
    let bytes = read_bounded(path, MAX_RESULT_BYTES)?.ok_or(format!(
        "result.json exceeds {MAX_RESULT_BYTES} bytes and was refused"
    ))?;
    let value: Value =
        serde_json::from_slice(&bytes).map_err(|_| "result.json is not valid JSON".to_string())?;
    if !value.is_object() || value["schema"] != RESULT_SCHEMA {
        return Err(format!("result.json schema is not {RESULT_SCHEMA}"));
    }
    if value["status"] != RESULT_STATUS {
        return Err(format!("result.json status must be {RESULT_STATUS}"));
    }
    Ok(value)
}

fn limits() -> Value {
    json!({"max_states":MAX_STATES,"max_frequencies":MAX_FREQUENCIES,
        "max_state_request_bytes":MAX_STATE_REQUEST_BYTES,"max_submission_bytes":MAX_SUBMISSION_BYTES,
        "max_result_bytes":MAX_RESULT_BYTES})
}

fn capabilities_value(reason: Option<String>, busy: bool, device: Option<Value>) -> Value {
    let mut value = json!({"schema":CAPABILITIES_SCHEMA,"available":reason.is_none(),"busy":busy,
        "limits":limits(),"request_schema":REQUEST_SCHEMA,"result_schema":RESULT_SCHEMA,
        "result_status":RESULT_STATUS});
    if let Some(reason) = reason {
        value["reason"] = json!(reason);
    }
    if let Some(device) = device {
        value["device"] = device;
    }
    value
}

impl Service {
    /// `unavailable` carries a startup verification failure: the service still
    /// opens (so saved jobs stay readable) but admits no new job.
    pub fn open(config: Config, jobs_root: &Path, unavailable: Option<String>) -> Result<Self> {
        if !(1..=86400).contains(&config.max_state_seconds) {
            return Err("max_state_seconds must be 1..=86400".into());
        }
        let work_root = jobs_root.join("unit-cell");
        fs::create_dir_all(&work_root).map_err(|e| e.to_string())?;
        let store_root = match &config.store_root {
            Some(root) if !root.is_absolute() => {
                return Err("Unit-cell store root must be absolute".into());
            }
            Some(root) => root.clone(),
            None => work_root.clone(),
        };
        fs::create_dir_all(&store_root).map_err(|e| e.to_string())?;
        if linked(&store_root) || linked(&work_root) {
            return Err("Unit-cell job storage must not be a link".into());
        }
        let mut service = Self {
            config,
            work_root,
            store_root,
            unavailable,
            jobs: BTreeMap::new(),
            by_request: BTreeMap::new(),
            results: BTreeMap::new(),
            running_input: None,
            active: None,
            probe: Probe::new(),
            prefix: Vec::new(),
            command_budget: MAX_COMMAND_CHARS,
            #[cfg(test)]
            device_override: None,
            sequence: 0,
            cleanup_unknown: None,
            unreadable_records: 0,
            closed: false,
        };
        service.reopen()?;
        Ok(service)
    }

    /// Loads saved job records. A job that was queued or running when the
    /// runtime stopped is reported failed; it is never resumed or resubmitted.
    fn reopen(&mut self) -> Result<()> {
        let mut entries = 0;
        for entry in fs::read_dir(&self.store_root).map_err(|e| e.to_string())? {
            entries += 1;
            if entries > MAX_STORE_ENTRIES {
                return Err("Unit-cell job store exceeds its entry bound".into());
            }
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let path = entry.path().join("JOB.json");
            if !lowercase_id(&name) || linked(&entry.path()) || !path.is_file() {
                continue;
            }
            let loaded = read_json(&path, MAX_RECORD_BYTES)
                .and_then(|v| serde_json::from_value::<Record>(v).map_err(|e| e.to_string()));
            let mut record = match loaded {
                Ok(r)
                    if r.schema == RECORD_SCHEMA
                        && r.job_id == name
                        && lowercase_id(&r.request_id) =>
                {
                    r
                }
                _ => {
                    self.unreadable_records += 1;
                    continue;
                }
            };
            if !record.terminal() {
                record.status = "failed".into();
                record.error = Some("Runtime restarted".into());
                for state in &mut record.states {
                    match state.status.as_str() {
                        "running" => {
                            state.status = "failed".into();
                            state.error = Some("Runtime restarted".into());
                        }
                        "pending" => state.status = "cancelled".into(),
                        _ => {}
                    }
                }
                record.updated_unix_ms = now_ms();
                save_json(&path, &record)?;
            }
            self.sequence = self.sequence.max(record.sequence);
            self.by_request
                .insert(record.request_id.clone(), name.clone());
            self.jobs.insert(name, record);
            if self.jobs.len() > MAX_JOBS {
                return Err("Unit-cell job store exceeds its job bound".into());
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn with_stub(mut self, prefix: Vec<String>, device: Option<Value>) -> Self {
        self.prefix = prefix;
        self.device_override = Some(device);
        self
    }

    /// Queued, running or uncertain work owns the GPU for the other services.
    pub fn busy(&self) -> bool {
        self.active.is_some()
            || self.cleanup_unknown.is_some()
            || self.jobs.values().any(|j| !j.terminal())
    }

    /// Why no job can start, ignoring the device. `None` when the files are usable.
    fn files_reason(&self) -> Option<String> {
        if self.closed {
            return Some("Runtime is closing".into());
        }
        if let Some(reason) = &self.cleanup_unknown {
            return Some(reason.clone());
        }
        if let Some(reason) = &self.unavailable {
            return Some(reason.clone());
        }
        if !self.config.worker_executable.is_absolute() || !self.config.worker_executable.is_file()
        {
            return Some("Unit-cell worker not installed".into());
        }
        if !self.config.kernel.is_absolute() || !self.config.kernel.is_file() {
            return Some("HARP kernel file missing".into());
        }
        None
    }

    /// Installed and verified, without a device query (for `/api/hello`).
    pub fn installed(&self) -> bool {
        self.files_reason().is_none()
    }

    fn device(&mut self) -> Option<Value> {
        #[cfg(test)]
        if let Some(device) = &self.device_override {
            return device.clone();
        }
        let report = self.probe.report();
        report["devices"]
            .as_array()
            .and_then(|d| d.first())
            .cloned()
    }

    pub fn capabilities(&mut self) -> Value {
        let reason = self.files_reason();
        let device = if reason.is_none() {
            self.device()
        } else {
            None
        };
        let reason = reason.or_else(|| device.is_none().then(|| "No CUDA device reported".into()));
        let mut value = capabilities_value(reason, self.busy(), device);
        if self.unreadable_records > 0 {
            value["unreadable_saved_jobs"] = json!(self.unreadable_records);
        }
        value
    }

    fn record_dir(&self, id: &str) -> PathBuf {
        self.store_root.join(id)
    }
    fn persist(&self, id: &str) -> Result<()> {
        let record = self.jobs.get(id).ok_or("Unit-cell job not found")?;
        save_json(&self.record_dir(id).join("JOB.json"), record)
    }
    fn saved_input(&self, id: &str) -> Result<Value> {
        read_json(
            &self.record_dir(id).join("INPUT.json"),
            MAX_SUBMISSION_BYTES as u64 * 2,
        )
    }

    pub fn submit(&mut self, body: Value, external_busy: bool) -> Result<Value> {
        let (request_id, states) = admit(&body)?;
        if let Some(job_id) = self.by_request.get(&request_id) {
            if self.saved_input(job_id)? == body {
                return Ok(json!({"job_id":job_id}));
            }
            return Err("request_id already names a different job".into());
        }
        if let Some(reason) = self.files_reason() {
            return Err(reason);
        }
        if self.device().is_none() {
            return Err("No CUDA device reported".into());
        }
        if external_busy {
            return Err("Another compute owner is active; try again when it finishes".into());
        }
        if self.jobs.values().filter(|j| !j.terminal()).count() >= MAX_QUEUED {
            return Err(format!("{MAX_QUEUED} unit-cell jobs are already waiting"));
        }
        if self.jobs.len() >= MAX_JOBS {
            return Err("Unit-cell job store is full".into());
        }
        let job_id = random_id()?;
        let directory = self.record_dir(&job_id);
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        write_new(&directory.join("INPUT.json"), &body)?;
        self.sequence += 1;
        let at = now_ms();
        let record = Record {
            schema: RECORD_SCHEMA.into(),
            job_id: job_id.clone(),
            request_id: request_id.clone(),
            sequence: self.sequence,
            created_unix_ms: at,
            updated_unix_ms: at,
            status: "queued".into(),
            states: states
                .into_iter()
                .map(|(id, label, _)| StateRecord {
                    id,
                    label,
                    status: "pending".into(),
                    seconds: None,
                    error: None,
                })
                .collect(),
            error: None,
        };
        save_json(&directory.join("JOB.json"), &record)?;
        self.jobs.insert(job_id.clone(), record);
        self.by_request.insert(request_id, job_id.clone());
        self.poll();
        Ok(json!({"job_id":job_id}))
    }

    fn load_results(&mut self, id: &str) -> Result<()> {
        if self.results.contains_key(id) {
            return Ok(());
        }
        let record = self.jobs.get(id).ok_or("Unit-cell job not found")?;
        let mut results = Vec::with_capacity(record.states.len());
        for (index, state) in record.states.iter().enumerate() {
            results.push(if state.status == "completed" {
                Some(read_json(
                    &self
                        .record_dir(id)
                        .join("results")
                        .join(format!("{index}.json")),
                    MAX_RESULT_BYTES,
                )?)
            } else {
                None
            });
        }
        self.results.insert(id.to_owned(), results);
        Ok(())
    }

    pub fn status(&mut self, id: &str) -> Result<Value> {
        if !lowercase_id(id) || !self.jobs.contains_key(id) {
            return Err("Unit-cell job not found".into());
        }
        self.load_results(id)?;
        let record = &self.jobs[id];
        let current = self
            .active
            .as_ref()
            .filter(|a| a.job_id == id)
            .and_then(|a| {
                let index = a.current()?;
                let (fraction, text) = a
                    .process
                    .progress()
                    .filter(|(pair, _, _)| *pair == a.next)
                    .map_or((0.0, String::new()), |(_, f, t)| (f, t));
                Some((index, fraction, text))
            });
        let done = record.done();
        let total = record.states.len();
        let progress = if record.status == "completed" {
            1.0
        } else {
            (done as f64 + current.as_ref().map_or(0.0, |c| c.1)) / total as f64
        };
        let results: Vec<Value> = record
            .states
            .iter()
            .zip(&self.results[id])
            .filter_map(|(state, result)| {
                result
                    .as_ref()
                    .map(|r| json!({"id":state.id,"label":state.label,"result":r}))
            })
            .collect();
        let states: Vec<Value> = record
            .states
            .iter()
            .map(|s| json!({"id":s.id,"label":s.label,"status":s.status,"seconds":s.seconds,"error":s.error}))
            .collect();
        let current = current.map(|(index, fraction, text)| {
            json!({"index":index,"id":record.states[index].id,"label":record.states[index].label,
                "fraction":fraction,"text":text})
        });
        let mut value = json!({"schema":JOB_SCHEMA,"job_id":record.job_id,"request_id":record.request_id,
            "status":record.status,"done_states":done,"total_states":total,"progress":progress,
            "current_state":current,"states":states,"results":results,
            "created_at":iso(record.created_unix_ms),"updated_at":iso(record.updated_unix_ms)});
        if let Some(error) = &record.error {
            value["error"] = json!(error);
        }
        Ok(value)
    }

    pub fn cancel(&mut self, id: &str) -> Result<Value> {
        if !lowercase_id(id) || !self.jobs.contains_key(id) {
            return Err("Unit-cell job not found".into());
        }
        if self.jobs[id].terminal() {
            return self.status(id);
        }
        if self.active.as_ref().is_some_and(|a| a.job_id == id) {
            let mut active = self.active.take().expect("checked active job");
            let cleanup = active.process.terminate();
            // States the worker finished before it ended keep their results.
            self.apply_outcomes(&mut active);
            if let Some(index) = active.current() {
                let state = &mut self.jobs.get_mut(id).expect("checked job").states[index];
                state.status = "cancelled".into();
                state.seconds = Some(active.state_started.elapsed().as_secs_f64());
            }
            if let Err(error) = cleanup {
                self.cleanup_unknown =
                    Some(format!("Cancelled worker cleanup is unconfirmed: {error}"));
            }
        }
        let record = self.jobs.get_mut(id).expect("checked job");
        for state in &mut record.states {
            if matches!(state.status.as_str(), "pending" | "running") {
                state.status = "cancelled".into();
            }
        }
        record.status = "cancelled".into();
        record.updated_unix_ms = now_ms();
        if self
            .running_input
            .as_ref()
            .is_some_and(|(job, _)| job == id)
        {
            self.running_input = None;
        }
        self.persist(id)?;
        self.poll();
        self.status(id)
    }

    /// Advances the running worker and starts the next one. Called from the
    /// runtime's serialized loop; failures are recorded on the job.
    pub fn poll(&mut self) {
        if self.closed {
            return;
        }
        if self.active.is_some() {
            self.poll_active();
        }
        if self.active.is_none() && self.cleanup_unknown.is_none() {
            self.start_next();
        }
    }

    fn result_path(active: &Active, index: usize) -> PathBuf {
        active
            .directory
            .join(index.to_string())
            .join("output")
            .join("result.json")
    }

    /// Ends the state at `active.next` with `outcome` and marks the following
    /// state of this process running.
    fn end_pair(&mut self, active: &mut Active, outcome: Result<Value>) {
        let Some(index) = active.current() else {
            return;
        };
        let seconds = active.state_started.elapsed().as_secs_f64();
        self.finish_state(&active.job_id, index, seconds, outcome);
        active.next += 1;
        active.state_started = Instant::now();
        if let Some(following) = active.current()
            && let Some(record) = self.jobs.get_mut(&active.job_id)
        {
            record.states[following].status = "running".into();
            record.updated_unix_ms = now_ms();
            let _ = self.persist(&active.job_id);
        }
    }

    /// Applies the outcomes the worker reported since the last call. The
    /// worker solves its pairs in order; an outcome for an earlier pair is
    /// ignored, and a pair it skipped without an outcome is reported so.
    fn apply_outcomes(&mut self, active: &mut Active) {
        for (pair, reason) in active.process.take_outcomes() {
            if pair < active.next || pair >= active.states.len() {
                continue;
            }
            while active.next < pair {
                self.end_pair(
                    active,
                    Err("Worker reported no outcome for this state".into()),
                );
            }
            let outcome = match reason {
                None => admit_result(&Self::result_path(active, active.states[pair])),
                Some(reason) => Err(reason),
            };
            self.end_pair(active, outcome);
        }
    }

    fn poll_active(&mut self) {
        let Some(mut active) = self.active.take() else {
            return;
        };
        self.apply_outcomes(&mut active);
        let limit = Duration::from_secs(self.config.max_state_seconds);
        // `Ok(exit)` when the worker ended by itself, `Err(reason)` when the
        // service ended it.
        let ended: std::result::Result<ExitStatus, String> = match active.process.try_wait() {
            Ok(Some(status)) => {
                if let Err(error) = active.process.settle() {
                    self.cleanup_unknown =
                        Some(format!("Worker descendant cleanup is unconfirmed: {error}"));
                }
                Ok(status)
            }
            Ok(None) if active.state_started.elapsed() >= limit => {
                if let Err(error) = active.process.terminate() {
                    self.cleanup_unknown =
                        Some(format!("Timed-out worker cleanup is unconfirmed: {error}"));
                }
                Err(format!(
                    "State exceeded its {} s time limit",
                    self.config.max_state_seconds
                ))
            }
            Ok(None) => {
                self.active = Some(active);
                return;
            }
            Err(error) => {
                if let Err(cleanup) = active.process.terminate() {
                    self.cleanup_unknown =
                        Some(format!("Worker cleanup is unconfirmed: {cleanup}"));
                }
                Err(error)
            }
        };
        // The reader has read stdout to its end: every reported outcome is here.
        self.apply_outcomes(&mut active);
        let id = active.job_id.clone();
        // Why the process stopped before reporting every state, if it did.
        let stopped = match ended {
            Ok(status) if status.success() => {
                // Exit 0: every state wrote its result.json (also when a worker
                // reports no `completed` event).
                while let Some(index) = active.current() {
                    let outcome = admit_result(&Self::result_path(&active, index));
                    self.end_pair(&mut active, outcome);
                }
                None
            }
            Ok(status) => {
                // Exit 1 (a state failed) or 2 (a state was refused): the worker
                // still runs every later state, so each reported its outcome.
                // A state without one is where the worker stopped.
                let reason = active
                    .process
                    .failure()
                    .or_else(|| stderr_tail(&active.stderr))
                    .unwrap_or_else(|| {
                        format!(
                            "Worker exited with code {}",
                            status.code().map_or("unknown".into(), |c| c.to_string())
                        )
                    });
                if active.current().is_some() {
                    Some(reason)
                } else {
                    // Every state reported; a failure without a state index
                    // (device release) belongs to the worker, not to a state.
                    if let Some(failure) = active.process.failure() {
                        self.set_job_error(
                            &id,
                            format!("Worker failed after its states: {failure}"),
                        );
                    }
                    None
                }
            }
            Err(reason) => Some(reason),
        };
        match stopped {
            Some(reason) => {
                if active.current().is_some() {
                    self.end_pair(&mut active, Err(reason));
                } else {
                    self.set_job_error(&id, reason);
                }
                // The worker never reached the remaining states.
                self.conclude(&id, true);
            }
            None => self.conclude(&id, false),
        }
    }

    fn set_job_error(&mut self, id: &str, error: String) {
        if let Some(record) = self.jobs.get_mut(id)
            && record.error.is_none()
        {
            record.error = Some(error);
        }
    }

    /// Records one state's outcome; the job's status is set by `conclude`.
    fn finish_state(&mut self, id: &str, index: usize, seconds: f64, outcome: Result<Value>) {
        let saved = outcome.and_then(|result| {
            let directory = self.record_dir(id).join("results");
            fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
            save_json(&directory.join(format!("{index}.json")), &result)?;
            Ok(result)
        });
        let Some(record) = self.jobs.get_mut(id) else {
            return;
        };
        let state = &mut record.states[index];
        state.seconds = Some(seconds);
        match saved {
            Ok(result) => {
                state.status = "completed".into();
                if let Some(results) = self.results.get_mut(id) {
                    results[index] = Some(result);
                }
            }
            Err(error) => {
                state.status = "failed".into();
                state.error = Some(error);
            }
        }
        record.updated_unix_ms = now_ms();
        let _ = self.persist(id);
    }

    /// Ends the job when no state is left to run. With `stop`, states that
    /// did not run are reported as such (`cancelled` with `NOT_RUN`). The job
    /// is `completed` only when every state completed; otherwise it is
    /// `failed` with the first failed state's reason.
    fn conclude(&mut self, id: &str, stop: bool) {
        let Some(record) = self.jobs.get_mut(id) else {
            return;
        };
        if record.terminal() {
            return;
        }
        let unfinished = |s: &StateRecord| matches!(s.status.as_str(), "pending" | "running");
        if record.states.iter().any(unfinished) {
            if !stop {
                return;
            }
            for state in &mut record.states {
                if unfinished(state) {
                    state.status = "cancelled".into();
                    state.error = Some(NOT_RUN.into());
                }
            }
        }
        let first_failed = record
            .states
            .iter()
            .enumerate()
            .find(|(_, s)| s.status == "failed")
            .map(|(i, s)| {
                format!(
                    "State {} ({}) failed: {}",
                    i + 1,
                    s.id,
                    s.error.as_deref().unwrap_or("no reason given")
                )
            });
        if let Some(message) = first_failed {
            record.error = Some(message);
        }
        if record.error.is_none() && record.states.iter().all(|s| s.status == "completed") {
            record.status = "completed".into();
        } else {
            record.status = "failed".into();
            if record.error.is_none() {
                record.error = Some("Not every state completed".into());
            }
        }
        record.updated_unix_ms = now_ms();
        self.running_input = None;
        let _ = self.persist(id);
    }

    fn start_next(&mut self) {
        let next = self
            .jobs
            .values()
            .filter(|j| matches!(j.status.as_str(), "running" | "queued"))
            .min_by_key(|j| (j.status != "running", j.sequence))
            .map(|j| j.job_id.clone());
        let Some(id) = next else {
            return;
        };
        let pending: Vec<usize> = self.jobs[&id]
            .states
            .iter()
            .enumerate()
            .filter(|(_, s)| s.status == "pending")
            .map(|(i, _)| i)
            .collect();
        if pending.is_empty() {
            // No state left to run (a state still marked running has no worker).
            self.conclude(&id, true);
            return;
        }
        if let Err(error) = self.start_states(&id, &pending) {
            self.finish_state(&id, pending[0], 0.0, Err(error));
            self.conclude(&id, true);
        }
    }

    /// The pair paths of state `index`, relative to the job's work directory.
    fn pair(index: usize) -> (PathBuf, PathBuf) {
        let directory = PathBuf::from(index.to_string());
        (directory.join("REQUEST.json"), directory.join("output"))
    }

    /// The leading run of `pending` whose command line fits the budget (at
    /// least one state). Each argument is counted with quotes and a space.
    fn plan_chunk(&self, pending: &[usize]) -> Vec<usize> {
        let chars = |arg: &std::ffi::OsStr| arg.len() + 3;
        let mut length = chars(self.config.worker_executable.as_os_str())
            + self.prefix.iter().map(|a| a.len() + 3).sum::<usize>()
            + chars("--ptx".as_ref())
            + chars(self.config.kernel.as_os_str());
        let mut chunk = Vec::new();
        for &index in pending {
            let (request, output) = Self::pair(index);
            let add = chars(request.as_os_str()) + chars(output.as_os_str());
            if !chunk.is_empty() && length + add > self.command_budget {
                break;
            }
            length += add;
            chunk.push(index);
        }
        chunk
    }

    /// Writes the request of every state of the next chunk and starts one
    /// worker process for all of them.
    fn start_states(&mut self, id: &str, pending: &[usize]) -> Result<()> {
        if self.running_input.as_ref().is_none_or(|(job, _)| job != id) {
            let input = self.saved_input(id)?;
            let states = input["states"]
                .as_array()
                .ok_or("Saved job input is malformed")?;
            self.running_input = Some((
                id.to_owned(),
                states.iter().map(|s| s["request"].clone()).collect(),
            ));
        }
        self.load_results(id)?;
        let chunk = self.plan_chunk(pending);
        let first = chunk[0];
        let record = self.jobs.get_mut(id).ok_or("Unit-cell job not found")?;
        record.status = "running".into();
        record.states[first].status = "running".into();
        record.updated_unix_ms = now_ms();
        self.persist(id)?;
        let directory = self.work_root.join(id);
        fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
        let mut pairs = Vec::with_capacity(chunk.len());
        for &index in &chunk {
            let request = self
                .running_input
                .as_ref()
                .and_then(|(_, r)| r.get(index))
                .ok_or("Saved job input is malformed")?;
            let state_directory = directory.join(index.to_string());
            fs::create_dir(&state_directory)
                .map_err(|e| format!("State directory exists or cannot be made: {e}"))?;
            let pair = Self::pair(index);
            write_new(&directory.join(&pair.0), request)?;
            pairs.push(pair);
        }
        let stderr = directory.join(format!("stderr-{first}.log"));
        let stderr_file = File::create(&stderr).map_err(|e| e.to_string())?;
        let process = Process::spawn(
            &self.config.worker_executable,
            &self.prefix,
            &self.config.kernel,
            &pairs,
            &directory,
            stderr_file,
        )?;
        self.active = Some(Active {
            job_id: id.to_owned(),
            states: chunk,
            next: 0,
            process,
            state_started: Instant::now(),
            directory,
            stderr,
        });
        Ok(())
    }

    /// Ends a running worker, records unfinished jobs failed and refuses new work.
    pub fn close(&mut self) -> Value {
        let mut terminated = false;
        let mut cleanup_error = None;
        if let Some(mut active) = self.active.take() {
            terminated = true;
            if let Err(error) = active.process.terminate() {
                cleanup_error = Some(error.clone());
                self.cleanup_unknown = Some(format!(
                    "Worker cleanup at shutdown is unconfirmed: {error}"
                ));
            }
            self.apply_outcomes(&mut active);
            self.end_pair(&mut active, Err("Runtime shut down".into()));
            self.conclude(&active.job_id, true);
        }
        let waiting: Vec<String> = self
            .jobs
            .values()
            .filter(|j| !j.terminal())
            .map(|j| j.job_id.clone())
            .collect();
        for id in waiting {
            if let Some(record) = self.jobs.get_mut(&id) {
                record.status = "failed".into();
                record.error = Some("Runtime shut down".into());
                for state in &mut record.states {
                    if state.status == "pending" {
                        state.status = "cancelled".into();
                    }
                }
                record.updated_unix_ms = now_ms();
            }
            let _ = self.persist(&id);
        }
        self.closed = true;
        json!({"schema":"metaclaw.unit-cell-harp-close/1","terminated_running_state":terminated,
            "cleanup_verified":cleanup_error.is_none() && self.cleanup_unknown.is_none(),
            "error":cleanup_error})
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        if let Some(mut active) = self.active.take() {
            let _ = active.process.terminate();
        }
    }
}

/// Routes a request below `PREFIX`; `tail` is the path after it.
pub fn dispatch(
    service: Option<&mut Service>,
    external_busy: bool,
    tail: &str,
    post: bool,
    body: Value,
) -> Result<Value> {
    let Some(service) = service else {
        if tail == "capabilities" && !post {
            return Ok(capabilities_value(
                Some("No unit-cell worker installed".into()),
                false,
                None,
            ));
        }
        return Err("Unit-cell HARP solver is not installed in this runtime".into());
    };
    service.poll();
    match (post, tail) {
        (false, "capabilities") => Ok(service.capabilities()),
        (true, "jobs") => service.submit(body, external_busy),
        (_, tail) => {
            let rest = tail
                .strip_prefix("jobs/")
                .ok_or("Unsupported unit-cell route")?;
            if let Some(id) = rest.strip_suffix("/cancel") {
                if !post || !(body.is_null() || body.as_object().is_some_and(|o| o.is_empty())) {
                    return Err("Cancel requires POST with an empty object".into());
                }
                service.cancel(id)
            } else if !post && !rest.contains('/') {
                service.status(rest)
            } else {
                Err("Unsupported unit-cell route or method".into())
            }
        }
    }
}

#[cfg(test)]
mod tests;
