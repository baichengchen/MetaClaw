//! Copper-edit bank service (ANT-070): prepared exact ideal-PEC tile-toggle
//! banks for the antenna workspace.
//!
//! * Preparation runs in a one-shot child of the host executable
//!   (`metaclaw-studio-runtime copper-bank-prepare <bank.json>`), owned through
//!   [`crate::OwnedWorker`] as a leaf worker: cancel and shutdown kill it and
//!   record the observed exit. The child writes one `f-<n>.npz` per frequency
//!   and `prepare-run/output.json`; the host alone writes `COMPLETE.json` after
//!   the verified receipt and initial evaluator load, so an interrupted folder is a tombstone
//!   that lookup reports as `failed` and a new prepare replaces.
//! * Evaluation runs on one host-owned thread that loads ready banks on first
//!   use and keeps them. A result is published as an ordinary workspace job
//!   (`GET /api/antenna/live/workspace/jobs/{id}`) with its own result schema
//!   (`metaclaw.harp-pec-toggle-result/1`) and verifier
//!   ([`crate::scene_results::bank`]). A bank refusal publishes the job as
//!   `failed` with the typed refusal code; the host never substitutes an answer.
//! * Matching is by value: the stored scene without `revision`, `name`,
//!   `initial_conductor_ids` and `targets`, the solver, the settings without
//!   time-window and resource limits, and the exact frequency list. No hashes.
//!
//! The bank is CPU FP64 sparse algebra on the same discrete grid. Preparation
//! uses C3 blocked solves and checks each response against the original
//! operator at a relative residual tolerance of 1e-11. Every
//! answer carries `fresh_solve_performed: false` and `accuracy_qualified:
//! false`; agreement with a fresh solve is a separate gate (protocol G1).
use super::{Result, State, id};
use crate::scene_results::bank as verifier;
use metaclaw_harp::copper_edit::{
    EditError,
    toggle::{self, PreparePhase, SceneBank},
};
use metaclaw_studio::model::same_data;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub(super) const PREFIX: &str = "/api/antenna/live/workspace/copper-edit-bank";
/// Capability protocol advertised in the workspace catalog and descriptor.
pub const PROTOCOL: &str = "metahz.copper-edit-bank/1";
/// Host subcommand of the preparation child.
pub const PREPARE_COMMAND: &str = "copper-bank-prepare";
const STATE_SCHEMA: &str = "metaclaw.copper-edit-bank-state/1";
const BANK_SCHEMA: &str = "metaclaw.copper-edit-bank/1";
const COMPLETE_SCHEMA: &str = "metaclaw.copper-edit-bank-complete/1";
const FAILED_SCHEMA: &str = "metaclaw.copper-edit-bank-failed/1";
const OUTPUT_SCHEMA: &str = "metaclaw.copper-edit-bank-output/1";
const PROGRESS_SCHEMA: &str = "metaclaw.copper-edit-bank-progress/1";
const RECORD_SCHEMA: &str = "metaclaw.copper-edit-bank-request/1";
const MAX_FREQUENCIES: usize = 6;
const MAX_BANK_FOLDERS: usize = 64;
const MAX_RESIDENT_BANKS: usize = 8;
const RECORD_LIMIT: u64 = 4 * 1024 * 1024;
/// Concurrency and admission budget of one frequency's preparation (the
/// Studio Metamaterial scene peaked at 7.40 GB on this host).
const MEMORY_PER_FREQUENCY: u64 = 9 * 1024 * 1024 * 1024;
/// Frequencies run concurrently only with at least this many logical CPUs
/// per frequency; each frequency then gets cpus / count threads, at most 32.
const MIN_CPUS_PER_CONCURRENT_FREQUENCY: usize = 16;
const MAX_THREADS_PER_FREQUENCY: usize = 32;
/// Environment variable naming the host pid the preparation child watches; the
/// child exits when that process ends, so a crashed host leaves no orphan.
const PARENT_ENV: &str = "METACLAW_COPPER_BANK_PARENT_PID";
const INVALID_SCHEMA: &str = "metaclaw.copper-edit-bank-invalid/1";
/// Load refusals that mean the stored bank itself is unusable (not the
/// candidate): the host marks the folder invalid so lookup reports `failed`
/// and the next prepare of the same request rebuilds it.
const BANK_LEVEL_CODES: [&str; 4] = [
    "bank_missing",
    "bank_unreadable",
    "identity_missing",
    "identity_mismatch",
];
const MAX_LU_THREADS: usize = 8;
/// How long after acceptance an outstanding evaluation keeps the serve loop
/// on its fast (1 ms) tick; bank answers normally arrive well inside it.
const FAST_TICK_WINDOW: Duration = Duration::from_secs(2);
const SCENE_IGNORED: [&str; 4] = ["revision", "name", "initial_conductor_ids", "targets"];
const SETTINGS_IGNORED: [&str; 7] = [
    "seconds",
    "host_memory_bytes",
    "device_memory_bytes",
    "storage_bytes",
    "time_steps",
    "duration_ns",
    "automatic_duration",
];
/// Environment variable naming the bank record for a test-harness child.
#[cfg(test)]
const CHILD_ENV: &str = "METACLAW_TEST_COPPER_BANK_REQUEST";

fn key(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn iso(ms: u64) -> Value {
    crate::lens_jobs::utc_iso(ms).map_or(Value::Null, Value::String)
}

fn safe(path: &Path) -> Result<()> {
    for part in path.ancestors() {
        let meta = fs::symlink_metadata(part)?;
        #[cfg(windows)]
        let linked = {
            use std::os::windows::fs::MetadataExt;
            meta.file_attributes() & 0x400 != 0
        };
        #[cfg(not(windows))]
        let linked = meta.file_type().is_symlink();
        if linked {
            return Err("copper-edit bank storage contains a link or reparse point".into());
        }
    }
    Ok(())
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    safe(path)?;
    if !meta.is_file() || meta.len() > RECORD_LIMIT {
        return Err("copper-edit bank record size/type refused".into());
    }
    Ok(Some(serde_json::from_slice(&fs::read(path)?)?))
}

/// Exclusive durable write; an existing record is never replaced.
fn create_new(path: &Path, value: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    if bytes.len() as u64 > RECORD_LIMIT {
        return Err("copper-edit bank record exceeds byte limit".into());
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Durable JSON write with exactly the bytes and steps of the service's shared
/// `write` (pretty JSON plus a newline into a new `.partial` sibling,
/// `sync_all`, then rename over the target), but serialized into memory first
/// and written with one call. The shared writer streams `to_writer_pretty`
/// straight into an unbuffered `File`, one small `WriteFile` per token: for
/// the Studio scene's 127 KB job that measured 0.21 s per file against 0.4 ms
/// to serialize (ANT-070 P5).
fn write(path: &Path, value: &Value) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    let temp = path.with_extension("partial");
    let mut file = fs::File::create_new(&temp)?;
    let written = (|| {
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)
    })();
    if let Err(error) = written {
        // The temporary file is ours (create_new succeeded): remove it so a
        // follow-up record (the failure record) can be written at this path.
        let _ = fs::remove_file(&temp);
        return Err(error.into());
    }
    Ok(())
}

/// Replace a small advisory file (progress) through a sibling temporary file.
fn replace(path: &Path, value: &Value) -> std::io::Result<()> {
    let temporary = path.with_extension(format!("partial-{}", std::process::id()));
    fs::write(&temporary, serde_json::to_vec(value)?)?;
    fs::rename(&temporary, path)
}

/// Physical memory currently available to new allocations, or 0 when the
/// platform query is unavailable (which admits nothing concurrent).
pub fn free_physical_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `status` is an initialized MEMORYSTATUSEX with the exact Win32
        // layout (nine fields, repr(C)) and its `dwLength` set to that size; the
        // pointer is valid and writable for the duration of this call only.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 { status.avail_phys } else { 0 }
    }
    #[cfg(not(windows))]
    {
        fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|text| {
                text.lines()
                    .find_map(|l| l.strip_prefix("MemAvailable:"))
                    .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
            })
            .map_or(0, |kib| kib * 1024)
    }
}

fn logical_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// Frequencies run at the same time only when the host has at least 16
/// logical CPUs and 9 GB of free physical memory per frequency; each then gets
/// cpus / count threads (at most 32). Otherwise one after another with up to
/// 32 threads each.
fn concurrency(count: usize, cpus: usize, free: u64) -> (bool, usize) {
    let concurrent = count > 1
        && cpus >= MIN_CPUS_PER_CONCURRENT_FREQUENCY * count
        && free >= MEMORY_PER_FREQUENCY * count as u64;
    let threads = if concurrent {
        (cpus / count).clamp(1, MAX_THREADS_PER_FREQUENCY)
    } else {
        cpus.clamp(1, MAX_THREADS_PER_FREQUENCY)
    };
    (concurrent, threads)
}

fn without(value: &Value, keys: &[&str]) -> Value {
    let mut value = value.clone();
    if let Some(object) = value.as_object_mut() {
        for key in keys {
            object.remove(*key);
        }
    }
    value
}

fn frequency_list(value: &Value) -> Option<Vec<f64>> {
    value
        .as_array()?
        .iter()
        .map(|v| v.as_f64().filter(|f| f.is_finite() && *f > 0.))
        .collect()
}

fn same_frequencies(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The immutable preparation record `bank.json` of one bank folder.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BankRecord {
    schema: String,
    bank_id: String,
    client_request_id: String,
    origin: String,
    scene: Value,
    solver: String,
    settings: Value,
    frequencies_hz: Vec<f64>,
    created_at: Value,
}

impl BankRecord {
    fn matches(&self, scene: &Value, solver: &str, settings: &Value, frequencies: &[f64]) -> bool {
        self.solver == solver
            && same_frequencies(&self.frequencies_hz, frequencies)
            && same_data(
                &without(&self.scene, &SCENE_IGNORED),
                &without(scene, &SCENE_IGNORED),
            )
            && same_data(
                &without(&self.settings, &SETTINGS_IGNORED),
                &without(settings, &SETTINGS_IGNORED),
            )
    }
}

/// Durable idempotency record of one prepare or evaluate request.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestRecord {
    schema: String,
    kind: String,
    client_request_id: String,
    origin: String,
    /// Empty for a source host, otherwise one validated installed session name.
    session: String,
    bank_id: String,
    job_id: Option<String>,
    request: Value,
}

/// Bank and request directories at the runtime's archive base (the family
/// store's rule: the installed session archive, else the jobs root).
struct Store {
    base: PathBuf,
    current: PathBuf,
    session: String,
}

impl Store {
    fn new(current: &Path, archive: Option<&Path>) -> Result<Self> {
        safe(current)?;
        let current = fs::canonicalize(current)?;
        let (base, session) = if let Some(archive) = archive {
            safe(archive)?;
            let base = fs::canonicalize(archive)?;
            let parts: Vec<_> = current
                .strip_prefix(&base)
                .map_err(|_| "copper-edit bank owner is outside the installed session archive")?
                .iter()
                .collect();
            let session = parts.first().and_then(|v| v.to_str()).unwrap_or("");
            if parts.len() != 2
                || parts[1] != "jobs"
                || !session.strip_prefix("session-").is_some_and(key)
            {
                return Err("copper-edit bank archive requires session-<32hex>/jobs ownership".into());
            }
            (base, session.to_string())
        } else {
            (current.clone(), String::new())
        };
        Ok(Self {
            base,
            current,
            session,
        })
    }
    fn banks(&self) -> PathBuf {
        self.base.join("copper-edit-banks")
    }
    fn requests(&self) -> PathBuf {
        self.base.join("copper-edit-bank-requests")
    }
    fn bank_folder(&self, bank_id: &str) -> Result<PathBuf> {
        if !key(bank_id) {
            return Err("bank_id must be 32 lowercase hexadecimal characters".into());
        }
        Ok(self.banks().join(bank_id))
    }
    fn record_path(&self, client_request_id: &str) -> Result<PathBuf> {
        if !key(client_request_id) {
            return Err("client_request_id must be 32 lowercase hexadecimal characters".into());
        }
        Ok(self.requests().join(format!("{client_request_id}.json")))
    }
    /// A record that exists but cannot be read is a refusing tombstone.
    fn record(&self, client_request_id: &str) -> Result<Option<RequestRecord>> {
        let path = self.record_path(client_request_id)?;
        if !self.requests().exists() {
            return Ok(None);
        }
        safe(&self.requests())?;
        let record: Option<RequestRecord> = read_json(&path).map_err(|_| {
            "client_request_id has an unreadable reservation; it is not reused or replaced"
        })?;
        if let Some(r) = &record
            && (r.schema != RECORD_SCHEMA
                || r.client_request_id != client_request_id
                || !key(&r.bank_id)
                || r.job_id.as_deref().is_some_and(|j| !key(j))
                || r.session.is_empty() != self.session.is_empty())
            {
                return Err("copper-edit bank reservation identity differs".into());
            }
        Ok(record)
    }
    fn reserve(&self, record: &RequestRecord) -> Result<()> {
        if record.origin.is_empty()
            || record.origin.len() > 2048
            || record.origin.chars().any(char::is_control)
        {
            return Err("copper-edit bank reservation owner refused".into());
        }
        fs::create_dir_all(self.requests())?;
        safe(&self.requests())?;
        // An interrupted write stays a refusing tombstone.
        create_new(&self.record_path(&record.client_request_id)?, record)
    }
    fn bank(&self, bank_id: &str) -> Result<Option<BankRecord>> {
        let folder = self.bank_folder(bank_id)?;
        let record: Option<BankRecord> = read_json(&folder.join("bank.json"))?;
        if let Some(r) = &record
            && (r.schema != BANK_SCHEMA || r.bank_id != bank_id) {
                return Err("copper-edit bank record identity differs".into());
            }
        Ok(record)
    }
    /// Bank ids of every bank folder; other names are ignored. The count is
    /// kept at [`MAX_BANK_FOLDERS`] by eviction at prepare time, never by
    /// refusing lookup or evaluate.
    fn bank_ids(&self) -> Result<Vec<String>> {
        let root = self.banks();
        if !root.exists() {
            return Ok(Vec::new());
        }
        safe(&root)?;
        let mut ids = Vec::new();
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            if let Some(name) = entry.file_name().to_str().filter(|n| key(n)) {
                ids.push(name.to_string());
            }
        }
        ids.sort();
        Ok(ids)
    }
    fn job_root(&self, record: &RequestRecord) -> Result<PathBuf> {
        let path = if record.session.is_empty() {
            self.base.clone()
        } else {
            if !record.session.strip_prefix("session-").is_some_and(key) {
                return Err("invalid copper-edit bank session".into());
            }
            self.base.join(&record.session).join("jobs")
        };
        safe(&path)?;
        let path = fs::canonicalize(path)?;
        if !path.starts_with(&self.base) {
            return Err("copper-edit bank owner escaped its archive".into());
        }
        Ok(path)
    }
}

/// How the preparation child is launched (the host executable in production).
pub(super) struct Launch {
    executable: PathBuf,
    args: Vec<String>,
    environment: BTreeMap<String, String>,
}

fn host_launch(request: &Path) -> Result<Launch> {
    Ok(Launch {
        executable: std::env::current_exe()?,
        args: vec![PREPARE_COMMAND.into(), request.display().to_string()],
        environment: BTreeMap::new(),
    })
}

struct Preparation {
    bank_id: String,
    folder: PathBuf,
    stage: PreparationStage,
    started: Instant,
    started_ms: u64,
}

enum PreparationStage {
    Building(crate::OwnedWorker),
    Loading { output: Value, observed: Value },
}

enum Command {
    /// Load a ready bank into the resident set outside any job.
    Load {
        bank_id: String,
        folder: PathBuf,
        scene: Value,
        settings: Value,
        frequencies: Vec<f64>,
    },
    Evaluate {
        job_id: String,
        bank_id: String,
        folder: PathBuf,
        scene: Value,
        settings: Value,
        frequencies: Vec<f64>,
        tiles: Vec<String>,
    },
}

struct Row {
    frequency_hz: f64,
    voltage: [f64; 2],
    constraints: usize,
    backward_error: f64,
    cancellation: f64,
}

struct Refusal {
    code: String,
    message: String,
    frequency_hz: Option<f64>,
    diagnostics: Value,
}

impl Refusal {
    fn from_error(e: &EditError, frequency_hz: Option<f64>, diagnostics: Value) -> Self {
        Self {
            code: e.refusal.map_or("bank_error", |r| r.code()).into(),
            message: e.message.clone(),
            frequency_hz,
            diagnostics,
        }
    }
}

enum Event {
    Evaluated(Evaluation),
    Loaded {
        bank_id: String,
        folder: PathBuf,
        outcome: std::result::Result<(), Refusal>,
    },
}

struct Evaluation {
    job_id: String,
    started_ms: u64,
    completed_ms: u64,
    load_seconds: f64,
    evaluation_seconds: f64,
    lu_threads: usize,
    outcome: std::result::Result<Vec<Row>, Refusal>,
}

struct Evaluator {
    tx: Option<mpsc::Sender<Command>>,
    rx: mpsc::Receiver<Event>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Bank ids currently resident on the evaluator thread (oldest first).
    resident: std::sync::Arc<Mutex<Vec<String>>>,
}

fn load_bank(
    folder: &Path,
    scene: &Value,
    settings: &Value,
    frequencies: &[f64],
    lu_threads: usize,
) -> std::result::Result<Vec<SceneBank>, Refusal> {
    let mut banks = Vec::with_capacity(frequencies.len());
    for (index, &f) in frequencies.iter().enumerate() {
        let compiled = toggle::compile_scene(scene, settings)
            .map_err(|e| Refusal::from_error(&e, Some(f), Value::Null))?;
        let mut bank =
            SceneBank::load_checked(&folder.join(format!("f-{index}.npz")), compiled, f)
                .map_err(|e| Refusal::from_error(&e, Some(f), Value::Null))?;
        bank.bank.lu_threads = lu_threads;
        banks.push(bank);
    }
    Ok(banks)
}

fn evaluate(banks: &[SceneBank], tiles: &[String]) -> std::result::Result<Vec<Row>, Refusal> {
    let refs: Vec<&str> = tiles.iter().map(String::as_str).collect();
    let mut rows = Vec::with_capacity(banks.len());
    for bank in banks {
        let f = bank.bank.frequency_hz;
        let elements = bank.compiled.lowered.elements();
        if let Some(t) = tiles.iter().find(|t| !elements.contains_key(*t)) {
            return Err(Refusal {
                code: "unknown_tile".into(),
                message: format!("unknown design tile {t:?}"),
                frequency_hz: Some(f),
                diagnostics: Value::Null,
            });
        }
        toggle::check_candidate(&bank.compiled.lowered, tiles)
            .map_err(|e| Refusal::from_error(&e, Some(f), Value::Null))?;
        let (result, diagnostics) = bank.bank.evaluate(&refs);
        let diagnostics_json = diagnostics.map_or(Value::Null, |d| d.to_json());
        let voltage = result.map_err(|e| Refusal::from_error(&e, Some(f), diagnostics_json))?;
        let d = diagnostics.ok_or_else(|| Refusal {
            code: "bank_error".into(),
            message: "an accepted candidate has no diagnostics".into(),
            frequency_hz: Some(f),
            diagnostics: Value::Null,
        })?;
        rows.push(Row {
            frequency_hz: f,
            voltage: [voltage.re, voltage.im],
            constraints: d.constraints,
            backward_error: d.backward_error,
            cancellation: d.cancellation,
        });
    }
    Ok(rows)
}

impl Evaluator {
    fn start() -> Result<Self> {
        let (tx, commands) = mpsc::channel::<Command>();
        let (events, rx) = mpsc::channel::<Event>();
        let lu_threads = logical_cpus().clamp(1, MAX_LU_THREADS);
        let shared = std::sync::Arc::new(Mutex::new(Vec::<String>::new()));
        let published = shared.clone();
        let thread = std::thread::Builder::new()
            .name("copper-edit-bank-evaluator".into())
            .spawn(move || {
                // Resident banks (about 16 MB per frequency for the Studio
                // scene), loaded by `Load` when a bank becomes ready or by the
                // first evaluation, and kept until the host closes.
                let mut resident: Vec<(String, Vec<SceneBank>)> = Vec::new();
                let ensure = |resident: &mut Vec<(String, Vec<SceneBank>)>,
                              bank_id: &str,
                              folder: &Path,
                              scene: &Value,
                              settings: &Value,
                              frequencies: &[f64]|
                 -> std::result::Result<(), Refusal> {
                    if resident.iter().any(|(id, _)| id == bank_id) {
                        return Ok(());
                    }
                    let banks = load_bank(folder, scene, settings, frequencies, lu_threads)?;
                    if resident.len() >= MAX_RESIDENT_BANKS {
                        resident.remove(0);
                    }
                    resident.push((bank_id.to_string(), banks));
                    if let Ok(mut ids) = published.lock() {
                        *ids = resident.iter().map(|(id, _)| id.clone()).collect();
                    }
                    Ok(())
                };
                while let Ok(command) = commands.recv() {
                    let (job_id, bank_id, folder, scene, settings, frequencies, tiles) = match command {
                        Command::Load {
                            bank_id,
                            folder,
                            scene,
                            settings,
                            frequencies,
                        } => {
                            let outcome =
                                ensure(&mut resident, &bank_id, &folder, &scene, &settings, &frequencies);
                            if events
                                .send(Event::Loaded {
                                    bank_id,
                                    folder,
                                    outcome,
                                })
                                .is_err()
                            {
                                break;
                            }
                            continue;
                        }
                        Command::Evaluate {
                            job_id,
                            bank_id,
                            folder,
                            scene,
                            settings,
                            frequencies,
                            tiles,
                        } => (job_id, bank_id, folder, scene, settings, frequencies, tiles),
                    };
                    let started_ms = now_ms();
                    let loading = Instant::now();
                    let outcome =
                        ensure(&mut resident, &bank_id, &folder, &scene, &settings, &frequencies);
                    let load_seconds = loading.elapsed().as_secs_f64();
                    let evaluating = Instant::now();
                    let outcome = outcome.and_then(|()| {
                        let (_, banks) = resident
                            .iter()
                            .find(|(id, _)| *id == bank_id)
                            .expect("a loaded bank is resident");
                        evaluate(banks, &tiles)
                    });
                    let event = Event::Evaluated(Evaluation {
                        job_id,
                        started_ms,
                        completed_ms: now_ms(),
                        load_seconds,
                        evaluation_seconds: evaluating.elapsed().as_secs_f64(),
                        lu_threads,
                        outcome,
                    });
                    if events.send(event).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            rx,
            thread: Some(thread),
            resident: shared,
        })
    }
    /// Stop accepting work and join the thread (it finishes its current
    /// evaluation first); returns whether the join was observed.
    fn close(&mut self) -> bool {
        self.tx = None;
        self.thread.take().is_none_or(|t| t.join().is_ok())
    }
}

struct Pending {
    job_id: String,
    bank_id: String,
    folder: PathBuf,
    accepted: Instant,
    accepted_ms: u64,
}

/// Host-side owner of preparations, resident banks and bank evaluations.
pub(super) struct Service {
    launch: fn(&Path) -> Result<Launch>,
    preparation: Option<Preparation>,
    evaluator: Option<Evaluator>,
    pending: Option<Pending>,
    /// Admission verdicts of recent requests (scene without its ignored keys
    /// plus the full settings -> refused tiles or a fixed unsupported code),
    /// so lookup polls do not recompile.
    verdicts: Vec<(String, std::result::Result<Vec<String>, String>)>,
    /// Parsed `bank.json` records by bank id (immutable once written).
    records: BTreeMap<String, BankRecord>,
    /// Loads queued on the evaluator whose response the host has yet to process.
    load_requested: Vec<String>,
    /// The last contained service error (the serve loop never stops on one).
    last_error: Option<String>,
}

impl Default for Service {
    fn default() -> Self {
        Self::new()
    }
}

impl Service {
    pub(super) fn new() -> Self {
        Self {
            launch: host_launch,
            preparation: None,
            evaluator: None,
            pending: None,
            verdicts: Vec::new(),
            records: BTreeMap::new(),
            load_requested: Vec::new(),
            last_error: None,
        }
    }
    /// The preparation child or its initial evaluator load is in progress.
    pub(super) fn preparing(&self) -> bool {
        self.preparation.is_some()
    }
    /// The bank is resident on the evaluator thread (its next job pays no load).
    fn resident(&self, bank_id: &str) -> bool {
        self.evaluator
            .as_ref()
            .and_then(|e| e.resident.lock().ok().map(|ids| ids.iter().any(|i| i == bank_id)))
            .unwrap_or(false)
    }
    fn evaluator(&mut self) -> Result<&Evaluator> {
        if self.evaluator.is_none() {
            self.evaluator = Some(Evaluator::start()?);
            self.load_requested.clear();
        }
        Ok(self.evaluator.as_ref().expect("evaluator started"))
    }
    /// Queue one background load and coalesce requests until it answers.
    fn request_load(&mut self, record: &BankRecord, folder: PathBuf) -> Result<()> {
        if self.load_requested.contains(&record.bank_id) {
            return Ok(());
        }
        self.evaluator()?.tx.as_ref().ok_or("bank evaluator closed")?
            .send(Command::Load {
                bank_id: record.bank_id.clone(),
                folder,
                scene: record.scene.clone(),
                settings: record.settings.clone(),
                frequencies: record.frequencies_hz.clone(),
            })
            .map_err(|_| "bank evaluator stopped")?;
        self.load_requested.push(record.bank_id.clone());
        Ok(())
    }
    fn verdict(
        &mut self,
        scene: &Value,
        settings: &Value,
    ) -> std::result::Result<Vec<String>, String> {
        // The full settings: the scene planner's acceptance depends on the
        // time-window and resource keys even though matching ignores them.
        let text = metaclaw_harp::copper_edit::persist::py_dumps(
            &json!({"scene":without(scene,&SCENE_IGNORED),"settings":settings}),
        );
        if let Some((_, v)) = self.verdicts.iter().find(|(t, _)| *t == text) {
            return v.clone();
        }
        let v = toggle::compile_scene(scene, settings)
            .map(|c| c.refused_tiles.into_iter().map(|(t, _)| t).collect())
            .map_err(|e| e.refusal.map_or("scene_rejected", |r| r.code()).to_string());
        if self.verdicts.len() >= 8 {
            let _evicted = self.verdicts.remove(0);
        }
        self.verdicts.push((text, v.clone()));
        v
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        // Fallback only: shutdown closes and records the preparation itself.
        if let Some(Preparation { stage: PreparationStage::Building(mut worker), .. }) = self.preparation.take() {
            let _ = worker.terminate_leaf_and_wait();
        }
        if let Some(e) = self.evaluator.as_mut() {
            e.tx = None;
        }
    }
}

fn exact_keys(input: &Value, required: &[&str], optional: &[&str]) -> Result<()> {
    let object = input
        .as_object()
        .ok_or("copper-edit bank request body must be an object")?;
    if !required.iter().all(|k| object.contains_key(*k))
        || object
            .keys()
            .any(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
    {
        return Err(format!(
            "copper-edit bank request accepts exactly {}{}",
            required.join(", "),
            if optional.is_empty() {
                String::new()
            } else {
                format!(" and optionally {}", optional.join(", "))
            }
        )
        .into());
    }
    Ok(())
}

fn state_reply(state: &str) -> Value {
    json!({"schema":STATE_SCHEMA,"protocol":PROTOCOL,"state":state})
}

/// A fixed `unsupported` code of the request, or the refused tiles of an
/// admitted one. Malformed requests are errors, not `unsupported`.
fn static_admission(
    service: &mut Service,
    scene: &Value,
    solver: &Value,
    settings: &Value,
    frequencies: &[f64],
) -> Result<std::result::Result<Vec<String>, &'static str>> {
    metaclaw_studio::model::validate_scene(scene)?;
    if !settings.is_object() {
        return Err("settings must be an object".into());
    }
    if solver != "harp_v1" {
        return Ok(Err("solver"));
    }
    if frequencies.is_empty() || frequencies.len() > MAX_FREQUENCIES {
        return Ok(Err("frequency_count"));
    }
    let declared = frequency_list(&scene["frequencies_hz"]).unwrap_or_default();
    for (i, f) in frequencies.iter().enumerate() {
        if frequencies[..i].iter().any(|g| g.to_bits() == f.to_bits()) {
            return Ok(Err("frequency_duplicate"));
        }
        if !declared.iter().any(|g| g.to_bits() == f.to_bits()) {
            return Ok(Err("frequency_not_declared"));
        }
    }
    // Evaluate always uses the scene's own list, so a bank for a subset or a
    // reordering could never be evaluated: refuse it before any preparation.
    if !same_frequencies(frequencies, &declared) {
        return Ok(Err("frequency_list_differs"));
    }
    Ok(match service.verdict(scene, settings) {
        Ok(refused) => Ok(refused),
        Err(code) => Err(match code.as_str() {
            "thin_conductor_edges" => "thin_conductor_edges",
            "finite_conductor" => "finite_conductor",
            "power_outputs" => "power_outputs",
            "field_observer" => "field_observer",
            "port_representation" => "port_representation",
            "zero_design_conductors" => "zero_design_conductors",
            "zero_free_design_edges" => "zero_free_design_edges",
            "frequency_not_declared" => "frequency_not_declared",
            _ => "scene_rejected",
        }),
    })
}

impl State {
    /// [`State::save`] of a bank job through the buffered [`write`].
    fn save_bank_job(&self, id: &str) -> Result<()> {
        write(&self.root.join(format!("{id}.json")), &self.jobs[id])
    }

    /// A bank evaluation accepted less than [`FAST_TICK_WINDOW`] ago is
    /// waiting for its answer; the serve loop then polls every millisecond so
    /// publication does not wait for an idle HTTP tick. An older outstanding
    /// job (a slow or stalled evaluator) falls back to the normal tick.
    pub(super) fn copper_bank_waiting(&self) -> bool {
        self.copper_bank
            .pending
            .as_ref()
            .is_some_and(|p| p.accepted.elapsed() < FAST_TICK_WINDOW)
    }

    fn copper_store(&self) -> Result<Store> {
        Store::new(&self.root, self.archive_root.as_deref())
    }

    /// The stored state of one bank folder, as lookup reports it.
    fn bank_state(&self, store: &Store, record: &BankRecord) -> Value {
        let folder = match store.bank_folder(&record.bank_id) {
            Ok(folder) => folder,
            Err(_) => return state_reply("failed"),
        };
        let mut reply = state_reply("failed");
        reply["bank_id"] = json!(record.bank_id);
        reply["frequencies_hz"] = json!(record.frequencies_hz);
        // A completed bank the evaluator could not load (stale operator
        // revision, unreadable file): failed, and the next prepare rebuilds it.
        if let Ok(Some(invalid)) = read_json::<Value>(&folder.join("INVALID.json")) {
            reply["reason"] = invalid["code"].clone();
            reply["failure"] = invalid;
            return reply;
        }
        if let Ok(Some(complete)) = read_json::<Value>(&folder.join("COMPLETE.json")) {
            if complete["schema"] == COMPLETE_SCHEMA
                && complete["bank_id"] == record.bank_id
                && complete["complete"] == true
                && (0..record.frequencies_hz.len())
                    .all(|i| folder.join(format!("f-{i}.npz")).is_file())
            {
                // Check the preparing child's revision before advertising the
                // bank or queuing a load. Release AA lacks this field.
                if complete["output"]["operator_revision"] != toggle::OPERATOR_REVISION {
                    reply["reason"] = json!("operator_revision_mismatch");
                    return reply;
                }
                reply["state"] = json!("ready");
                reply["preparation_seconds"] = complete["preparation_seconds"].clone();
                reply["refused_tiles"] = complete["refused_tiles"].clone();
                reply["prepared_at"] = complete["completed_at"].clone();
                reply["loaded"] = json!(self.copper_bank.resident(&record.bank_id));
                return reply;
            }
            reply["reason"] = json!("complete_record_invalid");
            return reply;
        }
        if let Ok(Some(failed)) = read_json::<Value>(&folder.join("FAILED.json")) {
            reply["reason"] = failed["reason"].clone();
            reply["failure"] = failed;
            return reply;
        }
        if let Some(p) = self.copper_bank.preparation.as_ref().filter(|p| p.bank_id == record.bank_id)
        {
            reply["state"] = json!("preparing");
            if matches!(p.stage, PreparationStage::Loading { .. }) {
                reply["loaded"] = json!(false);
                reply["progress"] = json!({"phase":"loading"});
                return reply;
            }
            let progress = read_json::<Value>(&folder.join("progress.json"))
                .ok()
                .flatten()
                .filter(|p| p["schema"] == PROGRESS_SCHEMA);
            reply["progress"] = match progress {
                Some(p) => {
                    let rows = p["frequencies"].as_array().cloned().unwrap_or_default();
                    let current = rows
                        .iter()
                        .find(|r| r["phase"] != "complete")
                        .or(rows.last())
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    json!({"phase":current["phase"],"done":current["done"],"total":current["total"],
                        "frequency_hz":current["frequency_hz"],"frequencies":rows,
                        "concurrent":p["concurrent"],"threads_per_frequency":p["threads_per_frequency"]})
                }
                None => json!({"phase":"starting","done":0,"total":null,"frequency_hz":null,"frequencies":[]}),
            };
            return reply;
        }
        // No completion, no failure record and no live owner: an interrupted
        // or crashed preparation. A new prepare replaces this tombstone.
        reply["reason"] = json!("incomplete");
        reply
    }

    /// The best matching bank of this origin: ready, then preparing, then failed.
    fn matching_bank(
        &mut self,
        store: &Store,
        origin: &str,
        scene: &Value,
        solver: &str,
        settings: &Value,
        frequencies: &[f64],
    ) -> Result<Option<(BankRecord, Value)>> {
        // Rank: ready, then preparing, then failed; ties go to the newest
        // folder, so lookup reports the latest attempt's failure reason.
        let mut best: Option<((u8, Option<SystemTime>), BankRecord, Value)> = None;
        let ids = store.bank_ids()?;
        // Records are immutable: parse each bank.json once per session.
        self.copper_bank.records.retain(|id, _| ids.contains(id));
        for bank_id in ids {
            let record = match self.copper_bank.records.get(&bank_id) {
                Some(record) => record.clone(),
                None => {
                    let Ok(Some(record)) = store.bank(&bank_id) else {
                        continue;
                    };
                    self.copper_bank.records.insert(bank_id.clone(), record.clone());
                    record
                }
            };
            if record.origin != origin || !record.matches(scene, solver, settings, frequencies) {
                continue;
            }
            let state = self.bank_state(store, &record);
            let rank = match state["state"].as_str() {
                Some("ready") => 3,
                Some("preparing") => 2,
                _ => 1,
            };
            let modified = store
                .bank_folder(&record.bank_id)
                .ok()
                .and_then(|f| fs::metadata(f).and_then(|m| m.modified()).ok());
            let rank = (rank, modified);
            if best.as_ref().is_none_or(|(r, _, _)| rank > *r) {
                best = Some((rank, record, state));
            }
        }
        Ok(best.map(|(_, r, s)| (r, s)))
    }

    /// Remove one bank folder (best effort: a folder that cannot be removed
    /// is renamed `retired-*`, else left for a later eviction).
    fn retire_folder(&mut self, store: &Store, bank_id: &str) {
        let Ok(folder) = store.bank_folder(bank_id) else {
            return;
        };
        if !folder.exists() || safe(&folder).is_err() {
            return;
        }
        self.copper_bank.records.remove(bank_id);
        if fs::remove_dir_all(&folder).is_err() && folder.exists() {
            let retired = store.banks().join(format!("retired-{bank_id}-{}", now_ms()));
            if fs::rename(&folder, &retired).is_err() {
                self.copper_bank.last_error =
                    Some(format!("bank folder {bank_id} could not be removed; a later eviction retries"));
            }
        }
    }

    /// Keep at most [`MAX_BANK_FOLDERS`] - 1 bank folders before a new one is
    /// created: remove leftovers (`partial-*`, `retired-*`), then folders
    /// without a readable record, then failed ones, then the oldest ready
    /// ones. The running preparation and the bank of a pending evaluation are
    /// never evicted.
    fn evict_banks(&mut self, store: &Store) {
        let root = store.banks();
        if let Ok(entries) = fs::read_dir(&root) {
            for entry in entries.flatten() {
                let leftover = entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("partial-") || n.starts_with("retired-"));
                if leftover && safe(&entry.path()).is_ok() {
                    let _ = fs::remove_dir_all(entry.path());
                }
            }
        }
        let Ok(ids) = store.bank_ids() else {
            return;
        };
        if ids.len() < MAX_BANK_FOLDERS {
            return;
        }
        let active = self.copper_bank.preparation.as_ref().map(|p| p.bank_id.clone());
        let pending = self.copper_bank.pending.as_ref().map(|p| p.bank_id.clone());
        let mut candidates = Vec::new();
        for bank_id in &ids {
            if active.as_ref() == Some(bank_id) || pending.as_ref() == Some(bank_id) {
                continue;
            }
            let modified = fs::metadata(root.join(bank_id)).and_then(|m| m.modified()).ok();
            let rank = match store.bank(bank_id) {
                Ok(Some(record)) => match self.bank_state(store, &record)["state"].as_str() {
                    Some("ready") => 2,
                    _ => 1,
                },
                _ => 0,
            };
            candidates.push((rank, modified, bank_id.clone()));
        }
        candidates.sort();
        let excess = ids.len() + 1 - MAX_BANK_FOLDERS;
        for (_, _, bank_id) in candidates.into_iter().take(excess) {
            self.retire_folder(store, &bank_id);
        }
    }

    pub(super) fn copper_bank_api(
        &mut self,
        path: &str,
        post: bool,
        input: Value,
        origin: &str,
    ) -> Result<Value> {
        if path == PREFIX && !post {
            let store = self.copper_store();
            let available = self.general_scene() && store.is_ok();
            let mut reply = json!({"schema":"metaclaw.copper-edit-bank-service/1","protocol":PROTOCOL,
                "available":available,
                "routes":{"lookup":format!("{PREFIX}/lookup"),"prepare":format!("{PREFIX}/prepare"),
                    "cancel":format!("{PREFIX}/prepare/cancel"),"evaluate":format!("{PREFIX}/evaluate"),
                    "job":"/api/antenna/live/workspace/jobs/{id}"},
                "max_frequencies":MAX_FREQUENCIES,
                "execution":{"implementation":verifier::ACTUAL_MODE,"device":"cpu","precision":"FP64",
                    "fresh_solve_performed":false,"accuracy_qualified":false},
                "accuracy_scope":verifier::SCOPE,
                "preparation_active":self.copper_bank.preparing(),
                "last_error":self.copper_bank.last_error});
            if !available {
                reply["reason"] = json!(
                    "Copper-edit banks need the general scene profile and durable workspace storage"
                );
            }
            return Ok(reply);
        }
        if !post {
            return Err("unsupported copper-edit bank route or method".into());
        }
        if !self.general_scene() {
            return Err("copper-edit banks need the general scene profile".into());
        }
        let store = self.copper_store()?;
        match path.strip_prefix(PREFIX) {
            Some("/lookup") => self.copper_bank_lookup(&store, input, origin),
            Some("/prepare") => self.copper_bank_prepare(&store, input, origin),
            Some("/prepare/cancel") => self.copper_bank_cancel(&store, input, origin),
            Some("/evaluate") => self.copper_bank_evaluate(&store, input, origin),
            _ => Err("unsupported copper-edit bank route".into()),
        }
    }

    fn copper_bank_lookup(&mut self, store: &Store, input: Value, origin: &str) -> Result<Value> {
        exact_keys(&input, &["scene", "solver", "settings"], &["frequencies_hz"])?;
        let frequencies = match input.get("frequencies_hz") {
            Some(v) => frequency_list(v).ok_or("frequencies_hz must be finite positive numbers")?,
            None => frequency_list(&input["scene"]["frequencies_hz"]).unwrap_or_default(),
        };
        let admission = static_admission(
            &mut self.copper_bank,
            &input["scene"],
            &input["solver"],
            &input["settings"],
            &frequencies,
        )?;
        if let Err(code) = admission {
            let mut reply = state_reply("unsupported");
            reply["reason"] = json!(code);
            reply["frequencies_hz"] = json!(frequencies);
            return Ok(reply);
        }
        let solver = input["solver"].as_str().unwrap_or_default();
        Ok(
            match self.matching_bank(
                store,
                origin,
                &input["scene"],
                solver,
                &input["settings"],
                &frequencies,
            )? {
                Some((record, state)) => self.describe_bank(store, &record, state)?,
                None => {
                    let mut reply = state_reply("absent");
                    reply["frequencies_hz"] = json!(frequencies);
                    reply
                }
            },
        )
    }

    /// A previously completed bank can be cold after restart or cache eviction.
    /// Keep explicit evaluations on demand, but advertise readiness only when resident.
    fn describe_bank(&mut self, store: &Store, record: &BankRecord, mut state: Value) -> Result<Value> {
        if state["state"] == "ready" && state["loaded"] == false {
            self.copper_bank.request_load(record, store.bank_folder(&record.bank_id)?)?;
            state["state"] = json!("preparing");
            state["progress"] = json!({"phase":"loading"});
        }
        Ok(state)
    }

    fn copper_bank_prepare(&mut self, store: &Store, input: Value, origin: &str) -> Result<Value> {
        exact_keys(
            &input,
            &["client_request_id", "scene", "solver", "settings", "frequencies_hz"],
            &[],
        )?;
        let crid = input["client_request_id"]
            .as_str()
            .ok_or("client_request_id must be a string")?
            .to_string();
        let mut request = input.clone();
        request
            .as_object_mut()
            .ok_or("body")?
            .remove("client_request_id");
        // A transport replay owns no new work.
        if let Some(record) = store.record(&crid)? {
            if record.origin != origin || record.kind != "prepare" || !same_data(&record.request, &request)
            {
                return Err(
                    "client_request_id already belongs to a different copper-edit bank request or browser origin"
                        .into(),
                );
            }
            let mut reply = match store.bank(&record.bank_id)? {
                Some(bank) => {
                    let state = self.bank_state(store, &bank);
                    self.describe_bank(store, &bank, state)?
                }
                None => {
                    let mut r = state_reply("failed");
                    r["bank_id"] = json!(record.bank_id);
                    r["reason"] = json!("bank_removed");
                    r
                }
            };
            reply["client_request_id"] = json!(crid);
            reply["replayed"] = json!(true);
            return Ok(reply);
        }
        let frequencies = frequency_list(&input["frequencies_hz"])
            .ok_or("frequencies_hz must be finite positive numbers")?;
        let admission = static_admission(
            &mut self.copper_bank,
            &input["scene"],
            &input["solver"],
            &input["settings"],
            &frequencies,
        )?;
        if let Err(code) = admission {
            let mut reply = state_reply("unsupported");
            reply["reason"] = json!(code);
            reply["frequencies_hz"] = json!(frequencies);
            return Ok(reply);
        }
        let solver = input["solver"].as_str().unwrap_or_default().to_string();
        let existing = self.matching_bank(
            store,
            origin,
            &input["scene"],
            &solver,
            &input["settings"],
            &frequencies,
        )?;
        let record_for = |bank_id: &str| RequestRecord {
            schema: RECORD_SCHEMA.into(),
            kind: "prepare".into(),
            client_request_id: crid.clone(),
            origin: origin.into(),
            session: store.session.clone(),
            bank_id: bank_id.into(),
            job_id: None,
            request: request.clone(),
        };
        if let Some((bank, state)) = &existing
            && state["state"] != "failed"
        {
            store.reserve(&record_for(&bank.bank_id))?;
            let mut reply = self.describe_bank(store, bank, state.clone())?;
            reply["client_request_id"] = json!(crid);
            reply["replayed"] = json!(false);
            reply["reused"] = json!(true);
            return Ok(reply);
        }
        if self.copper_bank.preparing() {
            return Err("busy".into());
        }
        if free_physical_bytes() < MEMORY_PER_FREQUENCY {
            return Err("insufficient_memory".into());
        }
        if existing.is_some() {
            // Replace the failed folders of the same request whose child is
            // known to have exited (a FAILED or INVALID record). An
            // `incomplete` folder (owner unknown after a host crash) is left
            // in place for later eviction; the new folder supersedes it.
            for bank_id in store.bank_ids()? {
                let Some(record) = self.copper_bank.records.get(&bank_id).cloned() else {
                    continue;
                };
                if record.origin != origin
                    || !record.matches(&input["scene"], &solver, &input["settings"], &frequencies)
                {
                    continue;
                }
                let state = self.bank_state(store, &record);
                if state["state"] == "failed" && state["reason"] != "incomplete" {
                    self.retire_folder(store, &bank_id);
                }
            }
        }
        fs::create_dir_all(store.banks())?;
        safe(&store.banks())?;
        self.evict_banks(store);
        let bank_id = id()?;
        let folder = store.bank_folder(&bank_id)?;
        // Built under a temporary name and renamed once bank.json is durable,
        // so an interrupted creation never leaves a bank-named folder.
        let partial = store.banks().join(format!("partial-{bank_id}"));
        fs::create_dir(&partial)?;
        let record = BankRecord {
            schema: BANK_SCHEMA.into(),
            bank_id: bank_id.clone(),
            client_request_id: crid.clone(),
            origin: origin.into(),
            scene: input["scene"].clone(),
            solver,
            settings: input["settings"].clone(),
            frequencies_hz: frequencies,
            created_at: iso(now_ms()),
        };
        create_new(&partial.join("bank.json"), &record)?;
        fs::rename(&partial, &folder)?;
        let bank_json = folder.join("bank.json");
        self.copper_bank.records.insert(bank_id.clone(), record.clone());
        store.reserve(&record_for(&bank_id))?;
        let mut launch = (self.copper_bank.launch)(&bank_json)?;
        launch
            .environment
            .insert(PARENT_ENV.into(), std::process::id().to_string());
        let spec = crate::WorkerSpec {
            schema: "metaclaw.worker.request/1".into(),
            owner: metaclaw_contracts::OwnerIdentity {
                case_id: "copper-edit-bank".into(),
                run_id: bank_id.clone(),
                source_id: "metaclaw-runtime/copper_edit_bank".into(),
                output_scope_id: "copper-edit-banks".into(),
            },
            execution_kind: metaclaw_contracts::ExecutionKind::FreshSolve,
            executable: launch.executable,
            args: launch.args,
            working_directory: folder.clone(),
            run_directory: folder.join("prepare-run"),
            environment: launch.environment,
            output: crate::JsonOutputPolicy {
                relative_path: "output.json".into(),
                pointer: "/complete".into(),
                expected: json!(true),
            },
            leaf_worker: true,
            cooperative_cancellation: false,
        };
        let started = Instant::now();
        let started_ms = now_ms();
        match crate::OwnedWorker::spawn(spec) {
            Ok(worker) => {
                self.copper_bank.preparation = Some(Preparation {
                    bank_id: bank_id.clone(),
                    folder,
                    stage: PreparationStage::Building(worker),
                    started,
                    started_ms,
                });
            }
            Err(error) => {
                create_new(
                    &folder.join("FAILED.json"),
                    &json!({"schema":FAILED_SCHEMA,"bank_id":bank_id,"reason":"launch","message":error.message,
                        "failed_at":iso(now_ms())}),
                )?;
            }
        }
        let mut reply = self.bank_state(store, &record);
        reply["client_request_id"] = json!(crid);
        reply["replayed"] = json!(false);
        reply["started_at"] = iso(started_ms);
        Ok(reply)
    }

    fn copper_bank_cancel(&mut self, store: &Store, input: Value, origin: &str) -> Result<Value> {
        exact_keys(&input, &["bank_id"], &[])?;
        let bank_id = input["bank_id"].as_str().ok_or("bank_id must be a string")?;
        let record = store
            .bank(bank_id)?
            .filter(|r| r.origin == origin)
            .ok_or("bank is absent or belongs to another browser origin")?;
        if !self
            .copper_bank
            .preparation
            .as_ref()
            .is_some_and(|p| p.bank_id == bank_id)
        {
            return Err("no active preparation for this bank".into());
        }
        let receipt = self.stop_preparation("cancelled")?;
        let mut reply = self.bank_state(store, &record);
        reply["cancel"] = receipt;
        Ok(reply)
    }

    /// Kill the running preparation child, wait for it and write the failure
    /// record with the observed exit.
    fn stop_preparation(&mut self, reason: &str) -> Result<Value> {
        let Some(preparation) = self.copper_bank.preparation.take() else {
            return Ok(Value::Null);
        };
        let observed = match preparation.stage {
            PreparationStage::Building(mut worker) => match worker.terminate_leaf_and_wait() {
                Ok(r) => json!({"exit_code":r.exit_code,"worker_reaped":r.cleanup.worker_reaped,
                    "forced_root_termination":r.cleanup.forced_root_termination,"pid":r.process.pid}),
                Err(e) => json!({"exit_code":null,"worker_reaped":false,"error":e.message}),
            },
            PreparationStage::Loading { observed, .. } => observed,
        };
        let failed = json!({"schema":FAILED_SCHEMA,"bank_id":preparation.bank_id,"reason":reason,
            "observed":observed,"preparation_seconds":preparation.started.elapsed().as_secs_f64(),
            "started_at":iso(preparation.started_ms),"failed_at":iso(now_ms())});
        let path = preparation.folder.join("FAILED.json");
        if !path.exists() {
            create_new(&path, &failed)?;
        }
        Ok(json!({"reason":reason,"observed":observed,
            "cleanup_verified":observed["worker_reaped"] == true}))
    }

    fn copper_bank_evaluate(&mut self, store: &Store, input: Value, origin: &str) -> Result<Value> {
        let accepted = Instant::now();
        let accepted_ms = now_ms();
        exact_keys(
            &input,
            &["client_request_id", "scene", "solver", "candidate", "settings"],
            &[],
        )?;
        let crid = input["client_request_id"]
            .as_str()
            .ok_or("client_request_id must be a string")?
            .to_string();
        let mut request = input.clone();
        request
            .as_object_mut()
            .ok_or("body")?
            .remove("client_request_id");
        if let Some(record) = store.record(&crid)? {
            if record.origin != origin || record.kind != "evaluate" || !same_data(&record.request, &request)
            {
                return Err(
                    "client_request_id already belongs to a different copper-edit bank request or browser origin"
                        .into(),
                );
            }
            let mut job = self.copper_bank_job_view(store, &record)?;
            job["replayed"] = json!(true);
            return Ok(job);
        }
        let scene = &request["scene"];
        metaclaw_studio::model::validate_scene(scene)?;
        metaclaw_studio::model::validate_candidate(scene, &request["candidate"])?;
        let frequencies = frequency_list(&scene["frequencies_hz"]).unwrap_or_default();
        if let Err(code) = static_admission(
            &mut self.copper_bank,
            scene,
            &request["solver"],
            &request["settings"],
            &frequencies,
        )? {
            let mut reply = state_reply("unsupported");
            reply["reason"] = json!(code);
            reply["evaluated"] = json!(false);
            return Ok(reply);
        }
        let solver = request["solver"].as_str().unwrap_or_default();
        let Some((bank, state)) =
            self.matching_bank(store, origin, scene, solver, &request["settings"], &frequencies)?
        else {
            let mut reply = state_reply("unsupported");
            reply["reason"] = json!("bank_absent");
            reply["evaluated"] = json!(false);
            return Ok(reply);
        };
        if state["state"] != "ready" {
            let mut reply = state;
            reply["reason"] = json!(format!(
                "bank_{}",
                reply["state"].as_str().unwrap_or("unavailable")
            ));
            reply["state"] = json!("unsupported");
            reply["evaluated"] = json!(false);
            return Ok(reply);
        }
        if self.active.is_some()
            || self.unknown
            || self.discovery_busy()
            || self.copper_bank.pending.is_some()
        {
            return Err("busy".into());
        }
        let folder = store.bank_folder(&bank.bank_id)?;
        let job_id = id()?;
        if self.jobs.contains_key(&job_id) || self.root.join(format!("{job_id}.json")).exists() {
            return Err("native job identity is already reserved".into());
        }
        store.reserve(&RequestRecord {
            schema: RECORD_SCHEMA.into(),
            kind: "evaluate".into(),
            client_request_id: crid.clone(),
            origin: origin.into(),
            session: store.session.clone(),
            bank_id: bank.bank_id.clone(),
            job_id: Some(job_id.clone()),
            request: request.clone(),
        })?;
        let tiles: Vec<String> = request["candidate"]["conductor_ids"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let job = json!({"id":job_id,"status":"queued","algorithm":"evaluate","scene":request["scene"],
            "solver":request["solver"],"settings":request["settings"],"requested_candidate":request["candidate"],
            "candidates":[],"best_candidate_id":null,"started_unix_ms":accepted_ms,
            "copper_edit_bank_id":bank.bank_id,"progress":{"phase":"queued"},"resources":{}});
        self.jobs.insert(job_id.clone(), job);
        self.save_bank_job(&job_id)?;
        if self.copper_bank.evaluator.is_none() {
            match Evaluator::start() {
                Ok(e) => {
                    self.copper_bank.evaluator = Some(e);
                    self.copper_bank.load_requested.clear();
                }
                Err(error) => {
                    self.publish_bank_failure(&job_id, "evaluator_unavailable", &error.to_string(), None, Value::Null)?;
                    let mut job = self.jobs[&job_id].clone();
                    job["client_request_id"] = json!(crid);
                    job["replayed"] = json!(false);
                    return Ok(job);
                }
            }
        }
        let sent = self
            .copper_bank
            .evaluator
            .as_ref()
            .and_then(|e| e.tx.as_ref())
            .ok_or("bank evaluator closed")
            .map_err(|e| e.to_string())
            .and_then(|tx| {
                tx.send(Command::Evaluate {
                    job_id: job_id.clone(),
                    bank_id: bank.bank_id.clone(),
                    folder: folder.clone(),
                    scene: bank.scene.clone(),
                    settings: bank.settings.clone(),
                    frequencies: bank.frequencies_hz.clone(),
                    tiles,
                })
                .map_err(|_| "bank evaluator stopped".to_string())
            });
        match sent {
            Ok(()) => {
                self.copper_bank.pending = Some(Pending {
                    job_id: job_id.clone(),
                    bank_id: bank.bank_id.clone(),
                    folder,
                    accepted,
                    accepted_ms,
                });
            }
            Err(message) => {
                self.publish_bank_failure(&job_id, "evaluator_unavailable", &message, None, Value::Null)?;
            }
        }
        let mut job = self.jobs[&job_id].clone();
        job["client_request_id"] = json!(crid);
        job["replayed"] = json!(false);
        Ok(job)
    }

    fn copper_bank_job_view(&self, store: &Store, record: &RequestRecord) -> Result<Value> {
        let job_id = record
            .job_id
            .as_deref()
            .ok_or("bank evaluation reservation has no job")?;
        let root = store.job_root(record)?;
        let current = root == store.current;
        let in_memory = if current {
            self.jobs.get(job_id).cloned()
        } else {
            None
        };
        let resident = in_memory.is_some();
        let mut job = match in_memory {
            Some(job) => job,
            None => read_json::<Value>(&root.join(format!("{job_id}.json")))?.ok_or(
                "reserved bank evaluation has unknown completion; it is not evaluated again",
            )?,
        };
        metaclaw_studio::model::validate_job(&job, Some(&record.request), Some(job_id))?;
        if job["status"] == "succeeded" && !resident {
            // A saved job of a prior session (installed archive or the same
            // source jobs root): served only after the bank verifier accepts
            // its retained output again.
            let output = root.join("outputs").join(job_id);
            let event: Value = read_json(&output.join("DELIVERY.json"))?
                .ok_or("saved bank result has no delivery record")?;
            let result = verifier::verify(&output, &job, &event)?;
            if job["candidates"][0]["result"] != result {
                return Err("saved bank job differs from its verified result".into());
            }
            crate::studio_history::attach_timing(&root, job_id, &mut job)?;
        } else if metaclaw_studio::model::job_active(&job)
            && !(current
                && self
                    .copper_bank
                    .pending
                    .as_ref()
                    .is_some_and(|p| p.job_id == job_id))
        {
            job["status"] = json!("interrupted");
            job["error"] = json!(
                "Prior session completion is unknown; the saved bank evaluation is not repeated"
            );
        }
        job["client_request_id"] = json!(record.client_request_id);
        Ok(job)
    }

    fn publish_bank_failure(
        &mut self,
        job_id: &str,
        code: &str,
        message: &str,
        frequency_hz: Option<f64>,
        diagnostics: Value,
    ) -> Result<()> {
        let job = self.jobs.get_mut(job_id).ok_or("bank job missing")?;
        job["status"] = json!("failed");
        job["progress"] = json!({"phase":"refused"});
        job["error"] = json!({"event":"failed","code":code,"reason":format!("Copper-edit bank refused the candidate ({code}): {message}"),
            "frequency_hz":frequency_hz,"diagnostics":diagnostics,"actual_mode":verifier::ACTUAL_MODE,
            "fresh_solve_performed":false,"substituted":false});
        self.save_bank_job(job_id)
    }

    /// Publish one finished evaluation onto its pending job. Errors are
    /// contained: the job is never left `queued` (it becomes failed with
    /// `publication_failed` unless its succeeded record is already durable),
    /// and a bank-level load refusal marks the bank folder invalid.
    fn publish_bank_event(&mut self, event: Evaluation) -> Result<()> {
        let Some(pending) = self
            .copper_bank
            .pending
            .take_if(|p| p.job_id == event.job_id)
        else {
            return Err("copper-edit bank result owner differs".into());
        };
        let id = event.job_id.clone();
        let invalid = event
            .outcome
            .as_ref()
            .err()
            .filter(|r| BANK_LEVEL_CODES.contains(&r.code.as_str()))
            .map(|r| (r.code.clone(), r.message.clone()));
        let outcome = self.publish_taken(&pending, event);
        if let Some((code, message)) = invalid {
            self.invalidate_bank(&pending.bank_id, &pending.folder, &code, &message);
        }
        if let Err(error) = &outcome {
            self.contain_publication(&id, &error.to_string());
        }
        outcome
    }

    /// A publication step failed after the owner was taken.
    fn contain_publication(&mut self, id: &str, message: &str) {
        self.copper_bank.last_error = Some(format!("bank job {id}: {message}"));
        let durable_success = read_json::<Value>(&self.root.join(format!("{id}.json")))
            .ok()
            .flatten()
            .is_some_and(|j| j["status"] == "succeeded");
        if durable_success {
            return;
        }
        if let Some(job) = self.jobs.get_mut(id) {
            job["candidates"] = json!([]);
            job["best_candidate_id"] = Value::Null;
        }
        if self
            .publish_bank_failure(id, "publication_failed", message, None, Value::Null)
            .is_err()
            && let Some(job) = self.jobs.get_mut(id)
        {
            // Not durable either; the in-memory job still never claims success.
            job["status"] = json!("failed");
        }
    }

    /// Mark a completed bank folder unusable (bank-level load refusal).
    fn invalidate_bank(&mut self, bank_id: &str, folder: &Path, code: &str, message: &str) {
        let path = folder.join("INVALID.json");
        if path.exists() {
            return;
        }
        let record = json!({"schema":INVALID_SCHEMA,"bank_id":bank_id,"code":code,"message":message,
            "invalidated_at":iso(now_ms())});
        if let Err(e) = create_new(&path, &record) {
            self.copper_bank.last_error = Some(format!("bank {bank_id} could not be marked invalid: {e}"));
        }
        self.copper_bank.load_requested.retain(|b| b != bank_id);
    }

    fn publish_taken(&mut self, pending: &Pending, event: Evaluation) -> Result<()> {
        let id = event.job_id.clone();
        let timing = json!({"accepted_at":iso(pending.accepted_ms),"started_at":iso(event.started_ms),
            "completed_at":iso(event.completed_ms),"load_seconds":event.load_seconds,
            "evaluation_seconds":event.evaluation_seconds,
            "accepted_to_completed_s":pending.accepted.elapsed().as_secs_f64()});
        self.jobs.get_mut(&id).ok_or("bank job missing")?["copper_edit_bank_timing"] = timing;
        match event.outcome {
            Err(refusal) => self.publish_bank_failure(
                &id,
                &refusal.code,
                &refusal.message,
                refusal.frequency_hz,
                refusal.diagnostics,
            )?,
            Ok(rows) => {
                let job = self.jobs[&id].clone();
                let mut s11 = Vec::new();
                let mut z = Vec::new();
                let mut voltages = Vec::new();
                let mut diagnostics = Vec::new();
                let tiles = job["requested_candidate"]["conductor_ids"]
                    .as_array()
                    .map_or(0, Vec::len);
                let mut non_finite = None;
                for row in &rows {
                    match verifier::rf_from_voltage(row.voltage) {
                        Some((s, impedance)) => {
                            s11.push(json!(s));
                            z.push(json!(impedance));
                        }
                        None => non_finite = Some(row.frequency_hz),
                    }
                    voltages.push(json!(row.voltage));
                    diagnostics.push(json!({"frequency_hz":row.frequency_hz,"constraints":row.constraints,
                        "backward_error":row.backward_error,"cancellation":row.cancellation,"tiles_on":tiles}));
                }
                if let Some(f) = non_finite {
                    self.publish_bank_failure(
                        &id,
                        "non_finite",
                        "S11 or impedance is not finite",
                        Some(f),
                        json!(diagnostics),
                    )?;
                } else {
                    let bank_id = job["copper_edit_bank_id"].clone();
                    let result = json!({"schema":verifier::SCHEMA,"status":"completed","native_run_id":id,
                        "scene_ref":{"id":job["scene"]["id"],"revision":job["scene"]["revision"]},
                        "candidate":job["requested_candidate"],"solver":job["solver"],
                        "frequencies_hz":job["scene"]["frequencies_hz"],"reference_ohm":50.,
                        "s11":s11,"impedance_ohm":z,"port_voltage":voltages,"diagnostics":diagnostics,
                        "fresh_solve_performed":false,"numerical_settings":job["settings"],
                        "copper_edit_bank_id":bank_id,
                        "resources":{"device":"cpu","precision":"FP64","lu_threads":event.lu_threads,
                            "bank_load_seconds":event.load_seconds,"evaluation_seconds":event.evaluation_seconds},
                        "evidence":{"execution":"completed","native_run_id":id,"actual_mode":verifier::ACTUAL_MODE,
                            "fresh_solve_performed":false,"accuracy_qualified":false,"radiation_calculated":false,
                            "copper_edit_bank_id":bank_id,"implementation":"Rust copper_edit PEC toggle bank (CPU FP64 harmonic)",
                            "scope":verifier::SCOPE}});
                    let output = self.root.join("outputs").join(&id);
                    fs::create_dir_all(self.root.join("outputs"))?;
                    fs::create_dir(&output)?;
                    write(
                        &output.join("case.json"),
                        &json!({"scene":job["scene"],"solver":job["solver"],"candidate":job["requested_candidate"],"settings":job["settings"]}),
                    )?;
                    write(&output.join("RESULT.json"), &result)?;
                    write(&output.join("DELIVERY.json"), &result)?;
                    let verified = verifier::verify(&output, &job, &result);
                    let j = self.jobs.get_mut(&id).ok_or("bank job missing")?;
                    match verified {
                        Ok(result) => {
                            j["status"] = json!("succeeded");
                            j["progress"] = json!({"phase":"completed"});
                            j["best_candidate_id"] = j["requested_candidate"]["id"].clone();
                            j["candidates"] = json!([{"candidate":j["requested_candidate"],"result":result,
                                "score":{"value":0.,"kind":"single_evaluation_no_optimization"}}]);
                            if let Err(e) = metaclaw_studio::model::validate_job(j, None, Some(&id)) {
                                let message = e.to_string();
                                j["candidates"] = json!([]);
                                j["best_candidate_id"] = Value::Null;
                                self.publish_bank_failure(&id, "publication_refused", &message, None, json!(diagnostics))?;
                            } else {
                                self.save_bank_job(&id)?;
                            }
                        }
                        Err(e) => {
                            let message = e.to_string();
                            self.publish_bank_failure(&id, "verification_refused", &message, None, json!(diagnostics))?;
                        }
                    }
                }
            }
        }
        let timing = json!({"accepted_to_verified_durable_s":pending.accepted.elapsed().as_secs_f64(),
            "endpoint":crate::studio_history::DURABLE_TIMING_ENDPOINT});
        write(&self.root.join(format!("{id}.timing.json")), &timing)?;
        let j = self.jobs.get_mut(&id).ok_or("bank job missing")?;
        j["application_timing"] = timing;
        j["copper_edit_bank_timing"]["verified_durable_at"] = iso(now_ms());
        Ok(())
    }

    fn finish_preparation(&mut self, receipt: crate::WorkerReceipt) -> Result<()> {
        let Some(mut preparation) = self.copper_bank.preparation.take() else {
            return Ok(());
        };
        let folder = &preparation.folder;
        let output: Option<Value> = read_json(&folder.join("prepare-run").join("output.json"))
            .ok()
            .flatten();
        let record = read_json::<BankRecord>(&folder.join("bank.json")).ok().flatten();
        let count = record.as_ref().map_or(0, |r| r.frequencies_hz.len());
        let files = count > 0 && (0..count).all(|i| folder.join(format!("f-{i}.npz")).is_file());
        let observed = json!({"exit_code":receipt.exit_code,"pid":receipt.process.pid,
            "worker_reaped":receipt.cleanup.worker_reaped,"output_policy_verified":receipt.output_policy_verified});
        if receipt.error.is_none()
            && receipt.output_policy_verified
            && files
            && output.as_ref().is_some_and(|o| {
                o["schema"] == OUTPUT_SCHEMA && o["complete"] == true
                    && o["operator_revision"] == toggle::OPERATOR_REVISION
            })
        {
            let record = record.ok_or("verified preparation lacks its bank record")?;
            let queued = self.copper_bank.request_load(&record, folder.clone());
            preparation.stage = PreparationStage::Loading { output: output.unwrap_or_default(), observed };
            self.copper_bank.preparation = Some(preparation);
            if let Err(error) = queued {
                self.stop_preparation("evaluator_unavailable")?;
                return Err(error);
            }
        } else {
            let error = output.as_ref().map(|o| o["error"].clone()).unwrap_or(Value::Null);
            create_new(
                &folder.join("FAILED.json"),
                &json!({"schema":FAILED_SCHEMA,"bank_id":preparation.bank_id,
                    "reason":error["code"].as_str().unwrap_or("worker_exit"),"error":error,
                    "observed":observed,"worker_error":receipt.error.map(|e|e.message),
                    "preparation_seconds":preparation.started.elapsed().as_secs_f64(),
                    "started_at":iso(preparation.started_ms),"failed_at":iso(now_ms())}),
            )?;
        }
        Ok(())
    }

    /// Publish the completion record on the serve loop only after the evaluator
    /// has admitted every frequency. The original preparation clock includes loading.
    fn finish_initial_load(&mut self, bank_id: &str) -> Result<()> {
        let Some(preparation) = self.copper_bank.preparation.take_if(|p|
            p.bank_id == bank_id && matches!(p.stage, PreparationStage::Loading { .. })
        ) else {
            return Ok(());
        };
        let PreparationStage::Loading { output, observed } = preparation.stage else { unreachable!() };
        create_new(
            &preparation.folder.join("COMPLETE.json"),
            &json!({"schema":COMPLETE_SCHEMA,"bank_id":bank_id,"complete":true,
                "frequencies_hz":output["frequencies_hz"],"refused_tiles":output["refused_tiles"],
                "preparation_seconds":preparation.started.elapsed().as_secs_f64(),
                "started_at":iso(preparation.started_ms),"completed_at":iso(now_ms()),
                "observed":observed,"output":output}),
        )
    }

    /// One serve-loop turn: settle an exited preparation child and publish
    /// finished bank evaluations. Never blocks on numerical work and never
    /// fails: this optional service must not end the serve loop (and with it
    /// an active GPU job). Errors are kept in `last_error` (descriptor).
    pub(super) fn poll_copper_bank(&mut self) {
        let mut errors = Vec::new();
        if let Some(Preparation { stage: PreparationStage::Building(worker), .. }) = self.copper_bank.preparation.as_mut() {
            match worker.try_wait() {
                Ok(Some(receipt)) => {
                    // The owner is taken first: a record-write error leaves an
                    // `incomplete` tombstone that a new prepare supersedes.
                    if let Err(e) = self.finish_preparation(receipt) {
                        errors.push(format!("preparation settlement: {e}"));
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    let message = error.message.clone();
                    if let Err(e) = self.stop_preparation("worker_observation") {
                        errors.push(format!("{message}; {e}"));
                    }
                }
            }
        }
        loop {
            let event = match self.copper_bank.evaluator.as_ref().map(|e| e.rx.try_recv()) {
                Some(Ok(event)) => event,
                Some(Err(mpsc::TryRecvError::Disconnected)) => {
                    self.copper_bank.evaluator = None;
                    self.copper_bank.load_requested.clear();
                    if self.copper_bank.preparation.as_ref().is_some_and(|p| matches!(p.stage, PreparationStage::Loading { .. }))
                        && let Err(e) = self.stop_preparation("evaluator_unavailable")
                    {
                        errors.push(e.to_string());
                    }
                    if let Some(id) = self.copper_bank.pending.take().map(|p| p.job_id) {
                        self.contain_publication(&id, "the bank evaluator stopped before answering");
                    }
                    break;
                }
                Some(Err(mpsc::TryRecvError::Empty)) | None => break,
            };
            match event {
                Event::Evaluated(evaluation) => {
                    if let Err(e) = self.publish_bank_event(evaluation) {
                        errors.push(e.to_string());
                    }
                }
                Event::Loaded { bank_id, folder, outcome } => {
                    self.copper_bank.load_requested.retain(|b| *b != bank_id);
                    match outcome {
                        Ok(()) => {
                            if let Err(e) = self.finish_initial_load(&bank_id) {
                                errors.push(e.to_string());
                            }
                        }
                        Err(refusal) => {
                            if self.copper_bank.preparation.as_ref().is_some_and(|p| p.bank_id == bank_id)
                                && let Err(e) = self.stop_preparation(&refusal.code)
                            {
                                errors.push(e.to_string());
                            }
                            if BANK_LEVEL_CODES.contains(&refusal.code.as_str()) {
                                self.invalidate_bank(&bank_id, &folder, &refusal.code, &refusal.message);
                            } else {
                                errors.push(format!("bank {bank_id} load refused ({}): {}", refusal.code, refusal.message));
                            }
                        }
                    }
                }
            }
        }
        if let Some(last) = errors.pop() {
            self.copper_bank.last_error = Some(last);
        }
    }

    /// Shutdown step: kill a running preparation (recorded as failed with
    /// reason `shutdown`), let a running evaluation finish and publish it,
    /// then stop the evaluator thread.
    pub(super) fn close_copper_bank(&mut self) -> Result<Option<Value>> {
        if self.copper_bank.preparation.is_none() && self.copper_bank.evaluator.is_none() {
            return Ok(None);
        }
        let preparation = self.stop_preparation("shutdown")?;
        let mut evaluator_joined = true;
        if let Some(mut e) = self.copper_bank.evaluator.take() {
            evaluator_joined = e.close();
            self.copper_bank.evaluator = Some(e);
            self.poll_copper_bank();
            self.copper_bank.evaluator = None;
            self.copper_bank.load_requested.clear();
        }
        let verified = evaluator_joined
            && self.copper_bank.pending.is_none()
            && (preparation.is_null() || preparation["cleanup_verified"] == true);
        Ok(Some(json!({"schema":"metaclaw.copper-edit-bank-close/1","preparation":preparation,
            "evaluator_joined":evaluator_joined,"cleanup_verified":verified,"closed_at":iso(now_ms())})))
    }
}

/// Preparation child entry (`metaclaw-studio-runtime copper-bank-prepare
/// <bank.json>`): prepares every frequency of the bank record into
/// `f-<n>.npz` next to it, writes `progress.json` beside them and finally
/// `output.json` in the owned run directory. Exit status 0 only when every
/// frequency is saved.
pub fn prepare_child(request: &Path) -> Result<()> {
    let run = PathBuf::from(
        std::env::var_os("METACLAW_WORKER_DIRECTORY")
            .ok_or("copper-bank-prepare runs only as an owned worker")?,
    );
    watch_parent();
    let folder = request.parent().ok_or("bank record parent")?.to_path_buf();
    let started_ms = now_ms();
    let started = Instant::now();
    let outcome = prepare_frequencies(request, &folder);
    let output = match &outcome {
        Ok((record, rows, refused, concurrent, threads, cpus, free)) => {
            json!({"schema":OUTPUT_SCHEMA,"complete":true,"bank_id":record.bank_id,
                "operator_revision":toggle::OPERATOR_REVISION,
                "frequencies_hz":record.frequencies_hz,"frequencies":rows,"refused_tiles":refused,
                "concurrent":concurrent,"threads_per_frequency":threads,"logical_cpus":cpus,
                "free_physical_bytes":free,"started_at":iso(started_ms),"finished_at":iso(now_ms()),
                "wall_seconds":started.elapsed().as_secs_f64()})
        }
        Err(refusal) => {
            json!({"schema":OUTPUT_SCHEMA,"complete":false,"error":{"code":refusal.code,
                "message":refusal.message,"frequency_hz":refusal.frequency_hz},
                "started_at":iso(started_ms),"finished_at":iso(now_ms())})
        }
    };
    write(&run.join("output.json"), &output)?;
    match outcome {
        Ok(_) => Ok(()),
        Err(refusal) => Err(format!("copper-edit bank preparation refused: {}", refusal.code).into()),
    }
}

/// Exit when the host that launched this child ends (crash, TerminateProcess,
/// serve-loop exit), so no orphan keeps preparing with tens of GB and threads.
fn watch_parent() {
    let Some(pid) = std::env::var(PARENT_ENV).ok().and_then(|v| v.parse::<u32>().ok()) else {
        return;
    };
    #[cfg(windows)]
    {
        type Handle = *mut std::ffi::c_void;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
            fn WaitForSingleObject(handle: Handle, milliseconds: u32) -> u32;
        }
        const SYNCHRONIZE: u32 = 0x0010_0000;
        const INFINITE: u32 = 0xFFFF_FFFF;
        // SAFETY: OpenProcess takes plain values and returns null on failure;
        // no memory is passed.
        let handle = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) };
        if handle.is_null() {
            // The host is already gone.
            std::process::exit(5);
        }
        let raw = handle as usize;
        std::thread::spawn(move || {
            // SAFETY: `raw` is the process handle opened above with
            // SYNCHRONIZE access; it is never closed in this process, so it
            // stays valid for the whole wait. A failed wait also exits.
            unsafe { WaitForSingleObject(raw as Handle, INFINITE) };
            std::process::exit(5);
        });
    }
    #[cfg(unix)]
    std::thread::spawn(move || {
        loop {
            if std::os::unix::process::parent_id() != pid {
                std::process::exit(5);
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    });
}

type Prepared = (BankRecord, Vec<Value>, Value, bool, usize, usize, u64);

fn prepare_frequencies(request: &Path, folder: &Path) -> std::result::Result<Prepared, Refusal> {
    let fail = |code: &str, message: String| Refusal {
        code: code.into(),
        message,
        frequency_hz: None,
        diagnostics: Value::Null,
    };
    let record: BankRecord = read_json(request)
        .map_err(|e| fail("bank_record", e.to_string()))?
        .ok_or_else(|| fail("bank_record", "bank record absent".into()))?;
    if record.schema != BANK_SCHEMA || record.frequencies_hz.is_empty() {
        return Err(fail("bank_record", "bank record schema differs".into()));
    }
    let count = record.frequencies_hz.len();
    let cpus = logical_cpus();
    let free = free_physical_bytes();
    let (concurrent, threads) = concurrency(count, cpus, free);
    let progress = Mutex::new((
        record
            .frequencies_hz
            .iter()
            .map(|f| json!({"frequency_hz":f,"phase":"queued","done":0,"total":null}))
            .collect::<Vec<_>>(),
        Instant::now(),
    ));
    let publish = |progress: &Mutex<(Vec<Value>, Instant)>, index: usize, row: Value, force: bool| {
        if let Ok(mut guard) = progress.lock() {
            guard.0[index] = row;
            if force || guard.1.elapsed() >= Duration::from_millis(200) {
                guard.1 = Instant::now();
                let _ = replace(
                    &folder.join("progress.json"),
                    &json!({"schema":PROGRESS_SCHEMA,"concurrent":concurrent,
                        "threads_per_frequency":threads,"frequencies":guard.0}),
                );
            }
        }
    };
    let initial = json!({"frequency_hz":record.frequencies_hz[0],"phase":"queued","done":0,"total":null});
    publish(&progress, 0, initial, true);
    let cancel = AtomicBool::new(false);
    let one = |index: usize| -> std::result::Result<Value, Refusal> {
        let f = record.frequencies_hz[index];
        let mut on_phase = |phase: PreparePhase| {
            let (name, done, total) = match phase {
                PreparePhase::Assembling => ("assembling", json!(0), Value::Null),
                PreparePhase::Factorizing => ("factorizing", json!(0), Value::Null),
                PreparePhase::Columns { done, total } => ("columns", json!(done), json!(total)),
            };
            let force = !matches!(phase, PreparePhase::Columns { .. });
            publish(
                &progress,
                index,
                json!({"frequency_hz":f,"phase":name,"done":done,"total":total}),
                force,
            );
        };
        let prepared = toggle::prepare_scene_bank_c3(
            &record.scene,
            &record.settings,
            f,
            threads,
            Some(&mut on_phase),
            &cancel,
        );
        let bank = match prepared {
            Ok(bank) => bank,
            Err(e) => {
                // Stop the other frequencies; this one's refusal is the answer.
                cancel.store(true, Ordering::SeqCst);
                return Err(Refusal::from_error(&e, Some(f), Value::Null));
            }
        };
        let path = folder.join(format!("f-{index}.npz"));
        bank.save(&path).map_err(|e| {
            cancel.store(true, Ordering::SeqCst);
            Refusal::from_error(&e, Some(f), Value::Null)
        })?;
        let total = bank.bank.union.len() + 1;
        publish(
            &progress,
            index,
            json!({"frequency_hz":f,"phase":"complete","done":total,"total":total}),
            true,
        );
        Ok(json!({"frequency_hz":f,"file":format!("f-{index}.npz"),"union":bank.bank.union.len(),
            "tiles":bank.compiled.tiles.len(),"preparation":bank.bank.meta["preparation"]}))
    };
    let results: Vec<std::result::Result<Value, Refusal>> = if concurrent {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..count).map(|i| scope.spawn(move || one(i))).collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(Refusal {
                            code: "worker_panic".into(),
                            message: "a frequency preparation thread panicked".into(),
                            frequency_hz: None,
                            diagnostics: Value::Null,
                        })
                    })
                })
                .collect()
        })
    } else {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let r = one(i);
            let failed = r.is_err();
            out.push(r);
            if failed {
                break;
            }
        }
        out
    };
    let mut rows = Vec::with_capacity(count);
    let mut first_error = None;
    for r in results {
        match r {
            Ok(row) => rows.push(row),
            // Prefer the real refusal over the cancellations it caused.
            Err(e) if first_error.as_ref().is_none_or(|f: &Refusal| f.code == "cancelled") => {
                first_error = Some(e)
            }
            Err(_) => {}
        }
    }
    if let Some(e) = first_error {
        return Err(e);
    }
    let refused = rows
        .first()
        .map(|r| r["preparation"]["refused_tiles"].clone())
        .unwrap_or(Value::Null);
    Ok((record, rows, refused, concurrent, threads, cpus, free))
}

#[cfg(test)]
mod tests;
