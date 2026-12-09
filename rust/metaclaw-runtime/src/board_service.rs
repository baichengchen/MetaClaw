//! Paired Board Studio transport. Python owns parsing/planning; HARP jobs have
//! their separate durable layout-EM owner and never run in this process.
//!
//! The same owner serves the geometry draft worker (`geometry_service.rs`):
//! `Kind` names the worker module, its schema, route prefix, labels and
//! required dependencies. `BOARD` is every existing behaviour unchanged.
use crate::filter_designer_service::{Reply, Resolved, WireReply, process, resolve_worker};
use crate::worker_registry::{Owner, Phase};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::Read,
    time::{Duration, Instant},
};

pub use crate::filter_designer_service::Config;
pub const PREFIX: &str = "/api/board/";
/// The board body bound (UP-1: 32 MiB; the RX32 board, eight copper layers and
/// 2,202 footprints, was 9.1 MB on 2026-11-17). Its
/// base64 request line, 44,739,244 bytes plus envelope, fits the worker's
/// 48 MiB line bound; the 64 MiB reply fits the shared 96 MiB pipe line.
pub const MAX_REQUEST_BYTES: usize = 32 << 20;
const MAX_RESPONSE_BYTES: usize = 64 << 20;
const SCHEMA: &str = "metaclaw.board-worker/1";
const MODULE: &str = "metaclaw_board.worker";
/// How long `/api/hello` waits for the greeting of a worker that the hello
/// itself had to start (no early start, or a restart after a loss); this
/// bound and `CAPABILITIES_WAIT` together (1.8 s) stay below the Dashboard's
/// 3.0 s handshake timeout. A request for the worker itself waits for the
/// whole startup bound instead.
const HELLO_WAIT: Duration = Duration::from_millis(1000);
/// How long `/api/hello` looks for the greeting of a worker started in the
/// background on the host's first tick (UX-013). The hello does not wait for
/// that start: it takes a greeting already in the pipe, and otherwise lists
/// `board.studio.starting` while the start goes on, so discovery and pairing
/// are not held for the worker's load (2.1–2.3 s after listen on the
/// installed suite, 2026-11-29). Nonzero so that `finish_start` can still
/// tell a refused greeting (an early return) from none.
const HELLO_GLANCE: Duration = Duration::from_millis(5);
/// The bound of the capabilities exchange that follows the greeting, on its
/// own clock: it starts when the greeting is read, whoever reads it (a hello
/// or a request) and however long ago the worker was spawned. The worker
/// answers from constants.
const CAPABILITIES_WAIT: Duration = Duration::from_millis(800);
/// Revisions whose accepted candidate is remembered; past this the memory is
/// emptied and records are read again.
const MAX_REMEMBERED_REVISIONS: usize = 4096;
/// One board of record (WEB-041): the two routes on which the board worker
/// writes a board itself and stores it like an upload, so a project that
/// starts without a KiCad file has the same board view, solves and revisions
/// as an imported one. `create-empty` takes `metaclaw.board-empty/1` (name,
/// size, copper layers, dielectric), `create-from-draft` takes
/// `metaclaw.board-draft/1` (the board a page drafted). Both answer the
/// upload's reply plus a `created` block (`metaclaw.board-created/1`).
pub const CREATE_EMPTY_ROUTE: &str = "/api/board/boards/create-empty";
pub const CREATE_FROM_DRAFT_ROUTE: &str = "/api/board/boards/create-from-draft";
/// The body bound of both create routes (the worker's `MAX_DRAFT_BYTES`).
pub const MAX_CREATE_BYTES: usize = 4 << 20;
pub(crate) mod assistant;
#[cfg(test)]
mod create_tests;
#[cfg(test)]
mod native_tests;
mod worker_job;

/// One Python worker kind this owner can run: its module and schema, the
/// assistant scope (route prefix, collection, labels), its request
/// principal, stderr event prefix, the dependencies its capabilities must
/// report true, the 503 reasons, and whether it starts on the first tick.
pub(crate) struct Kind {
    pub(crate) scope: assistant::Scope,
    pub(crate) module: &'static str,
    pub(crate) schema: &'static str,
    pub(crate) principal: &'static str,
    pub(crate) event: &'static str,
    pub(crate) dependencies: &'static [&'static str],
    pub(crate) start_failure_reason: &'static str,
    pub(crate) no_binding_reason: &'static str,
    pub(crate) early_start: bool,
}
/// The Board Studio worker.
pub(crate) const BOARD: Kind = Kind {
    scope: assistant::BOARD,
    module: MODULE,
    schema: SCHEMA,
    principal: "desktop:board-studio",
    event: "board_worker",
    dependencies: &["numpy", "shapely"],
    start_failure_reason: START_FAILURE_REASON,
    no_binding_reason: NO_BINDING_REASON,
    early_start: true,
};

pub struct Service {
    kind: &'static Kind,
    config: Option<Resolved>,
    worker: Owner<process::Worker>,
    /// The current worker generation's descendants (its kicad-cli runs).
    descendants: Option<worker_job::WorkerJob>,
    capabilities: Option<Value>,
    layout_board_pg1: bool,
    next_id: u64,
    last_start: Option<Instant>,
    /// Set (to the spawn time) while a spawned worker has not been greeted
    /// and admitted yet. The startup bound counts from it and limits the wait
    /// for the greeting only.
    starting: Option<Instant>,
    /// The current start was begun by the host's first tick, not by a caller:
    /// a hello only glances at it (`HELLO_GLANCE`). Cleared by every start.
    background_start: bool,
    /// The stage at which the last worker start failed; cleared by the next
    /// start. While it is set a 503 says that the start failed and when the
    /// next one is tried, so it cannot be mistaken for a busy worker.
    start_failure: Option<&'static str>,
    /// The "reason" of a start that failed before the worker process existed
    /// (stage "spawn"); set and cleared with `start_failure`. Any other
    /// failed start points to the worker's own log.
    start_failure_reason: Option<String>,
    /// Why no worker is configured (RS-1): the binding is absent or its
    /// package or managed Python did not resolve. Carried in the "reason"
    /// field of every 503 the worker cannot answer.
    unresolved: Option<String>,
    /// The candidate each revision was accepted from, by (board, revision id,
    /// creation time): a revision's record does not change, so it is read
    /// from the worker once.
    accepted_from: BTreeMap<(String, String, String), Option<String>>,
    closed: bool,
    startup_timeout: Duration,
    hello_wait: Duration,
    capabilities_wait: Duration,
    request_timeout: Duration,
    request_timeout_limit: Duration,
    restart_interval: Duration,
    max_request_bytes: usize,
    max_response_bytes: usize,
    assistant: assistant::Assistant,
}

/// The create route a request path names (the query, if any, is left to the
/// worker, which refuses it).
pub fn create_route(url: &str) -> Option<&'static str> {
    let path = url.split_once('?').map_or(url, |(path, _)| path);
    [CREATE_EMPTY_ROUTE, CREATE_FROM_DRAFT_ROUTE]
        .into_iter()
        .find(|route| *route == path)
}

/// What the host refuses on a create route before the worker is asked:
/// another method, a body that is not JSON by its content type, a body over
/// the bound, and a body that is not a JSON object. The worker validates the
/// fields; nothing is stored by a refused request.
fn refuse_create(method: &str, content_type: &str, body: &[u8]) -> Option<Reply> {
    if method != "POST" {
        return Some(error(405, "Board create accepts POST only"));
    }
    let media = content_type.split(';').next().unwrap_or("").trim();
    if !media.eq_ignore_ascii_case("application/json") {
        return Some(error(415, "Board create requires application/json"));
    }
    if body.len() > MAX_CREATE_BYTES {
        return Some(error(
            413,
            &format!("Board draft is too large (limit: {MAX_CREATE_BYTES} bytes)"),
        ));
    }
    if !serde_json::from_slice::<Value>(body).is_ok_and(|value| value.is_object()) {
        return Some(error(400, "Board create request must be a JSON object"));
    }
    None
}

fn error(status: u16, message: &str) -> Reply {
    Reply {
        status,
        content_type: "application/json; charset=utf-8".into(),
        headers: BTreeMap::new(),
        body: serde_json::to_vec(&json!({"error":message,"kind":"WorkerError"}))
            .expect("error JSON"),
    }
}

/// The "reason" of a 503 after a failed worker start (RS-1): the worker's own
/// stderr is kept beside its data, under the runtime's data folder.
pub(crate) const START_FAILURE_REASON: &str =
    "see board/worker.stderr.log in the runtime data folder";
/// How the "reason" of a start that failed at stage "spawn" begins. The data
/// folder or the log could not be prepared, or the operating system did not
/// start the interpreter: worker.stderr.log is then absent or empty, so the
/// reason carries the operating system's error instead of pointing there.
pub(crate) const NOT_STARTED_REASON: &str = "the worker process was not started: ";

/// The operating system's error of a refused spawn, in a fixed vocabulary
/// (the error kind and the system's error number): no path, no message text
/// of the system's language.
fn spawn_error_text(error: &std::io::Error) -> String {
    match error.raw_os_error() {
        Some(code) => format!("{} (os error {code})", error.kind()),
        None => error.kind().to_string(),
    }
}
/// The "reason" when the runtime has no board binding at all.
pub(crate) const NO_BINDING_REASON: &str = "board_profile is not set in this runtime's configuration";

fn error_with_reason(status: u16, message: &str, reason: &str) -> Reply {
    Reply {
        status,
        content_type: "application/json; charset=utf-8".into(),
        headers: BTreeMap::new(),
        body: serde_json::to_vec(&json!({"error":message,"kind":"WorkerError","reason":reason}))
            .expect("error JSON"),
    }
}

impl Service {
    pub fn new(config: Option<Config>) -> Self {
        let executable = std::env::current_exe().ok();
        Self::for_executable(config, executable.as_deref())
    }

    /// Resolution against a given host executable (the installed layout is
    /// found from it). A refused binding keeps its reason and says it once on
    /// stderr; the reason names no path.
    pub(crate) fn for_executable(config: Option<Config>, executable: Option<&std::path::Path>) -> Self {
        Self::for_kind(&BOARD, config, executable)
    }

    /// `for_executable` for one worker kind (board or geometry).
    pub(crate) fn for_kind(
        kind: &'static Kind,
        config: Option<Config>,
        executable: Option<&std::path::Path>,
    ) -> Self {
        let resolved = match (&config, executable) {
            (None, _) => Err(kind.no_binding_reason.to_string()),
            (Some(_), None) => Err("the host executable's path is unavailable".to_string()),
            (Some(c), Some(exe)) => resolve_worker(c, exe, kind.module, kind.schema),
        };
        let (config, unresolved) = match resolved {
            Ok(resolved) => (Some(resolved), None),
            Err(reason) => {
                if config.is_some() {
                    eprintln!(
                        "{}",
                        json!({"event":format!("{}_unresolved",kind.event),"reason":reason})
                    );
                }
                (None, Some(reason))
            }
        };
        Self {
            kind,
            worker: Owner::new(config.is_some()),
            descendants: None,
            config,
            capabilities: None,
            layout_board_pg1: false,
            next_id: 0,
            last_start: None,
            starting: None,
            background_start: false,
            start_failure: None,
            start_failure_reason: None,
            unresolved,
            accepted_from: BTreeMap::new(),
            closed: false,
            startup_timeout: Duration::from_secs(60),
            hello_wait: HELLO_WAIT,
            capabilities_wait: CAPABILITIES_WAIT,
            request_timeout: Duration::from_secs(120),
            request_timeout_limit: Duration::from_secs(120),
            restart_interval: Duration::from_secs(60),
            max_request_bytes: MAX_REQUEST_BYTES,
            max_response_bytes: MAX_RESPONSE_BYTES,
            assistant: assistant::Assistant::new(kind.scope),
        }
    }

    pub(crate) fn with_layout_board_pg1(mut self, eligible: bool) -> Self {
        self.layout_board_pg1 = eligible;
        self
    }

    /// Closes the worker (stdin end, its close bound, then kill), then ends
    /// whatever it left running. True only when the worker was reaped and its
    /// Job is confirmed empty.
    fn reap(&mut self) -> bool {
        let reaped = self.worker.current_mut().is_none_or(|w| w.close());
        let drained = match self.descendants.take().map(worker_job::WorkerJob::end) {
            None | Some(Ok(())) => true,
            Some(Err(reason)) => {
                // Correlation only: the operating system's reason, no content.
                eprintln!(
                    "{}",
                    json!({"event":format!("{}_descendants_left",self.kind.event),"reason":reason})
                );
                false
            }
        };
        reaped && drained
    }

    fn fail(&mut self, starting: bool, stage: &'static str) {
        self.fail_with(starting, stage, None);
    }

    /// `fail`, with the operating system's error when the host itself could
    /// not start the worker process (stage "spawn"): it goes into the stderr
    /// event and becomes the 503's "reason", because no worker log holds it.
    fn fail_with(&mut self, starting: bool, stage: &'static str, error: Option<String>) {
        // Correlation only: where the worker was lost, no request content.
        let mut event = json!({"event":format!("{}_failed",self.kind.event),"stage":stage,"starting":starting,
            "seconds_since_start":self.last_start.map(|t|t.elapsed().as_secs_f64())});
        if let Some(error) = &error {
            event["error"] = json!(error);
        }
        eprintln!("{event}");
        self.capabilities = None;
        self.starting = None;
        self.start_failure = starting.then_some(stage);
        self.start_failure_reason = error
            .filter(|_| starting)
            .map(|error| format!("{NOT_STARTED_REASON}{error}"));
        let reaped = self.reap();
        if starting {
            self.worker.startup_failed(reaped);
        } else if reaped {
            self.worker.retire_failed();
        } else {
            self.worker.poison();
        }
    }

    fn exchange(
        &mut self,
        method: &str,
        url: &str,
        content_type: &str,
        body: &[u8],
        timeout: Duration,
    ) -> Option<Reply> {
        self.next_id = self.next_id.checked_add(1)?;
        let id = self.next_id;
        let (path, query) = url.split_once('?').unwrap_or((url, ""));
        let request = json!({"id":id,"method":method,"path":path,"query":query,
            "owner":self.kind.principal,"content_type":content_type,"body_b64":STANDARD.encode(body)});
        let value = self.worker.current_mut()?.exchange(&request, timeout)?;
        if value["body_b64"].as_str()?.len() > self.max_response_bytes.div_ceil(3) * 4 {
            return None;
        }
        let reply = serde_json::from_value::<WireReply>(value)
            .ok()?
            .decode(id)?;
        (reply.body.len() <= self.max_response_bytes).then_some(reply)
    }

    // Readiness is the owned PID/schema greeting followed by its dependency and
    // limits report. Older WP2 greetings have no dependency fields themselves.
    //
    // Limits (live-probe problem 2): the host's own bounds are the hard limits.
    // A worker built with other limits is not refused for them: each effective
    // limit is the smaller of the worker's and the host's, and the capabilities
    // reply the page reads reports the effective limits (`effective_limits`).
    // A limit that is absent, zero or not an integer still refuses the worker.
    fn admit_capabilities(&mut self, value: Value) -> bool {
        if value["schema"] != self.kind.schema
            || value["ready"] != true
            || self
                .kind
                .dependencies
                .iter()
                .any(|d| value["dependencies"][*d] != true)
        {
            return false;
        }
        let limits = &value["limits"];
        let positive = |key: &str| limits[key].as_u64().filter(|n| *n >= 1);
        let (Some(request), Some(response), Some(seconds)) = (
            positive("maximum_request_bytes"),
            positive("maximum_response_bytes"),
            positive("request_timeout_seconds"),
        ) else {
            return false;
        };
        self.max_request_bytes = request.min(MAX_REQUEST_BYTES as u64) as usize;
        self.max_response_bytes = response.min(MAX_RESPONSE_BYTES as u64) as usize;
        self.request_timeout = self
            .request_timeout_limit
            .min(Duration::from_secs(seconds.min(120)));
        self.capabilities = Some(value);
        true
    }

    /// The host's bounds, sent with the capabilities request so that a worker
    /// that reads them advertises the effective limits itself.
    fn host_limits_body(&self) -> Vec<u8> {
        let mut body = json!({"host_limits":{
            "maximum_request_bytes":MAX_REQUEST_BYTES,
            "maximum_response_bytes":MAX_RESPONSE_BYTES,
            // The worker admits whole seconds of at least one; the host's own
            // (possibly shorter) deadline still bounds every exchange.
            "request_timeout_seconds":self.request_timeout_limit.as_secs().max(1)}});
        if self.layout_board_pg1 {
            body["board_cpu_group_placement"] = json!(crate::layout_em_service::BOARD_CPU_GROUP_PLACEMENT);
        }
        serde_json::to_vec(&body).expect("host limits JSON")
    }

    /// A capabilities reply with the limits this host and worker generation
    /// actually admit: the page sizes its uploads from `uploads.maximum_bytes`.
    fn effective_limits(&self, body: &[u8]) -> Option<Vec<u8>> {
        let mut value: Value = serde_json::from_slice(body).ok()?;
        let seconds = self.request_timeout.as_secs();
        let limits = value.get_mut("limits")?.as_object_mut()?;
        limits.insert(
            "maximum_request_bytes".into(),
            json!(self.max_request_bytes),
        );
        limits.insert(
            "maximum_response_bytes".into(),
            json!(self.max_response_bytes),
        );
        limits.insert("request_timeout_seconds".into(), json!(seconds));
        if let Some(uploads) = value.get_mut("uploads").and_then(Value::as_object_mut) {
            uploads.insert("maximum_bytes".into(), json!(self.max_request_bytes));
            if uploads.contains_key("deadline_seconds") {
                uploads.insert("deadline_seconds".into(), json!(seconds));
            }
        }
        serde_json::to_vec(&value).ok()
    }

    /// Spawns the worker and places it in its Job without waiting for its
    /// greeting. False when it could not be started (the failure is settled).
    fn begin_start(&mut self) -> bool {
        self.background_start = false;
        self.last_start = Some(Instant::now());
        self.start_failure = None;
        self.start_failure_reason = None;
        // Each replacement negotiates afresh; an older worker's smaller reply
        // limit must not prevent us from reading the new capabilities report.
        self.max_request_bytes = MAX_REQUEST_BYTES;
        self.max_response_bytes = MAX_RESPONSE_BYTES;
        self.request_timeout = self.request_timeout_limit;
        self.worker = Owner::new(true);
        if self.worker.begin().is_err() {
            return false;
        }
        let mut spawn_error = None;
        let refused = match self.config.as_ref().map(process::Worker::spawn) {
            Some(Ok(w)) => {
                // Owned before it can start anything; a worker whose
                // descendants cannot be owned is not admitted (it is still
                // attached, so the failure path below closes it).
                let owned = worker_job::WorkerJob::adopt(w.id());
                let attached = self.worker.attach(w).is_ok();
                match owned {
                    Ok(job) => {
                        self.descendants = Some(job);
                        (!attached).then_some("attach")
                    }
                    Err(reason) => {
                        eprintln!(
                            "{}",
                            json!({"event":format!("{}_job_refused",self.kind.event),"reason":reason})
                        );
                        Some("job")
                    }
                }
            }
            Some(Err(error)) => {
                spawn_error = Some(spawn_error_text(&error));
                Some("spawn")
            }
            None => Some("spawn"),
        };
        if let Some(stage) = refused {
            self.fail_with(true, stage, spawn_error);
            return false;
        }
        self.starting = Some(Instant::now());
        true
    }

    /// Waits up to `wait` (and never past the startup bound, which counts
    /// from the spawn) for the greeting of a spawned worker, then reads and
    /// admits its capabilities within `capabilities_wait`, which counts from
    /// the greeting. A greeting that is already there is taken whatever its
    /// age (the worker of the first tick may wait minutes for its first
    /// caller): past the startup bound only a worker that has still not
    /// greeted, or whose greeting is refused, is failed. `None`: still
    /// starting when `wait` ran out; nothing was decided.
    fn finish_start(&mut self, wait: Duration) -> Option<bool> {
        let Some(started) = self.starting else {
            return Some(self.worker.phase() == Phase::Running);
        };
        let remaining = self.startup_timeout.saturating_sub(started.elapsed());
        let step = wait.min(remaining);
        let before = Instant::now();
        let greeted = self.worker.current_mut().is_some_and(|w| w.ready(step));
        if !greeted {
            // The greeting wait never returns early on a timeout: an early
            // false means a greeting arrived and was refused, or the pipe ended.
            let early = before.elapsed() < step;
            let alive = self.worker.current_mut().is_some_and(|w| w.alive());
            if alive && !early && wait < remaining {
                return None;
            }
            self.fail(
                true,
                if !alive {
                    "exited_before_greeting"
                } else if early {
                    "greeting_refused"
                } else {
                    "greeting_timeout"
                },
            );
            return Some(false);
        }
        // A timed-out exchange leaves its reply in the pipe, so the worker
        // cannot be kept after one: the bound decides, and it is the same for
        // every caller.
        let timeout = self.capabilities_wait;
        let host_limits = self.host_limits_body();
        let path = format!("{}capabilities", self.kind.scope.prefix);
        let capabilities = self
            .exchange("GET", &path, "application/json", &host_limits, timeout)
            .filter(|r| r.status == 200)
            .and_then(|r| serde_json::from_slice(&r.body).ok());
        if capabilities.is_some_and(|v| self.admit_capabilities(v)) && self.worker.ready().is_ok() {
            self.starting = None;
            return Some(true);
        }
        self.fail(true, "capabilities");
        Some(false)
    }

    /// An owned, greeted, dependency-ready worker, waiting up to `wait` for
    /// one that is starting. Starts one when none is running and the restart
    /// interval allows it.
    fn admitted(&mut self, wait: Duration) -> bool {
        if self.closed || self.config.is_none() {
            return false;
        }
        if self.worker.phase() == Phase::Running {
            if self.worker.current_mut().is_some_and(|w| w.alive()) {
                return true;
            }
            self.fail(false, "exited");
            return false;
        }
        if self.starting.is_none() {
            if self.worker.phase() == Phase::CompletionUnknown
                || self
                    .last_start
                    .is_some_and(|t| t.elapsed() < self.restart_interval)
            {
                return false;
            }
            if !self.begin_start() {
                return false;
            }
        }
        self.finish_start(wait).unwrap_or(false)
    }

    /// Hello advertises only an actual, dependency-ready owned worker. A
    /// worker started in the background is only glanced at (`HELLO_GLANCE`);
    /// one this hello has to start is waited for within `HELLO_WAIT`. Either
    /// way a greeting that is read is followed by `CAPABILITIES_WAIT` (its
    /// capabilities reply); past the greeting wait this hello does not list
    /// Board Studio and the start goes on.
    pub fn available(&mut self) -> bool {
        let wait = if self.background_start && self.starting.is_some() {
            HELLO_GLANCE
        } else {
            self.hello_wait
        };
        self.admitted(wait)
    }

    /// True while a spawned worker has not been admitted or failed yet: a
    /// hello that does not list Board Studio then means "still starting",
    /// not "not installed".
    pub fn starting(&self) -> bool {
        !self.closed && self.starting.is_some()
    }

    /// The 503 of a request the worker cannot answer now. After a failed
    /// start it names the stage and when the next start is tried. Its
    /// "reason" field says why no worker is configured, where a failed
    /// start's log is, or, when the worker process was never started, the
    /// operating system's error (RS-1).
    fn unavailable(&self) -> Reply {
        match self.start_failure {
            Some(stage) => {
                let wait = self.last_start.map_or(Duration::ZERO, |t| {
                    self.restart_interval.saturating_sub(t.elapsed())
                });
                error_with_reason(
                    503,
                    &self.kind.scope.spell(&format!(
                        "Board service worker unavailable: its start failed (stage {stage}); the next start is tried in {} s",
                        wait.as_secs_f64().ceil() as u64
                    )),
                    self.start_failure_reason
                        .as_deref()
                        .unwrap_or(self.kind.start_failure_reason),
                )
            }
            None => {
                let message = "Board service worker unavailable";
                let message = self.kind.scope.spell(message);
                match &self.unresolved {
                    Some(reason) => error_with_reason(503, &message, reason),
                    None => error(503, &message),
                }
            }
        }
    }

    /// A refusal whose sentence is written here in the board's wording, so
    /// the sentences the Board Studio client reads stay literal in this file
    /// (the site tests read them from it); another kind gets its own name.
    fn error(&self, status: u16, sentence: &str) -> Reply {
        error(status, &self.kind.scope.spell(sentence))
    }

    /// For a request the worker has to answer: an early request waits for a
    /// starting worker within the startup bound instead of being refused.
    fn ready_for_request(&mut self) -> bool {
        self.admitted(self.startup_timeout)
    }

    /// The first start happens on the host's first tick after the runtime
    /// starts, without waiting: the first hello or upload then finds a worker
    /// that has already loaded. Later starts (after a loss) stay
    /// request-driven and rate-limited as before.
    ///
    /// The tick does not read the greeting: the first hello or request does,
    /// however much later it comes (see `finish_start`). The greeting can
    /// only be taken out of the pipe, not looked at, and a short wait cannot
    /// tell a refused greeting from none reliably.
    fn start_early(&mut self) {
        if !self.closed
            && self.kind.early_start
            && self.config.is_some()
            && self.last_start.is_none()
            && self.starting.is_none()
            && self.worker.phase() == Phase::Configured
        {
            self.background_start = self.begin_start();
        }
    }

    pub fn request(&mut self, method: &str, url: &str, content_type: &str, body: &[u8]) -> Reply {
        if !matches!(method, "GET" | "POST" | "PUT") {
            return error(405, "method refused");
        }
        let prefix = self.kind.scope.prefix;
        if !url.starts_with(prefix) {
            return self.error(404, "Unknown board service route");
        }
        if url.len() > 8192 || content_type.len() > 1024 {
            return error(400, "Request metadata is too large");
        }
        if create_route(url).is_some()
            && let Some(refusal) = refuse_create(method, content_type, body)
        {
            return refusal;
        }
        if body.len() > MAX_REQUEST_BYTES {
            return error(
                413,
                &format!("Request body is too large (limit: {MAX_REQUEST_BYTES} bytes)"),
            );
        }
        if !self.ready_for_request() {
            return self.unavailable();
        }
        if body.len() > self.max_request_bytes {
            return error(
                413,
                &format!(
                    "Request body is too large (limit: {} bytes)",
                    self.max_request_bytes
                ),
            );
        }
        // The capabilities exchange carries this host's bounds and nothing a
        // caller sent: a caller's `host_limits` must not lower the worker's
        // limits for every later request.
        let capabilities = method == "GET"
            && url.split_once('?').map_or(url, |(path, _)| path) == format!("{prefix}capabilities");
        let host_limits;
        let (content_type, body) = if capabilities {
            host_limits = self.host_limits_body();
            ("application/json", host_limits.as_slice())
        } else {
            (content_type, body)
        };
        match self.exchange(method, url, content_type, body, self.request_timeout) {
            Some(mut reply) => {
                if capabilities
                    && reply.status == 200
                    && let Some(body) = self.effective_limits(&reply.body)
                {
                    reply.body = body;
                }
                reply
            }
            None => {
                self.fail(false, "exchange");
                self.error(503, "Board service worker unavailable")
            }
        }
    }

    pub fn http(&mut self, request: &mut tiny_http::Request) -> Reply {
        if request.body_length().is_some_and(|n| n > MAX_REQUEST_BYTES) {
            return error(
                413,
                &format!("Request body is too large (limit: {MAX_REQUEST_BYTES} bytes)"),
            );
        }
        // Negotiate this worker generation before selecting its read limit.
        if !self.ready_for_request() {
            return self.unavailable();
        }
        if request
            .body_length()
            .is_some_and(|n| n > self.max_request_bytes)
        {
            return error(
                413,
                &format!(
                    "Request body is too large (limit: {} bytes)",
                    self.max_request_bytes
                ),
            );
        }
        let mut body = Vec::new();
        if request
            .as_reader()
            .take(self.max_request_bytes as u64 + 1)
            .read_to_end(&mut body)
            .is_err()
        {
            return error(400, "Cannot read request body");
        }
        let content_type = request
            .headers()
            .iter()
            .find(|h| h.field.equiv("Content-Type"))
            .map_or("", |h| h.value.as_str());
        self.request(
            request.method().as_str(),
            request.url(),
            content_type,
            &body,
        )
    }

    /// "Create empty board" (WEB-041): the worker writes an empty board from
    /// a `metaclaw.board-empty/1` body and stores it as a board of record.
    pub fn create_empty_board(&mut self, body: &[u8]) -> Reply {
        self.request("POST", CREATE_EMPTY_ROUTE, "application/json", body)
    }

    /// Sends a drafted board (`metaclaw.board-draft/1`) to the board service,
    /// which stores it as a board of record (WEB-041): from then on the
    /// worker's copy is the one that is read, edited, solved and revised.
    pub fn create_board_from_draft(&mut self, body: &[u8]) -> Reply {
        self.request("POST", CREATE_FROM_DRAFT_ROUTE, "application/json", body)
    }

    /// Host-owned Board Studio assistant routes (`board_service/assistant.rs`).
    /// The worker's own `assistant-tools`/`assistant-call` still pass through.
    pub fn owns_assistant(path: &str) -> bool {
        assistant::route(path).is_some()
    }

    /// Whether this assistant route reads the model choice (capabilities and
    /// submit); only those run the claude-code discovery.
    pub fn assistant_uses_models(method: &str, path: &str) -> bool {
        assistant::uses_models(method, path)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn assistant_request(
        &mut self,
        method: &str,
        url: &str,
        content_type: &str,
        body: &[u8],
        default_model: assistant::ModelChoice,
        compute_busy: bool,
        origin: &str,
    ) -> Reply {
        use assistant::Route;
        let scope = self.kind.scope;
        let Some(route) = assistant::route_in(&scope, url) else {
            return self.error(404, "Unknown board service route");
        };
        if self.closed {
            return scope.say(assistant::refuse(503, "Board service is closed"));
        }
        let json_body = body.is_empty()
            || content_type
                .split(';')
                .next()
                .is_some_and(|m| m.trim().eq_ignore_ascii_case("application/json"));
        match (method, route) {
            (_, Route::Unknown) => scope.say(assistant::refuse(
                404,
                "Unknown board service assistant route",
            )),
            ("GET", Route::Capabilities) => {
                let available = self.ready_for_request();
                assistant::reply(
                    200,
                    &self
                        .assistant
                        .capabilities(&default_model, available, origin),
                )
            }
            ("POST", Route::Submit(board)) => {
                if !json_body {
                    return scope.say(assistant::refuse(
                        415,
                        "Assistant submissions require application/json",
                    ));
                }
                let prepared = match self.assistant.prepare(board, body, default_model, origin) {
                    Ok(prepared) => prepared,
                    Err(reply) => return reply,
                };
                if let Some(reply) = self.assistant.existing(&prepared) {
                    return reply;
                }
                // The worker reads the page selection {kind, id, layer?} or
                // nothing, plus `features` when this worker generation
                // advertises one (read after it is started and admitted).
                let finish = self.ready_for_request() && self.worker_finish();
                let tools = self.request(
                    "POST",
                    &format!(
                        "{}{}/{board}/assistant-tools",
                        scope.prefix, scope.collection
                    ),
                    "application/json",
                    &prepared.tools_body(finish),
                );
                self.assistant.admit(prepared, tools, compute_busy)
            }
            ("GET", Route::List(board)) => self.assistant.list(board, origin),
            ("GET", Route::Status(board, job)) => self.assistant.status(board, job, origin),
            ("POST", Route::Cancel(board, job)) => {
                let empty = body.iter().all(u8::is_ascii_whitespace)
                    || serde_json::from_slice::<Value>(body)
                        .is_ok_and(|v| v.as_object().is_some_and(|o| o.is_empty()));
                if !json_body || !empty {
                    return scope.say(assistant::refuse(
                        400,
                        "Cancellation takes an empty JSON object",
                    ));
                }
                self.assistant.cancel(board, job, origin)
            }
            _ => scope.say(assistant::refuse(405, "method refused")),
        }
    }

    pub fn assistant_http(
        &mut self,
        request: &mut tiny_http::Request,
        default_model: assistant::ModelChoice,
        compute_busy: bool,
        origin: &str,
    ) -> Reply {
        let limit = assistant::MAX_SUBMISSION_BYTES;
        let scope = self.kind.scope;
        if request.body_length().is_some_and(|n| n > limit) {
            return scope.say(assistant::refuse(413, "Assistant submission is too large"));
        }
        let mut body = Vec::new();
        if request
            .as_reader()
            .take(limit as u64 + 1)
            .read_to_end(&mut body)
            .is_err()
        {
            return error(400, "Cannot read request body");
        }
        if body.len() > limit {
            return scope.say(assistant::refuse(413, "Assistant submission is too large"));
        }
        let content_type = request
            .headers()
            .iter()
            .find(|h| h.field.equiv("Content-Type"))
            .map_or(String::new(), |h| h.value.as_str().to_owned());
        let method = request.method().as_str().to_owned();
        let url = request.url().to_owned();
        self.assistant_request(
            &method,
            &url,
            &content_type,
            &body,
            default_model,
            compute_busy,
            origin,
        )
    }

    /// Reads the board's revision state for a job that is about to start:
    /// the `revisions` listing, then the record of each listed revision whose
    /// candidate the listing did not name. Existing worker routes only.
    fn read_board_state(
        &mut self,
        board: &str,
    ) -> Result<(assistant::board_state::Listing, usize), String> {
        use assistant::board_state::Listing;
        let reply = self.request("GET", &format!("{PREFIX}boards/{board}/revisions"), "", b"");
        if reply.status != 200 {
            return Err(format!(
                "its revisions route answered HTTP {}",
                reply.status
            ));
        }
        let mut listing = Listing::parse(&reply.body)?;
        let mut requests = 1;
        for id in listing.records_needed() {
            let key = listing
                .identity(&id)
                .map(|(id, created)| (board.to_owned(), id, created));
            if let Some(known) = key.as_ref().and_then(|k| self.accepted_from.get(k)) {
                listing.remembered(&id, known.clone());
                continue;
            }
            let body = serde_json::to_vec(&json!({"revision":id})).expect("revision JSON");
            let reply = self.request(
                "POST",
                &format!("{PREFIX}boards/{board}/revision"),
                "application/json",
                &body,
            );
            requests += 1;
            if reply.status != 200 {
                return Err(format!(
                    "its revision route answered HTTP {} for {id}",
                    reply.status
                ));
            }
            listing.record(&id, &reply.body)?;
            if let (Some(key), Some(candidate)) = (key, listing.candidate(&id)) {
                if self.accepted_from.len() >= MAX_REMEMBERED_REVISIONS {
                    self.accepted_from.clear();
                }
                self.accepted_from.insert(key, candidate);
            }
        }
        Ok((listing, requests))
    }

    /// One loop step per host tick: the first worker start, then the
    /// assistant. Model exchanges run on their own thread; a due tool call
    /// runs here on the owned worker, like any page request. A job that is
    /// about to start first gets the board's revision state from the worker.
    pub fn poll_assistant(&mut self) {
        self.poll_assistant_beside(false);
    }

    /// `poll_assistant` beside another assistant owner (board beside
    /// geometry): while `other_running` is true, a queued job here is not
    /// started, so two assistant jobs never run at once. A running job here
    /// goes on. Only a running job of the other owner holds this one back,
    /// never a queued one, so two queues cannot wait on each other.
    pub fn poll_assistant_beside(&mut self, other_running: bool) {
        self.start_early();
        if other_running && !self.assistant.running() {
            return;
        }
        if let Some((job, board, known)) = self
            .assistant
            .awaiting_state()
            .filter(|_| self.kind.scope.board_state)
        {
            let start = Instant::now();
            let at = assistant::iso_now();
            let read = self.read_board_state(&board);
            let seconds = start.elapsed().as_secs_f64();
            let state = match read {
                Ok((listing, requests)) => {
                    assistant::board_state::compose(&listing, &known, &at, seconds, requests)
                }
                Err(reason) => assistant::board_state::unavailable(&reason, &at, seconds),
            };
            self.assistant.attach_state(&job, state);
        }
        if let Some(call) = self.assistant.poll() {
            let start = Instant::now();
            let reply = self.request("POST", &call.url, "application/json", &call.body);
            self.assistant
                .complete(call, reply, start.elapsed().as_secs_f64());
        }
    }

    pub fn assistant_busy(&self) -> bool {
        self.assistant.busy()
    }

    /// An assistant job is running now (not only queued).
    pub fn assistant_running(&self) -> bool {
        self.assistant.running()
    }

    /// The admitted worker advertises the one-step `finish` feature
    /// (`capabilities.assistant.features`). False for an older worker and
    /// while no worker is admitted.
    fn worker_finish(&self) -> bool {
        self.capabilities.as_ref().is_some_and(|c| {
            c["assistant"]["features"]
                .as_array()
                .is_some_and(|f| f.iter().any(|f| f == "finish"))
        })
    }

    /// Ends the assistant with its Claude Code sessions, and the worker. The
    /// sessions are process-wide, so only an owner that has a worker binding
    /// ends them, and only once: the worker-less placeholder that stands in
    /// while the real owner is lent to a request thread (RT-013) is dropped
    /// after every such request and must leave that owner's parked and
    /// standby sessions running (RT-010). An owner without a binding has
    /// never run an assistant job.
    pub fn close(&mut self) -> bool {
        if self.config.is_some() && !self.closed {
            self.assistant.close();
        }
        self.closed = true;
        self.capabilities = None;
        self.starting = None;
        let reaped = self.reap();
        self.worker.closed(reaped);
        reaped
    }

    #[cfg(test)]
    pub(crate) fn test_timing(&mut self, timeout: Duration, restart: Duration) {
        self.startup_timeout = timeout;
        self.request_timeout = timeout;
        self.request_timeout_limit = timeout;
        self.restart_interval = restart;
    }

    /// Keeps the request and restart bounds while giving the Python fixture
    /// time to greet and exchange capabilities on a loaded host (TEST-012).
    #[cfg(test)]
    pub(crate) fn test_request_timing(&mut self, timeout: Duration, restart: Duration) {
        self.test_timing(timeout, restart);
        self.startup_timeout = Duration::from_secs(60);
        self.test_capabilities_wait(Duration::from_secs(60));
    }

    /// The capabilities bound alone (`test_timing` leaves it at its default).
    #[cfg(test)]
    pub(crate) fn test_capabilities_wait(&mut self, wait: Duration) {
        self.capabilities_wait = wait;
    }

    /// The hello wait alone (`test_timing` leaves it at its default).
    #[cfg(test)]
    pub(crate) fn test_hello_wait(&mut self, wait: Duration) {
        self.hello_wait = wait;
    }

    /// The wait a request for the worker uses (the startup bound), for tests
    /// that need a started worker rather than the hello's answer (TEST-012).
    #[cfg(test)]
    pub(crate) fn test_ready_for_request(&mut self) -> bool {
        self.ready_for_request()
    }

    /// Whether a spawned worker is still waiting to be greeted and admitted.
    #[cfg(test)]
    pub(crate) fn test_starting(&self) -> bool {
        self.starting.is_some()
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        self.close();
    }
}
