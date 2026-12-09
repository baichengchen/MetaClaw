//! Persistent Filter Designer Python boundary. Authentication belongs to the host;
//! the worker alone produces physics, job state and format-specific response bytes.
#[path = "filter_designer_service/process.rs"]
pub(crate) mod process;
#[cfg(test)]
#[path = "filter_designer_service/tests.rs"]
pub(crate) mod tests;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
    time::{Duration, Instant},
};

use crate::worker_registry::{Owner, Phase};

pub const PREFIX: &str = "/api/filter/designer/";
pub const MAX_REQUEST_BYTES: usize = 1 << 20;
const PRINCIPAL: &str = "desktop:filter-designer";
const RESTART_INTERVAL: Duration = Duration::from_secs(60);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
const STARTUP_TIMEOUT: Duration = Duration::from_secs(60);
const OCCUPANCY_INTERVAL: Duration = Duration::from_secs(1);
const OCCUPANCY_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub python_package_root: PathBuf,
    #[serde(default)]
    pub python: Option<PathBuf>,
}

pub(crate) struct Resolved {
    root: PathBuf,
    package: PathBuf,
    python: PathBuf,
    module: &'static str,
    ready_schema: &'static str,
    installed_geometry: bool,
}

fn resolve(config: &Config, executable: &Path) -> Option<Resolved> {
    resolve_worker(config, executable, "filter_designer_worker", "metaclaw.filter-designer-worker/1").ok()
}

/// Why an installed layout's managed Python is not resolved (RS-1). The texts
/// carry no path and are shown by the page as the host wrote them.
pub(crate) const NOT_UNDER_SUITE_BIN: &str = "host is not installed under metaclaw-suite/bin";
pub(crate) const NO_VERIFIED_PYTHON: &str = "version.yaml has no verified managed Python";
pub(crate) const PYTHON_LEAVES_INSTALLATION: &str = "managed Python path leaves the installation";

pub(crate) fn registered_installation(executable: &Path) -> Result<PathBuf, String> {
    let not_installed = || NOT_UNDER_SUITE_BIN.to_string();
    let bin = executable.parent().ok_or_else(not_installed)?;
    let suite = bin.parent().ok_or_else(not_installed)?;
    if bin.file_name() != Some(std::ffi::OsStr::new("bin"))
        || suite.file_name() != Some(std::ffi::OsStr::new("metaclaw-suite"))
    {
        return Err(not_installed());
    }
    suite
        .parent()
        .and_then(|p| fs::canonicalize(p).ok())
        .ok_or_else(not_installed)
}

/// Resolve the installer-registered interpreter for an installed host and its installation.
pub(crate) fn registered_python(executable: &Path) -> Result<(PathBuf, PathBuf), String> {
    let install = registered_installation(executable)?;
    let unverified = || NO_VERIFIED_PYTHON.to_string();
    let manifest = install.join("version.yaml");
    if fs::metadata(&manifest).map_err(|_| unverified())?.len() > 1 << 20 {
        return Err(unverified());
    }
    let version: serde_yaml_ng::Value = fs::read(manifest)
        .ok()
        .and_then(|bytes| serde_yaml_ng::from_slice(&bytes).ok())
        .ok_or_else(unverified)?;
    let managed = &version["managedPython"];
    if managed["verified"].as_bool() != Some(true) {
        return Err(unverified());
    }
    let relative = Path::new(managed["relativeExecutable"].as_str().ok_or_else(unverified)?);
    if relative.as_os_str().is_empty() {
        return Err(unverified());
    }
    if relative.components().any(|c| !matches!(c, Component::Normal(_))) {
        return Err(PYTHON_LEAVES_INSTALLATION.into());
    }
    let python = fs::canonicalize(install.join(relative)).map_err(|_| unverified())?;
    if !python.starts_with(&install) {
        return Err(PYTHON_LEAVES_INSTALLATION.into());
    }
    if !python.is_file() {
        return Err(unverified());
    }
    Ok((install, python))
}

/// The worker's resolved configuration, or the reason it is refused. The
/// refusals are the same as before; only their reason is now kept.
pub(crate) fn resolve_worker(config: &Config, executable: &Path, module: &'static str, ready_schema: &'static str) -> Result<Resolved, String> {
    if !config.root.is_absolute() || !config.python_package_root.is_absolute() {
        return Err("data root and package root must be absolute paths".into());
    }
    let missing_module = || format!("package root has no {}.py", module.replace('.', "/"));
    let package = fs::canonicalize(&config.python_package_root).map_err(|_| missing_module())?;
    if !package.is_dir() || !package.join(format!("{}.py", module.replace('.', "/"))).is_file() {
        return Err(missing_module());
    }
    let installed_geometry = module == crate::geometry_service::MODULE && config.python.is_none();
    let python = match &config.python {
        Some(path) if path.is_absolute() => fs::canonicalize(path)
            .map_err(|_| "configured Python does not exist".to_string())?,
        Some(_) => return Err("configured Python must be an absolute path".into()),
        None if installed_geometry => crate::geometry_service::installed::python(executable)?,
        None => registered_python(executable)?.1,
    };
    if !python.is_file() {
        return Err("configured Python is not a file".into());
    }
    Ok(Resolved {
        root: config.root.clone(),
        package,
        python,
        module,
        ready_schema,
        installed_geometry,
    })
}

/// Raw HTTP reply; YAML and exported files are never decoded/re-encoded by Rust.
pub struct Reply {
    pub status: u16,
    pub content_type: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}
impl Reply {
    fn error(status: u16, message: &str) -> Self {
        Self {
            status,
            content_type: "application/yaml".into(),
            headers: BTreeMap::new(),
            body: format!("error: {message}\n").into_bytes(),
        }
    }
    fn unavailable() -> Self {
        Self::error(503, "Filter Designer is not available in this runtime")
    }
    fn worker_unavailable() -> Self {
        Self::error(503, "worker unavailable")
    }
}

#[derive(Deserialize)]
pub(crate) struct WireReply {
    id: u64,
    status: u16,
    content_type: String,
    headers: BTreeMap<String, String>,
    body_b64: String,
    /// Worker fact: some job thread is still executing (terminal state alone is not exit).
    #[serde(default)]
    occupied: Option<bool>,
}
impl WireReply {
    pub(crate) fn decode(self, id: u64) -> Option<Reply> {
        if self.id != id
            || !(200..=599).contains(&self.status)
            || self.content_type.is_empty()
            || self.content_type.len() > 256
            || self.content_type.contains(['\r', '\n', '\0'])
            || tiny_http::Header::from_bytes("Content-Type", self.content_type.as_str()).is_err()
        {
            return None;
        }
        let mut headers = BTreeMap::new();
        for (name, value) in self.headers {
            if value.len() > 4096
                || value.contains(['\r', '\n', '\0'])
                || tiny_http::Header::from_bytes(name.as_str(), value.as_str()).is_err()
            {
                return None;
            }
            // The worker repeats these host-owned policies; it cannot relax them.
            let canonical = match name.to_ascii_lowercase().as_str() {
                "cache-control" if value == "no-store" => continue,
                "x-content-type-options" if value == "nosniff" => continue,
                "vary" if value == "Accept" => "Vary",
                "content-disposition" => "Content-Disposition",
                _ => return None,
            };
            if headers.insert(canonical.into(), value).is_some() {
                return None;
            }
        }
        Some(Reply {
            status: self.status,
            content_type: self.content_type,
            headers,
            body: STANDARD.decode(self.body_b64).ok()?,
        })
    }
}

pub struct Service {
    config: Option<Resolved>,
    worker: Owner<process::Worker>,
    last_start: Option<Instant>,
    next_id: u64,
    closed: bool,
    startup_timeout: Duration,
    request_timeout: Duration,
    restart_interval: Duration,
    occupied: bool,
    uncertain_job: bool,
    last_poll: Option<Instant>,
    occupancy_interval: Duration,
}
impl Service {
    /// Resolve only the configured installation. No worker starts during admission.
    pub fn new(config: Option<Config>) -> Self {
        let resolved = config.as_ref().and_then(|c| {
            std::env::current_exe()
                .ok()
                .and_then(|exe| resolve(c, &exe))
        });
        Self::resolved(resolved)
    }
    fn resolved(config: Option<Resolved>) -> Self {
        Self {
            worker: Owner::new(config.is_some()),
            config,
            last_start: None,
            next_id: 0,
            closed: false,
            startup_timeout: STARTUP_TIMEOUT,
            request_timeout: REQUEST_TIMEOUT,
            restart_interval: RESTART_INTERVAL,
            occupied: false,
            uncertain_job: false,
            last_poll: None,
            occupancy_interval: OCCUPANCY_INTERVAL,
        }
    }
    /// Static admission for `/api/hello`; dependency imports are checked at startup.
    pub fn available(&self) -> bool {
        !self.closed
            && self.config.as_ref().is_some_and(|c| {
                c.python.is_absolute()
                    && c.python.is_file()
                    && c.package.is_dir()
                    && c.package.join("filter_designer_worker.py").is_file()
            })
    }
    /// Preserve executing or uncertain work during host idle shutdown and for other owners.
    pub fn busy(&self) -> bool {
        self.uncertain_job || self.occupied
    }
    /// Host-loop reconciliation while a job executes, with or without a browser polling it.
    pub fn poll(&mut self) {
        if !self.occupied || self.closed || self.worker.phase() != Phase::Running
            || self.last_poll.is_some_and(|t| t.elapsed() < self.occupancy_interval)
        {
            return;
        }
        self.last_poll = Some(Instant::now());
        let id = self.next_request_id();
        let probe = serde_json::json!({"id":id,"method":"OCCUPANCY","path":format!("{PREFIX}_occupancy"),
            "query":"","owner":PRINCIPAL,"content_type":"","body_b64":""});
        let occupied = self
            .worker
            .current_mut()
            .and_then(|w| w.exchange(&probe, OCCUPANCY_TIMEOUT))
            .and_then(|v| serde_json::from_value::<WireReply>(v).ok())
            .filter(|r| r.id == id)
            .and_then(|r| r.occupied);
        match occupied {
            Some(occupied) => self.occupied = occupied,
            None => self.fail_worker(false),
        }
    }
    fn next_request_id(&mut self) -> u64 {
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("worker request identity exhausted");
        self.next_id
    }
    fn fail_worker(&mut self, starting: bool) {
        let reaped = self.worker.current_mut().is_none_or(|w| w.close());
        // A reaped child's job threads ended with it; an unreaped one may still compute.
        if reaped {
            self.occupied = false;
            self.uncertain_job = false;
        } else {
            self.uncertain_job = true;
        }
        if starting {
            self.worker.startup_failed(reaped);
        } else if reaped {
            self.worker.retire_failed();
        } else {
            self.worker.poison();
        }
    }
    fn start(&mut self) -> bool {
        if self.worker.phase() == Phase::Running {
            return true;
        }
        if self.worker.phase() == Phase::CompletionUnknown {
            return false;
        }
        if self
            .last_start
            .is_some_and(|t| t.elapsed() < self.restart_interval)
        {
            return false;
        }
        self.worker = Owner::new(true);
        if self.worker.begin().is_err() {
            return false;
        }
        self.last_start = Some(Instant::now());
        let Some(config) = &self.config else {
            return false;
        };
        if let Ok(worker) = process::Worker::spawn(config) {
            if self.worker.attach(worker).is_err() {
                return false;
            }
            let ready = self
                .worker
                .current_mut()
                .is_some_and(|w| w.ready(self.startup_timeout));
            if ready && self.worker.ready().is_ok() {
                return true;
            }
        }
        self.fail_worker(true);
        false
    }
    /// Forward a bounded raw request using the host's single desktop principal.
    pub fn request(&mut self, method: &str, url: &str, content_type: &str, body: &[u8]) -> Reply {
        if !matches!(method, "GET" | "POST") {
            return Reply::error(405, "method refused");
        }
        if body.len() > MAX_REQUEST_BYTES {
            return Reply::error(413, "Request body is too large");
        }
        let (path, query) = url.split_once('?').unwrap_or((url, ""));
        if !path.starts_with(PREFIX) {
            return Reply::error(404, "Unknown Filter Designer route");
        }
        if url.len() > 8192 || content_type.len() > 1024 {
            return Reply::error(400, "Request metadata is too large");
        }
        if !self.available() {
            return Reply::unavailable();
        }
        if !self.start() {
            return Reply::worker_unavailable();
        }
        let id = self.next_request_id();
        let request = serde_json::json!({"id":id,"method":method,"path":path,"query":query,
            "owner":PRINCIPAL,"content_type":content_type,"body_b64":STANDARD.encode(body)});
        let reply = self
            .worker
            .current_mut()
            .and_then(|w| w.exchange(&request, self.request_timeout))
            .and_then(|v| serde_json::from_value::<WireReply>(v).ok())
            .and_then(|r| {
                let occupied = r.occupied;
                r.decode(id).map(|reply| (reply, occupied))
            });
        match reply {
            Some((reply, occupied)) => {
                // An admitted job is executing until the worker says otherwise.
                self.occupied = occupied.unwrap_or(self.occupied || reply.status == 202);
                self.last_poll = Some(Instant::now());
                reply
            }
            None => {
                self.fail_worker(false);
                Reply::worker_unavailable()
            }
        }
    }
    /// Read HTTP bytes before any YAML parsing, enforcing declared and streamed bounds.
    pub fn http(&mut self, request: &mut tiny_http::Request) -> Reply {
        if request.body_length().is_some_and(|n| n > MAX_REQUEST_BYTES) {
            return Reply::error(413, "Request body is too large");
        }
        let mut body = Vec::new();
        if request
            .as_reader()
            .take(MAX_REQUEST_BYTES as u64 + 1)
            .read_to_end(&mut body)
            .is_err()
        {
            return Reply::error(400, "Cannot read request body");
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
    /// Close stdin, allow orderly worker cleanup, then kill/reap only this child.
    pub fn close(&mut self) -> bool {
        self.closed = true;
        let reaped = self.worker.current_mut().is_none_or(|w| w.close());
        self.worker.closed(reaped);
        if reaped {
            self.occupied = false;
            self.uncertain_job = false;
        }
        reaped
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        self.close();
    }
}
