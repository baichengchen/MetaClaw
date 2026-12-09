//! Desktop transport for the imported-HFSS source owner.
//!
//! Browser requests contain bytes and typed changes, never server paths or
//! executables. Native work keeps the source lease on one owned thread. Durable
//! HTTP intents and the source service's native reservations are independent:
//! restarting this bridge never re-dispatches either an import or a sync.
use crate::rfic_service::designer::{self, NativeAdapterConfig, Service};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread::JoinHandle,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub const PREFIX: &str = "/api/designer/";
pub const REQUEST_LIMIT: usize = 12 * 1024 * 1024;
pub const UPLOAD_LIMIT: usize = 8 * 1024 * 1024;
const MAX_JOBS: usize = 512;
const STORAGE_LIMIT: u64 = 1024 * 1024 * 1024;
const OUTCOME_RESERVE: u64 = 32 * 1024 * 1024;
mod corpus;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    #[serde(default)]
    pub browser_origin: Option<String>,
    #[serde(default)]
    pub native: Option<NativeAdapterConfig>,
    #[serde(default)]
    pub native_config_path: Option<PathBuf>,
    /// Trusted local runtime configuration, never accepted in a browser request.
    #[serde(default)]
    pub model: Option<crate::lens_model::Selection>,
    /// Optional Filter Designer worker binding; the HFSS bridge ignores this field.
    #[serde(default)]
    pub filter_designer: Option<crate::filter_designer_service::Config>,
}
#[derive(Debug)]
pub struct Error {
    pub status: u16,
    pub message: String,
    pub code: Option<&'static str>,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Error {}
impl From<String> for Error {
    fn from(message: String) -> Self {
        Self {
            status: 422,
            message,
            code: None,
        }
    }
}
impl From<&str> for Error {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}
impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        error.to_string().into()
    }
}
impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Self {
        error.to_string().into()
    }
}
pub type Result<T> = std::result::Result<T, Error>;
fn busy_error() -> Error {
    Error {
        status: 409,
        message: "An owned native or model operation is active; poll its exact request".into(),
        code: None,
    }
}
fn missing_job() -> Error {
    Error {
        status: 404,
        message: "No admitted designer HTTP job exists for this exact operation ID".into(),
        code: Some("designer_job_not_found"),
    }
}
/// Diagnostic text can include vendor tracebacks and local paths. Preserve the
/// useful reason around a path, while keeping its local spelling in retained logs.
/// User notes, instructions and numerical values do not use this projection.
pub fn public_error(text: &str) -> String {
    let chars = text.char_indices().collect::<Vec<_>>();
    let mut output = String::new();
    let mut copied = 0;
    let mut i = 0;
    while i < chars.len() {
        let (at, c) = chars[i];
        let boundary =
            i == 0 || chars[i - 1].1.is_whitespace() || "\"'([=:".contains(chars[i - 1].1);
        let windows = c.is_ascii_alphabetic()
            && chars.get(i + 1).is_some_and(|(_, c)| *c == ':')
            && chars
                .get(i + 2)
                .is_some_and(|(_, c)| matches!(c, '/' | '\\'));
        let unc = c == '\\' && chars.get(i + 1).is_some_and(|(_, c)| *c == '\\');
        let unix = c == '/'
            && chars
                .get(i + 1)
                .is_some_and(|(_, c)| c.is_alphabetic() || matches!(c, '_' | '.'));
        let file_uri = text[at..]
            .get(..7)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("file://"));
        if boundary && (windows || unc || unix || file_uri) {
            output.push_str(&text[copied..at]);
            output.push_str("[local path]");
            let quote = i
                .checked_sub(1)
                .and_then(|n| matches!(chars[n].1, '"' | '\'').then_some(chars[n].1));
            let mut parentheses = 0usize;
            i += 1;
            while i < chars.len() {
                let c = chars[i].1;
                if quote.is_some_and(|q| c == q)
                    || "\r\n".contains(c)
                    || (quote.is_none()
                        && ("\"'<>;|".contains(c) || (c == ')' && parentheses == 0)))
                {
                    break;
                }
                if quote.is_none() && chars[i].1.is_whitespace() {
                    // A component can contain several words and parentheses,
                    // e.g. Program Files (x86). Look through the whole component
                    // for its next separator, stopping at diagnostic prose.
                    if !path_component_continues(&text[chars[i].0..]) {
                        break;
                    }
                }
                if c == '(' {
                    parentheses += 1;
                } else if c == ')' {
                    parentheses = parentheses.saturating_sub(1);
                }
                i += 1;
            }
            copied = chars.get(i).map_or(text.len(), |(at, _)| *at);
        } else {
            i += 1;
        }
    }
    output.push_str(&text[copied..]);
    output
}
fn path_component_continues(tail: &str) -> bool {
    let line = tail.split(['\r', '\n']).next().unwrap_or_default();
    for token in line.split_whitespace() {
        let lower = token.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "because"
                | "but"
                | "after"
                | "before"
                | "while"
                | "when"
                | "failed"
                | "fails"
                | "cannot"
                | "could"
                | "was"
                | "is"
                | "does"
                | "did"
                | "with"
                | "without"
                | "see"
        ) || lower.starts_with("http://")
            || lower.starts_with("https://")
        {
            return false;
        }
        for c in token.chars() {
            if "\"'<>\r\n;|".contains(c) {
                return false;
            }
            if matches!(c, '/' | '\\') {
                return true;
            }
        }
    }
    false
}
fn diagnostic_payload(value: &mut Value) {
    match value {
        Value::String(text) => *text = public_error(text),
        Value::Array(values) => values.iter_mut().for_each(diagnostic_payload),
        Value::Object(values) => values.values_mut().for_each(diagnostic_payload),
        _ => {}
    }
}
pub struct Reply {
    pub status: u16,
    pub value: Value,
}
/// Browser-facing projection. Native paths, source anchors, launcher arguments
/// and complete reports remain in the local evidence owner. Observations are
/// current geometry only when the verified physical revision matches.
pub fn public_payload(mut value: Value) -> Value {
    if value["schema"] == "metaclaw.designer-service-project/1" {
        let native = &value["native"];
        let current = native["status"] == "verified"
            && native["physical_revision"] == value["snapshot"]["physical_revision"]
            && native["verified_binding"]["physical_revision"]
                == value["snapshot"]["physical_revision"]
            && native["settlement"]["report"]["observed"]["schema"]
                == "metaclaw.designer-native-facts/1";
        let observed = if current {
            native["settlement"]["report"]["observed"].clone()
        } else {
            Value::Null
        };
        let projected = json!({"status":native["status"],"physical_revision":native["physical_revision"],
            "verified_binding":native["verified_binding"],
            "pending_operation":native.get("operation").or(native.get("pending_operation"))
                .map(|v|json!({"operation_id":v["operation_id"],"expected_revision":v["expected_revision"]})),
            "observation_context":{"status":if current{"verified_current_physics"}else{"unavailable"},
                "source_revision":native["verified_binding"]["source_revision"],
                "current_source_revision":value["snapshot"]["revision"],
                "physical_revision":value["snapshot"]["physical_revision"],"facts":observed},
            "settlement":{"report":{"status":native["settlement"]["report"]["status"],
                "error":native["settlement"]["report"]["error"],
                "cleanup_verified":native["settlement"]["report"]["cleanup_verified"],
                "original_preserved":native["settlement"]["report"]["original_preserved"],
                "observed":observed}},
            "scientific_qualification":false});
        value["native"] = projected;
    }
    match &mut value {
        Value::Object(map) => {
            for key in [
                "source_path",
                "source_snapshot_path",
                "evidence_path",
                "output_directory",
                "baseline_facts_path",
                "native_output_path",
                "report_path",
                "source_base64",
                "source_anchor",
                "baseline_anchor",
                "adapter_config",
                "adapter_request",
                "worker_spec",
                "run_directory",
                "python",
                "python_package_root",
                "allowed_source_roots",
                "native_definition",
            ] {
                map.remove(key);
            }
            // Full native import refusal reports do not provide a current project
            // shape and may include process launch configuration.
            if map.get("schema").and_then(Value::as_str)
                == Some("metaclaw.designer-native-import-outcome/1")
            {
                let report = map.remove("report").unwrap_or(Value::Null);
                map.insert("failure".into(),json!({"status":report["status"],"error":report["error"],
                    "cleanup_verified":report["cleanup_verified"],"original_preserved":report["original_preserved"]}));
            }
            for (key, child) in map.iter_mut() {
                // Note names are user-defined dictionary keys, not transport
                // metadata. A note called "python" must survive projection.
                if key == "notes" {
                    continue;
                }
                // Native source-stamp metadata is not an operator note or a
                // geometry fact. Its remaining numeric fields may be retained,
                // but the absolute input filename belongs only to local evidence.
                if key == "source_stamp"
                    && let Value::Object(stamp) = child {
                        stamp.remove("path");
                    }
                *child = public_payload(child.take());
                if matches!(
                    key.as_str(),
                    "error"
                        | "reason"
                        | "message"
                        | "message_prefix"
                        | "native_unavailable_reason"
                        | "native_message"
                        | "worker_message"
                        | "release_message"
                        | "release_error"
                        | "wait_error"
                ) {
                    diagnostic_payload(child);
                }
            }
        }
        Value::Array(items) => {
            for child in items {
                *child = public_payload(child.take());
            }
        }
        _ => {}
    }
    value
}
/// Browser JSON encodes an integral f64 such as 8.0 as 8. Accept that exact,
/// lossless representation change only within JavaScript's safe integer range.
/// Do not round large integers or weaken object, array, type or value checks.
fn browser_json_equal(actual: &Value, retained: &Value) -> bool {
    if actual == retained {
        return true;
    }
    match (actual, retained) {
        (Value::Number(a), Value::Number(b)) if a.is_f64() != b.is_f64() => {
            let (float, integer) = if a.is_f64() { (a, b) } else { (b, a) };
            integer.as_i64().is_some_and(|integer| {
                const MAX_SAFE_INTEGER: i64 = 9_007_199_254_740_991;
                (-MAX_SAFE_INTEGER..=MAX_SAFE_INTEGER).contains(&integer)
                    && float.as_f64() == Some(integer as f64)
            })
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| browser_json_equal(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter().all(|(key, value)| {
                    b.get(key)
                        .is_some_and(|retained| browser_json_equal(value, retained))
                })
        }
        _ => false,
    }
}
impl Reply {
    fn ok(value: Value) -> Self {
        Self { status: 200, value }
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Intent {
    schema: String,
    operation_id: String,
    project_id: String,
    action: String,
    request: Value,
    native_request: Value,
    created_at_unix_ms: u128,
}
struct Job {
    intent: Intent,
    directory: PathBuf,
    records: Vec<(PathBuf, Vec<u8>)>,
    outcome: Option<Value>,
}
struct Active {
    id: String,
    worker: JoinHandle<(Service, std::result::Result<Value, String>)>,
}
pub struct Bridge {
    config: Config,
    origin: String,
    service: Option<Service>,
    models: designer::model::ModelService,
    jobs: BTreeMap<String, Job>,
    active: Option<Active>,
    cached_list: Value,
    cached_project: Option<Value>,
    failed: bool,
    native_error: Option<String>,
    lease: File,
}

fn now() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}
fn identifier(value: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("Designer transport identifiers must be 1–128 ASCII letters, digits, underscores or hyphens".into());
    }
    Ok(())
}
fn read(path: &Path) -> Result<Value> {
    designer::read_document(path).map_err(Into::into)
}
fn local_entry_error(mut error: Error, path: &Path) -> Error {
    // The optional-owner failure receipt is local. Browser diagnostics remove
    // this quoted path, while the operator can locate the exact damaged entry.
    let name = path
        .to_string_lossy()
        .chars()
        .take(2048)
        .collect::<String>();
    error.message = format!("{} at \"{name}\"", error.message);
    error
}
fn persist(path: &Path, value: &impl Serialize) -> Result<Vec<u8>> {
    crate::atomic_json_new(path, value).map_err(|e| Error::from(e.to_string()))?;
    Ok(fs::read(path)?)
}
fn no_links(path: &Path) -> Result<()> {
    crate::field_view::no_links(path).map_err(|e| e.to_string().into())
}
fn directory(path: &Path) -> Result<()> {
    let mut existing = path;
    while !existing.exists() {
        existing = existing
            .parent()
            .ok_or("Designer HTTP path has no existing parent")?;
    }
    no_links(existing)?;
    fs::create_dir_all(path)?;
    no_links(path)
}
fn storage_bytes(path: &Path, count: &mut usize) -> Result<u64> {
    no_links(path)?;
    let mut bytes = 0u64;
    for entry in fs::read_dir(path)? {
        *count += 1;
        if *count > 10_000 {
            return Err("Designer HTTP storage file bound exceeded".into());
        }
        let entry = entry?;
        no_links(&entry.path())?;
        let metadata = entry.metadata()?;
        bytes = bytes
            .checked_add(if metadata.is_dir() {
                storage_bytes(&entry.path(), count)?
            } else if metadata.is_file() {
                metadata.len()
            } else {
                return Err("Unsupported designer transport storage entry".into());
            })
            .ok_or("Designer storage count overflow")?;
    }
    Ok(bytes)
}
impl Job {
    fn verify(&self) -> Result<()> {
        no_links(&self.directory)?;
        for (path, expected) in &self.records {
            no_links(path)?;
            if fs::metadata(path)?.len() != expected.len() as u64 || fs::read(path)? != *expected {
                return Err("Designer HTTP immutable receipt changed outside its owner".into());
            }
        }
        Ok(())
    }
    fn public(&self, active: bool) -> Value {
        json!({"schema":"metaclaw.designer-http-job/1","job_id":self.intent.operation_id,
            "project_id":self.intent.project_id,"action":self.intent.action,
            "created_at_unix_ms":self.intent.created_at_unix_ms,
            "status":if active {json!("running")} else {self.outcome.as_ref().map(|v|v["status"].clone()).unwrap_or(json!("interrupted"))},
            "result":self.outcome.as_ref().map(|v|v["result"].clone()),
            "error":self.outcome.as_ref().map(|v|v["error"].clone()),
            "automatic_redispatch":false,"reconcile_available":!active && self.unresolved()})
    }
    fn unresolved(&self) -> bool {
        self.outcome.as_ref().is_none_or(|v| {
            v["status"] == "interrupted"
                || matches!(
                    v["result"]["native"]["status"].as_str(),
                    Some("pending" | "unknown")
                )
                || v["result"]["status"] == "unknown"
        })
    }
}

impl Bridge {
    pub fn open(mut config: Config, local_origin: &str) -> Result<Self> {
        if !config.root.is_absolute() {
            return Err("Designer HTTP root must be absolute".into());
        }
        if config.native.is_some() && config.native_config_path.is_some() {
            return Err("Configure one trusted native adapter source, not two".into());
        }
        let mut native_error = None;
        if let Some(path) = &config.native_config_path {
            let result = if path.is_absolute() {
                read(path).and_then(|value| serde_json::from_value(value).map_err(Into::into))
            } else {
                Err(Error::from(
                    "Native adapter configuration path must be absolute",
                ))
            };
            match result {
                Ok(native) => config.native = Some(native),
                Err(error) => native_error = Some(error.to_string()),
            }
        }
        if config.native.as_ref().is_some_and(|native| {
            !native.python.is_absolute()
                || !native.python.is_file()
                || !native.python_package_root.is_absolute()
                || !native
                    .python_package_root
                    .join("hfss_designer/native.py")
                    .is_file()
                || !native
                    .python_package_root
                    .join("hfss_designer/inspect_upload.py")
                    .is_file()
        }) {
            native_error =
                Some("Configured Python or packaged HFSS designer adapter is unavailable".into());
            config.native = None;
        }
        directory(&config.root)?;
        let lock = config.root.join("http-owner.lock");
        no_links(&config.root)?;
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock)?;
        lease
            .try_lock()
            .map_err(|_| Error::from("Another HTTP owner holds this imported-HFSS workspace"))?;
        let origin = config
            .browser_origin
            .clone()
            .unwrap_or_else(|| local_origin.to_owned());
        let identity =
            json!({"schema":"metaclaw.designer-http-namespace/1","browser_origin":origin});
        let identity_path = config.root.join("DESIGNER_HTTP.json");
        if identity_path.exists() {
            if read(&identity_path)? != identity {
                return Err("Designer HTTP namespace belongs to another browser origin".into());
            }
        } else {
            persist(&identity_path, &identity)?;
        }
        for name in [
            "projects",
            "jobs",
            "uploads",
            "model-proposals",
            "job-staging",
        ] {
            directory(&config.root.join(name))?;
        }
        if let Some(native) = config.native.as_mut() {
            let uploads = fs::canonicalize(config.root.join("uploads"))?;
            if !native.allowed_source_roots.contains(&uploads) {
                native.allowed_source_roots.push(uploads);
            }
        }
        let mut service = Service::open(designer::Config {
            root: config.root.join("projects"),
        })?;
        let cached_list = service.list()?;
        let models = designer::model::ModelService::open(config.root.join("model-proposals"))?;
        let mut jobs = BTreeMap::new();
        for entry in fs::read_dir(config.root.join("jobs"))? {
            let entry = entry?;
            let entry_path = entry.path();
            let (id, job) = (|| -> Result<(String, Job)> {
                let id = entry
                    .file_name()
                    .to_str()
                    .ok_or("Non-text designer job name")?
                    .to_owned();
                identifier(&id)?;
                if !entry.file_type()?.is_dir() {
                    return Err("Designer job receipt must be a directory".into());
                }
                no_links(&entry.path())?;
                let path = entry.path().join("intent.json");
                let intent: Intent = serde_json::from_value(
                    read(&path).map_err(|error| local_entry_error(error, &path))?,
                )
                .map_err(|error| local_entry_error(error.into(), &path))?;
                if intent.schema != "metaclaw.designer-http-intent/1"
                    || intent.operation_id != id
                    || !matches!(intent.action.as_str(), "import-upload" | "native-sync")
                    || intent.native_request["operation_id"] != id
                {
                    return Err("Designer HTTP job intent identity differs".into());
                }
                identifier(&intent.project_id)?;
                let mut job = Job {
                    intent,
                    directory: entry.path(),
                    records: vec![(path.clone(), fs::read(path)?)],
                    outcome: None,
                };
                let mut outcomes = fs::read_dir(&job.directory)?
                    .collect::<std::result::Result<Vec<_>, _>>()?
                    .into_iter()
                    .map(|x| x.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|v| v.to_str())
                            .is_some_and(|s| s.starts_with("outcome-"))
                    })
                    .collect::<Vec<_>>();
                outcomes.sort();
                for (n, path) in outcomes.iter().enumerate() {
                    if path.file_name().and_then(|v| v.to_str())
                        != Some(format!("outcome-{n:04}.json").as_str())
                    {
                        return Err("Designer HTTP outcome sequence differs".into());
                    }
                    let outcome = read(path).map_err(|error| local_entry_error(error, path))?;
                    if outcome["operation_id"] != id
                        || !matches!(
                            outcome["status"].as_str(),
                            Some("completed" | "failed" | "interrupted")
                        )
                    {
                        return Err("Designer HTTP outcome identity differs".into());
                    }
                    job.records.push((path.clone(), fs::read(path)?));
                    job.outcome = Some(outcome);
                }
                Ok((id, job))
            })()
            .map_err(|error| local_entry_error(error, &entry_path))?;
            if jobs.insert(id, job).is_some() || jobs.len() > MAX_JOBS {
                return Err("Designer HTTP job allowance exceeded".into());
            }
        }
        Ok(Self {
            config,
            origin,
            service: Some(service),
            models,
            jobs,
            active: None,
            cached_list,
            cached_project: None,
            failed: false,
            native_error,
            lease,
        })
    }
    pub fn origin(&self) -> &str {
        &self.origin
    }
    pub fn busy(&self) -> bool {
        self.active.is_some() || self.models.transport_active()
    }
    pub fn unresolved(&self) -> bool {
        self.models.unresolved()
            || self.jobs.values().any(Job::unresolved)
            || self.cached_list.as_array().is_some_and(|items| {
                items.iter().any(|item| {
                    matches!(item["native_status"].as_str(), Some("pending" | "unknown"))
                })
            })
    }
    pub fn poll(&mut self) -> Result<()> {
        if self.active.as_ref().is_some_and(|a| a.worker.is_finished()) {
            let active = self.active.take().unwrap();
            match active.worker.join() {
                Ok((service, result)) => {
                    self.service = Some(service);
                    self.cached_list = self.service()?.list()?;
                    self.finish(&active.id, result)?;
                }
                Err(_) => {
                    self.service = Some(Service::open(designer::Config {
                        root: self.config.root.join("projects"),
                    })?);
                    self.finish_interrupted(&active.id,"Owned native dispatcher thread failed; exact native reconciliation is required")?;
                }
            }
            self.cached_list = self
                .service
                .as_mut()
                .ok_or("Designer source owner missing")?
                .list()?;
            self.cached_project = None;
        }
        if let Some(service) = self.service.as_mut() {
            self.models.poll(service)?;
        }
        Ok(())
    }
    fn finish_interrupted(&mut self, id: &str, error: &str) -> Result<()> {
        self.save_outcome(
            id,
            json!({"schema":"metaclaw.designer-http-outcome/1","operation_id":id,
            "status":"interrupted","result":null,"error":error,"completed_at_unix_ms":now()}),
        )
    }
    fn finish(&mut self, id: &str, result: std::result::Result<Value, String>) -> Result<()> {
        let (status, value, error) = match result {
            Ok(value) => {
                let native = value["native"]["status"]
                    .as_str()
                    .or(value["status"].as_str());
                let status = match native {
                    Some("verified") => "completed",
                    Some("unknown" | "pending") => "interrupted",
                    _ => "failed",
                };
                (status, public_payload(value), Value::Null)
            }
            Err(error) => (
                // An API failure cannot establish that native work stopped.
                "interrupted",
                Value::Null,
                json!(error.chars().take(8192).collect::<String>()),
            ),
        };
        self.save_outcome(
            id,
            json!({"schema":"metaclaw.designer-http-outcome/1","operation_id":id,
            "status":status,"result":value,"error":error,"completed_at_unix_ms":now()}),
        )
    }
    fn save_outcome(&mut self, id: &str, outcome: Value) -> Result<()> {
        let job = self
            .jobs
            .get_mut(id)
            .ok_or("Unknown designer HTTP operation")?;
        job.verify()?;
        // Repeating the same evidence-only reconciliation is a read. Keep its
        // first retained clock instead of exhausting the bounded outcome journal.
        if let Some(previous) = &job.outcome {
            let mut comparable = outcome.clone();
            comparable["completed_at_unix_ms"] = previous["completed_at_unix_ms"].clone();
            if comparable == *previous {
                return Ok(());
            }
        }
        if job.records.len() > 65 {
            return Err("Designer reconciliation attempt bound exhausted".into());
        }
        let path = job
            .directory
            .join(format!("outcome-{:04}.json", job.records.len() - 1));
        match persist(&path, &outcome) {
            Ok(raw) => {
                job.records.push((path, raw));
                job.outcome = Some(outcome);
                Ok(())
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }
    fn service(&mut self) -> Result<&mut Service> {
        self.service.as_mut().ok_or_else(busy_error)
    }
    fn admit_write(&self) -> Result<()> {
        if self.failed {
            return Err("Designer HTTP storage needs reconciliation; writes are disabled".into());
        }
        if self.busy() {
            return Err(busy_error());
        }
        Ok(())
    }
    fn native_config(&self) -> Result<NativeAdapterConfig> {
        self.config
            .native
            .clone()
            .ok_or_else(|| Error::from("Native HFSS adapter is not configured by this runtime"))
    }
    fn storage_admission(&self, extra: u64) -> Result<()> {
        let mut count = 0;
        let bytes = storage_bytes(&self.config.root.join("jobs"), &mut count)?
            .saturating_add(storage_bytes(
                &self.config.root.join("uploads"),
                &mut count,
            )?)
            .saturating_add(storage_bytes(
                &self.config.root.join("job-staging"),
                &mut count,
            )?);
        if bytes.saturating_add(extra).saturating_add(OUTCOME_RESERVE) > STORAGE_LIMIT {
            return Err("Designer HTTP retained upload/job allowance exhausted".into());
        }
        Ok(())
    }
    pub fn dispatch(
        &mut self,
        path: &str,
        post: bool,
        request: Value,
        selection: Option<crate::lens_model::Selection>,
    ) -> Result<Reply> {
        self.poll()?;
        let tail = path
            .strip_prefix(PREFIX)
            .ok_or("Unsupported designer route")?;
        if tail.contains('?') || tail.contains('%') || tail.contains('\\') {
            return Err("Designer route must use exact identifiers".into());
        }
        let selection = self.config.model.clone().or(selection);
        if tail == "capabilities" && !post {
            let core = if let Some(service) = self.service.as_ref() {
                service.capabilities()
            } else {
                Value::Null
            };
            return Ok(Reply::ok(
                json!({"schema":"metaclaw.designer-http-capabilities/1","available":true,
                "native_import":self.config.native.is_some(),"inspect_upload":self.config.native.is_some(),
                "native_unavailable_reason":self.native_error,
                "max_upload_bytes":UPLOAD_LIMIT,"native_busy":self.active.is_some(),"unresolved_native":self.unresolved(),
                "typed_preview":true,"selective_undo":true,"persistent_tasks":true,
                "corpus":self.corpus_capabilities(),
                "model":self.models.capabilities(selection.as_ref(),None),"core":core}),
            ));
        }
        if tail == "corpus" || tail.starts_with("corpus/") {
            return self.corpus_dispatch(tail.strip_prefix("corpus").unwrap().trim_start_matches('/'), post, request);
        }
        if tail == "projects" && !post {
            if self.active.is_none() {
                self.cached_list = self.service()?.list()?;
            }
            return Ok(Reply::ok(
                json!({"projects":self.cached_list,"native_busy":self.active.is_some(),
                "cached":self.active.is_some()}),
            ));
        }
        if tail == "jobs" && !post {
            let values = self
                .jobs
                .iter()
                .map(|(id, job)| job.public(self.active.as_ref().is_some_and(|a| a.id == *id)))
                .collect::<Vec<_>>();
            return Ok(Reply::ok(json!({"jobs":values})));
        }
        if let Some(tail) = tail.strip_prefix("jobs/") {
            let (id, action) = tail.split_once('/').unwrap_or((tail, ""));
            identifier(id)?;
            if let Some(job) = self.jobs.get(id) {
                job.verify()?;
            } else {
                // A new, partial or inaccessible directory is not proof that a
                // request was never admitted. Do not let the browser discard it.
                match fs::symlink_metadata(self.config.root.join("jobs").join(id)) {
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        return Err(missing_job());
                    }
                    Err(error) => return Err(error.into()),
                    Ok(_) => return Err("Designer job storage changed outside its owner; exact recovery is required".into()),
                }
            }
            if !post && action.is_empty() {
                return Ok(Reply::ok(
                    self.jobs[id].public(self.active.as_ref().is_some_and(|a| a.id == id)),
                ));
            }
            if post && action == "reconcile" {
                if request != json!({}) {
                    return Err("Job reconciliation accepts an empty body only".into());
                }
                return self.reconcile_job(id);
            }
            return Err("Unsupported designer job action".into());
        }
        if post && tail == "inspect-upload" {
            self.admit_write()?;
            return self.inspect_upload(&request).map(Reply::ok);
        }
        if post && tail == "import-upload" {
            return self.start_import(request);
        }
        let tail = tail
            .strip_prefix("projects/")
            .ok_or("Unsupported designer route")?;
        let (project, action) = tail.split_once('/').unwrap_or((tail, ""));
        identifier(project)?;
        if let Some(model_action) = action.strip_prefix("model/") {
            return self.model_dispatch(project, model_action, post, request, selection);
        }
        if !post {
            if action.is_empty()
                && self.active.is_some()
                && let Some(value) = self
                    .cached_project
                    .as_ref()
                    .filter(|v| v["snapshot"]["project_id"] == project)
            {
                let mut value = value.clone();
                value["cached"] = json!(true);
                value["native_busy"] = json!(true);
                return Ok(Reply::ok(value));
            }
            let service = self.service()?;
            return match action {
                "" => service.get(project),
                "history" => service.history(project),
                "context" => service.context(
                    project,
                    &json!({"max_bytes":1024*1024,"task_ids":[],"resource_ids":[]}),
                ),
                _ => Err("Unsupported designer read route".into()),
            }
            .map(Reply::ok)
            .map_err(Into::into);
        }
        if action == "native-sync" {
            return self.start_sync(project, request);
        }
        if action == "native-reconcile"
            && let Some(id) = request["operation_id"].as_str()
            && let Some(job) = self.jobs.get(id)
        {
            if job.intent.project_id != project || job.intent.native_request != request {
                return Err("Native reconciliation differs from its retained HTTP intent".into());
            }
            let id = id.to_owned();
            return self.reconcile_job(&id);
        }
        self.admit_write()?;
        let service = self.service()?;
        match action {
            "transact-preview" => service.preview_transaction(project, &request),
            "transact" => service.transact(project, &request),
            "undo-preview" => service.preview_undo(project, &request),
            "undo-commit" => service.commit_undo(project, &request),
            "native-reconcile" => service.native_reconcile(project, &request),
            _ => Err("Unsupported designer write route".into()),
        }
        .map(Reply::ok)
        .map_err(Into::into)
    }
    fn model_dispatch(
        &mut self,
        project: &str,
        action: &str,
        post: bool,
        request: Value,
        selection: Option<crate::lens_model::Selection>,
    ) -> Result<Reply> {
        if self.active.is_some() {
            return Err(busy_error());
        }
        let (action, id) = action.split_once('/').unwrap_or((action, ""));
        if post && matches!(action, "cancel" | "preview" | "reconcile") && request != json!({}) {
            return Err("Model cancel, preview and reconcile accept an empty body only".into());
        }
        let corpus = if post && action == "propose" && id.is_empty()
            && !self.models.contains_request(request["request_id"].as_str().unwrap_or(""))?
        {
            self.retrieve_corpus(project, request["instruction"].as_str().unwrap_or(""),
                selection.as_ref().ok_or("Select an installed local model first")?)?
        } else {
            Value::Null
        };
        let current_corpus = if post && matches!(action, "preview" | "apply") {
            let retained = self.models.get(project, id, &self.origin)?;
            if designer::model::corpus_context_binding(&retained["corpus_context"]) && retained["status"] != "applied" {
                Some(self.current_corpus()?)
            } else { None }
        } else { None };
        let service = self.service.as_mut().ok_or_else(busy_error)?;
        let result = match (post, action) {
            (true, "propose") if id.is_empty() => {
                if request["project_id"] != project {
                    return Err("Model project differs from the pinned route".into());
                }
                self.models.dispatch_with_corpus(
                    service,
                    request,
                    selection.ok_or("Select an installed local model first")?,
                    &self.origin,
                    corpus,
                )?
            }
            (false, "capabilities") if id.is_empty() => {
                service.get(project)?;
                self.models.capabilities(selection.as_ref(), None)
            }
            (false, "list" | "history") if id.is_empty() => {
                self.models.list(project, &self.origin)?
            }
            (false, "status") => {
                identifier(id)?;
                if !self.models.contains_request(id)? {
                    return Err(Error {
                        status: 404,
                        message: "No admitted model request exists for this exact request ID"
                            .into(),
                        code: Some("model_request_not_found"),
                    });
                }
                self.models.get(project, id, &self.origin)?
            }
            (true, "cancel") => self.models.cancel(project, id, &self.origin)?,
            (true, "reconcile") => self.models.reconcile(project, id, &self.origin)?,
            (true, "preview") => self.models.preview_with_corpus(service, project, id, &self.origin, current_corpus.as_ref())?,
            (true, "apply") => {
                let retained = self.models.get(project, id, &self.origin)?;
                if !browser_json_equal(
                    &request["preview"],
                    &public_payload(retained["preview"].clone()),
                ) {
                    return Err("Apply must confirm the exact displayed retained preview".into());
                }
                let mut confirmed = request;
                confirmed["preview"] = retained["preview"].clone();
                self.models
                    .apply_with_corpus(service, project, id, confirmed, &self.origin, current_corpus.as_ref())?
            }
            _ => return Err("Unsupported designer model route".into()),
        };
        Ok(Reply {
            status: if action == "propose" { 202 } else { 200 },
            value: result,
        })
    }
    fn stage_upload(&mut self, id: &str, filename: &str, encoded: &str) -> Result<PathBuf> {
        identifier(id)?;
        if filename.len() > 256
            || filename.contains(['/', '\\', '\0'])
            || !filename.to_ascii_lowercase().ends_with(".aedt")
        {
            return Err("Select a plain-text .aedt project file".into());
        }
        if encoded.len() > UPLOAD_LIMIT.div_ceil(3) * 4 {
            return Err("HFSS upload exceeds 8 MiB".into());
        }
        let bytes = STANDARD
            .decode(encoded)
            .map_err(|_| Error::from("HFSS upload is not canonical base64"))?;
        if bytes.is_empty() || bytes.len() > UPLOAD_LIMIT || STANDARD.encode(&bytes) != encoded {
            return Err("HFSS upload bytes are empty, oversized or noncanonical".into());
        }
        let root = self.config.root.join("uploads").join(id);
        let source = root.join("source.aedt");
        let manifest = json!({"schema":"metaclaw.designer-upload/1","filename":filename,"source_bytes":bytes.len()});
        if root.exists() {
            no_links(&root)?;
            if read(&root.join("UPLOAD.json"))? != manifest || fs::read(&source)? != bytes {
                return Err("Upload identity already names different or incomplete bytes; choose a new operation ID".into());
            }
            return Ok(source);
        }
        self.storage_admission(bytes.len() as u64 + 1024)?;
        fs::create_dir(&root)?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&source)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        persist(&root.join("UPLOAD.json"), &manifest)?;
        Ok(source)
    }
    fn inspect_upload(&mut self, request: &Value) -> Result<Value> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Scan {
            operation_id: String,
            filename: String,
            source_base64: String,
        }
        let query: Scan = serde_json::from_value(request.clone())?;
        let config = self.native_config()?;
        let source =
            self.stage_upload(&query.operation_id, &query.filename, &query.source_base64)?;
        let output = source.parent().unwrap().join("DISCOVERY.json");
        if output.exists() {
            return read(&output);
        }
        let stdout = source.parent().unwrap().join("scan.stdout.log");
        let stderr = source.parent().unwrap().join("scan.stderr.log");
        let mut command = Command::new(&config.python);
        command.args(["-I","-c","import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('hfss_designer.inspect_upload',run_name='__main__')"])
            .arg(&config.python_package_root).arg(&source).arg(&output)
            .stdin(Stdio::null())
            .stdout(OpenOptions::new().write(true).create_new(true).open(&stdout)?)
            .stderr(OpenOptions::new().write(true).create_new(true).open(&stderr)?);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }
        crate::filter_designer_service::process::remove_withheld(&mut command);
        let mut child = command.spawn()?;
        let started = Instant::now();
        let mut forced = false;
        let mut wait_error = None;
        let exit = loop {
            match child.try_wait() {
                Ok(Some(exit)) => break Some(exit),
                Ok(None) => {}
                Err(error) => {
                    wait_error = Some(error.to_string());
                    forced = true;
                    let _ = child.kill();
                    break child.wait().ok();
                }
            }
            if started.elapsed() > Duration::from_secs(30) {
                forced = true;
                if let Err(error) = child.kill() {
                    wait_error = Some(error.to_string());
                }
                break child.wait().ok();
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        persist(
            &source.parent().unwrap().join("SCAN_PROCESS.json"),
            &json!({"pid":child.id(),
            "exit_code":exit.and_then(|v|v.code()),"reaped":exit.is_some(),"wait_error":wait_error,
            "forced_leaf_termination":forced,"aedt_launch_allowed":false}),
        )?;
        if !exit.is_some_and(|v| v.success()) || forced {
            return Err(
                "HFSS static discovery failed; details remain in the local scan log".into(),
            );
        }
        let result = read(&output)?;
        if result["schema"] != "metaclaw.designer-upload-inspection/1"
            || result["aedt_launched"] != false
            || result["native_verified"] != false
        {
            return Err("HFSS static discovery returned unsupported evidence".into());
        }
        Ok(result)
    }
    fn start_import(&mut self, request: Value) -> Result<Reply> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Upload {
            operation_id: String,
            project_id: String,
            title: String,
            filename: String,
            source_base64: String,
            design_name: String,
            parameter_bounds: Vec<Value>,
        }
        let query: Upload = serde_json::from_value(request.clone())?;
        identifier(&query.operation_id)?;
        identifier(&query.project_id)?;
        if let Some(reply) = self.retry(
            &query.operation_id,
            &query.project_id,
            "import-upload",
            &request,
        )? {
            return Ok(reply);
        }
        self.admit_write()?;
        if self.unresolved() {
            return Err("Reconcile retained native operations before another native launch".into());
        }
        let config = self.native_config()?;
        let source =
            self.stage_upload(&query.operation_id, &query.filename, &query.source_base64)?;
        let native = json!({"operation_id":query.operation_id,"project_id":query.project_id,"title":query.title,
            "source_path":source,"design_name":query.design_name,"parameter_bounds":query.parameter_bounds});
        self.start(
            query.operation_id,
            query.project_id,
            "import-upload",
            request,
            native,
            config,
        )
    }
    fn start_sync(&mut self, project: &str, request: Value) -> Result<Reply> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Sync {
            operation_id: String,
            expected_revision: u64,
        }
        let query: Sync = serde_json::from_value(request.clone())?;
        identifier(&query.operation_id)?;
        if let Some(reply) = self.retry(&query.operation_id, project, "native-sync", &request)? {
            return Ok(reply);
        }
        self.admit_write()?;
        if self.unresolved() {
            return Err("Reconcile retained native operations before another native launch".into());
        }
        let current = self.service()?.get(project)?;
        if current["snapshot"]["revision"] != query.expected_revision {
            return Err(Error {
                status: 409,
                message: "Native sync revision is stale".into(),
                code: None,
            });
        }
        self.cached_project = Some(current);
        self.start(
            query.operation_id,
            project.into(),
            "native-sync",
            request.clone(),
            request,
            self.native_config()?,
        )
    }
    fn retry(
        &self,
        id: &str,
        project: &str,
        action: &str,
        request: &Value,
    ) -> Result<Option<Reply>> {
        if let Some(job) = self.jobs.get(id) {
            job.verify()?;
            if job.intent.project_id != project
                || job.intent.action != action
                || job.intent.request != *request
            {
                return Err(Error {
                    status: 409,
                    message: "Operation ID already belongs to a different designer request".into(),
                    code: None,
                });
            }
            let active = self.active.as_ref().is_some_and(|a| a.id == id);
            return Ok(Some(Reply {
                status: if active { 202 } else { 200 },
                value: job.public(active),
            }));
        }
        Ok(None)
    }
    fn start(
        &mut self,
        id: String,
        project: String,
        action: &str,
        request: Value,
        native_request: Value,
        config: NativeAdapterConfig,
    ) -> Result<Reply> {
        self.admit_write()?;
        if self.jobs.len() >= MAX_JOBS {
            return Err("Designer HTTP operation allowance exhausted".into());
        }
        self.storage_admission(serde_json::to_vec(&request)?.len() as u64 + 4096)?;
        self.cached_list = self.service()?.list()?;
        let intent = Intent {
            schema: "metaclaw.designer-http-intent/1".into(),
            operation_id: id.clone(),
            project_id: project.clone(),
            action: action.into(),
            request,
            native_request: native_request.clone(),
            created_at_unix_ms: now(),
        };
        let job = self.publish_intent(intent)?;
        self.jobs.insert(id.clone(), job);
        let mut service = self.service.take().ok_or_else(busy_error)?;
        let import = action == "import-upload";
        let worker = std::thread::Builder::new()
            .name(format!("designer-{id}"))
            .spawn(move || {
                let result = if import {
                    service.import_native(&native_request, &config)
                } else {
                    service.native_sync(&project, &native_request, &config)
                };
                (service, result)
            });
        let worker = match worker {
            Ok(worker) => worker,
            Err(error) => {
                // Failed spawn drops the closure and source lease. No native call ran.
                self.service = Some(Service::open(designer::Config {
                    root: self.config.root.join("projects"),
                })?);
                self.finish(
                    &id,
                    Ok(json!({"status":"not_dispatched","native_dispatches":0,
                    "reason":format!("Owned dispatcher could not start: {error}")})),
                )?;
                return Ok(Reply::ok(self.jobs[&id].public(false)));
            }
        };
        self.active = Some(Active {
            id: id.clone(),
            worker,
        });
        Ok(Reply {
            status: 202,
            value: self.jobs[&id].public(true),
        })
    }
    fn publish_intent(&self, intent: Intent) -> Result<Job> {
        let directory = self.config.root.join("jobs").join(&intent.operation_id);
        if directory.exists() {
            return Err("Designer job path already exists; retain it for explicit recovery".into());
        }
        let mut random = [0; 8];
        getrandom::fill(&mut random)
            .map_err(|_| Error::from("Unable to reserve job staging identity"))?;
        let suffix = random
            .iter()
            .map(|v| format!("{v:02x}"))
            .collect::<String>();
        let stage = self
            .config
            .root
            .join("job-staging")
            .join(format!("{}-{suffix}", intent.operation_id));
        fs::create_dir(&stage)?;
        // No native call may run until this complete intent is atomically visible
        // under jobs/. Interrupted staging stays separate and is never dispatched.
        let raw = persist(&stage.join("intent.json"), &intent)?;
        fs::rename(&stage, &directory)?;
        let path = directory.join("intent.json");
        Ok(Job {
            intent,
            directory,
            records: vec![(path, raw)],
            outcome: None,
        })
    }
    fn reconcile_job(&mut self, id: &str) -> Result<Reply> {
        self.admit_write()?;
        let job = self.jobs.get(id).ok_or("Unknown designer HTTP operation")?;
        if !job.unresolved() {
            return Ok(Reply::ok(job.public(false)));
        }
        let intent = job.intent.clone();
        let result = if intent.action == "import-upload" {
            let config = self.native_config()?;
            self.service()?
                .reconcile_native_import(&intent.native_request, &config)
        } else {
            let current = self.service()?.get(&intent.project_id)?;
            if current["native"]["operation"]["operation_id"] == intent.operation_id
                && current["native"]["operation"]["expected_revision"]
                    == intent.native_request["expected_revision"]
            {
                if matches!(
                    current["native"]["status"].as_str(),
                    Some("verified" | "failed")
                ) {
                    Ok(current)
                } else {
                    self.service()?
                        .native_reconcile(&intent.project_id, &intent.native_request)
                }
            } else if current["snapshot"]["revision"] == intent.native_request["expected_revision"]
                && !matches!(
                    current["native"]["status"].as_str(),
                    Some("unknown" | "pending")
                )
            {
                Ok(
                    json!({"schema":"metaclaw.designer-native-sync-recovery/1","status":"not_dispatched",
                    "operation_id":id,"native_dispatches":0,"automatic_redispatch":false,
                    "reason":"No matching reservation was written at this source revision; a fresh explicit operation is required"}),
                )
            } else {
                Err("Source changed or another native reservation exists; exact recovery requires retained evidence".into())
            }
        };
        match result {
            Ok(value) => self.finish(id, Ok(value))?,
            Err(error) => self.finish_interrupted(id, &error)?,
        }
        self.cached_list = self.service()?.list()?;
        Ok(Reply::ok(self.jobs[id].public(false)))
    }
    pub fn close(&mut self) -> Result<Value> {
        self.poll()?;
        if self.busy() {
            return Err(busy_error());
        }
        let model = self.models.close();
        let source = self.service.take().map(Service::close).transpose()?;
        self.lease.unlock()?;
        Ok(
            json!({"closed":true,"native_dispatch_active":false,"source":source,"model":model,
            "unresolved_native":self.unresolved(),"automatic_redispatch":false}),
        )
    }
}
impl Drop for Bridge {
    fn drop(&mut self) {
        // Never detach a still-owned HFSS operation on an HTTP failure. Its
        // bounded native supervisor finishes and records cleanup before release.
        if let Some(active) = self.active.take()
            && let Ok((service, result)) = active.worker.join() {
                self.service = Some(service);
                let _ = self.finish(&active.id, result);
            }
        let _ = self.models.close();
        if let Some(service) = self.service.take() {
            let _ = service.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Read, net::TcpListener};

    struct Fixture(PathBuf);
    impl Fixture {
        fn new(name: &str) -> Self {
            let root =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/designer-http-tests");
            fs::create_dir_all(&root).unwrap();
            let mut random = [0; 8];
            getrandom::fill(&mut random).unwrap();
            let tag = random
                .iter()
                .map(|v| format!("{v:02x}"))
                .collect::<String>();
            let root = root.join(format!("{name}-{tag}"));
            fs::create_dir(&root).unwrap();
            Self(fs::canonicalize(root).unwrap())
        }
        fn config(&self) -> Config {
            Config {
                root: self.0.join("http"),
                browser_origin: None,
                native: None,
                native_config_path: None,
                model: None,
                filter_designer: None,
            }
        }
        fn open(&self) -> Bridge {
            Bridge::open(self.config(), "http://127.0.0.1:8547").unwrap()
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            if !std::thread::panicking() {
                let root = fs::canonicalize(&self.0).unwrap();
                let parent = fs::canonicalize(
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/designer-http-tests"),
                )
                .unwrap();
                assert_eq!(root.parent(), Some(parent.as_path()));
                fs::remove_dir_all(root).unwrap();
            }
        }
    }
    fn imported() -> Value {
        json!({"schema":"metaclaw.designer-import/1","project_id":"example","title":"Software fixture",
            "binding":{"source_path":"C:/private/source.aedt","project_name":"source","design_name":"Design","native_version":"2024.2",
                "evidence_path":"C:/private/report.json","coverage":"native_parameter_material_readback","baseline_facts_path":"C:/private/facts.json","source_revision":"0"},
            "parameters":[{"id":"length","native_name":"L","value":10.0,"unit":"mm","min":1.0,"max":30.0}],
            "materials":[{"id":"vacuum","native_name":"vacuum","editable_scalar":true,"properties":{"relative_permittivity":1.0,"conductivity_s_m":0.0,"loss_tangent":0.0}}],
            "bodies":[{"id":"patch","native_name":"Patch","material_id":"vacuum"}]})
    }
    fn edit(id: &str, revision: u64, operations: Value) -> Value {
        json!({"event_id":id,"expected_revision":revision,"origin":{"kind":"user","instruction":"Typed desktop edit","source_ref":"desktop"},
            "decision_reads":[],"operations":operations})
    }
    fn post(bridge: &mut Bridge, action: &str, request: Value) -> Result<Reply> {
        bridge.dispatch(
            &format!("{PREFIX}projects/example/{action}"),
            true,
            request,
            None,
        )
    }
    fn get(bridge: &mut Bridge) -> Value {
        bridge
            .dispatch("/api/designer/projects/example", false, Value::Null, None)
            .unwrap()
            .value
    }
    fn browser_numbers(value: &mut Value) {
        match value {
            Value::Number(number) if number.is_f64() => {
                let f = number.as_f64().unwrap();
                if f.fract() == 0.0 && f.abs() <= 9_007_199_254_740_991.0 {
                    *value = json!(f as i64);
                }
            }
            Value::Array(values) => values.iter_mut().for_each(browser_numbers),
            Value::Object(values) => values.values_mut().for_each(browser_numbers),
            _ => {}
        }
    }
    #[test]
    fn browser_number_comparison_preserves_exact_structure_and_large_integers() {
        let retained = json!({"a":[0.0,1.0,-8.0,14.0,12.4],"r":9_007_199_254_740_993_u64});
        let mut browser = retained.clone();
        browser_numbers(&mut browser);
        assert_ne!(browser, retained);
        assert!(browser_json_equal(&browser, &retained));
        assert!(browser_json_equal(&retained, &browser));
        for altered in [
            json!({"a":[0,1,-8,14,12.5],"r":9_007_199_254_740_993_u64}),
            json!({"a":[0,1,14,-8,12.4],"r":9_007_199_254_740_993_u64}),
            json!({"a":[0,1,-8,14,12.4],"r":9_007_199_254_740_992_u64}),
            json!({"a":[0,1,-8,14,12.4],"r":9_007_199_254_740_992_f64}),
            json!({"a":[0,1,-8,14,12.4],"r":9_007_199_254_740_993_u64,"extra":null}),
            json!({"a":[0,1,-8,14,12.4]}),
        ] {
            assert!(!browser_json_equal(&altered, &retained));
        }
        assert!(!browser_json_equal(&json!(true), &json!(1)));
        assert!(!browser_json_equal(&json!("8"), &json!(8.0)));
        assert!(!browser_json_equal(
            &json!(9_007_199_254_740_992_u64),
            &json!(9_007_199_254_740_992_f64)
        ));
        assert!(!browser_json_equal(&json!(1.0000000000000002), &json!(1)));
    }
    #[test]
    fn browser_model_preview_applies_once_after_json_number_roundtrip() {
        let fixture = Fixture::new("browser-model-apply");
        let mut bridge = fixture.open();
        bridge.service().unwrap().import(&imported()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let provider = std::thread::spawn(move || {
            for call in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut data = Vec::new();
                let mut buffer = [0; 4096];
                let (end, length) = loop {
                    let n = stream.read(&mut buffer).unwrap();
                    assert!(n > 0);
                    data.extend_from_slice(&buffer[..n]);
                    if let Some(end) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                        let header = std::str::from_utf8(&data[..end]).unwrap();
                        let length = header
                            .lines()
                            .find_map(|line| {
                                line.to_ascii_lowercase()
                                    .strip_prefix("content-length: ")
                                    .map(|length| length.parse::<usize>().unwrap())
                            })
                            .unwrap_or(0);
                        break (end + 4, length);
                    }
                };
                while data.len() < end + length {
                    let n = stream.read(&mut buffer).unwrap();
                    assert!(n > 0);
                    data.extend_from_slice(&buffer[..n]);
                }
                let body = if call == 0 {
                    json!({"models":[{"name":"fixture-local"}]})
                } else {
                    let content = json!({"intent":"edit","message":"Change length to 12.4 mm",
                        "operations":[{"kind":"set_parameter","parameter_id":"length","value":12.4,"unit":"mm"}]}).to_string();
                    json!({"model":"fixture-local","done":true,"done_reason":"stop",
                        "message":{"role":"assistant","content":content},"prompt_eval_count":100,"eval_count":30})
                }.to_string();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .unwrap();
            }
        });
        let id = "1234567890abcdef1234567890abcdef";
        bridge.dispatch("/api/designer/projects/example/model/propose",true,
            json!({"request_id":id,"project_id":"example","expected_revision":0,"instruction":"Set length to 12.4 mm"}),
            Some(crate::lens_model::Selection {provider:"ollama".into(),model:"fixture-local".into(),
                base_url:format!("http://{address}"),remote:None})).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while bridge.models.busy() {
            bridge.poll().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(5));
        }
        provider.join().unwrap();
        let preview = post(&mut bridge, &format!("model/preview/{id}"), json!({}))
            .unwrap()
            .value;
        let retained = preview["preview"].clone();
        let mut browser = public_payload(retained.clone());
        browser_numbers(&mut browser);
        assert_ne!(browser, retained);
        let action = format!("model/apply/{id}");
        let mut altered = browser.clone();
        altered["snapshot"]["parameters"][0]["value"] = json!(13);
        assert!(
            post(
                &mut bridge,
                &action,
                json!({"expected_revision":0,"preview":altered})
            )
            .is_err()
        );
        assert!(
            post(
                &mut bridge,
                &action,
                json!({"expected_revision":1,"preview":browser})
            )
            .is_err()
        );
        assert_eq!(get(&mut bridge)["snapshot"]["revision"], 0);
        let apply = json!({"expected_revision":0,"preview":browser});
        let result = post(&mut bridge, &action, apply.clone()).unwrap().value;
        assert_eq!(result["status"], "applied");
        assert_eq!(get(&mut bridge)["snapshot"]["parameters"][0]["value"], 12.4);
        assert_eq!(get(&mut bridge)["snapshot"]["revision"], 1);
        bridge.close().unwrap();
        drop(bridge);
        let mut reopened = fixture.open();
        assert_eq!(post(&mut reopened, &action, apply).unwrap().value, result);
        assert_eq!(get(&mut reopened)["snapshot"]["revision"], 1);
        reopened.close().unwrap();
    }
    #[test]
    fn typed_preview_tasks_and_selective_undo_survive_reopening() {
        let fixture = Fixture::new("memory-undo");
        let mut bridge = fixture.open();
        bridge.service().unwrap().import(&imported()).unwrap();
        let a = edit(
            "A",
            0,
            json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
        );
        let preview = post(&mut bridge, "transact-preview", a.clone())
            .unwrap()
            .value;
        assert_eq!(preview["snapshot"]["revision"], 1);
        assert_eq!(get(&mut bridge)["snapshot"]["revision"], 0);
        post(&mut bridge, "transact", a).unwrap();
        post(
            &mut bridge,
            "transact",
            edit(
                "B",
                1,
                json!([{"kind":"set_note","note_id":"independent","text":"Keep this"}]),
            ),
        )
        .unwrap();
        let mut dependent = edit(
            "C",
            2,
            json!([{"kind":"put_task","task":{"id":"check","title":"Check A","goal":"Inspect geometry",
            "status":"in_progress","execution_completed":false,"goal_achieved":false,"acceptance":["Native geometry checked"],
            "depends_on":["parameter:length:value"],"next_action":"Save/reopen","evidence":[]}}]),
        );
        dependent["decision_reads"] = json!(["parameter:length:value"]);
        post(&mut bridge, "transact", dependent).unwrap();
        let plan = post(
            &mut bridge,
            "undo-preview",
            json!({"expected_revision":3,"target_event_id":"A"}),
        )
        .unwrap()
        .value;
        assert!(
            plan["removed_event_ids"]
                .as_array()
                .unwrap()
                .contains(&json!("A"))
        );
        assert!(
            !plan["removed_event_ids"]
                .as_array()
                .unwrap()
                .contains(&json!("B"))
        );
        post(&mut bridge,"undo-commit",json!({"event_id":"undoA","expected_revision":3,"target_event_id":"A",
            "origin":{"kind":"user","instruction":"Undo only A and dependencies","source_ref":"desktop"},"preview":plan})).unwrap();
        let final_state = get(&mut bridge);
        assert_eq!(final_state["snapshot"]["parameters"][0]["value"], 10.0);
        assert!(
            serde_json::to_string(&final_state["snapshot"])
                .unwrap()
                .contains("Keep this")
        );
        bridge.close().unwrap();
        drop(bridge);
        let mut reopened = fixture.open();
        assert_eq!(get(&mut reopened), final_state);
        let context = reopened
            .dispatch(
                "/api/designer/projects/example/context",
                false,
                Value::Null,
                None,
            )
            .unwrap();
        assert_eq!(context.status, 200);
        assert_eq!(context.value["context"]["revision"], final_state["snapshot"]["revision"]);
        assert_eq!(context.value["context"]["parameters"][0]["value"], 10.0);
        assert_eq!(context.value["context"]["notes"]["independent"], "Keep this");
        assert_eq!(context.value["context"]["tasks"][0]["task"]["status"], "needs_review");
        let public = public_payload(context.value);
        assert!(public["context"]["binding"].get("source_path").is_none());
        reopened.close().unwrap();
    }
    #[test]
    fn project_owner_origin_and_paths_cannot_be_overridden() {
        let fixture = Fixture::new("scope");
        let mut bridge = fixture.open();
        assert!(Bridge::open(fixture.config(), "http://127.0.0.1:8547").is_err());
        assert!(
            bridge
                .dispatch("/api/designer/projects/../secret", false, Value::Null, None)
                .is_err()
        );
        assert!(
            bridge
                .dispatch("/api/designer/projects/%2e%2e", false, Value::Null, None)
                .is_err()
        );
        assert!(
            bridge
                .dispatch(
                    "/api/designer/import-upload",
                    true,
                    json!({"root":"C:/other"}),
                    None
                )
                .is_err()
        );
        bridge.close().unwrap();
        drop(bridge);
        assert!(Bridge::open(fixture.config(), "https://other.example").is_err());
    }
    #[test]
    fn absent_operator_native_config_is_explicit_unavailable() {
        let fixture = Fixture::new("missing-adapter");
        let mut config = fixture.config();
        config.native_config_path = Some(fixture.0.join("missing.json"));
        let mut bridge = Bridge::open(config, "http://127.0.0.1:8547").unwrap();
        let caps = bridge
            .dispatch("/api/designer/capabilities", false, Value::Null, None)
            .unwrap()
            .value;
        assert_eq!(caps["available"], true);
        assert_eq!(caps["native_import"], false);
        assert!(caps["native_unavailable_reason"].is_string());
        bridge.close().unwrap();
    }
    #[test]
    fn upload_admission_is_bounded_create_only_and_byte_exact() {
        let fixture = Fixture::new("uploads");
        let mut bridge = fixture.open();
        let bytes = STANDARD.encode(b"$begin 'AnsoftProject'\n$end 'AnsoftProject'\n");
        let first = bridge
            .stage_upload("upload1", "source.aedt", &bytes)
            .unwrap();
        assert_eq!(
            bridge
                .stage_upload("upload1", "source.aedt", &bytes)
                .unwrap(),
            first
        );
        assert!(
            bridge
                .stage_upload("upload1", "source.aedt", &STANDARD.encode(b"changed"))
                .is_err()
        );
        assert!(
            bridge
                .stage_upload("upload2", "../source.aedt", &bytes)
                .is_err()
        );
        assert!(bridge.stage_upload("upload2", "source.py", &bytes).is_err());
        assert!(
            bridge
                .stage_upload("upload2", "source.aedt", "bad?")
                .is_err()
        );
        assert!(
            bridge
                .stage_upload(
                    "upload2",
                    "source.aedt",
                    &"A".repeat(UPLOAD_LIMIT.div_ceil(3) * 4 + 1)
                )
                .is_err()
        );
        bridge.close().unwrap();
    }
    fn add_interrupted(bridge: &mut Bridge, id: &str, action: &str, native_request: Value) {
        let directory = bridge.config.root.join("jobs").join(id);
        fs::create_dir(&directory).unwrap();
        let intent = Intent {
            schema: "metaclaw.designer-http-intent/1".into(),
            operation_id: id.into(),
            project_id: "example".into(),
            action: action.into(),
            request: native_request.clone(),
            native_request,
            created_at_unix_ms: now(),
        };
        let path = directory.join("intent.json");
        let raw = persist(&path, &intent).unwrap();
        bridge.jobs.insert(
            id.into(),
            Job {
                intent,
                directory,
                records: vec![(path, raw)],
                outcome: None,
            },
        );
    }
    #[test]
    fn restart_does_not_dispatch_and_pre_reservation_gap_can_settle_without_launch() {
        let fixture = Fixture::new("restart-intent");
        let mut bridge = fixture.open();
        bridge.service().unwrap().import(&imported()).unwrap();
        add_interrupted(
            &mut bridge,
            "sync1",
            "native-sync",
            json!({"operation_id":"sync1","expected_revision":0}),
        );
        assert!(bridge.unresolved());
        bridge.close().unwrap();
        drop(bridge);
        let mut reopened = fixture.open();
        let job = reopened
            .dispatch("/api/designer/jobs/sync1", false, Value::Null, None)
            .unwrap()
            .value;
        assert_eq!(job["status"], "interrupted");
        assert_eq!(job["automatic_redispatch"], false);
        assert!(reopened.active.is_none());
        let settled = reopened
            .dispatch("/api/designer/jobs/sync1/reconcile", true, json!({}), None)
            .unwrap()
            .value;
        assert_eq!(settled["status"], "failed");
        assert_eq!(settled["result"]["status"], "not_dispatched");
        assert_eq!(settled["result"]["native_dispatches"], 0);
        assert!(!reopened.unresolved());
        assert_eq!(get(&mut reopened)["snapshot"]["revision"], 0);
        reopened.close().unwrap();
    }
    #[test]
    fn exact_native_retry_never_relaunches_and_conflict_refuses() {
        let fixture = Fixture::new("retry");
        let mut bridge = fixture.open();
        bridge.service().unwrap().import(&imported()).unwrap();
        let request = json!({"operation_id":"sync1","expected_revision":0});
        add_interrupted(&mut bridge, "sync1", "native-sync", request.clone());
        let retry = post(&mut bridge, "native-sync", request).unwrap().value;
        assert_eq!(retry["status"], "interrupted");
        assert!(bridge.active.is_none());
        let conflict = post(
            &mut bridge,
            "native-sync",
            json!({"operation_id":"sync1","expected_revision":1}),
        )
        .err()
        .unwrap();
        assert_eq!(conflict.status, 409);
        bridge.close().unwrap();
    }
    #[test]
    fn public_projection_omits_launch_configuration_and_stale_geometry() {
        let state = json!({"schema":"metaclaw.designer-service-project/1","snapshot":{"revision":3,"physical_revision":2,
            "binding":{"source_path":"C:/private/source.aedt","design_name":"Design"}},
            "native":{"status":"verified","physical_revision":1,"operation":{"worker_spec":{"executable":"private"},"source_anchor":{"data":"bytes"}},
                "verified_binding":{"physical_revision":1,"evidence_path":"C:/private/report.json"},
                "settlement":{"report":{"observed":{"schema":"metaclaw.designer-native-facts/1","bodies":[{"name":"old"}]}}}}});
        let public = public_payload(state);
        let text = serde_json::to_string(&public).unwrap();
        assert!(!text.contains("C:/private"));
        assert!(!text.contains("executable"));
        assert!(!text.contains("bytes"));
        assert_eq!(
            public["native"]["observation_context"]["status"],
            "unavailable"
        );
        assert!(public["native"]["observation_context"]["facts"].is_null());
        assert_eq!(public_payload(public.clone()), public);
    }
    #[test]
    fn native_errors_remain_reconcilable_and_unknown_source_blocks_dispatch() {
        let fixture = Fixture::new("native-failure");
        let mut bridge = fixture.open();
        add_interrupted(
            &mut bridge,
            "sync1",
            "native-sync",
            json!({"operation_id":"sync1","expected_revision":0}),
        );
        bridge
            .finish("sync1", Err("lost native acknowledgement".into()))
            .unwrap();
        assert_eq!(bridge.jobs["sync1"].public(false)["status"], "interrupted");
        assert!(bridge.unresolved());
        bridge
            .finish("sync1", Ok(json!({"status":"not_dispatched"})))
            .unwrap();
        bridge.cached_list = json!([{"project_id":"other","native_status":"unknown"}]);
        assert!(bridge.unresolved());
        bridge.close().unwrap();
    }
    #[test]
    fn altered_retained_http_receipt_refuses_polling() {
        let fixture = Fixture::new("tamper");
        let mut bridge = fixture.open();
        add_interrupted(
            &mut bridge,
            "sync1",
            "native-sync",
            json!({"operation_id":"sync1","expected_revision":0}),
        );
        fs::write(bridge.jobs["sync1"].directory.join("intent.json"), b"{}").unwrap();
        assert!(
            bridge
                .dispatch("/api/designer/jobs/sync1", false, Value::Null, None)
                .is_err()
        );
        bridge.close().unwrap();
    }
    #[test]
    fn exact_absence_has_typed_404_but_unreadable_or_new_evidence_does_not() {
        let fixture = Fixture::new("status-absence");
        let mut bridge = fixture.open();
        bridge.service().unwrap().import(&imported()).unwrap();
        let error = bridge
            .dispatch(
                "/api/designer/jobs/never-admitted",
                false,
                Value::Null,
                None,
            )
            .err()
            .unwrap();
        assert_eq!(error.status, 404);
        assert_eq!(error.code, Some("designer_job_not_found"));
        let id = "1234567890abcdef1234567890abcdef";
        let model_path = format!("/api/designer/projects/example/model/status/{id}");
        let error = bridge
            .dispatch(&model_path, false, Value::Null, None)
            .err()
            .unwrap();
        assert_eq!(error.status, 404);
        assert_eq!(error.code, Some("model_request_not_found"));
        fs::create_dir(bridge.config.root.join("jobs/partial")).unwrap();
        assert_ne!(
            bridge
                .dispatch("/api/designer/jobs/partial", false, Value::Null, None)
                .err()
                .unwrap()
                .status,
            404
        );
        fs::create_dir(bridge.config.root.join("model-proposals").join(id)).unwrap();
        assert_ne!(
            bridge
                .dispatch(&model_path, false, Value::Null, None)
                .err()
                .unwrap()
                .status,
            404
        );
        bridge.close().unwrap();
    }
    #[test]
    fn complete_intent_is_published_atomically_and_incomplete_staging_never_dispatches() {
        let fixture = Fixture::new("atomic-intent");
        let mut bridge = fixture.open();
        let staging = bridge.config.root.join("job-staging/crash-before-intent");
        fs::create_dir(&staging).unwrap();
        fs::write(staging.join("partial.tmp"), b"incomplete").unwrap();
        let request = json!({"operation_id":"sync1","expected_revision":0});
        let job = bridge
            .publish_intent(Intent {
                schema: "metaclaw.designer-http-intent/1".into(),
                operation_id: "sync1".into(),
                project_id: "example".into(),
                action: "native-sync".into(),
                request: request.clone(),
                native_request: request,
                created_at_unix_ms: now(),
            })
            .unwrap();
        assert!(job.directory.join("intent.json").is_file());
        job.verify().unwrap();
        assert!(bridge.active.is_none());
        bridge.close().unwrap();
        drop(bridge);
        let mut reopened = fixture.open();
        assert_eq!(reopened.jobs.len(), 1);
        assert_eq!(
            reopened.jobs["sync1"].public(false)["status"],
            "interrupted"
        );
        assert!(reopened.active.is_none());
        assert!(staging.join("partial.tmp").is_file());
        reopened.close().unwrap();
    }
    #[test]
    fn repeated_unchanged_unknown_outcomes_do_not_exhaust_reconciliation_slots() {
        let fixture = Fixture::new("idempotent-unknown");
        let mut bridge = fixture.open();
        add_interrupted(
            &mut bridge,
            "sync1",
            "native-sync",
            json!({"operation_id":"sync1","expected_revision":0}),
        );
        for _ in 0..70 {
            bridge
                .finish_interrupted("sync1", "Exact native cleanup evidence remains absent")
                .unwrap();
        }
        assert_eq!(bridge.jobs["sync1"].records.len(), 2);
        assert!(bridge.unresolved());
        bridge
            .finish_interrupted(
                "sync1",
                "New contradictory native evidence requires investigation",
            )
            .unwrap();
        assert_eq!(bridge.jobs["sync1"].records.len(), 3);
        bridge.close().unwrap();
    }
    #[test]
    fn diagnostic_projection_removes_private_paths_without_changing_notes_or_science() {
        for path in [
            r"C:\private folder\trace.log",
            r"\\?\C:\private\trace.log",
            r"\\server\private\trace.log",
            "D:/private/trace.log",
            "/home/private/trace.log",
            "file:///C:/private/trace.log",
            "file://server/private/trace.log",
        ] {
            let error = format!("Inspection failed; see \"{path}\"; cleanup remains unknown");
            assert_eq!(
                public_error(&error),
                "Inspection failed; see \"[local path]\"; cleanup remains unknown"
            );
        }
        assert_eq!(
            public_error("Cannot connect to http://127.0.0.1:8541; S11=-0.23 dB"),
            "Cannot connect to http://127.0.0.1:8541; S11=-0.23 dB"
        );
        for path in [
            r"C:\a\b.aedt",
            r"C:\private folder\b.aedt",
            "file:///C:/private/b.aedt",
            "FILE:///C:/private/b.aedt",
            "/home/private/b.aedt",
        ] {
            assert_eq!(
                public_error(&format!(
                    "Cannot open {path} because the license was unavailable"
                )),
                "Cannot open [local path] because the license was unavailable"
            );
        }
        let notes = json!({"python":{"text":"User note about C:/my-design/model.aedt"},"source_path":"Keep this note key"});
        let value = json!({"snapshot":{"notes":notes,"parameters":[{"value":12.4,"unit":"mm"}]},
            "attempts":[{"message_prefix":"Native failed at C:/private/attempt; no cleanup receipt",
                "error":{"trace":"Read failed: /home/private/worker.log"}}],
            "source_base64":"secret","adapter_config":{"python":"private"}});
        let projected = public_payload(value);
        assert_eq!(projected["snapshot"]["notes"], notes);
        assert_eq!(
            projected["snapshot"]["parameters"],
            json!([{"value":12.4,"unit":"mm"}])
        );
        assert_eq!(
            projected["attempts"][0]["message_prefix"],
            "Native failed at [local path]; no cleanup receipt"
        );
        assert_eq!(
            projected["attempts"][0]["error"]["trace"],
            "Read failed: [local path]"
        );
        assert!(projected.get("source_base64").is_none());
        assert!(projected.get("adapter_config").is_none());
        assert_eq!(public_payload(projected.clone()), projected);
    }
    #[test]
    fn vendor_paths_with_multiple_words_and_parentheses_keep_the_failure_reason() {
        for path in [
            r"C:\Program Files (x86)\AnsysEM\v242\x.exe",
            r"C:\Private Project Files (revision 2)\native\report.json",
            r"\\server\Engineering Projects (team A)\report.json",
            "D:/Private Project Files (revision 2)/native/report.json",
            "/home/private project files (revision 2)/native/report.json",
            "file:///C:/Program Files (x86)/AnsysEM/v242/x.exe",
        ] {
            for quote in ["", "\"", "'"] {
                let error = format!(
                    "Cannot open {quote}{path}{quote} because the license was unavailable; see https://example.test/help"
                );
                assert_eq!(
                    public_error(&error),
                    format!(
                        "Cannot open {quote}[local path]{quote} because the license was unavailable; see https://example.test/help"
                    )
                );
            }
            assert_eq!(
                public_error(&format!("Native failed ({path}); cleanup remains unknown")),
                "Native failed ([local path]); cleanup remains unknown"
            );
        }
        assert_eq!(
            public_error(
                "Read C:/private/a.txt failed because https://example.test/help was unavailable"
            ),
            "Read [local path] failed because https://example.test/help was unavailable"
        );
        assert_eq!(
            public_error("Read C:/private/a.txt\nDetails: /home/private/b.txt"),
            "Read [local path]\nDetails: [local path]"
        );
    }
    #[test]
    fn native_provenance_paths_are_private_but_geometry_and_operator_notes_survive() {
        let facts = json!({"schema":"metaclaw.designer-native-facts/1",
            "source_snapshot_path":"C:/private/SOURCE.aedt",
            "source_stamp":{"path":r"\\server\private\input.aedt","bytes":138158},
            "bodies":[{"name":"feed","vertices":[[1.0,2.0,3.0]]}],
            "materials":[{"name":"vacuum","permittivity":1.05}],
            "parameters":[{"name":"feed_pos","value":10.8,"unit":"mm"}]});
        let notes = json!({"source_stamp":{"path":"C:/operator-note.aedt"},
            "output_directory":"Preserve this note name"});
        let input = json!({"observed":facts,"output_directory":"C:/private/native",
            "notes":notes,"path":"ordinary geometry selector"});
        let projected = public_payload(input.clone());
        assert!(projected.get("output_directory").is_none());
        assert!(projected["observed"].get("source_snapshot_path").is_none());
        assert!(projected["observed"]["source_stamp"].get("path").is_none());
        for key in ["bodies", "materials", "parameters"] {
            assert_eq!(projected["observed"][key], input["observed"][key]);
        }
        assert_eq!(projected["notes"], notes);
        assert_eq!(projected["path"], "ordinary geometry selector");
        assert_eq!(public_payload(projected.clone()), projected);
    }
    #[test]
    #[ignore = "requires retained real coax/SIW public payload directory; no native dispatch"]
    fn retained_real_hfss_public_payloads_have_no_private_paths() {
        let root = std::env::var_os("METACLAW_DESIGNER_PUBLIC_EVIDENCE")
            .map(PathBuf::from)
            .expect("Set METACLAW_DESIGNER_PUBLIC_EVIDENCE to the retained observation directory");
        fn check(value: &Value, key: &str) {
            match value {
                Value::Object(values) => {
                    for (name, child) in values {
                        // Operator-authored prose is intentionally not redacted.
                        if !matches!(
                            name.as_str(),
                            "notes" | "brief" | "instruction" | "reply" | "raw_reply"
                        ) {
                            check(child, &format!("{key}.{name}"));
                        }
                    }
                }
                Value::Array(values) => {
                    for (index, child) in values.iter().enumerate() {
                        check(child, &format!("{key}[{index}]"));
                    }
                }
                Value::String(text) => {
                    assert!(
                        public_error(text) == *text,
                        "Private diagnostic path at {key}"
                    );
                    assert!(
                        !text.contains("C:/MetaClaw/")
                            && !text.contains(r"C:\MetaClaw\")
                            && !text.contains("D:/GitHub/")
                            && !text.contains(r"D:\GitHub\"),
                        "Workspace root at {key}"
                    );
                }
                _ => {}
            }
        }
        for project in ["hfss-32cd0a99c7e14146", "hfss-b82f8442450b4136"] {
            for suffix in [".json", "-history.json"] {
                let before = read(&root.join(format!("{project}{suffix}"))).unwrap();
                let after = public_payload(before.clone());
                check(&after, "$");
                assert_eq!(public_payload(after.clone()), after);
                if suffix == ".json" {
                    assert_eq!(after["snapshot"], before["snapshot"]);
                    assert_eq!(after["project"], before["project"]);
                    let before_facts = &before["native"]["settlement"]["report"]["observed"];
                    let after_facts = &after["native"]["settlement"]["report"]["observed"];
                    assert_eq!(after["native"]["status"], "verified");
                    for key in [
                        "bodies",
                        "materials",
                        "parameters",
                        "settings",
                        "coverage",
                        "model_units",
                        "parameter_admission",
                        "design_name",
                        "solution_type",
                        "scientifically_qualified",
                        "solved",
                    ] {
                        assert_eq!(after_facts[key], before_facts[key], "Fact changed: {key}");
                    }
                } else {
                    assert_eq!(after, before);
                }
            }
        }
    }
    #[test]
    fn interrupted_model_allows_source_recovery_but_guards_compute_until_exact_reconcile() {
        let fixture = Fixture::new("model-interrupted");
        let mut bridge = fixture.open();
        bridge.service().unwrap().import(&imported()).unwrap();
        let root = bridge.config.root.join("model-proposals");
        bridge.close().unwrap();
        drop(bridge);
        let id = "1234567890abcdef1234567890abcdef";
        fs::create_dir(root.join(id)).unwrap();
        let schema = designer::model::SCHEMA;
        let request = json!({"request_id":id,"project_id":"example","expected_revision":0,"instruction":"Review length"});
        persist(&root.join(id).join("0000.json"),&json!({"schema":schema,"origin":"http://127.0.0.1:8547",
            "request":request,"provider_binding":{},"context":{},"conversation":{},
            "output":{"schema":schema,"request_id":id,"project_id":"example","expected_revision":0,"instruction":"Review length",
                "status":"running","selection":{},"started_unix_ms":1,"transport_closed":false,
                "transport_ownership":"journal_lease_held_by_transport/1","shared_provider_idle_confirmed":false}})).unwrap();
        let mut reopened = fixture.open();
        assert!(!reopened.busy());
        assert!(reopened.unresolved());
        post(
            &mut reopened,
            "transact",
            edit(
                "sourceA",
                0,
                json!([{"kind":"set_parameter","parameter_id":"length","value":12.0,"unit":"mm"}]),
            ),
        )
        .unwrap();
        let plan = post(
            &mut reopened,
            "undo-preview",
            json!({"target_event_id":"sourceA","expected_revision":1}),
        )
        .unwrap()
        .value;
        post(&mut reopened,"undo-commit",json!({"event_id":"undoA","expected_revision":1,"target_event_id":"sourceA",
            "origin":{"kind":"user","instruction":"Undo source edit","source_ref":"desktop"},"preview":plan})).unwrap();
        assert!(reopened.unresolved());
        assert_eq!(reopened.close().unwrap()["closed"], true);
        drop(reopened);
        let mut reopened = fixture.open();
        let action = format!("model/reconcile/{id}");
        assert!(post(&mut reopened, &action, json!({"trust_me":true})).is_err());
        let result = post(&mut reopened, &action, json!({})).unwrap().value;
        assert_eq!(result["status"], "interrupted");
        assert_eq!(result["transport_closed"], true);
        assert_eq!(result["shared_provider_idle_confirmed"], false);
        assert!(!reopened.busy());
        assert!(!reopened.unresolved());
        assert!(reopened.active.is_none());
        assert_eq!(
            get(&mut reopened)["snapshot"]["parameters"][0]["value"],
            10.0
        );
        reopened.close().unwrap();
    }
}
