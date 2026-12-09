//! Durable imported-HFSS source owner. The pure RF design core supplies typed
//! operations, task memory and selective compensation; this layer owns one
//! exclusive namespace and immutable, replay-checked commit files.
use metaclaw_rfdesign::designer as core;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::Read,
    path::{Path, PathBuf},
};

mod json;
pub mod native;
pub mod model;
pub use json::decode as decode_json;
pub use native::NativeAdapterConfig;
pub type Result<T> = std::result::Result<T, String>;
const LEGACY_ENTRY_SCHEMA: &str = "metaclaw.designer-source-entry/1";
const ENTRY_SCHEMA: &str = "metaclaw.designer-source-entry/2";
const NAMESPACE_SCHEMA: &str = "metaclaw.imported-hfss-designer-namespace/1";
const MAX_DOCUMENT: u64 = 16 * 1024 * 1024;
const MAX_TOTAL: u64 = 256 * 1024 * 1024;
const MAX_PROJECTS: usize = 64;
const MAX_ENTRIES: usize = 10001;
const MAX_NATIVE_ERROR_BYTES: usize = 8192;
const MAX_NATIVE_ATTEMPT_MEMORY_BYTES: usize = 1024 * 1024;

// Canonicalization establishes identity and resolves relative components before
// this spelling-only conversion. AEDT uses ordinary Windows paths in its native
// project API; extended drive/UNC spellings must not leak into persisted native
// requests and then disagree with the solver's returned project identity.
fn native_path_spelling(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(text) = path.to_str() {
        if let Some(unc) = text.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{unc}"));
        }
        if let Some(drive) = text.strip_prefix(r"\\?\") {
            let bytes = drive.as_bytes();
            if bytes.len() >= 3
                && bytes[0].is_ascii_alphabetic()
                && bytes[1] == b':'
                && bytes[2] == b'\\'
            {
                return PathBuf::from(drive);
            }
        }
    }
    path
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
}
/// Set by the trusted tool launcher, never decoded from an edit request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActorMode {
    Operator,
    Agent,
}
impl ActorMode {
    fn label(self) -> &'static str {
        match self {
            Self::Operator => "operator",
            Self::Agent => "agent",
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Entry {
    schema: String,
    sequence: usize,
    action: String,
    request: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executor_version: Option<u64>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    event: Value,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    outcome: Value,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    project: Value,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    native: Value,
}
struct Current {
    directory: PathBuf,
    entries: Vec<Entry>,
    retained_bytes: Vec<Vec<u8>>,
    state: Entry,
    replay: core::ReplaySession,
}
struct UnavailableProject {
    directory: PathBuf,
    reason: String,
}
impl Current {
    fn last(&self) -> &Entry {
        &self.state
    }
}
pub struct Service {
    root: PathBuf,
    namespace_id: String,
    projects: BTreeMap<String, Current>,
    unavailable: BTreeMap<String, UnavailableProject>,
    bytes: u64,
    failed: bool,
    closed: bool,
    lease: File,
    actor: ActorMode,
}

fn innocuous_metadata(item: &fs::DirEntry) -> Result<bool> {
    if !item
        .file_name()
        .to_string_lossy()
        .eq_ignore_ascii_case("desktop.ini")
    {
        return Ok(false);
    }
    let metadata = item.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > 64 * 1024 {
        return Err("Unexpected namespace metadata shape".into());
    }
    Ok(true)
}

pub fn read_document(path: &Path) -> Result<Value> {
    decode_json(&read_document_bytes(path)?).map_err(|e| format!("Invalid designer document: {e}"))
}
fn read_document_bytes(path: &Path) -> Result<Vec<u8>> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())?;
    let metadata = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > MAX_DOCUMENT {
        return Err("Designer document must be a bounded regular file".into());
    }
    let mut raw = Vec::new();
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(MAX_DOCUMENT + 1)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() as u64 > MAX_DOCUMENT {
        return Err("Designer document grew past its bound".into());
    }
    Ok(raw)
}
pub(crate) use read_document as read_json;
fn initial_native() -> Value {
    json!({"status":"unverified_import","physical_revision":0,"operation":null,
        "verified_binding":null,"scientific_qualification":false})
}
fn source_native(previous: &Value, snapshot: &Value) -> Value {
    if previous["physical_revision"] == snapshot["physical_revision"] {
        return previous.clone();
    }
    json!({"status":"pending_source","physical_revision":snapshot["physical_revision"],
        "operation":null,"verified_binding":null,"scientific_qualification":false})
}
fn outstanding(native: &Value) -> bool {
    matches!(native["status"].as_str(), Some("pending" | "unknown"))
}
fn observation_context(current: &Value) -> Value {
    let native = &current["native"];
    let binding = &native["verified_binding"];
    let facts = &native["settlement"]["report"]["observed"];
    let physical_revision = &current["snapshot"]["physical_revision"];
    if native["status"] == "verified"
        && binding["physical_revision"] == *physical_revision
        && native["physical_revision"] == *physical_revision
        && facts["schema"] == "metaclaw.designer-native-facts/1"
    {
        json!({"status":"verified_current_physics","source_revision":binding["source_revision"],
            "current_source_revision":current["snapshot"]["revision"],"physical_revision":physical_revision,
            "evidence_path":binding["evidence_path"],"facts":facts})
    } else {
        json!({"status":"unavailable","reason":"Current physical revision lacks verified native geometry and material observations",
            "source_revision":current["snapshot"]["revision"],"physical_revision":physical_revision,"facts":null})
    }
}
// Derive durable attempt memory from all settled entries, rather than the last
// native projection: a subsequent edit or success must not erase a known failure.
fn native_attempt_memory(current: &Current) -> Result<Value> {
    let mut attempts = Vec::new();
    let mut bytes = 2;
    let mut reservation_record = Value::Null;
    for entry in &current.entries {
        if entry.action == "native_reserved" {
            reservation_record = entry.request.clone();
        }
        if entry.action != "native_settled" {
            continue;
        }
        let native = native::retained_settlement_state(&reservation_record, &entry.request)?;
        let reservation = &native["operation"];
        let settlement = &native["settlement"];
        let report = &settlement["report"];
        let error = if let Some(memory) = settlement.get("error_memory") {
            if *memory != native::compact_error_memory(reservation, settlement)
                || serde_json::to_vec(memory).map_err(|e| e.to_string())?.len()
                    > MAX_NATIVE_ERROR_BYTES
            {
                return Err("Retained native error summary differs or exceeds its bound".into());
            }
            memory.clone()
        } else {
            let (native_type, native_message) = match &report["error"] {
                Value::Null => (Value::Null, Value::Null),
                Value::String(message) => (Value::Null, json!(message)),
                Value::Object(error)
                    if error
                        .keys()
                        .all(|key| matches!(key.as_str(), "type" | "message")) =>
                {
                    (
                        report["error"]["type"].clone(),
                        report["error"]["message"].clone(),
                    )
                }
                _ => return Err(
                    "Native attempt error has an unsupported shape; inspect its retained evidence"
                        .into(),
                ),
            };
            let error = json!({"native_type":native_type,"native_message":native_message,
            "worker_message":settlement["error"],"release_message":report["release_error"]});
            if error
                .as_object()
                .unwrap()
                .values()
                .any(|value| !value.is_null() && !value.is_string())
                || serde_json::to_vec(&error).map_err(|e| e.to_string())?.len()
                    > MAX_NATIVE_ERROR_BYTES
            {
                return Err(
                    "Native attempt error exceeds its compact memory bound; no silent truncation"
                        .into(),
                );
            }
            if error.as_object().unwrap().values().all(Value::is_null) {
                Value::Null
            } else {
                error
            }
        };
        let attempt = json!({"journal_sequence":entry.sequence,"operation_id":reservation["operation_id"],
            "source_revision":reservation["expected_revision"],"physical_revision":reservation["snapshot"]["physical_revision"],
            "status":native["status"],"native_report_status":report["status"],"evidence_path":reservation["report_path"],
            "error":error,"original_preserved":report["original_preserved"],
            "cleanup":{"native_verified":report["cleanup"]["verified"],
                "foreign_processes_preserved":report["cleanup"]["foreign_processes_preserved"],
                "owned_processes_count":report["cleanup"]["owned_processes"].as_array().map(Vec::len),
                "worker_reaped":settlement["worker_receipt"]["cleanup"]["worker_reaped"],
                "forced_root_termination":settlement["worker_receipt"]["cleanup"]["forced_root_termination"]}});
        bytes += serde_json::to_vec(&attempt)
            .map_err(|e| e.to_string())?
            .len()
            + 1;
        if bytes > MAX_NATIVE_ATTEMPT_MEMORY_BYTES {
            return Err(
                "Native attempt memory exceeds its bound; no silent history truncation".into(),
            );
        }
        attempts.push(attempt);
    }
    Ok(json!(attempts))
}
fn compact_entry(sequence: usize, action: &str, request: Value, event: Value) -> Entry {
    Entry {
        schema: ENTRY_SCHEMA.into(),
        sequence,
        action: action.into(),
        request,
        event,
        executor_version: if action == "import" { Some(2) } else { None },
        outcome: Value::Null,
        project: Value::Null,
        native: Value::Null,
    }
}
fn entry_shape(entry: &Entry) -> Result<()> {
    if entry.schema == ENTRY_SCHEMA {
        if !entry.project.is_null() || !entry.native.is_null() {
            return Err("Compact journal cannot carry an asserted cached state".into());
        }
        if (entry.action == "import") != entry.executor_version.is_some() {
            return Err("Compact import must pin its executor".into());
        }
        let source_event = matches!(entry.action.as_str(), "transact" | "undo_commit");
        if (source_event && !entry.outcome.is_object())
            || (!source_event && !entry.outcome.is_null())
        {
            return Err("Compact source event requires its exact canonical outcome".into());
        }
    } else if entry.schema != LEGACY_ENTRY_SCHEMA
        || !entry.event.is_null()
        || entry.executor_version.is_some()
        || !entry.outcome.is_null()
    {
        return Err("Unsupported designer journal schema".into());
    }
    Ok(())
}
impl Current {
    fn from_import(directory: PathBuf, entry: Entry) -> Result<Self> {
        entry_shape(&entry)?;
        if entry.action != "import" || entry.sequence != 0 || !entry.event.is_null() {
            return Err("Journal must start with one immutable import".into());
        }
        let replay = if entry.schema == LEGACY_ENTRY_SCHEMA {
            core::ReplaySession::from_project(&entry.project)
        } else {
            core::ReplaySession::from_import(&entry.request)
        }
        .map_err(|e| e.to_string())?;
        if replay.revision() != 0
            || (entry.schema == LEGACY_ENTRY_SCHEMA
                && replay.project_value().map_err(|e| e.to_string())?["genesis"]
                    != core::create(&entry.request).map_err(|e| e.to_string())?["genesis"])
        {
            return Err("Import source differs from journal genesis".into());
        }
        if entry.schema == ENTRY_SCHEMA
            && replay.project_value().map_err(|e| e.to_string())?["executor_version"]
                != json!(entry.executor_version.unwrap())
        {
            return Err("Unsupported pinned designer executor".into());
        }
        let state = Entry {
            schema: ENTRY_SCHEMA.into(),
            sequence: 0,
            action: "import".into(),
            request: Value::Null,
            event: Value::Null,
            outcome: Value::Null,
            executor_version: None,
            project: replay.project_value().map_err(|e| e.to_string())?,
            native: initial_native(),
        };
        if entry.schema == LEGACY_ENTRY_SCHEMA
            && (entry.project != state.project || entry.native != state.native)
        {
            return Err("Legacy import does not replay to its saved state".into());
        }
        Ok(Self {
            directory,
            entries: vec![entry],
            retained_bytes: vec![],
            state,
            replay,
        })
    }
    fn event_for(&self, entry: &Entry) -> Result<Value> {
        if entry.schema == LEGACY_ENTRY_SCHEMA {
            let events = entry.project["events"]
                .as_array()
                .ok_or("Legacy events missing")?;
            if events.len() != self.replay.revision() as usize + 1 {
                return Err("Legacy event count differs".into());
            }
            let event = events.last().ok_or("Legacy event missing")?.clone();
            if event["request"] != entry.request {
                return Err("Legacy event request differs".into());
            }
            Ok(event)
        } else {
            if !entry.request.is_null() {
                return Err("Compact source event duplicates its request".into());
            }
            Ok(entry.event.clone())
        }
    }
    fn validate_next(&self, entry: &Entry) -> Result<()> {
        entry_shape(entry)?;
        if entry.sequence != self.entries.len() {
            return Err("Designer journal sequence differs".into());
        }
        match entry.action.as_str() {
            "transact" | "undo_commit" => {
                if outstanding(&self.state.native) {
                    return Err("Native operation unresolved; reconcile before editing".into());
                }
                let event = self.event_for(entry)?;
                if entry.schema == LEGACY_ENTRY_SCHEMA
                    && self.state.project["executor_version"] == 1
                {
                    if entry.project["genesis"] != self.state.project["genesis"]
                        || entry.project["executor_version"] != 1
                        || entry.project["events"].as_array().unwrap()
                            [..self.replay.revision() as usize]
                            != self.state.project["events"].as_array().unwrap()[..]
                    {
                        return Err("Legacy source prefix changed".into());
                    }
                    core::replay(&entry.project).map_err(|e| e.to_string())?;
                    return Ok(());
                }
                let expected_kind = if entry.action == "transact" {
                    "transaction"
                } else {
                    "undo"
                };
                if event["kind"] != expected_kind {
                    return Err("Journal event kind differs from its action".into());
                }
                if entry.schema == ENTRY_SCHEMA {
                    let outcome = self
                        .replay
                        .prepared_projection(&event)
                        .map_err(|e| e.to_string())?;
                    if outcome != entry.outcome {
                        return Err("Journal event differs from its canonical outcome".into());
                    }
                } else {
                    self.replay
                        .verify_retained_event(&event)
                        .map_err(|e| e.to_string())?;
                }
            }
            "native_reserved" | "native_settled" => {
                if !entry.event.is_null() {
                    return Err("Native journal record cannot carry a source event".into());
                }
                native::replay_transition(&self.state, entry)?;
                native::validate_retained_baseline(&self.entries, entry)?;
            }
            _ => return Err("Invalid designer journal transition".into()),
        }
        Ok(())
    }
    fn append(&mut self, entry: Entry) -> Result<()> {
        self.validate_next(&entry)?;
        if matches!(entry.action.as_str(), "transact" | "undo_commit") {
            let event = self.event_for(&entry)?;
            if entry.schema == LEGACY_ENTRY_SCHEMA && self.state.project["executor_version"] == 1 {
                self.replay =
                    core::ReplaySession::from_project(&entry.project).map_err(|e| e.to_string())?;
                self.state.project = entry.project.clone();
            } else {
                self.replay
                    .append_event(&event)
                    .map_err(|e| e.to_string())?;
                self.state.project["events"]
                    .as_array_mut()
                    .unwrap()
                    .push(event);
            }
            self.state.native = source_native(
                &self.state.native,
                &self.replay.snapshot_value().map_err(|e| e.to_string())?,
            );
        } else {
            self.state.native = native::replay_transition(&self.state, &entry)?;
        }
        if entry.schema == LEGACY_ENTRY_SCHEMA
            && (entry.project != self.state.project || entry.native != self.state.native)
        {
            return Err("Legacy journal differs from exact replay".into());
        }
        self.state.sequence = entry.sequence;
        self.state.action = entry.action.clone();
        self.entries.push(entry);
        Ok(())
    }
}

impl Service {
    pub fn open(config: Config) -> Result<Self> {
        Self::open_with_actor(config, ActorMode::Operator)
    }
    pub fn open_with_actor(config: Config, actor: ActorMode) -> Result<Self> {
        if !config.root.is_absolute() {
            return Err("Designer root must be absolute".into());
        }
        super::no_links_before_create(&config.root)?;
        fs::create_dir_all(&config.root).map_err(|e| e.to_string())?;
        crate::field_view::no_links(&config.root).map_err(|e| e.to_string())?;
        let root = native_path_spelling(fs::canonicalize(config.root).map_err(|e| e.to_string())?);
        let lock = root.join("owner.lock");
        super::no_links_before_create(&lock)?;
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock)
            .map_err(|e| e.to_string())?;
        lease
            .try_lock()
            .map_err(|_| "Another process owns this designer namespace")?;
        let mut service = Self {
            root,
            namespace_id: String::new(),
            projects: BTreeMap::new(),
            unavailable: BTreeMap::new(),
            bytes: 0,
            failed: false,
            closed: false,
            lease,
            actor,
        };
        let mut directories = vec![];
        for item in fs::read_dir(&service.root).map_err(|e| e.to_string())? {
            let item = item.map_err(|e| e.to_string())?;
            let name = item
                .file_name()
                .to_str()
                .ok_or("Non-text designer root entry")?
                .to_owned();
            crate::field_view::no_links(&item.path()).map_err(|e| e.to_string())?;
            if matches!(name.as_str(), "owner.lock" | "namespace.json") {
                continue;
            }
            if innocuous_metadata(&item)? {
                continue;
            }
            if name == "native" {
                if !item.file_type().map_err(|e| e.to_string())?.is_dir() {
                    return Err("Native evidence root must be a directory".into());
                }
                continue;
            }
            if name.len() != 5
                || !name.starts_with('p')
                || !name[1..].bytes().all(|b| b.is_ascii_digit())
                || !item.file_type().map_err(|e| e.to_string())?.is_dir()
            {
                return Err("Unexpected designer namespace entry; retained for inspection".into());
            }
            directories.push(item.path());
        }
        directories.sort();
        if directories.len() > MAX_PROJECTS {
            return Err("Designer project allowance exceeded".into());
        }
        for directory in directories {
            service.load(&directory)?;
        }
        // Never turn another project kind into an imported-HFSS writer.
        service.namespace_id = crate::source_namespace::open(
            &service.root,
            NAMESPACE_SCHEMA,
            !service.failed && service.projects.is_empty() && service.unavailable.is_empty(),
        )?;
        Ok(service)
    }
    fn load(&mut self, directory: &Path) -> Result<()> {
        let mut files = vec![];
        for item in fs::read_dir(directory).map_err(|e| e.to_string())? {
            let item = item.map_err(|e| e.to_string())?;
            crate::field_view::no_links(&item.path()).map_err(|e| e.to_string())?;
            let name = item
                .file_name()
                .to_str()
                .ok_or("Non-text designer journal entry")?
                .to_owned();
            if innocuous_metadata(&item)? {
                continue;
            }
            if name.ends_with(".partial") {
                self.failed = true;
                continue;
            }
            if name.len() != 13
                || !name.ends_with(".json")
                || !name[..8].bytes().all(|b| b.is_ascii_digit())
            {
                return Err("Unexpected designer journal entry; retained for inspection".into());
            }
            files.push(item.path());
        }
        files.sort();
        if files.is_empty() {
            self.failed = true;
            return Ok(());
        }
        if files.len() > MAX_ENTRIES {
            return Err("Designer journal allowance exceeded".into());
        }
        let mut records = Vec::new();
        for (index, path) in files.iter().enumerate() {
            if path.file_name().and_then(|n| n.to_str()) != Some(&format!("{index:08}.json")) {
                return Err("Designer journal has a missing or reordered sequence".into());
            }
            let raw = read_document_bytes(path)?;
            let entry: Entry =
                serde_json::from_value(decode_json(&raw)?).map_err(|e| e.to_string())?;
            if entry.sequence != index {
                return Err("Designer journal sequence differs".into());
            }
            self.bytes = self
                .bytes
                .checked_add(fs::metadata(path).map_err(|e| e.to_string())?.len())
                .ok_or("Designer journal size overflow")?;
            if self.bytes > MAX_TOTAL {
                return Err("Designer storage allowance exceeded".into());
            }
            records.push((entry, raw));
        }
        let first = &records.first().ok_or("Missing designer import")?.0;
        let legacy = first.schema == LEGACY_ENTRY_SCHEMA && first.project["executor_version"] == 1;
        let imported_id = first.request["project_id"]
            .as_str()
            .ok_or("Missing designer project identity")?
            .to_owned();
        native::identifier(&imported_id)?;
        if self.projects.contains_key(&imported_id) || self.unavailable.contains_key(&imported_id) {
            return Err("Duplicate designer project identity".into());
        }
        enum LoadError {
            Legacy(String),
            Other(String),
        }
        let replay = (|| {
            let mut loaded: Option<Current> = None;
            for (entry, raw) in records {
                if legacy && entry.schema == LEGACY_ENTRY_SCHEMA {
                    core::replay(&entry.project).map_err(|error| {
                        if error.code == "LEGACY_EXECUTOR_INCOMPATIBLE" {
                            LoadError::Legacy(error.to_string())
                        } else {
                            LoadError::Other(error.to_string())
                        }
                    })?;
                }
                if let Some(current) = loaded.as_mut() {
                    current.append(entry).map_err(LoadError::Other)?;
                } else {
                    loaded = Some(
                        Current::from_import(directory.into(), entry).map_err(LoadError::Other)?,
                    );
                }
                loaded.as_mut().unwrap().retained_bytes.push(raw);
            }
            loaded.ok_or_else(|| LoadError::Other("Missing designer import".to_owned()))
        })();
        let current = match replay {
            Ok(current) => current,
            Err(LoadError::Legacy(reason)) => {
                self.unavailable.insert(
                    imported_id,
                    UnavailableProject {
                        directory: directory.into(),
                        reason,
                    },
                );
                return Ok(());
            }
            Err(LoadError::Other(error)) => return Err(error),
        };
        let project_id = current.state.project["genesis"]["project_id"]
            .as_str()
            .ok_or("Missing designer project identity")?
            .to_owned();
        if self.projects.insert(project_id, current).is_some() {
            return Err("Duplicate designer project identity".into());
        }
        Ok(())
    }
    fn writable(&self) -> Result<()> {
        if self.closed {
            return Err("Designer source owner is closed".into());
        }
        if self.failed {
            return Err(
                "Designer journal has an unresolved interrupted write; mutations are frozen".into(),
            );
        }
        Ok(())
    }
    fn current(&self, project_id: &str) -> Result<&Current> {
        if let Some(project) = self.unavailable.get(project_id) {
            return Err(format!(
                "Designer project is unavailable: {}. Retained evidence: {}",
                project.reason,
                project.directory.display()
            ));
        }
        self.projects
            .get(project_id)
            .ok_or_else(|| "Unknown imported-HFSS designer project".into())
    }
    fn admit_origin(&self, request: &Value) -> Result<()> {
        if self.actor == ActorMode::Agent && request["origin"]["kind"] != "agent" {
            return Err("Agent execution cannot claim user or rule origin; the trusted launcher fixes the actor mode".into());
        }
        Ok(())
    }
    fn admit_import(&self) -> Result<()> {
        if self.actor == ActorMode::Agent {
            return Err("The operator must admit the base HFSS project and editable bounds before agent execution".into());
        }
        Ok(())
    }
    /// Re-read immutable files before mutation. A local lease does not prevent an
    /// external editor from replacing files; changed history is never overwritten.
    fn verify_retained(&mut self, project_id: &str) -> Result<()> {
        let current = self.current(project_id)?;
        let result = (|| {
            crate::field_view::no_links(&self.root).map_err(|e| e.to_string())?;
            let namespace = read_json(&self.root.join("namespace.json"))?;
            if namespace["schema"] != NAMESPACE_SCHEMA
                || namespace["namespace_id"] != self.namespace_id
            {
                return Err("Designer namespace changed outside its owner".into());
            }
            let mut count = 0;
            for item in fs::read_dir(&current.directory).map_err(|e| e.to_string())? {
                let item = item.map_err(|e| e.to_string())?;
                crate::field_view::no_links(&item.path()).map_err(|e| e.to_string())?;
                if !innocuous_metadata(&item)? {
                    count += 1;
                }
            }
            if count != current.entries.len() {
                return Err("Designer journal changed outside its owner".into());
            }
            for (entry, expected) in current.entries.iter().zip(&current.retained_bytes) {
                let actual = read_document_bytes(
                    &current
                        .directory
                        .join(format!("{:08}.json", entry.sequence)),
                )?;
                if actual != *expected {
                    return Err("Designer immutable history changed outside its owner".into());
                }
            }
            Ok(())
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn commit(&mut self, project_id: &str, entry: Entry) -> Result<()> {
        self.writable()?;
        self.verify_retained(project_id)?;
        let current = self.current(project_id)?;
        if current.entries.len() >= MAX_ENTRIES || entry.sequence != current.entries.len() {
            return Err("Designer journal sequence or allowance refused".into());
        }
        current.validate_next(&entry)?;
        let directory = current.directory.clone();
        let raw = self.write_entry(&directory, &entry)?;
        if let Err(error) = self.projects.get_mut(project_id).unwrap().append(entry) {
            self.failed = true;
            return Err(format!(
                "Durable journal append requires reconciliation: {error}"
            ));
        }
        self.projects
            .get_mut(project_id)
            .unwrap()
            .retained_bytes
            .push(raw);
        Ok(())
    }
    fn write_entry(&mut self, directory: &Path, entry: &Entry) -> Result<Vec<u8>> {
        let mut raw = serde_json::to_vec_pretty(entry).map_err(|e| e.to_string())?;
        raw.push(b'\n');
        let bytes = raw.len() as u64;
        let mut reserved = self.reserved_native_bytes()?;
        if entry.action == "native_settled"
            && let Some(current) = self.projects.values().find(|c| c.directory == directory) {
                let next = native::replay_transition(current.last(), entry)?;
                if !outstanding(&next) {
                    reserved = reserved.saturating_sub(
                        current.state.native["operation"]["settlement_reserved_bytes"]
                            .as_u64()
                            .unwrap_or(0),
                    );
                }
            }
        if bytes > MAX_DOCUMENT
            || self.bytes.saturating_add(bytes).saturating_add(reserved) > MAX_TOTAL
        {
            return Err("Designer storage allowance exhausted".into());
        }
        crate::field_view::no_links(directory).map_err(|e| e.to_string())?;
        if let Err(error) = crate::atomic_json_new(
            &directory.join(format!("{:08}.json", entry.sequence)),
            entry,
        ) {
            self.failed = true;
            return Err(format!(
                "Designer commit was not acknowledged durable; retained files require reconciliation: {error}"
            ));
        }
        self.bytes += bytes;
        Ok(raw)
    }
    pub fn capabilities(&self) -> Value {
        json!({"schema":"metaclaw.designer-service-capabilities/1","available":!self.failed&&!self.closed,
            "actor_mode":self.actor.label(),
            "namespace_id":self.namespace_id,"project_kind":"imported_hfss",
            "exclusive_writer":true,"durable_memory":true,"selective_undo":true,
            "native_admission":"trusted_configured_adapter_only","core":core::capabilities(),
            "native_analyze":false,"scientific_qualification":false})
    }
    /// Resolve an intent against the exact retained revision without mutation.
    /// The caller must still review and commit through the existing transaction owner.
    pub fn preview_intent(&self, project_id: &str, request: &Value) -> Result<Value> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Query {
            intent: Value,
            selection: Value,
        }
        let query: Query = serde_json::from_value(request.clone()).map_err(|e| e.to_string())?;
        let current = self.current(project_id)?;
        let snapshot = current.replay.snapshot_value().map_err(|e| e.to_string())?;
        core::compile_intent(&snapshot, &query.intent, &query.selection).map_err(|e| e.to_string())
    }
    pub fn import(&mut self, request: &Value) -> Result<Value> {
        self.admit_import()?;
        self.writable()?;
        let candidate = Current::from_import(
            PathBuf::new(),
            compact_entry(0, "import", request.clone(), Value::Null),
        )?;
        let id = candidate.state.project["genesis"]["project_id"]
            .as_str()
            .ok_or("Missing designer project identity")?
            .to_owned();
        if self.unavailable.contains_key(&id) {
            return Err(
                "Unavailable project identity remains reserved; import under a new identity".into(),
            );
        }
        if let Some(current) = self.projects.get(&id) {
            if current.entries[0].request == *request {
                return self.get(&id);
            }
            return Err(
                "Designer project identity already has a different immutable import".into(),
            );
        }
        if self.projects.len() + self.unavailable.len() >= MAX_PROJECTS {
            return Err("Designer project allowance exhausted".into());
        }
        let directory = (0..MAX_PROJECTS)
            .map(|n| self.root.join(format!("p{n:04}")))
            .find(|p| !p.exists())
            .ok_or("Designer project directory allowance exhausted")?;
        super::no_links_before_create(&directory)?;
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        let retained_bytes = match self.write_entry(&directory, &candidate.entries[0]) {
            Ok(raw) => vec![raw],
            Err(error) => {
                self.failed = true;
                return Err(error);
            }
        };
        self.projects.insert(
            id.clone(),
            Current {
                directory,
                retained_bytes,
                ..candidate
            },
        );
        self.get(&id)
    }
    pub fn get(&mut self, project_id: &str) -> Result<Value> {
        self.verify_retained(project_id)?;
        let current = self.current(project_id)?;
        let mut native = current.last().native.clone();
        if native["operation"]["source_anchor"].is_object() {
            native["operation"]["source_anchor"]
                .as_object_mut()
                .unwrap()
                .remove("data");
            native["operation"]["source_anchor"]["data_omitted"] = json!(true);
        }
        if native["status"] == "pending" {
            native["status"] = json!("unknown");
            native["reason"] = json!(
                "Durable reservation requires exact outcome reconciliation; no redispatch is allowed"
            );
        }
        Ok(
            json!({"schema":"metaclaw.designer-service-project/1","namespace_id":self.namespace_id,
            "project":current.last().project,"snapshot":current.replay.snapshot_value().map_err(|e|e.to_string())?,
            "native":native,"unresolved_write":self.failed}),
        )
    }
    pub fn list(&mut self) -> Result<Value> {
        let mut result=self.projects.keys().cloned().collect::<Vec<_>>().iter().map(|id| self.get(id).map(|v| json!({"project_id":id,"availability":"available",
            "revision":v["snapshot"]["revision"],"title":v["snapshot"]["title"],"native_status":v["native"]["status"]})))
            .collect::<Result<Vec<_>>>()?;
        result.extend(self.unavailable.iter().map(|(id,p)|json!({"project_id":id,"availability":"unavailable","reason":p.reason,"evidence_path":p.directory,"mutations_allowed":false})));
        Ok(json!(result))
    }
    pub fn history(&mut self, project_id: &str) -> Result<Value> {
        self.verify_retained(project_id)?;
        let current = self.current(project_id)?;
        let attempts = native_attempt_memory(current)?;
        Ok(
            json!({"schema":"metaclaw.designer-service-history/1","project_id":project_id,
            "native_attempts":attempts,
            "events":current.last().project["events"],"journal":current.entries.iter().map(|entry|
                json!({"sequence":entry.sequence,"action":entry.action,"native_status":
                    if entry.action=="native_reserved" {json!("pending")} else { attempts.as_array().unwrap().iter().find(|a|a["journal_sequence"]==entry.sequence).map(|a|a["status"].clone()).unwrap_or(Value::Null) }})).collect::<Vec<_>>()}),
        )
    }
    pub fn context(&mut self, project_id: &str, request: &Value) -> Result<Value> {
        let current = self.get(project_id)?;
        let context = self
            .current(project_id)?
            .replay
            .context(request)
            .map_err(|e| e.to_string())?;
        let attempts = native_attempt_memory(self.current(project_id)?)?;
        let value = json!({"schema":"metaclaw.designer-service-context/1","namespace_id":self.namespace_id,"actor_mode":self.actor.label(),
            "context":context,"native":{"status":current["native"]["status"],
            "physical_revision":current["native"]["physical_revision"],
            "verified_binding":current["native"]["verified_binding"],
            "observation_context":observation_context(&current),
            "attempts":attempts,
            "pending_operation":if !outstanding(&current["native"]) {Value::Null} else {
                json!({"operation_id":current["native"]["operation"]["operation_id"],
                    "expected_revision":current["native"]["operation"]["expected_revision"],
                    "report_path":current["native"]["operation"]["report_path"]})
            },"scientific_qualification":false}});
        let maximum = request["max_bytes"]
            .as_u64()
            .ok_or("Context max_bytes required")?;
        if serde_json::to_vec(&value).map_err(|e| e.to_string())?.len() as u64 > maximum {
            return Err(
                "Mandatory source and native-state context exceeds max_bytes; no silent truncation"
                    .into(),
            );
        }
        Ok(value)
    }
    pub fn preview_transaction(&mut self, project_id: &str, request: &Value) -> Result<Value> {
        self.admit_origin(request)?;
        self.verify_retained(project_id)?;
        self.current(project_id)?
            .replay
            .preview_transaction(request)
            .map_err(|e| e.to_string())
    }
    pub fn preview_undo(&mut self, project_id: &str, request: &Value) -> Result<Value> {
        self.verify_retained(project_id)?;
        self.current(project_id)?
            .replay
            .preview_undo(request)
            .map_err(|e| e.to_string())
    }
    pub fn transact(&mut self, project_id: &str, request: &Value) -> Result<Value> {
        self.mutate(project_id, request, false)
    }
    pub fn commit_undo(&mut self, project_id: &str, request: &Value) -> Result<Value> {
        self.mutate(project_id, request, true)
    }
    fn mutate(&mut self, project_id: &str, request: &Value, undo: bool) -> Result<Value> {
        self.admit_origin(request)?;
        self.writable()?;
        self.verify_retained(project_id)?;
        let current = self.current(project_id)?;
        let event = if undo {
            current.replay.prepare_undo(request)
        } else {
            current.replay.prepare_transaction(request)
        }
        .map_err(|e| e.to_string())?;
        if event.is_none() {
            let mut result = self.get(project_id)?;
            result["status"] = json!("replayed");
            return Ok(result);
        }
        if outstanding(&current.last().native) {
            return Err("Native operation outcome is unresolved; reconcile before editing".into());
        }
        let mut entry = compact_entry(
            current.entries.len(),
            if undo { "undo_commit" } else { "transact" },
            Value::Null,
            event.unwrap(),
        );
        entry.outcome = current
            .replay
            .prepared_projection(&entry.event)
            .map_err(|e| e.to_string())?;
        self.commit(project_id, entry)?;
        let mut result = self.get(project_id)?;
        result["status"] = json!("applied");
        Ok(result)
    }
    pub fn close(mut self) -> Result<Value> {
        self.closed = true;
        self.lease.unlock().map_err(|e| e.to_string())?;
        Ok(
            json!({"schema":"metaclaw.designer-source-close/1","lease_released":true,
            "unresolved_write":self.failed,"unresolved_native":self.projects.values().any(|p|outstanding(&p.last().native))}),
        )
    }
}
