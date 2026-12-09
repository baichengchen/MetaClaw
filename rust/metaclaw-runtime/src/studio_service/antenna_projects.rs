//! Shared authoring documents for independently paired browsers of one runtime.
//! This store contains drafts/history and result locators, never solver results.
//! The HTTP owner authenticates every caller before entering this module.
use super::{Result, State};
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, TransactionBehavior, config::DbConfig, limits::Limit,
    params,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub(super) const PREFIX: &str = "/api/antenna/live/workspace/projects";
pub(super) const DOCUMENT_LIMIT: usize = 12 * 1024 * 1024;
pub(super) const REQUEST_LIMIT: usize = DOCUMENT_LIMIT + 4096;
const DATABASE_LIMIT: u64 = 64 * 1024 * 1024;
const APP_ID: i64 = 0x4d435041;
const IDS: [&str; 4] = [
    "recent-projects",
    "metamaterial-antenna",
    "metarayban",
    "metamaterial-results",
];
const PRESETS: [&str; 6] = [
    "workspace",
    "metamaterial-antenna",
    "metarayban",
    "custom",
    "empty",
    "flexible-antenna",
];
const DOCUMENT_SCHEMA: &str = "metahz.antenna-project/1";

pub(super) fn owns(path: &str) -> bool {
    path == PREFIX || path.starts_with(&format!("{PREFIX}/"))
}

#[derive(Debug)]
pub(super) struct Error {
    pub status: u16,
    pub payload: Value,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}",
            self.payload["message"]
                .as_str()
                .unwrap_or("Antenna project request refused")
        )
    }
}
impl std::error::Error for Error {}
fn reject(message: &str) -> Box<dyn std::error::Error + Send + Sync> {
    Box::new(Error {
        status: 422,
        payload: json!({"error":"invalid_project", "message":message}),
    })
}
fn identifier(id: &str) -> Result<()> {
    if IDS.contains(&id) {
        Ok(())
    } else {
        Err(reject("Unsupported antenna project document"))
    }
}
fn bounded_text(value: &Value, max: usize) -> bool {
    value
        .as_str()
        .is_some_and(|s| !s.is_empty() && s.len() <= max && !s.chars().any(char::is_control))
}
fn object_keys(value: &Value, required: &[&str], optional: &[&str]) -> bool {
    value.as_object().is_some_and(|o| {
        required.iter().all(|key| o.contains_key(*key))
            && o.keys()
                .all(|key| required.contains(&key.as_str()) || optional.contains(&key.as_str()))
    })
}
fn safe_json(value: &Value, depth: usize, nodes: &mut usize) -> Result<()> {
    *nodes += 1;
    if depth > 64 || *nodes > 750_000 {
        return Err(reject("Project nesting or item count exceeds its bound"));
    }
    match value {
        Value::Object(object) => {
            for (key, child) in object {
                let normalized = key.to_ascii_lowercase().replace(['_', '-'], "");
                if key.len() > 256
                    || matches!(
                        normalized.as_str(),
                        "token"
                            | "accesstoken"
                            | "refreshtoken"
                            | "apikey"
                            | "password"
                            | "credentials"
                            | "authorization"
                            | "secret"
                            | "privatekey"
                            | "controltoken"
                            | "metaclawtoken"
                    )
                    || key.starts_with("metahz.antenna.shared-execution.")
                    || matches!(
                        normalized.as_str(),
                        "pngfrecords"
                            | "sharedsolverrecords"
                            | "savedresponses"
                            | "nativeartifacts"
                    )
                {
                    return Err(reject(
                        "Credentials, retired record stores and solver payload imports are not project documents",
                    ));
                }
                safe_json(child, depth + 1, nodes)?;
            }
        }
        Value::Array(array) => {
            for child in array {
                safe_json(child, depth + 1, nodes)?;
            }
        }
        Value::String(text) if text.len() > DOCUMENT_LIMIT => {
            return Err(reject("Project string exceeds its bound"));
        }
        _ => {}
    }
    Ok(())
}
fn validate(id: &str, document: &Value) -> Result<String> {
    identifier(id)?;
    if !object_keys(
        document,
        &["schema", "name", "preset"],
        &["draft", "history", "selection"],
    ) || document["schema"] != DOCUMENT_SCHEMA
        || !bounded_text(&document["name"], 200)
        || !document["preset"]
            .as_str()
            .is_some_and(|s| PRESETS.contains(&s))
    {
        return Err(reject("Invalid antenna project schema, name or preset"));
    }
    match id {
        "recent-projects" => {
            let selection = &document["selection"];
            if document["preset"] != "workspace"
                || document.get("draft").is_some()
                || document.get("history").is_some()
                || !object_keys(selection, &["preset"], &["pane"])
                || !selection["preset"]
                    .as_str()
                    .is_some_and(|s| PRESETS[1..].contains(&s))
                || selection
                    .get("pane")
                    .is_some_and(|pane| !matches!(pane.as_str(), Some("design" | "simulation")))
            {
                return Err(reject(
                    "Recent projects require a current preset and may contain a valid pane",
                ));
            }
        }
        "metamaterial-results" => {
            let selection = &document["selection"];
            if document["preset"] != "metamaterial-antenna"
                || document.get("draft").is_some()
                || document.get("history").is_some()
                || !object_keys(
                    selection,
                    &["kind"],
                    &[
                        "record_id",
                        "run_id",
                        "candidate_id",
                        "follow",
                        "show_native",
                    ],
                )
                || !matches!(
                    selection["kind"].as_str(),
                    Some("none" | "catalog" | "runtime")
                )
            {
                return Err(reject(
                    "Results synchronization accepts only current result locators",
                ));
            }
            for key in ["record_id", "run_id", "candidate_id"] {
                if selection.get(key).is_some_and(|v| {
                    !bounded_text(v, 200)
                        || !v
                            .as_str()
                            .unwrap_or_default()
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
                }) {
                    return Err(reject("Invalid result locator"));
                }
            }
            for key in ["follow", "show_native"] {
                if selection.get(key).is_some_and(|v| !v.is_boolean()) {
                    return Err(reject("Invalid result display selection"));
                }
            }
            if selection["kind"] == "catalog" && !bounded_text(&selection["record_id"], 200)
                || selection["kind"] == "runtime" && !bounded_text(&selection["run_id"], 200)
            {
                return Err(reject("Selected result needs its exact recorded owner"));
            }
        }
        "metamaterial-antenna" | "metarayban" => {
            if document["preset"] != id
                || !document["draft"].is_object()
                || document.get("history").is_some_and(|v| !v.is_object())
                || document.get("selection").is_some()
            {
                return Err(reject(
                    "Authoring document must contain its matching draft and optional edit history",
                ));
            }
        }
        _ => unreachable!(),
    }
    safe_json(document, 0, &mut 0)?;
    let encoded = serde_json::to_string(document)?;
    if encoded.len() > DOCUMENT_LIMIT {
        return Err(reject("Antenna project exceeds 12 MiB"));
    }
    Ok(encoded)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Save {
    namespace: String,
    expected_revision: u64,
    document: Value,
}

pub(super) struct Projects {
    path: PathBuf,
    connection: Connection,
    namespace: String,
}
impl Projects {
    /// The existing per-user settings directory is stable across runtime slots.
    /// No browser can supply a filesystem path, runtime ID or namespace binding.
    pub(super) fn open(root: &Path) -> Result<Self> {
        if !root.is_absolute() {
            return Err(reject("An absolute runtime settings directory is required"));
        }
        // A fresh installed runtime may not have saved any settings yet. Inspect
        // the nearest existing ancestor before creating the configured directory,
        // including dangling links/reparse points which Path::exists can miss.
        let mut existing = root;
        loop {
            match fs::symlink_metadata(existing) {
                Ok(metadata) => {
                    crate::field_view::no_links(existing)?;
                    if !metadata.is_dir() {
                        return Err(reject("Runtime settings path contains a non-directory"));
                    }
                    break;
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    existing = existing
                        .parent()
                        .ok_or_else(|| reject("Runtime settings ancestor is unavailable"))?;
                }
                Err(error) => return Err(error.into()),
            }
        }
        fs::create_dir_all(root)?;
        crate::field_view::no_links(root)?;
        let path = root.join("antenna-projects.sqlite3");
        Self::check_paths(&path)?;
        let existed = path.exists();
        let mut connection = Connection::open_with_flags(
            &path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX
                | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;
        connection.busy_timeout(Duration::from_secs(2))?;
        connection.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, true)?;
        connection.execute_batch("PRAGMA trusted_schema=OFF; PRAGMA temp_store=MEMORY; PRAGMA cache_size=-2048; PRAGMA synchronous=FULL;")?;
        for (kind, max) in [
            (Limit::SQLITE_LIMIT_LENGTH, REQUEST_LIMIT as i32),
            (Limit::SQLITE_LIMIT_SQL_LENGTH, 16384),
            (Limit::SQLITE_LIMIT_COLUMN, 32),
            (Limit::SQLITE_LIMIT_ATTACHED, 0),
            (Limit::SQLITE_LIMIT_TRIGGER_DEPTH, 0),
            (Limit::SQLITE_LIMIT_WORKER_THREADS, 0),
        ] {
            connection.set_limit(kind, max)?;
        }
        if !existed {
            connection.execute_batch("PRAGMA page_size=4096; PRAGMA journal_mode=DELETE;")?;
            let transaction =
                connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
            transaction.execute_batch(&format!("PRAGMA application_id={APP_ID}; PRAGMA user_version=1;
                CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE projects(id TEXT PRIMARY KEY, revision INTEGER NOT NULL, updated_at TEXT NOT NULL, document TEXT NOT NULL);"))?;
            transaction.execute("INSERT INTO metadata VALUES('namespace',?)", [super::id()?])?;
            transaction.commit()?;
        }
        let app_id: i64 = connection.query_row("PRAGMA application_id", [], |row| row.get(0))?;
        let version: i64 = connection.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        if app_id != APP_ID || version != 1 {
            return Err(reject(
                "Existing project store identity is unsupported; retained without replacement",
            ));
        }
        let page_size: u32 = connection.query_row("PRAGMA page_size", [], |row| row.get(0))?;
        if page_size == 0 || page_size > 65536 {
            return Err(reject("Project database page size refused"));
        }
        connection.execute_batch(&format!(
            "PRAGMA max_page_count={};",
            DATABASE_LIMIT / u64::from(page_size)
        ))?;
        let namespace: String = connection.query_row(
            "SELECT value FROM metadata WHERE key='namespace'",
            [],
            |row| row.get(0),
        )?;
        if namespace.len() != 32
            || !namespace
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(reject(
                "Project store namespace is invalid; retained without replacement",
            ));
        }
        let service = Self {
            path,
            connection,
            namespace,
        };
        service.catalog()?;
        Ok(service)
    }
    fn check_paths(path: &Path) -> Result<()> {
        for candidate in [
            path.to_path_buf(),
            PathBuf::from(format!("{}-journal", path.display())),
            PathBuf::from(format!("{}-wal", path.display())),
            PathBuf::from(format!("{}-shm", path.display())),
        ] {
            match fs::symlink_metadata(&candidate) {
                Ok(metadata) => {
                    crate::field_view::no_links(&candidate)?;
                    if !metadata.is_file() || metadata.len() > DATABASE_LIMIT {
                        return Err(reject("Project storage type or size refused"));
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }
    fn envelope(namespace: &str, id: &str, row: Option<(i64, String, String)>) -> Result<Value> {
        let (revision, updated_at, document) = match row {
            None => (0, Value::Null, Value::Null),
            Some((revision, at, text)) => {
                if revision <= 0 || revision > 9_007_199_254_740_991 || text.len() > DOCUMENT_LIMIT
                {
                    return Err(reject("Saved project revision or size is invalid"));
                }
                let document: Value = serde_json::from_str(&text)?;
                validate(id, &document)?;
                (revision, json!(at), document)
            }
        };
        Ok(
            json!({"schema":"metahz.antenna-project-document/1", "namespace":namespace, "document_id":id,
            "revision":revision, "updated_at":updated_at, "document":document}),
        )
    }
    fn read_row(connection: &Connection, id: &str) -> Result<Option<(i64, String, String)>> {
        Ok(connection
            .query_row(
                "SELECT revision,updated_at,document FROM projects WHERE id=?",
                [id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?)
    }
    fn read(&self, id: &str) -> Result<Value> {
        identifier(id)?;
        Self::check_paths(&self.path)?;
        Self::envelope(&self.namespace, id, Self::read_row(&self.connection, id)?)
    }
    fn catalog(&self) -> Result<Value> {
        Self::check_paths(&self.path)?;
        let mut statement = self.connection.prepare(
            "SELECT id,revision,updated_at FROM projects ORDER BY updated_at DESC,id LIMIT 5",
        )?;
        let mut rows = statement.query([])?;
        let mut projects = Vec::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            identifier(&id)?;
            let revision: i64 = row.get(1)?;
            if revision <= 0 || revision > 9_007_199_254_740_991 {
                return Err(reject("Invalid stored project revision"));
            }
            projects.push(
                json!({"document_id":id,"revision":revision,"updated_at":row.get::<_,String>(2)?}),
            );
        }
        if projects.len() > IDS.len() {
            return Err(reject("Project catalog exceeds its supported owners"));
        }
        Ok(
            json!({"schema":"metahz.antenna-project-catalog/1","namespace":self.namespace,"projects":projects,
            "max_document_bytes":DOCUMENT_LIMIT,"scope":"paired browsers connected to this runtime's saved project store"}),
        )
    }
    fn save(&mut self, id: &str, request: Value) -> Result<Value> {
        identifier(id)?;
        let save: Save = serde_json::from_value(request).map_err(|_| {
            reject("Project save requires namespace, expected_revision and document")
        })?;
        let encoded = validate(id, &save.document)?;
        if save.expected_revision >= 9_007_199_254_740_991 {
            return Err(reject("Project revision exceeds the safe integer range"));
        }
        Self::check_paths(&self.path)?;
        let transaction = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = Self::read_row(&transaction, id)?;
        let current_revision = current.as_ref().map_or(0, |row| row.0);
        if save.namespace != self.namespace || save.expected_revision as i64 != current_revision {
            let mut payload = Self::envelope(&self.namespace, id, current)?;
            payload["error"] = json!("conflict");
            payload["reason"] = json!(if save.namespace != self.namespace {
                "namespace_changed"
            } else {
                "revision_changed"
            });
            payload["message"] = json!(
                "Antenna project changed. Review the current version before saving; your draft was not overwritten."
            );
            return Err(Box::new(Error {
                status: 409,
                payload,
            }));
        }
        let revision = current_revision + 1;
        let milliseconds =
            u64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis())?;
        let at = crate::lens_jobs::utc_iso(milliseconds)?;
        transaction.execute("INSERT INTO projects(id,revision,updated_at,document) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,updated_at=excluded.updated_at,document=excluded.document",
            params![id, revision, at, encoded])?;
        transaction.commit()?;
        // FULL synchronous transaction commits before returning a new revision.
        Ok(
            json!({"schema":"metahz.antenna-project-document/1", "namespace":self.namespace,"document_id":id,
            "revision":revision,"updated_at":at,"document":save.document}),
        )
    }
    pub(super) fn dispatch(&mut self, path: &str, post: bool, request: Value) -> Result<Value> {
        if path == PREFIX && !post {
            return self.catalog();
        }
        let id = path
            .strip_prefix(&format!("{PREFIX}/"))
            .ok_or_else(|| reject("Unsupported project operation"))?;
        if post {
            self.save(id, request)
        } else {
            self.read(id)
        }
    }
}

impl State {
    pub(super) fn antenna_projects_api(
        &mut self,
        path: &str,
        post: bool,
        request: Value,
    ) -> Result<Value> {
        let service = self.antenna_projects.as_mut().ok_or_else(|| Box::new(Error {
            status: 503, payload: json!({"error":"project_sync_unavailable", "message":self.antenna_projects_error.as_deref().unwrap_or("This runtime has no persistent suite settings owner. Local drafts remain available.")})
        }))?;
        service.dispatch(path, post, request)
    }
}

#[cfg(test)]
mod tests;
