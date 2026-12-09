//! Original five-table ArtifactStore schema with bounded documents and atomic CAS.
//! A writable store is used only below the application owner's leased root.
//! Existing native evidence is opened read-only; opening it never creates a store.
use super::Result;
use metaclaw_amplifier::t1::protocol::identifier;
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, TransactionBehavior, config::DbConfig, limits::Limit,
    params,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};
const DOCUMENT: usize = 8 << 20;
const DATABASE: u64 = 64 << 20;
const SCHEMA:&str="CREATE TABLE IF NOT EXISTS format_metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT OR IGNORE INTO format_metadata VALUES('new_record_format','metaclaw.yaml-data/1');
CREATE TABLE IF NOT EXISTS entities(id TEXT PRIMARY KEY, kind TEXT NOT NULL, revision INTEGER NOT NULL, document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS revisions(id TEXT NOT NULL, revision INTEGER NOT NULL, document TEXT NOT NULL, PRIMARY KEY(id, revision));
CREATE TABLE IF NOT EXISTS events(sequence INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL, revision INTEGER NOT NULL, at TEXT NOT NULL, operation TEXT NOT NULL, document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS artifacts(id TEXT NOT NULL, name TEXT NOT NULL, content TEXT NOT NULL, PRIMARY KEY(id,name));";
fn err(e: impl std::fmt::Display) -> String {
    format!("T1 journal: {e}")
}
fn safe(p: &Path) -> Result<()> {
    crate::field_view::no_links(p).map_err(err)
}
fn identity(s: &str) -> Result<()> {
    if !identifier(s) {
        return Err("Invalid ADO entity identifier".into());
    }
    Ok(())
}
fn text(s: &str) -> Result<()> {
    if s.len() > DOCUMENT {
        return Err("ADO document exceeds 8 MiB".into());
    }
    Ok(())
}
pub(super) fn decode(s: &str) -> Result<Value> {
    text(s)?;
    serde_yaml_ng::from_str(s).map_err(err)
}
pub(super) fn encode(v: &Value) -> Result<String> {
    metaclaw_contracts::yaml_output::encode(v, DOCUMENT).map_err(err)
}
pub fn artifact_name(s: &str) -> Result<()> {
    if s.is_empty()
        || s.len() > 200
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_./-".contains(&b))
    {
        return Err("Invalid artifact name".into());
    }
    for p in s.split('/') {
        let stem = p.split('.').next().unwrap_or("").to_ascii_uppercase();
        if p.is_empty()
            || [".", ".."].contains(&p)
            || p.ends_with('.')
            || ["CON", "PRN", "AUX", "NUL"].contains(&stem.as_str())
            || stem.len() == 4
                && (stem.starts_with("COM") || stem.starts_with("LPT"))
                && b"123456789".contains(&stem.as_bytes()[3])
        {
            return Err("Unsafe artifact path or Windows device name".into());
        }
    }
    Ok(())
}
pub struct Store {
    path: PathBuf,
    connection: Option<Connection>,
    read_only: bool,
}
impl Store {
    pub(super) fn directory(&self)->&Path {self.path.parent().expect("Validated absolute journal path")}
    /// `create` may initialize a new database below an already-created leased root.
    pub fn open(root: &Path, create: bool, read_only: bool) -> Result<Self> {
        if !root.is_absolute() || create && read_only {
            return Err("Explicit absolute owned root and coherent store mode required".into());
        }
        safe(root)?;
        if !root.is_dir() {
            return Err("T1 journal root must already exist".into());
        }
        let path = root.join("ado.sqlite3");
        Self::paths(&path, create)?;
        let existed = path.exists();
        let flags = (if read_only {
            OpenFlags::SQLITE_OPEN_READ_ONLY
        } else {
            OpenFlags::SQLITE_OPEN_READ_WRITE
        }) | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_NOFOLLOW
            | if create {
                OpenFlags::SQLITE_OPEN_CREATE
            } else {
                OpenFlags::empty()
            };
        let c = Connection::open_with_flags(&path, flags).map_err(err)?;
        c.busy_timeout(Duration::from_secs(10)).map_err(err)?;
        c.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, true)
            .map_err(err)?;
        c.execute_batch("PRAGMA foreign_keys=ON; PRAGMA trusted_schema=OFF; PRAGMA temp_store=MEMORY; PRAGMA cache_size=-2048;").map_err(err)?;
        for (kind, max) in [
            (Limit::SQLITE_LIMIT_LENGTH, (DOCUMENT + 4096) as i32),
            (Limit::SQLITE_LIMIT_SQL_LENGTH, 16384),
            (Limit::SQLITE_LIMIT_COLUMN, 64),
            (Limit::SQLITE_LIMIT_ATTACHED, 0),
            (Limit::SQLITE_LIMIT_TRIGGER_DEPTH, 0),
            (Limit::SQLITE_LIMIT_WORKER_THREADS, 0),
        ] {
            c.set_limit(kind, max).map_err(err)?;
        }
        if !existed {
            c.execute_batch(
                "PRAGMA page_size=4096; PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL;",
            )
            .map_err(err)?;
            let page: u32 = c
                .query_row("PRAGMA page_size", [], |r| r.get(0))
                .map_err(err)?;
            c.execute_batch(&format!(
                "PRAGMA max_page_count={};",
                DATABASE / u64::from(page)
            ))
            .map_err(err)?;
            c.execute_batch(SCHEMA).map_err(err)?;
        }
        Self::schema(&c)?;
        if !read_only {
            let mode: String = c
                .query_row("PRAGMA journal_mode", [], |r| r.get(0))
                .map_err(err)?;
            if mode != "delete" {
                return Err(
                    "T1 journal requires original DELETE journaling; no implicit migration".into(),
                );
            }
            let page: u32 = c
                .query_row("PRAGMA page_size", [], |r| r.get(0))
                .map_err(err)?;
            c.execute_batch(&format!(
                "PRAGMA max_page_count={}; PRAGMA synchronous=FULL;",
                DATABASE / u64::from(page)
            ))
            .map_err(err)?;
        }
        let out = Self {
            path,
            connection: Some(c),
            read_only,
        };
        out.check()?;
        Ok(out)
    }
    fn paths(path: &Path, allow_absent: bool) -> Result<()> {
        safe(path.parent().ok_or("Missing journal parent")?)?;
        for suffix in ["", "-journal", "-wal", "-shm"] {
            let p = PathBuf::from(format!("{}{suffix}", path.display()));
            match fs::symlink_metadata(&p) {
                Ok(m) => {
                    safe(&p)?;
                    if !m.is_file() || m.len() > DATABASE {
                        return Err("Journal or sidecar exceeds regular-file bound".into());
                    }
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::NotFound
                        && (!suffix.is_empty() || allow_absent) => {}
                Err(e) => return Err(err(e)),
            }
        }
        Ok(())
    }
    fn schema(c: &Connection) -> Result<()> {
        let count: i64 = c
            .query_row(
                "SELECT count(*) FROM sqlite_schema WHERE type IN ('trigger','view')",
                [],
                |r| r.get(0),
            )
            .map_err(err)?;
        if count != 0 {
            return Err("Unexpected journal triggers or views".into());
        }
        let names = c
            .prepare("SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name")
            .map_err(err)?
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(err)?;
        let base = names
            .iter()
            .filter(|n| !n.starts_with("campaign_"))
            .cloned()
            .collect::<Vec<_>>();
        if base
            != [
                "artifacts",
                "entities",
                "events",
                "format_metadata",
                "revisions",
                "sqlite_sequence",
            ]
        {
            return Err("Unexpected journal tables".into());
        }
        let reference = Connection::open_in_memory().map_err(err)?;
        reference
            .execute_batch(include_str!("ledger-schema.sql"))
            .map_err(err)?;
        let columns = |db: &Connection, name: &str| -> Result<Vec<(String, String, i64, i64)>> {
            db.prepare(&format!("PRAGMA table_info({name})"))
                .map_err(err)?
                .query_map([], |r| Ok((r.get(1)?, r.get(2)?, r.get(3)?, r.get(5)?)))
                .map_err(err)?
                .collect::<rusqlite::Result<Vec<_>>>()
                .map_err(err)
        };
        for name in names.iter().filter(|n| n.starts_with("campaign_")) {
            if !name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') {
                return Err("Unsafe journal extension table".into());
            }
            let expected = columns(&reference, name)?;
            if expected.is_empty() || columns(c, name)? != expected {
                return Err("Unknown or altered campaign journal extension".into());
            }
        }
        reference.close().map_err(|(_, e)| err(e))?;
        let columns = [
            (
                "format_metadata",
                vec![("key", "TEXT", 0, 1), ("value", "TEXT", 1, 0)],
            ),
            (
                "entities",
                vec![
                    ("id", "TEXT", 0, 1),
                    ("kind", "TEXT", 1, 0),
                    ("revision", "INTEGER", 1, 0),
                    ("document", "TEXT", 1, 0),
                ],
            ),
            (
                "revisions",
                vec![
                    ("id", "TEXT", 1, 1),
                    ("revision", "INTEGER", 1, 2),
                    ("document", "TEXT", 1, 0),
                ],
            ),
            (
                "events",
                vec![
                    ("sequence", "INTEGER", 0, 1),
                    ("id", "TEXT", 1, 0),
                    ("revision", "INTEGER", 1, 0),
                    ("at", "TEXT", 1, 0),
                    ("operation", "TEXT", 1, 0),
                    ("document", "TEXT", 1, 0),
                ],
            ),
            (
                "artifacts",
                vec![
                    ("id", "TEXT", 1, 1),
                    ("name", "TEXT", 1, 2),
                    ("content", "TEXT", 1, 0),
                ],
            ),
        ];
        for (table, expected) in columns {
            let rows = c
                .prepare(&format!("PRAGMA table_info({table})"))
                .map_err(err)?
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, i64>(3)?,
                        r.get::<_, i64>(5)?,
                    ))
                })
                .map_err(err)?
                .collect::<rusqlite::Result<Vec<_>>>()
                .map_err(err)?;
            let expected = expected
                .into_iter()
                .map(|(n, t, a, b)| (n.into(), t.into(), a, b))
                .collect::<Vec<_>>();
            if rows != expected {
                return Err(format!("Journal {table} schema differs"));
            }
        }
        let format: String = c
            .query_row(
                "SELECT value FROM format_metadata WHERE key='new_record_format'",
                [],
                |r| r.get(0),
            )
            .map_err(err)?;
        if format != "metaclaw.yaml-data/1" {
            return Err("Unsupported ADO journal format".into());
        }
        Ok(())
    }
    fn check(&self) -> Result<()> {
        Self::paths(&self.path, false)?;
        if self.connection.is_none() {
            return Err("T1 journal is closed".into());
        }
        Ok(())
    }
    pub(super) fn connection(&self) -> Result<&Connection> {
        self.check()?;
        self.connection
            .as_ref()
            .ok_or_else(|| "T1 journal closed".into())
    }
    pub(super) fn writable(&mut self) -> Result<&mut Connection> {
        self.check()?;
        if self.read_only {
            return Err("Read-only evidence journal cannot be changed".into());
        }
        self.connection
            .as_mut()
            .ok_or_else(|| "T1 journal closed".into())
    }
    pub fn get(&self, id: &str, revision: Option<u64>) -> Result<Option<Value>> {
        identity(id)?;
        let c = self.connection()?;
        let data: Option<(i64, String)> = if let Some(r) = revision {
            if r == 0 || r > i64::MAX as u64 {
                return Err("Invalid document revision".into());
            }
            c.query_row(
                "SELECT revision,document FROM revisions WHERE id=? AND revision=?",
                params![id, r as i64],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(err)?
        } else {
            c.query_row(
                "SELECT revision,document FROM entities WHERE id=?",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(err)?
        };
        data.map(|(r, s)| {
            let v = decode(&s)?;
            if r <= 0 || v["id"] != id || v["revision"] != json!(r) {
                return Err("Stored entity identity or revision differs from its row".into());
            }
            Ok(v)
        })
        .transpose()
    }
    pub fn list(&self, kind: &str) -> Result<Vec<Value>> {
        if kind.is_empty() || kind.len() > 96 {
            return Err("Bounded entity kind required".into());
        }
        let mut statement = self
            .connection()?
            .prepare("SELECT document FROM entities WHERE kind=? ORDER BY rowid DESC LIMIT 100")
            .map_err(err)?;
        let mut rows = statement.query([kind]).map_err(err)?;
        let mut out = vec![];
        let mut bytes = 0usize;
        while let Some(r) = rows.next().map_err(err)? {
            let s: String = r.get(0).map_err(err)?;
            bytes = bytes.checked_add(s.len()).ok_or("Journal list overflow")?;
            if bytes > DOCUMENT {
                return Err("Journal list exceeds 8 MiB response".into());
            }
            out.push(decode(&s)?);
        }
        Ok(out)
    }
    /// Full bounded inventory for an owner; unlike the public recent list this
    /// refuses truncation, so accounting cannot overlook older reservations.
    pub(super) fn inventory(&self, kind: &str) -> Result<Vec<Value>> {
        if kind.is_empty() || kind.len() > 96 {
            return Err("Bounded entity kind required".into());
        }
        let mut statement = self
            .connection()?
            .prepare(
                "SELECT id,revision,document FROM entities WHERE kind=? ORDER BY rowid LIMIT 10001",
            )
            .map_err(err)?;
        let mut rows = statement.query([kind]).map_err(err)?;
        let mut out = vec![];
        let mut bytes = 0usize;
        while let Some(row) = rows.next().map_err(err)? {
            if out.len() == 10000 {
                return Err("Owner inventory exceeds 10000 records".into());
            }
            let id: String = row.get(0).map_err(err)?;
            let revision: i64 = row.get(1).map_err(err)?;
            let source: String = row.get(2).map_err(err)?;
            bytes = bytes
                .checked_add(source.len())
                .ok_or("Owner inventory overflow")?;
            if bytes > DOCUMENT {
                return Err("Owner inventory exceeds 8 MiB".into());
            }
            let value = decode(&source)?;
            identity(&id)?;
            if revision <= 0 || value["id"] != id || value["revision"] != json!(revision) {
                return Err("Inventory document differs from its atomic row".into());
            }
            out.push(value);
        }
        Ok(out)
    }
    pub fn save(
        &mut self,
        kind: &str,
        document: &Value,
        expected: Option<u64>,
        operation: &str,
        at: &str,
        artifacts: &BTreeMap<String, Value>,
    ) -> Result<Value> {
        self.check()?;
        if self.read_only {
            return Err("Read-only evidence journal cannot be changed".into());
        }
        let id = document["id"].as_str().ok_or("Document ID required")?;
        identity(id)?;
        if !document.is_object()
            || kind.is_empty()
            || kind.len() > 96
            || operation.is_empty()
            || operation.len() > 128
            || expected.is_some_and(|r| r == 0 || r >= i64::MAX as u64)
        {
            return Err("Invalid journal mutation metadata".into());
        }
        metaclaw_amplifier::t1::campaign::timestamp(at)?;
        let revision = expected.unwrap_or(0) + 1;
        let mut saved = document.clone();
        saved["revision"] = json!(revision);
        saved["updated_at"] = json!(at);
        let encoded = encode(&saved)?;
        if artifacts.len() > 256 {
            return Err("Too many document artifacts".into());
        }
        let mut names = std::collections::BTreeSet::new();
        let mut payloads = vec![];
        let mut total = encoded.len();
        for (name, value) in artifacts {
            artifact_name(name)?;
            if !names.insert(name.to_ascii_lowercase()) {
                return Err("Artifact names collide on Windows".into());
            }
            let mut v = value.clone();
            if ["checkpoint.yaml", "setup_result.yaml"]
                .contains(&name.rsplit('/').next().unwrap_or(""))
                && v.is_object()
                && v["id"] == id
            {
                v["revision"] = json!(revision);
                v["updated_at"] = json!(at);
            }
            let payload = if let Some(s) = v.as_str() {
                text(s)?;
                s.into()
            } else {
                encode(&v)?
            };
            total = total
                .checked_add(payload.len())
                .ok_or("Artifact allocation overflow")?;
            if total > DOCUMENT {
                return Err("Journal transaction payload exceeds 8 MiB".into());
            }
            payloads.push((format!("revisions/{revision:06}/{name}"), payload));
        }
        let c = self.connection.as_mut().ok_or("Closed journal")?;
        let tx = c
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(err)?;
        let result = (|| -> Result<()> {
            let current: Option<i64> = tx
                .query_row("SELECT revision FROM entities WHERE id=?", [id], |r| {
                    r.get(0)
                })
                .optional()
                .map_err(err)?;
            if current != expected.map(|r| r as i64) {
                return Err("This ADO document changed. Reload before applying the edit.".into());
            }
            tx.execute(
                "INSERT OR REPLACE INTO entities VALUES(?,?,?,?)",
                params![id, kind, revision as i64, encoded],
            )
            .map_err(err)?;
            tx.execute(
                "INSERT INTO revisions VALUES(?,?,?)",
                params![id, revision as i64, encoded],
            )
            .map_err(err)?;
            tx.execute(
                "INSERT INTO events(id,revision,at,operation,document) VALUES(?,?,?,?,?)",
                params![id, revision as i64, at, operation, encoded],
            )
            .map_err(err)?;
            for (name, payload) in payloads {
                tx.execute(
                    "INSERT INTO artifacts VALUES(?,?,?)",
                    params![id, name, payload],
                )
                .map_err(err)?;
            }
            Ok(())
        })();
        if let Err(e) = result {
            return match tx.rollback() {
                Ok(()) => Err(e),
                Err(rollback) => Err(format!("{e}; rollback unverified: {rollback}")),
            };
        }
        tx.commit().map_err(|e| {
            format!("Journal commit outcome unknown; reload exact revision before retry: {e}")
        })?;
        Ok(saved)
    }
    pub fn events(&self, id: &str) -> Result<Vec<Value>> {
        identity(id)?;
        let mut s=self.connection()?.prepare("SELECT sequence,revision,at,operation,document FROM events WHERE id=? ORDER BY sequence LIMIT 10001").map_err(err)?;
        let mut rows = s.query([id]).map_err(err)?;
        let mut out = vec![];
        let mut bytes = 0;
        while let Some(r) = rows.next().map_err(err)? {
            let document: String = r.get(4).map_err(err)?;
            bytes += document.len();
            if bytes > DOCUMENT || out.len() >= 10000 {
                return Err("Event response exceeds bounded journal projection".into());
            }
            out.push(json!({"sequence":r.get::<_,i64>(0).map_err(err)?,"revision":r.get::<_,i64>(1).map_err(err)?,"at":r.get::<_,String>(2).map_err(err)?,"operation":r.get::<_,String>(3).map_err(err)?,"state":decode(&document)?}));
        }
        Ok(out)
    }
    pub fn replay(&self, id: &str) -> Result<Value> {
        // One deferred SQLite transaction is needed: state and event tail must
        // come from the same read snapshot while another connection commits.
        self.connection()?.execute_batch("BEGIN").map_err(err)?;
        let result = (|| -> Result<Value> {
            let state = self.get(id, None)?.ok_or("Unknown journal entity")?;
            let events = self.events(id)?;
            for (i, e) in events.iter().enumerate() {
                if e["revision"] != json!(i + 1)
                    || e["state"]["revision"] != json!(i + 1)
                    || e["state"]["id"] != id
                {
                    return Err("Corrupt or incomplete revision journal".into());
                }
            }
            if events.last().is_none_or(|e| e["state"] != state) {
                return Err("Current state disagrees with committed journal".into());
            }
            Ok(
                json!({"schema_version":"ado.artifact-replay.v1","mode":"RECORDED_ARTIFACT_REPLAY","event_count":events.len(),"final_state":state,"model_calls":0,"solver_calls":0,"limitation":"Replays committed service revisions. Search decisions use the separate controller decision replay API."}),
            )
        })();
        match result {
            Ok(v) => {
                self.connection()?.execute_batch("COMMIT").map_err(err)?;
                Ok(v)
            }
            Err(e) => {
                self.connection()?
                    .execute_batch("ROLLBACK")
                    .map_err(|r| format!("{e}; read rollback failed: {r}"))?;
                Err(e)
            }
        }
    }
    pub fn close(&mut self) -> Result<()> {
        if let Some(c) = self.connection.take() {
            match c.close() {
                Ok(()) => {}
                Err((c, e)) => {
                    self.connection = Some(c);
                    return Err(err(e));
                }
            }
        }
        Ok(())
    }
}
