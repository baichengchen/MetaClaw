//! Compatible original SQLite v2 checkpoints with additive request/event records.
use super::{Error, Result, hex, owner, timestamp};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use std::path::Path;
pub const MAX: usize = 16 << 20;
pub const NODES: usize = 1_000_000;
pub const LIMIT: usize = 50;
const RECORD: &str = "metaclaw.filter-studio.saved-job/1";
pub struct Store {
    pub db: Connection,
    pub namespace: String,
}
fn sql(e: impl std::fmt::Display) -> Error {
    Error::storage(e.to_string())
}
pub fn decode(raw: &[u8], max: usize) -> Result<Value> {
    let text = std::str::from_utf8(raw).map_err(sql)?;
    metaclaw_studio::document::decode(text, max, NODES).map_err(sql)
}
fn encode(v: &Value, max: usize) -> Result<Vec<u8>> {
    metaclaw_contracts::yaml_output::encode_with_nodes(v, max, NODES)
        .map(String::into_bytes)
        .map_err(sql)
}
pub fn candidate(v: &Value) -> bool {
    let n = v["frequencies_hz"].as_array().map_or(0, Vec::len);
    v.is_object()
        && v["id"].as_str().is_some_and(|s| !s.is_empty())
        && ["label", "source"].iter().all(|k| v[k].is_string())
        && v["feasible"].is_boolean()
        && ["design", "divider", "metrics", "geometry", "fidelity"]
            .iter()
            .all(|k| v[k].is_object())
        && (2..=2001).contains(&n)
        && ["s11_db", "s21_db", "s21_phase_deg", "group_delay_ns"]
            .iter()
            .all(|k| v[k].as_array().is_some_and(|a| a.len() == n))
        && [
            "paths",
            "cross_couplings",
            "path_contributions",
            "violations",
        ]
        .iter()
        .all(|k| {
            v[k].as_array()
                .is_some_and(|a| a.iter().all(Value::is_object))
        })
        && v["paths"].as_array().is_some_and(|a| {
            a.iter().all(|p| {
                ["resonators", "sections"].iter().all(|k| {
                    p[k].as_array()
                        .is_some_and(|a| a.iter().all(Value::is_object))
                })
            })
        })
        && v["path_contributions"].as_array().is_some_and(|a| {
            a.iter().all(|p| {
                ["magnitude", "phase_deg"]
                    .iter()
                    .all(|k| p[k].as_array().is_some_and(|a| a.len() == n))
            })
        })
        && v["geometry"]["board"].is_object()
        && ["polygons", "ports"].iter().all(|k| {
            v["geometry"][k]
                .as_array()
                .is_some_and(|a| a.iter().all(Value::is_object))
        })
        && v["geometry"]["polygons"]
            .as_array()
            .is_some_and(|a| a.iter().all(|p| p["points"].is_array()))
        && ["split_percent", "branch_impedance_ohm", "branch_length_mm"]
            .iter()
            .all(|k| v["divider"][k].is_array())
        && v["metrics"]["transmission_zeros_hz"].is_array()
        && v["fidelity"]["neglected"].is_array()
}
pub fn result(v: &Value) -> bool {
    v["schema"] == "metaclaw.filter-studio.result/1"
        && matches!(v["status"].as_str(), Some("completed" | "stopped"))
        && ["candidates", "controls"]
            .iter()
            .all(|k| v[k].as_array().is_some_and(|a| a.iter().all(candidate)))
        && v["history"]
            .as_array()
            .is_some_and(|a| a.iter().all(Value::is_object))
        && (v["best"].is_null() || candidate(&v["best"]))
        && (v.get("control_runs").is_none()
            || v["control_runs"]
                .as_array()
                .is_some_and(|a| a.iter().all(Value::is_object)))
}
pub fn summary(v: &Value) -> Value {
    let best = if v["best"].is_object() {
        json!({"id":v["best"]["id"],"label":v["best"]["label"],"feasible":v["best"]["feasible"],"mask_margin_db":v["best"]["mask_margin_db"]})
    } else {
        Value::Null
    };
    json!({"job_id":v["job_id"],"status":v["status"],"created_at":v["created_at"],"finished_at":v["finished_at"],"has_result":v["result"].is_object(),"best":best})
}
pub fn valid(v: &Value, id: &str, principal: &str) -> bool {
    hex(id, 16)
        && owner(principal)
        && v["schema"] == RECORD
        && v["job_id"] == id
        && v["owner"] == principal
        && matches!(
            v["status"].as_str(),
            Some("running" | "completed" | "stopped" | "failed")
        )
        && ["spec", "search", "progress"]
            .iter()
            .all(|k| v[k].is_object())
        && timestamp(&v["created_at"])
        && (v["finished_at"].is_null() || timestamp(&v["finished_at"]))
        && (v["error"].is_null() || v["error"].is_string())
        && (v["best"].is_null() || candidate(&v["best"]))
        && (v["result"].is_null() || result(&v["result"]))
}
impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        for p in [
            path.to_path_buf(),
            path.with_extension("sqlite3-wal"),
            path.with_extension("sqlite3-shm"),
            path.with_extension("sqlite3-journal"),
        ] {
            if p.exists() {
                crate::field_view::no_links(&p).map_err(sql)?;
            }
        }
        if path.exists() && path.metadata().map_err(sql)?.len() > 256 << 20 {
            return Err(sql("Filter archive exceeds 256 MiB"));
        }
        let mut db = Connection::open(path).map_err(sql)?;
        db.busy_timeout(std::time::Duration::from_secs(3))
            .map_err(sql)?;
        db.pragma_update(None, "synchronous", "FULL").map_err(sql)?;
        let page_bytes: i64 = db
            .pragma_query_value(None, "page_size", |r| r.get(0))
            .map_err(sql)?;
        if page_bytes <= 0 {
            return Err(sql("Invalid SQLite page size"));
        }
        db.pragma_update(None, "max_page_count", (256i64 << 20) / page_bytes)
            .map_err(sql)?;
        let tx = db.transaction().map_err(sql)?;
        let version: u32 = tx
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .map_err(sql)?;
        match version {
            0=>tx.execute_batch("CREATE TABLE studio_jobs(job_id TEXT PRIMARY KEY,owner TEXT NOT NULL,created_at REAL NOT NULL,summary_yaml BLOB NOT NULL,payload_yaml BLOB NOT NULL); CREATE INDEX studio_jobs_owner_created ON studio_jobs(owner,created_at DESC,job_id DESC); PRAGMA user_version=2;").map_err(sql)?,
            1=>{
                // Preserve the original complete table and publish the migration atomically.
                tx.execute_batch("CREATE TABLE studio_jobs_legacy_v1 AS SELECT * FROM studio_jobs;").map_err(sql)?;
                let rows={let mut q=tx.prepare("SELECT job_id,owner,created_at,CAST(substr(summary,1,4097) AS BLOB),CAST(substr(payload,1,16777217) AS BLOB) FROM studio_jobs LIMIT 4097").map_err(sql)?;
                    q.query_map([],|r|Ok((r.get::<_,String>(0)?,r.get::<_,String>(1)?,r.get::<_,f64>(2)?,r.get::<_,Vec<u8>>(3)?,r.get::<_,Vec<u8>>(4)?))).map_err(sql)?.collect::<std::result::Result<Vec<_>,_>>().map_err(sql)?};
                if rows.len()>4096 {return Err(sql("Legacy archive exceeds bounded migration"));}
                for (id,who,at,s,p) in rows {
                    let v=decode(&p,MAX)?;
                    if !valid(&v,&id,&who)||v["created_at"].as_f64()!=Some(at)||decode(&s,4096)?!=summary(&v) {return Err(sql("Legacy filter record failed validation; transaction rolled back"));}
                    tx.execute("UPDATE studio_jobs SET summary=?,payload=? WHERE job_id=?",params![encode(&summary(&v),4096)?,encode(&v,MAX)?,id]).map_err(sql)?;
                }
                tx.execute_batch("ALTER TABLE studio_jobs RENAME COLUMN summary TO summary_yaml; ALTER TABLE studio_jobs RENAME COLUMN payload TO payload_yaml; PRAGMA user_version=2;").map_err(sql)?;
            }
            2=>{},_=>return Err(sql("Unsupported saved Filter Studio storage format")),
        }
        tx.execute_batch("CREATE TABLE IF NOT EXISTS rust_filter_requests(owner TEXT NOT NULL,request_id TEXT NOT NULL,job_id TEXT NOT NULL,request_yaml BLOB NOT NULL,PRIMARY KEY(owner,request_id)); CREATE TABLE IF NOT EXISTS rust_filter_events(job_id TEXT NOT NULL,seq INTEGER NOT NULL,event_yaml BLOB NOT NULL,PRIMARY KEY(job_id,seq)); CREATE TABLE IF NOT EXISTS rust_filter_identity(id INTEGER PRIMARY KEY CHECK(id=1),namespace TEXT NOT NULL);").map_err(sql)?;
        let existing: Option<String> = tx
            .query_row(
                "SELECT namespace FROM rust_filter_identity WHERE id=1",
                [],
                |r| r.get(0),
            )
            .optional()
            .map_err(sql)?;
        let namespace = if let Some(n) = existing {
            if !hex(&n, 32) {
                return Err(sql("Corrupt Filter Studio namespace"));
            }
            n
        } else {
            let requests: i64 = tx
                .query_row("SELECT count(*) FROM rust_filter_requests", [], |r| {
                    r.get(0)
                })
                .map_err(sql)?;
            if requests > 0 {
                return Err(sql("Missing namespace for saved Filter Studio requests"));
            }
            let mut b = [0; 16];
            getrandom::fill(&mut b).map_err(sql)?;
            let n = b.iter().map(|b| format!("{b:02x}")).collect::<String>();
            tx.execute(
                "INSERT INTO rust_filter_identity(id,namespace)VALUES(1,?)",
                [&n],
            )
            .map_err(sql)?;
            n
        };
        tx.commit().map_err(sql)?;
        Ok(Self { db, namespace })
    }
    pub fn save(
        &mut self,
        v: &Value,
        request: Option<(&str, &Value)>,
        event: Option<(u64, &Value)>,
    ) -> Result<()> {
        let id = v["job_id"].as_str().ok_or_else(|| sql("Missing job id"))?;
        let who = v["owner"]
            .as_str()
            .ok_or_else(|| sql("Missing job owner"))?;
        if !valid(v, id, who) {
            return Err(sql("Invalid bounded Filter Studio checkpoint"));
        }
        let raw = encode(v, MAX)?;
        let s = encode(&summary(v), 4096)?;
        let tx = self.db.transaction().map_err(sql)?;
        let old: Option<(String, f64)> = tx
            .query_row(
                "SELECT owner,created_at FROM studio_jobs WHERE job_id=?",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(sql)?;
        if old
            .as_ref()
            .is_some_and(|(o, t)| o != who || Some(*t) != v["created_at"].as_f64())
        {
            return Err(sql("Cannot change saved job owner or creation identity"));
        }
        if old.is_none() {
            let count: i64 = tx
                .query_row("SELECT count(*) FROM studio_jobs", [], |r| r.get(0))
                .map_err(sql)?;
            let size: i64 = tx
                .query_row(
                    "SELECT coalesce(sum(length(payload_yaml)),0) FROM studio_jobs",
                    [],
                    |r| r.get(0),
                )
                .map_err(sql)?;
            if count >= 4096 || size >= (256 << 20) - MAX as i64 {
                return Err(sql("Filter archive admission bound reached"));
            }
        }
        tx.execute("INSERT INTO studio_jobs(job_id,owner,created_at,summary_yaml,payload_yaml)VALUES(?,?,?,?,?) ON CONFLICT(job_id)DO UPDATE SET summary_yaml=excluded.summary_yaml,payload_yaml=excluded.payload_yaml",params![id,who,v["created_at"].as_f64(),s,raw]).map_err(sql)?;
        if let Some((key, body)) = request {
            tx.execute("INSERT INTO rust_filter_requests(owner,request_id,job_id,request_yaml)VALUES(?,?,?,?)",params![who,key,id,encode(body,super::MAX_REQUEST_BYTES)?]).map_err(sql)?;
        }
        if let Some((seq, event)) = event {
            let seq = i64::try_from(seq).map_err(sql)?;
            tx.execute(
                "INSERT INTO rust_filter_events(job_id,seq,event_yaml)VALUES(?,?,?)",
                params![id, seq, encode(event, 4096)?],
            )
            .map_err(sql)?;
            tx.execute("DELETE FROM rust_filter_events WHERE job_id=? AND seq NOT IN(SELECT seq FROM rust_filter_events WHERE job_id=? ORDER BY seq DESC LIMIT 128)",params![id,id]).map_err(sql)?;
        }
        tx.commit().map_err(sql)
    }
    pub fn load(&self, id: &str, principal: &str) -> Result<Value> {
        if !hex(id, 16) || !owner(principal) {
            return Err(Error::missing("Unknown Filter Studio job"));
        }
        let row:Option<(f64,Vec<u8>,Vec<u8>)>=self.db.query_row("SELECT created_at,CAST(substr(summary_yaml,1,4097) AS BLOB),CAST(substr(payload_yaml,1,16777217) AS BLOB) FROM studio_jobs WHERE job_id=? AND owner=?",params![id,principal],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?))).optional().map_err(sql)?;
        let (at, s, p) = row.ok_or_else(|| Error::missing("Unknown Filter Studio job"))?;
        let v = decode(&p, MAX)?;
        if !valid(&v, id, principal)
            || v.get("namespace_id").is_some_and(|n| n != &self.namespace)
            || v["created_at"].as_f64() != Some(at)
            || decode(&s, 4096)? != summary(&v)
        {
            return Err(sql("Saved Filter Studio record or summary is corrupt"));
        }
        Ok(v)
    }
    pub fn request(&self, key: &str, principal: &str) -> Result<Option<(String, Value)>> {
        let row:Option<(String,Vec<u8>)>=self.db.query_row("SELECT job_id,CAST(substr(request_yaml,1,524289) AS BLOB) FROM rust_filter_requests WHERE owner=? AND request_id=?",params![principal,key],|r|Ok((r.get(0)?,r.get(1)?))).optional().map_err(sql)?;
        row.map(|(id, b)| Ok((id, decode(&b, super::MAX_REQUEST_BYTES)?)))
            .transpose()
    }
    pub fn ids(&self, principal: &str) -> Result<(Vec<String>, bool)> {
        let mut q=self.db.prepare("SELECT job_id FROM studio_jobs WHERE owner=? ORDER BY created_at DESC,job_id DESC LIMIT 51").map_err(sql)?;
        let mut ids = q
            .query_map([principal], |r| r.get::<_, String>(0))
            .map_err(sql)?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(sql)?;
        let more = ids.len() > LIMIT;
        ids.truncate(LIMIT);
        Ok((ids, more))
    }
    pub fn events(&self, id: &str, after: u64) -> Result<Value> {
        let after_sql =
            i64::try_from(after).map_err(|_| Error::bad("Event cursor exceeds SQLite range"))?;
        let mut q=self.db.prepare("SELECT seq,event_yaml FROM rust_filter_events WHERE job_id=? AND seq>? ORDER BY seq LIMIT 128").map_err(sql)?;
        let rows = q
            .query_map(params![id, after_sql], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
            })
            .map_err(sql)?;
        let mut values = vec![];
        for row in rows {
            let (seq, b) = row.map_err(sql)?;
            values.push(json!({"sequence":seq,"progress":decode(&b,MAX)?}));
        }
        let next = values
            .last()
            .and_then(|v| v["sequence"].as_u64())
            .unwrap_or(after);
        Ok(
            json!({"job_id":id,"events":values,"next_sequence":next,"retention_limit":128,"coalesced":true}),
        )
    }
}
