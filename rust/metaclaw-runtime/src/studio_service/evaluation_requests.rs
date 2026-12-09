//! Durable idempotency for general antenna evaluations. An immutable reservation
//! precedes dispatch; incomplete or corrupt evidence never means request absence.
use super::{API, Result, State, id, request_keys};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

const SCHEMA: &str = "metaclaw.antenna-evaluation-request/1";
const LIMIT: u64 = 16 * 1024 * 1024;

fn valid_id(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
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
            return Err("evaluation storage contains a link or reparse point".into());
        }
    }
    Ok(())
}
fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    safe(path)?;
    if !meta.is_file() || meta.len() > LIMIT {
        return Err("evaluation record size/type refused".into());
    }
    Ok(Some(serde_json::from_slice(&fs::read(path)?)?))
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: String,
    client_request_id: String,
    job_id: String,
    origin: String,
    profile: String,
    /// Empty for a source host, otherwise one validated installed session name.
    session: String,
    request: Value,
}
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
            let relative = current
                .strip_prefix(&base)
                .map_err(|_| "evaluation owner is outside installed session archive")?;
            let parts: Vec<_> = relative.iter().collect();
            if parts.len() != 2 || parts[1] != "jobs" {
                return Err("evaluation archive requires session-<32hex>/jobs ownership".into());
            }
            let session = parts[0].to_str().ok_or("invalid session name")?;
            if !session.strip_prefix("session-").is_some_and(valid_id) {
                return Err("invalid installed evaluation session".into());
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
    fn directory(&self) -> PathBuf {
        self.base.join("evaluation-requests")
    }
    fn path(&self, key: &str) -> Result<PathBuf> {
        if !valid_id(key) {
            return Err("client_request_id must be 32 lowercase hexadecimal characters".into());
        }
        Ok(self.directory().join(format!("{key}.json")))
    }
    fn lookup(&self, key: &str, origin: &str, profile: &str) -> Result<Option<Record>> {
        let path = self.path(key)?;
        // Check the existing parent even when the requested leaf is absent.
        match fs::symlink_metadata(self.directory()) {
            Ok(_) => safe(&self.directory())?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        }
        let Some(r): Option<Record> = read(&path)? else {
            return Ok(None);
        };
        if r.schema != SCHEMA
            || r.client_request_id != key
            || !valid_id(&r.job_id)
            || r.origin != origin
            || r.profile != profile
            || !request_keys(&r.request, true)
            || (r.session.is_empty() != self.session.is_empty())
            || !r.session.is_empty() && !r.session.strip_prefix("session-").is_some_and(valid_id)
        {
            return Err(
                "evaluation reservation identity, input, profile or browser owner differs".into(),
            );
        }
        Ok(Some(r))
    }
    fn reserve(
        &self,
        key: &str,
        origin: &str,
        profile: &str,
        request: &Value,
    ) -> Result<(Record, bool)> {
        if origin.is_empty()
            || origin.len() > 2048
            || origin.chars().any(char::is_control)
            || !request_keys(request, true)
        {
            return Err("evaluation reservation input/owner refused".into());
        }
        if let Some(old) = self.lookup(key, origin, profile)? {
            if !metaclaw_studio::model::same_data(&old.request, request) {
                return Err(
                    "client_request_id already belongs to different evaluation inputs".into(),
                );
            }
            return Ok((old, false));
        }
        fs::create_dir_all(self.directory())?;
        safe(&self.directory())?;
        let record = Record {
            schema: SCHEMA.into(),
            client_request_id: key.into(),
            job_id: id()?,
            origin: origin.into(),
            profile: profile.into(),
            session: self.session.clone(),
            request: request.clone(),
        };
        let bytes = serde_json::to_vec(&record)?;
        if bytes.len() as u64 > LIMIT {
            return Err("evaluation reservation exceeds byte limit".into());
        }
        let mut file = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.path(key)?)
        {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let old = self
                    .lookup(key, origin, profile)?
                    .ok_or("concurrent reservation became unavailable")?;
                if !metaclaw_studio::model::same_data(&old.request, request) {
                    return Err(
                        "client_request_id already belongs to different evaluation inputs".into(),
                    );
                }
                return Ok((old, false));
            }
            Err(e) => return Err(e.into()),
        };
        // A failed/partial write is deliberately retained as an unknown tombstone.
        // Deleting it could let a later retry create a second native solve.
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok((record, true))
    }
    fn job_root(&self, record: &Record) -> Result<PathBuf> {
        let path = if record.session.is_empty() {
            self.base.clone()
        } else {
            self.base.join(&record.session).join("jobs")
        };
        safe(&path)?;
        let path = fs::canonicalize(path)?;
        if !path.starts_with(&self.base) {
            return Err("evaluation owner escaped declared archive".into());
        }
        Ok(path)
    }
}

impl State {
    pub(super) fn evaluation_capability(&self) -> bool {
        self.general_scene() && Store::new(&self.root, self.archive_root.as_deref()).is_ok()
    }
    fn evaluation_record_view(&self, store: &Store, record: &Record) -> Result<Value> {
        let job_root = store.job_root(record)?;
        let current = job_root == store.current;
        let job = if current {
            self.jobs.get(&record.job_id).cloned()
        } else {
            None
        };
        let mut job = match job {
            Some(job) => Some(job),
            None => read::<Value>(&job_root.join(format!("{}.json", record.job_id)))?,
        };
        let mut completion_unknown = job.is_none();
        if let Some(j) = job.as_mut() {
            metaclaw_studio::model::validate_job(j, Some(&record.request), Some(&record.job_id))?;
            if !metaclaw_studio::model::same_data(&j["settings"], &record.request["settings"]) {
                return Err("saved evaluation settings differ".into());
            }
            if j["status"] == "succeeded" {
                // Reuse the existing scientific artifact verification on archived results.
                *j = self.result(&record.job_id)?.0;
            } else if metaclaw_studio::model::job_active(j)
                && (!current || self.active.as_deref() != Some(&record.job_id))
            {
                j["status"] = json!("interrupted");
                j["error"] = json!(
                    "Prior session completion is unknown; saved request will not be dispatched again"
                );
                completion_unknown = true;
            }
            completion_unknown |= j["status"] == "interrupted";
            j["client_request_id"] = json!(record.client_request_id);
        }
        let job = job.map(Self::status_reply);
        Ok(
            json!({"schema":SCHEMA,"client_request_id":record.client_request_id,"found":true,
            "request":record.request,"job_id":record.job_id,"job":job,"completion_unknown":completion_unknown}),
        )
    }
    pub(super) fn evaluation_request_api(
        &mut self,
        path: &str,
        post: bool,
        mut request: Value,
        origin: &str,
    ) -> Result<Value> {
        if !self.general_scene() {
            return Err("keyed evaluation requests require the general scene profile".into());
        }
        let store = Store::new(&self.root, self.archive_root.as_deref())?;
        let profile = self.profile();
        if let Some(key) = path.strip_prefix(&format!("{API}/evaluation-requests/")) {
            if post {
                return Err("evaluation recovery is read-only".into());
            }
            return match store.lookup(key, origin, profile)? {
                Some(record) => self.evaluation_record_view(&store, &record),
                None => Ok(json!({"schema":SCHEMA,"client_request_id":key,"found":false})),
            };
        }
        if !post || path != format!("{API}/evaluations") {
            return Err("invalid keyed evaluation route".into());
        }
        let key = request
            .as_object_mut()
            .ok_or("evaluation body must be an object")?
            .remove("client_request_id")
            .and_then(|v| v.as_str().map(str::to_string))
            .ok_or("client_request_id must be an explicit string")?;
        // Look up before busy/admission checks: a transport replay owns no new work.
        if let Some(record) = store.lookup(&key, origin, profile)? {
            if !metaclaw_studio::model::same_data(&record.request, &request) {
                return Err(
                    "client_request_id already belongs to different evaluation inputs".into(),
                );
            }
            let view = self.evaluation_record_view(&store, &record)?;
            let mut job = view["job"].clone();
            if !job.is_object() {
                return Err("reserved evaluation has unknown completion; recover its exact request, do not resubmit".into());
            }
            job["replayed"] = json!(true);
            return Ok(job);
        }
        if !request_keys(&request, true)
            || self.readiness(&request)["ready"] != true
            || self.discovery_busy()
            || self.external_compute_busy("antenna")
            || self.active.is_some()
            || self.unknown
        {
            return Err("new keyed evaluation admission refused before reservation".into());
        }
        self.validate_dispatch_input(&request)?;
        let (record, fresh) = store.reserve(&key, origin, profile, &request)?;
        if !fresh {
            let view = self.evaluation_record_view(&store, &record)?;
            let mut job = view["job"].clone();
            if !job.is_object() {
                return Err("concurrent reserved evaluation completion is unknown".into());
            }
            job["replayed"] = json!(true);
            return Ok(job);
        }
        let mut job = self.dispatch_native(request, Some(&record.job_id))?;
        job["client_request_id"] = json!(key);
        job["replayed"] = json!(false);
        Ok(job)
    }
}

#[cfg(test)]
mod tests;
