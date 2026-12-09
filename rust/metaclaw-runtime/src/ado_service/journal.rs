//! Exclusive, bounded event journal. An event and its resulting checkpoint share
//! one no-replace durable file, so a torn second checkpoint write cannot erase a charge.
use metaclaw_ado::{
    budget::{Event, Operation, State},
    command::Command,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::{self, File, OpenOptions},
    io::Read,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, String>;
const MAX_ENTRY: u64 = 8 * 1024 * 1024;
// A campaign checkpoint includes the complete history, whereas each durable
// delta contains only changed fields. Keep their independent bounds explicit:
// the requested 1024-design retained history exceeds the old eight-MiB record
// allowance without needing larger individual writes or a larger disk budget.
const MAX_RECORD: u64 = 64 * 1024 * 1024;
// Includes retained v1 snapshots; v2 adds only changed record fields.
const MAX_TOTAL: u64 = 512 * 1024 * 1024;
#[path = "journal_delta.rs"]
mod delta;
use delta::Delta;
const MAX_ENTRIES: usize = 32768;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub schema: String,
    pub sequence: u64,
    pub event: Option<Event>,
    pub budget_state: State,
    /// Service projection must be derived by its campaign reducer. This module
    /// preserves it atomically but does not confer numerical or model admission.
    pub record: Value,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactEntry {
    schema: String,
    sequence: u64,
    base_sequence: u64,
    event: Option<Event>,
    budget_revision: u64,
    record_has_budget: bool,
    record_delta: Delta,
}
fn without_budget(record: &Value) -> Value {
    let mut value = record.clone();
    if let Some(object) = value.as_object_mut() {
        object.remove("budget");
    }
    value
}
fn bounded_record(record: &Value) -> Result<()> {
    if serde_json::to_vec(record).map_err(|e| e.to_string())?.len() as u64 > MAX_RECORD {
        return Err("Reconstructed discovery record exceeds sixty-four MiB".into());
    }
    Ok(())
}
fn replay(
    raw: &[u8],
    sequence: u64,
    command: &Command,
    state: &mut State,
    record: &mut Value,
    record_bytes: &mut u64,
) -> Result<()> {
    let value: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    match value["schema"].as_str() {
        Some("metaclaw.rust-ado-journal/1") => {
            let entry: Entry = serde_json::from_value(value).map_err(|e| e.to_string())?;
            if entry.sequence != sequence {
                return Err("Discovery event sequence differs".into());
            }
            if let Some(event) = entry.event {
                *state = state.fold(&command.budget, &event)?.0;
            }
            if *state != entry.budget_state {
                return Err("Replayed discovery budget differs from recorded checkpoint".into());
            }
            *record = entry.record;
            *record_bytes = delta::serialized_size(record)?;
        }
        Some("metaclaw.rust-ado-journal/2") => {
            let entry: CompactEntry = serde_json::from_value(value).map_err(|e| e.to_string())?;
            if entry.sequence != sequence || entry.base_sequence != sequence - 1 {
                return Err("Journal delta sequence/base differs".into());
            }
            if let Some(event) = entry.event {
                *state = state.fold(&command.budget, &event)?.0;
            }
            if entry.budget_revision != state.revision {
                return Err("Journal delta budget revision differs".into());
            }
            // Replay owns a disposable projection until every entry passes.
            // Mutate it in place: cloning and reserializing the entire growing
            // history on every sparse delta made startup quadratic in designs.
            if let Some(object) = record.as_object_mut()
                && let Some(budget) = object.remove("budget")
            {
                let removed = delta::member_size("budget", &budget)?
                    .checked_add(u64::from(!object.is_empty()))
                    .ok_or("Journal budget removal size overflow")?;
                *record_bytes = record_bytes
                    .checked_sub(removed)
                    .ok_or("Journal budget removal size underflow")?;
            }
            *record_bytes = entry
                .record_delta
                .apply_counted(record)?
                .total(*record_bytes)?;
            if record.get("budget").is_some() {
                return Err("Journal delta cannot replace derived budget".into());
            }
            if entry.record_has_budget {
                let object = record
                    .as_object_mut()
                    .ok_or("Journal record budget needs object")?;
                let budget = serde_json::to_value(&*state).map_err(|e| e.to_string())?;
                let added = delta::member_size("budget", &budget)?
                    .checked_add(u64::from(!object.is_empty()))
                    .ok_or("Journal budget insertion size overflow")?;
                *record_bytes = record_bytes
                    .checked_add(added)
                    .ok_or("Journal reconstructed size overflow")?;
                object.insert("budget".into(), budget);
            }
        }
        _ => return Err("Unknown discovery journal schema".into()),
    }
    if *record_bytes > MAX_RECORD {
        return Err("Reconstructed discovery record exceeds sixty-four MiB".into());
    }
    Ok(())
}
pub struct Journal {
    root: PathBuf,
    lock: File,
    command: Command,
    state: State,
    record: Value,
    sequence: u64,
    total_bytes: u64,
    failed: bool,
}
fn read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())?;
    let metadata = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.len() > limit {
        return Err("Discovery file is linked, non-regular or oversized".into());
    }
    let mut raw = vec![];
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(limit + 1)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() as u64 > limit {
        return Err("Discovery file grew past its bound".into());
    }
    Ok(raw)
}
impl Journal {
    /// Server-owned root only. No client path or implicit migration of old journals.
    pub fn open(root: &Path, expected: &Command) -> Result<Self> {
        expected.validate()?;
        super::check_before_create(root)?;
        fs::create_dir_all(root).map_err(|e| e.to_string())?;
        crate::field_view::no_links(root).map_err(|e| e.to_string())?;
        let meta = fs::symlink_metadata(root).map_err(|e| e.to_string())?;
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err("Discovery root must be a real owned directory".into());
        }
        let lock_path = root.join("owner.lock");
        super::check_before_create(&lock_path)?;
        if lock_path.exists()
            && fs::symlink_metadata(&lock_path)
                .map_err(|e| e.to_string())?
                .file_type()
                .is_symlink()
        {
            return Err("Discovery owner lock cannot be linked".into());
        }
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)
            .map_err(|e| e.to_string())?;
        lock.try_lock()
            .map_err(|_| "Another process owns this discovery journal")?;
        let command_path = root.join("command.json");
        if !command_path.exists() {
            crate::atomic_json_new(&command_path, expected).map_err(|e| e.to_string())?;
        }
        let command: Command =
            serde_json::from_slice(&read(&command_path, MAX_ENTRY)?).map_err(|e| e.to_string())?;
        if &command != expected {
            return Err("Exact frozen discovery command differs; continuation refused".into());
        }
        let mut entries = vec![];
        let mut total_bytes = 0;
        for item in fs::read_dir(root).map_err(|e| e.to_string())? {
            let entry = item.map_err(|e| e.to_string())?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".partial") {
                return Err(
                    "Incomplete durable discovery write retained; explicit recovery required"
                        .into(),
                );
            }
            if ["owner.lock", "command.json"].contains(&name.as_str()) {
                continue;
            }
            if !name.is_ascii()
                || name.len() != 14
                || !name.starts_with("e-")
                || !name.ends_with(".json")
                || !name[2..9].bytes().all(|c| c.is_ascii_digit())
            {
                return Err("Unexpected discovery journal file; refuse ambiguous inventory".into());
            }
            total_bytes += entry.metadata().map_err(|e| e.to_string())?.len();
            if total_bytes > MAX_TOTAL || entries.len() >= MAX_ENTRIES {
                return Err("Discovery journal exceeds bounded inventory".into());
            }
            entries.push(entry.path());
        }
        entries.sort();
        let mut state = State::default();
        let mut record = Value::Null;
        let mut record_bytes = delta::serialized_size(&record)?;
        let mut sequence = 0;
        for path in entries {
            sequence += 1;
            if path.file_name().unwrap().to_string_lossy() != format!("e-{sequence:07}.json") {
                return Err("Discovery event sequence has a gap or foreign record".into());
            }
            replay(
                &read(&path, MAX_ENTRY)?,
                sequence,
                &command,
                &mut state,
                &mut record,
                &mut record_bytes,
            )?;
        }
        // One complete pass confirms the incremental count before any startup
        // projection is published. Every intermediate prefix was bounded too.
        if delta::serialized_size(&record)? != record_bytes {
            return Err("Reconstructed discovery record size accounting differs".into());
        }
        Ok(Self {
            root: root.into(),
            lock,
            command,
            state,
            record,
            sequence,
            total_bytes,
            failed: false,
        })
    }
    pub fn state(&self) -> &State {
        &self.state
    }
    pub fn record(&self) -> &Value {
        &self.record
    }
    pub fn command(&self) -> &Command {
        &self.command
    }
    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
    /// Read each retained service record in its durable order. Callers must
    /// validate their own typed campaign transitions; budget replay is separate.
    pub fn records(&self) -> Result<Vec<Value>> {
        let mut state = State::default();
        let mut record = Value::Null;
        let mut record_bytes = delta::serialized_size(&record)?;
        let mut records = Vec::new();
        for sequence in 1..=self.sequence {
            replay(
                &read(&self.root.join(format!("e-{sequence:07}.json")), MAX_ENTRY)?,
                sequence,
                &self.command,
                &mut state,
                &mut record,
                &mut record_bytes,
            )?;
            records.push(record.clone());
        }
        if delta::serialized_size(&record)? != record_bytes {
            return Err("Reconstructed discovery record size accounting differs".into());
        }
        Ok(records)
    }
    pub fn append(&mut self, event: Option<Event>, record: Value) -> Result<Option<Operation>> {
        if self.failed {
            return Err("Previous durable write failed; close and replay before continuing".into());
        }
        let (next, dispatch) = if let Some(e) = &event {
            self.state.fold(&self.command.budget, e)?
        } else {
            (self.state.clone(), None)
        };
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or("Journal sequence exhausted")?;
        bounded_record(&record)?;
        let record_has_budget = record.get("budget").is_some();
        if record_has_budget
            && record["budget"] != serde_json::to_value(&next).map_err(|e| e.to_string())?
        {
            return Err("Service projection budget differs before durable append".into());
        }
        let entry = CompactEntry {
            schema: "metaclaw.rust-ado-journal/2".into(),
            sequence,
            base_sequence: self.sequence,
            event,
            budget_revision: next.revision,
            record_has_budget,
            record_delta: Delta::between(&without_budget(&self.record), &without_budget(&record)),
        };
        let bytes = serde_json::to_vec_pretty(&entry)
            .map_err(|e| e.to_string())?
            .len() as u64
            + 1;
        if bytes > MAX_ENTRY
            || self.total_bytes + bytes > MAX_TOTAL
            || sequence > MAX_ENTRIES as u64
        {
            return Err("Discovery journal storage allowance exhausted before dispatch".into());
        }
        if let Err(e) =
            crate::atomic_json_new(&self.root.join(format!("e-{sequence:07}.json")), &entry)
        {
            self.failed = true;
            return Err(e.to_string());
        }
        self.state = next;
        self.record = record;
        self.sequence = sequence;
        self.total_bytes += bytes;
        Ok(dispatch)
    }
    /// Explicit lock release. Native/model child closure belongs to their owners.
    pub fn close(self) -> Result<()> {
        self.lock.unlock().map_err(|e| e.to_string())
    }
}

#[cfg(test)]
#[path = "journal_replay_tests.rs"]
mod replay_tests;
