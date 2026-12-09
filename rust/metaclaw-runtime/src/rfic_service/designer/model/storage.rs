//! Immutable bounded proposal journal, distinct from the source journal.
use super::{Request, Result, SCHEMA};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

pub(super) const MAX_REQUESTS: usize = 128;
const MAX_RECORD: u64 = 256 * 1024;
const MAX_TOTAL: u64 = 128 * 1024 * 1024;
const MAX_STATES: usize = 8;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    pub schema: String,
    pub origin: String,
    pub request: Request,
    pub provider_binding: Value,
    pub context: Value,
    /// Local-only source snapshot for deterministic intent replay. Never sent to the provider.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub intent_snapshot: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent_compiler_version: Option<u32>,
    pub conversation: Value,
    /// Historical examples are separate from authoritative source context.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub corpus_context: Value,
    pub output: Value,
}
pub(super) struct Current {
    pub record: Record,
    bytes: Vec<Vec<u8>>,
}
/// A request directory whose newest state was torn by a crash during its
/// write (empty directory, leftover `.partial`, or a truncated final state
/// from the pre-atomic writer). It is isolated fail-closed: never listed,
/// applied, appended to or resubmitted, while every other request stays
/// usable. Its bytes are retained on disk for inspection.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Unresolved {
    pub reason: String,
    /// Status of the last complete retained state, if any.
    pub last_status: Option<String>,
    /// The last complete state may have a live or unconfirmed provider
    /// transport; new admissions are refused, as for `cleanup_unknown`.
    pub transport_unconfirmed: bool,
}
pub(super) struct Store {
    root: PathBuf,
    lease: Arc<File>,
    pub records: BTreeMap<String, Current>,
    pub unresolved: BTreeMap<String, Unresolved>,
    total: u64,
    pub failed: bool,
}
const PARTIAL_SUFFIX: &str = ".json.partial";
/// Truncation (not tampering): the bytes end before one JSON value completes.
fn truncated_json(bytes: &[u8]) -> bool {
    bytes.iter().all(u8::is_ascii_whitespace)
        || serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
            .err()
            .is_some_and(|error| error.is_eof())
}
fn local_entry_error(path: &Path, error: impl std::fmt::Display) -> String {
    format!("Model proposal journal entry '{}': {error}", path.display())
}
fn read(path: &Path) -> Result<Vec<u8>> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())?;
    let metadata = fs::metadata(path).map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > MAX_RECORD {
        return Err("Proposal journal record is not a bounded regular file".into());
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(MAX_RECORD + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_RECORD {
        return Err("Proposal journal record grew past its bound".into());
    }
    Ok(bytes)
}
impl Store {
    pub fn open(root: PathBuf) -> Result<Self> {
        if !root.is_absolute() {
            return Err("Proposal root must be a trusted absolute path".into());
        }
        crate::rfic_service::no_links_before_create(&root)?;
        fs::create_dir_all(&root).map_err(|e| e.to_string())?;
        crate::field_view::no_links(&root).map_err(|e| e.to_string())?;
        let lease_path = root.join("owner.lock");
        crate::rfic_service::no_links_before_create(&lease_path)?;
        let lease = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lease_path)
            .map_err(|e| e.to_string())?;
        lease
            .try_lock()
            .map_err(|_| "Designer model proposals already have an owner")?;
        let mut store = Self {
            root,
            lease: Arc::new(lease),
            records: BTreeMap::new(),
            unresolved: BTreeMap::new(),
            total: 0,
            failed: false,
        };
        for item in
            fs::read_dir(&store.root).map_err(|error| local_entry_error(&store.root, error))?
        {
            let item = item.map_err(|error| local_entry_error(&store.root, error))?;
            let name = item.file_name().to_string_lossy().into_owned();
            if name == "owner.lock" {
                continue;
            }
            let entry_path = item.path();
            crate::field_view::no_links(&entry_path)
                .map_err(|error| local_entry_error(&entry_path, error))?;
            if !crate::studio_history::valid_id(&name)
                || !item
                    .file_type()
                    .map_err(|error| local_entry_error(&entry_path, error))?
                    .is_dir()
                || store.records.len() + store.unresolved.len() >= MAX_REQUESTS
            {
                return Err(local_entry_error(
                    &entry_path,
                    "Unexpected entry or request bound exceeded in model proposal journal",
                ));
            }
            let mut paths = Vec::new();
            let mut partials = Vec::new();
            for child in
                fs::read_dir(&entry_path).map_err(|error| local_entry_error(&entry_path, error))?
            {
                let child = child.map_err(|error| local_entry_error(&entry_path, error))?;
                let path = child.path();
                let child_name = child.file_name().to_string_lossy().into_owned();
                if child_name.ends_with(PARTIAL_SUFFIX) {
                    crate::field_view::no_links(&path)
                        .map_err(|error| local_entry_error(&path, error))?;
                    if !child
                        .file_type()
                        .map_err(|error| local_entry_error(&path, error))?
                        .is_file()
                    {
                        return Err(local_entry_error(
                            &path,
                            "Unexpected proposal temporary entry",
                        ));
                    }
                    partials.push(child_name);
                } else {
                    paths.push(path);
                }
            }
            paths.sort();
            if paths.len() > MAX_STATES || partials.len() > 1 {
                return Err(local_entry_error(
                    &entry_path,
                    "Incomplete or oversized model proposal history",
                ));
            }
            // A torn write leaves at most one temporary, named for the next
            // state or (crash after the hard link) for the newest state.
            if let Some(partial) = partials.first() {
                let next = format!("{:04}{PARTIAL_SUFFIX}", paths.len());
                let newest = paths
                    .len()
                    .checked_sub(1)
                    .map(|index| format!("{index:04}{PARTIAL_SUFFIX}"));
                if *partial != next && Some(partial) != newest.as_ref() {
                    return Err(local_entry_error(
                        &entry_path.join(partial),
                        "Proposal temporary does not belong to the next state",
                    ));
                }
            }
            let mut torn = if paths.is_empty() {
                Some("Proposal request directory has no complete intent state".to_owned())
            } else if !partials.is_empty() {
                Some("Proposal state write was interrupted before acknowledgement".to_owned())
            } else {
                None
            };
            let mut retained = Vec::new();
            let mut previous: Option<Record> = None;
            for (index, path) in paths.iter().enumerate() {
                if path.file_name().and_then(|v| v.to_str()) != Some(&format!("{index:04}.json")) {
                    return Err(local_entry_error(
                        path,
                        "Proposal history sequence is incomplete",
                    ));
                }
                let bytes = read(path).map_err(|error| local_entry_error(path, error))?;
                if index + 1 == paths.len() && torn.is_none() && truncated_json(&bytes) {
                    // Pre-atomic writers could leave a short newest state.
                    // Retain the bytes; only the valid prefix is trusted.
                    store.total += bytes.len() as u64;
                    torn = Some("Newest proposal state is truncated".to_owned());
                    break;
                }
                let record: Record = serde_json::from_value(
                    super::super::decode_json(&bytes)
                        .map_err(|error| local_entry_error(path, error))?,
                )
                .map_err(|error| local_entry_error(path, error))?;
                validate_record(&record, &name).map_err(|error| local_entry_error(path, error))?;
                if let Some(old) = &previous {
                    validate_step(old, &record).map_err(|error| local_entry_error(path, error))?;
                } else if record.output["status"] != "running" {
                    return Err(local_entry_error(
                        path,
                        "Proposal history lacks initial intent",
                    ));
                }
                store.total += bytes.len() as u64;
                if store.total > MAX_TOTAL {
                    return Err(local_entry_error(
                        path,
                        "Proposal journal storage bound exceeded",
                    ));
                }
                retained.push(bytes);
                previous = Some(record);
            }
            if let Some(reason) = torn {
                let status = previous
                    .as_ref()
                    .and_then(|record| record.output["status"].as_str());
                let transport_unconfirmed = matches!(status, Some("running" | "cancelling"))
                    || previous.as_ref().is_some_and(|record| {
                        record.output["transport_closed"] == false
                            && matches!(status, Some("interrupted" | "failed"))
                    });
                let last_status = status.map(str::to_owned);
                store.unresolved.insert(
                    name,
                    Unresolved {
                        reason,
                        last_status,
                        transport_unconfirmed,
                    },
                );
                continue;
            }
            store.records.insert(
                name,
                Current {
                    record: previous.unwrap(),
                    bytes: retained,
                },
            );
        }
        Ok(store)
    }
    pub fn verify_all(&self) -> Result<()> {
        if self.failed {
            return Err("Model proposal persistence requires reconciliation".into());
        }
        for id in self.records.keys() {
            self.get(id)?;
        }
        Ok(())
    }
    /// The request thread keeps the exact lease handle alive through transport
    /// destruction, even if its ModelService is dropped before it returns.
    pub fn transport_lease(&self) -> Arc<File> {
        self.lease.clone()
    }
    pub fn transport_lease_exclusive(&self) -> bool {
        Arc::strong_count(&self.lease) == 1
    }
    pub fn contains_request(&self, id: &str) -> Result<bool> {
        if self.failed {
            return Err("Model proposal persistence requires reconciliation".into());
        }
        if !crate::studio_history::valid_id(id) {
            return Err("Invalid model request identifier".into());
        }
        if self.records.contains_key(id) {
            self.get(id)?;
            return Ok(true);
        }
        if let Some(torn) = self.unresolved.get(id) {
            return Err(format!(
                "Model request journal is unresolved ({}); absence is not confirmed and it is never resubmitted",
                torn.reason
            ));
        }
        if self.root.join(id).exists() {
            return Err(
                "Model request has an incomplete unadmitted journal; absence is not confirmed"
                    .into(),
            );
        }
        Ok(false)
    }
    pub fn get(&self, id: &str) -> Result<&Record> {
        if self.failed {
            return Err("Model proposal persistence requires reconciliation".into());
        }
        let current = self
            .records
            .get(id)
            .ok_or("Proposal is unavailable; do not automatically resubmit")?;
        let dir = self.root.join(id);
        if fs::read_dir(&dir).map_err(|e| e.to_string())?.count() != current.bytes.len() {
            return Err("Proposal journal roster changed".into());
        }
        for (i, expected) in current.bytes.iter().enumerate() {
            if read(&dir.join(format!("{i:04}.json")))? != *expected {
                return Err("Proposal journal changed outside its owner".into());
            }
        }
        Ok(&current.record)
    }
    fn write(&mut self, id: &str, index: usize, record: &Record) -> Result<Vec<u8>> {
        let bytes = serde_json::to_vec(record).map_err(|e| e.to_string())?;
        if bytes.len() as u64 > MAX_RECORD || self.total + bytes.len() as u64 > MAX_TOTAL {
            return Err("Proposal journal capacity exhausted before writing".into());
        }
        let dir = self.root.join(id);
        let path = dir.join(format!("{index:04}.json"));
        let temporary = dir.join(format!("{index:04}{PARTIAL_SUFFIX}"));
        crate::rfic_service::no_links_before_create(&path)?;
        crate::rfic_service::no_links_before_create(&temporary)?;
        // Same exclusive install as `crate::atomic_json_new`: the final name
        // appears only with complete, synced bytes (hard_link never replaces);
        // a crash leaves a `.partial` that reopen isolates to this request.
        let result = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temporary)
                .map_err(|e| e.to_string())?;
            file.write_all(&bytes).map_err(|e| e.to_string())?;
            file.sync_all().map_err(|e| e.to_string())?;
            drop(file);
            fs::hard_link(&temporary, &path).map_err(|e| e.to_string())?;
            if read(&path)? != bytes {
                return Err("Proposal journal write readback differs".into());
            }
            fs::remove_file(&temporary).map_err(|e| e.to_string())?;
            Ok(())
        })();
        if let Err(e) = result {
            self.failed = true;
            return Err(format!("Proposal write acknowledgement is unresolved: {e}"));
        }
        self.total += bytes.len() as u64;
        Ok(bytes)
    }
    pub fn admit(&mut self, id: &str, record: Record) -> Result<()> {
        self.verify_all()?;
        validate_record(&record, id)?;
        if serde_json::to_vec(&record)
            .map_err(|e| e.to_string())?
            .len() as u64
            > MAX_RECORD
        {
            return Err("Proposal intent exceeds its durable record bound before dispatch".into());
        }
        if let Some((torn, _)) = self
            .unresolved
            .iter()
            .find(|(_, torn)| torn.transport_unconfirmed)
        {
            return Err(format!(
                "Torn model request {torn} has unconfirmed transport cleanup; no new model request is admitted"
            ));
        }
        if self.records.contains_key(id)
            || self.unresolved.contains_key(id)
            || self.records.len() + self.unresolved.len() >= MAX_REQUESTS
            || self.total + self.reserved_capacity() + (MAX_STATES as u64 * MAX_RECORD) > MAX_TOTAL
        {
            return Err("Proposal identity or reserved settlement capacity is unavailable".into());
        }
        let path = self.root.join(id);
        crate::rfic_service::no_links_before_create(&path)?;
        fs::create_dir(&path).map_err(|e| e.to_string())?;
        let bytes = self.write(id, 0, &record)?;
        self.records.insert(
            id.into(),
            Current {
                record,
                bytes: vec![bytes],
            },
        );
        Ok(())
    }
    fn reserved_capacity(&self) -> u64 {
        self.records
            .values()
            .map(|current| (MAX_STATES.saturating_sub(current.bytes.len()) as u64) * MAX_RECORD)
            .sum()
    }
    pub fn append(&mut self, id: &str, record: Record) -> Result<()> {
        let previous = self.get(id)?;
        validate_step(previous, &record)?;
        let index = self.records[id].bytes.len();
        if index >= MAX_STATES {
            return Err("Proposal history state allowance exhausted".into());
        }
        let bytes = self.write(id, index, &record)?;
        let current = self.records.get_mut(id).unwrap();
        current.record = record;
        current.bytes.push(bytes);
        Ok(())
    }
}
fn validate_record(record: &Record, id: &str) -> Result<()> {
    super::validate_corpus_context(&record.corpus_context)?;
    Request::parse(serde_json::to_value(&record.request).map_err(|e| e.to_string())?)?;
    if record.schema != SCHEMA
        || record.request.request_id != id
        || record.origin.is_empty()
        || record.origin.len() > 2048
        || record.output["schema"] != SCHEMA
        || record.output["request_id"] != id
        || record.output["project_id"] != record.request.project_id
        || record.output["expected_revision"] != record.request.expected_revision
        || record.output["instruction"] != record.request.instruction
        || record.output["corpus_context"] != record.corpus_context
    {
        return Err("Model proposal identity binding differs".into());
    }
    if let Some(refusal) = record.output.get("apply_refusal") {
        let message = refusal["message"]
            .as_str()
            .ok_or("Apply refusal message missing")?;
        if record.output["status"] != "failed"
            || *refusal
                != serde_json::json!({"schema":"metaclaw.designer-apply-refusal/1",
                "stage":"before_source_commit","source_event_present":false,"reason":"stale_context","message":message})
            || record.output["error"]
                != serde_json::json!({"code":"stale_apply_context","message":message})
            || record.output["transaction"].is_null()
        {
            return Err("Invalid precommit apply refusal".into());
        }
    }
    if record.request.intent_contract.is_some() {
        let compiler_version = record.intent_compiler_version.unwrap_or(1);
        if compiler_version == 0
            || compiler_version > metaclaw_rfdesign::designer::intent::CURRENT_COMPILER_VERSION
        {
            return Err("Unsupported retained intent compiler version".into());
        }
        // The prompt context and local compiler snapshot describe the same
        // source. Their schemas and binding differ (the prompt redacts paths),
        // but all exposed source values must agree even if every saved state
        // was coherently rewritten. Current-source equality is checked again
        // before preview and any not-yet-committed apply.
        for field in [
            "project_id",
            "revision",
            "physical_revision",
            "title",
            "parameters",
            "materials",
            "bodies",
            "brief",
            "notes",
            "tasks",
        ] {
            if record.intent_snapshot[field] != record.context["source"][field] {
                return Err(format!(
                    "Retained intent snapshot differs from exposed source context: {field}"
                ));
            }
        }
        let empty_semantics = serde_json::json!([]);
        if record
            .intent_snapshot
            .get("semantic_bindings")
            .unwrap_or(&empty_semantics)
            != record.context["source"]
                .get("semantic_bindings")
                .unwrap_or(&empty_semantics)
        {
            return Err(
                "Retained intent snapshot differs from exposed source context: semantic_bindings"
                    .into(),
            );
        }
        if record.intent_snapshot["project_id"] != record.request.project_id
            || record.intent_snapshot["revision"] != record.request.expected_revision
            || record.output["entity_selection"]
                != serde_json::to_value(&record.request.selection).map_err(|e| e.to_string())?
            || record.output["intent_contract"]
                != serde_json::to_value(&record.request.intent_contract)
                    .map_err(|e| e.to_string())?
        {
            return Err("Retained intent source or selection differs from its request".into());
        }
        if let Some(raw) = record.output["raw_reply"].as_str() {
            match super::inference::decode_retained_intent(raw) {
                Ok(_)
                    if record.output["input_intent"].is_null()
                        && record.output["resolved_intent"].is_null()
                        && record.output["transaction"].is_null()
                        && record.output["intent"].is_null()
                        && !record.output["error"].is_null() =>
                {
                    // Transport truncation/token-bound refusals can retain
                    // syntactically valid JSON that was never admitted.
                }
                Ok(decoded) => {
                    if decoded["resolved_intent"] != record.output["input_intent"]
                        || record
                            .output
                            .get("proposed_intent")
                            .is_some_and(|value| *value != decoded["resolved_intent"])
                        || decoded["citation_selectors"] != record.output["citation_selectors"]
                    {
                        return Err(
                            "Retained input intent differs from its raw provider reply".into()
                        );
                    }
                    let clarified = record.output["resolved_intent"]["status"] == "clarification";
                    if clarified {
                        let message = record.output["resolved_intent"]["clarifications"]
                            .as_array()
                            .ok_or("Retained clarification messages missing")?
                            .iter()
                            .filter_map(|item| item["message"].as_str())
                            .collect::<Vec<_>>()
                            .join("\n");
                        if record.output["intent"] != "clarify" || record.output["reply"] != message
                        {
                            return Err("Retained compiler clarification message differs".into());
                        }
                    }
                    if !clarified
                        && (decoded["intent"] != record.output["intent"]
                            || decoded["reply"] != record.output["reply"])
                    {
                        return Err(
                            "Retained intent message differs from its raw provider reply".into(),
                        );
                    }
                }
                Err(_)
                    if record.output["input_intent"].is_null()
                        && record.output["resolved_intent"].is_null()
                        && record.output["transaction"].is_null() => {}
                Err(_) => {
                    return Err(
                        "Executable intent cannot derive from an invalid raw provider reply".into(),
                    );
                }
            }
        } else if !record.output["input_intent"].is_null()
            || !record.output["resolved_intent"].is_null()
            || !record.output["transaction"].is_null()
        {
            return Err("Retained structured intent lacks its raw provider reply".into());
        }
        if !record.output["resolved_intent"].is_null() {
            let (transaction, resolved) = super::compile_model_edit_versioned(
                &record.intent_snapshot,
                &record.request,
                &serde_json::json!({"operations":null,"resolved_intent":record.output["input_intent"]}),
                compiler_version,
            )?;
            if resolved != record.output["resolved_intent"]
                || (!record.output["transaction"].is_null()
                    && transaction != record.output["transaction"])
            {
                return Err(
                    "Retained resolved intent differs from deterministic source compilation".into(),
                );
            }
        }
    } else if !record.intent_snapshot.is_null()
        || !record.output["resolved_intent"].is_null()
        || record.intent_compiler_version.is_some()
    {
        return Err("Resolved intent requires its retained contract and snapshot".into());
    } else {
        validate_legacy_reply(record)?;
    }
    if !record.output["transaction"].is_null() {
        let transaction = &record.output["transaction"];
        let mut expected = super::transaction(&record.request, &transaction["operations"]);
        if record.request.intent_contract.is_some() {
            if record.output["resolved_intent"]["status"] != "ready" {
                return Err("An executable intent requires a ready compilation".into());
            }
            expected["decision_reads"] = record.output["resolved_intent"]["decision_reads"].clone();
        }
        if *transaction != expected {
            return Err("Retained model transaction must preserve forced agent provenance".into());
        }
        let _: Vec<metaclaw_rfdesign::designer::types::Operation> =
            serde_json::from_value(transaction["operations"].clone()).map_err(|e| e.to_string())?;
    }
    // Legacy records remain readable. New validated metadata must be derived
    // exactly from the immutable exposed snapshot on every replay.
    if !record.output["citation_validation"].is_null()
        && record.output["citation_validation"]
            != super::validate_citations(
                &record.corpus_context,
                &record.output["intent"],
                &record.output["citation_selectors"],
            )?
    {
        return Err("Retained model citations differ from exact exposed references".into());
    }
    Ok(())
}
/// Legacy direct-operations records retain operations only inside the
/// (possibly rejected) transaction. Bind them to the raw provider reply with
/// the same decoder inference used, so a stopped-runtime rewrite of
/// `transaction.operations` cannot be attributed to the model.
fn validate_legacy_reply(record: &Record) -> Result<()> {
    let output = &record.output;
    let carried: Vec<&Value> = ["transaction", "rejected_transaction"]
        .iter()
        .map(|key| &output[*key])
        .filter(|value| !value.is_null())
        .collect();
    let Some(raw) = output["raw_reply"].as_str() else {
        if !carried.is_empty() {
            return Err("Retained legacy transaction lacks its raw provider reply".into());
        }
        return Ok(());
    };
    match super::inference::decode_retained_legacy(raw) {
        Ok(decoded) => {
            for transaction in &carried {
                if transaction["operations"] != decoded["operations"] {
                    return Err(
                        "Retained legacy operations differ from their raw provider reply".into(),
                    );
                }
            }
            if !carried.is_empty() && decoded["operations"].is_null() {
                return Err("Retained legacy transaction lacks raw provider operations".into());
            }
            // Older records may predate these fields; present values must match.
            for key in ["reply", "intent", "citation_selectors"] {
                if !output[key].is_null() && output[key] != decoded[key] {
                    return Err(format!(
                        "Retained legacy {key} differs from its raw provider reply"
                    ));
                }
            }
        }
        Err(_) if carried.is_empty() => {}
        Err(_) => {
            return Err(
                "Executable legacy operations cannot derive from an invalid raw provider reply"
                    .into(),
            );
        }
    }
    Ok(())
}
fn validate_step(old: &Record, new: &Record) -> Result<()> {
    validate_record(new, &old.request.request_id)?;
    if old.schema != new.schema
        || old.origin != new.origin
        || old.request != new.request
        || old.provider_binding != new.provider_binding
        || old.context != new.context
        || old.intent_snapshot != new.intent_snapshot
        || old.intent_compiler_version != new.intent_compiler_version
        || old.conversation != new.conversation
        || old.corpus_context != new.corpus_context
        || old.output["selection"] != new.output["selection"]
        || old.output["started_unix_ms"] != new.output["started_unix_ms"]
        || old.output["transport_ownership"] != new.output["transport_ownership"]
    {
        return Err("Proposal immutable intent changed".into());
    }
    let old_status = old.output["status"].as_str().unwrap_or("");
    let new_status = new.output["status"].as_str().unwrap_or("");
    if !matches!(
        (old_status, new_status),
        (
            "running",
            "cancelling"
                | "proposed"
                | "answered"
                | "rejected"
                | "failed"
                | "cancelled"
                | "interrupted"
        ) | ("cancelling", "cancelled" | "failed" | "interrupted")
            | ("proposed", "applying")
            | ("applying", "applied")
            | ("applying", "failed")
            | ("interrupted", "interrupted")
            | ("failed", "failed")
    ) {
        return Err("Invalid model proposal state transition".into());
    }
    if old_status == "applying"
        && new_status == "failed"
        && new.output.get("apply_refusal").is_none()
    {
        return Err("Applying failure requires an explicit precommit refusal".into());
    }
    if old_status == new_status {
        let mut expected = old.clone();
        expected.output["transport_closed"] = serde_json::json!(true);
        expected.output["reconciliation"] = new.output["reconciliation"].clone();
        if old.output["transport_closed"] != false
            || old.output["transport_ownership"] != super::TRANSPORT_OWNERSHIP
            || new.output["reconciliation"]["owned_transport_absent"] != true
            || new.output["reconciliation"]["automatic_redispatch"] != false
            || new.output["reconciliation"]["shared_provider_idle_confirmed"] != false
            || expected != *new
        {
            return Err("Invalid interrupted model transport reconciliation".into());
        }
    }
    if matches!(old_status, "proposed" | "applying") {
        for key in [
            "transaction",
            "raw_reply",
            "proposed_intent",
            "input_intent",
            "resolved_intent",
            "preview",
            "reply",
            "usage",
            "error",
            "transport_closed",
            "intent",
            "citation_selectors",
            "citation_validation",
        ] {
            if key == "error" && old_status == "applying" && new_status == "failed" {
                continue;
            }
            if old.output[key] != new.output[key] {
                return Err("Reviewed proposal changed during apply".into());
            }
        }
    }
    Ok(())
}
