//! Durable, review-only local-model proposals for the imported HFSS designer.
//! The caller owns the serialized source service. Model output is data: it never
//! receives a filesystem/native tool, an operator origin, or automatic apply.
use super::{Result, Service};
use crate::lens_model::Selection;
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_rfdesign::designer::{intent as edit_intent, types::EntityRef};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

mod inference;
mod storage;
use storage::{Record, Store};

pub const SCHEMA: &str = "metaclaw.designer-model-proposal/1";
const MAX_INSTRUCTION: usize = 4096;
const MAX_PROMPT: usize = 24576;
const MAX_REPLY: usize = 16384;
const CONTEXT_TOKENS: usize = 16384;
const OUTPUT_TOKENS: usize = 2048;
const TIMEOUT_SECONDS: f64 = 120.;
const TRANSPORT_OWNERSHIP: &str = "journal_lease_held_by_transport/1";
const CITATIONS_SCHEMA: &str = "metaclaw.designer-citations/1";

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CitationSelector {
    source_id: String,
    design_id: String,
    source_revision: u64,
}
impl CitationSelector {
    fn valid(&self) -> bool {
        [&self.source_id, &self.design_id].iter().all(|id| {
            !id.is_empty()
                && id.len() <= 128
                && id
                    .bytes()
                    .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, b'_' | b'-'))
        }) && (1..=9_007_199_254_740_991).contains(&self.source_revision)
    }
    fn matches(&self, hit: &Value) -> bool {
        hit["source_id"] == self.source_id
            && hit["design_id"] == self.design_id
            && hit["source_revision"] == self.source_revision
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    request_id: String,
    project_id: String,
    expected_revision: u64,
    instruction: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    selection: Vec<EntityRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    intent_contract: Option<String>,
}
impl Request {
    fn parse(value: Value) -> Result<Self> {
        let request: Self = serde_json::from_value(value).map_err(|e| e.to_string())?;
        if !crate::studio_history::valid_id(&request.request_id)
            || request.project_id.is_empty()
            || request.project_id.len() > 128
            || request.instruction.trim().is_empty()
            || request.instruction.len() > MAX_INSTRUCTION
            || request
                .instruction
                .chars()
                .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
        {
            return Err("Invalid proposal identity or instruction; at most 4096 UTF-8 bytes and a fresh 32-character lowercase hexadecimal request_id are required".into());
        }
        if request
            .intent_contract
            .as_deref()
            .is_some_and(|schema| schema != "metaclaw.designer-intent/1")
            || (!request.selection.is_empty() && request.intent_contract.is_none())
            || request.selection.len() > 16
        {
            return Err("Selection requires the supported metaclaw.designer-intent/1 contract and at most 16 current entities".into());
        }
        Ok(request)
    }
}

struct Active {
    id: String,
    flag: Arc<AtomicBool>,
    started: Instant,
    thread: JoinHandle<std::result::Result<Value, ApiError>>,
}

pub struct ModelService {
    store: Store,
    active: Option<Active>,
    cleanup_unknown: bool,
}

fn clock_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

impl ModelService {
    pub fn open(root: PathBuf) -> Result<Self> {
        let mut store = Store::open(root)?;
        let mut cleanup_unknown = false;
        // A durable intent with no terminal receipt is not an invitation to
        // redispatch. Preserve it and publish the interrupted outcome on reopen.
        let ids: Vec<_> = store.records.keys().cloned().collect();
        for id in ids {
            let mut record = store.get(&id)?.clone();
            if matches!(
                record.output["status"].as_str(),
                Some("running" | "cancelling")
            ) {
                record.output["status"] = json!("interrupted");
                record.output["error"] = json!({"code":"outcome_unknown","message":"Runtime ended before the model transport supplied a terminal receipt. This request will never be resubmitted automatically."});
                record.output["transport_closed"] = json!(false);
                record.output["finished_unix_ms"] = json!(clock_ms());
                store.append(&id, record)?;
            }
            cleanup_unknown |= store.get(&id)?.output["transport_closed"] == false
                && matches!(
                    store.get(&id)?.output["status"].as_str(),
                    Some("interrupted" | "failed")
                );
        }
        Ok(Self {
            store,
            active: None,
            cleanup_unknown,
        })
    }

    pub fn busy(&self) -> bool {
        self.active.is_some() || self.cleanup_unknown || self.store.failed || self.torn_transport()
    }

    /// RT-007 N1: a torn request whose last complete state may still own a
    /// provider transport. The store already refuses every admission for it;
    /// this reports the same fact to the hello and to the other compute gates
    /// that read `unresolved()`, as `cleanup_unknown` does for an intact one.
    fn torn_transport(&self) -> bool {
        self.store
            .unresolved
            .values()
            .any(|torn| torn.transport_unconfirmed)
    }

    /// Only an existing request thread blocks source operations and shutdown.
    /// Unknown inference outcomes remain a separate compute-admission guard.
    pub fn transport_active(&self) -> bool {
        self.active.is_some()
    }

    pub fn unresolved(&self) -> bool {
        self.cleanup_unknown || self.store.failed || self.torn_transport()
    }

    pub fn contains_request(&self, id: &str) -> Result<bool> {
        self.store.contains_request(id)
    }

    pub fn capabilities(&self, selection: Option<&Selection>, reason: Option<String>) -> Value {
        let torn: Vec<&String> = self
            .store
            .unresolved
            .iter()
            .filter(|(_, torn)| torn.transport_unconfirmed)
            .map(|(id, _)| id)
            .collect();
        json!({"schema":SCHEMA,"available":selection.is_some()&&!self.cleanup_unknown&&!self.store.failed&&torn.is_empty(),
            "reason":if self.store.failed {Some("Proposal persistence requires reconciliation; no new model request is admitted".to_owned())}
                else if self.cleanup_unknown {Some("A retained model request has unconfirmed transport cleanup; review runtime diagnostics before further inference".to_owned())}
                else if !torn.is_empty() {Some(format!("Torn model request {} has unconfirmed transport cleanup; no new model request is admitted until its directory is reconciled",
                    torn.iter().map(|id| id.as_str()).collect::<Vec<_>>().join(", ")))}
                else {reason},
            "torn_request_ids":torn,
            "selection":selection.map(Selection::public_context),"busy":self.transport_active(),
            "unresolved":self.unresolved(),
            "active_request_id":self.active.as_ref().map(|a|&a.id),
            "limits":{"instruction_bytes":MAX_INSTRUCTION,"prompt_bytes":MAX_PROMPT,"reply_bytes":MAX_REPLY,
                "context_tokens":CONTEXT_TOKENS,"output_tokens":OUTPUT_TOKENS,"timeout_seconds":TIMEOUT_SECONDS,
                "retained_requests":storage::MAX_REQUESTS},
            "context_source":"authoritative persistent project, task and native-attempt memory",
            "context_policy":"all admitted source geometry/materials/notes/tasks; declared compact native observations; bounded recent conversation",
            "proposal_only":true,"automatic_apply":false,"automatic_retries":0,"native_dispatches":0,
            "intent_contracts":["metaclaw.designer-intent/1"],
            "apply":"explicit operator review of an exact retained agent transaction at its original source revision",
            "cancellation_scope":"closes only the request transport; never terminates or unloads a shared provider"})
    }

    pub fn dispatch(
        &mut self,
        service: &mut Service,
        value: Value,
        selection: Selection,
        origin: &str,
    ) -> Result<Value> {
        self.dispatch_with_corpus(service, value, selection, origin, Value::Null)
    }

    /// Corpus comes only from the runtime's local reader, never request JSON.
    pub fn dispatch_with_corpus(
        &mut self,
        service: &mut Service,
        value: Value,
        selection: Selection,
        origin: &str,
        mut corpus_context: Value,
    ) -> Result<Value> {
        let request = Request::parse(value)?;
        if self.store.records.contains_key(&request.request_id) {
            let record = self.owned(&request.project_id, &request.request_id, origin)?;
            if record.request != request {
                return Err("Proposal identity already belongs to different input".into());
            }
            return Ok(self.public_record(record));
        }
        if self.busy() {
            return Err("Finish the active model request or reconcile uncertain proposal persistence/transport first".into());
        }
        selection.validate().map_err(|e| e.to_string())?;
        let private_history = self.private_history(&request.project_id, origin);
        validate_corpus_context(&corpus_context)?;
        let source = service.get(&request.project_id)?;
        if source["snapshot"]["revision"] != request.expected_revision {
            return Err("Proposal source revision is stale; refresh the persistent project".into());
        }
        if request.intent_contract.is_some() {
            let snapshot = serde_json::from_value(source["snapshot"].clone())
                .map_err(|e| format!("Invalid source snapshot: {e}"))?;
            edit_intent::validate_selection(&snapshot, &request.selection)
                .map_err(|e| e.to_string())?;
        }
        if matches!(
            source["native"]["status"].as_str(),
            Some("pending" | "unknown")
        ) {
            return Err(
                "Native operation outcome is unresolved; reconcile it before asking the model"
                    .into(),
            );
        }
        let context = authoritative_context(service, &request.project_id)?;
        // Never remove current source/task/native facts to fit historical examples.
        // Whole ranked hits can be omitted, with the exact omission count retained.
        let (messages, conversation) = loop {
            let has_hits = corpus_context["hits"]
                .as_array()
                .is_some_and(|hits| !hits.is_empty());
            if !corpus_context.is_null() {
                corpus_context["binding"] = json!(has_hits);
                corpus_context["exposed_to_model"] = json!(has_hits);
                if !has_hits {
                    corpus_context["nonbinding_reason"] = json!(
                        if corpus_context["prompt_hits_omitted"].as_u64().unwrap_or(0) > 0 {
                            "prompt_budget_omitted_all_hits"
                        } else {
                            "no_retrieval_hits"
                        }
                    );
                }
            }
            // A hit removed by prompt budgeting cannot remain available through
            // an older reply. Re-evaluate the entire bounded ancestry each time.
            let conversation = self.conversation(&request.project_id, origin, &corpus_context)?;
            // Metadata for an empty retrieval is retained locally but never
            // supplied to a provider or used as edit authority.
            if !has_hits {
                break (
                    inference::messages(&context, &conversation, &request)?,
                    conversation,
                );
            }
            match inference::messages_with_corpus(
                &context,
                &conversation,
                &request,
                &corpus_context,
            ) {
                Ok(messages) => break (messages, conversation),
                Err(error) => {
                    let Some(hits) = corpus_context["hits"].as_array_mut() else {
                        return Err(error);
                    };
                    if hits.pop().is_none() {
                        return Err(error);
                    }
                    let omitted = corpus_context["prompt_hits_omitted"].as_u64().unwrap_or(0);
                    corpus_context["prompt_hits_omitted"] = json!(omitted + 1);
                }
            }
        };
        let private_context = corpus_context_binding(&corpus_context) || private_history;
        require_private_provider(&selection, private_context)?;
        let output = json!({"schema":SCHEMA,"request_id":request.request_id,"project_id":request.project_id,
            "expected_revision":request.expected_revision,"status":"running",
            "selection":selection.public_context(),"instruction":request.instruction,
            "entity_selection":request.selection,"intent_contract":request.intent_contract,
            "resolved_intent":null,
            "reply":null,"transaction":null,"preview":null,"error":null,"usage":null,
            "intent":null,"citation_selectors":null,"citation_validation":null,
            "started_unix_ms":clock_ms(),"transport_closed":false,"shared_provider_idle_confirmed":false,
            "transport_ownership":TRANSPORT_OWNERSHIP,
            "automatic_apply":false,"automatic_retries":0,"native_dispatches":0,
            "conversation_context":conversation["coverage"],"corpus_context":corpus_context});
        let record = Record {
            schema: SCHEMA.into(),
            origin: origin.into(),
            request: request.clone(),
            provider_binding: json!({"provider":selection.provider,"model":selection.model,
                "local_base_url":if selection.remote.is_none(){Some(&selection.base_url)}else{None},
                "remote_preset_id":selection.remote.as_ref().map(|v|&v.expected_preset_id)}),
            context,
            intent_snapshot: if request.intent_contract.is_some() {
                source["snapshot"].clone()
            } else {
                Value::Null
            },
            intent_compiler_version: request
                .intent_contract
                .as_ref()
                .map(|_| edit_intent::CURRENT_COMPILER_VERSION),
            conversation,
            corpus_context,
            output: output.clone(),
        };
        self.store.admit(&request.request_id, record)?;
        let flag = Arc::new(AtomicBool::new(false));
        let thread_flag = flag.clone();
        let transport_lease = self.store.transport_lease();
        let started = Instant::now();
        let intent_metadata = request
            .intent_contract
            .as_ref()
            .map(|_| inference::IntentMetadata {
                request: request.clone(),
                snapshot: source["snapshot"].clone(),
            });
        let spawned = thread::Builder::new()
            .name("hfss-designer-proposal".into())
            .spawn(move || {
                let _transport_lease = transport_lease;
                inference::infer_with_contract(
                    &selection,
                    messages,
                    &thread_flag,
                    TIMEOUT_SECONDS,
                    private_context,
                    intent_metadata.as_ref(),
                )
            });
        let thread = match spawned {
            Ok(thread) => thread,
            Err(error) => {
                let mut record = self.store.get(&request.request_id)?.clone();
                record.output["status"] = json!("failed");
                record.output["error"] =
                    json!({"code":"thread_start_failed","message":error.to_string()});
                record.output["transport_closed"] = json!(true);
                self.store.append(&request.request_id, record)?;
                return self.get(&request.project_id, &request.request_id, origin);
            }
        };
        self.active = Some(Active {
            id: request.request_id.clone(),
            flag,
            started,
            thread,
        });
        self.get(&request.project_id, &request.request_id, origin)
    }

    fn owned(&self, project_id: &str, id: &str, origin: &str) -> Result<&Record> {
        let record = self.store.get(id)?;
        if record.origin != origin || record.request.project_id != project_id {
            return Err("Proposal is unavailable for this project/browser owner".into());
        }
        Ok(record)
    }

    fn private_history(&self, project_id: &str, origin: &str) -> bool {
        self.store.records.values().any(|r| {
            r.record.origin == origin
                && r.record.request.project_id == project_id
                && corpus_context_binding(&r.record.corpus_context)
        })
    }

    pub fn get(&self, project_id: &str, id: &str, origin: &str) -> Result<Value> {
        Ok(self.public_record(self.owned(project_id, id, origin)?))
    }

    fn public_record(&self, record: &Record) -> Value {
        let mut output = record.output.clone();
        output["reconciliation_available"] = json!(
            !self.transport_active()
                && !self.store.failed
                && self.store.transport_lease_exclusive()
                && output["transport_closed"] == false
                && output["transport_ownership"] == TRANSPORT_OWNERSHIP
                && matches!(output["status"].as_str(), Some("interrupted" | "failed"))
        );
        output
    }

    /// Explicitly settle only transport ownership. The lost response stays lost:
    /// no provider request, source transaction, inferred result or native work.
    pub fn reconcile(&mut self, project_id: &str, id: &str, origin: &str) -> Result<Value> {
        let mut record = self.owned(project_id, id, origin)?.clone();
        if record.output["reconciliation"].is_object() {
            return Ok(self.public_record(&record));
        }
        if self.public_record(&record)["reconciliation_available"] != true {
            return Err("Owned model transport absence is not proven; reconciliation cannot close this request".into());
        }
        record.output["transport_closed"] = json!(true);
        record.output["reconciliation"] = json!({
            "schema":"metaclaw.designer-model-reconciliation/1",
            "recorded_unix_ms":clock_ms(),
            "owned_transport_absent":true,
            "evidence":"exclusive journal lease retained by every request thread until transport destruction",
            "original_outcome_retained":true,
            "automatic_redispatch":false,
            "source_changes":0,"native_dispatches":0,
            "shared_provider_idle_confirmed":false
        });
        self.store.append(id, record)?;
        self.cleanup_unknown = self.store.records.values().any(|current| {
            current.record.output["transport_closed"] == false
                && matches!(
                    current.record.output["status"].as_str(),
                    Some("interrupted" | "failed")
                )
        });
        self.get(project_id, id, origin)
    }

    pub fn list(&self, project_id: &str, origin: &str) -> Result<Value> {
        self.store.verify_all()?;
        let mut records: Vec<_> = self
            .store
            .records
            .values()
            .filter(|v| v.record.origin == origin && v.record.request.project_id == project_id)
            .map(|v| self.public_record(&v.record))
            .collect();
        records.sort_by_key(|v| v["started_unix_ms"].as_u64().unwrap_or_default());
        Ok(json!({"schema":SCHEMA,"project_id":project_id,"requests":records}))
    }

    fn conversation(&self, project_id: &str, origin: &str, corpus: &Value) -> Result<Value> {
        let records = self.list(project_id, origin)?;
        let all = records["requests"].as_array().unwrap();
        let terminal: Vec<_> = all.iter().filter(|r| r["reply"].is_string()).collect();
        let mut memo = BTreeMap::new();
        let mut omitted = BTreeMap::<&str, usize>::new();
        let eligible = terminal
            .iter()
            .filter(|r| {
                let id = r["request_id"].as_str().unwrap_or("");
                let reason = self.history_omission(
                    id,
                    project_id,
                    origin,
                    corpus,
                    &mut BTreeSet::new(),
                    &mut memo,
                );
                if let Some(reason) = reason {
                    *omitted.entry(reason).or_default() += 1;
                    false
                } else {
                    true
                }
            })
            .collect::<Vec<_>>();
        let recent = eligible
            .iter()
            .rev()
            .take(4)
            .rev()
            .map(|r| {
                json!({
                    "request_id":r["request_id"],"source_revision":r["expected_revision"],
                    "instruction":r["instruction"],"reply":r["reply"],"status":r["status"]
                })
            })
            .collect::<Vec<_>>();
        // History is durable, but model context is bounded and labeled. No
        // clipping of an individual message or native failure is allowed.
        Ok(
            json!({"recent":recent,"coverage":{"retained_requests":all.len(),
            "included_completed_replies":recent.len(),
            "older_replies_omitted":eligible.len().saturating_sub(recent.len()),
            "ineligible_replies_omitted":omitted.values().sum::<usize>(),
            "omitted_replies_by_reason":omitted,
            "policy":"last four eligible complete replies; exact current corpus and complete retained ancestry required; all project memory remains authoritative"}}),
        )
    }

    /// Bounded retained ancestry prevents a project-only descendant from laundering
    /// a stale corpus reply. Memoization visits each of at most 128 records once.
    /// Missing/cyclic/foreign ancestry and legacy unvalidated corpus replies are
    /// omitted from the prompt; durable history is never rewritten or removed.
    fn history_omission(
        &self,
        id: &str,
        project_id: &str,
        origin: &str,
        corpus: &Value,
        visiting: &mut BTreeSet<String>,
        memo: &mut BTreeMap<String, Option<&'static str>>,
    ) -> Option<&'static str> {
        if let Some(reason) = memo.get(id) {
            return *reason;
        }
        if visiting.len() >= storage::MAX_REQUESTS || !visiting.insert(id.to_owned()) {
            return Some("unconfirmed_history_ancestry");
        }
        let reason = (|| {
            let Some(current) = self.store.records.get(id) else {
                return Some("unconfirmed_history_ancestry");
            };
            let record = &current.record;
            if record.origin != origin || record.request.project_id != project_id {
                return Some("unconfirmed_history_ancestry");
            }
            if !matches!(
                record.output["status"].as_str(),
                Some("answered" | "proposed" | "applying" | "applied")
            ) {
                return Some("unadmitted_reply");
            }
            if corpus_context_binding(&record.corpus_context) {
                if require_validated_citations(record).is_err() {
                    return Some("unvalidated_corpus_reply");
                }
                if !same_corpus_revision(&record.corpus_context, corpus) {
                    return Some("stale_corpus_history");
                }
                // Any supplied declaration may influence prose, even when not
                // explicitly cited. Require the whole prior exposed hit set.
                let Some(hits) = corpus["hits"].as_array() else {
                    return Some("corpus_history_not_exposed");
                };
                if record.corpus_context["hits"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|old| {
                        !hits.iter().any(|new| {
                            old["source_id"] == new["source_id"]
                                && old["design_id"] == new["design_id"]
                                && old["source_revision"] == new["source_revision"]
                        })
                    })
                {
                    return Some("corpus_history_not_exposed");
                }
            }
            let Some(ancestors) = record.conversation["recent"].as_array() else {
                return Some("unconfirmed_history_ancestry");
            };
            if ancestors.len() > 4 {
                return Some("unconfirmed_history_ancestry");
            }
            for ancestor in ancestors {
                let Some(parent_id) = ancestor["request_id"].as_str() else {
                    return Some("unconfirmed_history_ancestry");
                };
                let Some(parent) = self.store.records.get(parent_id) else {
                    return Some("unconfirmed_history_ancestry");
                };
                // Bind the exact copied text, not just a caller-provided ID.
                if ancestor["instruction"] != parent.record.output["instruction"]
                    || ancestor["reply"] != parent.record.output["reply"]
                    || ancestor["source_revision"] != parent.record.output["expected_revision"]
                {
                    return Some("unconfirmed_history_ancestry");
                }
                if let Some(reason) =
                    self.history_omission(parent_id, project_id, origin, corpus, visiting, memo)
                {
                    return Some(reason);
                }
            }
            None
        })();
        visiting.remove(id);
        memo.insert(id.to_owned(), reason);
        reason
    }

    fn require_proposal_provenance(&self, record: &Record) -> Result<()> {
        if let Some(reason) = self.history_omission(
            &record.request.request_id,
            &record.request.project_id,
            &record.origin,
            &record.corpus_context,
            &mut BTreeSet::new(),
            &mut BTreeMap::new(),
        ) {
            return Err(format!(
                "Proposal conversation provenance is unavailable ({reason}); request a fresh proposal"
            ));
        }
        Ok(())
    }

    pub fn cancel(&mut self, project_id: &str, id: &str, origin: &str) -> Result<Value> {
        self.owned(project_id, id, origin)?;
        if self.active.as_ref().is_some_and(|a| a.id == id) {
            let mut record = self.store.get(id)?.clone();
            if record.output["status"] != "cancelling" {
                record.output["status"] = json!("cancelling");
                self.store.append(id, record)?;
            }
            self.active
                .as_ref()
                .unwrap()
                .flag
                .store(true, Ordering::Release);
        }
        self.get(project_id, id, origin)
    }

    pub fn poll(&mut self, service: &mut Service) -> Result<()> {
        if !self.active.as_ref().is_some_and(|a| a.thread.is_finished()) {
            return Ok(());
        }
        let active = self.active.take().unwrap();
        let cancelled = active.flag.load(Ordering::Acquire);
        let result = active.thread.join().unwrap_or_else(|_| {
            Err(ApiError::new(
                ErrorCode::CleanupFailed,
                "Model thread ended without a transport receipt",
            ))
        });
        let mut record = self.store.get(&active.id)?.clone();
        let context_valid = require_context(service, &record);
        let output = &mut record.output;
        output["elapsed_seconds"] = json!(active.started.elapsed().as_secs_f64());
        output["finished_unix_ms"] = json!(clock_ms());
        self.cleanup_unknown = result
            .as_ref()
            .is_err_and(|e| e.code == ErrorCode::CleanupFailed);
        output["transport_closed"] = json!(!self.cleanup_unknown);
        match result {
            Ok(value) if !cancelled => {
                output["reply"] = value["reply"].clone();
                output["raw_reply"] = value["raw_reply"].clone();
                output["input_intent"] = value["resolved_intent"].clone();
                output["usage"] = value["usage"].clone();
                output["transport"] = value["transport"].clone();
                output["private_context_admission"] = value["private_context_admission"].clone();
                output["error"] = value["error"].clone();
                output["intent"] = value["intent"].clone();
                output["proposed_intent"] = value["resolved_intent"].clone();
                output["citation_selectors"] = value["citation_selectors"].clone();
                if value["error"].is_null() {
                    match validate_citations(
                        &record.corpus_context,
                        &value["intent"],
                        &value["citation_selectors"],
                    ) {
                        Ok(validation) => output["citation_validation"] = validation,
                        Err(error) => {
                            output["error"] =
                                json!({"code":"corpus_citation_refused","message":error});
                        }
                    }
                }
                if !output["error"].is_null() {
                    output["status"] = json!("rejected");
                } else if value["operations"].is_null() && value["resolved_intent"].is_null() {
                    output["status"] = json!("answered");
                } else {
                    let prepared = context_valid
                        .and_then(|()| prepare_model_edit(service, &record.request, &value));
                    match prepared {
                        Ok((transaction, resolved)) if resolved["status"] == "clarification" => {
                            output["status"] = json!("answered");
                            output["intent"] = json!("clarify");
                            output["reply"] = json!(
                                resolved["clarifications"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .filter_map(|item| item["message"].as_str())
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            );
                            output["resolved_intent"] = resolved;
                            debug_assert!(transaction.is_null());
                        }
                        Ok((transaction, resolved)) => {
                            output["resolved_intent"] = resolved;
                            match service
                                .preview_transaction(&record.request.project_id, &transaction)
                            {
                                Ok(preview) => {
                                    output["status"] = json!("proposed");
                                    output["transaction"] = transaction;
                                    output["preview"] = preview;
                                }
                                Err(error) => {
                                    output["status"] = json!("rejected");
                                    output["error"] =
                                        json!({"code":"typed_edit_refused","message":error});
                                    output["rejected_transaction"] = transaction;
                                }
                            }
                        }
                        Err(error) => {
                            output["status"] = json!("rejected");
                            output["error"] =
                                json!({"code":"typed_intent_refused","message":error});
                        }
                    }
                }
            }
            Ok(_) => {
                output["status"] = json!("cancelled");
                output["error"] = json!({"code":"cancelled","message":"Model request cancelled; no proposal was admitted"});
            }
            Err(error) => {
                output["status"] = json!(if error.code == ErrorCode::Cancelled {
                    "cancelled"
                } else {
                    "failed"
                });
                output["error"] = compact_error(error);
            }
        }
        let result = self.store.append(&active.id, record);
        if result.is_err() {
            self.store.failed = true;
        }
        result
    }

    pub fn preview(
        &self,
        service: &mut Service,
        project_id: &str,
        id: &str,
        origin: &str,
    ) -> Result<Value> {
        self.preview_with_corpus(service, project_id, id, origin, None)
    }

    pub fn preview_with_corpus(
        &self,
        service: &mut Service,
        project_id: &str,
        id: &str,
        origin: &str,
        current_corpus: Option<&Value>,
    ) -> Result<Value> {
        let record = self.owned(project_id, id, origin)?;
        if record.output["status"] != "proposed" {
            return Err("Only a completed, valid retained proposal can be previewed".into());
        }
        require_corpus_context(record, current_corpus)?;
        self.require_proposal_provenance(record)?;
        require_context(service, record)?;
        let actual = service.preview_transaction(project_id, &record.output["transaction"])?;
        if actual != record.output["preview"] {
            return Err(
                "Retained proposal preview differs from current authoritative source".into(),
            );
        }
        Ok(
            json!({"schema":SCHEMA,"request_id":id,"project_id":project_id,
            "expected_revision":record.request.expected_revision,"transaction":record.output["transaction"],
            "preview":actual,"native_dispatches":0,"corpus_context":record.corpus_context,
            "entity_selection":record.request.selection,"resolved_intent":record.output["resolved_intent"],
            "intent":record.output["intent"],"citation_validation":record.output["citation_validation"]}),
        )
    }

    pub fn apply(
        &mut self,
        service: &mut Service,
        project_id: &str,
        id: &str,
        value: Value,
        origin: &str,
    ) -> Result<Value> {
        self.apply_with_corpus(service, project_id, id, value, origin, None)
    }

    pub fn apply_with_corpus(
        &mut self,
        service: &mut Service,
        project_id: &str,
        id: &str,
        value: Value,
        origin: &str,
        current_corpus: Option<&Value>,
    ) -> Result<Value> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Apply {
            expected_revision: u64,
            preview: Value,
        }
        let request: Apply = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let mut record = self.owned(project_id, id, origin)?.clone();
        if service.capabilities()["namespace_id"] != record.context["namespace_id"] {
            return Err("Proposal belongs to a different source namespace".into());
        }
        if request.expected_revision != record.request.expected_revision
            || request.preview != record.output["preview"]
        {
            return Err("Apply must confirm the exact retained source revision and preview".into());
        }
        if record.output["status"] == "applied" {
            return Ok(self.public_record(&record));
        }
        if self.active.is_some()
            || !matches!(
                record.output["status"].as_str(),
                Some("proposed" | "applying")
            )
        {
            return Err("Proposal is not ready for explicit application".into());
        }
        if record.output["status"] == "proposed" {
            self.preview_with_corpus(service, project_id, id, origin, current_corpus)?;
            record.output["status"] = json!("applying");
            self.store.append(id, record.clone())?;
        }
        // An interrupted applying intent may precede the source commit. Corpus
        // changes must not authorize that missing commit. An exact already
        // committed event may still recover its lost acknowledgement.
        let history = service.history(project_id)?;
        let committed_event = history["events"]
            .as_array()
            .ok_or("Malformed source event history")?
            .iter()
            .find(|event| event["request"] == record.output["transaction"])
            .cloned();
        if committed_event.is_none() {
            require_corpus_context(&record, current_corpus)?;
            self.require_proposal_provenance(&record)?;
            if let Some(message) = context_difference(service, &record)? {
                // Owned history proved this exact event absent. No source
                // commit is attempted after the observed stale-context refusal.
                // I/O/integrity failures above remain unresolved errors instead.
                record.output["status"] = json!("failed");
                record.output["error"] = json!({"code":"stale_apply_context","message":message});
                record.output["apply_refusal"] = json!({"schema":"metaclaw.designer-apply-refusal/1",
                    "stage":"before_source_commit","source_event_present":false,"reason":"stale_context","message":message});
                self.store.append(id, record.clone())?;
                return Ok(self.public_record(&record));
            }
        }
        // A lost apply acknowledgement is recoverable by this exact retained
        // event ID. The source owner provides deterministic idempotency.
        let committed = service.transact(project_id, &record.output["transaction"])?;
        record.output["status"] = json!("applied");
        record.output["applied_revision"] = if let Some(event) = committed_event {
            json!(
                event["revision"]
                    .as_u64()
                    .ok_or("Committed source event revision missing")?
            )
        } else {
            committed["snapshot"]["revision"].clone()
        };
        record.output["current_source_revision"] = committed["snapshot"]["revision"].clone();
        record.output["current_physical_revision"] =
            committed["snapshot"]["physical_revision"].clone();
        record.output["physical_revision"] = committed["snapshot"]["physical_revision"].clone();
        record.output["native_status"] = committed["native"]["status"].clone();
        record.output["applied_unix_ms"] = json!(clock_ms());
        self.store.append(id, record.clone())?;
        Ok(self.public_record(&record))
    }

    pub fn close(&mut self) -> Value {
        if let Some(active) = &self.active {
            active.flag.store(true, Ordering::Release);
        }
        let start = Instant::now();
        while self
            .active
            .as_ref()
            .is_some_and(|a| !a.thread.is_finished())
            && start.elapsed() < Duration::from_secs(5)
        {
            thread::sleep(Duration::from_millis(10));
        }
        if self.active.as_ref().is_some_and(|a| a.thread.is_finished()) {
            let active = self.active.take().unwrap();
            let result = active.thread.join().unwrap_or_else(|_| {
                Err(ApiError::new(
                    ErrorCode::CleanupFailed,
                    "Model thread ended without a transport receipt",
                ))
            });
            self.cleanup_unknown = result
                .as_ref()
                .is_err_and(|e| e.code == ErrorCode::CleanupFailed);
            let settled = (|| -> Result<()> {
                let mut record = self.store.get(&active.id)?.clone();
                record.output["status"] = json!(if self.cleanup_unknown {
                    "failed"
                } else {
                    "cancelled"
                });
                record.output["transport_closed"] = json!(!self.cleanup_unknown);
                record.output["error"] = json!({"code":"runtime_closing","message":"Runtime closed the request before proposal application"});
                record.output["finished_unix_ms"] = json!(clock_ms());
                if let Err(error) = result {
                    record.output["error"] = compact_error(error);
                }
                self.store.append(&active.id, record)
            })();
            if settled.is_err() {
                self.store.failed = true;
            }
        }
        // A still-live thread retains its intent and cancellation flag. It will
        // finish within the bounded transport deadline; no server is killed.
        json!({"active_request_id":self.active.as_ref().map(|a|&a.id),
            "transport_closed":self.active.is_none()&&!self.cleanup_unknown,"native_dispatches":0,
            "unresolved_write":self.store.failed,"shared_provider_idle_confirmed":false})
    }
}

impl Drop for ModelService {
    fn drop(&mut self) {
        if let Some(active) = &self.active {
            active.flag.store(true, Ordering::Release);
        }
    }
}

fn compact_error(error: ApiError) -> Value {
    let mut value = serde_json::to_value(&error)
        .unwrap_or_else(|_| json!({"code":"error","message":"Unable to serialize model error"}));
    if error.message.len() > 8192 {
        let mut end = 8192;
        while !error.message.is_char_boundary(end) {
            end -= 1;
        }
        value["message"] = json!(&error.message[..end]);
        value["message_truncated"] = json!(true);
        value["original_message_bytes"] = json!(error.message.len());
    }
    value
}

fn transaction(request: &Request, operations: &Value) -> Value {
    json!({"event_id":format!("model-{}",request.request_id),"expected_revision":request.expected_revision,
        "origin":{"kind":"agent","instruction":request.instruction,
            "source_ref":format!("designer-model:{}",request.request_id)},
        "decision_reads":[],"operations":operations})
}

/// Compile against current authoritative source, never model-supplied values or
/// historical corpus geometry. Relative edits are calculated exactly once at
/// this source revision, then frozen into the ordinary transaction journal.
fn prepare_model_edit(
    service: &mut Service,
    request: &Request,
    reply: &Value,
) -> Result<(Value, Value)> {
    let source = service.get(&request.project_id)?;
    compile_model_edit(&source["snapshot"], request, reply)
}

fn compile_model_edit(
    snapshot: &Value,
    request: &Request,
    reply: &Value,
) -> Result<(Value, Value)> {
    compile_model_edit_versioned(
        snapshot,
        request,
        reply,
        edit_intent::CURRENT_COMPILER_VERSION,
    )
}

fn compile_model_edit_versioned(
    snapshot: &Value,
    request: &Request,
    reply: &Value,
    compiler_version: u32,
) -> Result<(Value, Value)> {
    if request.intent_contract.is_none() {
        return Ok((transaction(request, &reply["operations"]), Value::Null));
    }
    if !reply["operations"].is_null() {
        return Err("Structured intent cannot also contain direct operations".into());
    }
    let intent: edit_intent::Intent = serde_json::from_value(reply["resolved_intent"].clone())
        .map_err(|e| format!("Invalid resolved intent: {e}"))?;
    if intent.expected_revision != request.expected_revision {
        return Err("Intent revision differs from the retained request".into());
    }
    if !request.selection.is_empty() {
        for operation in &intent.operations {
            // A destination material is an operand, not the body being edited.
            // Constrain only the primary target of each mutation. Requiring
            // Selected also preserves ambiguity rather than bypassing it with
            // an exact ID that happens to belong to a multi-selection.
            let target = match operation {
                edit_intent::IntentOperation::SetNumeric { target, .. }
                | edit_intent::IntentOperation::AssignMaterial { target, .. } => target,
            };
            if !matches!(target, edit_intent::Target::Selected { .. }) {
                return Err("A nonempty entity selection requires selected primary edit targets; clear or reselect entities before changing the primary scope".into());
            }
        }
    }
    let snapshot = serde_json::from_value(snapshot.clone()).map_err(|e| e.to_string())?;
    let compiled =
        edit_intent::compile_versioned(&snapshot, &intent, &request.selection, compiler_version)
            .map_err(|e| e.to_string())?;
    let resolved = serde_json::to_value(compiled).map_err(|e| e.to_string())?;
    if resolved["status"] == "clarification" {
        return Ok((Value::Null, resolved));
    }
    let mut transaction = transaction(request, &resolved["operations"]);
    transaction["decision_reads"] = resolved["decision_reads"].clone();
    Ok((transaction, resolved))
}

fn require_context(service: &mut Service, record: &Record) -> Result<()> {
    if let Some(message) = context_difference(service, record)? {
        return Err(message.into());
    }
    Ok(())
}

fn context_difference(service: &mut Service, record: &Record) -> Result<Option<&'static str>> {
    if authoritative_context(service, &record.request.project_id)? != record.context {
        return Ok(Some(
            "Proposal source or native memory changed; request a fresh proposal after reviewing the current project",
        ));
    }
    if record.request.intent_contract.is_some()
        && service.get(&record.request.project_id)?["snapshot"] != record.intent_snapshot
    {
        return Ok(Some(
            "Retained intent snapshot differs from current authoritative source",
        ));
    }
    Ok(None)
}

pub(crate) fn private_corpus_provider(selection: &Selection) -> bool {
    // validate() parses the endpoint and admits only credential-free literal
    // loopback or localhost HTTP. A provider label alone is insufficient.
    selection.provider == "ollama"
        && selection.remote.is_none()
        && selection.validate().is_ok()
        && !selection
            .model
            .split(|ch: char| !ch.is_ascii_alphanumeric())
            .any(|part| part.eq_ignore_ascii_case("cloud"))
}

fn require_private_provider(selection: &Selection, private_context: bool) -> Result<()> {
    if private_context && !private_corpus_provider(selection) {
        return Err("Private HFSS corpus context and corpus-derived conversation require an installed non-cloud model on this computer's loopback Ollama endpoint. No remote provider was called.".into());
    }
    Ok(())
}

fn validate_corpus_context(context: &Value) -> Result<()> {
    if context.is_null() {
        return Ok(());
    }
    if context["schema"] != "metaclaw.designer-corpus-context/1"
        || context["corpus_id"]
            .as_str()
            .is_none_or(|v| v.is_empty() || v.len() > 128)
        || context["generation"].as_u64().is_none()
        || context
            .get("scanner_revision")
            .is_some_and(|v| v.as_str().is_none_or(|s| s.is_empty() || s.len() > 128))
        || context["hits"].as_array().is_none_or(|v| v.len() > 8)
        || (context["binding"] == false
            && (context["exposed_to_model"] != false || context["hits"] != json!([])))
        || (context["exposed_to_model"] == false && context["hits"] != json!([]))
        || context["native_verified"] != false
        || context["aedt_launched"] != false
        || serde_json::to_vec(context)
            .map_err(|e| e.to_string())?
            .len()
            > 32 * 1024
    {
        return Err("Historical corpus context has an invalid identity, scope or size".into());
    }
    Ok(())
}

/// Only actual historical facts create provider and edit dependencies. Older
/// retained contexts with nonempty hits remain binding without the new flag.
pub(crate) fn corpus_context_binding(context: &Value) -> bool {
    context["hits"]
        .as_array()
        .is_some_and(|hits| !hits.is_empty())
}

/// Only exact final exposed selectors can earn runtime citation metadata.
/// Prose, source labels and previous conversations cannot supply authority.
fn validate_citations(context: &Value, intent: &Value, selectors: &Value) -> Result<Value> {
    if !matches!(intent.as_str(), Some("edit" | "advice" | "clarify")) {
        return Err("Citation validation requires a valid reply intent".into());
    }
    let exposed = corpus_context_binding(context);
    let selected: Vec<CitationSelector> = if selectors.is_null() && !exposed {
        Vec::new()
    } else {
        serde_json::from_value(selectors.clone())
            .map_err(|_| "Reply must explicitly supply bounded structured citation selectors")?
    };
    if selected.len() > 8
        || selected.iter().any(|selector| !selector.valid())
        || (exposed && intent != "clarify" && selected.is_empty())
        || (!exposed && !selected.is_empty())
    {
        return Err(
            "Reply citations do not match its intent and exposed reference allowance".into(),
        );
    }
    let mut seen = BTreeSet::new();
    let mut citations = Vec::new();
    for selector in selected {
        if !seen.insert(selector.clone()) {
            return Err("Duplicate citation selectors are refused".into());
        }
        let matching = context["hits"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|hit| selector.matches(hit))
            .collect::<Vec<_>>();
        if matching.len() != 1 {
            return Err(
                "A citation does not identify one exact reference exposed in this request".into(),
            );
        }
        let hit = matching[0];
        if ["source_key", "design_name"].iter().any(|key| {
            hit[key].as_str().is_none_or(|label| {
                label.is_empty() || label.len() > 1024 || label.chars().any(char::is_control)
            })
        }) {
            return Err("Exposed citation labels are invalid".into());
        }
        citations.push(json!({
            "source_id":selector.source_id,"design_id":selector.design_id,
            "source_revision":selector.source_revision,
            "source_key":hit["source_key"],"design_name":hit["design_name"]
        }));
    }
    Ok(json!({"schema":CITATIONS_SCHEMA,
        "status":if exposed {"validated"} else {"not_required"},"citations":citations}))
}

fn require_validated_citations(record: &Record) -> Result<()> {
    if !corpus_context_binding(&record.corpus_context) {
        return Ok(());
    }
    let expected = validate_citations(
        &record.corpus_context, &record.output["intent"], &record.output["citation_selectors"],
    ).map_err(|_| "This historical corpus reply lacks validated current reference selectors; request a fresh proposal")?;
    if record.output["citation_validation"] != expected {
        return Err(
            "Retained corpus citation validation is missing or differs; request a fresh proposal"
                .into(),
        );
    }
    Ok(())
}

fn same_corpus_revision(retained: &Value, current: &Value) -> bool {
    current["corpus_id"] == retained["corpus_id"]
        && current["generation"] == retained["generation"]
        && current["scanner_revision"]
            .as_str()
            .is_some_and(|v| !v.is_empty() && v.len() <= 128)
        && retained["scanner_revision"] == current["scanner_revision"]
}

fn require_corpus_context(record: &Record, current: Option<&Value>) -> Result<()> {
    if !corpus_context_binding(&record.corpus_context) {
        return Ok(());
    }
    require_validated_citations(record)?;
    let current = current
        .ok_or("A fresh local corpus generation check is required before preview or apply")?;
    if !same_corpus_revision(&record.corpus_context, current) {
        return Err("HFSS corpus or its scanner changed, or its revision is unconfirmed after this proposal. Retrieve current evidence and ask for a fresh proposal before applying edits.".into());
    }
    Ok(())
}

pub(crate) fn authoritative_context(service: &mut Service, project_id: &str) -> Result<Value> {
    let source = service.get(project_id)?;
    let task_ids = source["snapshot"]["tasks"]
        .as_array()
        .ok_or("Malformed authoritative tasks")?
        .iter()
        .map(|t| t["task"]["id"].clone())
        .collect::<Vec<_>>();
    let context = service.context(
        project_id,
        &json!({"max_bytes":1048576,"task_ids":task_ids,"resource_ids":[]}),
    )?;
    let mut source_context = context["context"].clone();
    let binding = &source_context["binding"];
    source_context["binding"] = json!({"project_name":binding["project_name"],"design_name":binding["design_name"],
        "native_version":binding["native_version"],"coverage":binding["coverage"]});
    let observation = &context["native"]["observation_context"];
    let facts = &observation["facts"];
    let bodies = facts["bodies"].as_array().map(|bodies| bodies.iter().map(|body| {
        json!({"native_name":body["native_name"],"bounds":body["bounds"],"object_type":body["object_type"],
            "material_native_name":body["material_native_name"],"solve_inside":body["solve_inside"],
            "volume":body["volume"],"face_count":body["face_count"]})
    }).collect::<Vec<_>>());
    let attempts = context["native"]["attempts"]
        .as_array()
        .ok_or("Malformed native attempt memory")?
        .iter()
        .map(|a| {
            let mut a = a.clone();
            if let Some(map) = a.as_object_mut() {
                map.remove("evidence_path");
            }
            a
        })
        .collect::<Vec<_>>();
    Ok(
        json!({"namespace_id":context["namespace_id"],"source":source_context,"native":{"status":context["native"]["status"],
        "physical_revision":context["native"]["physical_revision"],"attempts":attempts,
        "observation_status":observation["status"],"observed_physical_revision":observation["physical_revision"],
        "observed_source_revision":observation["source_revision"],
        "summary":if facts.is_object() {json!({"model_units":facts["model_units"],"solution_type":facts["solution_type"],
            "bodies":bodies,"settings":facts["settings"]})}else{Value::Null},
        "summary_coverage":"body bounds, volume, face count, material and preserved settings; vertices and full native reports remain in project evidence and are not inferred",
        "scientific_qualification":false}}),
    )
}

#[cfg(test)]
mod tests;
