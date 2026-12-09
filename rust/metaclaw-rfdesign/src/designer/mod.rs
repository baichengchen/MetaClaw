//! Bounded imported-HFSS source transactions, durable-memory records and causal undo.
//!
//! This pure core performs no native I/O. The runtime is the sole journal writer;
//! the owned HFSS adapter independently observes each admitted native projection.
mod engine;
pub mod intent;
mod session;
pub mod types;
pub use session::ReplaySession;

use crate::{Error, Result};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use types::*;

fn decode<T: DeserializeOwned>(value: &Value) -> Result<T> {
    if serde_json::to_vec(value)
        .map_err(|e| Error::new("SERIALIZATION", e.to_string(), "designer"))?
        .len()
        > 16 * 1024 * 1024
    {
        return Err(Error::new(
            "DOCUMENT_BOUND",
            "Designer document exceeds 16 MiB.",
            "designer",
        ));
    }
    serde_json::from_value(value.clone())
        .map_err(|e| Error::new("INVALID_SCHEMA", e.to_string(), "designer"))
}
fn encode<T: Serialize>(value: T) -> Result<Value> {
    let encoded = serde_json::to_value(value)
        .map_err(|e| Error::new("SERIALIZATION", e.to_string(), "designer"))?;
    if serde_json::to_vec(&encoded)
        .map_err(|e| Error::new("SERIALIZATION", e.to_string(), "designer"))?
        .len()
        > 16 * 1024 * 1024
    {
        return Err(Error::new(
            "DOCUMENT_BOUND",
            "Result would exceed the 16 MiB document capacity; no change was committed.",
            "designer",
        ));
    }
    Ok(encoded)
}

pub fn create(import: &Value) -> Result<Value> {
    ReplaySession::from_import(import)?.project_value()
}

/// Validate every event against its pinned executor and return the accepted journal.
pub fn replay(project: &Value) -> Result<Value> {
    ReplaySession::from_project(project)?.project_value()
}

pub fn snapshot(project: &Value) -> Result<Value> {
    ReplaySession::from_project(project)?.snapshot_value()
}

pub fn preview_transaction(project: &Value, request: &Value) -> Result<Value> {
    ReplaySession::from_project(project)?.preview_transaction(request)
}

pub fn transact(project: &Value, request: &Value) -> Result<Value> {
    let mut session = ReplaySession::from_project(project)?;
    if let Some(event) = session.prepare_transaction(request)? {
        session.append_event(&event)?;
    }
    session.project_value()
}

pub fn preview_undo(project: &Value, request: &Value) -> Result<Value> {
    ReplaySession::from_project(project)?.preview_undo(request)
}

pub fn commit_undo(project: &Value, request: &Value) -> Result<Value> {
    let mut session = ReplaySession::from_project(project)?;
    if let Some(event) = session.prepare_undo(request)? {
        session.append_event(&event)?;
    }
    session.project_value()
}

pub fn context(project: &Value, request: &Value) -> Result<Value> {
    ReplaySession::from_project(project)?.context(request)
}

/// Pure intent compilation against a trusted current snapshot; no event is committed.
pub fn compile_intent(snapshot: &Value, request: &Value, selection: &Value) -> Result<Value> {
    compile_intent_versioned(
        snapshot,
        request,
        selection,
        intent::CURRENT_COMPILER_VERSION,
    )
}

pub fn compile_intent_versioned(
    snapshot: &Value,
    request: &Value,
    selection: &Value,
    version: u32,
) -> Result<Value> {
    let selection: Vec<EntityRef> = decode(selection)?;
    encode(intent::compile_versioned(
        &decode(snapshot)?,
        &decode(request)?,
        &selection,
        version,
    )?)
}

fn context_from_snapshot(s: &Snapshot, request: &Value) -> Result<Value> {
    let q: ContextQuery = decode(request)?;
    if !(1024..=1024 * 1024).contains(&q.max_bytes)
        || q.task_ids.len() > 256
        || q.resource_ids.len() > 256
    {
        return Err(Error::new(
            "CONTEXT_BOUND",
            "Context must request 1024..1048576 bytes and bounded selections.",
            "context",
        ));
    }
    for id in &q.task_ids {
        if !s.tasks.iter().any(|m| m.task.id == *id) {
            return Err(Error::new("UNKNOWN_TASK", id, "task_ids"));
        }
    }
    let mut selected = serde_json::Map::new();
    for key in &q.resource_ids {
        if !engine::resource_present(s, key) {
            return Err(Error::new(
                "UNKNOWN_RESOURCE",
                "Selected resource is absent or was removed.",
                "resource_ids",
            ));
        }
        let version = s
            .resource_versions
            .get(key)
            .ok_or_else(|| Error::new("UNKNOWN_RESOURCE", key, "resource_ids"))?;
        selected.insert(key.clone(), json!({"producer":version}));
    }
    let mut included_tasks: BTreeSet<_> = s
        .tasks
        .iter()
        .filter(|m| {
            q.resource_ids.contains(&format!("task:{}", m.task.id))
                || if q.task_ids.is_empty() {
                    m.task.status != TaskStatus::Completed || !m.task.goal_achieved
                } else {
                    q.task_ids.contains(&m.task.id)
                }
        })
        .map(|m| m.task.id.clone())
        .collect();
    loop {
        let previous_count = included_tasks.len();
        let dependencies: Vec<_> = s
            .tasks
            .iter()
            .filter(|m| included_tasks.contains(&m.task.id))
            .flat_map(|m| m.task.depends_on.iter())
            .filter_map(|r| r.strip_prefix("task:").map(str::to_owned))
            .collect();
        included_tasks.extend(dependencies);
        if included_tasks.len() == previous_count {
            break;
        }
    }
    let tasks: Vec<_> = s
        .tasks
        .iter()
        .filter(|m| included_tasks.contains(&m.task.id))
        .collect();
    // All geometry/material bindings, bounds and the current revision are mandatory.
    // Omission to fit a context window would permit ungrounded edits, so overflow refuses.
    let result = json!({"schema":"metaclaw.designer-context/1","project_id":s.project_id,"revision":s.revision,"physical_revision":s.physical_revision,"title":s.title,"brief":s.brief,"binding":s.binding,"parameters":s.parameters,"materials":s.materials,"bodies":s.bodies,"notes":s.notes,"tasks":tasks,"selected_resources":selected,"decision_policy":"agent_edits_read_all_current_source_and_memory_resources","native_state":"source_projection_requires_separate_native_verification","supported_operations":capabilities()["operations"]});
    let mut result = result;
    if !s.semantic_bindings.is_empty() {
        result["semantic_bindings"] = serde_json::to_value(&s.semantic_bindings)
            .map_err(|e| Error::new("SERIALIZATION", e.to_string(), "context"))?;
    }
    let bytes = serde_json::to_vec(&result)
        .map_err(|e| Error::new("SERIALIZATION", e.to_string(), "context"))?
        .len();
    if bytes > q.max_bytes {
        return Err(Error::new(
            "REQUIRED_CONTEXT_OVERFLOW",
            format!(
                "Required context is {bytes} bytes; requested maximum is {}. No mandatory fact was truncated.",
                q.max_bytes
            ),
            "max_bytes",
        ));
    }
    Ok(result)
}

pub fn capabilities() -> Value {
    json!({
        "schema":"metaclaw.designer-capabilities/1","project_kind":"imported_hfss","executor_version":engine::EXECUTOR_VERSION,
        "intent":{"request_schema":"metaclaw.designer-intent/1","result_schema":"metaclaw.designer-resolved-intent/1","compiler_version":intent::CURRENT_COMPILER_VERSION,"supported_compiler_versions":[1,2,3],"impact_scope":"declared_bindings_only","transaction_execution_version":engine::CURRENT_EXECUTION_VERSION,"targets":["exact","selected","semantic"],"operations":["set_numeric","assign_material"],"numeric_modes":["set","add","percent"],"percent":"signed relative change current*(1+value/100), unit '%' required","ambiguity":"clarification with no executable operations; no fuzzy or native-name guessing","selection":"at most64 exact typed imported EntityRef values; duplicates/unknown entities refuse","decision_reads":"resolved value/binding and semantic versions, including retained cleared-alias facts; at most256 reads, no truncation"},
        "operations":[
            {"kind":"set_semantics","required":["target","role","aliases"],"optional":["parameter_bindings"],"entity_kinds":["parameter","body","material"],"body_properties":["length","width","thickness","position_x","position_y","position_z"],"rule":"explicit operator metadata only; body properties map to admitted length parameter IDs; no native mutation"},
            {"kind":"set_parameter","required":["parameter_id","value","unit"],"units":["m","mm","um","1"],"rule":"finite independent imported numeric parameter; dimension-preserving conversion and immutable import bounds"},
            {"kind":"assign_material","required":["body_id","material_id"],"rule":"stable imported body and known imported material"},
            {"kind":"set_material_property","required":["material_id","property","value"],"properties":{"relative_permittivity":{"unit":"1","min":1,"max":1000000},"conductivity_s_m":{"unit":"S/m","min":0,"max":10000000000.0},"loss_tangent":{"unit":"1","min":0,"max":1}},"rule":"imported editable_scalar material only; native adapter clones project-local material; original library material immutable"},
            {"kind":"set_label","required":["body_id","label"],"rule":"logical label only; immutable native binding name retained"},
            {"kind":"set_note","required":["note_id","text"]},
            {"kind":"set_brief","required":["text"]},
            {"kind":"put_task","required":["task"],"task_required":["id","title","goal","status","execution_completed","goal_achieved","acceptance","depends_on","next_action","evidence"],"statuses":["pending","in_progress","blocked","completed","needs_review"]}
        ],
        "transaction_required":["event_id","expected_revision","origin","decision_reads","operations"],
        "origin_required":["kind","instruction","source_ref"],"origin_kinds":["user","agent","rule"],
        "resource_examples":["parameter:length:value","material:substrate:properties","body:board:material","body:board:label","semantics:body:board","note:design-intent","task:match-wifi","project:brief"],
        "undo":"append compensation, causal closure and retained invalidated tasks; edit-undo-edit-undo supported; later independent same-resource writes and rewriting an earlier compensation predecessor refuse",
        "legacy_executor":"executor1 is read-only when strict replay matches; incompatible histories refuse; further edits require an explicit new native import",
        "limits":{"events":2048,"parameters":512,"bodies":2048,"materials":256,"tasks":256,"notes":256,"operations_per_transaction":64},
        "native_verification":"separate owned HFSS adapter; source commit is not native observation or RF qualification"
    })
}

#[cfg(test)]
mod intent_tests;
#[cfg(test)]
mod tests;
