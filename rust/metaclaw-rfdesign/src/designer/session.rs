//! Trusted incremental journal execution. Cached state is never accepted from a
//! caller: it is derived from a validated import and exact retained core events.
use super::{context_from_snapshot, decode, encode, engine, types::*};
use crate::{Error, Result};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const MAX_DOCUMENT_BYTES: usize = 16 * 1024 * 1024;

pub struct ReplaySession {
    project: Project,
    state: Snapshot,
    event_index: BTreeMap<String, usize>,
    serialized_bytes: usize,
}

fn byte_count(value: &impl Serialize) -> Result<usize> {
    serde_json::to_vec(value)
        .map(|bytes| bytes.len())
        .map_err(|e| Error::new("SERIALIZATION", e.to_string(), "designer"))
}

fn idempotency_conflict() -> Error {
    Error::new(
        "IDEMPOTENCY_CONFLICT",
        "Event ID is already bound to a different request.",
        "event_id",
    )
}

impl ReplaySession {
    pub fn from_import(import: &Value) -> Result<Self> {
        let genesis: Import = decode(import)?;
        engine::validate_import(&genesis)?;
        let state = engine::initial(&genesis);
        let project = Project {
            schema: engine::PROJECT_SCHEMA.into(),
            executor_version: engine::EXECUTOR_VERSION,
            genesis,
            events: vec![],
        };
        let serialized_bytes = byte_count(&project)?;
        if serialized_bytes > MAX_DOCUMENT_BYTES {
            return Err(Self::document_bound());
        }
        Ok(Self {
            project,
            state,
            event_index: BTreeMap::new(),
            serialized_bytes,
        })
    }

    /// Legacy full-project input is checked once. Subsequent appends execute
    /// only the new request against the independently derived cached state.
    pub fn from_project(project: &Value) -> Result<Self> {
        let project: Project = decode(project)?;
        let state = engine::replay(&project)?;
        let event_index = project
            .events
            .iter()
            .enumerate()
            .map(|(index, event)| (event.id().to_owned(), index))
            .collect();
        let serialized_bytes = byte_count(&project)?;
        if serialized_bytes > MAX_DOCUMENT_BYTES {
            return Err(Self::document_bound());
        }
        Ok(Self {
            project,
            state,
            event_index,
            serialized_bytes,
        })
    }

    fn document_bound() -> Error {
        Error::new(
            "DOCUMENT_BOUND",
            "Result would exceed the 16 MiB document capacity; no change was committed.",
            "designer",
        )
    }

    fn next_size(&self, event: &Event) -> Result<usize> {
        let addition = byte_count(event)? + usize::from(!self.project.events.is_empty());
        let next = self
            .serialized_bytes
            .checked_add(addition)
            .ok_or_else(Self::document_bound)?;
        if next > MAX_DOCUMENT_BYTES {
            return Err(Self::document_bound());
        }
        Ok(next)
    }

    fn prior(&self, id: &str) -> Option<&Event> {
        self.event_index
            .get(id)
            .map(|index| &self.project.events[*index])
    }

    pub fn revision(&self) -> u64 {
        self.state.revision
    }

    pub fn snapshot_value(&self) -> Result<Value> {
        encode(&self.state)
    }

    pub fn project_value(&self) -> Result<Value> {
        encode(&self.project)
    }

    /// Produce the exact event for durable storage without changing the session.
    /// An exact retry returns None even after later accepted journal events.
    pub fn prepare_transaction(&self, request: &Value) -> Result<Option<Value>> {
        let request: Transaction = decode(request)?;
        if let Some(prior) = self.prior(&request.event_id) {
            return match prior {
                Event::Transaction { request: old, .. } if old == &request => Ok(None),
                _ => Err(idempotency_conflict()),
            };
        }
        engine::require_editable(&self.project)?;
        engine::check_append(&self.project, &request.event_id)?;
        let (next, effects) = engine::apply(&self.state, &request)?;
        let event = Event::Transaction {
            revision: next.revision,
            request,
            effects,
            execution_version: Some(engine::CURRENT_EXECUTION_VERSION),
        };
        self.next_size(&event)?;
        encode(event).map(Some)
    }

    pub fn prepare_undo(&self, request: &Value) -> Result<Option<Value>> {
        let request: Undo = decode(request)?;
        if let Some(prior) = self.prior(&request.event_id) {
            return match prior {
                Event::Undo { request: old, .. } if old == &request => Ok(None),
                _ => Err(idempotency_conflict()),
            };
        }
        engine::require_editable(&self.project)?;
        engine::check_append(&self.project, &request.event_id)?;
        let (_, event) = engine::apply_undo(&self.project, &self.state, &request)?;
        self.next_size(&event)?;
        encode(event).map(Some)
    }

    fn validate_retained_event(&self, retained: &Value) -> Result<(Snapshot, Event, usize)> {
        engine::require_editable(&self.project)?;
        let event: Event = decode(retained)?;
        if self.prior(event.id()).is_some() {
            return Err(Error::new(
                "DUPLICATE_IDENTITY",
                "A retained event cannot be appended twice.",
                "event_id",
            ));
        }
        engine::check_append(&self.project, event.id())?;
        let serialized_bytes = self.next_size(&event)?;
        let (next, actual) = match &event {
            Event::Transaction {
                request,
                execution_version,
                ..
            } => {
                let (next, effects) = engine::apply_versioned(
                    &self.state,
                    request,
                    engine::event_execution_version(*execution_version)?,
                )?;
                let actual = Event::Transaction {
                    revision: next.revision,
                    request: request.clone(),
                    effects,
                    execution_version: *execution_version,
                };
                (next, actual)
            }
            Event::Undo { request, .. } => engine::apply_undo(&self.project, &self.state, request)?,
        };
        if actual != event || &encode(&actual)? != retained {
            return Err(Error::new(
                "JOURNAL_REPLAY_MISMATCH",
                "Retained event metadata differs from deterministic execution.",
                "designer",
            ));
        }
        Ok((next, event, serialized_bytes))
    }

    /// Verify the exact retained event without advancing the replay state.
    pub fn verify_retained_event(&self, event: &Value) -> Result<()> {
        self.validate_retained_event(event).map(|_| ())
    }

    /// Canonical values resulting from this event, suitable for a compact
    /// durable outcome record. Structural effects alone cannot detect changing
    /// a requested number while leaving the same read/write resource set.
    /// Runtime compares this exact value before appending a retained event.
    /// This is consistency evidence within the journal's filesystem trust
    /// boundary, not protection against coherently rewriting the entire record.
    pub fn prepared_projection(&self, event: &Value) -> Result<Value> {
        let (next, event, _) = self.validate_retained_event(event)?;
        let keys: BTreeSet<String> = match &event {
            Event::Transaction { effects, .. } => effects
                .writes
                .iter()
                .cloned()
                .chain(
                    effects
                        .invalidated_tasks
                        .iter()
                        .map(|id| format!("task:{id}")),
                )
                .collect(),
            Event::Undo { request, .. } => {
                request.preview.affected_resources.iter().cloned().collect()
            }
        };
        let mut resources = BTreeMap::new();
        for key in keys {
            let producer = next
                .resource_versions
                .get(&key)
                .ok_or_else(|| Error::new("UNKNOWN_RESOURCE", &key, "prepared_projection"))?;
            let present = engine::resource_present(&next, &key);
            let value = if present {
                resource_value(&next, &key)?
            } else {
                Value::Null
            };
            resources.insert(
                key,
                json!({"present":present,"producer":producer,"value":value}),
            );
        }
        encode(
            json!({"schema":"metaclaw.designer-event-outcome/1","project_id":next.project_id,"revision":next.revision,"physical_revision":next.physical_revision,"resources":resources}),
        )
    }

    /// Verify a durable event and advance atomically. Even events returned by
    /// prepare_* are rechecked; callers cannot forge effects or cached snapshots.
    pub fn append_event(&mut self, event: &Value) -> Result<()> {
        let (next, event, serialized_bytes) = self.validate_retained_event(event)?;
        self.event_index
            .insert(event.id().to_owned(), self.project.events.len());
        self.project.events.push(event);
        self.state = next;
        self.serialized_bytes = serialized_bytes;
        Ok(())
    }

    pub fn preview_transaction(&self, request: &Value) -> Result<Value> {
        let request: Transaction = decode(request)?;
        if self.prior(&request.event_id).is_some() {
            return Err(Error::new(
                "EVENT_EXISTS",
                "Preview requires a new event ID; transact supports exact retries.",
                "event_id",
            ));
        }
        engine::require_editable(&self.project)?;
        engine::check_append(&self.project, &request.event_id)?;
        let (snapshot, effects) = engine::apply(&self.state, &request)?;
        self.next_size(&Event::Transaction {
            revision: snapshot.revision,
            request: request.clone(),
            effects: effects.clone(),
            execution_version: Some(engine::CURRENT_EXECUTION_VERSION),
        })?;
        encode(
            json!({"schema":"metaclaw.designer-transaction-plan/1","project_id":self.project.genesis.project_id,"expected_revision":self.state.revision,"request":request,"effects":effects,"snapshot":snapshot}),
        )
    }

    pub fn preview_undo(&self, request: &Value) -> Result<Value> {
        engine::require_editable(&self.project)?;
        let query: UndoQuery = decode(request)?;
        encode(engine::undo_plan(&self.project, &self.state, &query)?)
    }

    pub fn context(&self, request: &Value) -> Result<Value> {
        context_from_snapshot(&self.state, request)
    }
}

/// Outcome of `body:<id>:binding`: the immutable native body name plus each
/// declared property-to-parameter binding resolved to that parameter's current
/// value and unit. Executors 3 and later write this key whenever a bound
/// parameter changes, so the projection must expose the resolved geometry
/// inputs. Ordering is deterministic (BTreeMap); a dangling parameter reference
/// resolves to null rather than a guessed value.
fn body_binding_value(state: &Snapshot, body: &BodyState) -> Value {
    let target = engine::semantic_key(&EntityRef {
        kind: EntityKind::Body,
        id: body.id.clone(),
    });
    let mut parameters = serde_json::Map::new();
    if let Some(binding) = state
        .semantic_bindings
        .iter()
        .find(|s| engine::semantic_key(&s.target) == target)
    {
        for (property, parameter_id) in &binding.parameter_bindings {
            let resolved = state
                .parameters
                .iter()
                .find(|p| p.id == *parameter_id)
                .map(|p| json!({"value":p.value,"unit":p.unit}))
                .unwrap_or(Value::Null);
            parameters.insert(
                property.clone(),
                json!({"parameter_id":parameter_id,"resolved":resolved}),
            );
        }
    }
    json!({"native_name":body.native_name,"parameter_bindings":parameters})
}

fn resource_value(state: &Snapshot, key: &str) -> Result<Value> {
    if let Some(binding) = state
        .semantic_bindings
        .iter()
        .find(|s| engine::semantic_key(&s.target) == key)
    {
        return encode(binding);
    }
    if key == "project:brief" {
        return encode(&state.brief);
    }
    if let Some(id) = key
        .strip_prefix("parameter:")
        .and_then(|rest| rest.strip_suffix(":value"))
        && let Some(parameter) = state.parameters.iter().find(|p| p.id == id)
    {
        // Include the immutable display unit so a dimensioned value is
        // unambiguous without repeating the complete import binding.
        return encode(json!({"value":parameter.value,"unit":parameter.unit}));
    }
    if let Some(id) = key
        .strip_prefix("material:")
        .and_then(|rest| rest.strip_suffix(":properties"))
        && let Some(material) = state.materials.iter().find(|m| m.id == id)
    {
        return encode(&material.properties);
    }
    if let Some(rest) = key.strip_prefix("body:")
        && let Some((id, property)) = rest.rsplit_once(':')
        && let Some(body) = state.bodies.iter().find(|b| b.id == id)
    {
        match property {
            "material" => return encode(&body.material_id),
            "label" => return encode(&body.label),
            "binding" => return encode(body_binding_value(state, body)),
            _ => {}
        }
    }
    if let Some(id) = key.strip_prefix("note:")
        && let Some(note) = state.notes.get(id)
    {
        return encode(note);
    }
    if let Some(id) = key.strip_prefix("task:")
        && let Some(task) = state.tasks.iter().find(|m| m.task.id == id)
    {
        return encode(task);
    }
    Err(Error::new(
        "UNKNOWN_RESOURCE",
        "The core has no mutable outcome contract for this resource.",
        "prepared_projection",
    )
    .related(vec![key.into()]))
}
