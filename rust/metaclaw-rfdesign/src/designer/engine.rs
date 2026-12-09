use super::types::*;
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};

pub const IMPORT_SCHEMA: &str = "metaclaw.designer-import/1";
pub const PROJECT_SCHEMA: &str = "metaclaw.designer-project/1";
pub const EXECUTOR_VERSION: u32 = 2;
pub const CURRENT_EXECUTION_VERSION: u32 = 4;
pub const MAX_EVENTS: usize = 2048;

fn fail(code: &str, message: impl Into<String>) -> Error {
    Error::new(code, message, "designer")
}
pub fn identifier(value: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 96
        || !value.as_bytes()[0].is_ascii_alphanumeric()
        || !value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    {
        return Err(fail(
            "INVALID_IDENTIFIER",
            "IDs must start with an ASCII letter/digit and contain 1..96 ASCII letters, digits, '.', '_' or '-'.",
        ));
    }
    Ok(())
}
fn text(value: &str, max: usize, allow_empty: bool) -> Result<()> {
    if value.len() > max || (!allow_empty && value.trim().is_empty()) || value.contains('\0') {
        return Err(fail(
            "INVALID_TEXT",
            format!(
                "Expected {}..{max} bytes of text without NUL.",
                usize::from(!allow_empty)
            ),
        ));
    }
    Ok(())
}
fn unique<'a>(values: impl Iterator<Item = &'a str>, what: &str) -> Result<()> {
    let mut seen = BTreeSet::new();
    for value in values {
        if !seen.insert(value) {
            return Err(fail(
                "DUPLICATE_IDENTITY",
                format!("Duplicate {what}: {value}"),
            ));
        }
    }
    Ok(())
}
fn unit(unit: &str) -> Result<(&str, f64)> {
    match unit {
        "m" => Ok(("length", 1.0)),
        "mm" => Ok(("length", 1e-3)),
        "um" => Ok(("length", 1e-6)),
        "1" => Ok(("dimensionless", 1.0)),
        _ => Err(fail(
            "UNSUPPORTED_UNIT",
            "Supported units are m, mm, um and 1.",
        )),
    }
}

/// Version4 uses discrete unit ratios instead of an intermediate SI scale.
/// Identity must preserve the supplied value, including its exact bound value.
/// Historical executors retain their original floating-point operation order.
pub(super) fn discrete_unit_conversion(value: f64, requested: &str, current: &str) -> Result<f64> {
    let (requested_dimension, _) = unit(requested)?;
    let (dimension, _) = unit(current)?;
    if requested_dimension != dimension {
        return Err(fail("UNIT_DIMENSION_MISMATCH", "Unit dimensions differ."));
    }
    Ok(match (requested, current) {
        (a, b) if a == b => value,
        ("m", "mm") | ("mm", "um") => value * 1_000.,
        ("m", "um") => value * 1_000_000.,
        ("mm", "m") | ("um", "mm") => value / 1_000.,
        ("um", "m") => value / 1_000_000.,
        _ => unreachable!("admitted equal-dimension units have a discrete ratio"),
    })
}

pub fn semantic_key(target: &EntityRef) -> String {
    format!("semantics:{}:{}", target.kind.as_str(), target.id)
}

pub fn entity_present(state: &Snapshot, target: &EntityRef) -> bool {
    match target.kind {
        EntityKind::Parameter => state.parameters.iter().any(|p| p.id == target.id),
        EntityKind::Body => state.bodies.iter().any(|b| b.id == target.id),
        EntityKind::Material => state.materials.iter().any(|m| m.id == target.id),
    }
}

pub fn semantic_term(value: &str) -> Result<String> {
    text(value, 96, true)?;
    if value.chars().any(char::is_control) {
        return Err(fail(
            "INVALID_SEMANTICS",
            "Semantic terms must be single-line text.",
        ));
    }
    Ok(value.trim().to_ascii_lowercase())
}

pub const BODY_PROPERTIES: [&str; 6] = [
    "length",
    "width",
    "thickness",
    "position_x",
    "position_y",
    "position_z",
];

fn semantics(
    state: &Snapshot,
    target: &EntityRef,
    role: &str,
    aliases: &[String],
    bindings: &BTreeMap<String, String>,
) -> Result<SemanticBinding> {
    identifier(&target.id)?;
    if !entity_present(state, target) {
        return Err(fail("UNKNOWN_ENTITY", &target.id));
    }
    if aliases.len() > 32 || bindings.len() > 6 {
        return Err(fail(
            "SEMANTICS_BOUND",
            "At most32 aliases and6 explicit body property bindings.",
        ));
    }
    let role = semantic_term(role)?;
    let mut normalized = BTreeSet::new();
    for alias in aliases {
        let alias = semantic_term(alias)?;
        if alias.is_empty() || alias == role || !normalized.insert(alias) {
            return Err(fail(
                "INVALID_SEMANTICS",
                "Aliases must be nonempty and distinct from each other and the role.",
            ));
        }
    }
    if target.kind != EntityKind::Body && !bindings.is_empty() {
        return Err(fail(
            "SEMANTICS_BINDING_KIND",
            "Only bodies admit property-to-parameter bindings.",
        ));
    }
    for (property, parameter) in bindings {
        if !BODY_PROPERTIES.contains(&property.as_str()) {
            return Err(fail("UNSUPPORTED_BODY_PROPERTY", property));
        }
        let parameter = state
            .parameters
            .iter()
            .find(|p| p.id == *parameter)
            .ok_or_else(|| fail("UNKNOWN_PARAMETER", parameter))?;
        if unit(&parameter.unit)?.0 != "length" {
            return Err(fail(
                "UNIT_DIMENSION_MISMATCH",
                "Body dimensions/positions require admitted length parameters.",
            ));
        }
    }
    Ok(SemanticBinding {
        target: target.clone(),
        role,
        aliases: normalized.into_iter().collect(),
        parameter_bindings: bindings.clone(),
    })
}
fn properties(p: &MaterialProperties) -> Result<()> {
    if !p.relative_permittivity.is_finite()
        || !(1.0..=1e6).contains(&p.relative_permittivity)
        || !p.conductivity_s_m.is_finite()
        || !(0.0..=1e10).contains(&p.conductivity_s_m)
        || !p.loss_tangent.is_finite()
        || !(0.0..=1.0).contains(&p.loss_tangent)
    {
        return Err(fail(
            "MATERIAL_PROPERTY_BOUNDS",
            "Scalar material requires 1<=relative_permittivity<=1e6, 0<=conductivity_s_m<=1e10, 0<=loss_tangent<=1.",
        ));
    }
    Ok(())
}

pub fn validate_import(g: &Import) -> Result<()> {
    if g.schema != IMPORT_SCHEMA {
        return Err(fail(
            "UNSUPPORTED_SCHEMA",
            "Import schema is not supported.",
        ));
    }
    identifier(&g.project_id)?;
    text(&g.title, 512, false)?;
    let b = &g.binding;
    for value in [
        &b.source_path,
        &b.project_name,
        &b.design_name,
        &b.native_version,
        &b.evidence_path,
        &b.baseline_facts_path,
        &b.source_revision,
    ] {
        text(value, 4096, false)?;
    }
    if b.coverage != "native_parameter_material_readback" {
        return Err(fail(
            "UNSUPPORTED_COVERAGE",
            "Import requires native parameter/material readback coverage.",
        ));
    }
    if g.parameters.len() > 512
        || g.bodies.is_empty()
        || g.bodies.len() > 2048
        || g.materials.is_empty()
        || g.materials.len() > 256
    {
        return Err(fail(
            "IMPORT_BOUND",
            "Import exceeds bounded parameter/body/material capacity or has no body/material.",
        ));
    }
    unique(g.parameters.iter().map(|x| x.id.as_str()), "parameter ID")?;
    unique(
        g.parameters.iter().map(|x| x.native_name.as_str()),
        "native parameter name",
    )?;
    unique(g.bodies.iter().map(|x| x.id.as_str()), "body ID")?;
    unique(
        g.bodies.iter().map(|x| x.native_name.as_str()),
        "native body name",
    )?;
    unique(g.materials.iter().map(|x| x.id.as_str()), "material ID")?;
    unique(
        g.materials.iter().map(|x| x.native_name.as_str()),
        "native material name",
    )?;
    for p in &g.parameters {
        identifier(&p.id)?;
        text(&p.native_name, 256, false)?;
        unit(&p.unit)?;
        if !p.value.is_finite()
            || !p.min.is_finite()
            || !p.max.is_finite()
            || p.min > p.max
            || p.value < p.min
            || p.value > p.max
        {
            return Err(fail(
                "PARAMETER_BOUNDS",
                format!(
                    "Parameter {} must have finite value and bounds with min <= value <= max.",
                    p.id
                ),
            ));
        }
    }
    for m in &g.materials {
        identifier(&m.id)?;
        text(&m.native_name, 256, false)?;
        if m.editable_scalar && m.properties.is_none() {
            return Err(fail(
                "MATERIAL_COVERAGE",
                "Editable scalar material requires observed scalar properties.",
            ));
        }
        if let Some(p) = &m.properties {
            if m.editable_scalar {
                properties(p)?;
            } else if !p.relative_permittivity.is_finite()
                || !p.conductivity_s_m.is_finite()
                || p.conductivity_s_m < 0.0
                || !p.loss_tangent.is_finite()
                || p.loss_tangent < 0.0
            {
                return Err(fail(
                    "MATERIAL_OBSERVATION",
                    "Read-only material observations must remain finite with nonnegative conductivity/loss.",
                ));
            }
        }
    }
    for body in &g.bodies {
        identifier(&body.id)?;
        text(&body.native_name, 256, false)?;
        if !g.materials.iter().any(|m| m.id == body.material_id) {
            return Err(fail("UNKNOWN_MATERIAL", &body.material_id));
        }
    }
    Ok(())
}

fn origin(o: &Origin) -> Result<()> {
    text(&o.instruction, 8192, false)?;
    text(&o.source_ref, 2048, false)
}
fn parameter_key(id: &str) -> String {
    format!("parameter:{id}:value")
}
fn material_key(id: &str) -> String {
    format!("material:{id}:properties")
}
fn body_key(id: &str, field: &str) -> String {
    format!("body:{id}:{field}")
}
fn task_key(id: &str) -> String {
    format!("task:{id}")
}

pub fn initial(g: &Import) -> Snapshot {
    let mut versions = BTreeMap::new();
    for key in ["project:binding", "project:brief"] {
        versions.insert(key.into(), None);
    }
    for p in &g.parameters {
        versions.insert(parameter_key(&p.id), None);
        versions.insert(format!("parameter:{}:binding", p.id), None);
    }
    for m in &g.materials {
        versions.insert(material_key(&m.id), None);
        versions.insert(format!("material:{}:binding", m.id), None);
    }
    for b in &g.bodies {
        for field in ["material", "label", "binding"] {
            versions.insert(body_key(&b.id, field), None);
        }
    }
    Snapshot {
        schema: "metaclaw.designer-snapshot/1".into(),
        project_id: g.project_id.clone(),
        revision: 0,
        physical_revision: 0,
        title: g.title.clone(),
        binding: g.binding.clone(),
        parameters: g.parameters.clone(),
        materials: g.materials.clone(),
        bodies: g
            .bodies
            .iter()
            .map(|b| BodyState {
                id: b.id.clone(),
                native_name: b.native_name.clone(),
                material_id: b.material_id.clone(),
                label: b.native_name.clone(),
            })
            .collect(),
        brief: String::new(),
        notes: BTreeMap::new(),
        tasks: vec![],
        resource_versions: versions,
        semantic_bindings: vec![],
    }
}

pub fn resource_present(state: &Snapshot, key: &str) -> bool {
    if key.starts_with("semantics:") {
        return state
            .semantic_bindings
            .iter()
            .any(|s| semantic_key(&s.target) == key);
    }
    if let Some(id) = key.strip_prefix("note:") {
        return state.notes.contains_key(id);
    }
    if let Some(id) = key.strip_prefix("task:") {
        return state.tasks.iter().any(|m| m.task.id == id);
    }
    state.resource_versions.contains_key(key)
}

fn read(state: &Snapshot, effects: &mut Effects, key: &str) -> Result<()> {
    // A semantic tombstone is an admitted negative decision fact. It is absent
    // from the outcome value, but undoing its producer may restore an alias.
    let negative_semantics =
        key.starts_with("semantics:") && state.resource_versions.contains_key(key);
    if !resource_present(state, key) && !negative_semantics {
        return Err(fail(
            "UNKNOWN_RESOURCE",
            format!("Resource is absent or was removed: {key}"),
        ));
    }
    let version = state
        .resource_versions
        .get(key)
        .ok_or_else(|| fail("UNKNOWN_RESOURCE", key))?;
    effects.reads.insert(key.into(), version.clone());
    Ok(())
}
fn write(state: &Snapshot, effects: &mut Effects, key: &str) -> Result<()> {
    if effects.writes.iter().any(|k| k == key) {
        return Err(fail(
            "DUPLICATE_WRITE",
            format!("One transaction cannot write {key} twice."),
        ));
    }
    effects.previous_writers.insert(
        key.into(),
        state.resource_versions.get(key).cloned().flatten(),
    );
    effects.writes.push(key.into());
    Ok(())
}
fn task_valid(t: &Task, state: &Snapshot) -> Result<()> {
    identifier(&t.id)?;
    text(&t.title, 512, false)?;
    text(&t.goal, 4096, false)?;
    text(&t.next_action, 4096, true)?;
    if t.acceptance.is_empty()
        || t.acceptance.len() > 32
        || t.depends_on.len() > 128
        || t.evidence.len() > 32
    {
        return Err(fail(
            "TASK_BOUND",
            "Task requires 1..32 acceptance predicates and bounded dependencies/evidence.",
        ));
    }
    for v in &t.acceptance {
        text(v, 2048, false)?;
    }
    for v in &t.evidence {
        text(v, 4096, false)?;
    }
    unique(t.depends_on.iter().map(String::as_str), "task dependency")?;
    for key in &t.depends_on {
        if key == &task_key(&t.id) || !resource_present(state, key) {
            return Err(fail("INVALID_TASK_DEPENDENCY", key));
        }
    }
    if t.goal_achieved
        && (!t.execution_completed || t.status != TaskStatus::Completed || t.evidence.is_empty())
    {
        return Err(fail(
            "TASK_COMPLETION_EVIDENCE",
            "Achieved goal requires completed execution, completed status and evidence references; it remains a declared assessment.",
        ));
    }
    Ok(())
}

fn refresh_tasks(state: &mut Snapshot, event: &str) -> Vec<String> {
    let mut invalidated = BTreeSet::new();
    loop {
        let mut changed_any = false;
        for memory in &mut state.tasks {
            let changed = memory
                .dependency_versions
                .iter()
                .any(|(key, v)| state.resource_versions.get(key) != Some(v));
            if changed
                && (memory.task.status != TaskStatus::NeedsReview
                    || memory.invalidated_by.is_empty())
            {
                memory.task.status = TaskStatus::NeedsReview;
                memory.task.goal_achieved = false;
                if !memory.invalidated_by.iter().any(|id| id == event) {
                    memory.invalidated_by.push(event.into());
                }
                state
                    .resource_versions
                    .insert(task_key(&memory.task.id), Some(event.into()));
                invalidated.insert(memory.task.id.clone());
                changed_any = true;
            }
        }
        if !changed_any {
            break;
        }
    }
    invalidated.into_iter().collect()
}

fn validate_task_graph(state: &Snapshot) -> Result<()> {
    let mut remaining: BTreeSet<_> = state.tasks.iter().map(|m| m.task.id.as_str()).collect();
    while !remaining.is_empty() {
        let ready: Vec<_> = state
            .tasks
            .iter()
            .filter(|m| {
                remaining.contains(m.task.id.as_str())
                    && !m.task.depends_on.iter().any(|key| {
                        key.strip_prefix("task:")
                            .is_some_and(|id| remaining.contains(id))
                    })
            })
            .map(|m| m.task.id.as_str())
            .collect();
        if ready.is_empty() {
            return Err(fail(
                "TASK_DEPENDENCY_CYCLE",
                "Task dependencies must form an acyclic graph.",
            ));
        }
        for id in ready {
            remaining.remove(id);
        }
    }
    Ok(())
}

pub fn event_execution_version(version: Option<u32>) -> Result<u32> {
    match version.unwrap_or(2) {
        version @ (2 | 3 | CURRENT_EXECUTION_VERSION) => Ok(version),
        _ => Err(fail(
            "UNSUPPORTED_EXECUTOR",
            "Unsupported transaction execution policy.",
        )),
    }
}

pub fn apply(state: &Snapshot, request: &Transaction) -> Result<(Snapshot, Effects)> {
    apply_versioned(state, request, CURRENT_EXECUTION_VERSION)
}

pub fn apply_versioned(
    state: &Snapshot,
    request: &Transaction,
    version: u32,
) -> Result<(Snapshot, Effects)> {
    // Policy3's stricter semantics stay pinned when a later arithmetic policy
    // becomes current. Do not infer historical behavior from the current tag.
    let strict = event_execution_version(Some(version))? >= 3;
    identifier(&request.event_id)?;
    origin(&request.origin)?;
    if request.expected_revision != state.revision {
        return Err(fail(
            "REVISION_CONFLICT",
            format!(
                "Expected {}, current {}.",
                request.expected_revision, state.revision
            ),
        ));
    }
    if request.operations.is_empty()
        || request.operations.len() > 64
        || request.decision_reads.len() > 256
    {
        return Err(fail(
            "TRANSACTION_BOUND",
            "Expected 1..64 operations and at most 256 decision reads.",
        ));
    }
    unique(
        request.decision_reads.iter().map(String::as_str),
        "decision read",
    )?;
    let mut next = state.clone();
    let mut effects = Effects {
        reads: BTreeMap::new(),
        writes: vec![],
        previous_writers: BTreeMap::new(),
        dependencies: vec![],
        physical: false,
        invalidated_tasks: vec![],
    };
    // An untrusted model cannot claim independence by omitting context reads.
    // This first executor conservatively binds agent decisions to all current
    // source/memory facts. Narrower audited context bindings are a later format.
    if request.origin.kind == OriginKind::Agent {
        // Retained absent-note versions bind negative facts as well as present values.
        effects.reads.extend(state.resource_versions.clone());
    }
    for key in &request.decision_reads {
        read(state, &mut effects, key)?;
    }
    let mut material_property_writes = BTreeSet::new();
    let mut parameter_writes = BTreeSet::new();
    let mut assignment_writes = BTreeSet::new();
    let mut semantic_writes = BTreeSet::new();
    for op in &request.operations {
        match op {
            Operation::SetSemantics {
                target,
                role,
                aliases,
                parameter_bindings,
            } => {
                if strict && !semantic_writes.insert(semantic_key(target)) {
                    return Err(fail(
                        "DUPLICATE_WRITE",
                        "Semantic metadata may only be set once per target per transaction.",
                    ));
                }
                if request.origin.kind != OriginKind::User {
                    return Err(fail(
                        "SEMANTICS_AUTHORITY",
                        "Only an explicit user/operator transaction can set semantic bindings.",
                    ));
                }
                let binding = semantics(&next, target, role, aliases, parameter_bindings)?;
                read(
                    state,
                    &mut effects,
                    &format!("{}:{}:binding", target.kind.as_str(), target.id),
                )?;
                for id in parameter_bindings.values() {
                    read(state, &mut effects, &format!("parameter:{id}:binding"))?;
                }
                let key = semantic_key(target);
                // Retained absent versions remain causal negative facts, just like notes.
                if let Some(version) = state.resource_versions.get(&key) {
                    effects.reads.insert(key.clone(), version.clone());
                }
                let empty = binding.role.is_empty()
                    && binding.aliases.is_empty()
                    && binding.parameter_bindings.is_empty();
                let prior = state.semantic_bindings.iter().find(|s| s.target == *target);
                if (empty && prior.is_none()) || prior == Some(&binding) {
                    continue;
                }
                write(state, &mut effects, &key)?;
                next.semantic_bindings.retain(|s| s.target != *target);
                if !empty {
                    next.semantic_bindings.push(binding);
                }
                next.semantic_bindings
                    .sort_by(|a, b| a.target.cmp(&b.target));
            }
            Operation::SetParameter {
                parameter_id,
                value,
                unit: requested_unit,
            } => {
                if !parameter_writes.insert(parameter_id.clone()) {
                    return Err(fail(
                        "DUPLICATE_WRITE",
                        "A parameter may only be set once per transaction.",
                    ));
                }
                let p = next
                    .parameters
                    .iter_mut()
                    .find(|p| p.id == *parameter_id)
                    .ok_or_else(|| fail("UNKNOWN_PARAMETER", parameter_id))?;
                let (dimension, scale) = unit(&p.unit)?;
                let (requested_dimension, requested_scale) = unit(requested_unit)?;
                if dimension != requested_dimension {
                    return Err(fail("UNIT_DIMENSION_MISMATCH", parameter_id));
                }
                let converted = if version >= 4 {
                    discrete_unit_conversion(*value, requested_unit, &p.unit)?
                } else {
                    value * requested_scale / scale
                };
                if !value.is_finite()
                    || !converted.is_finite()
                    || converted < p.min
                    || converted > p.max
                {
                    return Err(fail("PARAMETER_BOUNDS", parameter_id));
                }
                if p.value == converted {
                    // A redundant assertion is causally dependent on the value
                    // it observed. Without this read, undo could replay it as a
                    // new write and silently restore the value being undone.
                    read(state, &mut effects, &parameter_key(parameter_id))?;
                    continue;
                }
                read(
                    state,
                    &mut effects,
                    &format!("parameter:{parameter_id}:binding"),
                )?;
                write(state, &mut effects, &parameter_key(parameter_id))?;
                effects.physical |= p.value != converted;
                p.value = converted;
            }
            Operation::AssignMaterial {
                body_id,
                material_id,
            } => {
                if !assignment_writes.insert(body_id.clone()) {
                    return Err(fail(
                        "DUPLICATE_WRITE",
                        "A body material may only be assigned once per transaction.",
                    ));
                }
                if !next.materials.iter().any(|m| m.id == *material_id) {
                    return Err(fail("UNKNOWN_MATERIAL", material_id));
                }
                read(state, &mut effects, &body_key(body_id, "binding"))?;
                read(state, &mut effects, &material_key(material_id))?;
                let b = next
                    .bodies
                    .iter_mut()
                    .find(|b| b.id == *body_id)
                    .ok_or_else(|| fail("UNKNOWN_BODY", body_id))?;
                if b.material_id == *material_id {
                    read(state, &mut effects, &body_key(body_id, "material"))?;
                    continue;
                }
                write(state, &mut effects, &body_key(body_id, "material"))?;
                effects.physical |= b.material_id != *material_id;
                b.material_id = material_id.clone();
            }
            Operation::SetMaterialProperty {
                material_id,
                property,
                value,
            } => {
                if !material_property_writes.insert(format!("{material_id}:{property:?}")) {
                    return Err(fail(
                        "DUPLICATE_WRITE",
                        "A material property may only be set once per transaction.",
                    ));
                }
                let m = next
                    .materials
                    .iter_mut()
                    .find(|m| m.id == *material_id)
                    .ok_or_else(|| fail("UNKNOWN_MATERIAL", material_id))?;
                if !m.editable_scalar {
                    return Err(fail(
                        "MATERIAL_READ_ONLY",
                        "Only imported simple scalar material coverage admits property edits.",
                    ));
                }
                let props = m
                    .properties
                    .as_mut()
                    .ok_or_else(|| fail("MATERIAL_COVERAGE", material_id))?;
                let slot = match property {
                    MaterialProperty::RelativePermittivity => &mut props.relative_permittivity,
                    MaterialProperty::ConductivitySM => &mut props.conductivity_s_m,
                    MaterialProperty::LossTangent => &mut props.loss_tangent,
                };
                if *slot == *value {
                    read(state, &mut effects, &material_key(material_id))?;
                    continue;
                }
                effects.physical |= *slot != *value;
                *slot = *value;
                properties(props)?;
                read(
                    state,
                    &mut effects,
                    &format!("material:{material_id}:binding"),
                )?;
                if !effects.writes.contains(&material_key(material_id)) {
                    write(state, &mut effects, &material_key(material_id))?;
                }
            }
            Operation::SetLabel { body_id, label } => {
                text(label, 512, false)?;
                read(state, &mut effects, &body_key(body_id, "binding"))?;
                write(state, &mut effects, &body_key(body_id, "label"))?;
                let b = next
                    .bodies
                    .iter_mut()
                    .find(|b| b.id == *body_id)
                    .ok_or_else(|| fail("UNKNOWN_BODY", body_id))?;
                b.label = label.clone();
            }
            Operation::SetNote {
                note_id,
                text: value,
            } => {
                identifier(note_id)?;
                text(value, 8192, true)?;
                if !next.notes.contains_key(note_id) && next.notes.len() >= 256 {
                    return Err(fail(
                        "NOTE_BOUND",
                        "At most 256 project notes are admitted.",
                    ));
                }
                write(state, &mut effects, &format!("note:{note_id}"))?;
                next.notes.insert(note_id.clone(), value.clone());
            }
            Operation::SetBrief { text: value } => {
                text(value, 16384, true)?;
                write(state, &mut effects, "project:brief")?;
                next.brief = value.clone();
            }
            Operation::PutTask { task } => {
                task_valid(task, state)?;
                if !next.tasks.iter().any(|m| m.task.id == task.id) && next.tasks.len() >= 256 {
                    return Err(fail(
                        "TASK_BOUND",
                        "At most 256 project tasks are admitted.",
                    ));
                }
                write(state, &mut effects, &task_key(&task.id))?;
                let memory = TaskMemory {
                    task: task.clone(),
                    dependency_versions: task
                        .depends_on
                        .iter()
                        .map(|key| (key.clone(), state.resource_versions[key].clone()))
                        .collect(),
                    invalidated_by: vec![],
                };
                next.tasks.retain(|m| m.task.id != task.id);
                next.tasks.push(memory);
            }
        }
    }
    if strict {
        declared_body_effects(state, &next, &mut effects)?;
    }
    effects.writes.sort();
    next.revision += 1;
    if effects.physical {
        next.physical_revision += 1;
    }
    for key in &effects.writes {
        next.resource_versions
            .insert(key.clone(), Some(request.event_id.clone()));
    }
    effects.invalidated_tasks = refresh_tasks(&mut next, &request.event_id);
    // A task explicitly captured in this atomic request describes its accepted
    // post-state, including parameters/materials changed by the same request.
    // Agent decision provenance still reads the predecessor conservatively.
    for operation in &request.operations {
        if let Operation::PutTask { task } = operation {
            for key in &task.depends_on {
                if next.resource_versions[key].as_deref() != Some(request.event_id.as_str()) {
                    read(&next, &mut effects, key)?;
                }
            }
            let memory = next
                .tasks
                .iter_mut()
                .find(|m| m.task.id == task.id)
                .ok_or_else(|| {
                    fail(
                        "TASK_STATE",
                        "Accepted task is missing from the transaction state.",
                    )
                })?;
            memory.task = task.clone();
            memory.dependency_versions = task
                .depends_on
                .iter()
                .map(|key| (key.clone(), next.resource_versions[key].clone()))
                .collect();
            memory.invalidated_by.clear();
        }
    }
    effects.invalidated_tasks.retain(|id| {
        next.tasks.iter().any(|m| {
            m.task.id == *id
                && m.task.status == TaskStatus::NeedsReview
                && m.invalidated_by
                    .iter()
                    .any(|cause| cause == &request.event_id)
        })
    });
    effects.dependencies = effects
        .reads
        .values()
        .filter_map(Clone::clone)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    validate_task_graph(&next)?;
    next.tasks.sort_by(|a, b| a.task.id.cmp(&b.task.id));
    Ok((next, effects))
}

/// v3 versions these existing keys as effective dependent body state. A touch
/// does not claim the immutable CAD identity or material assignment ID changed.
/// Only declared semantic mappings and actual material assignments contribute.
fn declared_body_effects(state: &Snapshot, next: &Snapshot, effects: &mut Effects) -> Result<()> {
    let changed_parameters: BTreeSet<_> = state
        .parameters
        .iter()
        .filter(|p| effects.writes.contains(&parameter_key(&p.id)))
        .map(|p| p.id.as_str())
        .collect();
    let changed_materials: BTreeSet<_> = state
        .materials
        .iter()
        .filter(|m| effects.writes.contains(&material_key(&m.id)))
        .map(|m| m.id.as_str())
        .collect();
    let mut touch = BTreeSet::new();
    if !changed_parameters.is_empty() {
        // Preserve negative declared-usage facts when earlier metadata is undone.
        for key in state
            .resource_versions
            .keys()
            .filter(|k| k.starts_with("semantics:"))
        {
            read(state, effects, key)?;
        }
        for binding in &next.semantic_bindings {
            if binding.target.kind == EntityKind::Body
                && binding
                    .parameter_bindings
                    .values()
                    .any(|id| changed_parameters.contains(id.as_str()))
            {
                touch.insert(body_key(&binding.target.id, "binding"));
            }
        }
    }
    if !changed_materials.is_empty() {
        for body in &next.bodies {
            if changed_materials.contains(body.material_id.as_str()) {
                touch.insert(body_key(&body.id, "material"));
            }
        }
    }
    for key in touch {
        read(state, effects, &key)?;
        if !effects.writes.contains(&key) {
            write(state, effects, &key)?;
        }
    }
    Ok(())
}

fn removed(events: &[Event]) -> BTreeSet<String> {
    events
        .iter()
        .filter_map(|event| {
            if let Event::Undo { request, .. } = event {
                Some(&request.preview.removed_event_ids)
            } else {
                None
            }
        })
        .flatten()
        .cloned()
        .collect()
}

/// A task's current producer may be an implicit invalidation rather than its
/// definition. Reading that task still requires the explicit definition to
/// exist. Derive this second dependency from the typed journal so retained
/// transaction effects remain stable while selective undo closes both kinds
/// of provenance. A compensation that retains a task owns its new definition.
fn task_definition_dependencies(
    events: &[Event],
    disabled: &BTreeSet<String>,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut definitions = BTreeMap::<String, String>::new();
    let mut dependencies = BTreeMap::new();
    for event in events {
        let mut reads = BTreeSet::new();
        match event {
            Event::Transaction {
                request, effects, ..
            } if !disabled.contains(&request.event_id) => {
                reads.extend(effects.reads.keys().map(String::as_str));
                for operation in &request.operations {
                    if let Operation::PutTask { task } = operation {
                        // Atomic post-state capture may omit an effects read
                        // when the task was invalidated in this same request.
                        reads.extend(task.depends_on.iter().map(String::as_str));
                    }
                }
                dependencies.insert(
                    request.event_id.clone(),
                    reads
                        .iter()
                        .filter_map(|key| key.strip_prefix("task:"))
                        .filter_map(|id| definitions.get(id).cloned())
                        .collect(),
                );
                for operation in &request.operations {
                    if let Operation::PutTask { task } = operation {
                        definitions.insert(task.id.clone(), request.event_id.clone());
                    }
                }
            }
            Event::Undo {
                request,
                retained_tasks,
                decision_reads,
                ..
            } => {
                dependencies.insert(
                    request.event_id.clone(),
                    decision_reads
                        .keys()
                        .filter_map(|key| key.strip_prefix("task:"))
                        .filter_map(|id| definitions.get(id).cloned())
                        .collect(),
                );
                for memory in retained_tasks {
                    definitions.insert(memory.task.id.clone(), request.event_id.clone());
                }
            }
            _ => {}
        }
    }
    dependencies
}

pub fn undo_plan(project: &Project, state: &Snapshot, query: &UndoQuery) -> Result<UndoPlan> {
    if query.expected_revision != state.revision {
        return Err(fail(
            "REVISION_CONFLICT",
            "Undo preview requires the current revision.",
        ));
    }
    let disabled = removed(&project.events);
    let target = project
        .events
        .iter()
        .find(|e| e.id() == query.target_event_id)
        .ok_or_else(|| fail("UNKNOWN_EVENT", &query.target_event_id))?;
    if !matches!(target, Event::Transaction { .. }) || disabled.contains(&query.target_event_id) {
        return Err(fail(
            "UNDO_UNSUPPORTED",
            "Undo of compensation or already reverted events is unsupported.",
        ));
    }
    let task_dependencies = task_definition_dependencies(&project.events, &disabled);
    let mut closure = BTreeSet::from([query.target_event_id.clone()]);
    for event in &project.events {
        if let Event::Transaction {
            request, effects, ..
        } = event
            && !disabled.contains(&request.event_id)
            && (effects.dependencies.iter().any(|id| closure.contains(id))
                || task_dependencies
                    .get(&request.event_id)
                    .is_some_and(|ids| ids.iter().any(|id| closure.contains(id))))
        {
            closure.insert(request.event_id.clone());
        }
    }
    for event in &project.events {
        if let Event::Undo {
            request,
            dependencies,
            ..
        } = event
            && (dependencies.iter().any(|id| closure.contains(id))
                || task_dependencies
                    .get(&request.event_id)
                    .is_some_and(|ids| ids.iter().any(|id| closure.contains(id))))
        {
            return Err(fail(
                "COMPENSATION_DEPENDENCY",
                format!(
                    "Accepted agent compensation {} used the requested event's context; reviewed compensation rebasing is required.",
                    request.event_id
                ),
            ));
        }
    }
    let mut affected = BTreeSet::new();
    for event in &project.events {
        if let Event::Transaction {
            request, effects, ..
        } = event
            && closure.contains(&request.event_id)
        {
            affected.extend(effects.writes.iter().cloned());
            affected.extend(effects.invalidated_tasks.iter().map(|id| task_key(id)));
        }
    }
    for prior in &project.events {
        if let Event::Undo {
            revision: undo_revision,
            request: undo_request,
            ..
        } = prior
        {
            let crosses_compensation = project.events.iter().any(|event| {
                if let Event::Transaction {
                    revision,
                    request,
                    effects,
                    ..
                } = event
                {
                    *revision < *undo_revision
                        && closure.contains(&request.event_id)
                        && effects
                            .writes
                            .iter()
                            .any(|key| undo_request.preview.affected_resources.contains(key))
                } else {
                    false
                }
            });
            if crosses_compensation {
                return Err(fail(
                    "COMPENSATION_OVERLAP",
                    "Undo would rewrite the predecessor of an accepted compensation; reviewed rebasing is required.",
                ));
            }
        }
    }
    let mut conflicts = BTreeSet::new();
    let mut encountered = BTreeSet::new();
    for event in &project.events {
        if let Event::Transaction {
            request, effects, ..
        } = event
        {
            if disabled.contains(&request.event_id) {
                continue;
            }
            if closure.contains(&request.event_id) {
                encountered.extend(effects.writes.iter().cloned());
                encountered.extend(effects.invalidated_tasks.iter().map(|id| task_key(id)));
            } else {
                for key in &effects.writes {
                    if encountered.contains(key) {
                        conflicts.insert(format!("{}:{key}", request.event_id));
                    }
                }
            }
        }
    }
    let mut invalidated: BTreeSet<_> = state
        .tasks
        .iter()
        .filter(|m| {
            m.task.depends_on.iter().any(|r| affected.contains(r))
                || affected.contains(&task_key(&m.task.id))
        })
        .map(|m| m.task.id.clone())
        .collect();
    loop {
        let prior_count = invalidated.len();
        let downstream: Vec<_> = state
            .tasks
            .iter()
            .filter(|m| {
                m.task.depends_on.iter().any(|r| {
                    r.strip_prefix("task:")
                        .is_some_and(|id| invalidated.contains(id))
                })
            })
            .map(|m| m.task.id.clone())
            .collect();
        invalidated.extend(downstream);
        if invalidated.len() == prior_count {
            break;
        }
    }
    affected.extend(invalidated.iter().map(|id| task_key(id)));
    Ok(UndoPlan {
        schema: "metaclaw.designer-undo-plan/1".into(),
        project_id: project.genesis.project_id.clone(),
        expected_revision: state.revision,
        target_event_id: query.target_event_id.clone(),
        removed_event_ids: project
            .events
            .iter()
            .filter(|e| closure.contains(e.id()))
            .map(|e| e.id().into())
            .collect(),
        affected_resources: affected.into_iter().collect(),
        invalidated_task_ids: invalidated.into_iter().collect(),
        conflicts: conflicts.into_iter().collect(),
    })
}

fn rebuild(project: &Project) -> Result<Snapshot> {
    let disabled = removed(&project.events);
    let mut state = initial(&project.genesis);
    for event in &project.events {
        match event {
            Event::Transaction {
                request,
                execution_version,
                ..
            } if !disabled.contains(&request.event_id) => {
                let mut replayed = request.clone();
                replayed.expected_revision = state.revision;
                state = apply_versioned(
                    &state,
                    &replayed,
                    event_execution_version(*execution_version)?,
                )?
                .0;
            }
            Event::Undo {
                request,
                retained_tasks,
                ..
            } => {
                for key in &request.preview.affected_resources {
                    state
                        .resource_versions
                        .insert(key.clone(), Some(request.event_id.clone()));
                }
                for memory in retained_tasks {
                    state.tasks.retain(|m| m.task.id != memory.task.id);
                    state.tasks.push(memory.clone());
                    state
                        .resource_versions
                        .insert(task_key(&memory.task.id), Some(request.event_id.clone()));
                }
                refresh_tasks(&mut state, &request.event_id);
            }
            _ => {}
        }
    }
    state.tasks.sort_by(|a, b| a.task.id.cmp(&b.task.id));
    Ok(state)
}

pub fn apply_undo(
    project: &Project,
    state: &Snapshot,
    request: &Undo,
) -> Result<(Snapshot, Event)> {
    identifier(&request.event_id)?;
    origin(&request.origin)?;
    let plan = undo_plan(
        project,
        state,
        &UndoQuery {
            expected_revision: request.expected_revision,
            target_event_id: request.target_event_id.clone(),
        },
    )?;
    if plan != request.preview {
        return Err(fail(
            "UNDO_PREVIEW_MISMATCH",
            "Undo must commit the exact current preview.",
        ));
    }
    if !plan.conflicts.is_empty() {
        return Err(fail(
            "UNDO_WRITE_CONFLICT",
            "Later independent writes overlap the requested undo; no changes were committed.",
        )
        .related(plan.conflicts));
    }
    let retained_tasks: Vec<_> = state
        .tasks
        .iter()
        .filter(|m| plan.invalidated_task_ids.contains(&m.task.id))
        .map(|m| {
            let mut x = m.clone();
            x.task.status = TaskStatus::NeedsReview;
            x.task.goal_achieved = false;
            x.invalidated_by.push(request.event_id.clone());
            x
        })
        .collect();
    let event = Event::Undo {
        revision: state.revision + 1,
        request: request.clone(),
        retained_tasks,
        decision_reads: if request.origin.kind == OriginKind::Agent {
            state.resource_versions.clone()
        } else {
            BTreeMap::new()
        },
        dependencies: if request.origin.kind == OriginKind::Agent {
            state
                .resource_versions
                .values()
                .filter_map(Clone::clone)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        } else {
            vec![]
        },
    };
    let mut p = project.clone();
    p.events.push(event.clone());
    let mut next = rebuild(&p)?;
    next.revision = state.revision + 1;
    next.physical_revision = state.physical_revision
        + u64::from(plan.affected_resources.iter().any(|r| {
            r.starts_with("parameter:")
                || r.starts_with("material:")
                || (r.starts_with("body:") && r.ends_with(":material"))
        }));
    refresh_tasks(&mut next, &request.event_id);
    Ok((next, event))
}

pub fn replay(project: &Project) -> Result<Snapshot> {
    validate_import(&project.genesis)?;
    if project.schema != PROJECT_SCHEMA
        || ![1, EXECUTOR_VERSION].contains(&project.executor_version)
    {
        return Err(fail(
            "UNSUPPORTED_EXECUTOR",
            "Project schema/executor version is not supported; no automatic migration is allowed.",
        ));
    }
    if project.events.len() > MAX_EVENTS {
        return Err(fail(
            "EVENT_BOUND",
            "Project exceeds the current 2048 event capacity.",
        ));
    }
    unique(project.events.iter().map(Event::id), "event ID")?;
    let mut state = initial(&project.genesis);
    let mut prefix = Project {
        events: vec![],
        ..project.clone()
    };
    for event in &project.events {
        if project.executor_version == 1
            && matches!(
                event,
                Event::Transaction {
                    execution_version: Some(_),
                    ..
                }
            )
        {
            return Err(fail(
                "LEGACY_EXECUTOR_INCOMPATIBLE",
                "Executor1 did not admit versioned event policies.",
            ));
        }
        if project.executor_version == 1
            && matches!(event, Event::Transaction { request, .. }
            if request.operations.iter().any(|op| matches!(op, Operation::SetSemantics { .. })))
        {
            return Err(fail(
                "LEGACY_EXECUTOR_INCOMPATIBLE",
                "Executor1 did not admit semantic metadata operations.",
            ));
        }
        identifier(event.id())?;
        let (revision, expected_revision) = match event {
            Event::Transaction {
                revision, request, ..
            } => (*revision, request.expected_revision),
            Event::Undo {
                revision, request, ..
            } => (*revision, request.expected_revision),
        };
        // Sequence corruption is not an executor compatibility difference.
        // Check it before classifying semantic execution errors for legacy data.
        if revision != state.revision + 1 || expected_revision != state.revision {
            return Err(fail(
                "JOURNAL_REPLAY_MISMATCH",
                "Retained event/request revision does not match the contiguous journal sequence.",
            )
            .related(vec![event.id().into()]));
        }
        match event {
            Event::Transaction {
                revision,
                request,
                effects,
                execution_version,
            } => {
                let (next, actual) = apply_versioned(
                    &state,
                    request,
                    event_execution_version(*execution_version)?,
                )
                .map_err(|error| {
                    classify_replay_error(project.executor_version, event.id(), error)
                })?;
                if *revision != next.revision || actual != *effects {
                    return Err(fail(
                        if project.executor_version == 1 {
                            "LEGACY_EXECUTOR_INCOMPATIBLE"
                        } else {
                            "JOURNAL_REPLAY_MISMATCH"
                        },
                        format!(
                            "Event {} metadata differs from deterministic execution.",
                            request.event_id
                        ),
                    ));
                }
                state = next;
            }
            Event::Undo { .. } => {
                let Event::Undo { request, .. } = event else {
                    unreachable!()
                };
                let (next, actual) = apply_undo(&prefix, &state, request).map_err(|error| {
                    classify_replay_error(project.executor_version, event.id(), error)
                })?;
                if actual != *event {
                    return Err(fail(
                        if project.executor_version == 1 {
                            "LEGACY_EXECUTOR_INCOMPATIBLE"
                        } else {
                            "JOURNAL_REPLAY_MISMATCH"
                        },
                        "Compensation differs from deterministic execution.",
                    ));
                }
                state = next;
            }
        }
        prefix.events.push(event.clone());
    }
    Ok(state)
}

fn classify_replay_error(executor_version: u32, event_id: &str, error: Error) -> Error {
    if executor_version != 1 {
        return error;
    }
    Error::new(
        "LEGACY_EXECUTOR_INCOMPATIBLE",
        format!("Retained executor1 event {event_id} cannot execute under the current strict semantics: {}: {}", error.code, error.message),
        error.field_path,
    ).related(std::iter::once(event_id.to_owned()).chain(error.related_ids).collect())
}

pub fn check_append(project: &Project, event_id: &str) -> Result<()> {
    if project.events.len() >= MAX_EVENTS {
        return Err(fail(
            "EVENT_BOUND",
            "Project event capacity is exhausted; migration is required.",
        ));
    }
    identifier(event_id)
}

pub fn require_editable(project: &Project) -> Result<()> {
    if project.executor_version != EXECUTOR_VERSION {
        return Err(fail(
            "LEGACY_EXECUTOR_READ_ONLY",
            "Compatible executor1 journals are retained for read/replay only. Further edits require an explicit new native import using executor2; no automatic migration is allowed.",
        ));
    }
    Ok(())
}
