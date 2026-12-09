//! Selection-aware, deterministic intent compilation. No code execution or native I/O.
//! Resolved operations still require the current transaction owner's CAS preview/commit.
use super::{engine, types::*};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub const CURRENT_COMPILER_VERSION: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImpactBasis {
    SharedMaterialAssignment,
    ExplicitParameterBinding,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclaredImpact {
    pub body: EntityRef,
    pub property: String,
    pub basis: ImpactBasis,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Intent {
    pub schema: String,
    pub expected_revision: u64,
    pub operations: Vec<IntentOperation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Target {
    Exact {
        entity: EntityRef,
    },
    Selected {
        entity_kind: EntityKind,
    },
    Semantic {
        entity_kind: EntityKind,
        name: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumericMode {
    Set,
    Add,
    Percent,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum IntentOperation {
    SetNumeric {
        target: Target,
        #[serde(default)]
        property: Option<String>,
        mode: NumericMode,
        value: f64,
        unit: String,
    },
    AssignMaterial {
        target: Target,
        material: Target,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompilationStatus {
    Ready,
    Clarification,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedChange {
    pub target: EntityRef,
    pub property: String,
    pub before: Value,
    pub after: Value,
    pub description: String,
    pub reads: Vec<String>,
    pub affected_resources: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub impacts: Vec<DeclaredImpact>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clarification {
    pub operation_index: usize,
    pub code: String,
    pub message: String,
    pub candidates: Vec<EntityRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Compilation {
    pub schema: String,
    pub project_id: String,
    pub expected_revision: u64,
    pub status: CompilationStatus,
    pub operations: Vec<Operation>,
    pub resolved: Vec<ResolvedChange>,
    pub decision_reads: Vec<String>,
    pub affected_resources: Vec<String>,
    pub clarifications: Vec<Clarification>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiler_version: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub impact_scope: Option<String>,
}

fn fail(code: &str, message: impl Into<String>) -> Error {
    Error::new(code, message, "intent")
}

pub fn validate_selection(snapshot: &Snapshot, selection: &[EntityRef]) -> Result<()> {
    if selection.len() > 64 {
        return Err(fail("SELECTION_BOUND", "At most64 selected entities."));
    }
    let mut seen = BTreeSet::new();
    for entity in selection {
        engine::identifier(&entity.id)?;
        if !engine::entity_present(snapshot, entity) {
            return Err(fail("UNKNOWN_ENTITY", &entity.id));
        }
        if !seen.insert(entity) {
            return Err(fail("DUPLICATE_SELECTION", &entity.id));
        }
    }
    Ok(())
}

fn resolve(
    snapshot: &Snapshot,
    target: &Target,
    selection: &[EntityRef],
    index: usize,
    reads: &mut BTreeSet<String>,
    issues: &mut Vec<Clarification>,
) -> Result<Option<EntityRef>> {
    let mut candidates = match target {
        Target::Exact { entity } => {
            engine::identifier(&entity.id)?;
            if engine::entity_present(snapshot, entity) {
                vec![entity.clone()]
            } else {
                vec![]
            }
        }
        Target::Selected { entity_kind } => selection
            .iter()
            .filter(|e| e.kind == *entity_kind)
            .cloned()
            .collect(),
        Target::Semantic { entity_kind, name } => {
            let term = engine::semantic_term(name)?;
            if term.is_empty() {
                return Err(fail(
                    "INVALID_SEMANTICS",
                    "Semantic target must name a role or alias.",
                ));
            }
            // Include retained negative semantic facts as well as current rows.
            // No global writer: independent metadata edits remain selectively undoable.
            reads.extend(
                snapshot
                    .resource_versions
                    .keys()
                    .filter(|key| key.starts_with("semantics:"))
                    .cloned(),
            );
            snapshot
                .semantic_bindings
                .iter()
                .filter(|s| {
                    s.target.kind == *entity_kind && (s.role == term || s.aliases.contains(&term))
                })
                .map(|s| s.target.clone())
                .collect()
        }
    };
    candidates.sort();
    candidates.dedup();
    if candidates.len() != 1 {
        issues.push(Clarification { operation_index: index,
            code: if candidates.is_empty() { "TARGET_NOT_FOUND" } else { "TARGET_AMBIGUOUS" }.into(),
            message: if candidates.is_empty() { "No admitted entity matches this exact target, selection or semantic binding. Select or name one entity explicitly." }
                     else { "Several admitted entities match. Select or name exactly one; no edit was compiled." }.into(), candidates });
        return Ok(None);
    }
    let entity = candidates.remove(0);
    reads.insert(format!("{}:{}:binding", entity.kind.as_str(), entity.id));
    if matches!(target, Target::Semantic { .. }) {
        reads.insert(engine::semantic_key(&entity));
    }
    Ok(Some(entity))
}

fn unit(unit: &str) -> Result<(&str, f64)> {
    match unit {
        "m" => Ok(("length", 1.)),
        "mm" => Ok(("length", 1e-3)),
        "um" => Ok(("length", 1e-6)),
        "1" => Ok(("dimensionless", 1.)),
        _ => Err(fail(
            "UNSUPPORTED_UNIT",
            "Expected admitted m/mm/um/1 unit.",
        )),
    }
}

fn change(
    current: f64,
    mode: &NumericMode,
    value: f64,
    requested_unit: &str,
    current_unit: &str,
    parameter: bool,
    discrete_units: bool,
) -> Result<f64> {
    if !value.is_finite() {
        return Err(fail(
            "INVALID_NUMBER",
            "Finite numeric intent operand required.",
        ));
    }
    let result = if *mode == NumericMode::Percent {
        if requested_unit != "%" {
            return Err(fail(
                "PERCENT_UNIT_REQUIRED",
                "Percent means signed relative change and requires unit '%'.",
            ));
        }
        current * (1. + value / 100.)
    } else {
        let converted = if parameter {
            let (dimension, scale) = unit(current_unit)?;
            let (requested_dimension, requested_scale) = unit(requested_unit)?;
            if dimension != requested_dimension {
                return Err(fail(
                    "UNIT_DIMENSION_MISMATCH",
                    "Intent cannot change parameter dimension.",
                ));
            }
            if discrete_units {
                engine::discrete_unit_conversion(value, requested_unit, current_unit)?
            } else {
                value * requested_scale / scale
            }
        } else {
            if requested_unit != current_unit {
                return Err(fail(
                    "UNIT_DIMENSION_MISMATCH",
                    "Scalar material property requires its exact admitted unit.",
                ));
            }
            value
        };
        if *mode == NumericMode::Set {
            converted
        } else {
            current + converted
        }
    };
    if !result.is_finite() {
        return Err(fail(
            "INVALID_NUMBER",
            "Numeric intent arithmetic is not finite.",
        ));
    }
    Ok(result)
}

/// The numeric change one `SetNumeric` operation asks for.
struct NumericRequest<'a> {
    property: &'a Option<String>,
    mode: &'a NumericMode,
    value: f64,
    unit: &'a str,
}

fn numeric(
    snapshot: &Snapshot,
    entity: &EntityRef,
    request: NumericRequest<'_>,
    index: usize,
    reads: &mut BTreeSet<String>,
    issues: &mut Vec<Clarification>,
    discrete_units: bool,
) -> Result<Option<(Operation, ResolvedChange)>> {
    let NumericRequest { property, mode, value, unit: requested_unit } = request;
    let property_name = property.as_deref().unwrap_or("value");
    let mut parameter_id = None;
    if entity.kind == EntityKind::Parameter {
        if property_name != "value" {
            return Err(fail(
                "UNSUPPORTED_PROPERTY",
                "Parameter intents edit only value.",
            ));
        }
        parameter_id = Some(entity.id.clone());
    } else if entity.kind == EntityKind::Body {
        if !engine::BODY_PROPERTIES.contains(&property_name) {
            return Err(fail("UNSUPPORTED_BODY_PROPERTY", property_name));
        }
        let binding = snapshot
            .semantic_bindings
            .iter()
            .find(|s| s.target == *entity);
        parameter_id = binding
            .and_then(|s| s.parameter_bindings.get(property_name))
            .cloned();
        if parameter_id.is_none() {
            issues.push(Clarification { operation_index: index, code: "BODY_PARAMETER_BINDING_REQUIRED".into(),
                message: format!("Body {} has no admitted {property_name} parameter binding. An operator must bind an imported parameter explicitly.", entity.id), candidates: vec![entity.clone()] });
            return Ok(None);
        }
        reads.insert(engine::semantic_key(entity));
    }
    if let Some(id) = parameter_id {
        let p = snapshot
            .parameters
            .iter()
            .find(|p| p.id == id)
            .ok_or_else(|| fail("UNKNOWN_PARAMETER", &id))?;
        let after = change(
            p.value,
            mode,
            value,
            requested_unit,
            &p.unit,
            true,
            discrete_units,
        )?;
        if after < p.min || after > p.max {
            return Err(fail("PARAMETER_BOUNDS", &id));
        }
        let key = format!("parameter:{id}:value");
        reads.insert(key.clone());
        reads.insert(format!("parameter:{id}:binding"));
        return Ok(Some((
            Operation::SetParameter {
                parameter_id: id.clone(),
                value: after,
                unit: p.unit.clone(),
            },
            ResolvedChange {
                target: entity.clone(),
                property: property_name.into(),
                before: json!({"parameter_id":id,"value":p.value,"unit":p.unit}),
                after: json!({"parameter_id":id,"value":after,"unit":p.unit}),
                description: format!(
                    "{} {} {property_name}: {} {} -> {after} {} (parameter {id})",
                    entity.kind.as_str(),
                    entity.id,
                    p.value,
                    p.unit,
                    p.unit
                ),
                reads: reads.iter().cloned().collect(),
                affected_resources: if after != p.value { vec![key] } else { vec![] },
                impacts: vec![],
            },
        )));
    }
    let material = snapshot
        .materials
        .iter()
        .find(|m| m.id == entity.id)
        .ok_or_else(|| fail("UNKNOWN_MATERIAL", &entity.id))?;
    if !material.editable_scalar {
        return Err(fail("MATERIAL_READ_ONLY", &material.id));
    }
    let props = material
        .properties
        .as_ref()
        .ok_or_else(|| fail("MATERIAL_COVERAGE", &material.id))?;
    let (field, before, property_unit) = match property_name {
        "relative_permittivity" => (
            MaterialProperty::RelativePermittivity,
            props.relative_permittivity,
            "1",
        ),
        "conductivity_s_m" => (
            MaterialProperty::ConductivitySM,
            props.conductivity_s_m,
            "S/m",
        ),
        "loss_tangent" => (MaterialProperty::LossTangent, props.loss_tangent, "1"),
        _ => return Err(fail("UNSUPPORTED_MATERIAL_PROPERTY", property_name)),
    };
    let after = change(
        before,
        mode,
        value,
        requested_unit,
        property_unit,
        false,
        discrete_units,
    )?;
    let key = format!("material:{}:properties", material.id);
    reads.insert(key.clone());
    Ok(Some((
        Operation::SetMaterialProperty {
            material_id: material.id.clone(),
            property: field,
            value: after,
        },
        ResolvedChange {
            target: entity.clone(),
            property: property_name.into(),
            before: json!({"value":before,"unit":property_unit}),
            after: json!({"value":after,"unit":property_unit}),
            description: format!(
                "material {} {property_name}: {before} {property_unit} -> {after} {property_unit}",
                material.id
            ),
            reads: reads.iter().cloned().collect(),
            affected_resources: if before != after { vec![key] } else { vec![] },
            impacts: vec![],
        },
    )))
}

fn compile_base(
    snapshot: &Snapshot,
    intent: &Intent,
    selection: &[EntityRef],
    execution_version: u32,
) -> Result<Compilation> {
    validate_selection(snapshot, selection)?;
    if intent.schema != "metaclaw.designer-intent/1" {
        return Err(fail("UNSUPPORTED_SCHEMA", "Designer intent/1 required."));
    }
    if intent.expected_revision != snapshot.revision {
        return Err(fail(
            "REVISION_CONFLICT",
            "Intent must bind the exact current revision.",
        ));
    }
    if intent.operations.is_empty() || intent.operations.len() > 64 {
        return Err(fail(
            "INTENT_BOUND",
            "Expected1..64 typed intent operations.",
        ));
    }
    let mut result = Compilation {
        schema: "metaclaw.designer-resolved-intent/1".into(),
        project_id: snapshot.project_id.clone(),
        expected_revision: snapshot.revision,
        status: CompilationStatus::Ready,
        operations: vec![],
        resolved: vec![],
        decision_reads: vec![],
        affected_resources: vec![],
        clarifications: vec![],
        compiler_version: None,
        impact_scope: None,
    };
    let mut all_reads = BTreeSet::new();
    for (index, operation) in intent.operations.iter().enumerate() {
        let mut reads = BTreeSet::new();
        match operation {
            IntentOperation::SetNumeric {
                target,
                property,
                mode,
                value,
                unit,
            } => {
                if let Some(entity) = resolve(
                    snapshot,
                    target,
                    selection,
                    index,
                    &mut reads,
                    &mut result.clarifications,
                )? && let Some((op, resolved)) = numeric(
                    snapshot,
                    &entity,
                    NumericRequest { property, mode, value: *value, unit },
                    index,
                    &mut reads,
                    &mut result.clarifications,
                    execution_version >= 4,
                )? {
                    result.operations.push(op);
                    result.resolved.push(resolved);
                }
            }
            IntentOperation::AssignMaterial { target, material } => {
                let body = resolve(
                    snapshot,
                    target,
                    selection,
                    index,
                    &mut reads,
                    &mut result.clarifications,
                )?;
                let material = resolve(
                    snapshot,
                    material,
                    selection,
                    index,
                    &mut reads,
                    &mut result.clarifications,
                )?;
                if let (Some(body), Some(material)) = (body, material) {
                    if body.kind != EntityKind::Body || material.kind != EntityKind::Material {
                        return Err(fail(
                            "ENTITY_KIND_MISMATCH",
                            "Material assignment requires body and material targets.",
                        ));
                    }
                    let prior = snapshot
                        .bodies
                        .iter()
                        .find(|b| b.id == body.id)
                        .ok_or_else(|| fail("UNKNOWN_BODY", &body.id))?;
                    let key = format!("body:{}:material", body.id);
                    reads.insert(key.clone());
                    reads.insert(format!("material:{}:properties", material.id));
                    result.operations.push(Operation::AssignMaterial {
                        body_id: body.id.clone(),
                        material_id: material.id.clone(),
                    });
                    result.resolved.push(ResolvedChange {
                        target: body.clone(),
                        property: "material".into(),
                        before: json!({"material_id":prior.material_id}),
                        after: json!({"material_id":material.id}),
                        description: format!(
                            "body {} material: {} -> {}",
                            body.id, prior.material_id, material.id
                        ),
                        reads: reads.iter().cloned().collect(),
                        affected_resources: if prior.material_id != material.id {
                            vec![key]
                        } else {
                            vec![]
                        },
                        impacts: vec![],
                    });
                }
            }
        }
        all_reads.extend(reads);
    }
    result.decision_reads = all_reads.into_iter().collect();
    if !result.clarifications.is_empty() {
        result.status = CompilationStatus::Clarification;
        result.operations.clear();
        result.resolved.clear();
        return Ok(result);
    }
    // Validate every resulting typed operation with the unchanged transaction
    // executor, including material laws, duplicate writes and imported bounds.
    let (_, effects) = engine::apply_versioned(
        snapshot,
        &Transaction {
            event_id: "intent-preview".into(),
            expected_revision: snapshot.revision,
            origin: Origin {
                kind: OriginKind::Rule,
                instruction: "Deterministic intent preview".into(),
                source_ref: "designer-intent/1".into(),
            },
            decision_reads: result.decision_reads.clone(),
            operations: result.operations.clone(),
        },
        execution_version,
    )?;
    result.decision_reads = effects.reads.keys().cloned().collect();
    result.affected_resources = effects
        .writes
        .into_iter()
        .chain(
            effects
                .invalidated_tasks
                .into_iter()
                .map(|id| format!("task:{id}")),
        )
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(result)
}

/// Compiler1 is the frozen schema1 derivation, including text and executor2
/// effects. Missing historical record versions must explicitly select it.
pub fn compile_versioned(
    snapshot: &Snapshot,
    intent: &Intent,
    selection: &[EntityRef],
    version: u32,
) -> Result<Compilation> {
    if !matches!(version, 1 | 2 | CURRENT_COMPILER_VERSION) {
        return Err(fail(
            "UNSUPPORTED_COMPILER",
            "Unsupported intent compiler version.",
        ));
    }
    // Compilers1/2 keep their original arithmetic and base executor2. Compiler2
    // adds policy3 effects below. Compiler3 uses discrete ratios throughout,
    // including the same-unit dry-run of its already-resolved operations.
    let base_execution_version = if version >= 3 { 4 } else { 2 };
    let mut result = compile_base(snapshot, intent, selection, base_execution_version)?;
    if version == 1 {
        return Ok(result);
    }
    result.compiler_version = Some(version);
    result.impact_scope = Some("declared_bindings_only".into());
    if result.status == CompilationStatus::Clarification {
        return Ok(result);
    }
    let mut reads: BTreeSet<String> = result.decision_reads.iter().cloned().collect();
    for change in &mut result.resolved {
        if change.target.kind == EntityKind::Material {
            for body in &snapshot.bodies {
                if body.material_id == change.target.id {
                    reads.insert(format!("body:{}:material", body.id));
                    change.impacts.push(DeclaredImpact {
                        body: EntityRef {
                            kind: EntityKind::Body,
                            id: body.id.clone(),
                        },
                        property: change.property.clone(),
                        basis: ImpactBasis::SharedMaterialAssignment,
                        parameter_id: None,
                        material_id: Some(change.target.id.clone()),
                    });
                }
            }
        } else if let Some(parameter) = change.after.get("parameter_id").and_then(Value::as_str) {
            reads.extend(
                snapshot
                    .resource_versions
                    .keys()
                    .filter(|k| k.starts_with("semantics:"))
                    .cloned(),
            );
            for binding in &snapshot.semantic_bindings {
                if binding.target.kind != EntityKind::Body {
                    continue;
                }
                for (property, id) in &binding.parameter_bindings {
                    if id == parameter {
                        reads.insert(format!("body:{}:binding", binding.target.id));
                        change.impacts.push(DeclaredImpact {
                            body: binding.target.clone(),
                            property: property.clone(),
                            basis: ImpactBasis::ExplicitParameterBinding,
                            parameter_id: Some(id.clone()),
                            material_id: None,
                        });
                    }
                }
            }
        }
        change.impacts.sort();
        change.impacts.dedup();
        if !change.impacts.is_empty() {
            change.description.push_str(" Declared body users: ");
            change.description.push_str(
                &change
                    .impacts
                    .iter()
                    .map(|impact| format!("{} {}", impact.body.id, impact.property))
                    .collect::<Vec<_>>()
                    .join(", "),
            );
            change.description.push('.');
        }
    }
    let (_, effects) = engine::apply_versioned(
        snapshot,
        &Transaction {
            event_id: "intent-preview".into(),
            expected_revision: snapshot.revision,
            origin: Origin {
                kind: OriginKind::Rule,
                instruction: "Deterministic intent preview".into(),
                source_ref: "designer-intent/1".into(),
            },
            decision_reads: reads.into_iter().collect(),
            operations: result.operations.clone(),
        },
        if version == 2 { 3 } else { 4 },
    )?;
    let written: BTreeSet<_> = effects.writes.iter().cloned().collect();
    for change in &mut result.resolved {
        for impact in &change.impacts {
            let key = format!(
                "body:{}:{}",
                impact.body.id,
                match impact.basis {
                    ImpactBasis::SharedMaterialAssignment => "material",
                    ImpactBasis::ExplicitParameterBinding => "binding",
                }
            );
            if written.contains(&key) {
                change.affected_resources.push(key);
            }
        }
        change.affected_resources.sort();
        change.affected_resources.dedup();
        change.reads = effects.reads.keys().cloned().collect();
    }
    result.decision_reads = effects.reads.keys().cloned().collect();
    result.affected_resources = effects
        .writes
        .into_iter()
        .chain(
            effects
                .invalidated_tasks
                .into_iter()
                .map(|id| format!("task:{id}")),
        )
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(result)
}

pub fn compile(
    snapshot: &Snapshot,
    intent: &Intent,
    selection: &[EntityRef],
) -> Result<Compilation> {
    compile_versioned(snapshot, intent, selection, CURRENT_COMPILER_VERSION)
}
