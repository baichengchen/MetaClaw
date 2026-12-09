use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub source_path: String,
    pub project_name: String,
    pub design_name: String,
    pub native_version: String,
    pub evidence_path: String,
    pub coverage: String,
    pub baseline_facts_path: String,
    pub source_revision: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    pub id: String,
    pub native_name: String,
    pub value: f64,
    pub unit: String,
    pub min: f64,
    pub max: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub id: String,
    pub native_name: String,
    #[serde(default)]
    pub editable_scalar: bool,
    #[serde(default)]
    pub properties: Option<MaterialProperties>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialProperties {
    pub relative_permittivity: f64,
    pub conductivity_s_m: f64,
    pub loss_tangent: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialProperty {
    RelativePermittivity,
    ConductivitySM,
    LossTangent,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Body {
    pub id: String,
    pub native_name: String,
    pub material_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Import {
    pub schema: String,
    pub project_id: String,
    pub title: String,
    pub binding: Binding,
    pub parameters: Vec<Parameter>,
    pub materials: Vec<Material>,
    pub bodies: Vec<Body>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OriginKind {
    User,
    Agent,
    Rule,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Origin {
    pub kind: OriginKind,
    pub instruction: String,
    pub source_ref: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Pending,
    InProgress,
    Blocked,
    Completed,
    NeedsReview,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub id: String,
    pub title: String,
    pub goal: String,
    pub status: TaskStatus,
    pub execution_completed: bool,
    pub goal_achieved: bool,
    pub acceptance: Vec<String>,
    pub depends_on: Vec<String>,
    pub next_action: String,
    pub evidence: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskMemory {
    pub task: Task,
    pub dependency_versions: BTreeMap<String, Option<String>>,
    pub invalidated_by: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityKind {
    Parameter,
    Body,
    Material,
}

impl EntityKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Parameter => "parameter",
            Self::Body => "body",
            Self::Material => "material",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntityRef {
    pub kind: EntityKind,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticBinding {
    pub target: EntityRef,
    pub role: String,
    pub aliases: Vec<String>,
    #[serde(default)]
    pub parameter_bindings: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    SetSemantics {
        target: EntityRef,
        role: String,
        aliases: Vec<String>,
        #[serde(default)]
        parameter_bindings: BTreeMap<String, String>,
    },
    SetParameter {
        parameter_id: String,
        value: f64,
        unit: String,
    },
    AssignMaterial {
        body_id: String,
        material_id: String,
    },
    SetMaterialProperty {
        material_id: String,
        property: MaterialProperty,
        value: f64,
    },
    SetLabel {
        body_id: String,
        label: String,
    },
    SetNote {
        note_id: String,
        text: String,
    },
    SetBrief {
        text: String,
    },
    PutTask {
        task: Task,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transaction {
    pub event_id: String,
    pub expected_revision: u64,
    pub origin: Origin,
    pub decision_reads: Vec<String>,
    pub operations: Vec<Operation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Effects {
    pub reads: BTreeMap<String, Option<String>>,
    pub writes: Vec<String>,
    pub previous_writers: BTreeMap<String, Option<String>>,
    pub dependencies: Vec<String>,
    pub physical: bool,
    pub invalidated_tasks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UndoQuery {
    pub expected_revision: u64,
    pub target_event_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UndoPlan {
    pub schema: String,
    pub project_id: String,
    pub expected_revision: u64,
    pub target_event_id: String,
    pub removed_event_ids: Vec<String>,
    pub affected_resources: Vec<String>,
    pub invalidated_task_ids: Vec<String>,
    pub conflicts: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Undo {
    pub event_id: String,
    pub expected_revision: u64,
    pub target_event_id: String,
    pub origin: Origin,
    pub preview: UndoPlan,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Event {
    Transaction {
        revision: u64,
        request: Transaction,
        effects: Effects,
        /// Missing historical markers retain executor2 event behavior. This
        /// additive policy marker does not upgrade or rewrite the project.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        execution_version: Option<u32>,
    },
    Undo {
        revision: u64,
        request: Undo,
        retained_tasks: Vec<TaskMemory>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        decision_reads: BTreeMap<String, Option<String>>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        dependencies: Vec<String>,
    },
}

impl Event {
    pub fn id(&self) -> &str {
        match self {
            Self::Transaction { request, .. } => &request.event_id,
            Self::Undo { request, .. } => &request.event_id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub schema: String,
    pub executor_version: u32,
    pub genesis: Import,
    pub events: Vec<Event>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextQuery {
    pub max_bytes: usize,
    pub task_ids: Vec<String>,
    pub resource_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyState {
    pub id: String,
    pub native_name: String,
    pub material_id: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub schema: String,
    pub project_id: String,
    pub revision: u64,
    pub physical_revision: u64,
    pub title: String,
    pub binding: Binding,
    pub parameters: Vec<Parameter>,
    pub materials: Vec<Material>,
    pub bodies: Vec<BodyState>,
    pub brief: String,
    pub notes: BTreeMap<String, String>,
    pub tasks: Vec<TaskMemory>,
    pub resource_versions: BTreeMap<String, Option<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub semantic_bindings: Vec<SemanticBinding>,
}
