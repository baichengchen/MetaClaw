import { loads, dumps, type YamlValue } from "../utils/yaml-codec.mjs";

export type ProvenanceKind =
  | "direct_from_paper"
  | "inferred"
  | "user_supplied"
  | "unresolved";

export type PhysicsDomain = "rf" | "optics" | "acoustics" | "mixed";

export type RequestedOutcome =
  | "paper_reproduction"
  | "variant_generation"
  | "exploratory_search";

export type UncertaintySeverity = "low" | "medium" | "high" | "critical";

export type EvidenceTargetKind =
  | "s_parameters"
  | "phase_map"
  | "field_profile"
  | "fabrication_note"
  | "report_csv"
  | "geometry_preview"
  | "other";

export type ReviewVerdict = "pass" | "conditional_pass" | "fail" | "escalate";

export type PromotionDecision = "public" | "catalog_only";

export type DocumentationArtifactKind =
  | "research_note"
  | "benchmark_summary"
  | "fabrication_record"
  | "experiment_digest";

export type SimulationArtifactStatus =
  | "completed"
  | "routed"
  | "catalog_only"
  | "unresolved"
  | "failed";

export type WorkflowPhase =
  | "paper_analysis"
  | "task_packet"
  | "faculty_consult"
  | "fabrication_gate"
  | "geometry_gate"
  | "simulation"
  | "review_gate"
  | "documentation"
  | "promotion_gate";

export type ProtocolMessageKind =
  | "prompt"
  | "response"
  | "log"
  | "review"
  | "documentation"
  | "decision";

export type ReviewStage = "post_simulation_gate" | "promotion_gate";

export type WorkflowSnapshot = {
  objective: string;
  physics_domain: PhysicsDomain;
  design_family: string | null;
  evidence_targets: EvidenceTarget[];
  uncertainties: UncertaintyRecord[];
  solver_plan: SolverPlan | null;
  fab_constraints: FabricationConstraints | null;
  review_verdict: ReviewRecord | null;
  promotion: PromotionRecord | null;
  lesson_summary: LessonSummaryRecord | null;
  doc_artifact: DocumentationArtifactRecord | null;
};

export type WorkflowSnapshotInput = {
  objective: string;
  physicsDomain: PhysicsDomain;
  designFamily: string | null;
  evidenceTargets: EvidenceTarget[];
  uncertainties: UncertaintyRecord[];
  solverPlan: SolverPlan | null;
  fabConstraints: FabricationConstraints | null;
  reviewVerdict: ReviewRecord | null;
  promotion: PromotionRecord | null;
  lessonSummary: LessonSummaryRecord | null;
  docArtifact: DocumentationArtifactRecord | null;
};

export type ProtocolMessage = {
  message_id: string;
  created_at: string;
  kind: ProtocolMessageKind;
  phase: WorkflowPhase;
  actor: string;
  message: string;
  related?: string;
  payload?: Record<string, unknown>;
  snapshot: WorkflowSnapshot;
};

export type ProtocolMessageInput = {
  messageId?: string;
  createdAt?: string;
  kind: ProtocolMessageKind;
  phase: WorkflowPhase;
  actor: string;
  message: string;
  related?: string;
  payload?: Record<string, unknown>;
  snapshot: WorkflowSnapshotInput;
};

export type ProvenanceValue<T> = {
  value: T;
  provenance: ProvenanceKind;
  source?: string;
  note?: string;
};

export type EvidenceTarget = {
  key: string;
  kind: EvidenceTargetKind;
  description: string;
  required: boolean;
  expectedArtifact?: string;
};

export type UncertaintyRecord = {
  field: string;
  severity: UncertaintySeverity;
  description: string;
  provenance: ProvenanceKind;
  resolutionHint?: string;
};

export type ParameterValue = string | number | boolean;

export type ParameterProvenanceMap = Record<string, ProvenanceValue<ParameterValue>>;

export type TaskPacket = {
  task_id: string;
  created_at: string;
  requested_outcome: RequestedOutcome;
  objective: string;
  physics_domain: PhysicsDomain;
  design_family: string | null;
  evidence_targets: EvidenceTarget[];
  uncertainties: UncertaintyRecord[];
  source_documents: string[];
  provenance: ParameterProvenanceMap;
  notes: string[];
};

export type SolverPlan = {
  solver: string;
  boundary_setup: string;
  port_setup: string;
  sweep_plan: string;
  convergence_targets: string[];
  rationale: string[];
  evidence_targets: string[];
  required_inputs: string[];
};

export type FabricationConstraints = {
  process: string;
  fabrication_ready: boolean;
  material_stack: string[];
  constraints: string[];
  tolerance_notes: string[];
  fabrication_card: {
    steps: string[];
    risks: string[];
    outputs: string[];
  };
};

export type ReviewFinding = {
  severity: "info" | "warning" | "critical";
  message: string;
  field?: string;
};

export type ReviewRecord = {
  reviewer_role: string;
  created_at: string;
  review_stage: ReviewStage;
  independent_from: string[];
  review_verdict: ReviewVerdict;
  summary: string;
  findings: ReviewFinding[];
  evidence_checked: string[];
  blocking_issues: string[];
  requires_human_review: boolean;
};

export type PromotionRecord = {
  created_at: string;
  promotion: PromotionDecision;
  rationale: string[];
  evidence_coverage: number;
  fabrication_ready: boolean;
};

export type LessonSummaryRecord = {
  created_at: string;
  lesson_summary: string;
  accepted_design_family: string | null;
  key_takeaways: string[];
  pitfalls: string[];
  next_actions: string[];
};

export type DocumentationArtifactRecord = {
  created_at: string;
  doc_artifact: {
    kind: DocumentationArtifactKind;
    title: string;
    objective: string;
    body: string;
    evidence_targets: string[];
    assumptions: string[];
    outcomes: string[];
    fabrication_notes: string[];
    provenance_notes: string[];
    execution_trace: string[];
  };
};

export type CandidateDesignFamily = {
  key: string;
  score: number;
  reasons: string[];
};

export type PaperSummary = {
  paper_path?: string;
  title: string;
  objective: string;
  physics_domain: PhysicsDomain;
  matched_skill_key: string | null;
  design_family_candidates: CandidateDesignFamily[];
  extracted_parameters: ParameterProvenanceMap;
  evidence_targets: EvidenceTarget[];
  uncertainties: UncertaintyRecord[];
  notes: string[];
  source_excerpt?: string;
};

export type GeometryGuidance = {
  needed: boolean;
  motifs: string[];
  mesh_notes: string[];
  rationale: string[];
};

export type SimulationArtifact = {
  status: SimulationArtifactStatus;
  skill_key: string | null;
  skill_label: string | null;
  routed: boolean;
  executed: boolean;
  csv_file: string | null;
  report_dir: string | null;
  duration_ms: number | null;
  notes: string[];
};

export type WorkflowArtifacts = {
  task_packet: TaskPacket;
  paper_summary: PaperSummary;
  objective: string;
  physics_domain: PhysicsDomain;
  design_family: string | null;
  evidence_targets: EvidenceTarget[];
  uncertainties: UncertaintyRecord[];
  protocol_messages: ProtocolMessage[];
  solver_plan: SolverPlan | null;
  fab_constraints: FabricationConstraints | null;
  geometry_guidance: GeometryGuidance | null;
  simulation_artifact: SimulationArtifact | null;
  review_verdict: ReviewRecord | null;
  promotion: PromotionRecord | null;
  lesson_summary: LessonSummaryRecord | null;
  doc_artifact: DocumentationArtifactRecord | null;
};

export type TaskPacketInput = {
  taskId?: string;
  createdAt?: string;
  requestedOutcome?: RequestedOutcome;
  objective: string;
  physicsDomain?: PhysicsDomain;
  designFamily?: string | null;
  evidenceTargets?: EvidenceTarget[];
  uncertainties?: UncertaintyRecord[];
  sourceDocuments?: string[];
  provenance?: ParameterProvenanceMap;
  notes?: string[];
};

export type TaskPacketValidationResult = {
  valid: boolean;
  errors: string[];
};

const PROVENANCE_VALUES: ProvenanceKind[] = [
  "direct_from_paper",
  "inferred",
  "user_supplied",
  "unresolved",
];

const PHYSICS_DOMAIN_VALUES: PhysicsDomain[] = ["rf", "optics", "acoustics", "mixed"];

export function isProvenanceKind(value: unknown): value is ProvenanceKind {
  return typeof value === "string" && PROVENANCE_VALUES.includes(value as ProvenanceKind);
}

export function isPhysicsDomain(value: unknown): value is PhysicsDomain {
  return typeof value === "string" && PHYSICS_DOMAIN_VALUES.includes(value as PhysicsDomain);
}

export function withProvenance<T extends ParameterValue>(
  value: T,
  provenance: ProvenanceKind,
  source?: string,
  note?: string,
): ProvenanceValue<T> {
  return { value, provenance, source, note };
}

export function createWorkflowSnapshot(input: WorkflowSnapshotInput): WorkflowSnapshot {
  return {
    objective: input.objective,
    physics_domain: input.physicsDomain,
    design_family: input.designFamily,
    evidence_targets: [...input.evidenceTargets],
    uncertainties: [...input.uncertainties],
    solver_plan: input.solverPlan
      ? {
          ...input.solverPlan,
          convergence_targets: [...input.solverPlan.convergence_targets],
          rationale: [...input.solverPlan.rationale],
          evidence_targets: [...input.solverPlan.evidence_targets],
          required_inputs: [...input.solverPlan.required_inputs],
        }
      : null,
    fab_constraints: input.fabConstraints
      ? {
          ...input.fabConstraints,
          material_stack: [...input.fabConstraints.material_stack],
          constraints: [...input.fabConstraints.constraints],
          tolerance_notes: [...input.fabConstraints.tolerance_notes],
          fabrication_card: {
            steps: [...input.fabConstraints.fabrication_card.steps],
            risks: [...input.fabConstraints.fabrication_card.risks],
            outputs: [...input.fabConstraints.fabrication_card.outputs],
          },
        }
      : null,
    review_verdict: input.reviewVerdict
      ? {
          ...input.reviewVerdict,
          independent_from: [...input.reviewVerdict.independent_from],
          findings: [...input.reviewVerdict.findings],
          evidence_checked: [...input.reviewVerdict.evidence_checked],
          blocking_issues: [...input.reviewVerdict.blocking_issues],
        }
      : null,
    promotion: input.promotion
      ? {
          ...input.promotion,
          rationale: [...input.promotion.rationale],
        }
      : null,
    lesson_summary: input.lessonSummary
      ? {
          ...input.lessonSummary,
          key_takeaways: [...input.lessonSummary.key_takeaways],
          pitfalls: [...input.lessonSummary.pitfalls],
          next_actions: [...input.lessonSummary.next_actions],
        }
      : null,
    doc_artifact: input.docArtifact
      ? {
          ...input.docArtifact,
          doc_artifact: {
            ...input.docArtifact.doc_artifact,
            evidence_targets: [...input.docArtifact.doc_artifact.evidence_targets],
            assumptions: [...input.docArtifact.doc_artifact.assumptions],
            outcomes: [...input.docArtifact.doc_artifact.outcomes],
            fabrication_notes: [...input.docArtifact.doc_artifact.fabrication_notes],
            provenance_notes: [...input.docArtifact.doc_artifact.provenance_notes],
            execution_trace: [...input.docArtifact.doc_artifact.execution_trace],
          },
        }
      : null,
  };
}

export function createProtocolMessage(input: ProtocolMessageInput): ProtocolMessage {
  const suffix = Math.random().toString(36).slice(2, 8);
  return {
    message_id: input.messageId ?? `msg-${Date.now()}-${suffix}`,
    created_at: input.createdAt ?? new Date().toISOString(),
    kind: input.kind,
    phase: input.phase,
    actor: input.actor,
    message: input.message,
    related: input.related,
    payload: input.payload ? { ...input.payload } : undefined,
    snapshot: createWorkflowSnapshot(input.snapshot),
  };
}

export function createTaskPacket(input: TaskPacketInput): TaskPacket {
  return {
    task_id: input.taskId ?? `task-${Date.now()}`,
    created_at: input.createdAt ?? new Date().toISOString(),
    requested_outcome: input.requestedOutcome ?? "paper_reproduction",
    objective: input.objective.trim(),
    physics_domain: input.physicsDomain ?? "rf",
    design_family: input.designFamily ?? null,
    evidence_targets: [...(input.evidenceTargets ?? [])],
    uncertainties: [...(input.uncertainties ?? [])],
    source_documents: [...(input.sourceDocuments ?? [])],
    provenance: { ...(input.provenance ?? {}) },
    notes: [...(input.notes ?? [])],
  };
}

export function validateTaskPacket(packet: Partial<TaskPacket>): TaskPacketValidationResult {
  const errors: string[] = [];

  if (typeof packet.task_id !== "string" || !packet.task_id.trim()) {
    errors.push("task_id is required.");
  }
  if (typeof packet.created_at !== "string" || !packet.created_at.trim()) {
    errors.push("created_at is required.");
  }
  if (typeof packet.objective !== "string" || !packet.objective.trim()) {
    errors.push("objective is required.");
  }
  if (!isPhysicsDomain(packet.physics_domain)) {
    errors.push("physics_domain must be rf, optics, acoustics, or mixed.");
  }
  if (!Array.isArray(packet.evidence_targets)) {
    errors.push("evidence_targets must be an array.");
  }
  if (!Array.isArray(packet.uncertainties)) {
    errors.push("uncertainties must be an array.");
  }
  if (!Array.isArray(packet.source_documents)) {
    errors.push("source_documents must be an array.");
  }
  if (!packet.provenance || typeof packet.provenance !== "object") {
    errors.push("provenance must be an object.");
  } else {
    for (const [key, value] of Object.entries(packet.provenance)) {
      if (!value || typeof value !== "object") {
        errors.push(`provenance.${key} must be an object.`);
        continue;
      }
      const record = value as Partial<ProvenanceValue<ParameterValue>>;
      if (!isProvenanceKind(record.provenance)) {
        errors.push(`provenance.${key}.provenance must be a valid provenance kind.`);
      }
      if (!("value" in record)) {
        errors.push(`provenance.${key}.value is required.`);
      }
    }
  }

  return { valid: errors.length === 0, errors };
}

export function parseTaskPacket(raw: string | unknown): TaskPacket {
  // The owned flow parser also accepts retained JSON input without rewriting it.
  const parsed = typeof raw === "string" ? loads(raw) : raw;
  if (!parsed || typeof parsed !== "object") {
    throw new Error("Task packet payload must be an object.");
  }

  const candidate = parsed as Partial<TaskPacket>;
  const validation = validateTaskPacket(candidate);
  if (!validation.valid) {
    throw new Error(`Invalid task packet: ${validation.errors.join(" ")}`);
  }

  return candidate as TaskPacket;
}

export function serializeProtocolArtifacts(artifacts: WorkflowArtifacts): string {
  return protocolYaml(artifacts);
}

/** Optional protocol members are absent, never serialized as an undefined value. */
export function protocolData(value: unknown): YamlValue {
  const active = new Set<object>();
  function visit(item: unknown): YamlValue {
    if (item === null || typeof item === "string" || typeof item === "boolean"
      || typeof item === "number" || typeof item === "bigint") return item;
    if (typeof item !== "object" || !item || active.has(item)
      || (!Array.isArray(item) && ![Object.prototype, null].includes(Object.getPrototypeOf(item)))) {
      throw new Error("Protocol data must contain plain, acyclic values; undefined array entries are invalid.");
    }
    active.add(item);
    try {
      if (Array.isArray(item)) return Array.from(item, visit);
      return Object.fromEntries(Object.entries(item).filter(([, child]) => child !== undefined)
        .map(([key, child]) => [key, visit(child)]));
    } finally { active.delete(item); }
  }
  return visit(value);
}

export function protocolYaml(value: unknown): string {
  return dumps(protocolData(value));
}

export function parseProtocolArtifacts(raw: string | unknown): WorkflowArtifacts {
  const value = typeof raw === "string" ? loads(raw) : raw;
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Workflow must be a mapping.");
  const record = value as Partial<WorkflowArtifacts>;
  parseTaskPacket(record.task_packet);
  if (!record.paper_summary || typeof record.paper_summary.title !== "string"
    || typeof record.objective !== "string" || !isPhysicsDomain(record.physics_domain)
    || !Array.isArray(record.protocol_messages) || !Array.isArray(record.evidence_targets)
    || !Array.isArray(record.uncertainties)) throw new Error("Workflow artifact structure is invalid.");
  for (const key of ["solver_plan", "fab_constraints", "geometry_guidance", "simulation_artifact", "review_verdict", "promotion", "lesson_summary", "doc_artifact"] as const) {
    if (!(key in record) || (record[key] !== null && (typeof record[key] !== "object" || Array.isArray(record[key])))) {
      throw new Error(`Workflow ${key} must be a mapping or null.`);
    }
  }
  return record as WorkflowArtifacts;
}
