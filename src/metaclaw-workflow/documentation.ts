import type {
  DocumentationArtifactKind,
  DocumentationArtifactRecord,
  LessonSummaryRecord,
} from "./protocol.js";

export type CreateLessonSummaryInput = {
  objective: string;
  acceptedDesignFamily: string | null;
  keyTakeaways: string[];
  pitfalls: string[];
  nextActions: string[];
};

export type CreateDocumentationArtifactInput = {
  kind: DocumentationArtifactKind;
  title: string;
  objective: string;
  evidenceTargets: string[];
  assumptions: string[];
  outcomes: string[];
  fabricationNotes: string[];
  provenanceNotes: string[];
  executionTrace?: string[];
};

export function createLessonSummary(
  input: CreateLessonSummaryInput,
): LessonSummaryRecord {
  return {
    created_at: new Date().toISOString(),
    lesson_summary: `${input.objective} -> ${input.acceptedDesignFamily ?? "unmatched_family"} (${input.keyTakeaways[0] ?? "capture assumptions explicitly"})`,
    accepted_design_family: input.acceptedDesignFamily,
    key_takeaways: [...input.keyTakeaways],
    pitfalls: [...input.pitfalls],
    next_actions: [...input.nextActions],
  };
}

export function createDocumentationArtifact(
  input: CreateDocumentationArtifactInput,
): DocumentationArtifactRecord {
  const sections = [
    `Objective: ${input.objective}`,
    input.evidenceTargets.length > 0
      ? `Evidence targets: ${input.evidenceTargets.join(", ")}`
      : "Evidence targets: none declared.",
    input.assumptions.length > 0
      ? `Assumptions: ${input.assumptions.join(" | ")}`
      : "Assumptions: none recorded.",
    input.outcomes.length > 0 ? `Outcomes: ${input.outcomes.join(" | ")}` : "Outcomes: none yet.",
    input.fabricationNotes.length > 0
      ? `Fabrication notes: ${input.fabricationNotes.join(" | ")}`
      : "Fabrication notes: none yet.",
    input.provenanceNotes.length > 0
      ? `Provenance: ${input.provenanceNotes.join(" | ")}`
      : "Provenance: no notes.",
    input.executionTrace && input.executionTrace.length > 0
      ? `Execution trace: ${input.executionTrace.join(" | ")}`
      : "Execution trace: no staged updates recorded.",
  ];

  return {
    created_at: new Date().toISOString(),
    doc_artifact: {
      kind: input.kind,
      title: input.title,
      objective: input.objective,
      body: sections.join("\n"),
      evidence_targets: [...input.evidenceTargets],
      assumptions: [...input.assumptions],
      outcomes: [...input.outcomes],
      fabrication_notes: [...input.fabricationNotes],
      provenance_notes: [...input.provenanceNotes],
      execution_trace: [...(input.executionTrace ?? [])],
    },
  };
}
