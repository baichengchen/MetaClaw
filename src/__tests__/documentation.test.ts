import { describe, expect, it } from "vitest";
import { createDocumentationArtifact, createLessonSummary } from "../metaclaw-workflow/documentation.js";

describe("MetaClaw documentation", () => {
  it("preserves lesson summary fields", () => {
    const lesson = createLessonSummary({
      objective: "Reproduce millimirror.",
      acceptedDesignFamily: "millimirror",
      keyTakeaways: ["Reuse family anchor."],
      pitfalls: ["Frequency missing."],
      nextActions: ["Run HFSS."],
    });

    expect(lesson.accepted_design_family).toBe("millimirror");
    expect(lesson.key_takeaways).toContain("Reuse family anchor.");
  });

  it("preserves documentation artifact evidence and provenance notes", () => {
    const doc = createDocumentationArtifact({
      kind: "research_note",
      title: "Paper reproduction",
      objective: "Reproduce a paper.",
      evidenceTargets: ["s_parameters", "report_csv"],
      assumptions: ["Floquet ports"],
      outcomes: ["Routed to skill"],
      fabricationNotes: ["PLA substrate"],
      provenanceNotes: ["frequency_ghz: 60 (direct_from_paper)"],
      executionTrace: ["[paper_analysis] Parsed source", "[review_gate] Recorded verdict"],
    });

    expect(doc.doc_artifact.evidence_targets).toEqual(["s_parameters", "report_csv"]);
    expect(doc.doc_artifact.provenance_notes[0]).toContain("direct_from_paper");
    expect(doc.doc_artifact.execution_trace).toHaveLength(2);
  });
});
