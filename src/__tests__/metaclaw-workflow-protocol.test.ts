import { describe, expect, it } from "vitest";
import {
  createProtocolMessage,
  createTaskPacket,
  parseTaskPacket,
  validateTaskPacket,
  withProvenance,
  protocolYaml,
} from "../metaclaw-workflow/protocol.js";

describe("MetaClaw workflow protocol", () => {
  it("creates a task packet with required fields", () => {
    const packet = createTaskPacket({
      objective: "Reproduce the millimirror unit cell.",
      physicsDomain: "rf",
      designFamily: "millimirror",
      sourceDocuments: ["D:/paper.tex"],
      provenance: {
        frequency_ghz: withProvenance(60, "direct_from_paper", "D:/paper.tex"),
      },
    });

    expect(packet.objective).toContain("millimirror");
    expect(packet.physics_domain).toBe("rf");
    expect(packet.design_family).toBe("millimirror");
    expect(packet.evidence_targets).toEqual([]);
    expect(packet.uncertainties).toEqual([]);
    expect(packet.provenance.frequency_ghz?.provenance).toBe("direct_from_paper");
  });

  it("round-trips provenance through YAML and accepts unchanged legacy flow input", () => {
    const packet = createTaskPacket({
      objective: "Test packet",
      provenance: {
        substrate_material: withProvenance("PLA", "inferred", "paper.tex", "detected token"),
      },
    });

    const parsed = parseTaskPacket(protocolYaml(packet));
    expect(parseTaskPacket(JSON.stringify(packet))).toEqual(parsed);
    expect(() => parseTaskPacket("task_id: one\ntask_id: two\n")).toThrow(/Duplicate|duplicate/);
    expect(parsed.provenance.substrate_material?.value).toBe("PLA");
    expect(parsed.provenance.substrate_material?.provenance).toBe("inferred");
  });

  it("fails validation for missing required fields and bad provenance", () => {
    const validation = validateTaskPacket({
      objective: "",
      physics_domain: "rf",
      evidence_targets: [],
      uncertainties: [],
      source_documents: [],
      provenance: {
        bad: { value: "x", provenance: "not_real" as never },
      },
    });

    expect(validation.valid).toBe(false);
    expect(validation.errors.join(" ")).toContain("task_id");
    expect(validation.errors.join(" ")).toContain("created_at");
    expect(validation.errors.join(" ")).toContain("provenance.bad.provenance");
  });

  it("captures typed protocol messages with workflow snapshots", () => {
    const packet = createTaskPacket({
      objective: "Reproduce the millimirror unit cell.",
      physicsDomain: "rf",
      designFamily: "millimirror",
    });

    const message = createProtocolMessage({
      kind: "documentation",
      phase: "paper_analysis",
      actor: "research_engineer",
      message: "Started the live paper record.",
      related: "doc_artifact",
      snapshot: {
        objective: packet.objective,
        physicsDomain: packet.physics_domain,
        designFamily: packet.design_family,
        evidenceTargets: packet.evidence_targets,
        uncertainties: packet.uncertainties,
        solverPlan: null,
        fabConstraints: null,
        reviewVerdict: null,
        promotion: null,
        lessonSummary: null,
        docArtifact: null,
      },
    });

    expect(message.phase).toBe("paper_analysis");
    expect(message.snapshot.objective).toContain("millimirror");
    expect(message.snapshot.review_verdict).toBeNull();
  });
});
