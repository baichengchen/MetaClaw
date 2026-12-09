import { describe, expect, it } from "vitest";
import { createReviewRecord, deriveReviewVerdict, isPromotionBlocked } from "../metaclaw-workflow/review.js";

describe("MetaClaw reviewer", () => {
  it("returns pass when evidence is complete and there are no warnings", () => {
    const verdict = deriveReviewVerdict({
      evidenceTargets: [{ key: "s_parameters", kind: "s_parameters", description: "S", required: true }],
      evidenceSatisfied: ["s_parameters"],
      fabricationReady: true,
      simulationArtifact: {
        status: "completed",
        skill_key: "millimirror",
        skill_label: "MilliMirror",
        routed: true,
        executed: true,
        csv_file: "out.csv",
        report_dir: "reports",
        duration_ms: 1,
        notes: [],
      },
    });

    expect(verdict).toBe("pass");
  });

  it("returns conditional_pass when required evidence is missing", () => {
    const review = createReviewRecord(
      "reviewer_ta",
      {
        evidenceTargets: [{ key: "report_csv", kind: "report_csv", description: "CSV", required: true }],
        evidenceSatisfied: [],
        fabricationReady: true,
      },
      ["paper_summary"],
    );

    expect(review.review_verdict).toBe("conditional_pass");
  });

  it("returns fail on critical findings and blocks promotion", () => {
    const review = createReviewRecord(
      "reviewer_ta",
      {
        findings: [{ severity: "critical", message: "No design family matched." }],
        evidenceTargets: [],
        evidenceSatisfied: [],
      },
      [],
    );

    expect(review.review_verdict).toBe("fail");
    expect(isPromotionBlocked(review)).toBe(true);
  });

  it("records reviewer independence from the simulation operator", () => {
    const review = createReviewRecord(
      "reviewer_ta",
      {
        evidenceTargets: [],
        evidenceSatisfied: [],
      },
      ["simulation_artifact"],
      {
        reviewStage: "post_simulation_gate",
        independentFrom: ["simulation_operator"],
      },
    );

    expect(review.review_stage).toBe("post_simulation_gate");
    expect(review.independent_from).toContain("simulation_operator");
  });

  it("returns escalate on contradictions", () => {
    const verdict = deriveReviewVerdict({
      contradictions: ["Two family candidates tied."],
      evidenceTargets: [],
      evidenceSatisfied: [],
    });

    expect(verdict).toBe("escalate");
  });
});
