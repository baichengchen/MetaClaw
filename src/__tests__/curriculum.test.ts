import { describe, expect, it } from "vitest";
import { decidePromotion } from "../metaclaw-workflow/curriculum.js";

describe("MetaClaw curriculum", () => {
  it("promotes to public when review, evidence, fabrication, and execution all pass", () => {
    const promotion = decidePromotion({
      review: {
        reviewer_role: "reviewer_ta",
        created_at: new Date().toISOString(),
        review_stage: "post_simulation_gate",
        independent_from: ["simulation_operator"],
        review_verdict: "pass",
        summary: "ok",
        findings: [],
        evidence_checked: [],
        blocking_issues: [],
        requires_human_review: false,
      },
      evidenceCoverage: 0.95,
      fabricationReady: true,
      simulationExecuted: true,
    });

    expect(promotion.promotion).toBe("public");
  });

  it("keeps catalog_only on weak evidence or missing fabrication readiness", () => {
    const promotion = decidePromotion({
      review: {
        reviewer_role: "reviewer_ta",
        created_at: new Date().toISOString(),
        review_stage: "post_simulation_gate",
        independent_from: ["simulation_operator"],
        review_verdict: "conditional_pass",
        summary: "needs more",
        findings: [],
        evidence_checked: [],
        blocking_issues: [],
        requires_human_review: false,
      },
      evidenceCoverage: 0.5,
      fabricationReady: false,
      simulationExecuted: false,
    });

    expect(promotion.promotion).toBe("catalog_only");
  });

  it("keeps conditional_pass catalog_only even when evidence is otherwise strong", () => {
    const promotion = decidePromotion({
      review: {
        reviewer_role: "reviewer_ta",
        created_at: new Date().toISOString(),
        review_stage: "post_simulation_gate",
        independent_from: ["simulation_operator"],
        review_verdict: "conditional_pass",
        summary: "needs a final manual confirmation",
        findings: [],
        evidence_checked: [],
        blocking_issues: [],
        requires_human_review: false,
      },
      evidenceCoverage: 0.95,
      fabricationReady: true,
      simulationExecuted: true,
    });

    expect(promotion.promotion).toBe("catalog_only");
    expect(promotion.rationale.join(" ")).toContain("does not clear");
  });
});
