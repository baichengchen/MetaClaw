import type { PromotionRecord, ReviewRecord } from "./protocol.js";

export type PromotionInput = {
  review: ReviewRecord;
  evidenceCoverage: number;
  fabricationReady: boolean;
  simulationExecuted: boolean;
};

function clampCoverage(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

export function decidePromotion(input: PromotionInput): PromotionRecord {
  const evidenceCoverage = clampCoverage(input.evidenceCoverage);
  const rationale: string[] = [];
  let promotion: PromotionRecord["promotion"] = "public";

  if (input.review.review_verdict !== "pass") {
    promotion = "catalog_only";
    rationale.push(`Review verdict ${input.review.review_verdict} does not clear the public-promotion gate.`);
  }
  if (evidenceCoverage < 0.8) {
    promotion = "catalog_only";
    rationale.push(`Evidence coverage ${evidenceCoverage.toFixed(2)} is below the 0.80 threshold.`);
  }
  if (!input.fabricationReady) {
    promotion = "catalog_only";
    rationale.push("Fabrication readiness is not yet established.");
  }
  if (!input.simulationExecuted) {
    promotion = "catalog_only";
    rationale.push("No completed simulation artifact is available yet.");
  }
  if (rationale.length === 0) {
    rationale.push("Review, evidence coverage, fabrication readiness, and execution all meet promotion criteria.");
  }

  return {
    created_at: new Date().toISOString(),
    promotion,
    rationale,
    evidence_coverage: evidenceCoverage,
    fabrication_ready: input.fabricationReady,
  };
}
