/**
 * translation/comsol-translator.ts
 * --------------------------------
 * LLM-driven review aid for COMSOL Multiphysics. It emits a draft Java
 * Application Builder source file; production execution instead requires a
 * validated multiphysics problem and a reviewed MPH template.
 */

import type { LlmClient } from "../shared/llm-client.js";
import {
  arrayCellCount,
  type StandardGeometry,
  type TranslationArtifact,
  type TranslationSubAgent,
} from "./base.js";
import { buildComsolPrompt } from "./llm-prompts.js";

export class ComsolTranslator implements TranslationSubAgent {
  readonly target = "comsol" as const;

  constructor(private readonly llm: LlmClient) {}

  canHandle(geometry: StandardGeometry): { ok: true } | { ok: false; reason: string } {
    if (geometry.frequencyGhz <= 0) return { ok: false, reason: "frequencyGhz must be positive" };
    return { ok: true };
  }

  async translate(geometry: StandardGeometry): Promise<TranslationArtifact> {
    const prompt = buildComsolPrompt(geometry);
    const warnings: string[] = [
      "LLM-generated COMSOL Java is a review-only draft; the production runner requires a reviewed MPH template.",
    ];
    let payload: string;
    try {
      payload = await this.llm.query(prompt);
    } catch {
      payload = "// LLM translation unavailable; no executable source was produced.\n";
      warnings.push("LLM call failed — payload is a stub comment, not a runnable Java source.");
    }
    return {
      target: this.target,
      kind: "script",
      payload,
      metadata: {
        unitsNote: "COMSOL Java; lengths=mm, frequency=GHz",
        paramCount: Object.keys(geometry.shapeParams).length + 5,
        arrayCellCount: arrayCellCount(geometry.layout),
        estimatedSolveTimeSec: estimateComsolSolveSec(geometry),
        warnings,
      },
    };
  }
}

function estimateComsolSolveSec(geometry: StandardGeometry): number {
  // COMSOL FEM is similar to HFSS in cost — slightly slower per cell
  // because of the symbolic-PDE assembly overhead.
  const n = arrayCellCount(geometry.layout);
  return Math.round(75 * (1 + Math.log2(Math.max(1, n)) * 0.3));
}
