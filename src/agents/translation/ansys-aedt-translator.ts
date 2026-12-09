/**
 * translation/ansys-aedt-translator.ts
 * ------------------------------------
 * LLM-driven translator for Ansys Electronics Desktop / HFSS via PyAEDT.
 *
 * The HFSS in-house translator (hfss-translator.ts) emits a one-line
 * `simulate <skill> k=v ...` engine command and is what MetaClaw uses
 * day-to-day. *This* translator is for the export use case: when a
 * researcher wants to leave MetaClaw and continue work in Ansys, we
 * hand them a complete PyAEDT script.
 *
 * The LLM is the seam that turns StandardGeometry into the script.
 * Tests inject a FakeLlmClient — no live API calls in CI.
 */

import type { LlmClient } from "../shared/llm-client.js";
import {
  arrayCellCount,
  type StandardGeometry,
  type TranslationArtifact,
  type TranslationSubAgent,
} from "./base.js";
import { buildAnsysAedtPrompt } from "./llm-prompts.js";

export class AnsysAedtTranslator implements TranslationSubAgent {
  readonly target = "ansys_aedt" as const;

  constructor(private readonly llm: LlmClient) {}

  canHandle(geometry: StandardGeometry): { ok: true } | { ok: false; reason: string } {
    if (geometry.frequencyGhz <= 0) {
      return { ok: false, reason: "frequencyGhz must be positive" };
    }
    if (geometry.cellWidthMm <= 0 || geometry.cellHeightMm <= 0) {
      return { ok: false, reason: "cell dimensions must be positive" };
    }
    return { ok: true };
  }

  async translate(geometry: StandardGeometry): Promise<TranslationArtifact> {
    const prompt = buildAnsysAedtPrompt(geometry);
    const warnings: string[] = [
      "LLM-generated PyAEDT is a review-only draft; the production HFSS path requires validated SimIR and the HfssPyaedtAdapter runner.",
    ];
    let payload: string;
    try {
      payload = await this.llm.query(prompt);
    } catch {
      payload = "# LLM translation unavailable; no executable source was produced.\n";
      warnings.push("LLM call failed — payload contains a stub comment, not a runnable script.");
    }
    return {
      target: this.target,
      kind: "script",
      payload,
      metadata: {
        unitsNote: "PyAEDT script; lengths=mm, frequency=GHz",
        paramCount: Object.keys(geometry.shapeParams).length + 5,
        arrayCellCount: arrayCellCount(geometry.layout),
        estimatedSolveTimeSec: estimateAnsysSolveSec(geometry),
        warnings,
      },
    };
  }
}

function estimateAnsysSolveSec(geometry: StandardGeometry): number {
  // Same heuristic family as hfss-translator but a touch more
  // conservative: an exported PyAEDT run typically uses adaptive
  // meshing on a fresh project, which usually solves slower than the
  // in-house HFSS skill's pre-tuned setup.
  const n = arrayCellCount(geometry.layout);
  const base = 60;
  const arrayMult = 1 + Math.log2(Math.max(1, n)) * 0.3;
  return Math.round(base * arrayMult);
}
