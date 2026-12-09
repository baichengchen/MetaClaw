/**
 * Fail-closed geometry translator for Remcom XFdtd.
 *
 * MetaClaw previously prompted an LLM to invent an "XStream Python API" and
 * labelled the result runnable. MetaClaw now has a validated execution
 * boundary for an existing XFdtd-generated Simulation/Run directory, but it
 * still has no validated contract for converting arbitrary geometry into an
 * XFdtd project or generating native solver input. Keep this translator
 * unavailable and direct callers to the existing-project profile.
 */

import type { LlmClient } from "../shared/llm-client.js";
import type {
  StandardGeometry,
  TranslationArtifact,
  TranslationSubAgent,
} from "./base.js";

export class RemcomXfdtdTranslator implements TranslationSubAgent {
  readonly target = "remcom_xfdtd" as const;

  constructor(_llm: LlmClient) {}

  canHandle(geometry: StandardGeometry): { ok: true } | { ok: false; reason: string } {
    if (geometry.frequencyGhz <= 0) {
      return { ok: false, reason: "frequencyGhz must be positive" };
    }
    return {
      ok: false,
      reason:
        "geometry-to-XFdtd generation is unsupported; use remcom_xfdtd_nearfield with an existing XFdtd-generated Simulation/Run directory",
    };
  }

  async translate(geometry: StandardGeometry): Promise<TranslationArtifact> {
    void geometry;
    throw new Error(
      "Remcom XFdtd translation is disabled: MetaClaw can execute reviewed generated input but cannot create or modify an XFdtd project.",
    );
  }
}
