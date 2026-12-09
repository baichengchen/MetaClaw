/**
 * Fail-closed compatibility adapter for the legacy metasurface DTO.
 *
 * TMM remains available through config-bound TMM skills. `StandardGeometry`
 * does not carry an ordered layer stack, dielectric endpoints, fill-fraction
 * semantics, or thickness-budget contract, so translating it into TMM would
 * require scientifically unsafe inference.
 */

import type {
  StandardGeometry,
  TranslationArtifact,
  TranslationSubAgent,
} from "./base.js";


export class TmmTranslator implements TranslationSubAgent {
  readonly target = "tmm" as const;

  canHandle(_geometry: StandardGeometry): { ok: false; reason: string } {
    return {
      ok: false,
      reason:
        "legacy StandardGeometry has no explicit ordered layer-stack contract; " +
        "use a reviewed config-bound TMM skill",
    };
  }

  translate(_geometry: StandardGeometry): TranslationArtifact {
    throw new Error(
      "TMM translation from StandardGeometry is disabled; use a reviewed config-bound TMM skill.",
    );
  }
}
