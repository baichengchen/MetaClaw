/**
 * Fail-closed adapter for the retired one-line HFSS translation surface.
 *
 * A `StandardGeometry` does not define the complete canonical project
 * contract required for HFSS: stable topology selections, material models,
 * excitations, boundaries, mesh, studies, requested outputs, runtime
 * identity, and evidence policy. Authoritative HFSS execution therefore uses
 * canonical IR -> hash-bound SimIR, never this legacy DTO.
 */

import type {
  StandardGeometry,
  TranslationArtifact,
  TranslationSubAgent,
} from "./base.js";


export class HfssTranslator implements TranslationSubAgent {
  readonly target = "hfss" as const;

  canHandle(_geometry: StandardGeometry): { ok: false; reason: string } {
    return {
      ok: false,
      reason:
        "legacy StandardGeometry cannot preserve the canonical HFSS project contract; " +
        "use canonical IR and the hash-bound HFSS SimIR runner",
    };
  }

  translate(_geometry: StandardGeometry): TranslationArtifact {
    throw new Error(
      "One-line legacy HFSS translation is disabled; use canonical IR and HFSS SimIR.",
    );
  }
}
