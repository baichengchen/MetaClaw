import { dumps } from "../../utils/yaml-codec.mjs";
/**
 * translation/registry.ts
 * -----------------------
 * Dispatch table for translation sub-agents.
 *
 * The orchestrator asks the registry: "I have this StandardGeometry —
 * which simulator should it run on, and what's the translated payload?".
 * The registry can be queried by explicit target (e.g. "use HFSS") or
 * by a routing policy ("pick the cheapest backend that can handle this").
 */

import {
  isCanonicalTranslationSubAgent,
  type SimulatorTarget,
  type StandardGeometry,
  type TranslationArtifact,
  type TranslationSubAgent,
} from "./base.js";
import {
  CanonicalCapabilityError,
  canonicalizeSimulationModel,
  canonicalSimulationModelSha256,
  CANONICAL_MODEL_BINDING,
  negotiateCanonicalCapabilities,
  type CanonicalSimulationModel,
  type CanonicalSolverCapabilities,
  type CapabilityNegotiation,
} from "../ir/canonical/contract.js";
import { HfssTranslator } from "./hfss-translator.js";
import { TmmTranslator } from "./tmm-translator.js";
import { OpenEmsTranslator } from "./openems-translator.js";
import { AnsysAedtTranslator } from "./ansys-aedt-translator.js";
import { ComsolTranslator } from "./comsol-translator.js";
import { RemcomXfdtdTranslator } from "./remcom-xfdtd-translator.js";
import type { LlmClient } from "../shared/llm-client.js";
import {
  GeometryValidationError,
  validateGeometryForTarget,
} from "./validation.js";

export type RoutingPolicy = "cheapest" | "highest-fidelity" | "explicit" | "third-party";

export type RoutingDecision = {
  target: SimulatorTarget;
  artifact: TranslationArtifact;
  rationale: string;
};

export class TranslationRegistry {
  private readonly translators = new Map<SimulatorTarget, TranslationSubAgent>();

  constructor(translators?: TranslationSubAgent[]) {
    const list = translators ?? [
      new HfssTranslator(),
      new TmmTranslator(),
      new OpenEmsTranslator(),
    ];
    for (const t of list) {
      this.translators.set(t.target, t);
    }
  }

  /** Register a translator. Replacement is an explicit trusted-code action. */
  register(agent: TranslationSubAgent, options: { replace?: boolean } = {}): void {
    if (this.translators.has(agent.target) && options.replace !== true) {
      throw new Error(`Translator for target "${agent.target}" is already registered`);
    }
    this.translators.set(agent.target, agent);
  }

  /**
   * Convenience: install all three LLM-backed third-party translators
   * (Ansys AEDT, COMSOL, Remcom XFdtd) bound to one shared LlmClient.
   * Tests pass a FakeLlmClient; production passes DefaultLlmClient.
   */
  attachLlmTranslators(llm: LlmClient): void {
    this.register(new AnsysAedtTranslator(llm));
    this.register(new ComsolTranslator(llm));
    this.register(new RemcomXfdtdTranslator(llm));
  }

  /** List every registered target. Useful for status/debug screens. */
  listTargets(): SimulatorTarget[] {
    return Array.from(this.translators.keys());
  }

  /** List only adapters that explicitly implement exact canonical translation. */
  listCanonicalTargets(): SimulatorTarget[] {
    return [...this.translators.values()]
      .filter(isCanonicalTranslationSubAgent)
      .map((translator) => translator.target);
  }

  /** Return the immutable capability declaration for one canonical adapter. */
  canonicalCapabilitiesFor(target: SimulatorTarget): CanonicalSolverCapabilities | null {
    const translator = this.translators.get(target);
    if (!translator || !isCanonicalTranslationSubAgent(translator)) return null;
    return structuredClone(translator.canonicalCapabilities);
  }

  /**
   * Read-only compatibility check. A missing canonical hook is reported as an
   * unsupported project-generation boundary rather than inferred from a legacy
   * `canHandle()` result.
   */
  negotiateCanonicalFor(
    target: SimulatorTarget,
    model: CanonicalSimulationModel,
  ): CapabilityNegotiation {
    const translator = this.translators.get(target);
    if (!translator || !isCanonicalTranslationSubAgent(translator)) {
      return {
        compatible: false,
        exact: false,
        issues: [{
          path: "$",
          code: "unsupported",
          feature: "canonical_project_generation",
          message: `target ${target} has no canonical translation hook`,
        }],
      };
    }
    if (translator.canonicalCapabilities.target !== target) {
      return {
        compatible: false,
        exact: false,
        issues: [{
          path: "$.capabilities.target",
          code: "invalid_capability_profile",
          feature: "target_identity",
          message: `capability target ${dumps(translator.canonicalCapabilities.target).trimEnd()} does not match ${dumps(target).trimEnd()}`,
        }],
      };
    }
    return negotiateCanonicalCapabilities(model, translator.canonicalCapabilities);
  }

  /**
   * Translate a complete canonical project only after exact, fail-closed
   * capability negotiation. The adapter receives deterministic topological
   * ordering and the returned artifact is bound to that model's SHA-256.
   */
  async translateCanonicalFor(
    target: SimulatorTarget,
    model: CanonicalSimulationModel,
  ): Promise<TranslationArtifact> {
    const translator = this.translators.get(target);
    if (!translator) throw new Error(`No translator registered for target "${target}"`);
    if (!isCanonicalTranslationSubAgent(translator)) {
      throw new CanonicalCapabilityError(target, [{
        path: "$",
        code: "unsupported",
        feature: "canonical_project_generation",
        message: "translator implements only the legacy metasurface DTO",
      }]);
    }
    const canonical = canonicalizeSimulationModel(model);
    const negotiation = this.negotiateCanonicalFor(target, canonical);
    if (!negotiation.compatible) throw new CanonicalCapabilityError(target, negotiation.issues);
    const artifact = validateTranslationArtifact(
      target,
      await translator.translateCanonical(canonical),
    );
    const requestedOutputs = new Set(canonical.studies.flatMap((study) => study.outputs));
    const lifecycle = translator.canonicalCapabilities.lifecycle;
    return {
      ...artifact,
      metadata: {
        ...artifact.metadata,
        canonicalContract: {
          schemaVersion: canonical.schema.version,
          modelSha256: canonicalSimulationModelSha256(canonical),
          modelBindingFormat: CANONICAL_MODEL_BINDING,
          capabilityProfileVersion: translator.canonicalCapabilities.profileVersion,
          exact: true,
          artifactStage: translator.canonicalCapabilities.projectGeneration === "native_project"
            ? "native_project"
            : "deterministic_source",
          adapterReadiness: {
            nativeLaunchCertified: lifecycle.nativeLaunch.status === "certified",
            requestedOutputsParsedCertified: [...requestedOutputs].every(
              (output) => lifecycle.outputParsing[output]?.status === "certified",
            ),
            scientificValidationCertified: lifecycle.scientificValidation.status === "certified",
          },
        },
      },
    };
  }

  /**
   * Translate for an explicit target. Throws if the target is unknown or
   * cannot handle the supplied geometry. Always async because some
   * translators are LLM-backed.
   */
  async translateFor(
    target: SimulatorTarget,
    geometry: StandardGeometry,
  ): Promise<TranslationArtifact> {
    const validationIssues = validateGeometryForTarget(target, geometry);
    if (validationIssues.length > 0) {
      throw new GeometryValidationError(
        `${target} translator rejected ambiguous or unsupported geometry`,
        validationIssues,
      );
    }
    const t = this.translators.get(target);
    if (!t) {
      throw new Error(`No translator registered for target "${target}"`);
    }
    const check = t.canHandle(geometry);
    if (!check.ok) {
      throw new Error(`${target} translator cannot handle geometry: ${check.reason}`);
    }
    return validateTranslationArtifact(target, await t.translate(geometry), geometry);
  }

  /**
   * Policy-driven routing. Returns the chosen target, the translated
   * artifact, and a human-readable rationale.
   *
   *   - "cheapest": inspect TMM, HFSS, then OpenEMS. Retired legacy
   *                   translators fail closed; the OpenEMS artifact remains
   *                   a review-only script and is not dispatchable.
   *   - "highest-fidelity": inspect HFSS first, then the review-only OpenEMS
   *                         scaffold, then TMM. Scientific execution uses the
   *                         canonical translation/control-plane route instead.
   *   - "third-party": prefer a third-party suite (Ansys / COMSOL /
   *                     Remcom) when one is registered. Falls back to
   *                     the cheapest in-house translator. Useful for
   *                     export-only flows.
   *
   * The new LLM-backed targets (ansys_aedt, comsol, remcom_xfdtd)
   * are NOT in the default order arrays — they have to be explicitly
   * routed to (via translateFor) or selected with policy="third-party".
   */
  async route(
    geometry: StandardGeometry,
    policy: RoutingPolicy = "cheapest",
  ): Promise<RoutingDecision> {
    if (policy === "explicit") {
      throw new Error('Routing policy "explicit" requires translateFor(target, geometry)');
    }
    const order: SimulatorTarget[] =
      policy === "highest-fidelity"
        ? ["hfss", "openems", "tmm"]
        : policy === "third-party"
        ? ["ansys_aedt", "comsol", "remcom_xfdtd", "hfss", "openems", "tmm"]
        : ["tmm", "hfss", "openems"];

    const reasons: string[] = [];
    for (const target of order) {
      const t = this.translators.get(target);
      if (!t) {
        reasons.push(`${target}: not registered`);
        continue;
      }
      const validationIssues = validateGeometryForTarget(target, geometry);
      if (validationIssues.length > 0) {
        reasons.push(
          `${target}: ${validationIssues
            .map((issue) => `${issue.path} ${issue.message}`)
            .join("; ")}`,
        );
        continue;
      }
      const check = t.canHandle(geometry);
      if (!check.ok) {
        reasons.push(`${target}: ${check.reason}`);
        continue;
      }
      const artifact = validateTranslationArtifact(target, await t.translate(geometry), geometry);
      return {
        target,
        artifact,
        rationale:
          `policy=${policy} → ${target} ` +
          `(est. ${artifact.metadata.estimatedSolveTimeSec ?? "?"}s; ` +
          `${artifact.metadata.arrayCellCount} cell(s))`,
      };
    }

    throw new Error(
      `No translator could handle geometry. Tried:\n  ${reasons.join("\n  ")}`,
    );
  }
}

const MAX_TRANSLATION_PAYLOAD_CHARS = 2 * 1024 * 1024;
const MAX_TRANSLATION_WARNINGS = 64;

/** Validate the untrusted edge of every translator, including LLM-backed ones. */
function validateTranslationArtifact(
  target: SimulatorTarget,
  value: TranslationArtifact,
  geometry?: StandardGeometry,
): TranslationArtifact {
  if (!value || typeof value !== "object") {
    throw new Error(`${target} translator returned no artifact`);
  }
  if (value.target !== target) {
    throw new Error(`Translator target mismatch: expected ${target}, received ${String(value.target)}`);
  }
  if (!(["engine_command", "script", "params"] as const).includes(value.kind)) {
    throw new Error(`${target} translator returned an unsupported artifact kind`);
  }
  if (
    typeof value.payload !== "string" ||
    value.payload.length === 0 ||
    value.payload.length > MAX_TRANSLATION_PAYLOAD_CHARS ||
    value.payload.includes("\0")
  ) {
    throw new Error(`${target} translator returned an invalid or oversized payload`);
  }
  const metadata = value.metadata;
  if (!metadata || typeof metadata !== "object") {
    throw new Error(`${target} translator returned no artifact metadata`);
  }
  if (!Number.isSafeInteger(metadata.paramCount) || metadata.paramCount < 0) {
    throw new Error(`${target} translator returned an invalid parameter count`);
  }
  if (!Number.isSafeInteger(metadata.arrayCellCount) || metadata.arrayCellCount < 1) {
    throw new Error(`${target} translator returned an invalid array-cell count`);
  }
  if (
    metadata.estimatedSolveTimeSec !== undefined &&
    (!Number.isFinite(metadata.estimatedSolveTimeSec) || metadata.estimatedSolveTimeSec < 0)
  ) {
    throw new Error(`${target} translator returned an invalid solve-time estimate`);
  }
  if (
    !Array.isArray(metadata.warnings) ||
    metadata.warnings.length > MAX_TRANSLATION_WARNINGS ||
    metadata.warnings.some(
      (warning) => typeof warning !== "string" || warning.length > 1_024 || /[\u0000]/.test(warning),
    )
  ) {
    throw new Error(`${target} translator returned invalid warnings`);
  }
  if (geometry) {
    const expectedCells = geometry.layout.nx * geometry.layout.ny;
    if (metadata.arrayCellCount !== expectedCells) {
      throw new Error(`${target} translator array-cell count is not bound to the request`);
    }
  }
  if (value.kind === "engine_command") {
    const binding = metadata.executionBinding;
    if (
      !geometry ||
      (target !== "hfss" && target !== "tmm") ||
      binding?.interface !== "metaclaw_console_simulate_v1" ||
      binding.engine !== target ||
      binding.skillKey !== geometry.skillKey
    ) {
      throw new Error(`${target} command artifact has no exact execution binding`);
    }
    const prefix = `simulate ${geometry.skillKey} `;
    const engineToken = new RegExp(`(?:^|\\s)engine=${target}(?:\\s|$)`);
    if (
      value.payload.includes("\n") ||
      value.payload.includes("\r") ||
      !value.payload.startsWith(prefix) ||
      !engineToken.test(value.payload)
    ) {
      throw new Error(`${target} command payload does not match its execution binding`);
    }
  }
  return value;
}
