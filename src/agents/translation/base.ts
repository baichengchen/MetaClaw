/**
 * translation/base.ts
 * -------------------
 * Shared contract for software-specific translation sub-agents.
 *
 * A translation sub-agent takes a *normalised* 3D geometric description
 * (see `StandardGeometry`) and emits the command/script text that a
 * particular simulator. Artifacts may be executable or review-only; callers
 * must honor metadata warnings and the production engine boundary.
 *
 * This decouples "what the user wants to build" from "how each tool
 * expects to be driven", so the orchestrator does not need to know
 * PyAEDT syntax, Octave FDTD syntax, or TMM YAML keys.
 */

// ─────────────────────────────────────────────────────────────────────────────
// Normalised geometry description
// ─────────────────────────────────────────────────────────────────────────────

/** Supported simulator backends a translator can target. */
export type SimulatorTarget =
  | "hfss"
  | "tmm"
  | "openems"
  | "witwin"
  | "ansys_aedt"
  | "comsol"
  | "remcom_xfdtd";

/** Primitive cell shapes we currently understand. */
export type UnitCellShape =
  | "rectangular_patch"
  | "split_ring"
  | "cross_dipole"
  | "mushroom"
  | "custom";

/**
 * Array layout for repeating a unit cell.
 *
 * For metasurfaces we almost always need to know how many cells tile in
 * each direction, and whether every cell shares the same geometry
 * (uniform) or carries per-cell overrides (phase maps, etc.).
 */
export type ArrayLayout = {
  /** Number of cells along X (columns). */
  nx: number;
  /** Number of cells along Y (rows). */
  ny: number;
  /** Centre-to-centre spacing in mm. If omitted, equals cellSize. */
  pitchMm?: number;
  /**
   * If present, one numeric override per cell, row-major. Length must
   * equal nx * ny. Meant for phase maps, amplitude maps, rotation, …
   */
  perCell?: number[];
  /** What `perCell[i]` semantically is (e.g. "phase_deg", "rot_deg"). */
  perCellField?: "phase_deg" | "amplitude" | "rotation_deg";
};

export type GeometryMaterials = {
  substrate?: {
    /** Human-readable catalog name; electromagnetic properties remain explicit. */
    name: string;
    relativePermittivity?: number;
    lossTangent?: number;
  };
  conductor?: {
    name: "copper" | "aluminum" | "gold" | "silver" | "pec";
    conductivitySiemensPerM?: number;
  };
};

export type GeometryOutputRequest =
  | "s_parameters"
  | "near_field_e"
  | "near_field_h"
  | "far_field"
  | "surface_current"
  | "field_profile";

/**
 * Normalised geometry — the only shape a translator ever sees.
 *
 * Everything is in *millimetres* and *GHz* unless the field name says
 * otherwise. Translators are responsible for converting to whatever
 * units their backend prefers.
 */
export type StandardGeometry = {
  /** Optional explicit unit sentinel. If supplied, only this canonical system is valid. */
  unitSystem?: { length: "mm"; frequency: "GHz"; angle: "deg" };

  /** Skill key this geometry is derived from (e.g. "millimirror"). */
  skillKey: string;

  /** Operating frequency in GHz. */
  frequencyGhz: number;

  /** Unit-cell dimensions in mm. */
  cellWidthMm: number;
  cellHeightMm: number;

  /** Substrate parameters. */
  substrateEr: number;
  substrateThicknessMm: number;

  /** Optional named materials/properties that must agree with the numeric fields above. */
  materials?: GeometryMaterials;

  /** Copper/metal thickness in mm (optional — defaults per translator). */
  metalThicknessMm?: number;

  /** Cell geometry family. */
  shape: UnitCellShape;

  /**
   * Free-form shape parameters (width, gap, arm-length, …).
   * Keys are translator-known names; values are mm or degrees.
   */
  shapeParams: Record<string, number>;

  /** Array tiling. For a single-cell simulation, use nx=ny=1. */
  layout: ArrayLayout;

  /** Optional solver hints — translators may ignore unsupported keys. */
  solverHints?: {
    meshDensity?: "coarse" | "normal" | "fine";
    sweepStartGhz?: number;
    sweepStopGhz?: number;
    sweepPoints?: number;
    absorbingBoundary?: boolean;
  };

  /** Explicit outputs requested by the user; translators must not silently drop these. */
  requestedOutputs?: GeometryOutputRequest[];
};

// ─────────────────────────────────────────────────────────────────────────────
// Translator output
// ─────────────────────────────────────────────────────────────────────────────

/** Result of translating a StandardGeometry into backend-specific input. */
export type TranslationArtifact = {
  target: SimulatorTarget;
  /**
   * Primary representation. Interpretation depends on `kind`:
   *   - `engine_command`: a string to hand to `engine.executeInstruction`
   *   - `script`:         a multi-line script or review-only source draft
   *   - `params`:         a JSON-serialisable parameter bag
   */
  kind: "engine_command" | "script" | "params";
  payload: string;
  /** Extra metadata the orchestrator or logs may want to surface. */
  metadata: {
    unitsNote?: string;
    paramCount: number;
    arrayCellCount: number;
    estimatedSolveTimeSec?: number;
    warnings: string[];
    /**
     * Required before a legacy string command may cross the engine boundary.
     * It binds the otherwise ambiguous `simulate <skill>` shorthand to the
     * reviewed solver selected by the translation policy. Script/parameter
     * artifacts are never dispatchable through this binding.
     */
    executionBinding?: {
      interface: "metaclaw_console_simulate_v1";
      engine: "hfss" | "tmm";
      skillKey: string;
    };
    /** Present only for output produced from the canonical construction graph. */
    canonicalContract?: {
      schemaVersion: "1.0";
      modelBindingFormat: "metaclaw.canonical-model-binding/2";
      modelSha256: string;
      capabilityProfileVersion: "1.0";
      exact: true;
      artifactStage: "deterministic_source" | "native_project";
      adapterReadiness: {
        nativeLaunchCertified: boolean;
        requestedOutputsParsedCertified: boolean;
        scientificValidationCertified: boolean;
      };
    };
  };
};

// ─────────────────────────────────────────────────────────────────────────────
// Translator contract
// ─────────────────────────────────────────────────────────────────────────────

export interface TranslationSubAgent {
  readonly target: SimulatorTarget;

  /** Quick syntactic/semantic check before we commit to translating. */
  canHandle(geometry: StandardGeometry): { ok: true } | { ok: false; reason: string };

  /**
   * Produce the backend-specific artifact.
   *
   * Synchronous translators (deterministic, no LLM) return the artifact
   * directly; LLM-backed translators return a Promise. The registry
   * always awaits, so call sites do not need to care which is which.
   */
  translate(
    geometry: StandardGeometry,
  ): TranslationArtifact | Promise<TranslationArtifact>;
}

/**
 * Additive production contract for translators that can preserve the canonical
 * CAD/material/study graph. Legacy translators intentionally do not implement
 * this interface and therefore fail closed for arbitrary-project generation.
 */
export interface CanonicalTranslationSubAgent extends TranslationSubAgent {
  readonly canonicalCapabilities: import("../ir/canonical/contract.js").CanonicalSolverCapabilities;

  translateCanonical(
    model: import("../ir/canonical/contract.js").CanonicalSimulationModel,
  ): TranslationArtifact | Promise<TranslationArtifact>;
}

export function isCanonicalTranslationSubAgent(
  agent: TranslationSubAgent,
): agent is CanonicalTranslationSubAgent {
  const candidate = agent as Partial<CanonicalTranslationSubAgent>;
  return candidate.canonicalCapabilities !== undefined && typeof candidate.translateCanonical === "function";
}

// ─────────────────────────────────────────────────────────────────────────────
// Small helpers shared across concrete translators
// ─────────────────────────────────────────────────────────────────────────────

/** Flatten `shapeParams` into `key=value` tokens suitable for CLI dispatch. */
export function flattenShapeParams(params: Record<string, number>): string[] {
  return Object.entries(params).map(([k, v]) => `${k}=${v}`);
}

/** Return the total number of unit cells in the array. */
export function arrayCellCount(layout: ArrayLayout): number {
  return Math.max(1, layout.nx) * Math.max(1, layout.ny);
}
