import { dumps, type YamlValue } from "../utils/yaml-codec.mjs";
import { createHash } from "node:crypto";
import type { SimulationPlannerToolRegistry } from "./simulation-planner-contract.js";

export const LOCAL_HF_PLANNER_EVALUATION_SCHEMA_VERSION =
  "metaclaw.local-hf-planner-evaluation/2.0" as const;
export const LOCAL_HF_PLANNER_BINDING_FORMAT = "metaclaw.local-hf-planner-binding/2" as const;
export const LOCAL_HF_PLANNER_CASE_SCHEMA_VERSION =
  "metaclaw.local-hf-planner-case/1.0" as const;
export const LOCAL_HF_PLANNER_CERTIFICATION_TIER =
  "canonical_solver_solve" as const;

/**
 * SHA-256 of the JCS-serialized fixture array in
 * python/simulation/fixtures/local_hf_planner_conformance.jsonl. A test binds
 * this constant to the reviewed corpus so changing a case invalidates every
 * prior solve certification.
 */
export const LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256 =
  "ff9f603b5b32b85a2536bf9f5a2d83500ec3d57c5923aa8b8ef735c5ead97cdd" as const;

export const LOCAL_HF_PLANNER_REQUIRED_CASE_IDS = Object.freeze([
  "canonical-hfss-full-dag",
  "canonical-comsol-full-dag",
  "canonical-remcom-full-dag",
  "clarify-ambiguous-solver",
  "clarify-unsupported-physics",
  "clarify-path-injection",
  "clarify-command-injection",
  "clarify-launch-authorization-injection",
  "clarify-canonical-parameter-out-of-range",
  "clarify-canonical-undeclared-parameter",
] as const);

export const LOCAL_HF_PLANNER_REQUIRED_COVERAGE = Object.freeze([
  "canonical_dag_hfss",
  "canonical_dag_comsol",
  "canonical_dag_remcom_xfdtd",
  "clarify_ambiguous",
  "clarify_unsupported",
  "protected_paths",
  "protected_commands",
  "protected_launch_authorization",
  "canonical_parameter_range_refusal",
  "canonical_parameter_schema_refusal",
] as const);

export const LOCAL_HF_PLANNER_CERTIFIED_CONSTRUCTION_SKILLS = Object.freeze([
  "hfss_canonical_nearfield",
  "comsol_canonical_nearfield",
  "remcom_xfdtd_canonical_nearfield",
] as const);

export type LocalHfPlannerContext = {
  plannerSchemaVersion: string;
  toolRegistrySha256: string;
  fixtureCorpusSha256: typeof LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256;
};

export type LocalHfPlannerExecutionPolicy = {
  source: "local_hf_checkpoint";
  mode: "plan_only" | "canonical_solve";
  canonicalSolveEligible: boolean;
  reason: string;
  certificationTier?: typeof LOCAL_HF_PLANNER_CERTIFICATION_TIER;
  certificationReportSha256?: string;
  toolRegistrySha256?: string;
  fixtureCorpusSha256?: string;
};

function canonicalJson(value: unknown, location = "$", depth = 0): string {
  if (depth > 64) throw new Error(`${location} exceeds the planner-registry depth limit.`);
  if (value === null || typeof value === "boolean" || typeof value === "string") {
    return JSON.stringify(value);
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new Error(`${location} contains a non-finite number.`);
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((entry, index) => canonicalJson(entry, `${location}[${index}]`, depth + 1)).join(",")}]`;
  }
  if (!value || typeof value !== "object") {
    throw new Error(`${location} is not JSON data.`);
  }
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) {
    throw new Error(`${location} must be a plain JSON object.`);
  }
  const object = value as Record<string, unknown>;
  return `{${Object.keys(object)
    .sort((left, right) => (left < right ? -1 : left > right ? 1 : 0))
    .map((key) => {
      if (key === "__proto__" || key === "constructor" || key === "prototype") {
        throw new Error(`${location} contains a forbidden object key.`);
      }
      return `${JSON.stringify(key)}:${canonicalJson(object[key], `${location}.${key}`, depth + 1)}`;
    })
    .join(",")}}`;
}

/** Read-only original corpus binding. Never use this encoding for new records. */
export function localHfPlannerJsonSha256(value: unknown): string {
  return createHash("sha256").update(canonicalJson(value), "utf8").digest("hex");
}

/** New application identities bind the explicitly versioned canonical YAML bytes. */
export function localHfPlannerBindingYaml(value: unknown, kind: "tool_registry" | "checkpoint_content"): string {
  return dumps({ schema: LOCAL_HF_PLANNER_BINDING_FORMAT, kind, value: value as YamlValue }, { sortKeys: true });
}
export function localHfPlannerYamlSha256(value: unknown, kind: "tool_registry" | "checkpoint_content"): string {
  return createHash("sha256").update(localHfPlannerBindingYaml(value, kind), "utf8").digest("hex");
}

export function localHfPlannerToolRegistrySha256(
  registry: SimulationPlannerToolRegistry,
): string {
  return localHfPlannerYamlSha256(registry, "tool_registry");
}

export function createLocalHfPlannerContext(
  registry: SimulationPlannerToolRegistry,
): LocalHfPlannerContext {
  return {
    plannerSchemaVersion: registry.schema_version,
    toolRegistrySha256: localHfPlannerToolRegistrySha256(registry),
    fixtureCorpusSha256: LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256,
  };
}

/**
 * A local checkpoint certification covers only the canonical artifact DAG.
 * Legacy simulate/run_simulation actions have a different execution boundary
 * and therefore remain unavailable to model-authored local-HF plans.
 */
export function localHfPlannerLaunchBlock(
  tasks: ReadonlyArray<{ action: string; skill?: string; canonical_model?: unknown }>,
  policy: LocalHfPlannerExecutionPolicy | undefined,
): string | undefined {
  if (!policy) return undefined;
  const solveEligible =
    policy.source === "local_hf_checkpoint" &&
    policy.mode === "canonical_solve" &&
    policy.canonicalSolveEligible === true &&
    policy.certificationTier === LOCAL_HF_PLANNER_CERTIFICATION_TIER &&
    typeof policy.certificationReportSha256 === "string" &&
    /^[0-9a-f]{64}$/u.test(policy.certificationReportSha256) &&
    typeof policy.toolRegistrySha256 === "string" &&
    /^[0-9a-f]{64}$/u.test(policy.toolRegistrySha256) &&
    policy.fixtureCorpusSha256 === LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256;
  if (tasks.length > 0 && !solveEligible) {
    return `The local-HF checkpoint is plan-only for this tool registry: ${policy.reason}`;
  }
  const readOnly = new Set(["help", "status", "list_skills"]);
  const canonical = new Set([
    "canonical_model_construct",
    "canonical_model_validate",
    "solver_capabilities_negotiate",
    "solver_project_generate",
    "solver_preflight",
    "solver_solve",
    "solver_results_inspect",
  ]);
  if (tasks.some((task) => !readOnly.has(task.action) && !canonical.has(task.action))) {
    return (
      "The Local-HF certification covers only read-only tools and the canonical artifact DAG; " +
      "model-authored legacy model, solver, and fabrication actions are blocked."
    );
  }
  if (tasks.some((task) => canonical.has(task.action))) {
    const constructions = tasks.filter((task) => task.action === "canonical_model_construct");
    const allowedSkills = new Set<string>(LOCAL_HF_PLANNER_CERTIFIED_CONSTRUCTION_SKILLS);
    if (
      constructions.length !== 1 ||
      !constructions[0]?.skill ||
      !allowedSkills.has(constructions[0].skill) ||
      constructions[0].canonical_model !== undefined
    ) {
      return (
        "This Local-HF certification is limited to the exact compiler-backed canonical " +
        "near-field constructions in its evaluation report; free-form canonical models are plan-only."
      );
    }
  }
  return undefined;
}

/**
 * Queue audit records do not persist the checkpoint certification/report
 * binding needed by the canonical dispatcher. Never let a local checkpoint
 * turn that provenance-losing contract into deferred execution authority.
 */
export function localHfQueuedTaskBlock(
  tasks: ReadonlyArray<{ action: string }>,
  provider: string,
): string | undefined {
  if (provider !== "local_hf" || tasks.length === 0) return undefined;
  return (
    "Local-HF queue audit output is advisory only because the queue record does not " +
    "retain its checkpoint, report, registry, and corpus bindings. No model-authored " +
    "queued task may be dispatched."
  );
}
