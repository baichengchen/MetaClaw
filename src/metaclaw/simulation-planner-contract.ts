import { loads, dumps } from "../utils/yaml-codec.mjs";
import type {
  MetaClawConsoleDomain,
  MetaClawConsolePlanTask,
  MetaClawConsoleRoutingDecision,
  MetaClawConsoleTaskAction,
  MetaClawRequestedAction,
} from "./llm-provider.js";
import type { MetaClawSkillDef, SimulationEngine } from "./skill-loader.js";
import { normalizeSimulationParam } from "./simulation-request-schema.js";
import {
  canonicalizeSimulationModel,
  validateCanonicalSimulationModel,
  type CanonicalSimulationModel,
} from "../agents/ir/canonical/contract.js";

export const SIMULATION_PLANNER_SCHEMA_VERSION = "metaclaw.simulation-tool-plan/1.0";
export const MAX_SIMULATION_PLANNER_REPLY_CHARS = 32_768;
export const MAX_SIMULATION_PLANNER_TASKS = 12;

export type SimulationPlannerToolName =
  | "help"
  | "status"
  | "list_skills"
  | "model"
  | "simulate"
  | "fabricate"
  | "run_simulation"
  | "generate_reports"
  | "multiphysics_generate"
  | "canonical_model_construct"
  | "canonical_model_validate"
  | "solver_capabilities_negotiate"
  | "solver_project_generate"
  | "solver_preflight"
  | "solver_solve"
  | "solver_results_inspect";

export type CanonicalSimulationWorkflowToolName = Extract<
  SimulationPlannerToolName,
  | "canonical_model_construct"
  | "canonical_model_validate"
  | "solver_capabilities_negotiate"
  | "solver_project_generate"
  | "solver_preflight"
  | "solver_solve"
  | "solver_results_inspect"
>;

export type SimulationPlannerToolEffect =
  | "read"
  | "model"
  | "validation"
  | "project"
  | "preflight"
  | "solver"
  | "results"
  | "fabrication";

export type SimulationPlannerArtifactKind =
  | "canonical_model"
  | "validated_canonical_model"
  | "solver_capability_decision"
  | "solver_project_manifest"
  | "solver_preflight_report"
  | "solver_run_manifest"
  | "solver_results_summary";

export type SimulationPlannerToolArgumentDefinition = {
  name: "skill" | "params" | "solver" | "canonical_model" | "projection_profile";
  type:
    | "registry_skill"
    | "declared_skill_parameters"
    | "registered_solver"
    | "canonical_simulation_model"
    | "registered_projection_profile";
  required: boolean;
};

export type SimulationPlannerParameterDefinition = {
  name: string;
  type: "number" | "integer" | "string" | "boolean" | "string_list";
  default?: string | number | boolean | string[];
  canonical_unit?: string;
  minimum?: number;
  maximum?: number;
  allowed_values?: readonly string[];
};

export type SimulationPlannerSkillDefinition = {
  key: string;
  engine: SimulationEngine;
  tools: SimulationPlannerToolName[];
  parameters: SimulationPlannerParameterDefinition[];
  canonical_compiler?: {
    schema_version: "metaclaw.canonical-skill-compiler/1.0";
    compiler_id: string;
    solver: SimulationEngine;
    projection_profile: string;
    output_domain: "near_field" | "far_field";
    compiler_manifest_sha256: string;
    parameters: Record<
      string,
      {
        type: "number";
        default: number;
        minimum: number;
        maximum: number;
        canonical_unit: string;
      }
    >;
  };
  /** Reviewed declarative semantics; never file evidence or a launch gate. */
  output_semantics?: Record<string, string | number | boolean | string[]>;
};

export type SimulationPlannerToolDefinition = {
  name: SimulationPlannerToolName;
  effect: SimulationPlannerToolEffect;
  requires_skill: boolean;
  arguments: SimulationPlannerToolArgumentDefinition[];
  consumes: SimulationPlannerArtifactKind[];
  produces?: SimulationPlannerArtifactKind;
  runtime_dispatch: "legacy_console" | "canonical_control_plane";
  /** A solve request is intent, never authorization to launch a solver. */
  launch_policy: "not_applicable" | "control_plane_authorization_required";
};

export type SimulationPlannerSolverDefinition = {
  key: SimulationEngine;
  skill_keys: string[];
  projection_profiles: string[];
};

export type SimulationPlannerToolRegistry = {
  schema_version: typeof SIMULATION_PLANNER_SCHEMA_VERSION;
  tools: SimulationPlannerToolDefinition[];
  skills: SimulationPlannerSkillDefinition[];
  solvers: SimulationPlannerSolverDefinition[];
  canonical_dispatcher_connected: boolean;
  artifact_binding: "dependency_outputs_only";
  model_forbidden_arguments: readonly string[];
};

export type SimulationPlannerRuntimePolicy = {
  /**
   * Set only by a deterministic dispatcher that intercepts canonical workflow
   * tasks before the legacy console executor. Model output can never set it.
   */
  canonicalDispatcherConnected?: boolean;
  canonicalProjectionProfiles?: Partial<Record<SimulationEngine, readonly string[]>>;
};

/** Versioned, non-executable projection policies owned by the trusted gateway. */
export const DEFAULT_CANONICAL_PROJECTION_PROFILES: Readonly<
  Partial<Record<SimulationEngine, readonly string[]>>
> = Object.freeze({
  hfss: Object.freeze(["hfss_v242_canonical_source_v1"]),
  comsol: Object.freeze(["comsol_620_canonical_source_v1"]),
  remcom_xfdtd: Object.freeze(["remcom_xfdtd_7111_balanced_v1"]),
});

export type SimulationPlannerParseResult =
  | { ok: true; decision: MetaClawConsoleRoutingDecision }
  | { ok: false; errors: string[] };

type ParameterRule = Omit<SimulationPlannerParameterDefinition, "name" | "default">;

const PARAMETER_RULES: Readonly<Record<string, ParameterRule>> = {
  cell_width: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  cell_height: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  substrate_er: { type: "number", minimum: 1, maximum: 100_000 },
  substrate_loss_tangent: { type: "number", minimum: 0, maximum: 1 },
  substrate_thickness: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  frequency_ghz: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "GHz" },
  target_freq_ghz: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "GHz" },
  substrate_material: { type: "string" },
  metal_material: {
    type: "string",
    allowed_values: ["copper", "aluminum", "gold", "silver", "pec"],
  },
  metal_thickness: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  pitch: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  sweep_start_ghz: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "GHz" },
  sweep_stop_ghz: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "GHz" },
  sweep_step_ghz: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "GHz" },
  sweep_points: { type: "integer", minimum: 2, maximum: 1_000_000 },
  nx: { type: "integer", minimum: 1, maximum: 1_000_000 },
  ny: { type: "integer", minimum: 1, maximum: 1_000_000 },
  mesh_density: {
    type: "string",
    allowed_values: ["coarse", "normal", "fine"],
  },
  absorbing_boundary: { type: "boolean" },
  requested_outputs: {
    type: "string_list",
    allowed_values: [
      "s_parameters",
      "near_field_e",
      "near_field_h",
      "far_field",
      "surface_current",
      "field_profile",
    ],
  },
  max_iterations: { type: "integer", minimum: 1, maximum: 10_000 },
  substrate_length_mm: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  substrate_width_mm: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  substrate_thickness_mm: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  pad_length_mm: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  pad_width_mm: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  pad_thickness_mm: { type: "number", minimum: Number.EPSILON, maximum: 1_000_000, canonical_unit: "mm" },
  gap_mm: { type: "number", minimum: 0, maximum: 1_000_000, canonical_unit: "mm" },
  vacuum_padding_mm: { type: "number", minimum: 0, maximum: 1_000_000, canonical_unit: "mm" },
  pla_epsilon_r: { type: "number", minimum: 1, maximum: 100_000 },
  conductive_pla_conductivity_s_per_m: {
    type: "number",
    minimum: 0,
    maximum: 1_000_000_000,
    canonical_unit: "S/m",
  },
  sweep_start_mhz: { type: "number", minimum: 0, maximum: 1_000_000_000, canonical_unit: "MHz" },
  sweep_stop_mhz: { type: "number", minimum: 0, maximum: 1_000_000_000, canonical_unit: "MHz" },
};

/** Control-plane and executable-content fields can never be authored by an LLM plan. */
export const MODEL_FORBIDDEN_ARGUMENTS = Object.freeze([
  "allow_launch",
  "allow_mesh_policy_warnings",
  "authorization",
  "code",
  "command",
  "environment",
  "executable",
  "executable_path",
  "expected_outputs",
  "export_fields",
  "hash",
  "launch_authorized",
  "llm_response",
  "manifest_hash",
  "mesh_policy_review_note",
  "model_sha256",
  "multiphysics_problem",
  "native_payload",
  "num_threads",
  "output_path",
  "paper_path",
  "problem_json_path",
  "problem_yaml_path",
  "project_path",
  "project_sha256",
  "raw_payload",
  "simir_path",
  "solver_payload",
  "solver_path",
  "timeout_seconds",
  "user_authorized",
  "workspace_path",
]);

const PLANNER_TOOL_NAMES = new Set<SimulationPlannerToolName>([
  "help",
  "status",
  "list_skills",
  "model",
  "simulate",
  "fabricate",
  "run_simulation",
  "generate_reports",
  "multiphysics_generate",
  "canonical_model_construct",
  "canonical_model_validate",
  "solver_capabilities_negotiate",
  "solver_project_generate",
  "solver_preflight",
  "solver_solve",
  "solver_results_inspect",
]);

const SKILL_TOOLS = new Set<SimulationPlannerToolName>(["model", "simulate", "fabricate"]);
const CANONICAL_WORKFLOW_TOOLS = new Set<CanonicalSimulationWorkflowToolName>([
  "canonical_model_construct",
  "canonical_model_validate",
  "solver_capabilities_negotiate",
  "solver_project_generate",
  "solver_preflight",
  "solver_solve",
  "solver_results_inspect",
]);
const SOLVER_WORKFLOW_TOOLS = new Set<CanonicalSimulationWorkflowToolName>([
  "solver_capabilities_negotiate",
  "solver_project_generate",
  "solver_preflight",
  "solver_solve",
  "solver_results_inspect",
]);
const NO_ARGUMENT_TOOLS = new Set<SimulationPlannerToolName>([
  "help",
  "status",
  "list_skills",
  "run_simulation",
  "generate_reports",
  "multiphysics_generate",
  "canonical_model_validate",
]);

const CANONICAL_WORKFLOW_PREDECESSORS: Readonly<
  Record<CanonicalSimulationWorkflowToolName, readonly CanonicalSimulationWorkflowToolName[]>
> = {
  canonical_model_construct: [],
  canonical_model_validate: ["canonical_model_construct"],
  solver_capabilities_negotiate: ["canonical_model_validate"],
  solver_project_generate: [
    "canonical_model_validate",
    "solver_capabilities_negotiate",
  ],
  solver_preflight: ["solver_project_generate"],
  solver_solve: ["solver_project_generate", "solver_preflight"],
  solver_results_inspect: ["solver_solve"],
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function availableSkills(skills: MetaClawSkillDef[]): MetaClawSkillDef[] {
  return skills.filter((skill) => skill.implemented !== false);
}

function parameterDefinitions(skill: MetaClawSkillDef): SimulationPlannerParameterDefinition[] {
  if (skill.canonical_compiler) {
    return Object.entries(skill.canonical_compiler.parameters)
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([name, definition]) => ({ name, ...definition }));
  }
  return Object.keys(skill.defaults)
    .filter((key) => Object.hasOwn(PARAMETER_RULES, key))
    .sort()
    .map((name) => ({ name, ...PARAMETER_RULES[name] }));
}

function skillTools(skill: MetaClawSkillDef): SimulationPlannerToolName[] {
  if (skill.execution_interface === "canonical_control_plane") return [];
  if (skill.engine === "hfss") return ["model", "simulate", "fabricate"];
  return ["simulate"];
}

const OUTPUT_SEMANTIC_KEYS = new Set([
  "kind",
  "format",
  "quantity",
  "quantity_semantics",
  "coordinate_system",
  "field_layout",
  "spatial_sampling",
  "vector_reduction",
  "requested_quantities",
  "units_must_come_from_result_metadata",
  "scientific_result_parser_available",
]);

function outputSemantics(
  skill: MetaClawSkillDef,
): Record<string, string | number | boolean | string[]> | undefined {
  const summary: Record<string, string | number | boolean | string[]> = {};
  for (const source of [skill.output_contract, skill.observable_contract]) {
    if (!source) continue;
    for (const [key, value] of Object.entries(source)) {
      if (!OUTPUT_SEMANTIC_KEYS.has(key)) continue;
      if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
        summary[key] = value;
      } else if (Array.isArray(value) && value.every((entry) => typeof entry === "string")) {
        summary[key] = value.slice(0, 16);
      }
    }
  }
  const problem = isRecord(skill.defaults.multiphysics_problem)
    ? skill.defaults.multiphysics_problem
    : undefined;
  const requestedFields = Array.isArray(problem?.requested_fields)
    ? problem.requested_fields
    : [];
  const fieldNames: string[] = [];
  const fieldUnits: string[] = [];
  for (const rawField of requestedFields) {
    if (!isRecord(rawField)) continue;
    if (typeof rawField.name === "string" && rawField.name.trim()) {
      fieldNames.push(rawField.name.trim());
    }
    if (typeof rawField.unit === "string" && rawField.unit.trim()) {
      fieldUnits.push(rawField.unit.trim());
    }
  }
  if (fieldNames.length > 0) {
    summary.kind ??= "near_field";
    summary.requested_quantities ??= [...new Set(fieldNames)].slice(0, 16);
    summary.units = [...new Set(fieldUnits)].slice(0, 16);
    summary.immutable = skill.immutable_defaults?.includes("multiphysics_problem") === true;
  }
  return Object.keys(summary).length > 0 ? summary : undefined;
}

export function buildSimulationPlannerToolRegistry(
  skills: MetaClawSkillDef[],
  runtimePolicy: SimulationPlannerRuntimePolicy = {},
): SimulationPlannerToolRegistry {
  const registeredSkills = availableSkills(skills);
  const skillDefinitions = registeredSkills.map((skill) => ({
    key: skill.key,
    engine: skill.engine,
    tools: skillTools(skill),
    parameters: parameterDefinitions(skill),
    ...(skill.canonical_compiler
      ? {
          canonical_compiler: {
            ...skill.canonical_compiler,
            parameters: Object.fromEntries(
              Object.entries(skill.canonical_compiler.parameters).map(([name, definition]) => [
                name,
                { ...definition },
              ]),
            ),
          },
        }
      : {}),
    ...(outputSemantics(skill) ? { output_semantics: outputSemantics(skill) } : {}),
  }));
  const solverSkills = new Map<SimulationEngine, string[]>();
  for (const skill of registeredSkills) {
    const keys = solverSkills.get(skill.engine) ?? [];
    keys.push(skill.key);
    solverSkills.set(skill.engine, keys);
  }
  const solvers: SimulationPlannerSolverDefinition[] = [...solverSkills.entries()]
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([key, skillKeys]) => ({
      key,
      skill_keys: [...skillKeys].sort(),
      projection_profiles: [...(
        runtimePolicy.canonicalProjectionProfiles?.[key] ??
        DEFAULT_CANONICAL_PROJECTION_PROFILES[key] ??
        []
      )].sort(),
    }));

  const legacy = (
    name: SimulationPlannerToolName,
    effect: SimulationPlannerToolEffect,
    requiresSkill: boolean,
  ): SimulationPlannerToolDefinition => ({
    name,
    effect,
    requires_skill: requiresSkill,
    arguments: requiresSkill
      ? [
          { name: "skill", type: "registry_skill", required: true },
          { name: "params", type: "declared_skill_parameters", required: false },
        ]
      : [],
    consumes: [],
    runtime_dispatch: "legacy_console",
    launch_policy: name === "simulate" ? "control_plane_authorization_required" : "not_applicable",
  });

  const canonical = (
    name: CanonicalSimulationWorkflowToolName,
    effect: SimulationPlannerToolEffect,
    consumes: SimulationPlannerArtifactKind[],
    produces: SimulationPlannerArtifactKind,
    argumentKind: "skill_or_model" | "solver" | "solver_with_profile" | "none",
  ): SimulationPlannerToolDefinition => ({
    name,
    effect,
    requires_skill: false,
    arguments:
      argumentKind === "skill_or_model"
        ? [
            { name: "skill", type: "registry_skill", required: false },
            { name: "params", type: "declared_skill_parameters", required: false },
            {
              name: "canonical_model",
              type: "canonical_simulation_model",
              required: false,
            },
          ]
        : argumentKind === "solver_with_profile"
          ? [
              { name: "solver", type: "registered_solver", required: true },
              {
                name: "projection_profile",
                type: "registered_projection_profile",
                required: true,
              },
            ]
          : argumentKind === "solver"
            ? [{ name: "solver", type: "registered_solver", required: true }]
          : [],
    consumes,
    produces,
    runtime_dispatch: "canonical_control_plane",
    launch_policy:
      name === "solver_solve"
        ? "control_plane_authorization_required"
        : "not_applicable",
  });

  return {
    schema_version: SIMULATION_PLANNER_SCHEMA_VERSION,
    tools: [
      legacy("help", "read", false),
      legacy("status", "read", false),
      legacy("list_skills", "read", false),
      legacy("model", "model", true),
      legacy("simulate", "solver", true),
      legacy("fabricate", "fabrication", true),
      legacy("run_simulation", "solver", false),
      legacy("generate_reports", "model", false),
      legacy("multiphysics_generate", "model", false),
      canonical(
        "canonical_model_construct",
        "model",
        [],
        "canonical_model",
        "skill_or_model",
      ),
      canonical(
        "canonical_model_validate",
        "validation",
        ["canonical_model"],
        "validated_canonical_model",
        "none",
      ),
      canonical(
        "solver_capabilities_negotiate",
        "validation",
        ["validated_canonical_model"],
        "solver_capability_decision",
        "solver_with_profile",
      ),
      canonical(
        "solver_project_generate",
        "project",
        ["validated_canonical_model", "solver_capability_decision"],
        "solver_project_manifest",
        "solver",
      ),
      canonical(
        "solver_preflight",
        "preflight",
        ["solver_project_manifest"],
        "solver_preflight_report",
        "solver",
      ),
      canonical(
        "solver_solve",
        "solver",
        ["solver_project_manifest", "solver_preflight_report"],
        "solver_run_manifest",
        "solver",
      ),
      canonical(
        "solver_results_inspect",
        "results",
        ["solver_run_manifest"],
        "solver_results_summary",
        "solver",
      ),
    ],
    skills: skillDefinitions,
    solvers,
    canonical_dispatcher_connected: runtimePolicy.canonicalDispatcherConnected === true,
    artifact_binding: "dependency_outputs_only",
    model_forbidden_arguments: MODEL_FORBIDDEN_ARGUMENTS,
  };
}

/**
 * Policy check for legacy queue-auditor tasks before they reach the shared
 * executor. It intentionally does not adapt legacy output: it only proves the
 * same tool/parameter subset accepted by the typed planner.
 */
export function validateModelPlannedTasks(
  tasks: MetaClawConsolePlanTask[],
  skills: MetaClawSkillDef[],
): string[] {
  const errors: string[] = [];
  if (tasks.length > MAX_SIMULATION_PLANNER_TASKS) {
    errors.push(`Model plan exceeds ${MAX_SIMULATION_PLANNER_TASKS} tasks.`);
  }
  const skillMap = new Map(availableSkills(skills).map((skill) => [skill.key.toLowerCase(), skill]));

  for (const [index, task] of tasks.entries()) {
    const location = `tasks[${index}]`;
    if (!PLANNER_TOOL_NAMES.has(task.action as SimulationPlannerToolName)) {
      errors.push(`${location}.action is not available to the model planner.`);
      continue;
    }
    if (isCanonicalSimulationWorkflowTool(task.action)) {
      errors.push(
        `${location}.action requires the typed canonical workflow contract and cannot enter the legacy queue plan.`,
      );
      continue;
    }
    if (task.paper_path || task.llm_response) {
      errors.push(`${location} contains model-authored path or executable-content data.`);
    }
    if (task.description) {
      errors.push(`${location}.description must be attached by the deterministic control plane.`);
    }
    const tool = task.action as SimulationPlannerToolName;
    if (SKILL_TOOLS.has(tool)) {
      const skill = task.skill ? skillMap.get(task.skill.toLowerCase()) : undefined;
      if (!skill) {
        errors.push(`${location}.skill must reference an available registry skill.`);
        continue;
      }
      if (!skillTools(skill).includes(tool)) {
        errors.push(`${location}.action ${tool} is not supported by skill "${skill.key}".`);
        continue;
      }
      validateSkillParams(task.params, skill, `${location}.params`, errors);
      continue;
    }

    const params = task.params ?? {};
    if (Object.keys(params).length > 0) {
      errors.push(`${location}.params must be empty for ${tool}.`);
    }
  }
  return errors;
}

function rejectUnknownKeys(
  value: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  location: string,
  errors: string[],
): void {
  for (const key of Object.keys(value)) {
    if (!allowed.has(key)) {
      errors.push(`${location} contains unsupported field "${key}".`);
    }
  }
}

function rejectModelForbiddenArgumentKeys(
  value: Record<string, unknown>,
  location: string,
  errors: string[],
): void {
  const forbidden = new Set(MODEL_FORBIDDEN_ARGUMENTS.map((key) => key.toLowerCase()));
  for (const key of Object.keys(value)) {
    if (forbidden.has(key.toLowerCase())) {
      errors.push(`${location}.${key} is control-plane data and cannot be model-authored.`);
    }
  }
}

function boundedString(
  value: unknown,
  location: string,
  errors: string[],
  maxLength: number,
  required = false,
): string | undefined {
  if (value === undefined || value === null) {
    if (required) errors.push(`${location} is required.`);
    return undefined;
  }
  if (typeof value !== "string") {
    errors.push(`${location} must be a string.`);
    return undefined;
  }
  const normalized = value.trim();
  if (required && !normalized) {
    errors.push(`${location} cannot be empty.`);
    return undefined;
  }
  if (normalized.length > maxLength) {
    errors.push(`${location} exceeds ${maxLength} characters.`);
    return undefined;
  }
  if (/\p{Cc}/u.test(normalized)) {
    errors.push(`${location} contains control characters.`);
    return undefined;
  }
  return normalized || undefined;
}

function validateParameterValue(
  key: string,
  value: unknown,
  rule: ParameterRule,
  location: string,
  errors: string[],
): string | undefined {
  const serializableValue =
    rule.type === "string_list" && Array.isArray(value)
      ? value.map((entry) => String(entry)).join(",")
      : value;
  if (
    typeof serializableValue !== "string" &&
    typeof serializableValue !== "number" &&
    typeof serializableValue !== "boolean"
  ) {
    errors.push(`${location}.${key} must be a scalar value.`);
    return undefined;
  }
  const normalized = String(serializableValue).trim();
  if (!normalized || normalized.length > 256 || /\p{Cc}/u.test(normalized)) {
    errors.push(`${location}.${key} must be a non-empty scalar of at most 256 characters.`);
    return undefined;
  }
  const canonical = normalizeSimulationParam(key, normalized);
  if (!canonical.ok) {
    errors.push(`${location}.${key}: ${canonical.issue.message}`);
    return undefined;
  }
  const canonicalValue = canonical.value;
  if (rule.type === "string" || rule.type === "boolean" || rule.type === "string_list") {
    if (rule.allowed_values) {
      const values = rule.type === "string_list" ? canonicalValue.split(",") : [canonicalValue];
      const unsupported = values.filter((entry) => !rule.allowed_values?.includes(entry));
      if (unsupported.length > 0) {
        errors.push(`${location}.${key} contains unsupported value(s): ${unsupported.join(", ")}.`);
        return undefined;
      }
    }
    return canonicalValue;
  }

  const numeric = Number(canonicalValue);
  if (!Number.isFinite(numeric)) {
    errors.push(`${location}.${key} must be a finite ${rule.type}.`);
    return undefined;
  }
  if (rule.type === "integer" && !Number.isInteger(numeric)) {
    errors.push(`${location}.${key} must be an integer.`);
  }
  if (rule.minimum !== undefined && numeric < rule.minimum) {
    errors.push(`${location}.${key} must be at least ${rule.minimum}.`);
  }
  if (rule.maximum !== undefined && numeric > rule.maximum) {
    errors.push(`${location}.${key} must be at most ${rule.maximum}.`);
  }
  return canonicalValue;
}

function validateSkillParams(
  value: unknown,
  skill: MetaClawSkillDef,
  location: string,
  errors: string[],
): Record<string, string> {
  if (value === undefined) return {};
  if (!isRecord(value)) {
    errors.push(`${location} must be an object.`);
    return {};
  }
  if (Object.keys(value).length > 24) {
    errors.push(`${location} exceeds 24 parameters.`);
    return {};
  }

  const allowed = new Map(parameterDefinitions(skill).map((entry) => [entry.name, entry]));
  const forbidden = new Set(MODEL_FORBIDDEN_ARGUMENTS.map((key) => key.toLowerCase()));
  const params: Record<string, string> = {};
  for (const [key, raw] of Object.entries(value)) {
    if (forbidden.has(key.toLowerCase())) {
      errors.push(`${location}.${key} is control-plane data and cannot be model-authored.`);
      continue;
    }
    const rule = allowed.get(key);
    if (!rule) {
      errors.push(`${location}.${key} is not declared by skill "${skill.key}".`);
      continue;
    }
    const normalized = validateParameterValue(key, raw, rule, location, errors);
    if (normalized !== undefined) params[key] = normalized;
  }
  return params;
}

function inferDomain(engine: SimulationEngine | undefined): MetaClawConsoleDomain {
  if (engine === "tmm") return "tmm";
  if (engine === "comsol") return "multiphysics";
  if (engine === "hfss" || engine === "hfss_simir" || engine === "llm_hfss") return "hfss";
  if (engine === "remcom_wireless_insite" || engine === "remcom_xfdtd") return "metasurface";
  return "unknown";
}

function detectDependencyCycle(tasks: MetaClawConsolePlanTask[], errors: string[]): void {
  const dependencies = new Map(tasks.map((task) => [task.id ?? "", task.depends_on ?? []]));
  const visiting = new Set<string>();
  const visited = new Set<string>();

  const visit = (id: string): boolean => {
    if (visiting.has(id)) return true;
    if (visited.has(id)) return false;
    visiting.add(id);
    for (const dependency of dependencies.get(id) ?? []) {
      if (dependencies.has(dependency) && visit(dependency)) return true;
    }
    visiting.delete(id);
    visited.add(id);
    return false;
  };

  for (const id of dependencies.keys()) {
    if (visit(id)) {
      errors.push("tasks contains a dependency cycle.");
      return;
    }
  }
}

export function isCanonicalSimulationWorkflowTool(
  value: unknown,
): value is CanonicalSimulationWorkflowToolName {
  return (
    typeof value === "string" &&
    CANONICAL_WORKFLOW_TOOLS.has(value as CanonicalSimulationWorkflowToolName)
  );
}

/**
 * Proves artifact lineage for the deterministic canonical workflow. Inputs are
 * passed only through task dependencies; the model cannot name files, hashes,
 * executables, or solver-native payloads.
 */
export function validateCanonicalSimulationWorkflowDag(
  tasks: MetaClawConsolePlanTask[],
  registeredSolvers?: ReadonlySet<SimulationEngine>,
): string[] {
  const errors: string[] = [];
  const canonicalTaskCount = tasks.filter((task) =>
    isCanonicalSimulationWorkflowTool(task.action),
  ).length;
  if (canonicalTaskCount > 0 && canonicalTaskCount !== tasks.length) {
    errors.push(
      "A canonical workflow plan cannot mix canonical control-plane tools with legacy console tools.",
    );
  }
  const taskById = new Map(
    tasks
      .filter((task): task is MetaClawConsolePlanTask & { id: string } => Boolean(task.id))
      .map((task) => [task.id, task]),
  );

  for (const task of tasks) {
    if (!isCanonicalSimulationWorkflowTool(task.action)) continue;
    const location = `task ${dumps(task.id ?? "(missing id)").trimEnd()}`;
    const dependencies = task.depends_on ?? [];
    const dependencyTasks = dependencies
      .map((id) => taskById.get(id))
      .filter((entry): entry is MetaClawConsolePlanTask & { id: string } => Boolean(entry));
    const actualPredecessors = dependencyTasks.map((entry) => entry.action).sort();
    const expectedPredecessors = [...CANONICAL_WORKFLOW_PREDECESSORS[task.action]].sort();

    if (
      actualPredecessors.length !== expectedPredecessors.length ||
      actualPredecessors.some((action, index) => action !== expectedPredecessors[index])
    ) {
      errors.push(
        `${location} (${task.action}) must depend directly on exactly: ${
          expectedPredecessors.length > 0 ? expectedPredecessors.join(", ") : "nothing"
        }.`,
      );
    }

    if (SOLVER_WORKFLOW_TOOLS.has(task.action)) {
      if (!task.solver) {
        errors.push(`${location} (${task.action}) is missing its registered solver.`);
      } else if (registeredSolvers && !registeredSolvers.has(task.solver)) {
        errors.push(
          `${location} (${task.action}) references unregistered solver ${dumps(task.solver).trimEnd()}.`,
        );
      }

      const upstreamSolvers = dependencyTasks
        .map((dependency) => dependency.solver)
        .filter((solver): solver is SimulationEngine => Boolean(solver));
      if (task.solver && upstreamSolvers.some((solver) => solver !== task.solver)) {
        errors.push(`${location} (${task.action}) changes solver within one artifact lineage.`);
      }
      if (task.action === "solver_capabilities_negotiate") {
        if (!task.projection_profile) {
          errors.push(`${location} (${task.action}) is missing its registered projection profile.`);
        }
      }
    } else if (task.solver) {
      errors.push(`${location} (${task.action}) cannot carry a solver argument.`);
    }
    if (
      task.action !== "solver_capabilities_negotiate" &&
      task.projection_profile
    ) {
      errors.push(`${location} (${task.action}) cannot select a projection profile.`);
    }

    if (task.action === "solver_project_generate") {
      const validation = dependencyTasks.find(
        (dependency) => dependency.action === "canonical_model_validate",
      );
      const negotiation = dependencyTasks.find(
        (dependency) => dependency.action === "solver_capabilities_negotiate",
      );
      if (
        validation &&
        negotiation &&
        !negotiation.depends_on?.includes(validation.id)
      ) {
        errors.push(`${location} mixes capability negotiation from a different canonical model.`);
      }
    }

    if (task.action === "solver_solve") {
      const project = dependencyTasks.find(
        (dependency) => dependency.action === "solver_project_generate",
      );
      const preflight = dependencyTasks.find(
        (dependency) => dependency.action === "solver_preflight",
      );
      if (project && preflight && !preflight.depends_on?.includes(project.id)) {
        errors.push(`${location} mixes a preflight report from a different solver project.`);
      }
    }
  }

  return errors;
}

/**
 * Parse a small-model planner reply at the model/tool trust boundary.
 *
 * The model may select only registry tools and their declared scalar physics
 * parameters. Process control, paths, launch authorization, executable code,
 * and solver-native payloads remain deterministic/user-authored control data.
 */
export function parseSimulationPlannerReply(
  text: string,
  skills: MetaClawSkillDef[],
  userInstruction: string,
  runtimePolicy: SimulationPlannerRuntimePolicy = {},
): SimulationPlannerParseResult {
  const trimmed = text.trim();
  const errors: string[] = [];
  if (!trimmed) return { ok: false, errors: ["Planner reply is empty."] };
  if (trimmed.length > MAX_SIMULATION_PLANNER_REPLY_CHARS) {
    return {
      ok: false,
      errors: [`Planner reply exceeds ${MAX_SIMULATION_PLANNER_REPLY_CHARS} characters.`],
    };
  }
  let raw: unknown;
  try {
    raw = loads(trimmed, { maxBytes: 4 * MAX_SIMULATION_PLANNER_REPLY_CHARS, maxDepth: 64, maxNodes: 16_384 });
  } catch {
    return { ok: false, errors: ["Planner reply must be exactly one valid YAML mapping with no prose or fences."] };
  }
  if (!isRecord(raw)) return { ok: false, errors: ["Planner reply must be a YAML mapping."] };

  if (
    raw.schema_version === undefined &&
    (typeof raw.action === "string" || Object.hasOwn(raw, "parameters"))
  ) {
    return {
      ok: false,
      errors: [
        `The model emitted the legacy action schema, which is incompatible with ${SIMULATION_PLANNER_SCHEMA_VERSION}.`,
        "Select a checkpoint trained for the typed tool-plan schema or use an audited deterministic legacy-to-plan adapter.",
      ],
    };
  }

  rejectUnknownKeys(
    raw,
    new Set(["schema_version", "disposition", "reply", "confidence", "reason", "tasks"]),
    "planner reply",
    errors,
  );

  if (raw.schema_version !== SIMULATION_PLANNER_SCHEMA_VERSION) {
    errors.push(`schema_version must equal "${SIMULATION_PLANNER_SCHEMA_VERSION}".`);
  }
  const disposition = raw.disposition;
  if (!new Set(["deny", "chat", "clarify", "plan"]).has(String(disposition))) {
    errors.push("disposition must be deny, chat, clarify, or plan.");
  }
  const confidence = raw.confidence;
  if (!new Set(["high", "medium", "low"]).has(String(confidence))) {
    errors.push("confidence must be high, medium, or low.");
  }
  const reply = boundedString(raw.reply, "reply", errors, 1_000, disposition !== "plan");
  const reason = boundedString(raw.reason, "reason", errors, 512);

  if (!Array.isArray(raw.tasks)) {
    errors.push("tasks must be an array.");
    return { ok: false, errors };
  }
  if (raw.tasks.length > MAX_SIMULATION_PLANNER_TASKS) {
    errors.push(`tasks exceeds ${MAX_SIMULATION_PLANNER_TASKS} entries.`);
  }
  if (disposition === "plan" && raw.tasks.length === 0) {
    errors.push("A plan must contain at least one task.");
  }
  if (disposition !== "plan" && raw.tasks.length > 0) {
    errors.push("Only disposition=plan may contain tasks.");
  }
  if (disposition === "plan" && confidence !== "high") {
    errors.push("Executable plans require confidence=high; use clarify when uncertain.");
  }

  const skillMap = new Map(availableSkills(skills).map((skill) => [skill.key.toLowerCase(), skill]));
  const registeredSolvers = new Set(
    availableSkills(skills).map((skill) => skill.engine),
  );
  const projectionProfiles = runtimePolicy.canonicalProjectionProfiles ??
    DEFAULT_CANONICAL_PROJECTION_PROFILES;
  const deterministicUserIntent = userInstruction
    .replace(/\p{Cc}+/gu, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 1_000);
  const tasks: MetaClawConsolePlanTask[] = [];
  const ids = new Set<string>();
  let primarySkill: MetaClawSkillDef | undefined;
  let primarySolver: SimulationEngine | undefined;

  for (const [index, candidate] of raw.tasks.entries()) {
    const location = `tasks[${index}]`;
    if (!isRecord(candidate)) {
      errors.push(`${location} must be an object.`);
      continue;
    }
    rejectUnknownKeys(
      candidate,
      new Set(["id", "tool", "arguments", "depends_on", "reason"]),
      location,
      errors,
    );
    const id = boundedString(candidate.id, `${location}.id`, errors, 64, true);
    if (id && !/^[a-z][a-z0-9_-]{0,63}$/.test(id)) {
      errors.push(`${location}.id must match ^[a-z][a-z0-9_-]{0,63}$.`);
    }
    if (id && ids.has(id)) errors.push(`${location}.id duplicates "${id}".`);
    if (id) ids.add(id);

    const tool = candidate.tool;
    if (typeof tool !== "string" || !PLANNER_TOOL_NAMES.has(tool as SimulationPlannerToolName)) {
      errors.push(`${location}.tool is not in the planner tool registry.`);
      continue;
    }
    const typedTool = tool as SimulationPlannerToolName;
    const args = candidate.arguments === undefined ? {} : candidate.arguments;
    if (!isRecord(args)) {
      errors.push(`${location}.arguments must be an object.`);
      continue;
    }
    rejectModelForbiddenArgumentKeys(args, `${location}.arguments`, errors);

    let skill: MetaClawSkillDef | undefined;
    let solver: SimulationEngine | undefined;
    let params: Record<string, string> = {};
    let canonicalModel: CanonicalSimulationModel | undefined;
    let projectionProfile: string | undefined;
    if (SKILL_TOOLS.has(typedTool)) {
      rejectUnknownKeys(args, new Set(["skill", "params"]), `${location}.arguments`, errors);
      const skillKey = boundedString(
        args.skill,
        `${location}.arguments.skill`,
        errors,
        128,
        true,
      );
      skill = skillKey ? skillMap.get(skillKey.toLowerCase()) : undefined;
      if (skillKey && !skill) {
        errors.push(`${location}.arguments.skill references unavailable skill "${skillKey}".`);
      }
      if (skill) {
        if (!skillTools(skill).includes(typedTool)) {
          errors.push(
            `${location}.tool ${typedTool} is not supported by skill "${skill.key}".`,
          );
        }
        params = validateSkillParams(args.params, skill, `${location}.arguments.params`, errors);
        primarySkill ??= skill;
      }
    } else if (typedTool === "canonical_model_construct") {
      rejectUnknownKeys(
        args,
        new Set(["skill", "params", "canonical_model"]),
        `${location}.arguments`,
        errors,
      );
      const hasSkill = args.skill !== undefined;
      const hasCanonicalModel = args.canonical_model !== undefined;
      if (hasSkill === hasCanonicalModel) {
        errors.push(
          `${location}.arguments must provide exactly one of skill or canonical_model.`,
        );
      }
      if (hasSkill) {
        const skillKey = boundedString(
          args.skill,
          `${location}.arguments.skill`,
          errors,
          128,
          true,
        );
        skill = skillKey ? skillMap.get(skillKey.toLowerCase()) : undefined;
        if (skillKey && !skill) {
          errors.push(`${location}.arguments.skill references unavailable skill "${skillKey}".`);
        }
        if (skill) {
          if (
            skill.execution_interface !== "canonical_control_plane" ||
            !skill.canonical_compiler
          ) {
            errors.push(
              `${location}.arguments.skill is not a registered canonical construction compiler.`,
            );
          }
          params = validateSkillParams(args.params, skill, `${location}.arguments.params`, errors);
          primarySkill ??= skill;
        }
      } else if (args.params !== undefined) {
        errors.push(`${location}.arguments.params is valid only with skill.`);
      }

      if (hasCanonicalModel) {
        const modelIssues = validateCanonicalSimulationModel(args.canonical_model);
        if (modelIssues.length > 0) {
          for (const issue of modelIssues.slice(0, 32)) {
            errors.push(
              `${location}.arguments.canonical_model${issue.path === "$" ? "" : issue.path.slice(1)}: ${issue.message}`,
            );
          }
          if (modelIssues.length > 32) {
            errors.push(
              `${location}.arguments.canonical_model has ${modelIssues.length - 32} additional validation issue(s).`,
            );
          }
        } else {
          canonicalModel = canonicalizeSimulationModel(
            args.canonical_model as CanonicalSimulationModel,
          );
        }
      }
    } else if (
      isCanonicalSimulationWorkflowTool(typedTool) &&
      SOLVER_WORKFLOW_TOOLS.has(typedTool)
    ) {
      rejectUnknownKeys(
        args,
        new Set(
          typedTool === "solver_capabilities_negotiate"
            ? ["solver", "projection_profile"]
            : ["solver"],
        ),
        `${location}.arguments`,
        errors,
      );
      const solverKey = boundedString(
        args.solver,
        `${location}.arguments.solver`,
        errors,
        64,
        true,
      )?.toLowerCase() as SimulationEngine | undefined;
      if (solverKey && !registeredSolvers.has(solverKey)) {
        errors.push(
          `${location}.arguments.solver references unregistered solver "${solverKey}".`,
        );
      } else if (solverKey) {
        solver = solverKey;
        primarySolver ??= solver;
      }
      if (typedTool === "solver_capabilities_negotiate") {
        const profileKey = boundedString(
          args.projection_profile,
          `${location}.arguments.projection_profile`,
          errors,
          128,
          true,
        );
        const allowedProfiles = solverKey ? projectionProfiles[solverKey] ?? [] : [];
        if (profileKey && !allowedProfiles.includes(profileKey)) {
          errors.push(
            `${location}.arguments.projection_profile references an unavailable profile for ${solverKey ?? "this solver"}.`,
          );
        } else if (profileKey) {
          projectionProfile = profileKey;
        }
      }
    } else if (NO_ARGUMENT_TOOLS.has(typedTool)) {
      rejectUnknownKeys(args, new Set(), `${location}.arguments`, errors);
    }

    let dependsOn: string[] = [];
    if (candidate.depends_on !== undefined) {
      if (!Array.isArray(candidate.depends_on) || candidate.depends_on.length > MAX_SIMULATION_PLANNER_TASKS) {
        errors.push(`${location}.depends_on must be an array with at most ${MAX_SIMULATION_PLANNER_TASKS} ids.`);
      } else {
        dependsOn = candidate.depends_on
          .filter((entry): entry is string => typeof entry === "string")
          .map((entry) => entry.trim());
        if (dependsOn.length !== candidate.depends_on.length) {
          errors.push(`${location}.depends_on may contain only strings.`);
        }
        if (new Set(dependsOn).size !== dependsOn.length) {
          errors.push(`${location}.depends_on contains duplicates.`);
        }
      }
    }

    const taskReason = boundedString(candidate.reason, `${location}.reason`, errors, 512);
    tasks.push({
      id,
      action: typedTool as MetaClawConsoleTaskAction,
      ...(skill ? { skill: skill.key } : {}),
      ...(solver ? { solver } : {}),
      ...(canonicalModel ? { canonical_model: canonicalModel } : {}),
      ...(projectionProfile ? { projection_profile: projectionProfile } : {}),
      params,
      ...(typedTool === "multiphysics_generate" || typedTool === "canonical_model_construct"
        ? { description: deterministicUserIntent }
        : {}),
      depends_on: dependsOn,
      reason: taskReason,
    });
  }

  for (const [index, task] of tasks.entries()) {
    for (const dependency of task.depends_on ?? []) {
      if (dependency === task.id) errors.push(`tasks[${index}] cannot depend on itself.`);
      if (!ids.has(dependency)) errors.push(`tasks[${index}] depends on unknown task "${dependency}".`);
    }
  }
  const canonicalConstruct = tasks.find(
    (task) => task.action === "canonical_model_construct" && Boolean(task.skill),
  );
  if (canonicalConstruct?.skill) {
    const constructionSkill = skillMap.get(canonicalConstruct.skill.toLowerCase());
    const binding = constructionSkill?.canonical_compiler;
    if (binding) {
      for (const task of tasks) {
        if (!isCanonicalSimulationWorkflowTool(task.action) || !task.solver) continue;
        if (task.solver !== binding.solver) {
          errors.push(
            `Canonical construction ${dumps(constructionSkill.key).trimEnd()} is bound to solver ${dumps(binding.solver).trimEnd()}, not ${dumps(task.solver).trimEnd()}.`,
          );
        }
      }
      const negotiation = tasks.find(
        (task) => task.action === "solver_capabilities_negotiate",
      );
      if (
        negotiation?.projection_profile &&
        negotiation.projection_profile !== binding.projection_profile
      ) {
        errors.push(
          `Canonical construction ${dumps(constructionSkill.key).trimEnd()} requires projection profile ${dumps(binding.projection_profile).trimEnd()}.`,
        );
      }
    }
  }
  detectDependencyCycle(tasks, errors);
  errors.push(...validateCanonicalSimulationWorkflowDag(tasks, registeredSolvers));

  if (
    tasks.some((task) => isCanonicalSimulationWorkflowTool(task.action)) &&
    runtimePolicy.canonicalDispatcherConnected !== true
  ) {
    errors.push(
      "Canonical workflow tasks were validated but not dispatched: the deterministic canonical workflow dispatcher is not connected.",
    );
  }

  if (errors.length > 0) return { ok: false, errors };

  const requestedActions = tasks.map((task) => task.action as MetaClawRequestedAction);
  const parameters = tasks.find((task) => Object.keys(task.params ?? {}).length > 0)?.params ?? {};
  return {
    ok: true,
    decision: {
      disposition: disposition as MetaClawConsoleRoutingDecision["disposition"],
      reply,
      confidence: confidence as MetaClawConsoleRoutingDecision["confidence"],
      reason,
      relevance: disposition === "deny" ? "irrelevant" : "relevant",
      domain: inferDomain(primarySolver ?? primarySkill?.engine),
      skill: primarySkill?.key,
      skill_available: primarySkill ? true : undefined,
      activity: "unknown",
      requested_actions: requestedActions,
      is_modification: false,
      parameters,
      tasks,
    },
  };
}
