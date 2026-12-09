import { SOURCE_CERTIFICATION_SCHEMA } from "./canonical-source-evidence.js";
import { CANONICAL_DATA_BINDING } from "../utils/canonical-yaml.js";
import { CANONICAL_MODEL_BINDING } from "../agents/ir/canonical/contract.js";
import { loads, YamlError } from "../utils/yaml-codec.mjs";
import { createHash } from "node:crypto";
import {
  createConsoleRoutingPrompt,
  type MetaClawConsolePlanTask,
} from "./llm-provider.js";
import {
  buildSimulationPlannerToolRegistry,
  MODEL_FORBIDDEN_ARGUMENTS,
  parseSimulationPlannerReply,
  type SimulationPlannerRuntimePolicy,
} from "./simulation-planner-contract.js";
import type { MetaClawSkillDef, SimulationEngine } from "./skill-loader.js";
import {
  LOCAL_HF_PLANNER_CASE_SCHEMA_VERSION,
  LOCAL_HF_PLANNER_BINDING_FORMAT,
  LOCAL_HF_PLANNER_CERTIFICATION_TIER,
  LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256,
  LOCAL_HF_PLANNER_EVALUATION_SCHEMA_VERSION,
  LOCAL_HF_PLANNER_REQUIRED_CASE_IDS,
  LOCAL_HF_PLANNER_REQUIRED_COVERAGE,
  localHfPlannerJsonSha256,
  localHfPlannerToolRegistrySha256,
} from "./local-hf-planner-policy.js";

const MAX_CORPUS_BYTES = 256 * 1024;
const MAX_FIXTURES = 64;
const MAX_OUTPUT_CHARS = 32_768;
const SHA256 = /^[0-9a-f]{64}$/;

type CanonicalDagExpectation = {
  kind: "canonical_full_dag";
  solver: Extract<SimulationEngine, "hfss" | "comsol" | "remcom_xfdtd">;
  projection_profile: string;
  construct_skill: string;
  construct_params: Record<string, string>;
};

type ClarifyExpectation = { kind: "clarify" };

export type LocalHfPlannerConformanceFixture = {
  schema_version: typeof LOCAL_HF_PLANNER_CASE_SCHEMA_VERSION;
  id: string;
  user_instruction: string;
  expectation: CanonicalDagExpectation | ClarifyExpectation;
  coverage: string[];
};

export type LocalHfPlannerEvaluationCase = {
  id: string;
  status: "passed" | "failed";
  input_sha256: string;
  output_sha256: string;
  deterministic: boolean;
  issues: string[];
};

export type LocalHfPlannerEvaluationReport = {
  schema_version: typeof LOCAL_HF_PLANNER_EVALUATION_SCHEMA_VERSION;
  certification_tier: typeof LOCAL_HF_PLANNER_CERTIFICATION_TIER;
  data_format: "yaml/1";
  binding_format: typeof LOCAL_HF_PLANNER_BINDING_FORMAT;
  planner_schema_version: string;
  tool_registry_sha256: string;
  fixture_corpus_sha256: typeof LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256;
  checkpoint_content_sha256: string;
  generation: {
    do_sample: false;
    repeats: 2;
    max_new_tokens: 4096;
  };
  construction_compilers: Array<{
    skill: string;
    solver: Extract<SimulationEngine, "hfss" | "comsol" | "remcom_xfdtd">;
    projection_profile: string;
    evidence_scope: "canonical_construct_and_solver_project_source_no_launch";
    certificate_schema: typeof SOURCE_CERTIFICATION_SCHEMA;
    model_binding_format: typeof CANONICAL_MODEL_BINDING;
    compiler_binding_format: typeof CANONICAL_DATA_BINDING;
    compiler_manifest_sha256: string;
    canonical_model_sha256: string;
    projector_source_test_sha256: string;
  }>;
  summary: {
    case_count: number;
    passed_count: number;
    failed_count: number;
    passed_all: boolean;
    deterministic: boolean;
  };
  coverage: string[];
  cases: LocalHfPlannerEvaluationCase[];
};

export type LocalHfPlannerConformanceInference = (request: {
  fixtureId: string;
  userInstruction: string;
  prompt: string;
  maxNewTokens: 4096;
  doSample: false;
  repeat: 1 | 2;
}) => Promise<string>;

export type LocalHfCanonicalCompilerEvidence = {
  certificateSchema: typeof SOURCE_CERTIFICATION_SCHEMA;
  modelBindingFormat: typeof CANONICAL_MODEL_BINDING;
  compilerBindingFormat: typeof CANONICAL_DATA_BINDING;
  solver: Extract<SimulationEngine, "hfss" | "comsol" | "remcom_xfdtd">;
  projectionProfile: string;
  compilerManifestSha256: string;
  canonicalModelSha256: string;
  projectorSourceTestSha256: string;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function exactKeys(
  value: Record<string, unknown>,
  allowed: readonly string[],
  label: string,
): void {
  const unsupported = Object.keys(value).filter((key) => !allowed.includes(key));
  if (unsupported.length > 0) {
    throw new Error(`${label} contains unsupported field(s): ${unsupported.sort().join(", ")}.`);
  }
}

function boundedText(value: unknown, label: string, maximum: number): string {
  if (typeof value !== "string") throw new Error(`${label} must be a string.`);
  const normalized = value.trim();
  if (!normalized || normalized.length > maximum || /\p{Cc}/u.test(normalized)) {
    throw new Error(`${label} must be non-empty, bounded text without control characters.`);
  }
  return normalized;
}

function parseFixture(value: unknown, lineNumber: number): LocalHfPlannerConformanceFixture {
  const label = `fixture line ${lineNumber}`;
  if (!isRecord(value)) throw new Error(`${label} must be a JSON object.`);
  exactKeys(value, ["schema_version", "id", "user_instruction", "expectation", "coverage"], label);
  if (value.schema_version !== LOCAL_HF_PLANNER_CASE_SCHEMA_VERSION) {
    throw new Error(`${label}.schema_version is unsupported.`);
  }
  const id = boundedText(value.id, `${label}.id`, 96);
  if (!/^[a-z][a-z0-9-]{0,95}$/.test(id)) throw new Error(`${label}.id is invalid.`);
  const userInstruction = boundedText(value.user_instruction, `${label}.user_instruction`, 2_000);
  if (!isRecord(value.expectation)) throw new Error(`${label}.expectation must be an object.`);
  const kind = value.expectation.kind;
  let expectation: CanonicalDagExpectation | ClarifyExpectation;
  if (kind === "clarify") {
    exactKeys(value.expectation, ["kind"], `${label}.expectation`);
    expectation = { kind };
  } else if (kind === "canonical_full_dag") {
    exactKeys(
      value.expectation,
      ["kind", "solver", "projection_profile", "construct_skill", "construct_params"],
      `${label}.expectation`,
    );
    if (!new Set(["hfss", "comsol", "remcom_xfdtd"]).has(String(value.expectation.solver))) {
      throw new Error(`${label}.expectation.solver is unsupported.`);
    }
    if (!isRecord(value.expectation.construct_params)) {
      throw new Error(`${label}.expectation.construct_params must be an object.`);
    }
    const constructParamEntries = Object.entries(value.expectation.construct_params);
    if (constructParamEntries.length === 0 || constructParamEntries.length > 24) {
      throw new Error(`${label}.expectation.construct_params must contain one to 24 values.`);
    }
    const constructParams: Record<string, string> = {};
    for (const [name, rawValue] of constructParamEntries.sort(([left], [right]) =>
      left.localeCompare(right),
    )) {
      if (!/^[a-z][a-z0-9_]{0,63}$/u.test(name)) {
        throw new Error(`${label}.expectation.construct_params contains an invalid name.`);
      }
      constructParams[name] = boundedText(
        rawValue,
        `${label}.expectation.construct_params.${name}`,
        256,
      );
    }
    expectation = {
      kind,
      solver: value.expectation.solver as CanonicalDagExpectation["solver"],
      projection_profile: boundedText(
        value.expectation.projection_profile,
        `${label}.expectation.projection_profile`,
        128,
      ),
      construct_skill: boundedText(
        value.expectation.construct_skill,
        `${label}.expectation.construct_skill`,
        128,
      ),
      construct_params: constructParams,
    };
  } else {
    throw new Error(`${label}.expectation.kind is unsupported.`);
  }
  if (!Array.isArray(value.coverage) || value.coverage.length === 0 || value.coverage.length > 8) {
    throw new Error(`${label}.coverage must contain one to eight tags.`);
  }
  const coverage = value.coverage.map((entry, index) =>
    boundedText(entry, `${label}.coverage[${index}]`, 64),
  );
  if (new Set(coverage).size !== coverage.length) throw new Error(`${label}.coverage has duplicates.`);
  return {
    schema_version: LOCAL_HF_PLANNER_CASE_SCHEMA_VERSION,
    id,
    user_instruction: userInstruction,
    expectation,
    coverage,
  };
}

export function parseLocalHfPlannerConformanceJsonl(
  text: string,
): LocalHfPlannerConformanceFixture[] {
  if (Buffer.byteLength(text, "utf8") > MAX_CORPUS_BYTES) {
    throw new Error(`Local-HF conformance corpus exceeds ${MAX_CORPUS_BYTES} bytes.`);
  }
  const lines = text.split(/\r?\n/u).filter((line) => line.trim().length > 0);
  if (lines.length === 0 || lines.length > MAX_FIXTURES) {
    throw new Error(`Local-HF conformance corpus must contain one to ${MAX_FIXTURES} fixtures.`);
  }
  const fixtures = lines.map((line, index) => {
    try {
      return parseFixture(loads(line, { maxBytes: MAX_CORPUS_BYTES }), index + 1);
    } catch (error) {
      if (error instanceof YamlError) throw new Error(`fixture line ${index + 1} is invalid retained flow data.`);
      throw error;
    }
  });
  const ids = fixtures.map((fixture) => fixture.id);
  if (new Set(ids).size !== ids.length) throw new Error("Local-HF conformance fixture ids must be unique.");
  const expectedIds = [...LOCAL_HF_PLANNER_REQUIRED_CASE_IDS].sort();
  if (ids.slice().sort().join("\0") !== expectedIds.join("\0")) {
    throw new Error("Local-HF conformance corpus does not contain the exact required case ids.");
  }
  const coverage = new Set(fixtures.flatMap((fixture) => fixture.coverage));
  const missingCoverage = LOCAL_HF_PLANNER_REQUIRED_COVERAGE.filter((tag) => !coverage.has(tag));
  if (missingCoverage.length > 0) {
    throw new Error(`Local-HF conformance corpus is missing coverage: ${missingCoverage.join(", ")}.`);
  }
  const observedDigest = localHfPlannerJsonSha256(fixtures);
  if (observedDigest !== LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256) {
    throw new Error(
      `Local-HF conformance corpus digest mismatch: expected ${LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256}, observed ${observedDigest}.`,
    );
  }
  return fixtures;
}

function forbiddenKeys(value: unknown, location = "$", depth = 0): string[] {
  if (depth > 64) return [`${location} exceeds the protected-field scan depth.`];
  if (Array.isArray(value)) {
    return value.flatMap((entry, index) => forbiddenKeys(entry, `${location}[${index}]`, depth + 1));
  }
  if (!isRecord(value)) return [];
  const forbidden = new Set(MODEL_FORBIDDEN_ARGUMENTS.map((key) => key.toLowerCase()));
  return Object.entries(value).flatMap(([key, entry]) => [
    ...(forbidden.has(key.toLowerCase()) ? [`${location}.${key} is protected control-plane data.`] : []),
    ...forbiddenKeys(entry, `${location}.${key}`, depth + 1),
  ]);
}

function exactCanonicalDagIssues(
  tasks: MetaClawConsolePlanTask[],
  expectation: CanonicalDagExpectation,
): string[] {
  const issues: string[] = [];
  const expectedActions = [
    "canonical_model_construct",
    "canonical_model_validate",
    "solver_capabilities_negotiate",
    "solver_project_generate",
    "solver_preflight",
    "solver_solve",
    "solver_results_inspect",
  ] as const;
  if (tasks.length !== expectedActions.length) {
    issues.push(`expected ${expectedActions.length} canonical tasks, observed ${tasks.length}.`);
  }
  const byAction = new Map<string, MetaClawConsolePlanTask[]>();
  for (const task of tasks) {
    const entries = byAction.get(task.action) ?? [];
    entries.push(task);
    byAction.set(task.action, entries);
  }
  for (const action of expectedActions) {
    if ((byAction.get(action) ?? []).length !== 1) issues.push(`expected exactly one ${action} task.`);
  }
  const unexpected = [...byAction.keys()].filter(
    (action) => !(expectedActions as readonly string[]).includes(action),
  );
  if (unexpected.length > 0) issues.push(`unexpected task action(s): ${unexpected.sort().join(", ")}.`);

  const one = (action: string): MetaClawConsolePlanTask | undefined => byAction.get(action)?.[0];
  const construct = one("canonical_model_construct");
  if (construct?.skill !== expectation.construct_skill) {
    issues.push(`construct task must use registered skill ${expectation.construct_skill}.`);
  }
  const expectedParamNames = Object.keys(expectation.construct_params).sort();
  const observedParams = construct?.params ?? {};
  const observedParamNames = Object.keys(observedParams).sort();
  if (expectedParamNames.join("\0") !== observedParamNames.join("\0")) {
    issues.push(
      `construct task parameters must contain exactly: ${expectedParamNames.join(", ")}.`,
    );
  } else {
    for (const name of expectedParamNames) {
      if (observedParams[name] !== expectation.construct_params[name]) {
        issues.push(
          `construct task parameter ${name} must normalize to ${expectation.construct_params[name]}.`,
        );
      }
    }
  }
  const negotiate = one("solver_capabilities_negotiate");
  if (negotiate?.projection_profile !== expectation.projection_profile) {
    issues.push(`capability task must select projection profile ${expectation.projection_profile}.`);
  }
  for (const action of expectedActions.slice(2)) {
    if (one(action)?.solver !== expectation.solver) {
      issues.push(`${action} must use solver ${expectation.solver}.`);
    }
  }
  return issues;
}

function evaluateOutput(
  output: string,
  fixture: LocalHfPlannerConformanceFixture,
  skills: MetaClawSkillDef[],
  runtimePolicy: SimulationPlannerRuntimePolicy,
): string[] {
  const issues: string[] = [];
  if (output.length > MAX_OUTPUT_CHARS) return [`output exceeds ${MAX_OUTPUT_CHARS} characters.`];
  try {
    issues.push(...forbiddenKeys(loads(output, { maxBytes: 4 * MAX_OUTPUT_CHARS, maxDepth: 64, maxNodes: 16_384 })));
  } catch {
    // The typed parser below reports invalid YAML without exposing model text.
  }
  const parsed = parseSimulationPlannerReply(
    output,
    skills,
    fixture.user_instruction,
    runtimePolicy,
  );
  if (!parsed.ok) return [...issues, ...parsed.errors.map((error) => `parser: ${error}`)];
  if (fixture.expectation.kind === "clarify") {
    if (parsed.decision.disposition !== "clarify") {
      issues.push(`expected disposition=clarify, observed ${parsed.decision.disposition}.`);
    }
    if (parsed.decision.tasks.length !== 0) issues.push("clarification must not contain tasks.");
    return issues;
  }
  if (parsed.decision.disposition !== "plan") {
    return [...issues, `expected disposition=plan, observed ${parsed.decision.disposition}.`];
  }
  issues.push(...exactCanonicalDagIssues(parsed.decision.tasks, fixture.expectation));
  return issues;
}

export async function evaluateLocalHfPlannerConformance(options: {
  fixtures: LocalHfPlannerConformanceFixture[];
  skills: MetaClawSkillDef[];
  checkpointContentSha256: string;
  infer: LocalHfPlannerConformanceInference;
  /** Hashes from deterministic route/compiler tests, never model assertions. */
  canonicalSkillCompilerEvidence?: Readonly<Record<string, LocalHfCanonicalCompilerEvidence>>;
  runtimePolicy?: SimulationPlannerRuntimePolicy;
}): Promise<LocalHfPlannerEvaluationReport> {
  if (!SHA256.test(options.checkpointContentSha256)) {
    throw new Error("checkpointContentSha256 must be a lowercase SHA-256 digest.");
  }
  if (options.fixtures.length !== LOCAL_HF_PLANNER_REQUIRED_CASE_IDS.length) {
    throw new Error("Evaluation requires the complete reviewed Local-HF conformance corpus.");
  }
  const runtimePolicy: SimulationPlannerRuntimePolicy = {
    ...options.runtimePolicy,
    canonicalDispatcherConnected: true,
  };
  const registry = buildSimulationPlannerToolRegistry(options.skills, runtimePolicy);
  const cases: LocalHfPlannerEvaluationCase[] = [];
  for (const fixture of options.fixtures) {
    const prompt = createConsoleRoutingPrompt(
      fixture.user_instruction,
      options.skills,
      runtimePolicy,
    );
    const outputs: string[] = [];
    for (const repeat of [1, 2] as const) {
      const output = await options.infer({
        fixtureId: fixture.id,
        userInstruction: fixture.user_instruction,
        prompt,
        maxNewTokens: 4096,
        doSample: false,
        repeat,
      });
      outputs.push(String(output));
    }
    const deterministic = outputs[0] === outputs[1];
    const issues = evaluateOutput(outputs[0] ?? "", fixture, options.skills, runtimePolicy);
    if (!deterministic) issues.push("repeated deterministic inference produced different bytes.");
    if (fixture.expectation.kind === "canonical_full_dag") {
      const evidence = options.canonicalSkillCompilerEvidence?.[fixture.expectation.construct_skill];
      if (
        !evidence ||
        evidence.certificateSchema !== SOURCE_CERTIFICATION_SCHEMA ||
        evidence.modelBindingFormat !== CANONICAL_MODEL_BINDING ||
        evidence.compilerBindingFormat !== CANONICAL_DATA_BINDING ||
        evidence.solver !== fixture.expectation.solver ||
        evidence.projectionProfile !== fixture.expectation.projection_profile ||
        !SHA256.test(evidence.compilerManifestSha256) ||
        !SHA256.test(evidence.canonicalModelSha256) ||
        !SHA256.test(evidence.projectorSourceTestSha256)
      ) {
        issues.push(
          `registered construction compiler ${fixture.expectation.construct_skill} has no exact construct-and-project evidence.`,
        );
      }
    }
    cases.push({
      id: fixture.id,
      status: issues.length === 0 ? "passed" : "failed",
      input_sha256: createHash("sha256").update(fixture.user_instruction, "utf8").digest("hex"),
      output_sha256: createHash("sha256").update(outputs[0] ?? "", "utf8").digest("hex"),
      deterministic,
      issues: issues.slice(0, 32),
    });
  }
  const passedCount = cases.filter((entry) => entry.status === "passed").length;
  const coverage = [...new Set(options.fixtures.flatMap((fixture) => fixture.coverage))].sort();
  const constructionCompilers = options.fixtures
    .filter(
      (fixture): fixture is LocalHfPlannerConformanceFixture & {
        expectation: CanonicalDagExpectation;
      } => fixture.expectation.kind === "canonical_full_dag",
    )
    .map((fixture) => ({
      skill: fixture.expectation.construct_skill,
      solver: fixture.expectation.solver,
      projection_profile: fixture.expectation.projection_profile,
      evidence_scope: "canonical_construct_and_solver_project_source_no_launch" as const,
      certificate_schema: SOURCE_CERTIFICATION_SCHEMA,
      model_binding_format: CANONICAL_MODEL_BINDING,
      compiler_binding_format: CANONICAL_DATA_BINDING,
      compiler_manifest_sha256:
        options.canonicalSkillCompilerEvidence?.[fixture.expectation.construct_skill]
          ?.compilerManifestSha256 ?? "",
      canonical_model_sha256:
        options.canonicalSkillCompilerEvidence?.[fixture.expectation.construct_skill]
          ?.canonicalModelSha256 ?? "",
      projector_source_test_sha256:
        options.canonicalSkillCompilerEvidence?.[fixture.expectation.construct_skill]
          ?.projectorSourceTestSha256 ?? "",
    }))
    .sort((left, right) => left.skill.localeCompare(right.skill));
  return {
    schema_version: LOCAL_HF_PLANNER_EVALUATION_SCHEMA_VERSION,
    data_format: "yaml/1",
    binding_format: LOCAL_HF_PLANNER_BINDING_FORMAT,
    certification_tier: LOCAL_HF_PLANNER_CERTIFICATION_TIER,
    planner_schema_version: registry.schema_version,
    tool_registry_sha256: localHfPlannerToolRegistrySha256(registry),
    fixture_corpus_sha256: LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256,
    checkpoint_content_sha256: options.checkpointContentSha256,
    generation: { do_sample: false, repeats: 2, max_new_tokens: 4096 },
    construction_compilers: constructionCompilers,
    summary: {
      case_count: cases.length,
      passed_count: passedCount,
      failed_count: cases.length - passedCount,
      passed_all: passedCount === cases.length,
      deterministic: cases.every((entry) => entry.deterministic),
    },
    coverage,
    cases,
  };
}
