import { CANONICAL_DATA_BINDING, canonicalDataSha256 } from "../utils/canonical-yaml.js";
import { dumps } from "../utils/yaml-codec.mjs";
import {
  assertValidCanonicalSolverCapabilities,
  assertValidCanonicalSimulationModel,
  canonicalizeSimulationModel,
  canonicalSimulationModelSha256,
  CANONICAL_MODEL_BINDING,
  negotiateCanonicalCapabilities,
  type CanonicalSimulationModel,
  type CanonicalSolverCapabilities,
} from "../agents/ir/canonical/contract.js";
import type { MetaClawSkillDef, SimulationEngine } from "./skill-loader.js";
import {
  type CanonicalWorkflowArtifact,
  type CanonicalWorkflowHandlers,
  type CanonicalWorkflowJson,
} from "./canonical-workflow.js";

export const CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA =
  "metaclaw.canonical-control-plane/2.0" as const;

type JsonObject = { [key: string]: CanonicalWorkflowJson };

export type CanonicalGatewayProjectRequest = Readonly<{
  workflowId: string;
  taskId: string;
  solver: SimulationEngine;
  model: CanonicalSimulationModel;
  modelSha256: string;
  capabilityArtifactSha256: string;
  projectionProfile: string;
  projectionAssessment: JsonObject;
  projectionProfileSha256: string;
  projectionAssessmentSha256: string;
}>;

export type CanonicalGatewayCapabilityAssessmentRequest = Readonly<{
  workflowId: string;
  taskId: string;
  solver: SimulationEngine;
  model: CanonicalSimulationModel;
  modelSha256: string;
  capabilityProfileSha256: string;
  projectionProfile: string;
}>;

export type CanonicalGatewayPreflightRequest = Readonly<{
  workflowId: string;
  taskId: string;
  solver: SimulationEngine;
  projectArtifactSha256: string;
  project: JsonObject;
}>;

export type CanonicalGatewaySolveRequest = Readonly<{
  workflowId: string;
  taskId: string;
  solver: SimulationEngine;
  projectArtifactSha256: string;
  preflightArtifactSha256: string;
  project: JsonObject;
  preflight: JsonObject;
  authorization: Readonly<{
    nonce: string;
    expires_at: string;
    authorized_by: "interactive_user" | "reviewed_policy";
  }>;
}>;

export type CanonicalGatewayInspectRequest = Readonly<{
  workflowId: string;
  taskId: string;
  solver: SimulationEngine;
  runArtifactSha256: string;
  run: JsonObject;
}>;

/**
 * Trusted solver boundary. Implementations own all paths, executable identity,
 * native payloads, launch policy, timeouts, and result parsing. None of those
 * values are accepted from planner output.
 */
export interface CanonicalSolverGateway {
  constructRegisteredSkill(
    request: Readonly<{
      workflowId: string;
      taskId: string;
      skill: MetaClawSkillDef;
      params: Readonly<Record<string, string>>;
      userInstruction: string;
    }>,
  ): Promise<CanonicalSimulationModel>;

  capabilitiesFor(solver: SimulationEngine): Promise<CanonicalSolverCapabilities>;
  assessCapabilities(
    request: CanonicalGatewayCapabilityAssessmentRequest,
  ): Promise<CanonicalWorkflowJson>;
  generateProject(request: CanonicalGatewayProjectRequest): Promise<CanonicalWorkflowJson>;
  preflightProject(request: CanonicalGatewayPreflightRequest): Promise<CanonicalWorkflowJson>;
  solveProject(request: CanonicalGatewaySolveRequest): Promise<CanonicalWorkflowJson>;
  inspectResults(request: CanonicalGatewayInspectRequest): Promise<CanonicalWorkflowJson>;
}

function isRecord(value: unknown): value is JsonObject {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function requireObject(value: CanonicalWorkflowJson, label: string): JsonObject {
  if (!isRecord(value)) throw new Error(`${label} must be a JSON object`);
  return value;
}

function requireString(object: JsonObject, key: string, label: string): string {
  const value = object[key];
  if (typeof value !== "string" || value.length === 0) {
    throw new Error(`${label}.${key} must be a non-empty string`);
  }
  return value;
}

function requireBoolean(object: JsonObject, key: string, label: string): boolean {
  const value = object[key];
  if (typeof value !== "boolean") throw new Error(`${label}.${key} must be boolean`);
  return value;
}

function requireSha256(object: JsonObject, key: string, label: string): string {
  const value = requireString(object, key, label);
  if (!/^[a-f0-9]{64}$/.test(value)) throw new Error(`${label}.${key} must be a lowercase SHA-256`);
  return value;
}

function sha256GatewayYaml(value: unknown): string {
  return canonicalDataSha256(value, "canonical-gateway");
}

function dependency(
  dependencies: readonly CanonicalWorkflowArtifact[],
  kind: CanonicalWorkflowArtifact["kind"],
): CanonicalWorkflowArtifact {
  const found = dependencies.find((entry) => entry.kind === kind);
  if (!found) throw new Error(`required ${kind} dependency is unavailable`);
  return found;
}

function canonicalModelFromPayload(
  artifact: CanonicalWorkflowArtifact,
): { model: CanonicalSimulationModel; modelSha256: string } {
  const payload = requireObject(artifact.payload, artifact.kind);
  if (payload.model_binding_format !== CANONICAL_MODEL_BINDING) throw new Error("Canonical model binding format is unsupported");
  const rawModel = payload.model;
  assertValidCanonicalSimulationModel(rawModel, `${artifact.kind} payload is invalid`);
  const model = canonicalizeSimulationModel(rawModel as CanonicalSimulationModel);
  const modelSha256 = canonicalSimulationModelSha256(model);
  if (requireString(payload, "model_sha256", artifact.kind) !== modelSha256) {
    throw new Error(`${artifact.kind} model hash does not match its canonical model`);
  }
  return { model, modelSha256 };
}

function requireGatewayEnvelope(
  value: CanonicalWorkflowJson,
  operation: "capability_assess" | "project_generate" | "preflight" | "solve" | "results_inspect",
  solver: SimulationEngine,
): JsonObject {
  const payload = requireObject(value, `gateway ${operation} response`);
  if (payload.schema_version !== CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA || payload.binding_format !== CANONICAL_DATA_BINDING || payload.data_format !== "yaml/1" || payload.model_binding_format !== CANONICAL_MODEL_BINDING) {
    throw new Error(`gateway ${operation} response has an unsupported schema`);
  }
  if (payload.operation !== operation) {
    throw new Error(`gateway response operation mismatch: expected ${operation}`);
  }
  if (payload.solver !== solver) {
    throw new Error(`gateway ${operation} response targets a different solver`);
  }
  if (requireBoolean(payload, "success", `gateway ${operation} response`) !== true) {
    const error = typeof payload.error === "string" ? payload.error : "unspecified failure";
    throw new Error(`gateway ${operation} failed: ${error}`);
  }
  return payload;
}

/** Build the deterministic handlers consumed by `CanonicalWorkflowDispatcher`. */
export function createCanonicalWorkflowHandlers(
  gateway: CanonicalSolverGateway,
  skills: readonly MetaClawSkillDef[],
): CanonicalWorkflowHandlers {
  const skillByKey = new Map(
    skills
      .filter((skill) => skill.implemented !== false)
      .map((skill) => [skill.key.toLowerCase(), skill] as const),
  );

  return {
    canonical_model_construct: async ({ workflowId, task, userInstruction }) => {
      let model: CanonicalSimulationModel;
      let source: JsonObject;
      if (task.canonical_model) {
        model = task.canonical_model;
        source = { kind: "planner_canonical_model" };
      } else if (task.skill) {
        const skill = skillByKey.get(task.skill.toLowerCase());
        if (!skill) throw new Error(`registered construction skill ${dumps(task.skill)} is unavailable`);
        if (
          skill.execution_interface !== "canonical_control_plane" ||
          !skill.canonical_compiler
        ) {
          throw new Error(
            `registered construction skill ${dumps(task.skill)} is not bound to a trusted canonical compiler`,
          );
        }
        model = await gateway.constructRegisteredSkill({
          workflowId,
          taskId: task.id!,
          skill,
          params: Object.freeze({ ...(task.params ?? {}) }),
          userInstruction,
        });
        source = {
          kind: "registered_skill",
          skill: skill.key,
          compiler_id: skill.canonical_compiler.compiler_id,
          compiler_manifest_sha256: skill.canonical_compiler.compiler_manifest_sha256,
          solver: skill.canonical_compiler.solver,
          projection_profile: skill.canonical_compiler.projection_profile,
        };
      } else {
        throw new Error("canonical construction requires validated design data or a registered skill");
      }
      assertValidCanonicalSimulationModel(model, "canonical construction failed validation");
      const canonical = canonicalizeSimulationModel(model);
      return {
        schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
        binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
        operation: "construct",
        source,
        model_sha256: canonicalSimulationModelSha256(canonical),
        model: canonical,
      };
    },

    canonical_model_validate: ({ dependencies }) => {
      const source = dependency(dependencies, "canonical_model");
      const { model, modelSha256 } = canonicalModelFromPayload(source);
      const sourcePayload = requireObject(source.payload, "canonical model");
      return {
        schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
        binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
        operation: "validate",
        valid: true,
        model_sha256: modelSha256,
        source_artifact_sha256: source.artifact_sha256,
        construction_source: requireObject(
          sourcePayload.source as CanonicalWorkflowJson,
          "canonical model source",
        ),
        model,
      };
    },

    solver_capabilities_negotiate: async ({ task, dependencies }) => {
      if (!task.solver) throw new Error("capability negotiation requires a solver");
      if (!task.projection_profile) throw new Error("capability negotiation requires a registered projection profile");
      const validated = dependency(dependencies, "validated_canonical_model");
      const { model, modelSha256 } = canonicalModelFromPayload(validated);
      const validatedPayload = requireObject(validated.payload, "validated canonical model");
      const constructionSource = requireObject(
        validatedPayload.construction_source as CanonicalWorkflowJson,
        "validated canonical construction source",
      );
      if (constructionSource.kind === "registered_skill") {
        if (
          constructionSource.solver !== task.solver ||
          constructionSource.projection_profile !== task.projection_profile
        ) {
          throw new Error(
            "registered canonical construction is bound to a different solver or projection profile",
          );
        }
        requireSha256(
          constructionSource,
          "compiler_manifest_sha256",
          "registered canonical construction source",
        );
      }
      const capabilities = await gateway.capabilitiesFor(task.solver);
      assertValidCanonicalSolverCapabilities(capabilities);
      if (capabilities.target !== task.solver) {
        throw new Error(`capability profile target ${dumps(capabilities.target)} does not match ${dumps(task.solver)}`);
      }
      const profileSha256 = sha256GatewayYaml(capabilities);
      const genericDecision = negotiateCanonicalCapabilities(model, capabilities);
      const assessment = requireGatewayEnvelope(
        await gateway.assessCapabilities({
          workflowId: validated.workflow_id,
          taskId: task.id!,
          solver: task.solver,
          model,
          modelSha256,
          capabilityProfileSha256: profileSha256,
          projectionProfile: task.projection_profile,
        }),
        "capability_assess",
        task.solver,
      );
      if (assessment.model_sha256 !== modelSha256) {
        throw new Error("solver capability assessment is not bound to the canonical model");
      }
      if (assessment.capability_profile_sha256 !== profileSha256) {
        throw new Error("solver capability assessment is not bound to the capability profile");
      }
      if (assessment.projection_profile !== task.projection_profile) {
        throw new Error("solver capability assessment is not bound to the projection profile");
      }
      requireSha256(assessment, "projection_profile_sha256", "gateway capability assessment");
      requireSha256(assessment, "assessment_sha256", "gateway capability assessment");
      const assessmentCore = { ...assessment }; delete assessmentCore.assessment_sha256;
      if (assessment.assessment_sha256 !== sha256GatewayYaml(assessmentCore)) throw new Error("solver capability assessment content binding is invalid");
      const adapterCompatible = requireBoolean(assessment, "compatible", "gateway capability assessment");
      const adapterExact = requireBoolean(assessment, "exact", "gateway capability assessment");
      if (adapterExact && !adapterCompatible) {
        throw new Error("solver capability assessment cannot be exact and incompatible");
      }
      const rawAdapterIssues = assessment.issues;
      if (!Array.isArray(rawAdapterIssues) || rawAdapterIssues.length > 512) {
        throw new Error("solver capability assessment issues must be a bounded array");
      }
      const adapterIssues = rawAdapterIssues.map((entry, index) => {
        const issue = requireObject(entry, `gateway capability assessment.issues[${index}]`);
        const allowed = new Set(["path", "code", "feature", "message"]);
        for (const key of Object.keys(issue)) {
          if (!allowed.has(key)) throw new Error(`gateway capability assessment issue has unknown field ${key}`);
        }
        const path = requireString(issue, "path", `gateway capability assessment.issues[${index}]`);
        const code = requireString(issue, "code", `gateway capability assessment.issues[${index}]`);
        const feature = requireString(issue, "feature", `gateway capability assessment.issues[${index}]`);
        const message = requireString(issue, "message", `gateway capability assessment.issues[${index}]`);
        if (path.length > 1_024 || code.length > 128 || feature.length > 256 || message.length > 2_048) {
          throw new Error("solver capability assessment issue exceeds its string quota");
        }
        return { path, code, feature, message };
      });
      if (!adapterCompatible && adapterIssues.length === 0) {
        throw new Error("incompatible solver capability assessment requires at least one issue");
      }
      const issues = [
        ...genericDecision.issues,
        ...adapterIssues.map((issue) => ({
          path: issue.path,
          feature: issue.feature,
          message: issue.message,
          code: issue.code === "lossy" ? "lossy" as const : "unsupported" as const,
        })),
      ];
      const compatible = genericDecision.compatible && adapterCompatible;
      const exact = genericDecision.exact && adapterExact && compatible;
      return {
        schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
        binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
        operation: "capability_negotiate",
        solver: task.solver,
        model_sha256: modelSha256,
        validated_artifact_sha256: validated.artifact_sha256,
        capability_profile_sha256: profileSha256,
        projection_profile: task.projection_profile,
        capabilities: capabilities as unknown as CanonicalWorkflowJson,
        adapter_assessment: assessment,
        compatible,
        exact,
        issues: issues as unknown as CanonicalWorkflowJson,
      };
    },

    solver_project_generate: async ({ workflowId, task, dependencies }) => {
      if (!task.solver) throw new Error("project generation requires a solver");
      const validated = dependency(dependencies, "validated_canonical_model");
      const negotiationArtifact = dependency(dependencies, "solver_capability_decision");
      const { model, modelSha256 } = canonicalModelFromPayload(validated);
      const negotiation = requireObject(negotiationArtifact.payload, "capability decision");
      if (negotiation.solver !== task.solver || negotiation.model_sha256 !== modelSha256) {
        throw new Error("capability decision is not bound to this solver and canonical model");
      }
      if (negotiation.compatible !== true || negotiation.exact !== true) {
        throw new Error("solver project generation is blocked by incompatible or lossy capabilities");
      }
      const projectionProfile = requireString(negotiation, "projection_profile", "capability decision");
      const projectionAssessment = requireObject(
        negotiation.adapter_assessment as CanonicalWorkflowJson,
        "capability decision adapter assessment",
      );
      const projectionProfileSha256 = requireSha256(
        projectionAssessment,
        "projection_profile_sha256",
        "capability decision adapter assessment",
      );
      const projectionAssessmentSha256 = requireSha256(
        projectionAssessment,
        "assessment_sha256",
        "capability decision adapter assessment",
      );
      const response = requireGatewayEnvelope(
        await gateway.generateProject({
          workflowId,
          taskId: task.id!,
          solver: task.solver,
          model,
          modelSha256,
          capabilityArtifactSha256: negotiationArtifact.artifact_sha256,
          projectionProfile,
          projectionAssessment,
          projectionProfileSha256,
          projectionAssessmentSha256,
        }),
        "project_generate",
        task.solver,
      );
      if (response.model_sha256 !== modelSha256) {
        throw new Error("generated project response is not bound to the canonical model");
      }
      if (response.capability_artifact_sha256 !== negotiationArtifact.artifact_sha256) {
        throw new Error("generated project response is not bound to the capability decision");
      }
      if (
        response.projection_profile_sha256 !== projectionProfileSha256 ||
        response.projection_assessment_sha256 !== projectionAssessmentSha256
      ) {
        throw new Error("generated project response is not bound to the projection assessment");
      }
      return response;
    },

    solver_preflight: async ({ workflowId, task, dependencies }) => {
      if (!task.solver) throw new Error("solver preflight requires a solver");
      const projectArtifact = dependency(dependencies, "solver_project_manifest");
      const project = requireObject(projectArtifact.payload, "project manifest");
      const response = requireGatewayEnvelope(
        await gateway.preflightProject({
          workflowId,
          taskId: task.id!,
          solver: task.solver,
          projectArtifactSha256: projectArtifact.artifact_sha256,
          project,
        }),
        "preflight",
        task.solver,
      );
      if (response.project_artifact_sha256 !== projectArtifact.artifact_sha256) {
        throw new Error("preflight response is not bound to the generated project artifact");
      }
      return response;
    },

    solver_solve: async ({ workflowId, task, dependencies, solveAuthorization }) => {
      if (!task.solver) throw new Error("solver solve requires a solver");
      if (!solveAuthorization) throw new Error("solver solve requires trusted authorization");
      const projectArtifact = dependency(dependencies, "solver_project_manifest");
      const preflightArtifact = dependency(dependencies, "solver_preflight_report");
      const project = requireObject(projectArtifact.payload, "project manifest");
      const preflight = requireObject(preflightArtifact.payload, "preflight report");
      if (preflight.ready_to_solve !== true) {
        throw new Error("solver launch is blocked because preflight is not ready_to_solve");
      }
      const response = requireGatewayEnvelope(
        await gateway.solveProject({
          workflowId,
          taskId: task.id!,
          solver: task.solver,
          projectArtifactSha256: projectArtifact.artifact_sha256,
          preflightArtifactSha256: preflightArtifact.artifact_sha256,
          project,
          preflight,
          authorization: {
            nonce: solveAuthorization.nonce,
            expires_at: solveAuthorization.expires_at,
            authorized_by: solveAuthorization.authorized_by,
          },
        }),
        "solve",
        task.solver,
      );
      if (
        response.project_artifact_sha256 !== projectArtifact.artifact_sha256 ||
        response.preflight_artifact_sha256 !== preflightArtifact.artifact_sha256
      ) {
        throw new Error("solver run response is not bound to its project and preflight artifacts");
      }
      if (response.terminal !== true) {
        throw new Error("solver gateway returned before the run reached a terminal state");
      }
      if (response.solver_execution_verified !== true) {
        throw new Error("solver gateway did not verify native solver execution");
      }
      if (response.launch_attempted !== true) {
        throw new Error("solver gateway claimed success without a native launch attempt");
      }
      if (response.scientific_success !== false) {
        throw new Error("solver run cannot claim scientific success before result inspection");
      }
      return response;
    },

    solver_results_inspect: async ({ workflowId, task, dependencies }) => {
      if (!task.solver) throw new Error("result inspection requires a solver");
      const runArtifact = dependency(dependencies, "solver_run_manifest");
      const run = requireObject(runArtifact.payload, "solver run manifest");
      if (run.terminal !== true || run.solver_execution_verified !== true) {
        throw new Error("result inspection requires a terminal, solver-verified run manifest");
      }
      const response = requireGatewayEnvelope(
        await gateway.inspectResults({
          workflowId,
          taskId: task.id!,
          solver: task.solver,
          runArtifactSha256: runArtifact.artifact_sha256,
          run,
        }),
        "results_inspect",
        task.solver,
      );
      if (response.run_artifact_sha256 !== runArtifact.artifact_sha256) {
        throw new Error("result summary is not bound to the solver run artifact");
      }
      for (const field of [
        "results_available",
        "scientific_success",
        "solver_execution_verified",
        "result_semantics_verified",
      ] as const) {
        if (typeof response[field] !== "boolean") {
          throw new Error(`result summary.${field} must be boolean`);
        }
      }
      if (response.solver_execution_verified !== true) {
        throw new Error("result summary is not bound to verified solver execution");
      }
      if (response.result_semantics_verified === true && response.results_available !== true) {
        throw new Error("result semantics cannot be verified when results are unavailable");
      }
      if (
        response.scientific_success === true &&
        (response.results_available !== true || response.result_semantics_verified !== true)
      ) {
        throw new Error("scientific success requires available, semantics-verified results");
      }
      return response;
    },
  };
}
