import { CANONICAL_DATA_BINDING, canonicalDataSha256 } from "../utils/canonical-yaml.js";
import { dumps } from "../utils/yaml-codec.mjs";
import { createHash } from "node:crypto";
import { CANONICAL_MODEL_BINDING, type CanonicalSimulationModel, type CanonicalSolverCapabilities } from "../agents/ir/canonical/contract.js";
import type {
  CanonicalGatewayInspectRequest,
  CanonicalGatewayCapabilityAssessmentRequest,
  CanonicalGatewayPreflightRequest,
  CanonicalGatewayProjectRequest,
  CanonicalGatewaySolveRequest,
  CanonicalSolverGateway,
} from "./canonical-control-plane.js";
import type { CanonicalWorkflowData } from "./canonical-workflow.js";
import type { MetaClawFlaskBridge } from "./flask-bridge.js";
import type { MetaClawSkillDef, SimulationEngine } from "./skill-loader.js";

function asRecord(value: unknown, label: string): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${label} must be a YAML mapping`);
  }
  return value as Record<string, unknown>;
}

function asCanonicalData(value: unknown, label: string, depth = 0): CanonicalWorkflowData {
  if (depth > 64) throw new Error(`${label} exceeds the data depth limit`);
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new Error(`${label} contains a non-finite number`);
    return value;
  }
  if (Array.isArray(value)) {
    return value.map((entry, index) => asCanonicalData(entry, `${label}[${index}]`, depth + 1));
  }
  const record = asRecord(value, label);
  const result: Record<string, CanonicalWorkflowData> = Object.create(null);
  for (const [key, entry] of Object.entries(record)) {
    if (key === "__proto__" || key === "constructor" || key === "prototype") {
      throw new Error(`${label} contains a forbidden key`);
    }
    result[key] = asCanonicalData(entry, `${label}.${key}`, depth + 1);
  }
  return result;
}

/**
 * Narrow adapter from the TypeScript artifact DAG to Flask's solver-owned
 * boundary. It deliberately sends no caller-authored path or executable.
 */
export class FlaskCanonicalSolverGateway implements CanonicalSolverGateway {
  constructor(private readonly bridge: MetaClawFlaskBridge) {}

  async constructRegisteredSkill(request: Readonly<{
    workflowId: string;
    taskId: string;
    skill: MetaClawSkillDef;
    params: Readonly<Record<string, string>>;
    userInstruction: string;
  }>): Promise<CanonicalSimulationModel> {
    const compiler = request.skill.canonical_compiler;
    if (
      request.skill.execution_interface !== "canonical_control_plane" ||
      !compiler
    ) {
      throw new Error(`skill ${dumps(request.skill.key)} is not bound to a canonical compiler`);
    }
    const response = await this.bridge.canonicalRequest("construct-skill", {
      workflow_id: request.workflowId,
      task_id: request.taskId,
      skill_key: request.skill.key,
      params: { ...request.params },
      user_instruction: request.userInstruction,
    });
    const record = asRecord(response, "canonical skill response");
    const instructionSha256 = createHash("sha256")
      .update(request.userInstruction, "utf8")
      .digest("hex");
    if (
      record.schema_version !== "metaclaw.canonical-control-plane/2.0" ||
      record.binding_format !== CANONICAL_DATA_BINDING || record.data_format !== "yaml/1" || record.model_binding_format !== CANONICAL_MODEL_BINDING ||
      record.operation !== "construct_skill" ||
      record.success !== true ||
      record.workflow_id !== request.workflowId ||
      record.task_id !== request.taskId ||
      record.skill_key !== request.skill.key ||
      record.compiler_id !== compiler.compiler_id ||
      record.compiler_manifest_sha256 !== compiler.compiler_manifest_sha256 ||
      record.solver !== compiler.solver ||
      record.projection_profile !== compiler.projection_profile ||
      record.instruction_sha256 !== instructionSha256 ||
      record.launch_attempted !== false
    ) {
      throw new Error("canonical skill response is not bound to its registered compiler request");
    }
    return asRecord(record.model, "canonical skill response.model") as CanonicalSimulationModel;
  }

  async capabilitiesFor(solver: SimulationEngine): Promise<CanonicalSolverCapabilities> {
    const response = await this.bridge.canonicalRequest("capabilities", { solver });
    const capabilities = asRecord(response.capabilities, "canonical capability response.capabilities");
    if (response.schema_version !== "metaclaw.canonical-control-plane/2.0" || response.binding_format !== CANONICAL_DATA_BINDING
      || response.data_format !== "yaml/1" || response.operation !== "capabilities" || response.success !== true || response.solver !== solver
      || response.capability_profile_sha256 !== canonicalDataSha256(capabilities, "canonical-gateway")) throw new Error("canonical capability response has an invalid identity");
    return capabilities as CanonicalSolverCapabilities;
  }

  async assessCapabilities(
    request: CanonicalGatewayCapabilityAssessmentRequest,
  ): Promise<CanonicalWorkflowData> {
    return asCanonicalData(await this.bridge.canonicalRequest("capability-assess", {
      workflow_id: request.workflowId,
      task_id: request.taskId,
      solver: request.solver,
      model: request.model,
      model_sha256: request.modelSha256,
      model_binding_format: CANONICAL_MODEL_BINDING,
      capability_profile_sha256: request.capabilityProfileSha256,
      projection_profile: request.projectionProfile,
    }), "canonical capability assessment response");
  }

  async generateProject(request: CanonicalGatewayProjectRequest): Promise<CanonicalWorkflowData> {
    return asCanonicalData(await this.bridge.canonicalRequest("project-generate", {
      workflow_id: request.workflowId,
      task_id: request.taskId,
      solver: request.solver,
      model: request.model,
      model_sha256: request.modelSha256,
      model_binding_format: CANONICAL_MODEL_BINDING,
      capability_artifact_sha256: request.capabilityArtifactSha256,
      projection_profile: request.projectionProfile,
      projection_assessment: request.projectionAssessment,
      projection_profile_sha256: request.projectionProfileSha256,
      projection_assessment_sha256: request.projectionAssessmentSha256,
    }), "canonical project response");
  }

  async preflightProject(request: CanonicalGatewayPreflightRequest): Promise<CanonicalWorkflowData> {
    return asCanonicalData(await this.bridge.canonicalRequest("preflight", {
      workflow_id: request.workflowId,
      task_id: request.taskId,
      solver: request.solver,
      project_artifact_sha256: request.projectArtifactSha256,
      project: request.project,
    }), "canonical preflight response");
  }

  async solveProject(request: CanonicalGatewaySolveRequest): Promise<CanonicalWorkflowData> {
    return asCanonicalData(await this.bridge.canonicalRequest("solve", {
      workflow_id: request.workflowId,
      task_id: request.taskId,
      solver: request.solver,
      project_artifact_sha256: request.projectArtifactSha256,
      preflight_artifact_sha256: request.preflightArtifactSha256,
      project: request.project,
      preflight: request.preflight,
      authorization: request.authorization,
    }), "canonical solve response");
  }

  async inspectResults(request: CanonicalGatewayInspectRequest): Promise<CanonicalWorkflowData> {
    return asCanonicalData(await this.bridge.canonicalRequest("results-inspect", {
      workflow_id: request.workflowId,
      task_id: request.taskId,
      solver: request.solver,
      run_artifact_sha256: request.runArtifactSha256,
      run: request.run,
    }), "canonical result response");
  }
}
