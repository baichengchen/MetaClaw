import { CANONICAL_DATA_BINDING, canonicalDataSha256 } from "../utils/canonical-yaml.js";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  CANONICAL_UNITS,
  CANONICAL_MODEL_BINDING,
  type CanonicalSimulationModel,
  type CanonicalSolverCapabilities,
} from "../agents/ir/canonical/contract.js";
import {
  CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
  createCanonicalWorkflowHandlers,
  type CanonicalSolverGateway,
} from "../metaclaw/canonical-control-plane.js";
import {
  CanonicalWorkflowArtifactStore,
  CanonicalWorkflowDispatcher,
} from "../metaclaw/canonical-workflow.js";
import type { MetaClawConsolePlanTask } from "../metaclaw/llm-provider.js";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";

const temporaryDirectories: string[] = [];

afterEach(async () => {
  await Promise.all(
    temporaryDirectories.splice(0).map((directory) =>
      fs.rm(directory, { recursive: true, force: true }),
    ),
  );
});

function model(): CanonicalSimulationModel {
  return {
    schema: { name: "metaclaw.canonical_simulation", version: "1.0" },
    id: "GatewayModel",
    units: { ...CANONICAL_UNITS },
    coordinateSystem: "right_handed_z_up",
    parameters: [],
    materials: [{
      id: "Dielectric",
      name: "Explicit dielectric",
      kind: "dielectric",
      electromagnetic: {
        relativePermittivity: { representation: "scalar", value: 2.2, unit: "1" },
        relativePermeability: { representation: "scalar", value: 1, unit: "1" },
        electricLossTangent: { representation: "scalar", value: 0.001, unit: "1" },
      },
    }],
    geometry: [{
      id: "Body",
      kind: "primitive",
      definition: { primitive: "box", size: [10, 8, 1], unit: "mm" },
      materialId: "Dielectric",
      transforms: [{ kind: "translate", vector: [0, 0, 0.5], unit: "mm", basis: "project" }],
    }],
    excitations: [{
      id: "Wave",
      kind: "plane_wave",
      propagationDirection: [0, 0, -1],
      polarization: [1, 0, 0],
      amplitude: { value: 1, unit: "V/m" },
      phase: { value: 0, unit: "deg" },
    }],
    boundaries: [],
    monitors: [{
      id: "Near",
      kind: "near_field",
      fields: ["E"],
      components: ["magnitude"],
      grid: { origin: [-5, -4, 1], spacing: [1, 1, 1], counts: [11, 9, 1], unit: "mm" },
      sampling: { domain: "frequency", frequencies: { kind: "single", value: 60, unit: "GHz" } },
      complexRepresentation: "real_imag",
    }],
    studies: [{
      id: "Study",
      kind: "frequency_domain_em",
      geometryIds: ["Body"],
      excitationIds: ["Wave"],
      boundaryIds: [],
      monitorIds: ["Near"],
      frequencies: { kind: "single", value: 60, unit: "GHz" },
      outputs: ["near_field_e"],
    }],
  };
}

function capabilities(overrides: Partial<CanonicalSolverCapabilities> = {}): CanonicalSolverCapabilities {
  return {
    profileVersion: "1.0",
    target: "hfss",
    canonicalSchemaVersions: ["1.0"],
    projectGeneration: "solver_script",
    lifecycle: {
      deterministicSource: { status: "implemented_unverified", evidence: [] },
      nativeProjectMaterialization: { status: "implemented_unverified", evidence: [] },
      physicsSetup: { status: "implemented_unverified", evidence: [] },
      solverInputGeneration: { status: "implemented_unverified", evidence: [] },
      nativeLaunch: { status: "implemented_unverified", evidence: [] },
      outputParsing: {
        near_field_e: { status: "implemented_unverified", evidence: [] },
      },
      scientificValidation: { status: "implemented_unverified", evidence: [] },
    },
    namedParameters: false,
    primitives: ["box"],
    booleans: [],
    keepBooleanOperands: false,
    transforms: {
      ordered: true,
      projectBasis: true,
      arbitraryPivot: false,
      translate: true,
      rotateAxisAngle: false,
      eulerConventions: [],
      uniformScale: false,
      nonUniformScale: false,
      negativeScale: false,
    },
    materials: {
      kinds: ["dielectric"],
      relativePermittivity: "scalar",
      relativePermeability: "scalar",
      conductivity: "none",
      electricLossTangent: "scalar",
      magneticLossTangent: "none",
      density: false,
      frequencyValidity: false,
      perfectElectricConductor: false,
    },
    excitations: {
      kinds: ["plane_wave"],
      planeWaveAmplitudePhase: true,
      portReferenceImpedance: false,
      portDrivePower: false,
    },
    boundaries: {
      kinds: [],
      pmlLayers: false,
      periodicPhaseShift: false,
      complexImpedance: false,
    },
    monitors: {
      nearField: {
        enabled: true,
        fields: ["E"],
        components: ["magnitude"],
        frequencySampling: true,
        timeSampling: false,
        cartesianGrid: true,
        complexRepresentations: ["real_imag"],
      },
      farField: {
        enabled: false,
        quantities: [],
        polarizations: [],
        angularSampling: false,
        frequencySampling: false,
        normalizations: [],
      },
    },
    studies: ["frequency_domain_em"],
    outputs: ["near_field_e"],
    mesh: {
      maxElementSize: false,
      cellsPerWavelength: false,
      adaptivePasses: false,
      convergenceDelta: false,
    },
    ...overrides,
  };
}

function workflow(canonicalModel = model()): MetaClawConsolePlanTask[] {
  return [
    { id: "construct", action: "canonical_model_construct", canonical_model: canonicalModel, params: {}, depends_on: [] },
    { id: "validate", action: "canonical_model_validate", params: {}, depends_on: ["construct"] },
    { id: "negotiate", action: "solver_capabilities_negotiate", solver: "hfss", projection_profile: "hfss_v242_canonical_source_v1", params: {}, depends_on: ["validate"] },
    { id: "generate", action: "solver_project_generate", solver: "hfss", params: {}, depends_on: ["validate", "negotiate"] },
    { id: "preflight", action: "solver_preflight", solver: "hfss", params: {}, depends_on: ["generate"] },
    { id: "solve", action: "solver_solve", solver: "hfss", params: {}, depends_on: ["generate", "preflight"] },
    { id: "inspect", action: "solver_results_inspect", solver: "hfss", params: {}, depends_on: ["solve"] },
  ];
}

function sealEnvelope<T extends Record<string, unknown>>(value: T): T {
  if (value.operation !== "capability_assess") return value;
  const core = { ...value }; delete core.assessment_sha256;
  return { ...core, assessment_sha256: canonicalDataSha256(core, "canonical-gateway") } as T;
}

function gateway(profile = capabilities()): CanonicalSolverGateway {
  return {
    constructRegisteredSkill: vi.fn(async () => model()),
    capabilitiesFor: vi.fn(async () => profile),
    assessCapabilities: vi.fn(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "capability_assess",
      solver: request.solver,
      success: true,
      model_sha256: request.modelSha256,
      capability_profile_sha256: request.capabilityProfileSha256,
      projection_profile: request.projectionProfile,
      projection_profile_sha256: "b".repeat(64),
      assessment_sha256: "c".repeat(64),
      compatible: true,
      exact: true,
      issues: [],
      projection_sha256: "a".repeat(64),
    })),
    generateProject: vi.fn(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "project_generate",
      solver: request.solver,
      success: true,
      model_sha256: request.modelSha256,
      capability_artifact_sha256: request.capabilityArtifactSha256,
      projection_profile_sha256: request.projectionProfileSha256,
      projection_assessment_sha256: request.projectionAssessmentSha256,
      lifecycle_state: "deterministic_source_emitted",
      manifest: { source_emitted: true, native_project_created: false },
    })),
    preflightProject: vi.fn(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "preflight",
      solver: request.solver,
      success: true,
      project_artifact_sha256: request.projectArtifactSha256,
      ready_to_solve: true,
    })),
    solveProject: vi.fn(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "solve",
      solver: request.solver,
      success: true,
      project_artifact_sha256: request.projectArtifactSha256,
      preflight_artifact_sha256: request.preflightArtifactSha256,
      terminal: true,
      launch_attempted: true,
      results_available: true,
      scientific_success: false,
      solver_execution_verified: true,
      solver_exit_code: 0,
    })),
    inspectResults: vi.fn(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "results_inspect",
      solver: request.solver,
      success: true,
      run_artifact_sha256: request.runArtifactSha256,
      results_available: true,
      scientific_success: false,
      solver_execution_verified: true,
      result_semantics_verified: false,
      reason: "test parser is intentionally not scientifically certified",
    })),
  };
}

async function store(): Promise<CanonicalWorkflowArtifactStore> {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "metaclaw-canonical-control-"));
  temporaryDirectories.push(directory);
  return new CanonicalWorkflowArtifactStore(directory);
}

describe("canonical control-plane handlers", () => {
  it("executes the entire hash-bound lifecycle while keeping launch authority out of model data", async () => {
    const fakeGateway = gateway();
    const dispatcher = new CanonicalWorkflowDispatcher(
      await store(),
      createCanonicalWorkflowHandlers(fakeGateway, []),
    );
    const execution = await dispatcher.execute(workflow(), {
      userInstruction: "Build and solve the explicit near-field model.",
      registeredSolvers: new Set(["hfss"]),
      solveAuthorizationProvider: ({ project, preflight }) => ({
        authorized: true,
        solver: "hfss",
        project_artifact_sha256: project.artifact_sha256,
        preflight_artifact_sha256: preflight.artifact_sha256,
        nonce: "reviewed_nonce_123456789",
        expires_at: new Date(Date.now() + 60_000).toISOString(),
        authorized_by: "interactive_user",
      }),
    });

    expect(execution.artifacts).toHaveLength(7);
    expect(execution.artifacts.map((artifact) => artifact.kind)).toEqual([
      "canonical_model",
      "validated_canonical_model",
      "solver_capability_decision",
      "solver_project_manifest",
      "solver_preflight_report",
      "solver_run_manifest",
      "solver_results_summary",
    ]);
    expect(fakeGateway.solveProject).toHaveBeenCalledTimes(1);
    const solveRequest = vi.mocked(fakeGateway.solveProject).mock.calls[0]![0];
    expect(solveRequest.authorization).toEqual(expect.objectContaining({
      nonce: "reviewed_nonce_123456789",
      authorized_by: "interactive_user",
    }));
  });

  it("halts before project generation when exact capability negotiation fails", async () => {
    const fakeGateway = gateway(capabilities({ primitives: [] }));
    const dispatcher = new CanonicalWorkflowDispatcher(
      await store(),
      createCanonicalWorkflowHandlers(fakeGateway, []),
    );

    await expect(dispatcher.execute(workflow().slice(0, 4), {
      userInstruction: "Generate only if exact.",
      registeredSolvers: new Set(["hfss"]),
    })).rejects.toThrow("blocked by incompatible or lossy capabilities");
    expect(fakeGateway.generateProject).not.toHaveBeenCalled();
  });

  it("rejects an untrusted malformed capability response before negotiation is persisted", async () => {
    const malformed = capabilities() as CanonicalSolverCapabilities & { executable?: string };
    malformed.executable = "C:\\untrusted\\solver.exe";
    const fakeGateway = gateway(malformed);
    const dispatcher = new CanonicalWorkflowDispatcher(
      await store(),
      createCanonicalWorkflowHandlers(fakeGateway, []),
    );

    await expect(dispatcher.execute(workflow().slice(0, 3), {
      userInstruction: "Reject untrusted capability extensions.",
      registeredSolvers: new Set(["hfss"]),
    })).rejects.toThrow("capability profile cannot preserve the canonical model");
    expect(fakeGateway.generateProject).not.toHaveBeenCalled();
  });

  it("rejects a model-confused adapter assessment before capability persistence", async () => {
    const fakeGateway = gateway();
    vi.mocked(fakeGateway.assessCapabilities).mockImplementationOnce(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "capability_assess",
      solver: request.solver,
      success: true,
      model_sha256: "0".repeat(64),
      capability_profile_sha256: request.capabilityProfileSha256,
      projection_profile: request.projectionProfile,
      projection_profile_sha256: "b".repeat(64),
      assessment_sha256: "c".repeat(64),
      compatible: true,
      exact: true,
      issues: [],
    }));
    const dispatcher = new CanonicalWorkflowDispatcher(
      await store(),
      createCanonicalWorkflowHandlers(fakeGateway, []),
    );

    await expect(dispatcher.execute(workflow().slice(0, 3), {
      userInstruction: "Reject an assessment for another model.",
      registeredSolvers: new Set(["hfss"]),
    })).rejects.toThrow("not bound to the canonical model");
  });

  it("persists a structured adapter incompatibility and blocks project generation", async () => {
    const fakeGateway = gateway();
    vi.mocked(fakeGateway.assessCapabilities).mockImplementationOnce(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "capability_assess",
      solver: request.solver,
      success: true,
      model_sha256: request.modelSha256,
      capability_profile_sha256: request.capabilityProfileSha256,
      projection_profile: request.projectionProfile,
      projection_profile_sha256: "b".repeat(64),
      assessment_sha256: "c".repeat(64),
      compatible: false,
      exact: false,
      issues: [{
        path: "$.geometry[0]",
        code: "unsupported",
        feature: "projection:geometry",
        message: "the exact adapter projection rejected this geometry",
      }],
    }));
    const dispatcher = new CanonicalWorkflowDispatcher(
      await store(),
      createCanonicalWorkflowHandlers(fakeGateway, []),
    );

    await expect(dispatcher.execute(workflow().slice(0, 4), {
      userInstruction: "Project only if the adapter proves exactness.",
      registeredSolvers: new Set(["hfss"]),
    })).rejects.toThrow("blocked by incompatible or lossy capabilities");
    expect(fakeGateway.generateProject).not.toHaveBeenCalled();
  });

  it("rejects an unbound gateway response before persisting a project artifact", async () => {
    const fakeGateway = gateway();
    vi.mocked(fakeGateway.generateProject).mockImplementationOnce(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "project_generate",
      solver: request.solver,
      success: true,
      model_sha256: request.modelSha256,
      capability_artifact_sha256: "0".repeat(64),
    }));
    const dispatcher = new CanonicalWorkflowDispatcher(
      await store(),
      createCanonicalWorkflowHandlers(fakeGateway, []),
    );

    await expect(dispatcher.execute(workflow().slice(0, 4), {
      userInstruction: "Reject a confused-deputy response.",
      registeredSolvers: new Set(["hfss"]),
    })).rejects.toThrow("not bound to the capability decision");
  });

  it("rejects a terminal solve response without verified native execution", async () => {
    const fakeGateway = gateway();
    vi.mocked(fakeGateway.solveProject).mockImplementationOnce(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "solve",
      solver: request.solver,
      success: true,
      project_artifact_sha256: request.projectArtifactSha256,
      preflight_artifact_sha256: request.preflightArtifactSha256,
      terminal: true,
      launch_attempted: true,
      results_available: false,
      scientific_success: false,
      solver_execution_verified: false,
    }));
    const dispatcher = new CanonicalWorkflowDispatcher(
      await store(),
      createCanonicalWorkflowHandlers(fakeGateway, []),
    );

    await expect(dispatcher.execute(workflow().slice(0, 6), {
      userInstruction: "Solve only with verified execution.",
      registeredSolvers: new Set(["hfss"]),
      solveAuthorizationProvider: ({ project, preflight }) => ({
        authorized: true,
        solver: "hfss",
        project_artifact_sha256: project.artifact_sha256,
        preflight_artifact_sha256: preflight.artifact_sha256,
        nonce: "unverified_solve_nonce_12345",
        expires_at: new Date(Date.now() + 60_000).toISOString(),
        authorized_by: "interactive_user",
      }),
    })).rejects.toThrow(/did not verify native solver execution/i);
  });

  it("rejects scientific success when result semantics are unverified", async () => {
    const fakeGateway = gateway();
    vi.mocked(fakeGateway.inspectResults).mockImplementationOnce(async (request) => sealEnvelope({
      schema_version: CANONICAL_CONTROL_PLANE_PAYLOAD_SCHEMA,
      binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
      operation: "results_inspect",
      solver: request.solver,
      success: true,
      run_artifact_sha256: request.runArtifactSha256,
      results_available: true,
      scientific_success: true,
      solver_execution_verified: true,
      result_semantics_verified: false,
    }));
    const dispatcher = new CanonicalWorkflowDispatcher(
      await store(),
      createCanonicalWorkflowHandlers(fakeGateway, []),
    );

    await expect(dispatcher.execute(workflow(), {
      userInstruction: "Inspect only certified results.",
      registeredSolvers: new Set(["hfss"]),
      solveAuthorizationProvider: ({ project, preflight }) => ({
        authorized: true,
        solver: "hfss",
        project_artifact_sha256: project.artifact_sha256,
        preflight_artifact_sha256: preflight.artifact_sha256,
        nonce: "unverified_result_nonce_12345",
        expires_at: new Date(Date.now() + 60_000).toISOString(),
        authorized_by: "interactive_user",
      }),
    })).rejects.toThrow(/scientific success requires available, semantics-verified results/i);
  });

  it("constructs a known skill only through the trusted gateway", async () => {
    const fakeGateway = gateway();
    const skills: MetaClawSkillDef[] = [{
      key: "known_case",
      label: "Known case",
      engine: "hfss",
      execution_interface: "canonical_control_plane",
      canonical_compiler: {
        schema_version: "metaclaw.canonical-skill-compiler/1.0",
        compiler_id: "known_case_v1",
        solver: "hfss",
        projection_profile: "hfss_v242_canonical_source_v1",
        output_domain: "near_field",
        compiler_manifest_sha256: "1".repeat(64),
        parameters: {
          frequency_ghz: {
            type: "number",
            default: 60,
            minimum: 0.001,
            maximum: 1_000_000,
            canonical_unit: "GHz",
          },
        },
      },
      implemented: true,
      defaults: { frequency_ghz: 60 },
    }];
    const dispatcher = new CanonicalWorkflowDispatcher(
      await store(),
      createCanonicalWorkflowHandlers(fakeGateway, skills),
    );
    const tasks = workflow();
    tasks[0] = {
      id: "construct",
      action: "canonical_model_construct",
      skill: "known_case",
      params: { frequency_ghz: "61" },
      description: "Use the reviewed skill.",
      depends_on: [],
    };
    const execution = await dispatcher.execute(tasks.slice(0, 2), {
      userInstruction: "Use the reviewed skill.",
      registeredSolvers: new Set(["hfss"]),
    });

    expect(execution.artifacts).toHaveLength(2);
    expect(fakeGateway.constructRegisteredSkill).toHaveBeenCalledWith(
      expect.objectContaining({
        skill: expect.objectContaining({ key: "known_case" }),
        params: { frequency_ghz: "61" },
      }),
    );
  });
});
