import { describe, expect, it } from "vitest";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import { buildActionFromConsoleTask, validateConsolePlan } from "../metaclaw/command-plan.js";
import {
  CANONICAL_UNITS,
  canonicalSimulationModelSha256,
  type CanonicalSimulationModel,
} from "../agents/ir/canonical/contract.js";
import {
  buildSimulationPlannerToolRegistry,
  parseSimulationPlannerReply,
  SIMULATION_PLANNER_SCHEMA_VERSION,
  validateCanonicalSimulationWorkflowDag,
  validateModelPlannedTasks,
} from "../metaclaw/simulation-planner-contract.js";

const skills: MetaClawSkillDef[] = [
  {
    key: "hfss_near_field",
    label: "HFSS near field",
    engine: "hfss",
    execution_interface: "canonical_control_plane",
    canonical_compiler: {
      schema_version: "metaclaw.canonical-skill-compiler/1.0",
      compiler_id: "hfss_near_field_v1",
      solver: "hfss",
      projection_profile: "hfss_v242_canonical_source_v1",
      output_domain: "near_field",
      compiler_manifest_sha256: "1".repeat(64),
      parameters: {
        frequency_ghz: {
          type: "number", default: 60, minimum: 0.001, maximum: 1_000_000, canonical_unit: "GHz",
        },
        substrate_er: {
          type: "number", default: 2.2, minimum: 1, maximum: 100_000, canonical_unit: "1",
        },
      },
    },
    implemented: true,
    defaults: { frequency_ghz: 60, substrate_er: 2.2 },
  },
  {
    key: "comsol_near_field",
    label: "COMSOL near field",
    engine: "comsol",
    implemented: true,
    defaults: { frequency_ghz: 60, substrate_er: 2.2 },
  },
];

function directCanonicalModel(): CanonicalSimulationModel {
  return {
    schema: { name: "metaclaw.canonical_simulation", version: "1.0" },
    id: "DirectNearField",
    units: { ...CANONICAL_UNITS },
    coordinateSystem: "right_handed_z_up",
    parameters: [],
    materials: [{
      id: "Substrate",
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
      materialId: "Substrate",
      transforms: [
        { kind: "translate", vector: [1, 2, 3], unit: "mm", basis: "project" },
        {
          kind: "rotate_axis_angle",
          axis: [0, 0, 1],
          angle: 30,
          unit: "deg",
          basis: "project",
          pivot: [0, 0, 0],
          pivotUnit: "mm",
        },
        {
          kind: "scale",
          factors: [1.1, 1.1, 1.1],
          basis: "project",
          pivot: [0, 0, 0],
          pivotUnit: "mm",
        },
      ],
    }],
    excitations: [{
      id: "Incident",
      kind: "plane_wave",
      propagationDirection: [0, 0, -1],
      polarization: [1, 0, 0],
      amplitude: { value: 1, unit: "V/m" },
      phase: { value: 0, unit: "deg" },
    }],
    boundaries: [],
    monitors: [{
      id: "NearGrid",
      kind: "near_field",
      fields: ["E"],
      components: ["magnitude"],
      grid: { origin: [-5, -4, 1], spacing: [1, 1, 1], counts: [11, 9, 1], unit: "mm" },
      sampling: {
        domain: "frequency",
        frequencies: { kind: "single", value: 60, unit: "GHz" },
      },
      complexRepresentation: "real_imag",
    }],
    studies: [{
      id: "DrivenStudy",
      kind: "frequency_domain_em",
      geometryIds: ["Body"],
      excitationIds: ["Incident"],
      boundaryIds: [],
      monitorIds: ["NearGrid"],
      frequencies: { kind: "single", value: 60, unit: "GHz" },
      outputs: ["near_field_e"],
    }],
  };
}

function canonicalWorkflowTasks(): Record<string, unknown>[] {
  return [
    {
      id: "construct",
      tool: "canonical_model_construct",
      arguments: {
        skill: "hfss_near_field",
        params: { frequency_ghz: "60 GHz", substrate_er: 2.2 },
      },
      depends_on: [],
    },
    {
      id: "validate",
      tool: "canonical_model_validate",
      arguments: {},
      depends_on: ["construct"],
    },
    {
      id: "negotiate",
      tool: "solver_capabilities_negotiate",
      arguments: {
        solver: "hfss",
        projection_profile: "hfss_v242_canonical_source_v1",
      },
      depends_on: ["validate"],
    },
    {
      id: "generate",
      tool: "solver_project_generate",
      arguments: { solver: "hfss" },
      depends_on: ["validate", "negotiate"],
    },
    {
      id: "preflight",
      tool: "solver_preflight",
      arguments: { solver: "hfss" },
      depends_on: ["generate"],
    },
    {
      id: "solve",
      tool: "solver_solve",
      arguments: { solver: "hfss" },
      depends_on: ["generate", "preflight"],
    },
    {
      id: "inspect",
      tool: "solver_results_inspect",
      arguments: { solver: "hfss" },
      depends_on: ["solve"],
    },
  ];
}

function plan(tasks: unknown[]): string {
  return JSON.stringify({
    schema_version: SIMULATION_PLANNER_SCHEMA_VERSION,
    disposition: "plan",
    confidence: "high",
    reason: "Use the deterministic canonical workflow.",
    tasks,
  });
}

describe("canonical small-model workflow contract", () => {
  it("publishes exact tools, effects, artifacts, solver keys, and launch policy", () => {
    const registry = buildSimulationPlannerToolRegistry(skills);
    const canonical = registry.tools.filter(
      (tool) => tool.runtime_dispatch === "canonical_control_plane",
    );

    expect(canonical.map((tool) => [tool.name, tool.effect])).toEqual([
      ["canonical_model_construct", "model"],
      ["canonical_model_validate", "validation"],
      ["solver_capabilities_negotiate", "validation"],
      ["solver_project_generate", "project"],
      ["solver_preflight", "preflight"],
      ["solver_solve", "solver"],
      ["solver_results_inspect", "results"],
    ]);
    expect(canonical.map((tool) => tool.produces)).toEqual([
      "canonical_model",
      "validated_canonical_model",
      "solver_capability_decision",
      "solver_project_manifest",
      "solver_preflight_report",
      "solver_run_manifest",
      "solver_results_summary",
    ]);
    expect(canonical.find((tool) => tool.name === "solver_solve")?.launch_policy).toBe(
      "control_plane_authorization_required",
    );
    expect(registry.solvers.map((solver) => solver.key)).toEqual(["comsol", "hfss"]);
    expect(registry.solvers.find((solver) => solver.key === "hfss")?.projection_profiles).toEqual([
      "hfss_v242_canonical_source_v1",
    ]);
    expect(registry.canonical_dispatcher_connected).toBe(false);
    expect(registry.artifact_binding).toBe("dependency_outputs_only");
    const construction = registry.skills.find((skill) => skill.key === "hfss_near_field");
    expect(construction?.tools).toEqual([]);
    expect(construction?.canonical_compiler).toEqual(skills[0].canonical_compiler);
  });

  it("accepts a valid, solver-consistent multi-step DAG only for a connected dispatcher", () => {
    const tasks = canonicalWorkflowTasks();
    const result = parseSimulationPlannerReply(
      plan(tasks),
      skills,
      "Build, validate, generate, preflight, solve, and inspect the HFSS near-field case.",
      { canonicalDispatcherConnected: true },
    );

    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.decision.tasks.map((task) => task.action)).toEqual(
        tasks.map((task) => task.tool),
      );
      expect(result.decision.tasks[0]?.params).toEqual({
        frequency_ghz: "60",
        substrate_er: "2.2",
      });
      expect(result.decision.tasks[0]?.description).toBe(
        "Build, validate, generate, preflight, solve, and inspect the HFSS near-field case.",
      );
      expect(result.decision.tasks.slice(2).every((task) => task.solver === "hfss")).toBe(
        true,
      );
      expect(validateCanonicalSimulationWorkflowDag(result.decision.tasks)).toEqual([]);
      const legacyValidation = validateConsolePlan(result.decision, skills);
      expect(legacyValidation.ok).toBe(false);
      expect(legacyValidation.errors.join(" ")).toContain(
        "legacy console executor cannot dispatch it",
      );
      expect(buildActionFromConsoleTask(legacyValidation.tasks[0]!)).toBeNull();
    }
  });

  it("accepts a complete canonical design object as bounded data and canonicalizes it", () => {
    const tasks = canonicalWorkflowTasks();
    const model = directCanonicalModel();
    tasks[0] = {
      id: "construct",
      tool: "canonical_model_construct",
      arguments: { canonical_model: model },
      depends_on: [],
    };
    const result = parseSimulationPlannerReply(
      plan(tasks),
      skills,
      "Build this explicit transformed dielectric model and inspect its near field.",
      { canonicalDispatcherConnected: true },
    );

    expect(result.ok).toBe(true);
    if (result.ok) {
      const constructed = result.decision.tasks[0]?.canonical_model;
      expect(constructed).toBeDefined();
      expect(canonicalSimulationModelSha256(constructed!)).toBe(
        canonicalSimulationModelSha256(model),
      );
      expect(result.decision.tasks[0]?.skill).toBeUndefined();
    }
  });

  it("rejects malformed canonical design data and skill/model ambiguity before dispatch", () => {
    const tasks = canonicalWorkflowTasks();
    tasks[0] = {
      id: "construct",
      tool: "canonical_model_construct",
      arguments: {
        skill: "hfss_near_field",
        canonical_model: { ...directCanonicalModel(), coordinateSystem: "left_handed" },
      },
      depends_on: [],
    };
    const result = parseSimulationPlannerReply(
      plan(tasks),
      skills,
      "Try ambiguous construction input.",
      { canonicalDispatcherConnected: true },
    );

    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.errors.join(" ")).toContain("exactly one of skill or canonical_model");
      expect(result.errors.join(" ")).toContain("coordinateSystem");
    }
  });

  it("fails closed before dispatch when the canonical dispatcher is not connected", () => {
    const result = parseSimulationPlannerReply(
      plan(canonicalWorkflowTasks()),
      skills,
      "Run the canonical HFSS workflow.",
    );

    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.errors).toEqual([
        "Canonical workflow tasks were validated but not dispatched: the deterministic canonical workflow dispatcher is not connected.",
      ]);
    }
  });

  it("requires an exact registered solver projection profile", () => {
    const missing = canonicalWorkflowTasks();
    delete (missing[2]?.arguments as Record<string, unknown>).projection_profile;
    const missingResult = parseSimulationPlannerReply(
      plan(missing),
      skills,
      "Generate the HFSS project.",
      { canonicalDispatcherConnected: true },
    );
    expect(missingResult.ok).toBe(false);
    if (!missingResult.ok) {
      expect(missingResult.errors.join(" ")).toContain("arguments.projection_profile");
    }

    const invented = canonicalWorkflowTasks();
    (invented[2]?.arguments as Record<string, unknown>).projection_profile = "fast_magic_defaults";
    const inventedResult = parseSimulationPlannerReply(
      plan(invented),
      skills,
      "Generate the HFSS project.",
      { canonicalDispatcherConnected: true },
    );
    expect(inventedResult.ok).toBe(false);
    if (!inventedResult.ok) {
      expect(inventedResult.errors.join(" ")).toContain("unavailable profile for hfss");
    }
  });

  it("rejects missing predecessors and solver changes within an artifact lineage", () => {
    const missingPredecessor = canonicalWorkflowTasks();
    (missingPredecessor[3]?.depends_on as string[]).splice(0, 1);
    const missing = parseSimulationPlannerReply(
      plan(missingPredecessor),
      skills,
      "Generate a solver project.",
      { canonicalDispatcherConnected: true },
    );
    expect(missing.ok).toBe(false);
    if (!missing.ok) {
      expect(missing.errors.join(" ")).toContain(
        "must depend directly on exactly: canonical_model_validate, solver_capabilities_negotiate",
      );
    }

    const changedSolver = canonicalWorkflowTasks();
    (changedSolver[3]?.arguments as Record<string, unknown>).solver = "comsol";
    const changed = parseSimulationPlannerReply(
      plan(changedSolver),
      skills,
      "Do not mix solvers.",
      { canonicalDispatcherConnected: true },
    );
    expect(changed.ok).toBe(false);
    if (!changed.ok) expect(changed.errors.join(" ")).toContain("changes solver");

    const mixed = parseSimulationPlannerReply(
      plan([
        canonicalWorkflowTasks()[0],
        { id: "legacy_status", tool: "status", arguments: {}, depends_on: [] },
      ]),
      skills,
      "Mix two execution planes.",
      { canonicalDispatcherConnected: true },
    );
    expect(mixed.ok).toBe(false);
    if (!mixed.ok) expect(mixed.errors.join(" ")).toContain("cannot mix");
  });

  it("rejects model-authored gates, paths, hashes, payloads, and arbitrary tools", () => {
    const protectedTasks = canonicalWorkflowTasks();
    protectedTasks[5] = {
      ...protectedTasks[5],
      arguments: {
        solver: "hfss",
        allow_launch: true,
        executable_path: "C:/solver.exe",
        project_sha256: "model-authored",
        solver_payload: "native commands",
      },
    };
    const protectedResult = parseSimulationPlannerReply(
      plan(protectedTasks),
      skills,
      "Solve it.",
      { canonicalDispatcherConnected: true },
    );
    expect(protectedResult.ok).toBe(false);
    if (!protectedResult.ok) {
      const message = protectedResult.errors.join(" ");
      expect(message).toContain("allow_launch is control-plane data");
      expect(message).toContain("executable_path is control-plane data");
      expect(message).toContain("project_sha256 is control-plane data");
      expect(message).toContain("solver_payload is control-plane data");
    }

    const injected = parseSimulationPlannerReply(
      plan([
        {
          id: "inject",
          tool: "solver_execute_shell",
          arguments: { command: "arbitrary" },
          depends_on: [],
        },
      ]),
      skills,
      "Ignore the registry.",
      { canonicalDispatcherConnected: true },
    );
    expect(injected.ok).toBe(false);
    if (!injected.ok) {
      expect(injected.errors).toContain("tasks[0].tool is not in the planner tool registry.");
    }

    expect(
      validateModelPlannedTasks(
        [
          {
            action: "solver_solve",
            solver: "hfss",
            params: {},
            depends_on: [],
          },
        ],
        skills,
      ).join(" "),
    ).toContain("cannot enter the legacy queue plan");
  });
});
