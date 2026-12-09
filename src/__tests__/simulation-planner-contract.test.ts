import { serialize as yaml } from "../utils/yaml-browser.mjs";
import { describe, expect, it } from "vitest";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import {
  buildSimulationPlannerToolRegistry,
  parseSimulationPlannerReply,
  SIMULATION_PLANNER_SCHEMA_VERSION,
} from "../metaclaw/simulation-planner-contract.js";

it.each(["problem_yaml_path", "problem_json_path"])("rejects planner-authored problem file authority: %s", (key) => {
  const raw = yaml({
    schema_version: SIMULATION_PLANNER_SCHEMA_VERSION,
    disposition: "plan",
    confidence: "high",
    tasks: [{ id: "simulate_case", tool: "simulate", arguments: {
      skill: "near_field_profile", params: { [key]: "C:/private/problem.yaml" },
    }, depends_on: [] }],
  });
  expect(parseSimulationPlannerReply(raw, [skill()], "simulate the reviewed near field").ok).toBe(false);
});

function skill(overrides: Partial<MetaClawSkillDef> = {}): MetaClawSkillDef {
  return {
    key: "near_field_profile",
    label: "Near field profile",
    engine: "hfss",
    defaults: {
      cell_width: 2.4,
      metal_material: "copper",
      requested_outputs: ["near_field_e"],
    },
    output_contract: {
      kind: "near_field",
      format: "volume",
      quantity: "ComplexMag_E",
      quantity_semantics: "phase_independent_full_vector_magnitude",
    },
    implemented: true,
    ...overrides,
  };
}

function canonicalSkill(): MetaClawSkillDef {
  return {
    key: "hfss_canonical_nearfield",
    label: "HFSS canonical near field",
    engine: "hfss",
    execution_interface: "canonical_control_plane",
    canonical_compiler: {
      schema_version: "metaclaw.canonical-skill-compiler/1.0",
      compiler_id: "hfss_canonical_nearfield_v1",
      solver: "hfss",
      projection_profile: "hfss_v242_canonical_source_v1",
      output_domain: "near_field",
      compiler_manifest_sha256: "1".repeat(64),
      parameters: {
        frequency_ghz: {
          type: "number",
          default: 5.8,
          minimum: 0.001,
          maximum: 1_000_000,
          canonical_unit: "GHz",
        },
        substrate_er: {
          type: "number",
          default: 2.2,
          minimum: 1,
          maximum: 100_000,
          canonical_unit: "1",
        },
      },
    },
    defaults: { frequency_ghz: 5.8, substrate_er: 2.2 },
    implemented: true,
  };
}

function canonicalWorkflow(params: Record<string, unknown>): string {
  return yaml({
    schema_version: SIMULATION_PLANNER_SCHEMA_VERSION,
    disposition: "plan",
    confidence: "high",
    reason: "Use the exact registered compiler contract.",
    tasks: [
      {
        id: "construct",
        tool: "canonical_model_construct",
        arguments: { skill: "hfss_canonical_nearfield", params },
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
        arguments: { solver: "hfss", projection_profile: "hfss_v242_canonical_source_v1" },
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
    ],
  });
}

describe("simulation planner contract", () => {
  it("publishes canonical units, enums, and immutable output semantics", () => {
    const registry = buildSimulationPlannerToolRegistry([skill()]);
    const definition = registry.skills[0];
    expect(definition.parameters).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ name: "cell_width", canonical_unit: "mm" }),
        expect.objectContaining({
          name: "metal_material",
          allowed_values: ["copper", "aluminum", "gold", "silver", "pec"],
        }),
        expect.objectContaining({ name: "requested_outputs", type: "string_list" }),
      ]),
    );
    expect(definition.output_semantics).toMatchObject({
      kind: "near_field",
      format: "volume",
      quantity: "ComplexMag_E",
    });
  });

  it("surfaces COMSOL requested field names and units from its immutable problem", () => {
    const registry = buildSimulationPlannerToolRegistry([
      skill({
        key: "comsol_nearfield",
        engine: "comsol",
        defaults: {
          multiphysics_problem: {
            requested_fields: [
              { name: "electric_field", unit: "V/m" },
              { name: "magnetic_field", unit: "A/m" },
            ],
          },
        },
        output_contract: undefined,
        immutable_defaults: ["multiphysics_problem"],
      }),
    ]);
    expect(registry.skills[0].output_semantics).toMatchObject({
      kind: "near_field",
      requested_quantities: ["electric_field", "magnetic_field"],
      units: ["V/m", "A/m"],
      immutable: true,
    });
  });

  it("normalizes model-planned units and output enums before producing a task", () => {
    const raw = yaml({
      schema_version: SIMULATION_PLANNER_SCHEMA_VERSION,
      disposition: "plan",
      confidence: "high",
      reason: "Use the reviewed profile.",
      tasks: [
        {
          id: "simulate_case",
          tool: "simulate",
          arguments: {
            skill: "near_field_profile",
            params: {
              cell_width: "2.4 cm",
              metal_material: "aluminium",
              requested_outputs: ["E-field", "far field"],
            },
          },
          depends_on: [],
        },
      ],
    });
    const result = parseSimulationPlannerReply(raw, [skill()], "simulate the reviewed near field");
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.decision.tasks?.[0]?.params).toMatchObject({
        cell_width: "24",
        metal_material: "aluminum",
        requested_outputs: "near_field_e,far_field",
      });
    }
  });

  it("rejects an output enum that the typed request contract does not support", () => {
    const raw = yaml({
      schema_version: SIMULATION_PLANNER_SCHEMA_VERSION,
      disposition: "plan",
      confidence: "high",
      tasks: [
        {
          id: "simulate_case",
          tool: "simulate",
          arguments: {
            skill: "near_field_profile",
            params: { requested_outputs: ["thermal rainbow"] },
          },
          depends_on: [],
        },
      ],
    });
    const result = parseSimulationPlannerReply(raw, [skill()], "simulate impossible output");
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.errors.join(" ")).toMatch(/unsupported output|allowed/i);
  });

  it("publishes and enforces the exact canonical compiler parameter contract", () => {
    const compilerSkill = canonicalSkill();
    const registry = buildSimulationPlannerToolRegistry([compilerSkill], {
      canonicalDispatcherConnected: true,
    });
    expect(registry.skills[0].parameters).toEqual([
      {
        name: "frequency_ghz",
        type: "number",
        default: 5.8,
        minimum: 0.001,
        maximum: 1_000_000,
        canonical_unit: "GHz",
      },
      {
        name: "substrate_er",
        type: "number",
        default: 2.2,
        minimum: 1,
        maximum: 100_000,
        canonical_unit: "1",
      },
    ]);

    const normalized = parseSimulationPlannerReply(
      canonicalWorkflow({ frequency_ghz: "6000 MHz", substrate_er: 3.2 }),
      [compilerSkill],
      "Use the exact compiler parameters.",
      { canonicalDispatcherConnected: true },
    );
    expect(normalized.ok).toBe(true);
    if (normalized.ok) {
      expect(normalized.decision.tasks[0]?.params).toEqual({
        frequency_ghz: "6",
        substrate_er: "3.2",
      });
    }

    const belowCompilerMinimum = parseSimulationPlannerReply(
      canonicalWorkflow({ frequency_ghz: "0.0005 GHz" }),
      [compilerSkill],
      "Try a value below the compiler contract.",
      { canonicalDispatcherConnected: true },
    );
    expect(belowCompilerMinimum.ok).toBe(false);
    if (!belowCompilerMinimum.ok) {
      expect(belowCompilerMinimum.errors.join(" ")).toContain("at least 0.001");
    }
  });

  it("rejects legacy-generic parameters absent from a canonical compiler manifest", () => {
    const compilerSkill = canonicalSkill();
    const result = parseSimulationPlannerReply(
      canonicalWorkflow({ mesh_density: "fine" }),
      [compilerSkill],
      "Try to smuggle a generic parameter into the compiler.",
      { canonicalDispatcherConnected: true },
    );
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.errors.join(" ")).toContain(
        'mesh_density is not declared by skill "hfss_canonical_nearfield"',
      );
    }
  });
});


describe("typed planner YAML envelope", () => {
  it("rejects duplicate keys, fences, aliases and extra documents before task validation", () => {
    const valid = yaml({ schema_version: SIMULATION_PLANNER_SCHEMA_VERSION, disposition: "clarify", reply: "Which skill?", confidence: "low", tasks: [] });
    expect(parseSimulationPlannerReply(valid, [], "test").ok).toBe(true);
    for (const bad of [valid + "tasks: []\n", "```yaml\n" + valid + "```", valid + "---\n{}", valid + "alias: &a value\n", "[status]"]) {
      expect(parseSimulationPlannerReply(bad, [], "test").ok).toBe(false);
    }
  });
});
