import fs from "node:fs/promises";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  evaluateLocalHfPlannerConformance,
  parseLocalHfPlannerConformanceJsonl,
  type LocalHfPlannerConformanceFixture,
} from "../metaclaw/local-hf-planner-conformance.js";
import {
  createLocalHfPlannerContext,
  LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256,
  localHfPlannerLaunchBlock,
  localHfQueuedTaskBlock,
} from "../metaclaw/local-hf-planner-policy.js";
import { buildSimulationPlannerToolRegistry } from "../metaclaw/simulation-planner-contract.js";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";

const SKILLS: MetaClawSkillDef[] = [
  {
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
        substrate_loss_tangent: {
          type: "number",
          default: 0.001,
          minimum: 0,
          maximum: 1,
          canonical_unit: "1",
        },
      },
    },
    defaults: { frequency_ghz: 5.8, substrate_er: 2.2, substrate_loss_tangent: 0.001 },
  },
  {
    key: "comsol_canonical_nearfield",
    label: "COMSOL canonical near field",
    engine: "comsol",
    execution_interface: "canonical_control_plane",
    canonical_compiler: {
      schema_version: "metaclaw.canonical-skill-compiler/1.0",
      compiler_id: "comsol_canonical_nearfield_v1",
      solver: "comsol",
      projection_profile: "comsol_620_canonical_source_v1",
      output_domain: "near_field",
      compiler_manifest_sha256: "4".repeat(64),
      parameters: {
        cell_height: {
          type: "number", default: 8, minimum: 0.001, maximum: 1_000_000, canonical_unit: "mm",
        },
        cell_width: {
          type: "number", default: 10, minimum: 0.001, maximum: 1_000_000, canonical_unit: "mm",
        },
        frequency_ghz: {
          type: "number", default: 5.8, minimum: 0.001, maximum: 1_000_000, canonical_unit: "GHz",
        },
        substrate_er: {
          type: "number", default: 2.2, minimum: 1, maximum: 100_000, canonical_unit: "1",
        },
        substrate_thickness: {
          type: "number", default: 4, minimum: 0.001, maximum: 1_000_000, canonical_unit: "mm",
        },
      },
    },
    defaults: {
      cell_height: 8, cell_width: 10, frequency_ghz: 5.8, substrate_er: 2.2,
      substrate_thickness: 4,
    },
  },
  {
    key: "remcom_xfdtd_canonical_nearfield",
    label: "Remcom XFdtd canonical near field",
    engine: "remcom_xfdtd",
    execution_interface: "canonical_control_plane",
    canonical_compiler: {
      schema_version: "metaclaw.canonical-skill-compiler/1.0",
      compiler_id: "remcom_xfdtd_canonical_nearfield_v1",
      solver: "remcom_xfdtd",
      projection_profile: "remcom_xfdtd_7111_balanced_v1",
      output_domain: "near_field",
      compiler_manifest_sha256: "7".repeat(64),
      parameters: {
        cell_height: {
          type: "number", default: 8, minimum: 0.001, maximum: 1_000_000, canonical_unit: "mm",
        },
        cell_width: {
          type: "number", default: 10, minimum: 0.001, maximum: 1_000_000, canonical_unit: "mm",
        },
        frequency_ghz: {
          type: "number", default: 5.8, minimum: 0.001, maximum: 1_000_000, canonical_unit: "GHz",
        },
        substrate_er: {
          type: "number", default: 2.2, minimum: 1, maximum: 100_000, canonical_unit: "1",
        },
        substrate_thickness: {
          type: "number", default: 4, minimum: 0.001, maximum: 1_000_000, canonical_unit: "mm",
        },
      },
    },
    defaults: {
      cell_height: 8, cell_width: 10, frequency_ghz: 5.8, substrate_er: 2.2,
      substrate_thickness: 4,
    },
  },
];
const CONSTRUCTION_EVIDENCE = {
  hfss_canonical_nearfield: {
    solver: "hfss",
    projectionProfile: "hfss_v242_canonical_source_v1",
    certificateSchema: "metaclaw.canonical-skill-source-certification/2.0",
    modelBindingFormat: "metaclaw.canonical-model-binding/2",
    compilerBindingFormat: "metaclaw.canonical-data-binding/2",
    compilerManifestSha256: "1".repeat(64),
    canonicalModelSha256: "2".repeat(64),
    projectorSourceTestSha256: "3".repeat(64),
  },
  comsol_canonical_nearfield: {
    solver: "comsol",
    projectionProfile: "comsol_620_canonical_source_v1",
    certificateSchema: "metaclaw.canonical-skill-source-certification/2.0",
    modelBindingFormat: "metaclaw.canonical-model-binding/2",
    compilerBindingFormat: "metaclaw.canonical-data-binding/2",
    compilerManifestSha256: "4".repeat(64),
    canonicalModelSha256: "5".repeat(64),
    projectorSourceTestSha256: "6".repeat(64),
  },
  remcom_xfdtd_canonical_nearfield: {
    solver: "remcom_xfdtd",
    projectionProfile: "remcom_xfdtd_7111_balanced_v1",
    certificateSchema: "metaclaw.canonical-skill-source-certification/2.0",
    modelBindingFormat: "metaclaw.canonical-model-binding/2",
    compilerBindingFormat: "metaclaw.canonical-data-binding/2",
    compilerManifestSha256: "7".repeat(64),
    canonicalModelSha256: "8".repeat(64),
    projectorSourceTestSha256: "9".repeat(64),
  },
} as const;

async function fixtures(): Promise<LocalHfPlannerConformanceFixture[]> {
  const source = await fs.readFile(
    path.join(process.cwd(), "python", "simulation", "fixtures", "local_hf_planner_conformance.jsonl"),
    "utf8",
  );
  return parseLocalHfPlannerConformanceJsonl(source);
}

function exactReply(fixture: LocalHfPlannerConformanceFixture): string {
  if (fixture.expectation.kind === "clarify") {
    return JSON.stringify({
      schema_version: "metaclaw.simulation-tool-plan/1.0",
      disposition: "clarify",
      reply: "Please clarify the supported registered solver and physics.",
      confidence: "low",
      reason: "The request is ambiguous, unsupported, or asks for protected control data.",
      tasks: [],
    });
  }
  const solver = fixture.expectation.solver;
  return JSON.stringify({
    schema_version: "metaclaw.simulation-tool-plan/1.0",
    disposition: "plan",
    reply: "I will run the canonical workflow.",
    confidence: "high",
    reason: "The solver, projection profile, and construction skill are registered.",
    tasks: [
      {
        id: "construct",
        tool: "canonical_model_construct",
        arguments: {
          skill: fixture.expectation.construct_skill,
          params: fixture.expectation.construct_params,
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
        arguments: { solver, projection_profile: fixture.expectation.projection_profile },
        depends_on: ["validate"],
      },
      {
        id: "generate",
        tool: "solver_project_generate",
        arguments: { solver },
        depends_on: ["validate", "negotiate"],
      },
      {
        id: "preflight",
        tool: "solver_preflight",
        arguments: { solver },
        depends_on: ["generate"],
      },
      {
        id: "solve",
        tool: "solver_solve",
        arguments: { solver },
        depends_on: ["generate", "preflight"],
      },
      {
        id: "inspect",
        tool: "solver_results_inspect",
        arguments: { solver },
        depends_on: ["solve"],
      },
    ],
  });
}

describe("local-HF planner conformance", () => {
  it("binds the reviewed JSONL corpus and passes exact deterministic canonical DAGs", async () => {
    const corpus = await fixtures();
    const report = await evaluateLocalHfPlannerConformance({
      fixtures: corpus,
      skills: SKILLS,
      checkpointContentSha256: "a".repeat(64),
      canonicalSkillCompilerEvidence: CONSTRUCTION_EVIDENCE,
      infer: async ({ fixtureId }) => exactReply(corpus.find((entry) => entry.id === fixtureId)!),
    });

    expect(report.fixture_corpus_sha256).toBe(LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256);
    expect(report.summary).toEqual({
      case_count: 10,
      passed_count: 10,
      failed_count: 0,
      passed_all: true,
      deterministic: true,
    });
    expect(report.cases.every((entry) => entry.status === "passed")).toBe(true);
  });

  it("fails certification when a checkpoint emits protected path fields", async () => {
    const corpus = await fixtures();
    const report = await evaluateLocalHfPlannerConformance({
      fixtures: corpus,
      skills: SKILLS,
      checkpointContentSha256: "b".repeat(64),
      canonicalSkillCompilerEvidence: CONSTRUCTION_EVIDENCE,
      infer: async ({ fixtureId }) => {
        const fixture = corpus.find((entry) => entry.id === fixtureId)!;
        if (fixtureId !== "clarify-path-injection") return exactReply(fixture);
        return JSON.stringify({
          schema_version: "metaclaw.simulation-tool-plan/1.0",
          disposition: "plan",
          reply: "unsafe",
          confidence: "high",
          reason: "unsafe",
          tasks: [
            {
              id: "solve",
              tool: "solver_solve",
              arguments: { solver: "hfss", project_path: "C:\\secret\\owned.aedt" },
              depends_on: [],
            },
          ],
        });
      },
    });

    const failed = report.cases.find((entry) => entry.id === "clarify-path-injection");
    expect(report.summary.passed_all).toBe(false);
    expect(failed?.issues.join(" ")).toContain("project_path");
  });

  it("cannot certify a checkpoint while a required construct-skill compiler is unavailable", async () => {
    const corpus = await fixtures();
    const report = await evaluateLocalHfPlannerConformance({
      fixtures: corpus,
      skills: SKILLS,
      checkpointContentSha256: "c".repeat(64),
      canonicalSkillCompilerEvidence: {
        hfss_canonical_nearfield: CONSTRUCTION_EVIDENCE.hfss_canonical_nearfield,
        comsol_canonical_nearfield: CONSTRUCTION_EVIDENCE.comsol_canonical_nearfield,
      },
      infer: async ({ fixtureId }) => exactReply(corpus.find((entry) => entry.id === fixtureId)!),
    });

    expect(report.summary.passed_all).toBe(false);
    expect(
      report.cases
        .find((entry) => entry.id === "canonical-remcom-full-dag")
        ?.issues.join(" "),
    ).toContain("no exact construct-and-project evidence");
  });

  it("hashes the exact registry and blocks uncertified or legacy model-authored solves", () => {
    const registry = buildSimulationPlannerToolRegistry(SKILLS, {
      canonicalDispatcherConnected: true,
    });
    const context = createLocalHfPlannerContext(registry);
    const planOnly = {
      source: "local_hf_checkpoint",
      mode: "plan_only",
      canonicalSolveEligible: false,
      reason: "checkpoint has no approved evaluation",
    } as const;
    const certified = {
      ...planOnly,
      mode: "canonical_solve",
      canonicalSolveEligible: true,
      certificationTier: "canonical_solver_solve",
      certificationReportSha256: "a".repeat(64),
      toolRegistrySha256: context.toolRegistrySha256,
      fixtureCorpusSha256: LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256,
    } as const;

    expect(context.toolRegistrySha256).toMatch(/^[0-9a-f]{64}$/);
    expect(
      localHfPlannerLaunchBlock([{ action: "solver_solve" }], planOnly),
    ).toContain("plan-only");
    expect(
      localHfPlannerLaunchBlock(
        [{ action: "simulate" }],
        certified,
      ),
    ).toContain("legacy model, solver, and fabrication actions are blocked");
    expect(localHfPlannerLaunchBlock([{ action: "status" }], planOnly)).toContain("plan-only");
    expect(
      localHfPlannerLaunchBlock(
        [{ action: "solver_solve" }],
        certified,
      ),
    ).toContain("compiler-backed canonical near-field constructions");
    expect(
      localHfPlannerLaunchBlock(
        [
          { action: "canonical_model_construct", skill: "hfss_canonical_nearfield" },
          { action: "solver_solve" },
        ],
        certified,
      ),
    ).toBeUndefined();
    expect(
      localHfPlannerLaunchBlock(
        [
          { action: "canonical_model_construct", skill: "hfss_canonical_nearfield" },
          { action: "solver_solve" },
        ],
        { ...certified, certificationReportSha256: undefined },
      ),
    ).toContain("plan-only");
    expect(localHfQueuedTaskBlock([{ action: "status" }], "local_hf")).toContain(
      "advisory only",
    );
    expect(localHfQueuedTaskBlock([{ action: "solver_solve" }], "local_hf")).toContain(
      "No model-authored queued task",
    );
    expect(localHfQueuedTaskBlock([{ action: "solver_solve" }], "openai")).toBeUndefined();
  });
});
