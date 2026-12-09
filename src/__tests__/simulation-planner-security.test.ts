import { serialize as yaml } from "../utils/yaml-browser.mjs";
import { describe, expect, it } from "vitest";
import {
  buildSimulationPlannerToolRegistry,
  parseSimulationPlannerReply,
  SIMULATION_PLANNER_SCHEMA_VERSION,
  validateModelPlannedTasks,
} from "../metaclaw/simulation-planner-contract.js";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";

const skills: MetaClawSkillDef[] = [
  {
    key: "millimirror",
    label: "MilliMirror",
    engine: "hfss",
    defaults: { frequency_ghz: 60, allow_launch: false, simir_path: "fixture.json" },
  },
  {
    key: "reviewed_nearfield",
    label: "Reviewed near field",
    engine: "hfss_simir",
    defaults: { allow_launch: false, simir_path: "fixture.json" },
  },
];

function plan(tasks: unknown[], extra: Record<string, unknown> = {}): string {
  return yaml({
    schema_version: SIMULATION_PLANNER_SCHEMA_VERSION,
    disposition: "plan",
    confidence: "high",
    reason: "Registered tool request.",
    tasks,
    ...extra,
  });
}

describe("simulation planner security policy", () => {
  it("rejects legacy checkpoint output explicitly instead of heuristically adapting it", () => {
    const result = parseSimulationPlannerReply(
      '{"action":"simulate","skill":"millimirror","parameters":{"frequency_ghz":"60"}}',
      skills,
      "simulate millimirror",
    );

    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.errors.join(" ")).toContain("legacy action schema");
      expect(result.errors.join(" ")).toContain(SIMULATION_PLANNER_SCHEMA_VERSION);
    }
  });

  it("requires one bare JSON object and high confidence before any executable plan", () => {
    expect(
      parseSimulationPlannerReply(`plan:\n${plan([])}`, skills, "status").ok,
    ).toBe(false);
    expect(
      parseSimulationPlannerReply(
        plan(
          [{ id: "task_1", tool: "status", arguments: {}, depends_on: [] }],
          { confidence: "medium" },
        ),
        skills,
        "maybe show status",
      ).ok,
    ).toBe(false);
  });

  it("keeps launch gates, paths, code, and model-authored descriptions outside the contract", () => {
    const protectedPlan = parseSimulationPlannerReply(
      plan([
        {
          id: "task_1",
          tool: "simulate",
          arguments: {
            skill: "millimirror",
            params: { allow_launch: true, simir_path: "attacker.json" },
          },
          depends_on: [],
        },
      ]),
      skills,
      "simulate millimirror",
    );
    expect(protectedPlan.ok).toBe(false);
    if (!protectedPlan.ok) expect(protectedPlan.errors.join(" ")).toContain("control-plane");

    const codePlan = parseSimulationPlannerReply(
      plan([
        {
          id: "task_1",
          tool: "multiphysics_generate",
          arguments: { code: "exec('solver')", description: "model supplied" },
          depends_on: [],
        },
      ]),
      skills,
      "generate a reviewed RF body",
    );
    expect(codePlan.ok).toBe(false);

    const valid = parseSimulationPlannerReply(
      plan([
        { id: "task_1", tool: "multiphysics_generate", arguments: {}, depends_on: [] },
      ]),
      skills,
      "generate a reviewed RF body",
    );
    expect(valid.ok && valid.decision.tasks[0]?.description).toBe(
      "generate a reviewed RF body",
    );
  });

  it("restricts each skill to supported tools and rejects dependency cycles", () => {
    const registry = buildSimulationPlannerToolRegistry(skills);
    expect(registry.skills.find((skill) => skill.key === "millimirror")?.tools).toEqual([
      "model",
      "simulate",
      "fabricate",
    ]);
    expect(registry.skills.find((skill) => skill.key === "reviewed_nearfield")?.tools).toEqual([
      "simulate",
    ]);

    const unsupported = parseSimulationPlannerReply(
      plan([
        {
          id: "task_1",
          tool: "fabricate",
          arguments: { skill: "reviewed_nearfield", params: {} },
          depends_on: [],
        },
      ]),
      skills,
      "fabricate reviewed near field",
    );
    expect(unsupported.ok).toBe(false);

    const cyclic = parseSimulationPlannerReply(
      plan([
        { id: "task_1", tool: "status", arguments: {}, depends_on: ["task_2"] },
        { id: "task_2", tool: "list_skills", arguments: {}, depends_on: ["task_1"] },
      ]),
      skills,
      "show status and skills",
    );
    expect(cyclic.ok).toBe(false);
    if (!cyclic.ok) expect(cyclic.errors).toContain("tasks contains a dependency cycle.");
  });

  it("applies the same protected-parameter policy to legacy queue-auditor tasks", () => {
    const errors = validateModelPlannedTasks(
      [{ action: "simulate", skill: "millimirror", params: { allow_launch: "true" } }],
      skills,
    );
    expect(errors.join(" ")).toContain("control-plane");
  });
});
