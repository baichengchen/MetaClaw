import { describe, expect, it } from "vitest";
import {
  buildActionFromConsoleTask,
  buildConsoleExecutionBatches,
  validateConsolePlan,
  type NormalizedConsolePlanTask,
} from "../metaclaw/command-plan.js";
import type { MetaClawConsoleRoutingDecision } from "../metaclaw/llm-provider.js";

describe("command plan helpers", () => {
  it("validates skill-backed tasks", () => {
    const decision: MetaClawConsoleRoutingDecision = {
      disposition: "plan",
      reply: "I will simulate MilliMirror.",
      command: undefined,
      confidence: "high",
      reason: "Known skill.",
      relevance: "relevant",
      domain: "metasurface",
      skill: "millimirror",
      skill_available: true,
      activity: "passive",
      requested_actions: ["simulate"],
      is_modification: false,
      parameters: {},
      tasks: [
        {
          id: "task_1",
          action: "simulate",
          skill: "millimirror",
          params: { frequency_ghz: "120" },
          depends_on: [],
        },
      ],
    };

    const validation = validateConsolePlan(decision, [
      { key: "millimirror", label: "MilliMirror", engine: "hfss", defaults: {} },
    ]);

    expect(validation.ok).toBe(true);
    expect(validation.errors).toEqual([]);
    expect(validation.tasks).toEqual([
      {
        id: "task_1",
        action: "simulate",
        skill: "millimirror",
        params: { frequency_ghz: "120" },
        paper_path: undefined,
        run_simulation: undefined,
        depends_on: [],
        parallel_group: undefined,
        reason: undefined,
      },
    ]);
  });

  it("maps normalized tasks into MetaClaw actions", () => {
    const task: NormalizedConsolePlanTask = {
      id: "task_1",
      action: "model",
      skill: "millimirror",
      params: { substrate_thickness: "1.2" },
      depends_on: [],
    };

    expect(buildActionFromConsoleTask(task)).toEqual({
      type: "hfss_model",
      skillKey: "millimirror",
      params: { substrate_thickness: "1.2" },
    });
  });

  it("builds parallel batches only for safe groups", () => {
    const tasks: NormalizedConsolePlanTask[] = [
      {
        id: "task_1",
        action: "status",
        params: {},
        depends_on: [],
      },
      {
        id: "task_2",
        action: "list_skills",
        params: {},
        depends_on: [],
      },
      {
        id: "task_3",
        action: "simulate",
        skill: "metabioliq_60ghz",
        params: {},
        depends_on: ["task_1", "task_2"],
      },
    ];

    const batches = buildConsoleExecutionBatches(tasks, [
      { key: "metabioliq_60ghz", label: "MetaBioliQ 60 GHz", engine: "tmm", defaults: {} },
    ]);

    expect(batches).toEqual([
      {
        mode: "parallel",
        tasks: [tasks[0], tasks[1]],
      },
      {
        mode: "serial",
        tasks: [tasks[2]],
      },
    ]);
  });
});
