import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MetaClawEngine, type MetaClawExecutionArtifacts } from "../metaclaw/engine.js";

const roots: string[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

async function createEngine(): Promise<MetaClawEngine> {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-plan-outcome-"));
  roots.push(root);
  fs.mkdirSync(path.join(root, "python", "simulation", "skills"), { recursive: true });
  fs.writeFileSync(path.join(root, "python", "simulation", "app.py"), "# fixture\n", "utf8");
  return MetaClawEngine.create({
    projectPath: root,
    provider: "none",
    overlayEnabled: false,
    autoOpenWebUi: false,
  });
}

function decision(tasks: Array<Record<string, unknown>>): Record<string, unknown> {
  return {
    disposition: "plan",
    reply: "Execute the typed plan.",
    confidence: "high",
    reason: "test plan",
    relevance: "relevant",
    domain: "multiphysics",
    activity: "status",
    requested_actions: [],
    is_modification: false,
    parameters: {},
    tasks,
  };
}

type InternalEngine = {
  executeConsolePlan: (
    header: string,
    decision: Record<string, unknown>,
    logger: undefined,
    depth: number,
    instruction: string,
  ) => Promise<{
    outcome?: string;
    error?: string;
    lines: string[];
    artifacts?: MetaClawExecutionArtifacts;
  }>;
  executeAction: (action: { type: string }) => Promise<{
    exit: boolean;
    outcome?: "success" | "failure";
    error?: string;
    lines: string[];
    artifacts?: MetaClawExecutionArtifacts;
  }>;
};

describe("model-authored plan outcomes", () => {
  it("fails the whole plan and transitively skips descendants after a task failure", async () => {
    const engine = (await createEngine()) as unknown as InternalEngine;
    const executeAction = vi.fn(async (action: { type: string }) =>
      action.type === "help"
        ? {
            exit: false,
            outcome: "failure" as const,
            error: "fixture failure",
            lines: ["fixture task failed"],
          }
        : { exit: false, outcome: "success" as const, lines: ["unexpected execution"] },
    );
    engine.executeAction = executeAction;

    const result = await engine.executeConsolePlan(
      "[model]",
      decision([
        { id: "task_a", action: "help", params: {}, depends_on: [] },
        { id: "task_b", action: "status", params: {}, depends_on: ["task_a"] },
        { id: "task_c", action: "list_skills", params: {}, depends_on: ["task_b"] },
      ]),
      undefined,
      0,
      "show help, then status, then skills",
    );

    expect(result.outcome).toBe("failure");
    expect(result.error).toMatch(/failed or were skipped/i);
    expect(result.lines.join("\n")).toMatch(/Skipped \[task_b\]/);
    expect(result.lines.join("\n")).toMatch(/Skipped \[task_c\]/);
    expect(executeAction).toHaveBeenCalledTimes(1);
  });

  it("retains per-task evidence without promoting one result to a multi-task proof", async () => {
    const engine = (await createEngine()) as unknown as InternalEngine;
    engine.executeAction = vi.fn(async (action: { type: string }) => ({
      exit: false,
      outcome: "success" as const,
      lines: [`${action.type} complete`],
      artifacts: { solverArtifacts: { action: action.type } },
    }));

    const result = await engine.executeConsolePlan(
      "[model]",
      decision([
        { id: "task_a", action: "status", params: {}, depends_on: [] },
        { id: "task_b", action: "list_skills", params: {}, depends_on: [] },
      ]),
      undefined,
      0,
      "show status and skills",
    );

    expect(result.outcome).toBe("success");
    expect(result.artifacts?.solverArtifacts).toBeUndefined();
    expect(result.artifacts?.scientificEvidence).toBeUndefined();
    expect(result.artifacts?.taskArtifacts).toEqual({
      task_a: { solverArtifacts: { action: "status" } },
      task_b: { solverArtifacts: { action: "list_skills" } },
    });
  });

  it("marks pre-execution validation rejection as an explicit failure", async () => {
    const engine = (await createEngine()) as unknown as InternalEngine;
    const result = await engine.executeConsolePlan(
      "[model]",
      decision([{ id: "task_a", action: "simulate", params: {}, depends_on: [] }]),
      undefined,
      0,
      "simulate",
    );

    expect(result.outcome).toBe("failure");
    expect(result.error).toMatch(/failed validation/i);
  });
});
