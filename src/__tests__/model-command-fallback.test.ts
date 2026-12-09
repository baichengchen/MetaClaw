import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { MetaClawEngine } from "../metaclaw/engine.js";

const roots: string[] = [];
afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

describe("model-authored command fallback", () => {
  it("requires typed tasks and never executes a command string", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-model-command-"));
    roots.push(root);
    fs.mkdirSync(path.join(root, "python", "simulation", "skills"), { recursive: true });
    fs.writeFileSync(path.join(root, "python", "simulation", "app.py"), "# fixture\n", "utf8");
    const engine = await MetaClawEngine.create({
      projectPath: root,
      provider: "none",
      overlayEnabled: false,
      autoOpenWebUi: false,
    });
    const internal = engine as unknown as {
      executeConsolePlan: (
        header: string,
        decision: Record<string, unknown>,
        logger: undefined,
        depth: number,
        instruction: string,
      ) => Promise<{ outcome?: string; error?: string; lines: string[] }>;
    };

    const result = await internal.executeConsolePlan(
      "[model]",
      {
        disposition: "plan",
        reply: "I will run status",
        command: "status",
        confidence: "high",
        reason: "model emitted a legacy command string",
        relevance: "relevant",
        domain: "multiphysics",
        activity: "status",
        requested_actions: [],
        is_modification: false,
        parameters: {},
        tasks: [],
      },
      undefined,
      0,
      "show status",
    );

    expect(result.outcome).toBe("failure");
    expect(result.error).toMatch(/typed tasks/i);
    expect(result.lines.join("\n")).toMatch(/command-string fallback is disabled/i);
  });
});
