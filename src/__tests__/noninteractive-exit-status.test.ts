import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { metaClawCommand } from "../commands/metaclaw.js";
import type { RuntimeEnv } from "../runtime.js";

const roots: string[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

function minimalProject(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-exit-status-"));
  roots.push(root);
  fs.mkdirSync(path.join(root, "python", "simulation", "skills"), { recursive: true });
  fs.writeFileSync(path.join(root, "python", "simulation", "app.py"), "# fixture\n", "utf8");
  return root;
}

function captureRuntime(): { runtime: RuntimeEnv; exits: number[] } {
  const exits: number[] = [];
  return {
    exits,
    runtime: {
      log: () => {},
      error: () => {},
      exit: (code) => { exits.push(code); },
    },
  };
}

describe("non-interactive process outcome", () => {
  it("requests a nonzero exit for a resolved command failure", async () => {
    const { runtime, exits } = captureRuntime();
    await metaClawCommand(
      {
        project: minimalProject(),
        provider: "none",
        prompt: "definitely-not-a-metaclaw-command",
        nonInteractive: true,
        overlay: false,
      },
      runtime,
    );
    expect(exits).toEqual([1]);
  });

  it("does not request a failure exit for a successful informational command", async () => {
    const { runtime, exits } = captureRuntime();
    await metaClawCommand(
      {
        project: minimalProject(),
        provider: "none",
        prompt: "help",
        nonInteractive: true,
        overlay: false,
      },
      runtime,
    );
    expect(exits).toEqual([]);
  });
});
