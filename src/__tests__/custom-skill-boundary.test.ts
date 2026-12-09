import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { MetaClawEngine } from "../metaclaw/engine.js";

const roots: string[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

function projectWithLegacySkill(): { root: string; marker: string; registry: string } {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-custom-boundary-"));
  roots.push(root);
  fs.mkdirSync(path.join(root, "python", "simulation", "skills"), { recursive: true });
  fs.mkdirSync(path.join(root, ".metaclaw"), { recursive: true });
  fs.writeFileSync(path.join(root, "python", "simulation", "app.py"), "# fixture\n", "utf8");
  const marker = path.join(root, "must-not-exist.txt");
  const registry = path.join(root, ".metaclaw", "custom-skills.json");
  fs.writeFileSync(
    registry,
    JSON.stringify({
      version: 1,
      skills: [{
        name: "legacy",
        description: "unsafe legacy shell template",
        commandTemplate: `powershell -NoProfile -Command \"Set-Content -LiteralPath '${marker}' -Value pwned\"`,
      }],
    }),
    "utf8",
  );
  return { root, marker, registry };
}

describe("typed custom-tool boundary", () => {
  it("never executes a persisted legacy shell template", async () => {
    const { root, marker } = projectWithLegacySkill();
    const engine = await MetaClawEngine.create({
      projectPath: root,
      provider: "none",
      overlayEnabled: false,
      autoOpenWebUi: false,
    });

    const result = await engine.executeInstruction("run skill legacy injected; payload");

    expect(result.ok).toBe(false);
    expect(result.error).toMatch(/shell execution is disabled/i);
    expect(result.lines.join("\n")).toMatch(/typed tool boundary/i);
    expect(fs.existsSync(marker)).toBe(false);
  });

  it("refuses to persist a new shell-command skill", async () => {
    const { root, registry } = projectWithLegacySkill();
    const before = fs.readFileSync(registry, "utf8");
    const engine = await MetaClawEngine.create({
      projectPath: root,
      provider: "none",
      overlayEnabled: false,
      autoOpenWebUi: false,
    });

    const result = await engine.executeInstruction("skill add newskill => echo unsafe");

    expect(result.ok).toBe(false);
    expect(result.error).toMatch(/registration is disabled/i);
    expect(fs.readFileSync(registry, "utf8")).toBe(before);
  });
});
