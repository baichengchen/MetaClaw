import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import path from "node:path";


const repoRoot = process.cwd();

describe("design-loop refresh validation command", () => {
  it("exposes an npm script that delegates to the real Python app-backed validator", () => {
    const packageJson = JSON.parse(readFileSync(path.join(repoRoot, "package.json"), "utf8"));
    expect(packageJson.scripts["validate:design-loop-refresh"]).toBe(
      "node scripts/validate-design-loop-refresh.mjs",
    );

    const wrapper = readFileSync(path.join(repoRoot, "scripts", "validate-design-loop-refresh.mjs"), "utf8");
    expect(wrapper).toContain("design_iteration_app_refresh.py");
    expect(wrapper).toContain("METACLAW_PYTHON");
    expect(wrapper).toContain("spawnSync");
    expect(wrapper).toContain("process.exit(typeof result.status");
  });
});
