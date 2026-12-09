import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const root = path.resolve(process.cwd());

describe("managed Python verification launcher", () => {
  it("discovers the configured MetaClaw runtime before generic Python", () => {
    const source = fs.readFileSync(path.join(root, "scripts", "run-python311.js"), "utf8");

    expect(source).toContain("METACLAW_PYTHON");
    expect(source).toContain("METACLAW_CONDA_ENV");
    expect(source).toContain('"metaclawsim"');
    expect(source.indexOf("METACLAW_PYTHON")).toBeLessThan(source.indexOf('addCandidate("python"'));
    expect(source).toContain("shell: false");
  });

  it("routes dependency-bearing verification commands through CPython 3.11", () => {
    const packageDocument = JSON.parse(
      fs.readFileSync(path.join(root, "package.json"), "utf8"),
    ) as { scripts: Record<string, string> };
    const managedCommands = [
      "verify:fundamental-limits",
      "verify:maxwell-certification",
      "verify:research-kernels",
      "verify:observability-study",
      "verify:python-hfss",
      "verify:python",
      "verify:python-release",
    ];

    for (const command of managedCommands) {
      expect(packageDocument.scripts[command]).toContain("node scripts/run-python311.js");
      expect(packageDocument.scripts[command]).not.toMatch(/(^|&&\s+)python(?:\s|$)/);
    }

    expect(packageDocument.scripts["verify:native-maxwell-study"]).toMatch(
      /^node scripts\/verify-native-maxwell-study\.mjs -m pytest /,
    );
    expect(packageDocument.scripts["verify:python"]).toContain("scripts/verify_python_suites.py");
    expect(packageDocument.scripts["verify:python-core"]).toContain("--lane core");
    expect(packageDocument.scripts["verify:python-local-ml"]).toContain("--lane local-ml");
    expect(packageDocument.scripts["verify:python-distillation"]).toContain("--lane distillation");
    expect(packageDocument.scripts["verify:python-metamaxwell"]).toBeUndefined();
    expect(packageDocument.scripts["verify:python-hfss"]).toContain("--lane metaclaw-hfss");
  });
});
