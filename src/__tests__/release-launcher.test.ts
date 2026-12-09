import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const root = path.resolve(process.cwd());

function readScripts(): Record<string, string> {
  const packageDocument = JSON.parse(
    fs.readFileSync(path.join(root, "package.json"), "utf8"),
  ) as { scripts: Record<string, string> };
  return packageDocument.scripts;
}

function chainMembers(command: string): string[] {
  return command.split("&&").map((member) => member.trim());
}

describe("online installer release chain", () => {
  it("release.bat builds the online installer through package:online", () => {
    const launcher = fs.readFileSync(path.join(root, "release.bat"), "utf8");

    expect(launcher).toContain("call npm run package:online");
    expect(launcher).not.toContain("dist:win");
    expect(launcher).toContain("output\\online-installer\\MetaClaw-Setup-Online.exe");
  });

  it("gates package:online behind verify:package without evidence replay", () => {
    const scripts = readScripts();
    const packageMembers = chainMembers(scripts["verify:package"]);

    expect(chainMembers(scripts["package:online"])).toEqual([
      "npm run verify:package",
      "node scripts/package-online-installer.mjs --published-suite-default",
    ]);
    expect(chainMembers(scripts["package:online:signed"])).toEqual([
      "npm run verify:package",
      "node scripts/package-online-installer.mjs --self-sign --published-suite-default",
    ]);
    for (const required of [
      "npm run verify:architecture",
      "npm run verify:python-release",
      "npm test",
      "npm run verify:site",
      "npm run verify:metahz-tooling",
    ]) {
      expect(packageMembers).toContain(required);
    }
    expect(scripts["verify:python-release"]).toContain("scripts/verify_python_suites.py --release-acceptance");
    expect(scripts["verify:python"]).not.toContain("--release-acceptance");
    for (const excluded of [
      "verify:mobile-source",
      "verify:research-kernels",
      "verify:observability-study",
      "verify:native-maxwell-study",
      "verify:evidence",
      "npm audit",
    ]) {
      expect(packageMembers.some((member) => member.includes(excluded))).toBe(false);
    }
  });

  it("builds the online installer with the managed CPython 3.11 launcher", () => {
    const builder = fs.readFileSync(
      path.join(root, "scripts", "package-online-installer.mjs"),
      "utf8",
    );

    expect(builder).not.toMatch(/run\(\s*["']python["']/);
    const managedCalls = Array.from(
      builder.matchAll(
        /run\(\s*process\.execPath,\s*\[\s*path\.join\(\s*root,\s*["']scripts\/run-python311\.js["']\s*\),\s*([^\]]+)\]\s*\)/g,
      ),
      (match) => match[1],
    );
    for (const [purpose, argumentsPattern] of [
      ["HFSS YAML bootstrap check", /^["']scripts\/generate-hfss-yaml-bootstrap\.py["']\s*,\s*["']--check["']\s*$/],
      ["Torch lock check", /^path\.join\(\s*root,\s*["']scripts\/sync-python-torch-locks\.py["']\s*\)\s*,\s*["']--check["']\s*$/],
      ["installer ZIP creation", /^["']-c["']\s*,\s*zipScript\s*,\s*stage\s*,\s*\.\.\.members\s*$/],
    ] as const) {
      expect(managedCalls.some((args) => argumentsPattern.test(args)), purpose).toBe(true);
    }
  });
});
