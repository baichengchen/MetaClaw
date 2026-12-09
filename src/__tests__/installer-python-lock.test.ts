import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { PYTHON_ASSETS } from "../installer/python-assets.js";


const REPO_ROOT = path.resolve(".");
const LOCKS_ROOT = path.join(REPO_ROOT, "python", "simulation", "locks");


describe("installer Python supply-chain policy", () => {
  it("ships examples that select one unambiguous managed Python runtime", () => {
    const example = fs.readFileSync(path.join(REPO_ROOT, ".env.example"), "utf-8");
    const readme = fs.readFileSync(path.join(REPO_ROOT, "README.md"), "utf-8");

    expect(example).toMatch(/^METACLAW_CONDA_ENV=metaclawsim$/m);
    expect(example).not.toMatch(/^METACLAW_PYTHON\s*=/m);
    expect(example).not.toMatch(/^METACLAW_CONDA_ENV=ansys$/m);
    expect(readme).not.toMatch(/^METACLAW_PYTHON=python$/m);
    expect(readme).toContain("An explicit `METACLAW_PYTHON` value takes precedence");
  });

  it.each([
    "requirements-win-py311.lock",
    "requirements-hfss-win-py311.lock",
  ])("ships a binary-only, hash-required %s", (name) => {
    const body = fs.readFileSync(path.join(LOCKS_ROOT, name), "utf-8");
    expect(body).toContain("--only-binary=:all:");
    expect(body).toContain("--require-hashes");
    expect(body).toMatch(/^[A-Za-z0-9_.-]+==[^\r\n]+--hash=sha256:[0-9a-f]{64}$/m);
  });

  it("includes startup skill-schema validation in the core profile, without requiring the optional HFSS environment", () => {
    const core = fs.readFileSync(path.join(LOCKS_ROOT, "requirements-win-py311.lock"), "utf8");
    const requirements = fs.readFileSync(path.join(REPO_ROOT, "python/simulation/requirements.txt"), "utf8");
    expect(requirements).toMatch(/^jsonschema==4\.26\.0/m);
    for (const name of ["jsonschema", "jsonschema-specifications", "referencing", "rpds-py", "attrs"]) {
      expect(core).toMatch(new RegExp(`^${name}==[^\\r\\n]+--hash=sha256:[0-9a-f]{64}$`, "m"));
    }
  });

  it("installs online dependencies only from the binary-only hash-required lock", () => {
    const source = fs.readFileSync(
      path.join(REPO_ROOT, "src", "installer", "online", "install.ts"),
      "utf-8",
    );
    expect(source).toContain('"--require-hashes", "--only-binary=:all:"');
    expect(source).toContain('"--isolated", "install"');
    expect(source).not.toMatch(/pip install (?:flask|pyaedt|witwin|sionna)/i);
    expect(source).not.toContain("python=3.10");
  });

  it.each([
    "simulation/locks/requirements-win-py311.lock",
    "simulation/locks/requirements-hfss-win-py311.lock",
    "simulation/locks/metaclaw-python-win-py311.cdx.json",
    "simulation/locks/metaclaw-python-hfss-win-py311.cdx.json",
  ])("keeps embedded installer asset %s byte-identical to python/", (assetPath) => {
    const source = fs.readFileSync(path.join(REPO_ROOT, "python", assetPath), "utf-8");
    expect(PYTHON_ASSETS[assetPath]).toBe(source);
  });
});
