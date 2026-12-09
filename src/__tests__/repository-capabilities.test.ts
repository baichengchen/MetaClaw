import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { dumps, loads } from "../utils/yaml-codec.mjs";
import {
  MANAGED_COMPONENT_ROOTS,
  REPOSITORY_CAPABILITY_REGISTRY_SCHEMA,
  REPOSITORY_CAPABILITY_REGISTRY_SHA256,
  REPOSITORY_CAPABILITY_REGISTRY_UPDATED,
  REPOSITORY_COMPONENTS,
  findRepositoryComponent,
  getRepositoryComponent,
  isRepositoryComponentId,
  listRepositoryComponentsByStatus,
} from "../generated/repository-capabilities.js";

type RawRegistry = {
  schema: string;
  updated: string;
  managed_roots: string[];
  components: unknown[];
};

function readRawRegistry(): { source: string; registry: RawRegistry } {
  const source = fs.readFileSync(
    path.join(process.cwd(), "docs", "capabilities", "registry.yaml"), "utf8",
  ).replaceAll("\r\n", "\n");
  return {
    source,
    registry: loads(source) as RawRegistry,
  };
}

describe("generated repository capability bindings", () => {
  it("is an exact, hash-bound view of the authoritative YAML registry", () => {
    const { source, registry } = readRawRegistry();
    expect(REPOSITORY_CAPABILITY_REGISTRY_SHA256).toBe(
      crypto.createHash("sha256").update(source).digest("hex"),
    );
    expect(REPOSITORY_CAPABILITY_REGISTRY_SCHEMA).toBe(registry.schema);
    expect(REPOSITORY_CAPABILITY_REGISTRY_UPDATED).toBe(registry.updated);
    expect(MANAGED_COMPONENT_ROOTS).toEqual(registry.managed_roots);
    expect(REPOSITORY_COMPONENTS).toEqual(registry.components);
  });

  it("checks the same generated binding for LF and CRLF registry checkouts", () => {
    const fixture = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-capability-bindings-"));
    const generator = "scripts/generate-capability-bindings.js";
    const run = (mode: string) =>
      spawnSync(process.execPath, [generator, mode], { cwd: fixture, encoding: "utf8" });

    try {
      for (const file of [generator, "src/utils/yaml-codec.mjs", "src/utils/source-literal.mjs"]) {
        const target = path.join(fixture, file);
        fs.mkdirSync(path.dirname(target), { recursive: true });
        fs.copyFileSync(path.join(process.cwd(), file), target);
      }
      fs.writeFileSync(path.join(fixture, "package.json"), '{"type":"module"}');
      const registryPath = path.join(fixture, "docs", "capabilities", "registry.yaml");
      fs.mkdirSync(path.dirname(registryPath), { recursive: true });
      const { registry } = readRawRegistry();
      const source = dumps({ ...registry, components: registry.components.slice(0, 1) });
      fs.writeFileSync(registryPath, source);
      expect(run("--write").status).toBe(0);
      fs.writeFileSync(registryPath, source.replaceAll("\n", "\r\n"));
      expect(run("--check").status).toBe(0);
      fs.writeFileSync(registryPath, source + "\n");
      const changed = run("--check");
      expect(changed.status).toBe(1);
      expect(changed.stderr).toContain("capability binding is stale");
    } finally {
      fs.rmSync(fixture, { recursive: true, force: true });
    }
  });

  it("provides typed lookup and status views without mutable shared records", () => {
    expect(isRepositoryComponentId("typescript_control_plane")).toBe(true);
    expect(isRepositoryComponentId("not_a_component")).toBe(false);
    expect(getRepositoryComponent("typescript_control_plane").path).toBe("src");
    expect(findRepositoryComponent("not_a_component")).toBeUndefined();

    const operational = listRepositoryComponentsByStatus("operational");
    expect(operational.length).toBeGreaterThan(0);
    expect(operational.every((component) => component.status === "operational")).toBe(true);
    expect(Object.isFrozen(operational)).toBe(true);
    expect(Object.isFrozen(REPOSITORY_COMPONENTS)).toBe(true);
    expect(Object.isFrozen(REPOSITORY_COMPONENTS[0])).toBe(true);
    expect(Object.isFrozen(REPOSITORY_COMPONENTS[0].current_capabilities)).toBe(true);
  });
});
