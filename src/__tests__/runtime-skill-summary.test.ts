import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { loads } from "../utils/yaml-codec.mjs";
import {
  RUNTIME_SKILL_ENGINE_CATALOG,
  RUNTIME_SKILL_PROFILE_SCHEMA,
  RUNTIME_SKILL_SUMMARIES,
  RUNTIME_SKILL_SUMMARY_EVIDENCE_NOTICE,
  RUNTIME_SKILL_SUMMARY_SCHEMA,
  RUNTIME_SKILL_SUMMARY_SHA256,
  findRuntimeSkillSummary,
  getRuntimeSkillSummary,
  isRuntimeSkillKey,
  listRuntimeSkillSummariesByEngine,
} from "../generated/runtime-skill-summary.js";

const REPOSITORY_ROOT = process.cwd();
const SKILLS_DIR = path.join(REPOSITORY_ROOT, "python", "simulation", "skills");
const GENERATOR = path.join(REPOSITORY_ROOT, "scripts", "generate-runtime-skill-summary.js");

type RawProfile = {
  catalog_schema_version: string;
  key: string;
  engine: string;
  engines?: string[];
  status?: string;
  maturity?: string;
  implemented: boolean;
  ui_enabled: boolean;
  execution_interface?: string;
  defaults: Record<string, unknown>;
};

function sourceBinding(filePath: string) {
  const source = fs.readFileSync(filePath);
  return {
    path: path.relative(REPOSITORY_ROOT, filePath).replaceAll("\\", "/"),
    bytes: source.byteLength,
    sha256: crypto.createHash("sha256").update(source).digest("hex"),
  };
}

function expectedProfiles() {
  return fs
    .readdirSync(SKILLS_DIR)
    .filter((filename) => filename.endsWith(".yaml"))
    .sort()
    .map((filename) => {
      const filePath = path.join(SKILLS_DIR, filename);
      const raw = loads(fs.readFileSync(filePath, "utf8")) as RawProfile;
      return {
        key: raw.key,
        engine: raw.engine.trim().toLowerCase(),
        engines: raw.engines?.map((engine) => engine.trim().toLowerCase()) ?? null,
        lifecycle: {
          status: raw.status?.trim().toLowerCase() ?? null,
          maturity: raw.maturity?.trim().toLowerCase() ?? null,
        },
        implemented: raw.implemented,
        ui_enabled: raw.ui_enabled,
        execution_interface: raw.execution_interface ?? null,
        source: sourceBinding(filePath),
      };
    });
}

describe("generated runtime skill summary", () => {
  it("is an exact minimal view of all authoritative profiles", () => {
    const expected = expectedProfiles();

    expect(RUNTIME_SKILL_PROFILE_SCHEMA).toBe("metaclaw.runtime-skill-profile/1.0");
    expect(RUNTIME_SKILL_SUMMARY_SCHEMA).toBe("metaclaw.runtime-skill-summary/2.0");
    expect(RUNTIME_SKILL_SUMMARIES).toEqual(expected);
    expect(RUNTIME_SKILL_SUMMARIES).toHaveLength(expected.length);
    expect(RUNTIME_SKILL_SUMMARIES.map((profile) => profile.key)).toEqual(
      expected.map((profile) => profile.key),
    );

    for (const profile of RUNTIME_SKILL_SUMMARIES) {
      expect(Object.keys(profile).sort()).toEqual(
        [
          "engine",
          "engines",
          "execution_interface",
          "implemented",
          "key",
          "lifecycle",
          "source",
          "ui_enabled",
        ].sort(),
      );
      expect(profile).not.toHaveProperty("defaults");
      expect(profile).not.toHaveProperty("label");
      expect(profile).not.toHaveProperty("description");
    }
  });

  it("binds the engine catalog and each source to exact bytes", () => {
    const enginePath = path.join(REPOSITORY_ROOT, "python", "simulation", "engine_ids.yaml");
    const engineCatalog = loads(fs.readFileSync(enginePath, "utf8")) as {
      schema: string;
      engines: string[];
    };

    expect(RUNTIME_SKILL_ENGINE_CATALOG).toEqual({
      schema: engineCatalog.schema,
      engines: engineCatalog.engines,
      source: sourceBinding(enginePath),
    });
    for (const profile of RUNTIME_SKILL_SUMMARIES) {
      expect(sourceBinding(path.join(REPOSITORY_ROOT, profile.source.path))).toEqual(
        profile.source,
      );
    }
  });

  it("matches a fresh deterministic generator payload and passes stale-check", () => {
    const fresh = loads(
      execFileSync(process.execPath, [GENERATOR, "--yaml"], {
        cwd: REPOSITORY_ROOT,
        encoding: "utf8",
      }),
    ) as {
      schema: string;
      summary_sha256: string;
      profiles: unknown[];
    };

    expect(fresh.schema).toBe(RUNTIME_SKILL_SUMMARY_SCHEMA);
    expect(fresh.summary_sha256).toBe(RUNTIME_SKILL_SUMMARY_SHA256);
    expect(fresh.profiles).toEqual(RUNTIME_SKILL_SUMMARIES);
    expect(() =>
      execFileSync(process.execPath, [GENERATOR, "--check"], {
        cwd: REPOSITORY_ROOT,
        stdio: "pipe",
      }),
    ).not.toThrow();
  });

  it("provides immutable typed lookup views without support inference", () => {
    expect(isRuntimeSkillKey("automs")).toBe(true);
    expect(isRuntimeSkillKey("not_a_profile")).toBe(false);
    expect(getRuntimeSkillSummary("automs").implemented).toBe(false);
    expect(findRuntimeSkillSummary("not_a_profile")).toBeUndefined();

    const hfss = listRuntimeSkillSummariesByEngine("hfss");
    expect(hfss.length).toBeGreaterThan(0);
    expect(
      hfss.every(
        (profile) => profile.engine === "hfss" || profile.engines?.includes("hfss"),
      ),
    ).toBe(true);
    expect(Object.isFrozen(hfss)).toBe(true);
    expect(Object.isFrozen(RUNTIME_SKILL_SUMMARIES)).toBe(true);
    expect(Object.isFrozen(RUNTIME_SKILL_SUMMARIES[0])).toBe(true);
    expect(Object.isFrozen(RUNTIME_SKILL_SUMMARIES[0].lifecycle)).toBe(true);
    expect(RUNTIME_SKILL_SUMMARY_EVIDENCE_NOTICE).toContain("do not prove");
  });
});
