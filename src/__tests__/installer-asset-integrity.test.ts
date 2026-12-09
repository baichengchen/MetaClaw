import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import {
  buildInstallationVersionMetadata,
  extractAgentSkillsFromEmbedded,
  extractFromEmbedded,
  verifyEmbeddedAgentSkillAssets,
  verifyEmbeddedPythonAssets,
  type EmbeddedAgentSkillAssetManifest,
  type EmbeddedPythonAssetManifest,
} from "../installer/setup.js";
import {
  AGENT_SKILL_ASSET_MANIFEST,
  AGENT_SKILL_ASSETS,
  PYTHON_ASSET_MANIFEST,
  PYTHON_ASSETS,
} from "../installer/python-assets.js";

const temporaryDirectories: string[] = [];

function makeTemporaryInstall(): string {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-asset-integrity-"));
  temporaryDirectories.push(directory);
  return directory;
}

function sha256(bytes: Buffer): string {
  return createHash("sha256").update(bytes).digest("hex");
}

function makeManifest(assets: Readonly<Record<string, string>>): EmbeddedPythonAssetManifest {
  const files = Object.entries(assets).map(([assetPath, content]) => {
    const bytes = Buffer.from(content, "utf8");
    return { path: assetPath, bytes: bytes.length, sha256: sha256(bytes) };
  });
  const aggregate = createHash("sha256");
  aggregate.update("metaclaw-python-assets-v2\0", "utf8");
  for (const file of files) {
    aggregate.update(file.path, "utf8");
    aggregate.update("\0", "utf8");
    aggregate.update(file.sha256, "ascii");
    aggregate.update("\0", "utf8");
  }
  return {
    schema: "metaclaw.embedded-python-assets.v2",
    policyEncoding: "yaml-v2",
    policySha256: "a".repeat(64),
    aggregateSha256: aggregate.digest("hex"),
    fileCount: files.length,
    files,
  };
}

function makeAgentSkillManifest(
  assets: Readonly<Record<string, string>>,
): EmbeddedAgentSkillAssetManifest {
  const files = Object.entries(assets).map(([assetPath, content]) => {
    const bytes = Buffer.from(content, "utf8");
    return { path: assetPath, bytes: bytes.length, sha256: sha256(bytes) };
  });
  const aggregate = createHash("sha256");
  aggregate.update("metaclaw-agent-skill-assets-v2\0", "utf8");
  for (const file of files) {
    aggregate.update(file.path, "utf8");
    aggregate.update("\0", "utf8");
    aggregate.update(file.sha256, "ascii");
    aggregate.update("\0", "utf8");
  }
  return {
    schema: "metaclaw.embedded-agent-skill-assets.v2",
    policyEncoding: "yaml-v2",
    policySha256: "e".repeat(64),
    aggregateSha256: aggregate.digest("hex"),
    fileCount: files.length,
    files,
  };
}

afterEach(() => {
  for (const directory of temporaryDirectories.splice(0)) {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

describe("embedded Python asset integrity", () => {
  it("admits the current YAML policy and rejects prior or missing policy encoding", () => {
    const assets = { "simulation/fixture.py": "value = 'YAML fixture'\n" };
    const manifest = makeManifest(assets);
    expect(() => verifyEmbeddedPythonAssets(assets, manifest)).not.toThrow();
    for (const changed of [
      { ...manifest, schema: "metaclaw.embedded-python-assets.v1" },
      { ...manifest, policyEncoding: undefined },
      { ...manifest, policyEncoding: "unrecognized" },
    ]) {
      expect(() => verifyEmbeddedPythonAssets(assets, changed)).toThrow();
    }
  });

  it("accepts the generated payload only when it matches its generated manifest", () => {
    expect(() => verifyEmbeddedPythonAssets(PYTHON_ASSETS, PYTHON_ASSET_MANIFEST)).not.toThrow();
  });

  it("fails closed before extraction when an embedded payload was modified", () => {
    const installDir = makeTemporaryInstall();
    const pythonDir = path.join(installDir, "python");
    fs.mkdirSync(pythonDir);
    fs.writeFileSync(path.join(pythonDir, "existing.py"), "# preserve on failed preflight\n");
    const assets = { "simulation/worker.py": "print('approved')\n" };
    const manifest = makeManifest(assets);
    const modifiedAssets = { ...assets, "simulation/worker.py": "print('modified')\n" };

    expect(() => extractFromEmbedded(installDir, modifiedAssets, manifest)).toThrow(
      /payload failed integrity verification/,
    );
    expect(fs.readFileSync(path.join(pythonDir, "existing.py"), "utf8")).toContain("preserve");
    expect(fs.existsSync(path.join(pythonDir, "simulation", "worker.py"))).toBe(false);
    expect(fs.readdirSync(installDir).some((name) => name.startsWith(".python-assets-"))).toBe(false);
  });

  it("rejects path traversal even when the payload and hashes otherwise agree", () => {
    const assets = { "../outside.py": "print('escape')\n" };
    const manifest = makeManifest(assets);

    expect(() => verifyEmbeddedPythonAssets(assets, manifest)).toThrow(/unsafe path/);
  });

  it("rejects unmanifested and aggregate-mismatched payloads", () => {
    const assets = { "a.py": "a = 1\n" };
    const manifest = makeManifest(assets);

    expect(() => verifyEmbeddedPythonAssets({ ...assets, "extra.py": "x = 1\n" }, manifest)).toThrow(
      /payload count mismatch/,
    );
    expect(() => verifyEmbeddedPythonAssets(assets, {
      ...manifest,
      aggregateSha256: "b".repeat(64),
    })).toThrow(/aggregate SHA-256 verification failed/);
  });

  it("restores a source UTF-8 BOM only when the manifest proves those exact bytes", () => {
    const installDir = makeTemporaryInstall();
    const contentWithoutBom = "print('bom-safe')\n";
    const manifest = makeManifest({ "bom_safe.py": `\ufeff${contentWithoutBom}` });

    expect(extractFromEmbedded(installDir, { "bom_safe.py": contentWithoutBom }, manifest)).toBe(1);
    const extracted = fs.readFileSync(path.join(installDir, "python", "bom_safe.py"));
    expect([...extracted.subarray(0, 3)]).toEqual([0xef, 0xbb, 0xbf]);
    expect(sha256(extracted)).toBe(manifest.files[0].sha256);
  });

  it("promotes a completely verified tree and removes the replaced managed tree", () => {
    const installDir = makeTemporaryInstall();
    fs.mkdirSync(path.join(installDir, "python"));
    fs.writeFileSync(path.join(installDir, "python", "legacy.py"), "legacy = True\n");
    const assets = {
      "__init__.py": "",
      "simulation/worker.py": "print('verified')\n",
    };
    const manifest = makeManifest(assets);

    expect(extractFromEmbedded(installDir, assets, manifest)).toBe(2);
    expect(fs.existsSync(path.join(installDir, "python", "legacy.py"))).toBe(false);
    expect(fs.readFileSync(path.join(installDir, "python", "simulation", "worker.py"), "utf8"))
      .toBe("print('verified')\n");
    expect(fs.readdirSync(installDir).some((name) => name.startsWith(".python-assets-"))).toBe(false);
  });
});

describe("embedded agent skill asset integrity", () => {
  it("accepts the generated Nuhertz skill only when payload and manifest agree", () => {
    expect(() =>
      verifyEmbeddedAgentSkillAssets(AGENT_SKILL_ASSETS, AGENT_SKILL_ASSET_MANIFEST),
    ).not.toThrow();
  });

  it("rejects a modified skill payload before touching the install tree", () => {
    const installDir = makeTemporaryInstall();
    const modified = {
      ...AGENT_SKILL_ASSETS,
      "skills/ansys-nuhertz-filtersolutions/SKILL.md": "modified\n",
    };

    expect(() =>
      extractAgentSkillsFromEmbedded(installDir, modified, AGENT_SKILL_ASSET_MANIFEST),
    ).toThrow(/payload failed integrity verification/);
    expect(fs.existsSync(path.join(installDir, "skills"))).toBe(false);
  });

  it("rejects correctly hashed assets outside the one installer-managed skill", () => {
    const assets = {
      "skills/another-skill/SKILL.md": "---\nname: another-skill\n---\n",
    };
    const manifest = makeAgentSkillManifest(assets);

    expect(() => verifyEmbeddedAgentSkillAssets(assets, manifest)).toThrow(
      /outside the managed Nuhertz skill/,
    );
  });

  it("atomically replaces Nuhertz while preserving unrelated user skills", () => {
    const installDir = makeTemporaryInstall();
    const userSkill = path.join(installDir, "skills", "custom-user-skill", "SKILL.md");
    const staleNuhertz = path.join(
      installDir,
      "skills",
      "ansys-nuhertz-filtersolutions",
      "stale.txt",
    );
    fs.mkdirSync(path.dirname(userSkill), { recursive: true });
    fs.writeFileSync(userSkill, "user owned\n");
    fs.mkdirSync(path.dirname(staleNuhertz), { recursive: true });
    fs.writeFileSync(staleNuhertz, "stale\n");

    expect(
      extractAgentSkillsFromEmbedded(
        installDir,
        AGENT_SKILL_ASSETS,
        AGENT_SKILL_ASSET_MANIFEST,
      ),
    ).toBe(AGENT_SKILL_ASSET_MANIFEST.fileCount);
    expect(fs.readFileSync(userSkill, "utf8")).toBe("user owned\n");
    expect(fs.existsSync(staleNuhertz)).toBe(false);
    expect(
      fs.readFileSync(
        path.join(installDir, "skills", "ansys-nuhertz-filtersolutions", "SKILL.md"),
        "utf8",
      ),
    ).toContain("name: ansys-nuhertz-filtersolutions");
    expect(
      fs.readdirSync(installDir).some((name) => name.startsWith(".agent-skill-assets-")),
    ).toBe(false);
  });
});

describe("installation version metadata", () => {
  it("persists a content-addressed Python identity and runtime build fields", () => {
    const installedAt = 1_722_222_222_000;
    const aggregateSha256 = "c".repeat(64);
    const metadata = buildInstallationVersionMetadata("pkg-exe", {
      source: "embedded",
      verified: true,
      schema: "metaclaw.embedded-python-assets.v2",
    policyEncoding: "yaml-v2",
      policySha256: "d".repeat(64),
      aggregateSha256,
      fileCount: 208,
    }, installedAt) as {
      schema: string;
      version: string;
      buildIdentity: string;
      installedAt: number;
      installedFrom: string;
      build: Record<string, string>;
      pythonAssets: Record<string, unknown>;
    };

    expect(metadata).toMatchObject({
      schema: "metaclaw.installation.v2",
      version: "0.0.1",
      buildIdentity: `0.0.1+python.${aggregateSha256.slice(0, 16)}`,
      installedAt,
      installedFrom: "pkg-exe",
      pythonAssets: {
        source: "embedded",
        verified: true,
        aggregateSha256,
        fileCount: 208,
      },
    });
    expect(metadata.build).toEqual({
      packageVersion: "0.0.1",
      platform: process.platform,
      architecture: process.arch,
      nodeRuntime: process.version,
    });
  });
});
