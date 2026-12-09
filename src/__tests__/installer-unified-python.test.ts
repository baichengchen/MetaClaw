import fs from "node:fs";
import { loads, dumps } from "../utils/yaml-codec.mjs";
import path from "node:path";
import { createHash } from "node:crypto";
import { afterEach, describe, expect, it, vi } from "vitest";
import { spawnSync } from "node:child_process";
import { prepareUnifiedPython } from "../installer/unified-python.js";

vi.mock("node:child_process", () => ({ spawnSync: vi.fn() }));
const parent = path.resolve("tmp/installer-record-preparation-tests");
const roots: string[] = [];
afterEach(() => {
  vi.resetAllMocks();
  for (const root of roots.splice(0)) {
    if (path.dirname(root) !== parent) throw new Error("Unsafe test cleanup");
    fs.rmSync(root, { recursive: true, force: true });
  }
});

describe("shared Python profile preparation", () => {
  it.each(["full", "wheel-records"] as const)("selects %s preparation without changing the download lock", mode => {
    fs.mkdirSync(parent, { recursive: true });
    const root = fs.mkdtempSync(path.join(parent, "case-")); roots.push(root);
    const profile = path.join(root, "python-runtime", "a".repeat(16));
    const locks = path.join(root, "python/simulation/locks");
    fs.mkdirSync(profile, { recursive: true }); fs.mkdirSync(locks, { recursive: true });
    const lock = path.join(locks, "requirements-win-py311-cu128.lock");
    fs.writeFileSync(lock, "unchanged pinned download lock");
    const manifest = dumps({ schema: "metaclaw.hfss-managed-python-profile/2" });
    vi.mocked(spawnSync).mockImplementation((_exe, args) => {
      const argv = args as string[];
      const script = argv[argv.indexOf("-c") + 1];
      const method = mode === "wheel-records" ? "prepare_unified_profile_manifest" : "qualify_unified_profile";
      expect(script).toContain(`module.${method}(`);
      expect(script).not.toContain("module.verify_profile(");
      expect(script).toContain("module.yaml_loads(roots)");
      expect(script).toContain("sys.stdout.reconfigure(encoding='utf-8')");
      expect(argv.slice(0, 3)).toEqual(["-I", "-S", "-B"]);
      fs.writeFileSync(path.join(profile, "metaclaw-hfss-profile.yaml"), manifest);
      return { status: 0, stdout: dumps({
        schema: "metaclaw.hfss-managed-runtime-descriptor/2", profile_manifest_format: "yaml/2", license_branch: "canonical_design_solve_grpc",
        profile_root: profile, profile_manifest_sha256: createHash("sha256").update(manifest).digest("hex"),
        profile_manifest_byte_count: manifest.length, host_roots: loads(argv.at(-1)!),
      }), stderr: "", pid: 0, signal: null, output: [] };
    });
    const result = prepareUnifiedPython(root, path.join(profile, "python.exe"), undefined, lock, mode);
    expect(result.profile_root).toBe(profile);
    expect(fs.readFileSync(path.join(profile, "requirements-win-py311.lock"), "utf8")).toBe("unchanged pinned download lock");
    // A reused manifest needs no Python subprocess and never starts a full scan.
    vi.mocked(spawnSync).mockClear();
    expect(prepareUnifiedPython(root, path.join(profile, "python.exe"), undefined, lock, mode)).toEqual(result);
    expect(spawnSync).not.toHaveBeenCalled();
  });
});
