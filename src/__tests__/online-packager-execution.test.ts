import { describe, expect, it, vi } from "vitest";
import fs from "node:fs";
import vm from "node:vm";

const source = fs.readFileSync(new URL("../../scripts/package-online-installer.mjs", import.meta.url), "utf8");

// Exercise the actual production subprocess boundary without importing the
// executable packager (which would build assets and launch compiler processes).
function productionRun(result: Record<string, unknown>) {
  const boundary = source.match(/^function run\(exe, args\) \{[\s\S]*?^\}/m)?.[0];
  if (!boundary) throw new Error("Production packager run boundary changed; review the test binding");
  const spawnSync = vi.fn((_exe: string, _args: string[], _options: Record<string, unknown>) => result);
  const run = vm.runInNewContext(`(${boundary})`, { spawnSync, root: "SYNTHETIC_SOURCE_ROOT" });
  return { run, spawnSync };
}

describe("online packager completion execution (no child launches)", () => {
  it("omits the elapsed timer and preserves attached hidden subprocess options", () => {
    const { run, spawnSync } = productionRun({ status: 0, stdout: "", stderr: "" });
    run("SYNTHETIC_NEVER_EXECUTE", ["compile"]);
    expect(spawnSync).toHaveBeenCalledExactlyOnceWith("SYNTHETIC_NEVER_EXECUTE", ["compile"], {
      cwd: "SYNTHETIC_SOURCE_ROOT", encoding: "utf8", windowsHide: true,
    });
    const options = spawnSync.mock.calls[0][2];
    expect(options).not.toHaveProperty("timeout");
    expect(options).not.toHaveProperty("detached");
    expect(options).not.toHaveProperty("shell");
  });

  it("retains launch and output-limit errors", () => {
    const { run } = productionRun({ error: new Error("synthetic output bound exceeded"), status: null });
    expect(() => run("SYNTHETIC_NEVER_EXECUTE", [])).toThrow("synthetic output bound exceeded");
  });

  it("retains compiler failure and signal termination as failures", () => {
    const failed = productionRun({ status: 2, stdout: "synthetic compile failure", stderr: " detail" });
    expect(() => failed.run("SYNTHETIC_NEVER_EXECUTE", [])).toThrow("synthetic compile failure detail");
    const cancelled = productionRun({ status: null, signal: "SIGTERM", stdout: "", stderr: "synthetic cancelled" });
    expect(() => cancelled.run("SYNTHETIC_NEVER_EXECUTE", [])).toThrow("synthetic cancelled");
  });

  it("records the explicit deadline and build timestamps without claiming Git provenance", () => {
    const policyLine = source.match(/^const executionPolicy = (.+);$/m)?.[1];
    expect(policyLine).toBeDefined();
    const policy = vm.runInNewContext(policyLine!);
    expect(policy).toEqual({ deadline: { mode: "unbounded" } });
    expect(Object.isFrozen(policy)).toBe(true);
    expect(Object.isFrozen(policy.deadline)).toBe(true);
    expect(source).toContain("const buildStartedAt = new Date().toISOString()");
    expect(source).toContain("buildStartedAt, buildCompletedAt: new Date().toISOString(), executionPolicy");
    expect(source).toContain("this manifest does not attest Git cleanliness or synchronization");
  });
});
