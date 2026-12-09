import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { describe, expect, it } from "vitest";
import { createWindowsUninstallerExe } from "../installer/setup.js";

describe.skipIf(process.platform !== "win32")("native installed Windows uninstaller", () => {
  it("removes long paths in one recognized target, preserving its neighbor and stale log PID", () => {
    fs.mkdirSync("tmp", { recursive: true });
    const root = fs.mkdtempSync(path.resolve("tmp/installer-uninstall-native-"));
    const target = path.join(root, "selected & target");
    const neighbor = `${target}-other`;
    const executable = path.join(root, "uninstaller.exe");
    try {
      fs.mkdirSync(target);
      fs.mkdirSync(neighbor);
      fs.writeFileSync(path.join(target, "version.json"), '{"version":"0.0.1"}');
      fs.writeFileSync(path.join(target, "metaclaw.exe"), "recognized test installation");
      fs.writeFileSync(path.join(neighbor, "keep.txt"), "preserve");
      fs.chmodSync(path.join(neighbor, "keep.txt"), 0o444);
      fs.symlinkSync(neighbor, path.join(target, "user-linked-data"), "junction");
      const leaf = path.join(target, ...Array.from({ length: 9 }, (_, i) => `dependency-${i}-${"a".repeat(24)}`), "file.txt");
      expect(leaf.length).toBeGreaterThan(400);
      fs.mkdirSync(path.dirname(leaf), { recursive: true });
      fs.writeFileSync(leaf, "long dependency path");
      const logs = path.join(target, ".metaclaw", "runtime");
      fs.mkdirSync(logs, { recursive: true });
      fs.writeFileSync(path.join(logs, "metaclaw-runtime.log"), `pid=${process.pid}\n`);
      expect(createWindowsUninstallerExe(target, executable)).toBe(true);
      execFileSync(executable, ["--cleanup", "--base-dir", target, "--exact-target-only", "--log-path", path.join(root, "uninstall.log")], {
        windowsHide: true, timeout: 45_000, stdio: "pipe",
      });
      expect(fs.existsSync(target)).toBe(false);
      expect(fs.readFileSync(path.join(neighbor, "keep.txt"), "utf8")).toBe("preserve");
      expect(fs.statSync(path.join(neighbor, "keep.txt")).mode & 0o200).toBe(0);
      // A reused/stale PID from the target's log must not stop this test process.
      expect(process.kill(process.pid, 0)).toBe(true);
      expect(fs.readFileSync(path.join(root, "uninstall.log"), "utf8")).toContain("UNINSTALL_COMPLETE");
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  }, 60_000);
});
