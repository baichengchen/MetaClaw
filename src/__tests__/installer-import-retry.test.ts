import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { verifyInstalledPython } from "../installer/online/verify-python.js";

const release = { version: "test-release", featureRequirements: { board: ["layout"], rfic: ["layout", "circuit"] } };
const python = "python.exe";
const timeout = new Error("Setup command failed (python.exe)", { cause: { code: "ETIMEDOUT", window: "dependencies" } });
type Run = (exe: string, args: string[], timeout: number) => string;
let logRoot: string;

beforeEach(() => { logRoot = fs.mkdtempSync(path.join(os.tmpdir(), "installer-import-test-")); });
afterEach(() => { fs.rmSync(logRoot, { recursive: true, force: true }); });

function traceRows(file: string) {
  expect(path.dirname(path.dirname(file))).toBe(logRoot);
  return fs.readFileSync(file, "utf8").trim().split("\n").map(line => JSON.parse(line));
}

describe("installed Python verification", () => {
  it("checks each dependency and preserves the exact installed release and CRT gates", async () => {
    const run = vi.fn<Run>().mockReturnValue("passed");
    await verifyInstalledPython(python, release, true, run, logRoot);
    expect(run).toHaveBeenCalledTimes(1);
    const [executable, args, bound] = run.mock.calls[0];
    expect(executable).toBe(python);
    expect(bound).toBe(180_000);
    expect(args.slice(0, 3)).toEqual(["-I", "-B", "-c"]);
    expect(args.slice(4, 6)).toEqual(["test-release", '["layout","circuit"]']);
    expect(args[3].match(/^\s*import app$/gm)).toHaveLength(1);
    for (const requirement of ["flask", "waitress", "jsonschema", "numpy", "scipy", "shapely", "pandas", "cv2",
      "boto3", "stl", "markitdown", "matplotlib", "PIL", "ansys.aedt.core", "pythonnet", "torch", "torchvision",
      "witwin-maxwell", "GetModuleHandleW", "release.version", "release.capabilities(app.app)"]) {
      expect(args[3]).toContain(requirement);
    }
    const rows = traceRows(args[6]);
    expect(rows.map(row => row.status)).toEqual(["started", "passed"]);
    expect(rows.every(row => row.at.endsWith("Z") && row.elapsed_ms >= 0 && row.attempt === 1)).toBe(true);
  });

  it("preserves both attempts when the second check succeeds", async () => {
    const run = vi.fn<Run>().mockImplementationOnce(() => { throw timeout; }).mockReturnValue("passed");
    await verifyInstalledPython(python, release, false, run, logRoot);
    expect(run.mock.calls.map(call => call[2])).toEqual([180_000, 600_000]);
    const [first, second] = run.mock.calls.map(call => call[1]);
    expect(first.slice(0, 6)).toEqual(second.slice(0, 6));
    expect(first[3]).not.toContain("GetModuleHandleW");
    expect(first[6]).not.toBe(second[6]);
    expect(traceRows(first[6]).at(-1)).toMatchObject({ status: "timed-out", attempt: 1, timed_out_window: "dependencies", window_ms: 180_000, max_attempt_ms: 360_000 });
    expect(traceRows(second[6]).at(-1)).toMatchObject({ status: "passed", attempt: 2, window_ms: 600_000, max_attempt_ms: 1_200_000 });
  });

  it.each(["No module named torch", "Dependency returned ETIMEDOUT", "Installed runtime lacks required capabilities"])("stops immediately on %s", async message => {
    const run = vi.fn<Run>().mockImplementation(() => { throw new Error(message); });
    await expect(verifyInstalledPython(python, release, false, run, logRoot)).rejects.toThrow(message);
    expect(run).toHaveBeenCalledTimes(1);
    const rows = traceRows(run.mock.calls[0][1][6]);
    expect(rows.at(-1)).toMatchObject({ status: "failed" });
    expect(JSON.stringify(rows)).not.toContain(message);
  });

  it("records both process timeouts without losing the typed error", async () => {
    const run = vi.fn<Run>().mockImplementation(() => { throw timeout; });
    await expect(verifyInstalledPython(python, release, false, run, logRoot)).rejects.toThrow(timeout);
    expect(run.mock.calls.map(call => traceRows(call[1][6]).at(-1).status)).toEqual(["timed-out", "timed-out"]);
  });

  it("flushes the last import phase before a real isolated Python child fails", async () => {
    const sentinel = "private-fixture-error";
    fs.writeFileSync(path.join(logRoot, "flask.py"), `raise RuntimeError("${sentinel}")\n`);
    const run = vi.fn<Run>().mockImplementation((_python, args) => {
      const program = "import sys\nsys.path.insert(0, sys.argv.pop())\n" + args[3];
      const child = spawnSync(process.execPath, ["scripts/run-python311.js", ...args.slice(0, 3),
        program, ...args.slice(4), logRoot], { encoding: "utf8", timeout: 25_000, windowsHide: true });
      if (child.error) throw child.error;
      expect(child.stderr).toContain(sentinel);
      throw new Error("Python import failed");
    });
    await expect(verifyInstalledPython(python, release, false, run, logRoot)).rejects.toThrow("Python import failed");
    const rows = traceRows(run.mock.calls[0][1][6]);
    expect(rows.map(row => [row.phase, row.status])).toEqual([
      ["process", "started"], ["package-metadata", "begin"], ["package-metadata", "complete"],
      ["interpreter", "begin"], ["interpreter", "complete"], ["flask", "begin"], ["process", "failed"],
    ]);
    expect(rows[5].python_cpu_ms).toBeGreaterThanOrEqual(0);
    expect(Number.isFinite(Date.parse(rows[5].at))).toBe(true);
    expect(JSON.stringify(rows)).not.toContain(sentinel);
    expect(JSON.stringify(rows)).not.toContain(logRoot);
  }, 30_000);

  it("checks the runtime if the diagnostic directory is unavailable", async () => {
    const occupied = path.join(logRoot, "plain-file");
    fs.writeFileSync(occupied, "leave intact");
    const run = vi.fn<Run>().mockReturnValue("passed");
    await verifyInstalledPython(python, release, false, run, occupied);
    expect(run).toHaveBeenCalledTimes(1);
    expect(run.mock.calls[0][1][6]).toBe("");
    expect(fs.readFileSync(occupied, "utf8")).toBe("leave intact");
  });
});
