import fs from "node:fs";
import { randomUUID } from "node:crypto";
import os from "node:os";
import path from "node:path";
import { plainTree } from "./download.js";
import { runPythonCheck } from "./python-check-process.js";
import { CHECK_LOADED_WINDOWS_CRT } from "./windows-crt.js";

const REQUIRED_IMPORTS = [
  "flask", "waitress", "jsonschema", "numpy", "scipy", "shapely", "pandas", "cv2", "boto3", "stl",
  "markitdown", "matplotlib", "PIL", "ansys.aedt.core", "pythonnet", "torch", "torchvision",
] as const;

type Run = (executable: string, args: string[], windowMs: number, imports: readonly string[]) => string | Promise<void>;

function timedOut(error: unknown): boolean {
  return error instanceof Error && (error.cause as NodeJS.ErrnoException | undefined)?.code === "ETIMEDOUT";
}

function createTraceDirectory(root: string): string | undefined {
  try {
    plainTree(root);
    fs.mkdirSync(root, { recursive: true });
    return fs.mkdtempSync(path.join(root, "python-check-"));
  } catch {
    console.warn("[4/5] The installer log directory is unavailable for Python check diagnostics.");
    return undefined;
  }
}

/** The release checks use the same Python process that loaded the private application. */
export async function verifyInstalledPython(
  python: string,
  release: { version: string; featureRequirements: Record<string, string[]> },
  checkPrivateCrt: boolean,
  run: Run = runPythonCheck,
  diagnosticRoot = path.join(os.tmpdir(), "MetaClaw", "logs"),
): Promise<void> {
  const checks = `
import json, sys, time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import import_module

# Only the fixed phase names below can enter the diagnostic record.
started = time.monotonic()
def milestone(phase, status):
    if not sys.argv[3]:
        return
    try:
        with open(sys.argv[3], "a", encoding="utf-8") as trace:
            trace.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "elapsed_ms": int((time.monotonic() - started) * 1000), "python_cpu_ms": int(time.process_time() * 1000),
                "phase": phase, "status": status}) + "\\n")
            trace.flush()
    except OSError:
        pass

@contextmanager
def checking(phase):
    milestone(phase, "begin")
    yield
    milestone(phase, "complete")

with checking("package-metadata"):
    from importlib.metadata import version
with checking("interpreter"):
    assert sys.version_info[:3] == (3, 11, 7)
for pkg in ${JSON.stringify(REQUIRED_IMPORTS)}:
    with checking(pkg):
        import_module(pkg)
    print("\\n" + sys.argv[4] + ":import/" + pkg, flush=True)
print("\\n" + sys.argv[4] + ":application", flush=True)
with checking("app"):
    import app
${checkPrivateCrt ? 'milestone("private-crt", "begin")\n' + CHECK_LOADED_WINDOWS_CRT + '\nmilestone("private-crt", "complete")' : ""}
with checking("pinned-versions"):
    expected = {"witwin": "0.4.0", "witwin-maxwell": "0.5.1", "witwin-channel": "0.5.0", "witwin-radar": "0.3.0", "rayd-torch": "0.8.0"}
    assert all(version(name) == pin for name, pin in expected.items()), "Installed WiTwin package versions differ"
with checking("release"):
    release = app.app.extensions["metaclaw_runtime_release"]
    assert release.version == sys.argv[1] and release.error is None, "Installed runtime release differs or failed admission"
with checking("capabilities"):
    assert set(json.loads(sys.argv[2])) <= set(release.capabilities(app.app)), "Installed runtime lacks required capabilities"
print("\\n" + sys.argv[4] + ":complete", flush=True)
`;
  const capabilities = [...new Set(Object.values(release.featureRequirements).flat())];
  const directory = createTraceDirectory(diagnosticRoot);
  async function runAttempt(attempt: number, timeout: number): Promise<void> {
    const started = performance.now();
    const trace = directory && path.join(directory, `attempt-${attempt}.jsonl`);
    function record(status: "started" | "passed" | "failed" | "timed-out", window?: unknown): void {
      if (!trace) return;
      const entry = { at: new Date().toISOString(), elapsed_ms: Math.round(performance.now() - started),
        phase: "process", status, attempt, window_ms: timeout, max_attempt_ms: 2 * timeout,
        ...(window === "dependencies" || window === "application" ? { timed_out_window: window } : {}) };
      try {
        fs.writeFileSync(trace, JSON.stringify(entry) + "\n", { flag: status === "started" ? "wx" : "a" });
      } catch {
        // Diagnostic storage must not change the installed application check.
      }
    }
    record("started");
    const args = ["-I", "-B", "-c", checks, release.version, JSON.stringify(capabilities), trace ?? "", "metaclaw-check-" + randomUUID()];
    try {
      await run(python, args, timeout, REQUIRED_IMPORTS);
    } catch (error) {
      record(timedOut(error) ? "timed-out" : "failed",
        error instanceof Error ? (error.cause as { window?: unknown } | undefined)?.window : undefined);
      if (directory) console.warn(`[4/5] Python check diagnostics in the installer log directory: ${path.basename(directory)}/attempt-${attempt}.jsonl`);
      throw error;
    }
    record("passed");
  }
  try {
    await runAttempt(1, 180_000);
  } catch (error) {
    if (!timedOut(error)) throw error;
    console.log("[4/5] The first import of the newly copied runtime was slow; checking again...");
    await runAttempt(2, 600_000);
  }
}
