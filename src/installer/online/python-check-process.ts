import { spawn } from "node:child_process";
import path from "node:path";
import { StringDecoder } from "node:string_decoder";

const OUTPUT_LIMIT = 4 * 1024 * 1024;
const EXIT_CONFIRMATION_MS = 5_000;

// Only ordered, nonce-bound verification results advance the inactivity deadline.
export function runPythonCheck(executable: string, args: string[], windowMs: number, imports: readonly string[] = []): Promise<void> {
  const marker = args[args.length - 1];
  const env: NodeJS.ProcessEnv = { ...process.env, PYTHONDONTWRITEBYTECODE: "1" };
  for (const key of Object.keys(env)) if (/^(PYTHONHOME|PYTHONPATH|NODE_OPTIONS)$/i.test(key)) delete env[key];

  return new Promise((resolve, reject) => {
    const started = performance.now();
    const attemptDeadline = started + 2 * windowMs;
    const child = spawn(executable, args, { env, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
    let phase: "dependencies" | "application" = "dependencies";
    let imported = 0;
    let deadline = started + windowMs;
    let completed = false;
    let exited = false;
    let settled = false;
    let failure: Error | undefined;
    let terminationError: unknown;
    let partial = "";
    let stdoutBytes = 0;
    let stderrBytes = 0;
    let stderr = "";
    const stdoutDecoder = new StringDecoder("utf8");
    const stderrDecoder = new StringDecoder("utf8");
    let timer = setTimeout(expire, remainingMs());

    function remainingMs() {
      return Math.max(0, Math.ceil(deadline - performance.now()));
    }

    function fail(error: Error) {
      if (settled || failure) return;
      failure = error;
      clearTimeout(timer);
      if (exited || child.pid === undefined) { finish(); return; }

      // Retry is only safe after the exact process emits exit. Keep the
      // cleanup limit separate from the work deadline and preserve staging.
      timer = setTimeout(() => {
        failure = new Error(`Setup command failed (${path.basename(executable)}): could not confirm Python check termination`, {
          cause: { code: "EUNCONFIRMED_EXIT", terminationError, failure },
        });
        child.unref();
        finish();
      }, EXIT_CONFIRMATION_MS);
      try {
        if (!child.kill("SIGKILL")) terminationError = new Error("Termination request was refused");
      } catch (error) {
        terminationError = error;
      }
    }

    function timeoutError() {
      const error = Object.assign(new Error("ETIMEDOUT"), { code: "ETIMEDOUT", window: phase });
      return new Error(`Setup command failed (${path.basename(executable)}): ${phase} check timed out`, { cause: error });
    }

    function expire() {
      const remaining = remainingMs();
      if (remaining > 0) {
        timer = setTimeout(expire, remaining);
        return;
      }
      fail(exited ? new Error(`Python check output did not close within the ${phase} deadline`) : timeoutError());
    }
    function finish() {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      child.stdout.destroy();
      child.stderr.destroy();
      if (failure) reject(failure);
      else resolve();
    }

    child.stdout.on("data", (chunk: Buffer) => {
      if (failure || settled) return;
      stdoutBytes += chunk.byteLength;
      if (stdoutBytes > OUTPUT_LIMIT) { fail(new Error("Python check stdout exceeded its limit")); return; }
      const lines = (partial + stdoutDecoder.write(chunk)).split("\n");
      partial = lines.pop()!;
      for (const value of lines) {
        const line = value.replace(/\r$/, "");
        if (!line.startsWith(marker + ":")) continue;
        const observed = performance.now();
        if (observed >= deadline) { expire(); return; }
        const frame = line.slice(marker.length + 1);
        if (phase === "application" && frame === "complete" && !completed) {
          completed = true;
          continue;
        }
        if (phase === "dependencies" && imported < imports.length && frame === "import/" + imports[imported]) {
          console.log(`[4/5] Verified Python dependency ${imports[imported]}.`);
          imported++;
        } else if (phase === "dependencies" && imported === imports.length && frame === "application") {
          phase = "application";
        } else {
          fail(new Error("Python check reported an unexpected admission transition"));
          return;
        }
        if (!exited) {
          deadline = Math.min(attemptDeadline, observed + windowMs);
          clearTimeout(timer);
          timer = setTimeout(expire, remainingMs());
        }
      }
    });
    child.stderr.on("data", (chunk: Buffer) => {
      if (failure || settled) return;
      stderrBytes += chunk.byteLength;
      if (stderrBytes > OUTPUT_LIMIT) fail(new Error("Python check stderr exceeded its limit"));
      else stderr += stderrDecoder.write(chunk);
    });
    child.stdout.once("error", fail);
    child.stderr.once("error", fail);
    child.once("error", error => {
      if (failure) terminationError ??= error;
      else fail(error);
    });
    child.once("exit", () => {
      exited = true;
      if (failure) finish();
      else if (performance.now() >= deadline) fail(timeoutError());
    });
    child.once("close", (code, signal) => {
      if (settled || !exited) return;
      if (performance.now() >= deadline) { expire(); return; }
      if (code !== 0) failure = new Error(`Setup command failed (${path.basename(executable)}): ${(stderr + stderrDecoder.end()).trim() || signal || code}`);
      else if (!completed) failure = new Error("Python check exited without completing application admission");
      finish();
    });
  });
}
