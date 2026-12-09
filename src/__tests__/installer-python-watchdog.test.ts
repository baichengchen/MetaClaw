import { spawn } from "node:child_process";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { PassThrough } from "node:stream";
import { describe, expect, it, vi } from "vitest";
import { runPythonCheck } from "../installer/online/python-check-process.js";
import { verifyInstalledPython } from "../installer/online/verify-python.js";

vi.mock("node:child_process", { spy: true });

function child(body: string, windowMs = 12_000, imports: readonly string[] = []) {
  const script = `const marker = process.argv[1]; const admission = phase => console.log(marker + ":" + phase);\n${body}`;
  return runPythonCheck(process.execPath, ["-e", script, "watchdog-control"], windowMs, imports);
}

function fakeClock() {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
}

function ownedChild() {
  const process = Object.assign(new EventEmitter(), {
    pid: 12_345,
    stdout: new PassThrough(),
    stderr: new PassThrough(),
    kill: vi.fn(() => true),
    unref: vi.fn(),
  });
  vi.mocked(spawn).mockReturnValueOnce(process as unknown as ReturnType<typeof spawn>);
  return process;
}

describe("installed Python process admission", () => {
  it("continues the dependency check when a completed import proves progress", async () => {
    fakeClock();
    const process = ownedChild();
    const outcome = child("", 6_000, ["torch", "torchvision"]);
    try {
      // On Windows, torch finished at 357.6 seconds. The previous aggregate
      // deadline killed the following import at 600 seconds. Scale time 100:1.
      await vi.advanceTimersByTimeAsync(3576);
      process.stdout.write("watchdog-control:import/torch\n");
      await vi.advanceTimersByTimeAsync(3300);
      process.stdout.write("watchdog-control:import/torchvision\nwatchdog-control:application\n");
      await vi.advanceTimersByTimeAsync(1200);
      process.stdout.write("watchdog-control:complete\n");
      process.emit("exit", 0, null);
      process.emit("close", 0, null);
      await expect(outcome).resolves.toBeUndefined();
      expect(process.kill).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it("enforces the original total attempt limit while expected imports keep completing", async () => {
    fakeClock();
    const process = ownedChild();
    process.kill.mockImplementation(() => { process.emit("exit", null, "SIGKILL"); return true; });
    const result = child("", 1_000, ["one", "two", "three"]).catch((error: Error) => error);
    try {
      await vi.advanceTimersByTimeAsync(900);
      process.stdout.write("watchdog-control:import/one\n");
      await vi.advanceTimersByTimeAsync(900);
      process.stdout.write("watchdog-control:import/two\n");
      await vi.advanceTimersByTimeAsync(199);
      expect(process.kill).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(1);
      expect(await result).toMatchObject({ cause: { code: "ETIMEDOUT", window: "dependencies" } });
    } finally {
      vi.useRealTimers();
    }
  });

  it.each([
    'admission("import/torchvision");',
    'admission("import/torch"); admission("import/torch");',
    'admission("import/torch"); admission("application");',
  ])("rejects skipped or repeated import confirmations", async script => {
    await expect(child(script, 12_000, ["torch", "torchvision"])).rejects.toThrow("unexpected admission");
  }, 20_000);

  it("gives a verified dependency group and the newly staged application separate bounded time", async () => {
    // J reached the application at 350.703 s of its 600 s retry. An additional
    // 300 s of successful application work is a controlled case, scaled 100:1.
    fakeClock();
    const process = ownedChild();
    const outcome = child("", 6_000);
    try {
      await vi.advanceTimersByTimeAsync(3507);
      process.stdout.write("watchdog-control:application\n");
      await vi.advanceTimersByTimeAsync(3000);
      process.stdout.write("watchdog-control:complete\n");
      process.emit("exit", 0, null);
      process.emit("close", 0, null);
      await expect(outcome).resolves.toBeUndefined();
      expect(process.kill).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it("accepts framed lines across chunks with ordinary stdout and stderr", async () => {
    await expect(child(`
      console.log("unrelated:application");
      console.error("ordinary import warning");
      process.stdout.write(marker.slice(0, 5));
      setTimeout(() => {
        process.stdout.write(marker.slice(5) + ":application\\r\\n");
        admission("complete");
      }, 20);`)).resolves.toBeUndefined();
  }, 20_000);

  it.each([
    ["dependencies", ""],
    ["application", "watchdog-control:application\n"],
    ["application", "watchdog-control:application\nwatchdog-control:complete\n"],
  ])("kills a stalled %s window with a typed timeout", async (phase, frames) => {
    fakeClock();
    const process = ownedChild();
    process.kill.mockImplementation(() => {
      process.emit("exit", null, "SIGKILL");
      return true;
    });
    const outcome = child("", 1_500).catch((error: Error) => error);
    try {
      await vi.advanceTimersByTimeAsync(250);
      process.stdout.write(frames);
      await vi.advanceTimersByTimeAsync(phase === "dependencies" ? 1249 : 1499);
      process.stdout.write("ordinary import progress\n");
      process.stderr.write("ordinary warning\n");
      expect(process.kill).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(1);
      expect(await outcome).toMatchObject({ cause: { code: "ETIMEDOUT", window: phase } });
      expect(process.kill).toHaveBeenCalledExactlyOnceWith("SIGKILL");
    } finally {
      vi.useRealTimers();
    }
  });

  it.each([
    ['admission("application"); admission("application");', "unexpected admission"],
    ['admission("complete");', "unexpected admission"],
    ['admission("application");', "without completing"],
    ['console.log("some-other-frame:complete");', "without completing"],
    ['admission("application"); admission("complete"); console.error("version failed"); process.exitCode = 2;', "version failed"],
    ['process.stdout.write("x".repeat(4194305));', "exceeded its limit"],
  ])("rejects a real protocol, process, or output failure", async (script, message) => {
    await expect(child(script)).rejects.toThrow(message);
  }, 20_000);

  it.each([false, true])("requires confirmed exit before retry when kill acceptance is %s", async killAccepted => {
    fakeClock();
    const process = ownedChild();
    process.kill.mockImplementation(() => {
      if (killAccepted) queueMicrotask(() => process.emit("error", new Error("kill signal failed")));
      return killAccepted;
    });
    vi.mocked(spawn).mockImplementationOnce(() => { throw new Error("unconfirmed verifier was retried"); });
    const calls = vi.mocked(spawn).mock.calls.length;
    let settled = false;
    const result = verifyInstalledPython("python.exe", { version: "candidate", featureRequirements: {} }, false,
      runPythonCheck, "").catch((error: Error) => { settled = true; return error; });
    try {
      await vi.advanceTimersByTimeAsync(180_000);
      expect(process.kill).toHaveBeenCalledTimes(1);
      expect(settled).toBe(false);
      await vi.advanceTimersByTimeAsync(5_000);
      expect(settled).toBe(true);
      expect(await result).toMatchObject({ message: expect.stringContaining("could not confirm") });
      expect(vi.mocked(spawn).mock.calls.length - calls).toBe(1);
      expect(process.unref).toHaveBeenCalledTimes(1);
    } finally {
      process.emit("exit", null, "SIGKILL");
      process.emit("close", null, "SIGKILL");
      vi.mocked(spawn).mockReset();
      vi.useRealTimers();
    }
  });

  it("waits for buffered output when the child exits before its streams close", async () => {
    const process = ownedChild();
    const outcome = child("");
    process.stdout.write("watchdog-control:application\n");
    process.emit("exit", 2, null);
    process.stderr.write("late version diagnostic");
    process.emit("close", 2, null);
    await expect(outcome).rejects.toThrow("late version diagnostic");
  });

  it("rejects duplicate admission frames buffered behind a successful exit", async () => {
    const process = ownedChild();
    const outcome = child("");
    process.stdout.write("watchdog-control:application\n");
    process.emit("exit", 0, null);
    process.stdout.write("watchdog-control:complete\nwatchdog-control:complete\n");
    process.emit("close", 0, null);
    await expect(outcome).rejects.toThrow("unexpected admission transition");
  });

  it("bounds output draining when exit is confirmed but a pipe stays open", async () => {
    fakeClock();
    const process = ownedChild();
    const result = child("", 1_500).catch((error: Error) => error);
    try {
      process.stdout.write("watchdog-control:application\nwatchdog-control:complete\n");
      process.emit("exit", 0, null);
      await vi.advanceTimersByTimeAsync(1_500);
      expect(await result).toMatchObject({ message: expect.stringContaining("output did not close") });
      expect(process.kill).not.toHaveBeenCalled();
    } finally {
      process.emit("close", 0, null);
      vi.useRealTimers();
    }
  });

  it("confirms the actual owned child exited before returning a retryable timeout", async () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-watchdog-"));
    const pidFile = path.join(directory, "owned.pid");
    try {
      await expect(child(`
        require("node:fs").writeFileSync(${JSON.stringify(pidFile)}, String(process.pid));
        setInterval(() => {}, 30);`, 8_000)).rejects.toMatchObject({ cause: { code: "ETIMEDOUT" } });
      const owned = Number(fs.readFileSync(pidFile, "utf8"));
      expect(Number.isSafeInteger(owned) && owned > 0).toBe(true);
      expect(() => process.kill(owned, 0)).toThrow(expect.objectContaining({ code: "ESRCH" }));
    } finally {
      fs.rmSync(pidFile, { force: true });
      fs.rmdirSync(directory);
    }
  }, 20_000);
});
