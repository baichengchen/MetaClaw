import { yamlBody, YAML_CONTENT_TYPE } from "../utils/yaml-http.js";
import { EventEmitter } from "node:events";
import path from "node:path";
import type { ChildProcess } from "node:child_process";
import { beforeEach, describe, expect, it, vi } from "vitest";

const mocked = vi.hoisted(() => ({
  fetchWithTimeout: vi.fn(),
  spawn: vi.fn(),
  createServer: vi.fn(),
}));

vi.mock("../utils/fetch-timeout.js", () => ({
  fetchWithTimeout: mocked.fetchWithTimeout,
}));

vi.mock("node:child_process", async () => {
  const actual = await vi.importActual<typeof import("node:child_process")>("node:child_process");
  return { ...actual, spawn: mocked.spawn };
});

vi.mock("node:net", async () => {
  const actual = await vi.importActual<typeof import("node:net")>("node:net");
  return { ...actual, createServer: mocked.createServer };
});

import {
  computeWebUiRuntimeFingerprint,
  MetaClawFlaskBridge,
  WEBUI_RUNTIME_CONTRACT,
} from "../metaclaw/flask-bridge.js";

class FakeChildProcess extends EventEmitter {
  pid: number | undefined;
  exitCode: number | null = null;
  signalCode: NodeJS.Signals | null = null;
  killed = false;
  stdout = null;
  stderr = null;

  constructor(pid: number) {
    super();
    this.pid = pid;
  }

  kill = vi.fn((_signal?: NodeJS.Signals | number): boolean => {
    this.killed = true;
    this.exitCode = 0;
    queueMicrotask(() => this.emit("exit", 0, null));
    return true;
  });
}

describe("Flask child lifecycle ownership", () => {
  beforeEach(() => {
    mocked.fetchWithTimeout.mockReset();
    mocked.spawn.mockReset();
    mocked.createServer.mockReset();
    mocked.createServer.mockImplementation(() => {
      const server = {
        once: vi.fn(() => server),
        listen: vi.fn((_port: number, _host: string, callback: () => void) => {
          callback();
          return server;
        }),
        close: vi.fn((callback: () => void) => {
          callback();
          return server;
        }),
      };
      return server;
    });
  });

  it("serializes starts and ignores stale child events without losing ownership", async () => {
    const runtimeFingerprint = computeWebUiRuntimeFingerprint("python/simulation/app.py");
    let healthCall = 0;
    mocked.fetchWithTimeout.mockImplementation(async () => {
      healthCall += 1;
      const healthy = healthCall % 3 === 0;
      return new Response(yamlBody(healthy ? {
        skills: [], hfss_available: false, webui_runtime_contract: WEBUI_RUNTIME_CONTRACT,
        webui_runtime_fingerprint: runtimeFingerprint,
      } : {}), { status: healthy ? 200 : 503, headers: { "Content-Type": YAML_CONTENT_TYPE } });
    });

    const first = new FakeChildProcess(5001);
    const replacement = new FakeChildProcess(5002);
    mocked.spawn
      .mockReturnValueOnce(first as unknown as ChildProcess)
      .mockReturnValueOnce(replacement as unknown as ChildProcess);
    const bridge = new MetaClawFlaskBridge({
      scriptPath: "python/simulation/app.py",
      port: 38505,
      pythonCommand: "python",
      startupTimeoutMs: 2_000,
      controlToken: "flask-owner-capability-" + "x".repeat(40),
    });
    const logger = vi.fn();

    await Promise.all([bridge.ensureRunning(logger), bridge.ensureRunning(logger)]);
    expect(mocked.spawn).toHaveBeenCalledTimes(1);
    expect(mocked.spawn.mock.calls[0][2].env.PYTHONPATH.split(path.delimiter)[0])
      .toBe(path.resolve("python"));

    // Model the OS exit state becoming observable before Node dispatches the
    // old child's exit event. A replacement may start during this window.
    first.exitCode = 0;
    await bridge.ensureRunning(logger);
    expect(mocked.spawn).toHaveBeenCalledTimes(2);

    first.emit("exit", 0, null);
    replacement.emit("error", new Error("non-terminal child error"));
    const internals = bridge as unknown as {
      child: ChildProcess | null;
      ownsServer: boolean;
    };
    expect(internals.child).toBe(replacement);
    expect(internals.ownsServer).toBe(true);

    await expect(bridge.stop()).resolves.toBe(true);
    expect(replacement.kill).toHaveBeenCalledOnce();
    expect(internals.child).toBeNull();
    expect(internals.ownsServer).toBe(false);
  });

  it.each([undefined, "0".repeat(64)])(
    "does not reuse a same-shape listener with a missing or stale WebUI fingerprint (%s)",
    async (staleFingerprint) => {
      const runtimeFingerprint = computeWebUiRuntimeFingerprint("python/simulation/app.py");
      let healthCall = 0;
      mocked.fetchWithTimeout.mockImplementation(async () => {
        healthCall += 1;
        const current = healthCall >= 3;
        return new Response(yamlBody({ skills: [], hfss_available: false,
          python_executable: "python", webui_runtime_contract: WEBUI_RUNTIME_CONTRACT,
          webui_runtime_fingerprint: current ? runtimeFingerprint : staleFingerprint,
        }), { headers: { "Content-Type": YAML_CONTENT_TYPE } });
      });

      mocked.createServer.mockImplementation(() => {
        let errorHandler: (() => void) | null = null;
        const server = {
          once: vi.fn((event: string, callback: () => void) => {
            if (event === "error") errorHandler = callback;
            return server;
          }),
          listen: vi.fn((port: number, _host: string, callback: () => void) => {
            if (port === 38_505) queueMicrotask(() => errorHandler?.());
            else queueMicrotask(callback);
            return server;
          }),
          close: vi.fn((callback: () => void) => {
            callback();
            return server;
          }),
        };
        return server;
      });

      const child = new FakeChildProcess(5005);
      mocked.spawn.mockReturnValue(child as unknown as ChildProcess);
      const bridge = new MetaClawFlaskBridge({
        scriptPath: "python/simulation/app.py",
        port: 38_505,
        pythonCommand: "python",
        startupTimeoutMs: 2_000,
        controlToken: "flask-owner-capability-" + "f".repeat(40),
      });

      await bridge.ensureRunning();

      expect(bridge.port).toBe(38_506);
      expect(mocked.spawn).toHaveBeenCalledOnce();
      expect(child.kill).not.toHaveBeenCalled();
      await expect(bridge.stop()).resolves.toBe(true);
    },
  );

  it("retains ownership when a child refuses its termination signal", async () => {
    const child = new FakeChildProcess(5003);
    child.kill.mockReturnValue(false);
    const bridge = new MetaClawFlaskBridge({
      scriptPath: "python/simulation/app.py",
      port: 38505,
      controlToken: "flask-owner-capability-" + "y".repeat(40),
    });
    const internals = bridge as unknown as {
      child: ChildProcess | null;
      ownsServer: boolean;
    };
    internals.child = child as unknown as ChildProcess;
    internals.ownsServer = true;

    await expect(bridge.stop()).resolves.toBe(false);
    expect(internals.child).toBe(child);
    expect(internals.ownsServer).toBe(true);
  });

  it("does not kill Flask after its shutdown endpoint refuses active-work cleanup", async () => {
    const child = new FakeChildProcess(5004);
    const bridge = new MetaClawFlaskBridge({
      scriptPath: "python/simulation/app.py",
      port: 38505,
      controlToken: "flask-owner-capability-" + "z".repeat(40),
    });
    const internals = bridge as unknown as {
      child: ChildProcess | null;
      ownsServer: boolean;
    };
    internals.child = child as unknown as ChildProcess;
    internals.ownsServer = true;
    mocked.fetchWithTimeout.mockResolvedValue({ ok: false, status: 409 });

    await expect(bridge.shutdown()).rejects.toThrow("owned process retained");
    expect(child.kill).not.toHaveBeenCalled();
    expect(internals.child).toBe(child);
    expect(internals.ownsServer).toBe(true);
  });
});
