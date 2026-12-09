import fs from "node:fs";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { resolveEngineConfig } from "../commands/metaclaw.js";
import {
  buildPythonLaunchArgs,
  resolveFlaskBridgeRuntime,
} from "../metaclaw/flask-bridge.js";
import { resolveEngineFlaskRuntime } from "../metaclaw/engine.js";
import {
  buildNotifyCommand,
  resolveNotifierRuntime,
} from "../metaclaw/notifier.js";
import {
  buildPythonChildEnvironment,
  resolveCondaInvocation,
  resolvePythonRuntime,
} from "../metaclaw/python-runtime.js";

const tempDirectories: string[] = [];

function makeTempDirectory(): string {
  const parent = path.resolve("tmp");
  fs.mkdirSync(parent, { recursive: true });
  const directory = fs.mkdtempSync(path.join(parent, "python-runtime-test-"));
  tempDirectories.push(directory);
  return directory;
}

afterEach(() => {
  while (tempDirectories.length > 0) {
    fs.rmSync(tempDirectories.pop()!, { recursive: true, force: true });
  }
});

describe("Python bytecode policy", () => {
  it("protects actual parent and grandchild imports without changing the caller environment", () => {
    const directory = makeTempDirectory();
    fs.writeFileSync(path.join(directory, "profile_probe.py"), "value = 42\n");
    const script = [
      "import os, subprocess, sys",
      "sys.path.insert(0, sys.argv[1])",
      "import profile_probe",
      "assert sys.dont_write_bytecode and profile_probe.value == 42",
      "child = 'import sys; sys.path.insert(0, sys.argv[1]); import profile_probe; assert sys.dont_write_bytecode'",
      "subprocess.run([sys.executable, '-c', child, sys.argv[1]], check=True)",
    ].join("\n");
    const caller = { ...process.env, PYTHONDONTWRITEBYTECODE: "" };
    const result = spawnSync(process.execPath, [
      path.resolve("scripts/run-python311.js"), "-B", "-c", script, directory,
    ], {
      env: buildPythonChildEnvironment(caller), encoding: "utf8", timeout: 20_000, windowsHide: true,
    });
    expect(result.error).toBeUndefined();
    expect(result.status, result.stderr).toBe(0);
    expect(fs.readdirSync(directory)).toEqual(["profile_probe.py"]);
    expect(caller.PYTHONDONTWRITEBYTECODE).toBe("");
  });
});

describe("resolvePythonRuntime", () => {
  it("retains the legacy Conda default only when neither runtime is explicit", () => {
    expect(resolvePythonRuntime({}, {})).toEqual({
      condaEnv: "metaclawsim",
      pythonCommand: "python",
      condaExplicit: false,
      pythonExplicit: false,
    });
  });

  it("uses explicit METACLAW_PYTHON directly when Conda is not configured", () => {
    expect(resolvePythonRuntime({}, { METACLAW_PYTHON: " C:/Python311/python.exe " }))
      .toMatchObject({
        condaEnv: "",
        pythonCommand: "C:/Python311/python.exe",
        condaExplicit: false,
        pythonExplicit: true,
      });
  });

  it("lets METACLAW_PYTHON force direct execution despite a stale Conda setting", () => {
    expect(resolvePythonRuntime({}, {
      METACLAW_PYTHON: "C:/Python311/python.exe",
      METACLAW_CONDA_ENV: "rf-solver",
    })).toMatchObject({
      condaEnv: "",
      pythonCommand: "C:/Python311/python.exe",
      condaExplicit: true,
      pythonExplicit: true,
    });
  });

  it("lets an explicit Flask Python option force direct execution", () => {
    expect(resolvePythonRuntime({
      condaEnv: "rf-solver",
      pythonCommand: "C:/Python311/python.exe",
    }, {})).toMatchObject({
      condaEnv: "",
      pythonCommand: "C:/Python311/python.exe",
      condaExplicit: true,
      pythonExplicit: true,
    });
  });

  it("treats an explicitly empty Conda value as a direct-Python request", () => {
    expect(resolvePythonRuntime({}, {
      METACLAW_PYTHON: "C:/Python311/python.exe",
      METACLAW_CONDA_ENV: "",
    })).toMatchObject({
      condaEnv: "",
      pythonCommand: "C:/Python311/python.exe",
      condaExplicit: true,
    });

    expect(resolvePythonRuntime({ condaEnv: "  " }, {
      METACLAW_CONDA_ENV: "metaclawsim",
    }).condaEnv).toBe("");
  });
});

describe("shell-free Conda selection", () => {
  it("never returns a Windows CONDA_EXE batch shim", () => {
    const root = makeTempDirectory();
    const condabin = path.join(root, "condabin");
    fs.mkdirSync(condabin, { recursive: true });
    const batchShim = path.join(condabin, "conda.bat");
    fs.writeFileSync(batchShim, "@echo off\r\n");
    const basePython = path.join(root, "python.exe");
    fs.writeFileSync(basePython, "placeholder");

    const invocation = resolveCondaInvocation("python", {
      env: { CONDA_EXE: batchShim },
      platform: "win32",
    });

    expect(invocation).toEqual({
      command: basePython,
      prefixArgs: ["-m", "conda"],
    });
    expect(invocation.command.toLowerCase()).not.toMatch(/\.(bat|cmd)$/);
  });

  it("prefers a real conda.exe over the base-Python fallback", () => {
    const root = makeTempDirectory();
    const condabin = path.join(root, "condabin");
    const scripts = path.join(root, "Scripts");
    fs.mkdirSync(condabin, { recursive: true });
    fs.mkdirSync(scripts, { recursive: true });
    const batchShim = path.join(condabin, "conda.bat");
    const condaExe = path.join(scripts, "conda.exe");
    fs.writeFileSync(batchShim, "@echo off\r\n");
    fs.writeFileSync(condaExe, "placeholder");
    fs.writeFileSync(path.join(root, "python.exe"), "placeholder");

    expect(resolveCondaInvocation("python", {
      env: { CONDA_EXE: batchShim },
      platform: "win32",
    })).toEqual({ command: condaExe, prefixArgs: [] });
  });

  it("falls back to a bare executable name, never a shell or batch file", () => {
    expect(resolveCondaInvocation("python", {
      env: {},
      platform: "win32",
    })).toEqual({ command: "conda.exe", prefixArgs: [] });
  });
});

describe("runtime consumers", () => {
  it("preserves the default Conda selection across engine consumers", () => {
    const runtime = resolveEngineFlaskRuntime({}, {});

    expect(resolveFlaskBridgeRuntime({ runtimeSelection: runtime })).toMatchObject({
      condaEnv: "metaclawsim",
      pythonCommand: "python",
      pythonExplicit: false,
    });
    expect(resolveNotifierRuntime({ runtimeSelection: runtime })).toMatchObject({
      condaEnv: "metaclawsim",
      pythonCommand: "python",
      pythonExplicit: false,
    });
  });

  it("preserves an explicitly empty CLI Conda option", () => {
    const config = resolveEngineConfig({
      flaskCondaEnv: "  ",
      flaskPython: "C:/Python311/python.exe",
    });

    expect(config.flaskCondaEnv).toBe("");
    expect(config.flaskPythonCommand).toBe("C:/Python311/python.exe");
  });

  it("wires custom overlay ports through config and rejects invalid TCP ports", () => {
    const previous = process.env.METACLAW_OVERLAY_PORT;
    try {
      process.env.METACLAW_OVERLAY_PORT = "24567";
      expect(resolveEngineConfig({}).overlayPort).toBe(24567);
      expect(resolveEngineConfig({ overlayPort: 25678 }).overlayPort).toBe(25678);

      process.env.METACLAW_OVERLAY_PORT = "70000";
      expect(resolveEngineConfig({}).overlayPort).toBe(18765);
    } finally {
      if (previous === undefined) delete process.env.METACLAW_OVERLAY_PORT;
      else process.env.METACLAW_OVERLAY_PORT = previous;
    }
  });

  it("builds direct Flask and notifier launches without implicit Conda", () => {
    const flask = buildPythonLaunchArgs(
      "python/simulation/app.py",
      "",
      "C:/Python311/python.exe",
    );
    expect(flask.command).toBe("C:/Python311/python.exe");
    expect(flask.args).toEqual(["-B", path.resolve("python/simulation/app.py")]);
    expect(flask.usesConda).toBe(false);

    const notifier = buildNotifyCommand(
      "python/simulation/wechat_notify.py",
      "complete",
      undefined,
      "",
      "C:/Python311/python.exe",
    );
    expect(notifier).toEqual({
      command: "C:/Python311/python.exe",
      args: ["-B", "python/simulation/wechat_notify.py", "complete"],
    });
  });

  it("uses conda run only when Conda is selected without a Python override", () => {
    const runtime = resolveEngineFlaskRuntime(
      { flaskCondaEnv: "metaclawsim", flaskPythonCommand: undefined },
      {},
    );
    const launch = buildPythonLaunchArgs(
      "python/simulation/app.py",
      runtime.condaEnv,
      runtime.pythonCommand,
    );
    const runIndex = launch.args.indexOf("run");

    expect(runtime).toMatchObject({
      condaEnv: "metaclawsim",
      pythonCommand: "python",
      condaExplicit: true,
      pythonExplicit: false,
    });
    expect(launch.usesConda).toBe(true);
    expect(runIndex).toBeGreaterThanOrEqual(0);
    expect(launch.args.slice(runIndex)).toEqual([
      "run",
      "-n",
      "metaclawsim",
      "--no-capture-output",
      "python",
      "-B",
      path.resolve("python/simulation/app.py"),
    ]);
  });

  it("carries environment-only METACLAW_PYTHON through command config to Flask launch", () => {
    const previousPython = process.env.METACLAW_PYTHON;
    const previousConda = process.env.METACLAW_CONDA_ENV;
    try {
      process.env.METACLAW_PYTHON = "C:/Python311/python.exe";
      delete process.env.METACLAW_CONDA_ENV;

      const config = resolveEngineConfig({});
      const runtime = resolveEngineFlaskRuntime(config);
      const launch = buildPythonLaunchArgs(
        "python/simulation/app.py",
        runtime.condaEnv,
        runtime.pythonCommand,
      );

      expect(config.flaskCondaEnv).toBeUndefined();
      expect(config.flaskPythonCommand).toBeUndefined();
      expect(runtime.condaEnv).toBe("");
      expect(launch.command).toBe("C:/Python311/python.exe");
      expect(launch.usesConda).toBe(false);
      expect(launch.args).toEqual(["-B", path.resolve("python/simulation/app.py")]);
    } finally {
      if (previousPython === undefined) delete process.env.METACLAW_PYTHON;
      else process.env.METACLAW_PYTHON = previousPython;
      if (previousConda === undefined) delete process.env.METACLAW_CONDA_ENV;
      else process.env.METACLAW_CONDA_ENV = previousConda;
    }
  });

  it("never wraps explicit METACLAW_PYTHON in conda run", () => {
    const runtime = resolveEngineFlaskRuntime(
      { flaskCondaEnv: "metaclawsim", flaskPythonCommand: undefined },
      {
        METACLAW_PYTHON: "C:/Python311/python.exe",
        METACLAW_CONDA_ENV: "metaclawsim",
      },
    );
    const launch = buildPythonLaunchArgs(
      "python/simulation/app.py",
      runtime.condaEnv,
      runtime.pythonCommand,
    );

    expect(runtime.condaEnv).toBe("");
    expect(launch).toMatchObject({
      command: "C:/Python311/python.exe",
      usesConda: false,
      expectedPythonCommand: "C:/Python311/python.exe",
    });
    expect(launch.args).toEqual(["-B", path.resolve("python/simulation/app.py")]);
    expect(launch.args).not.toContain("run");
  });

  it("launches the overlay helper through the same resolved runtime contract", () => {
    const source = fs.readFileSync(
      path.resolve("src", "commands", "metaclaw.ts"),
      "utf8",
    );

    expect(source).toContain("const pythonRuntimeForUi = resolvePythonRuntime({");
    expect(source).toContain("const launch = buildPythonLaunchArgs(");
    expect(source).toContain("spawn(launch.command, launch.args");
    expect(source).not.toContain(
      'const pythonForUi = options.flaskPython?.trim() || process.env.METACLAW_PYTHON || "python"',
    );
  });
});
