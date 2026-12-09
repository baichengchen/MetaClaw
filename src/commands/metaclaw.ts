import { loads, dumps } from "../utils/yaml-codec.mjs";
import fs from "node:fs";
import path from "node:path";
import { spawn, type ChildProcess } from "node:child_process";
import { stdin as input, stdout as output } from "node:process";
import readline from "node:readline/promises";
import { MetaClawEngine, type MetaClawEngineConfig } from "../metaclaw/engine.js";
import { buildPythonLaunchArgs } from "../metaclaw/flask-bridge.js";
import {
  buildPythonChildEnvironment,
  resolvePythonRuntime,
  type PythonRuntimeSelection,
} from "../metaclaw/python-runtime.js";
import {
  MetaClawMobileBridgeRuntime,
  resolveMobileBridgeRuntimeConfigFromEnv,
} from "../metaclaw/mobile-bridge-runtime.js";
import { parseProviderValue } from "../metaclaw/provider-config.js";
import type { MetaClawProvider } from "../metaclaw/parser.js";
import {
  acquireMetaClawAppInstanceLock,
  MetaClawInstanceAlreadyRunningError,
  type MetaClawAppInstanceLock,
} from "../runtime/instance-lock.js";
import { defaultRuntime, type RuntimeEnv } from "../runtime.js";

export type MetaClawCommandOptions = {
  project?: string;
  provider?: string;
  model?: string;
  prompt?: string;
  nonInteractive?: boolean;
  desktopMode?: boolean;
  tray?: boolean;
  flaskApp?: string;
  flaskPort?: string | number;
  flaskCondaEnv?: string;
  flaskPython?: string;
  anthropicApiKey?: string;
  openaiApiKey?: string;
  overlay?: boolean;
  overlayPort?: string | number;
  notifyInterval?: string | number;
  queueAuditYaml?: string;
  executeQueuePlanYaml?: string;
  /** Deprecated input-option names. Both are parsed by the bounded YAML reader. */
  queueAuditJson?: string;
  executeQueuePlanJson?: string;
};

function parsePositiveInt(value: string | number | undefined, fallback: number): number {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) {
    return Math.floor(value);
  }
  if (typeof value === "string") {
    const parsed = Number.parseInt(value, 10);
    if (!Number.isNaN(parsed) && parsed > 0) return parsed;
  }
  return fallback;
}

function resolveFlaskPort(raw: string | number | undefined): number {
  return parseTcpPort(raw ?? process.env.METACLAW_FLASK_PORT, 8505);
}

function parseTcpPort(value: string | number | undefined, fallback: number): number {
  const parsed = typeof value === "number"
    ? value
    : typeof value === "string" && /^\d+$/.test(value.trim())
      ? Number.parseInt(value.trim(), 10)
      : Number.NaN;
  return Number.isInteger(parsed) && parsed >= 1 && parsed <= 65_535
    ? parsed
    : fallback;
}

function resolveProvider(raw: string | undefined): MetaClawProvider {
  return parseProviderValue(raw) ?? "none";
}

function shouldEnableTray(options: MetaClawCommandOptions): boolean {
  return (
    process.platform === "win32" &&
    !options.prompt?.trim() &&
    !options.nonInteractive &&
    (options.tray === true || process.env.METACLAW_TRAY !== "0")
  );
}

export function resolveEngineConfig(options: MetaClawCommandOptions): MetaClawEngineConfig {
  const projectPath = options.project?.trim() || process.env.METACLAW_INSTALL_DIR || process.cwd();
  const overlayRequested =
    options.overlay === true ||
    process.env.METACLAW_OVERLAY === "1";
  const trayEnabled = shouldEnableTray(options);
  const overlayEnabled =
    overlayRequested || trayEnabled;
  const notifyIntervalMin = parsePositiveInt(
    options.notifyInterval ?? process.env.METACLAW_NOTIFY_INTERVAL_MIN,
    5,
  );
  return {
    projectPath,
    provider: resolveProvider(options.provider),
    model: options.model?.trim() || undefined,
    openAiApiKey: options.openaiApiKey?.trim() || process.env.OPENAI_API_KEY,
    anthropicApiKey: options.anthropicApiKey?.trim() || process.env.ANTHROPIC_API_KEY,
    flaskScriptPath: options.flaskApp?.trim() || undefined,
    flaskPort: resolveFlaskPort(options.flaskPort),
    flaskCondaEnv:
      options.flaskCondaEnv === undefined ? undefined : options.flaskCondaEnv.trim(),
    flaskPythonCommand: options.flaskPython?.trim() || undefined,
    overlayEnabled,
    overlayPort: parseTcpPort(
      options.overlayPort ?? process.env.METACLAW_OVERLAY_PORT,
      18765,
    ),
    notifyIntervalMs: notifyIntervalMin * 60 * 1000,
    autoOpenWebUi: process.env.METACLAW_AUTO_OPEN_WEB_UI !== "0",
  };
}

function resolveOverlayScriptPath(projectRoot: string): string | null {
  const overlayScript = path.join(projectRoot, "python", "overlay", "start_overlay.py");
  const fallbackScript = path.join(projectRoot, "..", "python", "overlay", "start_overlay.py");
  const installDirScript = process.env.METACLAW_INSTALL_DIR
    ? path.join(process.env.METACLAW_INSTALL_DIR, "python", "overlay", "start_overlay.py")
    : null;
  return fs.existsSync(overlayScript)
    ? overlayScript
    : fs.existsSync(fallbackScript)
    ? fallbackScript
    : installDirScript && fs.existsSync(installDirScript)
    ? installDirScript
    : null;
}

function resolveTrayScriptPath(projectRoot: string): string | null {
  const trayScript = path.join(projectRoot, "python", "overlay", "metaclaw_tray.ps1");
  const fallbackScript = path.join(projectRoot, "..", "python", "overlay", "metaclaw_tray.ps1");
  const installDirScript = process.env.METACLAW_INSTALL_DIR
    ? path.join(process.env.METACLAW_INSTALL_DIR, "python", "overlay", "metaclaw_tray.ps1")
    : null;
  return fs.existsSync(trayScript)
    ? trayScript
    : fs.existsSync(fallbackScript)
    ? fallbackScript
    : installDirScript && fs.existsSync(installDirScript)
    ? installDirScript
    : null;
}

function ensureLocalLogStream(projectRoot: string, fileName: string) {
  const logDir = path.join(projectRoot, ".metaclaw");
  try {
    fs.mkdirSync(logDir, { recursive: true });
  } catch {
    // ignore
  }
  return fs.createWriteStream(path.join(logDir, fileName), { flags: "a" });
}

function spawnOverlayProcess(
  projectRoot: string,
  environment: NodeJS.ProcessEnv,
  pythonRuntime: PythonRuntimeSelection,
): ChildProcess | null {
  const scriptPath = resolveOverlayScriptPath(projectRoot);

  if (!scriptPath) {
    return null;
  }

  const logStream = ensureLocalLogStream(projectRoot, "overlay.log");
  const launch = buildPythonLaunchArgs(
    scriptPath,
    pythonRuntime.condaEnv,
    pythonRuntime.pythonCommand,
  );

  const proc = spawn(launch.command, launch.args, {
    cwd: projectRoot,
    detached: false,
    stdio: ["ignore", "pipe", "pipe"],
    windowsHide: true,
    shell: false,
    env: buildPythonChildEnvironment(environment),
  });
  proc.stdout?.pipe(logStream);
  proc.stderr?.pipe(logStream);

  return proc;
}

function spawnTrayProcess(
  projectRoot: string,
  flaskPort: number,
  environment: NodeJS.ProcessEnv,
): ChildProcess | null {
  const trayScriptPath = resolveTrayScriptPath(projectRoot);
  if (!trayScriptPath) {
    return null;
  }

  const logStream = ensureLocalLogStream(projectRoot, "tray.log");
  const args = [
    "-NoProfile",
    "-ExecutionPolicy",
    "Bypass",
    "-File",
    trayScriptPath,
    "-WebUiUrl",
    `http://127.0.0.1:${flaskPort}`,
    "-ControlPort",
    environment.METACLAW_OVERLAY_PORT || "18765",
    "-ParentPid",
    String(process.pid),
    "-NodeExecutable",
    process.execPath,
  ];

  const proc = spawn("powershell", args, {
    cwd: projectRoot,
    detached: false,
    stdio: ["ignore", "pipe", "pipe"],
    windowsHide: true,
    shell: false,
    env: environment,
  });
  proc.stdout?.pipe(logStream);
  proc.stderr?.pipe(logStream);
  return proc;
}

function childHasExited(child: ChildProcess): boolean {
  return child.exitCode !== null || child.signalCode !== null;
}

function waitForChildExit(child: ChildProcess, timeoutMs: number): Promise<boolean> {
  if (childHasExited(child)) return Promise.resolve(true);
  return new Promise((resolve) => {
    let settled = false;
    const finish = (exited: boolean) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      child.off("exit", onExit);
      child.off("error", onError);
      resolve(exited);
    };
    const onExit = () => finish(true);
    const onError = () => finish(childHasExited(child) || child.pid === undefined);
    const timer = setTimeout(() => finish(childHasExited(child)), timeoutMs);
    timer.unref?.();
    child.once("exit", onExit);
    child.once("error", onError);
  });
}

async function terminateOwnedChild(child: ChildProcess | null): Promise<boolean> {
  if (!child || childHasExited(child)) return true;
  try {
    if (!child.killed && !child.kill()) return false;
  } catch {
    return false;
  }
  if (await waitForChildExit(child, 4_000)) return true;
  try {
    child.kill("SIGKILL");
  } catch {
    return false;
  }
  return waitForChildExit(child, 1_000);
}

function logLines(runtime: RuntimeEnv, lines: string[]): void {
  for (const line of lines) {
    runtime.log(line);
  }
}

async function runInteractiveConsole(
  engine: MetaClawEngine,
  runtime: RuntimeEnv,
): Promise<void> {
  runtime.log("MetaClaw interactive console. Type `help` for commands, `exit` to quit.");
  runtime.log("---");
  const rl = readline.createInterface({ input, output });
  try {
    while (true) {
      const command = (await rl.question("metaclaw> ")).trim();
      if (!command) continue;
      try {
        const result = await engine.executeInstruction(command, (line) => runtime.log(line));
        logLines(runtime, result.lines);
        if (result.exit) break;
      } catch (err) {
        runtime.error(`Error: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
  } finally {
    rl.close();
  }
}

async function runDesktopMode(runtime: RuntimeEnv): Promise<void> {
  runtime.log("MetaClaw desktop mode active. Use the web UI or tray icon to control the app.");
  await new Promise<void>((resolve) => {
    const onSignal = () => resolve();
    process.once("SIGINT", onSignal);
    process.once("SIGTERM", onSignal);
  });
}

export async function metaClawCommand(
  options: MetaClawCommandOptions,
  runtime: RuntimeEnv = defaultRuntime,
): Promise<void> {
  if ((options.queueAuditYaml !== undefined && options.queueAuditJson !== undefined) ||
      (options.executeQueuePlanYaml !== undefined && options.executeQueuePlanJson !== undefined)) {
    throw new Error("Use one YAML machine input; duplicate legacy and current options are ambiguous.");
  }
  const queueAudit = options.queueAuditYaml ?? options.queueAuditJson;
  const executeQueuePlan = options.executeQueuePlanYaml ?? options.executeQueuePlanJson;
  if (queueAudit !== undefined && executeQueuePlan !== undefined) {
    throw new Error("Choose one machine operation: queue audit or plan execution.");
  }
  const config = resolveEngineConfig(options);
  const specialMachineMode =
    queueAudit !== undefined || executeQueuePlan !== undefined;
  if (specialMachineMode) {
    config.overlayEnabled = false;
    config.autoOpenWebUi = false;
  }
  const interactiveAppLaunch = !options.prompt?.trim() && !specialMachineMode;
  const desktopMode = Boolean(options.desktopMode);
  const trayEnabled = shouldEnableTray(options);
  const overlayRequested =
    options.overlay === true ||
    process.env.METACLAW_OVERLAY === "1";
  const pythonRuntimeForUi = resolvePythonRuntime({
    condaEnv: config.flaskCondaEnv,
    pythonCommand: config.flaskPythonCommand,
  });
  let instanceLock: MetaClawAppInstanceLock | null = null;
  let lockReleased = false;

  const releaseInstanceLock = async (): Promise<void> => {
    if (!instanceLock || lockReleased) {
      return;
    }
    lockReleased = true;
    await instanceLock.release();
  };

  const releaseInstanceLockSync = (): void => {
    if (!instanceLock || lockReleased) {
      return;
    }
    lockReleased = true;
    instanceLock.releaseSync();
  };

  const handleProcessExit = () => {
    releaseInstanceLockSync();
  };

  if (interactiveAppLaunch) {
    try {
      instanceLock = await acquireMetaClawAppInstanceLock({
        runtimeDir: path.join(config.projectPath, ".metaclaw", "runtime"),
      });
      process.once("exit", handleProcessExit);
    } catch (err) {
      if (err instanceof MetaClawInstanceAlreadyRunningError) {
        runtime.log(`MetaClaw is already running (pid ${err.pid}). Reusing the existing instance.`);
        runtime.log(`Lock file: ${err.lockPath}`);
        return;
      }
      throw err;
    }
  }

  if (!specialMachineMode) {
    runtime.log(
      `[Startup] platform=${process.platform} trayEnabled=${String(trayEnabled)} ` +
      `trayOption=${String(options.tray)} trayEnv=${process.env.METACLAW_TRAY ?? "<unset>"} ` +
      `overlayRequested=${String(overlayRequested)} overlayOption=${String(options.overlay)} ` +
      `overlayEnv=${process.env.METACLAW_OVERLAY ?? "<unset>"}`,
    );
  }

  let engine: MetaClawEngine;
  let mobileBridgeRuntime: MetaClawMobileBridgeRuntime | null = null;
  try {
    engine = await MetaClawEngine.create(config);
  } catch (err) {
    await releaseInstanceLock();
    runtime.error(`MetaClaw startup error: ${err instanceof Error ? err.message : String(err)}`);
    runtime.exit(1);
    return;
  }

  // The Node process exclusively owns the overlay helper. Flask receives only
  // a constrained show/hide capability and never the shutdown capability.
  let overlayProc: ChildProcess | null = null;
  let trayProc: ChildProcess | null = null;
  let overlayStopRequested = false;
  let commandShutdownPromise: Promise<void> | null = null;
  let overlayHelperEnvironment = engine.getOverlayHelperEnvironment();
  const overlayFeatureAvailable = Boolean(
    overlayHelperEnvironment && resolveOverlayScriptPath(config.projectPath),
  );

  const overlayIsRunning = (): boolean =>
    overlayProc !== null && !childHasExited(overlayProc) && !overlayStopRequested;

  const startOwnedOverlay = () => {
    if (overlayProc && !childHasExited(overlayProc)) {
      return overlayStopRequested
        ? {
            success: false,
            running: false,
            available: overlayFeatureAvailable,
            error: "Floating window is still stopping; retry after its process exits.",
          }
        : { success: true, running: true, message: "Floating window is already visible." };
    }
    overlayProc = null;
    overlayStopRequested = false;
    if (!overlayHelperEnvironment || !overlayFeatureAvailable) {
      return {
        success: false,
        running: false,
        available: false,
        error: "Overlay control server or helper script is unavailable.",
      };
    }
    let spawned: ChildProcess | null;
    try {
      spawned = spawnOverlayProcess(
        config.projectPath,
        overlayHelperEnvironment,
        pythonRuntimeForUi,
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      runtime.error(`[Overlay] Helper process could not be spawned: ${message}`);
      return { success: false, running: false, available: true, error: message };
    }
    if (!spawned) {
      return { success: false, running: false, available: false, error: "Overlay helper script was not found." };
    }
    overlayProc = spawned;
    spawned.on("error", (err) => {
      runtime.error(`[Overlay] Helper process failed: ${err.message}`);
      // ChildProcess can also emit "error" for a failed kill or IPC action.
      // Retain ownership unless this was a true spawn failure (no PID) or the
      // process is already known to have exited.
      if (
        overlayProc === spawned &&
        (spawned.pid === undefined || childHasExited(spawned))
      ) {
        overlayProc = null;
        overlayStopRequested = false;
      }
    });
    spawned.once("exit", () => {
      if (overlayProc === spawned) {
        overlayProc = null;
        overlayStopRequested = false;
      }
    });
    runtime.log(`[Overlay] Started (pid ${spawned.pid}). Log: .metaclaw/overlay.log`);
    return { success: true, running: true, available: true, message: "Floating window shown." };
  };

  const stopOwnedOverlay = () => {
    if (!overlayProc || childHasExited(overlayProc)) {
      overlayProc = null;
      overlayStopRequested = false;
      return { success: true, running: false, available: overlayFeatureAvailable, message: "Floating window was not running." };
    }
    if (overlayStopRequested) {
      return { success: true, running: false, available: overlayFeatureAvailable, message: "Floating window is stopping." };
    }
    const owned = overlayProc;
    overlayStopRequested = true;
    try {
      if (!owned.kill()) {
        if (overlayProc === owned) overlayStopRequested = false;
        return {
          success: false,
          running: true,
          available: overlayFeatureAvailable,
          error: "The owned overlay process refused its termination signal.",
        };
      }
      return { success: true, running: false, available: overlayFeatureAvailable, message: "Floating window hidden." };
    } catch (err) {
      if (overlayProc === owned) overlayStopRequested = false;
      return {
        success: false,
        running: true,
        available: overlayFeatureAvailable,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  };

  engine.onOverlayWindowCommand((action) => {
    if (action === "status") {
      return {
        success: true,
        running: overlayIsRunning(),
        available: overlayFeatureAvailable,
      };
    }
    if (action === "show") return startOwnedOverlay();
    if (action === "hide") return stopOwnedOverlay();
    return overlayIsRunning() ? stopOwnedOverlay() : startOwnedOverlay();
  });

  engine.onOverlayShutdownCommand(() => {
    // Let the overlay HTTP response flush before terminating the requesting
    // helper. Process exit is permitted only after the command-layer owner
    // has reaped both helpers and released its instance lock.
    setImmediate(() => {
      void shutdownEngine()
        .then(() => process.exit(0))
        .catch((err) => {
          runtime.error(
            `[Shutdown] Refusing process exit because owned helper cleanup failed: ${
              err instanceof Error ? err.message : String(err)
            }`,
          );
        });
    });
  });

  if (!options.prompt?.trim() && !specialMachineMode) {
    await engine.warmStartUi((line) => runtime.log(line));
    // warmStartUi may move Flask away from an occupied requested port. Build
    // helper capabilities after that decision so the Tk helper never probes a
    // stale URL or port.
    overlayHelperEnvironment = engine.getOverlayHelperEnvironment();
    const mobileBridgeConfig = resolveMobileBridgeRuntimeConfigFromEnv(
      config.projectPath,
      engine.webUiUrl,
    );
    if (mobileBridgeConfig.enabled) {
      mobileBridgeRuntime = new MetaClawMobileBridgeRuntime(mobileBridgeConfig, engine, {
        log: (line) => runtime.log(line),
      });
      await mobileBridgeRuntime.start();
    }
  }

  // Spawn the trusted tray and optionally show the process-owned overlay.
  if (!specialMachineMode && (trayEnabled || overlayRequested) && !overlayHelperEnvironment) {
    runtime.error(
      `[Overlay] Control server unavailable; helper launch suppressed: ${engine.getOverlayStartupFailure() || "startup failed"}`,
    );
  } else if (!specialMachineMode && trayEnabled && overlayHelperEnvironment) {
    const projectRoot = config.projectPath;
    try {
      trayProc = spawnTrayProcess(
        projectRoot,
        engine.webUiPort,
        overlayHelperEnvironment,
      );
    } catch (err) {
      trayProc = null;
      runtime.error(
        `[Tray] Helper process could not be spawned: ${
          err instanceof Error ? err.message : String(err)
        }`,
      );
    }
    if (trayProc) {
      const spawnedTray = trayProc;
      spawnedTray.on("error", (err) => {
        runtime.error(`[Tray] Helper process failed: ${err.message}`);
        if (
          trayProc === spawnedTray &&
          (spawnedTray.pid === undefined || childHasExited(spawnedTray))
        ) {
          trayProc = null;
        }
      });
      spawnedTray.once("exit", () => {
        if (trayProc === spawnedTray) trayProc = null;
      });
      runtime.log(`[Tray] Started (pid ${spawnedTray.pid}). Log: .metaclaw/tray.log`);
    } else {
      runtime.log("[Tray] python/overlay/metaclaw_tray.ps1 not found — system tray skipped.");
    }
  }

  if (!specialMachineMode && overlayRequested && overlayHelperEnvironment) {
    const result = startOwnedOverlay();
    if (!result.success) runtime.error(`[Overlay] ${result.error || "helper launch failed"}`);
  }

  function shutdownEngine(): Promise<void> {
    if (commandShutdownPromise) return commandShutdownPromise;
    commandShutdownPromise = (async () => {
      const ownedOverlay = overlayProc;
      const ownedTray = trayProc;
      overlayStopRequested = ownedOverlay !== null && !childHasExited(ownedOverlay);
      const [overlayStopped, trayStopped] = await Promise.all([
        terminateOwnedChild(ownedOverlay),
        terminateOwnedChild(ownedTray),
      ]);
      if (overlayStopped && overlayProc === ownedOverlay) {
        overlayProc = null;
        overlayStopRequested = false;
      }
      if (trayStopped && trayProc === ownedTray) trayProc = null;

      if (mobileBridgeRuntime) {
        try {
          await mobileBridgeRuntime.stop();
        } catch (err) {
          runtime.error(
            `[Shutdown] Mobile bridge cleanup failed: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
        mobileBridgeRuntime = null;
      }
      let engineStopped = true;
      try {
        await engine.shutdown();
      } catch (err) {
        engineStopped = false;
        runtime.error(
          `[Shutdown] Engine cleanup failed: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
      await releaseInstanceLock();

      if (!overlayStopped || !trayStopped || !engineStopped) {
        throw new Error(
          `owned cleanup was not verified (overlay=${String(overlayStopped)}, ` +
            `tray=${String(trayStopped)}, engine=${String(engineStopped)})`,
        );
      }
    })();
    return commandShutdownPromise;
  }

  if (queueAudit !== undefined) {
    try {
      const payload = loads(queueAudit, { maxBytes: 1024 * 1024 }) as {
        input?: string;
        context?: import("../metaclaw/llm-provider.js").MetaClawQueueAuditContext;
      };
      if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
        throw new Error("Queue audit input must be a YAML mapping.");
      }
      const result = await engine.auditQueuedInstruction(
        String(payload.input ?? ""),
        payload.context ?? { queued_requests: [], running_request: null },
        (line) => runtime.error(line),
      );
      await shutdownEngine();
      process.stdout.write(dumps(result, { maxBytes: 1024 * 1024 }));
      return;
    } catch (err) {
      await shutdownEngine();
      throw err;
    }
  }

  if (executeQueuePlan !== undefined) {
    try {
      const payload = loads(executeQueuePlan, { maxBytes: 1024 * 1024 }) as Parameters<
        MetaClawEngine["executeQueuedPlan"]
      >[0];
      const result = await engine.executeQueuedPlan(payload, (line) => runtime.log(line));
      logLines(runtime, result.lines);
      await shutdownEngine();
      if (!result.ok) runtime.exit(1);
      return;
    } catch (err) {
      await shutdownEngine();
      throw err;
    }
  }

  if (options.prompt?.trim()) {
    const result = await engine.executeInstruction(options.prompt.trim(), (line) =>
      runtime.log(line),
    );
    logLines(runtime, result.lines);
    await shutdownEngine();
    if (!result.ok) runtime.exit(1);
    return;
  }

  if (options.nonInteractive) {
    runtime.error("Error: --non-interactive requires --prompt.");
    await shutdownEngine();
    runtime.exit(1);
    return;
  }

  try {
    if (desktopMode) {
      await runDesktopMode(runtime);
    } else {
      await runInteractiveConsole(engine, runtime);
    }
  } finally {
    await shutdownEngine();
  }
}
