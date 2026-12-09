import fs from "node:fs";
import path from "node:path";
import {
  MetaClawMobileFirebaseBridge,
  type DesktopComputerState,
  type FirebaseAuthSession,
  type MobileCommandExecutionResult,
  type MobileQueuedCommand,
} from "./mobile-firebase-bridge.js";
import type { MetaClawExecutionResult, MetaClawLogFn } from "./engine.js";

export type MetaClawMobileBridgeRuntimeConfig = {
  enabled: boolean;
  projectId: string;
  apiKey?: string;
  email?: string;
  password?: string;
  projectRoot: string;
  localUrl?: string;
  displayName?: string;
  pairingCode?: string;
  configFilePath?: string;
  pairingCodeFilePath?: string;
  statusFilePath?: string;
  pollIntervalMs: number;
  heartbeatIntervalMs: number;
};

export type MetaClawMobileBridgeStatus = {
  enabled: boolean;
  running: boolean;
  authenticated: boolean;
  computerId?: string;
  lastError?: string;
  lastCommandId?: string;
  lastHeartbeatAt?: string;
  lastPollAt?: string;
  lastPairingCodeAt?: string;
  lastPairingCodeStatus?: "accepted" | "failed";
  lastPairingCodeSource?: "env" | "file";
  configFilePath?: string;
  statusFilePath?: string;
  pairingCodeFilePath?: string;
};

export type MetaClawMobileBridgeEngine = {
  executeInstruction(input: string, logger?: MetaClawLogFn): Promise<MetaClawExecutionResult>;
};

export type MobileBridgeClient = {
  readonly computerId: string;
  signInWithEmailPassword(email: string, password: string): Promise<FirebaseAuthSession>;
  registerComputer(session: FirebaseAuthSession, state?: DesktopComputerState): Promise<string>;
  heartbeatComputer(session: FirebaseAuthSession, state?: DesktopComputerState): Promise<string>;
  acceptPairingCode(
    session: FirebaseAuthSession,
    pairingCode: string,
    state?: DesktopComputerState,
  ): Promise<unknown>;
  processQueuedCommandsOnce(
    session: FirebaseAuthSession,
    execute: (command: MobileQueuedCommand) => Promise<MobileCommandExecutionResult>,
    computerId?: string,
  ): Promise<MobileQueuedCommand[]>;
};

export type MetaClawMobileBridgeRuntimeDeps = {
  bridge?: MobileBridgeClient;
  log?: MetaClawLogFn;
  setInterval?: typeof globalThis.setInterval;
  clearInterval?: typeof globalThis.clearInterval;
  now?: () => Date;
};

const DEFAULT_POLL_INTERVAL_MS = 5_000;
const DEFAULT_HEARTBEAT_INTERVAL_MS = 30_000;
const PAIRING_CODE_PENDING_SUFFIX = ".pending";

type PairingCodeCandidate = {
  code: string;
  source: "env" | "file";
  candidateId: string;
  claimedFilePath?: string;
};

function hasErrnoCode(error: unknown, code: string): boolean {
  return typeof error === "object" && error !== null && "code" in error && error.code === code;
}

function parsePositiveInt(value: string | undefined, fallback: number): number {
  const parsed = Number.parseInt(value ?? "", 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function envFlag(value: string | undefined): boolean {
  return value === "1" || value?.toLowerCase() === "true";
}

function parseEnvFile(content: string): Record<string, string> {
  const values: Record<string, string> = {};
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const separator = line.indexOf("=");
    if (separator <= 0) continue;
    const key = line.slice(0, separator).trim();
    let value = line.slice(separator + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    values[key] = value;
  }
  return values;
}

function readLocalMobileBridgeEnv(projectRoot: string): {
  path: string;
  values: Record<string, string>;
} {
  const configPath =
    process.env.METACLAW_MOBILE_CONFIG_FILE?.trim() ||
    defaultMobileBridgeConfigFilePath(projectRoot);
  try {
    return {
      path: configPath,
      values: parseEnvFile(fs.readFileSync(configPath, "utf8")),
    };
  } catch {
    return { path: configPath, values: {} };
  }
}

function configValue(
  localEnv: Record<string, string>,
  ...names: string[]
): string | undefined {
  for (const name of names) {
    const envValue = process.env[name]?.trim();
    if (envValue) return envValue;
    const fileValue = localEnv[name]?.trim();
    if (fileValue) return fileValue;
  }
  return undefined;
}

function truncateSummary(lines: string[], maxChars = 1800): string {
  const joined = lines.join("\n").trim();
  if (joined.length <= maxChars) return joined;
  return `${joined.slice(0, maxChars - 24).trimEnd()}\n...[truncated]`;
}

export function defaultMobileBridgeStatusFilePath(projectRoot: string): string {
  return path.join(projectRoot, ".metaclaw", "mobile-bridge-status.json");
}

export function defaultMobileBridgeConfigFilePath(projectRoot: string): string {
  return path.join(projectRoot, ".metaclaw", "mobile-bridge.env");
}

export function defaultMobilePairingCodeFilePath(projectRoot: string): string {
  return path.join(projectRoot, ".metaclaw", "mobile-pairing-code.txt");
}

export function resolveMobileBridgeRuntimeConfigFromEnv(
  projectRoot: string,
  localUrl?: string,
): MetaClawMobileBridgeRuntimeConfig {
  const localEnv = readLocalMobileBridgeEnv(projectRoot);
  const enabled = envFlag(configValue(localEnv.values, "METACLAW_MOBILE_BRIDGE")) ||
    envFlag(configValue(localEnv.values, "METACLAW_MOBILE_FIREBASE_ENABLED"));
  return {
    enabled,
    projectId:
      configValue(localEnv.values, "METACLAW_FIREBASE_PROJECT_ID", "FIREBASE_PROJECT_ID") || "",
    apiKey:
      configValue(localEnv.values, "METACLAW_FIREBASE_API_KEY", "FIREBASE_API_KEY"),
    email:
      configValue(localEnv.values, "METACLAW_FIREBASE_EMAIL", "METACLAW_MOBILE_EMAIL"),
    password:
      configValue(localEnv.values, "METACLAW_FIREBASE_PASSWORD", "METACLAW_MOBILE_PASSWORD"),
    projectRoot,
    localUrl,
    displayName:
      configValue(localEnv.values, "METACLAW_MOBILE_COMPUTER_NAME", "COMPUTERNAME") ||
      "MetaClaw desktop",
    pairingCode: configValue(localEnv.values, "METACLAW_MOBILE_PAIRING_CODE"),
    configFilePath: localEnv.path,
    pairingCodeFilePath:
      configValue(localEnv.values, "METACLAW_MOBILE_PAIRING_CODE_FILE") ||
      defaultMobilePairingCodeFilePath(projectRoot),
    statusFilePath:
      configValue(localEnv.values, "METACLAW_MOBILE_STATUS_FILE") ||
      defaultMobileBridgeStatusFilePath(projectRoot),
    pollIntervalMs: parsePositiveInt(
      configValue(localEnv.values, "METACLAW_MOBILE_POLL_INTERVAL_MS"),
      DEFAULT_POLL_INTERVAL_MS,
    ),
    heartbeatIntervalMs: parsePositiveInt(
      configValue(localEnv.values, "METACLAW_MOBILE_HEARTBEAT_INTERVAL_MS"),
      DEFAULT_HEARTBEAT_INTERVAL_MS,
    ),
  };
}

export class MetaClawMobileBridgeRuntime {
  private readonly config: MetaClawMobileBridgeRuntimeConfig;
  private readonly engine: MetaClawMobileBridgeEngine;
  private bridge: MobileBridgeClient | null;
  private readonly log?: MetaClawLogFn;
  private readonly setTimer: typeof globalThis.setInterval;
  private readonly clearTimer: typeof globalThis.clearInterval;
  private readonly now: () => Date;
  private readonly statusFilePath: string;
  private readonly pairingCodeFilePath: string;
  private readonly pendingPairingCodeFilePath: string;
  private session: FirebaseAuthSession | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private pollTimer: ReturnType<typeof setInterval> | null = null;
  private pollInFlight = false;
  private heartbeatInFlight = false;
  private lastAcceptedPairingCandidateId: string | null = null;
  private status: MetaClawMobileBridgeStatus;

  constructor(
    config: MetaClawMobileBridgeRuntimeConfig,
    engine: MetaClawMobileBridgeEngine,
    deps: MetaClawMobileBridgeRuntimeDeps = {},
  ) {
    this.config = config;
    this.engine = engine;
    // Keep disabled mode dependency-free. A Firebase client is created only
    // after start() has validated every required deployment setting.
    this.bridge = deps.bridge ?? null;
    this.log = deps.log;
    this.setTimer = deps.setInterval ?? globalThis.setInterval;
    this.clearTimer = deps.clearInterval ?? globalThis.clearInterval;
    this.now = deps.now ?? (() => new Date());
    this.statusFilePath =
      config.statusFilePath ?? defaultMobileBridgeStatusFilePath(config.projectRoot);
    this.pairingCodeFilePath =
      config.pairingCodeFilePath ?? defaultMobilePairingCodeFilePath(config.projectRoot);
    this.pendingPairingCodeFilePath = `${this.pairingCodeFilePath}${PAIRING_CODE_PENDING_SUFFIX}`;
    this.status = {
      enabled: config.enabled,
      running: false,
      authenticated: false,
      computerId: this.bridge?.computerId,
      configFilePath: config.configFilePath,
      statusFilePath: this.statusFilePath,
      pairingCodeFilePath: this.pairingCodeFilePath,
    };
    this.writeStatusSnapshot();
  }

  get currentStatus(): MetaClawMobileBridgeStatus {
    return { ...this.status };
  }

  async start(): Promise<MetaClawMobileBridgeStatus> {
    if (!this.config.enabled) {
      this.log?.("[Mobile] Firebase bridge disabled. Set METACLAW_MOBILE_BRIDGE=1 to enable.");
      this.writeStatusSnapshot();
      return this.currentStatus;
    }
    const { projectId, apiKey, email, password } = this.config;
    const missingSettings = [
      !projectId && "METACLAW_FIREBASE_PROJECT_ID",
      !apiKey && "METACLAW_FIREBASE_API_KEY",
      !email && "METACLAW_FIREBASE_EMAIL",
      !password && "METACLAW_FIREBASE_PASSWORD",
    ].filter((setting): setting is string => Boolean(setting));
    if (!projectId || !apiKey || !email || !password) {
      this.status.lastError =
        `Missing required Firebase bridge setting${missingSettings.length === 1 ? "" : "s"}: ${missingSettings.join(", ")}.`;
      this.log?.(`[Mobile] Firebase bridge not started: ${this.status.lastError}`);
      this.writeStatusSnapshot();
      return this.currentStatus;
    }

    try {
      const bridge = this.ensureBridge();
      this.session = await bridge.signInWithEmailPassword(
        email,
        password,
      );
      this.status.authenticated = true;
      this.status.running = true;
      this.status.lastError = undefined;
      this.status.computerId = bridge.computerId;
      await bridge.registerComputer(this.session, this.buildComputerState("online"));
      this.log?.(`[Mobile] Firebase bridge registered computer ${bridge.computerId}.`);

      await this.acceptPendingPairingCode();

      await this.heartbeatOnce();
      await this.pollOnce();
      this.heartbeatTimer = this.setTimer(
        () => void this.heartbeatOnce(),
        this.config.heartbeatIntervalMs,
      );
      this.pollTimer = this.setTimer(
        () => void this.pollOnce(),
        this.config.pollIntervalMs,
      );
    } catch (error) {
      this.status.running = false;
      this.status.lastError = error instanceof Error ? error.message : String(error);
      this.log?.(`[Mobile] Firebase bridge startup failed: ${this.status.lastError}`);
    }
    this.writeStatusSnapshot();
    return this.currentStatus;
  }

  async stop(): Promise<void> {
    if (this.heartbeatTimer) {
      this.clearTimer(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    if (this.pollTimer) {
      this.clearTimer(this.pollTimer);
      this.pollTimer = null;
    }
    if (this.session && this.status.authenticated) {
      try {
        await this.ensureBridge().heartbeatComputer(
          this.session,
          this.buildComputerState("offline"),
        );
      } catch (error) {
        this.log?.(
          `[Mobile] Failed to publish offline bridge status: ${
            error instanceof Error ? error.message : String(error)
          }`,
        );
      }
    }
    this.status.running = false;
    this.writeStatusSnapshot();
  }

  async heartbeatOnce(): Promise<void> {
    if (!this.session || this.heartbeatInFlight) return;
    this.heartbeatInFlight = true;
    try {
      await this.acceptPendingPairingCode();
      await this.ensureBridge().heartbeatComputer(
        this.session,
        this.buildComputerState("online"),
      );
      this.status.lastHeartbeatAt = this.now().toISOString();
      if (this.status.lastPairingCodeStatus !== "failed") {
        this.status.lastError = undefined;
      }
    } catch (error) {
      this.status.lastError = error instanceof Error ? error.message : String(error);
      this.log?.(`[Mobile] Heartbeat failed: ${this.status.lastError}`);
    } finally {
      this.heartbeatInFlight = false;
      this.writeStatusSnapshot();
    }
  }

  async pollOnce(): Promise<void> {
    if (!this.session || this.pollInFlight) return;
    this.pollInFlight = true;
    try {
      const bridge = this.ensureBridge();
      const processed = await bridge.processQueuedCommandsOnce(
        this.session,
        (command) => this.executeMobileCommand(command),
        bridge.computerId,
      );
      this.status.lastPollAt = this.now().toISOString();
      if (processed.length > 0) {
        this.status.lastCommandId = processed[processed.length - 1]?.commandId;
      }
      if (this.status.lastPairingCodeStatus !== "failed") {
        this.status.lastError = undefined;
      }
    } catch (error) {
      this.status.lastError = error instanceof Error ? error.message : String(error);
      this.log?.(`[Mobile] Command polling failed: ${this.status.lastError}`);
    } finally {
      this.pollInFlight = false;
      this.writeStatusSnapshot();
    }
  }

  private readPairingCodeCandidate(): PairingCodeCandidate | null {
    const envCode = this.config.pairingCode?.trim();
    if (envCode) {
      return { code: envCode, source: "env", candidateId: `env:${envCode}` };
    }

    try {
      // Claim the active file before the asynchronous Firebase request. A new
      // Web UI submission can then be published safely without being deleted
      // when this specific candidate is consumed.
      if (fs.existsSync(this.pairingCodeFilePath)) {
        if (fs.existsSync(this.pendingPairingCodeFilePath)) {
          fs.unlinkSync(this.pendingPairingCodeFilePath);
        }
        fs.renameSync(this.pairingCodeFilePath, this.pendingPairingCodeFilePath);
        fs.chmodSync(this.pendingPairingCodeFilePath, 0o600);
      }

      const descriptor = fs.openSync(this.pendingPairingCodeFilePath, "r");
      try {
        const fileCode = fs.readFileSync(descriptor, "utf8").trim();
        const identity = fs.fstatSync(descriptor, { bigint: true });
        if (fileCode) {
          return {
            code: fileCode,
            source: "file",
            candidateId: [
              "file",
              identity.dev,
              identity.ino,
              identity.size,
              identity.mtimeNs,
              identity.ctimeNs,
            ].join(":"),
            claimedFilePath: this.pendingPairingCodeFilePath,
          };
        }
      } finally {
        fs.closeSync(descriptor);
      }
    } catch (error) {
      if (!hasErrnoCode(error, "ENOENT")) throw error;
      // Missing pairing-code files are normal until the Web UI writes one.
    }
    return null;
  }

  private removeConsumedPairingCode(candidate: PairingCodeCandidate): void {
    if (!candidate.claimedFilePath) return;
    try {
      fs.unlinkSync(candidate.claimedFilePath);
    } catch (error) {
      if (!hasErrnoCode(error, "ENOENT")) throw error;
    }
  }

  private async acceptPendingPairingCode(): Promise<void> {
    if (!this.session) return;
    let candidate: PairingCodeCandidate | null = null;
    let pairingAccepted = false;

    try {
      candidate = this.readPairingCodeCandidate();
      if (!candidate) return;

      if (candidate.candidateId === this.lastAcceptedPairingCandidateId) {
        this.removeConsumedPairingCode(candidate);
        this.lastAcceptedPairingCandidateId = null;
        this.status.lastPairingCodeStatus = "accepted";
        this.status.lastPairingCodeSource = candidate.source;
        this.status.lastError = undefined;
        return;
      }
      if (!/^\d{6}$/.test(candidate.code)) {
        throw new Error("The mobile pairing-code candidate must contain exactly 6 digits.");
      }

      await this.ensureBridge().acceptPairingCode(
        this.session,
        candidate.code,
        this.buildComputerState("online"),
      );
      pairingAccepted = true;
      this.lastAcceptedPairingCandidateId = candidate.candidateId;
      this.status.lastPairingCodeAt = this.now().toISOString();
      this.status.lastPairingCodeStatus = "accepted";
      this.status.lastPairingCodeSource = candidate.source;
      this.status.lastError = undefined;
      this.removeConsumedPairingCode(candidate);
      if (candidate.source === "file") {
        this.lastAcceptedPairingCandidateId = null;
      }
      this.log?.(`[Mobile] Accepted mobile pairing code from ${candidate.source}.`);
    } catch (error) {
      this.status.lastPairingCodeAt = this.now().toISOString();
      this.status.lastPairingCodeStatus = pairingAccepted ? "accepted" : "failed";
      if (candidate) this.status.lastPairingCodeSource = candidate.source;
      this.status.lastError = error instanceof Error ? error.message : String(error);
      this.log?.(
        pairingAccepted
          ? `[Mobile] Pairing code was accepted, but local cleanup failed: ${this.status.lastError}`
          : `[Mobile] Pairing code from ${candidate?.source ?? "file"} failed: ${this.status.lastError}`,
      );
    }
  }

  private writeStatusSnapshot(): void {
    const payload = {
      ...this.currentStatus,
      updatedAt: this.now().toISOString(),
      projectId: this.config.projectId || null,
      localUrl: this.config.localUrl ?? null,
      displayName: this.config.displayName ?? null,
      pollIntervalMs: this.config.pollIntervalMs,
      heartbeatIntervalMs: this.config.heartbeatIntervalMs,
    };
    try {
      fs.mkdirSync(path.dirname(this.statusFilePath), { recursive: true });
      fs.writeFileSync(this.statusFilePath, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
    } catch (error) {
      this.log?.(
        `[Mobile] Failed to write bridge status snapshot: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    }
  }

  private ensureBridge(): MobileBridgeClient {
    if (this.bridge) return this.bridge;
    this.bridge = new MetaClawMobileFirebaseBridge({
      projectId: this.config.projectId,
      apiKey: this.config.apiKey,
      projectRoot: this.config.projectRoot,
      computerIdPath: path.join(this.config.projectRoot, ".metaclaw", "mobile-computer-id.json"),
    });
    return this.bridge;
  }

  private buildComputerState(status: "online" | "offline"): DesktopComputerState {
    return {
      displayName: this.config.displayName,
      status,
      localUrl: this.config.localUrl,
      currentOp: this.pollInFlight ? "processing_mobile_command" : "idle",
      backendState: "metaclaw_desktop_runtime",
      activeWorkflow: {
        phase: this.pollInFlight ? "mobile_command_execution" : "idle",
        source: "firebase_mobile_bridge",
      },
      agents: {
        mobileBridge: this.status.running ? "running" : "stopped",
      },
      metrics: {
        pollIntervalMs: this.config.pollIntervalMs,
        heartbeatIntervalMs: this.config.heartbeatIntervalMs,
      },
    };
  }

  private async executeMobileCommand(
    command: MobileQueuedCommand,
  ): Promise<MobileCommandExecutionResult> {
    const logs: string[] = [];
    this.log?.(`[Mobile] Executing ${command.commandId}: ${command.command}`);
    const result = await this.engine.executeInstruction(command.command, (line) => {
      logs.push(line);
      this.log?.(`[Mobile:${command.commandId}] ${line}`);
    });
    return {
      status: result.exit ? "completed" : "completed",
      resultSummary: truncateSummary(result.lines),
      resultPaths: {},
      logs,
      warnings: result.exit ? ["Command requested MetaClaw exit from mobile queue."] : [],
      workflowTrace: [
        "desktop_bridge_received_command",
        "local_metaclaw_executeInstruction",
        "desktop_bridge_result_written",
      ],
    };
  }
}
