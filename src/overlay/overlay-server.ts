/**
 * overlay-server.ts
 * -----------------
 * Lightweight HTTP server (port 18765) that bridges the Python Tkinter overlay
 * window with the MetaClaw TypeScript engine.
 *
 * Routes:
 *   GET  /overlay/state   → returns OverlayState as YAML
 *   POST /overlay/command → receives OverlayCommand, invokes registered handler
 */

import http from "node:http";
import { loads } from "../utils/yaml-codec.mjs";
import { acceptsYaml, yamlBody, YAML_CONTENT_TYPE, YAML_MEDIA_TYPE } from "../utils/yaml-http.js";
import { randomBytes, timingSafeEqual } from "node:crypto";
import type { IncomingMessage, ServerResponse } from "node:http";

// ─────────────────────────────────────────────────────────────────────────────
// Exported types
// ─────────────────────────────────────────────────────────────────────────────

export type OverlayCommand = {
  cmd: "pause" | "resume" | "exit" | "shutdown";
  notifyInterval?: number; // ms
};

export type OverlayWindowAction = "show" | "hide" | "toggle" | "status";

export type OverlayWindowResult = {
  success: boolean;
  running: boolean;
  available?: boolean;
  message?: string;
  error?: string;
};

export type OverlayMessage = {
  time: string; // ISO or HH:MM:SS string
  text: string;
};

export type AgentOverlayInfo = {
  name: string;       // "CEM Professor", "Reviewer", etc.
  state: string;      // "idle", "running", "done", "error"
  lastAction?: string;
};

export type WorkflowOverlayInfo = {
  taskId: string;
  objective: string;
  phase: string;      // "paper_parsing", "simulation", "review", "documentation"
  iteration: number;
  maxIterations: number;
  score?: number;
  recommendation?: string;
};

export type OverlayBackendState = "starting" | "online" | "offline";

export type OverlayState = {
  status: string;
  paused: boolean;
  messages: OverlayMessage[];
  currentOp: string;
  version: string;
  backendState: OverlayBackendState;
  // Structured agent data
  agents?: AgentOverlayInfo[];
  activeWorkflow?: WorkflowOverlayInfo;
};

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

const PORT = 18765;
const MAX_MESSAGES = 50;
const VERSION = "0.1";
const MAX_REQUEST_BODY_BYTES = 8 * 1024;
const OVERLAY_TOKEN_ENV = "METACLAW_OVERLAY_TOKEN";
const OVERLAY_TOKEN_HEADER = "x-metaclaw-overlay-token";
const OVERLAY_WINDOW_TOKEN_ENV = "METACLAW_OVERLAY_WINDOW_TOKEN";
const OVERLAY_WINDOW_TOKEN_HEADER = "x-metaclaw-overlay-window-token";

// Default interval matching the "5 min" overlay dropdown option
const DEFAULT_NOTIFY_INTERVAL_MS = 5 * 60 * 1000;

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

function nowHHMMSS(): string {
  const d = new Date();
  return [
    d.getHours().toString().padStart(2, "0"),
    d.getMinutes().toString().padStart(2, "0"),
    d.getSeconds().toString().padStart(2, "0"),
  ].join(":");
}

function readBody(req: IncomingMessage): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    let rejected = false;
    req.on("data", (chunk: Buffer) => {
      if (rejected) return;
      totalBytes += chunk.length;
      if (totalBytes > MAX_REQUEST_BODY_BYTES) {
        rejected = true;
        reject(new Error("request_body_too_large"));
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      if (!rejected) resolve(Buffer.concat(chunks));
    });
    req.on("error", reject);
  });
}

export function isLoopbackHostHeader(hostHeader: string | undefined): boolean {
  if (!hostHeader) return false;
  const normalized = hostHeader.trim().toLowerCase();
  return /^(localhost|127\.0\.0\.1)(:\d{1,5})?$/.test(normalized) ||
    /^\[::1\](:\d{1,5})?$/.test(normalized);
}

export function isAllowedOverlayOrigin(origin: string | undefined): boolean {
  if (!origin) return true; // Native urllib/PowerShell clients do not set Origin.
  try {
    const parsed = new URL(origin);
    return parsed.protocol === "http:" &&
      ["localhost", "127.0.0.1", "[::1]", "::1"].includes(parsed.hostname.toLowerCase());
  } catch {
    return false;
  }
}

export function isValidOverlayCapabilityToken(
  expected: string,
  supplied: string | string[] | undefined,
): boolean {
  if (typeof supplied !== "string") return false;
  const expectedBytes = Buffer.from(expected, "utf8");
  const suppliedBytes = Buffer.from(supplied, "utf8");
  if (expectedBytes.length < 32 || expectedBytes.length > 512) return false;
  if (suppliedBytes.length !== expectedBytes.length) return false;
  return timingSafeEqual(expectedBytes, suppliedBytes);
}

function deleteEnvironmentKeyCaseInsensitive(
  environment: NodeJS.ProcessEnv,
  name: string,
): void {
  const normalized = name.toUpperCase();
  for (const key of Object.keys(environment)) {
    if (key.toUpperCase() === normalized) delete environment[key];
  }
}

function sendYaml(res: ServerResponse, statusCode: number, data: unknown): void {
  const body = yamlBody(data);
  res.writeHead(statusCode, {
    "Content-Type": YAML_CONTENT_TYPE,
    "Content-Length": Buffer.byteLength(body),
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
  });
  res.end(body);
}

function sendError(res: ServerResponse, statusCode: number, message: string): void {
  sendYaml(res, statusCode, { error: message });
}

// ─────────────────────────────────────────────────────────────────────────────
// OverlayServer
// ─────────────────────────────────────────────────────────────────────────────

export class OverlayServer {
  private readonly port: number;
  private readonly capabilityToken: string;
  private readonly windowControlToken: string;
  private server: http.Server | null = null;
  private startPromise: Promise<void> | null = null;
  private stopPromise: Promise<void> | null = null;

  // Mutable state
  private state: OverlayState = {
    status: "running",
    paused: false,
    messages: [],
    currentOp: "",
    version: VERSION,
    backendState: "starting",
  };

  private notifyIntervalMs: number = DEFAULT_NOTIFY_INTERVAL_MS;
  private commandHandlers: Array<(cmd: OverlayCommand) => void> = [];
  private windowCommandHandler: ((action: OverlayWindowAction) => OverlayWindowResult) | null = null;

  constructor(
    port: number = PORT,
    capabilityToken: string = randomBytes(32).toString("base64url"),
    windowControlToken: string = randomBytes(32).toString("base64url"),
  ) {
    if (!Number.isInteger(port) || port < 0 || port > 65_535) {
      throw new Error("Overlay control port must be an integer between 0 and 65535.");
    }
    const tokenLength = Buffer.byteLength(capabilityToken, "utf8");
    const windowTokenLength = Buffer.byteLength(windowControlToken, "utf8");
    if (tokenLength < 32 || tokenLength > 512 || windowTokenLength < 32 || windowTokenLength > 512) {
      throw new Error(`${OVERLAY_TOKEN_ENV} must contain 32 to 512 UTF-8 bytes.`);
    }
    this.port = port;
    this.capabilityToken = capabilityToken;
    this.windowControlToken = windowControlToken;
  }

  /**
   * Build the environment for the process-owned tray/overlay helper only.
   * The capability is never written to `process.env`, so Flask, solvers, and
   * unrelated child processes cannot inherit shutdown authority.
   */
  buildHelperEnvironment(
    baseEnvironment: NodeJS.ProcessEnv = process.env,
  ): NodeJS.ProcessEnv {
    const environment = { ...baseEnvironment };
    deleteEnvironmentKeyCaseInsensitive(environment, OVERLAY_TOKEN_ENV);
    deleteEnvironmentKeyCaseInsensitive(environment, OVERLAY_WINDOW_TOKEN_ENV);
    environment[OVERLAY_TOKEN_ENV] = this.capabilityToken;
    environment[OVERLAY_WINDOW_TOKEN_ENV] = this.windowControlToken;
    environment.METACLAW_OVERLAY_PORT = String(this.getBoundPort() ?? this.port);
    return environment;
  }

  /** Limited capability accepted only by the non-destructive window endpoint. */
  buildFlaskWindowEnvironment(): NodeJS.ProcessEnv {
    return {
      [OVERLAY_WINDOW_TOKEN_ENV]: this.windowControlToken,
      METACLAW_OVERLAY_PORT: String(this.getBoundPort() ?? this.port),
    };
  }

  // ── Public API ─────────────────────────────────────────────────────────────

  /** Start the HTTP server. Resolves once the server is listening. */
  async start(): Promise<void> {
    if (this.stopPromise) await this.stopPromise;
    if (this.server?.listening) return;
    if (this.startPromise) return this.startPromise;

    this.startPromise = new Promise<void>((resolve, reject) => {
      const server = http.createServer((req, res) => {
        this._handleRequest(req, res).catch((err: unknown) => {
          console.error("[OverlayServer] request failed:", err);
          if (!res.headersSent) sendError(res, 500, "Internal server error");
        });
      });
      this.server = server;
      let listening = false;

      server.on("error", (err) => {
        if (!listening) {
          if (this.server === server) this.server = null;
          reject(err);
          return;
        }
        // Keep a post-listen server error from becoming an unhandled process
        // exception. The owner can observe the closed listener and restart it.
        console.error("[OverlayServer] listener failed:", err);
      });

      server.listen(this.port, "127.0.0.1", () => {
        listening = true;
        resolve();
      });
    });

    try {
      await this.startPromise;
    } finally {
      this.startPromise = null;
    }
  }

  /** Stop the HTTP server. */
  async stop(): Promise<void> {
    if (this.stopPromise) return this.stopPromise;
    if (this.startPromise) {
      try {
        await this.startPromise;
      } catch {
        return;
      }
    }

    const server = this.server;
    if (!server) return;
    this.stopPromise = new Promise<void>((resolve, reject) => {
      server.close((err) => {
        if (err && (err as NodeJS.ErrnoException).code !== "ERR_SERVER_NOT_RUNNING") {
          reject(err);
          return;
        }
        resolve();
      });
    });
    let closed = false;
    try {
      await this.stopPromise;
      closed = true;
    } finally {
      if (closed && this.server === server) this.server = null;
      this.stopPromise = null;
    }
  }

  /** Return the bound port after start; primarily useful for health checks. */
  getBoundPort(): number | null {
    const address = this.server?.address();
    return address && typeof address === "object" ? address.port : null;
  }

  /**
   * Append a message to the activity log.
   * Automatically trims to the last MAX_MESSAGES entries.
   */
  pushMessage(text: string): void {
    const entry: OverlayMessage = { time: nowHHMMSS(), text };
    this.state.messages.push(entry);
    if (this.state.messages.length > MAX_MESSAGES) {
      this.state.messages = this.state.messages.slice(-MAX_MESSAGES);
    }
  }

  /** Update the current operation label displayed in the overlay. */
  setCurrentOp(op: string): void {
    this.state.currentOp = op;
  }

  /** Update the backend health exposed to the overlay window. */
  setBackendState(backendState: OverlayBackendState): void {
    this.state.backendState = backendState;
    if (this.state.paused) {
      this.state.status = "paused";
      return;
    }
    this.state.status = backendState === "offline" ? "stopped" : "running";
  }

  /** Update the list of agents shown in the overlay. */
  setAgents(agents: AgentOverlayInfo[]): void {
    this.state.agents = agents;
  }

  /** Update the active workflow info shown in the overlay, or clear it. */
  setActiveWorkflow(workflow: WorkflowOverlayInfo | null): void {
    this.state.activeWorkflow = workflow ?? undefined;
  }

  /** Toggle the paused flag; also updates status string. */
  setPaused(paused: boolean): void {
    this.state.paused = paused;
    if (paused) {
      this.state.status = "paused";
    } else {
      this.state.status = this.state.backendState === "offline" ? "stopped" : "running";
    }
  }

  /** Register a handler that is called whenever the overlay sends a command. */
  onCommand(cb: (cmd: OverlayCommand) => void): void {
    this.commandHandlers.push(cb);
  }

  /** Register the sole process-owner callback for show/hide/status requests. */
  onWindowCommand(
    cb: (action: OverlayWindowAction) => OverlayWindowResult,
  ): void {
    this.windowCommandHandler = cb;
  }

  /** Returns the currently configured notification interval in milliseconds. */
  getNotifyIntervalMs(): number {
    return this.notifyIntervalMs;
  }

  // ── Request router ─────────────────────────────────────────────────────────

  private async _handleRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const url = req.url ?? "/";
    const method = (req.method ?? "GET").toUpperCase();

    if (!isLoopbackHostHeader(req.headers.host)) {
      sendError(res, 403, "Loopback Host header required");
      return;
    }
    if (!isAllowedOverlayOrigin(req.headers.origin)) {
      sendError(res, 403, "Cross-origin overlay requests are not allowed");
      return;
    }

    if (method === "OPTIONS") {
      sendError(res, 405, "CORS is not enabled for the local overlay control plane");
      return;
    }

    if (url === "/overlay/window" && (method === "GET" || method === "POST")) {
      if (!isValidOverlayCapabilityToken(
        this.windowControlToken,
        req.headers[OVERLAY_WINDOW_TOKEN_HEADER],
      )) {
        sendError(res, 401, "Overlay window capability authentication is required");
        return;
      }
      if (!acceptsYaml(req.headers.accept)) { sendError(res, 406, "This route returns application/yaml"); return; }
      return this._handleWindowRequest(method, req, res);
    }

    if (!isValidOverlayCapabilityToken(
      this.capabilityToken,
      req.headers[OVERLAY_TOKEN_HEADER],
    )) {
      sendError(res, 401, "Overlay capability authentication is required");
      return;
    }

    if (!acceptsYaml(req.headers.accept)) { sendError(res, 406, "This route returns application/yaml"); return; }

    if (url === "/overlay/state" && method === "GET") {
      return this._handleGetState(res);
    }

    if (url === "/overlay/command" && method === "POST") {
      return this._handlePostCommand(req, res);
    }

    sendError(res, 404, `Not found: ${method} ${url}`);
  }

  private async _handleWindowRequest(
    method: string,
    req: IncomingMessage,
    res: ServerResponse,
  ): Promise<void> {
    const handler = this.windowCommandHandler;
    if (!handler) {
      sendYaml(res, 503, {
        success: false,
        running: false,
        error: "Overlay window process owner is not ready",
      });
      return;
    }

    let action: OverlayWindowAction = "status";
    if (method === "POST") {
      const contentType = String(req.headers["content-type"] ?? "").toLowerCase();
      if (contentType.split(";", 1)[0].trim() !== YAML_MEDIA_TYPE) {
        sendError(res, 415, "Content-Type must be application/yaml");
        return;
      }
      let raw: Uint8Array;
      try {
        raw = await readBody(req);
      } catch (err) {
        const message = err instanceof Error ? err.message : "";
        sendError(
          res,
          message === "request_body_too_large" ? 413 : 400,
          message === "request_body_too_large" ? "Request body is too large" : "Failed to read request body",
        );
        return;
      }
      let parsed: unknown;
      try {
        parsed = loads(raw, { maxBytes: MAX_REQUEST_BODY_BYTES });
      } catch {
        sendError(res, 400, "Invalid YAML body");
        return;
      }
      const requested = parsed && typeof parsed === "object"
        ? (parsed as Record<string, unknown>)["action"]
        : undefined;
      if (requested !== "show" && requested !== "hide" && requested !== "toggle") {
        sendError(res, 400, 'Field "action" must be "show", "hide", or "toggle"');
        return;
      }
      action = requested;
    }

    try {
      const result = handler(action);
      sendYaml(res, result.success ? 200 : 503, result);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      sendYaml(res, 503, {
        success: false,
        running: false,
        error: message || "Overlay window command failed",
      });
    }
  }

  private _handleGetState(res: ServerResponse): void {
    sendYaml(res, 200, this.state);
  }

  private async _handlePostCommand(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const contentType = String(req.headers["content-type"] ?? "").toLowerCase();
    if (contentType.split(";", 1)[0].trim() !== YAML_MEDIA_TYPE) {
      sendError(res, 415, "Content-Type must be application/yaml");
      return;
    }
    let raw: Uint8Array;
    try {
      raw = await readBody(req);
    } catch (err) {
      const message = err instanceof Error ? err.message : "";
      sendError(
        res,
        message === "request_body_too_large" ? 413 : 400,
        message === "request_body_too_large" ? "Request body is too large" : "Failed to read request body",
      );
      return;
    }

    let parsed: unknown;
    try {
      parsed = loads(raw, { maxBytes: MAX_REQUEST_BODY_BYTES });
    } catch {
      sendError(res, 400, "Invalid YAML body");
      return;
    }

    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      sendError(res, 400, "Body must be a YAML mapping");
      return;
    }

    const obj = parsed as Record<string, unknown>;
    const cmd = obj["cmd"];
    if (cmd !== "pause" && cmd !== "resume" && cmd !== "exit" && cmd !== "shutdown") {
      sendError(res, 400, 'Field "cmd" must be "pause", "resume", "exit", or "shutdown"');
      return;
    }

    const notifyInterval = typeof obj["notifyInterval"] === "number"
      ? obj["notifyInterval"]
      : undefined;

    if (
      notifyInterval !== undefined &&
      (!Number.isFinite(notifyInterval) || notifyInterval < 10_000 || notifyInterval > 86_400_000)
    ) {
      sendError(res, 400, 'Field "notifyInterval" must be between 10000 and 86400000 ms');
      return;
    }

    const command: OverlayCommand = { cmd, notifyInterval };

    // Update notify interval if provided
    if (typeof notifyInterval === "number" && notifyInterval > 0) {
      this.notifyIntervalMs = notifyInterval;
    }

    // Apply side-effects for pause/resume immediately so next poll sees updated state
    if (cmd === "pause") {
      this.setPaused(true);
      this.pushMessage("Engine paused by overlay.");
    } else if (cmd === "resume") {
      this.setPaused(false);
      this.pushMessage("Engine resumed by overlay.");
    } else if (cmd === "shutdown" || cmd === "exit") {
      this.pushMessage("Shutdown requested from overlay control.");
    }

    // Notify all registered handlers
    for (const handler of this.commandHandlers) {
      try {
        handler(command);
      } catch (err) {
        // Handler errors must not break the HTTP response
        console.error("[OverlayServer] command handler threw:", err);
      }
    }

    sendYaml(res, 200, { ok: true });
  }
}
