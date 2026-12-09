import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { randomUUID } from "node:crypto";
import path from "node:path";
import { buildPythonChildEnvironment } from "./python-runtime.js";
import { dumps, loads } from "../utils/yaml-codec.mjs";
import {
  LOCAL_HF_PLANNER_CERTIFICATION_TIER,
  type LocalHfPlannerContext,
  type LocalHfPlannerExecutionPolicy,
} from "./local-hf-planner-policy.js";

const MAX_WORKER_FRAME_BYTES = 1_048_576;
const MAX_WORKER_HEADER_BYTES = 64;
const FRAME_PREFIX = "METACLAW-YAML/1";
const MAX_WORKER_STDERR_CHARS = 16_384;
const MAX_PENDING_REQUESTS = 32;
const DEFAULT_IDLE_TIMEOUT_MS = 5 * 60 * 1_000;

export type LocalHfWorkerQuery = {
  pythonCommand: string;
  simulationDir: string;
  modelPath: string;
  prompt: string;
  system?: string;
  maxTokens: number;
  timeoutMs: number;
  plannerContext?: LocalHfPlannerContext;
};

export type LocalHfWorkerResult = {
  text: string;
  plannerPolicy: LocalHfPlannerExecutionPolicy;
};

type PendingRequest = {
  resolve: (value: LocalHfWorkerResult) => void;
  reject: (error: Error) => void;
  timeout: NodeJS.Timeout;
  plannerContext?: LocalHfPlannerContext;
};

function boundedIdleTimeout(): number {
  const parsed = Number.parseInt(process.env.METACLAW_LOCAL_HF_IDLE_TIMEOUT_MS?.trim() ?? "", 10);
  return Number.isFinite(parsed) && parsed >= 1_000 ? parsed : DEFAULT_IDLE_TIMEOUT_MS;
}

const stoppingWorkers = new Set<Promise<void>>();

class PersistentLocalHfWorker {
  private child: ChildProcessWithoutNullStreams | null = null;
  private stdoutBuffer = Buffer.alloc(0);
  private expectedFrameBytes: number | null = null;
  private stderrTail = "";
  private idleTimer: NodeJS.Timeout | null = null;
  private readonly pending = new Map<string, PendingRequest>();
  private readonly writeQueue: Array<{ id: string; frame: Buffer }> = [];
  private waitingForDrain = false;
  private stopPromise: Promise<void> | null = null;

  constructor(
    private readonly options: Pick<
      LocalHfWorkerQuery,
      "pythonCommand" | "simulationDir" | "modelPath"
    >,
    private readonly onClosed: () => void,
  ) {}

  query(
    request: Omit<LocalHfWorkerQuery, "pythonCommand" | "simulationDir" | "modelPath">,
  ): Promise<LocalHfWorkerResult> {
    const id = randomUUID();
    let document: Buffer;
    try { document = Buffer.from(dumps({
      id,
      prompt: request.prompt,
      ...(request.system === undefined ? {} : { system: request.system }),
      max_tokens: request.maxTokens,
      deterministic: true,
      ...(request.plannerContext
        ? {
            planner_context: {
              planner_schema_version: request.plannerContext.plannerSchemaVersion,
              tool_registry_sha256: request.plannerContext.toolRegistrySha256,
              fixture_corpus_sha256: request.plannerContext.fixtureCorpusSha256,
            },
          }
        : {}),
    }), "utf8"); } catch (error) { return Promise.reject(error); }
    if (document.byteLength > MAX_WORKER_FRAME_BYTES) {
      return Promise.reject(new Error("local_hf worker request exceeds 1 MiB."));
    }
    if (this.pending.size >= MAX_PENDING_REQUESTS) {
      return Promise.reject(
        new Error(`local_hf worker has reached its ${MAX_PENDING_REQUESTS}-request queue limit.`),
      );
    }
    const child = this.ensureStarted();
    this.clearIdleTimer();

    return new Promise<LocalHfWorkerResult>((resolve, reject) => {
      const timeout = setTimeout(() => {
        this.pending.delete(id);
        void this.stop(new Error(`local_hf worker timed out after ${Math.round(request.timeoutMs / 1_000)}s.`));
        reject(new Error(`local_hf worker timed out after ${Math.round(request.timeoutMs / 1_000)}s.`));
      }, request.timeoutMs);
      this.pending.set(id, { resolve, reject, timeout, plannerContext: request.plannerContext });
      this.writeQueue.push({ id, frame: Buffer.concat([Buffer.from(`${FRAME_PREFIX} ${document.byteLength}\n`, "ascii"), document]) });
      this.flushWriteQueue(child);
    });
  }

  isStopping(): boolean {
    return this.stopPromise !== null;
  }

  waitForStop(): Promise<void> {
    return this.stopPromise ?? Promise.resolve();
  }

  stop(reason = new Error("local_hf worker stopped.")): Promise<void> {
    if (this.stopPromise) return this.stopPromise;
    this.clearIdleTimer();
    const child = this.child;
    this.child = null;
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timeout);
      pending.reject(reason);
    }
    this.pending.clear();
    this.writeQueue.length = 0;
    this.waitingForDrain = false;
    if (!child || child.exitCode !== null) {
      this.onClosed();
      return Promise.resolve();
    }

    const stopped = new Promise<void>((resolve) => {
      let settled = false;
      let forceTimer: NodeJS.Timeout | undefined;
      let abandonTimer: NodeJS.Timeout | undefined;
      const finish = (): void => {
        if (settled) return;
        settled = true;
        if (forceTimer) clearTimeout(forceTimer);
        if (abandonTimer) clearTimeout(abandonTimer);
        resolve();
      };
      child.once("close", finish);
      child.once("error", finish);
      child.stdin.destroy();
      child.stdout.destroy();
      child.stderr.destroy();
      if (!child.killed) child.kill();
      forceTimer = setTimeout(() => {
        if (child.exitCode === null) child.kill("SIGKILL");
      }, 2_000);
      forceTimer.unref();
      abandonTimer = setTimeout(() => {
        finish();
      }, 10_000);
      abandonTimer.unref();
    });
    stoppingWorkers.add(stopped);
    this.stopPromise = stopped.finally(() => {
      stoppingWorkers.delete(stopped);
      this.stopPromise = null;
      this.onClosed();
    });
    return this.stopPromise;
  }

  private flushWriteQueue(child: ChildProcessWithoutNullStreams): void {
    if (this.waitingForDrain || this.child !== child || child.stdin.destroyed) return;
    while (this.writeQueue.length > 0) {
      const item = this.writeQueue.shift();
      if (!item) return;
      const writable = child.stdin.write(item.frame, (error) => {
        if (!error) return;
        const pending = this.pending.get(item.id);
        if (!pending) return;
        clearTimeout(pending.timeout);
        this.pending.delete(item.id);
        pending.reject(new Error(`local_hf worker input failed: ${error.message}`));
        this.scheduleIdleStop();
      });
      if (!writable) {
        this.waitingForDrain = true;
        child.stdin.once("drain", () => {
          this.waitingForDrain = false;
          this.flushWriteQueue(child);
        });
        return;
      }
    }
  }

  private ensureStarted(): ChildProcessWithoutNullStreams {
    if (this.child && !this.child.killed) return this.child;
    const workerPath = path.join(this.options.simulationDir, "local_hf_worker.py");
    const child = spawn(this.options.pythonCommand, ["-B", workerPath], {
      cwd: this.options.simulationDir,
      env: buildPythonChildEnvironment(process.env, {
        METACLAW_LLM_PROVIDER: "local_hf",
        METACLAW_LOCAL_HF_MODEL_PATH: this.options.modelPath,
        PYTHONUNBUFFERED: "1",
        PYTHONPATH: [path.dirname(this.options.simulationDir), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
      }),
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
      shell: false,
    });
    this.child = child;
    this.stdoutBuffer = Buffer.alloc(0);
    this.expectedFrameBytes = null;
    this.stderrTail = "";

    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk: Buffer) => this.handleStdout(chunk));
    child.stderr.on("data", (chunk: string) => {
      this.stderrTail = `${this.stderrTail}${chunk}`.slice(-MAX_WORKER_STDERR_CHARS);
    });
    child.on("error", (error) => this.handleClose(new Error(`local_hf worker failed: ${error.message}`)));
    child.on("close", (code) => {
      if (this.child !== child) return;
      const suffix = this.stderrTail.trim() ? `: ${this.stderrTail.trim()}` : "";
      this.handleClose(new Error(`local_hf worker exited with code ${code}${suffix}`));
    });

    child.unref();
    for (const stream of [child.stdin, child.stdout, child.stderr]) {
      (stream as typeof stream & { unref?: () => void }).unref?.();
    }
    return child;
  }

  private handleStdout(chunk: Buffer): void {
    this.stdoutBuffer = Buffer.concat([this.stdoutBuffer, chunk]);
    while (this.child) {
      if (this.expectedFrameBytes === null) {
        const newline = this.stdoutBuffer.indexOf(10);
        if (newline < 0 && this.stdoutBuffer.length <= MAX_WORKER_HEADER_BYTES) return;
        if (newline < 0 || newline > MAX_WORKER_HEADER_BYTES) { void this.stop(new Error("local_hf worker emitted an invalid or oversized response header.")); return; }
        const header = this.stdoutBuffer.subarray(0, newline).toString("latin1");
        const match = /^METACLAW-YAML\/1 ([1-9][0-9]{0,6})$/.exec(header);
        if (!match) { void this.stop(new Error("local_hf worker emitted invalid YAML/1 framing.")); return; }
        this.expectedFrameBytes = Number(match[1]);
        if (this.expectedFrameBytes > MAX_WORKER_FRAME_BYTES) { void this.stop(new Error("local_hf worker emitted an oversized response.")); return; }
        this.stdoutBuffer = this.stdoutBuffer.subarray(newline + 1);
      }
      if (this.stdoutBuffer.length < this.expectedFrameBytes) return;
      const document = this.stdoutBuffer.subarray(0, this.expectedFrameBytes);
      this.stdoutBuffer = this.stdoutBuffer.subarray(this.expectedFrameBytes);
      this.expectedFrameBytes = null;
      this.handleDocument(document);
    }
  }

  private handleDocument(document: Buffer): void {
    let payload: Record<string, unknown>;
    try {
      const value = loads(document, { maxBytes: MAX_WORKER_FRAME_BYTES });
      if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("A YAML mapping is required.");
      payload = value;
    } catch {
      void this.stop(new Error("local_hf worker emitted invalid YAML."));
      return;
    }
    const id = typeof payload.id === "string" ? payload.id : "";
    const pending = this.pending.get(id);
    if (!pending) return;
    clearTimeout(pending.timeout);
    this.pending.delete(id);
    if (payload.ok === true && typeof payload.text === "string") {
      pending.resolve({
        text: payload.text.trim(),
        plannerPolicy: this.parsePlannerPolicy(payload.planner_policy, pending.plannerContext),
      });
    } else {
      const message = typeof payload.error === "string" ? payload.error : "unknown worker error";
      pending.reject(new Error(message));
    }
    this.scheduleIdleStop();
  }

  private parsePlannerPolicy(
    raw: unknown,
    context: LocalHfPlannerContext | undefined,
  ): LocalHfPlannerExecutionPolicy {
    const planOnly = (reason: string): LocalHfPlannerExecutionPolicy => ({
      source: "local_hf_checkpoint",
      mode: "plan_only",
      canonicalSolveEligible: false,
      reason,
    });
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      return planOnly("worker did not return trusted checkpoint certification metadata");
    }
    const policy = raw as Record<string, unknown>;
    const allowedKeys = new Set([
      "mode",
      "canonical_solve_eligible",
      "reason",
      "certification_tier",
      "certification_report_sha256",
      "tool_registry_sha256",
      "fixture_corpus_sha256",
    ]);
    if (Object.keys(policy).some((key) => !allowedKeys.has(key))) {
      return planOnly("worker returned unsupported checkpoint certification metadata");
    }
    const reason =
      typeof policy.reason === "string" &&
      policy.reason.trim().length > 0 &&
      policy.reason.length <= 512 &&
      !/\p{Cc}/u.test(policy.reason)
        ? policy.reason.trim()
        : "worker returned invalid checkpoint certification metadata";
    if (policy.canonical_solve_eligible !== true || policy.mode !== "canonical_solve") {
      return planOnly(reason);
    }
    const reportSha256 = policy.certification_report_sha256;
    const registrySha256 = policy.tool_registry_sha256;
    const corpusSha256 = policy.fixture_corpus_sha256;
    if (
      !context ||
      policy.certification_tier !== LOCAL_HF_PLANNER_CERTIFICATION_TIER ||
      typeof reportSha256 !== "string" ||
      !/^[0-9a-f]{64}$/.test(reportSha256) ||
      registrySha256 !== context.toolRegistrySha256 ||
      corpusSha256 !== context.fixtureCorpusSha256
    ) {
      return planOnly("worker certification metadata is incomplete or does not match this request");
    }
    return {
      source: "local_hf_checkpoint",
      mode: "canonical_solve",
      canonicalSolveEligible: true,
      reason,
      certificationTier: LOCAL_HF_PLANNER_CERTIFICATION_TIER,
      certificationReportSha256: reportSha256,
      toolRegistrySha256: registrySha256,
      fixtureCorpusSha256: corpusSha256,
    };
  }

  private handleClose(error: Error): void {
    if (!this.child) return;
    this.child = null;
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timeout);
      pending.reject(error);
    }
    this.pending.clear();
    this.writeQueue.length = 0;
    this.waitingForDrain = false;
    this.clearIdleTimer();
    this.onClosed();
  }

  private scheduleIdleStop(): void {
    if (this.pending.size > 0) return;
    this.clearIdleTimer();
    this.idleTimer = setTimeout(() => void this.stop(), boundedIdleTimeout());
    this.idleTimer.unref();
  }

  private clearIdleTimer(): void {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = null;
  }
}

const workers = new Map<string, PersistentLocalHfWorker>();

function workerKey(options: LocalHfWorkerQuery): string {
  return [
    options.pythonCommand,
    path.resolve(options.simulationDir),
    path.resolve(options.modelPath),
  ].join("\0");
}

export function queryPersistentLocalHfWorker(options: LocalHfWorkerQuery): Promise<string> {
  return queryPersistentLocalHfWorkerWithPolicy(options).then((result) => result.text);
}

export function queryPersistentLocalHfWorkerWithPolicy(
  options: LocalHfWorkerQuery,
): Promise<LocalHfWorkerResult> {
  const key = workerKey(options);
  let worker = workers.get(key);
  if (worker?.isStopping()) {
    return worker.waitForStop().then(() => queryPersistentLocalHfWorkerWithPolicy(options));
  }
  if (!worker) {
    worker = new PersistentLocalHfWorker(options, () => workers.delete(key));
    workers.set(key, worker);
  }
  return worker.query({
    prompt: options.prompt,
    system: options.system,
    maxTokens: options.maxTokens,
    timeoutMs: options.timeoutMs,
    plannerContext: options.plannerContext,
  });
}

export async function shutdownPersistentLocalHfWorkers(): Promise<void> {
  const activeStops = [...workers.values()].map((worker) => worker.stop());
  await Promise.allSettled([...activeStops, ...stoppingWorkers]);
}

process.once("exit", () => {
  void shutdownPersistentLocalHfWorkers();
});
