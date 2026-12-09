import { createHash, randomUUID } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { dumps, loads } from "../utils/yaml-codec.mjs";
import { legacyCanonicalWorkflowJson, parseLegacyWorkflowJson } from "./canonical-workflow-legacy.js";
/** @deprecated Read-only original identity; active physical gateway v1 migration is separate. */
export { legacyCanonicalWorkflowJson as canonicalWorkflowJson } from "./canonical-workflow-legacy.js";
import type { MetaClawConsolePlanTask } from "./llm-provider.js";
import type { SimulationEngine } from "./skill-loader.js";
import {
  isCanonicalSimulationWorkflowTool,
  validateCanonicalSimulationWorkflowDag,
  type CanonicalSimulationWorkflowToolName,
  type SimulationPlannerArtifactKind,
} from "./simulation-planner-contract.js";

export const CANONICAL_WORKFLOW_ARTIFACT_SCHEMA =
  "metaclaw.canonical-workflow-artifact/2.0" as const;
export const LEGACY_CANONICAL_WORKFLOW_ARTIFACT_SCHEMA = "metaclaw.canonical-workflow-artifact/1.0" as const;
export const CANONICAL_WORKFLOW_BINDING_SCHEMA = "metaclaw.canonical-workflow-binding/2.0" as const;

const SAFE_ID = /^[a-z][a-z0-9_-]{0,63}$/;
const MAX_DATA_DEPTH = 64;
const DEFAULT_MAX_ARTIFACT_BYTES = 2 * 1024 * 1024;
const DEFAULT_MAX_ARTIFACTS = 32;

export type CanonicalWorkflowData =
  | null
  | boolean
  | number
  | string
  | CanonicalWorkflowData[]
  | { [key: string]: CanonicalWorkflowData };
/** Compatibility type name only; new files and identities are YAML. */
export type CanonicalWorkflowJson = CanonicalWorkflowData;

export type CanonicalWorkflowArtifact = {
  schema_version: typeof CANONICAL_WORKFLOW_ARTIFACT_SCHEMA | typeof LEGACY_CANONICAL_WORKFLOW_ARTIFACT_SCHEMA;
  data_format?: "yaml/1";
  binding_format?: typeof CANONICAL_WORKFLOW_BINDING_SCHEMA;
  workflow_id: string;
  task_id: string;
  producer: CanonicalSimulationWorkflowToolName;
  kind: SimulationPlannerArtifactKind;
  solver?: string;
  created_at: string;
  parents: Array<{
    task_id: string;
    kind: SimulationPlannerArtifactKind;
    artifact_sha256: string;
  }>;
  payload_sha256: string;
  payload: CanonicalWorkflowJson;
  artifact_sha256: string;
};

export type CanonicalSolveAuthorization = {
  /** Set only by trusted interactive/policy code outside model output. */
  authorized: true;
  solver: string;
  project_artifact_sha256: string;
  preflight_artifact_sha256: string;
  nonce: string;
  expires_at: string;
  authorized_by: "interactive_user" | "reviewed_policy";
};

export type CanonicalWorkflowHandlerContext = {
  workflowId: string;
  task: Readonly<MetaClawConsolePlanTask>;
  dependencies: readonly CanonicalWorkflowArtifact[];
  userInstruction: string;
  solveAuthorization?: Readonly<CanonicalSolveAuthorization>;
};

export type CanonicalWorkflowHandler = (
  context: CanonicalWorkflowHandlerContext,
) => CanonicalWorkflowJson | Promise<CanonicalWorkflowJson>;

export type CanonicalWorkflowHandlers = Partial<
  Record<CanonicalSimulationWorkflowToolName, CanonicalWorkflowHandler>
>;

export type CanonicalWorkflowExecution = {
  workflowId: string;
  artifacts: CanonicalWorkflowArtifact[];
};

export type CanonicalSolveAuthorizationProvider = (
  request: Readonly<{
    workflowId: string;
    task: Readonly<MetaClawConsolePlanTask>;
    project: Readonly<CanonicalWorkflowArtifact>;
    preflight: Readonly<CanonicalWorkflowArtifact>;
  }>,
) => CanonicalSolveAuthorization | undefined | Promise<CanonicalSolveAuthorization | undefined>;

const ARTIFACT_KIND_BY_TOOL: Readonly<
  Record<CanonicalSimulationWorkflowToolName, SimulationPlannerArtifactKind>
> = Object.freeze({
  canonical_model_construct: "canonical_model",
  canonical_model_validate: "validated_canonical_model",
  solver_capabilities_negotiate: "solver_capability_decision",
  solver_project_generate: "solver_project_manifest",
  solver_preflight: "solver_preflight_report",
  solver_solve: "solver_run_manifest",
  solver_results_inspect: "solver_results_summary",
});

function lexicalCompare(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0;
}

function normalizeData(value: unknown, location = "$", depth = 0, active = new Set<object>()): CanonicalWorkflowData {
  if (depth > MAX_DATA_DEPTH) throw new Error(`${location} exceeds the data depth limit`);
  if (value === null || typeof value === "boolean" || typeof value === "string") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new Error(`${location} must contain only finite numbers`);
    return value;
  }
  if (typeof value !== "object") throw new Error(`${location} is not supported workflow data`);
  if (active.has(value)) throw new Error(`${location} contains cyclic data`);
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null && prototype !== Array.prototype) throw new Error(`${location} must be a plain data mapping or array`);
  if (Object.getOwnPropertySymbols(value).length) throw new Error(`${location} contains symbol keys`);
  active.add(value);
  try {
    if (Array.isArray(value)) {
      if (Object.keys(value).length !== value.length) throw new Error(`${location} contains a sparse or decorated array`);
      return Array.from({ length: value.length }, (_, index) => {
        const descriptor = Object.getOwnPropertyDescriptor(value, String(index));
        if (!descriptor || !Object.hasOwn(descriptor, "value")) throw new Error(`${location} contains an accessor`);
        return normalizeData(descriptor.value, `${location}[${index}]`, depth + 1, active);
      });
    }
    const result: Record<string, CanonicalWorkflowData> = Object.create(null);
    for (const [key, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(value))) {
      if (!descriptor.enumerable) continue;
      if (["__proto__", "constructor", "prototype"].includes(key)) throw new Error(`${location} contains a forbidden object key`);
      if (!Object.hasOwn(descriptor, "value")) throw new Error(`${location} contains an accessor`);
      result[key] = normalizeData(descriptor.value, `${location}.${key}`, depth + 1, active);
    }
    return result;
  } finally { active.delete(value); }
}

/** New workflow storage/identity bytes; physical payload schemas are unchanged. */
export function canonicalWorkflowYaml(value: unknown): string {
  return dumps(normalizeData(value), { sortKeys: true, maxDepth: MAX_DATA_DEPTH });
}

function workflowIdentity(value: unknown, kind: "payload" | "artifact"): string {
  return sha256(canonicalWorkflowYaml({ schema: CANONICAL_WORKFLOW_BINDING_SCHEMA, kind, value }));
}

function sha256(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function withoutArtifactHash(
  artifact: Omit<CanonicalWorkflowArtifact, "artifact_sha256">,
): Omit<CanonicalWorkflowArtifact, "artifact_sha256"> {
  return artifact;
}

function assertSafeId(value: string, name: string): void {
  if (!SAFE_ID.test(value)) throw new Error(`${name} must match ${SAFE_ID.source}`);
}

async function rejectSymbolicLink(candidate: string, label: string): Promise<void> {
  const stat = await fs.promises.lstat(candidate);
  if (stat.isSymbolicLink()) throw new Error(`${label} cannot be a symbolic link`);
  if (!stat.isDirectory()) throw new Error(`${label} must be a directory`);
  const real = await fs.promises.realpath(candidate);
  if (path.resolve(real).toLowerCase() !== path.resolve(candidate).toLowerCase()) {
    throw new Error(`${label} cannot be a junction, reparse point, or aliased directory`);
  }
}

export class CanonicalWorkflowArtifactStore {
  readonly rootDirectory: string;
  readonly maxArtifactBytes: number;
  readonly maxArtifactsPerWorkflow: number;

  constructor(
    rootDirectory: string,
    options: { maxArtifactBytes?: number; maxArtifactsPerWorkflow?: number } = {},
  ) {
    if (!path.isAbsolute(rootDirectory)) {
      throw new Error("canonical workflow artifact root must be absolute");
    }
    this.rootDirectory = path.resolve(rootDirectory);
    this.maxArtifactBytes = options.maxArtifactBytes ?? DEFAULT_MAX_ARTIFACT_BYTES;
    this.maxArtifactsPerWorkflow = options.maxArtifactsPerWorkflow ?? DEFAULT_MAX_ARTIFACTS;
    if (!Number.isSafeInteger(this.maxArtifactBytes) || this.maxArtifactBytes < 1) {
      throw new Error("maxArtifactBytes must be a positive safe integer");
    }
    if (!Number.isSafeInteger(this.maxArtifactsPerWorkflow) || this.maxArtifactsPerWorkflow < 1) {
      throw new Error("maxArtifactsPerWorkflow must be a positive safe integer");
    }
  }

  createWorkflowId(): string {
    return `wf_${randomUUID().replaceAll("-", "")}`;
  }

  private workflowDirectory(workflowId: string): string {
    if (!/^wf_[a-f0-9]{32}$/.test(workflowId)) throw new Error("invalid workflow id");
    return path.join(this.rootDirectory, workflowId);
  }

  private artifactPath(workflowId: string, taskId: string, legacy = false): string {
    assertSafeId(taskId, "task id");
    return path.join(this.workflowDirectory(workflowId), `${taskId}.${legacy ? "json" : "yaml"}`);
  }

  private async ensureWorkflowDirectory(workflowId: string): Promise<string> {
    await fs.promises.mkdir(this.rootDirectory, { recursive: true, mode: 0o700 });
    await rejectSymbolicLink(this.rootDirectory, "canonical workflow artifact root");
    const directory = this.workflowDirectory(workflowId);
    await fs.promises.mkdir(directory, { recursive: false, mode: 0o700 }).catch((error: unknown) => {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    });
    await rejectSymbolicLink(directory, "canonical workflow directory");
    const rootReal = await fs.promises.realpath(this.rootDirectory);
    const directoryReal = await fs.promises.realpath(directory);
    if (path.dirname(directoryReal).toLowerCase() !== rootReal.toLowerCase()) {
      throw new Error("canonical workflow directory escaped its artifact root");
    }
    return directory;
  }

  async put(
    workflowId: string,
    task: Readonly<MetaClawConsolePlanTask> & { id: string },
    kind: SimulationPlannerArtifactKind,
    payloadValue: unknown,
    parents: readonly CanonicalWorkflowArtifact[],
  ): Promise<CanonicalWorkflowArtifact> {
    if (!isCanonicalSimulationWorkflowTool(task.action)) {
      throw new Error(`task ${task.id} is not a canonical workflow tool`);
    }
    if (ARTIFACT_KIND_BY_TOOL[task.action] !== kind) {
      throw new Error(`task ${task.id} cannot produce artifact kind ${kind}`);
    }
    const directory = await this.ensureWorkflowDirectory(workflowId);
    const entries = await fs.promises.readdir(directory);
    if (entries.filter((entry) => /\.(?:json|yaml)$/.test(entry)).length >= this.maxArtifactsPerWorkflow) {
      throw new Error("canonical workflow artifact quota exceeded");
    }
    for (const parent of parents) {
      if (parent.workflow_id !== workflowId) {
        throw new Error(`task ${task.id} references an artifact from another workflow`);
      }
      if (!(task.depends_on ?? []).includes(parent.task_id)) {
        throw new Error(`task ${task.id} received an undeclared artifact dependency`);
      }
    }
    const expectedParents = [...(task.depends_on ?? [])].sort(lexicalCompare);
    const actualParents = parents.map((parent) => parent.task_id).sort(lexicalCompare);
    if (
      expectedParents.length !== actualParents.length ||
      expectedParents.some((entry, index) => entry !== actualParents[index])
    ) {
      throw new Error(`task ${task.id} did not receive exactly its declared dependencies`);
    }

    const payload = normalizeData(payloadValue);
    const payloadYaml = canonicalWorkflowYaml(payload);
    if (Buffer.byteLength(payloadYaml, "utf8") > this.maxArtifactBytes) {
      throw new Error(`task ${task.id} artifact payload exceeds the byte quota`);
    }
    const base = withoutArtifactHash({
      schema_version: CANONICAL_WORKFLOW_ARTIFACT_SCHEMA,
      data_format: "yaml/1",
      binding_format: CANONICAL_WORKFLOW_BINDING_SCHEMA,
      workflow_id: workflowId,
      task_id: task.id,
      producer: task.action,
      kind,
      ...(task.solver ? { solver: task.solver } : {}),
      created_at: new Date().toISOString(),
      parents: parents
        .map((parent) => ({
          task_id: parent.task_id,
          kind: parent.kind,
          artifact_sha256: parent.artifact_sha256,
        }))
        .sort((left, right) => lexicalCompare(left.task_id, right.task_id)),
      payload_sha256: workflowIdentity(payload, "payload"),
      payload,
    });
    const artifact: CanonicalWorkflowArtifact = {
      ...base,
      artifact_sha256: workflowIdentity(base, "artifact"),
    };
    const finalPath = this.artifactPath(workflowId, task.id);
    // Existing historical task identity cannot be replaced by a new encoding.
    try {
      await fs.promises.lstat(this.artifactPath(workflowId, task.id, true));
      throw new Error("canonical workflow artifact already exists in its retained legacy format");
    } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
    const temporaryPath = path.join(directory, `.${task.id}.${randomUUID()}.tmp`);
    const bytes = canonicalWorkflowYaml(artifact);
    if (Buffer.byteLength(bytes, "utf8") > this.maxArtifactBytes * 2) throw new Error("artifact envelope exceeds its byte quota");
    let handle: fs.promises.FileHandle | undefined;
    try {
      handle = await fs.promises.open(temporaryPath, "wx", 0o600);
      await handle.writeFile(bytes, "utf8");
      await handle.sync();
      await handle.close();
      handle = undefined;
      // A hard-link promotion is atomic and, unlike rename on POSIX, cannot
      // replace an artifact that appeared concurrently.
      await fs.promises.link(temporaryPath, finalPath);
      await fs.promises.unlink(temporaryPath);
    } catch (error) {
      await handle?.close().catch(() => undefined);
      await fs.promises.rm(temporaryPath, { force: true }).catch(() => undefined);
      throw error;
    }
    return artifact;
  }

  async read(workflowId: string, taskId: string): Promise<CanonicalWorkflowArtifact> {
    let filename = this.artifactPath(workflowId, taskId), legacy = false;
    let stat;
    try { stat = await fs.promises.lstat(filename); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      filename = this.artifactPath(workflowId, taskId, true); legacy = true;
      stat = await fs.promises.lstat(filename);
    }
    if (!stat.isFile() || stat.isSymbolicLink()) throw new Error("artifact must be a regular file");
    if (stat.size > this.maxArtifactBytes * 2) throw new Error("artifact envelope exceeds its byte quota");
    const handle = await fs.promises.open(filename, "r");
    let bytes: Buffer;
    try {
      const opened = await handle.stat();
      if (opened.ino !== stat.ino || opened.dev !== stat.dev || opened.size !== stat.size) throw new Error("artifact changed while opening");
      bytes = Buffer.alloc(stat.size + 1);
      let count = 0;
      while (count < bytes.length) {
        const part = await handle.read(bytes, count, bytes.length - count, null);
        if (!part.bytesRead) break;
        count += part.bytesRead;
      }
      if (count !== stat.size) throw new Error("artifact size changed while reading");
      bytes = bytes.subarray(0, count);
    } finally { await handle.close(); }
    const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    const raw = legacy ? parseLegacyWorkflowJson(text) : loads(text, { maxBytes: this.maxArtifactBytes * 2, maxDepth: MAX_DATA_DEPTH });
    const normalized = normalizeData(raw) as unknown as CanonicalWorkflowArtifact;
    const expectedSchema = legacy ? LEGACY_CANONICAL_WORKFLOW_ARTIFACT_SCHEMA : CANONICAL_WORKFLOW_ARTIFACT_SCHEMA;
    if (legacy ? normalized.data_format !== undefined || normalized.binding_format !== undefined
      : normalized.data_format !== "yaml/1" || normalized.binding_format !== CANONICAL_WORKFLOW_BINDING_SCHEMA) throw new Error("artifact encoding identity is invalid");
    if (
      normalized.schema_version !== expectedSchema ||
      normalized.workflow_id !== workflowId ||
      normalized.task_id !== taskId ||
      !isCanonicalSimulationWorkflowTool(normalized.producer) ||
      ARTIFACT_KIND_BY_TOOL[normalized.producer] !== normalized.kind
    ) {
      throw new Error("artifact envelope identity is invalid");
    }
    const { artifact_sha256: recordedHash, ...base } = normalized;
    if (!/^[a-f0-9]{64}$/.test(recordedHash)) throw new Error("artifact hash is invalid");
    if ((legacy ? sha256(legacyCanonicalWorkflowJson(base)) : workflowIdentity(base, "artifact")) !== recordedHash) {
      throw new Error("artifact envelope hash mismatch");
    }
    if ((legacy ? sha256(legacyCanonicalWorkflowJson(normalized.payload)) : workflowIdentity(normalized.payload, "payload")) !== normalized.payload_sha256) {
      throw new Error("artifact payload hash mismatch");
    }
    return normalized;
  }

  /**
   * Burn a launch nonce before entering a solver process. The marker is
   * durable and created with exclusive semantics, so a crash or ambiguous
   * launch cannot make the same authorization reusable.
   */
  async consumeSolveAuthorization(
    workflowId: string,
    authorization: Readonly<CanonicalSolveAuthorization>,
  ): Promise<void> {
    const directory = await this.ensureWorkflowDirectory(workflowId);
    const nonceHash = sha256(authorization.nonce);
    const marker = path.join(directory, `.solve-authorization-${nonceHash}.used`);
    const payload = canonicalWorkflowYaml({
      schema: "metaclaw.canonical-solve-authorization-use/2.0",
      data_format: "yaml/1",
      solver: authorization.solver,
      project_artifact_sha256: authorization.project_artifact_sha256,
      preflight_artifact_sha256: authorization.preflight_artifact_sha256,
      expires_at: authorization.expires_at,
      authorized_by: authorization.authorized_by,
    });
    let handle: fs.promises.FileHandle | undefined;
    try {
      handle = await fs.promises.open(marker, "wx", 0o600);
      await handle.writeFile(payload, "utf8");
      await handle.sync();
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "EEXIST") {
        throw new Error("solver launch authorization nonce was already consumed");
      }
      throw error;
    } finally {
      await handle?.close().catch(() => undefined);
    }
  }
}

function topologicalTasks(
  tasks: readonly MetaClawConsolePlanTask[],
): Array<MetaClawConsolePlanTask & { id: string }> {
  const byId = new Map(
    tasks.map((task) => {
      if (!task.id) throw new Error("canonical workflow tasks require ids");
      assertSafeId(task.id, "task id");
      return [task.id, task as MetaClawConsolePlanTask & { id: string }] as const;
    }),
  );
  const pending = new Set(byId.keys());
  const completed = new Set<string>();
  const result: Array<MetaClawConsolePlanTask & { id: string }> = [];
  while (pending.size > 0) {
    const ready = [...pending]
      .filter((id) => (byId.get(id)?.depends_on ?? []).every((dependency) => completed.has(dependency)))
      .sort(lexicalCompare);
    if (ready.length === 0) throw new Error("canonical workflow contains a dependency cycle");
    for (const id of ready) {
      result.push(byId.get(id)!);
      pending.delete(id);
      completed.add(id);
    }
  }
  return result;
}

export class CanonicalWorkflowDispatcher {
  private readonly consumedAuthorizationNonces = new Set<string>();

  constructor(
    private readonly store: CanonicalWorkflowArtifactStore,
    private readonly handlers: CanonicalWorkflowHandlers,
  ) {}

  async execute(
    tasks: readonly MetaClawConsolePlanTask[],
    options: {
      userInstruction: string;
      registeredSolvers?: ReadonlySet<SimulationEngine>;
      solveAuthorization?: Readonly<CanonicalSolveAuthorization>;
      solveAuthorizationProvider?: CanonicalSolveAuthorizationProvider;
    },
  ): Promise<CanonicalWorkflowExecution> {
    const errors = validateCanonicalSimulationWorkflowDag(
      [...tasks],
      options.registeredSolvers,
    );
    if (errors.length > 0) throw new Error(`invalid canonical workflow: ${errors.join(" ")}`);
    if (tasks.some((task) => !isCanonicalSimulationWorkflowTool(task.action))) {
      throw new Error("canonical dispatcher received a legacy task");
    }
    const workflowId = this.store.createWorkflowId();
    const produced = new Map<string, CanonicalWorkflowArtifact>();
    const artifacts: CanonicalWorkflowArtifact[] = [];
    for (const task of topologicalTasks(tasks)) {
      const tool = task.action as CanonicalSimulationWorkflowToolName;
      const handler = this.handlers[tool];
      if (!handler) throw new Error(`canonical workflow handler ${tool} is not connected`);
      const dependencies = (task.depends_on ?? []).map((id) => {
        const artifact = produced.get(id);
        if (!artifact) throw new Error(`dependency artifact ${id} is unavailable`);
        return artifact;
      });
      let solveAuthorization: Readonly<CanonicalSolveAuthorization> | undefined;
      if (tool === "solver_solve") {
        const project = dependencies.find((entry) => entry.kind === "solver_project_manifest");
        const preflight = dependencies.find((entry) => entry.kind === "solver_preflight_report");
        const provided =
          options.solveAuthorization ??
          (project && preflight
            ? await options.solveAuthorizationProvider?.({
                workflowId,
                task,
                project,
                preflight,
              })
            : undefined);
        solveAuthorization = this.validateSolveAuthorization(
          task,
          dependencies,
          provided,
        );
        // Burn before invoking the gateway. A timeout, process crash, or lost
        // response after native launch must never permit a replay.
        await this.store.consumeSolveAuthorization(workflowId, solveAuthorization);
        this.consumedAuthorizationNonces.add(solveAuthorization.nonce);
      }
      const payload = await handler({
        workflowId,
        task,
        dependencies,
        userInstruction: options.userInstruction,
        ...(solveAuthorization ? { solveAuthorization } : {}),
      });
      const artifact = await this.store.put(
        workflowId,
        task,
        ARTIFACT_KIND_BY_TOOL[tool],
        payload,
        dependencies,
      );
      produced.set(task.id, artifact);
      artifacts.push(artifact);
    }
    return { workflowId, artifacts };
  }

  private validateSolveAuthorization(
    task: Readonly<MetaClawConsolePlanTask>,
    dependencies: readonly CanonicalWorkflowArtifact[],
    authorization: Readonly<CanonicalSolveAuthorization> | undefined,
  ): Readonly<CanonicalSolveAuthorization> {
    if (!authorization) throw new Error("solver launch requires trusted control-plane authorization");
    if (this.consumedAuthorizationNonces.has(authorization.nonce)) {
      throw new Error("solver launch authorization nonce was already consumed");
    }
    if (!/^[A-Za-z0-9_-]{16,128}$/.test(authorization.nonce)) {
      throw new Error("solver launch authorization nonce is invalid");
    }
    const expiresAt = Date.parse(authorization.expires_at);
    if (!Number.isFinite(expiresAt) || expiresAt <= Date.now()) {
      throw new Error("solver launch authorization is expired");
    }
    if (!task.solver || authorization.solver !== task.solver) {
      throw new Error("solver launch authorization targets a different solver");
    }
    const project = dependencies.find((entry) => entry.kind === "solver_project_manifest");
    const preflight = dependencies.find((entry) => entry.kind === "solver_preflight_report");
    if (!project || project.artifact_sha256 !== authorization.project_artifact_sha256) {
      throw new Error("solver launch authorization is not bound to this project artifact");
    }
    if (!preflight || preflight.artifact_sha256 !== authorization.preflight_artifact_sha256) {
      throw new Error("solver launch authorization is not bound to this preflight artifact");
    }
    return authorization;
  }
}
