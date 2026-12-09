import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import fs from "node:fs/promises";
import { spawn } from "node:child_process";
import path from "node:path";
import process from "node:process";
import { dumps } from "../utils/yaml-codec.mjs";
import { TmmYamlResultStream } from "./tmm-yaml-transport.js";
import { StringDecoder } from "node:string_decoder";
import type { MetaClawSkillDef } from "./skill-loader.js";
import { buildPythonChildEnvironment } from "./python-runtime.js";

const RESULT_SCHEMA = "metaclaw.tmm-result/1.0";
const OUTCOME_SCHEMA = "metaclaw.simulation-outcome/v1";
const DEFAULT_TIMEOUT_MS = 5 * 60_000;
const MAX_TIMEOUT_MS = 60 * 60_000;
const MAX_RESULT_BYTES = 16 * 1024 * 1024;
const MAX_OVERRIDE_BYTES = 16 * 1024;
const MAX_LOG_LINES = 2_000;
const MAX_LOG_LINE_CHARS = 4_000;
const MAX_CONFIG_BYTES = 4 * 1024 * 1024;
const MAX_RUNNER_BYTES = 2 * 1024 * 1024;
const MAX_ARTIFACT_BYTES = 128 * 1024 * 1024;
const MAX_TOTAL_ARTIFACT_BYTES = 512 * 1024 * 1024;
const ALLOWED_OVERRIDES = new Set([
  "target_freq_ghz",
  "freq_start_ghz",
  "freq_stop_ghz",
  "freq_step_ghz",
  "max_iterations",
  "total_max_thickness_mm",
  "solver",
]);

export type Logger = (line: string) => void;

export type TmmOutcomeContract = {
  schema: typeof OUTCOME_SCHEMA;
  phase: "terminal";
  status: "scientific_success" | "evidence_only";
  terminal: true;
  operation_completed: true;
  scientific_success: boolean;
  evidence_scope?: string;
};

export type TmmArtifactEvidence = {
  name: string;
  path: string;
  size_bytes: number;
  sha256: string;
};

export type TmmSimulationResult = {
  schema: typeof RESULT_SCHEMA;
  success: boolean;
  skillKey: string;
  skillLabel: string;
  engine: "tmm";
  stage: "scientific_success" | "nonconverged_candidate_retained";
  executionMode: "reduced_order_transfer_matrix";
  operationCompleted: true;
  scientificSuccess: boolean;
  solverExecutionVerified: boolean;
  resultSemanticsVerified: boolean;
  optimizerConverged: boolean;
  outcomeContract: TmmOutcomeContract;
  scientificScope: string;
  configPath: string;
  configSha256: string;
  outputDir: string;
  artifacts: TmmArtifactEvidence[];
  logs: string[];
  durationMs: number;
  warning?: string;
  plotData: {
    frequencies: number[];
    S11_dB: number[];
    S21_dB: number[];
    S12_dB: number[];
    S22_dB: number[];
  };
  targetFrequencyGHz?: number;
  layerResults?: Array<{
    name: string;
    is_fixed: boolean;
    material_fill_fraction: number;
    infill: number;
    thickness_mm: number;
  }>;
};

type TmmRunnerPayload = Omit<
  TmmSimulationResult,
  "skillKey" | "skillLabel" | "logs" | "durationMs"
>;

export type TmmSimulationOrchestratorConfig = {
  projectRoot: string;
  runnerPath: string;
  condaEnv?: string;
  pythonCommand?: string;
  timeoutMs?: number;
};

type PythonLaunch = {
  command: string;
  args: string[];
  cwd: string;
};

function buildPythonLaunch(
  scriptPath: string,
  condaEnv: string | undefined,
  pythonCommand: string | undefined,
  extraArgs: string[],
): PythonLaunch {
  const resolved = path.resolve(scriptPath);
  const cwd = path.dirname(resolved);
  const python = pythonCommand?.trim() || "python";

  if (condaEnv?.trim()) {
    return {
      command: "conda",
      args: ["run", "-n", condaEnv.trim(), "--no-capture-output", python, "-B", resolved, ...extraArgs],
      cwd,
    };
  }

  return { command: python, args: ["-B", resolved, ...extraArgs], cwd };
}

function isPathWithin(root: string, candidate: string): boolean {
  const relative = path.relative(path.resolve(root), path.resolve(candidate));
  return relative === "" || (!path.isAbsolute(relative) && relative !== ".." && !relative.startsWith(`..${path.sep}`));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function requireString(value: unknown, label: string): string {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new Error(`${label} must be a nonempty string.`);
  }
  return value;
}

function requireBoolean(value: unknown, label: string): boolean {
  if (typeof value !== "boolean") throw new Error(`${label} must be a boolean.`);
  return value;
}

function requireFiniteNumber(value: unknown, label: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`${label} must be a finite number.`);
  }
  return value;
}

function rejectUnknownKeys(
  value: Record<string, unknown>,
  allowed: readonly string[],
  label: string,
): void {
  const accepted = new Set(allowed);
  const unknown = Object.keys(value).filter((key) => !accepted.has(key)).sort();
  if (unknown.length > 0) {
    throw new Error(`${label} contains unsupported fields: ${unknown.join(", ")}.`);
  }
}

function requireFiniteTrace(value: unknown, label: string, expectedLength?: number): number[] {
  if (!Array.isArray(value) || value.length === 0 || value.length > 100_001) {
    throw new Error(`${label} must contain 1 to 100001 samples.`);
  }
  if (expectedLength !== undefined && value.length !== expectedLength) {
    throw new Error(`${label} length does not match the frequency trace.`);
  }
  return value.map((item, index) => requireFiniteNumber(item, `${label}[${index}]`));
}

async function sha256File(filePath: string): Promise<string> {
  const hash = createHash("sha256");
  await new Promise<void>((resolve, reject) => {
    const stream = createReadStream(filePath);
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("error", reject);
    stream.on("end", resolve);
  });
  return hash.digest("hex");
}

function validateOverrides(overrides: Record<string, string>): string {
  for (const [key, value] of Object.entries(overrides)) {
    if (!ALLOWED_OVERRIDES.has(key)) throw new Error(`Unsupported TMM override: ${key}.`);
    if (typeof value !== "string" || value.length > 128 || /[\u0000-\u001f]/.test(value)) {
      throw new Error(`TMM override ${key} must be a bounded printable string.`);
    }
  }
  const encoded = dumps(overrides, { maxBytes: MAX_OVERRIDE_BYTES });
  if (Buffer.byteLength(encoded, "utf8") > MAX_OVERRIDE_BYTES) {
    throw new Error("TMM overrides exceed the request-size limit.");
  }
  return encoded;
}

async function validateRunnerPayload(
  raw: unknown,
  expectedConfigPath: string,
  expectedResultsRoot: string,
): Promise<TmmRunnerPayload> {
  if (!isRecord(raw)) throw new Error("TMM runner payload must be an object.");
  rejectUnknownKeys(
    raw,
    [
      "schema",
      "success",
      "engine",
      "stage",
      "executionMode",
      "operationCompleted",
      "scientificSuccess",
      "solverExecutionVerified",
      "resultSemanticsVerified",
      "optimizerConverged",
      "outcomeContract",
      "scientificScope",
      "configPath",
      "configSha256",
      "outputDir",
      "targetFrequencyGHz",
      "layerResults",
      "plotData",
      "artifacts",
      "warning",
    ],
    "TMM runner payload",
  );
  if (raw.schema !== RESULT_SCHEMA || raw.engine !== "tmm") {
    throw new Error("TMM runner returned an unsupported result schema or engine identity.");
  }
  const success = requireBoolean(raw.success, "success");
  const scientificSuccess = requireBoolean(raw.scientificSuccess, "scientificSuccess");
  const solverExecutionVerified = requireBoolean(raw.solverExecutionVerified, "solverExecutionVerified");
  const resultSemanticsVerified = requireBoolean(raw.resultSemanticsVerified, "resultSemanticsVerified");
  const optimizerConverged = requireBoolean(raw.optimizerConverged, "optimizerConverged");
  if (raw.operationCompleted !== true || raw.executionMode !== "reduced_order_transfer_matrix") {
    throw new Error("TMM runner did not report a completed reduced-order transfer-matrix operation.");
  }
  if (success !== scientificSuccess) {
    throw new Error("TMM terminal success contradicts scientificSuccess.");
  }
  const outcome = raw.outcomeContract;
  if (isRecord(outcome)) {
    rejectUnknownKeys(
      outcome,
      [
        "schema",
        "phase",
        "status",
        "terminal",
        "operation_completed",
        "scientific_success",
        "evidence_scope",
      ],
      "outcomeContract",
    );
  }
  if (
    !isRecord(outcome) ||
    outcome.schema !== OUTCOME_SCHEMA ||
    outcome.phase !== "terminal" ||
    outcome.terminal !== true ||
    outcome.operation_completed !== true ||
    outcome.scientific_success !== scientificSuccess
  ) {
    throw new Error("TMM runner returned a contradictory outcome contract.");
  }
  if (scientificSuccess) {
    if (
      outcome.status !== "scientific_success" ||
      !solverExecutionVerified ||
      !resultSemanticsVerified ||
      !optimizerConverged ||
      raw.stage !== "scientific_success"
    ) {
      throw new Error("TMM scientific success lacks convergence or verification evidence.");
    }
  } else if (
    outcome.status !== "evidence_only" ||
    typeof outcome.evidence_scope !== "string" ||
    outcome.evidence_scope.length === 0 ||
    raw.stage !== "nonconverged_candidate_retained" ||
    !solverExecutionVerified ||
    !resultSemanticsVerified
  ) {
    throw new Error("TMM non-scientific completion lacks verified evidence-only semantics.");
  }

  const configPath = path.resolve(requireString(raw.configPath, "configPath"));
  if (configPath !== path.resolve(expectedConfigPath)) {
    throw new Error("TMM runner config path does not match the requested config.");
  }
  const configSha256 = requireString(raw.configSha256, "configSha256");
  if (!/^[0-9a-f]{64}$/.test(configSha256) || (await sha256File(configPath)) !== configSha256) {
    throw new Error("TMM config hash verification failed.");
  }
  const resultsRootReal = await fs.realpath(expectedResultsRoot);
  const outputDir = path.resolve(requireString(raw.outputDir, "outputDir"));
  const outputMetadata = await fs.lstat(outputDir);
  if (!outputMetadata.isDirectory() || outputMetadata.isSymbolicLink()) {
    throw new Error("TMM output directory must be a regular non-link directory.");
  }
  const outputDirReal = await fs.realpath(outputDir);
  if (!isPathWithin(resultsRootReal, outputDirReal) || outputDirReal === resultsRootReal) {
    throw new Error("TMM output directory escaped the dedicated results root.");
  }

  if (!isRecord(raw.plotData)) throw new Error("TMM plotData must be an object.");
  rejectUnknownKeys(
    raw.plotData,
    ["frequencies", "S11_dB", "S21_dB", "S12_dB", "S22_dB"],
    "plotData",
  );
  const frequencies = requireFiniteTrace(raw.plotData.frequencies, "plotData.frequencies");
  if (frequencies.some((value, index) => value <= 0 || (index > 0 && value <= frequencies[index - 1]!))) {
    throw new Error("plotData.frequencies must be positive and strictly increasing.");
  }
  const plotData = {
    frequencies,
    S11_dB: requireFiniteTrace(raw.plotData.S11_dB, "plotData.S11_dB", frequencies.length),
    S21_dB: requireFiniteTrace(raw.plotData.S21_dB, "plotData.S21_dB", frequencies.length),
    S12_dB: requireFiniteTrace(raw.plotData.S12_dB, "plotData.S12_dB", frequencies.length),
    S22_dB: requireFiniteTrace(raw.plotData.S22_dB, "plotData.S22_dB", frequencies.length),
  };

  if (!Array.isArray(raw.artifacts) || raw.artifacts.length === 0 || raw.artifacts.length > 32) {
    throw new Error("TMM artifact inventory must contain 1 to 32 files.");
  }
  const artifacts: TmmArtifactEvidence[] = [];
  const artifactNames = new Set<string>();
  let totalArtifactBytes = 0;
  for (const [index, item] of raw.artifacts.entries()) {
    if (!isRecord(item)) throw new Error(`artifacts[${index}] must be an object.`);
    rejectUnknownKeys(item, ["name", "path", "size_bytes", "sha256"], `artifacts[${index}]`);
    const artifactPath = path.resolve(requireString(item.path, `artifacts[${index}].path`));
    const name = requireString(item.name, `artifacts[${index}].name`);
    if (artifactNames.has(name)) throw new Error(`artifacts[${index}] duplicates artifact name ${name}.`);
    artifactNames.add(name);
    if (!isPathWithin(outputDirReal, artifactPath) || path.basename(artifactPath) !== name) {
      throw new Error(`artifacts[${index}] escaped the TMM output directory.`);
    }
    const size = requireFiniteNumber(item.size_bytes, `artifacts[${index}].size_bytes`);
    const digest = requireString(item.sha256, `artifacts[${index}].sha256`);
    const metadata = await fs.lstat(artifactPath);
    if (!metadata.isFile() || metadata.isSymbolicLink()) {
      throw new Error(`artifacts[${index}] must be a regular non-link file.`);
    }
    const artifactReal = await fs.realpath(artifactPath);
    if (!isPathWithin(outputDirReal, artifactReal)) {
      throw new Error(`artifacts[${index}] resolved outside the TMM output directory.`);
    }
    if (
      !Number.isSafeInteger(size) ||
      size < 0 ||
      size > MAX_ARTIFACT_BYTES ||
      metadata.size !== size ||
      !/^[0-9a-f]{64}$/.test(digest)
    ) {
      throw new Error(`artifacts[${index}] metadata verification failed.`);
    }
    totalArtifactBytes += size;
    if (totalArtifactBytes > MAX_TOTAL_ARTIFACT_BYTES) {
      throw new Error("TMM artifact inventory exceeds the total-size limit.");
    }
    if ((await sha256File(artifactReal)) !== digest) {
      throw new Error(`artifacts[${index}] hash verification failed.`);
    }
    artifacts.push({ name, path: artifactReal, size_bytes: size, sha256: digest });
  }

  const targetFrequencyGHz = raw.targetFrequencyGHz === undefined || raw.targetFrequencyGHz === null
    ? undefined
    : requireFiniteNumber(raw.targetFrequencyGHz, "targetFrequencyGHz");
  if (
    targetFrequencyGHz !== undefined &&
    (
      targetFrequencyGHz <= 0 ||
      targetFrequencyGHz < frequencies[0]! ||
      targetFrequencyGHz > frequencies[frequencies.length - 1]!
    )
  ) {
    throw new Error("targetFrequencyGHz must fall within the positive frequency evidence trace.");
  }
  let layerResults: TmmSimulationResult["layerResults"];
  if (raw.layerResults !== undefined) {
    if (!Array.isArray(raw.layerResults) || raw.layerResults.length === 0 || raw.layerResults.length > 256) {
      throw new Error("layerResults must contain 1 to 256 entries.");
    }
    layerResults = raw.layerResults.map((item, index) => {
      if (!isRecord(item)) throw new Error(`layerResults[${index}] must be an object.`);
      rejectUnknownKeys(
        item,
        ["name", "is_fixed", "material_fill_fraction", "infill", "thickness_mm"],
        `layerResults[${index}]`,
      );
      const materialFillFraction = requireFiniteNumber(
        item.material_fill_fraction,
        `layerResults[${index}].material_fill_fraction`,
      );
      const legacyInfill = requireFiniteNumber(item.infill, `layerResults[${index}].infill`);
      const thicknessMm = requireFiniteNumber(item.thickness_mm, `layerResults[${index}].thickness_mm`);
      if (
        materialFillFraction < 0 ||
        materialFillFraction > 1 ||
        legacyInfill !== materialFillFraction ||
        thicknessMm <= 0
      ) {
        throw new Error(
          `layerResults[${index}] has contradictory material fill or nonpositive thickness.`,
        );
      }
      return {
        name: requireString(item.name, `layerResults[${index}].name`),
        is_fixed: requireBoolean(item.is_fixed, `layerResults[${index}].is_fixed`),
        material_fill_fraction: materialFillFraction,
        infill: legacyInfill,
        thickness_mm: thicknessMm,
      };
    });
  }

  return {
    schema: RESULT_SCHEMA,
    success,
    engine: "tmm",
    stage: raw.stage as TmmRunnerPayload["stage"],
    executionMode: "reduced_order_transfer_matrix",
    operationCompleted: true,
    scientificSuccess,
    solverExecutionVerified,
    resultSemanticsVerified,
    optimizerConverged,
    outcomeContract: outcome as TmmOutcomeContract,
    scientificScope: requireString(raw.scientificScope, "scientificScope"),
    configPath,
    configSha256,
    outputDir: outputDirReal,
    artifacts,
    plotData,
    targetFrequencyGHz,
    layerResults,
    ...(typeof raw.warning === "string" && raw.warning.trim() ? { warning: raw.warning } : {}),
  };
}

export class TmmSimulationOrchestrator {
  private readonly config: TmmSimulationOrchestratorConfig;

  constructor(config: TmmSimulationOrchestratorConfig) {
    this.config = config;
  }

  async runOptimization(
    skill: MetaClawSkillDef,
    overrides: Record<string, string>,
    logger?: Logger,
  ): Promise<TmmSimulationResult> {
    if (skill.engine !== "tmm") {
      throw new Error(`TMM orchestrator only supports TMM skills. Received ${skill.engine}.`);
    }
    if (!skill.tmm?.config_path) throw new Error(`TMM skill "${skill.key}" is missing tmm.config_path.`);

    const projectRoot = path.resolve(this.config.projectRoot);
    const runnerPath = path.resolve(this.config.runnerPath);
    const configPath = path.resolve(projectRoot, skill.tmm.config_path);
    const tmmRoot = path.resolve(projectRoot, "python", "tmm");
    const resultsRoot = path.resolve(tmmRoot, "results");
    if (
      !isPathWithin(projectRoot, runnerPath) ||
      !isPathWithin(projectRoot, configPath) ||
      !isPathWithin(projectRoot, tmmRoot)
    ) {
      throw new Error("TMM runner/config path must remain inside the MetaClaw project root.");
    }
    const [projectRootReal, runnerMetadata, configMetadata, tmmRootMetadata] = await Promise.all([
      fs.realpath(projectRoot),
      fs.lstat(runnerPath),
      fs.lstat(configPath),
      fs.lstat(tmmRoot),
    ]);
    if (
      !runnerMetadata.isFile() ||
      runnerMetadata.isSymbolicLink() ||
      !configMetadata.isFile() ||
      configMetadata.isSymbolicLink() ||
      !tmmRootMetadata.isDirectory() ||
      tmmRootMetadata.isSymbolicLink()
    ) {
      throw new Error("TMM runner/config and runtime root must be regular non-link filesystem entries.");
    }
    if (runnerMetadata.size > MAX_RUNNER_BYTES || configMetadata.size > MAX_CONFIG_BYTES) {
      throw new Error("TMM runner/config file exceeds its bounded size limit.");
    }
    const [runnerReal, configReal, tmmRootReal] = await Promise.all([
      fs.realpath(runnerPath),
      fs.realpath(configPath),
      fs.realpath(tmmRoot),
    ]);
    if (
      !isPathWithin(projectRootReal, runnerReal) ||
      !isPathWithin(projectRootReal, configReal) ||
      !isPathWithin(projectRootReal, tmmRootReal)
    ) {
      throw new Error("TMM runner/config/runtime root resolved outside the MetaClaw project root.");
    }
    try {
      const resultsMetadata = await fs.lstat(resultsRoot);
      if (!resultsMetadata.isDirectory() || resultsMetadata.isSymbolicLink()) {
        throw new Error("TMM results root must be a regular non-link directory.");
      }
      const resultsRootReal = await fs.realpath(resultsRoot);
      if (!isPathWithin(tmmRootReal, resultsRootReal)) {
        throw new Error("TMM results root resolved outside the trusted runtime root.");
      }
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }

    const started = Date.now();
    const logs: string[] = [];
    let rawResult: unknown = null;
    const overridesYaml = validateOverrides(overrides);
    const launch = buildPythonLaunch(
      runnerReal,
      this.config.condaEnv,
      this.config.pythonCommand,
      ["--config", configReal, "--overrides-yaml", overridesYaml],
    );
    const configuredTimeout = this.config.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    const timeoutMs = Math.max(1_000, Math.min(MAX_TIMEOUT_MS, configuredTimeout));

    await new Promise<void>((resolve, reject) => {
      const child = spawn(launch.command, launch.args, {
        cwd: launch.cwd,
        env: buildPythonChildEnvironment(process.env, { PYTHONUNBUFFERED: "1", PYTHONPATH: [path.join(projectRootReal, "python"), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) }),
        stdio: ["ignore", "pipe", "pipe"],
        shell: false,
        windowsHide: true,
      });
      let settled = false;
      let stderrBuffer = "";
      const stderrDecoder = new StringDecoder("utf8");

      const settleReject = (error: Error): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (!child.killed) child.kill();
        reject(error);
      };
      const appendLog = (source: "stdout" | "stderr", line: string): void => {
        const bounded = line.slice(0, MAX_LOG_LINE_CHARS);
        const formatted = `[TMM ${source}] ${bounded}`;
        if (logs.length >= MAX_LOG_LINES) logs.shift();
        logs.push(formatted);
        logger?.(formatted);
      };
      const stdout = new TmmYamlResultStream(
        value => { rawResult = value; },
        line => appendLog("stdout", line),
      );
      const consumeStderr = (text: string): void => {
        const combined = stderrBuffer + text;
        if (Buffer.byteLength(combined, "utf8") > MAX_RESULT_BYTES + MAX_LOG_LINE_CHARS) {
          settleReject(new Error("TMM stderr line exceeded the bounded stream limit."));
          return;
        }
        const lines = combined.split(/\r?\n/);
        stderrBuffer = lines.pop() ?? "";
        for (const line of lines) if (line.trim()) appendLog("stderr", line.trim());
      };

      const timer = setTimeout(() => {
        child.kill();
        settleReject(new Error(`TMM runner exceeded the ${timeoutMs} ms timeout.`));
      }, timeoutMs);
      child.stdout?.on("data", (chunk: Buffer) => {
        if (settled) return;
        try { stdout.push(chunk); }
        catch (error) { settleReject(error instanceof Error ? error : new Error(String(error))); }
      });
      child.stderr?.on("data", (chunk: Buffer) => { if (!settled) consumeStderr(stderrDecoder.write(chunk)); });
      child.on("error", (error) => settleReject(error));
      child.on("close", (code) => {
        if (settled) return;
        try { stdout.finish(); }
        catch (error) { settleReject(error instanceof Error ? error : new Error(String(error))); return; }
        consumeStderr(stderrDecoder.end());
        if (stderrBuffer.trim()) appendLog("stderr", stderrBuffer.trim());
        if (settled) return;
        clearTimeout(timer);
        if (code !== 0) {
          settleReject(new Error(`TMM runner exited with code ${String(code)}.\n${logs.slice(-25).join("\n")}`));
          return;
        }
        if (rawResult === null) {
          settleReject(new Error("TMM runner finished without returning a result payload."));
          return;
        }
        settled = true;
        resolve();
      });
    });

    const validated = await validateRunnerPayload(rawResult, configReal, resultsRoot);
    return {
      ...validated,
      skillKey: skill.key,
      skillLabel: skill.label,
      logs,
      durationMs: Date.now() - started,
    };
  }
}

/** Pure/bounded contract helpers exposed for adversarial no-process tests. */
export const tmmContractInternals = {
  isPathWithin,
  validateOverrides,
  validateRunnerPayload,
};
