import type { Logger, MetaClawFlaskBridge } from "./flask-bridge.js";
import { loads, dumps, type YamlValue } from "../utils/yaml-codec.mjs";
import type { MetaClawSkillDef } from "./skill-loader.js";
import { getSkillDefaults } from "./skill-loader.js";
import {
  FLASK_BACKED_ENGINE_IDS,
  SIMULATION_BACKEND_CATALOG,
  isFlaskBackedSimulationEngine,
  isStructuredSimulationEngine,
  type StructuredSimulationEngine,
} from "./simulation-backend-catalog.js";

const SIMULATION_OUTCOME_SCHEMA = "metaclaw.simulation-outcome/v1";

const STRUCTURED_BOOLEAN_OPTIONS: Readonly<Record<StructuredSimulationEngine, ReadonlySet<string>>> = {
  harp_v1: new Set(),
  hfss_simir: new Set(["allow_launch", "graphical"]),
  comsol: new Set([
    "allow_launch",
    "allow_external_file_access",
    "continue",
    "export_fields",
    "recover",
    "use_batch_license",
  ]),
  remcom_wireless_insite: new Set(),
  remcom_xfdtd: new Set(["allow_launch"]),
};

const STRUCTURED_NUMBER_OPTIONS: Readonly<Record<StructuredSimulationEngine, ReadonlySet<string>>> = {
  harp_v1: new Set(),
  hfss_simir: new Set([
    "max_log_bytes_per_stream",
    "preflight_timeout_seconds",
    "timeout_seconds",
  ]),
  comsol: new Set(["cores", "stop_time_seconds", "timeout_seconds"]),
  remcom_wireless_insite: new Set(["timeout_seconds"]),
  remcom_xfdtd: new Set([
    "max_log_bytes_per_stream",
    "max_output_bytes",
    "max_output_files",
    "num_threads",
    "timeout_seconds",
  ]),
};

const STRUCTURED_INTEGER_OPTIONS = new Set([
  "cores",
  "max_log_bytes_per_stream",
  "max_output_bytes",
  "max_output_files",
  "num_threads",
  "stop_time_seconds",
]);

const STRUCTURED_LIST_OPTIONS: Readonly<Record<StructuredSimulationEngine, ReadonlySet<string>>> = {
  harp_v1: new Set(),
  hfss_simir: new Set(),
  comsol: new Set(["expected_outputs"]),
  remcom_wireless_insite: new Set(["expected_outputs"]),
  remcom_xfdtd: new Set(["expected_outputs"]),
};

function coerceStructuredCliOverride(
  engine: StructuredSimulationEngine,
  key: string,
  rawValue: string,
): unknown {
  if (engine === "harp_v1") {
    if (key === "mode" && ["direct", "hybrid", "hybrid_response", "adaptive"].includes(rawValue)) {
      return rawValue;
    }
    if (key === "harp_case") {
      const value: unknown = loads(rawValue, { maxBytes: 1024 * 1024, maxDepth: 12 });
      if (value !== null && typeof value === "object" && !Array.isArray(value)) return value;
      throw new Error("harp_case must be an inline YAML mapping.");
    }
    throw new Error("HARP accepts only an inline harp_case mapping and a supported mode.");
  }
  if (STRUCTURED_LIST_OPTIONS[engine].has(key)) {
    const normalized = rawValue.trim();
    if (!normalized) return [];
    let values: unknown;
    if (normalized.startsWith("[") || normalized.startsWith("- ")) {
      try {
        values = loads(normalized, { maxBytes: 65536, maxDepth: 8 });
      } catch {
        throw new Error(`${key} must be a YAML string sequence or semicolon/newline list for ${engine}.`);
      }
    } else {
      values = normalized.split(/(?:\r?\n|;)+/).map((value) => value.trim());
    }
    if (
      !Array.isArray(values) ||
      values.length === 0 ||
      values.some((value) => typeof value !== "string" || value.trim().length === 0)
    ) {
      throw new Error(`${key} must contain one or more non-empty paths for ${engine}.`);
    }
    return values.map((value) => (value as string).trim());
  }
  if (STRUCTURED_BOOLEAN_OPTIONS[engine].has(key)) {
    const normalized = rawValue.trim().toLowerCase();
    if (normalized === "true") return true;
    if (normalized === "false") return false;
    throw new Error(`${key} must be true or false for ${engine}.`);
  }
  if (STRUCTURED_NUMBER_OPTIONS[engine].has(key)) {
    const normalized = rawValue.trim();
    const value = normalized === "" ? Number.NaN : Number(normalized);
    if (!Number.isFinite(value)) {
      throw new Error(`${key} must be a finite number for ${engine}.`);
    }
    if (STRUCTURED_INTEGER_OPTIONS.has(key) && !Number.isInteger(value)) {
      throw new Error(`${key} must be an integer for ${engine}.`);
    }
    const minimum = key === "max_log_bytes_per_stream" ? 0 : Number.EPSILON;
    if (value < minimum) {
      throw new Error(`${key} must be ${minimum === 0 ? "non-negative" : "positive"} for ${engine}.`);
    }
    return value;
  }
  return rawValue;
}

function structuredOverrides(
  engine: StructuredSimulationEngine,
  defaults: Record<string, unknown>,
  cliOverrides: Record<string, string>,
): Record<string, unknown> {
  const result: Record<string, unknown> = { ...defaults };
  for (const [key, value] of Object.entries(cliOverrides)) {
    result[key] = coerceStructuredCliOverride(engine, key, value);
  }
  return result;
}

function record(value: unknown): Record<string, unknown> | null {
  return value != null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function stringField(payload: Record<string, unknown>, ...keys: string[]): string | null {
  for (const key of keys) {
    if (typeof payload[key] === "string" && payload[key]) return payload[key] as string;
  }
  return null;
}

function booleanField(payload: Record<string, unknown>, ...keys: string[]): boolean {
  for (const key of keys) {
    if (payload[key] === true) return true;
  }
  return false;
}

type ParsedSimulationOutcome = {
  phase: string | null;
  status: string | null;
  operationCompleted: boolean;
  scientificSuccess: boolean;
};

function parseSimulationOutcome(
  payload: Record<string, unknown>,
  engine: string,
): ParsedSimulationOutcome {
  const contract = record(payload.outcome_contract);
  if (!contract || contract.schema !== SIMULATION_OUTCOME_SCHEMA) {
    throw new Error(
      `${engine} returned no recognized simulation outcome contract; scientific acceptance is refused.`,
    );
  }

  const phase = typeof contract.phase === "string" ? contract.phase : null;
  const status = typeof contract.status === "string" ? contract.status : null;
  const terminal = contract.terminal;
  const operationCompleted = contract.operation_completed;
  const scientificSuccess = contract.scientific_success;
  if (
    !phase ||
    !status ||
    typeof terminal !== "boolean" ||
    typeof operationCompleted !== "boolean" ||
    typeof scientificSuccess !== "boolean"
  ) {
    throw new Error(`${engine} returned an incomplete simulation outcome contract.`);
  }
  if (terminal && payload.success !== scientificSuccess) {
    throw new Error(
      `${engine} returned contradictory terminal success and scientific-success values.`,
    );
  }
  if ((phase === "terminal") !== terminal || (!terminal && scientificSuccess)) {
    throw new Error(`${engine} returned contradictory phase and terminal outcome fields.`);
  }
  if (
    status === "evidence_only" &&
    (phase !== "terminal" || terminal !== true || !operationCompleted || scientificSuccess)
  ) {
    throw new Error(`${engine} returned an invalid evidence-only outcome contract.`);
  }
  if (
    scientificSuccess &&
    (!booleanField(payload, "solver_execution_verified") ||
      !booleanField(payload, "result_semantics_verified"))
  ) {
    throw new Error(
      `${engine} claimed scientific success without solver and result-semantics verification.`,
    );
  }
  return { phase, status, operationCompleted, scientificSuccess };
}

export type SimulationResult = {
  skillKey: string;
  skillLabel: string;
  csvFile: string | null;
  reportDir: string | null;
  promptFile?: string | null;
  systemPrompt?: string | null;
  userPrompt?: string | null;
  engine: string;
  stage: string | null;
  executionMode: string | null;
  outcomePhase: string | null;
  outcomeStatus: string | null;
  operationCompleted: boolean;
  scientificSuccess: boolean;
  solverExecutionVerified: boolean;
  licenseCheckoutVerified: boolean;
  resultSemanticsVerified: boolean;
  artifacts: Record<string, unknown>;
  message: string | null;
  logs: string[];
  durationMs: number;
};

export class SimulationOrchestrator {
  private readonly bridge: MetaClawFlaskBridge;

  constructor(bridge: MetaClawFlaskBridge) {
    this.bridge = bridge;
  }

  async runFullSimulation(
    skill: MetaClawSkillDef,
    overrides: Record<string, string>,
    logger?: Logger,
  ): Promise<SimulationResult> {
    const engine = skill.engine ?? "hfss";
    if (!isFlaskBackedSimulationEngine(engine)) {
      throw new Error(`SimulationOrchestrator only supports Flask-backed engines (${FLASK_BACKED_ENGINE_IDS.join(", ")}). Received ${skill.engine}.`);
    }

    const started = Date.now();
    const allLogs: string[] = [];

    const logCollector: Logger = (line: string) => {
      allLogs.push(line);
      logger?.(line);
    };

    // Merge skill defaults with user overrides
    const params: Record<string, string> = {
      ...getSkillDefaults(skill),
      ...overrides,
    };

    // Validate and type structured requests before starting the local control
    // plane. Invalid CLI input must not create a server process as a side
    // effect.
    const structuredEngine = isStructuredSimulationEngine(engine) ? engine : null;
    const typedOverrides = structuredEngine
      ? structuredOverrides(structuredEngine, skill.defaults, overrides)
      : null;

    // Ensure Flask is running
    logger?.(`\n[1/4] Ensuring MetaClaw server is running...`);
    await this.bridge.ensureRunning(logCollector);

    if (structuredEngine && typedOverrides) {
      logger?.(`\n[2/2] Dispatching typed ${structuredEngine} request for "${skill.label}"...`);
      const queued = await this.bridge.postSimulation(
        {
          engine: structuredEngine,
          skillKey: skill.key,
          overrides: typedOverrides,
        },
        logCollector,
      );
      const completed = await this.bridge.pollJob(queued.jobId, logCollector);
      const payload = completed.result ?? {};
      const provenance = record(payload.provenance) ?? {};
      const artifacts = record(payload.artifacts) ?? {};
      const paths = record(payload.paths) ?? {};
      const hashes = record(payload.hashes) ?? {};
      const artifactEvidence = record(payload.artifact_evidence) ?? {};
      const evidenceFile = record(payload.evidence_file);
      const resultsDir = stringField(payload, "results_dir", "output_dir", "workspace", "run_dir");
      const outcome = parseSimulationOutcome(payload, structuredEngine);
      return {
        skillKey: skill.key,
        skillLabel: skill.label,
        engine: structuredEngine,
        csvFile: stringField(payload, "csv_file"),
        reportDir: resultsDir,
        stage: stringField(payload, "stage", "classification"),
        executionMode: stringField(payload, "execution_mode"),
        outcomePhase: outcome.phase,
        outcomeStatus: outcome.status,
        operationCompleted: outcome.operationCompleted,
        scientificSuccess: outcome.scientificSuccess,
        solverExecutionVerified:
          booleanField(payload, "solver_execution_verified") ||
          booleanField(provenance, "solver_execution_verified"),
        licenseCheckoutVerified:
          booleanField(payload, "license_checkout_verified") ||
          booleanField(provenance, "license_live_checkout_verified"),
        resultSemanticsVerified: booleanField(payload, "result_semantics_verified"),
        artifacts: {
          ...artifacts,
          ...(Object.keys(paths).length > 0 ? { paths } : {}),
          ...(Object.keys(hashes).length > 0 ? { hashes } : {}),
          ...(Object.keys(artifactEvidence).length > 0
            ? { artifactEvidence }
            : {}),
          ...(evidenceFile ? { evidenceFile } : {}),
          ...(Array.isArray(payload.outputs) ? { outputs: payload.outputs } : {}),
          ...(typeof payload.manifest_path === "string"
            ? { manifest: payload.manifest_path }
            : {}),
        },
        message: stringField(payload, "message"),
        logs: allLogs,
        durationMs: Date.now() - started,
      };
    }

    if (SIMULATION_BACKEND_CATALOG[engine].flaskProtocol === "prompt_action") {
      logger?.(`\n[2/4] Generating HFSS/PyAEDT prompt for "${skill.label}"...`);
      const promptParams = {
        ...params,
        engine: "llm_hfss",
      };
      const promptAction = await this.bridge.postAction("simulate_skill", promptParams, logCollector);
      const promptResult = await this.bridge.pollJob(promptAction.jobId, logCollector);
      const payload = promptResult.result ?? {};
      return {
        skillKey: skill.key,
        skillLabel: skill.label,
        engine,
        csvFile: null,
        reportDir: null,
        promptFile:
          typeof payload.prompt_file === "string"
            ? payload.prompt_file
            : null,
        systemPrompt:
          typeof payload.system_prompt === "string"
            ? payload.system_prompt
            : null,
        userPrompt:
          typeof payload.user_prompt === "string"
            ? payload.user_prompt
            : null,
        stage: "prompt_generated",
        executionMode: "prompt_only",
        outcomePhase: "preflight",
        outcomeStatus: "prompt_generated",
        operationCompleted: true,
        scientificSuccess: false,
        solverExecutionVerified: false,
        licenseCheckoutVerified: false,
        resultSemanticsVerified: false,
        artifacts: {},
        message: stringField(payload, "message"),
        logs: allLogs,
        durationMs: Date.now() - started,
      };
    }

    // Keep model -> solve -> report inside one Flask queue item.  Splitting
    // these phases across three jobs allowed another client to enqueue a
    // different model between phases and overwrite the backend's state.
    logger?.(`\n[2/2] Running atomic simulation transaction for "${skill.label}"...`);
    logger?.(`  Parameters:\n${dumps(params as YamlValue)}`);
    const transaction = await this.bridge.postAction(
      "simulate_skill",
      { ...params, engine },
      logCollector,
    );
    const transactionResult = await this.bridge.pollJob(transaction.jobId, logCollector);
    const payload = transactionResult.result ?? {};
    const outcome = parseSimulationOutcome(payload, engine);

    // Extract output paths from result
    let csvFile: string | null = null;
    let reportDir: string | null = null;
    if (transactionResult.result) {
      csvFile =
        typeof transactionResult.result.csv_file === "string"
          ? transactionResult.result.csv_file
          : typeof transactionResult.result.report_file === "string"
            ? transactionResult.result.report_file
            : null;
      reportDir =
        typeof transactionResult.result.report_dir === "string"
          ? transactionResult.result.report_dir
          : null;
    }

    // If csv_file is not in result, try to get it from state
    if (!csvFile) {
      try {
        const state = await this.bridge.getState();
        if (state.modeler_state?.last_report_file) {
          csvFile = state.modeler_state.last_report_file;
        }
        if (state.modeler_state?.last_report_dir) {
          reportDir = state.modeler_state.last_report_dir;
        }
      } catch {
        // best effort
      }
    }

    return {
      skillKey: skill.key,
      skillLabel: skill.label,
      engine,
      csvFile,
      reportDir,
      stage: stringField(payload, "stage") ?? "transaction_completed",
      executionMode:
        stringField(payload, "execution_mode") ?? "atomic_backend_transaction",
      outcomePhase: outcome.phase,
      outcomeStatus: outcome.status,
      operationCompleted: outcome.operationCompleted,
      scientificSuccess: outcome.scientificSuccess,
      solverExecutionVerified: booleanField(payload, "solver_execution_verified"),
      licenseCheckoutVerified: booleanField(payload, "license_checkout_verified"),
      resultSemanticsVerified: booleanField(payload, "result_semantics_verified"),
      artifacts: payload,
      message: stringField(payload, "message"),
      logs: allLogs,
      durationMs: Date.now() - started,
    };
  }
}
