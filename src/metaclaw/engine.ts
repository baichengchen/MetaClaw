import { execFile } from "node:child_process";
import { randomBytes } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { MetaClawFlaskBridge } from "./flask-bridge.js";
import { buildHfssAdviceFromCsv, buildTmmAdvice } from "./simulation-advisor.js";
import {
  createActionValidationPrompt,
  createConsoleRoutingPrompt,
  createQueueAuditPrompt,
  METACLAW_SCOPE_HINT,
  parseMetaClawQueueAuditDecision,
  parseActionValidationReply,
  queryLlm,
  truncateConsoleRoutingInput,
  type MetaClawConsolePlanTask,
  type MetaClawConsoleRoutingDecision,
  type MetaClawQueueAuditContext,
  type MetaClawQueueAuditDecision,
} from "./llm-provider.js";
import {
  buildActionFromConsoleTask,
  buildConsoleExecutionBatches,
  validateConsolePlan,
  type NormalizedConsolePlanTask,
} from "./command-plan.js";
import { sendWeChatNotification, type NotifierConfig } from "./notifier.js";
import { shutdownPersistentLocalHfWorkers } from "./local-hf-worker.js";
import { resolvePythonRuntime } from "./python-runtime.js";
import {
  DEFAULT_CANONICAL_PROJECTION_PROFILES,
  buildSimulationPlannerToolRegistry,
  isCanonicalSimulationWorkflowTool,
  parseSimulationPlannerReply,
  validateModelPlannedTasks,
} from "./simulation-planner-contract.js";
import {
  createLocalHfPlannerContext,
  localHfPlannerLaunchBlock,
  localHfQueuedTaskBlock,
  type LocalHfPlannerExecutionPolicy,
} from "./local-hf-planner-policy.js";
import {
  CanonicalWorkflowArtifactStore,
  CanonicalWorkflowDispatcher,
  type CanonicalSolveAuthorization,
} from "./canonical-workflow.js";
import { createCanonicalWorkflowHandlers } from "./canonical-control-plane.js";
import { FlaskCanonicalSolverGateway } from "./canonical-flask-gateway.js";
import {
  looksLikeExplicitMetaClawCommand,
  parseMetaClawInput,
  type MetaClawAction,
  type MetaClawProvider,
} from "./parser.js";
import {
  ACTIVE_PROVIDER_COMMAND_HINT,
  PROVIDER_OPTION_TEXT,
  resolveDefaultProviderFromEnv,
} from "./provider-config.js";
import { learnMetaClawProject, type LearnedMetaClawProject } from "./project-learning.js";
import {
  loadCustomSkills,
  removeCustomSkill,
  type MetaClawCustomSkill,
} from "./skill-registry.js";
import {
  isFlaskBackedSkill,
  isHfssSkill,
  isTmmSkill,
  isWitwinSkill,
  isOpenEmsSkill,
  isSionnaSkill,
  isLlmHfssSkill,
  loadSkillsFromDisk,
  type SimulationEngine,
  type MetaClawSkillDef,
} from "./skill-loader.js";
import { SimulationOrchestrator } from "./simulation.js";
import { TmmSimulationOrchestrator } from "./tmm-orchestrator.js";
import { PaperReproductionOrchestrator } from "../metaclaw-workflow/orchestrator.js";
import { MetaClawSimulationOperator } from "../metaclaw-workflow/simulation-operator.js";
import { IngestionAgent } from "../agents/ingestion/sweep-extractor.js";
import { DefaultLlmClient } from "../agents/shared/llm-client.js";
import { SafetyLayer } from "../security/safety-layer.js";

const OVERLAY_BACKEND_FAILURE_THRESHOLD = 2;

export type MetaClawEngineConfig = {
  projectPath: string;
  provider: MetaClawProvider;
  model?: string;
  openAiApiKey?: string;
  anthropicApiKey?: string;
  flaskScriptPath?: string;
  flaskPort?: number;
  flaskCondaEnv?: string;
  flaskPythonCommand?: string;
  tmmRunnerPath?: string;
  tmmCondaEnv?: string;
  tmmPythonCommand?: string;
  // WeChat notifications
  wechatEnabled?: boolean;
  wechatContact?: string;
  // Overlay / orchestration
  overlayEnabled?: boolean;
  overlayPort?: number;      // default 18765
  notifyIntervalMs?: number; // default 5min
  autoOpenWebUi?: boolean;
};

/**
 * Resolve the Flask runtime once for every engine consumer.
 *
 * Keeping this boundary explicit prevents the engine, notifier, and Flask
 * bridge from independently reintroducing the legacy implicit Conda default
 * after an operator selected a direct METACLAW_PYTHON executable.
 */
export function resolveEngineFlaskRuntime(
  config: Pick<MetaClawEngineConfig, "flaskCondaEnv" | "flaskPythonCommand">,
  env: NodeJS.ProcessEnv = process.env,
) {
  return resolvePythonRuntime(
    {
      condaEnv: config.flaskCondaEnv,
      pythonCommand: config.flaskPythonCommand,
    },
    env,
  );
}

export type MetaClawExecutionArtifacts = {
  csvFile?: string;
  reportDir?: string;
  /** Explicit scientific acceptance proof consumed by autonomous workers. */
  scientificEvidence?: {
    schemaVersion: "metaclaw.scientific-evidence/1.0";
    engine: SimulationEngine;
    scientificSuccess: true;
    solverExecutionVerified: true;
    resultSemanticsVerified: true;
  };
  /** Engine-native evidence retained without pretending it is an S-parameter report. */
  solverArtifacts?: Record<string, unknown>;
  /**
   * Per-task evidence for a multi-task plan. Top-level scientific evidence is
   * only populated when exactly one task produced artifacts, so callers cannot
   * accidentally treat one solver's proof as proof for the whole plan.
   */
  taskArtifacts?: Record<string, MetaClawExecutionArtifacts>;
};

type MetaClawActionResult = {
  exit: boolean;
  lines: string[];
  artifacts?: MetaClawExecutionArtifacts;
  /** Explicit internal outcome for actions that can prove completion. */
  outcome?: "success" | "failure";
  /** Internal explicit failure signal. Public callers receive `ok: false`. */
  error?: string;
};

/**
 * Public execution boundary. A resolved promise is not necessarily a
 * successful command; callers must inspect the discriminant before consuming
 * artifacts or updating persistent state.
 */
export type MetaClawExecutionResult =
  | (Omit<MetaClawActionResult, "error" | "outcome"> & { ok: true })
  | (Omit<MetaClawActionResult, "outcome"> & { ok: false; error: string });

/** Model output is intent parsing, never fabrication/print authorization. */
export function modelAuthoredFabricationBlock(
  tasks: ReadonlyArray<{ action: string; params?: Readonly<Record<string, string>> }>,
  userInstruction: string,
): string | undefined {
  const fabricationTasks = tasks.filter((task) => task.action === "fabricate");
  if (fabricationTasks.length === 0) return undefined;
  const normalized = userInstruction.normalize("NFKC").toLowerCase();
  if (
    normalized.length === 0 ||
    normalized.length > 4_096 ||
    !/\b(?:fabricat(?:e|ion)|slice|export(?:\s+(?:an?\s+)?)?(?:stl|3d model)|3d[- ]?print)\b/u.test(normalized)
  ) {
    return "A model-authored fabrication task requires explicit fabrication, slicing, STL export, or 3D-print intent in the user instruction.";
  }
  const submitsPrint = fabricationTasks.some((task) => {
    const params = task.params ?? {};
    const truthy = (value: string | undefined) => /^(?:1|true|yes|on)$/iu.test(value?.trim() ?? "");
    return truthy(params.print) ||
      truthy(params.print_current_model) ||
      Boolean((params.printer_name ?? params.printer ?? "").trim());
  });
  if (submitsPrint && !/\b(?:print|submit|send)\b/u.test(normalized)) {
    return "A model-authored physical print submission requires explicit print or submit intent in the user instruction.";
  }
  return undefined;
}

type ContractValidation = { ok: true } | { ok: false; error: string };

function validateModelPreparationResult(value: unknown): ContractValidation {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return { ok: false, error: "Model preparation returned no structured result." };
  }
  const payload = value as Record<string, unknown>;
  const contract = payload.outcome_contract;
  if (!contract || typeof contract !== "object" || Array.isArray(contract)) {
    return { ok: false, error: "Model preparation returned no outcome contract." };
  }
  const outcome = contract as Record<string, unknown>;
  const status = outcome.status;
  const valid =
    payload.success === true &&
    payload.failure === undefined &&
    payload.execution_mode === "preparation_only" &&
    payload.allow_launch === false &&
    payload.launch_attempted === false &&
    payload.solver_execution_verified === false &&
    payload.result_semantics_verified === false &&
    outcome.schema === "metaclaw.simulation-outcome/v1" &&
    outcome.phase === "preflight" &&
    typeof status === "string" &&
    status.trim().length > 0 &&
    status.length <= 128 &&
    outcome.terminal === false &&
    outcome.operation_completed === true &&
    outcome.scientific_success === false;
  return valid
    ? { ok: true }
    : {
        ok: false,
        error:
          "Model preparation result contradicted the no-launch, non-scientific preflight contract.",
      };
}

function validateMultiphysicsPreparationResult(value: unknown): ContractValidation {
  const baseValidation = validateModelPreparationResult(value);
  if (!baseValidation.ok) return baseValidation;

  const payload = value as Record<string, unknown>;
  const outcome = payload.outcome_contract as Record<string, unknown>;
  const hfssReadback = payload.hfss_readback;
  const hfssSetup = payload.hfss_setup;
  const hfssRelease = payload.hfss_release;
  const readback =
    hfssReadback && typeof hfssReadback === "object" && !Array.isArray(hfssReadback)
      ? (hfssReadback as Record<string, unknown>)
      : null;
  const setupIsEmpty =
    hfssSetup !== null &&
    typeof hfssSetup === "object" &&
    !Array.isArray(hfssSetup) &&
    Object.keys(hfssSetup as Record<string, unknown>).length === 0;
  const releaseIsEmpty =
    hfssRelease !== null &&
    typeof hfssRelease === "object" &&
    !Array.isArray(hfssRelease) &&
    Object.keys(hfssRelease as Record<string, unknown>).length === 0;
  const readbackKeysAreSafe =
    readback !== null &&
    Object.keys(readback).every((key) => ["success", "status", "warnings"].includes(key));

  const valid =
    payload.operation_completed === true &&
    payload.scientific_success === false &&
    payload.stage === "cad_and_solver_payload_prepared" &&
    payload.native_executed === false &&
    payload.status === "generated" &&
    payload.pyaedt_job_id == null &&
    payload.pyaedt_result == null &&
    setupIsEmpty &&
    releaseIsEmpty &&
    readbackKeysAreSafe &&
    readback?.success === false &&
    readback.status === "not_requested" &&
    Array.isArray(readback.warnings) &&
    outcome.status === "cad_and_solver_payload_prepared";

  return valid
    ? { ok: true }
    : {
        ok: false,
        error:
          "Multiphysics preparation response contradicted the no-launch, non-scientific contract. Native AEDT/PyAEDT results are accepted only through the canonical typed HFSS workflow.",
      };
}

export type MetaClawLogFn = (line: string) => void;

function formatDuration(ms: number): string {
  if (ms < 1000) return `${ms}ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)}s`;
  const minutes = Math.floor(ms / 60_000);
  const seconds = Math.round((ms % 60_000) / 1000);
  return `${minutes}m ${seconds}s`;
}

/** Auto-detect best available provider from env vars if none explicitly set. */
function resolveDefaultProvider(explicit: MetaClawProvider): MetaClawProvider {
  if (explicit !== "none") return explicit;
  return resolveDefaultProviderFromEnv() ?? "none";
}

function getHelpLines(hasCustomSkills: boolean): string[] {
  return [
    "MetaClaw local metasurface CLI",
    "",
    "SIMULATION:",
    "  paper reproduce <path>        Run the MetaClaw paper reproduction workflow",
    "  simulate <skill>              Run the skill through its configured engine",
    "  simulate <skill> key=val ...  Override skill parameters for its configured engine",
    "  fabricate <skill>             Export a printable 3D model and optionally submit it to Bambu",
    "  model <skill> key=val ...     Load HFSS geometry only",
    "  run simulation                Run the current HFSS solve",
    "  generate reports              Export HFSS reports from the current solve",
    "",
    "CUSTOM SKILLS (like OpenClaw):",
    "  skill add / run skill         Legacy shell skills disabled; use typed tools",
    "  skill remove <name>           Delete a custom skill",
    ...(hasCustomSkills ? [] : ["  (no custom skills registered yet)"]),
    "",
    "INFORMATION:",
    "  list skills                   Show all registered simulation + custom skills",
    "  status                        Show current HFSS and server state",
    "  learn                         Re-scan the MetaClaw project",
    "",
    "SERVER:",
    "  start flask                   Start the MetaClaw Flask server manually",
    "  stop flask                    Stop the MetaClaw Flask server",
    "  start hfss                    Start the HFSS desktop through the Flask backend",
    "  close hfss                    Close the MetaClaw-owned HFSS desktop",
    "",
    "AI ROUTING:",
    `  provider <name>               Set AI routing provider (${PROVIDER_OPTION_TEXT})`,
    "  provider none                 Disable AI routing",
    "  ask <question>                Ask the AI a direct question",
    "",
    "ORCHESTRATION:",
    "  pause                         Pause all MetaClaw activity",
    "  resume                        Resume after pause",
    "  agents                        Show agent statuses",
    "  design <description>          Start autonomous multi-agent design loop",
    "",
    "OTHER:",
    "  help                          Show this message",
    "  exit                          Quit MetaClaw",
  ];
}

export class MetaClawEngine {
  private readonly config: MetaClawEngineConfig;
  private provider: MetaClawProvider;
  private model?: string;
  private learned: LearnedMetaClawProject;
  private simulationSkills: MetaClawSkillDef[];
  private customSkills: MetaClawCustomSkill[];
  private readonly bridge: MetaClawFlaskBridge;
  private canonicalDispatcher: CanonicalWorkflowDispatcher;
  private readonly canonicalSolvers: ReadonlySet<SimulationEngine>;
  private readonly hfssOrchestrator: SimulationOrchestrator;
  private readonly tmmOrchestrator: TmmSimulationOrchestrator;
  private readonly safetyLayer: SafetyLayer;
  private readonly notifierConfig: NotifierConfig;
  private overlayServer?: import('../overlay/overlay-server.js').OverlayServer;
  private overlayStartupFailure: string | null = null;
  private paused: boolean = false;
  private overlayDebugIndex: number = 0;
  private overlayDebugTimer: NodeJS.Timeout | null = null;
  private overlayDebugSyncInFlight = false;
  private overlayBackendHealthyOnce = false;
  private overlayBackendFailureCount = 0;
  private overlayShutdownHandler: (() => void) | null = null;
  private shutdownPromise: Promise<void> | null = null;

  private constructor(
    config: MetaClawEngineConfig,
    learned: LearnedMetaClawProject,
    simulationSkills: MetaClawSkillDef[],
    customSkills: MetaClawCustomSkill[],
    bridge: MetaClawFlaskBridge,
  ) {
    this.config = config;
    this.provider = resolveDefaultProvider(config.provider);
    this.model = config.model;
    this.learned = learned;
    this.simulationSkills = simulationSkills;
    this.customSkills = customSkills;
    this.bridge = bridge;
    this.canonicalSolvers = new Set<SimulationEngine>(
      Object.entries(DEFAULT_CANONICAL_PROJECTION_PROFILES)
        .filter(([, profiles]) => Boolean(profiles?.length))
        .map(([solver]) => solver as SimulationEngine),
    );
    this.canonicalDispatcher = this.createCanonicalDispatcher(simulationSkills);
    this.hfssOrchestrator = new SimulationOrchestrator(bridge);
    this.tmmOrchestrator = new TmmSimulationOrchestrator({
      projectRoot: learned.rootPath,
      runnerPath:
        config.tmmRunnerPath?.trim() ||
        path.join(learned.rootPath, "python", "tmm", "runner.py"),
      condaEnv: config.tmmCondaEnv?.trim() || process.env.METACLAW_TMM_CONDA_ENV,
      pythonCommand: config.tmmPythonCommand?.trim() || process.env.METACLAW_TMM_PYTHON,
    });
    this.safetyLayer = new SafetyLayer();
    const flaskRuntime = resolveEngineFlaskRuntime(config);
    this.notifierConfig = {
      enabled: config.wechatEnabled ?? (process.env.METACLAW_WECHAT === "1"),
      projectRoot: learned.rootPath,
      runtimeSelection: flaskRuntime,
      wechatContact: config.wechatContact || process.env.METACLAW_WECHAT_CONTACT,
    };
  }

  private createCanonicalDispatcher(
    skills: readonly MetaClawSkillDef[],
  ): CanonicalWorkflowDispatcher {
    return new CanonicalWorkflowDispatcher(
      new CanonicalWorkflowArtifactStore(
        path.join(this.learned.rootPath, ".metaclaw", "canonical-workflows"),
      ),
      createCanonicalWorkflowHandlers(
        new FlaskCanonicalSolverGateway(this.bridge),
        skills,
      ),
    );
  }

  get webUiUrl(): string {
    return this.bridge.url;
  }

  get webUiBrowserUrl(): string {
    return this.bridge.browserUrl;
  }

  get webUiPort(): number {
    return this.bridge.port;
  }

  static async create(config: MetaClawEngineConfig): Promise<MetaClawEngine> {
    const projectPath = path.resolve(config.projectPath);
    const learned = await learnMetaClawProject(projectPath);

    const flaskScriptPath = config.flaskScriptPath?.trim() || learned.appScriptPath;
    const flaskPort =
      config.flaskPort ?? parseInt(process.env.METACLAW_FLASK_PORT ?? "8505", 10);
    const runtime = resolveEngineFlaskRuntime(config);

    const bridge = new MetaClawFlaskBridge({
      scriptPath: flaskScriptPath,
      port: flaskPort,
      runtimeSelection: runtime,
    });

    const simulationSkills = await loadSkillsFromDisk(learned.skillsPath);
    const customSkills = await loadCustomSkills(projectPath);

    const engine = new MetaClawEngine(config, learned, simulationSkills, customSkills, bridge);

    // Auto-launch Flask server and open web UI in browser (non-blocking).
    // Do not await — if Flask is unavailable, the CLI/bot still works.
    if (config.overlayEnabled) {
      try {
        const { OverlayServer } = await import('../overlay/overlay-server.js');
        const overlayPort = config.overlayPort ?? 18765;
        const overlayServer = new OverlayServer(overlayPort);
        await overlayServer.start();
        engine.overlayServer = overlayServer;
        bridge.setOverlayWindowEnvironment(overlayServer.buildFlaskWindowEnvironment());
        overlayServer.setBackendState("starting");

        overlayServer.onCommand((cmd) => {
          if (cmd.cmd === 'pause') {
            engine.paused = true;
            engine.pushStatus('MetaClaw paused via overlay.');
          } else if (cmd.cmd === 'resume') {
            engine.paused = false;
            engine.pushStatus('MetaClaw resumed via overlay.');
          } else if (cmd.cmd === 'shutdown' || cmd.cmd === 'exit') {
            engine.pushStatus('MetaClaw shutting down via overlay command.');
            if (engine.overlayShutdownHandler) {
              engine.overlayShutdownHandler();
            } else {
              engine.pushStatus('Overlay shutdown owner is not ready; request ignored.');
            }
          }
        });
        engine.startOverlayDebugSync();
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        engine.overlayStartupFailure = message || "unknown overlay startup error";
        // The command layer reports the degraded state and suppresses helpers.
      }
    }

    return engine;
  }

  /** Environment scoped to the process-owned tray/overlay helper. */
  getOverlayHelperEnvironment(): NodeJS.ProcessEnv | null {
    if (!this.overlayServer) return null;
    return this.bridge.buildUiHelperEnvironment(
      this.overlayServer.buildHelperEnvironment(process.env),
    );
  }

  getOverlayStartupFailure(): string | null {
    return this.overlayStartupFailure;
  }

  onOverlayWindowCommand(
    callback: (
      action: import('../overlay/overlay-server.js').OverlayWindowAction,
    ) => import('../overlay/overlay-server.js').OverlayWindowResult,
  ): boolean {
    if (!this.overlayServer) return false;
    this.overlayServer.onWindowCommand(callback);
    return true;
  }

  /** Delegate session shutdown to the command layer that owns all helpers. */
  onOverlayShutdownCommand(callback: () => void): boolean {
    if (!this.overlayServer) return false;
    this.overlayShutdownHandler = callback;
    return true;
  }

  async warmStartUi(logger?: MetaClawLogFn): Promise<void> {
    const flaskPort =
      this.config.flaskPort ?? parseInt(process.env.METACLAW_FLASK_PORT ?? "8505", 10);
    logger?.(`[MetaClaw] Starting Flask web UI on http://127.0.0.1:${flaskPort} ...`);
    try {
      await this.bridge.ensureRunning(logger);
      logger?.(`[MetaClaw] Web UI ready: ${this.bridge.url}`);
      if ((this.config.autoOpenWebUi ?? true) && process.platform === "win32") {
        const opener = execFile(
          "rundll32.exe",
          ["url.dll,FileProtocolHandler", this.bridge.browserUrl],
          { windowsHide: true },
        );
        opener.on("error", () => {
          // Browser launch is best-effort. Never include the capability URL
          // in an error message or command log.
        });
      }
    } catch (err) {
      logger?.(
        `[MetaClaw] Flask web UI not available: ${err instanceof Error ? err.message : String(err)}`,
      );
      logger?.(`[MetaClaw] CLI still works. Type 'help' for commands.`);
    }
  }

  private findSkill(key: string): MetaClawSkillDef | undefined {
    const lower = key.toLowerCase();
    return this.simulationSkills.find((skill) => skill.key.toLowerCase() === lower);
  }

  private getImplementedSkills(): MetaClawSkillDef[] {
    return this.simulationSkills.filter((skill) => skill.implemented !== false);
  }

  private findCustomSkill(name: string): MetaClawCustomSkill | undefined {
    return this.customSkills.find((s) => s.name === name.toLowerCase());
  }

  private async notify(message: string, logger?: MetaClawLogFn): Promise<void> {
    if (!this.notifierConfig.enabled) return;
    const result = await sendWeChatNotification(message, this.notifierConfig);
    if (result.sent) {
      logger?.("[WeChat] Notification sent.");
    } else if (result.error) {
      logger?.(`[WeChat] Notification failed: ${result.error}`);
    }
  }

  pushStatus(msg: string): void {
    if (this.overlayServer) {
      try {
        this.overlayServer.pushMessage(msg);
      } catch {
        // overlay not reachable — ignore
      }
    }
  }

  private markOverlayBackendHealthy(): void {
    if (!this.overlayServer) {
      return;
    }
    this.overlayBackendHealthyOnce = true;
    this.overlayBackendFailureCount = 0;
    this.overlayServer.setBackendState("online");
  }

  private markOverlayBackendUnavailable(): void {
    if (!this.overlayServer) {
      return;
    }
    if (!this.overlayBackendHealthyOnce) {
      this.overlayServer.setBackendState("starting");
      return;
    }
    this.overlayBackendFailureCount += 1;
    if (this.overlayBackendFailureCount === OVERLAY_BACKEND_FAILURE_THRESHOLD) {
      this.overlayServer.pushMessage("Flask backend unreachable. Closing overlay window.");
      this.overlayServer.setBackendState("offline");
    }
  }

  private startOverlayDebugSync(): void {
    if (!this.overlayServer || this.overlayDebugTimer) {
      return;
    }

    const pump = (): void => {
      if (this.overlayDebugSyncInFlight || !this.overlayServer) {
        return;
      }
      this.overlayDebugSyncInFlight = true;
      void this.bridge
        .getDebugLog(this.overlayDebugIndex)
        .then((payload) => {
          this.markOverlayBackendHealthy();
          const lines = Array.isArray(payload.lines) ? payload.lines : [];
          for (const line of lines) {
            if (typeof line === "string" && line.trim()) {
              this.overlayServer?.pushMessage(line);
            }
          }
          if (typeof payload.next_index === "number") {
            this.overlayDebugIndex = payload.next_index;
          } else {
            this.overlayDebugIndex += lines.length;
          }
        })
        .catch(async () => {
          const healthy = await this.bridge.isHealthy();
          if (healthy) {
            this.markOverlayBackendHealthy();
            return;
          }
          this.markOverlayBackendUnavailable();
        })
        .finally(() => {
          this.overlayDebugSyncInFlight = false;
        });
    };

    pump();
    this.overlayDebugTimer = setInterval(pump, 2_000);
  }

  async shutdown(): Promise<void> {
    if (this.shutdownPromise) {
      return this.shutdownPromise;
    }

    this.shutdownPromise = (async () => {
      if (this.overlayDebugTimer) {
        clearInterval(this.overlayDebugTimer);
        this.overlayDebugTimer = null;
      }

      try {
        await this.bridge.shutdown();
      } finally {
        await shutdownPersistentLocalHfWorkers();
        await this.overlayServer?.stop();
      }
    })();

    return this.shutdownPromise;
  }

  private formatStatusLines(): string[] {
    const implemented = this.getImplementedSkills();
    const hfssCount = implemented.filter(isHfssSkill).length;
    const tmmCount = implemented.filter(isTmmSkill).length;
    const witwinCount = implemented.filter(isWitwinSkill).length;
    const openEmsCount = implemented.filter(isOpenEmsSkill).length;
    const sionnaCount = implemented.filter(isSionnaSkill).length;
    const llmHfssCount = implemented.filter(isLlmHfssSkill).length;
    const hfssSimirCount = implemented.filter((skill) => skill.engine === "hfss_simir").length;
    const comsolCount = implemented.filter((skill) => skill.engine === "comsol").length;
    const remcomCount = implemented.filter(
      (skill) => skill.engine === "remcom_wireless_insite",
    ).length;
    const xfdtdCount = implemented.filter(
      (skill) => skill.engine === "remcom_xfdtd",
    ).length;
    return [
      "MetaClaw status:",
      `  Project:         ${this.learned.rootPath}`,
      `  App script:      ${this.learned.appScriptPath}`,
      `  Provider:        ${this.provider}${this.model ? ` (${this.model})` : ""}`,
      `  Capabilities:    ${this.learned.capabilities.join(", ")}`,
      `  Simulation skills:${this.simulationSkills.length} (${implemented.length} implemented)`,
      `  Engine routes:   HFSS=${hfssCount} HFSS-SimIR=${hfssSimirCount} TMM=${tmmCount} Witwin=${witwinCount} OpenEMS=${openEmsCount} Sionna=${sionnaCount} LLM-HFSS=${llmHfssCount} COMSOL=${comsolCount} Remcom-WI=${remcomCount} XFdtd=${xfdtdCount}`,
      "  Runtime status:  Registered route counts do not authorize solver execution; see Web UI engine health/preflight.",
      `  Custom skills:   ${this.customSkills.length}`,
      `  WeChat notify:   ${this.notifierConfig.enabled ? "enabled" : "disabled (set METACLAW_WECHAT=1 in .env)"}`,
      "",
      "  Run `list skills` to see registered simulation routes.",
    ];
  }

  private formatSkillLines(): string[] {
    const lines: string[] = ["Registered MetaClaw simulation skills:", ""];
    const implemented = this.simulationSkills.filter((skill) => skill.implemented !== false);
    const catalogued = this.simulationSkills.filter((skill) => skill.implemented === false);
    const implementedHfss = implemented.filter(isHfssSkill);
    const implementedTmm = implemented.filter(isTmmSkill);
    const implementedWitwin = implemented.filter(isWitwinSkill);
    const implementedOpenEms = implemented.filter(isOpenEmsSkill);
    const implementedSionna = implemented.filter(isSionnaSkill);
    const implementedLlmHfss = implemented.filter(isLlmHfssSkill);
    const implementedHfssSimir = implemented.filter((skill) => skill.engine === "hfss_simir");
    const implementedComsol = implemented.filter((skill) => skill.engine === "comsol");
    const implementedRemcom = implemented.filter(
      (skill) => skill.engine === "remcom_wireless_insite",
    );
    const implementedXfdtd = implemented.filter(
      (skill) => skill.engine === "remcom_xfdtd",
    );

    const showSection = (label: string, skills: MetaClawSkillDef[], freqKey = "frequency_ghz") => {
      if (skills.length === 0) return;
      lines.push("");
      lines.push(`  ${label}:`);
      for (const skill of skills) {
        const freq =
          skill.defaults[freqKey] != null ? ` @ ${String(skill.defaults[freqKey])} GHz` : "";
        lines.push(`    simulate ${skill.key.padEnd(20)} - ${skill.label}${freq}`);
      }
    };

    showSection("HFSS SIMULATION (registered; exact-build preflight required)", implementedHfss);
    showSection("TMM OPTIMIZATION (registered; runtime checked at execution)", implementedTmm, "target_freq_ghz");
    showSection("WITWIN SIMULATION (registered; runtime checked at execution)", implementedWitwin);
    showSection("OPENEMS FDTD (registered; runtime checked at execution)", implementedOpenEms);
    showSection("SIONNA RT (registered; reviewed scene profile required)", implementedSionna);
    showSection("LLM HFSS PROMPT GENERATORS (registered; output is not solver evidence)", implementedLlmHfss);
    showSection("HFSS SIMIR (preflight by default; explicit launch required)", implementedHfssSimir);
    showSection("COMSOL MULTIPHYSICS (evidence-only until model validation)", implementedComsol);
    showSection("REMCOM WIRELESS INSITE (exact qualified native project required)", implementedRemcom);
    showSection("REMCOM XFDTD (generated Simulation/Run input required)", implementedXfdtd);

    if (this.customSkills.length > 0) {
      lines.push("");
      lines.push("  CUSTOM SKILLS:");
      for (const skill of this.customSkills) {
        lines.push(`    [disabled] ${skill.name.padEnd(18)} - ${skill.description}`);
        lines.push("              command hidden; migrate to a typed tool before use");
      }
    }

    if (catalogued.length > 0) {
      lines.push("");
      lines.push("  CATALOGUED (not yet implemented):");
      for (const skill of catalogued) {
        lines.push(`    [planned] ${skill.key.padEnd(18)} - ${skill.label} (${skill.engine})`);
      }
    }

    lines.push("");
    lines.push("  Legacy shell-command skills are catalogued but cannot execute; migrate them to typed tools.");
    return lines;
  }

  private async runSimulate(
    action: Extract<MetaClawAction, { type: "simulate" }>,
    logger?: MetaClawLogFn,
  ): Promise<MetaClawActionResult> {
    const skill = this.findSkill(action.skillKey);
    if (!skill) {
      const available = this.simulationSkills.map((entry) => entry.key).join(", ");
      return {
        exit: false,
        outcome: "failure",
        error: `Unknown skill: ${action.skillKey}`,
        lines: [
          `Unknown skill: "${action.skillKey}"`,
          `Available skills: ${available || "(none loaded)"}`,
          "Run `list skills` for details.",
        ],
      };
    }
    if (skill.implemented === false) {
      return {
        exit: false,
        outcome: "failure",
        error: `Skill ${action.skillKey} is not implemented`,
        lines: [
          `Skill "${action.skillKey}" is catalogued but not yet implemented.`,
          `Try one of: ${this.getImplementedSkills().map((entry) => entry.key).join(", ")}`,
        ],
      };
    }

    const requestedEngine = action.params.engine?.trim().toLowerCase();
    const reviewedEngines = skill.engines ?? [skill.engine];
    if (
      requestedEngine &&
      !reviewedEngines.includes(requestedEngine as SimulationEngine)
    ) {
      return {
        exit: false,
        outcome: "failure",
        error: `Skill ${skill.key} has no reviewed ${requestedEngine} projection`,
        lines: [
          `Simulation refused: "${skill.key}" has no reviewed ${requestedEngine} projection.`,
          `Reviewed engines: ${reviewedEngines.join(", ")}.`,
          "Choose a solver-specific canonical skill or add and certify an explicit projection profile.",
        ],
      };
    }
    const selectedEngine = (requestedEngine || skill.engine) as SimulationEngine;
    const selectedSkill: MetaClawSkillDef =
      selectedEngine === skill.engine ? skill : { ...skill, engine: selectedEngine };
    const simulationParams = { ...action.params };
    delete simulationParams.engine;

    if (selectedSkill.execution_interface === "canonical_control_plane") {
      const compiler = selectedSkill.canonical_compiler;
      if (!compiler) {
        return {
          exit: false,
          outcome: "failure",
          error: `Canonical skill ${selectedSkill.key} has no validated compiler binding.`,
          lines: [
            `Simulation refused: canonical skill "${selectedSkill.key}" has no validated compiler binding.`,
          ],
        };
      }
      const solver = compiler.solver;
      const constructId = "canonical_construct";
      const validateId = "canonical_validate";
      const negotiateId = "solver_negotiate";
      const projectId = "solver_project";
      const preflightId = "solver_preflight";
      const solveId = "solver_solve";
      const decision: MetaClawConsoleRoutingDecision = {
        disposition: "plan",
        reply: `Executing registered canonical workflow for ${selectedSkill.label}.`,
        confidence: "high",
        reason: "Deterministic explicit simulate command for a canonical skill.",
        relevance: "relevant",
        domain:
          solver === "comsol" ? "multiphysics" : solver === "hfss" ? "hfss" : "metasurface",
        skill: selectedSkill.key,
        skill_available: true,
        activity: "active",
        requested_actions: ["simulate"],
        is_modification: false,
        parameters: simulationParams,
        tasks: [
          {
            id: constructId,
            action: "canonical_model_construct",
            skill: selectedSkill.key,
            params: simulationParams,
            depends_on: [],
          },
          {
            id: validateId,
            action: "canonical_model_validate",
            depends_on: [constructId],
          },
          {
            id: negotiateId,
            action: "solver_capabilities_negotiate",
            solver,
            projection_profile: compiler.projection_profile,
            depends_on: [validateId],
          },
          {
            id: projectId,
            action: "solver_project_generate",
            solver,
            depends_on: [validateId, negotiateId],
          },
          {
            id: preflightId,
            action: "solver_preflight",
            solver,
            depends_on: [projectId],
          },
          {
            id: solveId,
            action: "solver_solve",
            solver,
            depends_on: [projectId, preflightId],
          },
          {
            id: "solver_results",
            action: "solver_results_inspect",
            solver,
            depends_on: [solveId],
          },
        ],
      };
      return this.executeCanonicalConsolePlan(
        "[deterministic canonical command]",
        decision,
        `simulate ${selectedSkill.key}`,
        logger,
      );
    }

    try {
      if (isFlaskBackedSkill(selectedSkill)) {
        const engineTag = selectedSkill.engine ?? "hfss";
        const result = await this.hfssOrchestrator.runFullSimulation(
          selectedSkill,
          simulationParams,
          logger,
        );
        const promptOnly = isLlmHfssSkill(selectedSkill);
        const structuredEngine =
          engineTag === "hfss_simir" ||
          engineTag === "comsol" ||
          engineTag === "remcom_wireless_insite" ||
          engineTag === "remcom_xfdtd";
        const hfssStyleReport = ["hfss", "witwin", "openems"].includes(engineTag);
        const advice =
          !promptOnly && result.scientificSuccess && hfssStyleReport && result.csvFile != null
            ? await buildHfssAdviceFromCsv(result.csvFile, {
                targetFrequencyGHz:
                  Number.parseFloat(action.params.frequency_ghz ?? "") ||
                  (typeof skill.defaults.frequency_ghz === "number"
                    ? skill.defaults.frequency_ghz
                    : undefined),
                cellWidthMm: Number.parseFloat(action.params.cell_width ?? "") ||
                  (typeof skill.defaults.cell_width === "number" ? skill.defaults.cell_width : undefined),
                cellHeightMm: Number.parseFloat(action.params.cell_height ?? "") ||
                  (typeof skill.defaults.cell_height === "number" ? skill.defaults.cell_height : undefined),
                outputDir: result.reportDir,
              })
            : null;

        let completionLabel: string;
        if (promptOnly) {
          completionLabel = "HFSS prompt generated";
        } else if (result.scientificSuccess) {
          completionLabel = "Scientifically accepted simulation complete";
        } else if (
          structuredEngine &&
          result.outcomePhase === "preflight" &&
          result.operationCompleted &&
          !result.scientificSuccess
        ) {
          completionLabel = "Preflight completed (simulation not executed or scientifically accepted)";
        } else if (result.outcomeStatus === "evidence_only" && result.operationCompleted) {
          completionLabel = "Execution evidence retained (scientific outcome not accepted)";
        } else if (result.solverExecutionVerified) {
          completionLabel = "Solver-verified simulation complete";
        } else if (structuredEngine) {
          completionLabel = "Execution evidence retained (solver semantics unverified)";
        } else {
          completionLabel = "Simulation pipeline finished (solver verification absent)";
        }

        const lines: string[] = [
          "",
          `${completionLabel}: ${result.skillLabel} [${engineTag}]`,
          `  Duration: ${formatDuration(result.durationMs)}`,
        ];
        if (promptOnly) {
          if (result.promptFile) lines.push(`  Prompt file: ${result.promptFile}`);
          lines.push("  HFSS solve not run; this skill generates the constrained PyAEDT prompt.");
        } else if (hfssStyleReport) {
          if (result.csvFile) lines.push(`  S-param CSV: ${result.csvFile}`);
          else lines.push("  (CSV path not returned - check python/simulation/results/reports/)");
          if (result.reportDir) lines.push(`  Report dir: ${result.reportDir}`);
        } else {
          if (result.stage) lines.push(`  Stage: ${result.stage}`);
          if (result.executionMode) lines.push(`  Execution mode: ${result.executionMode}`);
          if (result.reportDir) lines.push(`  Evidence dir: ${result.reportDir}`);
          if (result.message) lines.push(`  Detail: ${result.message}`);
          const artifactKeys = Object.keys(result.artifacts);
          if (artifactKeys.length > 0) {
            lines.push(`  Retained artifacts: ${artifactKeys.slice(0, 8).join(", ")}`);
          }
        }
        if (!promptOnly) {
          lines.push(
            `  Solver execution verified: ${result.solverExecutionVerified ? "yes" : "no"}`,
            `  License checkout verified: ${result.licenseCheckoutVerified ? "yes" : "no"}`,
            `  Result semantics verified: ${result.resultSemanticsVerified ? "yes" : "no"}`,
          );
        }
        if (advice) {
          lines.push("");
          lines.push(advice.headline + ":");
          lines.push(...advice.lines.map((line) => `  ${line}`));
        }

        await this.notify(
          `MetaClaw: ${completionLabel.toLowerCase()} - ${result.skillLabel} [${engineTag}] (${formatDuration(result.durationMs)}).` +
            (!promptOnly && result.csvFile ? " CSV saved." : ""),
          logger,
        );
        this.pushStatus(`${completionLabel}: ${result.skillLabel} [${engineTag}] (${formatDuration(result.durationMs)})`);
        const scientificOutcomeAccepted = promptOnly || result.scientificSuccess;
        return {
          exit: false,
          outcome: scientificOutcomeAccepted ? "success" : "failure",
          ...(scientificOutcomeAccepted
            ? {}
            : {
                error:
                  "Scientific simulation outcome was not accepted; operational evidence was retained for review.",
              }),
          lines,
          artifacts: {
            ...(result.csvFile ? { csvFile: result.csvFile } : {}),
            ...(result.reportDir ? { reportDir: result.reportDir } : {}),
            ...(result.scientificSuccess &&
            result.solverExecutionVerified &&
            result.resultSemanticsVerified
              ? {
                  scientificEvidence: {
                    schemaVersion: "metaclaw.scientific-evidence/1.0" as const,
                    engine: engineTag,
                    scientificSuccess: true as const,
                    solverExecutionVerified: true as const,
                    resultSemanticsVerified: true as const,
                  },
                }
              : {}),
            ...(Object.keys(result.artifacts).length > 0
              ? { solverArtifacts: result.artifacts }
              : {}),
          },
        };
      }

      const result = await this.tmmOrchestrator.runOptimization(
        selectedSkill,
        simulationParams,
        logger,
      );
      const advice = result.scientificSuccess
        ? await buildTmmAdvice(result.plotData, {
            targetFrequencyGHz:
              Number.parseFloat(action.params.target_freq_ghz ?? "") ||
              result.targetFrequencyGHz ||
              (typeof skill.defaults.target_freq_ghz === "number"
                ? skill.defaults.target_freq_ghz
                : undefined),
            outputDir: result.outputDir,
          })
        : null;

      const lines: string[] = [
        "",
        result.scientificSuccess
          ? `TMM reduced-order optimization scientifically accepted: ${result.skillLabel}`
          : `TMM candidate retained without scientific acceptance: ${result.skillLabel}`,
        `  Duration: ${formatDuration(result.durationMs)}`,
        `  Method:   1-D stratified transfer-matrix reduced-order model (not 3-D full-wave)`,
        `  Outcome:  ${result.outcomeContract.status}`,
        `  Config:   ${result.configPath}`,
        `  Output:   ${result.outputDir}`,
      ];
      if (result.warning) lines.push(`  Warning:  ${result.warning}`);
      if (result.layerResults?.length) {
        lines.push("  Layers:");
        for (const layer of result.layerResults) {
          lines.push(
            `    ${layer.name}: material fill=${layer.material_fill_fraction.toFixed(3)}, thickness=${layer.thickness_mm.toFixed(3)} mm${
              layer.is_fixed ? " (fixed)" : ""
            }`,
          );
        }
      }
      if (advice) {
        lines.push("");
        lines.push(advice.headline + ":");
        lines.push(...advice.lines.map((line) => `  ${line}`));
      }

      await this.notify(
        result.scientificSuccess
          ? `MetaClaw: TMM reduced-order optimization accepted - ${result.skillLabel} (${formatDuration(result.durationMs)}).`
          : `MetaClaw: non-converged TMM candidate retained without scientific acceptance - ${result.skillLabel}.`,
        logger,
      );
      this.pushStatus(
        result.scientificSuccess
          ? `TMM reduced-order optimization accepted: ${result.skillLabel} (${formatDuration(result.durationMs)})`
          : `TMM candidate retained (not scientifically accepted): ${result.skillLabel}`,
      );
      return {
        exit: false,
        lines,
        outcome: result.scientificSuccess ? "success" : "failure",
        ...(result.scientificSuccess
          ? {}
          : { error: "TMM optimizer did not converge; retained artifacts are evidence only." }),
        artifacts: {
          ...(result.scientificSuccess &&
          result.solverExecutionVerified &&
          result.resultSemanticsVerified
            ? {
                scientificEvidence: {
                  schemaVersion: "metaclaw.scientific-evidence/1.0" as const,
                  engine: "tmm" as const,
                  scientificSuccess: true as const,
                  solverExecutionVerified: true as const,
                  resultSemanticsVerified: true as const,
                },
              }
            : {}),
          solverArtifacts: {
            outputDir: result.outputDir,
            configPath: result.configPath,
            tmmArtifacts: result.artifacts,
            outcomeContract: result.outcomeContract,
          },
        },
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      await this.notify(`MetaClaw: simulation FAILED - ${skill.label}. ${msg}`, logger);
      return {
        exit: false,
        outcome: "failure",
        lines: [`Simulation failed: ${msg}`],
        error: msg,
      };
    }
  }

  private async runDirectHfssAction(
    actionName: "start_hfss" | "close_hfss" | "run_simulation" | "generate_reports",
    logger?: MetaClawLogFn,
  ): Promise<MetaClawActionResult> {
    try {
      await this.bridge.ensureRunning(logger);
      const queued = await this.bridge.postAction(actionName, {}, logger);
      const result = await this.bridge.pollJob(queued.jobId, logger);

      const lines: string[] = [`HFSS action complete: ${actionName}`];
      if (result.result?.message && typeof result.result.message === "string") {
        lines.push(`  ${result.result.message}`);
      }
      if (typeof result.result?.csv_file === "string") {
        lines.push(`  CSV: ${result.result.csv_file}`);
      }
      if (typeof result.result?.report_dir === "string") {
        lines.push(`  Report dir: ${result.result.report_dir}`);
      }
      return { exit: false, outcome: "success", lines };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return {
        exit: false,
        outcome: "failure",
        error: message,
        lines: [`HFSS action failed (${actionName}): ${message}`],
      };
    }
  }

  private async runMultiphysicsGeneration(
    action: Extract<MetaClawAction, { type: "multiphysics_generate" }>,
    logger?: MetaClawLogFn,
  ): Promise<MetaClawActionResult> {
    try {
      await this.bridge.ensureRunning(logger);
      const payload = await this.bridge.runMultiphysicsGeneration(
        action.description,
        action.llmResponse,
        logger,
      );
      if (payload.success !== true) {
        const message = String(payload.error ?? "unknown error");
        return {
          exit: false,
          outcome: "failure",
          error: message,
          lines: [`Multiphysics generation failed: ${message}`],
        };
      }

      const validation = validateMultiphysicsPreparationResult(payload);
      if (!validation.ok) {
        return {
          exit: false,
          outcome: "failure",
          error: validation.error,
          lines: [`Multiphysics preparation rejected: ${validation.error}`],
        };
      }

      const cad =
        payload.cad && typeof payload.cad === "object"
          ? (payload.cad as Record<string, unknown>)
          : {};
      const files =
        cad.files && typeof cad.files === "object"
          ? (cad.files as Record<string, unknown>)
          : {};
      const lines = [
        "Multiphysics CAD and solver-input payload prepared; no AEDT/PyAEDT project was imported or queued.",
      ];
      const source =
        typeof payload.source === "string" && payload.source
          ? payload.source
          : typeof payload.llm_response_source === "string"
          ? payload.llm_response_source
          : "";
      const fallbackUsed = payload.deterministic_fallback_used === true;
      if (source) {
        lines.push(`  Source: ${source}`);
      }
      lines.push(
        `  Recovery: ${
          fallbackUsed
            ? "Recovered with deterministic fallback"
            : "LLM output accepted"
        }`,
      );
      const selectedSkill =
        payload.selected_skill && typeof payload.selected_skill === "object"
          ? (payload.selected_skill as Record<string, unknown>)
          : {};
      if (typeof selectedSkill.title === "string" && selectedSkill.title) {
        lines.push(`  Design rule: ${selectedSkill.title}`);
      } else if (typeof selectedSkill.key === "string" && selectedSkill.key) {
        lines.push(`  Design rule: ${selectedSkill.key}`);
      }
      if (typeof selectedSkill.paper_path === "string" && selectedSkill.paper_path) {
        lines.push(`  Source paper: ${selectedSkill.paper_path}`);
      } else if (typeof selectedSkill.paper_file === "string" && selectedSkill.paper_file) {
        lines.push(`  Source paper: ${selectedSkill.paper_file}`);
      }
      const matchedKeywords = Array.isArray(payload.matched_keywords)
        ? payload.matched_keywords.map((item) => String(item)).filter(Boolean)
        : [];
      if (matchedKeywords.length > 0) {
        lines.push(`  Matched keywords: ${matchedKeywords.slice(0, 8).join(", ")}`);
      }
      const formulas = Array.isArray(payload.extracted_formulas)
        ? (payload.extracted_formulas as Record<string, unknown>[])
        : [];
      if (formulas.length > 0) {
        lines.push("  Extracted formulas:");
        for (const formula of formulas.slice(0, 4)) {
          const expression = String(formula.expression ?? formula.name ?? "").trim();
          if (expression) lines.push(`    - ${expression}`);
        }
      }
      const derived =
        payload.derived_parameters && typeof payload.derived_parameters === "object"
          ? (payload.derived_parameters as Record<string, unknown>)
          : {};
      if (Object.keys(derived).length > 0) {
        const wavelength = Number(derived.wavelength_mm);
        lines.push(
          `  Derived: frequency=${String(derived.frequency_ghz ?? "")} GHz` +
            (Number.isFinite(wavelength) ? `, wavelength=${wavelength.toFixed(3)} mm` : "") +
            `, travel=${String(derived.travel_distance_mm ?? "")} mm`,
        );
      }
      const workflowTrace = Array.isArray(payload.workflow_trace)
        ? (payload.workflow_trace as Record<string, unknown>[])
        : [];
      if (workflowTrace.length > 0) {
        lines.push("  Workflow trace:");
        for (const item of workflowTrace.slice(0, 12)) {
          const step = String(item.step ?? "").trim();
          const status = String(item.status ?? "").trim();
          const description = String(item.description ?? "").trim();
          if (step) {
            lines.push(`    - ${step}${status ? ` [${status}]` : ""}${description ? `: ${description}` : ""}`);
          }
        }
      }
      const cadPayloadShape =
        typeof payload.normalized_cad_shape === "string" && payload.normalized_cad_shape
          ? payload.normalized_cad_shape
          : typeof payload.cad_payload_shape === "string" && payload.cad_payload_shape
          ? payload.cad_payload_shape
          : "";
      const generatedShape =
        typeof payload.generated_cad_shape === "string" && payload.generated_cad_shape
          ? payload.generated_cad_shape
          : typeof cad.shape === "string"
          ? cad.shape
          : "";
      if (cadPayloadShape && generatedShape && cadPayloadShape !== generatedShape) {
        lines.push(`  CAD shape: ${cadPayloadShape} -> generated ${generatedShape}`);
      } else if (cadPayloadShape || generatedShape) {
        lines.push(`  CAD shape: ${cadPayloadShape || generatedShape}`);
      }
      const stepFile =
        typeof cad.step_file === "string" ? cad.step_file : String(files.step ?? "");
      const stlFile = typeof cad.stl_file === "string" ? cad.stl_file : String(files.stl ?? "");
      if (stepFile) {
        lines.push(`  STEP: ${stepFile}`);
      }
      if (stlFile) {
        lines.push(`  STL:  ${stlFile}`);
      }
      if (typeof payload.pyaedt_payload_file === "string" && payload.pyaedt_payload_file) {
        lines.push(`  Solver-input payload (review only): ${payload.pyaedt_payload_file}`);
      }
      const warnings = Array.isArray(payload.warnings)
        ? payload.warnings.map((warning) => String(warning)).filter(Boolean)
        : [];
      if (warnings.length > 0) {
        lines.push("  Notes:");
        for (const warning of warnings.slice(0, 5)) {
          lines.push(`    - ${warning}`);
        }
        if (warnings.length > 5) {
          lines.push(`    - ${warnings.length - 5} more note(s) omitted`);
        }
      }
      return { exit: false, outcome: "success", lines };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return {
        exit: false,
        outcome: "failure",
        error: message,
        lines: [`Multiphysics generation failed: ${message}`],
      };
    }
  }

  private async runDirectHfssModel(
    action: Extract<MetaClawAction, { type: "hfss_model" }>,
    logger?: MetaClawLogFn,
  ): Promise<MetaClawActionResult> {
    const skill = this.findSkill(action.skillKey);
    if (!skill) {
      return {
        exit: false,
        outcome: "failure",
        error: `Unknown skill: ${action.skillKey}`,
        lines: [`Unknown skill: "${action.skillKey}"`, "Run `list skills` for details."],
      };
    }
    if (!isFlaskBackedSkill(skill)) {
      return {
        exit: false,
        outcome: "failure",
        error: `Skill ${action.skillKey} is not valid for model-only execution.`,
        lines: [
          `Skill "${action.skillKey}" uses the ${skill.engine} engine.`,
          "Model-only execution is only valid for Flask-backed skills (HFSS, Witwin, OpenEMS).",
        ],
      };
    }

    try {
      await this.bridge.ensureRunning(logger);
      const params = {
        ...Object.fromEntries(
          Object.entries(skill.defaults)
            .filter(([, value]) => value != null)
            .map(([key, value]) => [key, String(value)]),
        ),
        ...action.params,
        pattern_type: skill.key,
      };
      const queued = await this.bridge.postAction("model_unit_cell", params, logger);
      const result = await this.bridge.pollJob(queued.jobId, logger);
      const validation = validateModelPreparationResult(result.result);
      return {
        exit: false,
        outcome: validation.ok ? "success" : "failure",
        ...(validation.ok ? {} : { error: validation.error }),
        lines: [
          `${skill.engine ?? "hfss"} model preparation response: ${skill.label}`,
          ...(typeof result.result?.message === "string" ? [`  ${result.result.message}`] : []),
          ...(!validation.ok ? [`  Rejected: ${validation.error}`] : []),
        ],
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return {
        exit: false,
        outcome: "failure",
        error: message,
        lines: [`Model preparation action failed: ${message}`],
      };
    }
  }

  private async runPaperReproduce(
    action: Extract<MetaClawAction, { type: "paper_reproduce" }>,
    logger?: MetaClawLogFn,
  ): Promise<MetaClawActionResult> {
    const resolvedPaperPath = path.isAbsolute(action.paperPath)
      ? action.paperPath
      : path.resolve(this.learned.rootPath, action.paperPath);

    if (!fs.existsSync(resolvedPaperPath)) {
      return {
        exit: false,
        outcome: "failure",
        error: "The requested paper file does not exist.",
        lines: [
          `Paper file not found: ${resolvedPaperPath}`,
          "Use an absolute path or a path relative to the current MetaClaw project root.",
        ],
      };
    }

    // ── Phase-2 ingestion preflight ────────────────────────────────────────
    // Run the IngestionAgent first to surface the parameter sweep the
    // paper describes. Failures are non-fatal — the existing
    // reproduction workflow runs regardless.
    const ingestionLines: string[] = [];
    try {
      const ingestionLlm = new DefaultLlmClient({
        provider: this.provider,
        model: this.model,
        openAiApiKey: this.config.openAiApiKey,
        anthropicApiKey: this.config.anthropicApiKey,
      });
      const ingestion = new IngestionAgent(ingestionLlm);
      const sweep = await ingestion.extractFromPdf(resolvedPaperPath, (line) => {
        logger?.(line);
        ingestionLines.push(line);
      });
      ingestionLines.push(
        `[Ingestion] Sweep ready: ${sweep.combinations.length} combinations across ${sweep.descriptor.axes.length} axis/axes.`,
      );
      for (const axis of sweep.descriptor.axes) {
        ingestionLines.push(
          `[Ingestion]   ${axis.kind}/${axis.name}: ${axis.values.length} value(s)` +
            (axis.unit ? ` [${axis.unit}]` : ""),
        );
      }
      if (sweep.truncated) {
        ingestionLines.push(
          `[Ingestion] WARNING: sweep truncated from ${sweep.totalCombinationCount} → ${sweep.combinations.length} (cap reached).`,
        );
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      ingestionLines.push(`[Ingestion] Sweep extraction skipped: ${msg}`);
    }

    try {
      this.pushStatus(`Starting paper workflow: ${path.basename(resolvedPaperPath)}`);
      const paperOrchestrator = new PaperReproductionOrchestrator({
        projectRoot: this.learned.rootPath,
        skills: this.simulationSkills.filter(isFlaskBackedSkill),
        simulationOperator: new MetaClawSimulationOperator((skill, overrides, log) =>
          this.hfssOrchestrator.runFullSimulation(skill, overrides, log),
        ),
        overlayServer: this.overlayServer,
        llmProvider: this.provider,
        llmModel: this.model,
        openAiApiKey: this.config.openAiApiKey,
        anthropicApiKey: this.config.anthropicApiKey,
      });
      const result = await paperOrchestrator.run(
        {
          paperPath: resolvedPaperPath,
          runSimulation: action.runSimulation,
        },
        logger,
      );
      await this.notify(
        `MetaClaw: paper workflow complete — ${path.basename(resolvedPaperPath)} (${result.workflow.review_verdict?.review_verdict ?? "unknown"} / ${result.workflow.promotion?.promotion ?? "unknown"}).`,
        logger,
      );
      this.pushStatus(
        `Paper workflow complete: ${path.basename(resolvedPaperPath)} (${result.workflow.review_verdict?.review_verdict ?? "unknown"})`,
      );
      return {
        exit: false,
        outcome: "success",
        lines: [...ingestionLines, ...result.outputLines],
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      await this.notify(
        `MetaClaw: paper workflow FAILED — ${path.basename(resolvedPaperPath)}. ${msg}`,
        logger,
      );
      return {
        exit: false,
        outcome: "failure",
        error: msg,
        lines: [`Paper workflow failed: ${msg}`],
      };
    }
  }

  private async runFabricate(
    action: Extract<MetaClawAction, { type: "fabricate" }>,
    logger?: MetaClawLogFn,
  ): Promise<MetaClawActionResult> {
    const skill = this.findSkill(action.skillKey);
    if (!skill) {
      return {
        exit: false,
        outcome: "failure",
        error: `Unknown skill: ${action.skillKey}`,
        lines: [
          `Unknown skill: "${action.skillKey}"`,
          `Available: ${this.simulationSkills.map((entry) => entry.key).join(", ")}`,
        ],
      };
    }
    if (skill.implemented === false) {
      return {
        exit: false,
        outcome: "failure",
        error: `Skill ${action.skillKey} is not implemented.`,
        lines: [`Skill "${action.skillKey}" is not yet implemented.`],
      };
    }
    try {
      await this.bridge.ensureRunning(logger);
      const fabricationParams: Record<string, string> = {
        pattern_type: skill.key,
        ...Object.fromEntries(
          Object.entries(action.params).map(([key, value]) => [key, String(value)]),
        ),
      };
      const exportPayload = await this.bridge.exportFabrication(fabricationParams, logger);
      if (exportPayload.success !== true) {
        return {
          exit: false,
          outcome: "failure",
          error: "Fabrication export failed.",
          lines: [`Fabrication export failed for "${skill.label}".`],
        };
      }

      const exportInfo =
        exportPayload.export && typeof exportPayload.export === "object"
          ? (exportPayload.export as Record<string, unknown>)
          : {};
      const wantsPrint =
        String(action.params.print ?? "").trim().toLowerCase() === "true" ||
        String(action.params.print_current_model ?? "").trim().toLowerCase() === "true" ||
        String(action.params.printer_name ?? action.params.printer ?? "").trim().length > 0;

      let printInfo: Record<string, unknown> | null = null;
      const job = {
        id: "fabrication",
        exportPath: String(exportInfo.stl_file ?? "unknown"),
      };
      if (wantsPrint) {
        const printPayload = await this.bridge.printFabrication(
          {
            ...fabricationParams,
            printer_name: String(action.params.printer_name ?? action.params.printer ?? ""),
          },
          logger,
        );
        if (printPayload.success !== true) {
          const printError =
            typeof printPayload.error === "string"
              ? printPayload.error
              : "Fabrication print submission failed.";
          return {
            exit: false,
            outcome: "failure",
            error: printError,
            lines: [printError],
          };
        }
        if (printPayload.print && typeof printPayload.print === "object") {
          printInfo = printPayload.print as Record<string, unknown>;
        }
      }

      await this.notify(
        `MetaClaw: fabrication ready — ${skill.label}. Job ${job.id}. Export: ${job.exportPath}`,
        logger,
      );

      const lines = [
        "",
        `Fabrication export ready: ${skill.label}`,
        `  Engine:        ${String(skill.engine || "hfss").toUpperCase()}`,
        `  STL:           ${String(exportInfo.stl_file ?? "Not generated")}`,
      ];
      if (typeof exportInfo.hfss_export_file === "string" && exportInfo.hfss_export_file) {
        lines.push(`  HFSS CAD:      ${exportInfo.hfss_export_file}`);
      }
      if (typeof exportInfo.metadata_file === "string" && exportInfo.metadata_file) {
        lines.push(`  Metadata:      ${exportInfo.metadata_file}`);
      }
      if (typeof exportInfo.export_method === "string" && exportInfo.export_method) {
        lines.push(`  Export method: ${exportInfo.export_method}`);
      }
      if (printInfo) {
        lines.push(`  Print:         ${String(printInfo.message ?? "Submitted")}`);
      }

      return { exit: false, outcome: "success", lines };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      await this.notify(`MetaClaw: fabrication FAILED — ${skill.label}. ${msg}`, logger);
      return {
        exit: false,
        outcome: "failure",
        error: msg,
        lines: [`Fabrication failed: ${msg}`],
      };
    }
  }

  private async runCustomSkill(
    action: Extract<MetaClawAction, { type: "run_skill" }>,
    logger?: MetaClawLogFn,
  ): Promise<MetaClawActionResult> {
    const skill = this.findCustomSkill(action.name);
    if (!skill) {
      const names = this.customSkills.map((s) => s.name).join(", ");
      return {
        exit: false,
        outcome: "failure",
        error: `Unknown custom skill: ${action.name}`,
        lines: [
          `Unknown custom skill: "${action.name}"`,
          names ? `Registered: ${names}` : "No custom skills yet.",
          "Legacy shell-command skills are disabled; install a typed tool instead.",
        ],
      };
    }

    const message =
      `Legacy custom skill "${skill.name}" was not executed. Arbitrary shell ` +
      "templates cannot cross MetaClaw's typed tool boundary; migrate this skill " +
      "to a registered schema, argument validator, capability policy, and bounded runner.";
    logger?.(`[Custom skill] ${message}`);
    return {
      exit: false,
      outcome: "failure",
      error: "Legacy custom shell execution is disabled.",
      lines: [message],
    };
  }

  private prepareInstructionInput(input: string, logger?: MetaClawLogFn): string {
    const bounded = truncateConsoleRoutingInput(input);
    if (bounded.truncated) {
      logger?.(
        `[Routing] Input truncated from ${bounded.originalLength} to 1000 characters before analysis.`,
      );
      this.pushStatus("[Routing] Long input truncated to the first 1000 characters.");
    }
    return bounded.text;
  }

  private shouldUseConsoleRouter(input: string): boolean {
    return this.provider !== "none" && !looksLikeExplicitMetaClawCommand(input);
  }

  private formatConsoleRoutingSummary(
    decision: MetaClawConsoleRoutingDecision | null,
  ): string[] {
    if (!decision) {
      return [];
    }

    const lines: string[] = [];
    if (decision.skill) {
      const availability =
        decision.skill_available === false ? " (not available)" : decision.skill_available ? " (available)" : "";
      lines.push(`Skill: ${decision.skill}${availability}`);
    }
    if (decision.activity !== "unknown") {
      lines.push(`Activity: ${decision.activity}`);
    }
    if (decision.requested_actions.length > 0) {
      lines.push(`Requested action${decision.requested_actions.length > 1 ? "s" : ""}: ${decision.requested_actions.join(", ")}`);
    }
    const params = Object.entries(decision.parameters)
      .filter(([, value]) => value)
      .map(([key, value]) => `${key}=${value}`);
    if (params.length > 0 && (decision.disposition === "plan" || decision.is_modification)) {
      lines.push(`Parameters: ${params.join(", ")}`);
    }
    if (decision.is_modification) {
      lines.push("Modification request: yes");
    }
    return lines;
  }

  private describeConsolePlanTask(task: NormalizedConsolePlanTask): string {
    const target =
      task.skill
        ? ` ${task.skill}`
        : task.solver
          ? ` ${task.solver}`
          : task.paper_path
            ? ` ${task.paper_path}`
            : "";
    const params = Object.entries(task.params)
      .filter(([, value]) => value)
      .map(([key, value]) => `${key}=${value}`);
    const paramSuffix = params.length > 0 ? ` (${params.join(", ")})` : "";
    return `${task.action}${target}${paramSuffix}`;
  }

  private buildConsoleTaskFromAction(action: MetaClawAction): MetaClawConsolePlanTask | null {
    switch (action.type) {
      case "help":
        return { id: "task_1", action: "help", params: {}, depends_on: [] };
      case "status":
        return { id: "task_1", action: "status", params: {}, depends_on: [] };
      case "list_skills":
        return { id: "task_1", action: "list_skills", params: {}, depends_on: [] };
      case "learn_project":
        return { id: "task_1", action: "learn_project", params: {}, depends_on: [] };
      case "flask_start":
        return { id: "task_1", action: "start_flask", params: {}, depends_on: [] };
      case "flask_stop":
        return { id: "task_1", action: "stop_flask", params: {}, depends_on: [] };
      case "hfss_start":
        return { id: "task_1", action: "start_hfss", params: {}, depends_on: [] };
      case "hfss_close":
        return { id: "task_1", action: "close_hfss", params: {}, depends_on: [] };
      case "hfss_model":
        return {
          id: "task_1",
          action: "model",
          skill: action.skillKey,
          params: action.params,
          depends_on: [],
        };
      case "simulate":
        return {
          id: "task_1",
          action: "simulate",
          skill: action.skillKey,
          params: action.params,
          depends_on: [],
        };
      case "fabricate":
        return {
          id: "task_1",
          action: "fabricate",
          skill: action.skillKey,
          params: action.params,
          depends_on: [],
        };
      case "hfss_run_simulation":
        return { id: "task_1", action: "run_simulation", params: {}, depends_on: [] };
      case "hfss_generate_reports":
        return { id: "task_1", action: "generate_reports", params: {}, depends_on: [] };
      case "paper_reproduce":
        return {
          id: "task_1",
          action: "paper_reproduce",
          paper_path: action.paperPath,
          run_simulation: action.runSimulation,
          params: {},
          depends_on: [],
        };
      case "multiphysics_generate":
        return {
          id: "task_1",
          action: "multiphysics_generate",
          params: {
            description: action.description,
            ...(action.llmResponse ? { llm_response: action.llmResponse } : {}),
          },
          depends_on: [],
        };
      case "pause":
        return { id: "task_1", action: "pause", params: {}, depends_on: [] };
      case "resume_engine":
        return { id: "task_1", action: "resume_engine", params: {}, depends_on: [] };
      case "exit":
        return { id: "task_1", action: "exit", params: {}, depends_on: [] };
      default:
        return null;
    }
  }

  private extractDeterministicQueueRevisionParams(input: string): Record<string, string> {
    const specs: Array<{ key: string; patterns: RegExp[] }> = [
      {
        key: "frequency_ghz",
        patterns: [
          /\b(?:frequency|freq|center frequency)\b[\s\S]*?\b(?:to|=)\s*([0-9]+(?:\.[0-9]+)?)\s*ghz\b/i,
          /\bset\b[\s\S]*?\bfrequency\b[\s\S]*?\b([0-9]+(?:\.[0-9]+)?)\s*ghz\b/i,
        ],
      },
      {
        key: "substrate_thickness",
        patterns: [
          /\bsubstrate thickness\b[\s\S]*?\b(?:to|=)\s*([0-9]+(?:\.[0-9]+)?)\s*mm\b/i,
          /\bthickness\b[\s\S]*?\b(?:to|=)\s*([0-9]+(?:\.[0-9]+)?)\s*mm\b/i,
        ],
      },
      {
        key: "cell_width",
        patterns: [/\bcell width\b[\s\S]*?\b(?:to|=)\s*([0-9]+(?:\.[0-9]+)?)\s*mm\b/i],
      },
      {
        key: "cell_height",
        patterns: [/\bcell height\b[\s\S]*?\b(?:to|=)\s*([0-9]+(?:\.[0-9]+)?)\s*mm\b/i],
      },
      {
        key: "substrate_er",
        patterns: [/\b(?:substrate er|dielectric er|er)\b[\s\S]*?\b(?:to|=)\s*([0-9]+(?:\.[0-9]+)?)/i],
      },
      {
        key: "substrate_material",
        patterns: [
          /\bsubstrate material\b[\s\S]*?\b(?:to|=)\s*([a-z0-9_./ -]+)/i,
          /\bdielectric material\b[\s\S]*?\b(?:to|=)\s*([a-z0-9_./ -]+)/i,
        ],
      },
      {
        key: "metal_material",
        patterns: [/\bmetal material\b[\s\S]*?\b(?:to|=)\s*([a-z0-9_./ -]+)/i],
      },
    ];

    const params: Record<string, string> = {};
    for (const spec of specs) {
      for (const pattern of spec.patterns) {
        const match = input.match(pattern);
        const value = match?.[1]?.trim();
        if (!value) continue;
        params[spec.key] = value.replace(/[.,;!?]+$/, "").trim();
        break;
      }
    }
    return params;
  }

  private buildDeterministicQueueRevision(
    input: string,
    context: MetaClawQueueAuditContext,
  ): MetaClawQueueAuditDecision | null {
    const queueRef = input.match(/\b(?:queued\s+task|task|job)\s+(\d+)\b/i);
    if (!queueRef) return null;
    if (!/\b(change|update|revise|modify|set)\b/i.test(input)) {
      return null;
    }

    const targetQueueIndex = Number.parseInt(queueRef[1] ?? "", 10);
    if (!Number.isFinite(targetQueueIndex) || targetQueueIndex <= 0) {
      return null;
    }

    const target = context.queued_requests.find((entry) => entry.queue_index === targetQueueIndex);
    if (!target) {
      return {
        operation: "clarify",
        reply: `Queued task ${targetQueueIndex} is not available. Use status or queue a new request first.`,
        confidence: "high",
        reason: "The requested queued task number does not exist.",
        requested_actions: ["modify"],
        parameters: {},
        tasks: [],
      };
    }

    const parameters = this.extractDeterministicQueueRevisionParams(input);
    if (Object.keys(parameters).length === 0) {
      return {
        operation: "clarify",
        reply: `Tell me which parameter to change for queued task ${targetQueueIndex}.`,
        confidence: "medium",
        reason: "A queued task revision was requested without a supported parameter change.",
        requested_actions: ["modify"],
        parameters: {},
        tasks: [],
      };
    }

    const rendered = Object.entries(parameters)
      .map(([key, value]) => `${key}=${value}`)
      .join(", ");

    return {
      operation: "modify_queue",
      reply: `I will update queued task ${targetQueueIndex} before it runs.`,
      confidence: "high",
      reason: `Deterministic queue revision detected: ${rendered}.`,
      requested_actions: ["modify"],
      parameters,
      tasks: [],
      target_queue_index: targetQueueIndex,
      target_job_id: target.job_id,
      update_mode: "merge_params",
    };
  }

  private buildDeterministicQueueAudit(
    input: string,
    context: MetaClawQueueAuditContext,
  ): MetaClawQueueAuditDecision | null {
    if (/^(hi|hello|hey|yo|good (morning|afternoon|evening))(?:\s+there)?[!.?]*$/i.test(input)) {
      return {
        operation: "deny",
        reply: METACLAW_SCOPE_HINT,
        confidence: "high",
        reason: "Greeting only and not an actionable MetaClaw design request.",
        requested_actions: ["chat"],
        parameters: {},
        tasks: [],
      };
    }

    const revision = this.buildDeterministicQueueRevision(input, context);
    if (revision) {
      return revision;
    }

    const direct = parseMetaClawInput(input, { skills: this.simulationSkills });
    const task = this.buildConsoleTaskFromAction(direct);
    if (!task) {
      return null;
    }

    return {
      operation: "enqueue",
      reply: "I will queue that MetaClaw request.",
      confidence: "high",
      reason: "Deterministic queue audit recognized a supported MetaClaw command.",
      requested_actions: [],
      parameters: task.params ?? {},
      tasks: [task],
    };
  }

  private resultLooksLikeFailure(result: MetaClawActionResult): boolean {
    if (result.outcome === "success") return false;
    if (result.outcome === "failure" || result.error) return true;
    return result.lines.some((line) =>
      /\b(failed|error|not recognized|unknown skill|unsupported action|not yet implemented)\b/i.test(
        line,
      ),
    );
  }

  private finalizeExecutionResult(result: MetaClawActionResult): MetaClawExecutionResult {
    const { error: explicitError, outcome, ...payload } = result;
    const failureLine = result.lines.find((line) =>
      /\b(failed|error|not recognized|unknown skill|unsupported action|not yet implemented)\b/i.test(
        line,
      ),
    );
    const error =
      explicitError?.trim() ||
      (outcome === "failure" ? failureLine?.trim() || "Execution failed." : undefined) ||
      (outcome === undefined ? failureLine?.trim() : undefined);
    if (error) {
      return { ...payload, ok: false, error };
    }
    return { ...payload, ok: true };
  }

  private async executeConsolePlan(
    header: string,
    decision: MetaClawConsoleRoutingDecision,
    logger?: MetaClawLogFn,
    depth = 0,
    userInstruction = "",
    localPlannerPolicy?: LocalHfPlannerExecutionPolicy,
  ): Promise<MetaClawActionResult> {
    const localPlannerBlock = localHfPlannerLaunchBlock(decision.tasks, localPlannerPolicy);
    if (localPlannerBlock) {
      return {
        exit: false,
        outcome: "failure",
        error: localPlannerBlock,
        lines: [
          header,
          decision.reply || "The local planner produced a plan that is not authorized for dispatch.",
          "No model-authored task was executed.",
          `Planner policy: ${localPlannerBlock}`,
        ],
      };
    }
    const fabricationBlock = modelAuthoredFabricationBlock(decision.tasks, userInstruction);
    if (fabricationBlock) {
      return {
        exit: false,
        outcome: "failure",
        error: fabricationBlock,
        lines: [
          header,
          "No model-authored fabrication or printer action was executed.",
          fabricationBlock,
        ],
      };
    }
    const canonicalTaskCount = decision.tasks.filter((task) =>
      isCanonicalSimulationWorkflowTool(task.action),
    ).length;
    if (canonicalTaskCount > 0) {
      if (canonicalTaskCount !== decision.tasks.length) {
        return {
          exit: false,
          outcome: "failure",
          error: "Canonical and legacy tools cannot share one execution plan.",
          lines: [
            header,
            "The plan was rejected before execution because it mixed two trust boundaries.",
          ],
        };
      }
      return this.executeCanonicalConsolePlan(
        header,
        decision,
        userInstruction,
        logger,
        localPlannerPolicy,
      );
    }
    const validation = validateConsolePlan(decision, this.simulationSkills);
    const summary = this.formatConsoleRoutingSummary(decision);

    if (!validation.ok) {
      return {
        exit: false,
        outcome: "failure",
        error: "The model-authored plan failed validation.",
        lines: [
          header,
          decision.reply || "MetaClaw could not validate the requested plan.",
          ...summary,
          ...validation.errors.map((error) => `Validation: ${error}`),
        ],
      };
    }

    if (validation.tasks.length === 0) {
      return {
        exit: false,
        outcome: "failure",
        error: "Model-authored plans require typed tasks; command-string fallback is disabled.",
        lines: [
          header,
          decision.reply || "MetaClaw could not derive any executable tasks from that request.",
          ...summary,
          ...(decision.reason ? [`Reason: ${decision.reason}`] : []),
          "No action ran because command-string fallback is disabled.",
        ],
      };
    }

    let batches;
    try {
      batches = buildConsoleExecutionBatches(validation.tasks, this.simulationSkills);
    } catch (error) {
      logger?.(
        `[Planner policy] Plan scheduling failed (${error instanceof Error ? error.name : "unknown error"}).`,
      );
      return {
        exit: false,
        outcome: "failure",
        error: "The model-authored plan could not be scheduled.",
        lines: [
          header,
          decision.reply || "MetaClaw could not schedule the requested tasks.",
          ...summary,
          "Scheduling rejected the plan before any task ran.",
        ],
      };
    }

    const lines: string[] = [
      header,
      ...(decision.reply ? [decision.reply] : []),
      ...summary,
      "Planned tasks:",
      ...validation.tasks.map((task, index) => `  ${index + 1}. [${task.id}] ${this.describeConsolePlanTask(task)}`),
      `Confidence: ${decision.confidence}`,
      ...(decision.reason ? [`Reason: ${decision.reason}`] : []),
      "",
    ];

    const failedTasks = new Set<string>();
    const skippedTaskIds = new Set<string>();
    const taskArtifacts: Record<string, MetaClawExecutionArtifacts> = {};

    for (const batch of batches) {
      const runnableTasks = batch.tasks.filter(
        (task) => !task.depends_on.some((dependency) => failedTasks.has(dependency)),
      );
      const skippedTasks = batch.tasks.filter((task) =>
        task.depends_on.some((dependency) => failedTasks.has(dependency)),
      );

      for (const task of skippedTasks) {
        skippedTaskIds.add(task.id);
        // A skipped task did not satisfy its dependency contract. Treat it as
        // failed for transitive scheduling so grandchildren cannot run.
        failedTasks.add(task.id);
        lines.push(`Skipped [${task.id}] ${this.describeConsolePlanTask(task)} because a dependency failed.`);
      }

      if (runnableTasks.length === 0) {
        continue;
      }

      if (batch.mode === "parallel" && runnableTasks.length > 1) {
        lines.push(
          `Running in parallel: ${runnableTasks.map((task) => `[${task.id}] ${this.describeConsolePlanTask(task)}`).join(" | ")}`,
        );
        const results = await Promise.all(
          runnableTasks.map(async (task) => {
            const action = buildActionFromConsoleTask(task);
            if (!action) {
              return {
                task,
                result: {
                  exit: false,
                  outcome: "failure",
                  error: `Task ${task.id} could not be mapped to a typed MetaClaw action.`,
                  lines: [`Task ${task.id} could not be converted into a MetaClaw action.`],
                } satisfies MetaClawActionResult,
              };
            }
            const result = await this.executeAction(action, logger, depth + 1);
            return { task, result };
          }),
        );

        for (const { task, result } of results) {
          lines.push(``);
          lines.push(`Task [${task.id}] ${this.describeConsolePlanTask(task)}:`);
          lines.push(...result.lines);
          if (result.artifacts) taskArtifacts[task.id] = result.artifacts;
          if (this.resultLooksLikeFailure(result)) {
            failedTasks.add(task.id);
          }
        }
        continue;
      }

      const task = runnableTasks[0];
      lines.push(`Running [${task.id}] ${this.describeConsolePlanTask(task)}...`);
      const action = buildActionFromConsoleTask(task);
      if (!action) {
        lines.push(`Task ${task.id} could not be converted into a MetaClaw action.`);
        failedTasks.add(task.id);
        continue;
      }
      const result = await this.executeAction(action, logger, depth + 1);
      lines.push(...result.lines);
      if (result.artifacts) taskArtifacts[task.id] = result.artifacts;
      if (this.resultLooksLikeFailure(result)) {
        failedTasks.add(task.id);
      }
      if (result.exit) {
        const artifactIds = Object.keys(taskArtifacts);
        const artifacts =
          artifactIds.length === 0
            ? undefined
            : artifactIds.length === 1
              ? { ...taskArtifacts[artifactIds[0]], taskArtifacts }
              : { taskArtifacts };
        const failed = failedTasks.size > 0 || skippedTaskIds.size > 0;
        return {
          exit: true,
          lines,
          artifacts,
          outcome: failed ? "failure" : "success",
          ...(failed ? { error: "One or more planned tasks failed or were skipped." } : {}),
        };
      }
      lines.push("");
    }

    const artifactIds = Object.keys(taskArtifacts);
    const artifacts =
      artifactIds.length === 0
        ? undefined
        : artifactIds.length === 1
          ? { ...taskArtifacts[artifactIds[0]], taskArtifacts }
          : { taskArtifacts };
    const failed = failedTasks.size > 0 || skippedTaskIds.size > 0;
    return {
      exit: false,
      lines,
      artifacts,
      outcome: failed ? "failure" : "success",
      ...(failed ? { error: "One or more planned tasks failed or were skipped." } : {}),
    };
  }

  private explicitCanonicalSolveIntent(userInstruction: string): boolean {
    const normalized = userInstruction.normalize("NFKC").toLowerCase();
    if (normalized.length === 0 || normalized.length > 4_096) return false;
    return (
      /\b(?:simulate|solve)\b/.test(normalized) ||
      /\brun\s+(?:the\s+)?(?:solver|simulation)\b/.test(normalized)
    );
  }

  private async executeCanonicalConsolePlan(
    header: string,
    decision: MetaClawConsoleRoutingDecision,
    userInstruction: string,
    logger?: MetaClawLogFn,
    localPlannerPolicy?: LocalHfPlannerExecutionPolicy,
  ): Promise<MetaClawActionResult> {
    const lines = [
      header,
      ...(decision.reply ? [decision.reply] : []),
      ...this.formatConsoleRoutingSummary(decision),
      "Canonical workflow:",
      ...decision.tasks.map((task, index) =>
        `  ${index + 1}. [${task.id ?? "unbound"}] ${task.action}${task.solver ? ` (${task.solver})` : ""}`,
      ),
      "",
    ];
    try {
      await this.bridge.ensureRunning(logger);
      const explicitSolve = this.explicitCanonicalSolveIntent(userInstruction);
      const execution = await this.canonicalDispatcher.execute(decision.tasks, {
        userInstruction,
        registeredSolvers: this.canonicalSolvers,
        solveAuthorizationProvider: ({ task, project, preflight }) => {
          const preflightPayload = preflight.payload;
          const ready =
            preflightPayload !== null &&
            typeof preflightPayload === "object" &&
            !Array.isArray(preflightPayload) &&
            preflightPayload.ready_to_solve === true;
          if (
            !explicitSolve ||
            !ready ||
            !task.solver ||
            (localPlannerPolicy && localPlannerPolicy.canonicalSolveEligible !== true)
          ) return undefined;
          return {
            authorized: true,
            solver: task.solver,
            project_artifact_sha256: project.artifact_sha256,
            preflight_artifact_sha256: preflight.artifact_sha256,
            nonce: randomBytes(24).toString("base64url"),
            expires_at: new Date(Date.now() + 5 * 60_000).toISOString(),
            authorized_by: "reviewed_policy",
          } satisfies CanonicalSolveAuthorization;
        },
      });
      lines.push(`Workflow ${execution.workflowId} produced ${execution.artifacts.length} immutable artifact(s):`);
      for (const artifact of execution.artifacts) {
        lines.push(
          `  [${artifact.task_id}] ${artifact.kind} sha256:${artifact.artifact_sha256.slice(0, 16)}...`,
        );
      }
      const retainedArtifacts = {
        canonical_workflow_id: execution.workflowId,
        artifacts: execution.artifacts.map((artifact) => ({
          task_id: artifact.task_id,
          kind: artifact.kind,
          solver: artifact.solver ?? null,
          artifact_sha256: artifact.artifact_sha256,
        })),
      };
      const resultTask = decision.tasks.find((task) => task.action === "solver_results_inspect");
      const resultArtifact = execution.artifacts.find(
        (artifact) => artifact.kind === "solver_results_summary",
      );
      const resultPayload =
        resultArtifact?.payload !== null &&
        typeof resultArtifact?.payload === "object" &&
        !Array.isArray(resultArtifact.payload)
          ? resultArtifact.payload
          : null;
      const scientificResultAccepted =
        Boolean(resultTask) &&
        Boolean(resultArtifact) &&
        resultArtifact?.solver === resultTask?.solver &&
        resultPayload?.scientific_success === true &&
        resultPayload.results_available === true &&
        resultPayload.solver_execution_verified === true &&
        resultPayload.result_semantics_verified === true;
      if (resultTask && !scientificResultAccepted) {
        lines.push(
          "Canonical result inspection completed without accepted scientific evidence; retained artifacts are review-only.",
        );
        return {
          exit: false,
          outcome: "failure",
          error: "Canonical result inspection did not prove scientific success.",
          lines,
          artifacts: { solverArtifacts: retainedArtifacts },
        };
      }

      const solveTask = decision.tasks.find((task) => task.action === "solver_solve");
      const solveArtifact = execution.artifacts.find(
        (artifact) => artifact.kind === "solver_run_manifest",
      );
      const solvePayload =
        solveArtifact?.payload !== null &&
        typeof solveArtifact?.payload === "object" &&
        !Array.isArray(solveArtifact.payload)
          ? solveArtifact.payload
          : null;
      if (
        solveTask &&
        !resultTask &&
        (!solveArtifact ||
          solveArtifact.solver !== solveTask.solver ||
          solvePayload?.terminal !== true ||
          solvePayload.solver_execution_verified !== true)
      ) {
        lines.push("Canonical solve did not return a terminal, solver-verified run manifest.");
        return {
          exit: false,
          outcome: "failure",
          error: "Canonical solve execution was not verified.",
          lines,
          artifacts: { solverArtifacts: retainedArtifacts },
        };
      }
      return {
        exit: false,
        outcome: "success",
        lines,
        artifacts: {
          ...(scientificResultAccepted && resultTask?.solver
            ? {
                scientificEvidence: {
                  schemaVersion: "metaclaw.scientific-evidence/1.0" as const,
                  engine: resultTask.solver,
                  scientificSuccess: true as const,
                  solverExecutionVerified: true as const,
                  resultSemanticsVerified: true as const,
                },
              }
            : {}),
          solverArtifacts: retainedArtifacts,
        },
      };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      logger?.(`[Canonical workflow] ${message}`);
      lines.push(`Canonical workflow blocked: ${message}`);
      return {
        exit: false,
        outcome: "failure",
        error: message,
        lines,
      };
    }
  }

  async auditQueuedInstruction(
    input: string,
    context: MetaClawQueueAuditContext,
    logger?: MetaClawLogFn,
  ): Promise<MetaClawQueueAuditDecision> {
    const preparedInput = this.prepareInstructionInput(input, logger);
    const injectionCheck = this.safetyLayer.detectPromptInjection(preparedInput);
    if (!injectionCheck.safe) {
      const reason = injectionCheck.reason ?? "unknown";
      return {
        operation: "deny",
        reply: `Input rejected by safety layer: ${reason}`,
        confidence: "high",
        reason,
        requested_actions: [],
        parameters: {},
        tasks: [],
      };
    }

    const deterministic = this.buildDeterministicQueueAudit(preparedInput, context);
    if (deterministic) {
      return deterministic;
    }

    if (this.provider === "none") {
      const direct = parseMetaClawInput(preparedInput, { skills: this.simulationSkills });
      const task = this.buildConsoleTaskFromAction(direct);
      if (task) {
        return {
          operation: "enqueue",
          reply: "I will queue that MetaClaw request.",
          confidence: "medium",
          reason: "Deterministic fallback because no LLM provider is active.",
          requested_actions: [],
          parameters: task.params ?? {},
          tasks: [task],
        };
      }
      return {
        operation: "deny",
        reply: METACLAW_SCOPE_HINT,
        confidence: "medium",
        reason: "The deterministic router did not recognize this request and no LLM provider is active.",
        requested_actions: ["chat"],
        parameters: {},
        tasks: [],
      };
    }

    const auditPrompt = createQueueAuditPrompt(preparedInput, this.simulationSkills, context);
    if (this.provider === "local_hf") {
      return {
        operation: "clarify",
        reply:
          "The local checkpoint can explain a queue plan in the live console, but queue audit cannot retain its certification bindings.",
        confidence: "low",
        reason:
          "Local-HF queue audit is advisory-only; use the typed canonical planner or an explicit deterministic command.",
        requested_actions: [],
        parameters: {},
        tasks: [],
      };
    }
    const reply = await queryLlm({
      provider: this.provider,
      model: this.model,
      prompt: auditPrompt,
      maxTokens: 500,
      openAiApiKey: this.config.openAiApiKey,
      anthropicApiKey: this.config.anthropicApiKey,
    });

    const sanitized = this.safetyLayer.sanitizeToolOutput("llm-provider", reply.text);
    if (sanitized.wasModified) {
      for (const warning of sanitized.warnings) {
        logger?.(`[Safety] ${warning}`);
        this.pushStatus(`[Safety] ${warning}`);
      }
      reply.text = sanitized.content;
    }

    logger?.(`[${reply.provider}] ${reply.text}`);

    const decision = parseMetaClawQueueAuditDecision(reply.text);
    if (!decision) {
      return {
        operation: "clarify",
        reply: "Please restate the queued MetaClaw request more explicitly.",
        confidence: "low",
        reason: "The LLM audit response could not be parsed.",
        requested_actions: [],
        parameters: {},
        tasks: [],
      };
    }

    const policyTasks = [...decision.tasks];
    if (decision.operation === "modify_queue" && Object.keys(decision.parameters).length > 0) {
      const target = context.queued_requests.find(
        (entry) =>
          entry.queue_index === decision.target_queue_index ||
          (decision.target_job_id && entry.job_id === decision.target_job_id),
      );
      const targetSkill = target?.tasks.find((task) => task.skill)?.skill;
      if (targetSkill) {
        policyTasks.push({
          id: "queue_parameter_policy",
          action: "simulate",
          skill: targetSkill,
          params: decision.parameters,
          depends_on: [],
        });
      } else {
        return {
          operation: "clarify",
          reply: "The queued parameter change could not be bound to a registered skill.",
          confidence: "low",
          reason: "Model-authored parameters require a concrete registry skill schema.",
          requested_actions: [],
          parameters: {},
          tasks: [],
        };
      }
    }
    const policyErrors = validateModelPlannedTasks(policyTasks, this.simulationSkills);
    if (policyErrors.length > 0) {
      logger?.(`[Planner policy] Rejected queue audit: ${policyErrors.join(" | ")}`);
      return {
        operation: "clarify",
        reply: "The queue plan was rejected before any tool ran. Please use a registered skill and parameters.",
        confidence: "low",
        reason: policyErrors.slice(0, 4).join(" "),
        requested_actions: [],
        parameters: {},
        tasks: [],
      };
    }
    const localQueueBlock = localHfQueuedTaskBlock(policyTasks, reply.provider);
    if (localQueueBlock) {
      return {
        operation: "clarify",
        reply:
          "This local checkpoint can explain a queue plan, but it cannot enqueue executable work. Use the live canonical planner path or an explicit deterministic command.",
        confidence: "low",
        reason: localQueueBlock,
        requested_actions: [],
        parameters: {},
        tasks: [],
      };
    }
    decision.tasks = decision.tasks.map((task) =>
      task.action === "multiphysics_generate"
        ? {
            ...task,
            params: {},
            description: preparedInput,
            llm_response: undefined,
          }
        : task,
    );
    return decision;
  }

  async executeQueuedPlan(
    auditDecision: Pick<
      MetaClawQueueAuditDecision,
      "reply" | "confidence" | "reason" | "parameters" | "tasks" | "requested_actions"
    >,
    logger?: MetaClawLogFn,
  ): Promise<MetaClawExecutionResult> {
    const decision: MetaClawConsoleRoutingDecision = {
      disposition: "plan",
      reply: auditDecision.reply,
      command: undefined,
      confidence: auditDecision.confidence,
      reason: auditDecision.reason,
      relevance: "relevant",
      domain: "multiphysics",
      skill: undefined,
      skill_available: undefined,
      activity: "unknown",
      requested_actions: auditDecision.requested_actions,
      is_modification: false,
      parameters: auditDecision.parameters,
      tasks: auditDecision.tasks,
    };
    const result = await this.executeConsolePlan("[Queued plan]", decision, logger, 0);
    return this.finalizeExecutionResult(result);
  }

  private async routeUnknownThroughProvider(
    input: string,
    logger?: MetaClawLogFn,
    depth = 0,
  ): Promise<MetaClawActionResult | null> {
    if (this.provider === "none" || depth > 0) return null;

    try {
      const plannerRuntimePolicy = { canonicalDispatcherConnected: true } as const;
      const plannerRegistry = buildSimulationPlannerToolRegistry(
        this.simulationSkills,
        plannerRuntimePolicy,
      );
      const plannerPrompt = createConsoleRoutingPrompt(
        input,
        this.simulationSkills,
        plannerRuntimePolicy,
      );
      const reply = await queryLlm({
        provider: this.provider,
        model: this.model,
        prompt: plannerPrompt,
        maxTokens: 4_096,
        openAiApiKey: this.config.openAiApiKey,
        anthropicApiKey: this.config.anthropicApiKey,
        plannerContext: createLocalHfPlannerContext(plannerRegistry),
      });

      // Safety: scan LLM reply for leaked credentials
      const sanitized = this.safetyLayer.sanitizeToolOutput("llm-provider", reply.text);
      if (sanitized.wasModified) {
        for (const warning of sanitized.warnings) {
          logger?.(`[Safety] ${warning}`);
          this.pushStatus(`[Safety] ${warning}`);
        }
        reply.text = sanitized.content;
      }

      logger?.(`[${reply.provider}] ${reply.text}`);

      const header = `[${reply.provider} / ${reply.model}]`;
      const parsedPlan = parseSimulationPlannerReply(
        reply.text,
        this.simulationSkills,
        input,
        plannerRuntimePolicy,
      );
      if (!parsedPlan.ok) {
        const reasons = parsedPlan.errors.slice(0, 8);
        logger?.(`[Planner policy] Rejected model output: ${reasons.join(" | ")}`);
        return {
          exit: false,
          outcome: "failure",
          error: "The local planner output did not satisfy the typed tool contract.",
          lines: [
            header,
            "The planner response was rejected before any tool ran.",
            ...reasons.map((reason) => `Validation: ${reason}`),
            "Please restate the request using a registered skill and parameters.",
          ],
        };
      }
      const decision = parsedPlan.decision;
      if (decision.disposition !== "plan") {
        return {
          exit: false,
          lines: [
            header,
            decision.reply ||
              (decision.disposition === "deny" ? METACLAW_SCOPE_HINT : "(empty response)"),
            ...this.formatConsoleRoutingSummary(decision),
            ...(decision.reason ? [`Reason: ${decision.reason}`] : []),
          ],
        };
      }
      const localPlannerPolicy: LocalHfPlannerExecutionPolicy | undefined =
        reply.provider === "local_hf"
          ? reply.plannerExecutionPolicy ?? {
              source: "local_hf_checkpoint",
              mode: "plan_only",
              canonicalSolveEligible: false,
              reason: "local-HF worker did not return checkpoint certification metadata",
            }
          : undefined;
      return await this.executeConsolePlan(
        header,
        decision,
        logger,
        depth,
        input,
        localPlannerPolicy,
      );
    } catch (err) {
      logger?.(`[AI routing error] ${err instanceof Error ? err.message : String(err)}`);
      return null;
    }
  }

  private async executeAction(
    action: MetaClawAction,
    logger?: MetaClawLogFn,
    depth = 0,
  ): Promise<MetaClawActionResult> {
    switch (action.type) {
      case "help":
        return { exit: false, lines: getHelpLines(this.customSkills.length > 0) };

      case "exit":
        return { exit: true, lines: ["Goodbye! MetaClaw exiting."] };

      case "status": {
        let lines = this.formatStatusLines();
        try {
          const state = await this.bridge.getState();
          const ms = state.modeler_state;
          lines = [
            ...lines,
            "",
            "Flask server state:",
            `  HFSS available:     ${state.hfss_available}`,
            `  HFSS running:       ${ms.hfss_running}`,
            `  Simulation started: ${ms.simulation_started}`,
            `  Simulation done:    ${ms.simulation_finished}`,
            `  Reports generated:  ${ms.reports_generated}`,
            ...(ms.skill_key ? [`  Current skill:      ${ms.skill_label ?? ms.skill_key}`] : []),
          ];
        } catch {
          lines.push("  (Flask server not running — use `start flask` or `simulate <skill>`)");
        }
        return { exit: false, lines };
      }

      case "list_skills":
        return { exit: false, lines: this.formatSkillLines() };

      case "learn_project": {
        this.learned = await learnMetaClawProject(this.learned.rootPath);
        this.simulationSkills = await loadSkillsFromDisk(this.learned.skillsPath);
        this.customSkills = await loadCustomSkills(this.learned.rootPath);
        this.canonicalDispatcher = this.createCanonicalDispatcher(this.simulationSkills);
        return {
          exit: false,
          lines: [
            "Project re-scanned.",
            `  Simulation skills: ${this.simulationSkills.length} found`,
            `  Custom skills: ${this.customSkills.length}`,
            `  Capabilities: ${this.learned.capabilities.join(", ")}`,
          ],
        };
      }

      case "flask_start":
        try {
          await this.bridge.ensureRunning(logger);
          return {
            exit: false,
            outcome: "success",
            lines: ["MetaClaw Flask server is running."],
          };
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          return {
            exit: false,
            outcome: "failure",
            error: message,
            lines: [`Failed to start Flask: ${message}`],
          };
        }

      case "flask_stop":
        await this.bridge.shutdown(logger);
        return { exit: false, lines: ["MetaClaw Flask server stopped."] };

      case "hfss_start":
        return await this.runDirectHfssAction("start_hfss", logger);

      case "hfss_close":
        return await this.runDirectHfssAction("close_hfss", logger);

      case "hfss_model":
        return await this.runDirectHfssModel(action, logger);

      case "hfss_run_simulation":
        return await this.runDirectHfssAction("run_simulation", logger);

      case "hfss_generate_reports":
        return await this.runDirectHfssAction("generate_reports", logger);

      case "multiphysics_generate":
        this.pushStatus("Preparing multiphysics CAD and solver input (no native launch).");
        return await this.runMultiphysicsGeneration(action, logger);

      case "pause":
        this.paused = true;
        this.pushStatus("MetaClaw paused.");
        return { exit: false, lines: ["MetaClaw paused. Type `resume` to continue."] };

      case "resume_engine":
        this.paused = false;
        this.pushStatus("MetaClaw resumed.");
        return { exit: false, lines: ["MetaClaw resumed."] };

      case "agents": {
        const lines = [
          "Agent statuses:",
          `  Flask bridge:   ${this.bridge ? "initialized" : "not started"}`,
          `  Orchestrator:   ready`,
          `  Provider:       ${this.provider}${this.model ? ` (${this.model})` : ""}`,
          `  Overlay:        ${this.overlayServer ? "connected" : "not enabled"}`,
          `  Paused:         ${this.paused}`,
        ];
        return { exit: false, lines };
      }

      case "design": {
        logger?.("[Design] Legacy unbound design command rejected before dispatch.");
        return {
          exit: false,
          outcome: "failure",
          error: "The legacy design command is not bound to the canonical workflow.",
          lines: [
            `Design request was not queued: "${action.spec}"`,
            "Use a typed canonical construct -> validate -> negotiate -> generate -> preflight -> solve -> inspect workflow.",
          ],
        };
      }

      case "paper_reproduce":
        return await this.runPaperReproduce(action, logger);

      case "simulate":
        this.pushStatus(`Starting simulation: ${action.skillKey}`);
        return await this.runSimulate(action, logger);

      case "fabricate":
        this.pushStatus(`Starting fabrication: ${action.skillKey}`);
        return await this.runFabricate(action, logger);

      case "add_skill": {
        return {
          exit: false,
          outcome: "failure",
          error: "Legacy custom shell skill registration is disabled.",
          lines: [
            `Custom shell skill "${action.name}" was not saved.`,
            "Create a typed MetaClaw tool with a schema, validator, capability policy, and bounded runner instead.",
          ],
        };
      }

      case "remove_skill": {
        this.customSkills = await removeCustomSkill(this.learned.rootPath, action.name);
        return { exit: false, lines: [`Custom skill "${action.name}" removed.`] };
      }

      case "run_skill":
        return await this.runCustomSkill(action, logger);

      case "set_provider":
        this.provider = action.provider;
        return {
          exit: false,
          lines: [
            `Provider set to: ${action.provider}`,
            action.provider === "none"
              ? "AI routing disabled."
              : `AI routing enabled for ${action.provider}.`,
          ],
        };

      case "ask_provider":
        if (!action.prompt.trim()) {
          return {
            exit: false,
            outcome: "failure",
            error: "No provider question was supplied.",
            lines: ["Provide a question after `ask`."],
          };
        }
        if (this.provider === "none") {
          return {
            exit: false,
            outcome: "failure",
            error: "No AI provider is configured.",
            lines: [
              "No AI provider configured.",
              `Use \`provider <name>\` where <name> is ${ACTIVE_PROVIDER_COMMAND_HINT}.`,
            ],
          };
        }
        try {
          const reply = await queryLlm({
            provider: this.provider,
            model: this.model,
            prompt: `MetaClaw metasurface simulation context:\n${action.prompt}`,
            openAiApiKey: this.config.openAiApiKey,
            anthropicApiKey: this.config.anthropicApiKey,
            localHfDisplayOnly: this.provider === "local_hf",
          });

          // Safety: scan LLM reply for leaked credentials
          const askSanitized = this.safetyLayer.sanitizeToolOutput("llm-provider", reply.text);
          if (askSanitized.wasModified) {
            for (const warning of askSanitized.warnings) {
              logger?.(`[Safety] ${warning}`);
              this.pushStatus(`[Safety] ${warning}`);
            }
          }

          return {
            exit: false,
            lines: [
              `[${reply.provider} / ${reply.model}]`,
              askSanitized.content || "(empty response)",
            ],
          };
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          return {
            exit: false,
            outcome: "failure",
            error: message,
            lines: [`AI query failed: ${message}`],
          };
        }

      case "invalid_request":
        return {
          exit: false,
          outcome: "failure",
          error: action.errors.join(" "),
          lines: [
            "Simulation request rejected before planning or execution:",
            ...action.errors.map((error) => `  - ${error}`),
            "Use explicit units and one of the documented parameter or output values.",
          ],
        };

      case "unknown":
        if (depth === 0) {
          const routed = await this.routeUnknownThroughProvider(action.input, logger, depth);
          if (routed) return routed;
        }
        return {
          exit: false,
          outcome: "failure",
          error: `Command not recognized: ${action.input}`,
          lines: [
            `Command not recognized: "${action.input}"`,
            "Type `help` to see available commands.",
            ...(this.provider === "none"
              ? [
                  "Tip: Set METACLAW_LLM_PROVIDER and the matching provider credentials in MetaClaw/.env to enable AI-assisted routing.",
                ]
              : []),
          ],
        };

      default:
        return {
          exit: false,
          outcome: "failure",
          error: "Unsupported action.",
          lines: ["Unsupported action."],
        };
    }
  }

  async executeInstruction(
    input: string,
    logger?: MetaClawLogFn,
  ): Promise<MetaClawExecutionResult> {
    const preparedInput = this.prepareInstructionInput(input, logger);

    // Safety: check for prompt injection before processing
    const injectionCheck = this.safetyLayer.detectPromptInjection(preparedInput);
    if (!injectionCheck.safe) {
      const reason = injectionCheck.reason ?? "unknown";
      logger?.(`[Safety] Prompt injection blocked: ${reason}`);
      this.pushStatus(`[Safety] Blocked input: ${reason}`);
      return this.finalizeExecutionResult({
        exit: false,
        lines: [
          `Input rejected by safety layer: ${reason}`,
          "If this is a false positive, please rephrase your command.",
        ],
        error: `Input rejected by safety layer: ${reason}`,
      });
    }

    if (this.shouldUseConsoleRouter(preparedInput)) {
      const routed = await this.routeUnknownThroughProvider(preparedInput, logger);
      if (routed) {
        return this.finalizeExecutionResult(routed);
      }
    }

    const action = parseMetaClawInput(preparedInput, { skills: this.simulationSkills });
    // Allow pause/resume/exit through even when paused
    if (this.paused && action.type !== 'resume_engine' && action.type !== 'exit') {
      return this.finalizeExecutionResult({
        exit: false,
        lines: ["MetaClaw is paused. Click Resume in overlay or type `resume`."],
        error: "MetaClaw is paused.",
      });
    }

    // LLM validation pass: if the deterministic parser succeeded but the raw
    // input had extra tokens beyond "verb skill", ask the LLM to check for
    // missed parameters.  This catches cases like "model millimirror in 77ghz"
    // where the regex-based parser might miss embedded parameter values.
    if (
      this.provider !== "none" &&
      this.provider !== "local_hf" &&
      action.type !== "unknown" &&
      "params" in action &&
      preparedInput.split(/\s+/).length > 2
    ) {
      try {
        const actionDesc = `${action.type}${"skillKey" in action ? ` ${(action as { skillKey: string }).skillKey}` : ""}`;
        const prompt = createActionValidationPrompt(
          preparedInput,
          actionDesc,
          (action as { params: Record<string, string> }).params,
        );
        const reply = await queryLlm({
          provider: this.provider,
          model: this.model,
          prompt,
          maxTokens: 100,
          openAiApiKey: this.config.openAiApiKey,
          anthropicApiKey: this.config.anthropicApiKey,
        });
        const validation = parseActionValidationReply(reply.text);
        if (validation) {
          if (validation.missing_params && !validation.complete) {
            const params = (action as { params: Record<string, string> }).params;
            for (const [key, value] of Object.entries(validation.missing_params)) {
              if (!params[key] && typeof value === "string") {
                params[key] = value;
                logger?.(`[LLM validation] Recovered parameter: ${key}=${value}`);
              }
            }
          }
        }
      } catch {
        // Validation is best-effort; don't block execution on failure.
      }
    }

    const result = await this.executeAction(action, logger);
    return this.finalizeExecutionResult(result);
  }
}

/** Pure fail-closed validators exposed for adversarial no-process tests. */
export const engineContractInternals = {
  validateModelPreparationResult,
  validateMultiphysicsPreparationResult,
};
