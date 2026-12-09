import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import type { SimulationResult } from "../metaclaw/simulation.js";
import type { SimulationArtifact, TaskPacket } from "./protocol.js";
import { protocolYaml } from "./protocol.js";

export type MetaClawLogger = (line: string) => void;

export type SimulationExecutionFn = (
  skill: MetaClawSkillDef,
  overrides: Record<string, string>,
  logger?: MetaClawLogger,
) => Promise<SimulationResult>;

export type ExecuteSimulationRequest = {
  taskPacket: TaskPacket;
  matchedSkill?: MetaClawSkillDef;
  runSimulation: boolean;
};

function buildOverrides(taskPacket: TaskPacket): Record<string, string> {
  const relevantKeys = [
    "pattern_type",
    "frequency_ghz",
    "cell_width",
    "cell_height",
    "substrate_er",
    "substrate_thickness",
    "substrate_material",
    "metal_material",
  ];

  const overrides: Record<string, string> = {};
  for (const key of relevantKeys) {
    const value = taskPacket.provenance[key]?.value;
    if (value != null) {
      overrides[key] = String(value);
    }
  }
  if (taskPacket.design_family && !overrides.pattern_type) {
    overrides.pattern_type = taskPacket.design_family;
  }
  return overrides;
}

export class MetaClawSimulationOperator {
  private readonly executeSimulation?: SimulationExecutionFn;

  constructor(executeSimulation?: SimulationExecutionFn) {
    this.executeSimulation = executeSimulation;
  }

  async execute(
    request: ExecuteSimulationRequest,
    logger?: MetaClawLogger,
  ): Promise<SimulationArtifact> {
    const { matchedSkill, runSimulation, taskPacket } = request;
    if (!matchedSkill) {
      return {
        status: "unresolved",
        skill_key: null,
        skill_label: null,
        routed: false,
        executed: false,
        csv_file: null,
        report_dir: null,
        duration_ms: null,
        notes: ["No matching skill was found, so the simulation operator could not route execution."],
      };
    }

    if (matchedSkill.implemented === false) {
      return {
        status: "catalog_only",
        skill_key: matchedSkill.key,
        skill_label: matchedSkill.label,
        routed: true,
        executed: false,
        csv_file: null,
        report_dir: null,
        duration_ms: null,
        notes: ["Matched skill exists but is catalog-only and not yet runnable in HFSS."],
      };
    }

    const overrides = buildOverrides(taskPacket);
    if (!runSimulation || !this.executeSimulation) {
      return {
        status: "routed",
        skill_key: matchedSkill.key,
        skill_label: matchedSkill.label,
        routed: true,
        executed: false,
        csv_file: null,
        report_dir: null,
        duration_ms: null,
        notes: [`Runnable route prepared for ${matchedSkill.key}.`, `Overrides: ${protocolYaml(overrides)}`],
      };
    }

    try {
      logger?.(`[MetaClaw] Executing matched skill ${matchedSkill.key} through the simulation operator.`);
      const result = await this.executeSimulation(matchedSkill, overrides, logger);
      const scientificallyAccepted =
        result.outcomePhase === "terminal" &&
        result.operationCompleted &&
        result.scientificSuccess &&
        result.solverExecutionVerified &&
        result.resultSemanticsVerified;
      const preflightOnly =
        result.outcomePhase === "preflight" &&
        result.operationCompleted &&
        !result.scientificSuccess;
      if (!scientificallyAccepted) {
        const evidenceNote = preflightOnly
          ? "The solver route completed preparation/preflight only; no scientific result was accepted."
          : "The backend result was retained without scientific acceptance; workflow evidence gates remain closed.";
        return {
          status: preflightOnly ? "routed" : "failed",
          skill_key: result.skillKey,
          skill_label: result.skillLabel,
          routed: true,
          executed: result.solverExecutionVerified,
          csv_file: result.csvFile,
          report_dir: result.reportDir,
          duration_ms: result.durationMs,
          notes: [...result.logs.slice(-5), evidenceNote],
        };
      }
      return {
        status: "completed",
        skill_key: result.skillKey,
        skill_label: result.skillLabel,
        routed: true,
        executed: true,
        csv_file: result.csvFile,
        report_dir: result.reportDir,
        duration_ms: result.durationMs,
        notes: result.logs.slice(-6),
      };
    } catch (err) {
      return {
        status: "failed",
        skill_key: matchedSkill.key,
        skill_label: matchedSkill.label,
        routed: true,
        executed: true,
        csv_file: null,
        report_dir: null,
        duration_ms: null,
        notes: [`Simulation execution failed: ${err instanceof Error ? err.message : String(err)}`],
      };
    }
  }
}
