import { describe, expect, it } from "vitest";

import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import type { SimulationResult } from "../metaclaw/simulation.js";
import { MetaClawSimulationOperator } from "../metaclaw-workflow/simulation-operator.js";
import type { TaskPacket } from "../metaclaw-workflow/protocol.js";


const skill: MetaClawSkillDef = {
  key: "contract-skill",
  label: "Contract Skill",
  defaults: {},
  implemented: true,
};

const taskPacket = {
  design_family: skill.key,
  provenance: {},
} as TaskPacket;

function result(overrides: Partial<SimulationResult> = {}): SimulationResult {
  return {
    skillKey: skill.key,
    skillLabel: skill.label,
    csvFile: "D:\\evidence\\result.csv",
    reportDir: "D:\\evidence",
    engine: "test",
    stage: "scientific_success",
    executionMode: "native",
    outcomePhase: "terminal",
    outcomeStatus: "scientific_success",
    operationCompleted: true,
    scientificSuccess: true,
    solverExecutionVerified: true,
    licenseCheckoutVerified: true,
    resultSemanticsVerified: true,
    artifacts: {},
    message: null,
    logs: ["done"],
    durationMs: 10,
    ...overrides,
  };
}

describe("MetaClawSimulationOperator scientific acceptance", () => {
  it("marks only independently verified terminal scientific results completed", async () => {
    const artifact = await new MetaClawSimulationOperator(async () => result()).execute({
      taskPacket,
      matchedSkill: skill,
      runSimulation: true,
    });

    expect(artifact.status).toBe("completed");
    expect(artifact.executed).toBe(true);
  });

  it("retains evidence-only output without satisfying workflow evidence gates", async () => {
    const artifact = await new MetaClawSimulationOperator(async () =>
      result({
        stage: "evidence_retained",
        outcomeStatus: "evidence_only",
        scientificSuccess: false,
        solverExecutionVerified: false,
        resultSemanticsVerified: false,
      }),
    ).execute({ taskPacket, matchedSkill: skill, runSimulation: true });

    expect(artifact.status).toBe("failed");
    expect(artifact.executed).toBe(false);
    expect(artifact.csv_file).toBe("D:\\evidence\\result.csv");
    expect(artifact.notes.at(-1)).toContain("without scientific acceptance");
  });

  it("keeps completed preflight routed and non-scientific", async () => {
    const artifact = await new MetaClawSimulationOperator(async () =>
      result({
        csvFile: null,
        reportDir: null,
        stage: "preflight_ready",
        outcomePhase: "preflight",
        outcomeStatus: "input_prepared",
        scientificSuccess: false,
        solverExecutionVerified: false,
        resultSemanticsVerified: false,
      }),
    ).execute({ taskPacket, matchedSkill: skill, runSimulation: true });

    expect(artifact.status).toBe("routed");
    expect(artifact.executed).toBe(false);
    expect(artifact.notes.at(-1)).toContain("preparation/preflight only");
  });

  it("rejects a scientific success bit without independent verification", async () => {
    const artifact = await new MetaClawSimulationOperator(async () =>
      result({ solverExecutionVerified: false }),
    ).execute({ taskPacket, matchedSkill: skill, runSimulation: true });

    expect(artifact.status).toBe("failed");
    expect(artifact.executed).toBe(false);
  });
});
