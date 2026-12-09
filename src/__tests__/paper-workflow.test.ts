import fs from "node:fs/promises";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { queryLlmMock } = vi.hoisted(() => ({
  queryLlmMock: vi.fn(),
}));

vi.mock("../metaclaw/llm-provider.js", () => ({
  queryLlm: queryLlmMock,
}));

import { PaperReproductionOrchestrator } from "../metaclaw-workflow/orchestrator.js";
import { MetaClawSimulationOperator } from "../metaclaw-workflow/simulation-operator.js";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import type { SimulationResult } from "../metaclaw/simulation.js";
import { readYaml } from "../utils/yaml-file.mjs";
import { MetaClawRepository } from "../metaclaw-workflow/repository.js";
import { protocolData } from "../metaclaw-workflow/protocol.js";

async function makeTempDir(): Promise<string> {
  const scratch = path.resolve("tmp/yaml-migration/workflow-tests");
  await fs.mkdir(scratch, { recursive: true });
  return await fs.mkdtemp(path.join(scratch, "case-"));
}

function scientificResult(tmpDir: string): SimulationResult {
  return {
    skillKey: "millimirror",
    skillLabel: "MilliMirror",
    csvFile: path.join(tmpDir, "result.csv"),
    reportDir: path.join(tmpDir, "reports"),
    engine: "hfss_simir",
    stage: "scientific_success",
    executionMode: "canonical_simir",
    outcomePhase: "terminal",
    outcomeStatus: "scientific_success",
    operationCompleted: true,
    scientificSuccess: true,
    solverExecutionVerified: true,
    licenseCheckoutVerified: true,
    resultSemanticsVerified: true,
    artifacts: {},
    message: "Simulation finished.",
    logs: ["Simulation finished."],
    durationMs: 1234,
  };
}

describe("MetaClaw paper workflow", () => {
  let tmpDir: string;

  beforeEach(async () => {
    tmpDir = await makeTempDir();
    queryLlmMock.mockReset();
    queryLlmMock.mockResolvedValue({
      provider: "openai",
      model: "test-model",
      text: "LLM review OK.",
    });
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it("emits end-to-end workflow artifacts and persists them", async () => {
    const paperPath = path.join(tmpDir, "millimirror.txt");
    await fs.writeFile(
      paperPath,
      "MilliMirror reflective unit cell at 60 GHz using PLA and copper. Capture phase and focusing behavior.",
      "utf8",
    );

    const skills: MetaClawSkillDef[] = [
      {
        key: "millimirror",
        label: "MilliMirror",
        description: "reflective unit cell",
        paper_file: "millimirror.pdf",
        defaults: { frequency_ghz: 60, substrate_material: "PLA", metal_material: "copper" },
        simulation: { force_two_port: true, report_terms: ["S11", "S21"] },
        implemented: true,
      },
    ];

    const orchestrator = new PaperReproductionOrchestrator({
      projectRoot: tmpDir,
      skills,
      simulationOperator: new MetaClawSimulationOperator(async () => scientificResult(tmpDir)),
    });

    const result = await orchestrator.run({ paperPath, runSimulation: true });

    expect(result.workflow.task_packet.design_family).toBe("millimirror");
    expect(result.workflow.review_verdict?.review_verdict).toBe("pass");
    expect(result.workflow.review_verdict?.independent_from).toContain("simulation_operator");
    expect(result.workflow.promotion?.promotion).toBe("public");
    expect(result.workflow.protocol_messages.length).toBeGreaterThan(0);
    expect(result.workflow.protocol_messages.some((msg) => msg.kind === "log")).toBe(true);
    expect(result.workflow.doc_artifact?.doc_artifact.execution_trace.length).toBeGreaterThan(0);
    expect(result.persisted.runDirectory).toContain(".metaclaw");

    const workflow = await readYaml(result.persisted.files.workflow) as typeof result.workflow;
    expect(workflow.promotion?.promotion).toBe("public");
    expect(workflow.review_verdict?.review_verdict).toBe("pass");
    expect(result.persisted.files.workflow).toMatch(/workflow\.yaml$/);
    expect(result.outputLines.some((line) => line.includes("Protocol YAML:"))).toBe(true);
    expect((await fs.readdir(result.persisted.runDirectory)).some(name => name.endsWith(".json"))).toBe(false);
    const repository = new MetaClawRepository(tmpDir);
    expect(await repository.loadWorkflowRun(result.persisted.runDirectory)).toEqual(protocolData(result.workflow));
    await expect(repository.saveWorkflowRun(result.workflow)).rejects.toThrow(/already exists/);
    // Explicit retained-v1 fixture: importing it must never rewrite its bytes.
    const legacy = structuredClone(result.workflow);
    legacy.task_packet.task_id = "legacy-run";
    const legacyDir = path.join(path.dirname(result.persisted.runDirectory), `${legacy.task_packet.created_at.slice(0, 10)}-millimirror-legacy-run`);
    await fs.mkdir(legacyDir);
    const legacyBytes = JSON.stringify(legacy);
    await fs.writeFile(path.join(legacyDir, "workflow.json"), legacyBytes);
    expect(await repository.loadWorkflowRun(legacyDir)).toEqual(protocolData(legacy));
    await expect(repository.saveWorkflowRun(legacy)).rejects.toThrow(/already exists/);
    expect(await fs.readFile(path.join(legacyDir, "workflow.json"), "utf8")).toBe(legacyBytes);
    expect(await fs.readdir(legacyDir)).toEqual(["workflow.json"]);
  });

  it("consults llm professor and reviewer agents when a provider is configured", async () => {
    const paperPath = path.join(tmpDir, "millimirror.txt");
    await fs.writeFile(
      paperPath,
      "MilliMirror reflective unit cell at 60 GHz using PLA and copper.",
      "utf8",
    );

    const skills: MetaClawSkillDef[] = [
      {
        key: "millimirror",
        label: "MilliMirror",
        description: "reflective unit cell",
        paper_file: "millimirror.pdf",
        defaults: { frequency_ghz: 60, substrate_material: "PLA", metal_material: "copper" },
        simulation: { force_two_port: true, report_terms: ["S11", "S21"] },
        implemented: true,
      },
    ];

    const orchestrator = new PaperReproductionOrchestrator({
      projectRoot: tmpDir,
      skills,
      llmProvider: "openai",
      openAiApiKey: "test-key",
      simulationOperator: new MetaClawSimulationOperator(async () => scientificResult(tmpDir)),
    });

    const result = await orchestrator.run({ paperPath, runSimulation: true });

    expect(queryLlmMock).toHaveBeenCalledTimes(3);
    expect(result.workflow.task_packet.notes.some((note) => note.startsWith("[CEM Professor]"))).toBe(
      true,
    );
    expect(
      result.workflow.task_packet.notes.some((note) => note.startsWith("[Manufacturing Professor]")),
    ).toBe(true);
    expect(
      result.workflow.task_packet.notes.some((note) => note.startsWith("[Reviewer Agent]")),
    ).toBe(true);
    expect(result.outputLines.some((line) => line.includes("LLM agents:       enabled"))).toBe(true);
  });
});
