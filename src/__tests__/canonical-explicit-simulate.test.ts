import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { MetaClawConsolePlanTask } from "../metaclaw/llm-provider.js";
import { MetaClawEngine } from "../metaclaw/engine.js";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import { validateCanonicalSimulationWorkflowDag } from "../metaclaw/simulation-planner-contract.js";

const roots: string[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

describe("explicit canonical simulation routing", () => {
  it("builds the canonical DAG and never falls through to the TMM orchestrator", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-canonical-explicit-"));
    roots.push(root);
    fs.mkdirSync(path.join(root, "python", "simulation", "skills"), { recursive: true });
    fs.writeFileSync(path.join(root, "python", "simulation", "app.py"), "# fixture\n", "utf8");
    const engine = await MetaClawEngine.create({
      projectPath: root,
      provider: "none",
      overlayEnabled: false,
      autoOpenWebUi: false,
    });
    const skill: MetaClawSkillDef = {
      key: "canonical_near_field",
      label: "Canonical Near Field",
      engine: "hfss",
      execution_interface: "canonical_control_plane",
      canonical_compiler: {
        schema_version: "metaclaw.canonical-skill-compiler/1.0",
        compiler_id: "fixture_compiler",
        solver: "hfss",
        projection_profile: "hfss_v242_canonical_source_v1",
        output_domain: "near_field",
        compiler_manifest_sha256: "a".repeat(64),
        parameters: {},
      },
      defaults: {},
    };
    const canonicalDispatch = vi.fn(async () => ({
      exit: false,
      outcome: "success" as const,
      lines: ["canonical fixture dispatched"],
    }));
    const tmmDispatch = vi.fn(async () => {
      throw new Error("TMM must not receive a canonical skill");
    });
    const internal = engine as unknown as {
      simulationSkills: MetaClawSkillDef[];
      executeCanonicalConsolePlan: (
        header: string,
        decision: { tasks: MetaClawConsolePlanTask[] },
        instruction: string,
      ) => Promise<{ exit: boolean; outcome?: string; lines: string[] }>;
      tmmOrchestrator: { runOptimization: typeof tmmDispatch };
      runSimulate: (
        action: { type: "simulate"; skillKey: string; params: Record<string, string> },
      ) => Promise<{ exit: boolean; outcome?: string; lines: string[] }>;
    };
    internal.simulationSkills = [skill];
    internal.executeCanonicalConsolePlan = canonicalDispatch;
    internal.tmmOrchestrator.runOptimization = tmmDispatch;

    const result = await internal.runSimulate({
      type: "simulate",
      skillKey: skill.key,
      params: {},
    });

    expect(result.outcome).toBe("success");
    expect(canonicalDispatch).toHaveBeenCalledTimes(1);
    expect(tmmDispatch).not.toHaveBeenCalled();
    const [header, decision, instruction] = canonicalDispatch.mock.calls[0];
    expect(header).toMatch(/deterministic canonical/i);
    expect(instruction).toBe(`simulate ${skill.key}`);
    expect(decision.tasks.map((task) => task.action)).toEqual([
      "canonical_model_construct",
      "canonical_model_validate",
      "solver_capabilities_negotiate",
      "solver_project_generate",
      "solver_preflight",
      "solver_solve",
      "solver_results_inspect",
    ]);
    expect(validateCanonicalSimulationWorkflowDag(decision.tasks, new Set(["hfss"]))).toEqual([]);
  });
});
