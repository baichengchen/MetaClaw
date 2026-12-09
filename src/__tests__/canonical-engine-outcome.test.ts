import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CanonicalWorkflowArtifact } from "../metaclaw/canonical-workflow.js";
import type { MetaClawConsoleRoutingDecision } from "../metaclaw/llm-provider.js";
import { MetaClawEngine } from "../metaclaw/engine.js";

const roots: string[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

function decision(): MetaClawConsoleRoutingDecision {
  return {
    disposition: "plan",
    reply: "Inspect canonical results.",
    confidence: "high",
    reason: "fixture",
    relevance: "relevant",
    domain: "hfss",
    activity: "active",
    requested_actions: ["simulate"],
    is_modification: false,
    parameters: {},
    tasks: [
      {
        id: "inspect",
        action: "solver_results_inspect",
        solver: "hfss",
        depends_on: ["solve"],
      },
    ],
  };
}

function resultArtifact(payload: Record<string, boolean>): CanonicalWorkflowArtifact {
  return {
    schema_version: "metaclaw.canonical-workflow-artifact/1.0",
    workflow_id: "workflow_fixture_123",
    task_id: "inspect",
    producer: "solver_results_inspect",
    kind: "solver_results_summary",
    solver: "hfss",
    created_at: "2026-01-01T00:00:00.000Z",
    parents: [],
    payload_sha256: "a".repeat(64),
    payload,
    artifact_sha256: "b".repeat(64),
  };
}

async function engineWithResult(payload: Record<string, boolean>): Promise<{
  execute: () => Promise<{
    outcome?: string;
    error?: string;
    artifacts?: {
      scientificEvidence?: { engine: string };
      solverArtifacts?: Record<string, unknown>;
    };
  }>;
}> {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-canonical-outcome-"));
  roots.push(root);
  fs.mkdirSync(path.join(root, "python", "simulation", "skills"), { recursive: true });
  fs.writeFileSync(path.join(root, "python", "simulation", "app.py"), "# fixture\n", "utf8");
  const engine = await MetaClawEngine.create({
    projectPath: root,
    provider: "none",
    overlayEnabled: false,
    autoOpenWebUi: false,
  });
  const internal = engine as unknown as {
    bridge: { ensureRunning: () => Promise<void> };
    canonicalDispatcher: {
      execute: () => Promise<{ workflowId: string; artifacts: CanonicalWorkflowArtifact[] }>;
    };
    executeCanonicalConsolePlan: (
      header: string,
      decision: MetaClawConsoleRoutingDecision,
      instruction: string,
    ) => Promise<{
      outcome?: string;
      error?: string;
      artifacts?: {
        scientificEvidence?: { engine: string };
        solverArtifacts?: Record<string, unknown>;
      };
    }>;
  };
  internal.bridge.ensureRunning = vi.fn(async () => undefined);
  internal.canonicalDispatcher = {
    execute: vi.fn(async () => ({
      workflowId: "workflow_fixture_123",
      artifacts: [resultArtifact(payload)],
    })),
  };
  return {
    execute: () =>
      internal.executeCanonicalConsolePlan(
        "[fixture]",
        decision(),
        "simulate canonical fixture",
      ),
  };
}

describe("canonical engine scientific outcome", () => {
  it("retains unverified results but reports command failure", async () => {
    const engine = await engineWithResult({
      scientific_success: false,
      results_available: true,
      solver_execution_verified: true,
      result_semantics_verified: false,
    });

    const result = await engine.execute();

    expect(result.outcome).toBe("failure");
    expect(result.error).toMatch(/did not prove scientific success/i);
    expect(result.artifacts?.scientificEvidence).toBeUndefined();
    expect(result.artifacts?.solverArtifacts).toBeDefined();
  });

  it("promotes only fully verified result semantics to scientific evidence", async () => {
    const engine = await engineWithResult({
      scientific_success: true,
      results_available: true,
      solver_execution_verified: true,
      result_semantics_verified: true,
    });

    const result = await engine.execute();

    expect(result.outcome).toBe("success");
    expect(result.artifacts?.scientificEvidence?.engine).toBe("hfss");
  });
});
