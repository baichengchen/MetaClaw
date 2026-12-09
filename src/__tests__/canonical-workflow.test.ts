import { loads, dumps } from "../utils/yaml-codec.mjs";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { MetaClawConsolePlanTask } from "../metaclaw/llm-provider.js";
import {
  CanonicalWorkflowArtifactStore,
  CanonicalWorkflowDispatcher,
  type CanonicalWorkflowHandlers,
} from "../metaclaw/canonical-workflow.js";

const temporaryDirectories: string[] = [];

afterEach(() => {
  for (const directory of temporaryDirectories.splice(0)) {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

function store(): CanonicalWorkflowArtifactStore {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-canonical-workflow-"));
  temporaryDirectories.push(root);
  return new CanonicalWorkflowArtifactStore(root);
}

function tasks(): MetaClawConsolePlanTask[] {
  return [
    { id: "construct", action: "canonical_model_construct", skill: "case", params: {}, depends_on: [] },
    { id: "validate", action: "canonical_model_validate", params: {}, depends_on: ["construct"] },
    { id: "negotiate", action: "solver_capabilities_negotiate", solver: "hfss", projection_profile: "hfss_v242_canonical_source_v1", params: {}, depends_on: ["validate"] },
    { id: "generate", action: "solver_project_generate", solver: "hfss", params: {}, depends_on: ["validate", "negotiate"] },
    { id: "preflight", action: "solver_preflight", solver: "hfss", params: {}, depends_on: ["generate"] },
    { id: "solve", action: "solver_solve", solver: "hfss", params: {}, depends_on: ["generate", "preflight"] },
    { id: "inspect", action: "solver_results_inspect", solver: "hfss", params: {}, depends_on: ["solve"] },
  ];
}

function handlers(solve = vi.fn()): CanonicalWorkflowHandlers {
  return {
    canonical_model_construct: ({ userInstruction }) => ({ model: true, userInstruction }),
    canonical_model_validate: ({ dependencies }) => ({ valid: true, input: dependencies[0]!.payload_sha256 }),
    solver_capabilities_negotiate: () => ({ compatible: true, exact: true }),
    solver_project_generate: ({ dependencies }) => ({ generated: true, inputs: dependencies.map((entry) => entry.artifact_sha256) }),
    solver_preflight: () => ({ passed: true }),
    solver_solve: async (context) => {
      solve(context);
      return { completed: true };
    },
    solver_results_inspect: () => ({ scientific_success: false }),
  };
}

describe("canonical workflow dispatcher", () => {
  it("stores an immutable, hash-bound artifact DAG and passes authorization only to solve", async () => {
    const artifactStore = store();
    const solve = vi.fn();
    const workflowTasks = tasks();
    const preSolve = new CanonicalWorkflowDispatcher(artifactStore, handlers(solve));

    await expect(
      preSolve.execute(workflowTasks, {
        userInstruction: "Run the reviewed case.",
        registeredSolvers: new Set(["hfss"]),
      }),
    ).rejects.toThrow(/control-plane authorization/);
    expect(solve).not.toHaveBeenCalled();

    const secondStore = store();
    const dispatcher = new CanonicalWorkflowDispatcher(secondStore, handlers(solve));
    const completed = await dispatcher.execute(workflowTasks, {
      userInstruction: "Run the reviewed case.",
      registeredSolvers: new Set(["hfss"]),
      solveAuthorizationProvider: ({ project, preflight }) => ({
        authorized: true,
        solver: "hfss",
        project_artifact_sha256: project.artifact_sha256,
        preflight_artifact_sha256: preflight.artifact_sha256,
        nonce: "trusted_nonce_1234567890",
        expires_at: new Date(Date.now() + 60_000).toISOString(),
        authorized_by: "interactive_user",
      }),
    });
    expect(completed.artifacts).toHaveLength(7);
    expect(solve).toHaveBeenCalledOnce();
    expect(solve.mock.calls[0]![0].solveAuthorization.authorized_by).toBe(
      "interactive_user",
    );
  });

  it("detects artifact tampering on read", async () => {
    const artifactStore = store();
    const result = await new CanonicalWorkflowDispatcher(artifactStore, handlers()).execute(
      tasks().slice(0, 1),
      { userInstruction: "Construct only." },
    );
    const artifact = result.artifacts[0]!;
    const filename = path.join(artifactStore.rootDirectory, result.workflowId, "construct.yaml");
    const envelope = loads(fs.readFileSync(filename, "utf8")) as { payload: { model: boolean } };
    envelope.payload.model = false;
    fs.writeFileSync(filename, dumps(envelope), "utf8");
    await expect(artifactStore.read(result.workflowId, "construct")).rejects.toThrow(/hash mismatch/);
  });

  it("rejects missing handlers and non-finite handler output", async () => {
    const artifactStore = store();
    await expect(
      new CanonicalWorkflowDispatcher(artifactStore, {}).execute(tasks().slice(0, 1), {
        userInstruction: "Construct.",
      }),
    ).rejects.toThrow(/handler canonical_model_construct is not connected/);

    await expect(
      new CanonicalWorkflowDispatcher(artifactStore, {
        canonical_model_construct: () => ({ invalid: Number.NaN }),
      }).execute(tasks().slice(0, 1), { userInstruction: "Construct." }),
    ).rejects.toThrow(/finite numbers/);
  });

  it("burns solve authorization before a possibly ambiguous gateway failure", async () => {
    const artifactStore = store();
    const failingHandlers = handlers();
    failingHandlers.solver_solve = vi.fn(async () => {
      throw new Error("native launch response was lost");
    });
    const dispatcher = new CanonicalWorkflowDispatcher(artifactStore, failingHandlers);
    const authorizationProvider = vi.fn(({ project, preflight }) => ({
      authorized: true as const,
      solver: "hfss",
      project_artifact_sha256: project.artifact_sha256,
      preflight_artifact_sha256: preflight.artifact_sha256,
      nonce: "ambiguous_launch_nonce_12345",
      expires_at: new Date(Date.now() + 60_000).toISOString(),
      authorized_by: "interactive_user" as const,
    }));

    await expect(dispatcher.execute(tasks().slice(0, 6), {
      userInstruction: "Launch once.",
      registeredSolvers: new Set(["hfss"]),
      solveAuthorizationProvider: authorizationProvider,
    })).rejects.toThrow("native launch response was lost");

    await expect(dispatcher.execute(tasks().slice(0, 6), {
      userInstruction: "Do not replay an ambiguous launch.",
      registeredSolvers: new Set(["hfss"]),
      solveAuthorizationProvider: authorizationProvider,
    })).rejects.toThrow("authorization nonce was already consumed");
  });
});
