import { describe, expect, it } from "vitest";

import { engineContractInternals } from "../metaclaw/engine.js";


function validPreparation(): Record<string, unknown> {
  return {
    success: true,
    engine: "openems",
    stage: "model_prepared",
    execution_mode: "preparation_only",
    allow_launch: false,
    launch_attempted: false,
    solver_execution_verified: false,
    result_semantics_verified: false,
    outcome_contract: {
      schema: "metaclaw.simulation-outcome/v1",
      phase: "preflight",
      status: "native_project_source_prepared",
      terminal: false,
      operation_completed: true,
      scientific_success: false,
    },
  };
}

function validMultiphysicsPreparation(): Record<string, unknown> {
  return {
    success: true,
    operation_completed: true,
    scientific_success: false,
    stage: "cad_and_solver_payload_prepared",
    execution_mode: "preparation_only",
    allow_launch: false,
    launch_attempted: false,
    native_executed: false,
    solver_execution_verified: false,
    result_semantics_verified: false,
    status: "generated",
    pyaedt_job_id: null,
    pyaedt_result: null,
    hfss_setup: {},
    hfss_release: {},
    hfss_readback: { success: false, status: "not_requested", warnings: [] },
    outcome_contract: {
      schema: "metaclaw.simulation-outcome/v1",
      phase: "preflight",
      status: "cad_and_solver_payload_prepared",
      terminal: false,
      operation_completed: true,
      scientific_success: false,
    },
  };
}

describe("direct model preparation contract", () => {
  it("accepts an exact no-launch, non-scientific preflight result", () => {
    expect(engineContractInternals.validateModelPreparationResult(validPreparation())).toEqual({
      ok: true,
    });
  });

  it.each([
    ["missing contract", (payload: Record<string, unknown>) => delete payload.outcome_contract],
    [
      "launch attempted",
      (payload: Record<string, unknown>) => {
        payload.launch_attempted = true;
      },
    ],
    [
      "scientific preflight claim",
      (payload: Record<string, unknown>) => {
        (payload.outcome_contract as Record<string, unknown>).scientific_success = true;
      },
    ],
    [
      "terminal preflight contradiction",
      (payload: Record<string, unknown>) => {
        (payload.outcome_contract as Record<string, unknown>).terminal = true;
      },
    ],
    [
      "failed enclosing payload",
      (payload: Record<string, unknown>) => {
        payload.success = false;
      },
    ],
  ])("rejects %s", (_label, mutate) => {
    const payload = validPreparation();
    mutate(payload);

    const result = engineContractInternals.validateModelPreparationResult(payload);
    expect(result.ok).toBe(false);
  });
});

describe("legacy multiphysics preparation boundary", () => {
  it("accepts only the exact no-launch payload-preparation state", () => {
    expect(
      engineContractInternals.validateMultiphysicsPreparationResult(
        validMultiphysicsPreparation(),
      ),
    ).toEqual({ ok: true });
  });

  it.each([
    [
      "a queued PyAEDT job",
      (payload: Record<string, unknown>) => {
        payload.pyaedt_job_id = "unsafe-job";
        payload.status = "queued";
      },
    ],
    [
      "native execution",
      (payload: Record<string, unknown>) => {
        payload.native_executed = true;
      },
    ],
    [
      "a native PyAEDT result",
      (payload: Record<string, unknown>) => {
        payload.pyaedt_result = { success: true, project_file: "unsafe.aedt" };
      },
    ],
    [
      "HFSS project readback",
      (payload: Record<string, unknown>) => {
        payload.hfss_readback = {
          success: true,
          status: "complete",
          warnings: [],
          project_name: "unsafe-project",
        };
      },
    ],
    [
      "HFSS setup mutation evidence",
      (payload: Record<string, unknown>) => {
        payload.hfss_setup = { success: true, setup_name: "Setup1" };
      },
    ],
    [
      "a scientific-success claim",
      (payload: Record<string, unknown>) => {
        payload.scientific_success = true;
      },
    ],
  ])("rejects %s instead of promoting it to native success", (_label, mutate) => {
    const payload = validMultiphysicsPreparation();
    mutate(payload);

    const result = engineContractInternals.validateMultiphysicsPreparationResult(payload);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error).toMatch(/canonical typed HFSS workflow/i);
  });
});
