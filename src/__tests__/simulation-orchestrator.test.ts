import { describe, expect, it, vi } from "vitest";
import type { MetaClawFlaskBridge } from "../metaclaw/flask-bridge.js";
import { SimulationOrchestrator } from "../metaclaw/simulation.js";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import type { StructuredSimulationEngine } from "../metaclaw/simulation-backend-catalog.js";

function structuredSkill(
  engine: StructuredSimulationEngine,
  defaults: Record<string, unknown>,
): MetaClawSkillDef {
  return {
    key: `${engine}_fixture`,
    label: `${engine} fixture`,
    engine,
    defaults,
  };
}

describe("SimulationOrchestrator structured solver dispatch", () => {
  it("transports a bounded inline HARP case as a mapping and retains native evidence semantics", async () => {
    const project = { schema: "metahz.harp-case/1", id: "fixture", steps: 8 };
    const postSimulation = vi.fn().mockResolvedValue({ jobId: "harp-job" });
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined), postSimulation,
      pollJob: vi.fn().mockResolvedValue({ status: "success", logs: [], result: {
        success: false, solver_execution_verified: true, result_semantics_verified: false,
        results_dir: "retained-job/output", artifacts: { region_mode_map: [{ region: "whole", representation: "explicit_bulk" }] },
        outcome_contract: { schema: "metaclaw.simulation-outcome/v1", phase: "terminal",
          status: "evidence_only", terminal: true, operation_completed: true, scientific_success: false },
      } }),
    } as unknown as MetaClawFlaskBridge;
    const result = await new SimulationOrchestrator(bridge).runFullSimulation(
      { ...structuredSkill("harp_v1", { mode: "direct" }), key: "harp_passive" },
      { harp_case: "schema: metahz.harp-case/1\nid: fixture\nsteps: 8\n" },
    );
    expect(postSimulation).toHaveBeenCalledWith({ engine: "harp_v1", skillKey: "harp_passive",
      overrides: { mode: "direct", harp_case: project } }, expect.any(Function));
    expect(result.scientificSuccess).toBe(false);
    expect(result.solverExecutionVerified).toBe(true);
    expect(result.resultSemanticsVerified).toBe(false);
    expect(result.reportDir).toBe("retained-job/output");
    expect(result.artifacts.region_mode_map).toEqual([{ region: "whole", representation: "explicit_bulk" }]);
  });

  it.each([{ project: "C:/case.yaml" }, { mode: "unknown" }, { harp_case: "- list" }])(
    "rejects unsupported HARP overrides before starting the control server", async (overrides) => {
      const ensureRunning = vi.fn();
      const orchestrator = new SimulationOrchestrator({ ensureRunning } as unknown as MetaClawFlaskBridge);
      await expect(orchestrator.runFullSimulation(structuredSkill("harp_v1", {}), overrides as Record<string,string>)).rejects.toThrow();
      expect(ensureRunning).not.toHaveBeenCalled();
    },
  );
  it("keeps a legacy HFSS model, solve, and report in one queued transaction", async () => {
    const postAction = vi.fn().mockResolvedValue({ jobId: "job-hfss" });
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postAction,
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-hfss",
        status: "success",
        result: {
          success: true,
          csv_file: "D:\\runs\\hfss\\sparams.csv",
          report_dir: "D:\\runs\\hfss",
          solver_execution_verified: true,
          result_semantics_verified: true,
          outcome_contract: {
            schema: "metaclaw.simulation-outcome/v1",
            phase: "terminal",
            status: "scientific_success",
            terminal: true,
            operation_completed: true,
            scientific_success: true,
          },
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;
    const skill: MetaClawSkillDef = {
      key: "millimirror",
      label: "MilliMirror",
      engine: "hfss",
      defaults: { frequency_ghz: 60 },
    };

    const result = await new SimulationOrchestrator(bridge).runFullSimulation(
      skill,
      { frequency_ghz: "61" },
    );

    expect(postAction).toHaveBeenCalledTimes(1);
    expect(postAction).toHaveBeenCalledWith(
      "simulate_skill",
      expect.objectContaining({
        pattern_type: "millimirror",
        frequency_ghz: "61",
        engine: "hfss",
      }),
      expect.any(Function),
    );
    expect(result.executionMode).toBe("atomic_backend_transaction");
    expect(result.solverExecutionVerified).toBe(true);
    expect(result.resultSemanticsVerified).toBe(true);
    expect(result.scientificSuccess).toBe(true);
    expect(result.csvFile).toBe("D:\\runs\\hfss\\sparams.csv");
  });

  it("refuses a legacy HFSS success bit without a shared outcome contract", async () => {
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postAction: vi.fn().mockResolvedValue({ jobId: "job-hfss-legacy" }),
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-hfss-legacy",
        status: "success",
        result: {
          success: true,
          solver_execution_verified: true,
          result_semantics_verified: true,
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;
    const skill: MetaClawSkillDef = {
      key: "millimirror",
      label: "MilliMirror",
      engine: "hfss",
      defaults: {},
    };

    await expect(
      new SimulationOrchestrator(bridge).runFullSimulation(skill, {}),
    ).rejects.toThrow("no recognized simulation outcome contract");
  });

  it("preserves an analytical alternate as evidence without accepting science", async () => {
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postAction: vi.fn().mockResolvedValue({ jobId: "job-witwin-estimate" }),
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-witwin-estimate",
        status: "success",
        result: {
          success: false,
          engine: "witwin",
          stage: "evidence_retained",
          execution_mode: "analytical_tlm",
          report_file: "D:\\runs\\witwin\\estimate.csv",
          solver_execution_verified: false,
          result_semantics_verified: false,
          outcome_contract: {
            schema: "metaclaw.simulation-outcome/v1",
            phase: "terminal",
            status: "evidence_only",
            terminal: true,
            operation_completed: true,
            scientific_success: false,
            evidence_scope: "analytical_or_surrogate_estimate_only",
          },
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;
    const skill: MetaClawSkillDef = {
      key: "millimirror",
      label: "MilliMirror",
      engine: "witwin",
      defaults: {},
    };

    const result = await new SimulationOrchestrator(bridge).runFullSimulation(skill, {});

    expect(result.scientificSuccess).toBe(false);
    expect(result.outcomeStatus).toBe("evidence_only");
    expect(result.operationCompleted).toBe(true);
    expect(result.csvFile).toBe("D:\\runs\\witwin\\estimate.csv");
  });

  it("preserves COMSOL evidence without promoting it to scientific success", async () => {
    const problem = {
      schema_name: "metaclaw.multiphysics_problem",
      problem_id: "thermal_fixture",
      geometry: { objects: [{ id: "body", kind: "block" }] },
    };
    const postSimulation = vi.fn().mockResolvedValue({ jobId: "job-comsol" });
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postSimulation,
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-comsol",
        status: "success",
        result: {
          success: false,
          stage: "batch_and_output_evidence_retained",
          outcome_contract: {
            schema: "metaclaw.simulation-outcome/v1",
            phase: "terminal",
            status: "evidence_only",
            terminal: true,
            operation_completed: true,
            scientific_success: false,
            evidence_scope: "comsol_batch_completion_and_parsed_output_schema",
          },
          artifacts: { model: "D:\\runs\\solution.mph" },
          provenance: {
            solver_execution_verified: false,
            license_live_checkout_verified: true,
          },
          result_semantics_verified: false,
          message: "COMSOL batch evidence retained.",
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;

    const result = await new SimulationOrchestrator(bridge).runFullSimulation(
      structuredSkill("comsol", {
        multiphysics_problem: problem,
        resource_assignment: { template_path: "D:\\models\\reviewed.mph" },
      }),
      { cores: "4", export_fields: "false" },
    );

    expect(postSimulation).toHaveBeenCalledWith(
      {
        engine: "comsol",
        skillKey: "comsol_fixture",
        overrides: {
          multiphysics_problem: problem,
          resource_assignment: { template_path: "D:\\models\\reviewed.mph" },
          cores: 4,
          export_fields: false,
        },
      },
      expect.any(Function),
    );
    expect(result.solverExecutionVerified).toBe(false);
    expect(result.licenseCheckoutVerified).toBe(true);
    expect(result.scientificSuccess).toBe(false);
    expect(result.outcomeStatus).toBe("evidence_only");
    expect(result.operationCompleted).toBe(true);
    expect(result.artifacts.model).toBe("D:\\runs\\solution.mph");
  });

  it("refuses legacy COMSOL success without an outcome contract", async () => {
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postSimulation: vi.fn().mockResolvedValue({ jobId: "job-comsol-legacy" }),
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-comsol-legacy",
        status: "success",
        result: {
          success: true,
          solver_execution_verified: false,
          result_semantics_verified: false,
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;

    await expect(
      new SimulationOrchestrator(bridge).runFullSimulation(
        structuredSkill("comsol", {
          multiphysics_problem: { problem_id: "legacy" },
        }),
        {},
      ),
    ).rejects.toThrow("no recognized simulation outcome contract");
  });

  it("coerces explicit HFSS launch options and retains hash-bound evidence", async () => {
    const postSimulation = vi.fn().mockResolvedValue({ jobId: "job-hfss-simir" });
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postSimulation,
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-hfss-simir",
        status: "success",
        result: {
          success: true,
          stage: "solve_verified",
          run_dir: "D:\\runs\\hfss-simir",
          solver_execution_verified: true,
          result_semantics_verified: true,
          outcome_contract: {
            schema: "metaclaw.simulation-outcome/v1",
            phase: "terminal",
            status: "scientific_success",
            terminal: true,
            operation_completed: true,
            scientific_success: true,
          },
          artifacts_verified: true,
          paths: { generated_runner: "D:\\runs\\hfss-simir\\run_hfss.py" },
          hashes: { simir: { sha256: "abc" } },
          artifact_evidence: { "hfss_results/sparams.s2p": { sha256: "def" } },
          evidence_file: { path: "D:\\runs\\hfss-simir\\evidence.json", sha256: "ghi" },
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;

    const result = await new SimulationOrchestrator(bridge).runFullSimulation(
      structuredSkill("hfss_simir", {}),
      {
        simir_path: "D:\\models\\fixture.simir.json",
        allow_launch: "true",
        timeout_seconds: "900",
        max_log_bytes_per_stream: "1048576",
      },
    );

    expect(postSimulation).toHaveBeenCalledWith(
      {
        engine: "hfss_simir",
        skillKey: "hfss_simir_fixture",
        overrides: {
          simir_path: "D:\\models\\fixture.simir.json",
          allow_launch: true,
          timeout_seconds: 900,
          max_log_bytes_per_stream: 1048576,
        },
      },
      expect.any(Function),
    );
    expect(result.reportDir).toBe("D:\\runs\\hfss-simir");
    expect(result.solverExecutionVerified).toBe(true);
    expect(result.scientificSuccess).toBe(true);
    expect(result.artifacts).toMatchObject({
      paths: { generated_runner: "D:\\runs\\hfss-simir\\run_hfss.py" },
      hashes: { simir: { sha256: "abc" } },
      artifactEvidence: { "hfss_results/sparams.s2p": { sha256: "def" } },
    });
  });

  it("refuses legacy HFSS SimIR success without an outcome contract", async () => {
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postSimulation: vi.fn().mockResolvedValue({ jobId: "job-hfss-legacy" }),
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-hfss-legacy",
        status: "success",
        result: {
          success: true,
          solver_execution_verified: true,
          result_semantics_verified: true,
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;

    await expect(
      new SimulationOrchestrator(bridge).runFullSimulation(
        structuredSkill("hfss_simir", {}),
        { simir_path: "D:\\models\\fixture.json" },
      ),
    ).rejects.toThrow("no recognized simulation outcome contract");
  });

  it("keeps HFSS preflight operationally complete but scientifically unaccepted", async () => {
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postSimulation: vi.fn().mockResolvedValue({ jobId: "job-hfss-preflight" }),
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-hfss-preflight",
        status: "success",
        result: {
          success: true,
          engine: "hfss_simir",
          stage: "preflight_verified",
          execution_mode: "preflight_only",
          solver_execution_verified: false,
          result_semantics_verified: false,
          outcome_contract: {
            schema: "metaclaw.simulation-outcome/v1",
            phase: "preflight",
            status: "preflight_verified",
            terminal: false,
            operation_completed: true,
            scientific_success: false,
          },
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;

    const result = await new SimulationOrchestrator(bridge).runFullSimulation(
      structuredSkill("hfss_simir", {}),
      { simir_path: "D:\\models\\fixture.json" },
    );

    expect(result.outcomePhase).toBe("preflight");
    expect(result.operationCompleted).toBe(true);
    expect(result.scientificSuccess).toBe(false);
  });

  it("rejects ambiguous string booleans before dispatch", async () => {
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postSimulation: vi.fn(),
    } as unknown as MetaClawFlaskBridge;

    await expect(
      new SimulationOrchestrator(bridge).runFullSimulation(
        structuredSkill("hfss_simir", {}),
        { simir_path: "D:\\models\\fixture.json", allow_launch: "yes" },
      ),
    ).rejects.toThrow("allow_launch must be true or false");
    expect(bridge.ensureRunning).not.toHaveBeenCalled();
    expect(bridge.postSimulation).not.toHaveBeenCalled();
  });

  it("rejects malformed structured path lists before starting the server", async () => {
    const bridge = {
      ensureRunning: vi.fn(),
      postSimulation: vi.fn(),
    } as unknown as MetaClawFlaskBridge;

    await expect(
      new SimulationOrchestrator(bridge).runFullSimulation(
        structuredSkill("remcom_xfdtd", {}),
        { expected_outputs: '["output/e-field.bin", 7]' },
      ),
    ).rejects.toThrow("one or more non-empty paths");
    expect(bridge.ensureRunning).not.toHaveBeenCalled();
    expect(bridge.postSimulation).not.toHaveBeenCalled();
  });

  it("does not upgrade Wireless InSite process evidence into solver verification", async () => {
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postSimulation: vi.fn().mockResolvedValue({ jobId: "job-remcom" }),
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-remcom",
        status: "success",
        result: {
          success: false,
          stage: "process_and_filesystem_evidence_retained",
          outcome_contract: {
            schema: "metaclaw.simulation-outcome/v1",
            phase: "terminal",
            status: "evidence_only",
            terminal: true,
            operation_completed: true,
            scientific_success: false,
            evidence_scope: "wireless_insite_process_and_expected_output_files",
          },
          results_dir: "D:\\runs\\wi",
          outputs: [{ relative_path: "study.out", sha256: "abc" }],
          solver_execution_verified: false,
          license_checkout_verified: false,
          result_semantics_verified: false,
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;

    const result = await new SimulationOrchestrator(bridge).runFullSimulation(
      structuredSkill("remcom_wireless_insite", {
        project_xml: "D:\\projects\\study.xml",
      }),
      {},
    );

    expect(result.stage).toBe("process_and_filesystem_evidence_retained");
    expect(result.reportDir).toBe("D:\\runs\\wi");
    expect(result.solverExecutionVerified).toBe(false);
    expect(result.licenseCheckoutVerified).toBe(false);
    expect(result.resultSemanticsVerified).toBe(false);
    expect(result.scientificSuccess).toBe(false);
    expect(result.outcomeStatus).toBe("evidence_only");
    expect(result.artifacts.outputs).toEqual([
      { relative_path: "study.out", sha256: "abc" },
    ]);
  });

  it("dispatches typed XFdtd near-field gates without promoting file evidence", async () => {
    const postSimulation = vi.fn().mockResolvedValue({ jobId: "job-xfdtd" });
    const bridge = {
      ensureRunning: vi.fn().mockResolvedValue(undefined),
      postSimulation,
      pollJob: vi.fn().mockResolvedValue({
        jobId: "job-xfdtd",
        status: "success",
        result: {
          success: false,
          stage: "process_and_filesystem_evidence_retained",
          outcome_contract: {
            schema: "metaclaw.simulation-outcome/v1",
            phase: "terminal",
            status: "evidence_only",
            terminal: true,
            operation_completed: true,
            scientific_success: false,
            evidence_scope: "xfdtd_process_and_changed_output_files",
          },
          workspace: "D:\\runs\\xfdtd",
          outputs: [{ relative_path: "output/near-field.bin", sha256: "abc" }],
          solver_execution_verified: false,
          license_checkout_verified: false,
          result_semantics_verified: false,
        },
        logs: [],
        error: null,
      }),
    } as unknown as MetaClawFlaskBridge;

    const result = await new SimulationOrchestrator(bridge).runFullSimulation(
      structuredSkill("remcom_xfdtd", {
        project_dir: "D:\\projects\\probe.xf",
        simulation_dir: "D:\\projects\\probe.xf\\Simulations\\000001",
        expected_outputs: ["output/near-field.bin"],
      }),
      {
        allow_launch: "false",
        expected_outputs: "output/near-field.bin;output/magnetic-field.bin",
        num_threads: "8",
        timeout_seconds: "3600",
      },
    );

    expect(postSimulation).toHaveBeenCalledWith(
      {
        engine: "remcom_xfdtd",
        skillKey: "remcom_xfdtd_fixture",
        overrides: expect.objectContaining({
          allow_launch: false,
          num_threads: 8,
          timeout_seconds: 3600,
          expected_outputs: [
            "output/near-field.bin",
            "output/magnetic-field.bin",
          ],
        }),
      },
      expect.any(Function),
    );
    expect(result.scientificSuccess).toBe(false);
    expect(result.solverExecutionVerified).toBe(false);
    expect(result.resultSemanticsVerified).toBe(false);
    expect(result.artifacts.outputs).toEqual([
      { relative_path: "output/near-field.bin", sha256: "abc" },
    ]);
  });
});
